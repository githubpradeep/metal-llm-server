//! Thin serial OpenAI-compatible serve path for Inkling 2 Mini (mirrors the
//! dsv4 serve). One request at a time; the model state is reset + prefilled
//! for each request, which keeps single-turn chat correct while the engine
//! has no per-request KV pool yet.

use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use futures::stream::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::inkling2::forward;
use crate::inkling2::{
    encode_chat, is_stop_token, is_structural_token, special, ChatMessage, Inkling2GpuModel,
    ThinkingEffort,
};

#[derive(Clone)]
struct AppState {
    model: Arc<Mutex<Inkling2GpuModel>>,
    model_id: String,
}

#[derive(Debug, Deserialize)]
struct ReqMessage {
    role: String,
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    messages: Vec<ReqMessage>,
    #[serde(default = "default_max")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    /// "none" | "minimal" | "low" | "medium" | "high" | "xhigh"
    #[serde(default)]
    reasoning_effort: Option<String>,
}

fn default_max() -> usize {
    256
}

#[derive(Serialize)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelCard>,
}

#[derive(Serialize)]
struct ModelCard {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

async fn health() -> impl IntoResponse {
    Json(json!({"status":"ok","arch":"inkling2_loop"}))
}

async fn list_models(State(st): State<AppState>) -> impl IntoResponse {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelCard {
            id: st.model_id.clone(),
            object: "model",
            owned_by: "llama-sinks",
        }],
    })
}

#[derive(Serialize)]
struct ChoiceMessage {
    role: &'static str,
    content: String,
    reasoning_content: String,
}

#[derive(Serialize)]
struct Choice {
    index: u32,
    message: ChoiceMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct ChatResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    usage: Usage,
}

/// Decoded-piece routing for the assistant turn.
#[derive(Clone, Copy, PartialEq)]
enum Routing {
    None,
    Thinking,
    Text,
}

struct GenPiece {
    text: String,
    routing: Routing,
    done: bool,
    /// number of model tokens produced so far (set on the final piece)
    tokens: usize,
}

fn run_generation(
    m: &mut Inkling2GpuModel,
    prompt: Vec<u32>,
    max_tokens: usize,
    tx: mpsc::Sender<GenPiece>,
) {
    m.reset_state();
    let mut next = forward::prefill_prompt(m, &prompt);
    let tok = m.tok.clone();

    let mut routing = Routing::None;
    let mut emitted = 0usize;
    while emitted < max_tokens {
        if is_stop_token(next) {
            break;
        }
        // The model frames its own turn with structural markers
        // (<|message_model|>, <|content_thinking|>, <|content_text|>,
        // <|end_message|>, ...). They route the stream but are never text.
        if is_structural_token(next) {
            match next {
                special::CONTENT_THINKING => routing = Routing::Thinking,
                special::CONTENT_TEXT
                | special::CONTENT_XML
                | special::CONTENT_INVOKE_TOOL_JSON
                | special::CONTENT_INVOKE_TOOL_TEXT => routing = Routing::Text,
                special::END_MESSAGE => routing = Routing::None,
                _ => {}
            }
            emitted += 1;
            next = forward::forward_token(m, next, true);
            continue;
        }
        let piece = tok.decode(&[next as u32], false).unwrap_or_default();
        if !piece.is_empty() {
            let _ = tx.blocking_send(GenPiece {
                text: piece,
                routing,
                done: false,
                tokens: 0,
            });
        }
        emitted += 1;
        next = forward::forward_token(m, next, true);
    }
    let _ = tx.blocking_send(GenPiece {
        text: String::new(),
        routing,
        done: true,
        tokens: emitted,
    });
}

async fn chat_completions(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Response {
    let effort = req
        .reasoning_effort
        .as_deref()
        .and_then(ThinkingEffort::from_str)
        .unwrap_or(ThinkingEffort::High);

    let (model_id, prompt, n_prompt) = {
        let m = st.model.lock().unwrap();
        let msgs: Vec<ChatMessage> = req
            .messages
            .iter()
            .map(|c| ChatMessage {
                role: c.role.clone(),
                content: c.content.clone().unwrap_or_default(),
            })
            .collect();
        let prompt = encode_chat(&m.tok, &msgs, effort);
        let n = prompt.len() as u32;
        (st.model_id.clone(), prompt, n)
    };

    let (tx, rx) = mpsc::channel::<GenPiece>(64);
    let model = st.model.clone();
    let max_tokens = req.max_tokens;
    let gen_prompt = prompt.clone();

    let handle = tokio::task::spawn_blocking(move || {
        let mut m = model.lock().unwrap();
        run_generation(&mut m, gen_prompt, max_tokens, tx);
    });

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if !req.stream {
        // non-stream: collect all pieces
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut stream = ReceiverStream::new(rx);
        let mut n_out = 0u32;
        while let Some(p) = stream.next().await {
            if p.done {
                n_out = p.tokens as u32;
                break;
            }
            match p.routing {
                Routing::Thinking => reasoning.push_str(&p.text),
                _ => content.push_str(&p.text),
            }
        }
        let _ = handle.await;
        Json(ChatResponse {
            id: format!("chatcmpl-inkling2-{}", created),
            object: "chat.completion",
            created,
            model: model_id,
            choices: vec![Choice {
                index: 0,
                message: ChoiceMessage {
                    role: "assistant",
                    content,
                    reasoning_content: reasoning,
                },
                finish_reason: "stop",
            }],
            usage: Usage {
                prompt_tokens: n_prompt,
                completion_tokens: n_out,
                total_tokens: n_prompt + n_out,
            },
        })
        .into_response()
    } else {
        // stream: SSE chunks
        let (delta_tx, delta_rx) = mpsc::channel::<String>(64);
        let rt_tx = delta_tx.clone();
        tokio::spawn(async move {
            let mut stream = ReceiverStream::new(rx);
            while let Some(p) = stream.next().await {
                if p.done {
                    break;
                }
                let field = match p.routing {
                    Routing::Thinking => "reasoning_content",
                    _ => "content",
                };
                let payload = serde_json::json!({field: p.text});
                let _ = rt_tx.send(payload.to_string()).await;
            }
            let _ = rt_tx.send("__DONE__".to_string()).await;
        });
        let stream = ReceiverStream::new(delta_rx);
        let body = stream.map(move |item: String| -> Result<Event, Infallible> {
            if item == "__DONE__" {
                Ok(Event::default().data("[DONE]"))
            } else {
                let chunk = json!({
                    "id": format!("chatcmpl-inkling2-{}", created),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": serde_json::from_str::<serde_json::Value>(&item).unwrap_or_default(),
                        "finish_reason": null
                    }]
                });
                Ok(Event::default().data(chunk.to_string()))
            }
        });
        Sse::new(body)
            .keep_alive(KeepAlive::default())
            .into_response()
    }
}

pub async fn run_inkling2_server(path: &str, port: u16, ctx_len: usize) -> Result<(), String> {
    let model = Arc::new(Mutex::new(Inkling2GpuModel::load(path, ctx_len)?));
    let state = AppState {
        model,
        model_id: "inkling-2-mini".to_string(),
    };
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);
    let addr = format!("0.0.0.0:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| e.to_string())?;
    eprintln!("inkling2 serve on http://{addr}");
    axum::serve(listener, app)
        .await
        .map_err(|e| e.to_string())
}
