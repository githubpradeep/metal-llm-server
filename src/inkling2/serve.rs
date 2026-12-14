//! OpenAI-compatible Inkling server. One GPU worker owns the recurrent state.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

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

use super::{
    forward, is_stop_token, is_structural_token, special, tools, Inkling2GpuModel, ThinkingEffort,
};
use crate::server::{Tool, ToolCall};

#[derive(Clone)]
struct AppState {
    jobs: mpsc::Sender<Job>,
    tok: Arc<tokenizers::Tokenizer>,
    ctx_len: usize,
    model_id: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<tools::Message>,
    tools: Option<Vec<Tool>>,
    tool_choice: Option<serde_json::Value>,
    parallel_tool_calls: Option<bool>,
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
    content: Option<String>,
    reasoning_content: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCall>,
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
    prompt_tokens_details: serde_json::Value,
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
    Header,
    Call(bool),
    Thinking,
    Text,
}

enum GenPiece {
    Text(Routing, String),
    Call(usize, ToolCall),
    Error(&'static str),
    Done {
        tokens: usize,
        cached: usize,
        reason: &'static str,
    },
}

struct Job {
    prompt: Vec<u32>,
    policy: tools::Policy,
    max_tokens: usize,
    tx: mpsc::Sender<GenPiece>,
}

// Checkpoint at the prompt boundary. Full-attention rows are append-only.
// Save the convolution history and only the SWA rows generation can evict.
pub(super) struct Prefix {
    tokens: Vec<u32>,
    next: u32,
    // Only tokens actually forwarded after the checkpoint are in live KV
    // and convolution state. The last sampled token may not be there yet.
    forwarded: Vec<u32>,
    saved: Vec<(metal::Buffer, usize, Vec<u8>)>,
}

impl Prefix {
    pub(super) fn capture(m: &Inkling2GpuModel, tokens: Vec<u32>, next: u32, steps: usize) -> Self {
        let mut saved = Vec::new();
        let mut save = |buf: &metal::Buffer, offset: usize, len: usize| {
            if len == 0 {
                return;
            }
            assert!(offset + len <= buf.length() as usize);
            // All model buffers here are shared and the forward pass has completed.
            let bytes =
                unsafe { std::slice::from_raw_parts(buf.contents().cast::<u8>().add(offset), len) };
            saved.push((buf.clone(), offset, bytes.to_vec()));
        };
        for buf in &m.conv_state {
            save(buf, 0, buf.length() as usize);
        }
        let pos = tokens.len();
        for kv in m.kv.iter().filter(|kv| kv.window != 0) {
            let cap = kv.cap as usize;
            let stride = kv.k.length() as usize / cap;
            let live = pos.min(kv.window as usize);
            // Generation first fills the gap between the write cursor and
            // the oldest live row. Only the remaining writes need undoing.
            let count = steps.saturating_sub(cap - live).min(live);
            let start = (pos - live) % cap;
            let first = count.min(cap - start);
            for buf in [&kv.k, &kv.v] {
                save(buf, start * stride, first * stride);
                save(buf, 0, (count - first) * stride);
            }
        }
        Self {
            tokens,
            next,
            forwarded: Vec::new(),
            saved,
        }
    }

    pub(super) fn restore(self, m: &mut Inkling2GpuModel) {
        for (buf, offset, bytes) in self.saved {
            // The worker exclusively owns these buffers; no GPU work is in flight.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().cast::<u8>().add(offset),
                    bytes.len(),
                );
            }
        }
        m.pos = self.tokens.len() as u32;
    }
}

#[derive(Default)]
struct SpecStats {
    proposed: usize,
    accepted: usize,
    draft: Duration,
    verify: Duration,
    commit: Duration,
}

fn speculative_next(
    m: &mut Inkling2GpuModel,
    journal: &super::prefill::Journal,
    current: u32,
    draft_len: usize,
    queued: &mut VecDeque<u32>,
    stats: &mut SpecStats,
) -> u32 {
    assert!(queued.is_empty() && (1..=7).contains(&draft_len));
    let started = Instant::now();
    let candidates: Vec<u32> = m
        .dflash2
        .as_ref()
        .expect("speculative decode without DFlash 2")
        .propose(m, current, draft_len, m.pos)
        .into_iter()
        .take_while(|&id| !is_stop_token(id))
        .collect();
    stats.draft += started.elapsed();
    if candidates.is_empty() {
        return forward::forward_token(m, current, true);
    }
    stats.proposed += candidates.len();
    let mut input = Vec::with_capacity(candidates.len() + 1);
    input.push(current);
    input.extend_from_slice(&candidates);
    let started = Instant::now();
    let predictions = forward::verify(m, &input, journal);
    stats.verify += started.elapsed();
    let keep = 1 + input[1..]
        .iter()
        .zip(&predictions)
        .take_while(|(a, b)| a == b)
        .count();
    let started = Instant::now();
    journal.commit(m, keep);
    stats.commit += started.elapsed();
    stats.accepted += keep - 1;
    // Accepted rows are already in the target cache. The corrected token is
    // pending at m.pos and becomes the anchor of the next speculative round.
    queued.extend(input[1..keep].iter().copied());
    queued.push_back(predictions[keep - 1]);
    queued.pop_front().unwrap()
}

fn run_generation(
    m: &mut Inkling2GpuModel,
    prefix: &mut Option<Prefix>,
    dflash: Option<(&super::prefill::Journal, usize)>,
    Job {
        prompt,
        policy,
        max_tokens,
        tx,
    }: Job,
) {
    if tx.is_closed() {
        return;
    }
    let (cached, mut next) = match prefix.take() {
        Some(prev) if prompt.starts_with(&prev.tokens) => {
            let suffix = &prompt[prev.tokens.len()..];
            let live = prev.tokens.len() + prev.forwarded.len();
            // A new turn normally adds at least an end-of-sampling marker.
            // Require a fresh suffix to compute logits; only the original
            // prompt's next token is checkpointed. Re-tokenized or edited
            // answers (e.g. omitted reasoning) must use the checkpoint.
            if live == m.pos as usize && prompt.len() > live && suffix.starts_with(&prev.forwarded)
            {
                (live, 0)
            } else {
                let hit = (prev.tokens.len(), prev.next);
                prev.restore(m);
                hit
            }
        }
        _ => {
            m.reset_state();
            (0, 0)
        }
    };
    for chunk in prompt[cached..].chunks(m.chunk) {
        if tx.is_closed() {
            return;
        }
        next = forward::forward_chunk(m, chunk, m.pos as usize + chunk.len() == prompt.len());
    }
    let checkpoint = prefix.insert(Prefix::capture(m, prompt, next, max_tokens - 1));

    let mut routing = Routing::None;
    let mut headers = policy.headers(&m.tok);
    let mut header = Vec::new();
    let mut body = Vec::new();
    let mut calls = 0;
    let mut emitted = 0usize;
    let mut queued = VecDeque::new();
    let mut spec_stats = SpecStats::default();
    while emitted < max_tokens && !tx.is_closed() {
        if !headers.is_empty() {
            next = headers[0][emitted];
            if headers.iter().any(|h| h[emitted] != next) {
                // The first token is always MESSAGE_MODEL. At a branch the
                // preceding forward_token has completed and logits are live.
                let logits = unsafe {
                    std::slice::from_raw_parts(
                        m.scratch.logits.contents().cast::<f32>(),
                        m.cfg.vocab_unpadded,
                    )
                };
                for h in &headers {
                    let id = h[emitted];
                    if logits[id as usize] > logits[next as usize] {
                        next = id;
                    }
                }
            }
            headers.retain(|h| h[emitted] == next && h.len() > emitted + 1);
        }
        if let Routing::Call(text) = routing {
            if next == special::END_MESSAGE || is_stop_token(next) {
                let name = m.tok.decode(&header, false).unwrap_or_default();
                let payload = m.tok.decode(&body, false).unwrap_or_default();
                let call = match policy.parse(&name, &payload, text) {
                    Ok(call) => call,
                    Err(err) => {
                        let _ = tx.blocking_send(GenPiece::Error(err));
                        return;
                    }
                };
                if tx.blocking_send(GenPiece::Call(calls, call)).is_err() {
                    return;
                }
                calls += 1;
                routing = Routing::None;
                if !policy.parallel {
                    emitted += usize::from(next == special::END_MESSAGE);
                    break;
                }
            }
        }
        if is_stop_token(next) {
            break;
        }
        // The model frames its own turn with structural markers
        // (<|message_model|>, <|content_thinking|>, <|content_text|>,
        // <|end_message|>, ...). They route the stream but are never text.
        if is_structural_token(next) {
            match next {
                special::MESSAGE_MODEL => {
                    header.clear();
                    routing = Routing::Header;
                }
                special::CONTENT_THINKING => routing = Routing::Thinking,
                special::CONTENT_TEXT | special::CONTENT_XML => routing = Routing::Text,
                special::CONTENT_INVOKE_TOOL_JSON | special::CONTENT_INVOKE_TOOL_TEXT => {
                    body.clear();
                    routing = Routing::Call(next == special::CONTENT_INVOKE_TOOL_TEXT);
                }
                special::END_MESSAGE => routing = Routing::None,
                _ => {}
            }
        } else if routing == Routing::Header {
            header.push(next);
        } else if matches!(routing, Routing::Call(_)) {
            body.push(next);
        } else {
            let piece = m.tok.decode(&[next], false).unwrap_or_default();
            if !piece.is_empty() && tx.blocking_send(GenPiece::Text(routing, piece)).is_err() {
                return;
            }
        }
        emitted += 1;
        if emitted < max_tokens {
            checkpoint.forwarded.push(next);
            if let Some(pending) = queued.pop_front() {
                next = pending;
                continue;
            }
            // The next header token is fixed until allowed names diverge.
            // Skip the vocabulary projection on those forced steps.
            let need_logits =
                headers.is_empty() || headers.iter().any(|h| h[emitted] != headers[0][emitted]);
            if headers.is_empty() && max_tokens - emitted > 1 && dflash.is_some() {
                let (journal, draft_len) = dflash.unwrap();
                let len = draft_len.min(max_tokens - emitted - 1);
                next = speculative_next(m, journal, next, len, &mut queued, &mut spec_stats);
            } else {
                next = forward::forward_token(m, next, need_logits);
            }
        }
    }
    let reason = if calls > 0 {
        "tool_calls"
    } else if emitted == max_tokens {
        "length"
    } else {
        "stop"
    };
    if dflash.is_some() && std::env::var("INK2_DF2_STATS").as_deref() == Ok("1") {
        let percent = 100.0 * spec_stats.accepted as f64 / spec_stats.proposed.max(1) as f64;
        eprintln!(
            "dflash2 accepted={}/{} ({percent:.1}%) draft_ms={} verify_ms={} commit_ms={}",
            spec_stats.accepted,
            spec_stats.proposed,
            spec_stats.draft.as_millis(),
            spec_stats.verify.as_millis(),
            spec_stats.commit.as_millis(),
        );
    }
    let _ = tx.blocking_send(GenPiece::Done {
        reason,
        tokens: emitted,
        cached,
    });
}

async fn chat_completions(State(st): State<AppState>, Json(req): Json<ChatRequest>) -> Response {
    let effort = req
        .reasoning_effort
        .as_deref()
        .and_then(ThinkingEffort::from_str)
        .unwrap_or(ThinkingEffort::High);

    let (prompt, policy) = match tools::prompt(
        &st.tok,
        &req.messages,
        effort,
        req.tools.as_deref().unwrap_or_default(),
        req.tool_choice.as_ref(),
        req.parallel_tool_calls.unwrap_or(true),
    ) {
        Ok(value) => value,
        Err(message) => {
            return (
                axum::http::StatusCode::BAD_REQUEST,
                Json(json!({"error":{"type":"invalid_request_error","message":message}})),
            )
                .into_response()
        }
    };
    let model_id = st.model_id;
    let n_prompt = prompt.len() as u32;

    let (tx, rx) = mpsc::channel::<GenPiece>(64);
    if prompt.len() >= st.ctx_len || req.max_tokens == 0 {
        let message = if req.max_tokens == 0 {
            "max_tokens must be positive".to_string()
        } else {
            format!(
                "Prompt has {n_prompt} tokens, which does not fit --ctx {}. Increase --ctx or shorten the conversation",
                st.ctx_len
            )
        };
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(json!({"error":{
                "type":"invalid_request_error",
                "message":message,
                "prompt_tokens":n_prompt,
                "context_length":st.ctx_len,
                "max_tokens":req.max_tokens,
            }})),
        )
            .into_response();
    }
    let max_tokens = req.max_tokens.min(st.ctx_len - prompt.len());
    if st
        .jobs
        .try_send(Job {
            prompt,
            policy,
            max_tokens,
            tx,
        })
        .is_err()
    {
        return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
    }

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if !req.stream {
        // non-stream: collect all pieces
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut stream = ReceiverStream::new(rx);
        let (n_out, cached, finish_reason) = loop {
            let Some(p) = stream.next().await else {
                return axum::http::StatusCode::INTERNAL_SERVER_ERROR.into_response();
            };
            match p {
                GenPiece::Done {
                    tokens,
                    cached,
                    reason,
                } => break (tokens as u32, cached, reason),
                GenPiece::Text(Routing::Thinking, text) => reasoning.push_str(&text),
                GenPiece::Text(_, text) => content.push_str(&text),
                GenPiece::Call(_, call) => tool_calls.push(call),
                GenPiece::Error(message) => {
                    return (
                        axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                        Json(json!({"error":{"type":"tool_call_error","message":message}})),
                    )
                        .into_response()
                }
            }
        };
        Json(ChatResponse {
            id: format!("chatcmpl-inkling2-{}", created),
            object: "chat.completion",
            created,
            model: model_id,
            choices: vec![Choice {
                index: 0,
                message: ChoiceMessage {
                    role: "assistant",
                    content: (!content.is_empty() || tool_calls.is_empty()).then_some(content),
                    tool_calls,
                    reasoning_content: reasoning,
                },
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: n_prompt,
                completion_tokens: n_out,
                total_tokens: n_prompt + n_out,
                prompt_tokens_details: json!({"cached_tokens":cached}),
            },
        })
        .into_response()
    } else {
        // stream: SSE chunks
        let body = ReceiverStream::new(rx)
            .map(move |p| -> Result<Event, Infallible> {
                let (delta, reason) = match p {
                    GenPiece::Text(Routing::Thinking, text) => {
                        (json!({"reasoning_content":text}), None)
                    }
                    GenPiece::Text(_, text) => (json!({"content":text}), None),
                    GenPiece::Call(index, call) => (
                        json!({"tool_calls":[{
                            "index":index, "id":call.id, "type":"function", "function":call.function
                        }]}),
                        None,
                    ),
                    GenPiece::Done { reason, .. } => (json!({}), Some(reason)),
                    GenPiece::Error(message) => {
                        return Ok(Event::default().data(
                            json!({"error":{"type":"tool_call_error","message":message}})
                                .to_string(),
                        ))
                    }
                };
                let chunk = json!({
                    "id": format!("chatcmpl-inkling2-{}", created),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": reason
                    }]
                });
                Ok(Event::default().data(chunk.to_string()))
            })
            .chain(futures::stream::once(async {
                Ok(Event::default().data("[DONE]"))
            }));
        Sse::new(body)
            .keep_alive(KeepAlive::default())
            .into_response()
    }
}

pub async fn run_inkling2_server(
    path: &str,
    port: u16,
    ctx_len: usize,
    dflash2: Option<&str>,
    draft_len: usize,
) -> Result<(), String> {
    if !(1..=7).contains(&draft_len) {
        return Err("--draft-len must be between 1 and 7".into());
    }
    let mut model = Inkling2GpuModel::load(path, ctx_len)?;
    if dflash2.is_some() && model.prefill.is_none() {
        return Err("DFlash 2 requires batched prefill; unset INK2_BATCH_PREFILL=0".into());
    }
    if let Some(path) = dflash2 {
        let gguf = crate::gguf::Gguf::open(path);
        model.dflash2 = Some(super::dflash2::Draft2::load(&model, &gguf, ctx_len));
    }
    let journal = model
        .dflash2
        .as_ref()
        .map(|_| super::prefill::Journal::new(&model, draft_len + 1));
    let tok = Arc::new(model.tok.clone());
    let (jobs, mut rx) = mpsc::channel(16);
    std::thread::spawn(move || {
        let mut prefix = None;
        while let Some(job) = rx.blocking_recv() {
            run_generation(
                &mut model,
                &mut prefix,
                journal.as_ref().map(|journal| (journal, draft_len)),
                job,
            );
        }
    });
    let state = AppState {
        jobs,
        tok,
        ctx_len,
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
    eprintln!(
        "inkling2 serve on http://{addr}{}",
        dflash2.map_or(String::new(), |_| format!(
            " with DFlash 2 (draft len {draft_len})"
        ))
    );
    axum::serve(listener, app).await.map_err(|e| e.to_string())
}
