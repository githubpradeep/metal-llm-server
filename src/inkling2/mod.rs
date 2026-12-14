//! Inkling 2 Mini (`inkling2_loop`) — looped MoE architecture from Thinking
//! Machines Lab, run natively on Metal.
//!
//! Layout notes (matching llama.cpp `models/inkling2*.cpp`):
//! - 24 physical layers; the core block `[loop.start, loop.end)` runs
//!   `loop.count` (3) times per token, giving 48 per-token layer
//!   applications ("slots"), each with its own KV cache and short-conv state.
//! - Slot -> physical layer: `il < n_layer ? il : core_start + (il - n_layer)
//!   % (core_end - core_start)`.
//! - Layers where `sliding_window_pattern` is false (5, 11, 17, 23) are full
//!   attention; the rest are SWA with window 1024.
//! - No RoPE: positions enter through a per-layer relative-position bias
//!   table plus per-query attention sinks, and full-attention layers scale
//!   Q and the bias features by a log-scaled position factor `tau`.

pub mod config;
mod dspark;
pub mod forward;
pub mod iquant_tables;
pub mod dselftest;
pub mod dflash2;
pub mod loopspec;
pub mod metal_ctx;
pub mod model;
pub mod opbench;
mod prefill;
pub mod serve;
pub mod test;
mod tools;

pub use config::Inkling2Config;
pub use model::Inkling2GpuModel;

/// Special token ids (from tokenizer.ggml.token_type == CONTROL).
pub mod special {
    pub const MESSAGE_USER: u32 = 200000;
    pub const MESSAGE_MODEL: u32 = 200001;
    pub const MESSAGE_SYSTEM: u32 = 200002;
    pub const MESSAGE_TOOL: u32 = 200003;
    pub const CONTENT_TEXT: u32 = 200004;
    pub const CONTENT_IMAGE: u32 = 200005;
    pub const CONTENT_MODEL_END_SAMPLING: u32 = 200006;
    pub const CONTENT_THINKING: u32 = 200008;
    pub const END_MESSAGE: u32 = 200010;
    pub const CONTENT_TOOL_ERROR: u32 = 200022;
    pub const CONTENT_XML: u32 = 200024;
    pub const BEGIN_OF_TEXT: u32 = 200028;
    pub const CONTENT_INVOKE_TOOL_JSON: u32 = 200049;
    pub const CONTENT_INVOKE_TOOL_TEXT: u32 = 200057;
    /// `<|endoftext|>` (vocab id 199999; the GGUF padding_token_id).
    pub const END_OF_TEXT: u32 = 199999;
}

/// A message in the Inkling chat format.
pub struct ChatMessage {
    pub role: String, // "user" | "assistant" | "system" | "tool"
    pub content: String,
}

/// Reasoning effort levels from the chat template's `effort_map`.
#[derive(Clone, Copy)]
pub enum ThinkingEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

impl ThinkingEffort {
    pub fn level(self) -> f32 {
        match self {
            ThinkingEffort::None => 0.0,
            ThinkingEffort::Minimal => 0.1,
            ThinkingEffort::Low => 0.2,
            ThinkingEffort::Medium => 0.7,
            ThinkingEffort::High => 0.9,
            ThinkingEffort::Xhigh => 0.99,
        }
    }
    pub fn from_str(s: &str) -> Option<Self> {
        Some(match s {
            "none" => ThinkingEffort::None,
            "minimal" => ThinkingEffort::Minimal,
            "low" => ThinkingEffort::Low,
            "medium" => ThinkingEffort::Medium,
            "high" => ThinkingEffort::High,
            "xhigh" => ThinkingEffort::Xhigh,
            _ => return None,
        })
    }
}

fn encode_text(tok: &tokenizers::Tokenizer, text: &str) -> Vec<u32> {
    match tok.encode(text, false) {
        Ok(enc) => enc.get_ids().iter().map(|&id| id as u32).collect(),
        Err(_) => text.bytes().map(|b| b as u32).collect(),
    }
}

/// Port of the Inkling-2 chat template (tokenizer.chat_template in the GGUF):
/// a system message carrying the thinking-effort level, then one message per
/// turn as `<|message_role|><|content_text|>text<|end_message|>`, with each
/// assistant turn ending in `<|content_model_end_sampling|>`.
///
/// The template has no `add_generation_prompt` block: generation starts with
/// the model emitting `<|message_model|>` itself.
pub fn encode_chat(
    tok: &tokenizers::Tokenizer,
    messages: &[ChatMessage],
    effort: ThinkingEffort,
) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    // emit_thinking_effort()
    let lvl = effort.level();
    let lvl_str = if lvl == 0.0 { "0".to_string() } else { format!("{lvl}") };
    ids.push(special::MESSAGE_SYSTEM);
    ids.push(special::CONTENT_TEXT);
    ids.extend(encode_text(tok, &format!("Thinking effort level: {lvl_str}")));
    ids.push(special::END_MESSAGE);

    for m in messages {
        let role_tok = match m.role.as_str() {
            "user" => special::MESSAGE_USER,
            "assistant" => special::MESSAGE_MODEL,
            "system" => special::MESSAGE_SYSTEM,
            "tool" => special::MESSAGE_TOOL,
            _ => special::MESSAGE_USER,
        };
        ids.push(role_tok);
        ids.push(special::CONTENT_TEXT);
        ids.extend(encode_text(tok, &m.content));
        ids.push(special::END_MESSAGE);
        if m.role == "assistant" {
            ids.push(special::CONTENT_MODEL_END_SAMPLING);
        }
    }
    ids
}

/// Token ids that end a model turn. `<|content_model_end_sampling|>` is the
/// model's EOS (tokenizer.ggml.eos_token_id = 200006); a header for another
/// role also ends the turn. `<|message_model|>` is NOT a stop: the model emits
/// it itself between the thinking block and the answer of the same turn.
pub const STOP_TOKENS: [u32; 5] = [
    special::CONTENT_MODEL_END_SAMPLING,
    special::MESSAGE_USER,
    special::MESSAGE_SYSTEM,
    special::MESSAGE_TOOL,
    special::END_OF_TEXT,
];

/// Structural tokens the model emits to frame its own turn. They are
/// consumed by the decoder and never printed as text.
pub fn is_structural_token(id: u32) -> bool {
    matches!(
        id,
        special::MESSAGE_MODEL
            | special::CONTENT_THINKING
            | special::CONTENT_TEXT
            | special::CONTENT_XML
            | special::CONTENT_INVOKE_TOOL_JSON
            | special::CONTENT_INVOKE_TOOL_TEXT
            | special::END_MESSAGE
            | special::CONTENT_TOOL_ERROR
    )
}

pub fn is_stop_token(id: u32) -> bool {
    STOP_TOKENS.contains(&id)
}
