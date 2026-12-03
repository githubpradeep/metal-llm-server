//! `inkling2_loop` hyper-parameters from the GGUF metadata, plus the derived
//! per-slot (per layer-application) layout.

use crate::gguf::{Gguf, MetaValue};

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub n_embd: usize,       // 2304
    pub n_layer: usize,      // 24 physical layers
    pub n_head: usize,       // 24
    pub n_head_kv: usize,    // 8
    pub head_dim: usize,     // 128
    pub n_expert: usize,     // 128
    pub n_expert_used: usize, // 8
    pub n_ff_exp: usize,     // 1152
    /// loop.count (3)
    pub loop_count: usize,
    /// loop.start (6)
    pub loop_start: usize,
    /// loop.end (18)
    pub loop_end: usize,
    /// loop.gate_rank (64)
    pub loop_gate_rank: usize,
    pub n_swa: usize,        // 1024
    /// sliding_window_pattern: true = SWA layer (full attention when false).
    pub is_swa_layer: Vec<bool>,
    pub n_relative: usize,          // 16
    pub n_relative_extent: usize,   // 1024
    pub qk_clip: f32,               // 22.627416...
    pub rel_clip: f32,              // 8.0
    pub log_scale_floor: f32,       // 8192
    pub log_scale_alpha: f32,       // 0.1
    pub situ_beta: f32,             // 4.0
    pub situ_linear_beta: f32,      // 25.0
    pub expert_weights_scale: f32,  // 8.0
    pub final_logit_softcapping: f32, // 30.0
    pub rms_eps: f32,               // 1e-6
    pub vocab_padded: usize,        // 201024
    pub vocab_unpadded: usize,      // 200058
    pub l_cache: usize,             // 4 (short conv taps)
    pub attn_res_block_size: usize, // 6
    /// Total per-token layer applications = n_layer + (loop_count-1)*(core size) = 48.
    pub n_slots: usize,
    /// Slot -> physical layer index.
    pub slot_phys: Vec<usize>,
    /// Slot -> pass index (0 for prelude/final, 1..loop_count for core).
    pub slot_pass: Vec<usize>,
    /// Slot -> ip (position of the physical layer inside its pass).
    pub slot_ip: Vec<usize>,
    /// Slot -> full attention (false = SWA).
    pub slot_full_attn: Vec<bool>,
    /// Conv-state channels per slot: 2*n_embd_k_gqa + 2*n_embd = 6656.
    pub n_conv_channels: usize,
    pub n_embd_k_gqa: usize, // 1024
    pub n_embd_q: usize,     // 3072
    pub n_rel_features: usize, // n_relative * n_head = 384
}

impl Inkling2Config {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self, String> {
        let arch = gguf
            .meta_string("general.architecture")
            .ok_or("missing general.architecture")?;
        if arch != "inkling2_loop" {
            return Err(format!("unsupported architecture {arch} (want inkling2_loop)"));
        }
        let pfx = "inkling2_loop.";
        let get_f = |k: &str| -> Result<f32, String> {
            gguf.meta_f32(&format!("{pfx}{k}"))
                .ok_or_else(|| format!("missing {pfx}{k}"))
        };
        let get_u = |k: &str| -> Result<usize, String> {
            gguf.meta_u64(&format!("{pfx}{k}"))
                .map(|v| v as usize)
                .ok_or_else(|| format!("missing {pfx}{k}"))
        };

        let n_layer = get_u("block_count")?;
        let n_embd = get_u("embedding_length")?;
        // head counts are per-layer arrays in the GGUF (scalar fallback).
        let head_scalar = get_u("attention.head_count").unwrap_or(24);
        let head_kv_scalar = get_u("attention.head_count_kv").unwrap_or(8);
        let head_count: Vec<usize> = gguf
            .meta_arr_u32(&format!("{pfx}attention.head_count"))
            .map(|v| v.iter().map(|&x| x as usize).collect())
            .unwrap_or_else(|| vec![head_scalar; n_layer]);
        let head_kv: Vec<usize> = gguf
            .meta_arr_u32(&format!("{pfx}attention.head_count_kv"))
            .map(|v| v.iter().map(|&x| x as usize).collect())
            .unwrap_or_else(|| vec![head_kv_scalar; n_layer]);
        let n_head = head_count[0];
        let n_head_kv = head_kv[0];
        let head_dim = get_u("attention.key_length")?;
        let n_expert = get_u("expert_count")?;
        let n_expert_used = get_u("expert_used_count")?;
        let n_ff_exp = get_u("expert_feed_forward_length")?;
        let loop_count = get_u("loop.count")?;
        let loop_start = get_u("loop.start")?;
        let loop_end = get_u("loop.end")?;
        let loop_gate_rank = get_u("loop.gate_rank")?;
        let n_swa = get_u("attention.sliding_window")?;
        let n_relative = get_u("attention.relative_length")?;
        let n_relative_extent = get_u("attention.relative_extent")?;
        let vocab_padded = get_u("vocab_size")?;
        let vocab_unpadded = get_u("vocab_size_unpadded")?;
        let l_cache = get_u("shortconv.l_cache")?;
        let attn_res_block_size = get_u("attn_res.block_size")?;

        let is_swa_layer = gguf
            .meta_arr_bool(&format!("{pfx}attention.sliding_window_pattern"))
            .ok_or("missing/invalid attention.sliding_window_pattern")?;
        if is_swa_layer.len() != n_layer {
            return Err("attention.sliding_window_pattern length mismatch".into());
        }
        if head_count.len() != n_layer || head_kv.len() != n_layer {
            return Err("head_count arrays length mismatch".into());
        }

        let core_size = loop_end - loop_start;
        if loop_count < 2 || core_size == 0 || loop_end > n_layer || loop_start % attn_res_block_size != 0
            || loop_end % attn_res_block_size != 0
        {
            return Err(format!(
                "invalid loop core [{loop_start}, {loop_end}) with block size {attn_res_block_size}, {loop_count} passes"
            ));
        }
        let n_slots = n_layer + (loop_count - 1) * core_size;

        // slot -> (phys, pass, ip), matching llama.cpp layer_phys + the loop graph.
        let mut slot_phys = Vec::with_capacity(n_slots);
        let mut slot_pass = Vec::with_capacity(n_slots);
        let mut slot_ip = Vec::with_capacity(n_slots);
        for il in 0..n_slots {
            if il < n_layer {
                slot_phys.push(il);
                slot_pass.push(0);
                slot_ip.push(il);
            } else {
                let p = (il - n_layer) / core_size + 1;
                let ip = loop_start + (il - n_layer) % core_size;
                slot_phys.push(ip);
                slot_pass.push(p);
                slot_ip.push(ip);
            }
        }
        let slot_full_attn: Vec<bool> = slot_phys.iter().map(|&p| !is_swa_layer[p]).collect();

        // The conv state keeps K, V, the attention output and the FFN output of
        // the widest layer: 2*n_embd_k_gqa + 2*n_embd channels.
        let n_embd_k_gqa = head_kv.iter().copied().max().unwrap_or(n_head_kv) * head_dim;
        let n_conv_channels = 2 * n_embd_k_gqa + 2 * n_embd;

        Ok(Self {
            n_embd,
            n_layer,
            n_head: head_count.iter().copied().max().unwrap_or(n_head),
            n_head_kv: head_kv.iter().copied().max().unwrap_or(n_head_kv),
            head_dim,
            n_expert,
            n_expert_used,
            n_ff_exp,
            loop_count,
            loop_start,
            loop_end,
            loop_gate_rank,
            n_swa,
            is_swa_layer,
            n_relative,
            n_relative_extent,
            qk_clip: get_f("attention.qk_clip")?,
            rel_clip: get_f("attention.relative_clip")?,
            log_scale_floor: get_f("attention.log_scale_floor")?,
            log_scale_alpha: get_f("attention.log_scale_alpha")?,
            situ_beta: get_f("activation.situ_beta")?,
            situ_linear_beta: get_f("activation.situ_linear_beta")?,
            expert_weights_scale: get_f("expert_weights_scale")?,
            final_logit_softcapping: gguf
                .meta_f32(&format!("{pfx}final_logit_softcapping"))
                .unwrap_or(0.0),
            rms_eps: get_f("attention.layer_norm_rms_epsilon")?,
            vocab_padded,
            vocab_unpadded,
            l_cache,
            attn_res_block_size,
            n_slots,
            slot_phys,
            slot_pass,
            slot_ip,
            slot_full_attn,
            n_conv_channels,
            n_embd_k_gqa,
            n_embd_q: head_count.iter().copied().max().unwrap_or(n_head) * head_dim,
            n_rel_features: n_relative * head_count.iter().copied().max().unwrap_or(n_head),
        })
    }

    /// Conv-state channel offset for the four streams (K, V, attn-post, ffn-post).
    pub const CONV_K: usize = 0;
    pub fn conv_v(&self) -> usize {
        self.n_embd_k_gqa
    }
    pub fn conv_attn_post(&self) -> usize {
        2 * self.n_embd_k_gqa
    }
    pub fn conv_ffn_post(&self) -> usize {
        2 * self.n_embd_k_gqa + self.n_embd
    }

    /// KV capacity for a slot: full attention slots need the whole context,
    /// SWA slots only the window plus a small margin.
    pub fn slot_kv_capacity(&self, slot: usize, ctx_len: usize) -> usize {
        if self.slot_full_attn[slot] {
            ctx_len
        } else {
            self.n_swa + 64
        }
    }
}
