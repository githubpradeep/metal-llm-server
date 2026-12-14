//! Inkling 2 Mini loader + per-session state. All weights stay in the
//! GGUF mmap and are exposed to Metal as zero-copy shared buffers
//! (unified memory), so nothing is duplicated at load time.

use std::sync::Arc;

use metal::{Buffer, MTLResourceOptions};

use crate::gguf::{ggml_type, Gguf};
use crate::inkling2::config::Inkling2Config;
use crate::inkling2::metal_ctx::{GpuW, InkMetal};

/// Loop control weights for one core layer (Q, K, V, FFN controllers).
#[derive(Clone)]
pub struct LoopCtrl {
    pub down: Buffer,   // [64, 4608]
    pub gain: Buffer,   // [2304, 64]
    pub forget: Buffer, // [2304, 64]
}

/// One physical layer's weights (slots share these via `slot_phys`).
#[derive(Clone)]
pub struct InkLayer {
    // attention projections (quantized, format per tensor)
    pub wq: GpuW,
    pub wk: GpuW,
    pub wv: GpuW,
    pub wo: GpuW,
    pub attn_gate: GpuW,
    pub attn_rel: GpuW,
    pub attn_sink_proj: GpuW,
    pub attn_k_conv_proj: Option<GpuW>,
    pub attn_v_conv_proj: Option<GpuW>,
    // conv taps (f32): [ch, 4] channel-major
    pub k_conv: Buffer,
    pub v_conv: Buffer,
    pub attn_post_conv: Buffer,
    pub ffn_post_conv: Buffer,
    // norms (f32 [2304])
    pub attn_norm: Option<Buffer>,                      // SWA layers
    pub q_inp_norm: Option<Buffer>,                     // full-attn layers
    pub k_inp_norm: Option<Buffer>,
    pub v_inp_norm: Option<Buffer>,
    pub ffn_norm: Buffer,
    // relative-position bias pieces
    pub rel_bias: Buffer, // f32 [16, 1024]
    pub q_clip: Buffer,   // f32 [128, 24]
    pub rel_clip: Buffer, // f32 [16, 24]
    // block-residual queries
    pub attn_res_query: Option<Buffer>, // f32 [2304 * nq]; layer 0 has none
    pub attn_res_nq: u32,
    pub ffn_res_query: Buffer, // f32 [2304]
    // MoE
    pub ffn_gate_inp: Buffer, // f32 [128, 2304]
    pub exp_probs_b: Buffer,  // f32 [128]
    pub gate_up: GpuW,        // [2304, 2304, 128]
    pub down: GpuW,           // [1152, 2304, 128]
    /// Per-expert output scales; absent (None) on layers requantized without
    /// them — a shared ones buffer substitutes.
    pub gate_up_scale: Option<Buffer>,
    pub down_scale: Option<Buffer>,
    // loop control (core layers only)
    pub msg_query: Option<Buffer>, // f32 [2304, 4]
    pub ctrl: Option<[LoopCtrl; 4]>,
}

#[derive(Clone)]
pub struct InkSlotKv {
    pub k: Buffer,
    pub v: Buffer,
    pub cap: u32,
    /// 0 = full attention (row = pos), else SWA window (ring).
    pub window: u32,
}

/// Per-token scratch buffers (all f32 unless noted).
#[derive(Clone)]
pub struct InkScratch {
    /// Per-chunk-token residual streams, block-residual lists, prelude copies
    /// and loop-message banks (see `forward::CHUNK`). One slice per token.
    pub cur_chunk: Buffer,      // [CHUNK][2304]
    pub blocks_chunk: Buffer,   // [CHUNK][4][2304]
    pub prelude_chunk: Buffer,  // [CHUNK][2304]
    pub bank_chunk: Buffer,     // [CHUNK][2304]
    pub bank_out_chunk: Buffer, // [CHUNK][2304]
    // Grouped-expert (prefill) scratch: one slice per chunk token, plus the
    // per-expert buckets built on the GPU by ink2_moe_bucket.
    pub x_moe: Buffer,          // [CHUNK][2304] MoE input per token
    pub h_moe: Buffer,          // [CHUNK][1152] gate//up output per token
    pub out_moe: Buffer,        // [CHUNK][8][2304] down output per (token, slot)
    pub out_moe_reduced: Buffer, // [CHUNK][2304] weighted sum over slots
    pub ids_moe: Buffer,        // [CHUNK][8]  routing (i32)
    pub wts_moe: Buffer,        // [CHUNK][8]  routing weights
    pub bucket_ids: Buffer,     // [128][MAXT] token indices (i32)
    pub bucket_n: Buffer,       // [128]
    // Chunked dense-prep scratch (INK2_BATCH_DENSE): attention inputs and the
    // q/k/v/rel/sink projections for a whole chunk.
    pub attn_in_c: Buffer,      // [CHUNK][3][2304]
    pub in_qc: Buffer,          // [CHUNK][2304]
    pub in_kc: Buffer,          // [CHUNK][2304]
    pub in_vc: Buffer,          // [CHUNK][2304]
    pub qc: Buffer,             // [CHUNK][3072]
    pub k0c: Buffer,            // [CHUNK][1024]
    pub v0c: Buffer,            // [CHUNK][1024]
    pub rc: Buffer,             // [CHUNK][384]
    pub sinksc: Buffer,         // [CHUNK][24]
    pub cur: Buffer,            // 2304 residual stream (single-token scratch)
    pub inp_sa: Buffer,         // 2304 layer input snapshot
    pub blocks: Buffer,         // [4][2304] block-start inputs
    pub prelude_out: Buffer,    // 2304
    pub bank: Buffer,           // 2304 (previous pass inp12)
    pub bank_out: Buffer,       // 2304 (previous pass output)
    pub msg: Buffer,            // [4][2304]
    pub attn_in: Buffer,        // [3][2304] mix output rows
    pub in_qn: Buffer,          // 2304 normed Q input
    pub in_kn: Buffer,
    pub in_vn: Buffer,
    pub q_raw: Buffer,         // 3072 pre-clip
    pub q: Buffer,             // 3072 (clipped)
    pub k0: Buffer,            // 1024 pre-conv
    pub k_c: Buffer,           // 1024 conv output (pre-clip)
    pub k: Buffer,             // 1024 post conv + clip
    pub v0: Buffer,
    pub v_c: Buffer,           // 1024 conv output (pre-norm)
    pub v: Buffer,
    pub r_raw: Buffer,         // 384 pre-clip
    pub r: Buffer,             // 384 (clipped)
    pub sinks: Buffer,          // 24
    pub table: Buffer,          // [24][1024]
    pub attn_out: Buffer,       // 3072
    pub attn_gated: Buffer,     // 3072
    pub gate_logits: Buffer,    // 3072
    pub wo_out: Buffer,         // 2304
    pub wo_conv: Buffer,        // 2304
    pub ffn_in: Buffer,        // 2304
    pub ffn_normed: Buffer,    // 2304
    pub router_ids: Buffer,    // i32[8]
    pub router_wts: Buffer,    // f32[8]
    pub dyn_k: Buffer,          // 32
    pub dyn_v: Buffer,          // 32
    pub ctrl_ginv: Buffer,      // f32[1] parallel control scale
    pub ctrl_h: Buffer,         // f32[64] parallel control rank activations
    pub router_sig: Buffer,     // f32[128] parallel router sigmoid scores
    pub attn_sm: Buffer,        // f32[24][8][4+128] split-attention partials
    pub h: Buffer,              // [8][1152]
    pub per_expert: Buffer,     // [8][2304]
    pub ffn_out: Buffer,        // 2304
    pub ffn_conv: Buffer,      // 2304
    pub final_normed: Buffer, // 2304
    pub logits: Buffer,        // [vocab_unpadded]
}

impl InkScratch {
    fn new(metal: &InkMetal, vocab: usize) -> Self {
        let f = |n: usize| metal.new_buffer_f32(n);
        Self {
            cur_chunk: f(super::forward::CHUNK * 2304),
            blocks_chunk: f(super::forward::CHUNK * 4 * 2304),
            prelude_chunk: f(super::forward::CHUNK * 2304),
            bank_chunk: f(super::forward::CHUNK * 2304),
            bank_out_chunk: f(super::forward::CHUNK * 2304),
            x_moe: f(super::forward::CHUNK * 2304),
            h_moe: f(super::forward::CHUNK * 8 * 1152),
            out_moe: f(super::forward::CHUNK * 8 * 2304),
            out_moe_reduced: f(super::forward::CHUNK * 2304),
            ids_moe: metal.device.new_buffer(super::forward::CHUNK as u64 * 8 * 4, MTLResourceOptions::StorageModeShared),
            wts_moe: f(super::forward::CHUNK * 8),
            bucket_ids: metal.device.new_buffer(128 * super::forward::MAXT as u64 * 4, MTLResourceOptions::StorageModeShared),
            bucket_n: metal.device.new_buffer(128 * 4, MTLResourceOptions::StorageModeShared),
            attn_in_c: f(super::forward::CHUNK * 3 * 2304),
            in_qc: f(super::forward::CHUNK * 2304),
            in_kc: f(super::forward::CHUNK * 2304),
            in_vc: f(super::forward::CHUNK * 2304),
            qc: f(super::forward::CHUNK * 3072),
            k0c: f(super::forward::CHUNK * 1024),
            v0c: f(super::forward::CHUNK * 1024),
            rc: f(super::forward::CHUNK * 384),
            sinksc: f(super::forward::CHUNK * 24),
            cur: f(2304),
            inp_sa: f(2304),
            blocks: f(4 * 2304),
            prelude_out: f(2304),
            bank: f(2304),
            bank_out: f(2304),
            msg: f(4 * 2304),
            attn_in: f(3 * 2304),
            in_qn: f(2304),
            in_kn: f(2304),
            in_vn: f(2304),
            q_raw: f(3072),
            q: f(3072),
            k0: f(1024),
            k_c: f(1024),
            k: f(1024),
            v0: f(1024),
            v_c: f(1024),
            v: f(1024),
            r_raw: f(384),
            r: f(384),
            sinks: f(24),
            // [24][1025]: bins 0..1023 plus the padded bin 1024 (-sink)
            table: f(24 * (1024 + 1)),
            attn_out: f(3072),
            attn_gated: f(3072),
            gate_logits: f(3072),
            wo_out: f(2304),
            wo_conv: f(2304),
            ffn_in: f(2304),
            ffn_normed: f(2304),
            router_ids: metal.device.new_buffer(8 * 4, MTLResourceOptions::StorageModeShared),
            router_wts: f(8),
            dyn_k: f(32),
            dyn_v: f(32),
            ctrl_ginv: f(1),
            ctrl_h: f(64),
            router_sig: f(128),
            attn_sm: f(24 * 8 * 132),
            h: f(8 * 1152),
            per_expert: f(8 * 2304),
            ffn_out: f(2304),
            ffn_conv: f(2304),
            final_normed: f(2304),
            logits: f(vocab),
        }
    }
}

pub struct Inkling2GpuModel {
    pub gguf: Gguf,
    pub cfg: Inkling2Config,
    pub metal: Arc<InkMetal>,
    pub tok: tokenizers::Tokenizer,
    // global weights
    pub token_embd: GpuW,
    pub tok_norm: Buffer,
    pub output: GpuW,
    pub output_norm: Buffer,
    pub output_res_query: Buffer,
    pub layers: Vec<InkLayer>,
    // per-slot runtime state
    pub kv: Vec<InkSlotKv>,
    pub conv_state: Vec<Buffer>,
    pub scratch: InkScratch,
    pub out_token_buf: Buffer, // i32[1]
    pub pos: u32,
    /// Host-side block-residual count per chunk token (grows to 4).
    pub n_blocks_chunk: [u32; super::forward::CHUNK],
    /// Profiling knobs (INK2_ABLATE=attn,moe): drop a phase to time the rest.
    pub ablate_attn: bool,
    pub ablate_moe: bool,
    pub ablate_proj: bool,
    pub ablate_ffn: bool,
    pub ablate_head: bool,
    pub ablate_ctrl: bool,
    pub ablate_conv: bool,
    pub ablate_mix: bool,
    pub ablate_router: bool,
    /// prefill chunk size (INK2_CHUNK, capped at forward::CHUNK); 1 = per-token
    pub chunk: usize,
    /// Use the grouped-expert GEMM for prefill (INK2_MOE_GEMM=1). Measured
    /// slower than the per-token kernels at chunk <= 32, see AGENTS.md E30.
    pub moe_gemm: bool,
    /// Batch the dense attention prep (mix/norm/qkv projections) over a chunk.
    pub batch_dense: bool,
    pub(super) prefill: Option<super::prefill::Scratch>,
    pub(super) dspark: Option<super::dspark::DSpark>,
    pub(super) dflash2: Option<super::dflash2::Draft2>,
    // Used by the prefill crosscheck: [cache slot][position][top-k].
    pub(super) route_trace: Option<(Buffer, usize)>,
    /// KV cache element width in bytes (4 = FP32, 2 = FP16).
    pub kv_element_bytes: usize,
}

impl Inkling2GpuModel {
    pub fn load(path: &str, ctx_len: usize) -> Result<Self, String> {
        let gguf = Gguf::open(path);
        let cfg = Inkling2Config::from_gguf(&gguf)?;
        let metal = InkMetal::new();

        // Zero-copy GPU view over each tensor's raw bytes.
        let gpuw = |name: &str| -> Result<GpuW, String> {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let raw = gguf.tensor_raw(name);
            let in_dim = info.dims.first().copied().unwrap_or(1) as usize;
            let rows = if info.dims.len() > 1 {
                info.dims[1] as usize
            } else {
                1
            };
            Ok(GpuW {
                buf: metal.buffer_from_slice_no_copy(raw),
                ty: info.ggml_type,
                rows,
                in_dim,
            })
        };
        let f32buf = |name: &str| -> Result<Buffer, String> {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            if info.ggml_type != ggml_type::F32 {
                return Err(format!("{name} expected F32"));
            }
            let raw = gguf.tensor_raw(name);
            Ok(metal.buffer_from_slice_no_copy(raw))
        };

        let token_embd = gpuw("token_embd.weight")?;
        // The LM head is read once per token (201024 x 2304 = 246 MB as IQ4_XS).
        // i-quant dequantisation costs about one codebook lookup per weight, so
        // that matvec runs at ~11 GB/s while our linear-format matvecs reach
        // ~160 GB/s. Dequantise this one tensor once and keep it as F16: the
        // values are the same ones the IQ4_XS blocks decode to, so logits are
        // unchanged, and the per-token read becomes a plain streaming load.
        let output = linear_output(&metal, &gguf, cfg.vocab_unpadded)?;
        let tok_norm = f32buf("token_embd_norm.weight")?;
        let output_norm = f32buf("output_norm.weight")?;
        let output_res_query = f32buf("output_res_query.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |n: &str| format!("blk.{il}.{n}");
            let full_attn = !cfg.is_swa_layer[il];
            let is_core = il >= cfg.loop_start && il < cfg.loop_end;

            let gate_up = gpuw(&p("ffn_gate_up_exps.weight"))?;
            let down = gpuw(&p("ffn_down_exps.weight"))?;

            let mut ctrl = None;
            let mut msg_query = None;
            if is_core {
                // ctrl_down [4608, 64]: row t (rank) contiguous, reads the
                // [cur; msg] concat gate. ctrl_gain/forget [64, 2304]: element
                // (t, j) at j*64 + t — exactly the [2304, 64] rows the control
                // kernel indexes. All plain f32 buffers, zero-copy.
                let tags = ["loop_q", "loop_k", "loop_v", "loop_ffn"];
                let c: [LoopCtrl; 4] = std::array::from_fn(|i| LoopCtrl {
                    down: f32buf(&p(&format!("{}_ctrl_down.weight", tags[i])))
                        .unwrap_or_else(|e| panic!("inkling2: {e}")),
                    gain: f32buf(&p(&format!("{}_ctrl_gain.weight", tags[i])))
                        .unwrap_or_else(|e| panic!("inkling2: {e}")),
                    forget: f32buf(&p(&format!("{}_ctrl_forget.weight", tags[i])))
                        .unwrap_or_else(|e| panic!("inkling2: {e}")),
                });
                ctrl = Some(c);
                msg_query = Some(f32buf(&p("loop_msg_query.weight"))?);
            }

            layers.push(InkLayer {
                wq: gpuw(&p("attn_q.weight"))?,
                wk: gpuw(&p("attn_k.weight"))?,
                wv: gpuw(&p("attn_v.weight"))?,
                wo: gpuw(&p("attn_output.weight"))?,
                attn_gate: gpuw(&p("attn_gate.weight"))?,
                attn_rel: gpuw(&p("attn_rel.weight"))?,
                attn_sink_proj: gpuw(&p("attn_sink_proj.weight"))?,
                attn_k_conv_proj: if full_attn {
                    Some(gpuw(&p("attn_k_conv_proj.weight"))?)
                } else {
                    None
                },
                attn_v_conv_proj: if full_attn {
                    Some(gpuw(&p("attn_v_conv_proj.weight"))?)
                } else {
                    None
                },
                k_conv: f32buf(&p("attn_k_conv.weight"))?,
                v_conv: f32buf(&p("attn_v_conv.weight"))?,
                attn_post_conv: f32buf(&p("attn_post_conv.weight"))?,
                ffn_post_conv: f32buf(&p("ffn_post_conv.weight"))?,
                attn_norm: if full_attn {
                    None
                } else {
                    Some(f32buf(&p("attn_norm.weight"))?)
                },
                q_inp_norm: if full_attn {
                    Some(f32buf(&p("attn_q_inp_norm.weight"))?)
                } else {
                    None
                },
                k_inp_norm: if full_attn {
                    Some(f32buf(&p("attn_k_inp_norm.weight"))?)
                } else {
                    None
                },
                v_inp_norm: if full_attn {
                    Some(f32buf(&p("attn_v_inp_norm.weight"))?)
                } else {
                    None
                },
                ffn_norm: f32buf(&p("ffn_norm.weight"))?,
                rel_bias: f32buf(&p("attn_rel_bias.weight"))?,
                q_clip: f32buf(&p("attn_q_clip.weight"))?,
                rel_clip: f32buf(&p("attn_rel_clip.weight"))?,
                attn_res_query: if il == 0 {
                    None
                } else {
                    Some(f32buf(&p("attn_res_query.weight"))?)
                },
                attn_res_nq: if full_attn { 3 } else { 1 },
                ffn_res_query: f32buf(&p("ffn_res_query.weight"))?,
                ffn_gate_inp: f32buf(&p("ffn_gate_inp.weight"))?,
                exp_probs_b: f32buf(&p("exp_probs_b.bias"))?,
                gate_up,
                down,
                gate_up_scale: gguf
                    .tensors
                    .contains_key(&p("ffn_gate_up_exps.scale"))
                    .then(|| f32buf(&p("ffn_gate_up_exps.scale")).unwrap()),
                down_scale: gguf
                    .tensors
                    .contains_key(&p("ffn_down_exps.scale"))
                    .then(|| f32buf(&p("ffn_down_exps.scale")).unwrap()),
                msg_query,
                ctrl,
            });
        }

        // Per-slot KV + conv state.
        // The batched kernels store and read FP32 rows; the decode-only build
        // keeps the FP16 cache it was validated with.
        let kv_element_bytes = if metal.prefill.is_some() { 4 } else { 2 };
        let mut kv = Vec::with_capacity(cfg.n_slots);
        let mut conv_state = Vec::with_capacity(cfg.n_slots);
        for slot in 0..cfg.n_slots {
            let cap = cfg.slot_kv_capacity(slot, ctx_len) as u32;
            let kv_bytes = (cap as usize * cfg.n_embd_k_gqa * kv_element_bytes) as u64;
            kv.push(InkSlotKv {
                k: metal
                    .device
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModeShared),
                v: metal
                    .device
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModeShared),
                cap,
                window: if cfg.slot_full_attn[slot] { 0 } else { cfg.n_swa as u32 },
            });
            conv_state.push(metal.new_buffer_f32(cfg.n_conv_channels * (cfg.l_cache - 1)));
        }

        let scratch = InkScratch::new(&metal, cfg.vocab_unpadded);
        let out_token_buf = metal.device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::write_bytes(out_token_buf.contents() as *mut u8, 0, 4);
        }

        let tok = crate::gguf::build_tokenizer_from_gguf(path);
        let ablate = std::env::var("INK2_ABLATE").unwrap_or_default();
        let ablate_attn = ablate.contains("attn");
        let ablate_moe = ablate.contains("moe");
        let ablate_proj = ablate.contains("proj");
        let ablate_ffn = ablate.contains("ffn");
        let ablate_head = ablate.contains("head");
        let ablate_ctrl = ablate.contains("ctrl");
        let ablate_conv = ablate.contains("conv");
        let ablate_mix = ablate.contains("mix");
        let ablate_router = ablate.contains("router");
        let moe_gemm = std::env::var("INK2_MOE_GEMM").map(|v| v == "1").unwrap_or(false);
        let batch_dense = std::env::var("INK2_BATCH_DENSE").map(|v| v == "1").unwrap_or(false);
        let prefill = metal.prefill.as_ref().map(|_| super::prefill::Scratch::new(&metal));
        let default_chunk = if prefill.is_some() { super::forward::CHUNK } else { 8 };
        let chunk = std::env::var("INK2_CHUNK").ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_chunk).clamp(1, if prefill.is_some() { super::forward::CHUNK } else { 128 });

        Ok(Self {
            gguf,
            cfg,
            metal,
            tok,
            token_embd,
            tok_norm,
            output,
            output_norm,
            output_res_query,
            layers,
            kv,
            conv_state,
            scratch,
            out_token_buf,
            pos: 0,
            n_blocks_chunk: [0; super::forward::CHUNK],
            ablate_attn,
            ablate_moe,
            ablate_proj,
            ablate_ffn,
            ablate_head,
            ablate_ctrl,
            ablate_conv,
            ablate_mix,
            ablate_router,
            chunk,
            moe_gemm,
            batch_dense,
            prefill,
            route_trace: None,
            dspark: None,
            dflash2: None,
            kv_element_bytes,
        })
    }

    pub fn reset_state(&mut self) {
        for slot in 0..self.cfg.n_slots {
            // Causal reads are bounded by pos; every reachable KV row is
            // overwritten before use. Only the recurrent history needs clearing.
            unsafe {
                let cs = &self.conv_state[slot];
                std::ptr::write_bytes(cs.contents() as *mut u8, 0, cs.length() as usize);
            }
        }
        self.pos = 0;
        self.n_blocks_chunk = [0; super::forward::CHUNK];
    }
}


/// Dequantise `output.weight` (any supported format) into F16 once, truncated to
/// the used vocabulary, and return it as a plain linear-format weight.
fn linear_output(
    metal: &InkMetal,
    gguf: &Gguf,
    vocab: usize,
) -> Result<GpuW, String> {
    let info = gguf
        .tensors
        .get("output.weight")
        .ok_or_else(|| "missing output.weight".to_string())?;
    let in_dim = info.dims[0] as usize;
    let rows = vocab.min(info.dims[1] as usize);
    if info.ggml_type == ggml_type::F16 {
        // already linear in F16: keep the zero-copy view, sliced by row count
        let mut w = GpuW {
            buf: metal.buffer_from_slice_no_copy(gguf.tensor_raw("output.weight")),
            ty: ggml_type::F16,
            rows,
            in_dim,
        };
        w.rows = rows;
        return Ok(w);
    }
    let raw = gguf.tensor_raw("output.weight");
    let (blk_elems, blk_bytes) = crate::gguf::block_spec(info.ggml_type);
    let row_bytes = in_dim / blk_elems * blk_bytes;
    assert!(raw.len() >= rows * row_bytes, "output.weight too small");

    let buf = metal.device.new_buffer(
        (rows * in_dim * 2) as u64, MTLResourceOptions::StorageModeShared,
    );
    if info.ggml_type == ggml_type::IQ4_XS && in_dim % 256 == 0 {
        let input = metal.buffer_from_slice_no_copy(raw);
        let cb = metal.queue.new_command_buffer();
        let enc = metal.new_encoder(cb);
        enc.set_compute_pipeline_state(&metal.expand_head);
        enc.set_buffer(0, Some(&input), 0);
        enc.set_buffer(1, Some(&buf), 0);
        enc.dispatch_threads(
            metal::MTLSize { width: (rows * in_dim / 16) as u64, height: 1, depth: 1 },
            metal::MTLSize { width: 128, height: 1, depth: 1 },
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        if cb.status() != metal::MTLCommandBufferStatus::Completed {
            return Err("Metal LM head expansion failed".into());
        }
        return Ok(GpuW { buf, ty: ggml_type::F16, rows, in_dim });
    }
    // Non-IQ4 formats also write directly to the final shared allocation.
    let f16 = unsafe { std::slice::from_raw_parts_mut(buf.contents().cast::<u16>(), rows * in_dim) };
    const NT: usize = 10;
    let per = (rows + NT - 1) / NT;
    {
        let chunks: Vec<&mut [u16]> = f16.chunks_mut(per * in_dim).collect();
        std::thread::scope(|s| {
            for (t, chunk) in chunks.into_iter().enumerate() {
                let raw = &raw[t * per * row_bytes..];
                s.spawn(move || {
                    let n = chunk.len() / in_dim;
                    let mut row = vec![0.0f32; in_dim];
                    for r in 0..n {
                        crate::gguf::dequant_row_to_f32(
                            info.ggml_type,
                            &raw[r * row_bytes..],
                            in_dim,
                            &mut row,
                        );
                        let dst = &mut chunk[r * in_dim..(r + 1) * in_dim];
                        for (d, v) in dst.iter_mut().zip(&row) {
                            *d = crate::gpu::f32_to_f16(*v);
                        }
                    }
                });
            }
        });
    }

    Ok(GpuW {
        buf,
        ty: ggml_type::F16,
        rows,
        in_dim,
    })
}
