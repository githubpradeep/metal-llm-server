//! Separate Metal library for the Inkling-2 decode kernels (compiled on
//! demand from `src/shaders/inkling2.metal`, mirroring the dsv4 context).

use metal::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::gguf::ggml_type;

/// A GPU-resident weight matrix with its ggml quant format.
#[derive(Clone)]
pub struct GpuW {
    pub buf: Buffer,
    pub ty: u32,
    /// ne1: number of output rows.
    pub rows: usize,
    /// ne0: input dim (elements per row).
    pub in_dim: usize,
}

pub struct InkMetal {
    pub(super) prefill: Option<super::prefill::Pipelines>,
    pub device: Device,
    pub queue: CommandQueue,
    pub embed_iq4xs: ComputePipelineState,
    pub(super) expand_head: ComputePipelineState,
    pub matvec_f32: ComputePipelineState,
    pub matvec_bf16: ComputePipelineState,
    pub matvec_q8_0: ComputePipelineState,
    pub matvec_q4_k: ComputePipelineState,
    pub matvec_q5_k: ComputePipelineState,
    pub matvec_q6_k: ComputePipelineState,
    pub matvec_iq3_xxs: ComputePipelineState,
    pub mv8_f32: ComputePipelineState,
    pub mv8_f16: ComputePipelineState,
    pub mv8_bf16: ComputePipelineState,
    pub mv8_q8_0: ComputePipelineState,
    pub mv8_q4_k: ComputePipelineState,
    pub mv8_q5_k: ComputePipelineState,
    pub mv4_q6_k: ComputePipelineState,
    pub mv1_f32: ComputePipelineState,
    pub mv1_f16: ComputePipelineState,
    pub mv1_bf16: ComputePipelineState,
    pub mv_q6k_vec: ComputePipelineState,
    pub mix_par: ComputePipelineState,
    pub ctrl_scale: ComputePipelineState,
    pub ctrl_down_par: ComputePipelineState,
    pub ctrl_up_par: ComputePipelineState,
    pub router_proj: ComputePipelineState,
    pub router_sel: ComputePipelineState,
    pub attn_split: ComputePipelineState,
    pub attn_merge: ComputePipelineState,
    pub mv8_iq3_xxs: ComputePipelineState,
    pub mv8_iq4_xs: ComputePipelineState,
    pub gu16_iq1_s: ComputePipelineState,
    pub gu16_iq2_xxs: ComputePipelineState,
    pub gu16_iq2_xs: ComputePipelineState,
    pub gu16_iq2_s: ComputePipelineState,
    pub dn16_q2_0: ComputePipelineState,
    pub dn16_nvfp4: ComputePipelineState,
    pub rms_norm: ComputePipelineState,
    pub rms_norm_v: ComputePipelineState,
    pub q_clip: ComputePipelineState,
    pub k_clip: ComputePipelineState,
    pub r_clip: ComputePipelineState,
    pub conv_apply: ComputePipelineState,
    pub kv_append: ComputePipelineState,
    pub table_build: ComputePipelineState,
    pub attn_decode: ComputePipelineState,
    pub mix: ComputePipelineState,
    pub control: ComputePipelineState,
    pub router_topk: ComputePipelineState,
    pub moe_gate_up_iq1_s: ComputePipelineState,
    pub moe_gate_up_iq2_xxs: ComputePipelineState,
    pub moe_gate_up_iq2_xs: ComputePipelineState,
    pub moe_gate_up_iq2_s: ComputePipelineState,
    pub moe_down_q2_0: ComputePipelineState,
    pub moe_down_nvfp4: ComputePipelineState,
    pub moe_bucket: ComputePipelineState,
    pub mm_f32: ComputePipelineState,
    pub mm_f16: ComputePipelineState,
    pub mm_bf16: ComputePipelineState,
    pub mm_q8_0: ComputePipelineState,
    pub mm_q4_k: ComputePipelineState,
    pub mm_q5_k: ComputePipelineState,
    pub mm_q6_k: ComputePipelineState,
    pub mm_iq3_xxs: ComputePipelineState,
    pub rms_norm_rows: ComputePipelineState,
    pub mma_f32: ComputePipelineState,
    pub mma_f16: ComputePipelineState,
    pub mma_bf16: ComputePipelineState,
    pub mma_q8_0: ComputePipelineState,
    pub mma_q4_k: ComputePipelineState,
    pub mma_q5_k: ComputePipelineState,
    pub mma_q6_k: ComputePipelineState,
    pub mma_iq3_xxs: ComputePipelineState,
    pub mu_iq1_s: ComputePipelineState,
    pub mu_iq2_xxs: ComputePipelineState,
    pub mu_iq2_xs: ComputePipelineState,
    pub mu_iq2_s: ComputePipelineState,
    pub md_q2_0: ComputePipelineState,
    pub md_nvfp4: ComputePipelineState,
    pub moe_reduce_slots: ComputePipelineState,
    pub ge16_iq1_s: ComputePipelineState,
    pub ge16_iq2_xxs: ComputePipelineState,
    pub ge16_iq2_xs: ComputePipelineState,
    pub ge16_iq2_s: ComputePipelineState,
    pub gd16_q2_0: ComputePipelineState,
    pub gd16_nvfp4: ComputePipelineState,
    pub moe_reduce: ComputePipelineState,
    pub logit_softcap: ComputePipelineState,
    pub argmax: ComputePipelineState,
    pub add: ComputePipelineState,
    pub copy: ComputePipelineState,
    pub zero: ComputePipelineState,
    pub sigmoid_mul: ComputePipelineState,
    /// Small zero buffer bound when a conv has no dynamic taps.
    pub dummy_dyn: Buffer,
    /// 128 x 1.0 fallback for layers without per-expert `.scale` tensors.
    pub ones_128: Buffer,
    /// compute encoders created so far (dispatch-overhead accounting)
    pub encoders: AtomicUsize,
    /// Use the simdgroup_matrix MMA tiles for mul_mm (INK2_MMA=1).
    pub use_mma: AtomicBool,
    /// Vectorised Q6_K matvec in the reference layout (INK2_MV_VEC, default on).
    pub use_vec_mv: AtomicBool,
    /// Parallel mix/control small ops (INK2_PAR_SMALL, default on).
    pub use_par_small: AtomicBool,
    /// Position groups per head for decode attention (INK2_ATTN_NWG, 0/1 = off).
    pub attn_nwg: AtomicUsize,
    /// Rows per warp for the vectorised Q6_K matvec (INK2_MV_RPP, default 2).
    pub mv_rpp: AtomicUsize,
}

impl InkMetal {
    pub fn new() -> Arc<Self> {
        let device = Device::system_default().expect("No Metal GPU");
        let queue = device.new_command_queue();
        let src = concat!(
            include_str!("../shaders/inkling2.metal"),
            "\n",
            include_str!("../shaders/inkling2_prefill.metal")
        );
        let options = CompileOptions::new();
        options.set_fast_math_enabled(true);
        let library = device
            .new_library_with_source(src, &options)
            .unwrap_or_else(|e| panic!("Failed to compile inkling2 Metal shaders: {e}"));
        let get = |name: &str| -> ComputePipelineState {
            let func = library
                .get_function(name, None)
                .unwrap_or_else(|e| panic!("Missing Metal fn '{name}': {e:?}"));
            device
                .new_compute_pipeline_state_with_function(&func)
                .unwrap_or_else(|e| panic!("Pipeline '{name}': {e:?}"))
        };
        let dummy_dyn = device.new_buffer(128, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::write_bytes(dummy_dyn.contents() as *mut u8, 0, 128);
        }
        let ones_128 = device.new_buffer(128 * 4, MTLResourceOptions::StorageModeShared);
        unsafe {
            let p = ones_128.contents() as *mut f32;
            for i in 0..128 {
                *p.add(i) = 1.0;
            }
        }
        // Hoist every pipeline before moving `device` into the struct.
        let p_embed = get("ink2_embed_iq4xs");
        let p_mv_f32 = get("ink2_matvec_f32");
        let p_mv_bf16 = get("ink2_matvec_bf16");
        let p_mv_q8_0 = get("ink2_matvec_q8_0");
        let p_mv_q4_k = get("ink2_matvec_q4_k");
        let p_mv_q5_k = get("ink2_matvec_q5_k");
        let p_mv_q6_k = get("ink2_matvec_q6_k");
        let p_mv_iq3xxs = get("ink2_matvec_iq3_xxs");
        let p_mv8_f32 = get("ink2_mv8_f32");
        let p_mv8_f16 = get("ink2_mv8_f16");
        let p_mv8_bf16 = get("ink2_mv8_bf16");
        let p_mv8_q8_0 = get("ink2_mv8_q8_0");
        let p_mv8_q4_k = get("ink2_mv8_q4_k");
        let p_mv8_q5_k = get("ink2_mv8_q5_k");
        let p_mv4_q6_k = get("ink2_mv4_q6_k");
        let mv1_f32 = get("ink2_mv1_f32");
        let mv1_f16 = get("ink2_mv1_f16");
        let mv1_bf16 = get("ink2_mv1_bf16");
        let p_mv_q6k_vec = get("ink2_mv_q6k_vec");
        let p_mix_par = get("ink2_mix_par");
        let p_ctrl_scale = get("ink2_ctrl_scale");
        let p_ctrl_down_par = get("ink2_ctrl_down_par");
        let p_ctrl_up_par = get("ink2_ctrl_up_par");
        let p_router_proj = get("ink2_router_proj");
        let p_router_sel = get("ink2_router_sel");
        let p_attn_split = get("ink2_attn_split");
        let p_attn_merge = get("ink2_attn_merge");
        let p_mv8_iq3xxs = get("ink2_mv8_iq3_xxs");
        let p_mv8_iq4xs = get("ink2_mv8_iq4_xs");
        let p_gu_iq1_s_r4 = get("ink2_gu16_iq1_s");
        let p_gu_iq2_xxs_r4 = get("ink2_gu16_iq2_xxs");
        let p_gu_iq2_xs_r4 = get("ink2_gu16_iq2_xs");
        let p_gu_iq2_s_r4 = get("ink2_gu16_iq2_s");
        let p_dn_q2_0_r8 = get("ink2_dn16_q2_0");
        let p_dn_nvfp4_r8 = get("ink2_dn16_nvfp4");
        let p_rms_norm = get("ink2_rms_norm");
        let p_rms_norm_v = get("ink2_rms_norm_v");
        let p_q_clip = get("ink2_q_clip");
        let p_k_clip = get("ink2_k_clip");
        let p_r_clip = get("ink2_r_clip");
        let p_conv = get("ink2_conv_apply");
        let p_kv_append = get("ink2_kv_append_f16");
        let p_table = get("ink2_table_build");
        let p_attn = get("ink2_attn_decode");
        let p_mix = get("ink2_mix");
        let p_control = get("ink2_control");
        let p_router = get("ink2_router_topk");
        let p_gu_iq1_s = get("ink2_moe_gate_up_situ_iq1_s");
        let p_gu_iq2_xxs = get("ink2_moe_gate_up_situ_iq2_xxs");
        let p_gu_iq2_xs = get("ink2_moe_gate_up_situ_iq2_xs");
        let p_gu_iq2_s = get("ink2_moe_gate_up_situ_iq2_s");
        let p_dn_q2_0 = get("ink2_moe_down_q2_0");
        let p_dn_nvfp4 = get("ink2_moe_down_nvfp4");
        let p_moe_bucket = get("ink2_moe_bucket");
        let p_mm_f32 = get("ink2_mm_f32");
        let p_mm_f16 = get("ink2_mm_f16");
        let p_mm_bf16 = get("ink2_mm_bf16");
        let p_mm_q8_0 = get("ink2_mm_q8_0");
        let p_mm_q4_k = get("ink2_mm_q4_k");
        let p_mm_q5_k = get("ink2_mm_q5_k");
        let p_mm_q6_k = get("ink2_mm_q6_k");
        let p_mm_iq3_xxs = get("ink2_mm_iq3_xxs");
        let p_rms_norm_rows = get("ink2_rms_norm_rows");
        let p_mma_f32 = get("ink2_mma_f32");
        let p_mma_f16 = get("ink2_mma_f16");
        let p_mma_bf16 = get("ink2_mma_bf16");
        let p_mma_q8_0 = get("ink2_mma_q8_0");
        let p_mma_q4_k = get("ink2_mma_q4_k");
        let p_mma_q5_k = get("ink2_mma_q5_k");
        let p_mma_q6_k = get("ink2_mma_q6_k");
        let p_mma_iq3_xxs = get("ink2_mma_iq3_xxs");
        let p_mu_iq1_s = get("ink2_mu_iq1_s");
        let p_mu_iq2_xxs = get("ink2_mu_iq2_xxs");
        let p_mu_iq2_xs = get("ink2_mu_iq2_xs");
        let p_mu_iq2_s = get("ink2_mu_iq2_s");
        let p_md_q2_0 = get("ink2_md_q2_0");
        let p_md_nvfp4 = get("ink2_md_nvfp4");
        let p_moe_reduce_slots = get("ink2_moe_reduce_slots");
        let p_ge16_iq1_s = get("ink2_ge16_iq1_s");
        let p_ge16_iq2_xxs = get("ink2_ge16_iq2_xxs");
        let p_ge16_iq2_xs = get("ink2_ge16_iq2_xs");
        let p_ge16_iq2_s = get("ink2_ge16_iq2_s");
        let p_gd16_q2_0 = get("ink2_gd16_q2_0");
        let p_gd16_nvfp4 = get("ink2_gd16_nvfp4");
        let p_moe_reduce = get("ink2_moe_reduce");
        let p_logit_softcap = get("ink2_logit_softcap");
        let p_argmax = get("ink2_argmax_greedy");
        let p_add = get("ink2_add");
        let p_copy = get("ink2_copy");
        let p_zero = get("ink2_zero");
        let p_sig_mul = get("ink2_sigmoid_mul");
        Arc::new(Self {
            expand_head: get("ink2_expand_head"),
            prefill: (std::env::var("INK2_BATCH_PREFILL").as_deref() != Ok("0"))
                .then(|| super::prefill::Pipelines::new(get)),
            device,
            queue,
            embed_iq4xs: p_embed,
            matvec_f32: p_mv_f32,
            matvec_bf16: p_mv_bf16,
            matvec_q8_0: p_mv_q8_0,
            matvec_q4_k: p_mv_q4_k,
            matvec_q5_k: p_mv_q5_k,
            matvec_q6_k: p_mv_q6_k,
            matvec_iq3_xxs: p_mv_iq3xxs,
            mv8_f32: p_mv8_f32,
            mv8_f16: p_mv8_f16,
            mv8_bf16: p_mv8_bf16,
            mv8_q8_0: p_mv8_q8_0,
            mv8_q4_k: p_mv8_q4_k,
            mv8_q5_k: p_mv8_q5_k,
            mv4_q6_k: p_mv4_q6_k,
            mv1_f32,
            mv1_f16,
            mv1_bf16,
            mv_q6k_vec: p_mv_q6k_vec,
            mix_par: p_mix_par,
            ctrl_scale: p_ctrl_scale,
            ctrl_down_par: p_ctrl_down_par,
            ctrl_up_par: p_ctrl_up_par,
            router_proj: p_router_proj,
            router_sel: p_router_sel,
            attn_split: p_attn_split,
            attn_merge: p_attn_merge,
            mv8_iq3_xxs: p_mv8_iq3xxs,
            mv8_iq4_xs: p_mv8_iq4xs,
            gu16_iq1_s: p_gu_iq1_s_r4,
            gu16_iq2_xxs: p_gu_iq2_xxs_r4,
            gu16_iq2_xs: p_gu_iq2_xs_r4,
            gu16_iq2_s: p_gu_iq2_s_r4,
            dn16_q2_0: p_dn_q2_0_r8,
            dn16_nvfp4: p_dn_nvfp4_r8,
            rms_norm: p_rms_norm,
            rms_norm_v: p_rms_norm_v,
            q_clip: p_q_clip,
            k_clip: p_k_clip,
            r_clip: p_r_clip,
            conv_apply: p_conv,
            kv_append: p_kv_append,
            table_build: p_table,
            attn_decode: p_attn,
            mix: p_mix,
            control: p_control,
            router_topk: p_router,
            moe_gate_up_iq1_s: p_gu_iq1_s,
            moe_gate_up_iq2_xxs: p_gu_iq2_xxs,
            moe_gate_up_iq2_xs: p_gu_iq2_xs,
            moe_gate_up_iq2_s: p_gu_iq2_s,
            moe_down_q2_0: p_dn_q2_0,
            moe_down_nvfp4: p_dn_nvfp4,
            moe_bucket: p_moe_bucket,
            mm_f32: p_mm_f32,
            mm_f16: p_mm_f16,
            mm_bf16: p_mm_bf16,
            mm_q8_0: p_mm_q8_0,
            mm_q4_k: p_mm_q4_k,
            mm_q5_k: p_mm_q5_k,
            mm_q6_k: p_mm_q6_k,
            mm_iq3_xxs: p_mm_iq3_xxs,
            rms_norm_rows: p_rms_norm_rows,
            mma_f32: p_mma_f32,
            mma_f16: p_mma_f16,
            mma_bf16: p_mma_bf16,
            mma_q8_0: p_mma_q8_0,
            mma_q4_k: p_mma_q4_k,
            mma_q5_k: p_mma_q5_k,
            mma_q6_k: p_mma_q6_k,
            mma_iq3_xxs: p_mma_iq3_xxs,
            mu_iq1_s: p_mu_iq1_s,
            mu_iq2_xxs: p_mu_iq2_xxs,
            mu_iq2_xs: p_mu_iq2_xs,
            mu_iq2_s: p_mu_iq2_s,
            md_q2_0: p_md_q2_0,
            md_nvfp4: p_md_nvfp4,
            moe_reduce_slots: p_moe_reduce_slots,
            ge16_iq1_s: p_ge16_iq1_s,
            ge16_iq2_xxs: p_ge16_iq2_xxs,
            ge16_iq2_xs: p_ge16_iq2_xs,
            ge16_iq2_s: p_ge16_iq2_s,
            gd16_q2_0: p_gd16_q2_0,
            gd16_nvfp4: p_gd16_nvfp4,
            moe_reduce: p_moe_reduce,
            logit_softcap: p_logit_softcap,
            argmax: p_argmax,
            add: p_add,
            copy: p_copy,
            zero: p_zero,
            sigmoid_mul: p_sig_mul,
            dummy_dyn,
            ones_128,
            encoders: AtomicUsize::new(0),
            use_mma: AtomicBool::new(std::env::var("INK2_MMA").map(|v| v == "1").unwrap_or(false)),
            // Measured neutral on Q6_K (AGENTS.md E33): keep the kernel, default off.
            use_vec_mv: AtomicBool::new(std::env::var("INK2_MV_VEC").map(|v| v == "1").unwrap_or(false)),
            use_par_small: AtomicBool::new(std::env::var("INK2_PAR_SMALL").map(|v| v != "0").unwrap_or(true)),
            attn_nwg: AtomicUsize::new(
                // Up to eight groups per head; keep at least 32 rows per group.
                std::env::var("INK2_ATTN_NWG").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).min(8),
            ),
            mv_rpp: AtomicUsize::new(
                std::env::var("INK2_MV_RPP").ok().and_then(|v| v.parse().ok()).unwrap_or(2usize).clamp(1, 8),
            ),
        })
    }

    /// Zero-copy Metal buffer over mmap'd GGUF bytes (falls back to a copy when
    /// the slice is not 16-byte aligned).
    pub fn buffer_from_slice_no_copy(&self, data: &[u8]) -> Buffer {
        if !data.is_empty() && (data.as_ptr() as usize) % 16 == 0 {
            self.device.new_buffer_with_bytes_no_copy(
                data.as_ptr() as *const _,
                data.len() as u64,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        } else {
            self.device.new_buffer_with_data(
                data.as_ptr() as *const _,
                data.len() as u64,
                MTLResourceOptions::StorageModeShared,
            )
        }
    }

    /// Copy bytes into a new shared Metal buffer.
    pub fn buffer_from_slice_parallel(&self, data: &[u8]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            data.len() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    pub fn new_buffer_f32(&self, len: usize) -> Buffer {
        let buf = self
            .device
            .new_buffer((len * 4) as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0, len * 4);
        }
        buf
    }

    pub fn new_buffer_f16(&self, len: usize) -> Buffer {
        let buf = self
            .device
            .new_buffer((len * 2) as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0, len * 2);
        }
        buf
    }

    // ---------------------------------------------------------------------
    // encode helpers

    /// One compute encoder; counted so callers can report dispatch overhead.
    pub fn new_encoder<'a>(&self, cb: &'a CommandBufferRef) -> &'a ComputeCommandEncoderRef {
        self.encoders.fetch_add(1, Ordering::Relaxed);
        cb.new_compute_command_encoder()
    }

    pub fn encoder_count(&self) -> usize {
        self.encoders.load(Ordering::Relaxed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_matvec(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &GpuW,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
    ) {
        // A wide tile only launches 3-4 SIMD groups for sink and conv
        // projections. Keep those parallel, and reuse inputs on large matrices.
        let vector = w.ty == ggml_type::Q6_K && self.use_vec_mv.load(Ordering::Relaxed);
        let (pipe, rpp) = match w.ty {
            ggml_type::F32 if w.rows <= 64 => (&self.mv1_f32, 1),
            ggml_type::F16 if w.rows <= 64 => (&self.mv1_f16, 1),
            ggml_type::BF16 if w.rows <= 64 => (&self.mv1_bf16, 1),
            ggml_type::F32 => (&self.mv8_f32, 8),
            ggml_type::F16 => (&self.mv8_f16, 8),
            ggml_type::BF16 => (&self.mv8_bf16, 8),
            ggml_type::Q8_0 => (&self.mv8_q8_0, 8),
            ggml_type::Q4_K => (&self.mv8_q4_k, 8),
            ggml_type::Q5_K => (&self.mv8_q5_k, 8),
            ggml_type::Q6_K if vector => (&self.mv_q6k_vec, self.mv_rpp.load(Ordering::Relaxed) as u32),
            ggml_type::Q6_K => (&self.mv4_q6_k, 4),
            ggml_type::IQ3_XXS => (&self.mv8_iq3_xxs, 8),
            ggml_type::IQ4_XS => (&self.mv8_iq4_xs, 8),
            other => panic!("ink2 matvec: unsupported weight type {}", other),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&w.buf), 0);
        enc.set_buffer(1, Some(x), x_off);
        enc.set_buffer(2, Some(y), 0);
        let in_dim = w.in_dim as u32;
        let n_rows = w.rows as u32;
        enc.set_bytes(3, 4, &in_dim as *const u32 as *const _);
        enc.set_bytes(4, 4, &n_rows as *const u32 as *const _);
        if vector {
            enc.set_bytes(5, 4, &rpp as *const u32 as *const _);
        }
        let tg = MTLSize {
            width: n_rows.div_ceil(rpp).into(),
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Tiled dense GEMM: y[t][row] = dot(W[row], x[t]) for a tile of tokens.
    /// Falls back to the row-batched matvec when n_tokens == 1.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mul_mm(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &GpuW,
        x: &Buffer,
        y: &Buffer,
        n_tok: u32,
    ) {
        let mma = self.use_mma.load(std::sync::atomic::Ordering::Relaxed) && n_tok >= 4;
        let pipe = match (w.ty, mma) {
            (ggml_type::F32, false) => &self.mm_f32,
            (ggml_type::F16, false) => &self.mm_f16,
            (ggml_type::BF16, false) => &self.mm_bf16,
            (ggml_type::Q8_0, false) => &self.mm_q8_0,
            (ggml_type::Q4_K, false) => &self.mm_q4_k,
            (ggml_type::Q5_K, false) => &self.mm_q5_k,
            (ggml_type::Q6_K, false) => &self.mm_q6_k,
            (ggml_type::IQ3_XXS, false) => &self.mm_iq3_xxs,
            (ggml_type::F32, true) => &self.mma_f32,
            (ggml_type::F16, true) => &self.mma_f16,
            (ggml_type::BF16, true) => &self.mma_bf16,
            (ggml_type::Q8_0, true) => &self.mma_q8_0,
            (ggml_type::Q4_K, true) => &self.mma_q4_k,
            (ggml_type::Q5_K, true) => &self.mma_q5_k,
            (ggml_type::Q6_K, true) => &self.mma_q6_k,
            (ggml_type::IQ3_XXS, true) => &self.mma_iq3_xxs,
            (other, _) => panic!("ink2 mul_mm: unsupported weight type {}", other),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&w.buf), 0);
        enc.set_buffer(1, Some(x), 0);
        enc.set_buffer(2, Some(y), 0);
        let k = w.in_dim as u32;
        let rows = w.rows as u32;
        enc.set_bytes(3, 4, &k as *const u32 as *const _);
        enc.set_bytes(4, 4, &rows as *const u32 as *const _);
        enc.set_bytes(5, 4, &n_tok as *const u32 as *const _);
        let (row_tile, tok_tile) = if mma { (64u64, 32u64) } else { (8u64, 8u64) };
        let tg = MTLSize {
            width: (w.rows as u64 + row_tile - 1) / row_tile,
            height: (n_tok as u64 + tok_tile - 1) / tok_tile,
            depth: 1,
        };
        let th = MTLSize { width: 128, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_embed(
        &self,
        enc: &ComputeCommandEncoderRef,
        token: u32,
        embd: &GpuW,
        tok_norm: &Buffer,
        out: &Buffer,
        out_off: u64,
    ) {
        self.encode_embed_rows(enc, &[token], embd, tok_norm, out, out_off);
    }

    pub(super) fn encode_embed_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        tokens: &[u32],
        embd: &GpuW,
        tok_norm: &Buffer,
        out: &Buffer,
        out_off: u64,
    ) {
        enc.set_compute_pipeline_state(&self.embed_iq4xs);
        enc.set_bytes(0, std::mem::size_of_val(tokens) as u64, tokens.as_ptr().cast());
        enc.set_buffer(1, Some(&embd.buf), 0);
        enc.set_buffer(2, Some(tok_norm), 0);
        enc.set_buffer(3, Some(out), out_off);
        let tg = MTLSize { width: tokens.len() as u64, height: 1, depth: 1 };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rms_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_off: u64,
        wgt: &Buffer,
        out: &Buffer,
        out_off: u64,
        n: u32,
        eps: f32,
    ) {
                enc.set_compute_pipeline_state(&self.rms_norm);
        enc.set_buffer(0, Some(x), x_off);
        enc.set_buffer(1, Some(wgt), 0);
        enc.set_buffer(2, Some(out), out_off);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        enc.set_bytes(4, 4, &eps as *const f32 as *const _);
        let tg = MTLSize { width: 1, height: 1, depth: 1 };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Row-batched rms norm: `n_rows` rows of `n` values each, `stride` apart.
    pub fn encode_rms_norm_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        wgt: &Buffer,
        out: &Buffer,
        n_rows: u32,
        n: u32,
        eps: f32,
        stride: u32,
        in_off: u32,
        out_stride: u32,
    ) {
        enc.set_compute_pipeline_state(&self.rms_norm_rows);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(wgt), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        enc.set_bytes(4, 4, &eps as *const f32 as *const _);
        enc.set_bytes(5, 4, &stride as *const u32 as *const _);
        enc.set_bytes(6, 4, &in_off as *const u32 as *const _);
        enc.set_bytes(7, 4, &out_stride as *const u32 as *const _);
        let tg = MTLSize { width: n_rows as u64, height: 1, depth: 1 };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_rms_norm_v(&self, enc: &ComputeCommandEncoderRef, v: &Buffer, v_off: u64, out: &Buffer, eps: f32) {
                enc.set_compute_pipeline_state(&self.rms_norm_v);
        enc.set_buffer(0, Some(v), v_off);
        enc.set_buffer(1, Some(out), 0);
        enc.set_bytes(2, 4, &eps as *const f32 as *const _);
        let tg = MTLSize { width: 8, height: 1, depth: 1 };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_q_clip(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &Buffer,
        q_off: u64,
        qc: &Buffer,
        tau: f32,
        out: &Buffer,
    ) {
                enc.set_compute_pipeline_state(&self.q_clip);
        enc.set_buffer(0, Some(q), q_off);
        enc.set_buffer(1, Some(qc), 0);
        enc.set_bytes(2, 4, &tau as *const f32 as *const _);
        enc.set_buffer(3, Some(out), 0);
        let tg = MTLSize { width: 24, height: 1, depth: 1 };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_k_clip(&self, enc: &ComputeCommandEncoderRef, k: &Buffer, k_off: u64, out: &Buffer) {
                enc.set_compute_pipeline_state(&self.k_clip);
        enc.set_buffer(0, Some(k), k_off);
        enc.set_buffer(1, Some(out), 0);
        let tg = MTLSize { width: 8, height: 1, depth: 1 };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_r_clip(
        &self,
        enc: &ComputeCommandEncoderRef,
        r: &Buffer,
        r_off: u64,
        rc: &Buffer,
        tau: f32,
        out: &Buffer,
    ) {
                enc.set_compute_pipeline_state(&self.r_clip);
        enc.set_buffer(0, Some(r), r_off);
        enc.set_buffer(1, Some(rc), 0);
        enc.set_bytes(2, 4, &tau as *const f32 as *const _);
        enc.set_buffer(3, Some(out), 0);
        let tg = MTLSize { width: 24, height: 1, depth: 1 };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Short conv + state update. `n_heads > 0` adds the dynamic per-head taps.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_conv(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_off: u64,
        wc: &Buffer,
        dyn_taps: Option<(&Buffer, usize)>,
        state: &Buffer,
        out: &Buffer,
        ch: usize,
        ch_offset: usize,
        out_scale: f32,
    ) {
                enc.set_compute_pipeline_state(&self.conv_apply);
        enc.set_buffer(0, Some(x), x_off);
        enc.set_buffer(1, Some(wc), 0);
        let (dyn_buf, n_heads) = match dyn_taps {
            Some((b, nh)) => (b, nh),
            None => (&self.dummy_dyn, 0usize),
        };
        enc.set_buffer(2, Some(dyn_buf), 0);
        enc.set_buffer(3, Some(state), 0);
        enc.set_buffer(4, Some(out), 0);
        let ch32 = ch as u32;
        let off32 = ch_offset as u32;
        let nh32 = n_heads as u32;
        enc.set_bytes(5, 4, &ch32 as *const u32 as *const _);
        enc.set_bytes(6, 4, &off32 as *const u32 as *const _);
        enc.set_bytes(7, 4, &nh32 as *const u32 as *const _);
        enc.set_bytes(8, 4, &out_scale as *const f32 as *const _);
        let tg = MTLSize {
            width: (ch as u64 + 31) / 32,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_append(
        &self,
        enc: &ComputeCommandEncoderRef,
        k_cache: &Buffer,
        v_cache: &Buffer,
        k: &Buffer,
        v: &Buffer,
        pos: u32,
        cap: u32,
        use_ring: bool,
    ) {
                enc.set_compute_pipeline_state(&self.kv_append);
        enc.set_buffer(0, Some(k_cache), 0);
        enc.set_buffer(1, Some(v_cache), 0);
        enc.set_buffer(2, Some(k), 0);
        enc.set_buffer(3, Some(v), 0);
        let u = use_ring as u32;
        enc.set_bytes(4, 4, &pos as *const u32 as *const _);
        enc.set_bytes(5, 4, &cap as *const u32 as *const _);
        enc.set_bytes(6, 4, &u as *const u32 as *const _);
        let tg = MTLSize { width: 8, height: 1, depth: 1 };
        let th = MTLSize { width: 128, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_table_build(
        &self,
        enc: &ComputeCommandEncoderRef,
        rel_bias: &Buffer,
        r: &Buffer,
        r_off: u64,
        sinks: &Buffer,
        sinks_off: u64,
        table: &Buffer,
    ) {
                enc.set_compute_pipeline_state(&self.table_build);
        enc.set_buffer(0, Some(rel_bias), 0);
        enc.set_buffer(1, Some(r), r_off);
        enc.set_buffer(2, Some(sinks), sinks_off);
        enc.set_buffer(3, Some(table), 0);
        let tg = MTLSize { width: 24, height: 1, depth: 1 };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub(super) fn decode_groups(&self, n_pos: u32) -> u32 {
        let nwg = self.attn_nwg.load(Ordering::Relaxed) as u32;
        if n_pos > 128 { nwg.min(n_pos / 32).max(1) } else { 1 }
    }

    /// Split-KV decode attention: `nwg` position groups per head, then a merge.
    /// Falls back to the single-pass kernel for short ranges (see `attn_nwg`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attn_split(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &Buffer,
        q_off: u64,
        k_cache: &Buffer,
        v_cache: &Buffer,
        table: &Buffer,
        out: &Buffer,
        scratch: &Buffer,
        pos: u32,
        cap: u32,
        window: u32,
        nwg: u32,
        fp32_cache: bool,
    ) {
        let pipeline = if fp32_cache {
            &self.prefill.as_ref().unwrap().attention_split
        } else {
            &self.attn_split
        };
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(q), q_off);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(3, Some(table), 0);
        enc.set_buffer(4, Some(scratch), 0);
        enc.set_bytes(5, 4, &pos as *const u32 as *const _);
        enc.set_bytes(6, 4, &cap as *const u32 as *const _);
        enc.set_bytes(7, 4, &window as *const u32 as *const _);
        enc.set_bytes(8, 4, &nwg as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: 24, height: nwg as u64, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        enc.set_compute_pipeline_state(&self.attn_merge);
        enc.set_buffer(0, Some(scratch), 0);
        enc.set_buffer(1, Some(out), 0);
        enc.set_bytes(2, 4, &nwg as *const u32 as *const _);
        enc.set_bytes(3, 4, &pos as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: 24, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_attn(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &Buffer,
        q_off: u64,
        k_cache: &Buffer,
        v_cache: &Buffer,
        table: &Buffer,
        out: &Buffer,
        pos: u32,
        cap: u32,
        window: u32,
    ) {
                enc.set_compute_pipeline_state(&self.attn_decode);
        enc.set_buffer(0, Some(q), q_off);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(3, Some(table), 0);
        enc.set_buffer(4, Some(out), 0);
        let cap32 = cap;
        enc.set_bytes(5, 4, &pos as *const u32 as *const _);
        enc.set_bytes(6, 4, &cap32 as *const u32 as *const _);
        enc.set_bytes(7, 4, &window as *const u32 as *const _);
        let tg = MTLSize { width: 24, height: 1, depth: 1 };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_mix(
        &self,
        enc: &ComputeCommandEncoderRef,
        blocks: &Buffer,
        blocks_off: u64,
        n_blocks: u32,
        cur: &Buffer,
        cur_off: u64,
        queries: &Buffer,
        out: &Buffer,
        nq: u32,
        n_tokens: u32,
        stride_blocks: u32,
        stride_cur: u32,
    ) {
                let par = self.use_par_small.load(std::sync::atomic::Ordering::Relaxed);
        enc.set_compute_pipeline_state(if par { &self.mix_par } else { &self.mix });
        enc.set_buffer(0, Some(blocks), blocks_off);
        enc.set_bytes(1, 4, &n_blocks as *const u32 as *const _);
        enc.set_buffer(2, Some(cur), cur_off);
        enc.set_buffer(3, Some(queries), 0);
        enc.set_buffer(4, Some(out), 0);
        enc.set_bytes(5, 4, &nq as *const u32 as *const _);
        enc.set_bytes(6, 4, &stride_blocks as *const u32 as *const _);
        enc.set_bytes(7, 4, &stride_cur as *const u32 as *const _);
        let tg = MTLSize {
            width: nq as u64,
            height: n_tokens as u64,
            depth: 1,
        };
        let th = MTLSize { width: if par { 256 } else { 32 }, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_control(
        &self,
        enc: &ComputeCommandEncoderRef,
        cur: &Buffer,
        cur_off: u64,
        msg: &Buffer,
        msg_off: u64,
        down: &Buffer,
        gain: &Buffer,
        forget: &Buffer,
        out: &Buffer,
    ) {
                enc.set_compute_pipeline_state(&self.control);
        enc.set_buffer(0, Some(cur), cur_off);
        enc.set_buffer(1, Some(msg), msg_off);
        enc.set_buffer(2, Some(down), 0);
        enc.set_buffer(3, Some(gain), 0);
        enc.set_buffer(4, Some(forget), 0);
        enc.set_buffer(5, Some(out), 0);
        let tg = MTLSize { width: 1, height: 1, depth: 1 };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Three-dispatch parallel control gate (see ink2_ctrl_* in the shader).
    /// Bit-compatible with `encode_control` up to f32 reassociation.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_control_par(
        &self,
        enc: &ComputeCommandEncoderRef,
        cur: &Buffer,
        cur_off: u64,
        msg: &Buffer,
        msg_off: u64,
        down: &Buffer,
        gain: &Buffer,
        forget: &Buffer,
        out: &Buffer,
        ginv: &Buffer,
        h: &Buffer,
    ) {
        enc.set_compute_pipeline_state(&self.ctrl_scale);
        enc.set_buffer(0, Some(cur), cur_off);
        enc.set_buffer(1, Some(msg), msg_off);
        enc.set_buffer(2, Some(ginv), 0);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );

        enc.set_compute_pipeline_state(&self.ctrl_down_par);
        enc.set_buffer(0, Some(cur), cur_off);
        enc.set_buffer(1, Some(msg), msg_off);
        enc.set_buffer(2, Some(down), 0);
        enc.set_buffer(3, Some(ginv), 0);
        enc.set_buffer(4, Some(h), 0);
        enc.dispatch_thread_groups(
            MTLSize { width: 64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );

        enc.set_compute_pipeline_state(&self.ctrl_up_par);
        enc.set_buffer(0, Some(cur), cur_off);
        enc.set_buffer(1, Some(msg), msg_off);
        enc.set_buffer(2, Some(h), 0);
        enc.set_buffer(3, Some(gain), 0);
        enc.set_buffer(4, Some(forget), 0);
        enc.set_buffer(5, Some(out), 0);
        enc.dispatch_thread_groups(
            MTLSize { width: (2304u64 + 31) / 32, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_router(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_off: u64,
        gate_w: &Buffer,
        bias: &Buffer,
        ids: &Buffer,
        ids_off: u64,
        wts: &Buffer,
        wts_off: u64,
        w_scale: f32,
        sig: &Buffer,
    ) {
        if self.use_par_small.load(std::sync::atomic::Ordering::Relaxed) {
            enc.set_compute_pipeline_state(&self.router_proj);
            enc.set_buffer(0, Some(x), x_off);
            enc.set_buffer(1, Some(gate_w), 0);
            enc.set_buffer(2, Some(bias), 0);
            enc.set_buffer(3, Some(sig), 0);
            enc.dispatch_thread_groups(
                MTLSize { width: 128, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.set_compute_pipeline_state(&self.router_sel);
            enc.set_buffer(0, Some(sig), 0);
            enc.set_buffer(1, Some(bias), 0);
            enc.set_buffer(2, Some(ids), ids_off);
            enc.set_buffer(3, Some(wts), wts_off);
            enc.set_bytes(4, 4, &w_scale as *const f32 as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            return;
        }
        enc.set_compute_pipeline_state(&self.router_topk);
        enc.set_buffer(0, Some(x), x_off);
        enc.set_buffer(1, Some(gate_w), 0);
        enc.set_buffer(2, Some(bias), 0);
        enc.set_buffer(3, Some(ids), ids_off);
        enc.set_buffer(4, Some(wts), wts_off);
        enc.set_bytes(5, 4, &w_scale as *const f32 as *const _);
        let tg = MTLSize { width: 1, height: 1, depth: 1 };
        let th = MTLSize { width: 128, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Expert gate∥up with fused SiTU. `gate_up.ty` picks the kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gate_up(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate_up: &GpuW,
        x: &Buffer,
        ids: &Buffer,
        scales: &Buffer,
        h: &Buffer,
        experts: u32,
    ) {
                let pipe = match gate_up.ty {
            ggml_type::IQ1_S => &self.gu16_iq1_s,
            ggml_type::IQ2_XXS => &self.gu16_iq2_xxs,
            ggml_type::IQ2_XS => &self.gu16_iq2_xs,
            ggml_type::IQ2_S => &self.gu16_iq2_s,
            other => panic!("ink2 moe gate_up: unsupported type {}", other),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&gate_up.buf), 0);
        enc.set_buffer(1, Some(x), 0);
        enc.set_buffer(2, Some(ids), 0);
        enc.set_buffer(3, Some(scales), 0);
        enc.set_buffer(4, Some(h), 0);
        // Four gate/up pairs per SIMD group (eight accumulators).
        let tg = MTLSize {
            width: experts as u64 * 1152 / 4,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_down(
        &self,
        enc: &ComputeCommandEncoderRef,
        down: &GpuW,
        h: &Buffer,
        ids: &Buffer,
        scales: &Buffer,
        out: &Buffer,
        experts: u32,
    ) {
                let pipe = match down.ty {
            ggml_type::Q2_0 => &self.dn16_q2_0,
            ggml_type::NVFP4 => &self.dn16_nvfp4,
            other => panic!("ink2 moe down: unsupported type {}", other),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&down.buf), 0);
        enc.set_buffer(1, Some(h), 0);
        enc.set_buffer(2, Some(ids), 0);
        enc.set_buffer(3, Some(scales), 0);
        enc.set_buffer(4, Some(out), 0);
        let tg = MTLSize {
            width: experts as u64 * 2304 / 8,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 32, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Build per-expert token buckets from the routing table (on the GPU).
    pub fn encode_moe_bucket(
        &self,
        enc: &ComputeCommandEncoderRef,
        ids: &Buffer,
        n_tokens: u32,
        bucket_ids: &Buffer,
        bucket_n: &Buffer,
        max_t: u32,
    ) {
        enc.set_compute_pipeline_state(&self.moe_bucket);
        enc.set_buffer(0, Some(ids), 0);
        enc.set_bytes(1, 4, &n_tokens as *const u32 as *const _);
        enc.set_buffer(2, Some(bucket_ids), 0);
        enc.set_buffer(3, Some(bucket_n), 0);
        enc.set_bytes(4, 4, &max_t as *const u32 as *const _);
        let tg = MTLSize { width: 128, height: 1, depth: 1 };
        let th = MTLSize { width: 1, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Grouped gate//up+SiTU GEMM over the per-expert token buckets.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gemm_up(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate_up: &GpuW,
        x: &Buffer,
        bucket_ids: &Buffer,
        bucket_n: &Buffer,
        scales: &Buffer,
        h: &Buffer,
    ) {
        let mma = self.use_mma.load(std::sync::atomic::Ordering::Relaxed);
        let pipe = match (gate_up.ty, mma) {
            (ggml_type::IQ1_S, false) => &self.ge16_iq1_s,
            (ggml_type::IQ2_XXS, false) => &self.ge16_iq2_xxs,
            (ggml_type::IQ2_XS, false) => &self.ge16_iq2_xs,
            (ggml_type::IQ2_S, false) => &self.ge16_iq2_s,
            (ggml_type::IQ1_S, true) => &self.mu_iq1_s,
            (ggml_type::IQ2_XXS, true) => &self.mu_iq2_xxs,
            (ggml_type::IQ2_XS, true) => &self.mu_iq2_xs,
            (ggml_type::IQ2_S, true) => &self.mu_iq2_s,
            (other, _) => panic!("ink2 moe gemm up: unsupported type {}", other),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&gate_up.buf), 0);
        enc.set_buffer(1, Some(x), 0);
        enc.set_buffer(2, Some(bucket_ids), 0);
        enc.set_buffer(3, Some(bucket_n), 0);
        enc.set_buffer(4, Some(scales), 0);
        enc.set_buffer(5, Some(h), 0);
        // mma: one threadgroup per (expert, 32 fused gate|up rows); scalar: one
        // threadgroup per (expert, 8 rows)
        let tg = if mma {
            MTLSize { width: (gate_up.rows as u64 / 2 + 31) / 32, height: 128, depth: 1 }
        } else {
            MTLSize { width: 128 * ((1152u64 + 7) / 8), height: 1, depth: 1 }
        };
        let th = MTLSize { width: 128, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Grouped down projection GEMM over the per-expert token buckets.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gemm_down(
        &self,
        enc: &ComputeCommandEncoderRef,
        down: &GpuW,
        h: &Buffer,
        bucket_ids: &Buffer,
        bucket_n: &Buffer,
        scales: &Buffer,
        out: &Buffer,
    ) {
        let mma = self.use_mma.load(std::sync::atomic::Ordering::Relaxed);
        let pipe = match (down.ty, mma) {
            (ggml_type::Q2_0, false) => &self.gd16_q2_0,
            (ggml_type::NVFP4, false) => &self.gd16_nvfp4,
            (ggml_type::Q2_0, true) => &self.md_q2_0,
            (ggml_type::NVFP4, true) => &self.md_nvfp4,
            (other, _) => panic!("ink2 moe gemm down: unsupported type {}", other),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&down.buf), 0);
        enc.set_buffer(1, Some(h), 0);
        enc.set_buffer(2, Some(bucket_ids), 0);
        enc.set_buffer(3, Some(bucket_n), 0);
        enc.set_buffer(4, Some(scales), 0);
        enc.set_buffer(5, Some(out), 0);
        let tg = if mma {
            MTLSize { width: (down.rows as u64 + 63) / 64, height: 128, depth: 1 }
        } else {
            MTLSize { width: 128 * ((2304u64 + 7) / 8), height: 1, depth: 1 }
        };
        let th = MTLSize { width: 128, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    /// Reduce the grouped GEMM's per-(token, slot) outputs with the routing weights.
    pub fn encode_moe_reduce_slots(
        &self,
        enc: &ComputeCommandEncoderRef,
        per_slot: &Buffer,
        wts: &Buffer,
        out: &Buffer,
        n_tokens: u32,
    ) {
        let n = n_tokens * 2304;
        enc.set_compute_pipeline_state(&self.moe_reduce_slots);
        enc.set_buffer(0, Some(per_slot), 0);
        enc.set_buffer(1, Some(wts), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n_tokens as *const u32 as *const _);
        let tg = MTLSize { width: (n as u64 + 255) / 256, height: 1, depth: 1 };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_moe_reduce(
        &self,
        enc: &ComputeCommandEncoderRef,
        per_expert: &Buffer,
        wts: &Buffer,
        out: &Buffer,
        n: u32,
        experts: u32,
    ) {
                enc.set_compute_pipeline_state(&self.moe_reduce);
        enc.set_buffer(0, Some(per_expert), 0);
        enc.set_buffer(1, Some(wts), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        enc.set_bytes(4, 4, &experts as *const u32 as *const _);
        let tg = MTLSize {
            width: (n as u64 + 255) / 256,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_logit_softcap(
        &self,
        enc: &ComputeCommandEncoderRef,
        logits: &Buffer,
        n: u32,
        cap: f32,
    ) {
        enc.set_compute_pipeline_state(&self.logit_softcap);
        enc.set_buffer(0, Some(logits), 0);
        enc.set_bytes(1, 4, &n as *const u32 as *const _);
        enc.set_bytes(2, 4, &cap as *const f32 as *const _);
        let tg = MTLSize { width: (n as u64 + 255) / 256, height: 1, depth: 1 };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_argmax(&self, enc: &ComputeCommandEncoderRef, logits: &Buffer, out: &Buffer, n: u32) {
        self.encode_argmax_at(enc, logits, 0, out, 0, n)
    }

    pub(super) fn encode_argmax_at(&self, enc: &ComputeCommandEncoderRef,
        logits: &Buffer, logits_off: u64, out: &Buffer, out_off: u64, n: u32) {
        enc.set_compute_pipeline_state(&self.argmax);
        enc.set_buffer(0, Some(logits), logits_off);
        enc.set_buffer(1, Some(out), out_off);
        enc.set_bytes(2, 4, &n as *const u32 as *const _);
        let tg = MTLSize { width: 1, height: 1, depth: 1 };
        let th = MTLSize { width: 512, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_add(&self, enc: &ComputeCommandEncoderRef, a: &Buffer, b: &Buffer, out: &Buffer, n: u32) {
        self.encode_add_at(enc, a, 0, b, 0, out, 0, n)
    }

    /// `encode_add` with byte offsets into a, b and out.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_add_at(
        &self,
        enc: &ComputeCommandEncoderRef,
        a: &Buffer,
        a_off: u64,
        b: &Buffer,
        b_off: u64,
        out: &Buffer,
        out_off: u64,
        n: u32,
    ) {
        enc.set_compute_pipeline_state(&self.add);
        enc.set_buffer(0, Some(a), a_off);
        enc.set_buffer(1, Some(b), b_off);
        enc.set_buffer(2, Some(out), out_off);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        let tg = MTLSize {
            width: (n as u64 + 255) / 256,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_copy(
        &self,
        enc: &ComputeCommandEncoderRef,
        src: &Buffer,
        src_off: u64,
        dst: &Buffer,
        dst_off: u64,
        n: u32,
    ) {
                enc.set_compute_pipeline_state(&self.copy);
        enc.set_buffer(0, Some(src), src_off);
        enc.set_buffer(1, Some(dst), dst_off);
        enc.set_bytes(2, 4, &n as *const u32 as *const _);
        let tg = MTLSize {
            width: (n as u64 + 255) / 256,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_zero(&self, enc: &ComputeCommandEncoderRef, buf: &Buffer, n: u32) {
                enc.set_compute_pipeline_state(&self.zero);
        enc.set_buffer(0, Some(buf), 0);
        enc.set_bytes(1, 4, &n as *const u32 as *const _);
        let tg = MTLSize {
            width: (n as u64 + 255) / 256,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }

    pub fn encode_sigmoid_mul(
        &self,
        enc: &ComputeCommandEncoderRef,
        a: &Buffer,
        gate: &Buffer,
        out: &Buffer,
        n: u32,
    ) {
                enc.set_compute_pipeline_state(&self.sigmoid_mul);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(gate), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const _);
        let tg = MTLSize {
            width: (n as u64 + 255) / 256,
            height: 1,
            depth: 1,
        };
        let th = MTLSize { width: 256, height: 1, depth: 1 };
        enc.dispatch_thread_groups(tg, th);
    }
}
