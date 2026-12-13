//! Batched Inkling forward. All token rows of each layer visit run together;
//! logical cache slots and physical weights are shared with the decode path.

use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLSize};

use crate::gguf::ggml_type;

use super::forward::CHUNK;
use super::metal_ctx::InkMetal;
use super::model::{Inkling2GpuModel, LoopCtrl};

const EMBED: u32 = 2304;
const QUERY: u32 = 3072;
const KV: u32 = 1024;
const EXPERTS: u32 = 128;
const TOP_K: u32 = 8;
const FF: u32 = 1152;

pub(super) struct Pipelines {
    map: ComputePipelineState,
    conv: ComputePipelineState,
    clip: ComputePipelineState,
    attention: ComputePipelineState,
    gqa: ComputePipelineState,
    pub(super) attention_split: ComputePipelineState,
    commit_kv: ComputePipelineState,
    residual: ComputePipelineState,
    bank: ComputePipelineState,
    control_input: ComputePipelineState,
    control_output: ComputePipelineState,
    router: ComputePipelineState,
    dense: [ComputePipelineState; 8],
    expert_up: [ComputePipelineState; 4],
    expert_down: [ComputePipelineState; 2],
}

impl Pipelines {
    pub(super) fn new(get: impl Fn(&str) -> ComputePipelineState) -> Self {
        Self {
            map: get("ink2_prefill_map"),
            conv: get("ink2_prefill_conv"),
            clip: get("ink2_prefill_clip"),
            attention: get("ink2_prefill_attn"),
            gqa: get("ink2_prefill_gqa"),
            attention_split: get("ink2_attn_split_f32"),
            commit_kv: get("ink2_prefill_commit_kv"),
            residual: get("ink2_prefill_residual"),
            bank: get("ink2_prefill_bank"),
            control_input: get("ink2_prefill_control_input"),
            control_output: get("ink2_prefill_control_output"),
            router: get("ink2_prefill_router"),
            dense: [
                "f32", "f16", "bf16", "q8_0", "q4_k", "q5_k", "q6_k", "iq3_xxs",
            ]
            .map(|ty| get(&format!("ink2_prefill_mm_{ty}"))),
            expert_up: ["iq1_s", "iq2_xxs", "iq2_xs", "iq2_s"]
                .map(|ty| get(&format!("ink2_prefill_up_{ty}"))),
            expert_down: ["q2_0", "nvfp4"].map(|ty| get(&format!("ink2_prefill_down_{ty}"))),
        }
    }
}

pub(super) struct Scratch {
    msg: Buffer,
    joined: Buffer,
    rank: Buffer,
    gain: Buffer,
    forget: Buffer,
    ffn: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    k_taps: Buffer,
    v_taps: Buffer,
    staged_k: Buffer,
    staged_v: Buffer,
    bias: Buffer,
    attn: Buffer,
    gate: Buffer,
    proj: Buffer,
    post_conv: Buffer,
    scores: Buffer,
    entries: Buffer,
    tiles: Buffer,
}

fn tile_bound(tokens: u32) -> u32 {
    let entries = tokens * TOP_K;
    entries.min(entries.div_ceil(32) + EXPERTS.min(entries) - 1)
}

impl Scratch {
    pub(super) fn new(metal: &InkMetal) -> Self {
        let rows = |width| metal.new_buffer_f32(CHUNK * width as usize);
        Self {
            msg: rows(4 * EMBED),
            joined: rows(2 * EMBED),
            rank: rows(64),
            gain: rows(EMBED),
            forget: rows(EMBED),
            ffn: rows(EMBED),
            k_conv: rows(KV),
            v_conv: rows(KV),
            k_taps: rows(32),
            v_taps: rows(32),
            staged_k: metal.new_buffer_f32(CHUNK * KV as usize),
            staged_v: metal.new_buffer_f32(CHUNK * KV as usize),
            bias: rows(24 * 1025),
            attn: rows(QUERY),
            gate: rows(QUERY),
            proj: rows(EMBED),
            post_conv: rows(EMBED),
            scores: rows(EXPERTS),
            entries: rows(TOP_K), // u32
            tiles: metal.new_buffer_f32((1 + 3 * tile_bound(CHUNK as u32)) as usize),
        }
    }
}

// These kernels bind buffers first, then 32-bit constants. Float constants
// use to_bits() so the encoder copies the same four bytes as an f32 binding.
fn dispatch(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: &[&Buffer],
    constants: &[u32],
    grid: (u32, u32),
    threads: u64,
) {
    enc.set_compute_pipeline_state(pipeline);
    for (i, buffer) in buffers.iter().enumerate() {
        enc.set_buffer(i as u64, Some(buffer), 0);
    }
    for (i, value) in constants.iter().enumerate() {
        enc.set_bytes(
            (buffers.len() + i) as u64,
            4,
            value as *const u32 as *const _,
        );
    }
    enc.dispatch_thread_groups(
        MTLSize {
            width: grid.0.into(),
            height: grid.1.into(),
            depth: 1,
        },
        MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
}

struct LayerBatch<'a> {
    enc: &'a ComputeCommandEncoderRef,
    metal: &'a InkMetal,
    pipes: &'a Pipelines,
    scratch: &'a Scratch,
    n: u32,
}

impl LayerBatch<'_> {
    fn matmul(&self, w: &Buffer, ty: u32, k: u32, rows: u32, x: &Buffer, y: &Buffer) {
        let index = match ty {
            ggml_type::F32 => 0,
            ggml_type::F16 => 1,
            ggml_type::BF16 => 2,
            ggml_type::Q8_0 => 3,
            ggml_type::Q4_K => 4,
            ggml_type::Q5_K => 5,
            ggml_type::Q6_K => 6,
            ggml_type::IQ3_XXS => 7,
            _ => panic!("unsupported Inkling prefill projection type {ty}"),
        };
        dispatch(
            self.enc,
            &self.pipes.dense[index],
            &[w, x, y],
            &[k, rows, self.n],
            (rows.div_ceil(64), self.n.div_ceil(32)),
            128,
        );
    }

    fn control(
        &self,
        ctrl: &LoopCtrl,
        x: &Buffer,
        stride: u32,
        offset: u32,
        channel: u32,
        out: &Buffer,
    ) {
        let s = self.scratch;
        // The current row may be one of three attention query rows.
        self.enc
            .set_compute_pipeline_state(&self.pipes.control_input);
        self.enc.set_buffer(0, Some(x), u64::from(offset) * 4);
        self.enc.set_buffer(1, Some(&s.msg), 0);
        self.enc.set_buffer(2, Some(&s.joined), 0);
        self.enc.set_bytes(3, 4, &stride as *const u32 as *const _);
        self.enc.set_bytes(4, 4, &channel as *const u32 as *const _);
        self.enc.dispatch_thread_groups(
            MTLSize {
                width: self.n.into(),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        self.matmul(
            &ctrl.down,
            ggml_type::F32,
            2 * EMBED,
            64,
            &s.joined,
            &s.rank,
        );
        self.matmul(&ctrl.gain, ggml_type::F32, 64, EMBED, &s.rank, &s.gain);
        self.matmul(&ctrl.forget, ggml_type::F32, 64, EMBED, &s.rank, &s.forget);
        dispatch(
            self.enc,
            &self.pipes.control_output,
            &[x, &s.msg, &s.gain, &s.forget, out],
            &[stride, channel, offset],
            (EMBED.div_ceil(128), self.n),
            128,
        );
    }

    fn conv(
        &self,
        x: &Buffer,
        weight: &Buffer,
        taps: Option<&Buffer>,
        state: &Buffer,
        out: &Buffer,
        channels: u32,
        offset: u32,
    ) {
        let (dyn_taps, heads, scale) = match taps {
            Some(taps) => (taps, 8, 1.0f32 / 3.0),
            None => (&self.metal.dummy_dyn, 0, 1.0f32 / 5.0f32.sqrt()),
        };
        let buffers = [x, weight, dyn_taps, state, out];
        for commit in [0, 1] {
            let height = if commit == 0 { self.n } else { 1 };
            dispatch(
                self.enc,
                &self.pipes.conv,
                &buffers,
                &[channels, offset, heads, scale.to_bits(), self.n, commit],
                (channels.div_ceil(128), height),
                128,
            );
        }
    }
}

pub(super) fn save_bank(enc: &ComputeCommandEncoderRef, m: &Inkling2GpuModel, n: usize) {
    let pipe = &m.metal.prefill.as_ref().unwrap().bank;
    dispatch(
        enc,
        pipe,
        &[&m.scratch.blocks_chunk, &m.scratch.bank_chunk],
        &[],
        (EMBED.div_ceil(128), n as u32),
        128,
    );
}

/// A small wrapped ring where committing early would change earlier queries.
/// Zero scores give a closed-form mean, including the zero-value sink.
pub(super) fn check_ring(m: &Inkling2GpuModel) -> bool {
    let Some(p) = &m.metal.prefill else {
        return true;
    };
    let metal = &m.metal;
    let (cap, pos, tokens) = (8u32, 6u32, 4u32);
    let old_k = metal.new_buffer_f32((cap * KV) as usize);
    let old_v = metal.new_buffer_f32((cap * KV) as usize);
    let new_k = metal.new_buffer_f32((tokens * KV) as usize);
    let new_v = metal.new_buffer_f32((tokens * KV) as usize);
    let q = metal.new_buffer_f32((tokens * QUERY) as usize);
    let table = metal.new_buffer_f32((tokens * 24 * 1025) as usize);
    let out = metal.new_buffer_f32((tokens * QUERY) as usize);
    let split_out = metal.new_buffer_f32(QUERY as usize);
    for (buffer, first, rows) in [(&old_v, 0, cap), (&new_v, pos, tokens)] {
        let data = unsafe {
            std::slice::from_raw_parts_mut(buffer.contents() as *mut f32, (rows * KV) as usize)
        };
        for (row, values) in data.chunks_exact_mut(KV as usize).enumerate() {
            values.fill((first + row as u32) as f32);
        }
    }
    let cb = metal.queue.new_command_buffer();
    let enc = metal.new_encoder(cb);
    dispatch(
        enc,
        &p.gqa,
        &[&q, &old_k, &old_v, &new_k, &new_v, &table, &out],
        &[pos, cap, cap],
        (8, tokens),
        32,
    );
    dispatch(
        enc,
        &p.commit_kv,
        &[&new_k, &new_v, &old_k, &old_v],
        &[pos, cap, tokens, 1],
        (KV / 128, tokens),
        128,
    );
    metal.encode_attn_split(
        enc,
        &q,
        u64::from((tokens - 1) * QUERY) * 4,
        &old_k,
        &old_v,
        &table,
        &split_out,
        &m.scratch.attn_sm,
        pos + tokens - 1,
        cap,
        cap,
        3,
        true,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let output = unsafe {
        std::slice::from_raw_parts(out.contents() as *const f32, (tokens * QUERY) as usize)
    };
    let max_diff =
        output
            .chunks_exact(QUERY as usize)
            .enumerate()
            .fold(0.0f32, |worst, (t, row)| {
                let end = pos + t as u32 + 1;
                let start = end.saturating_sub(cap);
                let expected = (start..end).sum::<u32>() as f32 / (end - start + 1) as f32;
                row.iter().fold(worst, |worst, value| {
                    let d = (expected - value).abs();
                    if d.is_finite() {
                        worst.max(d)
                    } else {
                        f32::INFINITY
                    }
                })
            });
    let cache =
        unsafe { std::slice::from_raw_parts(old_v.contents() as *const f32, (cap * KV) as usize) };
    let decoded =
        unsafe { std::slice::from_raw_parts(split_out.contents() as *const f32, QUERY as usize) };
    let final_row = &output[((tokens - 1) * QUERY) as usize..];
    let split_ok = decoded
        .iter()
        .zip(final_row)
        .all(|(a, b)| (a - b).abs() < 1e-5);
    let committed = cache
        .chunks_exact(KV as usize)
        .enumerate()
        .all(|(row, values)| {
            let row = row as u32;
            let expected = if row + cap < pos + tokens {
                row + cap
            } else {
                row
            };
            values.iter().all(|&v| v == expected as f32)
        });
    println!(
        "[A15] FP32 attention ring wrap: max diff {max_diff:.3e}, cache committed {committed}, split decode {split_ok}"
    );
    cb.status() == metal::MTLCommandBufferStatus::Completed
        && committed
        && split_ok
        && max_diff < 1e-5
}

pub(super) fn layer(
    enc: &ComputeCommandEncoderRef,
    m: &mut Inkling2GpuModel,
    slot: usize,
    ip: usize,
    pass: usize,
    pos: u32,
    n: usize,
) {
    let model = &*m;
    let sc = &model.scratch;
    let s = model.prefill.as_ref().unwrap();
    let metal = &model.metal;
    let p = metal.prefill.as_ref().unwrap();
    let n_rows = n as u32;
    let b = LayerBatch {
        enc,
        metal,
        pipes: p,
        scratch: s,
        n: n_rows,
    };
    let w = &model.layers[model.cfg.slot_phys[slot]];
    let kv = &model.kv[slot];
    let state = &model.conv_state[slot];
    let full = model.cfg.slot_full_attn[slot];
    let eps = model.cfg.rms_eps;
    let project = |w: &super::metal_ctx::GpuW, x, y| {
        b.matmul(&w.buf, w.ty, w.in_dim as u32, w.rows as u32, x, y);
    };
    let norm = |x, weight, out, stride, offset| {
        metal.encode_rms_norm_rows(
            enc, x, weight, out, n_rows, EMBED, eps, stride, offset, EMBED,
        );
    };
    let mix = |queries, out, count, blocks| {
        metal.encode_mix(
            enc,
            &sc.blocks_chunk,
            0,
            blocks,
            &sc.cur_chunk,
            0,
            queries,
            out,
            count,
            n_rows,
            4 * EMBED,
            EMBED,
        );
    };
    let mut blocks = model.n_blocks_chunk[0];
    if pass != 0 {
        metal.encode_mix(
            enc,
            &sc.bank_chunk,
            0,
            1,
            &sc.bank_out_chunk,
            0,
            w.msg_query.as_ref().unwrap(),
            &s.msg,
            4,
            n_rows,
            EMBED,
            EMBED,
        );
    }
    let (input, nq) = if let Some(query) = &w.attn_res_query {
        mix(query, &sc.attn_in_c, w.attn_res_nq, blocks);
        (&sc.attn_in_c, w.attn_res_nq)
    } else {
        (&sc.cur_chunk, 1)
    };
    let inputs = [&sc.in_qc, &sc.in_kc, &sc.in_vc];
    let norms = if full {
        [
            w.q_inp_norm.as_ref().unwrap(),
            w.k_inp_norm.as_ref().unwrap(),
            w.v_inp_norm.as_ref().unwrap(),
        ]
    } else {
        [w.attn_norm.as_ref().unwrap(); 3]
    };
    let separate_inputs = full || pass != 0;
    for j in 0..if separate_inputs { 3 } else { 1 } {
        let offset = if full { j as u32 * EMBED } else { 0 };
        if pass != 0 {
            b.control(
                &w.ctrl.as_ref().unwrap()[j],
                input,
                nq * EMBED,
                offset,
                j as u32,
                inputs[j],
            );
            norm(inputs[j], norms[j], inputs[j], EMBED, 0);
        } else {
            norm(input, norms[j], inputs[j], nq * EMBED, offset);
        }
    }
    let q = inputs[0];
    let k = if separate_inputs { inputs[1] } else { q };
    let v = if separate_inputs { inputs[2] } else { q };
    for (weight, x, y) in [
        (&w.wq, q, &sc.qc),
        (&w.wk, k, &sc.k0c),
        (&w.wv, v, &sc.v0c),
        (&w.attn_rel, q, &sc.rc),
        (&w.attn_sink_proj, q, &sc.sinksc),
        (&w.attn_gate, q, &s.gate),
    ] {
        project(weight, x, y);
    }
    if full {
        project(w.attn_k_conv_proj.as_ref().unwrap(), k, &s.k_taps);
        project(w.attn_v_conv_proj.as_ref().unwrap(), v, &s.v_taps);
    }
    b.conv(
        &sc.k0c,
        &w.k_conv,
        full.then_some(&s.k_taps),
        state,
        &s.k_conv,
        KV,
        0,
    );
    b.conv(
        &sc.v0c,
        &w.v_conv,
        full.then_some(&s.v_taps),
        state,
        &s.v_conv,
        KV,
        KV,
    );
    let alpha = if full { model.cfg.log_scale_alpha } else { 0.0 };
    dispatch(
        enc,
        &p.clip,
        &[
            &sc.qc,
            &w.q_clip,
            &s.k_conv,
            &s.v_conv,
            &s.staged_k,
            &s.staged_v,
            &sc.rc,
            &w.rel_clip,
        ],
        &[
            pos,
            (model.cfg.log_scale_floor as f32).to_bits(),
            alpha.to_bits(),
            eps.to_bits(),
        ],
        (32, n_rows),
        32,
    );
    dispatch(
        enc,
        &metal.table_build,
        &[&w.rel_bias, &sc.rc, &sc.sinksc, &s.bias],
        &[],
        (24, n_rows),
        256,
    );
    dispatch(
        enc,
        &p.gqa,
        &[
            &sc.qc,
            &kv.k,
            &kv.v,
            &s.staged_k,
            &s.staged_v,
            &s.bias,
            &s.attn,
        ],
        &[pos, kv.cap, kv.window],
        (8, n_rows),
        32,
    );
    dispatch(
        enc,
        &p.commit_kv,
        &[&s.staged_k, &s.staged_v, &kv.k, &kv.v],
        &[pos, kv.cap, n_rows, u32::from(kv.window != 0)],
        (KV / 128, n_rows),
        128,
    );
    metal.encode_sigmoid_mul(enc, &s.attn, &s.gate, &s.attn, n_rows * QUERY);
    project(&w.wo, &s.attn, &s.proj);
    b.conv(
        &s.proj,
        &w.attn_post_conv,
        None,
        state,
        &s.post_conv,
        EMBED,
        model.cfg.conv_attn_post() as u32,
    );
    let push = if ip % model.cfg.attn_res_block_size == 0 {
        blocks += 1;
        (ip / model.cfg.attn_res_block_size) as u32
    } else {
        4
    };
    dispatch(
        enc,
        &p.residual,
        &[&sc.cur_chunk, &s.post_conv, &sc.blocks_chunk],
        &[push],
        (EMBED.div_ceil(128), n_rows),
        128,
    );
    mix(&w.ffn_res_query, &s.ffn, 1, blocks);
    if pass != 0 {
        b.control(&w.ctrl.as_ref().unwrap()[3], &s.ffn, EMBED, 0, 3, &s.ffn);
    }
    norm(&s.ffn, &w.ffn_norm, &sc.x_moe, EMBED, 0);
    b.matmul(
        &w.ffn_gate_inp,
        ggml_type::F32,
        EMBED,
        EXPERTS,
        &sc.x_moe,
        &s.scores,
    );
    dispatch(
        enc,
        &p.router,
        &[&s.scores, &w.exp_probs_b, &sc.ids_moe, &sc.wts_moe],
        &[model.cfg.expert_weights_scale.to_bits()],
        (n_rows, 1),
        EXPERTS.into(),
    );
    if let Some((trace, stride)) = &m.route_trace {
        let offset = (slot * stride + pos as usize) as u64 * 32;
        metal.encode_copy(enc, &sc.ids_moe, 0, trace, offset, n_rows * 8);
    }
    dispatch(
        enc,
        &p.map,
        &[&sc.ids_moe, &s.entries, &s.tiles],
        &[n_rows],
        (1, 1),
        EXPERTS.into(),
    );
    let up = match w.gate_up.ty {
        ggml_type::IQ1_S => 0,
        ggml_type::IQ2_XXS => 1,
        ggml_type::IQ2_XS => 2,
        ggml_type::IQ2_S => 3,
        ty => panic!("unsupported Inkling prefill gate/up type {ty}"),
    };
    let down = match w.down.ty {
        ggml_type::Q2_0 => 0,
        ggml_type::NVFP4 => 1,
        ty => panic!("unsupported Inkling prefill down type {ty}"),
    };
    let tiles = tile_bound(n_rows);
    let up_scale = w.gate_up_scale.as_ref().unwrap_or(&metal.ones_128);
    let down_scale = w.down_scale.as_ref().unwrap_or(&metal.ones_128);
    dispatch(
        enc,
        &p.expert_up[up],
        &[
            &w.gate_up.buf,
            &sc.x_moe,
            &s.entries,
            &s.tiles,
            up_scale,
            &sc.h_moe,
        ],
        &[],
        (FF / 32, tiles),
        128,
    );
    dispatch(
        enc,
        &p.expert_down[down],
        &[
            &w.down.buf,
            &sc.h_moe,
            &s.entries,
            &s.tiles,
            down_scale,
            &sc.out_moe,
        ],
        &[],
        (EMBED / 64, tiles),
        128,
    );
    metal.encode_moe_reduce_slots(enc, &sc.out_moe, &sc.wts_moe, &sc.out_moe_reduced, n_rows);
    b.conv(
        &sc.out_moe_reduced,
        &w.ffn_post_conv,
        None,
        state,
        &s.post_conv,
        EMBED,
        model.cfg.conv_ffn_post() as u32,
    );
    dispatch(
        enc,
        &p.residual,
        &[&sc.cur_chunk, &s.post_conv, &sc.blocks_chunk],
        &[4],
        (EMBED.div_ceil(128), n_rows),
        128,
    );
    m.n_blocks_chunk[..n].fill(blocks);
}

pub(super) fn attend_token(
    enc: &ComputeCommandEncoderRef,
    m: &Inkling2GpuModel,
    slot: usize,
    pos: u32,
    groups: u32,
) {
    let p = m.metal.prefill.as_ref().unwrap();
    let kv = &m.kv[slot];
    let sc = &m.scratch;
    if groups == 1 {
        dispatch(
            enc,
            &p.attention,
            &[&sc.q, &kv.k, &kv.v, &sc.k, &sc.v, &sc.table, &sc.attn_out],
            &[pos, kv.cap, kv.window],
            (24, 1),
            32,
        );
    }
    dispatch(
        enc,
        &p.commit_kv,
        &[&sc.k, &sc.v, &kv.k, &kv.v],
        &[pos, kv.cap, 1, u32::from(kv.window != 0)],
        (KV / 128, 1),
        128,
    );
    if groups > 1 {
        m.metal.encode_attn_split(
            enc,
            &sc.q,
            0,
            &kv.k,
            &kv.v,
            &sc.table,
            &sc.attn_out,
            &sc.attn_sm,
            pos,
            kv.cap,
            kv.window,
            groups,
            true,
        );
    }
}
