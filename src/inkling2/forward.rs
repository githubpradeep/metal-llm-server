//! Per-token and chunked decode orchestration for `inkling2_loop`.
//!
//! The graph mirrors llama.cpp's `models/inkling2-loop.cpp`: prelude, the core
//! block three times (each pass with its own KV/conv state and per-pass loop
//! messages), then the final block and the output mix.
//!
//! Prefill processes a **chunk of tokens layer-outer / token-inner**: for each
//! of the 48 layer applications every token of the chunk is advanced before the
//! next application starts. That keeps a layer's weights (dense ~21 MB, routed
//! experts ~14 MB) resident in the SLC across the chunk instead of being
//! evicted between tokens by the other 47 layers. Tokens are still walked in
//! order inside a layer, so the causal KV cache and the per-slot conv state
//! evolve exactly as they do during one-token-at-a-time decoding.
//!
//! Each chunk token therefore needs its own residual stream, block-residual
//! list, prelude copy and loop-message bank; every other scratch buffer is
//! reused in sequence.

use metal::{CommandBufferRef, ComputeCommandEncoderRef};

use crate::inkling2::model::Inkling2GpuModel;

const N_EMBD: u32 = 2304;


const Q_DIM: usize = 3072;

/// Tokens advanced per prefill chunk (also the depth of the multi-token
/// scratch buffers, see `InkScratch::CHUNK`).
pub const CHUNK: usize = 512;

const CUR_BYTES: u64 = N_EMBD as u64 * 4;
/// Bucket capacity per expert (matches the shader's MAXT).
pub const MAXT: u32 = 128;
const BLOCKS_BYTES: u64 = 4 * CUR_BYTES;

#[inline]
pub fn cur_off(t: usize) -> u64 {
    t as u64 * CUR_BYTES
}

/// Byte offset of chunk token `t`'s slice in a [CHUNK][dim] buffer.
#[inline]
fn row_off(t: usize, dim: u64) -> u64 {
    t as u64 * dim * 4
}

#[inline]
pub fn blocks_off(t: usize) -> u64 {
    t as u64 * BLOCKS_BYTES
}

/// One layer application for one chunk token `t`.
#[allow(clippy::too_many_arguments)]
fn layer_step(
    enc: &ComputeCommandEncoderRef,
    m: &mut Inkling2GpuModel,
    slot: usize,
    ip: usize,
    pass: usize,
    t: usize,
    pos: u32,
    defer_moe: bool,
    prepped: bool,
    experts: u32,
) {
    let phys = m.cfg.slot_phys[slot];
    let full = m.cfg.slot_full_attn[slot];
    let is_block_start = ip % m.cfg.attn_res_block_size == 0;
    let metal = m.metal.clone();
    let sc = &m.scratch;
    let layer = &m.layers[phys];
    let conv_state = &m.conv_state[slot];
    let kv = &m.kv[slot];
    let n_blocks = m.n_blocks_chunk[t];
    let par_small = !m.ablate_ctrl && m.metal.use_par_small.load(std::sync::atomic::Ordering::Relaxed);

    let co = cur_off(t);
    let bo = blocks_off(t);

    // inpSA snapshot (the residual-stream input of this layer application)
    metal.encode_copy(enc, &m.scratch.cur_chunk, co, &sc.inp_sa, 0, N_EMBD);

    // ---- attention inputs: block mix (+ optional per-pass control + norms)
    // `prepped` = the chunked dense-prep already produced the norms and the
    // q/k/v/rel/sink projections for every token (INK2_BATCH_DENSE).
    let (in_q, in_k, in_v) = if prepped {
        (&sc.in_qc, &sc.in_kc, &sc.in_vc)
    } else if pass == 0 && phys == 0 {
        // layer 0 has no attn_res_query: raw cur feeds the norm directly.
        metal.encode_rms_norm(
            enc,
            &m.scratch.cur_chunk,
            co,
            layer.attn_norm.as_ref().unwrap(),
            &sc.in_qn,
            0,
            N_EMBD,
            m.cfg.rms_eps,
        );
        (&sc.in_qn, &sc.in_qn, &sc.in_qn)
    } else {
        let nq = layer.attn_res_nq;
        if !m.ablate_mix {
            metal.encode_mix(
                enc,
                &m.scratch.blocks_chunk,
                bo,
                n_blocks,
                &m.scratch.cur_chunk,
                co,
                layer.attn_res_query.as_ref().unwrap(),
                &sc.attn_in,
                nq,
                1,
                0,
                0,
            );
        }
        if pass == 0 {
            if full {
                let row = |j: u64| j * CUR_BYTES;
                metal.encode_rms_norm(enc, &sc.attn_in, row(0), layer.q_inp_norm.as_ref().unwrap(), &sc.in_qn, 0, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.attn_in, row(1), layer.k_inp_norm.as_ref().unwrap(), &sc.in_kn, 0, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.attn_in, row(2), layer.v_inp_norm.as_ref().unwrap(), &sc.in_vn, 0, N_EMBD, m.cfg.rms_eps);
                (&sc.in_qn, &sc.in_kn, &sc.in_vn)
            } else {
                metal.encode_rms_norm(enc, &sc.attn_in, 0, layer.attn_norm.as_ref().unwrap(), &sc.in_qn, 0, N_EMBD, m.cfg.rms_eps);
                (&sc.in_qn, &sc.in_qn, &sc.in_qn)
            }
        } else {
            // looped pass: per-input control with the messages, then norms.
            // SWA layers mixed a single row; full-attn layers mixed three.
            let ctrl = layer.ctrl.as_ref().unwrap();
            let row = |j: u64| j * CUR_BYTES;
            let coff = |j: u64| if full { j * CUR_BYTES } else { 0 };
            if !m.ablate_ctrl {
                if par_small {
                    for (j, out) in [&sc.in_qn, &sc.in_kn, &sc.in_vn].iter().enumerate() {
                        metal.encode_control_par(enc, &sc.attn_in, coff(j as u64), &sc.msg, row(j as u64),
                            &ctrl[j].down, &ctrl[j].gain, &ctrl[j].forget, out, &sc.ctrl_ginv, &sc.ctrl_h);
                    }
                } else {
                    metal.encode_control(enc, &sc.attn_in, coff(0), &sc.msg, row(0), &ctrl[0].down, &ctrl[0].gain, &ctrl[0].forget, &sc.in_qn);
                    metal.encode_control(enc, &sc.attn_in, coff(1), &sc.msg, row(1), &ctrl[1].down, &ctrl[1].gain, &ctrl[1].forget, &sc.in_kn);
                    metal.encode_control(enc, &sc.attn_in, coff(2), &sc.msg, row(2), &ctrl[2].down, &ctrl[2].gain, &ctrl[2].forget, &sc.in_vn);
                }
            }
            if full {
                metal.encode_rms_norm(enc, &sc.in_qn, 0, layer.q_inp_norm.as_ref().unwrap(), &sc.in_qn, 0, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_kn, 0, layer.k_inp_norm.as_ref().unwrap(), &sc.in_kn, 0, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_vn, 0, layer.v_inp_norm.as_ref().unwrap(), &sc.in_vn, 0, N_EMBD, m.cfg.rms_eps);
            } else {
                let norm = layer.attn_norm.as_ref().unwrap();
                metal.encode_rms_norm(enc, &sc.in_qn, 0, norm, &sc.in_qn, 0, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_kn, 0, norm, &sc.in_kn, 0, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_vn, 0, norm, &sc.in_vn, 0, N_EMBD, m.cfg.rms_eps);
            }
            (&sc.in_qn, &sc.in_kn, &sc.in_vn)
        }
    };

    // ---- projections (INK2_ABLATE=proj: timing only)
    if !m.ablate_proj && !prepped {
        metal.encode_matvec(enc, &layer.wq, in_q, 0, &sc.q_raw);
        metal.encode_matvec(enc, &layer.wk, in_k, 0, &sc.k0);
        metal.encode_matvec(enc, &layer.wv, in_v, 0, &sc.v0);
        metal.encode_matvec(enc, &layer.attn_rel, in_q, 0, &sc.r_raw);
        metal.encode_matvec(enc, &layer.attn_sink_proj, in_q, 0, &sc.sinks);
    }

    // ---- short convs on K and V (+ dynamic taps for full-attn layers)
    let tau: f32 = if full {
        let p = pos as f32 + 1.0;
        let scaled = (p / m.cfg.log_scale_floor as f32).max(1.0);
        1.0 + m.cfg.log_scale_alpha * scaled.ln()
    } else {
        1.0
    };
    // per-token slice of the chunked input when the batch prep ran
    let in_off = if prepped { cur_off(t) } else { 0 };
    let (dyn_k, dyn_v) = if full && !m.ablate_conv {
        metal.encode_matvec(enc, layer.attn_k_conv_proj.as_ref().unwrap(), in_k, in_off, &sc.dyn_k);
        metal.encode_matvec(enc, layer.attn_v_conv_proj.as_ref().unwrap(), in_v, in_off, &sc.dyn_v);
        (Some((&sc.dyn_k, m.cfg.n_head_kv)), Some((&sc.dyn_v, m.cfg.n_head_kv)))
    } else {
        (None, None)
    };
    let kv_scale = if full { 1.0 / 3.0 } else { 1.0 / 5.0f32.sqrt() };
    let (k0_buf, k0_off, v0_buf, v0_off) = if prepped {
        (&sc.k0c, row_off(t, 1024), &sc.v0c, row_off(t, 1024))
    } else {
        (&sc.k0, 0, &sc.v0, 0)
    };
    if !m.ablate_conv {
        metal.encode_conv(enc, k0_buf, k0_off, &layer.k_conv, dyn_k, conv_state, &sc.k_c, m.cfg.n_embd_k_gqa, 0, kv_scale);
        metal.encode_conv(enc, v0_buf, v0_off, &layer.v_conv, dyn_v, conv_state, &sc.v_c, m.cfg.n_embd_k_gqa, m.cfg.conv_v(), kv_scale);
    }

    // ---- clips and V norm
    let (q_raw_buf, q_raw_off) = if prepped { (&sc.qc, row_off(t, 3072)) } else { (&sc.q_raw, 0) };
    let (r_buf, r_off) = if prepped { (&sc.rc, row_off(t, 384)) } else { (&sc.r_raw, 0) };
    let (sinks_buf, sinks_off) = if prepped { (&sc.sinksc, row_off(t, 24)) } else { (&sc.sinks, 0) };
    metal.encode_q_clip(enc, q_raw_buf, q_raw_off, &layer.q_clip, tau, &sc.q);
    metal.encode_k_clip(enc, &sc.k_c, 0, &sc.k);
    metal.encode_rms_norm_v(enc, &sc.v_c, 0, &sc.v, m.cfg.rms_eps);
    metal.encode_r_clip(enc, r_buf, r_off, &layer.rel_clip, tau, &sc.r);

    // ---- KV store + rel-bias table + attention
    if !m.ablate_attn {
        metal.encode_table_build(enc, &layer.rel_bias, &sc.r, 0, sinks_buf, sinks_off, &sc.table);
        // Small ranges cost less in one pass; split longer ranges by KV position.
        let n_pos = if kv.window != 0 { (pos + 1).min(kv.window) } else { pos + 1 };
        let groups = metal.decode_groups(n_pos);
        if m.prefill.is_some() {
            super::prefill::attend_token(enc, m, slot, pos, groups);
        } else {
            metal.encode_kv_append(enc, &kv.k, &kv.v, &sc.k, &sc.v, pos, kv.cap, kv.window != 0);
            if groups > 1 {
                metal.encode_attn_split(enc, &sc.q, 0, &kv.k, &kv.v, &sc.table, &sc.attn_out,
                    &sc.attn_sm, pos, kv.cap, kv.window, groups, false);
            } else {
                metal.encode_attn(enc, &sc.q, 0, &kv.k, &kv.v, &sc.table, &sc.attn_out,
                    pos, kv.cap, kv.window);
            }
        }
    }

    // ---- output gate, wo projection, attention post conv
    if !m.ablate_proj {
        metal.encode_matvec(enc, &layer.attn_gate, in_q, in_off, &sc.gate_logits);
        metal.encode_sigmoid_mul(enc, &sc.attn_out, &sc.gate_logits, &sc.attn_gated, Q_DIM as u32);
        metal.encode_matvec(enc, &layer.wo, &sc.attn_gated, 0, &sc.wo_out);
    }
    let post_scale = 1.0 / 5.0f32.sqrt();
    if !m.ablate_conv {
        metal.encode_conv(enc, &sc.wo_out, 0, &layer.attn_post_conv, None, conv_state, &sc.wo_conv, m.cfg.n_embd, m.cfg.conv_attn_post(), post_scale);
    }

    // ---- block-start push or residual add
    if is_block_start {
        let block_idx = (ip / m.cfg.attn_res_block_size) as u64;
        metal.encode_copy(enc, &sc.inp_sa, 0, &m.scratch.blocks_chunk, bo + block_idx * CUR_BYTES, N_EMBD);
        // the block-start layer starts a new residual stream: cur = attn out
        metal.encode_copy(enc, &sc.wo_conv, 0, &m.scratch.cur_chunk, co, N_EMBD);
        m.n_blocks_chunk[t] += 1;
    } else {
        metal.encode_add_at(enc, &sc.inp_sa, 0, &sc.wo_conv, 0, &m.scratch.cur_chunk, co, N_EMBD);
    }

    // ---- FFN: mix (+ control) -> norm -> router -> experts -> post conv
    // INK2_ABLATE=ffn skips the whole block (timing only).
    if !m.ablate_ffn {
        let nb = m.n_blocks_chunk[t];
        if !m.ablate_mix {
            metal.encode_mix(enc, &m.scratch.blocks_chunk, bo, nb, &m.scratch.cur_chunk, co, &layer.ffn_res_query, &sc.ffn_in, 1, 1, 0, 0);
        }
        if pass > 0 && !m.ablate_ctrl {
            let ctrl = layer.ctrl.as_ref().unwrap();
            if par_small {
                metal.encode_control_par(enc, &sc.ffn_in, 0, &sc.msg, 3 * CUR_BYTES,
                    &ctrl[3].down, &ctrl[3].gain, &ctrl[3].forget, &sc.ffn_in, &sc.ctrl_ginv, &sc.ctrl_h);
            } else {
                metal.encode_control(enc, &sc.ffn_in, 0, &sc.msg, 3 * CUR_BYTES, &ctrl[3].down, &ctrl[3].gain, &ctrl[3].forget, &sc.ffn_in);
            }
        }
        if defer_moe {
            // Chunked prefill: normalise into the per-token MoE input buffer and
            // route here; the experts for the whole chunk run as one grouped
            // GEMM after every token of this layer has been prepared.
            metal.encode_rms_norm(enc, &sc.ffn_in, 0, &layer.ffn_norm, &sc.x_moe, cur_off(t), N_EMBD, m.cfg.rms_eps);
            if !m.ablate_router {
            metal.encode_router(
                enc,
                &sc.x_moe,
                cur_off(t),
                &layer.ffn_gate_inp,
                &layer.exp_probs_b,
                &sc.ids_moe,
                (t * 8 * 4) as u64,
                &sc.wts_moe,
                (t * 8 * 4) as u64,
                m.cfg.expert_weights_scale,
                &sc.router_sig,
            );
            }
        } else {
            metal.encode_rms_norm(enc, &sc.ffn_in, 0, &layer.ffn_norm, &sc.ffn_normed, 0, N_EMBD, m.cfg.rms_eps);
            if !m.ablate_proj {
                metal.encode_router(enc, &sc.ffn_normed, 0, &layer.ffn_gate_inp, &layer.exp_probs_b, &sc.router_ids, 0, &sc.router_wts, 0, m.cfg.expert_weights_scale, &sc.router_sig);
            }
            if let Some((trace, stride)) = &m.route_trace {
                let offset = (slot * stride + pos as usize) as u64 * 32;
                metal.encode_copy(enc, &sc.router_ids, 0, trace, offset, 8);
            }
            if m.ablate_moe {
                metal.encode_zero(enc, &sc.ffn_out, N_EMBD);
            } else {
                let gu_scale = layer.gate_up_scale.as_ref().unwrap_or(&metal.ones_128);
                let dn_scale = layer.down_scale.as_ref().unwrap_or(&metal.ones_128);
                metal.encode_moe_gate_up(enc, &layer.gate_up, &sc.ffn_normed, &sc.router_ids, gu_scale, &sc.h, experts);
                metal.encode_moe_down(enc, &layer.down, &sc.h, &sc.router_ids, dn_scale, &sc.per_expert, experts);
                metal.encode_moe_reduce(enc, &sc.per_expert, &sc.router_wts, &sc.ffn_out, N_EMBD, experts);
            }
            if !m.ablate_conv {
                metal.encode_conv(enc, &sc.ffn_out, 0, &layer.ffn_post_conv, None, conv_state, &sc.ffn_conv, m.cfg.n_embd, m.cfg.conv_ffn_post(), post_scale);
            }
            metal.encode_add_at(enc, &m.scratch.cur_chunk, co, &sc.ffn_conv, 0, &m.scratch.cur_chunk, co, N_EMBD);
        }
    }
}

/// Batched attention prep for a chunk (INK2_BATCH_DENSE): the block mix, the
/// Q/K/V input norms and the q/k/v/rel/sink projections run once for all chunk
/// tokens instead of once per token. Only pass 0 is batched; the looped passes
/// still use the per-token path because their control gates are per token.
fn layer_attn_prep_chunk(
    enc: &ComputeCommandEncoderRef,
    m: &mut Inkling2GpuModel,
    slot: usize,
    ip: usize,
    pass: usize,
    n: usize,
) -> bool {
    let phys = m.cfg.slot_phys[slot];
    let full = m.cfg.slot_full_attn[slot];
    let layer = &m.layers[phys];
    let metal = m.metal.clone();
    let nq = layer.attn_res_nq;
    let n_blocks = m.n_blocks_chunk[0];

    if pass == 0 && phys == 0 {
        // layer 0 has no attn_res_query: normalise the residual stream directly
        metal.encode_rms_norm_rows(enc, &m.scratch.cur_chunk, layer.attn_norm.as_ref().unwrap(), &m.scratch.in_qc, n as u32, N_EMBD, m.cfg.rms_eps, N_EMBD, 0, N_EMBD);
        metal.encode_copy(enc, &m.scratch.in_qc, 0, &m.scratch.in_kc, 0, (n as u32) * N_EMBD);
        metal.encode_copy(enc, &m.scratch.in_qc, 0, &m.scratch.in_vc, 0, (n as u32) * N_EMBD);
    } else {
        metal.encode_mix(
            enc,
            &m.scratch.blocks_chunk,
            0,
            n_blocks,
            &m.scratch.cur_chunk,
            0,
            layer.attn_res_query.as_ref().unwrap(),
            &m.scratch.attn_in_c,
            nq,
            n as u32,
            4 * N_EMBD,
            N_EMBD,
        );
        if full {
            // [n][3][2304]: normalise each of the three query rows
            for (j, (wgt, out)) in [
                (layer.q_inp_norm.as_ref().unwrap(), &m.scratch.in_qc),
                (layer.k_inp_norm.as_ref().unwrap(), &m.scratch.in_kc),
                (layer.v_inp_norm.as_ref().unwrap(), &m.scratch.in_vc),
            ]
            .iter()
            .enumerate()
            {
                metal.encode_rms_norm_rows(enc, &m.scratch.attn_in_c, wgt, out, n as u32, N_EMBD, m.cfg.rms_eps, 3 * N_EMBD, (j as u32) * N_EMBD, N_EMBD);
            }
        } else {
            metal.encode_rms_norm_rows(enc, &m.scratch.attn_in_c, layer.attn_norm.as_ref().unwrap(), &m.scratch.in_qc, n as u32, N_EMBD, m.cfg.rms_eps, N_EMBD, 0, N_EMBD);
            metal.encode_copy(enc, &m.scratch.in_qc, 0, &m.scratch.in_kc, 0, (n as u32) * N_EMBD);
            metal.encode_copy(enc, &m.scratch.in_qc, 0, &m.scratch.in_vc, 0, (n as u32) * N_EMBD);
        }
    }
    metal.encode_mul_mm(enc, &layer.wq, &m.scratch.in_qc, &m.scratch.qc, n as u32);
    metal.encode_mul_mm(enc, &layer.wk, &m.scratch.in_kc, &m.scratch.k0c, n as u32);
    metal.encode_mul_mm(enc, &layer.wv, &m.scratch.in_vc, &m.scratch.v0c, n as u32);
    metal.encode_mul_mm(enc, &layer.attn_rel, &m.scratch.in_qc, &m.scratch.rc, n as u32);
    metal.encode_mul_mm(enc, &layer.attn_sink_proj, &m.scratch.in_qc, &m.scratch.sinksc, n as u32);
    let _ = ip;
    true
}

/// Batched MoE for every chunk token of one layer: build the per-expert buckets
/// on the GPU, run the grouped GEMMs, then reduce over the routing slots.
fn layer_moe_chunk(enc: &ComputeCommandEncoderRef, m: &mut Inkling2GpuModel, slot: usize, n: usize) {
    // INK2_ABLATE=moe: skip the grouped experts too (timing only)
    if m.ablate_moe {
        return;
    }
    let metal = m.metal.clone();
    let layer = &m.layers[m.cfg.slot_phys[slot]];
    let gu_scale = layer.gate_up_scale.clone().unwrap_or_else(|| metal.ones_128.clone());
    let dn_scale = layer.down_scale.clone().unwrap_or_else(|| metal.ones_128.clone());
    metal.encode_zero(enc, &m.scratch.bucket_n, 128);
    metal.encode_moe_bucket(enc, &m.scratch.ids_moe, n as u32, &m.scratch.bucket_ids, &m.scratch.bucket_n, MAXT);
    metal.encode_moe_gemm_up(enc, &layer.gate_up, &m.scratch.x_moe, &m.scratch.bucket_ids, &m.scratch.bucket_n, &gu_scale, &m.scratch.h_moe);
    metal.encode_moe_gemm_down(enc, &layer.down, &m.scratch.h_moe, &m.scratch.bucket_ids, &m.scratch.bucket_n, &dn_scale, &m.scratch.out_moe);
    metal.encode_moe_reduce_slots(enc, &m.scratch.out_moe, &m.scratch.wts_moe, &m.scratch.out_moe_reduced, n as u32);
}

/// Finish one token after the batched MoE: FFN post-conv and residual add.
fn layer_ffn_finish(enc: &ComputeCommandEncoderRef, m: &mut Inkling2GpuModel, slot: usize, t: usize) {
    let metal = m.metal.clone();
    let layer = &m.layers[m.cfg.slot_phys[slot]];
    let post_scale = 1.0 / 5.0f32.sqrt();
    let co = cur_off(t);
    metal.encode_conv(enc, &m.scratch.out_moe_reduced, cur_off(t), &layer.ffn_post_conv, None, &m.conv_state[slot], &m.scratch.ffn_conv, m.cfg.n_embd, m.cfg.conv_ffn_post(), post_scale);
    metal.encode_add_at(enc, &m.scratch.cur_chunk, co, &m.scratch.ffn_conv, 0, &m.scratch.cur_chunk, co, N_EMBD);
}

/// The per-pass message mix for chunk token `t`: mix(bank, bank_out) -> msg[4].
fn encode_messages(enc: &ComputeCommandEncoderRef, m: &mut Inkling2GpuModel, phys: usize, t: usize) {
    let metal = m.metal.clone();
    let sc = &m.scratch;
    let layer = &m.layers[phys];
    metal.encode_mix(
        enc,
        &m.scratch.bank_chunk,
        cur_off(t),
        1,
        &m.scratch.bank_out_chunk,
        cur_off(t),
        layer.msg_query.as_ref().unwrap(),
        &sc.msg,
        4,
        1,
        0,
        0,
    );
}

/// Run a chunk of tokens through the whole 48-application stack, layer-outer /
/// token-inner. Returns the greedy next token after the last chunk token (only
/// meaningful when `want_logits`).
pub fn forward_chunk(m: &mut Inkling2GpuModel, tokens: &[u32], want_logits: bool) -> u32 {
    // The server worker has no Cocoa event loop to drain temporary command
    // buffers and encoders. Their GPU work is complete at the chunk boundary.
    metal::objc::rc::autoreleasepool(|| execute_chunk(m, tokens, want_logits, m.cfg.loop_count, 8, None))
}

/// Only run against a checkpoint: skipped visits do not advance their caches.
pub(super) fn draft(m: &mut Inkling2GpuModel, token: u32, passes: usize, experts: u32) -> u32 {
    assert!((1..=m.cfg.loop_count).contains(&passes) && (1..=8).contains(&experts));
    metal::objc::rc::autoreleasepool(|| execute_chunk(m, &[token], true, passes, experts, None))
}

pub(super) fn verify(m: &mut Inkling2GpuModel, tokens: &[u32], journal: &super::prefill::Journal) -> Vec<u32> {
    assert!(tokens.len() >= 2);
    metal::objc::rc::autoreleasepool(|| {
        let ids = m.metal.new_buffer_f32(tokens.len());
        execute_chunk(m, tokens, true, m.cfg.loop_count, 8, Some((&ids, journal)));
        // One 32-bit argmax per row, read only after the command buffer completes.
        let rows = unsafe { std::slice::from_raw_parts(ids.contents().cast::<u32>(), tokens.len()) };
        assert!(rows.iter().all(|&id| (id as usize) < m.cfg.vocab_unpadded));
        rows.to_vec()
    })
}

fn execute_chunk(m: &mut Inkling2GpuModel, tokens: &[u32], want_logits: bool,
                 passes: usize, experts: u32, rows: Option<(&metal::Buffer, &super::prefill::Journal)>) -> u32 {
    assert!(!tokens.is_empty() && tokens.len() <= CHUNK);
    let n = tokens.len();
    let metal = m.metal.clone();
    let pos0 = m.pos;
    let cb = metal.queue.new_command_buffer();
    let enc = metal.new_encoder(cb);

    // embedding + token norm for every chunk token
    metal.encode_embed_rows(enc, tokens, &m.token_embd, &m.tok_norm, &m.scratch.cur_chunk, 0);
    m.n_blocks_chunk[..n].fill(0);

    let full_batch = n > 1 && m.prefill.is_some() && [
        m.ablate_attn, m.ablate_moe, m.ablate_proj, m.ablate_ffn, m.ablate_ctrl,
        m.ablate_conv, m.ablate_mix, m.ablate_router,
    ].into_iter().all(|ablate| !ablate);
    assert!(rows.is_none() || full_batch, "verification requires batched prefill without ablations");
    let batch_swa_only = std::env::var("INK2_BATCH_DENSE").as_deref() == Ok("2");
    let batch_dense = m.batch_dense && n > 1;
    // Only the legacy grouped kernel has a fixed per-expert bucket.
    let grouped = m.moe_gemm && n > 1 && n <= MAXT as usize;
    let mut visit_index = 0;
    let mut visit = |m: &mut Inkling2GpuModel, slot, ip, pass| {
        if m.dspark.is_some() || m.dflash2.is_some() {
            // Features are indexed by chronological visit, not by KV slot.
            if let Some(draft) = &m.dspark {
                draft.capture(enc, m, visit_index, n as u32);
            }
            if let Some(draft) = &m.dflash2 {
                draft.capture(enc, m, visit_index, n as u32);
            }
            visit_index += 1;
        }
        if full_batch {
            super::prefill::layer(enc, m, slot, ip, pass, pos0, n, rows.map(|(_, journal)| journal));
            return;
        }
        let prep = pass == 0 && batch_dense && (!batch_swa_only || !m.cfg.slot_full_attn[slot]);
        if prep {
            layer_attn_prep_chunk(enc, m, slot, ip, pass, n);
        }
        for t in 0..n {
            if pass != 0 {
                encode_messages(enc, m, ip, t);
            }
            layer_step(enc, m, slot, ip, pass, t, pos0 + t as u32, grouped, prep, experts);
        }
        if grouped {
            layer_moe_chunk(enc, m, slot, n);
            for t in 0..n {
                layer_ffn_finish(enc, m, slot, t);
            }
        }
    };

    for slot in 0..m.cfg.loop_start {
        visit(m, slot, slot, 0);
    }
    let elements = n as u32 * N_EMBD;
    metal.encode_copy(enc, &m.scratch.cur_chunk, 0, &m.scratch.prelude_chunk, 0, elements);
    for ip in m.cfg.loop_start..m.cfg.loop_end {
        visit(m, ip, ip, 0);
    }

    for pass in 1..passes {
        // The previous pass provides a block input and the final residual.
        if full_batch {
            super::prefill::save_bank(enc, m, n);
        } else {
            for t in 0..n {
                metal.encode_copy(enc, &m.scratch.blocks_chunk, blocks_off(t) + 2 * CUR_BYTES,
                                  &m.scratch.bank_chunk, cur_off(t), N_EMBD);
            }
        }
        metal.encode_copy(enc, &m.scratch.cur_chunk, 0, &m.scratch.bank_out_chunk, 0, elements);
        metal.encode_copy(enc, &m.scratch.prelude_chunk, 0, &m.scratch.cur_chunk, 0, elements);
        m.n_blocks_chunk[..n].fill(1);
        for ip in m.cfg.loop_start..m.cfg.loop_end {
            let slot = m.cfg.n_layer + (pass - 1) * (m.cfg.loop_end - m.cfg.loop_start)
                + (ip - m.cfg.loop_start);
            visit(m, slot, ip, pass);
        }
    }
    for ip in m.cfg.loop_end..m.cfg.n_layer {
        visit(m, ip, ip, 0);
    }

    if let Some(draft) = &m.dspark {
        draft.capture_output(enc, m, n as u32);
        // Verification defers injection until the accepted prefix is known.
        if rows.is_none() {
            draft.inject(enc, m, pos0, n as u32);
        }
    }
    if let Some(draft) = &m.dflash2 {
        draft.capture_output(enc, m, n as u32);
        if rows.is_none() {
            draft.commit_kv(enc, m, pos0, n as u32);
        }
    }
    if rows.is_none() {
        m.pos += n as u32;
    }

    if !want_logits {
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        return 0;
    }

    // Ordinary prefill needs only the last row; verification needs every row.
    if let Some((ids, journal)) = rows {
        if journal.fast {
            for _ in 0..if journal.replay == Some("head") { 3 } else { 1 } {
                super::prefill::verify_head(enc, m, n, ids);
            }
        } else {
            for row in 0..n {
                encode_head(enc, m, row);
                metal.encode_copy(enc, &m.out_token_buf, 0, ids, row as u64 * 4, 1);
            }
        }
    } else {
        encode_head(enc, m, n - 1);
    }
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    if rows.is_some() {
        assert!(cb.status() == metal::MTLCommandBufferStatus::Completed);
        return 0; // verification reads the per-row output instead
    }
    let t = unsafe { *m.out_token_buf.contents().cast::<i32>() };
    // An ablation can leave every logit NaN and hence argmax = -1.
    if t < 0 || t as usize >= m.cfg.vocab_unpadded { 0 } else { t as u32 }
}

fn encode_head(enc: &ComputeCommandEncoderRef, m: &Inkling2GpuModel, last: usize) {
    let metal = &m.metal;
    metal.encode_mix(
        enc,
        &m.scratch.blocks_chunk,
        blocks_off(last),
        m.n_blocks_chunk[last],
        &m.scratch.cur_chunk,
        cur_off(last),
        &m.output_res_query,
        &m.scratch.final_normed,
        1,
        1,
        0,
        0,
    );
    metal.encode_rms_norm(enc, &m.scratch.final_normed, 0, &m.output_norm, &m.scratch.final_normed, 0, N_EMBD, m.cfg.rms_eps);
    if m.ablate_head {
        metal.encode_zero(enc, &m.scratch.logits, m.cfg.vocab_unpadded as u32);
    } else {
        // output.weight is kept in a linear format (see model::linear_output):
        // one streaming matvec, then the final-logit softcap.
        metal.encode_matvec(enc, &m.output, &m.scratch.final_normed, 0, &m.scratch.logits);
        metal.encode_logit_softcap(enc, &m.scratch.logits, m.cfg.vocab_unpadded as u32, m.cfg.final_logit_softcapping);
    }
    metal.encode_argmax(enc, &m.scratch.logits, &m.out_token_buf, m.cfg.vocab_unpadded as u32);
}

/// Single-token step (decode).
pub fn forward_token(m: &mut Inkling2GpuModel, token: u32, want_logits: bool) -> u32 {
    forward_chunk(m, &[token], want_logits)
}

/// Feed a prompt in chunks and return the greedy next token after the last one.
/// The last chunk also computes the logits; earlier chunks only extend the KV
/// cache, which is the bulk of the prompt.
pub fn prefill_prompt(m: &mut Inkling2GpuModel, tokens: &[u32]) -> u32 {
    let mut next = 0u32;
    let mut idx = 0usize;
    let step = m.chunk.clamp(1, CHUNK);
    while idx < tokens.len() {
        let end = (idx + step).min(tokens.len());
        let last = end == tokens.len();
        let r = forward_chunk(m, &tokens[idx..end], last);
        if last {
            next = r;
        }
        idx = end;
    }
    next
}

#[allow(dead_code)]
fn _unused(_: &CommandBufferRef) {}
