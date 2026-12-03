//! Per-token decode orchestration: 48 layer applications around three loop
//! passes, exactly mirroring llama.cpp's `inkling2_loop` graph (see
//! models/inkling2-loop.cpp): prelude -> core x3 (with per-pass message
//! control) -> final block, then the output mix + lm head.

use metal::{CommandBufferRef, ComputeCommandEncoderRef};

use crate::inkling2::model::Inkling2GpuModel;

const N_EMBD: u32 = 2304;
const KV_DIM: usize = 1024;
const Q_DIM: usize = 3072;
const REL_DIM: usize = 384;

/// One layer application (slot). `ip` is the layer's position inside its
/// pass (the attn_res_block_size boundary check uses it).
#[allow(clippy::too_many_arguments)]
fn layer_step(
    enc: &ComputeCommandEncoderRef,
    m: &mut Inkling2GpuModel,
    slot: usize,
    ip: usize,
    pass: usize,
    pos: u32,
) {
    let phys = m.cfg.slot_phys[slot];
    let full = m.cfg.slot_full_attn[slot];
    let is_block_start = ip % m.cfg.attn_res_block_size == 0;
    let metal = m.metal.clone();
    let sc = &m.scratch;
    let layer = &m.layers[phys];
    let conv_state = &m.conv_state[slot];
    let kv = &m.kv[slot];

    // inpSA snapshot (the residual-stream input of this layer application)
    metal.encode_copy(enc, &sc.cur, 0, &sc.inp_sa, 0, N_EMBD);

    // ---- attention inputs: block mix (+ optional per-pass control + norms)
    let (in_q, in_k, in_v) = if pass == 0 && phys == 0 {
        // layer 0 has no attn_res_query: raw cur feeds the norm directly.
        metal.encode_rms_norm(
            enc,
            &sc.cur,
            0,
            layer.attn_norm.as_ref().unwrap(),
            &sc.in_qn,
            N_EMBD,
            m.cfg.rms_eps,
        );
        (&sc.in_qn, &sc.in_qn, &sc.in_qn)
    } else {
        let nq = layer.attn_res_nq;
        metal.encode_mix(
            enc,
            &sc.blocks,
            m.n_blocks,
            &sc.cur,
            layer.attn_res_query.as_ref().unwrap(),
            &sc.attn_in,
            nq,
        );
        if pass == 0 {
            if full {
                let row = |j: u64| j * N_EMBD as u64 * 4;
                metal.encode_rms_norm(enc, &sc.attn_in, row(0), layer.q_inp_norm.as_ref().unwrap(), &sc.in_qn, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.attn_in, row(1), layer.k_inp_norm.as_ref().unwrap(), &sc.in_kn, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.attn_in, row(2), layer.v_inp_norm.as_ref().unwrap(), &sc.in_vn, N_EMBD, m.cfg.rms_eps);
                (&sc.in_qn, &sc.in_kn, &sc.in_vn)
            } else {
                metal.encode_rms_norm(enc, &sc.attn_in, 0, layer.attn_norm.as_ref().unwrap(), &sc.in_qn, N_EMBD, m.cfg.rms_eps);
                (&sc.in_qn, &sc.in_qn, &sc.in_qn)
            }
        } else {
            // looped pass: per-input control with the messages, then norms.
            // SWA layers mixed a single row; full-attn layers mixed three.
            let ctrl = layer.ctrl.as_ref().unwrap();
            let row = |j: u64| j * N_EMBD as u64 * 4;
            let coff = |j: u64| if full { j * N_EMBD as u64 * 4 } else { 0 };
            metal.encode_control(enc, &sc.attn_in, coff(0), &sc.msg, row(0), &ctrl[0].down, &ctrl[0].gain, &ctrl[0].forget, &sc.in_qn);
            metal.encode_control(enc, &sc.attn_in, coff(1), &sc.msg, row(1), &ctrl[1].down, &ctrl[1].gain, &ctrl[1].forget, &sc.in_kn);
            metal.encode_control(enc, &sc.attn_in, coff(2), &sc.msg, row(2), &ctrl[2].down, &ctrl[2].gain, &ctrl[2].forget, &sc.in_vn);
            if full {
                metal.encode_rms_norm(enc, &sc.in_qn, 0, layer.q_inp_norm.as_ref().unwrap(), &sc.in_qn, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_kn, 0, layer.k_inp_norm.as_ref().unwrap(), &sc.in_kn, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_vn, 0, layer.v_inp_norm.as_ref().unwrap(), &sc.in_vn, N_EMBD, m.cfg.rms_eps);
            } else {
                let norm = layer.attn_norm.as_ref().unwrap();
                metal.encode_rms_norm(enc, &sc.in_qn, 0, norm, &sc.in_qn, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_kn, 0, norm, &sc.in_kn, N_EMBD, m.cfg.rms_eps);
                metal.encode_rms_norm(enc, &sc.in_vn, 0, norm, &sc.in_vn, N_EMBD, m.cfg.rms_eps);
            }
            (&sc.in_qn, &sc.in_kn, &sc.in_vn)
        }
    };

    // ---- projections (INK2_ABLATE=proj: timing only)
    if !m.ablate_proj {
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
    let (dyn_k, dyn_v) = if full {
        metal.encode_matvec(enc, layer.attn_k_conv_proj.as_ref().unwrap(), in_k, 0, &sc.dyn_k);
        metal.encode_matvec(enc, layer.attn_v_conv_proj.as_ref().unwrap(), in_v, 0, &sc.dyn_v);
        (Some((&sc.dyn_k, m.cfg.n_head_kv)), Some((&sc.dyn_v, m.cfg.n_head_kv)))
    } else {
        (None, None)
    };
    let kv_scale = if full { 1.0 / 3.0 } else { 1.0 / 5.0f32.sqrt() };
    metal.encode_conv(
        enc, &sc.k0, &layer.k_conv, dyn_k, conv_state, &sc.k_c,
        m.cfg.n_embd_k_gqa, 0, kv_scale,
    );
    metal.encode_conv(
        enc, &sc.v0, &layer.v_conv, dyn_v, conv_state, &sc.v_c,
        m.cfg.n_embd_k_gqa, m.cfg.conv_v(), kv_scale,
    );

    // ---- clips and V norm
    metal.encode_q_clip(enc, &sc.q_raw, &layer.q_clip, tau, &sc.q);
    metal.encode_k_clip(enc, &sc.k_c, &sc.k);
    metal.encode_rms_norm_v(enc, &sc.v_c, &sc.v, m.cfg.rms_eps);
    metal.encode_r_clip(enc, &sc.r_raw, &layer.rel_clip, tau, &sc.r);

    // ---- KV store + rel-bias table + attention
    // INK2_ABLATE=attn skips this block (timing only: the residual stream then
    // carries whatever attention left behind from an earlier layer).
    if !m.ablate_attn {
        let use_ring = kv.window != 0;
        metal.encode_kv_append(enc, &kv.k, &kv.v, &sc.k, &sc.v, pos, kv.cap, use_ring);
        metal.encode_table_build(enc, &layer.rel_bias, &sc.r, &sc.sinks, &sc.table);
        metal.encode_attn(enc, &sc.q, &kv.k, &kv.v, &sc.table, &sc.attn_out, pos, kv.cap, kv.window);
    }

    // ---- output gate, wo projection, attention post conv
    if !m.ablate_proj {
        metal.encode_matvec(enc, &layer.attn_gate, in_q, 0, &sc.gate_logits);
        metal.encode_sigmoid_mul(enc, &sc.attn_out, &sc.gate_logits, &sc.attn_gated, Q_DIM as u32);
        metal.encode_matvec(enc, &layer.wo, &sc.attn_gated, 0, &sc.wo_out);
    }
    let post_scale = 1.0 / 5.0f32.sqrt();
    metal.encode_conv(
        enc, &sc.wo_out, &layer.attn_post_conv, None, conv_state, &sc.wo_conv,
        m.cfg.n_embd, m.cfg.conv_attn_post(), post_scale,
    );

    // ---- block-start push or residual add
    if is_block_start {
        let block_idx = (ip / m.cfg.attn_res_block_size) as u64;
        metal.encode_copy(
            enc, &sc.inp_sa, 0, &sc.blocks, block_idx * N_EMBD as u64 * 4, N_EMBD,
        );
        // the block-start layer starts a new residual stream: cur = attn out
        metal.encode_copy(enc, &sc.wo_conv, 0, &sc.cur, 0, N_EMBD);
        m.n_blocks += 1;
    } else {
        metal.encode_add(enc, &sc.inp_sa, &sc.wo_conv, &sc.cur, N_EMBD);
    }

    // ---- FFN: mix (+ control) -> norm -> router -> experts -> post conv
    // INK2_ABLATE=ffn skips the whole block (timing only).
    if !m.ablate_ffn {
        metal.encode_mix(
            enc, &sc.blocks, m.n_blocks, &sc.cur, &layer.ffn_res_query, &sc.ffn_in, 1,
        );
        if pass > 0 {
            let ctrl = layer.ctrl.as_ref().unwrap();
            metal.encode_control(
                enc, &sc.ffn_in, 0, &sc.msg, 3 * N_EMBD as u64 * 4,
                &ctrl[3].down, &ctrl[3].gain, &ctrl[3].forget, &sc.ffn_in,
            );
        }
        metal.encode_rms_norm(enc, &sc.ffn_in, 0, &layer.ffn_norm, &sc.ffn_normed, N_EMBD, m.cfg.rms_eps);
        if !m.ablate_proj {
            metal.encode_router(
                enc, &sc.ffn_normed, &layer.ffn_gate_inp, &layer.exp_probs_b,
                &sc.router_ids, &sc.router_wts, m.cfg.expert_weights_scale,
            );
        }
        // INK2_ABLATE=moe skips the experts (timing only).
        if m.ablate_moe {
            metal.encode_zero(enc, &sc.ffn_out, N_EMBD);
        } else {
            let gu_scale = layer.gate_up_scale.as_ref().unwrap_or(&metal.ones_128);
            let dn_scale = layer.down_scale.as_ref().unwrap_or(&metal.ones_128);
            metal.encode_moe_gate_up(
                enc, &layer.gate_up, &sc.ffn_normed, &sc.router_ids, gu_scale, &sc.h,
            );
            metal.encode_moe_down(
                enc, &layer.down, &sc.h, &sc.router_ids, dn_scale, &sc.per_expert,
            );
            metal.encode_moe_reduce(enc, &sc.per_expert, &sc.router_wts, &sc.ffn_out, N_EMBD);
        }
        metal.encode_conv(
            enc, &sc.ffn_out, &layer.ffn_post_conv, None, conv_state, &sc.ffn_conv,
            m.cfg.n_embd, m.cfg.conv_ffn_post(), post_scale,
        );
        metal.encode_add(enc, &sc.cur, &sc.ffn_conv, &sc.cur, N_EMBD);
    }
}

/// The per-pass message mix: mix(bank, bank_out, msg_query) -> msg[4].
fn encode_messages(enc: &ComputeCommandEncoderRef, m: &mut Inkling2GpuModel, phys: usize) {
    let metal = m.metal.clone();
    let sc = &m.scratch;
    let layer = &m.layers[phys];
    metal.encode_mix(
        enc,
        &sc.bank,
        1,
        &sc.bank_out,
        layer.msg_query.as_ref().unwrap(),
        &sc.msg,
        4,
    );
}

/// Run one token through the whole 48-application stack. When `want_logits`
/// is false (prompt prefill), the output head is skipped.
/// Returns the greedy next token (only valid when want_logits).
pub fn forward_token(m: &mut Inkling2GpuModel, token: u32, want_logits: bool) -> u32 {
    let metal = m.metal.clone();
    let pos = m.pos;
    // The block-residual list is rebuilt from scratch for every token: each
    // block-start layer application appends the state it is about to leave.
    m.n_blocks = 0;
    let cb = metal.queue.new_command_buffer();
    let enc = metal.new_encoder(cb);

    // embedding + token norm
    metal.encode_embed(enc, token, &m.token_embd, &m.tok_norm, &m.scratch.cur);

    // prelude: slots 0..loop_start
    for slot in 0..m.cfg.loop_start {
        layer_step(enc, m, slot, slot, 0, pos);
    }
    // prelude output snapshot
    metal.encode_copy(enc, &m.scratch.cur, 0, &m.scratch.prelude_out, 0, N_EMBD);

    // pass 0 over the core
    for ip in m.cfg.loop_start..m.cfg.loop_end {
        layer_step(enc, m, ip, ip, 0, pos);
    }

    // looped passes 1..loop_count
    for pass in 1..m.cfg.loop_count {
        // bank = the previous pass's inp12 (blocks[2]); bank_out = its output
        metal.encode_copy(enc, &m.scratch.blocks, 2 * N_EMBD as u64 * 4, &m.scratch.bank, 0, N_EMBD);
        metal.encode_copy(enc, &m.scratch.cur, 0, &m.scratch.bank_out, 0, N_EMBD);
        metal.encode_copy(enc, &m.scratch.prelude_out, 0, &m.scratch.cur, 0, N_EMBD);
        m.n_blocks = 1; // blocks[0] (layer 0 input) persists across passes

        for ip in m.cfg.loop_start..m.cfg.loop_end {
            // per-layer messages from the bank
            encode_messages(enc, m, ip);
            let slot = m.cfg.n_layer + (pass - 1) * (m.cfg.loop_end - m.cfg.loop_start)
                + (ip - m.cfg.loop_start);
            layer_step(enc, m, slot, ip, pass, pos);
        }
    }

    // final block
    for ip in m.cfg.loop_end..m.cfg.n_layer {
        layer_step(enc, m, ip, ip, 0, pos);
    }

    m.pos += 1;

    let result = if want_logits {
        // output mix over all blocks + final norm + lm head + greedy argmax
        metal.encode_mix(
            enc, &m.scratch.blocks, m.n_blocks, &m.scratch.cur,
            &m.output_res_query, &m.scratch.final_normed, 1,
        );
        metal.encode_rms_norm(
            enc, &m.scratch.final_normed, 0, &m.output_norm,
            &m.scratch.final_normed, N_EMBD, m.cfg.rms_eps,
        );
        metal.encode_lm_head(
            enc, &m.output, &m.scratch.final_normed, &m.scratch.logits,
            m.cfg.vocab_unpadded as u32, m.cfg.final_logit_softcapping,
        );
        metal.encode_argmax(enc, &m.scratch.logits, &m.out_token_buf, m.cfg.vocab_unpadded as u32);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let p = m.out_token_buf.contents() as *const i32;
        // argmax returns -1 if every logit is NaN; never index the embedding OOB
        let t = unsafe { *p };
        if t < 0 || t as usize >= m.cfg.vocab_unpadded { 0 } else { t as u32 }
    } else {
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        0
    };

    result
}

/// Convenience wrapper: feed a prompt token-by-token (per-token decode) and
/// return the greedy next token after the last prompt token.
pub fn prefill_prompt(m: &mut Inkling2GpuModel, tokens: &[u32]) -> u32 {
    let mut next = 0u32;
    for (i, &t) in tokens.iter().enumerate() {
        next = forward_token(m, t, i + 1 == tokens.len());
    }
    next
}

