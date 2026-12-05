//! Isolated per-op timing for the decode token.
//!
//! Ablating a stage inside the real graph was tried first and does not work
//! here: dropping `mix` or `router` feeds denormals/NaN into every later kernel
//! and the "ablated" run comes out *slower* than the baseline (AGENTS.md E32).
//! This harness times one op at a time, many repetitions inside one command
//! buffer, on the model's real buffers and weights, so the per-token budget can
//! be built as (ops per token) x (cost of one op).

use metal::*;

use super::metal_ctx::GpuW;
use super::Inkling2GpuModel;

const N_EMBD: usize = 2304;
use crate::inkling2::forward::cur_off;

/// Bytes a quantized row occupies for `in_dim` values.
fn row_bytes(ty: u32, in_dim: usize) -> usize {
    use crate::gguf::{block_spec, ggml_type};
    if ty == ggml_type::F32 {
        return in_dim * 4;
    }
    if ty == ggml_type::F16 || ty == ggml_type::BF16 {
        return in_dim * 2;
    }
    let (be, bb) = block_spec(ty);
    (in_dim / be) * bb
}

/// One timed op: (name, repetitions per token, ns per call).
struct Row {
    name: String,
    per_token: usize,
    ms: f64,
    /// Bytes streamed per call, for the GB/s column (0 = not a streaming op).
    bytes: f64,
}

fn time<F: FnMut(&ComputeCommandEncoderRef)>(metal: &super::metal_ctx::InkMetal, reps: usize, mut f: F) -> f64 {
    // warm up pipelines outside the timed region
    let cb = metal.queue.new_command_buffer();
    let enc = metal.new_encoder(cb);
    f(enc);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let cb = metal.queue.new_command_buffer();
    let enc = metal.new_encoder(cb);
    for _ in 0..reps {
        f(enc);
    }
    enc.end_encoding();
    let t0 = std::time::Instant::now();
    cb.commit();
    cb.wait_until_completed();
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

pub fn run(m: &mut Inkling2GpuModel) {
    let metal = m.metal.clone();
    let cfg = m.cfg.clone();
    let n_layers = cfg.n_slots;
    // a mid prelude/final layer for attention projections, a core layer for ctrl
    let core = cfg
        .slot_phys
        .iter()
        .position(|&p| p >= cfg.loop_start && p < cfg.loop_end)
        .unwrap_or(0);
    let full = (0..n_layers)
        .find(|&s| cfg.slot_full_attn[s] && cfg.slot_pass[s] > 0)
        .unwrap_or(0);
    let swa = (0..n_layers)
        .find(|&s| !cfg.slot_full_attn[s] && cfg.slot_pass[s] > 0)
        .unwrap_or(0);
    let layer = m.layers[cfg.slot_phys[core]].clone();
    let full_layer = m.layers[cfg.slot_phys[full]].clone();
    let _ = swa;

    let mut rows: Vec<Row> = Vec::new();
    let sc = m.scratch.clone();
    let pos = 512u32;
    let cap = m.kv[full].cap;

    // ---- attention projections (Q6_K / Q8_0 mix)
    for (name, w, per) in [
        ("matvec attn_q", &layer.wq, 1usize),
        ("matvec attn_k", &layer.wk, 1usize),
        ("matvec attn_v", &layer.wv, 1usize),
        ("matvec attn_rel", &layer.attn_rel, 1usize),
        ("matvec sink_proj", &layer.attn_sink_proj, 1usize),
        ("matvec attn_gate", &layer.attn_gate, 1usize),
        ("matvec attn_output", &layer.wo, 1usize),
        ("matvec lm_head", &m.output, 1usize),
    ] {
        let out = if name.contains("lm_head") {
            &m.scratch.logits
        } else {
            &m.scratch.q_raw
        };
        let x = &m.scratch.in_qn;
        let w: &GpuW = w;
        let ms = time(&metal, 20, |enc| metal.encode_matvec(enc, w, x, 0, out));
        let bytes = row_bytes(w.ty, w.in_dim) as f64 * w.rows as f64;
        rows.push(Row { name: name.to_string(), per_token: per * n_layers, ms, bytes });
    }

    // ---- dynamic conv taps (full-attn layers only)
    {
        let w = full_layer.attn_k_conv_proj.clone().unwrap();
        let ms = time(&metal, 20, |enc| metal.encode_matvec(enc, &w, &sc.in_kn, 0, &sc.dyn_k));
        let n_full = (0..n_layers).filter(|&s| cfg.slot_full_attn[s]).count();
        let bytes = row_bytes(w.ty, w.in_dim) as f64 * w.rows as f64;
        rows.push(Row { name: "matvec k_conv_proj (dyn)".to_string(), per_token: 2 * n_full, ms, bytes });
    }

    // ---- loop control gate (core passes only)
    if let Some(ctrl) = layer.ctrl.as_ref() {
        let c = &ctrl[0];
        let ms = time(&metal, 20, |enc| {
            metal.encode_control(enc, &sc.attn_in, 0, &sc.msg, 0, &c.down, &c.gain, &c.forget, &sc.in_qn)
        });
        // 3 attention controls on full layers + 1 on SWA, plus 1 FFN control
        let n_ctrl: usize = (0..n_layers)
            .filter(|&s| cfg.slot_pass[s] > 0)
            .map(|s| if cfg.slot_full_attn[s] { 4 } else { 2 })
            .sum();
        rows.push(Row { name: "control (serial)".to_string(), per_token: n_ctrl, ms, bytes: 0.0 });
        let ms_p = time(&metal, 20, |enc| {
            metal.encode_control_par(enc, &sc.attn_in, 0, &sc.msg, 0, &c.down, &c.gain, &c.forget,
                &sc.in_qn, &sc.ctrl_ginv, &sc.ctrl_h)
        });
        rows.push(Row { name: "control (parallel)".to_string(), per_token: n_ctrl, ms: ms_p, bytes: 0.0 });
    }

    // ---- block mix
    {
        let q = full_layer.attn_res_query.clone().unwrap();
        let ms = time(&metal, 20, |enc| {
            metal.encode_mix(
                enc, &m.scratch.blocks_chunk, 0, 3, &m.scratch.cur_chunk, 0, &q, &sc.attn_in,
                3, 1, 0, 0,
            )
        });
        let n_mix: usize = n_layers * 2;
        rows.push(Row { name: "block mix".to_string(), per_token: n_mix, ms, bytes: 0.0 });
    }

    // ---- router
    {
        let ms = time(&metal, 20, |enc| {
            metal.encode_router(
                enc, &sc.ffn_normed, 0, &layer.ffn_gate_inp, &layer.exp_probs_b,
                &sc.router_ids, 0, &sc.router_wts, 0, cfg.expert_weights_scale, &sc.router_sig,
            )
        });
        rows.push(Row { name: "router top-8".to_string(), per_token: n_layers, ms, bytes: 0.0 });
    }

    // ---- experts (one selected expert each; the kernel loops all 8)
    {
        let gu = &layer.gate_up;
        let dn = &layer.down;
        let ms_up = time(&metal, 20, |enc| {
            metal.encode_moe_gate_up(enc, gu, &sc.ffn_normed, &sc.router_ids, &metal.ones_128, &sc.h)
        });
        let ms_dn = time(&metal, 20, |enc| {
            metal.encode_moe_down(enc, dn, &sc.h, &sc.router_ids, &metal.ones_128, &sc.per_expert)
        });
        let ms_red = time(&metal, 20, |enc| {
            metal.encode_moe_reduce(enc, &sc.per_expert, &sc.router_wts, &sc.ffn_out, N_EMBD as u32)
        });
        rows.push(Row { name: "expert gate_up (8)".to_string(), per_token: n_layers, ms: ms_up, bytes: 0.0 });
        rows.push(Row { name: "expert down (8)".to_string(), per_token: n_layers, ms: ms_dn, bytes: 0.0 });
        rows.push(Row { name: "expert reduce".to_string(), per_token: n_layers, ms: ms_red, bytes: 0.0 });
    }

    // ---- short convolutions
    {
        let st = &m.conv_state[core];
        let ms_kv = time(&metal, 20, |enc| {
            metal.encode_conv(enc, &sc.k0, 0, &layer.k_conv, None, st, &sc.k_c, cfg.n_embd_k_gqa, 0, 1.0 / 3.0)
        });
        let ms_post = time(&metal, 20, |enc| {
            metal.encode_conv(enc, &sc.wo_out, 0, &layer.attn_post_conv, None, st, &sc.wo_conv, N_EMBD, cfg.conv_attn_post(), 0.447)
        });
        let n_conv = n_layers;
        rows.push(Row { name: "conv k/v (1024)".to_string(), per_token: 2 * n_conv, ms: ms_kv, bytes: 0.0 });
        rows.push(Row { name: "conv post (2304)".to_string(), per_token: 2 * n_conv, ms: ms_post, bytes: 0.0 });
    }

    // ---- clips / norms
    {
        let ms_q = time(&metal, 20, |enc| {
            metal.encode_q_clip(enc, &sc.q_raw, 0, &full_layer.q_clip, 1.0, &sc.q)
        });
        let ms_vn = time(&metal, 20, |enc| metal.encode_rms_norm_v(enc, &sc.v_c, 0, &sc.v, cfg.rms_eps));
        let ms_kc = time(&metal, 20, |enc| metal.encode_k_clip(enc, &sc.k_c, 0, &sc.k));
        rows.push(Row { name: "q clip".to_string(), per_token: n_layers, ms: ms_q, bytes: 0.0 });
        rows.push(Row { name: "k clip".to_string(), per_token: n_layers, ms: ms_kc, bytes: 0.0 });
        rows.push(Row { name: "v rms norm".to_string(), per_token: n_layers, ms: ms_vn, bytes: 0.0 });
    }

    // ---- KV append + rel table + attention
    {
        let kv = &m.kv[core];
        let ms_ap = time(&metal, 20, |enc| {
            metal.encode_kv_append(enc, &kv.k, &kv.v, &sc.k, &sc.v, pos, kv.cap, false)
        });
        let ms_tb = time(&metal, 20, |enc| {
            metal.encode_table_build(enc, &layer.rel_bias, &sc.r, 0, &sc.sinks, 0, &sc.table)
        });
        let _ = cap;
        rows.push(Row { name: "kv append".to_string(), per_token: n_layers, ms: ms_ap, bytes: 0.0 });
        rows.push(Row { name: "rel table build".to_string(), per_token: n_layers, ms: ms_tb, bytes: 0.0 });
        for ctx in [128u32, 512, 1024] {
            let kv = &m.kv[core];
            let ms_at = time(&metal, 4, |enc| {
                metal.encode_attn(enc, &sc.q, 0, &kv.k, &kv.v, &sc.table, &sc.attn_out, ctx, kv.cap, 0)
            });
            rows.push(Row { name: match ctx { 128 => "attention @128", 512 => "attention @512", _ => "attention @1024" }.to_string(), per_token: n_layers, ms: ms_at, bytes: 0.0 });
        }
    }

    // ---- glue
    {
        let ms_sig = time(&metal, 20, |enc| metal.encode_sigmoid_mul(enc, &sc.attn_out, &sc.gate_logits, &sc.attn_gated, 3072));
        let ms_add = time(&metal, 20, |enc| {
            metal.encode_add_at(enc, &sc.inp_sa, 0, &sc.wo_conv, 0, &m.scratch.cur_chunk, 0, N_EMBD as u32)
        });
        rows.push(Row { name: "sigmoid gate".to_string(), per_token: n_layers, ms: ms_sig, bytes: 0.0 });
        rows.push(Row { name: "residual add".to_string(), per_token: 2 * n_layers, ms: ms_add, bytes: 0.0 });
    }

    // ---- embedding
    {
        let ms = time(&metal, 20, |enc| {
            metal.encode_embed(enc, 1000, &m.token_embd, &m.tok_norm, &m.scratch.cur_chunk, 0)
        });
        rows.push(Row { name: "embedding".to_string(), per_token: 1, ms, bytes: 0.0 });
    }

    // ---- report
    let total: f64 = rows.iter().map(|r| r.per_token as f64 * r.ms).sum();
    println!("{:>24} {:>7} {:>10} {:>10} {:>8}", "op", "count", "ms/call", "ms/token", "GB/s");
    println!("{}", "-".repeat(64));
    let mut sorted: Vec<&Row> = rows.iter().collect();
    sorted.sort_by(|a, b| (b.per_token as f64 * b.ms).total_cmp(&(a.per_token as f64 * a.ms)));
    for r in sorted {
        let gbs = if r.bytes > 0.0 { r.bytes / (r.ms * 1e6) } else { 0.0 };
        println!(
            "{:>24} {:>7} {:>10.4} {:>10.2} {:>8.1}",
            r.name,
            r.per_token,
            r.ms,
            r.per_token as f64 * r.ms,
            gbs
        );
    }
    println!("{}", "-".repeat(64));
    println!("{:>24} {:>7} {:>10} {:>10.2}", "sum", "", "", total);
    let _ = cur_off;
    let _ = sc;
}
