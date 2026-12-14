//! Inkling 2 Mini's Q8_0 DSpark sidecar: three non-causal draft layers,
//! a shared target embedding/head and a rank-256 recurrent logit correction.
use super::{forward::CHUNK, prefill::dispatch, Inkling2GpuModel as Model};
use crate::gguf::{
    ggml_type::{BF16, F32, Q8_0},
    Gguf,
};
use metal::{Buffer, ComputeCommandEncoderRef as Encoder, ComputePipelineState as Pipe};

const H: u32 = 2304;
const KV: u32 = 1024;
const VOCAB: u32 = 200058;
const TAPS: [usize; 4] = [5, 23, 41, 48];

/// The target verifier can hide a broken drafter. Compare the drafter itself
/// after partial acceptance with a replay that never sees the discarded rows.
pub(super) fn check_handoff(
    m: &mut Model,
    prompt: &[u32],
    ids: &[u32],
    journal: &super::prefill::Journal,
) {
    let snapshot = |m: &Model| {
        let ds = m.dspark.as_ref().unwrap();
        let mut state = Vec::new();
        let mut read = |buf: &Buffer, start: usize, count: usize| {
            assert!((start + count) * 4 <= buf.length() as usize);
            // Completed command buffers, shared storage, no concurrent writer.
            state.extend_from_slice(unsafe {
                std::slice::from_raw_parts(buf.contents().cast::<f32>().add(start), count)
            });
        };
        for l in &ds.layers {
            for buf in [&l.cache_k, &l.cache_v] {
                read(buf, prompt.len() * KV as usize, 2 * KV as usize);
            }
        }
        read(&ds.context, 0, H as usize);
        (state, ds.propose(m, ids[2], 7))
    };
    m.reset_state();
    super::forward::prefill_prompt(m, prompt);
    let saved = super::serve::Prefix::capture(m, prompt.to_vec(), ids[0], 2);
    m.dspark.as_ref().unwrap().propose(m, ids[0], 7);
    let mut block = ids[..8].to_vec();
    block[2] = (block[2] + 1) % VOCAB;
    let got = super::forward::verify(m, &block, journal);
    assert_eq!(&got[..2], &ids[1..3]);
    journal.commit(m, 2);
    let (staged, predicted) = snapshot(m);
    saved.restore(m);
    for &token in &ids[..2] {
        super::forward::forward_token(m, token, true);
    }
    let (replayed, expected) = snapshot(m);
    assert_eq!(
        predicted, expected,
        "DSpark proposals changed after rejection"
    );
    let mut error = 0f32;
    for (x, y) in staged.iter().zip(replayed) {
        let delta = (x - y).abs();
        assert!(delta.is_finite());
        error = error.max(delta);
    }
    assert!(error < 0.02, "DSpark context drift: {error}");
    println!("DSpark partial commit vs replay: max delta={error:.3e}, 7/7 draft IDs match");
}

struct Layer {
    mix: Buffer,
    ctx_norm: Buffer,
    ctx_k: Buffer,
    ctx_v: Buffer,
    ctx_kn: Buffer,
    norm: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    qn: Buffer,
    kn: Buffer,
    o: Buffer,
    ffn_norm: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    cache_k: Buffer,
    cache_v: Buffer,
}

pub(super) struct DSpark {
    taps: [Buffer; 4],
    layers: [Layer; 3],
    masks: Buffer,
    tok_norm: Buffer,
    out_norm: Buffer,
    ctx_mix: Buffer,
    ctx_norm: Buffer,
    w1: Buffer,
    w2: Buffer,
    bias: Buffer,
    joint: Buffer,
    joint_bias: Buffer,
    mix: Pipe,
    rope: Pipe,
    attention: Pipe,
    swiglu: Pipe,
    assemble: Pipe,
    update: Pipe,
    logits: Pipe,
    x: Buffer,
    norm: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    att: Buffer,
    proj: Buffer,
    gate: Buffer,
    up: Buffer,
    context: Buffer,
    joint_input: Buffer,
    z: Buffer,
    markov: Buffer,
    base: Buffer,
    ids: Buffer,
}

impl DSpark {
    pub(super) fn load(m: &Model, path: &str, ctx: usize) -> Self {
        let g = Gguf::open(path);
        assert_eq!(g.get_str("general.architecture"), Some("dflash"));
        assert_eq!(
            g.get_usize_list("dflash.target_layers").as_deref(),
            Some(&TAPS[..])
        );
        assert_eq!(g.get_bool("dflash.has_markov_context"), Some(true));
        assert_eq!(g.get_bool("dflash.sample_from_anchor"), Some(false));
        assert_eq!(
            g.get_arr_bool("dflash.attention.sliding_window_pattern"),
            Some(&[true, false, true][..])
        );
        for (key, value) in [
            ("block_count", 3),
            ("block_size", 8),
            ("embedding_length", H),
            ("attention.sliding_window", 1025),
            ("attention.head_count", 24),
            ("attention.head_count_kv", 8),
        ] {
            assert_eq!(g.get_u32(&format!("dflash.{key}")), Some(value), "{key}");
        }
        assert_eq!(g.get_f32("dflash.rope.freq_base"), Some(1e6));
        assert_eq!(g.get_f32("dflash.final_logit_softcapping"), Some(30.));
        assert_eq!(
            g.get_f32("dflash.attention.layer_norm_rms_epsilon"),
            Some(1e-6)
        );
        assert_eq!(m.cfg.n_slots, 48);
        assert_eq!(m.cfg.vocab_unpadded, VOCAB as usize);
        assert_eq!(m.output.rows, VOCAB as usize);
        assert_eq!(m.output.ty, crate::gguf::ggml_type::F16);
        let metal = &m.metal;
        let weight = |name: &str, ty: u32, dims: &[u64]| {
            let info = g
                .tensor(name)
                .unwrap_or_else(|| panic!("missing DSpark tensor {name}"));
            assert_eq!(info.dims, dims, "{name}");
            assert_eq!(info.ggml_type, ty, "{name}");
            metal.buffer_from_slice_parallel(g.tensor_raw(name))
        };
        let buf = |n| metal.new_buffer_f32(n);
        let lib = metal
            .device
            .new_library_with_source(
                include_str!("../shaders/inkling2_dspark.metal"),
                &metal::CompileOptions::new(),
            )
            .expect("compile DSpark Metal");
        let pipe = |name| {
            metal
                .device
                .new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
                .unwrap()
        };
        let layers = std::array::from_fn(|i| {
            let w = |name: &str, dims: &[u64]| {
                weight(
                    &format!("blk.{i}.{name}.weight"),
                    if dims.len() == 1 { F32 } else { Q8_0 },
                    dims,
                )
            };
            Layer {
                mix: w("ctx_mix", &[4]),
                ctx_norm: w("ctx_norm", &[2304]),
                ctx_k: w("attn_k_ctx", &[2304, 1024]),
                ctx_v: w("attn_v_ctx", &[2304, 1024]),
                ctx_kn: w("attn_k_ctx_norm", &[128]),
                norm: w("attn_norm", &[2304]),
                q: w("attn_q", &[2304, 3072]),
                k: w("attn_k", &[2304, 1024]),
                v: w("attn_v", &[2304, 1024]),
                qn: w("attn_q_norm", &[128]),
                kn: w("attn_k_norm", &[128]),
                o: w("attn_output", &[3072, 2304]),
                ffn_norm: w("ffn_norm", &[2304]),
                gate: w("ffn_gate", &[2304, 9216]),
                up: w("ffn_up", &[2304, 9216]),
                down: w("ffn_down", &[9216, 2304]),
                cache_k: buf(ctx * 1024),
                cache_v: buf(ctx * 1024),
            }
        });
        Self {
            taps: std::array::from_fn(|_| buf(CHUNK * 2304)),
            layers,
            masks: weight("mask_embd.weight", F32, &[2304, 7]),
            tok_norm: weight("token_embd_norm.weight", F32, &[2304]),
            out_norm: weight("output_norm.weight", F32, &[2304]),
            ctx_mix: weight("markov_ctx_mix.weight", F32, &[4]),
            ctx_norm: weight("markov_ctx_norm.weight", F32, &[2304]),
            w1: weight("markov_w1.weight", BF16, &[256, 200058]),
            w2: weight("markov_w2.weight", BF16, &[256, 200058]),
            bias: weight("markov_w2.bias", F32, &[200058]),
            joint: weight("joint_proj.weight", BF16, &[5120, 768]),
            joint_bias: weight("joint_proj.bias", F32, &[768]),
            mix: pipe("ds_mix"),
            rope: pipe("ds_rope"),
            attention: pipe("ds_attention"),
            swiglu: pipe("ds_swiglu"),
            assemble: pipe("ds_joint"),
            update: pipe("ds_update"),
            logits: pipe("ds_logits"),
            x: buf(8 * 2304),
            norm: buf(CHUNK * 2304),
            q: buf(8 * 3072),
            k: buf(CHUNK * 1024),
            v: buf(CHUNK * 1024),
            att: buf(8 * 3072),
            proj: buf(8 * 2304),
            gate: buf(8 * 9216),
            up: buf(8 * 9216),
            context: buf(2304),
            joint_input: buf(5120),
            z: buf(768),
            markov: buf(256),
            base: buf(7 * VOCAB as usize),
            ids: buf(7),
        }
    }

    pub(super) fn capture(&self, e: &Encoder, m: &Model, visit: usize, n: u32) {
        if let Some(i) = TAPS[..3].iter().position(|&t| t == visit) {
            m.metal
                .encode_copy(e, &m.scratch.cur_chunk, 0, &self.taps[i], 0, n * H);
        }
    }

    pub(super) fn capture_output(&self, e: &Encoder, m: &Model, n: u32) {
        let out = &self.taps[3];
        m.metal.encode_mix(
            e,
            &m.scratch.blocks_chunk,
            0,
            m.n_blocks_chunk[0],
            &m.scratch.cur_chunk,
            0,
            &m.output_res_query,
            out,
            1,
            n,
            4 * H,
            H,
        );
        m.metal
            .encode_rms_norm_rows(e, out, &m.output_norm, out, n, H, m.cfg.rms_eps, H, 0, H);
    }

    // Reuse the verifier's Q8 projections. Draft KV lives separately from
    // target KV; the next injection overwrites all temporary noise positions.
    fn kv(&self, e: &Encoder, m: &Model, pos: u32, n: u32, l: &Layer, context: bool) {
        let (k, v, kn) = if context {
            (&l.ctx_k, &l.ctx_v, &l.ctx_kn)
        } else {
            (&l.k, &l.v, &l.kn)
        };
        let pipe = &m.metal.prefill.as_ref().unwrap().verify[3];
        for (w, out) in [(k, &self.k), (v, &self.v)] {
            dispatch(
                e,
                pipe,
                &[w, &self.norm, out],
                &[H, KV, n],
                (KV, n.div_ceil(4)),
                32,
            );
        }
        dispatch(e, &self.rope, &[&self.k, kn], &[pos, 8], (8, n), 32);
        let off = pos as u64 * 4096;
        assert!(off + n as u64 * 4096 <= l.cache_k.length());
        m.metal.encode_copy(e, &self.k, 0, &l.cache_k, off, n * KV);
        m.metal.encode_copy(e, &self.v, 0, &l.cache_v, off, n * KV);
    }

    pub(super) fn inject(&self, e: &Encoder, m: &Model, pos: u32, n: u32) {
        let [a, b, c, d] = &self.taps;
        let mix = |w, norm| {
            dispatch(
                e,
                &self.mix,
                &[a, b, c, d, w, &self.norm],
                &[],
                (9 * n, 1),
                64,
            );
            m.metal
                .encode_rms_norm_rows(e, &self.norm, norm, &self.norm, n, H, 1e-6, H, 0, H);
        };
        for l in &self.layers {
            mix(&l.mix, &l.ctx_norm);
            self.kv(e, m, pos, n, l, true);
        }
        mix(&self.ctx_mix, &self.ctx_norm);
        m.metal
            .encode_copy(e, &self.norm, ((n - 1) * H * 4) as u64, &self.context, 0, H);
    }

    pub(super) fn propose(&self, m: &Model, anchor: u32, len: usize) -> Vec<u32> {
        assert!((1..=7).contains(&len) && anchor < VOCAB && m.pos > 0);
        metal::objc::rc::autoreleasepool(|| {
            let n = len as u32 + 1;
            let metal = &m.metal;
            let p = metal.prefill.as_ref().unwrap();
            let cb = metal.queue.new_command_buffer();
            let e = metal.new_encoder(cb);
            let project = |w, x, y, k, r| {
                dispatch(
                    e,
                    &p.verify[3],
                    &[w, x, y],
                    &[k, r, n],
                    (r, n.div_ceil(4)),
                    32,
                )
            };
            let norm =
                |w| metal.encode_rms_norm_rows(e, &self.x, w, &self.norm, n, H, 1e-6, H, 0, H);
            metal.encode_embed_rows(e, &[anchor], &m.token_embd, &self.tok_norm, &self.x, 0);
            metal.encode_copy(e, &self.masks, 0, &self.x, (4 * H) as u64, (n - 1) * H);
            for (i, l) in self.layers.iter().enumerate() {
                norm(&l.norm);
                project(&l.q, &self.norm, &self.q, H, 3072);
                dispatch(e, &self.rope, &[&self.q, &l.qn], &[m.pos, 24], (24, n), 32);
                self.kv(e, m, m.pos, n, l, false);
                let begin = if i == 1 {
                    0
                } else {
                    m.pos.saturating_sub(1024)
                };
                dispatch(
                    e,
                    &self.attention,
                    &[&self.q, &l.cache_k, &l.cache_v, &self.att],
                    &[begin, m.pos + n],
                    (24, n),
                    32,
                );
                project(&l.o, &self.att, &self.proj, 3072, H);
                metal.encode_add(e, &self.x, &self.proj, &self.x, n * H);
                norm(&l.ffn_norm);
                project(&l.gate, &self.norm, &self.gate, H, 9216);
                project(&l.up, &self.norm, &self.up, H, 9216);
                dispatch(
                    e,
                    &self.swiglu,
                    &[&self.gate, &self.up],
                    &[],
                    (36 * n, 1),
                    256,
                );
                project(&l.down, &self.gate, &self.proj, 9216, H);
                metal.encode_add(e, &self.x, &self.proj, &self.x, n * H);
            }
            norm(&self.out_norm);
            // Position zero is the anchor. Only the seven mask positions
            // contribute base logits, in groups of up to four.
            for start in (0..n - 1).step_by(4) {
                let count = (n - 1 - start).min(4);
                metal.encode_copy(
                    e,
                    &self.norm,
                    ((start + 1) * H * 4) as u64,
                    &self.x,
                    0,
                    count * H,
                );
                dispatch(
                    e,
                    &p.verify_head,
                    &[&m.output.buf, &self.x, &m.scratch.out_moe],
                    &[VOCAB, count],
                    (VOCAB.div_ceil(4), 1),
                    32,
                );
                metal.encode_copy(
                    e,
                    &m.scratch.out_moe,
                    0,
                    &self.base,
                    (start * VOCAB * 4) as u64,
                    count * VOCAB,
                );
            }
            for step in 0..n - 1 {
                dispatch(
                    e,
                    &self.assemble,
                    &[
                        &self.ids,
                        &self.w1,
                        &self.norm,
                        &self.context,
                        &self.joint_input,
                    ],
                    &[step, anchor],
                    (9, 1),
                    256,
                );
                dispatch(
                    e,
                    &p.verify[2],
                    &[&self.joint, &self.joint_input, &self.z],
                    &[5120, 768, 1],
                    (768, 1),
                    32,
                );
                dispatch(
                    e,
                    &self.update,
                    &[&self.z, &self.joint_bias, &self.joint_input, &self.markov],
                    &[],
                    (1, 1),
                    256,
                );
                dispatch(
                    e,
                    &self.logits,
                    &[
                        &self.w2,
                        &self.bias,
                        &self.markov,
                        &self.base,
                        &m.scratch.logits,
                    ],
                    &[step],
                    (VOCAB, 1),
                    32,
                );
                metal.encode_argmax_at(e, &m.scratch.logits, 0, &self.ids, step as u64 * 4, VOCAB);
            }
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.status() == metal::MTLCommandBufferStatus::Completed);
            // The only readback in the entire draft block.
            let ids = unsafe { std::slice::from_raw_parts(self.ids.contents().cast::<u32>(), len) };
            assert!(ids.iter().all(|&id| id < VOCAB));
            ids.to_vec()
        })
    }
}
