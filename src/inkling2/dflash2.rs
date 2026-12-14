//! DFlash 2 drafting for Inkling 2 Mini.
//!
//! Each committed target row is fused through `fc`, normalized, and injected
//! into five draft KV caches. A proposal evaluates `[anchor, MASK ...]` as one
//! non-causal block, then walks the trained top-16 selector lattice.

use super::{prefill::dispatch, Inkling2GpuModel as Model};
use crate::gguf::{
    ggml_type::{F16, F32, IQ4_XS, Q8_0},
    Gguf,
};
use metal::{Buffer, ComputeCommandEncoderRef as Encoder, ComputePipelineState as Pipe};

const H: u32 = 2304;
const QDIM: u32 = 4096;
const KVDIM: u32 = 1024;
const FF: u32 = 6912;
const PROJECTED: u32 = 576;
const GROUPS: u32 = 144;
const RANK: u32 = 256;
const TOPK: u32 = 16;
const BLOCK: u32 = 8;
const VOCAB: u32 = 200058;
const MASK_TOKEN: u32 = 200056;
const TAPS: [usize; 4] = [5, 23, 41, 48];

struct Layer {
    norm: Buffer,
    conv_proj: Buffer,
    conv_base: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    o: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    ffn_norm: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    ffn_conv_proj: Buffer,
    ffn_conv_base: Buffer,
    cache_k: Buffer,
    cache_v: Buffer,
}

pub(super) struct Draft2 {
    taps: [Buffer; 4],
    fc: Buffer,
    fc_norm: Buffer,
    has_fc_norm: bool,
    encoder_norm: Buffer,
    token_norm: Buffer,
    output_norm: Buffer,
    head_iq4: Buffer,
    selector_hidden: Buffer,
    selector_previous: Buffer,
    selector_next: Buffer,
    layers: [Layer; 5],
    features_pipe: Pipe,
    scale_pipe: Pipe,
    conv_pipe: Pipe,
    selector_pipe: Pipe,
    previous_pipe: Pipe,
    rope_pipe: Pipe,
    attention_pipe: Pipe,
    swiglu_pipe: Pipe,
    head_iq4_pipe: Pipe,
    topk_pipe: Pipe,
    feature_input: Buffer,
    fused: Buffer,
    dynamic: Buffer,
    norm: Buffer,
    conv: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attention: Buffer,
    projection: Buffer,
    gate: Buffer,
    up: Buffer,
    x: Buffer,
    logits: Buffer,
    candidates: Buffer,
    unary: Buffer,
    selector_gate: Buffer,
    previous: Buffer,
    scores: Buffer,
    ctx: usize,
    eps: f32,
    rope_base: f32,
    window: u32,
    kq_scale: f32,
    embedding_scale: f32,
    logit_scale: f32,
    softcap: f32,
}

impl Draft2 {
    pub(super) fn load(m: &Model, g: &Gguf, ctx: usize) -> Self {
        assert_eq!(g.get_str("general.architecture"), Some("dflash"));
        assert_eq!(
            g.get_usize_list("dflash.target_layers").as_deref(),
            Some(&TAPS[..])
        );
        assert_eq!(g.get_u32("dflash.block_count"), Some(5));
        assert_eq!(g.get_u32("dflash.block_size"), Some(BLOCK));
        assert_eq!(g.get_u32("dflash.embedding_length"), Some(H));
        assert_eq!(g.get_u32("dflash.feed_forward_length"), Some(FF));
        assert_eq!(g.get_u32("dflash.attention.head_count"), Some(32));
        assert_eq!(g.get_u32("dflash.attention.head_count_kv"), Some(8));
        assert_eq!(g.get_u32("dflash.selector_rank"), Some(RANK));
        assert_eq!(g.get_u32("dflash.selector_top_k"), Some(TOPK));
        assert_eq!(g.get_u32("dflash.conv_kernel_size"), Some(2));
        assert_eq!(g.get_u32("dflash.conv_group_size"), Some(16));
        assert_eq!(g.get_bool("dflash.attention.causal"), Some(false));
        assert_eq!(
            g.get_bool("dflash.selector_softcap_after_correction"),
            Some(true)
        );
        assert_eq!(g.get_u32("tokenizer.ggml.mask_token_id"), Some(MASK_TOKEN));
        assert!(ctx >= BLOCK as usize);
        assert_eq!(m.cfg.n_slots, 48);
        assert_eq!(m.cfg.vocab_unpadded, VOCAB as usize);
        assert_eq!(m.output.rows, VOCAB as usize);
        assert_eq!(m.output.ty, F16);

        let eps = g
            .get_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let rope_base = g.get_f32("dflash.rope.freq_base").unwrap_or(10000.0);
        let window = g.get_u32("dflash.attention.sliding_window").unwrap_or(2048);
        let attention_scale = g.get_f32("dflash.attention.scale").unwrap_or(0.0);
        let kq_scale = if attention_scale != 0.0 {
            attention_scale
        } else {
            1.0 / 128.0f32.sqrt()
        };
        let embedding_scale = g.get_f32("dflash.embedding_scale").unwrap_or(0.0);
        let logit_scale = g.get_f32("dflash.logit_scale").unwrap_or(0.0);
        let softcap = g.get_f32("dflash.final_logit_softcapping").unwrap_or(30.0);

        let metal = &m.metal;
        let weight = |name: &str, ty: u32, dims: &[u64]| {
            let info = g
                .tensor(name)
                .unwrap_or_else(|| panic!("missing DFlash 2 tensor {name}"));
            assert_eq!(info.dims, dims, "{name}");
            assert_eq!(info.ggml_type, ty, "{name}");
            metal.buffer_from_slice_parallel(g.tensor_raw(name))
        };
        let buf = |n| metal.new_buffer_f32(n);
        let lib = metal
            .device
            .new_library_with_source(
                include_str!("../shaders/inkling2_dflash2.metal"),
                &metal::CompileOptions::new(),
            )
            .expect("compile DFlash 2 Metal");
        let pipe = |name| {
            metal
                .device
                .new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
                .unwrap()
        };
        let layers = std::array::from_fn(|i| {
            let w =
                |name: &str, ty: u32, dims: &[u64]| weight(&format!("blk.{i}.{name}"), ty, dims);
            Layer {
                norm: w("attn_norm.weight", F32, &[H as u64]),
                conv_proj: w("attn_conv_proj.weight", Q8_0, &[H as u64, PROJECTED as u64]),
                conv_base: w("attn_conv_base", F32, &[H as u64, 2, 2]),
                q: w("attn_q.weight", Q8_0, &[H as u64, QDIM as u64]),
                k: w("attn_k.weight", Q8_0, &[H as u64, KVDIM as u64]),
                v: w("attn_v.weight", Q8_0, &[H as u64, KVDIM as u64]),
                o: w("attn_output.weight", Q8_0, &[QDIM as u64, H as u64]),
                q_norm: w("attn_q_norm.weight", F32, &[128]),
                k_norm: w("attn_k_norm.weight", F32, &[128]),
                ffn_norm: w("ffn_norm.weight", F32, &[H as u64]),
                gate: w("ffn_gate.weight", Q8_0, &[H as u64, FF as u64]),
                up: w("ffn_up.weight", Q8_0, &[H as u64, FF as u64]),
                down: w("ffn_down.weight", Q8_0, &[FF as u64, H as u64]),
                ffn_conv_proj: w("ffn_conv_proj.weight", Q8_0, &[H as u64, PROJECTED as u64]),
                ffn_conv_base: w("ffn_conv_base", F32, &[H as u64, 2, 2]),
                cache_k: buf(ctx * KVDIM as usize),
                cache_v: buf(ctx * KVDIM as usize),
            }
        });
        let has_fc_norm = g.tensor("fc_norm.weight").is_some();
        let fc_norm = if has_fc_norm {
            weight("fc_norm.weight", F32, &[H as u64, 4])
        } else {
            buf(H as usize)
        };
        Self {
            taps: std::array::from_fn(|_| buf(super::forward::CHUNK * H as usize)),
            fc: weight("fc.weight", Q8_0, &[4 * H as u64, H as u64]),
            fc_norm,
            has_fc_norm,
            encoder_norm: weight("enc.output_norm.weight", F32, &[H as u64]),
            token_norm: weight("token_embd_norm.weight", F32, &[H as u64]),
            output_norm: weight("output_norm.weight", F32, &[H as u64]),
            head_iq4: {
                let info = m
                    .gguf
                    .tensor("output.weight")
                    .expect("target output.weight");
                assert_eq!(info.ggml_type, IQ4_XS);
                assert_eq!(info.dims[0], H as u64);
                assert!(info.dims[1] >= VOCAB as u64);
                metal.buffer_from_slice_no_copy(m.gguf.tensor_raw("output.weight"))
            },
            selector_hidden: weight("selector_hidden.weight", Q8_0, &[H as u64, RANK as u64]),
            selector_previous: weight(
                "selector_predecessor.weight",
                Q8_0,
                &[RANK as u64, VOCAB as u64],
            ),
            selector_next: weight(
                "selector_successor.weight",
                Q8_0,
                &[RANK as u64, VOCAB as u64],
            ),
            layers,
            features_pipe: pipe("df2_features"),
            scale_pipe: pipe("df2_scale"),
            conv_pipe: pipe("df2_conv"),
            selector_pipe: pipe("df2_selector"),
            previous_pipe: pipe("df2_previous"),
            rope_pipe: pipe("df2_rope"),
            attention_pipe: pipe("df2_attention"),
            swiglu_pipe: pipe("df2_swiglu"),
            head_iq4_pipe: pipe("df2_head_iq4xs"),
            topk_pipe: pipe("df2_topk"),
            feature_input: buf(super::forward::CHUNK * 4 * H as usize),
            fused: buf(super::forward::CHUNK * H as usize),
            dynamic: buf(BLOCK as usize * PROJECTED as usize),
            norm: buf(BLOCK as usize * H as usize),
            conv: buf(BLOCK as usize * H as usize),
            q: buf(BLOCK as usize * QDIM as usize),
            k: buf(super::forward::CHUNK * KVDIM as usize),
            v: buf(super::forward::CHUNK * KVDIM as usize),
            attention: buf(BLOCK as usize * QDIM as usize),
            projection: buf(BLOCK as usize * H as usize),
            gate: buf(BLOCK as usize * FF as usize),
            up: buf(BLOCK as usize * FF as usize),
            x: buf(BLOCK as usize * H as usize),
            logits: buf(BLOCK as usize * VOCAB as usize),
            candidates: buf(BLOCK as usize * TOPK as usize),
            unary: buf(BLOCK as usize * TOPK as usize),
            selector_gate: buf(BLOCK as usize * RANK as usize),
            previous: buf(BLOCK as usize * TOPK as usize),
            scores: buf(BLOCK as usize * (TOPK * TOPK) as usize),
            ctx,
            eps,
            rope_base,
            window,
            kq_scale,
            embedding_scale,
            logit_scale,
            softcap,
        }
    }

    fn project(
        &self,
        m: &Model,
        e: &Encoder,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        k: u32,
        rows: u32,
        n: u32,
    ) {
        let pipelines = m.metal.prefill.as_ref().unwrap();
        if pipelines.verify_q8_mma_on && (2..=8).contains(&n) {
            super::prefill::dispatch_q8_mma(e, pipelines, w, x, y, k, rows, n);
            return;
        }
        let (pipeline, per) = if (5..=8).contains(&n) {
            (&pipelines.verify8[3], 8)
        } else {
            (&pipelines.verify[3], 4)
        };
        dispatch(
            e,
            pipeline,
            &[w, x, y],
            &[k, rows, n],
            (rows, n.div_ceil(per)),
            32,
        );
    }

    fn scale(&self, e: &Encoder, x: &Buffer, n: u32, scale: f32) {
        if scale != 0.0 {
            dispatch(
                e,
                &self.scale_pipe,
                &[x],
                &[n, scale.to_bits()],
                (n.div_ceil(256), 1),
                256,
            );
        }
    }

    fn encode_features(&self, e: &Encoder, rows: u32) {
        dispatch(
            e,
            &self.features_pipe,
            &[
                &self.taps[0],
                &self.taps[1],
                &self.taps[2],
                &self.taps[3],
                &self.fc_norm,
                &self.feature_input,
            ],
            &[u32::from(self.has_fc_norm), self.eps.to_bits()],
            (rows, 4),
            256,
        );
    }

    fn encode_conv(
        &self,
        e: &Encoder,
        x: &Buffer,
        dynamic: &Buffer,
        base: &Buffer,
        out: &Buffer,
        n: u32,
        side: u32,
    ) {
        dispatch(
            e,
            &self.conv_pipe,
            &[x, dynamic, base, out],
            &[n, side],
            (H.div_ceil(128), n),
            128,
        );
    }

    fn encode_rope(&self, e: &Encoder, x: &Buffer, norm: &Buffer, pos: u32, heads: u32, rows: u32) {
        dispatch(
            e,
            &self.rope_pipe,
            &[x, norm],
            &[pos, heads, self.rope_base.to_bits(), self.eps.to_bits()],
            (heads, rows),
            32,
        );
    }

    fn encode_attention(&self, e: &Encoder, layer: &Layer, pos0: u32, rows: u32) {
        dispatch(
            e,
            &self.attention_pipe,
            &[&self.q, &layer.cache_k, &layer.cache_v, &self.attention],
            &[pos0, pos0 + rows, self.window, self.kq_scale.to_bits()],
            (32, rows),
            32,
        );
    }

    fn encode_head(&self, m: &Model, e: &Encoder, rows: u32) {
        if std::env::var("INK2_DF2_HEAD_F16").as_deref() != Ok("1") {
            dispatch(
                e,
                &self.head_iq4_pipe,
                &[&self.head_iq4, &self.norm, &self.logits],
                &[VOCAB, rows],
                (VOCAB, rows.div_ceil(8)),
                32,
            );
            return;
        }
        let pipeline = &m.metal.prefill.as_ref().unwrap().verify_head;
        for start in (0..rows).step_by(4) {
            let count = (rows - start).min(4);
            e.set_compute_pipeline_state(pipeline);
            e.set_buffer(0, Some(&m.output.buf), 0);
            e.set_buffer(1, Some(&self.norm), (start * H * 4) as u64);
            e.set_buffer(2, Some(&self.logits), (start * VOCAB * 4) as u64);
            e.set_bytes(3, 4, &VOCAB as *const u32 as *const _);
            e.set_bytes(4, 4, &count as *const u32 as *const _);
            e.dispatch_thread_groups(
                metal::MTLSize {
                    width: VOCAB.div_ceil(4) as u64,
                    height: 1,
                    depth: 1,
                },
                metal::MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    fn encode_swiglu(&self, e: &Encoder, rows: u32) {
        let n = FF * rows;
        dispatch(
            e,
            &self.swiglu_pipe,
            &[&self.gate, &self.up],
            &[n],
            (n.div_ceil(256), 1),
            256,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_selector(
        &self,
        e: &Encoder,
        candidates: &Buffer,
        unary: &Buffer,
        gate: &Buffer,
        previous: &Buffer,
        scores: &Buffer,
        n_previous: u32,
        from: u32,
        to: u32,
    ) {
        for pos in from..to {
            dispatch(
                e,
                &self.selector_pipe,
                &[
                    &self.selector_next,
                    &self.selector_previous,
                    candidates,
                    unary,
                    gate,
                    previous,
                    scores,
                ],
                &[pos, n_previous, TOPK, self.softcap.to_bits()],
                (1, 1),
                64,
            );
        }
    }

    pub(super) fn capture(&self, e: &Encoder, m: &Model, visit: usize, n: u32) {
        if let Some(i) = TAPS[..3].iter().position(|&tap| tap == visit) {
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

    pub(super) fn commit_kv(&self, e: &Encoder, m: &Model, pos: u32, rows: u32) {
        if rows == 0 {
            return;
        }
        assert!((pos + rows) as usize <= self.ctx);
        self.encode_features(e, rows);
        self.project(
            m,
            e,
            &self.fc,
            &self.feature_input,
            &self.fused,
            4 * H,
            H,
            rows,
        );
        m.metal.encode_rms_norm_rows(
            e,
            &self.fused,
            &self.encoder_norm,
            &self.fused,
            rows,
            H,
            self.eps,
            H,
            0,
            H,
        );
        for layer in &self.layers {
            self.project(m, e, &layer.k, &self.fused, &self.k, H, KVDIM, rows);
            self.project(m, e, &layer.v, &self.fused, &self.v, H, KVDIM, rows);
            self.encode_rope(e, &self.k, &layer.k_norm, pos, 8, rows);
            let offset = pos as u64 * KVDIM as u64 * 4;
            m.metal
                .encode_copy(e, &self.k, 0, &layer.cache_k, offset, rows * KVDIM);
            m.metal
                .encode_copy(e, &self.v, 0, &layer.cache_v, offset, rows * KVDIM);
        }
    }

    pub(super) fn propose(&self, m: &Model, anchor: u32, len: usize, pos0: u32) -> Vec<u32> {
        assert!((1..=7).contains(&len) && anchor < VOCAB);
        assert_eq!(pos0, m.pos);
        let rows = len as u32 + 1;
        assert!(pos0 + rows <= self.ctx as u32);
        metal::objc::rc::autoreleasepool(|| {
            let metal = &m.metal;
            let mut tokens = [MASK_TOKEN; BLOCK as usize];
            tokens[0] = anchor;
            let cb = metal.queue.new_command_buffer();
            let e = metal.new_encoder(cb);
            metal.encode_embed_rows(
                e,
                &tokens[..rows as usize],
                &m.token_embd,
                &self.token_norm,
                &self.x,
                0,
            );
            self.scale(e, &self.x, rows * H, self.embedding_scale);

            for layer in &self.layers {
                metal.encode_rms_norm_rows(
                    e,
                    &self.x,
                    &layer.norm,
                    &self.norm,
                    rows,
                    H,
                    self.eps,
                    H,
                    0,
                    H,
                );
                self.project(
                    m,
                    e,
                    &layer.conv_proj,
                    &self.norm,
                    &self.dynamic,
                    H,
                    PROJECTED,
                    rows,
                );
                self.encode_conv(
                    e,
                    &self.norm,
                    &self.dynamic,
                    &layer.conv_base,
                    &self.conv,
                    rows,
                    0,
                );

                self.project(m, e, &layer.q, &self.conv, &self.q, H, QDIM, rows);
                self.project(m, e, &layer.k, &self.conv, &self.k, H, KVDIM, rows);
                self.project(m, e, &layer.v, &self.conv, &self.v, H, KVDIM, rows);
                self.encode_rope(e, &self.q, &layer.q_norm, pos0, 32, rows);
                self.encode_rope(e, &self.k, &layer.k_norm, pos0, 8, rows);
                let offset = pos0 as u64 * KVDIM as u64 * 4;
                metal.encode_copy(e, &self.k, 0, &layer.cache_k, offset, rows * KVDIM);
                metal.encode_copy(e, &self.v, 0, &layer.cache_v, offset, rows * KVDIM);
                self.encode_attention(e, layer, pos0, rows);

                self.project(
                    m,
                    e,
                    &layer.o,
                    &self.attention,
                    &self.projection,
                    QDIM,
                    H,
                    rows,
                );
                self.encode_conv(
                    e,
                    &self.projection,
                    &self.dynamic,
                    &layer.conv_base,
                    &self.conv,
                    rows,
                    1,
                );
                metal.encode_add(e, &self.x, &self.conv, &self.x, rows * H);

                metal.encode_rms_norm_rows(
                    e,
                    &self.x,
                    &layer.ffn_norm,
                    &self.norm,
                    rows,
                    H,
                    self.eps,
                    H,
                    0,
                    H,
                );
                self.project(
                    m,
                    e,
                    &layer.ffn_conv_proj,
                    &self.norm,
                    &self.dynamic,
                    H,
                    PROJECTED,
                    rows,
                );
                self.encode_conv(
                    e,
                    &self.norm,
                    &self.dynamic,
                    &layer.ffn_conv_base,
                    &self.conv,
                    rows,
                    0,
                );
                self.project(m, e, &layer.gate, &self.conv, &self.gate, H, FF, rows);
                self.project(m, e, &layer.up, &self.conv, &self.up, H, FF, rows);
                self.encode_swiglu(e, rows);
                self.project(m, e, &layer.down, &self.gate, &self.projection, FF, H, rows);
                self.encode_conv(
                    e,
                    &self.projection,
                    &self.dynamic,
                    &layer.ffn_conv_base,
                    &self.conv,
                    rows,
                    1,
                );
                metal.encode_add(e, &self.x, &self.conv, &self.x, rows * H);
            }

            metal.encode_rms_norm_rows(
                e,
                &self.x,
                &self.output_norm,
                &self.norm,
                rows,
                H,
                self.eps,
                H,
                0,
                H,
            );
            self.encode_head(m, e, rows);
            self.scale(e, &self.logits, rows * VOCAB, self.logit_scale);
            dispatch(
                e,
                &self.topk_pipe,
                &[&self.logits, &self.candidates, &self.unary],
                &[VOCAB, TOPK],
                (rows, 1),
                1024,
            );
            self.project(
                m,
                e,
                &self.selector_hidden,
                &self.norm,
                &self.selector_gate,
                H,
                RANK,
                rows,
            );
            dispatch(
                e,
                &self.previous_pipe,
                &[&self.candidates, &self.previous],
                &[anchor, rows],
                (rows, 1),
                32,
            );
            self.encode_selector(
                e,
                &self.candidates,
                &self.unary,
                &self.selector_gate,
                &self.previous,
                &self.scores,
                1,
                1,
                2,
            );
            if rows > 2 {
                self.encode_selector(
                    e,
                    &self.candidates,
                    &self.unary,
                    &self.selector_gate,
                    &self.previous,
                    &self.scores,
                    TOPK,
                    2,
                    rows,
                );
            }
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);

            let candidates = read_u32(&self.candidates, (BLOCK * TOPK) as usize);
            let out = self.walk(&candidates, rows);
            if std::env::var("INK2_DF2_DEBUG").is_ok() {
                let unary = read_f32(&self.unary, (BLOCK * TOPK) as usize);
                println!("df2 pos0={pos0} anchor={anchor} rows={rows}");
                for pos in 0..rows as usize {
                    let base = pos * TOPK as usize;
                    println!(
                        "  pos={pos} candidates={:?} top_logit={:.4}",
                        &candidates[base..base + 4],
                        unary[base]
                    );
                }
                println!("  walked={out:?}");
            }
            out
        })
    }

    fn walk(&self, candidates: &[u32], rows: u32) -> Vec<u32> {
        let scores = read_f32(&self.scores, (BLOCK * TOPK * TOPK) as usize);
        let mut result = Vec::with_capacity(rows as usize - 1);
        let mut previous = 0usize;
        for pos in 1..rows as usize {
            let base = (pos * TOPK as usize + previous) * TOPK as usize;
            previous = scores[base..base + TOPK as usize]
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i)
                .unwrap();
            result.push(candidates[pos * TOPK as usize + previous]);
        }
        assert!(result.iter().all(|&id| id < VOCAB));
        result
    }

    pub(super) fn selftest_inject(&self, g: &Gguf, m: &Model) {
        let h = H as usize;
        let source: Vec<Vec<f32>> = (0..4)
            .map(|tap| {
                (0..super::forward::CHUNK * h)
                    .map(|i| ((i * (tap + 3) % 97) as f32 - 48.0) / 64.0)
                    .collect()
            })
            .collect();
        for (tap, values) in self.taps.iter().zip(&source) {
            write_f32(tap, values);
        }
        let rows = 3u32;
        let cb = m.metal.queue.new_command_buffer();
        let e = m.metal.new_encoder(cb);
        self.commit_kv(e, m, 0, rows);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);

        let features = read_f32(&self.feature_input, rows as usize * 4 * h);
        let fused = read_f32(&self.fused, rows as usize * h);
        let encoder_norm = read_f32(&self.encoder_norm, h);
        let fc_norm = self.has_fc_norm.then(|| read_f32(&self.fc_norm, 4 * h));
        let raw = g.tensor_raw("fc.weight");
        let mut worst = 0.0f32;
        for token in 0..rows as usize {
            for tap in 0..4 {
                let original = &source[tap][token * h..(token + 1) * h];
                let got = &features[(token * 4 + tap) * h..(token * 4 + tap + 1) * h];
                let inverse = (original.iter().map(|x| x * x).sum::<f32>() / H as f32 + self.eps)
                    .sqrt()
                    .recip();
                for i in [0usize, 1, 17, 100, 2303] {
                    let want = fc_norm.as_ref().map_or(original[i], |norm| {
                        original[i] * inverse * norm[tap * h + i]
                    });
                    worst = worst.max((want - got[i]).abs());
                }
            }
            let input = &features[token * 4 * h..(token + 1) * 4 * h];
            let fc: Vec<f32> = (0..h)
                .map(|row| {
                    (0..4 * h)
                        .map(|col| q8_component(raw, 4 * h, row, col) * input[col])
                        .sum()
                })
                .collect();
            let inverse = (fc.iter().map(|x| x * x).sum::<f32>() / H as f32 + self.eps)
                .sqrt()
                .recip();
            for row in [0usize, 1, 100, 2303] {
                let want = fc[row] * inverse * encoder_norm[row];
                worst = worst.max((want - fused[token * h + row]).abs());
            }
        }
        println!("  [D2] feature gather + fc + encoder norm: max_abs={worst:.3e}");
        assert!(worst < 3e-2, "DFlash 2 injection check failed: {worst}");
    }

    pub(super) fn selftest(&self, g: &Gguf, m: &Model) {
        self.selftest_conv(m);
        self.selftest_rope(m);
        self.selftest_attention(m);
        self.selftest_swiglu(m);
        self.selftest_head(m);
        self.selftest_topk(m);
        self.selftest_selector(g, m);
    }

    fn selftest_conv(&self, m: &Model) {
        let layer = &self.layers[0];
        let n = BLOCK as usize * H as usize;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let nd = BLOCK as usize * PROJECTED as usize;
        let dynamic: Vec<f32> = (0..nd)
            .map(|i| ((i * 11 % 53) as f32 - 26.0) / 32.0)
            .collect();
        write_f32(&self.x, &x);
        write_f32(&self.dynamic, &dynamic);
        let base = read_f32(&layer.conv_base, H as usize * 4);
        for side in 0..2u32 {
            let cb = m.metal.queue.new_command_buffer();
            let e = m.metal.new_encoder(cb);
            self.encode_conv(
                e,
                &self.x,
                &self.dynamic,
                &layer.conv_base,
                &self.conv,
                BLOCK,
                side,
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let got = read_f32(&self.conv, n);
            let mut worst = 0.0f32;
            for token in 0..BLOCK as usize {
                for channel in 0..H as usize {
                    let mut want = 0.0;
                    for tap in 0..2usize.min(token + 1) {
                        let index = token * PROJECTED as usize
                            + channel / 16
                            + GROUPS as usize * (tap + 2 * side as usize);
                        want += (dynamic[index]
                            + base[channel + H as usize * (tap + 2 * side as usize)])
                            * x[(token - tap) * H as usize + channel];
                    }
                    worst = worst.max((want - got[token * H as usize + channel]).abs());
                }
            }
            println!("  [D2] conv side={side}: max_abs={worst:.3e}");
            assert!(worst < 3e-5, "DFlash 2 convolution check failed");
        }
    }

    fn selftest_rope(&self, m: &Model) {
        let rows = 2u32;
        let n = rows as usize * QDIM as usize;
        let input: Vec<f32> = (0..n)
            .map(|i| ((i * 19 % 89) as f32 - 44.0) / 32.0)
            .collect();
        write_f32(&self.q, &input);
        let weights = read_f32(&self.layers[0].q_norm, 128);
        let pos0 = 3u32;
        let cb = m.metal.queue.new_command_buffer();
        let e = m.metal.new_encoder(cb);
        self.encode_rope(e, &self.q, &self.layers[0].q_norm, pos0, 32, rows);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let got = read_f32(&self.q, n);
        let mut worst = 0.0f32;
        for token in 0..rows as usize {
            for head in 0..32usize {
                let base = token * QDIM as usize + head * 128;
                let inverse = (input[base..base + 128].iter().map(|x| x * x).sum::<f32>() / 128.0
                    + self.eps)
                    .sqrt()
                    .recip();
                for j in 0..64usize {
                    let theta = (pos0 as usize + token) as f32
                        * self.rope_base.powf(-((2 * j) as f32) / 128.0);
                    let a = input[base + j] * inverse * weights[j];
                    let b = input[base + j + 64] * inverse * weights[j + 64];
                    for (index, want) in [
                        (base + j, a * theta.cos() - b * theta.sin()),
                        (base + j + 64, b * theta.cos() + a * theta.sin()),
                    ] {
                        worst = worst.max((want - got[index]).abs());
                    }
                }
            }
        }
        println!("  [D2] q norm + rope: max_abs={worst:.3e}");
        assert!(worst < 3e-5, "DFlash 2 RoPE check failed");
    }

    fn selftest_attention(&self, m: &Model) {
        let layer = &self.layers[0];
        let rows = 2u32;
        let q: Vec<f32> = (0..rows as usize * QDIM as usize)
            .map(|i| ((i * 7 % 43) as f32 - 21.0) / 16.0)
            .collect();
        let k: Vec<f32> = (0..rows as usize * KVDIM as usize)
            .map(|i| ((i * 13 % 47) as f32 - 23.0) / 24.0)
            .collect();
        let v: Vec<f32> = (0..rows as usize * KVDIM as usize)
            .map(|i| ((i * 17 % 41) as f32 - 20.0) / 20.0)
            .collect();
        write_f32(&self.q, &q);
        write_f32(&layer.cache_k, &k);
        write_f32(&layer.cache_v, &v);
        let cb = m.metal.queue.new_command_buffer();
        let e = m.metal.new_encoder(cb);
        self.encode_attention(e, layer, 0, rows);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let got = read_f32(&self.attention, q.len());
        let mut worst = 0.0f32;
        for token in 0..rows as usize {
            for head in 0..32usize {
                let kv_head = head / 4;
                let mut scores = [0.0f32; 2];
                for t in 0..rows as usize {
                    for j in 0..128usize {
                        scores[t as usize] += q[(token * 32 + head) * 128 + j]
                            * k[(t as usize * 8 + kv_head) * 128 + j]
                            * self.kq_scale;
                    }
                }
                let peak = scores[0].max(scores[1]);
                let weights = scores.map(|score| (score - peak).exp());
                let sum = weights[0] + weights[1];
                for j in 0..128usize {
                    let want = (0..rows as usize)
                        .map(|t| weights[t as usize] * v[(t as usize * 8 + kv_head) * 128 + j])
                        .sum::<f32>()
                        / sum;
                    worst = worst.max((want - got[(token * 32 + head) * 128 + j]).abs());
                }
            }
        }
        println!("  [D2] non-causal GQA attention: max_abs={worst:.3e}");
        assert!(worst < 5e-5, "DFlash 2 attention check failed");
    }

    fn selftest_swiglu(&self, m: &Model) {
        let rows = 2u32;
        let n = (FF * rows) as usize;
        let gate: Vec<f32> = (0..=n)
            .map(|i| {
                if i == n {
                    12345.0
                } else {
                    ((i * 5 % 31) as f32 - 15.0) / 8.0
                }
            })
            .collect();
        let up: Vec<f32> = (0..n).map(|i| ((i * 3 % 29) as f32 - 14.0) / 7.0).collect();
        write_f32(&self.gate, &gate);
        write_f32(&self.up, &up);
        let cb = m.metal.queue.new_command_buffer();
        let e = m.metal.new_encoder(cb);
        self.encode_swiglu(e, rows);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let got = read_f32(&self.gate, n + 1);
        let mut worst = 0.0f32;
        for i in 0..n {
            let want = up[i] * gate[i] / (1.0 + (-gate[i]).exp());
            worst = worst.max((want - got[i]).abs());
        }
        println!(
            "  [D2] bounded SwiGLU: max_abs={worst:.3e} sentinel={}",
            got[n]
        );
        assert!(
            worst < 2e-6 && got[n] == 12345.0,
            "DFlash 2 SwiGLU check failed"
        );
    }

    fn selftest_head(&self, m: &Model) {
        let rows = BLOCK;
        let input: Vec<f32> = (0..rows as usize * H as usize)
            .map(|i| ((i * 23 % 67) as f32 - 33.0) / 48.0)
            .collect();
        write_f32(&self.norm, &input);
        let cb = m.metal.queue.new_command_buffer();
        let e = m.metal.new_encoder(cb);
        self.encode_head(m, e, rows);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);
        let logits = read_f32(&self.logits, rows as usize * VOCAB as usize);
        let head = unsafe {
            std::slice::from_raw_parts(
                m.output.buf.contents().cast::<u16>(),
                VOCAB as usize * H as usize,
            )
        };
        let mut worst = 0.0f32;
        for token in 0..rows as usize {
            let x = &input[token * H as usize..(token + 1) * H as usize];
            for id in [0usize, 13, 198, 1000, 4326, 200057] {
                let cpu: f32 = (0..H as usize)
                    .map(|i| f16_to_f32(head[id * H as usize + i]) * x[i])
                    .sum();
                worst = worst.max((cpu - logits[token * VOCAB as usize + id]).abs());
            }
        }
        println!("  [D2] eight-row shared LM head: max_abs={worst:.3e}");
        assert!(worst < 3e-2, "DFlash 2 LM head check failed");
    }

    fn selftest_topk(&self, m: &Model) {
        let mut logits = vec![-1000.0f32; VOCAB as usize];
        for (i, x) in logits.iter_mut().enumerate() {
            *x += (i % 101) as f32 * 1e-4;
        }
        let expected: Vec<u32> = (0..TOPK).map(|i| 1000 + i * 7919).collect();
        for (rank, &id) in expected.iter().enumerate() {
            logits[id as usize] = 100.0 - rank as f32;
        }
        write_f32(&self.logits, &logits);
        let cb = m.metal.queue.new_command_buffer();
        let e = m.metal.new_encoder(cb);
        dispatch(
            e,
            &self.topk_pipe,
            &[&self.logits, &self.candidates, &self.unary],
            &[VOCAB, TOPK],
            (1, 1),
            1024,
        );
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let got = read_u32(&self.candidates, TOPK as usize);
        println!("  [D2] top-16: ids_match={}", got == expected);
        assert_eq!(got, expected, "DFlash 2 top-k check failed");
    }

    fn selftest_selector(&self, g: &Gguf, m: &Model) {
        let ids: Vec<u32> = (0..TOPK).map(|i| 1000 + i * 7).collect();
        let previous: Vec<u32> = (0..TOPK).map(|i| 50 + i * 3).collect();
        let unary: Vec<f32> = (0..TOPK).map(|i| i as f32 * 0.125 - 1.0).collect();
        let gate: Vec<f32> = (0..RANK)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 16.0)
            .collect();
        let candidates = m.metal.new_buffer_f32(TOPK as usize);
        let unary_buf = m.metal.new_buffer_f32(TOPK as usize);
        let previous_buf = m.metal.new_buffer_f32(TOPK as usize);
        let gate_buf = m.metal.new_buffer_f32(RANK as usize);
        write_u32(&candidates, &ids);
        write_u32(&previous_buf, &previous);
        write_f32(&unary_buf, &unary);
        write_f32(&gate_buf, &gate);
        let cb = m.metal.queue.new_command_buffer();
        let e = m.metal.new_encoder(cb);
        self.encode_selector(
            e,
            &candidates,
            &unary_buf,
            &gate_buf,
            &previous_buf,
            &self.scores,
            TOPK,
            0,
            1,
        );
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let got = read_f32(&self.scores, (TOPK * TOPK) as usize);
        let next = g.tensor_raw("selector_successor.weight");
        let prev = g.tensor_raw("selector_predecessor.weight");
        let mut worst = 0.0f32;
        for j in 0..TOPK as usize {
            let condition: Vec<f32> = (0..RANK as usize)
                .map(|r| q8_component(prev, RANK as usize, previous[j] as usize, r) * gate[r])
                .collect();
            for k in 0..TOPK as usize {
                let dot: f32 = (0..RANK as usize)
                    .map(|r| q8_component(next, RANK as usize, ids[k] as usize, r) * condition[r])
                    .sum();
                let want = self.softcap * ((dot + unary[k]) / self.softcap).tanh();
                worst = worst.max((want - got[j * TOPK as usize + k]).abs());
            }
        }
        println!("  [D2] selector: max_abs={worst:.3e}");
        assert!(worst < 2e-3, "DFlash 2 selector check failed");
    }
}

fn read_f32(buffer: &Buffer, n: usize) -> Vec<f32> {
    assert!(n * 4 <= buffer.length() as usize);
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), n).to_vec() }
}

fn read_u32(buffer: &Buffer, n: usize) -> Vec<u32> {
    assert!(n * 4 <= buffer.length() as usize);
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u32>(), n).to_vec() }
}

fn write_f32(buffer: &Buffer, values: &[f32]) {
    assert!(values.len() * 4 <= buffer.length() as usize);
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().cast::<f32>(),
            values.len(),
        )
    }
}

fn write_u32(buffer: &Buffer, values: &[u32]) {
    assert!(values.len() * 4 <= buffer.length() as usize);
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().cast::<u32>(),
            values.len(),
        )
    }
}

fn q8_component(raw: &[u8], dim: usize, row: usize, col: usize) -> f32 {
    let base = row * (dim / 32) * 34 + (col / 32) * 34;
    let scale = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
    scale * (raw[base + 2 + col % 32] as i8) as f32
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let mantissa = (bits & 0x3ff) as u32;
    let value = if exponent == 0 {
        mantissa as f32 * 2f32.powi(-24)
    } else if exponent == 31 {
        f32::NAN
    } else {
        (1.0 + mantissa as f32 / 1024.0) * 2f32.powi(exponent - 15)
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}
