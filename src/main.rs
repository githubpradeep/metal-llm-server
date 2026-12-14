#![allow(dead_code, unused_variables, unused_imports)]

mod config;
mod batch_engine;
mod layers;
mod cache;
mod ggml_gemv;
mod ggml_flash_attn;
mod ggml_flash_attn_ext;
mod gguf;
mod gpu;
mod gpu_model;
mod gemma4_config;
mod gemma4_gpu_model;
mod gemma4_moe;
mod gemma4_mtp;
mod deepseek4;
mod inkling2;
mod model_api;
mod decode_fused;
mod speculative;
mod kv_pool;
mod metrics;
mod model;
mod mtp_serve;
mod quantize;
mod sampling;
mod scheduler;
mod weights;
mod generation;
mod server;
mod token_printer;

use std::io::{self, Write};
use std::time::Instant;
use rand::Rng;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let use_gpu = args.iter().any(|a| a == "--gpu");

    if args.iter().any(|a| a == "--bench-matvec") {
        let ctx = gpu::MetalContext::new();
        ctx.bench_matvec();
        return;
    }
    if args.iter().any(|a| a == "--bench-mul-mm") {
        let ctx = gpu::MetalContext::new();
        ctx.bench_mul_mm();
        return;
    }
    if args.iter().any(|a| a == "--bench-mv-ext") {
        let ctx = gpu::MetalContext::new();
        ctx.bench_mv_ext();
        return;
    }

    let bench_decode = args.iter().any(|a| a == "--bench-decode");
    let bench_decode_tokens: usize = args
        .iter()
        .position(|a| a == "--bench-decode-tokens")
        .and_then(|i| args.get(i + 1))
        .and_then(|n| n.parse().ok())
        .unwrap_or(256);
    let bench_prefill = args.iter().any(|a| a == "--bench-prefill");
    let bench_prefill_tokens: Vec<usize> = args
        .iter()
        .position(|a| a == "--bench-prefill-tokens")
        .and_then(|i| args.get(i + 1))
        .map(|s| parse_prefill_token_sizes(s))
        .unwrap_or_else(|| vec![128, 256, 512]);

    let model_dir = args.iter()
        .filter(|a| !a.starts_with('-') && *a != &args[0])
        .next()
        .cloned()
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap();
            format!("{}/Downloads/hub/models--meta-llama--Llama-3.2-1B/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08", home)
        });

    // DeepSeek-V4 flags must run before the generic --gpu Gemma path.
    if args.iter().any(|a| a == "--dsv4-inspect") {
        let _cfg = deepseek4::Dsv4GpuModel::inspect_only(&model_dir);
        let metal = deepseek4::metal_ctx::Dsv4Metal::new();
        println!("dsv4 Metal library OK (device {})", metal.device.name());
        return;
    }
    if args.iter().any(|a| a == "--dsv4-gen") {
        let ssd = true;
        let cache_mib = args
            .iter()
            .position(|a| a == "--ssd-streaming-cache-experts")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| {
                let s = s.trim();
                let lower = s.to_ascii_lowercase();
                if let Some(n) = lower.strip_suffix("gib").or_else(|| lower.strip_suffix("gb")) {
                    n.trim().parse::<usize>().ok().map(|g| g * 1024)
                } else if let Some(n) = lower
                    .strip_suffix("mib")
                    .or_else(|| lower.strip_suffix("mb"))
                {
                    n.trim().parse::<usize>().ok()
                } else {
                    // Bare number = MiB (ds4-style).
                    s.parse::<usize>().ok()
                }
            });
        let nothink = args.iter().any(|a| a == "--nothink");
        let n_new: usize = args
            .iter()
            .position(|a| a == "-n")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let prompt = args
            .iter()
            .position(|a| a == "-p")
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| "Say hello in one short sentence.".to_string());

        let mut model = deepseek4::Dsv4GpuModel::load_from_gguf(&model_dir, ssd, cache_mib);
        model.nothink = nothink;
        let tok = gguf::build_tokenizer_from_gguf(&model_dir);
        let encoded = deepseek4::encode_chat_user(&prompt, nothink, Some(deepseek4::DSV4_DEFAULT_SYSTEM));
        println!("Prompt text: {:?}", encoded);
        let ids = deepseek4::encode_chat_user_ids(
            &tok,
            &prompt,
            nothink,
            Some(deepseek4::DSV4_DEFAULT_SYSTEM),
        );
        println!("Prompt tokens ({}): {:?}", ids.len(), ids);
        println!(
            "Metal path: {} (DSV4_METAL)",
            if model.use_metal { "on" } else { "off" }
        );
        if let Some(sc) = model.scratch.as_ref() {
            sc.sync_waits.set(0);
        }
        let t0 = Instant::now();
        model.reset();
        let prefill_t0 = Instant::now();
        let logits = model.forward_prefill(&ids);
        let prefill_dt = prefill_t0.elapsed().as_secs_f64();
        let prefill_waits = model
            .scratch
            .as_ref()
            .map(|s| s.sync_waits.get())
            .unwrap_or(0);
        if let Some(eg) = model.expert_gpu.as_mut() {
            eg.compact_or_note_prefill_done();
        }
        if let Some(sc) = model.scratch.as_ref() {
            sc.reset_profile();
            sc.sync_waits.set(0);
        }
        let first = deepseek4::Dsv4GpuModel::sample_greedy(&logits);
        let first_logit = logits.get(first).copied().unwrap_or(f32::NAN);
        let first_txt = tok
            .decode(&[first as u32], true)
            .unwrap_or_else(|_| format!("id={first}"));
        println!(
            "First-token argmax: id={} logit={:.4} text={:?}",
            first, first_logit, first_txt
        );
        if let Some(&ref_l) = logits.get(19923) {
            println!("logit[Hello/19923]={:.4} (ds4≈31.68)", ref_l);
        }
        print!("{}", first_txt);
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let mut out_ids = vec![first];
        let mut logits = logits;
        let gen_t0 = Instant::now();
        for _ in 1..n_new {
            logits = model.forward_token_logits(out_ids[out_ids.len() - 1]);
            let next = deepseek4::Dsv4GpuModel::sample_greedy(&logits);
            if next as u32 == deepseek4::DSV4_EOS_ID {
                break;
            }
            out_ids.push(next);
            let piece = tok.decode(&[next as u32], true).unwrap_or_default();
            print!("{piece}");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        println!();
        let gen_dt = gen_t0.elapsed().as_secs_f64();
        let gen_waits = model
            .scratch
            .as_ref()
            .map(|s| s.sync_waits.get())
            .unwrap_or(0);
        let dt = t0.elapsed().as_secs_f64();
        let text = tok
            .decode(
                &out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>(),
                true,
            )
            .unwrap_or_default();
        println!(
            "=== dsv4 gen ({:.2}s wall, prefill {:.2}s / {:.2} tok/s, gen {:.2} tok/s) ===\n{}",
            dt,
            prefill_dt,
            ids.len() as f64 / prefill_dt.max(1e-9),
            (out_ids.len().saturating_sub(1)) as f64 / gen_dt.max(1e-9),
            text
        );
        println!(
            "GPU sync waits: prefill={} gen={} (~{:.0}/token gen)",
            prefill_waits,
            gen_waits,
            gen_waits as f64 / (out_ids.len().saturating_sub(1)).max(1) as f64
        );
        println!(
            "SSD cache hits={} misses={}",
            model.ssd.hits, model.ssd.misses
        );
        if let Some(eg) = model.expert_gpu.as_ref() {
            println!(
                "GPU expert uploads={} skips={} hit={:.1}% slots={}/{} allocs={} reuses={} pread={:.2} GiB",
                eg.uploads,
                eg.skips,
                100.0 * eg.hit_rate(),
                eg.filled_slots(),
                eg.n_slots(),
                eg.buffer_allocs,
                eg.buffer_reuses,
                eg.pread_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        let (ph, ps, pd) = deepseek4::pilot::stats();
        if ph + ps + pd > 0 {
            println!("PILOT hints={ph} skip_resident={ps} dropped={pd}");
        }
        if std::env::var("DSV4_PROFILE").ok().as_deref() == Some("1") {
            if let Some(sc) = model.scratch.as_ref() {
                let ms = |ns: u64| ns as f64 / 1e6;
                println!(
                    "PROFILE layer_total={:.0}ms gpu_waits={:.0}ms cpu_attn={:.0}ms expert_bind={:.0}ms | CB1={:.0} CB2={:.0} CB3={:.0} ms",
                    ms(sc.prof_pin_ns.get()),
                    ms(sc.prof_gpu_ns.get()),
                    ms(sc.prof_attn_ns.get()),
                    ms(sc.prof_copy_ns.get()),
                    ms(sc.prof_cb1_ns.get()),
                    ms(sc.prof_cb2_ns.get()),
                    ms(sc.prof_cb3_ns.get()),
                );
                if sc.prof_stage_hc_ns.get() + sc.prof_stage_router_ns.get() > 0 {
                    println!(
                        "STAGE attn(CB1)={:.0}ms hc={:.0}ms router={:.0}ms",
                        ms(sc.prof_cb1_ns.get()),
                        ms(sc.prof_stage_hc_ns.get()),
                        ms(sc.prof_stage_router_ns.get()),
                    );
                }
                let sm = sc.spec_moe_match.get();
                let sx = sc.spec_moe_miss.get();
                let st = sm + sx;
                if st > 0 {
                    let set_eq = sc.spec_moe_set_eq.get();
                    let avg_ov = sc.spec_moe_overlap_sum.get() as f64 / sx.max(1) as f64;
                    println!(
                        "SPEC_MOE match={sm} miss={sx} rate={:.1}% set_eq={set_eq} avg_overlap={avg_ov:.2}/6",
                        100.0 * sm as f64 / st as f64
                    );
                }
            }
        }
        return;
    }

    // Inkling-2-Mini flags must run before the generic --gpu Gemma path.
    if args.iter().any(|a| a == "--inkling2-inspect") {
        let g = gguf::Gguf::open(&model_dir);
        let cfg = inkling2::Inkling2Config::from_gguf(&g).expect("inkling2_loop config");
        println!("arch: inkling2_loop  device model {}", cfg.n_embd);
        println!(
            "layers {} (slots {})  loop [{},{}) x{}  gate_rank {}",
            cfg.n_layer, cfg.n_slots, cfg.loop_start, cfg.loop_end, cfg.loop_count, cfg.loop_gate_rank
        );
        println!(
            "heads {}/{} hd {}  experts {} top-{} ff {}  swa {}  rel {}x{}",
            cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_expert, cfg.n_expert_used,
            cfg.n_ff_exp, cfg.n_swa, cfg.n_relative, cfg.n_relative_extent
        );
        println!(
            "vocab {} (padded {})  l_cache {}  conv channels {}  softcap {}",
            cfg.vocab_unpadded, cfg.vocab_padded, cfg.l_cache, cfg.n_conv_channels,
            cfg.final_logit_softcapping
        );
        println!("full-attn layers: {:?}", (0..cfg.n_layer).filter(|&i| !cfg.is_swa_layer[i]).collect::<Vec<_>>());
        let mut fmt_hist = std::collections::BTreeMap::new();
        for (name, t) in &g.tensors {
            *fmt_hist.entry(gguf::ggml_type_name(t.ggml_type)).or_insert(0usize) += 1;
            let _ = name;
        }
        println!("tensor formats: {:?}", fmt_hist);
        // verify every tensor's block layout parses
        for (name, t) in &g.tensors {
            let (blk_elems, blk_bytes) = gguf::block_spec(t.ggml_type);
            assert_eq!(
                t.dims.first().copied().unwrap_or(1) % blk_elems as u64,
                0,
                "{name}: ne0 not divisible by block"
            );
            let _ = blk_bytes;
        }
        let metal = inkling2::metal_ctx::InkMetal::new();
        println!("inkling2 Metal library OK (device {})", metal.device.name());
        println!("model: {} tensors, total bytes ~{} MiB in mmap",
            g.tensors.len(),
            g.tensors.values().map(|t| t.num_elements() as u64 * gguf::block_spec(t.ggml_type).1 as u64 / gguf::block_spec(t.ggml_type).0 as u64).sum::<u64>() / (1024*1024));
        return;
    }
    // Crosscheck every Inkling-2 kernel and the whole forward against
    // independent references (CPU dequant on real tensors, and token/greedy
    // data produced by llama.cpp for the same GGUF).
    if args.iter().any(|a| a == "--inkling2-test") {
        let ctx_len: usize = args
            .iter()
            .position(|a| a == "--ctx")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(2048);
        let n_gen: usize = args
            .iter()
            .position(|a| a == "-n")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let mut model = inkling2::Inkling2GpuModel::load(&model_dir, ctx_len)
            .unwrap_or_else(|e| panic!("inkling2 load failed: {e}"));
        let ok = inkling2::test::run_all(&mut model, n_gen);
        if !ok {
            std::process::exit(1);
        }
        return;
    }
    // Isolated per-op timings for the decode token (see opbench.rs).
    if args.iter().any(|a| a == "--ink2-op-bench") {
        let mut model = inkling2::Inkling2GpuModel::load(&model_dir, 2048)
            .unwrap_or_else(|e| panic!("load failed: {e}"));
        inkling2::opbench::run(&mut model);
        return;
    }
    // Microbenchmark: tiled mul_mm vs one matvec per token, on a real tensor.
    if args.iter().any(|a| a == "--ink2-mm-bench") {
        let mut model = inkling2::Inkling2GpuModel::load(&model_dir, 1024)
            .unwrap_or_else(|e| panic!("load failed: {e}"));
        let metal = model.metal.clone();
        let w = model.layers[0].wq.clone();
        println!("tensor: q [{} rows x {} in, {:?}]", w.rows, w.in_dim, crate::gguf::ggml_type_name(w.ty));
        for n_tok in [1usize, 4, 8, 16, 32, 64] {
            let x = metal.new_buffer_f32(n_tok * w.in_dim);
            let y = metal.new_buffer_f32(n_tok * w.rows);
            let iters = 20;
            // tiled GEMM
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let cb = metal.queue.new_command_buffer();
                let enc = metal.new_encoder(cb);
                metal.encode_mul_mm(enc, &w, &x, &y, n_tok as u32);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let mm = t0.elapsed().as_secs_f64() / iters as f64;
            // per-token matvecs
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let cb = metal.queue.new_command_buffer();
                let enc = metal.new_encoder(cb);
                for t in 0..n_tok {
                    metal.encode_matvec(enc, &w, &x, (t * w.in_dim * 4) as u64, &y);
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let mv = t1.elapsed().as_secs_f64() / iters as f64;
            println!(
                "  n_tok={:>2}: mul_mm {:7.2} ms  ({:6.2} ms/token)   matvec {:7.2} ms  ({:6.2} ms/token)   ratio {:.2}",
                n_tok,
                mm * 1e3,
                mm * 1e3 / n_tok as f64,
                mv * 1e3,
                mv * 1e3 / n_tok as f64,
                mm / mv
            );
        }
        return;
    }
    if args.iter().any(|a| a == "--ink2-dflash2-selftest") {
        let i = args.iter().position(|a| a == "--ink2-dflash2-selftest").unwrap();
        let draft = args.get(i + 1).expect("--ink2-dflash2-selftest needs the DFlash 2 GGUF");
        inkling2::dselftest::run(&model_dir, draft);
        return;
    }
    if args.iter().any(|a| a == "--ink2-loopspec") {
        inkling2::loopspec::run(&model_dir, &args);
        return;
    }
    // Paired benchmark: identical prompts to `tools/ink2_bench.py`, so ours and
    // llama.cpp can be compared case by case (see docs/12_inkling2_parity_plan.md).
    if args.iter().any(|a| a == "--inkling2-bench") {
        let ctx_len: usize = args
            .iter()
            .position(|a| a == "--ctx")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let gen: usize = args
            .iter()
            .position(|a| a == "-n")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let cases: Vec<usize> = args
            .iter()
            .position(|a| a == "--lens")
            .and_then(|i| args.get(i + 1))
            .map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect())
            .unwrap_or_else(|| vec![32, 160, 400, 1024]);

        let t_load = std::time::Instant::now();
        let mut model = inkling2::Inkling2GpuModel::load(&model_dir, ctx_len)
            .unwrap_or_else(|e| panic!("inkling2 load failed: {e}"));
        let filler = "The quick brown fox jumps over the lazy dog. ";
        println!("load: {:.2}s", t_load.elapsed().as_secs_f64());
        println!("{:>8} {:>10} {:>10} {:>10} {:>10}", "prompt", "pp tok/s", "pp ms/tok", "tg tok/s", "tg ms/tok");
        for &want in &cases {
            // build a prompt of roughly `want` tokens from a fixed filler
            let mut text = String::new();
            while model.tok.encode(text.as_str(), false).map(|e| e.get_ids().len()).unwrap_or(0) < want {
                text.push_str(filler);
                if text.len() > 200_000 { break; }
            }
            let ids: Vec<u32> = model.tok.encode(text.as_str(), false).unwrap().get_ids().iter().map(|&i| i as u32).collect();
            if ids.len() + gen > ctx_len { continue; }

            // warm-up pass on a short prefix so kernel pipelines are compiled
            let warm: Vec<u32> = ids.iter().copied().take(8).collect();
            model.reset_state();
            inkling2::forward::prefill_prompt(&mut model, &warm);

            model.reset_state();
            let t0 = std::time::Instant::now();
            let mut next = inkling2::forward::prefill_prompt(&mut model, &ids);
            let pp = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..gen {
                next = inkling2::forward::forward_token(&mut model, next, true);
            }
            let tg = t1.elapsed().as_secs_f64();
            println!(
                "{:>8} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
                ids.len(),
                ids.len() as f64 / pp,
                pp * 1000.0 / ids.len() as f64,
                gen as f64 / tg,
                tg * 1000.0 / gen as f64
            );
        }
        return;
    }
    if args.iter().any(|a| a == "--inkling2-gen") {
        let n_new: usize = args
            .iter()
            .position(|a| a == "-n")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(48);
        let prompt = args
            .iter()
            .position(|a| a == "-p")
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| "Write a Python function that checks whether a string is a palindrome.".to_string());
        let ctx_len: usize = args
            .iter()
            .position(|a| a == "--ctx")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let t0 = Instant::now();
        let mut model = inkling2::Inkling2GpuModel::load(&model_dir, ctx_len)
            .unwrap_or_else(|e| panic!("inkling2 load failed: {e}"));
        println!("loaded in {:.1}s (ctx {})", t0.elapsed().as_secs_f32(), ctx_len);
        let msgs = vec![inkling2::ChatMessage {
            role: "user".to_string(),
            content: prompt.clone(),
        }];
        let ids = inkling2::encode_chat(&model.tok, &msgs, inkling2::ThinkingEffort::High);
        if ids.len() > ctx_len {
            eprintln!("Inkling prompt needs {} tokens, exceeding --ctx {ctx_len}", ids.len());
            std::process::exit(1);
        }
        let n_new = n_new.min(ctx_len - ids.len());
        println!("prompt tokens ({}): {:?}", ids.len(), ids);
        let t1 = Instant::now();
        let mut next = inkling2::forward::prefill_prompt(&mut model, &ids);
        let prefill_s = t1.elapsed().as_secs_f32();
        println!("prefill {} tokens in {:.2}s ({:.1} tok/s)", ids.len(), prefill_s, ids.len() as f32 / prefill_s);
        let tok = model.tok.clone();
        let mut out = String::new();
        let t2 = Instant::now();
        let mut n_out = 0usize;
        for _ in 0..n_new {
            if inkling2::is_stop_token(next) {
                break;
            }
            // structural tokens (message/content markers) frame the turn; the
            // model emits them itself and they are not part of the text
            if !inkling2::is_structural_token(next) {
                let piece = tok.decode(&[next], false).unwrap_or_default();
                print!("{}", piece);
                io::stdout().flush().ok();
                out.push_str(&piece);
            }
            n_out += 1;
            next = inkling2::forward::forward_token(&mut model, next, true);
        }
        let gen_s = t2.elapsed().as_secs_f32();
        println!(
            "\n--- {} tokens in {:.2}s ({:.2} tok/s) ---",
            n_out,
            gen_s,
            n_out as f32 / gen_s
        );
        if std::env::var("INK2_PROFILE").is_ok() {
            let total = model.metal.encoder_count();
            let per_tok = total as f64 / (ids.len() + n_out).max(1) as f64;
            println!(
                "profile: {} compute encoders over {} token passes = {:.1} encoders/token",
                total,
                ids.len() + n_out,
                per_tok
            );
        }
        return;
    }
    if args.iter().any(|a| a == "--inkling2-serve") {
        let port: u16 = args
            .iter()
            .position(|a| a == "--port")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(8080);
        let ctx_len: usize = args
            .iter()
            .position(|a| a == "--ctx")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let dflash2 = args
            .iter()
            .position(|a| a == "--dflash2")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str);
        let draft_len: usize = args
            .iter()
            .position(|a| a == "--draft-len")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(7);
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(inkling2::serve::run_inkling2_server(
            &model_dir,
            port,
            ctx_len,
            dflash2,
            draft_len,
        ))
        .unwrap_or_else(|e| panic!("inkling2 serve failed: {e}"));
        return;
    }

    // Dev helper: build the embedded GGUF tokenizer and sanity-check encode/decode.
    if args.iter().any(|a| a == "--gguf-tok-test") {
        let g = gguf::Gguf::open(&model_dir);
        println!(
            "tokenizer.ggml.model={:?}",
            g.get_str("tokenizer.ggml.model")
        );
        println!(
            "tokenizer.ggml.pre={:?}",
            g.get_str("tokenizer.ggml.pre")
        );
        let tok = gguf::build_tokenizer_from_gguf(&model_dir);
        // Control-token atomicity: each should encode to exactly one id.
        for ctrl in ["<|turn>", "<turn|>"] {
            let ids = tok.encode(ctrl, false).expect("encode failed").get_ids().to_vec();
            println!("ctrl {:?} -> {:?} (atomic={})", ctrl, ids, ids.len() == 1);
        }
        for sample in [
            "<|turn>user\nHello, world!<turn|>\n<|turn>model\n",
            "The quick brown fox jumps over the lazy dog.",
        ] {
            let enc = tok.encode(sample, true).expect("encode failed");
            let ids = enc.get_ids();
            let decoded_no_special = tok.decode(ids, true).unwrap_or_default();
            println!("--- sample ---");
            println!("text:           {:?}", sample);
            println!("ids:            {:?}", ids);
            println!("decoded(skip):  {:?}", decoded_no_special);
            println!("roundtrip_ok:   {}", decoded_no_special == sample);
        }
        return;
    }

    // Dev helper: validate the native K-quant matvec kernels (Q4_K / Q6_K)
    // against the CPU dequant reference, using real tensors from the GGUF.
    if args.iter().any(|a| a == "--gguf-kquant-test") {
        let g = gguf::Gguf::open(&model_dir);
        let ctx = gpu::MetalContext::new();
        let candidates = [
            "token_embd.weight",
            "output.weight",
            "blk.0.attn_v.weight",
            "blk.0.ffn_down.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.attn_q.weight",
        ];
        let mut tested = 0;
        for name in candidates {
            if !g.has_tensor(name) {
                continue;
            }
            let t = g.tensor_type(name);
            let fmt = match t {
                gguf::ggml_type::Q4_K => gpu::weight_fmt::Q4_K,
                gguf::ggml_type::Q6_K => gpu::weight_fmt::Q6_K,
                _ => continue,
            };
            let info = g.tensor(name).unwrap();
            let k = info.ne0(); // reduction / in-dim
            if k % 256 != 0 {
                continue;
            }
            let m = info.n_rows().min(2048); // test a leading row block
            let (_, bpb) = gguf::type_block_spec(t);
            let row_bytes = (k / 256) * bpb;
            let raw = &g.tensor_raw(name)[..m * row_bytes];

            // Deterministic input vector.
            let x: Vec<f32> = (0..k).map(|j| ((j % 17) as f32 - 8.0) * 0.05).collect();

            // CPU reference.
            let w = gguf::dequant_type_to_f32(t, raw, m * k);
            let mut y_ref = vec![0.0f32; m];
            for r in 0..m {
                let mut acc = 0.0f32;
                let base = r * k;
                for j in 0..k {
                    acc += w[base + j] * x[j];
                }
                y_ref[r] = acc;
            }

            // GPU kernel.
            let w_view = gpu::BufferView::from_buffer(ctx.buffer_from_bytes(raw)).with_format(fmt);
            let x_buf = ctx.buffer_from_slice(&x);
            let y_buf = ctx.buffer_empty(m);
            let cmd = ctx.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            ctx.encode_matvec_qk_at_view(enc, &w_view, &x_buf, 0, &y_buf, 0, m as u32, k as u32, 1);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            let y_gpu =
                unsafe { std::slice::from_raw_parts(y_buf.contents() as *const f32, m) };

            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for r in 0..m {
                let d = (y_gpu[r] - y_ref[r]).abs();
                max_abs = max_abs.max(d);
                let denom = y_ref[r].abs().max(1e-3);
                max_rel = max_rel.max(d / denom);
            }
            println!(
                "{:<26} type={:<5} m={:<6} k={:<6} max_abs_err={:.3e} max_rel_err={:.3e} {}",
                name,
                gguf::ggml_type_name(t),
                m,
                k,
                max_abs,
                max_rel,
                if max_rel < 1e-3 { "OK" } else { "FAIL" }
            );
            tested += 1;

            // Batched mul_mm (prefill) vs CPU reference when seq > 8.
            let seq_len: u32 = 16;
            if crate::ggml_gemv::should_use_mul_mm(k as u32, seq_len) {
                let x_batch: Vec<f32> = (0..seq_len as usize)
                    .flat_map(|s| (0..k).map(move |j| ((j + s * 7) % 17) as f32 * 0.05 - 0.4))
                    .collect();
                let mut y_ref = vec![0.0f32; m * seq_len as usize];
                for s in 0..seq_len as usize {
                    for r in 0..m {
                        let mut acc = 0.0f32;
                        let base_w = r * k;
                        let base_x = s * k;
                        for j in 0..k {
                            acc += w[base_w + j] * x_batch[base_x + j];
                        }
                        y_ref[s * m + r] = acc;
                    }
                }
                let x_buf = ctx.buffer_from_slice(&x_batch);
                let y_buf = ctx.buffer_empty(m * seq_len as usize);
                let cmd = ctx.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                ctx.encode_mul_mm_kquant_at_view(
                    enc,
                    &w_view,
                    &x_buf,
                    &y_buf,
                    m as u32,
                    k as u32,
                    seq_len,
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                let y_gpu = unsafe {
                    std::slice::from_raw_parts(y_buf.contents() as *const f32, m * seq_len as usize)
                };
                let mut mm_max_rel = 0.0f32;
                for i in 0..y_ref.len() {
                    let d = (y_gpu[i] - y_ref[i]).abs();
                    let denom = y_ref[i].abs().max(1e-3);
                    mm_max_rel = mm_max_rel.max(d / denom);
                }
                println!(
                    "  mul_mm seq={:<3} max_rel_err={:.3e} {}",
                    seq_len,
                    mm_max_rel,
                    if mm_max_rel < 1e-3 { "OK" } else { "FAIL" }
                );
            }
        }
        if tested == 0 {
            println!("No Q4_K/Q6_K tensors found in {} (nothing to test).", model_dir);
        }
        return;
    }

    // Dev helper: load a GGUF model on GPU and greedy-decode a short prompt.
    if args.iter().any(|a| a == "--gguf-gen") {
        let mut model = gemma4_gpu_model::Gemma4GpuModel::load_from_gguf(&model_dir);
        let tok = gguf::build_tokenizer_from_gguf(&model_dir);
        let prompt = "<|turn>user\nWhat is the capital of France? Answer in one sentence.<turn|>\n<|turn>model\n";
        let ids: Vec<usize> = tok
            .encode(prompt, true)
            .expect("encode")
            .get_ids()
            .iter()
            .map(|&t| t as usize)
            .collect();
        println!("Prompt ids ({}): {:?}", ids.len(), ids);
        let mut next = model.forward_prefill_sample_last(&ids, 0.0, 0.0, 0);
        let eos: &[usize] = &[1, 106];
        let printer = token_printer::TokenPrinter::spawn(&tok);
        let max_gen: usize = std::env::var("GGUF_GEN_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(60);
        for _ in 0..max_gen {
            if eos.contains(&next) {
                break;
            }
            printer.send(next as u32);
            next = model.forward_single_token_sample(next, 0.0, 0.0, 0);
        }
        let out = printer.finish();
        println!("\n=== GGUF greedy generation ===\n{}", out);
        return;
    }

    let sink_size = 4;
    let window_size = 64;

    if use_gpu {
        // A `.gguf` path is loaded directly (weights + embedded tokenizer).
        let is_gguf = model_dir.ends_with(".gguf");
        // Otherwise, detect a Gemma4 HF model dir by checking config.json.
        let is_gemma4 = is_gguf || {
            let config_path = std::path::Path::new(&model_dir).join("config.json");
            let config_str = std::fs::read_to_string(&config_path)
                .expect("Failed to read config.json");
            config_str.contains("\"gemma4\"") || config_str.contains("text_config")
        };

        let is_deepseek4 = is_gguf && {
            let g = gguf::Gguf::open(&model_dir);
            g.get_str("general.architecture") == Some("deepseek4")
        };

        if is_deepseek4 {
            let start = Instant::now();
            println!("Loading DeepSeek-V4-Flash (GGUF) from: {}", model_dir);
            let ssd = args.iter().any(|a| a == "--ssd-streaming") || true;
            let mut model = deepseek4::Dsv4GpuModel::load_from_gguf(&model_dir, ssd, None);
            let tokenizer = gguf::build_tokenizer_from_gguf(&model_dir);
            println!("Model loaded in {:.2}s", start.elapsed().as_secs_f64());

            if args.iter().any(|a| a == "--serve") {
                let port: u16 = args
                    .iter()
                    .position(|a| a == "--port")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|p| p.parse().ok())
                    .unwrap_or(8080);
                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(deepseek4::serve::run_dsv4_server(model, tokenizer, port));
                return;
            }

            let prompt = "Say hello in one short sentence.";
            let ids = deepseek4::encode_chat_user_ids(
                &tokenizer,
                prompt,
                true,
                Some(deepseek4::DSV4_DEFAULT_SYSTEM),
            );
            print!("=== DeepSeek-V4 ===\n");
            let out = model.generate_with_callback(&ids, 32, |tid| {
                let piece = tokenizer.decode(&[tid as u32], true).unwrap_or_default();
                print!("{piece}");
                let _ = std::io::Write::flush(&mut std::io::stdout());
            });
            println!();
            let _ = out;
            return;
        }

        if is_gemma4 {
            let start = Instant::now();
            let (mut gpu_model, tokenizer) = if is_gguf {
                println!("Loading Gemma4 model (GGUF) from: {}", model_dir);
                let model = gemma4_gpu_model::Gemma4GpuModel::load_from_gguf(&model_dir);
                let tokenizer = gguf::build_tokenizer_from_gguf(&model_dir);
                (model, tokenizer)
            } else {
                println!("Loading Gemma4 model (GPU/Metal) from: {}", model_dir);
                let model = gemma4_gpu_model::Gemma4GpuModel::new(&model_dir);
                let tokenizer_path = std::path::Path::new(&model_dir).join("tokenizer.json");
                let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
                    .expect("Failed to load tokenizer.json");
                (model, tokenizer)
            };

            println!("Model loaded in {:.2}s", start.elapsed().as_secs_f64());

            if bench_decode {
                bench_decode_gemma4(
                    &tokenizer,
                    &mut gpu_model,
                    bench_decode_tokens,
                );
                return;
            }

            if bench_prefill {
                bench_prefill_gemma4(
                    &tokenizer,
                    &mut gpu_model,
                    &bench_prefill_tokens,
                );
                return;
            }

            // Serve mode: start OpenAI-compatible HTTP server
            if args.iter().any(|a| a == "--serve") {
                let port: u16 = args.iter()
                    .position(|a| a == "--port")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|p| p.parse().ok())
                    .unwrap_or(8080);

                // Optional MTP speculative decoding: `--serve --mtp <draft_path>`.
                let serve_mtp_path = args.iter()
                    .position(|a| a == "--mtp")
                    .and_then(|i| args.get(i + 1))
                    .cloned();

                let mtp_assistant = serve_mtp_path.map(|draft_path| {
                    println!("Loading MTP draft head from: {}", draft_path);
                    gemma4_mtp::Gemma4MtpAssistant::new(&gpu_model.ctx, &draft_path, &gpu_model)
                });

                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(server::run_server_with_mtp(
                    gpu_model,
                    tokenizer,
                    port,
                    mtp_assistant,
                ));
                return;
            }

            // Interactive generation mode
            let mtp_draft_path = args.iter()
                .position(|a| a == "--mtp")
                .and_then(|i| args.get(i + 1))
                .cloned();

            if let Some(draft_path) = mtp_draft_path {
                println!("{}", "=".repeat(60));
                println!("GEMMA4 E2B GENERATION (Metal GPU, MTP)");
                println!("{}", "=".repeat(60));

                let gen_start = Instant::now();
                let mut assistant = gemma4_mtp::Gemma4MtpAssistant::new(&gpu_model.ctx, &draft_path, &gpu_model);
                generate_gemma4_gpu_mtp(
                    // Gemma 4 control tokens are <|turn>/<turn|> (not Gemma-2 start_of_turn).
                    "<|turn>user\ndef bubble_sort<turn|>\n<|turn>model\n",

                    &tokenizer,
                    &mut gpu_model,
                    &mut assistant,
                    1000,
                );
                println!("\nTotal time: {:.2}s", gen_start.elapsed().as_secs_f64());
            } else {
                println!("{}", "=".repeat(60));
                println!("GEMMA4 E4B GENERATION (Metal GPU, Q4_0)");
                println!("{}", "=".repeat(60));

                let gen_start = Instant::now();
                generate_gemma4_gpu(
                    // Gemma 4 A4B chat template uses <|turn>/<turn|> (GGUF tokens 105/106).
                    // <start_of_turn>/<end_of_turn> are the wrong markers and produce garbage.
                    "<|turn>user\nWrite a short essay about the benefits of exercise. Include an introduction, 3 key points, and a conclusion.<turn|>\n<|turn>model\n",
                    &tokenizer,
                    &mut gpu_model,
                    1000,
                );
                println!("\nTotal time: {:.2}s", gen_start.elapsed().as_secs_f64());
            }
        } else {
            println!("Loading model (GPU/Metal) from: {}", model_dir);
            let start = Instant::now();

            let (wts, config) = weights::ModelWeights::load(&model_dir);
            let mut gpu_model = gpu_model::GpuLlamaModel::new(&config, &wts);

            let tokenizer_path = std::path::Path::new(&model_dir).join("tokenizer.json");
            let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
                .expect("Failed to load tokenizer.json");

            println!("Model loaded in {:.2}s", start.elapsed().as_secs_f64());

            println!("{}", "=".repeat(60));
            println!("FULL CONTEXT GENERATION (Metal GPU, Q4_0)");
            println!("  Max context: {}", config.max_position_embeddings);
            println!("{}", "=".repeat(60));

            let gen_start = Instant::now();
            generate_gpu(
                "Once upon a time",
                &tokenizer,
                &mut gpu_model,
                200,
            );
            println!("\nTotal time: {:.2}s", gen_start.elapsed().as_secs_f64());
        }
    } else {
        println!("Loading model (CPU/Accelerate) from: {}", model_dir);
        let start = Instant::now();

        let (tokenizer, model, config) = model::load_model(&model_dir);
        println!("Model loaded in {:.2}s", start.elapsed().as_secs_f64());

        println!("{}", "=".repeat(60));
        println!("STREAMING ATTENTION SINKS GENERATION");
        println!("  Sink tokens: {}", sink_size);
        println!("  Window size: {}", window_size);
        println!("  Total attention per token: {}", sink_size + window_size);
        println!("{}", "=".repeat(60));

        let gen_start = Instant::now();
        generation::generate_streaming(
            "Once upon a time",
            &tokenizer,
            &model,
            200,
            sink_size,
            window_size,
        );
        println!("\nTotal time: {:.2}s", gen_start.elapsed().as_secs_f64());
    }
}

fn generate_gpu(
    prompt: &str,
    tokenizer: &tokenizers::Tokenizer,
    model: &mut gpu_model::GpuLlamaModel,
    max_tokens: usize,
) {
    let encoding = tokenizer.encode(prompt, true).expect("Failed to encode");
    let input_ids: Vec<u32> = encoding.get_ids().to_vec();

    print!("{}", prompt);
    io::stdout().flush().unwrap();

    // Batched prefill: process all prompt tokens at once
    let token_ids: Vec<usize> = input_ids.iter().map(|&t| t as usize).collect();
    let mut logits = model.forward_prefill(&token_ids);
    let mut next_token = sampling::min_p_sampling(&logits, 0.1);

    let printer = token_printer::TokenPrinter::spawn(tokenizer);

    // Decode loop: GPU first, print on background thread
    let start_time = Instant::now();
    let mut tokens_generated = 0;

    for _ in 0..max_tokens {
        printer.send(next_token as u32);
        tokens_generated += 1;

        logits = model.forward_single_token(next_token);
        next_token = sampling::min_p_sampling(&logits, 0.1);
    }

    printer.finish();
    let elapsed = start_time.elapsed().as_secs_f64();
    let tps = if elapsed > 0.0 { tokens_generated as f64 / elapsed } else { 0.0 };

    println!("\n\n[Full Context Generation - Metal GPU, Q4_0]");
    println!("  Tokens: {}", tokens_generated);
    println!("  Throughput: {:.2} tok/s", tps);
    println!("  Context length: {} tokens", model.num_items());
    println!("  Elapsed: {:.2}s", elapsed);
}

/// llama.cpp-style benchmark: prefill and decode timed separately, no stdout I/O
/// inside the decode loop (matches `Prompt: X t/s | Generation: Y t/s` reporting).
fn bench_decode_gemma4(
    tokenizer: &tokenizers::Tokenizer,
    model: &mut gemma4_gpu_model::Gemma4GpuModel,
    gen_tokens: usize,
) {
    // Short chat-framed prompt (~TF 6/32 yardstick). Prefill is brief; 16 untimed
    // decode tokens warm the expert LFU before the measured window.
    // Gemma 4 markers: <|turn>/<turn|> (not Gemma-2 start_of_turn).
    let plain = "Hello";
    let prompt = format!(
        "<|turn>user\n{plain}<turn|>\n<|turn>model\n"
    );
    let encoding = tokenizer.encode(prompt.as_str(), true).expect("Failed to encode");
    let token_ids: Vec<usize> = encoding.get_ids().iter().map(|&t| t as usize).collect();
    let prompt_tokens = token_ids.len();

    // Prefill
    let prefill_start = Instant::now();
    let mut rng = rand::thread_rng();
    let seed: u32 = rng.gen();
    let mut next_token =
        model.forward_prefill_sample_last(&token_ids, 0.0, 0.0, seed);
    let prefill_secs = prefill_start.elapsed().as_secs_f64();
    let prefill_tps = if prefill_secs > 0.0 {
        prompt_tokens as f64 / prefill_secs
    } else {
        0.0
    };

    // Decode — no print/flush/tokenizer in the timed section.
    // Untimed warmup settles expert LFU / UBC before the measured 32-token window.
    // Do not stop on EOS: short greedy replies end early and zero the Generation
    // yardstick (TF-style sustained decode).
    let warmup = 16usize;
    for _ in 0..warmup {
        let seed: u32 = rng.gen();
        next_token = model.forward_single_token_sample(next_token, 0.0, 0.0, seed);
    }
    let decode_start = Instant::now();
    let mut generated = 0usize;
    for _ in 0..gen_tokens {
        generated += 1;
        let seed: u32 = rng.gen();
        next_token = model.forward_single_token_sample(next_token, 0.0, 0.0, seed);
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let decode_tps = if decode_secs > 0.0 {
        generated as f64 / decode_secs
    } else {
        0.0
    };

    println!("\n=== Gemma4 E4B decode benchmark (Metal GPU) ===");
    println!("  Prompt tokens: {}", prompt_tokens);
    println!("  Generated tokens: {}", generated);
    println!("  Context after bench: {} tokens", model.num_items());
    println!(
        "  [ Prompt: {:.1} t/s | Generation: {:.1} t/s ]",
        prefill_tps, decode_tps
    );
    println!("  (llama.cpp reports the same Prompt/Generation split; no stdout in decode loop)");
}

fn parse_prefill_token_sizes(s: &str) -> Vec<usize> {
    s.split(',')
        .filter_map(|p| p.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .collect()
}

/// Timed parallel prefill via KV-pool path (same as server), no decode.
fn bench_prefill_gemma4(
    tokenizer: &tokenizers::Tokenizer,
    model: &mut gemma4_gpu_model::Gemma4GpuModel,
    sizes: &[usize],
) {
    let filler = "The quick brown fox jumps over the lazy dog. ";
    println!("\n=== Gemma4 parallel prefill benchmark (Metal GPU) ===");
    println!(
        "  max_parallel_prefill_seq={}  PREFILL_MUL_MM={}  PREFILL_FLASH_ATTN={}  PREFILL_GATE_UP_STACKED={}  PREFILL_QKV_STACKED={}  PREFILL_QKV_HSD={}",
        model.max_parallel_prefill_seq(),
        std::env::var("PREFILL_MUL_MM").unwrap_or_else(|_| "1".into()),
        std::env::var("PREFILL_FLASH_ATTN").unwrap_or_else(|_| "1 (default)".into()),
        std::env::var("PREFILL_GATE_UP_STACKED").unwrap_or_else(|_| "1".into()),
        std::env::var("PREFILL_QKV_STACKED").unwrap_or_else(|_| "1".into()),
        std::env::var("PREFILL_QKV_HSD").unwrap_or_else(|_| "1".into())
    );

    for &target in sizes {
        model.reset_legacy_state();
        let mut text = String::from("<|turn>user\n");
        while tokenizer
            .encode(text.as_str(), true)
            .map(|e| e.get_ids().len())
            .unwrap_or(0)
            < target
        {
            text.push_str(filler);
        }
        text.push_str("<turn|>\n<|turn>model\n");
        let mut token_ids: Vec<usize> = tokenizer
            .encode(text.as_str(), true)
            .expect("Failed to encode bench prefill prompt")
            .get_ids()
            .iter()
            .map(|&t| t as usize)
            .collect();
        // Exact length for fair tile-alignment A/B (flash FC needs kv%64==0, q%8==0).
        if std::env::var("BENCH_PREFILL_EXACT").is_ok() && token_ids.len() > target {
            token_ids.truncate(target);
        }
        let actual = token_ids.len();

        let mut kv_pool = model.create_kv_pool(1, model.kv_capacity);
        let slot = kv_pool
            .allocate()
            .expect("Failed to allocate prefill benchmark KV slot");

        let start = Instant::now();
        model
            .forward_prefill_chunked_with_kv_slot(&token_ids, &mut kv_pool, slot)
            .expect("prefill benchmark failed");
        let secs = start.elapsed().as_secs_f64();
        let tps = if secs > 0.0 { actual as f64 / secs } else { 0.0 };

        println!(
            "  target={:<4} actual={:<4} prefill={:.1} tok/s  ({:.2} ms)",
            target,
            actual,
            tps,
            secs * 1000.0
        );
    }
}

fn generate_gemma4_gpu(
    prompt: &str,
    tokenizer: &tokenizers::Tokenizer,
    model: &mut gemma4_gpu_model::Gemma4GpuModel,
    max_tokens: usize,
) {
    let encoding = tokenizer.encode(prompt, true).expect("Failed to encode");
    let input_ids: Vec<u32> = encoding.get_ids().to_vec();

    print!("{}", prompt);
    io::stdout().flush().unwrap();

    // Prefill: advance intermediate tokens, GPU-sample the last (no full-vocab readback).
    let token_ids: Vec<usize> = input_ids.iter().map(|&t| t as usize).collect();
    let mut rng = rand::thread_rng();
    let seed: u32 = rng.gen();
    let mut next_token =
        model.forward_prefill_sample_last(&token_ids, 0.7, 0.1, seed);

    // Decode loop
    let start_time = Instant::now();
    let mut tokens_generated = 0;

    // Gemma4 stop tokens: <eos> (1), <turn|> (106)
    let eos_tokens: &[usize] = &[1, 106];

    let printer = token_printer::TokenPrinter::spawn(tokenizer);

    for _ in 0..max_tokens {
        if eos_tokens.contains(&next_token) {
            break;
        }

        printer.send(next_token as u32);
        tokens_generated += 1;

        let seed: u32 = rng.gen();
        next_token = model.forward_single_token_sample(next_token, 0.7, 0.1, seed);
    }

    printer.finish();
    let elapsed = start_time.elapsed().as_secs_f64();
    let tps = if elapsed > 0.0 { tokens_generated as f64 / elapsed } else { 0.0 };

    println!("\n\n[Gemma4 E4B Generation - Metal GPU, Q4_0]");
    println!("  Tokens: {}", tokens_generated);
    println!("  Throughput: {:.2} tok/s", tps);
    println!("  Context length: {} tokens", model.num_items());
    println!("  Elapsed: {:.2}s", elapsed);
}

// ─── MTP Draft/Verify generation helpers ─────────────────────────────────────

fn parse_mtp_draft_steps() -> usize {
    std::env::var("LLAMA_MTP_DRAFT_STEPS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(4)
}

fn parse_mtp_adaptive() -> bool {
    std::env::var("LLAMA_MTP_ADAPTIVE")
        .map(|value| value == "1" || value.to_ascii_lowercase() == "true")
        .unwrap_or(false)
}

/// Optional draft confidence floor (0 = disabled). When set, stop the draft
/// chain early if the greedy token's softmax probability is below this value.
fn parse_mtp_p_min() -> f32 {
    std::env::var("LLAMA_MTP_P_MIN")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|&v| v > 0.0 && v < 1.0)
        .unwrap_or(0.0)
}

/// Google-style heuristic: don't draft N-1 tail tokens when recent accept depth is low.
fn adaptive_draft_tail_steps(accept_history: &[usize], max_steps: usize) -> usize {
    if max_steps <= 1 {
        return 0;
    }
    if accept_history.is_empty() {
        return max_steps - 1;
    }
    let window = accept_history.len().min(12);
    let recent = &accept_history[accept_history.len() - window..];
    let avg = recent.iter().sum::<usize>() as f64 / window as f64;
    if avg >= 3.0 {
        max_steps - 1
    } else if avg >= 2.0 {
        (max_steps - 1).min(2)
    } else if avg >= 1.2 {
        1
    } else {
        // Keep one tail token as a probe. Returning zero is self-locking:
        // cycles with only d0 can accept at most one token, so their average
        // can never reach the 1.2 threshold needed to enable tails again.
        1
    }
}

/// llama.cpp draft-mtp: depth = n_max (or adaptive), no SWA/context clamp.
fn effective_draft_tail_steps(
    accept_history: &[usize],
    max_steps: usize,
    mtp_adaptive: bool,
) -> usize {
    if mtp_adaptive {
        adaptive_draft_tail_steps(accept_history, max_steps)
    } else {
        max_steps.saturating_sub(1)
    }
}

fn print_gemma_token(
    token: usize,
    tokenizer: &tokenizers::Tokenizer,
    eos_tokens: &[usize],
) -> bool {
    if eos_tokens.contains(&token) {
        return false;
    }
    let tok_str = tokenizer.decode(&[token as u32], false).unwrap_or_default();
    print!("{}", tok_str);
    io::stdout().flush().unwrap();
    true
}

fn generate_gemma4_gpu_mtp(
    prompt: &str,
    tokenizer: &tokenizers::Tokenizer,
    model: &mut gemma4_gpu_model::Gemma4GpuModel,
    assistant: &mut gemma4_mtp::Gemma4MtpAssistant,
    max_tokens: usize,
) {
    let encoding = tokenizer.encode(prompt, true).expect("Failed to encode");
    let input_ids: Vec<u32> = encoding.get_ids().to_vec();

    print!("{}", prompt);
    io::stdout().flush().unwrap();

    let token_ids: Vec<usize> = input_ids.iter().map(|&t| t as usize).collect();

    // Verify defaults to parallel prefill (`forward_verify_parallel`).
    // Opt-in: MTP_VERIFY_SEQUENTIAL=1, MTP_VERIFY_DECODE_BATCH=1.
    let use_parallel_prefill = std::env::var("MTP_PREFILL_PARALLEL")
        .map(|v| v == "1")
        .unwrap_or(false);

    let mut kv_pool = model.create_kv_pool(1, model.kv_capacity);
    let kv_slot = kv_pool
        .allocate()
        .expect("failed to allocate MTP KV slot");

    let logits = if use_parallel_prefill {
        eprintln!("  [MTP] Parallel prefill + decode-faithful verify");
        let logits = model
            .forward_prefill_pool(&token_ids, &mut kv_pool, kv_slot)
            .expect("MTP parallel prefill failed");
        model
            .alias_kv_from_pool(&kv_pool, kv_slot)
            .expect("alias MTP KV failed");
        logits
    } else {
        eprintln!("  [MTP] Decode prefill + decode-faithful verify");
        model.forward_prefill(&token_ids)
    };

    // Upstream: keep id_last out of KV until verify batch [id_last, drafts…].
    let mut id_last = sampling::argmax(&logits);
    let mut mtp_hidden = model.last_hidden_activation();

    if !print_gemma_token(id_last, tokenizer, &[1, 106]) {
        return;
    }

    let start_time = Instant::now();
    let mut tokens_generated = 1usize;
    let mut drafted_total = 0usize;
    let mut accepted_total = 0usize;
    let mut rejected_total = 0usize;
    let mut main_forwards = 0usize;
    let draft_steps = parse_mtp_draft_steps();
    let mtp_adaptive = parse_mtp_adaptive();
    let mtp_p_min = parse_mtp_p_min();
    let mtp_debug = std::env::var("LLAMA_MTP_DEBUG").is_ok();
    let mut mtp_debug_cycles = 0usize;
    let mut accept_history: Vec<usize> = Vec::new();
    let mut draft_us = 0u128;
    let mut verify_us = 0u128;
    let mut main_other_us = 0u128;
    let eos_tokens: &[usize] = &[1, 106];

    'outer: while tokens_generated < max_tokens {
        let tail_steps = effective_draft_tail_steps(
            &accept_history,
            draft_steps,
            mtp_adaptive,
        );
        let n_draft = tail_steps + 1;

        let t_draft = Instant::now();
        let drafted = assistant
            .draft_chain(id_last, &mtp_hidden, n_draft, model, mtp_p_min)
            .expect("MTP assistant draft failed");
        drafted_total += drafted.len();
        draft_us += t_draft.elapsed().as_micros();

        if mtp_debug && mtp_debug_cycles < 5 {
            eprintln!(
                "MTP debug cycle {}: id_last={} n_past={} drafts={:?}",
                mtp_debug_cycles, id_last, model.total_tokens, drafted
            );
            mtp_debug_cycles += 1;
        }

        if drafted.is_empty() {
            // Rare fallback: append id_last with decode. Mixing writers can
            // disturb a parallel session — keep drafts non-empty in practice.
            let t0 = Instant::now();
            let next_logits = model.forward_single_token(id_last);
            main_forwards += 1;
            main_other_us += t0.elapsed().as_micros();
            if use_parallel_prefill {
                let _ = kv_pool.with_slot_mut(kv_slot, |s| {
                    s.seq_len = model.kv_seq_len;
                    s.total_tokens = model.total_tokens;
                });
            }
            mtp_hidden = model.last_hidden_activation();
            id_last = sampling::argmax(&next_logits);
            if !print_gemma_token(id_last, tokenizer, eos_tokens) {
                break;
            }
            tokens_generated += 1;
            accept_history.push(0);
            rejected_total += 1;
            continue;
        }

        let mut verify_batch = Vec::with_capacity(drafted.len() + 1);
        verify_batch.push(id_last);
        verify_batch.extend_from_slice(&drafted);

        let t_verify = Instant::now();
        let verify_tokens = model
            .forward_verify_batch(&verify_batch)
            .expect("MTP verify batch failed");
        if use_parallel_prefill {
            let _ = kv_pool.with_slot_mut(kv_slot, |s| {
                s.seq_len = model.kv_seq_len;
                s.total_tokens = model.total_tokens;
            });
        }
        main_forwards += 1;
        verify_us += t_verify.elapsed().as_micros();

        let mut ids: Vec<usize> = Vec::with_capacity(drafted.len() + 1);
        let mut n_draft_accepted = 0usize;
        for i in 0..drafted.len() {
            let pred = verify_tokens[i];
            ids.push(pred);
            if mtp_debug && mtp_debug_cycles <= 5 {
                eprintln!(
                    "  draft[{}]: drafted={} verifier={} match={}",
                    i,
                    drafted[i],
                    pred,
                    pred == drafted[i]
                );
            }
            if pred != drafted[i] {
                break;
            }
            n_draft_accepted += 1;
        }
        if n_draft_accepted == drafted.len() {
            ids.push(verify_tokens[drafted.len()]);
        }

        accepted_total += n_draft_accepted;
        accept_history.push(n_draft_accepted);
        if n_draft_accepted < drafted.len() {
            rejected_total += 1;
        }

        let rewind = (drafted.len() - n_draft_accepted) as u32;
        if rewind > 0 {
            model.truncate_kv(rewind);
            if use_parallel_prefill {
                let _ = kv_pool.with_slot_mut(kv_slot, |s| {
                    s.seq_len = model.kv_seq_len;
                    s.total_tokens = model.total_tokens;
                });
            }
        }

        let i_h = n_draft_accepted.min(verify_batch.len() - 1);
        mtp_hidden = model.prefill_hidden_activation_at(i_h);

        for &tok in &ids {
            if tokens_generated >= max_tokens {
                break 'outer;
            }
            if !print_gemma_token(tok, tokenizer, eos_tokens) {
                break 'outer;
            }
            tokens_generated += 1;
        }

        id_last = *ids.last().unwrap();
    }

    let elapsed = start_time.elapsed().as_secs_f64();
    let tps = if elapsed > 0.0 { tokens_generated as f64 / elapsed } else { 0.0 };
    let tokens_per_forward = if main_forwards > 0 {
        tokens_generated as f64 / main_forwards as f64
    } else {
        0.0
    };
    let accept_rate = if drafted_total > 0 {
        accepted_total as f64 * 100.0 / drafted_total as f64
    } else {
        0.0
    };
    let assistant_passes = assistant.gpu_passes;
    let total_us = draft_us + verify_us + main_other_us;
    let draft_pct = if total_us > 0 {
        draft_us as f64 * 100.0 / total_us as f64
    } else {
        0.0
    };
    let verify_pct = if total_us > 0 {
        verify_us as f64 * 100.0 / total_us as f64
    } else {
        0.0
    };
    let main_pct = if total_us > 0 {
        main_other_us as f64 * 100.0 / total_us as f64
    } else {
        0.0
    };

    println!("\n\n[Gemma4 E2B Generation - Metal GPU, MTP assistant]");
    println!("  Tokens: {}", tokens_generated);
    println!("  Throughput: {:.2} tok/s", tps);
    println!("  Main-model forwards: {}", main_forwards);
    println!("  Assistant GPU passes: {} ({:.1}x main forwards)", assistant_passes, assistant_passes as f64 / main_forwards.max(1) as f64);
    println!("  Tokens / main forward: {:.2} (need ~2.0+ for 2x speedup)", tokens_per_forward);
    println!(
        "  Wall time: draft {:.0}% | verify {:.0}% | main-other {:.0}%",
        draft_pct, verify_pct, main_pct
    );
    println!("  Context length: {} tokens", model.num_items());
    println!("  Drafted: {}", drafted_total);
    println!("  Accepted: {} ({:.1}%)", accepted_total, accept_rate);
    println!("  Rejected cycles: {}", rejected_total);
    println!(
        "  Draft steps: {} (max), adaptive={}",
        draft_steps, mtp_adaptive
    );
    println!("  Elapsed: {:.2}s", elapsed);
}
