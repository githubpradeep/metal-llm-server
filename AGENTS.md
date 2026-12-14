# Failed Experiments Log

Goal: Close the ~7 tok/s gap between our Metal GPU inference and llama.cpp on
Gemma4 E4B Q4_K_M (M1 Pro). Llama.cpp gets 53.9 tok/s flat regardless of context
length. We match at 25 tok (54.7) but degrade to 47.9 at 200 tok (−12%).

## 1. Dispatch Overhead

**What**: Counted dispatch calls (455/token, ~5.2 μs each = 2.38 ms total
overhead per token). Measured GPU compute time at ~18 ms.

**Result**: 2.38 ms overhead is real but not the gap — at 200 tok the gap is
2.6 ms vs our 25-tok baseline. Dispatch overhead is constant; the gap grows
with context, meaning the attention kernel itself scales worse than llama.cpp's.

**Conclusion**: Not the bottleneck.

---

## 2. `fastMathEnabled=true`

**What**: Set Metal pipeline `fastMathEnabled` to true.

**Result**: Zero performance change. Kernel is bandwidth-bound, not compute-bound.

**Conclusion**: Dead end.

---

## 3. `KQ_NR0=2` (matvec tile geometry)

**What**: Changed matvec tile height from 4 to 2 (fewer output rows per
threadgroup).

**Result**: Slower (42.8 vs 46.1 tok/s). Reverted.

**Conclusion**: 4 is optimal for bandwidth-bound matvec on M1 Pro.

---

## 4. `FUSED_DECODE=0` (disable mega-kernel)

**What**: Disabled the fused decode mega-kernel, running individual ops instead.

**Result**: Same ~47.x tok/s. The bottleneck exists in both paths.

**Conclusion**: Not a mega-kernel issue.

---

## 5. V accumulation stride fix (simdgroup-partitioned access)

**What**: Fixed V-value write-back in the flash attention kernel so each
simdgroup writes to its own partition of threadgroup memory (non-overlapping
float4 lanes).

**Result**: ~47.1 tok/s — within noise of baseline. The stride fix was
correctness-preserving but didn't change performance.

**Conclusion**: Not a shared-memory bank-conflict issue.

---

## 6. Non-flash single-pass attention (tile-free for kv_seq ≤ 256)

**What**: Bypassed the flash-attention per-tile softmax. Loaded all K,V into
shared memory at once, did one large softmax over the full kv_seq.

**Result**: ~47.3 tok/s — same as flash. At 200 tok the tile overhead is
negligible.

**Conclusion**: Flash vs non-flash isn't the differentiator.

---

## 7. `ATTENTION_KERNEL=ggml` (32-thread vec kernel, NWG=1, NSG=1)

**What**: Used the reference llama.cpp vec kernel directly (1 simdgroup, 32
threads per WG, Q into half shared memory, dequantize-on-the-fly).

**Result**: Same throughput as the 256-thread fused flash kernel (~47.x tok/s).
Thread utilization is NOT the bottleneck — both 32-thread and 256-thread
kernels give identical results.

**Conclusion**: Not about thread count or simdgroup count.

---

## 8. `ATTENTION_KERNEL=mwg` (multi-WG vec kernel, NWG=32)

**What**: Implemented llama.cpp's `kernel_flash_attn_ext_vec` pattern with
NWG=32 workgroups (each 32 threads), partitioning the KV cache across groups,
then a reduce kernel to combine. Ported `flash_attn_ext_vec_multi_wg_impl` and
`flash_attn_ext_vec_reduce_impl` from reference.

**Details**:
- 32 workgroups × 32 threads = 1024 threads total per head
- Each WG handles 1/32 of KV cache (C=32 tokens at a time)
- `C × NWG = 1024` tokens per iteration across all WGs
- Small shared memory (~1.8 KB vs ~2.8 KB for vec, ~5 KB for fused)
- Temp buffer: `nrows × DV × NWG + S/M` (~1 MB for E4B)

**Result**: **Worse** — 40.38 tok/s at 441 tok context (vs ~46 estimated for
existing kernel). Root cause: at kv_seq=441, each WG processes only
`ceil(441/1024) = 1` loop iteration. 32 separate WG dispatches × overhead >
benefit. MWG only helps when `kv_seq >> NWG × C ≈ 1024` (e.g., 4k+ contexts).

**Conclusion**: NWG=32 is wrong for our test range (25–441 tok). Would only
help at very long contexts.

---

## 9. MWG scratch buffer bug (`DV4` vs `DV`)

**What**: While implementing MWG, used `DV4` (head_dim/4 = 64) instead of `DV`
(head_dim = 256) for the S/M data offset in the temp buffer.

**Result**: S/M would overlap with O data — garbage output. Fixed during
development, never benchmarked in broken state.

**Conclusion**: Fixed as part of MWG implementation; not a performance factor.

---

## 10. MWG reduce kernel `kernel void` vs `void`

**What**: Declared `flash_attn_ext_vec_reduce_impl` as `kernel void` template,
but entry points call it directly — Metal doesn't allow calling `kernel
functions from other kernel functions.

**Result**: Metal compilation error at runtime (`call to kernel function
flash_attn_ext_vec_reduce_impl`). Fixed by changing to `void`.

**Conclusion**: Fixed during development; not a performance factor.

---

## 11. GQA tiled attention on production fused path (default-on)

**What**: Default `ATTENTION_GQA_Q4` on; wired tiled GQA kernel into
`decode_fused` primary path (was dead code behind `full_fused` only).
Dispatches 2 threadgroups/KV head instead of 8/Q head; loads KV tiles to
threadgroup memory once per tile.

**Result**: **Correctness regression** on E2B Q4_K_M — garbage output
(`くださいまして` loop) at 59.6 tok/s. Root cause: decomposed GQA path
(`encode_fused_attn_q4_gqa_has_kv`) replaced `full_fused` on KV-owning
layers; it appends KV to Q4 cache *before* attention instead of attending
with f32 K/V for `cur_seq` then appending (as `full_fused` does). Reverted:
GQA opt-in (`ATTENTION_GQA_Q4=1`) and **shared-KV layers only**; KV-owning
layers keep `encode_attention_full_fused_q4_0`.

**Follow-up**: Shared-layer GQA still garbage with `ATTENTION_GQA_Q4=1` —
root cause was **splitting QK-norm+RoPE from attention**. Separate
`rmsnorm` + `apply_rotary` + `attention_flash_decode_q4_0_gqa` (even with
partitioned `shared_exp` and device KV reads) does not match the fused
`attention_flash_decode_qknorm_rope_q4_0` kernel. Fix: new fused kernel
`attention_flash_decode_qknorm_rope_q4_0_gqa_{h128,h256,h512}` — same
`flash_load_q_qknorm_rope_hd` + flash attention as the working per-head
kernel, but one threadgroup per KV head (4 query heads share KV reads).
Pending re-benchmark.

---

## 12. llama.cpp shared-KV anchor layers + cache row_bytes

**What**: Fixed `kv_source_layer` for shared layers 24–41 to match llama.cpp
`n_layer_kv_from_start - (is_swa ? 2 : 1)` (anchors 22/23 for E4B, not
same-type scan). Attention cache reads use anchor layer `row_bytes`.

**Result**: Pending benchmark + correctness check on shared full layers.

---

## 13. llama.cpp `flash_attn_ext_vec` MWG (ggml path, `ATTENTION_KERNEL=ggml`)

**What**: Ported llama.cpp's multi-WG vec attention (`NWG=32` + temp buffer +
reduce kernel) into `ggml_flash_attn.metal` / `ggml_flash_attn.rs`. Wired into
`decode_fused` and legacy decode via `encode_attention_ggml_q4_0`. All layers
use ggml MWG for every decode token when `ATTENTION_KERNEL=ggml`.

**Result**: Flat ~49 tok/s regardless of context length — no degradation vs
fused baseline at 200 tok, but also no short-context win. Slightly below
llama.cpp (53.9) and below fused at 25 tok (54.7).

**Conclusion**: ggml MWG is context-stable but not faster than fused flash at
short ctx. Useful as the long-context leg of a hybrid.

---

## 14. `ATTENTION_KERNEL=auto` hybrid (fused <128, ggml MWG ≥128)

**What**: Hybrid routing via `attention_use_ggml_for_layer_kv(has_kv, kv_seq)`:
fused `full_fused` / `qknorm_rope` below 128 KV tokens, decomposed norm/RoPE +
ggml MWG at/above 128. Applied to **all layers** (KV-owning and shared-KV).

**Result** (bench-decode, E4B Q4_K_M, Q4_0 KV):
- `specialized` (fused only): ~54.7 @ 25 tok gen, ~47.9 @ 200 tok gen
- `ggml` (always): ~48.9 @ 25, ~49.1 @ 200
- `auto` v1 (shared layers always ggml): ~50.7 @ 25, ~49.1 @ 200
- `auto` v2 (all layers switch by kv_seq): **~53.5 @ 25, ~50.0 @ 200**

Best throughput profile so far: near-fused short ctx, +~2 tok/s long ctx vs
fused-only. Still ~4 tok/s below llama.cpp at 200+ tok.

**Conclusion**: Hybrid routing works for throughput; threshold tuning (64/256)
not yet explored.

---

## 15. Hybrid auto KV append correctness bug (fixed `cd8f7d9`)

**What**: Interactive essay generation with `ATTENTION_KERNEL=auto` produced
garbage after an initially coherent opening — repetitive "benefits a powerful
benefits…" then endless `###` blocks (~415 tok, 49.15 tok/s, ctx 464).

**Root cause**: At `kv_seq ≥ 128` the path switches from fused flash (KV
append inline) to decomposed + ggml MWG. `fused_kv_attention_enabled()` stays
`true` for `auto` mode, so the decomposed branch skipped explicit
`encode_kv_append` — ggml attention read the cache without the current token's
K/V.

**Fix**: `needs_explicit_kv_append(has_kv, effective_kv_seq)` — returns true
when ggml is active even if fused KV append is otherwise enabled. Applied in
`decode_fused.rs`, `gemma4_gpu_model.rs` (legacy + batch decode).

**Result**: Coherent 358-token essay at **48.52 tok/s** (ctx 407). Hybrid
routing + correctness both working.

**Conclusion**: Any future kernel switch must reconcile KV append semantics
(fused inline append vs explicit append before attention).

---

## Summary (updated)

| # | Experiment | Tok/s | vs llama.cpp (53.9) | Note |
|---|-----------|-------|---------------------|------|
| — | Baseline fused (25 tok) | 54.7 | +0.8 | Ties at short context |
| — | Baseline fused (200 tok) | 47.9 | −6.0 (12%) | Gap opens with context |
| 1 | Dispatch overhead | 47.x | −6.x | Constant ~2.4 ms |
| 2 | fastMathEnabled | 47.x | −6.x | No effect |
| 3 | KQ_NR0=2 | 42.8 | −11.1 | Actually worse |
| 4 | FUSED_DECODE=0 | 47.x | −6.x | No effect |
| 5 | V stride fix | 47.1 | −6.8 | Within noise |
| 6 | Non-flash (tile-free) | 47.3 | −6.6 | Same as flash |
| 7 | GGML vec (32-thread) | 47.x | −6.x | Same throughput |
| 8 | MWG old (llama.metal, NWG=32) | 40.38 | −13.5 | Worse; wrong for short ctx |
| 9 | DV4 bug | — | — | Fixed (correctness) |
| 10 | kernel void bug | — | — | Fixed (compilation) |
| 11 | GQA tiled (default-on) | 59.6 | +6.0 | Garbage output; reverted |
| 12 | Shared-KV anchor fix | — | — | Pending benchmark |
| 13 | ggml MWG always | ~49.1 | −4.8 | Flat; context-stable |
| 14 | auto hybrid v2 | 53.5 / 50.0 | −0.4 / −3.9 | Best profile; 25/200 tok |
| 15 | Hybrid KV append bug | 48.5 | −5.4 | Fixed; essay coherent |

Current best config: `ATTENTION_KERNEL=auto` + Q4_0 KV + fused decode executor.
~50 tok/s at 200+ tok context, ~4 tok/s below llama.cpp. Short-context peak
~53.5 tok/s (not sustained through long generation).

---

## Path to 60 tok/s — pending experiments

Target: ~60 tok/s sustained decode on E4B Q4_K_M (M1 Pro). Current ~50 tok/s
with hybrid auto leaves ~10 tok/s (~17 ms/token) to find. Likely not a single
kernel change — need phase timing to locate the gap.

### E16. Prefill phase timing @ 4k (done 2026-07-11) + decode scaling

Cool E2B Q4_K_M ablation (`PROFILE_ABLATE`, see `benchmarks/prefill_phase_4k.txt`):

| Bucket | Δms @4k | Share | Note |
|--------|---------|-------|------|
| MLP | 4488 | 54% | gate∥up 3119 (ex-gelu ~2650), gelu 467, down 1764 |
| Attn | 2930 | 35% | flash 2107, qkv 821, o 779 |
| PLE | 1555 | 19% | |
| Head | 402 | 5% | |
| CB/embed/rope | 135 | 1.6% | `SKIP_all` floor |
| f16 cast | ~−100 | wash | `SKIP_cast` / `PREFILL_MLP_F16=0` |

Gap vs llama ~585: ~1.24 s. Tile align / kvpad FC: **wash** (exact 4096 ≈ 4112).
Pad/mask / SWA-narrow: low ROI. Next prefill lever: MLP non-matmul + PLE.

Decode (separate): short-prompt bench 51/46/41 @25/200/400 gen; long-ctx chat
decode ~27 @0.8k / ~18 @3k / ~13 @6k → ~10 @31k matches logs.

### E22. Prefill MLP/PLE (2026-07-12) — PLE f32→Q4 was the gap

Gate∥up mul_mm already at peak (~2.64s theory @3.22 TFLOPS matches
`mlp_gate` ex-gelu). `PREFILL_MLP_GATE_F16_DST=1` **worse** (~−10%).

**Win:** PLE `inp_gate`/`proj` are **F32** on Q4_K_M but `qw()` requantized
them to Q4_0 → slow `projection_q4_batch`. Keep dense **f16** + `mul_mm_f16`
(same fix class as `per_layer_model_proj`). Delete `model.q4cache` after.

Result (exact 4096): PLE Δ **~1555→~230 ms**; prefill **~530–572 tok/s**
(was ~500–520). Correctness: `Hello.` + mid-SWA `ZEBRA42` OK. Gap to llama
585 now ~15–55 tok/s depending on thermal.

### E23. Prefill flash h256 NSG=8 (2026-07-12) — matches llama @4k

llama-bench pp4096 FA=1: **593.9 tok/s**. After PLE f16 baseline ~533, flash Δ
~2480 ms. Raised Metal/host NSG for h256 **4→8** (24 KB smem; h512 stays 4).
Cool exact-4096: **581–591 tok/s**, flash Δ ~1900 ms. Correctness: Hello /
ZEBRA42 / short needle OK. Remaining gap to llama is noise/thermal.

### E17. Hybrid threshold sweep (not started)

Sweep auto switch threshold: 64, 128 (current), 256. Measure tok/s at 200 and
400 tok generation; verify text quality at each threshold.

### E18. ggml vs specialized at 400–512 tok (not started)

Force `ATTENTION_KERNEL=ggml` vs `specialized` at long context to confirm which
path is structurally slower and whether hybrid should switch earlier or later.

### E19. KV layout / ggml MWG tiling for E4B head_dim (not started)

Microbench attention kernel only (no MLP/logits). Compare current ggml MWG vs
variants tuned for head_dim=256 and typical kv_seq 400–800 (tile size, prefetch,
loop order). Check row_bytes / group-of-32 packing matches llama.cpp.

### E20. MLP variant sweep (not started)

Toggle `MLP_GELU_F16`, `MLP_GATE_UP_GGML`, `FUSED_MLP_GELU_DOWN` at 200 tok
decode. MLP is ~half of per-layer work; 10–15% savings there ≈ +2–3 tok/s.

### E21. Command-buffer pipelining / micro-batching (not started)

Confirm one CB per token with no implicit device waits. Try batch-2/4 decode to
test occupancy vs dispatch overhead tradeoff.

Unresolved hypotheses (unchanged): KV-cache Q4_0 write bandwidth during decode,
pipeline bubbles between attention and MLP, K-norm/RoPE path differences vs
llama.cpp. Phase timing (E16) should narrow these.

---

## MTP (E2B Q4_K_M + F16 draft head) — verify path optimization (2026-07-17)

Goal: MTP ≥ non-MTP baseline (~44 tok/s, `ATTENTION_KERNEL=auto`, Q4_0 KV,
8192 ctx). Started at ~25 tok/s (sequential verify, 90% of wall in verify).

### M1. Parallel prefill verify now correct + default

Earlier garbage traced to two bugs (fixed prior session): draft-head attention
scratch sized to `hidden_head` instead of `max_head_dim` (512), and f16 MLP
cast feeding the f32 matvec fallback when `should_use_mul_mm` was false.
`MTP_VERIFY_CROSSCHECK=1` now passes on every cycle (parallel == sequential,
all rows). `forward_verify_parallel` (batched prefill chunk) is the default;
`MTP_VERIFY_SEQUENTIAL=1` / `MTP_VERIFY_DECODE_BATCH=1` opt back.

### M2. K-quant `mul_mv_ext` small-batch kernels (batch 2–8)

Ported llama.cpp `kernel_mul_mv_ext_q4x4_f32` (r1ptg=2..5, nxpsg=8) for
Q4_K/Q6_K into `ggml_mul_mv_q4.metal` (`matvec_ggml_ext_q{4,6}K_nx8_r{2..5}`).
Weight row dequantized once, dotted against all batch rows. Routed in
`encode_prefill_kquant_projection` + stacked gate/up for `2 ≤ seq ≤ 8`.
(`mul_mm` at these sizes is **worse**: `MUL_MM_MIN_SEQ=1` → 20 tok/s.)

### M3. Batched lm_head for verify rows

Verify computed logits per row with `encode_matvec_auto_at_view` — the
~440 MB vocab matrix was read once *per row*. Replaced with one
`encode_prefill_projection_auto_batch_view` over all rows. +1 tok/s.

### M4. Tiled flash_attn_ext for small q (default `TILED_EXT_MIN_Q=2`)

Biggest win. Per-row causal attention (one dispatch per q row ×
per-row KV reads) was the verify bottleneck. The tiled ext kernel already
handled small q fine — the `q_len ≥ 20` gate was just llama.cpp's vec/tiled
switch, but our sub-20 fallback is much worse than their vec path. Lowering
the gate to 2 shares KV tile loads across verify rows: seq=3 verify GPU
44 → 36 ms; e2e 37.7 → 42.4 tok/s. Crosscheck still passes.
(`MTP_VERIFY_DECODE_FA=1` per-row decode attention: 73 ms — far worse.)

### Results (399-token essay, adaptive draft, ~42% accept, 1.85 tok/forward)

| Config | tok/s |
|--------|-------|
| Non-MTP baseline (auto) | 43.5–44.5 |
| MTP sequential verify (old default) | 23.5–26 |
| MTP parallel verify + ext matvec | 34.8 |
| + batched lm_head | 37.7 |
| + tiled ext attention (new default) | **42.4** (auto) / **43.1** (specialized) |

Draft-steps sweep (2/3/4/6/7): flat 42–43.8; `p_min` 0.3/0.5 raises accept to
44–48% but lowers tok/s (draft passes cost more than they save). Verify cap
`MAX_MTP_VERIFY_SEQ=8` → max draft steps 7.

### M5. h_nextn pre-final-norm "fix" — WRONG for Gemma4 (reverted)

The generic `llama-graph.h` comment says `t_h_nextn` is "hidden state before
final output norm", but **gemma4.cpp sets it AFTER `output_norm`** (post-final-
norm, the LM-head input) — matching transformers/vLLM/SGLang for this arch.
Tried switching all MTP h_nextn capture sites from `normed_buf` to
`hidden_buf`: accept rate collapsed 42.5% → 21.8%, tok/s 41 → 30. Reverted.
Our existing post-norm capture was already correct. Kept: last-row fix in
`forward_prefill_parallel_self` (was reading row 0 instead of the last row for
multi-token prefill).

### M6. Draft confidence normalized over top-k=10 (llama.cpp parity)

llama.cpp's draft-mtp sampler is `top_k=10`: `cur_p->data[0].p` (the p_min
gate) is the greedy token's softmax over the **top 10 candidates**, not the
full vocab. Ours was full-vocab softmax — systematically lower p, so p_min cut
drafts too early. Now `draft_token_confidence` normalizes over top-k
(`LLAMA_MTP_DRAFT_TOP_K`, default 10; 0 = full vocab).

Sweep (adaptive, auto, 442-tok essay): p_min 0.3 → 44.0% accept / 40.6 tok/s;
0.5 → 46.5% / 39.6–43.7; 0.75 → 50.5% / 43.4. Baseline greedy no-p_min:
42.5% / 41.1–43.5. Accept rises with p_min but tok/s stays within run-to-run
noise (±2) — the extra draft passes still roughly cancel the accept gain.
p_min remains opt-in.

### M7. Fused gate∥up+GeLU ext matvec for verify seq 2–8 (default on)

**What**: Ported the decode-style fused Q4_K gate∥up+GeLU pattern onto the
K-quant `mul_mv_ext` path (`matvec_ggml_ext_q4K_gelu_nx8_r{2..5}`). Each TG
dequants gate row i + up row i, shares activation tiles across the batch, and
writes `GeLU(gate·x)*(up·x)` directly — skips the 2·M·batch intermediate and
the separate `gelu_mul_stacked` dispatch. Wired in `encode_prefill_mlp_gate_up`
when `PREFILL_GATE_UP_EXT_GELU=1` (default), both weights Q4_K, seq ∈ [2,8].

**Result** (adaptive MTP, auto, 442-tok essay, 2 runs each):
- fused ON:  42.4 / 43.3 tok/s (accept 42.5%, identical draft path)
- fused OFF: 42.1 / 41.9 tok/s
- Essay coherent; accept rate unchanged (same greedy tokens).

**Conclusion**: Correct and ~0.5–1.5 tok/s — within run noise / tiny. Expected:
weight bandwidth for gate+up is unchanged (still read both matrices once); only
activation scratch + one gelu dispatch are saved. Does **not** close the
"batch-3 MLP ≈ 1.6× batch-1" gap — that cost is the three weight streams
(gate/up/down) plus occupancy, not the gelu glue. Keep default-on as a clean
path; next verify MLP lever needs a different angle (down-proj / occupancy /
phase timing).

### Remaining gap to >45 tok/s

Verify seq=3 is ~36 ms vs ~22 ms single decode (1.6x for 3 rows). Ablation:
MLP ≈ 12 ms of it (batched ext matvec already; gate∥up + down at batch 3 cost
~1.6x batch-1 despite weight reuse — bandwidth model says should be ~1.1x).
Acceptance is the structural limit: at 42% accept and 1.85 tok/forward, even
free batching caps at ~1.85× per-forward cost. M7 fused gelu was a wash for
e2e. Next levers: draft head quality (accept ~42% → 60%+), or deeper verify
phase timing to find where the 1.6× MLP tax actually lives.

---

## Inkling 2 Mini (inkling2_loop) on Metal — bring-up + first perf pass (2026-12-03)

Baseline: decode 6.4 tok/s, prefill 6.2 tok/s (prefill = one pass per token).
Same-GGUF reference on this M1 Pro (unsloth llama.cpp b12858): 14.4 tok/s
generation, ~33 tok/s prompt. Correctness oracle = that binary
(`--inkling2-test` compares every kernel against CPU dequant / closed-form
math, the tokenizer against `llama-tokenize`, and the continuation against the
server's greedy output).

### Measuring first

`INK2_PROFILE=1` reports compute encoders per token; `INK2_ABLATE=attn,moe,
proj,ffn` drops a phase (timing only). First breakdown at 6.4 tok/s
(156 ms/token): attention ~0, experts 59 ms, projections 38 ms, the rest 58 ms.

**Caution**: ablating the FFN (or the experts) makes decode fall to
0.75 tok/s. Cause: NaN logits → argmax -1 → token id 4294967295 → the embed
kernel reads ~4e9 rows past the mmap. Not a perf finding; forward_token now
clamps the sampled id so an ablation can never index OOB.

### E24. Row-batched matvecs (NR8) — the win

Naive shape was one threadgroup (32 lanes) per output row, so every row re-read
the whole activation vector: a 2304-row projection read 28 MB of x and the
201024-row LM head ~1.8 GB. Weights were never the only stream.

New `ink2_mv8_*` / `*_r8` kernels: 8 rows per threadgroup, lanes stride the
flattened (block, 32-value chunk) space, the 32 activations of a chunk live in
registers and are reused by all 8 rows (experts reuse across gate+up too).
Decode 6.4 → 8.4-9.0 tok/s, prefill 6.2 → 8.6-10.8 (x-traffic cut ~8x,
web weight streams unchanged).

### E25. Encoder consolidation — no effect

Each op had its own `MTLComputeCommandEncoder` (1649/token). Merging them to
one encoder per token (Metal tracks hazards within an encoder) gives 1
encoder/token and **zero** speed change: encoder overhead was never the
problem at this size. Kept anyway (simpler call sites).

### E26. NR8=16 rows per threadgroup — worse

6.6 tok/s vs 8.4 at NR8=8: extra accumulators + xv spill registers and cut
occupancy. 8 is the sweet spot for these shapes.

### E27. fast-math — enabled, correctness unchanged

First tried precise math while chasing a logit mismatch; the real causes were
wrong constants (see below). With those fixed, `fastMathEnabled(true)` gives
identical results — same 7/8 reference top-8 at the first content token, same
30-token greedy match — so it stays on (llama.cpp builds the same way).

### Constants that were silently wrong (all caught by the test suite)

- `1/sqrt(2304)` typed as `0.020841653…` instead of `1/48 = 0.0208333…`: the
  `mix` kernel scale, used by every attention/FFN/output mix.
- UE4M3 subnormal: `m * 2^-9 * 0.5` implemented as `m * 2^-9` (the comment
  even said `* 0.5`).
- `block_iq1_s` is **50** bytes (d + qs[32] + qh[8]); I had copied IQ2_XXS's 66.
- IQ1_S grid bytes are signed (`0xff == -1`), not unsigned.
- IQ4_XS stores low nibbles of the 16 bytes first, then the 16 high nibbles —
  both the embedding and the LM head had them interleaved.
- Q5_K keeps one 32-byte `qh` for four 64-value groups (bit pair per group),
  not a per-group slice.
- Short-conv dynamic taps are `[n_conv, n_heads]`, i.e. `head*n_conv + lag`.
- `n_blocks` (block-residual count) was never reset per token, so from the
  second token on the `mix` kernel read a fifth state that does not exist.

### Where the remaining time goes (9 tok/s = 111 ms/token)

Experts ~60 %, projections ~10 ms, attention ~3 ms, rest (norms, mixes,
control, convs, LM head) the remainder. Expert weight traffic is ~690 MB per
token (48 applications × 8 experts), so at 14.4 tok/s llama.cpp is doing
~10 GB/s and we are at ~6 GB/s: the gap is inner-loop instruction efficiency
(byte-at-a-time grid lookups, per-value sign tests), not bandwidth.

Next levers, in order:
1. IQ expert inner loop: sign-mask XOR (`ksigns64`) + `float4` dot instead of
   a branch per value; expect 1.3-1.6x on the expert kernels.
2. Batched prefill. Two options: (a) layer-outer / token-inner chunking so a
   chunk reuses expert weights out of SLC — no new math, moderate rewrite of
   the forward loop, valid because K/V for every chunk token can be computed
   before the per-token attention; (b) real grouped GEMM with GPU-side
   expert→token bucketing (indirect dispatch), ~S× weight reuse, much larger.
3. Fuse q/k/v into one matvec (needs a stacked weight copy at load).

### E28. Batched prefill (layer-outer / token-inner chunking)

`forward_chunk` advances a chunk of tokens one layer application at a time, so a
layer's dense (~21 MB) and expert (~14 MB) weights are touched once per chunk
instead of once per token. Each chunk token gets its own residual, block list,
prelude copy and message bank; K/V and the per-slot conv state still evolve in
token order, so the result is bit-identical to per-token prefill
(`[C1]` in `--inkling2-test`: logit diff 0.000e0 for chunk 2/4/8).

What it bought, 160-token prompt, chunk 1 -> 8: **10.0 -> 10.85 tok/s (+9%)**.
Chunk 16 is no better. That is far from llama.cpp's 33 tok/s, and the reason is
the one E27 already pointed at: the expert kernels are instruction-bound (grid
lookups, per-value sign tests), so caching weights in the SLC does not help.
Batching only pays when the *dequantization* is shared across tokens, i.e. a
grouped GEMM.

Bug this caught (worth remembering): `encode_add_at` ignored its `out_off` and
always wrote offset 0, so a chunk token's FFN residual landed in token 0's
stream. Symptom was subtle — token 0 bit-identical, token 1 wrong from the very
first layer, and every intermediate buffer (q/k/attn/post-conv/ffn-conv) equal;
only the residual differed. The `[C1]` trace plus the per-buffer detail capture
pinned it in one step.

Next for prefill (design 2, the real win): chunk ~64 tokens, read the router
ids back per layer (48 small readbacks per chunk), bucket tokens by expert, and
dispatch one gate_up/down per distinct expert with the dequantized weight chunk
dotted against every token in that bucket. Expect experts 60 ms -> ~25-30 ms
per token, i.e. prefill 11 -> ~17 tok/s. Nothing in decode changes.

### E29. LM head in a linear format + vectorised i-quant dequant

Two things were measured before writing any kernel.

**(a) The LM head was 32 ms of every token** (`INK2_ABLATE=head`). It is
201024 x 2304 = 246 MB of IQ4_XS read once per token, i.e. 11 GB/s, while the
Q8_0 projections reach ~72 GB/s and an F16 matvec ~170 GB/s. The difference is
that i-quant dequantisation costs about one codebook lookup per weight, so that
kernel is *lookup-throughput bound*, not bandwidth bound. No amount of vector
loads fixes it: keeping the format means paying the lookups.

Fix: dequantise `output.weight` once at load into F16 (the values are exactly
the ones the IQ4_XS blocks decode to, so logits are unchanged) and run the
plain linear matvec plus a softcap kernel. 246 MB -> 922 MB resident and
+3.3 s load time, for 22 ms -> 5.4 ms per token.

**(b) Ported the reference's expert dequantisers** into the 16-value
`float4x4` shape (`dequant_iq1_s`, `dequant_iq2_xxs`, `dequant_iq2_xs`,
`dequant_iq2_s`, `dequant_q2_0`, `dequant_nvfp4`) with 32-bit block loads, and
rewrote the gate//up and down kernels to consume 16 values at a time.

Result: decode 8.9 -> 10.2 (LM head) -> **11.1 tok/s** (experts), prefill
~10.5 tok/s. Expert kernels still match the CPU dequant to 4e-5.

**The lesson from (b)**: vectorising the i-quant dequant gave only ~5 %, and
that is expected in hindsight — the op is bound by ~1 lookup per weight, and
llama.cpp pays the same cost. Their 69 ms/token decomposes as ~55 ms experts
plus ~14 ms everything else; ours is ~55 ms experts plus ~35 ms. So the addressable
remaining decode gap is the *dense* path (projections 19 ms vs their ~9 ms,
which they win with int8xint8 dot products after quantising activations), and
prefill needs the grouped GEMM to amortise the lookups across tokens.

### E30. Grouped-expert GEMM for prefill — implemented, verified, and slower

Design: with a chunk of S tokens in flight, several tokens pick the same expert,
so the expensive part (dequantisation, ~1 lookup/weight) can be shared. The
implementation is three pieces, all in `shaders/inkling2.metal`:

- `ink2_moe_bucket`: one threadgroup per expert scans the routing table and
  writes `(slot << 24 | token)` per match, so the buckets are built **on the
  GPU** with no per-layer host readback (`[A5]` checks the counts exactly).
- `ink2_ge16_*` / `ink2_gd16_*`: one threadgroup per (expert, 8 rows). For each
  K-tile it dequantises the weight tile **once** into threadgroup memory, then
  loads each sub-batch of 8 bucket tokens and accumulates.
- `ink2_moe_reduce_slots`: sums the per-(token, slot) outputs with the routing
  weights.

Correctness is solid: `[A5]` shows the grouped kernels equal the per-token
kernels to 1.5e-6 on real tensors (IQ1_S/IQ2_XXS/IQ2_S gate//up and
Q2_0/NVFP4 down), bucket counts match exactly, and `[C1]` shows chunked ==
per-token logits to 1.3e-3 (different summation order, not a bug). The full
forward still matches llama.cpp (7/8 top-8, 30 greedy tokens).

**But it is slower**, so it is opt-in (`INK2_MOE_GEMM=1`) and off by default:

| prefill, 160-token prompt | tok/s |
|---------------------------|-------|
| default (per-token MoE)    | **10.5** |
| grouped, chunk 8           | 8.0 |
| grouped, chunk 16          | 9.1 |
| grouped, chunk 32          | 9.3 |
| grouped, chunk 64          | crash |

Why the amortisation did not survive:
1. At chunk 32, 256 picks spread over ~120 distinct experts is only ~2.1
   tokens per expert, so the dequant saving is ~2x on the MoE — and the MoE is
   about half of prefill, so at best ~1.3x overall.
2. The kernel pays for that twice over: weights round-trip through threadgroup
   memory (write + barrier + read per K-tile) and there are 3-4 barriers per
   tile, 18 tiles per row block. That is ~70 barriers per threadgroup versus
   zero in the per-token kernels, which keep everything in registers.
3. Most of the 128x144 grid exits immediately (empty buckets), but the TGs that
   do run are long and latency-bound.

To make this pay the shape has to change, not just the chunk size:
(a) keep the K-tile in **registers** per thread (one row per thread, 32 values
at a time) so there is no threadgroup round-trip and no per-tile barrier, with
the bucket's activations resident in threadgroup memory (f16) for the whole row;
(b) chunk 64-128 with a compacted grid (indirect dispatch) so only non-empty
expert buckets launch; (c) the ~55 ms of dense projections and the small ops
must come down in the same pass, or a 2x MoE win stays hidden.

Kept in the tree because the pieces are verified and reusable: the bucketing,
the 16-value dequantisers and `[A5]` are exactly the scaffolding the register
version needs.

### E31. Why P1/P4a were neutral: the tiled GEMM is compute-bound, not IO-bound

P0 (benchmark harness), P1 (tiled dense GEMM), P4a (row-batched mix/norm) and
the wiring of the chunked dense prep all landed and are exact ([A6] 1e-7,
[A9] 0.0, [C1] 1.6e-3), but prefill did not improve:

| prefill, 376-token prompt | tok/s |
|---|---|
| default (per-token) | 9.6 |
| chunked + batched dense, chunk 8 | 9.3 |
| chunked + batched dense, chunk 16 | 9.3 |

`--ink2-mm-bench` isolates the reason (layer-0 wq, Q6_K, 3072 x 2304):

| tokens | mul_mm ms/token | matvec ms/token | ratio |
|---:|---:|---:|---:|
| 1 | 1.42 | 0.36 | 3.93 |
| 4 | 0.17 | 0.13 | 1.33 |
| 8 | 0.11 | 0.11 | 1.02 |
| 16 | 0.09 | 0.09 | 0.99 |

The tiled kernel reads the weights ~8x less often, yet per-token time is
**identical** — so it is not limited by weight traffic at all. It executes
8 x 3072 x 2304 MACs in ~1.46 ms = ~38 GFLOP/s, while a scalar loop that reads
one float from threadgroup memory per FMA can reach only a few hundred
GFLOP/s at best. The saving is spent on an 8x slower compute loop.

Therefore the tiled GEMM needs what llama.cpp's `kernel_mul_mm` has and mine
does not: **vectorised tiles and `simdgroup_matrix` MMA** (`simdgroup_half8x8`),
not a scalar inner loop. The plan's own fallback applies - port `mul_mm`
wholesale rather than iterate on the scalar version:

1. dequantise the tile into `half` (not float) threadgroup memory,
2. load `simdgroup_half8x8` fragments,
3. `simdgroup_multiply_accumulate` for the 8x8 tiles (a 32x32 or 64x64 output
   tile per threadgroup with 4 simdgroups),
4. vectorised (float4/half4) remainder path for partial tiles.

Same conclusion for the expert GEMM (E30): both designs die on scalar compute,
not on memory. That single change is the gate for P1, P2 and P3.

Measured helpers that are reusable and verified: `deq32_*` (32-value index math
for all seven dense formats), `[A6]`/`[A9]` crosschecks, the GPU bucketing, the
`mul_mm` harness in `--ink2-mm-bench`, and the paired `tools/ink2_bench.py`.

---

## Inkling 2 Mini — honest measurement, then the small-op win (2026-12-05)

Baseline from `llama-bench -p 160,376 -n 32 -r 3` on the same M1 Pro:
**pp160 128.65, pp376 148.90, tg32 17.01 tok/s**. Ours before this session:
pp ~9.8-10.8, tg ~10.2-10.6.

### E32. Ablation timing is unusable here; isolate ops instead

Dropping a stage inside the real graph does not just change speed, it feeds
denormals/NaN forward. Measured `INK2_ABLATE` deltas on the decode token came
out non-monotonic (`mix` ablated: 197 ms/token vs a 134 ms baseline; `attn`
faster, `ctrl` *slower*). Discarded the approach.

`--ink2-op-bench` (`src/inkling2/opbench.rs`) times one op at a time on real
weights, N reps inside one command buffer, and prints calls/token from the
actual schedule plus GB/s. Calibration: the F16 LM head reads 922 MB in 6.38 ms
= **144 GB/s**, which matches the streaming bandwidth measured earlier, so the
harness is trustworthy for large streaming ops.

Findings (decode, ~96 layer applications, produced ~459 ms of summed "time"
against a 92 ms real token, so treat absolute values as upper bounds but
ratios/GB/s as sound):

| op | ms/call | calls/token | GB/s |
|---|---:|---:|---:|
| lm head (F16, 922 MB) | 6.38 | 1 | 144 |
| attention @512 | 0.39 | 48 | — |
| expert gate_up (8) | 0.355 | 48 | — |
| block mix | 0.139 | 96 | — |
| expert down (8) | 0.222 | 48 | — |
| control gate | 0.183 | ~96 | — |
| matvec attn_q (Q6_K) | 0.173 | 48 | 44 |
| router top-8 | 0.097 | 48 | — |
| matvec attn_k (Q8_0) | 0.069 | 48 | 37 |
| matvec sink_proj | 0.059 | 48 | 1.9 |

Two things follow. First, every trivial op (clip, conv, kv append, residual
add) lands at a **~15 us floor** regardless of its size, which is the CPU
encode rate being measured once the GPU work is smaller than the encoding - so
the small-op tail is dispatch-bound, not GPU-bound (this is also why prefill
costs the same per prompt token as decode: both issue the same per-token
dispatch sequence). Second, `mix`/`control`/`router`/`sink_proj` are
latency-bound by construction: they run in *one* threadgroup and let only a few
lanes participate in a 2304/4608-long reduction.

### E33. Parallel mix + control: 1.49x decode, 1.3x prefill (kept)

`ink2_mix_par` (256 threads per (token,query), one pass computing both
`|state|^2` and `q.state` per state, simd+tg reduction) and a three-dispatch
control (`ink2_ctrl_scale` -> `ink2_ctrl_down_par` 64 threadgroups x 256 threads
-> `ink2_ctrl_up_par` 72 warps with float4 rows). `INK2_PAR_SMALL=0` restores
the serial kernels.

| | serial | parallel | |
|---|---:|---:|---|
| control gate | 0.183 ms | 0.039 ms | 4.7x |
| block mix | 0.139 ms | 0.043 ms | 3.3x |

End-to-end decode, three interleaved pairs (this machine drifts >10% between
batches, so only alternated pairs are meaningful):

| pair | serial ms/tok | parallel ms/tok | saved |
|---|---:|---:|---:|
| 1 | 95.92 | 63.52 | 32.4 |
| 2 | 94.40 | 65.21 | 29.2 |
| 3 | 91.80 | 62.41 | 29.4 |

**10.6 -> 15.7 tok/s (1.49x).** Paired `tools/ink2_bench.py` against llama-cli,
same prompts: pp 13.9/14.0 vs 104.8/113.3 (7.5-8.1x behind, was ~13x),
tg 14.6/13.3 vs 16.2/15.9 (**1.11-1.20x behind, was ~1.6x**).

Correctness: `[A12]` mix 4.6e-7, control 1.5e-6 (reassociation only);
`[C1]` chunked vs per-token **0.000e0**; 30/30 greedy tokens; all kernel checks
green.

### Rejected in the same pass (defaulted off)

- **MMA tiles** (`INK2_MMA`): `[A6]` still misses the 2e-4 gate and `[C1]`
  differs by 2.9 logits, because the tile rounds weights to f16 and routing is
  discrete. The earlier green summary was an artifact of `[C1]` skipping itself
  when MMA was on; that skip is removed. Off.
- **Vectorised Q6_K matvec** (`INK2_MV_VEC`): ported the reference structure
  (16 lanes per 256-value block, hoisted activations, per-quarter scales) and
  swept rows-per-warp 1/2/4/8. No change (0.157-0.20 ms vs 0.157 scalar), so
  the quantised matvec is not limited by unpack structure or warp count at these
  shapes. Default off, kernel kept.

### E34. Parallel router: decode parity (kept)

`ink2_router_topk` had the same shape as the control gate: one lane per expert
reducing 2304 values serially in a single threadgroup, 0.097 ms per call.
Split into `ink2_router_proj` (128 threadgroups x 256 threads -> `sig[128]`) and
`ink2_router_sel` (the original 128-lane selection over `sig[]`, kept
byte-identical: strictly-greater max scan, lowest index wins ties, unbiased
sigmoid weights normalised then scaled).

Interleaved pairs over all three (mix + control + router, `INK2_PAR_SMALL=0` vs
default): 94.8/94.4/91.1 -> 60.3/59.2/60.0 ms/token. **Decode 16.7 tok/s** vs
llama-bench tg32 **17.01**, i.e. parity at short context.

Paired `tools/ink2_bench.py` against llama-cli, same prompts:
pp 11.0/15.5 vs 102.1/129.1 (8.3-9.3x behind), tg **15.5/13.9 vs 17.1/16.9**
(1.10x / 1.21x behind). The decode gap now *grows with context*, which is the
attention kernel (0.39 ms/call at 512 positions x 48 calls = 19 ms).

Correctness after the router change: `[A4]` router ids green, `[C1]` chunked vs
per-token **0.000e0**, 30/30 greedy tokens, all checks green.

### E35. Split-KV decode attention: decode parity at long context (kept)

The single-pass kernel launches one 32-thread threadgroup per query head, so at
512 positions only 24 threadgroups run on a 16-core GPU and each walks the KV
range serially (measured 0.39 ms/call, 48 calls/token). `ink2_attn_split`
partitions the range into `INK2_ATTN_NWG` groups per head with private online
softmax, and `ink2_attn_merge` combines them (exp(m_g - m) weighting, then the
unchanged zero-value sink column). Below ~128 positions the single pass is kept:
the merge would cost more than the parallelism buys.

`[A14]` checks every group count against the serial kernel: full attention at
positions 0/37/511/1024 and the wrapped SWA ring at 900, all within 6.6e-6
(reassociation of the max/exp order only).

At a 376-token context, two runs each:

| INK2_ATTN_NWG | pp ms/tok | tg ms/tok | tg tok/s |
|---:|---:|---:|---:|
| 0 (single pass) | 58.51 | 69.76 | 14.33 |
| 2 | 54.90 | 64.77 | 15.44 |
| **4** | **53.46** | **60.47** | **16.54** |
| 8 | 53.96 | 60.39 | 16.56 |

4 is the default (ties 8 on decode, better on prefill; prefill gains because the
same kernel serves the prompt). Paired `tools/ink2_bench.py` afterwards:
**decode 16.2/15.8 vs llama-cli 16.5/16.6 tok/s (1.02x / 1.05x)**, i.e. parity
at both 160- and 376-token prompts, and prefill 14.9/15.6 vs 105.3/129.6
(7.1-8.3x behind).

### E36. What prefill actually needs (measured, not landed)

Re-ran the existing batching switches now that mix/control/router/attention are
fast. 376-token prompt, ms per prompt token, best of two:

| config | pp ms/tok | tok/s |
|---|---:|---:|
| default (chunk 8, per-token path) | 54.4-54.9 | 18.4 |
| chunk 32/64, no batching | 60.1-60.7 | 16.5 |
| + `INK2_BATCH_DENSE` | 51.6-52.4 | 19.1 |
| + `INK2_MOE_GEMM` (grouped experts) | 63.5 | 15.7 |
| + both + `INK2_MMA` (f16 tiles) | 42.6-48.7 | 20.5-23.5 |

So the tiled dense GEMM is worth ~6% (`[C1]` 1.37e-3, 30/30 greedy, exact
enough), the grouped expert path is still *slower*, and the f16 tiles add only a
few percent on top. Larger chunks without batching are actively worse (the
scratch growth evicts weights from the SLC, ~11%).

That leaves prefill at ~52 ms/token against llama.cpp's 7.8 ms/token. The budget
is now: routed experts ~28 ms (each prompt token re-reads 8 experts; llama.cpp
reads each expert once per 160-token batch), the per-token stage tail (control,
conv, clips, kv append, table build, router - one dispatch each per token),
and dense ~14 ms. Closing it needs, in order:

1. a *correct and faster* batched expert GEMM over the chunk (the pieces exist:
   GPU bucketing, 16-value dequantisers, `ink2_mu_*`/`ink2_md_*` MMA versions;
   the MMA ones lose at chunk 64 because 4 tokens/expert does not amortise the
   bucket dispatch, so the next attempt is register-resident multi-vector dots
   with the bucket packed once per chunk);
2. batching the per-token tail into one dispatch per stage per chunk (needs
   row-batched conv/clip/kv/table kernels and a batched control/router);
3. only then re-check the f16 tile question. Note the test-design issue: `[C1]`
   compares chunked vs per-token *bitwise*, which no f16 tile can satisfy, so
   adopting tiles requires a companion gate that compares chunk sizes with the
   *same* kernel family plus the existing llama.cpp-logit and 30-token checks.
   Do not simply widen `[C1]`.

### Next, in measured order

1. **Prefill, 7-8x behind and now the only large gap.**
   It is not a GEMM problem: it issues the
   per-token dispatch sequence (mix/control/conv/clip/router/attn) once per
   prompt token, so it costs what decode costs per token. The batched chunk
   graph in `docs/12` (one dispatch per stage per chunk, repeated passes
   included) is the lever; `ink2_mix`/`ink2_rms_norm_rows`/`mul_mm`/the grouped
   expert kernels are already written for it.

---

## Inkling 2 Mini — DSpark/DFlash 2 on Metal, and why pick-dedup experts lose
## (2026-12-13)

Baseline on the M1 Pro (16 GB), `--inkling2-bench --ctx 2048 --lens 32,376,1024
-n 32`: decode **17.70 / 17.59 / 17.25 tok/s**. Single-decode weight streams per
token (`tools/ink2_weight_budget.py`): projections 1.236 GB (Q8_0 0.918 of it),
F16 head 0.922 GB, active experts 0.920 GB, loop control 0.226 GB, router
0.057 GB = 3.36 GB. At 144 GB/s that is 23.3 ms of a ~57 ms step.

### E37. The external drafter was the missing half, not our verifier

Measured with `tools/ink2_spec_study.py` against a Release build of upstream
`06e5baa97` and the Unsloth `b12649-mix-c7059d6` macOS binary, same target
GGUF (`2f953a44…`), 57-token Python prompt, temperature 0, 96 generated
tokens, one slot, no cache reuse:

| Server | Mode | Accepted | Decode tok/s |
|---|---|---:|---:|
| Unsloth | plain | — | 15.18 / 15.19 |
| Unsloth | old DSpark 2 | 58/74 | 18.78 |
| Unsloth | current DSpark 3 | 67/82 | 19.28 |
| upstream | plain | — | 15.34 / 15.34 |
| upstream | current DSpark 3 | 67/82 | 18.80 |
| upstream | **DFlash 2, 7** | **82/89** | **28.64** |

(Idle machine. The first pass of this table ran at load average 20+ and read
16.06/17.94/18.67/15.44/16.43/27.98 — the drafter ratios held, the DSpark
absolutes were load-limited.)

`incoai/Inkling-2-Mini-DFlash2` (Q8_0 GGUF `fb1401ea…`) at depth 7 over three
cases, two runs each: code 27.8/27.9 (plain 15.2), 1017-token context
22.7/23.4 (plain 9.9), prose **10.3/10.5 (plain 15.2)** — prose collapses
because acceptance falls to 59/239, so the backoff in the roadmap below is not
optional. Text hashes matched greedy except one depth-3 prose run that did not
recur. The installed Homebrew binary predates the Inkling DFlash 2 merge and
accepted **0/242**; a 0-acceptance smoke test is never evidence about a drafter.

**This is the finding that matters: DSpark is not the drafter to chase.**
Our own DSpark was already at parity (18.6 vs llama.cpp 17.6 and 16.4), so
the ~7% gain was the technique's ceiling on this MoE, not an implementation
gap. DFlash 2's 7.3 tokens per round is what makes verification pay.

### E38. Expert pick-dedup is slower, and the reason is structural

`INK2_VERIFY_REUSE=1`: one SIMD group ballots the picks of its expert (two
`simd_sum` masks covering up to 64 picks), the first pick computes every pick
of that run in chunks of four, results scatter back to the original slots so
the caller's weighted reduction is unchanged. `[A16]` compares it against the
flat `(token, slot)` kernels on collision-heavy routing at 2/3/4/8 rows on
blocks 0/5/16: **bit-identical** (max 1.4e-6, mostly 0.0).

| verify rows | flat ms | reuse ms |
|---:|---:|---:|
| 2 | 96.73 / 98.42 | 120.53 / 108.12 |
| 3 | 123.65 / 125.82 | 132.42 / 134.56 |
| 8 | 285.98 / 287.76 | 306.83 / 306.40 |

(Two interleaved runs. An earlier pair taken while the machine was at load
average 33 read 98/138/125/134/156/168/289/310 — same ordering, so the
conclusion never depended on a quiet box.)

Measured redundancy is high (34.6% at 3 rows, 55.8% at 8), so the work saved
was real. It still lost, because the flat path is **saturated on pick
parallelism** (64 picks × 288 threadgroups at 8 rows), and this kernel trades
`k` parallel threadgroups for `k` serial picks inside one. Work down 56%,
parallelism down by the same factor, plus `acc[4][8]` and four `float4x4`
activation fragments per lane cost occupancy. Deduping across rows does not
even save the activation read — different rows are different tokens.
**A matvec shaped like this cannot win by deduplicating picks.** To cut the
expert stream and keep the parallelism you need weights read once per tile
across rows: 8×8 `simdgroup_matrix` tiles, i.e. llama.cpp's few-row MMA
(`#29869`, and `#30047` for `MUL_MAT_ID`), not a leader/serialise scheme.

The 8-row reward is still large — `INK2_PROFILE_ROWS=8 --profile-verify` on
the same prompt: baseline 291.78 ms = gate/up 117.82 + dense 79.78 + down
47.08 + head 11.37 + ~36 ms of routing/control/mix/conv. Every one of those
scales ~linearly in rows at 8 rows, so the headroom is in per-row tile reuse,
not in routing.

### Next, in measured order

1. Port the few-row MMA kernel for the two formats that dominate: Q8_0
   (0.918 GB of projections) and Q6_K (0.203 GB), two to eight rows, weights
   loaded straight into `simdgroup_half8x8` fragments exactly as `#29869`
   does (integer weights are exact in half; only the K-slice order changes).
   Gate it on `[A16]`-style comparison plus the greedy/logit checks. Then the
   expert MMA over a compacted bucket — note `#30047` would pick matvec at
   our 0.5 assignments per *available* expert, but 2.26 per *active* expert.
2. Only then the DFlash 2 draft graph (5 layers, noncausal block 8, conv
   kernel 2/group 16, rank-256 top-16 selector lattice, softcap 30) — it is
   what turns 8 rows into 7.3 tokens, and 8 rows costs 289 ms today.
3. Confidence-gated verify length with plain-segment fallback, or prose
   regresses (measured above).

### E39. Tiled dense MMA at short row counts, and the eight-column matvec

`INK2_VERIFY_MMA=1` routes the short-verify projections through the existing
tiled `simdgroup_matrix` kernels (`ink2_prefill_mm_*`, 64 weight rows and 32
token columns per threadgroup) instead of `VERIFY_MV`. Quiet machine, two
interleaved runs each: **3 rows 123.93/124.71 flat vs 234.75/234.88 MMA
(1.89x slower); 8 rows 287.51/285.69 vs 346.35/347.85 (1.21x slower)**. It
dequantises each weight row once per 64-row tile but leaves 48 threadgroups
for a 3072-row projection and pads activations to 32 tokens.

`VERIFY_MV_T8` (default on, `INK2_VERIFY_T8=0` restores) gives five to eight
rows one eight-column threadgroup instead of two four-column groups, so each
weight row is walked once. Three interleaved runs: **8 rows 291.13 -> 287.02
(-1.4%), 9 rows 331.26 -> 327.90 (-1.0%), 16 rows 558.12 -> 549.08 (-1.6%)**,
with the four-row control unchanged (155.89 vs 155.61), which bounds the noise
at about 1.5%. Small because it only removes the weight unpack — the eight
token dot sets are unchanged, and those dominate.

Both confirm the same rule as E38: at 2-8 rows this GPU is limited by
parallelism and dot throughput, not by weight traffic. Verification is close
to its floor in this shape (~292 ms for 8 rows against the reference engine's
~255 ms), so the remaining gap is the drafter's 1.85 vs 7.31 tokens per round,
not the verifier.

### E40. DFlash 2 draft, stage 1: conv and selector lattice verified

Read the graph out of upstream `06e5baa97` (`src/models/dflash.cpp`,
`dflash2.cpp`, `common/speculative.cpp`) and confirmed the metadata and tensor
shapes against the published `maternion/Inkling-2-Mini-DFlash2-GGUF` Q8_0
(`fb1401ea...`): 5 blocks, hidden 2304, 32x128 heads, 8 KV heads, FFN 6912,
non-causal, block 8, conv kernel 2 in groups of 16, window 2048, selector rank
256 over top-16, softcap **after** the correction term, taps `[5, 23, 41, 48]`.
Full spec in `docs/15`.

Two passes per round: inject one K/V row per layer from `fc` over the four
target features, then run the 8-position noise block `[id_last, MASK x 7]` with
the target's token embedding, token norm and F16 head. Residuals are added
after the side-1 convolution; the block never reaches past its own start.

Landed `src/shaders/inkling2_dflash2.metal` + `src/inkling2/dflash2.rs` with
`[D2]` in `llama-sinks TARGET.gguf --ink2-dflash2-selftest DRAFT.gguf`:
`df2_conv` 1.192e-7 on both sides against the closed form on real
`conv_base`, and `df2_selector` 2.146e-6 against a CPU Q8_0 dequant. Both ok.

Two bugs worth remembering:

- A `[[threadgroup(0)]]`-declared buffer is **not** allocated by
  `dispatch_thread_groups`; without `set_threadgroup_memory_length` it reads
  garbage (the selector scored 1.488 off). Use a static `threadgroup` array.
- Two simdgroups sharing one condition buffer race when they walk different
  predecessor candidates. Give each its own slice.

Remaining for a usable drafter: the five-layer block forward, the shared head
and the lattice walk. Then the acceptance gate: depth 3 should accept in the
70-90% range the reference shows (82/89 at depth 7), and greedy output must
stay identical because the target still verifies every token.

### E41. DFlash 2 draft ported end to end — it runs, but acceptance is 0%

`--dflash2 DRAFT.gguf` now loads the sidecar, captures the four target taps,
injects target-feature K/V for every committed row, runs the five block layers
and the lattice walk, and proposes. `Draft2` owns: conv, selector, rope
(base 10000, against the target's 1e6), block attention (32 q / 8 kv, ratio 4),
SwiGLU over 6912, and a greedy top-16.

**Result: 0/183 accepted.** Greedy output is still bit-exact
(`greedy_match=true`) because the target verifies every proposal, so nothing
is dangerous — the drafter is simply useless so far, and LoopSpec reports
0.30x.

Linear algebra bugs found and fixed on the way in, all real:

- `commit_kv` projects up to a full chunk of rows; `g`/`k`/`v` were sized for
  eight, so a 512-row prefill wrote ~50x past the end and corrupted neighbours.
  The symptom was `-inf` logits from round two onward.
- The injected K/V is per **committed token**, not just the anchor. Injecting
  only the anchor left the draft cache zeroed for positions 0..56.
- The draft's RoPE base is 10000; the shared rope kernel hardcoded the
  target's 1e6. Now a kernel argument.

Debugging narrowed it to the block forward, not the selector:

- `INK2_DF2_DEBUG=1` prints each position's candidate ids, logits and pick.
  At the first round all four positions rank the *same* token (id 13) first
  with logits within 0.08 of each other, and the true continuation is not in
  the top-16 at all.
- `INK2_DF2_NOCONV=1` (bypass both convs) leaves that ranking unchanged, so
  the convolution is not the cause.
- The selector is the one piece verified against a closed form, but `[D2]`
  compares it against *this* reading of the reference formula, so a matching
  error would be invisible. Re-derive `score[k][j]` layout from
  `ggml_mul_mat(successor, cond)` if the forward turns out correct.

Next, in order: dump llama.cpp's own `dflash2_lattice` / logits for one block
through `cb(...)` and diff against ours position by position — that separates
"forward is wrong" from "selector is wrong" in one step, which guessing
cannot.

### E42. DFlash 2 deleted and rewritten — correct proposals and first speedup (2026-12-14)

Replaced `src/inkling2/dflash2.rs` and
`src/shaders/inkling2_dflash2.metal` from the upstream graph instead of
continuing to patch E41. Four independent correctness bugs remained after the
early buffer fixes:

1. Injection omitted the RMS norm with `enc.output_norm.weight` after `fc`.
2. SwiGLU dispatched `FF*n` **threadgroups** of 256 threads, not
   `ceil(FF*n/256)` groups: a 256x out-of-bounds read/write.
3. Selector predecessor rows for positions >=2 were copied from the zeroed
   `pred` buffer itself rather than `cand`, so those positions conditioned on
   token 0.
4. `ink2_verify_head` only computes four token columns. Calling it with eight
   rows read `val[4..]` out of bounds and made every round reject after the
   first few good proposals. Chunk the shared head by four rows.

Also fixed: single-predecessor selector synchronization now uses
`simdgroup_barrier` (a threadgroup barrier was divergent when only simdgroup 0
entered), top-k ties select the lowest token id, SwiGLU has an explicit bounds
check, SWA begin is per query position, and `--with-lookup` no longer routes
DFlash 2 through the sidecar-free self-draft policy.

`[D2]` is now an asserting real-weight suite: feature gather + fc + encoder
norm 9.298e-6, conv 1.192e-7, QK norm + RoPE 1.729e-6, attention 1.490e-7,
bounded SwiGLU sentinel intact, top-16 exact, selector 2.146e-6, and 8-row
shared-head CPU crosscheck 3.576e-7. An independent source review found no
other upstream math, Metal dispatch, allocation, or partial-commit mismatch.
All 75 Rust tests pass.

Corrected 32-token code run: **27/27 accepted (100%)**, zero rejects,
greedy match, **20.96 vs 16.42 plain steps/s (1.277x)**. The 96-token request
stopped at EOS after 80 tokens: **70/70 accepted (100%)**, zero rejects,
greedy match, **23.30 vs 17.93 plain steps/s (1.299x)**. DFlash 2 remains
opt-in. Draft execution is now the performance bottleneck; correctness no
longer is.

### E43. DFlash 2 wired into the OpenAI server (2026-12-14)

`--inkling2-serve` now accepts `--dflash2 PATH` and `--draft-len 1..7`
(default 3 after the server sweep in E44). The worker uses the same propose -> target verify -> accepted
prefix journal commit as LoopSpec, then feeds accepted and corrected tokens
through the existing text/tool/SSE router in order. Forced tool headers use
ordinary decode until all header choices are resolved, proposals truncate at
EOS, and the draft width is clamped to the remaining `max_tokens`. DFlash KV is
append-only, so existing prompt checkpoints remain valid; batched prefill is
required and `INK2_BATCH_PREFILL=0` is rejected at startup.

Validation: all 75 Rust tests pass. Against the plain server, a real API check
found identical non-streaming messages, SSE output identical to non-streaming
output, and semantically identical forced tool calls (`get_weather` with
`{"city":"Paris"}`; generated call IDs intentionally differ).

### E44. Server reaches and passes llama.cpp DFlash 2 on the fair prompt (2026-12-14)

The first same-prompt server comparison (55 tokens, temperature 0, 96 output
tokens) was **13.93 tok/s ours vs 19.76 upstream**. HTTP was not the problem:
DFlash execution dominated. Our plain server measured 17.77 on the same prompt.

Measured changes:

| Change | Server tok/s |
|---|---:|
| Initial DFlash 2 server | 13.93 |
| Original IQ4_XS head, dequantized once for 8 rows | 14.47 |
| Best fixed-length sweep before draft fusion (len 5) | 16.95 |
| GPU predecessor setup + Q8 eight-row reuse (len 3) | 18.73 |
| Acceptance-reactive draft lengths (rejected) | 16.64 |
| **Q8_0 few-row MMA, len 3** | **21.35** |

`src/shaders/inkling2.metal` now has the upstream RT=1 Q8_0 integer-MMA path
(NT 1/2/4, NSG K-slices, late block scale) for 2–8 rows. It is used by target
verification and DFlash projections. `INK2_VERIFY_Q8_MMA=0` restores the old
matvec. The shared head stays in its original 246 MB IQ4_XS format rather than
streaming the 922 MB F16 expansion twice. GPU `df2_previous` removes the second
proposal command buffer. Server default draft length is 3; length 7 remains
useful for highly predictable code.

Correctness: real-weight DFlash selftests pass, teacher-forced verification at
2/3/4/8 rows passes, greedy output matches, and 75 Rust tests pass. The MMA
win is from the same server benchmark prompt where the baseline was 13.93;
upstream's 19.76 is the paired reference. A fresh run with default settings
(draft length 3, MMA on) measured **19.93 tok/s**, slightly above that upstream
reference. A second code prompt also favored fixed length 3 over 7; the
acceptance-reactive scheduler remains rejected. Final JSON, SSE, and forced
tool-call comparisons all match the plain server.

### E45. OpenAI content-part arrays (Pi client) (2026-12-14)

`tools::Message.content` previously accepted only strings, so Pi failed with
`messages[1].content: invalid type: sequence, expected a string`. The custom
deserializer now accepts a string, null, or an array of `text`, `input_text`,
and `output_text` parts, concatenating their string `text` fields. Other part
types still fail explicitly because this engine has no image/audio input.
Two unit tests cover string/parts/null and rejection; full suite is 77/77.
README documents the accepted forms. A live API check confirmed that a
`text` + `input_text` array produces the same completion as the equivalent
string, with JSON/SSE/tool-call comparisons still green.
