# Inkling 2 Mini — Metal engine design and performance gates

Next experiments: [Beyond parity: decode and prefill](13_inkling2_next_perf.md).

## Default engine (2026-12-13)

### Reusing an in-flight conversation

The checkpoint used to end at the prompt, so every follow-up re-prefilled the
assistant turn the client sent back. The worker already owns the state after
those tokens, and a new turn only appends markers plus the user message. A
request now continues from the live position when the incoming prompt starts
with the exact tokens forwarded during the previous job; the sampled token at
the length limit is excluded until it is actually forwarded. Re-tokenized or
edited answers, a different tool list, and reasoning that the client dropped
fall back to the checkpoint, which still covers the prompt only.

The capture also records which tokens it forwarded, and the generation loop
skips the vocabulary projection on tool-header tokens whose next id is fixed
by `tool_choice` until the candidate names diverge.

Server timings on the M1 Pro (one process, `reasoning_effort: none`):

| Request | Cached tokens | Before | After |
|---|---:|---:|---:|
| 160-token answer, then "which is the first number?" | 30 of 201 | 2.59 s | 1.33 s |
| tool result after a required 31-token call | 110 of 150 | 1.78 s | 1.24 s |
| same follow-up after an unrelated request (cold) | 0 of 201 | 2.79 s | 2.85 s |

Cached and cold requests returned identical text, and `tools/ink2_serve_check.py`
now asserts the 189-token hit, the 0-token miss after a reset, and that an
edited answer reuses only the prompt. `tools/ink2_tool_check.py` covers the
fixed-header path by declaring `get_time` and `get_weather`, whose token
prefixes diverge mid-header.

### Kernel micro-optimisations in the same pass

NVFP4 down-projection weights decode through a 512-byte `char2` table keyed by
the packed byte, and the UE4M3 sub-scale uses an exponent rebase instead of
`exp2`. IQ1_S grid bytes are reinterpreted as `char` rather than sign-tested.
Isolated measurement: NVFP4 expert down 193 → 180 µs (-7%), IQ1_S gate/up
unchanged within noise. End to end the expert down op still measures
0.124 ms/token, so decode is unchanged at this resolution — the lookup table
removed arithmetic, not the weight traffic that dominates the kernel.

### Decode tuning

The split-KV kernel fetches pairs of positions before updating the online
softmax in order. The default is now up to eight groups per query head
(`INK2_ATTN_NWG`), with one group through 128 positions. Small floating-point
projections use one row per SIMD group, Q6_K and fused expert gate/up use
four, and the LM head and expert down retain eight. The last matvec tile
duplicates the last valid weight row for unused lanes.

M1 Pro, same UD-IQ2_XXS GGUF, old/new/new/old release binaries, mean of
two runs per binary (`--inkling2-bench --ctx 2048 --lens 32,376,1024 -n 32`):

| Actual prompt tokens | Before decode tok/s | After decode tok/s |
|---:|---:|---:|
| 37 | 16.66 | 17.32 |
| 385 | 16.22 | 17.10 |
| 1033 | 15.08 | 16.57 |

Prefill stayed within 1%. `[A14]`, `[A15]`, `[C2]` and the 30-token greedy
reference passed. Run benchmarks with the server stopped; a competing model
instance caused severe paging on the 16 GB machine. `--ink2-op-bench` now
counts the LM head once per token and times the selected KV path including
append and merge. The isolated times include alternative configurations.

### Prefill and serving

`INK2_BATCH_PREFILL=0` selects the older FP16 KV path. The default uses
FP32 KV, a 512-row prompt chunk, and compact expert tiles. `INK2_CHUNK`
can reduce the number of rows per dispatch. Only the legacy expert kernel
uses fixed 128-entry buckets.

The Metal matrix kernels store contiguous weight vectors and transpose at
fragment load. Each lane gathers two activation vectors, with the expert
route resolved outside the K loop. SIMD groups with no tokens skip matrix
work but still participate in barriers. Prefill shares a KV load among
three query heads; decode retains split-KV. The IQ4_XS LM head expands
directly into its final shared allocation on Metal.

Warm M1 Pro runs (`--inkling2-bench --ctx 1024 --lens 160,376,160,376 -n 16`,
UD-IQ2_XXS) measured 96–97 and 118 prompt tok/s at 169 and 385 actual tokens,
and 16.5–16.7 decode tok/s. Previous defaults measured 18.4 and 18.2 prompt
tok/s. The same-GGUF `llama-bench -p 169,385 -n 16 -r 1` measured 105.5,
110.3 and 16.5 tok/s. The harnesses use different token sequences and decode
contexts; these numbers are not a paired comparison. For identical prompt
text use `tools/ink2_bench.py --model "$MODEL" --llama "$(which llama-cli)"
--lens 160,376 --gen 16 --ctx 1024 --runs 1`.

One such paired run with llama-cli b12774 after GPU head expansion:

| Nominal length | Ours prompt / decode | llama-cli prompt / decode |
|---|---:|---:|
| 160 | 77.8 / 16.6 | 87.6 / 16.0 |
| 376 | 105.9 / 16.1 | 101.6 / 16.0 |

These are single-run tok/s, not evidence of a consistent lead. Measured
model load time fell from 3.69 s to 0.66 s with GPU head expansion.

Serve with `--inkling2-serve "$MODEL" --ctx 2048 --port 8080` and run
`python3 tools/ink2_serve_check.py` against an idle instance. The single
worker checkpoints the last prompt, including its next greedy token, conv
state and the sliding-window rows that generation might overwrite. Only
exact token prefixes qualify. Changing an earlier message resets the state.
Streaming clients receive a finish reason and `[DONE]`; closing the stream
cancels remaining work at the next chunk or token boundary.
Use `--wrap` on the check script to force sliding-window eviction. With
1,166 cached tokens a 12-token follow-up took 1.42 s vs 12.18 s cold and
returned the same response.

## Earlier implementation (2026-12-05)

**Batched Metal forward was initially opt-in (`INK2_BATCH_PREFILL=1`).**
`src/inkling2/prefill.rs` uses the shared 48-visit schedule, FP32 operand tiles,
one compact route map for both expert projections, batched short convs and
staged FP32 KV. Attention dispatches all query rows together; it does not yet
reuse K/V across query rows within a tile. `INK2_CHUNK` defaults to 128 on
this path, and its FP32 cache carries through to split-KV decode. The cache
uses twice the bytes of the default FP16 KV cache; model weights are unaffected.

On the M1 Pro, `--inkling2-bench` after the FP32 KV fix measured **19.19 vs
53.53 tok/s** at 385 actual prompt tokens, and **16.57 vs 16.68 tok/s** on 16
subsequent decode steps. The earlier text-prompt comparison with llama-cli
b12858 (before the FP32 KV fix) measured **39.0 vs 133.4 tok/s** for
`--lens 376` in `tools/ink2_bench.py` (a nominal length).

Both suites pass. With batch prefill enabled, `[A15]` verifies the wrapped
ring and FP32 split decode, `[C1]` passes, and all 30 llama.cpp reference
greedy tokens match. In the 130-token `[C2]` fixture, 64- and 128-token chunks
produce identical logits. Against single-token execution on the same FP32
cache, the expert sets match and maximum errors are **4.89e-5 prefill logits,
5.08e-5 conv state, 2.68e-5 first decode logits** (0.02 limit).

Measured with the half-precision cache (before the change), on the same
fixture: the two implementations disagreed about the router score gap at the
first divergence by **2.8e-5** (+2.41e-5 in the single-token path, -4.02e-6 in
the batched path) while the two candidate experts were only 2.4e-5 apart, and
handoff logits differed by 0.776 (0.542 after one decode step). With the FP32
cache that same gap differs between implementations by **9e-8**, and the expert
sets match. So the precision of the cache dominates the residual difference
between the two paths; that is an observation, not a proven mechanism. The
paths are still not bitwise equal (2.7e-5 on first decode logits), because the
batched kernels use different reduction orders by construction.

This is a consistency fix, not evidence that the FP16 cache is wrong: the
decode-only path has always used FP16 KV and still matches llama.cpp's 30 greedy
tokens. Comparing two different implementations through a lossy store is what
was fragile. Cost: FP32 KV doubles cache bytes (~0.3 GB at 2k context here).

Target **single-request inference on M1 Pro**, using the same
`Inkling-2-Mini-UD-IQ2_XXS.gguf` and the existing serial OpenAI endpoint.
Keep the forward pass on Metal. The sections below “Previous parity plan”
are the December 4 estimates and experiment history; the following gates
supersede their ordering, throughput targets and estimates of llama.cpp's internals.

### Status (2026-12-05, after the first implementation pass)

The measurement-first steps are done and the first lever paid off. Current
paired numbers against llama-cli, same prompts, same machine:

| case | ours | llama.cpp | ratio |
|---|---:|---:|---:|
| prefill, 160 tokens | 13.9 tok/s | 104.8 | 7.5x behind |
| prefill, 376 tokens | 14.0 tok/s | 113.3 | 8.1x behind |
| decode after those prompts | 16.2 / 15.8 tok/s | 16.5 / 16.6 | **1.02-1.05x behind** |
| decode, short context (`--inkling2-bench`) | 16.7 tok/s | 17.01 (llama-bench tg32) | **parity** |

Decode was 1.6x behind at the start of the session; making the loop control
gates, the block mix and the router parallel (all were one-threadgroup,
few-lane reductions) took the token from 94.4 to 60.0 ms. Decode is now at
parity across contexts; split-KV attention (4 groups per head, [A14] 6.6e-6 vs
the serial kernel) recovered the context-dependent part. Prefill is the only
large gap left. Details and the rejected
hypotheses are in `AGENTS.md` E32/E33.

What that measurement changed in this plan:

- Stage costs are now measured per op (`--ink2-op-bench`), not ablated;
  ablations feed denormals forward and produced non-monotonic timings.
- Trivial ops sit at a ~15 us floor, which is the CPU encode rate: the small-op
  tail is **dispatch-bound**, and that is also why prefill costs the same per
  prompt token as decode. Batching the small ops out of the token loop is the
  prefill lever, and it is the same work as making them fast.
- The quantised dense matvec is ~37-44 GB/s regardless of unpack structure or
  rows per warp (ported the reference layout, swept 1/2/4/8); it is not an
  easy 2x and is deferred behind the dispatch/attention work.
- MMA tiles stay off: they still miss `[A6]` and `[C1]` (see below).

Decode is now at parity (1.02-1.05x) after the parallel mix/control/router and
split-KV attention. Prefill is the remaining gap and its budget is measured in
`AGENTS.md` E36: routed experts ~28 ms/token, the per-token stage tail, and
dense ~14 ms, against llama.cpp's 7.8 ms/token total.

### Reference numbers to beat (llama-bench, unmodified binary)

Fresh local measurements, December 5:

| Workload | Unsloth llama-bench b12858 | Current llama-sinks, default path |
|---|---:|---:|
| Short prompt processing | 128.65 ± 1.93 tok/s, pp160 | 9.84 tok/s, 169 tokens |
| Medium prompt processing | 148.90 ± 0.24 tok/s, pp376 | 10.83 tok/s, 385 tokens |
| Token generation | 17.01 ± 0.09 tok/s, tg32 | 10.22 / 9.80 tok/s, 32 steps **after** those prompts |

Reference command: `llama-bench -m "$MODEL" -ngl 99 -p 160,376 -n 32 -r 3 -o md`
(reported build `35002c6ef`, MTL/BLAS). Ours:
`target/release/llama-sinks --inkling2-bench "$MODEL" --ctx 4096 --lens 160,376 -n 32`.
Ours warms up, rounds prompt length to whole filler strings and times one run.
These are **sizing measurements**, not matched-token speed ratios or TTFT.
The earlier 64–116 tok/s CLI results are a different workload.

**Proposed release margin:** at least 1.10× the reference's warm prefill and
decode throughput separately, and at most 0.90× its warm 376-in/64-out turn
latency. For scale, today's pp376 and tg32 imply **164 tok/s (6.1 ms/prompt
token)** and **18.7 tok/s (53.4 ms/generated token)**. Use contemporaneous paired
measurements, not these fixed numbers, for release. Include TTFT, inter-token
latency, load time and peak resident memory; don't count prompt caching, fewer
reasoning tokens or concurrent users as single-request speedups.

### Why change the executor first

- In `src/inkling2/forward.rs`, the outer loop is by layer, but `layer_step`
  still encodes most operations **S times** for a chunk of S tokens. Later
  core passes always call it with `prepped=false`. The optional dense path
  batches five input projections; it does not batch the output projection,
  recurrent gates or whole FFN. A faster GEMM cannot accelerate its non-callers.
- A real Q6_K projection at S=32 took 0.71 ms with MMA vs 2.73 ms with
  repeated matvecs. Two completed 496-token comparisons gave **9.4 / 9.7**
  tok/s default vs **9.8 / 8.7** with grouped MMA and batched dense. This
  experiment does not establish an end-to-end win. With experts ablated the
  existing path still took ~32 s for 496 tokens (~65 ms/token); even free
  experts alone cannot deliver the target. Ablations change activations and
  routing, so don't treat their differences as additive phase timings.
- Some “small ops” are actually matrix multiplies with very little parallelism.
  In `src/shaders/inkling2.metal`, one `ink2_control` threadgroup streams
  `[64,4608]` down and two `[2304,64]` F32 matrices: **2.25 MiB per gate**
  before activation traffic. There are four gates per repeated core application.
  `ink2_router_topk` assigns one lane a serial 2304-value dot; `ink2_mix`
  uses only one lane per state for its norm and score. These are specific
  profiling candidates, not proof of how many milliseconds any one will save.

### Architecture: one model and state layout, two execution schedules

Keep `config.rs` and `model.rs` as the authorities for weights and state.
Build an ordered schedule from the **execution order** in `forward_chunk`:
prelude → first core pass → repeated core passes → final block. Each entry
names the physical weight set, logical KV/conv slot, full/SWA mode and block
push or pass-boundary operation. Iterating slot IDs numerically is wrong:
extra core slots are numbered after the original physical layers. Share
weights across passes; never alias their KV or convolution histories.

**Decode (S=1):** retain one command buffer per step and keep all intermediate
state on GPU. Use matrix-vector kernels that distribute output rows across
the GPU, fused gate/up + SiTU for the eight selected experts, slot-weighted
reduction, and the existing streaming F16 output head. Keep F32 on sensitive
reductions. Optimize the highest measured cost on the complete token; do not
route S=1 through a padded prompt GEMM.

**Prefill (S>1):** each application consumes and produces a matrix `[S,2304]`.
Encode **one operation per stage per application per chunk**, including the
repeated passes. Organize scratch by lifetime: residual and four block states
per token, immutable prelude, pass-local message banks, projection scratch,
then routed FFN scratch. Use offsets/strides rather than copying identical
SWA inputs three times. Persist only slot histories across chunks; calculate
the output mix and LM head only for the final requested row. `serve.rs` keeps
its reset, streaming, thinking/text markers and stop semantics. Start at S=32,
then compare 64/128 with the *same* graph; size buffers for the selected S.

| Stage | Metal implementation and constraints |
|---|---|
| Block mix and recurrent control | SIMD-reduce squared norms and query dots along 2304; reuse immutable block norms within their lifetime. Reuse message rows from the pass banks. Implement the rank-64 down projection and paired gain/forget up projection as row-parallel matvecs for decode and GEMMs for prefill. Preserve the joint RMS of `[cur;msg]`, gate-specific weights, tanh, and newest-first block order. |
| Dense attention projections | Batch Q/K/V, rel, sinks, output gate, dynamic taps and O over token rows, with the correct input for each. Group dispatches only for compatible type, shape and input. Use existing verified dequants and M1 SIMD-group matrix instructions (no tensor API); F32 accumulation. Measure the actual mixed shapes, including the **24-row** sink projection. Use row kernels for narrow/tail shapes if faster. |
| Short convolution and attention | For all four conv streams, read an immutable 3-sample prefix plus the current chunk's input. Each `(token,channel)` computes its own 4 taps; commit the last three **inputs** once, including the S<3 case. For attention, read old cache plus staged current K/V with absolute positions. Commit SWA ring writes **after** earlier queries have consumed old rows. Q-tile causal attention over 24 Q / 8 KV heads, dim 128; reproduce clipped Q/R, position scaling, padded relative-distance bin and the zero-value sink in the softmax denominator. Choose tiled vs decode attention from measured sequence lengths. |
| Router and sparse experts | Project `[S,2304]` to `[S,128]`; select top eight on biased sigmoid scores but normalize **unbiased** selected scores. Preserve tie order. GPU builds per-expert counts, offsets and `(token,slot)` records; exactly `8*S` records, no host round trip. Measure a real bucket-size histogram per pass. Send singleton buckets to the decode-style kernel, small buckets to register-resident multi-vector dots (dequantize once), dense buckets to tiled MMA. Determine crossover by type and shape, including pack/scatter cost. Scatter by `(token,slot)`, reduce eight weighted outputs in fixed slot order, then FFN conv + residual. |
| Decode hot paths | Benchmark gate/up and down separately on captured routes for IQ1_S/IQ2_* and Q2_0/NVFP4. Compare the current 16-value dequant against the reference's indexed matvec for the same format; measure useful bytes/s and ms/application. For dense weights compare row-parallel F32-input matvec, SIMD-group variants and Q8 activation dots **including quantization cost and accuracy**. Do not assume b12858 uses integer dots on this GPU. Keep the F16 head unless another option wins including load and memory. |

### Implementation order and go/no-go decisions

1. **Make failures visible and profile real computation.** Restored mandatory
   `[C1]` and the original 2e-4 `[A6]` gate in `test.rs`. On the default path,
   chunks 2/4/8 matched exactly and all 30 greedy tokens matched b12858.
   With `INK2_MMA=1 INK2_BATCH_DENSE=1 INK2_MOE_GEMM=1`, `[A6]` failed and
   chunk errors were **0.528 / 2.864 / 2.864** vs a ceiling of **0.02**,
   despite the same 30-token match. Diagnose first divergence on identical token
   IDs: mix/control → projections → attention → router scores/IDs → expert
   outputs. Try F32 operands where F16 staging changes routing; validate before
   timing. `DENSE_MMA` now bounds the **weight read** on partial row tiles, not
   just the output store. Exercise 1/24/63/64/65 rows and chunk/bucket tails
   with Metal validation, finite-value checks and sentinel buffers.
2. **Produce a paired baseline and a time budget.** `tools/ink2_bench.py`
   currently estimates token counts and selects the fastest decode run. Feed
   both engines the same recorded token IDs (or verify actual IDs including
   chat framing); teacher-force identical decode tokens at fixed context for
   phase comparisons. Fix `--inkling2-bench`'s hardcoded `load: 0.00s`.
   Profile the default path and b12858 with Metal System Trace or supported
   GPU timestamps. Attribute CPU encode/wait, GPU idle, mix/control, router,
   dense, expert up/down, conv/attention and head. Split command buffers only
   for diagnostic runs; reconcile totals with the uninstrumented run to
   within 10%. Record active pipelines, bucket occupancy and peak allocation.
3. **Prove one repeated core application before rewriting 48.** Replay real
   inputs through one full and one SWA application, including all four controls,
   router, experts and state writes. Implement the chunk schedule from the
   table; keep the exact per-token Metal path as the oracle. Benchmark S=1,
   8, 32, 64, 128. Require matching state, router IDs and output on fixtures
   and ≥2× application speed at S=64 as a *first milestone*. Weight measured
   costs by actual pass counts: at pp376 the final average allowance is only
   **~127 µs per application per prompt token** before head/host costs.
   If the projection cannot fit 6.1 ms/token, identify the largest remaining
   cost and change that stage before scaling out the rewrite.
4. **Integrate prefill, then specialize the remaining bottleneck.** Extend
   the verified slice to all applications and pass boundaries. Check single
   and multi-chunk prompts, S−1/S/S+1, ring wrap, full cache and reset between
   unrelated requests. Compare the first decode after prefill as well as final
   prefill logits. Intermediate throughput milestones: 25 then 60 tok/s at
   ~376 tokens; neither is parity. If measured expert time dominates, compare
   adaptive buckets with reference `mul_mm_id_map0`/`mul_mm_id` on identical
   routes; if control/dense dominates, prioritize their coverage and layout.
5. **Close decode separately; qualify through the server.** Work down the
   measured S=1 budget from step 2. First milestone ≤70 ms/token, final
   budget ~53 ms at short context. Check 160, 376 and 2048 token prefixes and
   64 generated tokens; report slopes, not just best TG. Retest tokenizer,
   all kernel fixtures, `[C0]`, mandatory `[C1]`, and the established 30-token
   greedy oracle. For release use at least five interleaved warm pairs (alternate
   order), no prefix reuse, one resident engine at a time, same model, context,
   greedy settings and reasoning effort; report median paired ratios and spread.
   Benchmark real prompts as well as synthetic PP/TG; time server TTFT and
   last token directly. Respect the reported M1 Pro recommended Metal working
   set (~12,713 MB on this machine); report peak memory at 2k/4k, paging and
   cold-load cost separately. Keep failed variants off.

The plausible advantage over a general engine is specific to this model:
reuse immutable block and pass data, eliminate the many per-token launches
inside a prompt, and choose expert kernels from the actual routing distribution.
The paired server measurement decides whether that advantage exists.

---

## Previous parity plan (2026-12-04; historical)

Scope: UD-IQ2_XXS on the M1 Pro, Metal only. No CPU forward path. The goal is
measured parity with the Unsloth b12858 binary on the same machine, not
"close enough" claims.

## 1. Baseline and acceptance targets

Measured on 2026-12-04, same GGUF and machine, warm runs:

| case | llama-sinks now | llama.cpp | target |
|---|---|---|---|
| decode, short context | 10.9–11.1 tok/s (~90 ms/tok) | 16.1–17.2 tok/s (~60 ms/tok) | **≥16.5 tok/s** |
| prefill, 160-token prompt | 8.0–9.3 tok/s (~110 ms/tok) | 64.2 tok/s (~15.6 ms/tok) | **≥64 tok/s** |
| prefill, 376-token prompt | 10.4 tok/s (~96 ms/tok) | 115.9 tok/s (~8.6 ms/tok) | **≥110 tok/s** |
| full turn, 376 prompt + 64 output | ~43 s | ~7 s | **≤8 s** |

Memory must remain below the 16 GB working envelope: 8.5 GB GGUF + 0.92 GB F16
LM head + KV + <1 GB scratch. Current load time (~3.7 s) is acceptable but must
be reported separately from steady-state throughput.

Correctness is non-negotiable: all existing checks stay green
(`[A1] [A2] [A4] [A5]`, tokenizer 23/23, `[C0]` top-8, `[C1]` chunked vs
per-token logits within 0.02, and the first 30 greedy tokens except the known
0.029-logit tie).

## 1b. Status vs llama.cpp today

### Correctness — already at parity

| check | result |
|---|---|
| tokenizer vs `llama-tokenize` (23 tricky strings) | exact |
| chat prompt tokenisation | identical 28 tokens |
| logits at the first content token | 7/8 of llama.cpp's top-8; top-1 within 0.004 |
| greedy continuation | 30 tokens identical, then a 0.029-logit tie (llama.cpp's own margin there is 0.029) |
| kernel checks (`[A1] [A2] [A4] [A5]`) | exact vs CPU dequant, 1e-6 or better |
| chunked vs per-token prefill (`[C1]`) | 1.3e-3 on logits (summation order only) |

So the engine is behaviourally equivalent on this GGUF; the gap is speed only.

### Operational differences

| | llama-sinks | llama.cpp |
|---|---|---|
| load time | ~3.7 s (F16 LM-head conversion) | ~1 s (mmap only) |
| extra resident RAM | +0.92 GB (F16 LM head) | none |
| serving | serial, one request at a time | continuous batching, multi-slot |
| GGUF variants | UD-IQ2_XXS only | any (incl. `Mainline_Support/`) |
| speculative decoding | none for this arch | MTP-less, but batching helps throughput |

The F16 LM head is a deliberate trade: it removed 22 ms/token of lookup-bound
dequantisation. If RAM pressure matters, a Q8_0 head halves it at ~2x the time
of F16 (still ~4x better than IQ4_XS).

### Where the remaining decode time sits (measured)

| component | now | note |
|---|---:|---|
| routed experts | ~55 ms | ~15 GB/s; lookup-bound, llama.cpp pays the same cost |
| dense projections | ~19 ms | llama.cpp uses int8xint8 dot after quantising activations |
| small ops (norms, mix, control, convs) | ~13 ms | per-token dispatches that batching can amortise |
| attention | ~3 ms | fine at short context |
| LM head | ~5 ms | F16, streaming |
| **total** | **~95 ms** | vs llama.cpp ~60 ms |

Prefill is a different problem: our cost is flat per prompt token (~96 ms) while
llama.cpp's falls as its tiles fill (8.6 ms/token at 376 tokens). That is the
tiled-GEMM work in P1-P2, not a kernel micro-optimisation.

## 2. Why the plan is this shape

The last experiments ruled out cache residency (+9%), encoder count (0%), and
the current grouped GEMM (slower). The two bandwidths explain the rest:

- i-quant experts: ~14 GB/s (lookup-bound, one codebook lookup per weight).
- dense linear matvecs: ~130–170 GB/s.

llama.cpp proves on this hardware that both are acceptable. We must reuse the
same compute organisation: dequantize a tile once, then reuse it for many
activations with tiled GEMM and f16 dot products. A faster per-token kernel is
not enough for prefill, and batching without shared dequantization is not
enough either.

## 3. Per-token budgets

These are the budgets the phases below are held to.

Decode (90 → ≤60 ms/token):

| component | now | target | how |
|---|---:|---:|---|
| expert matvecs | ~55 ms | ~45 ms | faster i-quant inner loops / occupancy |
| dense projections | ~19 ms | ~7 ms | int8×int8 dot after activation quant |
| small ops | ~13 ms | ~3 ms | fused norm/quantize/mix/control |
| attention | ~3 ms | ~2 ms | GQA flash reuse / fewer passes |
| LM head | ~5 ms | ~3 ms | optional Q8_0 head + streaming matvec |
| **total** | **~95 ms** | **~60 ms** | |

Prefill at ~400 tokens (96 → ≤8.6 ms/token):

| component | now | target | how |
|---|---:|---:|---|
| dense projections | ~10 ms | ~0.8 ms | tiled `mul_mm`, S=64 tokens |
| routed experts | ~55 ms | ~4.5 ms | compacted `mul_mm_id` per expert bucket |
| small ops | ~25 ms | ~1.5 ms | all batched over S, no per-token loops |
| attention + short convs | ~3 ms | ~1.5 ms | Q-tiled flash attention, cheap convs |
| **total** | **~93 ms** | **~8.3 ms** | |

## 4. Work phases

### P0 — Instrumentation and a reproducible benchmark (0.5 day)

Ablation is no longer sufficient: removing the FFN changes sampling and makes
comparisons invalid. Replace it with GPU timing.

- Add per-stage command-buffer timing (prelude/core/final, attention, dense,
  expert up/down, output head), or one CB per stage for measurement builds.
- Add `tools/ink2_bench.py`: run ours and `llama-cli` with the exact same
  prompt/model/context, three warm runs, median and min/max. Cases: 28, 160,
  400 and 2048 prompt tokens; 64 generated tokens; greedy temperature 0.
- Print ms/token by phase, not just tok/s. Save JSON results under
  `benchmarks/inkling2/`.
- Add hard bounds assertions for chunk and bucket sizes (`chunk <= MAXT`);
  chunk 64 currently crashes and must not be silently accepted.

**Exit:** one command produces an apples-to-apples baseline and per-phase
breakdown. All later numbers use it.

> **Status (2026-12-04):** P0, P1's kernel and P4a are implemented and exact,
> but measured neutral: the tiled GEMM executes a scalar inner loop at
> ~38 GFLOP/s, so the 8x weight saving is spent on an 8x slower compute loop
> (`--ink2-mm-bench`; AGENTS.md E31). **The gate for P1/P2/P3 is a vectorised
> MMA tile (`simdgroup_half8x8`) instead of scalar FMA** - port
> `kernel_mul_mm` wholesale per the fallback below.

> **Ordering correction (2026-12-04, after implementing P1's kernel):** the
> dense GEMM consumes `[S][K]` activation tiles, but the attention inputs are
> still produced one token at a time (mix + rms_norm per token). Wiring P1
> therefore needs the batched norm/mix from P4 **first**. Revised order:
> **P0 → P4a (batched norm/mix/clips) → P1 (dense GEMM) → P3 (attention) →
> P2 (expert GEMM) → P5 → P6.** The P1 kernel itself is written and verified
> (`[A6]`, 1e-7 on every dense format); only its wiring is blocked.

### P1 — Dense tiled GEMM for prefill (2–3 days)

This is the first structural change because it is self-contained and reused by
the expert GEMM.

Port the reference `kernel_mul_mm` schedule (`reference/llama.cpp/ggml-metal/
kernels/mul_mm.metal`, and the older `ggml-metal.metal:10048` in the vendored
copy) with these tiles, measured before choosing finally:

- chunk S=64 (S=32 fallback);
- BR=8 output rows, BK=128 K values, BT=8 tokens;
- 128 threads (4 simdgroups);
- dequantize `W[BR][BK]` once to threadgroup f16;
- load `X[BT][BK]` once to threadgroup f16;
- accumulate with `simdgroup_half8x8` or float4 dot, keeping accumulators in
  registers;
- one barrier after the weight tile and one after the activation tile, never
  one barrier per 16 values.

Cover the actual dense formats: Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, F32, BF16.
Reuse the verified 16-value dequant helpers. No custom new math.

Add `[A6]`: for S=1, 8, 32, 64 and every format, compare the tiled GEMM with
the existing matvec rows, including partial row/token tiles. Then wire it into
q/k/v/o/rel/sink/gate projections in `forward_chunk`.

**Exit:** `[A6]` and `[C1]` pass; dense prefill ≤0.8 ms/token at 400 tokens;
whole-prompt prefill ≥25 tok/s. If this is not reached, stop tweaking and port
the reference `mul_mm` wholesale rather than writing another variant.

### P2 — Expert grouped GEMM, second design (3–5 days)

Do not reuse E30's barrier-heavy schedule. Implement the compacted `mul_mm_id`
form:

- chunk S=64 (up to 512 routing picks, ~4 tokens per expert average);
- `ink2_moe_bucket` already builds `(slot, token)` buckets on the GPU;
- compact non-empty buckets with a GPU prefix-sum/append pass; use indirect
  dispatch if available, otherwise retain the early-exit grid;
- per (expert, BR rows): dequantize the weight tile once, load the bucket's
  BT activation rows once, accumulate in registers;
- choose BK=64 for 64-value expert blocks (Q2_0/NVFP4) and BK=128 for the
  256-value i-quant blocks, so a tile never straddles a block;
- no weight write/read round trip outside the tile, and only the two barriers
  per K-tile described above;
- keep per-(token, slot) outputs and the existing routing-weight reduce.

Reuse `[A5]` for exact bucket and kernel checks. Extend it to bucket sizes 1,
2, 4, 8, 16, 64 and empty experts, then to S=64.

**Exit:** `[A5]` at S=64, `[C1]` and full-forward checks pass; expert prefill
≤4.5 ms/token at 400 tokens; whole-prompt prefill ≥45 tok/s. If the custom
kernel does not beat the per-token path by ≥1.5× at S=64, stop and port
`mul_mm_id_map0` + `mul_mm_id` exactly from the reference instead.

### P3 — Batched attention (1–2 days)

Port the Q-tiled `flash_attn_ext` path for prefill:

- Q tiles of 8–16 tokens, f16 K/V cache;
- full-attention and SWA masks, online softmax with the zero sink column;
- relative-position bias `min(distance, extent)` including the padded bin;
- the same clipped Q/R values and per-query sink table as decode.

Add `[A7]`: Q>1 attention vs the existing per-token kernel at positions 0, 37,
1024 and 1500, both full attention and the SWA ring.

**Exit:** `[A7]` and end-to-end checks pass; attention+conv ≤1.5 ms/token at
400 tokens; prefill ≥60 tok/s at 160 tokens.

### P4 — Batch and fuse the small ops (1–2 days)

The remaining per-token work is what prevents prefill from scaling. Every op
must be encoded once per layer per chunk, not once per token per layer.

- rms_norm, block mix, control gates, clips, V norm, KV append, sigmoid gate,
  residual add, conv apply: all take token strides and operate over S rows.
- Fuse rms_norm + activation quantization for P5; fuse sigmoid-mul and residual
  add where practical.
- Compute mix-state norms/scores once per (token, layer); do not repeat the
  same block normalization for Q/K/V and FFN queries.
- Preserve the exact `mix` ordering (newest block first), the control-gate
  formula, and the conv state update order.

**Exit:** small ops ≤1.5 ms/token; prefill ≥64 tok/s at 160 tokens and
≥110 tok/s at 400 tokens. All checks green.

### P5 — Decode dense int8×int8 path (2–3 days)

Decode does not benefit from token tiles, so use the other measured lever:

- quantize activations to Q8_0 groups of 32 after rms_norm;
- integer dot products for Q8_0 and K-quant weights, with the block scales
  applied once per output row;
- fuse activation quantization into the norm where possible;
- retain the current F16 LM head initially; test an optional Q8_0 LM head only
  if memory or the remaining 2 ms matters.

Add `[A8]` comparing every dense matvec with the existing float path on real
rows, then `[C0]/[C]` for the full forward.

**Exit:** dense projections ≤7 ms/token and decode ≥14 tok/s. If this misses,
keep the current kernels and do not spend more time on int8 without a profile.

### P6 — Decode expert/occupancy and final cleanup (1–2 days)

Only after P0–P5 show their real numbers:

- reduce i-quant instruction overhead (sign masks as XOR, wider grid loads,
  unroll the 16-value groups, keep the block pointer arithmetic minimal);
- reduce residual dispatch/host work per token, without assuming it is free;
- select the best measured row/tile sizes, not the largest ones;
- make the winning paths default, retain the old paths temporarily behind
  explicit env flags, then remove them after two clean comparison runs.

**Exit:** decode ≥16.5 tok/s, prefill ≥64 / ≥110 tok/s at 160 / 400 tokens,
full turn ≤8 s, all correctness checks green, and no chunk/bucket OOB cases.

## 5. Verification rules for every phase

1. Unit test before integration: exact quant dequant and matvec/GEMM outputs
   against the existing kernels on real GGUF rows.
2. Integration test: `[C1]` chunked vs per-token logits ≤0.02, plus routing
   ids/weights and the existing full-forward greedy check.
3. Performance test: median of three warm runs with the P0 script; report both
   absolute tok/s and ms/token by phase. Never compare a short-prompt llama.cpp
   number with a long-prompt llama-sinks number.
4. Any correctness regression or >10% performance regression reverts the phase
   before the next experiment. Keep each phase in its own commit.
5. A phase that fails its numeric exit target is not declared a win. Record it
   in `AGENTS.md`, default it off, and use the stated fallback port.

## 6. Suggested commit sequence

1. `inkling2: benchmark harness and phase timings`
2. `inkling2: tiled dense prefill GEMM`
3. `inkling2: compacted grouped expert GEMM`
4. `inkling2: Q-tiled prefill attention`
5. `inkling2: batch/fuse small prefill ops`
6. `inkling2: int8 activation dot for decode`
7. `inkling2: final occupancy tuning and parity benchmark`

The first user-visible milestone should be P1+P2: prefill from ~10 tok/s to
45+ tok/s without changing decode results. The final milestone is the complete
P0–P6 run matching llama.cpp on both axes.
