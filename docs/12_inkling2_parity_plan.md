# Inkling 2 Mini — plan to reach llama.cpp performance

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
