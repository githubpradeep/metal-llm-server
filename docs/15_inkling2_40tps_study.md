# Inkling 2 Mini: what would 40 generated tokens/s require?

2026-12-13 · Apple M1 Pro, 16 GB unified memory · single sequence, greedy,
warm generation only. The target is **new content**, not prompt copying,
concurrent throughput, or processing input tokens.

## What changed since the first investigation

* The `reference/llama.cpp` snapshot (`360e1349f`) predates Inkling-specific
  DSpark. Its generic Qwen example and dispatch rules are not the installed
  runtime. [Inkling DSpark #32218](https://github.com/ggml-org/llama.cpp/pull/32218)
  and [Inkling DFlash 2 #33073](https://github.com/ggml-org/llama.cpp/pull/33073)
  are separate additions. The installed `171527522` CLI exposes a DFlash 2
  flag but predates the latter merge. It accepted **0/242** in a smoke test.
  This is not a valid measurement of DFlash 2 quality.
* The two local files match the published SHA-256s of the current
  [Unsloth GGUFs](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main):
  target `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544`,
  DSpark `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0`.
  The latter is the **new** 503,889,952-byte layout, not the 402,278,560-byte
  old layout. It has context mixing, recurrent joint projection, 200058
  vocabulary entries, and **no trained confidence projection**.
* `src/inkling2/dspark.rs::propose` already computes the block together,
  including the dependent Markov steps in one command buffer, then reads
  IDs once. The prior claim that seven proposals cost 7 × 7.5 ms was wrong.
  In the native Python sweep, total draft ms divided by cycles were
  16.5/16.9/22.7/33.9 at caps 2/3/4/7 (including short final blocks).
  Even a free drafter at cap 2 would leave 5731 ms verification for 123
  generated tokens, or at most 21.5 tok/s before other costs.

## External evidence and what transfers

| Evidence | What it actually shows |
|---|---|
| [Thinking Machines launch](https://www.thinkingmachines.ai/news/inkling-2-mini) and [model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | The speed frontier is **theoretical**, 614 GB/s, BF16, batch one. 24 physical layers; 6 + 3×12 + 6 = 48 visits. 3.4B active parameters but 5.4B weight activations. Repeated visits depend on previous passes. Sharing expert IDs does not make outputs reusable. Training-time pruning of the expert pool does not validate reducing active top-8 at inference. |
| [DSpark paper](https://arxiv.org/abs/2607.05147) | Parallel proposal backbone plus sequential correction and a cost-aware prefix scheduler. The production gains are for DeepSeek-V4 serving, not Inkling on Metal. The scheduling idea transfers; the published timings and confidence weights do not. |
| [Unsloth guide](https://unsloth.ai/docs/models/inkling-2-mini), [release manifest](https://github.com/unslothai/llama.cpp/releases/tag/b12649-mix-c7059d6), [dual-layout PR](https://github.com/unslothai/llama.cpp/pull/405) | Depth 2 old, 3 new. The release includes Metal NVFP4 support, but lists the SiTU, short-conv, depth-mix, relative-bias and multiple other performance fusions under CUDA. Its B200 DSpark chart is not a Mac benchmark. Use the manifest, not just the tag's source tree, for this mixed build. |
| [Inco AI DFlash 2 card](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | SGLang on **one H200**, temperature 1.0. HumanEval concurrency one: 190.2 plain, 374.7 DSpark, 475.9 DFlash 2 tok/s. Real evidence of an alternative for this MoE, not a portable multiplier. |
| [mlx-dspark changelog](https://github.com/ARahim3/mlx-dspark/blob/70dd0763b7e69fe18f7232578f5e1a0a0f940a62/CHANGELOG.md) and [expert kernel](https://github.com/ARahim3/mlx-dspark/blob/70dd0763b7e69fe18f7232578f5e1a0a0f940a62/src/mlx_dspark/inkling_kernels.py) | M4 Pro, released NVFP4/MXFP8 weights. Version 0.21.3 reports 47.6 bundled DSpark vs 67.0 DFlash 2; tree adds only ~6% in one comparison. Fuses routing, sorts by expert, specializes the run leader to reuse decoded weights. Their 46% distinct at 8 rows is close to our 44%; their per-format decode cost need not transfer. |
| [Quorafind policy source](https://github.com/Quorafind/inkling2-mlx/blob/main/inkling2_mini/speculative.py) | No learned confidence head: calibrate draft probability bins against conditional acceptance, then choose prefix length and back off to plain segments. Fit our own latency curves and probabilities. A full draft is not free on this M1. |
| [M1/M2-specific fork](https://github.com/namp/mlx-serve-inkling2-m1), [M1 Max user test](https://github.com/ShinMegamiBoson/lookatmyquant/pull/4#issuecomment-7076450600) | The former reports 39.8 on code with DFlash 2 on a **64 GB M1 Max**, different checkpoint and kernels. The latter reports 29.7 vs 19.2 serial on a **32 GB M1 Max**, different quant and drafter. Neither demonstrates 40 on a 16 GB M1 Pro. |

## Reproducing the external tests

Used a separate Release build from [upstream 06e5baa97](https://github.com/ggml-org/llama.cpp/tree/06e5baa970fb29bde6baccad9439e6016b0af8e8)
with embedded Metal, and the [Unsloth macOS arm64 binary](https://github.com/unslothai/llama.cpp/releases/tag/b12649-mix-c7059d6).
The DFlash 2 file is the [Maternion Q8_0 conversion](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF)
(`fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168`).
The alternate Unsloth DSpark is `dspark-Inkling-2-Mini-Q8_0_Old.gguf`
(`2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773`).

```sh
M=~/models/inkling-2-mini
TARGET="$M/Inkling-2-Mini-UD-IQ2_XXS.gguf"
DS="$M/dspark-Inkling-2-Mini-Q8_0.gguf"
DF="$M/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
hf download maternion/Inkling-2-Mini-DFlash2-GGUF "${DF##*/}" --local-dir "$M"
python3 tools/ink2_weight_budget.py "$TARGET"
python3 tools/ink2_spec_study.py --server "$UPSTREAM_SERVER" --model "$TARGET" \
  --dspark "$DS" --dflash2 "$DF" --logs "$TMPDIR/ink2-upstream" \
  --variants plain:0 dspark:3 dflash2:7 dflash2:3 dflash2:7 plain:0
OLD="$M/dspark-Inkling-2-Mini-Q8_0_Old.gguf"
hf download unsloth/Inkling-2-Mini-GGUF "${OLD##*/}" --local-dir "$M"
python3 tools/ink2_spec_study.py --server "$UNSLOTH_SERVER" --model "$TARGET" \
  --dspark "$DS" --old "$OLD" --logs "$TMPDIR/ink2-unsloth" \
  --ctx 512 --cases code --variants plain:0 old:2 dspark:3
```

The harness sends integer IDs to `/completion` using the same chat framing as
LoopSpec, a 12-token warm-up, `cache_prompt=false`, one slot, temperature
zero, 96 requested tokens, no prefill in the timing. `matches_plain` compares
decoded text hashes within a run, **not** model-state or logit equivalence.
The server's rate counts 95 timed steps for 96 predictions. Use the same
server's plain baseline; the native engine produces a different Python
function, so cross-engine generated streams are not matched.

### Screening, ctx 512, 57-token Python prompt

Idle machine (load 1.7) unless noted:

| Server | Mode / max proposals | Accepted | Decode tok/s |
|---|---|---:|---:|
| Unsloth mixed | plain | — | 15.18 / 15.19 |
| Unsloth mixed | old DSpark 2 | 58/74 | 18.78 |
| Unsloth mixed | current DSpark 3 | 67/82 | 19.28 |
| upstream | plain | — | 15.34 / 15.34 |
| upstream | current DSpark 3 | 67/82 | 18.80 |
| upstream | DFlash 2, 3 | 70/75 | 20.82 |
| upstream | DFlash 2, 5 | 78/84 | 26.03 |
| upstream | DFlash 2, 7 | 82/89 | 28.64 |

The first pass of this table ran at load average 20+ and read
16.06/17.94/18.67 for Unsloth and 15.44/16.43 for upstream, with DFlash 2 at
27.98. The drafter ratios held; the DSpark absolutes did not, so use this
table.

All eight returned the same text hash prefix `1c8e61c073dc`. The 43.36 s
three-proposal run was an outlier; the cause is unconfirmed. The best run
advanced 95 steps in 13 rounds (~261 ms/round). At unchanged acceptance,
40 tok/s requires **≤183 ms/round**, a ~30% cut, not just a better draft.

Our native eight-row teacher-forced verification alone took **293.82 ms**.
Even 8/8 steps with zero drafting and zero commit would be only 27.23 tok/s
at that fixed cost. With 7.31 steps and a hypothetical 20 ms for all
non-verifier costs, the native budget is **~163 ms**, about 45% below that
single eight-row measurement. This is a design target; acceptance from
another engine's output stream is not a forecast. For less predictable
content even this budget is too generous: four steps require 100 ms total.

## Weight budget, not a hard bound

`tools/ink2_weight_budget.py` reads tensor offsets, counts active visits and
uses the engine's expanded F16 output head. Per decode, major streams are
1.236 GB projections (0.918 GB Q8_0; 0.203 GB Q6_K), 0.922 GB head,
0.920 GB active experts, 0.226 GB control and 0.057 GB router. The earlier
690 MB expert estimate was low. **Q8_0 alone is 74% of projection bytes.**

| Rows | Logical GB, flat | GB, ideal sharing | Flat / ideal stream ms at 144 GB/s |
|---:|---:|---:|---:|
| 1 | 3.36 | 3.36 | 23.3 / 23.3 |
| 3 | 5.20 | 4.25 | 36.1 / 29.5 |
| 4 | 6.12 | 4.60 | 42.5 / 32.0 |
| 8 | 12.24 | 5.70 | 85.0 / 39.6 |

Apple [specifies up to 200 GB/s for M1 Pro vs 400 for M1 Max](https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/).
At 40 **plain** tok/s these streams alone imply 134 GB/s. That leaves
little time for non-streaming work at the measured head rate. At 40 **effective**
tok/s and 7.31 steps per 8-row round, the flat estimate falls to ~67 GB/s
before drafting and other costs. That is why speculation is worth pursuing
despite its disappointing first results.

144 GB/s is the historical F16 head microbenchmark, not sustained bandwidth
for IQ dequantization. Flat assumes one projection/head/control/router stream per four
rows; ideal assumes a single stream plus unique experts at the observed
mean overlap, ignoring per-layer differences in expert bytes. These estimates
omit KV, activation traffic, cache effects, sampling and the drafter. They
are neither measured DRAM reads nor a guarantee of achievable latency.
The 3-row flat 36 ms estimate vs 125–131 ms observed leaves substantial
non-streaming cost. It does **not** establish a fundamental MoE ceiling.

## What to port and what to measure first

1. **Few-row Q8_0 projection, not general tiled prefill.** Current upstream
   [eligibility](https://github.com/ggml-org/llama.cpp/blob/06e5baa970fb29bde6baccad9439e6016b0af8e8/ggml/src/ggml-metal/ggml-metal-common.cpp#L45-L168)
   and [dispatch](https://github.com/ggml-org/llama.cpp/blob/06e5baa970fb29bde6baccad9439e6016b0af8e8/ggml/src/ggml-metal/ggml-metal-ops.cpp#L2838)
   test a few-row MMA path **before** the extended matvec. Q8_0 and
   Q6_K can qualify from two rows, F16 from three, up to 16, subject to
   shape and alignment. Thresholds were measured on M3 Ultra. The
   [Q8_0 kernel](https://github.com/ggml-org/llama.cpp/blob/06e5baa970fb29bde6baccad9439e6016b0af8e8/ggml/src/ggml-metal/kernels/mul_mv_mma.metal#L147)
   loads packed bytes directly into register fragments, represents unscaled
   integer weights exactly in half, uses float activations/accumulators,
   and applies block scales. It does not round the fully scaled weight tile
   to half as in the earlier failed experiment. The summation order still
   changes. Compare to `VERIFY_MV` in `src/shaders/inkling2.metal`, which
   handles one output row and four tokens, unpacking the same weights again
   for rows 5–8. Microbenchmark 2304→3072, 2304→1024, 3072→2304 at
   2/3/4/6/8 rows. Check router IDs and resumed logits before enabling.
   See [#29869](https://github.com/ggml-org/llama.cpp/pull/29869) and
   [#30065](https://github.com/ggml-org/llama.cpp/pull/30065). The former
   reports Q8_0 times of 0.59× at three rows and 0.24× at eight **relative
   to an older upstream matvec, M3 Ultra, m=4096 k=14336**. Those are not
   expected ratios for our much shorter K and existing four-row kernel.
2. **An eight-row path needs more than Q8.** Upstream still requires at
   least 32 token rows for grouped `mul_mat_id` MMA, so 5–8 rows stay on
   matvec there. The obvious local alternative — ballot each expert's picks
   and let the first pick compute the whole run — is implemented and
   measured, and it **loses at every width** (289 → 310 ms at 8 rows) despite
   saving 56% of the work; see the native measurements at the end of this
   document. The flat path is saturated on pick parallelism, so trading
   parallel threadgroups for serial picks inside one cannot win. The expert
   stream has to be cut with tile reuse instead: one threadgroup per
   expert×row-tile reading weights once for all of its rows. The proposed
   [few-row expert MMA #30047](https://github.com/ggml-org/llama.cpp/pull/30047)
   would pick matvec at our 0.5 assignments per available expert (its
   threshold is 2 for K > 512) but 2.26 per **active** expert, so a compacted
   bucket plus that kernel is the shape worth testing. Try eight-row head
   tiling separately, and do not count repeated loop passes as free
   computation.
3. **DFlash 2 is a distinct drafter.** The tested GGUF has 5 layers, hidden
   2304, 32 Q / 8 KV heads, FFN 6912, noncausal block 8, 2048 window,
   convolution kernel 2/group 16, and rank-256 top-16 selector. It uses
   the same chronological taps `[5,23,41,48]` as DSpark. Reuse the capture
   and accepted-prefix journal interfaces, not the DSpark recurrent head.
   Follow upstream's [convolution and selector](https://github.com/ggml-org/llama.cpp/blob/06e5baa970fb29bde6baccad9439e6016b0af8e8/src/models/dflash2.cpp)
   and [candidate selection](https://github.com/ggml-org/llama.cpp/blob/06e5baa970fb29bde6baccad9439e6016b0af8e8/common/speculative.cpp).
   Score a top-16 lattice with predecessor/successor corrections, not
   a full-vocab Markov projection per position. Verify softcap order,
   embedding norm, feature indexing, padding and partial commit against
   the supported runtime. Only the target selects emitted greedy IDs.
4. **Cost-aware scheduling.** For prefix `k`, estimate
   `(1 + sum_i P(first i proposals survive)) / (draft + verify(k+1) + commit)`
   and compare with plain throughput. Estimate by prompt type and context;
   after drafting the already-paid cost is sunk for trimming. On consistently
   losing inputs skip several draft rounds. Never use a proposal confidence
   to bypass target verification. Defer tree branching until the chain
   wins: branches also need correct path-specific short-conv history,
   relative positions, SWA and prefix restoration.

Acceptance alone cannot pick a kernel or a draft length. Before changing
defaults, alternate configurations over held-out prompts, multiple runs and
contexts, record median and p95 latency, memory pressure, full generated IDs,
and compare against each engine's own greedy baseline. Keep approximate
top-k pruning and reduced loop counts out of an exact-speed claim.

## Native measurements after this study

`INK2_PROFILE_ROWS=<2..8> --profile-verify` sets the profiled width (default 3).
Teacher-forced, eight windows of the Python prompt's greedy continuation,
marginal ms from two extra executions of the named stage:

| Stage | 3 rows | 8 rows | 8/3 |
|---|---:|---:|---:|
| Gate/up | 44.42 | 118.57 | 2.67 |
| Dense projections | 33.04 | 78.33 | 2.37 |
| Down | 18.03 | 48.27 | 2.68 |
| Head | 5.69 | 13.87 | 2.44 |
| Attention kernel | 2.42 | 3.54 | 1.46 |
| **Wall** | **125.36** | **287.78** | **2.30** |

The expert stages scale with the row count, so an 8-row round costs 8/3 of a
3-row round despite 55.8% of its picks repeating an expert. `INK2_VERIFY_REUSE`
now dedupes those picks correctly (`[A16]`: bit-identical at 2/3/4/8 rows) and
is still **slower**: 98.35 → 138.36 ms at 2 rows, 289.27 → 309.55 at 8. The
flat path is saturated on pick parallelism, and a leader threadgroup trades
that parallelism 1:1 for the saved work. Cutting the stream needs weights read
once per tile across rows, which means the few-row MMA kernels, not dedup.
Keep `INK2_VERIFY_REUSE` off.

At the measured 7.31 tokens per 8-row round, 289 ms of verification plus
drafting and commit puts a native DFlash 2 at roughly 25 tok/s — above the
current 18.6, still short of 40. The profile says where the rest is.

### Two kernel experiments that lost, and one that helps marginally

Quiet machine, interleaved A/B, two runs each:

| Variant | 3 rows | 8 rows |
|---|---:|---:|
| Dense MMA (`INK2_VERIFY_MMA=1`, the existing `ink2_prefill_mm_*` tiled path) | 234.75 / 234.88 ms | 346.35 / 347.85 ms |
| Four-token matvec (default) | 123.93 / 124.71 ms | 287.51 / 285.69 ms |

The tiled MMA projection is **1.89× slower at 3 rows and 1.21× at 8**. It
dequantises each weight row once per 64-row tile (fewer walks) but leaves only
`rows/64 = 48` threadgroups for a 3072-row projection and pads to 32-token
activation tiles. Same conclusion as the reuse result above: at these row
counts this GPU is won by parallelism, not by work saved.

The one change kept is `VERIFY_MV_T8` (`INK2_VERIFY_T8`, default on): five to
eight rows share one eight-column threadgroup instead of being split across
two four-column groups, so each weight row is walked once instead of twice.
2/3/4 rows keep the four-column kernel. Three interleaved runs: 8 rows
291.13 → 287.02 (−1.4%), 9 rows 331.26 → 327.90 (−1.0%), 16 rows
558.12 → 549.08 (−1.6%). The four-row control is unchanged (155.89 vs 155.61),
which bounds the run-to-run noise at ~1.5%, so the gain is real but small. It
is small because the saving is only the weight unpack: the eight token dot
sets are the same work either way, and that is what dominates. `[A1]`-`[A16]`,
the DSpark forced-rejection check and greedy equality all still pass.

**Where that leaves the verifier.** The reference engine's 267 ms round at
depth 7 (3395 ms for 96 tokens over ~13 rounds) minus its 7–9 ms draft is
about 255 ms of verification, against our 292 ms for the same 8 rows. We are
~15% behind on verification and **1.85 vs 7.31 tokens per round** behind on
speculation. Further verifier micro-optimisation cannot close that; the
drafter is the remaining lever, and the projected native result is ~25 tok/s
as stated above.

## DFlash 2 draft: the graph, extracted from the reference

Read from `src/models/dflash.cpp`, `src/models/dflash2.cpp` and
`common/speculative.cpp` at upstream `06e5baa97`; tensor names and shapes
verified against the published GGUF. This is what a native port has to match.

**Metadata** (`dflash.*`): 5 blocks, hidden 2304, 32 heads × 128, 8 KV heads,
FFN 6912, `causal = false`, block size 8, conv kernel 2 in groups of 16,
sliding window 2048, selector rank 256 over top-16, final softcap 30,
`selector_softcap_after_correction = true`, target taps `[5, 23, 41, 48]`.

**Two passes per round.**

1. *Injection.* Concatenate the four captured target features (`4 × 2304`),
   project with `fc` (Q8_0, `[9216, 2304]`) to one hidden row, then per layer
   `k = wk · g`, `v = wv · g`, RMS-norm K per 128-channel head (`attn_k_norm`),
   RoPE at the anchor position, and store into that layer's KV cache at one
   position. The block itself is not involved.
2. *Noise block.* Tokens are `[id_last, MASK × 7]` (`MASK = 200056`), embedded
   with the **target's** token embedding and `token_embd_norm`. Attention is
   non-causal over `[injected, block]` with window 2048, so the block's own
   positions see each other. Then `output_norm`, the target's F16 LM head,
   `logit_scale`, and **no** pre-selector softcap (the softcap is applied to
   the pairwise scores instead).

**The block convolution** has no analogue in the target. Within a block, with
`c` the channel, `g = c / 16`, and `side ∈ {0, 1}`:

```
coeff[t][g][tap][side] = conv_proj · x[t]              (576 = 144 groups × 2 taps × 2 sides)
w[t][c][tap][side]     = coeff[t][g][tap][side] + conv_base[c][tap][side]
out[t][c]              = Σ_tap w[t][c][tap][side] · x[t - tap][c]     (x[<0] = 0)
```

Taps past the block start contribute nothing, so this never reaches across
positions. Side 0 feeds Q/K/V (`x` = the attention norm output, `dyn` from the
same norm); side 1 is applied to the attention output using the **same**
coefficients. The FFN has its own identical pair (`ffn_conv_*`). Residuals are
`attn → add → ffn → add`, residual added *after* the side-1 convolution.

**The selector.** Per block position, from that position's logits:

```
candidates  = top-16 ids                              (unordered)
unary[k]    = logit[candidate k]
gate[r]     = selector_hidden · hidden[position]       (rank 256)
score[j][k] = Σ_r selector_next[cand k][r] · selector_prev[pred j][r] · gate[r] + unary[k]
score      = 30 · tanh(score / 30)                     (post-correction softcap)
```

`pred j` is the anchor token for position 1 and the previous position's 16
candidate ids for positions ≥ 2. The host then walks the lattice greedily:
`predecessor = argmax_j score[j][k]` for the current predecessor, emit
`candidates[·]` at that index, and carry it forward. A `p_min` gate on the
softmax over the 16 scores truncates the round.

### Progress

`src/shaders/inkling2_dflash2.metal` + `src/inkling2/dflash2.rs` implement the
two pieces above. Gate:

```sh
llama-sinks TARGET.gguf --ink2-dflash2-selftest DFLASH2.gguf
```

`[D2]` on the published Q8_0 draft, first block, real weights:

| Check | max_abs | |
|---|---:|---|
| `df2_conv` side 0 | 1.192e-7 | ok |
| `df2_conv` side 1 | 1.192e-7 | ok |
| `df2_selector` (16 x 16 scores, post softcap) | 2.146e-6 | ok |

The convolution is elementwise against the closed form on the real
`conv_base`; the selector is checked against a CPU Q8_0 dequantisation and a
256-wide dot. Two bugs it caught: a declared `[[threadgroup(0)]]` buffer gets
**no** allocation unless the encoder sets `set_threadgroup_memory_length`, so
use a static `threadgroup` array; and giving both simdgroups one shared
condition buffer races when they work on different predecessor candidates.

### Stage 3: the rewritten drafter works

The first end-to-end implementation was deleted and rewritten from the upstream
graph. Its remaining failures were independent, which is why the original
convolution and selector self-tests could pass while acceptance stayed at zero:

* injection omitted `enc.output_norm` after `fc`;
* SwiGLU launched `FF*n` threadgroups of 256 threads instead of `ceil(FF*n/256)`,
  writing 256 times past the activation buffers;
* predecessor rows for positions 2 and later came from a zero-initialized
  buffer instead of the previous position's candidate IDs;
* the shared F16 head computes only four token rows, but the draft called it
  with all eight. Tail logits were invalid. The rewrite dispatches it in
  four-row chunks, as the target verifier already does.

The replacement also validates model metadata, uses per-query SWA bounds,
synchronizes the single-predecessor selector row at simdgroup scope, bounds the
SwiGLU kernel, and resolves top-k ties by token ID. LoopSpec no longer sends
DFlash 2 through the sidecar-free copy-probe/self-draft policy.

`--ink2-dflash2-selftest` now checks feature gathering plus `fc` and encoder
norm, both convolutions, QK norm plus RoPE, non-causal GQA attention, bounded
SwiGLU, all eight shared-head rows, top-k, and the selector against real weights
and closed-form arithmetic. Failures assert instead of only printing `FAIL`.

The first corrected 32-token code run accepted **27/27 proposals (100%)**, had
no rejected rounds, preserved greedy output exactly, and reached **20.96
steps/s against 16.42 plain (1.277x)**. The 96-token confirmation stopped at
EOS after 80 tokens: **70/70 accepted (100%)**, no rejected rounds, exact
greedy output, and **23.30 steps/s against 17.93 plain (1.299x)**. All 75 Rust
tests pass. Draft execution is still much slower than the reference drafter
and is the next optimization target.

## Clean re-measurement (idle machine)

Every number in the earlier sections that mattered was re-taken with the
machine idle. Decode parity with the quiet baseline holds:

| Prompt tokens | pp tok/s | tg tok/s |
|---:|---:|---:|
| 37 | 44.87 | 17.76 |
| 385 | 118.51 | 17.62 |
| 1033 | 107.72 | 16.66 |

DSpark on the Python prompt, 123 generated tokens, greedy 17.28 steps/s:

| Proposals | Accepted | Decode tok/s | Speedup |
|---:|---:|---:|---:|
| 2 | 77/90 | 19.15 | 1.108× |
| 3 | 86/109 | **19.28** | **1.115×** |
| 4 | 92/120 | 18.83 | 1.090× |
| 7 | 100/158 | 16.82 | 0.973× |

Depth 3 now edges depth 2 (they were within 0.7%, so treat the ordering as
weak); depth 7 is *slower than greedy*, and its perfect-acceptance ceiling
(24.76 steps/s) barely clears the break-even acceptance it actually reaches
(65.4% measured vs 63.3% delivered). That is the quantitative case for a
drafter that emits 7 accepted tokens at 92% instead of 1.85 at 85%.

The 8-row stage profile is unchanged: gate/up 118.57, dense 78.33, down
48.27, head 13.87, attention 3.54, of 287.78 ms. The `INK2_VERIFY_MMA` (1.89×
at 3 rows, 1.21× at 8 rows) and `INK2_VERIFY_REUSE` (1.07–1.25× slower)
verdicts reproduce exactly, so neither depended on the noisy box.
