# Inkling 2 Mini: inference research for a local coding agent

**Research question:** Can we spend less computation on predictable code while
preserving the quality of the difficult decisions? The primary metric is
**wall time per successfully completed coding task**, including prefill, tool
calls, verification, retries and failed attempts.

This is a research proposal. The [engine benchmarks](12_inkling2_parity_plan.md)
record 17.1 decode tok/s after 385 prompt tokens on an M1 Pro, or about 59 ms
per token. See the [kernel plan](13_inkling2_next_perf.md) for improving that
baseline. The first LoopSpec measurements follow; the other directions are
proposals.

## LoopSpec prototype: running the experiment

```sh
cargo build --release
BIN=target/release/llama-sinks
MODEL=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf
"$BIN" --ink2-loopspec "$MODEL" --ctx 512
"$BIN" --ink2-loopspec "$MODEL" --ctx 512 --prompt-file benchmarks/ink2_edit_rust.txt -n 144
"$BIN" --ink2-loopspec "$MODEL" --ctx 512 --short-drafts --free-response -n 32
```

`src/inkling2/loopspec.rs` runs greedy, teacher-forced verification, lookup
alone, then lookup with a sparse probe. It asserts identical generated IDs
and forwarded lengths against the greedy run. `--prompt-file` supplies plain
user text. By default all paths receive the same assistant text header;
`--free-response` lets the model generate its own header and reasoning.
Timings exclude prefill, the teacher-forced sweep and workspace allocation.
This is a benchmark, not a server setting.

| Single run, M1 Pro | Greedy steps/s | Lookup | Lookup + probe | Copy accepted |
|---|---:|---:|---:|---:|
| Python, edit near end | 17.73 | 31.89 | 30.48 | 64/64 |
| Rust, edit near start | 17.79 | 25.93 | 25.57 | 92/128 |
| Same Rust edit, 1006-token prompt crossing SWA wrap | 16.37 | 24.84 | 24.50 | 92/128 |

The wrap case prepended `"Background information. "` 280 times and a newline
to the Rust prompt at `--ctx 1536`. All three runs matched greedy output.
These are copy-heavy examples, not a general coding speedup. The probe
vetoed zero spans and added cost. Use `--passes 0` to run lookup alone.

* Match the longest suffix of 6–32 tokens in the prompt or already generated
  prefix. Propose 32 to `--width` tokens (default 64, maximum 128). The
  hybrid tests the first proposed token using `--passes 1 --experts 4` by
  default, restoring the full checkpoint immediately after the probe.
* `--short-drafts` reproduces the earlier strategy: a three-token minimum
  match, width 8 by default, and up to two self-drafted tokens on misses.
  The 32-token free-response run accepted 10/16 self-drafted tokens but
  dropped from 17.55 to 5.50 steps/s. Eight-row verification alone took
  572 ms. Focus on long spans until small-batch costs fall.
* `prefill::Journal` retains staged K/V and four convolution input streams
  per visit, about 104 MiB at width 64. It commits only the accepted prefix
  using the existing Metal commit kernels. Two Rust rejections previously
  required ~2.1 s of replay; the new commits took ~3 ms total.
* Before serving, measure mixed and novel-code tasks, compare state as well
  as token IDs at every rejection boundary, and handle streaming, tool
  constraints and cancellation. Batched math can change close greedy ties.

## Small-batch verification results

The LoopSpec benchmark now defaults to the fast verifier. Set
`INK2_VERIFY_FAST=0` to compare with the original tiled verifier. Neither
setting enables speculative decoding in the server.

```sh
"$BIN" --ink2-loopspec "$MODEL" --ctx 512 --prompt-file benchmarks/ink2_new_code.txt --short-drafts -n 64
"$BIN" --ink2-loopspec "$MODEL" --ctx 512 --prompt-file benchmarks/ink2_new_code.txt --self-only --draft-len 2 --passes 1 --experts 4 -n 192
```

`--self-only` disables lookup and the two-miss cutoff to measure the sparse
draft in isolation. `--draft-len` controls self-proposals (1–15, also capped
by `--width`). A two-token proposal verifies three rows including the pending
greedy token. `max_draft_ms/token` assumes perfect acceptance before commit
cost. `break_even_accept` uses measured self-cycle times including commits;
above 100% means the measured cycles cannot beat greedy even if every
proposal were accepted at the same cost.

Single runs on the new Python function prompt, first 64 generated tokens,
same greedy IDs. Times are teacher-forced verification only.

| Rows | Original ms | Fast ms |
|---:|---:|---:|
| 2 | 336 | 101 |
| 3 | 371 | 126 |
| 4 | 425 | 157 |
| 8 | 587 | 294 |
| 16 | 819 | 566 |
| 32 | 1103 | 944 |

* For 2–16 rows, share each unpacked dense weight chunk across four queries
  and dispatch the decode expert matvecs over flat `(token, slot)` pairs.
  This avoids a mostly empty 32-token tile for each distinct expert.
* The F16 vocabulary projection shares weights across four queries and inputs
  across four output rows. Reuse MoE scratch after the last layer. For 2–4
  rows at position 128 or later, split attention eight ways while retaining
  causal staged KV reads. At a 1012-token prompt this reduced three-row time
  from 152 to 136 ms; larger batches did better with GQA.
* `--short-drafts` including lookup improved from 5.53 to 13.09 steps/s
  versus 17.46 greedy. The complete 123-token function with `--self-only`
  reached 14.94 vs 17.59 greedy, accepting 77/92 proposals. The 46 cycles
  took 2341 ms drafting, 5830 verifying and 62 committing. At that acceptance,
  the draft budget is `(123 / 17.59 * 1000 - 5830 - 62) / 92 ≈ 12 ms/token`,
  versus 25.4 measured. Two experts with three proposals accepted only 40/65
  on the shorter run. Prioritize a cheaper proposer over deeper drafts.
* Long lookup-only edits reached 36.00 vs 17.71 greedy on Python and 30.92
  vs 17.67 on Rust. These copy-heavy tests are distinct from new code.
  `[C3]` checks 3/9-row predictions, a two-row prefix commit and resumed
  logits against sequential decode. The 1012-token case also matched greedy
  across the sliding-window boundary.

## Native DSpark Q8_0 drafter

Download the [Unsloth DSpark GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/dspark-Inkling-2-Mini-Q8_0.gguf)
beside the target. Use `BIN` and `MODEL` from the example above:

```sh
DRAFT=~/models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf
"$BIN" --ink2-loopspec "$MODEL" --dspark "$DRAFT" --ctx 512 \
  --prompt-file benchmarks/ink2_new_code.txt -n 192 --check-dspark --dspark-sweep
"$BIN" --ink2-loopspec "$MODEL" --dspark "$DRAFT" --ctx 512 \
  --prompt-file benchmarks/ink2_edit_rust.txt -n 144 --with-lookup
```

This opt-in benchmark compares against target-only greedy output, token for
token. `--dspark` replaces the reduced-loop draft. `--draft-len` selects
1–7 proposals (default 2); the anchor occupies the eighth position.
`--dspark-sweep` measures 2, 3, 4 and 7 proposals in one process.
`--with-lookup` tries long matching spans first, then DSpark on misses.
`--check-dspark` needs at least ten generated tokens and checks a forced
rejection, independently of the final greedy comparison.

Single release sweep on the M1 Pro, new Python function (57 prompt tokens,
123 generated, greedy **17.51 steps/s**). Rates exclude model load and
prefill; `prefill_ms` is reported separately and can include cold page faults.

| Proposals | Accepted | Decode steps/s |
|---:|---:|---:|
| 2 | 77/90 (85.6%) | 18.59 |
| 3 | 86/109 (78.9%) | 18.29 |
| 4 | 92/120 (76.7%) | 16.94 |
| 7 | 100/158 (63.3%) | 16.11 |

The two-token block took ~15 ms to draft, or ~7.5 ms per proposal. The
observed 6% gain is specific to this run. With a 1012-token prompt crossing
the SWA boundary, two proposals reached 14.58 vs 16.95 greedy (27/38
accepted). The hybrid Rust edit reached 25.68 vs 16.79 greedy; it accepted
91 copied tokens and 8 DSpark proposals. This does not establish a win over
lookup alone. All outputs matched target-only greedy.

### Profiling the target verifier

```sh
"$BIN" --ink2-loopspec "$MODEL" --ctx 512 --prompt-file benchmarks/ink2_new_code.txt \
  --profile-verify -n 65
```

This runs the fast verifier on up to eight consecutive eight-token windows
of the greedy continuation. At each position it measures a three-row baseline
before and after timing each stage with two extra executions. The marginal
estimate is `(replayed_ms - baseline_ms) / 2`. These are wall-time estimates:
immediate replays can hit warm caches, and the stages exclude control, routing,
convolutions and other small ops. Every replay must match greedy. The profile
excludes drafting, feature capture and commit.

Separate untimed runs collect top-eight IDs for each width. `redundant` counts
assignments beyond the first occurrence of each expert within one layer visit.
`previous_visit` compares the same token at consecutive passes of the same
physical layer. It measures routing stability, not equality of expert inputs.
Only the final eight-row run is committed before advancing.

#### Expert reuse experiment (M1 Pro, IQ2_XXS, Python function)

| Rows | Mean distinct / assignments | Redundant | Same token, previous visit |
|---:|---:|---:|---:|
| 2 | 12.24 / 16 | 23.5% | 69.4% |
| 3 | 15.71 / 24 | 34.6% | 69.2% |
| 4 | 18.79 / 32 | 41.3% | 68.6% |
| 8 | 28.32 / 64 | 55.8% | 65.2% |

`INK2_VERIFY_REUSE=1` enables register sharing for 2–4 rows only. Each SIMD
group builds a 32-bit mask of matching picks, pairs them in slot order and
dequantizes each weight fragment once per pair. Odd leftovers use a single
dot product. Both projections scatter into the original slots. No CPU route
readback, activation approximation or change to the reduction order.
An initial version grouping all four picks averaged 123.59 ms; pairing caps
the live accumulators at 16 per lane and averaged 122.62 ms.

| Three-row profile, ms | Flat | Paired |
|---|---:|---:|
| Wall | 130.71 | 122.62 |
| Gate/up | 45.04 | 40.18 |
| Down | 18.21 | 16.49 |
| Attention projections | 32.64 | 32.75 |
| Attention kernel | 2.69 | 1.78 |
| Head | 5.42 | 4.99 |

Release DSpark `--draft-len 2 --check-dspark -n 192`, same prompt, in run
order. The single teacher-forced measurement and live generation timings
cover different contexts.

| Mode | Greedy steps/s | Three rows ms | Live verify ms / 45 cycles | DSpark steps/s |
|---|---:|---:|---:|---:|
| Flat | 17.80 | 124.06 | 5628 | 19.20 |
| Paired | 17.78 | 119.93 | 6003 | 17.59 |
| Paired | 16.97 | 119.76 | 5530 | 19.48 |
| Flat | 17.73 | 124.75 | 5621 | 19.24 |

All four matched 123 greedy tokens, accepted 77/90 proposals and passed
forced rejection. The first paired run also took 779 ms drafting and 149 ms
committing versus 633–645 and 81–83 ms otherwise. Keep reuse **opt-in**:
the isolated improvement did not reliably translate to higher throughput.
Next measure dense projection cost by format and shape; at this acceptance
rate even eliminating all redundant expert work would save at most about
22 ms under a linear cost model.

### Implementation and correctness

* `src/inkling2/dspark.rs` validates the Q8_0 sidecar layout and captures
  residual inputs at chronological visits 5, 23, 41 plus the final normalized
  target output (48). These are not cache slot numbers.
* The three draft layers mix the four taps into independent context K/V.
  Prompt chunks inject immediately. Verification injects only accepted
  rows during journal commit. Draft-block K/V occupies temporary positions
  beyond the committed prefix. The next block overwrites those positions.
* `src/shaders/inkling2_dspark.metal` implements the NeoX rotations,
  non-causal block attention, SwiGLU and rank-256 Markov recurrence.
  Token embeddings and the vocabulary projection are shared with the target.
  Architecture references: llama.cpp [Inkling loop](https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2-loop.cpp),
  [DFlash](https://github.com/ggml-org/llama.cpp/blob/master/src/models/dflash.cpp)
  and [DSpark](https://github.com/ggml-org/llama.cpp/blob/master/src/models/dspark.cpp).
* After committing two of eight staged rows, the new-code fixture's draft
  K/V and Markov context differed from sequential replay by at most 1.10e-5;
  all seven next draft IDs matched. This is a state-consistency test, not
  comparison against an independent implementation's draft logits.

## Start with three experiments

1. **Measure copy opportunities.** Replay greedy coding traces against the
   prompt and repository as they existed at each step. How many consecutive
   tokens could a cheap lookup have supplied?
2. **Measure verification cost.** Benchmark 2, 4, 8 and 16 rows including
   per-row vocabulary projection and state restoration. Ordinary prefill
   throughput does not tell us the cost of verifying a short draft.
3. **Trace routing and loop behavior.** Use the same tasks to identify where
   fewer experts or fewer loop visits could produce useful drafts.

Combine the first two measurements before training anything. If even an
oracle draft with free lookup cannot beat greedy decoding at a given batch
size, improve verification or discard that size.

## Measurement framework

Use the same UD-IQ2_XXS model, FP32 KV path and greedy settings throughout.
Collect separate traces for small edits, new functions, debugging, tests,
refactors, tool calls and general conversation. Hold out entire repositories
and at least one language. Include both cold prompts and cached follow-ups.

Extend the existing route trace in `src/inkling2/prefill.rs` and instrument
`src/inkling2/forward.rs` for decode. A proposed per-visit record:

```rust
struct VisitTrace {
    position: u32,
    token_id: u32,
    layer_id: u32,
    loop_id: u32,
    expert_ids: [u32; 8],
    expert_weights: [f32; 8],
    hidden_norm: f32,
    residual_norm: f32,
    temporal_similarity: f32,
    loop_similarity: f32,
    router_entropy: f32,
}
```

Compare consecutive positions at the **same visit** for temporal similarity,
and equivalent layer boundaries at the **same position** for loop similarity.
Record final prediction entropy once per token. Compute router entropy from
normalized scores and distinguish full-router entropy from top-eight entropy.
Capture sampled expert inputs and outputs for offline analysis. Buffer on GPU
and read after the chunk; time production builds with tracing disabled.

Report expert overlap, top-k weight mass, actual weighted output norms,
intermediate versus final token agreement, and acceptance by draft position.
Break down by token type: punctuation, identifiers, literals and prose.
Routing frequency or cosine similarity alone cannot establish that a
computation is safe to omit.

## Twelve research directions

### 1. Temporal expert activation reuse

Cache the last input and output for each selected expert, keyed by layer and
loop visit. On a similar input, reuse the output or apply a cheap correction:

`E(x + Δx) ≈ E(x) + J(x) Δx`

Start with offline replay. Measure output error at a range of similarity
thresholds, followed by full-sequence drift. Test a low-rank correction only
if reuse is frequent enough to pay for lookup, storage and correction.
Compare against simply running the expert. Direct reuse is approximate.

### 2. Self-speculation with fewer loops

Use the same weights for a cheap draft and full verification. Sweep reduced
loop schedules separately from top-6, top-4 and top-2 draft routing. Try a
learned exit projection only if intermediate predictions show useful signal.
Measure draft latency, accepted prefix length and the cost of bringing the
draft state back into sync after rejection.

Repeated visits have distinct persistent state. Give the draft its own state;
never install reduced-loop state as the full model's state. Compare with a
lookup-only draft before committing to a second execution path.

### 3. Detect convergence across loop visits

Measure `||h_next − h||₂ / max(||h||₂, ε)` alongside cosine similarity,
router stability, prediction entropy and intermediate logit agreement.
Compare the same layer across repetitions. Sample intermediate vocabulary
projections offline so their expense does not distort inference timing.

Test whether these signals predict final-token agreement on held-out tasks.
First use them to stop drafting early. Direct early exit also needs a way
to maintain skipped KV, convolution and control state for later tokens.

### 4. Merge or factor similar experts

Evaluate pairs on **the same inputs**, including inputs normally routed to
only one of the two. Cluster by functional similarity and test replacing a
pair with a representative expert. Separately fit each projection as
`W_i ≈ W_shared + A_i B_i` and sweep correction rank.

Shared gate/up terms can reuse work when experts receive the same input.
Down projections generally receive different activations. Preserve nonlinear
gating and measure the cost of extra intermediate reads. Report resident
memory and active computation separately.

### 5. Extract a coding-specialized subnetwork

Build per-layer and per-visit utilization maps for Python, Rust, JavaScript,
SQL, debugging, tool use, math and conversation. Mask candidate experts
before physically pruning them. Compare three independent interventions:

* Reduce the stored pool from 128 experts to 96 or 64, keeping eight active.
* Keep all experts but activate six or four. Compare fixed counts with
  selection by cumulative normalized routing weight.
* Distill the original model into a smaller pool with fewer active experts.

Reducing the pool mostly saves memory if eight experts still run. Measure
whether a smaller active set actually skips Metal work, rather than just
zeroing weights. Check rare tool calls and unseen languages for regressions.

### 6. Predict future routing

Predict the next visit's selected experts from previous router scores, loop
index and compressed hidden features. Start with a last-token predictor.
Measure top-eight recall, wasted bytes and how early predictions are available.

Use predictions for prefetching or scheduling while the real router remains
authoritative. On unified memory, inaccurate prefetch can evict useful data;
require an end-to-end win over demand loading.

### 7. Delta inference for dense projections

For the same linear projection, `W x_t = W x_prev + W (x_t − x_prev)`.
The identity is exact in real arithmetic. Keeping only the largest components
of the delta makes it approximate.

Measure how many components capture 90%, 95% and 99% of delta energy and
how much projection error remains. Compare sparse column gathers with the
existing dense kernel, including any weight repacking and periodic full
refresh. Explore a learned rotation only if it concentrates deltas cheaply.

### 8. Use the repository as a draft model

Index token sequences from the current prompt, prior generated tokens and
the repository snapshot available to the agent. Match a suffix of the
generated prefix and propose the following tokens. Start with exact n-grams,
then test AST-aware matching, identifier substitutions and prior patches.

Sweep proposal lengths from 4 to 128 tokens, constrained by measured
verification cost. Track hit rate, accepted prefix length, lookup cost and
index maintenance after edits. Keep held-out solutions out of the index.
Compare with generating a minimal patch and applying it deterministically:
avoiding unchanged output may beat accelerating its generation.

### 9. Train multi-token prediction heads

Freeze Inkling and train small heads on coding continuations and tool calls.
Compare independent future-token heads, a recurrent feature predictor and
a shared vocabulary projection. Begin with a single candidate chain;
consider trees only after measuring the cost of branching persistent state.

Track accepted tokens per millisecond, including every head projection.
Compare with reduced-loop drafting and repository lookup at the same memory
budget. Higher standalone prediction accuracy need not mean faster decoding.

### 10. Progressive precision by expert importance

Represent an expert as `E_cheap(x) + R(x)` and conditionally compute the
correction. Compare routing weight, activation norm and predicted output
error as refinement signals. Test cheap low-rank approximations for the
least influential experts first.

Current IQ formats do not automatically support progressive evaluation.
Account for extra weight representations, memory traffic and divergence
between experts. Compare against dropping the same experts entirely.

### 11. Learn a compute-budget controller

Start with a rule-based policy using recent acceptance, routing confidence,
loop convergence and token type. Choose among ordinary decode, lookup and
reduced-loop drafts, then choose draft length. Train a small policy only
after collecting the costs and outcomes of each action.

Optimize latency subject to a predeclared quality floor. For exact mode,
let the controller choose proposals and keep full verification mandatory.
For approximate mode, report the quality/latency tradeoff separately.

### 12. LoopSpec: combine the best draft sources

Proposed architecture for a coding agent:

```text
Current prefix
  ├─ Strong repository match → copy candidate tokens
  ├─ Predictable continuation → reduced-loop / reduced-expert draft
  └─ Poor recent acceptance → ordinary full decode
             ↓
     Full-model verification for drafts
             ↓
     Commit accepted prefix and correct first mismatch
             ↓
     Update acceptance and cost estimates
```

Build incrementally: lookup only, then self-draft only, then a controller.
Compare each combination against the best single source. Disable speculation
when its predicted cost per emitted token exceeds ordinary decode.

## Verification contract and break-even math

For greedy generation, compare candidates in order against the full model's
argmax conditioned on the accepted prefix. At the first disagreement emit
the full model's token and discard the rest. If all candidates match, emit
the bonus token when available. Respect stop tokens, length limits and tool
constraints at each step.

* Preserve exactly the state of tokens actually forwarded, distinguishing
  a sampled token from one already consumed by the model.
* Restore rejected KV writes, including overwritten sliding-window rows,
  convolution history, loop/control state, positions and prompt checkpoints.
  Compare snapshots with staging writes and committing only the accepted prefix.
* Exercise rejection at every position, all-accepted cycles, ring wrap, chunk
  boundaries and tool-header transitions. Compare continuation tokens and
  state against sequential greedy execution. Batched floating-point differences
  can change routing or argmax; establish equivalence before claiming exactness.

For each run compute:

`effective tok/s = 1000 × total emitted tokens / total cycle time in ms`

Include lookup, draft, all verification rows, rollback and synchronization.
At 59 ms/token, a cycle emitting four tokens must cost less than 236 ms to
break even and at most 125 ms to reach 32 tok/s. An **illustrative** cycle
of 32 ms drafting, 85 ms verifying and 3 ms managing state would reach
33.3 tok/s at four emitted tokens, but only 16.7 tok/s at two.

## Decision gates

| Evidence | Next step |
|---|---|
| Verification is too costly even with perfect proposals | Optimize small batches and per-row logits first |
| Long copied spans dominate edits | Implement lookup verification; compare with patch-only generation |
| Reduced-loop drafts are cheap and accurate on novel code | Add self-speculation with isolated state |
| Expert outputs are redundant but drafts are costly | Evaluate active top-k, factorization and distillation |
| Best strategy varies substantially by task | Evaluate the controller against the best fixed policy |

For each experiment record the commit, model, prompt and generation lengths,
peak memory, prefill speed, decode speed, acceptance, p95 latency and task
success. Use paired runs under comparable thermal conditions. Retain the
existing `--inkling2-test` and server checks. Add compilation, unit tests,
valid patches and correct tool arguments on held-out tasks. Report failures
and total time divided by successful tasks so retries cannot hide regressions.

## Related work

* [LayerSkip](https://arxiv.org/abs/2404.16710) and [Draft & Verify](https://arxiv.org/abs/2309.08168) — self-speculation and early exits.
* [Merge, Then Compress](https://arxiv.org/abs/2310.01334) — expert merging and compression.
* [REST](https://arxiv.org/abs/2311.08252) — retrieval-based speculative decoding.
* [Medusa](https://arxiv.org/abs/2401.10774) and [EAGLE](https://arxiv.org/abs/2401.15077) — additional prediction heads and feature drafting.
