# Inkling 2 Mini: beyond parity on M1 Pro

For model-level experiments, see [Inference research for a local coding agent](14_inkling2_inference_research.md).

Scope: single-sequence greedy generation, UD-IQ2_XXS, 16 GB M1 Pro.
Start from `98ae794`. The [December measurements](12_inkling2_parity_plan.md)
supersede the older per-token prefill experiments. Batched FP32 prefill,
compact expert tiles, split-KV decode and live prompt reuse already ship.

## Budget

These are proposed targets, not predictions. Recheck the historical numbers
on the same machine before deciding how much work each path needs.

| Actual prompt tokens | Stage | Recorded tok/s | Target tok/s | Required saving, ms/token |
|---:|---|---:|---:|---:|
| 169 | Prefill | 96–97 | 115 | 1.6–1.7 |
| 385 | Prefill | 118 | 135 | 1.07 |
| 385 | Decode | 17.10 | 19 | 5.85 |
| 1033 | Decode | 16.57 | 18 | 4.79 |

The recorded decode difference between 37 and 1033 tokens is only ~2.6 ms.
Even eliminating that slope would miss the long-context target. Prioritize
work paid on **every** token before tuning attention for the remaining slope.

## 0. Establish the baseline and rank costs

Stop the server, use a release build, keep the model resident within each
run and discard warm-up. Repeat the original workloads first:

```sh
"$BIN" --inkling2-bench "$MODEL" --ctx 1024 --lens 160,376,160,376 -n 16
"$BIN" --inkling2-bench "$MODEL" --ctx 2048 --lens 32,376,1024 -n 32
python3 tools/ink2_bench.py --model "$MODEL" --llama "$(which llama-cli)" \
  --lens 160,376 --gen 16 --ctx 1024 --runs 3
```

Then add 128 generated tokens after 160, 376, 1024 and 1792 nominal prompt
tokens at ctx 2048. Record actual token counts, first-token latency, prefill
ms/token, median and p95 decode latency, peak resident memory and swap growth.
Use separate runs for cold prompts and exact-prefix follow-ups with 8/32/64
new tokens. Measure only uncached tokens for warm prefill throughput.

* In `forward.rs` and `prefill.rs`, label dense, expert up/down, routing,
  attention, small operations and head for a Metal trace. Separate CPU encode,
  GPU execution and inter-token idle time. Sample representative first and
  repeated layer visits. Confirm tracing overhead against uninstrumented runs.
* In `opbench.rs`, replay real route maps and shapes for isolated comparisons.
  Do not sum isolated timings or skip stages in the live graph: the former
  includes dispatch floors and the latter can corrupt subsequent activations.
* Rank by recoverable time: a 10 ms stage made 20% faster saves 1.67 ms,
  not 2 ms. If the traced stage cannot cover a meaningful part of the budget,
  move to the next candidate.

## 1. Prefill: reduce wasted expert work on short chunks

With eight picks over 128 experts, 169 rows average 10.6 picks/expert,
385 average 24.1 and 512 average 32. The current tile holds 32. Routing
skew and inactive SIMD groups make averages insufficient evidence of waste.

1. Collect histograms of picks per expert, useful rows per tile, actual
   versus `tile_bound()` launches and time in map/up/down/reduce. Read counters
   after the chunk, never synchronously per layer. Include final partial chunks.
2. Prototype **one 16-row variant** of the more expensive expert stage in
   `src/shaders/inkling2.metal`. Reuse the compact map in
   `inkling2_prefill.metal`; update tile bounds, allocation and consumers
   together. Preserve FP32 accumulation and original slot order. Compare with
   32 rows on identical routes, including the extra dequantization when a
   bucket splits. Only try 8 rows if small buckets still dominate.
3. Select by chunk length first. Test mixed tile sizes only if real skew
   justifies another dispatch. Try GPU indirect dispatch only if empty
   launches cost measurable time. Benchmark 128/256/512 chunk caps and
   actual lengths 511/512/513 to catch an expensive one-row tail.
4. If dense or attention dominates instead, switch priorities: test a
   narrower dense tile for short tails, or reuse a KV tile across adjacent
   query rows in prefill GQA. Preserve each row's causal bound, relative
   bias and sink; commit staged KV only after all queries have read history.

## 2. Decode: reduce fixed cost, then context growth

1. **Experts.** Rank gate/up and down by format and actual visit count.
   For the largest contributor, compare the current kernel with a version
   that reuses activation loads across rows and hoists repeated scale/sign
   work out of the dot loop. Inspect spills and occupancy. Reject a local
   speedup that disappears end to end, as happened with NVFP4 lookup tuning.
2. **Head.** If the expanded F16 head still takes ~6 ms, a 2x improvement
   saves only ~3 ms. Benchmark packed IQ4_XS with fused lookup/dot against
   the expanded head before investing in integration. Earlier naive lookup
   lost badly. Require identical rounding to the current expanded weights;
   retain full logits for tests and constrained generation.
3. **Dispatch.** Only if the trace shows idle gaps, prototype pre-encoding
   token-independent bindings or fusing an adjacent producer/consumer pair.
   Do not remove state dependencies across repeated visits or tokens.
4. **Attention.** Measure full and sliding-window layers separately at
   127/128/129, 512, 1024 and 1792 visible positions where supported.
   Compare 1/2/4/8 splits including merge time. Select by visible KV length,
   not absolute position. If bandwidth dominates, prototype sharing KV across
   three query heads within each split; check that fewer groups do not hurt
   occupancy. Keep FP32 KV throughout the comparison.

## 3. Promotion gates

* Keep one switch per prototype. Compare baseline/candidate/candidate/baseline
  for at least three blocks, alternating which build starts. Report median
  paired change and range. Reject runs with paging. Promote at ≥3% improvement
  on the intended end-to-end workload, above measured noise, with no repeatable
  >2% regression on the other stage or sustained workloads. Repeat inconclusive
  runs before changing defaults.
* Run `--inkling2-test` including expert checks, `[A14]`, `[A15]`, `[C1]`,
  `[C2]` and the 30-token greedy reference. Add partial-tile and skewed-route
  cases, compare chunk boundaries, expert IDs, convolution state and first
  decode logits. Investigate the first divergence rather than widen tolerances.
* Run `tools/ink2_serve_check.py --wrap` and `tools/ink2_tool_check.py` on
  an idle server. Verify cached and cold responses match, including edited
  answers and forced tool headers. Record results and rejected variants in
  `AGENTS.md`.

First deliverable: one baseline table, a phase breakdown for 169/385-row
prefill and 385/1033-context decode, and the route histograms. Use those
measurements to choose the first kernel change in each path.
