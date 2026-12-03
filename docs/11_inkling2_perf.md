# Inkling 2 Mini on Metal — the real performance implementation

Status: design. The current state (see `AGENTS.md` E24–E28) is a correct engine
that runs the model end to end, with kernels written for clarity:

| | now | llama.cpp (same GGUF, M1 Pro) |
|---|---|---|
| decode | ~9.0 tok/s | 14.4 tok/s |
| prefill (160-token prompt) | ~10.9 tok/s | ~33 tok/s |
| kernel crosschecks | all pass | — |

Everything below is grounded in measurements from this engine, not guesses.

---

## 1. Where the time goes, and why more tweaking cannot fix it

Decode is ~113 ms/token. Ablation (`INK2_ABLATE`) at 9 tok/s:

| phase | time | bytes read | effective bandwidth |
|---|---|---|---|
| routed experts | ~60 ms | ~840 MB | **~14 GB/s** |
| attention projections (dense) | ~10 ms | ~1.3 GB | **~130 GB/s** |
| attention | ~3 ms | — | — |
| norms / mixes / control / convs / LM head | ~40 ms | — | — |

The decisive number is the two bandwidths. **Our own dense Q8_0/K-quant kernels
already reach ~130 GB/s** (≈65 % of M1 Pro's DRAM peak), while the i-quant
expert kernels reach ~14 GB/s. Same GPU, same memory system, 9× apart. So the
headroom is real and it is in the i-quant inner loops, not in the memory system,
not in dispatch overhead (E25), not in cache residency (E28), and not in thread
count (NR8=16 was slower).

Concretely, the i-quant kernels are inefficient because they:

1. load each quant block **one byte at a time** (`blk[i]`) instead of as a
   16-byte vector, so a 50–82-byte block costs dozens of memory transactions
   and the compiler cannot coalesce across lanes (each lane owns a different
   row's block);
2. test **one sign bit per value** with a branch instead of flipping a whole
   byte mask;
3. index the grid tables **per 8 values**, then multiply scalar-wise, leaving
   the FP lanes idle.

Prefill has the same problem, plus it cannot amortise weight *decoding* across
tokens (E28 measured only +9 % from chunking).

---

## 2. What the real implementation is

Port the two kernel families from the vendored `reference/llama.cpp` — they are
written for exactly these quant formats and exactly this hardware — and keep
this repo's orchestration on top:

| family | reference | purpose |
|---|---|---|
| `dequantize_<fmt>(block, short il, thread type4x4 &reg)` | `ggml-metal.metal:174–960` | decode one 16-value group of a block into 4×4 registers, vectorised |
| `kernel_mul_mv_<fmt>_f32` | `ggml-metal.metal:3715+`, `8740+` | decode matvec, `nr0`=4–8 rows per threadgroup, `NSG` simdgroups |
| `kernel_mul_mm` | `ggml-metal.metal:10048` | prefill GEMM: dequantise a K-tile into threadgroup memory once, then `simdgroup_half8x8` MMA over an output tile |
| `kernel_mul_mm_id_map0` + `kernel_mul_mm_id` | `ggml-metal.metal:10386`, `10480+` | prefill MoE: build each expert's token list **on the GPU**, then run the tiled GEMM over that bucket |

The reference already contains every format this GGUF uses — checked:
`dequantize_q2_0` (174), `dequantize_iq2_xxs` (812), `dequantize_iq2_xs`,
`dequantize_iq3_xxs`, `dequantize_iq2_s` (910), `dequantize_iq1_s` (929),
`dequantize_nvfp4`, plus `N_R0_*` row counts in `ggml-metal-impl.h:69+`.

### 2a. Formats to cover (actual distribution in UD-IQ2_XXS)

Decode matvec (`kernel_mul_mv`): `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`,
`F32`, `BF16` for the attention/FFN path.

Experts, gate‖up (`kernel_mul_mv` + `mul_mm_id`): `IQ1_S`, `IQ2_XXS`,
`IQ2_XS`, `IQ2_S`.

Experts, down: `Q2_0`, `NVFP4`.

Embedding / LM head: `IQ4_XS` (already 8-row batched; port its `dequantize`
too and drop the special-case kernel).

### 2b. Kernel signature changes in this repo

`metal_ctx::encode_matvec` currently dispatches our `ink2_mv8_*`. It becomes a
thin wrapper over the ported `kernel_mul_mv_*` with an argument struct
(`ne00/ne01/nb01/ne10/ne11/ne0/ne1`, `nrows`), i.e. the same `ggml_metal_kargs_mul_mv`
shape the reference uses. `W` is already a zero-copy buffer over the mmap, so
the argument struct is all that is missing.

For prefill, add `encode_mul_mm(src0, src1, dst, M, K, N)` and
`encode_mul_mm_id(src0, ids, htpe, dst, ...)` plus a scratch buffer for the
bucketing outputs (`htpe` counts, `hids` token lists, as in
`kernel_mul_mm_id_map0`).

---

## 3. What each piece buys

The estimates below use the measured 14 GB/s (i-quant, today) and 130 GB/s
(dense, today) as the two calibration points.

### 3a. Vectorised i-quant decode matvec

Expert bytes per token are fixed by the architecture: 48 layer applications ×
8 experts × (2304×2304 at ~2.0 bpw + 2304×1152 at ~2.6 bpw) ≈ 840 MB. At the
14 GB/s we get today that is 60 ms; at 100–130 GB/s it is 6.5–8.5 ms.

- decode: experts 60 → ~8 ms ⇒ 113 → ~61 ms ⇒ **~16 tok/s** (llama.cpp: 14.4)
- prefill: same per-token gain ⇒ **~15 tok/s**, before any batching

This is the single highest-value item and it is a *mechanical port*: the
dequantise helpers and the matvec skeletons already exist in `reference/`.

### 3b. `mul_mm` for the dense projections (prefill)

Dequantising a K-tile once and running MMA over a 32–64-token tile removes the
per-token dequant cost entirely for q/k/v/o/gate. Dense is ~10 ms/token today;
a 64-token tile should make that ~1–2 ms/token.

### 3c. `mul_mm_id` for the experts (prefill) — the big one

With the chunk at 64 tokens, 512 expert picks land on ~120 distinct experts, so
each expert's weights are decoded **once for ~4 tokens**. Expert cost per token
60 ms → ~8–12 ms including the bucketing kernels. Combined with 3a/3b:

- prefill: ~30 ms/token ⇒ **~30–35 tok/s**, i.e. llama.cpp parity
- decode is untouched by this piece (it stays ~16 tok/s from 3a)

### 3d. Batched flash attention for prefill

The per-token decode attention is ~3 ms/token at short context, but it becomes
the bottleneck once the rest drops to ~30 ms. Needs the Q-tile form of
`kernel_flash_attn_ext` (causal, f16 KV, rel-bias table). ~2–3 ms/token.

---

## 4. Order of work, and what proves each step

Each step lands with a crosscheck against the CPU dequant / closed-form
reference that already exists in `src/inkling2/test.rs`, so a port cannot
silently regress:

1. **`dequantize_*` helpers + `kernel_mul_mv_*` for the i-quant experts
   (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S) and down (Q2_0, NVFP4).**
   Verified by `[A2]` (expert kernels vs CPU dequant on real tensors) and
   `[C0]/[C]` (logits + 30-token greedy match). Expected: decode ~16 tok/s.
2. **Dense `kernel_mul_mv_*` port** (Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS) replacing
   `ink2_mv8_*`. Verified by `[A1]`. Expected: projections 10 → ~4 ms.
3. **`mul_mm` + `mul_mm_id` + `mul_mm_id_map0` for prefill**, chunk 64.
   Verified by extending `[C1]` (chunked vs per-token must stay bit-identical —
   it already is, and it is the test that caught the `encode_add_at` offset bug).
   Expected: prefill ~30 tok/s.
4. **Batched flash attention**, verified against the existing `[A4]` attention
   crosscheck extended to Q>1.

Estimated size: steps 1–2 ≈ 700–900 lines of Metal plus ~200 lines of Rust
argument plumbing (mostly mechanical, one `dequantize` + one `mul_mv`
instantiation per format); step 3 ≈ 800–1000 lines of Metal (two kernels plus
the bucketing) and ~300 lines of Rust; step 4 ≈ 300 lines.

## 5. What not to do (measured dead ends)

- Cache residency / chunk ordering alone: +9 % (E28).
- Fewer encoders per token: no effect (E25).
- More rows per threadgroup beyond 8: slower (E26).
- fast-math: fine for correctness, but not a speed lever here (E27).
- Host-side expert bucketing with a readback per layer: the GPU-side
  `mul_mm_id_map0` avoids the sync entirely; prefer it.
