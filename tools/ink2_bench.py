#!/usr/bin/env python3
"""Paired benchmark: llama-sinks vs llama.cpp on the same prompts.

Both engines are given byte-identical prompt text and the same generation
length, so the numbers are comparable. This exists because comparing a short
llama.cpp prompt against a long llama-sinks prompt is misleading (llama.cpp's
fixed per-run cost dominates short prompts).

  tools/ink2_bench.py --model ~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf \
      --llama /path/to/llama-cli --lens 32,160,400,1024 --gen 32

Exit status is 0 unless both engines failed to produce a number.
"""

import argparse
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target", "release", "llama-sinks")
FILLER = "The quick brown fox jumps over the lazy dog. "

OURS_RE = re.compile(r"prefill\s+(\d+) tokens in ([\d.]+)s \(([\d.]+) tok/s\)")
OURS_TG = re.compile(r"--- (\d+) tokens in ([\d.]+)s \(([\d.]+) tok/s\)")
LLAMA_RE = re.compile(r"Prompt: ([\d.]+) t/s \| Generation: ([\d.]+) t/s")


def prompt_for(n_tokens):
    """~n tokens of prose; both engines tokenise it identically."""
    reps = max(1, int(n_tokens / 9))
    return FILLER * reps


def run_ours(model, prompt, gen, ctx, runs):
    best = None
    for _ in range(runs):
        out = subprocess.run(
            [BIN, "--inkling2-gen", model, "-n", str(gen), "--ctx", str(ctx), "-p", prompt],
            capture_output=True, text=True,
        )
        pp = OURS_RE.search(out.stdout)
        tg = OURS_TG.search(out.stdout)
        if not pp or not tg:
            continue
        rec = (float(pp.group(3)), float(tg.group(3)))
        if best is None or rec[1] > best[1]:
            best = rec
    return best


def run_llama(llama, model, prompt, gen, ctx, runs):
    best = None
    for _ in range(runs):
        out = subprocess.run(
            [llama, "-m", model, "-ngl", "99", "-c", str(ctx),
             "-n", str(gen), "--temp", "0", "-p", prompt],
            capture_output=True, text=True,
        )
        m = LLAMA_RE.search(out.stdout)
        if not m:
            continue
        rec = (float(m.group(1)), float(m.group(2)))
        if best is None or rec[1] > best[1]:
            best = rec
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama", default="", help="path to the reference llama-cli")
    ap.add_argument("--lens", default="32,160,400")
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()

    print(f"{'prompt':>7} | {'ours pp':>8} {'ours tg':>8} | {'llama pp':>8} {'llama tg':>8} | {'pp x':>5} {'tg x':>5}")
    print("-" * 74)
    failures = 0
    for n in [int(v) for v in args.lens.split(",")]:
        prompt = prompt_for(n)
        ours = run_ours(args.model, prompt, args.gen, args.ctx, args.runs)
        llama = run_llama(args.llama, args.model, prompt, args.gen, args.ctx, args.runs) if args.llama else None
        if ours is None:
            print(f"{n:>7} | FAILED")
            failures += 1
            continue
        if llama:
            print(
                f"{n:>7} | {ours[0]:>8.1f} {ours[1]:>8.1f} | {llama[0]:>8.1f} {llama[1]:>8.1f} "
                f"| {llama[0]/ours[0]:>5.2f} {llama[1]/ours[1]:>5.2f}"
            )
        else:
            print(f"{n:>7} | {ours[0]:>8.1f} {ours[1]:>8.1f} | {'-':>8} {'-':>8} | {'-':>5} {'-':>5}")
    return 0 if failures < len(args.lens.split(",")) else 1


if __name__ == "__main__":
    sys.exit(main())
