"""Estimate logical Metal weight reads for Inkling 2 Mini, not DRAM counters."""

import argparse
import collections
import os
import struct


def tensors(f):
    def read(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def skip(kind):
        if kind == 8:
            f.seek(read("Q"), 1)
        elif kind == 9:
            item, count = read("I"), read("Q")
            for _ in range(count):
                skip(item)
        else:
            f.seek([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][kind], 1)

    if f.read(4) != b"GGUF" or read("I") != 3:
        raise ValueError("expected little-endian GGUF v3")
    count, metadata = read("Q"), read("Q")
    for _ in range(metadata):
        skip(8)
        skip(read("I"))
    entries = []
    for _ in range(count):
        name = f.read(read("Q")).decode()
        shape = tuple(read("Q") for _ in range(read("I")))
        kind, offset = read("I"), read("Q")
        entries.append((offset, name, shape, kind))
    # Standard 32-byte alignment; sizes include inter-tensor padding.
    start = (f.tell() + 31) // 32 * 32
    entries.sort()
    ends = [e[0] for e in entries[1:]] + [os.fstat(f.fileno()).st_size - start]
    for (offset, name, shape, kind), end in zip(entries, ends):
        yield name, shape, kind, end - offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=argparse.FileType("rb"))
    parser.add_argument("--gbps", type=float, default=144)
    args = parser.parse_args()
    totals = collections.Counter()
    formats = collections.Counter()
    for name, shape, kind, size in tensors(args.model):
        if name == "output.weight":
            # The engine expands the unpadded vocab to F16 at load.
            totals["head"] = 200058 * 2304 * 2
        if not name.startswith("blk."):
            continue
        _, layer, key = name.split(".", 2)
        visits = 3 if 6 <= int(layer) < 18 else 1
        if key.endswith("_exps.weight"):
            if shape[-1] != 128:
                raise ValueError("expected Inkling Mini with 128 experts")
            totals["experts"] += size * visits * 8 / 128
        elif "_ctrl_" in key:
            totals["control"] += size * (visits - 1)
        elif key == "ffn_gate_inp.weight":
            totals["router"] += size * visits
        elif key.startswith("attn_") and len(shape) == 2 and shape[0] in (2304, 3072) and "res_query" not in key:
            totals["projections"] += size * visits
            formats[kind] += size * visits
    if not all(totals[k] for k in ("experts", "head", "control", "projections")):
        raise ValueError("expected looped Inkling 2 Mini GGUF")
    print("MB per decode:", {k: round(v / 1e6, 2) for k, v in totals.items()})
    print("projection MB by GGML type:", {k: round(v / 1e6, 2) for k, v in formats.items()})
    # Mean distinct experts from the 8-window Python run. The ideal case
    # assumes uniform expert sizes and one dense read across all rows.
    for rows, distinct in [(1, 8), (2, 12.24), (3, 15.71), (4, 18.79), (8, 28.32)]:
        for label, picks in [("unique", distinct), ("flat", rows * 8)]:
            total = sum(totals.values()) + totals["experts"] * (picks / 8 - 1)
            if label == "flat":
                total += (sum(totals.values()) - totals["experts"]) * ((rows - 1) // 4)
            print(f"{rows} rows {label}: {total / 1e9:.3f} GB, {total / 1e6 / args.gbps:.2f} ms at {args.gbps:g} GB/s")


if __name__ == "__main__":
    main()
