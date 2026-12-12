#!/usr/bin/env python3
"""Dequant parity: Wick (Zig) vs gguf-py on real Qwen4-35B-A3B UD-Q4_K_M.

Reads /tmp/gguf_deq/manifest.txt written by examples/gguf_check.zig,
dequantizes the same raw prefixes with gguf-py, compares f32 outputs.
Gate: max|delta| < 1e-6 (expect exact 0 — identical arithmetic order).

Run: ~/src/pytorch-test/.venv/bin/python bench/gguf_parity.py
"""
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from gguf.constants import GGMLQuantizationType

readers = {}
worst = 0.0
with open("/tmp/gguf_deq/manifest.txt") as f:
    for line in f:
        ci, name, n, rawlen, dtype, shard = line.strip().split("|")
        n, rawlen, dtype = int(n), int(rawlen), int(dtype)
        if shard not in readers:
            readers[shard] = {t.name: t for t in GGUFReader(shard).tensors}
        t = readers[shard][name]
        arr = np.asarray(t.data)
        if dtype in (0, 1):  # F32/F16: gguf-py yields floats already
            ref = arr.astype(np.float32).flatten()[:n]
        elif dtype == 30:  # BF16: raw bytes, top half of f32
            raw = arr.flatten()[:rawlen].astype(np.uint8)
            ref = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:  # K-quants: raw uint8 bytes in storage order
            raw = arr.flatten()[:rawlen].astype(np.uint8)
            ref = dequantize(raw, GGMLQuantizationType(dtype))
        got = np.fromfile(f"/tmp/gguf_deq/{ci}.f32", dtype=np.float32)
        assert len(ref) == len(got) == n, (len(ref), len(got), n)
        d = float(np.max(np.abs(ref - got)))
        worst = max(worst, d)
        print(f"{name:40s} type={dtype:2d} n={n:8d} max|delta|={d:.3e}")
print(f"worst max|delta| = {worst:.3e}")
assert worst < 1e-6, "dequant parity FAILED"
print("PASS: Wick dequant == gguf-py")
