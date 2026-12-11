#!/usr/bin/env python3
"""Torch eager throughput on the SAME tiny Qwen4 model/weights as Wick
(sprint 8.9). CPU, to match Wick's ZML CPU backend. Prefill T=64 x20;
greedy decode re-prefill (eager, no compile) 8 tokens from a 16 prompt.
Run from bench/: LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib python bench_tiny.py
"""
import time
import numpy as np
import torch
import qwen4_ref as R

W = R.load_weights(R.CFG)
cfg = R.CFG

ids = torch.arange(64) % 32
with torch.no_grad():
    R.forward(ids, W, cfg)  # warmup
N = 20
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(N):
        out = R.forward(ids, W, cfg)
dt = time.perf_counter() - t0
print(f"torch CPU PREFILL T=64 iters={N}: {dt:.3}s total, {64*N/dt:.1f} tok/s ({dt/N*1000:.2f} ms/forward)")

seq = [i % 32 for i in range(16)]
GEN = 8
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(GEN):
        logits = R.forward(torch.tensor(seq), W, cfg)
        seq.append(int(logits[-1].argmax()))
dt = time.perf_counter() - t0
print(f"torch CPU DECODE eager re-prefill {GEN} tokens: {dt:.3}s total, {GEN/dt:.2f} tok/s")
print(f"generated: {seq[16:]}")
