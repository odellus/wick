# BENCH — Wick on coast-after-3 (Strix Halo)

Measured on **coast-after-3**: AMD Ryzen AI MAX+ 395 (Strix Halo, 32 cores),
Radeon 8060S iGPU (**gfx1151**, RADV Vulkan + ROCm 7.1.1), 124 GB unified RAM.
All numbers below were produced on this box; commands to reproduce are inline.

## What is being compared (read this first)

Two **different** kinds of comparison are reported, and they must not be
conflated:

1. **Wick vs PyTorch — same model, same weights (apples-to-apples).**
   The tiny Qwen4-35B-A3B *architecture* config (4 layers, hidden 16, 8 experts
   top-2, hc 4; ~0.1 M params) with **identical random seed-42 weights** dumped
   from Wick and loaded into a torch reference that mirrors Wick op-for-op.
   This measures **numerical parity** and **CPU** throughput of the two AD
   frameworks on the same graph. Weights are random — this is a correctness /
   framework benchmark, **not** trained-model quality.

2. **llama.cpp vs inkspren — production inference engines (engine-level
   reference, NOT same-model).** These run *real* quantized checkpoints on the
   GPU. They are **different models and quantizations** from each other and
   from Wick's tiny Qwen4, so their tok/s are shown as a capability reference
   for the box, not as a parity claim. Stock llama.cpp cannot load the custom
   `qwen4exp` / `inkling2` GGUF archs on this box; it is benchmarked on a
   standard **Qwen2.5-0.5B Q4_K_M** GGUF. inkspren is the native **Inkling-2-Mini
   IQ3_XXS** engine for gfx1151.

Wick currently executes on the **ZML CPU backend** (ROCm/gfx1151 execution is
a deferred stretch item). Its Qwen4 is prefill-only with **no KV cache**: greedy
decode re-prefills the whole sequence and recompiles at each new length, so
decode throughput is compile-bound (see below).

## 1. Wick vs PyTorch — tiny Qwen4, CPU, shared weights

Parity (T=8 prompt, full logits [8,32]):

| metric            | value      |
| ----------------- | ---------- |
| max abs delta     | 6.7e-08    |
| mean abs delta    | 1.2e-08    |
| gate              | < 1e-3 ✅  |

Throughput (tiny config, CPU):

| engine        | prefill T=64 (tok/s) | ms/forward | decode, 8-tok re-prefill (tok/s) |
| ------------- | --------------------:| ----------:| --------------------------------:|
| Wick (ZML CPU)| 42 393               | 1.51       | 0.63 *(incl. per-step compile)*  |
| torch (eager) | 10 095               | 6.34       | 165 *(eager, no compile)*        |

* Prefill: Wick compiles the whole graph once (incl. the unrolled recurrent
  delta-rule scan) and runs it on device; torch eager pays Python-loop overhead
  per timestep → **Wick ≈ 4.2× faster prefill** on the same tiny graph.
* Decode: Wick **recompiles at every new sequence length** (12.6 s for 8 steps,
  ~1.5 s/compile) → 0.63 tok/s. torch eager re-prefills with no compile →
  165 tok/s. This is the cost of the current prefill-only / no-KV-cache design,
  **not** a kernel-speed deficit; a fixed-length compiled decode or KV cache
  would remove the per-step compile.

Reproduce:

```sh
cd ~/src/wick/zml
./bazel.sh build @wick//examples:qwen4_dump @wick//examples:qwen4_bench
./bazel-bin/external/wick+/examples/qwen4_dump      # writes /tmp/q4w (weights+logits)
./bazel-bin/external/wick+/examples/qwen4_bench     # Wick prefill/decode tok/s
export LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib
cd ~/src/wick
~/src/pytorch-test/.venv/bin/python bench/qwen4_ref.py    # parity (max|delta|)
cd bench && ~/src/pytorch-test/.venv/bin/python bench_tiny.py  # torch tok/s
```

## 2. llama.cpp — Qwen2.5-0.5B-Instruct Q4_K_M (build aa3b7a90b / 6992)

`llama-bench -p 512 -n 128`, mean ± std over repeats:

| backend        | ngl | pp512 (tok/s)     | tg128 (tok/s)   |
| -------------- | ---:| -----------------:| ---------------:|
| Vulkan (8060S) |  99 | 12 146 ± 456      | 347.1 ± 0.3     |
| CPU            |   0 |  5 876 ± 34       | 221.2 ± 1.8     |

Reproduce:

```sh
# model (491 MB) fetched once:
curl -sL -o ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
~/src/llama.cpp/build/bin/llama-bench -m ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf -p 512 -n 128 -ngl 99 -r 3
~/src/llama.cpp/build/bin/llama-bench -m ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf -p 512 -n 128 -ngl 0  -r 2
```

## 3. inkspren — Inkling-2-Mini UD-IQ3_XXS (native ROCm gfx1151)

11.2 GB packed IQ3 weights resident (no staging); input embedding in RAM.
Greedy prefill + decode, `--max-tokens 128`:

| prompt length | prefill (tok/s) | decode 128 (tok/s) | ROCm load |
| -------------:| ---------------:| ------------------:| ---------:|
| 27 tok        | 113.4           | 37.21              | 4.81 s (cold) |
| 2394 tok      | 1051.8          | 36.26              | 1.53 s (warm) |

* Short-prompt prefill is overhead-bound; at 2394 tokens prefill reaches
  ~1052 tok/s. Decode is steady ~36–37 tok/s. KV cache 36 MiB (short) /
  240 MiB (long) dense; activation scratch 131 MiB; fast profile, persistent
  width 256 tokens.

Reproduce:

```sh
IQ3=$(ls ~/.cache/inkling/assets/*/Inkling-2-Mini-UD-IQ3_XXS.gguf)
~/src/inkspren/target/release/inkspren bench --model "$IQ3" \
  --prompt 'The quick brown fox jumps over the lazy dog.' --max-tokens 128
~/src/inkspren/target/release/inkspren bench --model "$IQ3" \
  --file ~/src/inkspren/ref/long_prompt.txt --max-tokens 128
```

## 4. LoRA training — frozen Qwen4 backbone + lm_head adapter (CPU)

`examples/qwen4_lora.zig`: the tiny Qwen4 backbone is frozen (trace constants);
a rank-4 LoRA adapter on `lm_head` (`a:[16,4]`, `b:[4,32]`, alpha 8) is the only
trainable parameter. The full step (frozen forward + adapter + stable next-token
cross-entropy + `valueAndGrad` + Adam with donated moment state) compiles once;
300 iterations run on device, no recompilation. Toy prompt → target overfit.

| metric | value |
| --- | --- |
| cross-entropy loss, iter 0 → 299 | 3.459363 → 0.000010 (~345000×) |
| adapter grad-norm at step 0 | 0.0702 (non-zero) |
| frozen base logits | bit-identical across all 300 iters |
| adapter `b` off zero init | 128 / 128 entries non-zero |

Reproduce:

```sh
cd ~/src/wick/zml
./bazel.sh build @wick//examples:qwen4_lora
./bazel-bin/external/wick+/examples/qwen4_lora
```

This is a correctness/trainability demonstration (tiny model, CPU), not a
throughput benchmark: it proves Wick's reverse-mode AD + Adam train a LoRA
adapter on the real Qwen4 architecture with the base genuinely frozen.

## 5. GPU execution proof — Wick on ROCm gfx1151 (sprint 10.1)

`examples/gpu_check.zig`, built `--@zml//platforms:rocm=true` (ROCm) vs default
(CPU). `Platform.auto` loads `libzml_rocm.so` → `PhysicalMesh(platform=rocm,
num_devices=1)` on the Radeon 8060S (gfx1151, RDNA3.5 Strix Halo, unified memory).

| metric | ROCm GPU | CPU | note |
| --- | --- | --- | --- |
| qwen4-tiny logits max&#124;GPU−CPU&#124; | **1.04e-7** | — | f32 rounding; numerically correct |
| matmul 1024³ GFLOP/s | **820.2** | 368.2 | **2.2×** GPU on compute-bound |
| matmul 1024³ ms/mm | 2.618 | 5.832 | |
| qwen4-tiny forward T=8 ms | 1.34 | **0.35** | tiny graph is **launch-bound**: CPU wins |

**Finding (drives the sprint):** the GPU wins on large compute (2.2× on a 1024³
matmul) but the *tiny* qwen4 graph is kernel-launch-bound, so CPU is faster there.
Beating llama.cpp on Qwen4-35B-A3B therefore requires (a) the real 35B weights
(large matmuls where the GPU wins), (b) op fusion / whole-step graphs to cut
per-kernel launch overhead (inkspren captures a whole decode step in one HIP
graph), and (c) efficient recurrent-state + sparse-KV decode. Reproduce:

```sh
cd ~/src/wick/zml
./bazel.sh build @wick//examples:gpu_check --@zml//platforms:rocm=true
./bazel-bin/external/wick+/examples/gpu_check   # platform target = rocm
./bazel.sh build @wick//examples:gpu_check       # default = cpu
./bazel-bin/external/wick+/examples/gpu_check   # platform target = cpu
```

## 6. O(1) incremental decode — Qwen4 tiny (sprint 10.2)

`examples/qwen4_decode.zig`: ONE compiled `step` graph carries per-layer state —
GatedDeltaNet recurrent state `S[B,nv,dk,dv]` + conv window (30/40 layers, O(1)
in T) and QSA sparse KV cache with incremental indexer group compression
(10/40 layers). Appends are position-mask selects (the tape has no scatter op).
Weights are trace-time constants (seed 42); tiny cfg, MAXLEN=32, 16-token
prompt + 8 generated tokens. Two parity gates vs greedy re-prefill:

* **sparse indexer (budget=8, real arch):** generated tokens match 8/8; max
  logit diff 0.00355 — top-k flips on FP near-ties (sequential vs tree group
  means), not a math error.
* **dense indexer (budget=MAXLEN):** logits **bit-exact** — proves the decode
  step is mathematically identical to forward.

| platform | decode tok/s | re-prefill tok/s | dense max\|Δ\| |
|---|---|---|---|
| CPU | 4267–4531 | 0.7 | 6e-8 |
| ROCm gfx1151 | 1188–1395 | 0.1–0.2 | 2.3e-7 |

Honesty notes: the ~6000× ratio is inflated — re-prefill recompiles per
sequence length (static shapes) while decode compiles ONCE. The structural win
is O(1) state: linear-layer state is constant in T; only the 10 QSA layers grow
KV (bounded by the indexer budget). The tiny graph is launch-bound on GPU (§5),
so CPU decode is faster here; GPU decode wins at 35B scale where compute
dominates dispatch.

Also fixed a latent bug: `GatedDeltaNet.forward` transposed the gate `z`
head-major while `core` is time-major — gate misaligned for T>1 (coincides at
T=1, which is why sprint-2 parity passed: the torch ref had the same bug).
Fixed in `qwen4.zig` AND `bench/qwen4_ref.py`; torch parity re-verified
**5.96e-8** at T=8; full suite 71/71.

Reproduce:
```
cd ~/src/wick/zml
./bazel.sh build @wick//examples:qwen4_decode                      # cpu
./bazel.sh build @wick//examples:qwen4_decode --@zml//platforms:rocm=true
./bazel-bin/external/wick+/examples/qwen4_decode
```

## 7. Qwen4-35B-A3B real weights — ROCm gfx1151 decode + MTP (sprint 10.3/10.4)

Unsloth UD-Q4_K_M (2 shards, ~70 GB f16-resident after dequant), coast-after-3
(Ryzen AI MAX+ 395, Radeon 8060S gfx1151, 124 GB unified ~256 GB/s), ROCm 7.1.1.
Per-layer staged executables (whole-model step graph OOMs the compile workspace);
sparse top-8 MoE gather; f16-resident gemm (f32 accumulate).

| stage | decode tok/s (GEN=32) |
|---|---|
| per-layer baseline (copies + dense MoE) | 1.76 |
| + sparse top-k MoE, drop state copies | 5.98 |
| + f16-resident gemm, drop hyper copies | 16.8 |
| stable baseline | **17.07** |
| 4-layer period block exes (dead end, reverted) | 13.4 |

Correctness: "The capital of France is" -> 11751 " Paris" rank-0 logit 17.149
(ggml CPU gt 17.114); greedy stream coherent (France/Paris, Germany/Berlin,
Italy/Rome, Spain/Madrid). Per-token: layers 50 ms (40 launches x 1.25 ms),
head 6.3 ms, PLE 2.8 ms — launch-bound, not bandwidth-bound yet.

**MTP (blk.40 + nextn.*)**: full QSA draft layer fed by
eh_proj([enorm(emb(t+1)) ; hnorm(h_prev(t))]) per hc stream, own KV state,
reuses main lm_head (semantics matched line-by-line vs ggml graph_mtp).
`WICK_MTP=1` measures depth-1 draft acceptance against greedy:
**30/32 = 93.8%**, generated stream bit-identical to baseline; draft overhead
8.19 ms/token (measurement mode only).

**Speculative decode (`WICK_SPEC=1`)**: MTP drafts token p+1; one T=2 batched
verify pass (true `step2` methods: M=2 gemms read each weight once, per-token
causal KV snapshots, intermediate state st1 as the rejection rollback point)
checks [candidate, draft]; accept commits both + bonus token, reject rolls
back to st1; MTP KV kept in sync via a catch-up step on accept.
**32-token stream bit-identical to the greedy baseline; 15-16/17 drafts
accepted (~94%); 20.68 tok/s vs 17.07 plain (1.21x).** Per-cycle: draft
7.5 ms, verify 81.3 ms (layers 72.7 = ~50 shared-weight traffic + ~20 doubled
expert traffic), catch-up 2.1 ms (headless `Mtp.trunk` — state sync skips the
1 GB lm_head read). Set `ZML_AUTOTUNE_CACHE_DIR` for stable kernel selection:
without it, T=2 layer autotune varied 72-137 ms between runs (concurrent GPU
clients during compile poison the autotune measurements). Dead ends measured: unrolling two T=1 steps reads
weights twice (layers 137 ms, 2.7x); applying PLE before the layer pass
instead of inside it at ple_layer corrupts the second verify row.

```
cd zml && ./bazel.sh build @wick//examples:qwen4_35b --@zml//platforms:rocm=true
export LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib
WICK_MTP=1 WICK_SKIP_PREFILL=1 ./bazel-bin/external/wick+/examples/qwen4_35b
ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune WICK_SPEC=1 WICK_SKIP_PREFILL=1 \
  ./bazel-bin/external/wick+/examples/qwen4_35b
```

llama.cpp reference on this box: the ROCm build **segfaults at init** for
qwen4exp UD-Q4_K_M (with and without `-fa 0`); CPU (`-ngl 0 -t 32`) is the
working llama.cpp backend here (see §2 for the 0.5B Vulkan numbers).

## 8. OpenAI-compatible endpoint — Qwen4-35B-A3B on ROCm (sprint 10.5)

`examples/qwen4_server.zig` serves the 35B model over an OpenAI-compatible
HTTP API using the MTP speculative-decode path. An `Engine` encapsulates the
weight load/upload, the per-layer T=1 decode + T=2 batched-verify executables,
and all recurrent/KV/PLE/MTP state with `reset` / `prefill` / `specGenerate`.
Text-only Qwen chat template (`<|im_start|>role\ncontent<|im_end|>\n` +
`<|im_start|>assistant\n` generation prompt) and gpt2 byte-level BPE built from
the GGUF vocab+merges (`src/tokenizer.zig`).

Endpoints: `GET /v1/models`, `POST /v1/chat/completions` (non-stream JSON and
`stream:true` SSE via `std.http.Server.respondStreaming`). `created` is Unix
epoch (`std.Io` `.real` clock); a stop-on-disconnect sink halts generation if
the client drops; `MAXLEN=512` context guard. Shutdown uses `std.process.exit(0)`
to avoid the ROCm runtime `atexit` teardown spin seen in the bench driver.

**Correctness gate:** `WICK_SELFTEST=1` runs the France prompt through the
engine and checks the 32-token stream against the bench GREEDY32 array —
**bit-identical**, 19.68 tok/s at MAXLEN=512 (the bench's 20.68 uses MAXLEN=64;
the larger KV cache reads cost ~1 tok/s). `curl :8000/v1/models` and both
stream/non-stream chat return valid OpenAI shapes end-to-end on the box.

```
cd zml && ./bazel.sh build @wick//examples:qwen4_server --@zml//platforms:rocm=true
export LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune
WICK_SELFTEST=1 ./bazel-bin/external/wick+/examples/qwen4_server   # GREEDY32 gate
WICK_PORT=8000 ./bazel-bin/external/wick+/examples/qwen4_server    # serve
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":32,"stream":true}'
```

Note: the checkpoint is a reasoning model — chat replies open with a think
block; that is model behavior, not a server artifact. Prefill is the T=1
step-path re-prefill (correct, ~58 ms/token); a batched prefill is future work.

## 9. i8 weight-traffic probe — the lever to beat llama.cpp CPU (sprint 10.7)

Decode is weight-traffic-bound (~256 GB/s unified). `examples/i8_probe.zig`
measures a gemv at the lm_head shape `[1,2048]x[2048,248320]` on ROCm:

| variant | ms/gemv | effective GB/s |
|---|---|---|
| A f16 x f16 dot | 5.30 | 192 |
| B i8 x i8 dot (i8 accum, speed-only) | 3.00 | 169 |
| C i8 storage + in-graph convert->f16 dot | 3.45 | 147 |
| D i8 storage + in-graph dequant (convert+mul) + f16 dot | 3.57 | 143 |

**XLA fuses the i8->f16 convert AND the per-channel scale-mul into the gemm
operand load**, so storing weights as i8 halves the bytes read with correct
f16 accumulation and **no zml changes** (~1.5x on the weight-bound gemv).
Variant B is faster still but wraps i8 accumulation (needs an i32-out
dotGeneral); D is the drop-in path. Plan: `QW{q:i8,s:f16}` weight leaves
(param-tree reflection handles them), per-output-channel scales applied
in-graph, `dense`/MoE dequant dispatch, loader quantize-at-load gated
`WICK_I8=1`. Gate: Paris logit + GREEDY32 stream. Projected i8+spec ~28-32
tok/s vs llama.cpp CPU 24.80.

```
cd zml && ./bazel.sh build @wick//examples:i8_probe --@zml//platforms:rocm=true
export LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune
./bazel-bin/external/wick+/examples/i8_probe
```

## 10. i8 integration — measured quality/speed tradeoff (sprint 10.7)

`QW{q:Tensor, s:?Tensor, red, rep}` weight leaves are implemented end-to-end:
`dense`/MoE dispatch dequantize in-graph, the loader quantizes at load
(`WICK_I8=1`), and param-tree reflection / arg-flattening / `uploadTree` handle
the `{q,s}` struct with no zml changes. `s=null` is the identity path, so the
f16 server and all **71/71 f32 parity tests are unchanged** (f16 selftest still
reproduces GREEDY32 bit-exact, 1001 buffers).

Quantization error of the routed gate experts (blk.0, vs the f16/q4_K weights),
relative RMS, measured host-side with gguf-py:

| granularity | rel RMS error |
|---|---|
| per-output-channel (reduce H=2048) | 1.21% |
| group-128 | 0.68% |
| group-64 | 0.49% |
| group-32 | 0.15% |

Percentile-clipping the per-channel scale makes it *worse* (the outliers carry
real energy); max-abs is already optimal per-channel.

Measured on coast-after-3 ROCm, France prompt, T=2 MTP spec, 32 tokens:

| config | tok/s | Paris logit | greedy stream |
|---|---|---|---|
| f16 (baseline) | 20.68 | 17.149 | GREEDY32 bit-exact |
| i8 per-channel experts+lm_head | 23.41 | 17.125 | diverges @tok 12, **wrong facts** (Italy→Berlin) |
| i8 group-64 experts+lm_head | 19.99 | 17.141 | correct capitals (25 tok), late argmax flip |
| i8 per-channel lm_head ONLY (final WICK_I8) | 20.64–20.79 | 17.156 | GREEDY32 bit-exact (speed-neutral, −0.5 GB) |
| i8 per-channel ALL dense proj (10.8b) | 21.38 warm | 17.203 | diverges @tok 12 (Italy vs Germany) — **FAIL** |

**Root cause of the tradeoff:** XLA fuses a *per-channel* scale broadcast into
the gemm operand load (the §9 probe), but *group-wise* scales need
`repeatInterleave` (reshape→broadcast→reshape), which **breaks dot-operand
fusion and materializes a full f16 copy**. For lm_head that temp is ~1 GB:
group-64 head=22 ms vs f16 ~5 ms; the MTP draft doubles (7.5→14.6 ms/cycle).
Group-64 per-cycle: draft 14.6, verify 77.6 (layers2 59.9), catchup 1.9 ms.
Per-channel fuses (fast) but 1.2% error flips discrete expert routing → factual
errors; group-wise preserves quality but the unfused dequant costs more than the
i8 traffic saves.

**10.8b — dense projections also fail.** Per-channel i8 on *all* dense
projections (attention/GDN/HC/shared/MTP, experts f16) fuses and is faster
(layers2 68.4–69.8 ms vs f16 72.7) but only reaches **21.38 tok/s warm** and
**fails the quality gate**: the greedy stream diverges at token 12 (Italy vs
Germany), the same argmax-flip failure as expert i8. Dense i8 buys ~0.7 tok/s
for broken facts — rejected.

**10.8c — group-32 via bmm-decomposition (i8_probe E/F).** A grouped dequant
can avoid `repeatInterleave`: split the reduction axis into scale groups and
run one bmm with the scale broadcast *inside* the operand
(`y = sum_G bmm(x_G, q_G*s_G)`). At lm_head shape this **fuses**:

| lm_head [1,2048]x[2048,248320] | ms/gemv |
|---|---|
| A f16xf16 | 6.35 |
| D per-channel i8 dequant+dot | 3.69 |
| E group-32 bmm-decomp | **3.43** |
| F group-32 repeatInterleave | 12.74 |

But end-to-end the trick does not generalize:

| config (WICK_I8, T=2 spec) | tok/s warm | layers2 ms | GREEDY32 |
|---|---|---|---|
| group-32 experts + dense | 12.19 | 124.6 | FAIL @tok24 (routing flip) |
| group-32 dense ONLY (experts f16) | 13.46 | 99.3 | **bit-exact PASS** |

The (expert,group) bmm is a batch of ~1024 tiny [1,32]x[32,1024] gemms —
slower than f16; mid-width dense gemms (out 2048–8192) also lose to f16.
Only lm_head-width (out 248320) bmm-decomp fuses profitably. Dense group-32
*does* preserve quality (0.15%-class error, bit-exact stream) — the quality
failure of per-channel i8 is granularity, not subset — but it is 35% slower.

**Conclusion:** on ZML/ROCm, i8 requantization of q4_K cannot buy speed with
quality preserved: per-channel fuses but flips greedy argmax (experts AND
dense, @tok12); group-32 preserves quality on dense but the dequant only fuses
at lm_head width, and is slower everywhere else. `WICK_I8` therefore means
**lm_head-only per-channel i8** (bit-exact, speed-neutral, −0.5 GB resident);
dense and expert weights stay f16 (`QW{s=null}` identity). The GREEDY32 gate is
full bit-exact in both modes. The speed target (llama.cpp CPU 24.8) needs a
non-quantization lever: cheaper verify (async layer chaining / launch-overhead
trimming), deeper MTP spec chain, or host-overhead reduction.


```
cd zml && ./bazel.sh build @wick//examples:qwen4_35b --@zml//platforms:rocm=true
export LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune
WICK_I8=1 WICK_SPEC=1 ./bazel-bin/external/wick+/examples/qwen4_35b   # lm_head-only i8
```

## 11. Async execution + PLE cache + depth-2 MTP — ~24 tok/s (sprint 10.8)

With quantization closed (§10), the remaining levers were host-side: launch
overhead, host gathers, and speculative depth. All three were measured; the
stack lands at **~24 tok/s** (24.69 / 23.38 across warm runs, host async-enqueue
jitter), bit-exact GREEDY32, T=2 MTP spec + lm_head i8 on ROCm gfx1151.

| stage | tok/s (warm) | per-cycle ms | GREEDY32 |
|---|---|---|---|
| f16 sync baseline (§10) | 20.68 | draft 7.5, verify 77.6, catchup 1.9 | bit-exact |
| + async layer chaining (5bc90d1) | 22.1 | verify layers2 enqueue ~17-20 + drain ~50 | bit-exact |
| + lm_head i8 in spec | 23.3 | head 6.35 -> 3.6 ms (also draft head) | bit-exact |
| + PLE row cache + gather/GPU overlap (632088f) | **24.69 / 23.38** | draft ~6, verify ~68-72, catchup ~2 | bit-exact |

**Async layer chaining.** `runner.run(..., .{.wait=false})` enqueues a layer exe
without a host sync; PJRT ROCm stream ordering makes chained device buffers
safe, and PJRT allocates fresh output buffers per execute, so old inputs are
only freed after the downstream `.wait=true` drain (the head). One sync point
per token/verify instead of 40. Empirically bit-exact across many runs;
verify enqueue drops to ~17-20 ms with the ~50 ms GPU drain overlapped.

**PLE row cache + overlap.** `gguf.PleCache` caches dequantized PLE table rows
([128]f16) keyed by row index — the n-gram hash revisits rows heavily within a
generation, so the IQ4_NL dequant cost amortizes to ~0. The host gather is
moved *inside* the layer loop at the PLE layer, overlapping with layer-0 GPU
work instead of serializing before it. Verify 72.4 -> 68.2 ms.

**Depth-2 MTP chain (`WICK_SPEC=2`, T=3 verify) — measured, rejected as fast
path.** `step2` was generalized to comptime `stepN(N)` (GDN/QSA/Ple return [N]
state snapshots; 54830c0), enabling a chained 2-draft MTP spec with 3-way
rollback and double catch-up. Bit-exact, but d2 acceptance is only **43%**
(the chained MTP draft is weak) -> 22.2 tok/s, a tie with T=2. Kept as infra;
T=2 remains the fast path.

**Defaults:** lm_head i8 is now default-on wherever speculation runs — the
server (always T=2) and `qwen4_35b` under `WICK_SPEC`. `WICK_I8=0` forces f16;
`WICK_I8=1` forces i8 even without spec. Quantize-at-load costs ~180 s vs ~95 s
f16, amortized over any real generation.

**Ceiling analysis.** Verify GPU drain ~50 ms is kernel-efficiency bound:
bandwidth floor ~36 ms for the 9.2 GB/token T=2 traffic (~62% efficiency).
Closing that gap is Sprint 12 work (native integer quantized compute +
fusion + whole-step capture), NOT a ceiling. The ~24 tok/s here was the
f16-dequant / unfused-launch stack straddling llama.cpp CPU tg32 24.80;
the Metal reference (same model) shows decode is launch/barrier-overhead
bound, addressable by fusion + graph capture. Superseded by Phase 12.

## 12. Server TTFT: C=8 chunked prefill + async spec chaining (sprint 10.9)

The decode stack (§11) was bench-only; the server still prefill'd prompts at
T=1 sync (~53-58 ms/tok) and ran its spec loop synchronously. Two changes,
both reusing proven pieces:

**Chunked prefill.** `q4.Model.{Gdn,Qsa,Ple}Prefill(C)` are `stepN(C)`-derived
exes returning only the FINAL state — prefill commits every token, so the
rollback snapshots spec decode needs would be dead output buffers (each
FullState snapshot is ~16 MB; N snapshots x 10 layers x C would be GBs).
`Engine.prefill` runs full C=8 chunks (one weight read per chunk, async layer
chaining, PLE gather for the whole chunk with the row cache) plus a T=1 tail;
MTP catch-up stays per-token via the existing `MtpCatchF` exe (token gi+1's
embedding + row gi of the chunk residual — identical semantics to T=1).
`prefillOne` also skips intermediate heads (logits unused before the last
token). `prefillT1` is kept as the reference path.

**Async spec chaining.** The §11 `wait=false` layer / single head-sync pattern
applied to the server's `specGenerate` (it had never been ported from the bench).

Measured on coast-after-3 ROCm, warm, lm_head i8 default-on:

| metric | before | after |
|---|---|---|
| TTFT, 128-token prompt | 6803 ms (53.1 ms/tok) | **2104 ms (16.4 ms/tok) = 3.0x** |
| decode (selftest GREEDY32) | 20.91 tok/s | **23.08 tok/s** |
| GREEDY32 stream | bit-exact | bit-exact |

Gates: 71/71 parity; GREEDY32 bit-exact; NEW equivalence gate — chunked vs T=1
prefill on a 20-token prompt (2 chunks + 4 tail) produce identical 16-token
greedy streams after reset; HTTP smoke test (18-token prompt = 2 chunks + tail)
returns a coherent answer with correct usage counts.

**Why C=8:** MoE expert traffic scales with C (each token routes its own top-8,
~2 GB/token), so the chunk cost is ~144 ms at C=8 (~65% of the bandwidth floor,
same kernel-efficiency regime as §11). C=16 would amortize dense weights further
but buy only ~30% more TTFT at double the compile-workspace risk. Batching the
MTP catch-up (~16 ms/chunk) via an `Mtp.stepN` is the remaining marginal lever.

## 13. Prefill parity sprint: grouped/deduped MoE prefill (sprint 10.10)

The C=8 chunked prefill (§12) still gathered each token's top-8 experts
independently (`step2`), so expert weight traffic scaled with C and prefill
plateaued at ~61 tok/s. The fix is **grouped dispatch**: sort tokens by expert,
scatter-add each token into a capacity-padded per-expert slot, run ONE batched
gate_up/down matmul per expert (each expert weight read **once** per chunk),
then gather + weighted-scatter back. `MoE.grouped(x, cap, cfg)` implements this
with a single-axis scatter-add (the untagged multi-axis `scatterSlices` path
miscomputes the update kind); overflow slots are dropped (cap=32 >> max tokens
per expert at C<=256).

**Correctness (single layer, grouped vs step2, same inputs):** GDN hyper
max|Δ| 4.5e-5, QSA 7.2e-5, recurrent S / KV state max|Δ| 0.0 — f16 gemm-order
noise only. An exclusive-prefix start offset (triangular matmul, `.LT`) is
required; `.GT` gives a suffix sum and silently mis-dispatches.

**Per-layer probe (warm, cap=32):** grouped C=128 -> 217 tok/s, C=256 ->
324 tok/s vs the step2 plateau of 165 tok/s. MoE-only grouped, 1 layer,
C=256 = 9.2 ms and **constant in C** — confirms weights-read-once.

**Server integration.** `PREFILL_C=256`, one grouped chunk tier
(`{Gdn,Qsa}PrefillG`) + T=1 tail. MTP state sync is **decoupled** from the
chunk loop: `prefillChunk`/`prefillOne` save f32 residual rows to `Engine.resid`,
and `catchupMtp` runs once after the prompt is committed — `MtpCatchN`
(CATCH_N=32, grouped MoE) batches plus a T=1 remainder, threading the MTP KV
state. `Model.EmbedRowsF` gives the plain [1,T,H] embed for the batch.

Measured on coast-after-3 ROCm, warm, lm_head i8 default-on:

| metric | before (§12) | after |
|---|---|---|
| TTFT, 256-token prompt | 11723 ms T=1 (21.8 tok/s) | **960 ms = 263 tok/s = 12.2x vs T=1** |
| prefill vs old C=8 baseline (61 tok/s) | 61 tok/s | **263 tok/s = 4.3x** |
| decode (selftest GREEDY32) | 23.08 tok/s | 22.0 tok/s (unchanged) |
| GREEDY32 stream | bit-exact | bit-exact |

Gates: GREEDY32 bit-exact; chunked == T=1 on a 300-token prompt (1 chunk + 44
tail + batched/remainder catch-up) produce identical 16-token greedy streams.

**Engineering note — stack.** The unrolled `stepN(256)` trace recurses past the
default 8 MB main-thread stack during MLIR emission (segfault in `emitMlir`).
PJRT/IO are thread-affine, so init cannot move to a big-stack thread (execution
then crashes on the main thread). Fix: raise `RLIMIT_STACK` to 64 MB at startup
so the main stack grows during compilation; everything stays on one thread.

**Bottleneck (f16-dequant stack; superseded by Sprint 12).** Per-chunk cost splits into a fixed ~390 ms
(72 GB f16 weight read -> ~281 ms bandwidth floor + overhead) and a marginal
~1.56 ms/tok from the **sequential delta-rule scan** (`GDN.stepN` unrolls C
recurrent steps). MoE weight-read floor is ~60 GB -> 236 ms, so C=256 with a
*parallel* scan has a theoretical ~1085 tok/s. The f16-dequant stack was bounded
by two format facts vs the Metal reference (~1005-1060 tok/s on M3 Max,
this model UD-Q4_K): (1) this box is ~256 GB/s vs M3 Max ~400 GB/s (1.56x); (2)
Wick was f16-resident (~72 GB) while Metal runs native Q4_K (~20 GB) with
dequant-in-kernel. **Superseded (Sprint 12): native quantized integer WMMA
kernels ARE the program — the no-kernel constraint is lifted; fork MLIR/fly
lowering if needed. This "out of scope" verdict is historical, not a limit.**

**The scan lever was tested and is NOT viable (10.11).** The chunked WY gated
delta rule was derived (gated→ungated via D=exp(cumsum g), v'=v/D, q'=q*D;
(I+tril(A,-1))W=diag(β)K, etc.), verified exact in numpy (1e-16) and in Zig vs
`stepN` (L=16 out/S maxdiff 0; L=256 S maxdiff 8e-6). Two implementations were
measured on a real GDN layer (warm):
* **Stable forward-substitution** over L: L=64 `stepN` 3.20 ms vs WY 7.47 ms =
  **0.43x (slower)** — the sequential small-vector solve costs more than the
  XLA-optimized unrolled recurrence.
* **Parallel nilpotent Neumann product** (I+N)⁻¹=(I−N)(I+N²)(I+N⁴)… (~10 batched
  matmuls, no sequential loop): L=64 1.57x, L=256 `stepN` 7.90 ms vs WY 6.44 ms =
  1.23x — but **numerically unstable in f32 on real activations**: with clustered
  trained keys the intermediate N^p reaches ~1.95e12 (p=32) before nilpotency,
  catastrophic cancellation/overflow → NaN → zero logits (server equivalence gate
  failed all-zeros; confirmed in a numpy f32 sim). Unusable without a stable
  blocked inverse.

So the unrolled `stepN` is both faster-than-the-stable-WY and stable; the scan is
only ~25% of prefill (30 GDN layers × 7.9 ms ≈ 237 ms of 960 ms), so even a free
scan buys ≤~25%. **The dominant prefill cost is the 72 GB f16 weight-read floor,
not the scan** — correcting the earlier hypothesis that the scan was THE lever.
The ~263-330 tok/s figure was the f16-dequant stack, NOT a hardware ceiling.
The Metal reference (same model) proves prefill ~1000 tok/s is compute-bound in
native-quant matmul, not bandwidth-walled. Sprint 12 pursues native integer
quantized compute + flash attention + fusion (target >=600 tok/s). The WY scan
code was reverted (f32-unstable Neumann form is a real numerical fact); the
lever is native quant compute, not scan parallelization. Grouped-MoE server stands.

## Takeaways

* **Correctness:** Wick's Qwen4 matches an independent torch implementation to
  f32 rounding (max|Δ| 6.7e-8) on shared weights — the architecture and AD are
  sound.
* **Trainable + LoRA:** the full architecture trains (param-tree reflection over
  slices/unions/optionals); a LoRA adapter on a frozen Qwen4 backbone overfits a
  toy task (loss 3.46 → 1e-5) with the base bit-identical throughout (§4).
* **Compiled prefill is fast:** on the same tiny graph Wick's compiled ZML CPU
  execution beats torch eager ~4.2×.
* **35B decode at the CPU-llama.cpp target:** Qwen4-35B-A3B (UD-Q4_K_M, f16
  resident) decodes at ~24 tok/s on ROCm gfx1151 with T=2 MTP speculation,
  async layer chaining, lm_head i8 and PLE row caching — bit-exact greedy,
  vs llama.cpp CPU tg32 24.80 (§11); the server adds grouped-MoE chunked prefill
  for 263 tok/s TTFT (12.2x vs T=1, 4.3x the old C=8 baseline, §13). The residual
  decode gap is ZML kernel efficiency; the prefill gap to native-Q4_K engines is
  f16-dequant compute + unfused launches + f16-resident dense — all Sprint 12 levers.
* **Decode gap closed:** the early prefill-only design (0.63 tok/s) was replaced
  by compiled per-layer decode with recurrent/KV state (§6) and then MTP
  speculation (§8, §11): 17.07 plain -> ~24 tok/s spec on the 35B model.
* **Production engines on this box:** llama.cpp Vulkan drives a standard 0.5B
  GGUF at ~12 k pp / 347 tg tok/s; inkspren's native gfx1151 IQ3 path drives the
  ~3B Inkling-2-Mini at ~1 k pp / 37 tg tok/s. Wick is not yet in this regime
  (tiny model, CPU, no cache) — these are reference points, not parity targets.

## 14. Pivot note (2026-12-12): the "forbidden kernel" framing is superseded

The user lifted the no-kernel-reimplementation constraint: the project is
end-to-end inference and custom kernels ARE wanted — in the ZML backend (Wick
declares quantized weights; ZML executes them). Every "forbidden / out of
scope" verdict in §10–13 is a historical record of the old constraint, not a
current limit. In particular the 72 GB f16 weight-read floor (§13 honest
ceiling) is now an addressable lever: ZML already ships quantization schemes
(nvfp4/mxfp8/mxfp4/fp8_*), `nn.Linear.forwardQuantized`, and a Triton DSL whose
MoE backend is marked available on ROCm. Sprint 11 (TODO/PLAN) pursues
quantized-resident weights (~20 GB) with ZML kernels; target >=600 tok/s
prefill (bandwidth parity) with the GREEDY32/quality gates intact.

## 15. Sprint 11.2 — quantization format decision (measured on real UD-Q4_K_M weights)

Requantization error measured on `blk.10.ffn_gate_exps.weight` [256,512,2048]
(Q4_K, dequantized to f32 via the llama.cpp formula; weights zero-centered,
std 0.0269). Requant simulated in numpy replicating ZML's exact algorithms
(`quantizeMxfp4`/`roundE2m1`, e4m3 round-to-nearest-even). Remote torch venv.

| format | bits/wt | rel RMS err | cos | bandwidth vs f16 | verdict |
|---|---|---|---|---|---|
| mxfp4 requant (e2m1+e8m0/32) | 4.25 | **11.8%** | 0.9930 | 3.4x | REJECTED |
| fp8_per_channel (e4m3) | 8 | 2.64% | 0.99965 | 2x | partial |
| fp8_block32 (e4m3) | 8.5 | 2.40% | 0.99971 | ~1.9x | partial |
| **affine-int4 (Q4_K pre-decoded)** | **5** | **0.068%** | **0.9999998** | **3.2x** | **CHOSEN** |

**Why mxfp4 fails:** e2m1's coarse non-uniform grid {0,.5,1,1.5,2,3,4,6} is
mismatched to near-Gaussian weights (most |w| small); the per-32 power-of-2
scale + loss of Q4_K's asymmetric min offset gives 11.8% rel error -> would flip
greedy argmax. Double-quantization (Q4_K->mxfp4) is fundamentally lossy here.

**Chosen: affine-int4.** Decode Q4_K's 6-bit sub-block scales/mins to f16 ON THE
HOST at load: per 32 elements store `q in [0,15]` (4-bit) + `scale=d*d_sub` (f16)
+ `min=min*m_sub` (f16). In-kernel dequant is the clean affine `w = q*scale - min`
(no 6-bit scale unpacking in the kernel). Round-trip vs f32 Q4_K: max 7.7e-4,
rel RMS 0.068% = f16 noise (matches Wick's current f16 residency). Storage
0.625 byte/wt -> ~22GB resident vs 72GB f16 = **3.2x weight-read bandwidth**.
Preserves the exact Q4_K quality the llama.cpp Metal ~1000 tok/s reference runs.

**Consequence:** a custom Triton dequant-in-kernel GEMM (affine-int4) is the
lever — NOT requantization to a ZML fp4/fp8 scheme. Feasibility of Triton
custom_call on gfx1151 already proven (11.1, triton_probe). Dense + MoE expert
gemms consume packed affine-int4; Wick declares, ZML executes.

## 16. Sprint 11.4 — custom affine-int4 Triton GEMM proven on gfx1151

`examples/q4k_gemm_probe.zig`: a hand-written Triton kernel (ZML `kernel.triton.Kernel`
DSL) computing `y[M,N] = x[M,K] @ dequant(W)[K,N]` where W is affine-int4
(packed 4-bit `q in [0,15]`, 2/byte along K + f16 `scale`/`min` per 32). In-kernel
dequant `w = q*scale - min` (nibble unpack via `b.join(q&15, q>>4)`, block-scale
broadcast), bf16 `b.dot` accumulate f32. Tiled BM=BN=BK=64, 2-D grid, K-loop with
carried pointers. Host quantizes a random W, computes the f32 reference, compares.

**Result (ROCm gfx1151): max_abs 0.02137, close_frac 1.0000 — PASS.** The custom
dequant-in-kernel GEMM compiles (TTIR custom_call) and executes correctly. This is
the bandwidth lever: weights read packed (~5 bits/wt) instead of f16.

**Gotcha (cost a GPU memory-fault hang):** passing M/N/K as runtime scalar-by-value
kernel args caused `HSA_STATUS_ERROR_MEMORY_FAULT` (PJRT then blocks forever on the
faulted queue, looking like a hang at ~0% CPU/GPU). Fix: make M/N/K **comptime
Config constants** (whole-tile probe, no masks). Also: packed bytes load as `.i8`
(sign-extended) — mask `.bitAnd(0xff)` before nibble extraction; each exe arg leaf
needs a DISTINCT spec tensor.

**Bandwidth benchmark (warm, 200 iters, ROCm gfx1151):**

| shape (M,N,K) | affine ms | affine GB/s | bf16 ms | bf16 GB/s | speedup |
|---|---|---|---|---|---|
| 64,2048,2048 (32 CTAs) | 0.230 | 11.4 | 0.382 | 22.0 | **1.66x** |
| 64,8192,2048 (128 CTAs) | 0.501 | 20.9 | 0.379 | 88.5 | 0.76x |

Honest read: the first-cut kernel (BM=BN=BK=64, num_warps=4, num_stages=2, no L2
swizzle / split-K) is correct and beats bf16 at the small underutilized shape
(both far below the 256 GB/s hardware peak — occupancy-bound). At the larger
shape XLA's tuned bf16 gemm reaches 88 GB/s and the naive kernel lags (dequant
overhead + untuned tiling). **The bandwidth lever is real but must be earned by
kernel tuning + decode (M=1) masking** — packed weights only win when the read
dominates and the kernel saturates.

**Tuning sweep (f16-throughout kernel + M-masking, ROCm gfx1151, warm 200 iters).**
Converted the whole kernel to f16 (x/w/dot/y f16, f32 acc) — cheaper dequant than
f32 and avoids the invalid f16->bf16 `arith.truncf` cast; correctness improved to
max_abs 0.0084, close_frac 1.0000. Added M-masking (`mask_m = offs_m < M`, masked
x-load / y-store) so the kernel handles decode M=1 and any M. Baseline is f16 XLA
gemm (same 2-byte width as bf16). Sweep at N=8192,K=2048:

| M | BM,BN,BK | warps,stages | affine ms | GB/s | f16 XLA ms | speedup |
|---|---|---|---|---|---|---|
| 64 | 64,64,128 | 8,3 | 0.375 | 28.0 | 0.382 | 1.02x |
| 32 | 16,64,128 | 4,3 | 0.303 | 34.6 | 0.357 | **1.18x** |
| 32 | 16,32,128 | 4,3 | 0.424 | 24.7 | 0.374 | 0.88x |
| 32 | 32,64,128 | 4,4 | 0.441 | 23.8 | 0.366 | 0.83x |
| 32 | 16,64,256 | 4,4 | 0.679 | 15.4 | 0.372 | 0.55x |
| 32 | 16,64,64  | 4,2 | 0.572 | 18.3 | 0.356 | 0.62x |
| 1  | 16,64,128 | 4,3 | 0.413 | 25.4 | 0.465 | 1.13x |

**Roofline read (honest).** Best config BM16/BN64/BK128/w4/s3 tops out ~35 GB/s
(M=32) — the dequant VALU chain (nibble unpack + per-group scale/min broadcast +
f16 mul/sub) competes with MFMA issue ports on RDNA3, capping throughput well
below the 256 GB/s peak. At M=64 both affine and XLA are compute-bound at the
*same* rate (1.02x): affine reads 3.2x fewer bytes in the same time, so no win
there. The lever pays only in the bandwidth regime (small M): M=32 ~1.2x, M=1
~1.13x (still occupancy/latency-bound at 25 GB/s, not saturating). Smaller BN/BK
or larger BK all hurt (dot efficiency / LDS pressure / loop overhead). **A full
3x decode win needs a dedicated bandwidth-saturating GEMV (row-per-CTA +
elementwise mul/reduce, no MFMA, split-K for occupancy) — the tiled dequant-GEMM
alone gives ~1.2x at MoE expert shapes (M=cap=32).** Committed probe shape:
M=32,N=8192,K=2048 (bandwidth regime). Next: 11.3 affine-int4 loader, then
integrate into grouped MoE / dense and measure end-to-end.

## 17. Sprint 11.3 — Q4_K -> affine-int4 loader verified on real weights

`src/gguf.zig:q4kAffine(raw, out_q, out_sc, out_mn)` converts Q4_K superblocks
straight to the kernel's affine-int4 layout. Q4_K is *natively* affine:
`w = (d*d_sub)*q - (min*m_sub)`, q in [0,15] per 32-group — the loader only
repacks nibbles (Q4_K pairs elements l and l+32 per byte; the kernel pairs
consecutive elements) and rounds the per-32 scale/min to f16. No requant grid
mismatch (unlike mxfp4, BENCH §15): the 4-bit codes are preserved exactly.

`examples/q4k_loader.zig` loads **all 48 Q4_K tensors** from both UD-Q4_K_M
shards (12,884,901,888 elements), reconstructs `w = q*f16(scale) - f16(min)` and
compares to the f32 Q4_K dequant:

- **worst rel RMS = 0.000692 < 0.001 criterion — PASS** (f16 scale/min rounding,
  matches the 11.2 numpy estimate 0.068%).
- resident bytes: **Q4_K raw 7.25 GB | affine-int4 8.05 GB | f16 25.77 GB**.
- **affine vs f16 compression = 3.20x** (0.625 vs 2.0 bytes/wt).

Honest note: affine-int4 (0.625 B/wt = 4-bit + 2xf16/32) is slightly *larger*
than Q4_K raw (0.5625 B/wt = 144/256) — the win is vs the **f16 residency** Wick
currently dequants to (25.77 GB for these tensors), not vs the on-disk Q4_K. The
Q4_K gate/up experts are the bulk of the MoE weights; down/dense (Q5_K/Q6_K/Q8_0)
need their own format decision before full-model residency drops to ~22 GB.
Exit-time SafeAllocator leak reports are the usual noise (File.header/infos).

## 18. Sprint 11.4 decode lever — bandwidth-saturating affine-int4 GEMV (2.2x)

The tiled dequant-GEMM (§16) tops out ~1.2x at M=1 because MFMA issue competes
with the dequant VALU and occupancy is low. `examples/q4k_gemv_probe.zig` is a
dedicated decode GEMV: y[N] = dequant(W)[N,K] @ x[K], row-per-CTA (each CTA owns
BN rows), dequant packed 4-bit then elementwise mul by x + reduce over K
(`b.sumOpts(axis=1)`) — NO MFMA, pure VALU + bandwidth, many CTAs over N.

Tuning sweep (N=8192,K=2048, warm 200 iters, vs f16 XLA gemm M=1):

| BN,BK | warps,stages | affine ms | GB/s | speedup |
|---|---|---|---|---|
| 32,128 | 4,3 | 0.296 | 35.5 | 1.56x |
| 16,128 | 4,3 | 0.308 | 34.0 | 1.50x |
| 32,256 | 4,3 | 0.242 | 43.3 | 1.95x |
| 16,256 | 4,4 | 0.224 | 46.8 | 2.04x |
| 16,512 | 4,3 | 0.211 | 49.7 | **2.19x** |
| 16,1024| 4,2 | 0.217 | 48.3 | 2.17x |
| 8,512  | 4,3 | 0.214 | 49.0 | 2.14x |

**Result: 2.17-2.19x vs f16 XLA at decode M=1, close_frac 1.0000.** Larger BK
(wider vectorized loads, fewer K-iterations) is the dominant lever; removing
MFMA competition + row-per-CTA occupancy lifts the tiled kernel's 1.13x to 2.2x.
Plateaus ~50 GB/s (vs 256 peak) — dequant VALU + reduce still cap throughput;
split-K / async-copy tuning is the path toward the full 3.2x bandwidth ratio.
Committed config BN16/BK512/w4/s3. This is the decode half of the quantization
lever; prefill (M=cap=32) uses the tiled GEMM (§16, ~1.2x).

## 19. Sprint 11.5 kernel — batched affine-int4 expert GEMM (grouped MoE)

`examples/q4k_moe_probe.zig`: the tiled dequant-GEMM (§16) extended with an
expert axis — 3-D grid (M-tile, N-tile, expert), each expert's packed weight
read once. Mirrors MoE.grouped gate_up bmm: y[E,M,N] = x[E,M,K] @ dequant(W)[E,K,N].
Expert base pointers offset by pid_e * stride (pointer arithmetic, not scalar
args). f16-throughout, M-masked, BM16/BN64/BK128/w4/s3.

Sweep (M=16, N=1024=2I, K=2048=H, warm 100 iters, vs f16 XLA bmm):

| E | affine ms | GB/s | f16 bmm ms | f16 GB/s | speedup |
|---|---|---|---|---|---|
| 32 | 0.649 | 64.7 | 0.993 | 135.2 | 1.53x |
| 128 | 1.577 | 106.4 | 3.619 | 148.4 | 2.29x |
| 256 | 3.206 | 104.7 | 5.480 | 195.9 | **1.71x** |

**Result: 1.71x at the real E=256 gate_up shape, close_frac 1.0000.** More
experts = more CTAs = better bandwidth saturation (E32 65 -> E128 106 GB/s).
At E=256 XLA's f16 bmm itself saturates (196 GB/s near the 256 peak), so the
affine kernel's ~105 GB/s dequant-VALU cap limits the win to 1.71x (vs 2.29x at
E128 where f16 only reached 148). BK256 hurts the dot kernel (LDS/register
pressure, unlike the GEMV §18). This is the gate_up half of the MoE expert
traffic; down experts are Q5_K/Q6_K (need their own loader). Committed E=256.

## 20. Sprint 11.5 integration — affine MoE gate_up consumed by Wick (real weights)

`src/affine.zig:batched(M,N,K,E,x,q,sc,mn)` lifts the proven batched expert GEMM
(§19) into a reusable Wick Tensor op (ZML Triton custom_call in the trace).
`examples/q4k_moe_layer.zig` loads real blk.8 gate/up experts (Q4_K; blk.0 is Q6_K
in UD-Q4_K_M), packs via gguf.q4kAffine + concat along I -> [E,2I,H] (the GGUF
[E,I,H] layout matches the kernel [E,N,K] with K=H last — no transpose), and runs
wick.affine.batched through wick.jit, comparing to the f16 bmm path:

- **parity affine vs f16: max_abs 0.00244, rel_RMS 0.000895** (< 0.001, 11.2 tol).
- **gate_up 1-layer (E256, cap32): affine 4.119 ms vs f16 5.752 ms = 1.40x.**

The custom ZML quantized MoE path is now consumed by Wick on real weights. cap=32
(M=32) is nearer the compute roofline knee than the M=16 probe (§19, 1.71x), so
the bandwidth win is 1.40x. Down experts (Q5_K/Q6_K) still f16; full MoE.grouped
swap + decode path are the remaining integration.

## 21. Sprint 11.8 kernel R&D — integer-WMMA (inkspren PR#2) measured verdict

> **SUPERSEDED by §25**: this measured a naive Triton strawman. The REAL
> hand-scheduled inkspren HIP kernel beats affine-f16 (1.56x M16 / 1.15x M32)
> with FMA contraction. The per-group-correction analysis below still holds;
> the "i8 does not win" conclusion does not.

User chose option (b) further kernel R&D and pointed at
https://github.com/orual/inkspren/pull/2 (gfx1151 Strix Halo support, native
gfx11 WMMA). Read the code: `gpu_compat.h` (gfx11 replicated-fragment WMMA
primitives), `routed_q4.hip` (Q4_K MoE gate/up), `routed_q8.h` (Q8 activation
quantizer). The technique: quantize activations to int8 per group-of-32 (scale
`d` + integer sum `qsum`), unpack Q4 nibbles to u8 with shift/and only (no
per-element float dequant), i8xi8->i32 WMMA dot per 32-group, then apply the
affine min analytically in the f32 accumulator: `y += dx*(sc*dot - mn*qsum)`.

Ported to ZML Triton on gfx1151 (`examples/q4k_moe_i8.zig`, `i8_dot_probe.zig`).
**i8 WMMA is real and correct here**: the AMD backend (`AccelerateAMDMatmul.cpp`)
lists `{i8,i8,i32}` as a cost-0 WMMA candidate, RDNA3 -> wmmaVersion=1. Measured
isolation (E256/M16/N1024/K2048, weight-read GB/s at 0.625 B/wt unless noted):

| variant | ms/iter | GB/s |
|---|---|---|
| pure i8 dot, BK=128, unpacked i8 (1 B/wt), no correction | 4.08 | 131.5 (1 B/wt) |
| packed nibbles, per-32-group dots, NO affine correction | 5.47 | 61.3 |
| packed nibbles, per-32-group dots, WITH affine correction | 9.33 | 36.0 |
| **affine-f16 dequant + BK=128 f16 dot (existing §19/20)** | 3.63 | 92.6 |
| XLA f16 bmm (2 B/wt) | 5.48 | 195.9 |

i8 kernel parity vs Q8-dequant f32 ref: close_frac 1.0000, rel_RMS 0.000210;
Q8 activation noise vs true f32 ref: rel_RMS 0.003806.

**VERDICT: the integer-WMMA path does NOT beat the affine-f16 path for Q4_K
gate_up at MoE shapes — it is ~2.6x SLOWER.** Two compounding structural reasons:
1. Q4_K's per-32 scales force per-32-group K=32 dots (4 small dots per BK=128
   tile) which utilize WMMA worse than the affine-f16 path's single BK=128 f16
   dot. Even with NO correction the packed per-group i8 structure is 61 GB/s vs
   affine-f16's 92.6.
2. The affine min requires a per-group f32 correction (~5 ops/output/group,
   `dx*(sc*dot-mn*qsum)`), which is VALU-bound and adds ~71% time (5.47->9.33ms).
   The i8 dot itself is nearly free (131 GB/s raw); the correction dominates.

The affine-f16 path wins precisely because it folds the per-group scales into a
cheap per-weight packed-f16 dequant (1 instr/wt) and then does ONE big dot; the
i8 path keeps weights integral to use i8-WMMA, which forces the costly per-group
correction. inkspren PR#2 is a *support* PR (gfx12->gfx11 port), not a speed claim;
its hand-scheduled HIP + LDS staging may hide the correction VALU better than
Triton, but the structural per-group cost remains. **The ~105 GB/s affine ceiling
is confirmed from a second angle; i8-WMMA does not break it without quality loss.**
The one regime i8-WMMA genuinely wins is raw i8 GEMM (131 GB/s, 1.34x vs XLA f16
in time) — applicable only to weights already stored as symmetric int8 with
coarse/per-channel scales (not our per-32 affine Q4_K/Q5_K/Q6_K).






## 22. Full MoE expert block on real weights — affine gate_up end-to-end (11.9)

User challenge: "have you actually tried the q4 model weights on anything?" —
honest answer at the time: affine ran ONE projection (gate_up) on random
activations, never the full expert path, never generation. Extended
`examples/q4k_moe_layer.zig` to the FULL expert block on real blk.8 weights:
gate_up (affine-int4 vs f16) -> silu*mul -> down (Q5_K dequant f16, identical
in both paths). Tolerance gate rel_RMS < 0.01 replaces bit-exact for the
quantized path (quant noise accumulates over layers; argmax flips are expected,
not bugs).

| stage | rel_RMS affine vs f16 | max_abs |
|---|---|---|
| gate_up only | 0.000895 | 0.00244 |
| full block (gate_up+silu*mul+down) | 0.001294 | 0.00073 |

Timing (E256, cap32, H2048, I512): gate_up affine 3.935ms vs f16 5.694ms
(1.45x); full block affine 7.670ms vs f16 9.040ms (1.18x — the f16 down
projection is shared by both paths and dilutes the gate_up win). Error grows
~1.4x through the nonlinearity+down but stays 8x under the gate. PASS.


## 23. Full-model Q4-resident grouped MoE — affine prefill end-to-end (11.9)

The honest answer to "have you actually tried the q4 model weights on
anything?": until now, no — affine ran one projection on random activations.
Now the REAL Q4_K weights (affine-int4 repack, 0.625 B/wt) run the full
grouped-MoE prefill path of the 35B model end-to-end.

Integration (gated, WICK_AFFINE=1; default off = byte-identical):
- MoE gains gu_q/gu_sc/gu_mn ?Tensor leaves; grouped traces affine.batched
  when set, else the f16 QW bmm. bmmNd returns the ACTIVATION dtype (f32 in
  the server) — the affine f16 output is converted to match (a dtype-assert
  panic in route-weight math was the bug this convention fixed).
- Loader packs affine per layer ONLY when both gate/up are Q4_K: blk.8-39
  (32 layers) + MTP nextn; blk.0-7 Q6_K stay f16 (mixed quant handled).
- Exes are compiled once per layer TYPE and reused across layers, so the
  affine leaves change the signature: decode exes keep the null-gu spec and
  decodeBufs() strips affine leaves at those call sites (step/step2 never
  read them); grouped prefill gets affine variants (pcga/pcqa, compiled with
  layers[8]/layers[11]) selected per layer by gu_q != null.
- +8.05GB affine residency alongside f16 (decode still f16-resident).

Selftest gates (coast-after-3, gfx1151):
- GREEDY32 France: BIT-EXACT (5-tok prompt is T=1 only — affine never traced).
- 300-token prompt, 16-token generation: affine chunked stream == f16 T=1
  stream, 16/16 token match (tolerance gate >=75%; bit-exact is the wrong
  gate for a quantized path — quant noise can flip greedy argmax).
- TTFT 256 tokens: affine chunked 925 ms (276 tok/s) vs f16 967 ms (265
  tok/s) = 1.05x. Modest: gate_up is only part of prefill traffic (down
  experts/dense/attn still f16) and the affine kernel achieves ~105 GB/s vs
  XLA f16 ~196 GB/s — the 3.2x byte reduction is partly spent on lower
  achieved bandwidth (BENCH §18/21 ceiling).
- CPU 71/71 tests pass; default (affine off) selftest re-verified.


## 24. Diverse-prompt quality gate — bit-parity IS too stringent (11.9 cont.)

The 300-token France gate is a repetitive attractor (16/16 match). A diverse
288-token factual paragraph stresses routing and exposes the real behavior:

| path | first token | top logit | continuation |
|---|---|---|---|
| f16 T=1 (exact) | 561 " The" | 16.5781 | " The Industrial Revolution began in Britain..." |
| f16 GROUPED | 561 " The" | 15.7109 | " The Sahara Desert is the largest hot desert..." |
| affine GROUPED (run A) | 70859 " Electricity" | 15.6563 | " Electricity flows through conductors such as copper..." |
| affine GROUPED (run B) | 561 " The" | 15.6484 | (coherent) |

Two distinct, expected effects — neither is a bug:
1. **Capacity-drop**: grouped drops overflow assignments even in pure f16, so
   f16-grouped vs f16-T1 top logit differs by 0.87 (15.71 vs 16.58). Grouped is
   an approximation independent of quantization.
2. **Near-tie argmax flip**: affine-grouped vs f16-grouped top logit agrees to
   ~0.05-0.06 (15.65 vs 15.71), but the top-2 tokens (561/70859) are a near-tie
   and the argmax flips run-to-run from quant noise + f32 accumulation order.
   Both continuations are coherent.

**Correct affine quality gate = top-logit closeness to f16-GROUPED (< 0.5), NOT
token identity and NOT vs T1.** Implemented in the selftest (WICK_AFFINE branch,
ref 15.7109 measured from default mode). This is the concrete answer to "your
bit-parity test is probably too stringent": it is — for a quantized path the
gate must be logit-closeness + coherence, since greedy argmax flips on near-ties
are expected, not errors. All gates green: GREEDY32 bit-exact, France 16/16,
diverse logit-closeness, TTFT 925 ms (276 tok/s).

## 25. The REAL inkspren integer-WMMA kernel on gfx1151 — §21 verdict CORRECTED (11.10)

§21 measured a naive Triton port and declared i8-WMMA 2.6x slower. That verdict
was wrong about the technique: it measured the strawman, not inkspren's
hand-scheduled HIP kernel (PR#2, merge `0c3db63`, GPL-3.0 — sources fetched at
runtime by `bench/inkspren_q4/fetch_and_run.sh`, never vendored). Built the
ACTUAL `routed_q4.hip` + `gpu_compat.h` gfx11 WMMA plumbing verbatim in a
standalone hipcc harness; only `decode_common.h` model constants patched
(E 2304->2048, FF 1152->512, NEXP 128->256). Real blk.8 Q4_K gate/up weights
(302 MB, raw gguf bytes interleaved [expert][gate rows; up rows]), Q8
activations, device-side counting-sort routing, fused silu(g)*u epilogue
(beta=1e6 tanh softcap -> identity, lbeta=0).

**Two environment bugs found and resolved (cost most of the session):**
1. System `/opt/rocm-7.1.1` libhsa SEGFAULTS at first queue creation on gfx1151
   (even a 10-line hipMalloc+memset program): kernel KFD and ROCm hsakmt
   disagree on the gfx1151 VGPR file size (0x60000 vs 0x40000 fallback),
   CREATE_QUEUE returns EINVAL, ROCr derefs a half-built ScratchInfo. ZML's
   bazel ROCm (`+rocm_packages+libzml_rocm/sandbox/lib`) carries the fix — run
   standalone HIP with `LD_LIBRARY_PATH` pointing there. This is why ZML always
   worked while raw hipcc binaries died.
2. inkspren's `gu_lo/gu_hi` is an OFFSET relative to the `weights` kernel arg,
   not an absolute address (`expert = weights + base`). Passing the device
   pointer in both double-adds it -> HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION.

**ISA (their methodology: inspect before benchmarking):** k_q4_route_matrix =
104 VGPRs, 5120 B LDS, **0 spills** (strawman Triton spilled). quantize = 17
VGPRs. plan = 10 VGPRs / 4 KiB LDS.

**Parity (T=1024, 32 tok/expert, uniform routing, 512 tiles, 0 sparse):**
kernel vs numpy Q8-dequant f32 ref: **rel_RMS 0.000022**, max_abs 0.0054.
vs true-f32-x ref: 0.007518 — ALL of it Q8 activation quantization noise
(identical with/without FMA contraction). The integer kernel is numerically
exact; i8-WMMA + analytic affine-min correction loses nothing.

**Speed (matrix kernel, 20 iters, event-timed; uniq-W = 302 MB raw Q4_K):**

| shape | inkspren HIP i8 (ffp=off) | inkspren HIP i8 (ffp=fast) | affine-f16 Triton | XLA f16 bmm |
|---|---|---|---|---|
| M16/expert (T=512, 256 tiles) | 3.70 ms (81.5 GB/s) | **2.33 ms (129.6 GB/s)** | 3.63 ms (92.6) | 5.48 ms (196) |
| M32/expert (T=1024, 512 tiles) | 6.36 ms (47.5) | **3.41 ms (88.6)** | 3.935 ms (85.3) | 5.69 ms (118) |

grid_y sweep 16..1024: <=15% spread (not DRAM-bound; MALL dedups the 2nd tile
of each expert at M32: 604 MB actual / 3.41 ms = 177 GB/s actual).

**CORRECTED VERDICT: integer-WMMA BEATS affine-f16 on our shapes — 1.56x at
M16, 1.15x at M32 — with FMA contraction (`-ffp-contract=fast`; inkspren ships
`off` for cross-vendor bit-parity, which costs them ~1.6x on the VALU-bound
per-group correction).** Plus two structural wins the table understates:
(a) silu*mul is FUSED into the gate_up epilogue (our affine path pays a separate
[E,CAP,2I] round-trip for it); (b) weights are RAW Q4_K gguf bytes at 0.5625
B/wt — no affine repack (0.625 B/wt), 10% less residency, zero loader work.
§21's structural analysis was half right: the per-group affine correction IS
the dominant VALU cost, but hand-scheduling (LDS-staged Q8 activations,
per-lane dword weight fragments, immediate FMA correction into ONE f32 acc,
__launch_bounds__, 0 spills) hides it almost entirely. The strawman's remaining
sins: recomputed qsum via cross-lane reduction per group (64 reductions/tile)
and sdiv for nibble unpack.

**Triton re-port with the fixes (precomputed xsum i32 input + shrui unpack,
examples/q4k_moe_i8.zig): 9.33 -> 5.09 ms (1.83x), parity unchanged (rel_RMS
0.000210), correction now ~free (no-corr 5.40 vs corr 5.09). But the per-group
K=32 dot structure still caps at ~66 GB/s (BN128/warps8 worse: 5.63). Triton
cannot express inkspren's schedule; the HIP kernel is 2.2x faster than the best
Triton i8 variant. Integration must be the HIP kernel itself (XLA custom-call
target, `__gpu$xla.gpu.triton`-style registration in the ROCm backend), not
another Triton iteration.**

Reproduce: `bench/inkspren_q4/fetch_and_run.sh [T] [grid_y] [iters]`.

**Integration path FOUND (zml commit b04431d): ZML's fly DSL already carries
integer WMMA end-to-end.** FlyDSL's gfx11.wmma atom supports i8xi8->i32 with
signA/signB/clamp (lib/Dialect/FlyROCDL/GFX11/MmaAtom.cpp -> rocdl.wmma_i32_
16x16x16_iu8), and the `__gpu$xla.gpu.fly` custom call compiles+launches it —
NO XLA C++ work needed. Added `MmaFlavor.gfx11_wmma_i8` (dsl/fly/builder.zig) +
IR emit test + exact-parity GPU test (64x64x16 i8, all 4096 outputs exact).
Also fixed a real Strix Halo bug: `rocm.ComputeCapability` lacked gfx1151, so
computeCapability returned null and mmaFlavor fell back to cdna3_mfma on our
RDNA3.5 chip — which also caused the pre-existing fly vector-add rocm test
failure (found 0). zml/core suite now 212 passed / 0 failed on gfx1151.
11.11 = write the Q4_K MoE kernel in fly (LDS-staged Q8 + per-group i8 MMA +
immediate FMA affine-min correction + fused silu*mul), not XLA backend work.



## 26. Fly integer-WMMA Q4_K gate_up — kernel built, tuned, integrated (11.11)

The 11.11 kernel is written in ZML's **fly DSL** (`src/i8wmma.zig`, probe
`examples/q4k_moe_fly.zig`) — no XLA C++, no GPL code. Two kernels:
`quantize` (Q8 per-32: amax/127, round-half-away, group sum) and `gateUp`
(i8xi8->i32 gfx11 WMMA + analytic affine-min correction, optional fused
silu(gate)*up). Weights are the SAME affine-int4 pack as §22 (q[E,2I,H/2]
nibbles + f16 sc/mn), so `WICK_I8WMMA=1` reuses the `WICK_AFFINE` loader path.

**Speed diagnosis journey (M16/expert, E256/I512/K2048; rel_RMS vs Q8 ref
0.000210 throughout):**

| variant | ms | note |
|---|---|---|
| naive per-group loop | 10.6 | 30 GB/s; unpipelined scattered weight loads |
| + split gate/up acc passes | 10.1 | register pressure NOT the bottleneck |
| + ILP unroll-4 | 4.9 | 68 GB/s — load pipelining was the bottleneck |
| + ILP unroll-8 | 3.75 | 89.5 GB/s = affine parity (first form) |
| + ILP unroll-16 | 6.9 | spills, worse |
| inkspren-style restructure | 3.45 | 97 GB/s best absolute (see clock caveat) |

**Inkspren-style restructure (021db4b):** A=weights (M=channel), B=activations
(N=token); activations LDS-staged once per 256-K block by all 128 threads
(xq layout [gl][ks][tok][16B] = conflict-free b128 lane reads; xd/xs
alongside), each xq fragment feeds BOTH gate and up WMMA; plane-split weight
loads (lanes 0-15/16-31 read complementary 4B halves, joined by
`gpu.shuffle xor 16` — fly `Value.shuffleXor`); nibble unpack stays in the i8
domain; correction needs ONE dx/qsum per lane (its own token) + 32 scale
shuffles/group (`gpu.shuffle idx`, i32 offsets required).

**Clock caveat:** the GPU idles at **609 MHz sclk** between short probe runs;
§25's 2.33 ms was a boosted-clock measurement. Re-measured back-to-back at
equal (idle) clocks: **fly 4.4-4.5 ms vs inkspren HIP 4.8-4.9 ms vs affine-f16
3.5-3.7 ms** — the fly kernel now MATCHES/BEATS the inkspren reference;
affine-f16 still leads ~1.2x (Triton stages weights through LDS with coalesced
loads + num_stages pipelining; our weight loads stay per-lane scattered).
Use the fly/affine RATIO, not absolute ms, across runs.

**Dead ends measured:** LDS staging WITHOUT ILP (12.5 ms, barrier exposed);
waves_per_eu=4 (8.2 ms, forced VGPR cap spills); per-block vectorized scale
loads (4.2 ms, 32 f16 live across the unrolled body spills); unroll-4 with
staging (5.7 ms); unroll-16 with 16-group staging (10 KB LDS, 256 threads)
STILL spills (11.2 ms). fastmath neutral. Raw `ds_bpermute_b32` inline asm
returned identity (operand lowering issue) — `gpu.shuffle` is the supported
cross-lane path. GU_UNROLL=8 / 128 threads / 8-group staging is the sweet spot.

**Model integration (08d4461, `WICK_I8WMMA=1`):** gguf Loader.affine also set
by WICK_I8WMMA; MoE.grouped emits quantize+gateUp(fuse=true) -> [E,cap,I]
already activated (the XLA silu*mul pass disappears); same gu_q/gu_sc/gu_mn
?Tensor leaves and pcga/pcqa exe variants as §23 (decode exes untouched,
decodeBufs strips gu_*). Server selftest gates extended to WICK_I8WMMA.

**Full-model selftest, real UD-Q4_K_M weights, ALL GREEN:**
- GREEDY32 bit-exact; decode 21.87 tok/s (unchanged)
- France 300-tok chunked stream == f16 T=1: **16/16**
- diverse 288-tok top logit **15.4219** vs f16-grouped ref 15.7109 (Δ0.289 < 0.5;
  i8wmma Q8 noise slightly larger than affine's Δ0.05, still in gate)
- **TTFT 256 tok: 944 ms = 271 tok/s** (affine 925 ms / 276, f16 967 ms / 263)
- wick unit tests 71/71

Net TTFT ~ affine parity: the fused epilogue saves the XLA silu*mul pass,
offsetting the kernel's ~1.2x gate_up gap vs affine-f16. Next levers:
coalesced weight LDS staging (close the gap), down-expert Q5_K integer path
(down is ~half the MoE weight traffic and still f16-dequanted), decode path.

Reproduce: `cd zml && ./bazel.sh build @wick//examples:q4k_moe_fly
--@zml//platforms:rocm=true && LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib
ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune
./bazel-bin/external/wick+/examples/q4k_moe_fly`; full gates:
`WICK_SELFTEST=1 WICK_I8WMMA=1 ./bazel-bin/external/wick+/examples/qwen4_server`.


## 27. Down-expert affine-int5 Q5_K path (11.12)

Q5_K is natively affine 5-bit: w = d*q - min with q in [0,31] (low nibble
from qs, high bit from qh). Unlike Q4_K there is no nibble packing — the
down projection packs to **byte codes** [E,H,I] i8 + f16 sc/mn [E,H,I/32],
and GGUF per-expert down is already [H,I] row-major so **no transpose** is
needed (gate/up required the [E,2I,H] interleave). `gguf.q5kAffine` +
`affPackOne5` pack it; `affine.batched5` is the byte-code variant of
`batched` (identical Triton f16-dequant GEMM BM16/BN64/BK128, just no
nibble unpack). `MoE.grouped` uses it when `dn_q` is set, removing the
537 MB/layer f16 down materialization from prefill.

**Quant layout is NON-uniform** (corrects the earlier "down Q5_K all
layers" note): gate/up is IQ4_XS on blk.0-7, Q4_K on blk.8-31, Q5_K on
blk.32-39; down is Q5_K on blk.0-31+40 but **Q6_K on blk.32-39**. Affine
packing only triggers for Q4_K gate/up and Q5_K down, so three (gu,dn)
combos exist: (null,set) blk.0-7, (set,set) blk.8-31, (null,null)
blk.32-39. Grouped prefill now selects among **three** exe variants
(pcg/pcq, pcga/pcqa, pcgb/pcqb) by (gu_q != null, dn_q != null). Decode
exes use the f16 expert path only, so `decodeSpec`/`decodeBufs` strip
**both** gu_* and dn_* to keep the signature uniform across layers (the
first attempt kept dn_* and panicked at blk.32 where dn is null).

Also fixed an align panic: `uploadTree` frees slice bytes as `[]u8`, so
`affPackOne`/`affPackOne5` must return u8-owned sc/mn (not `sliceAsBytes`
of an f16 alloc); the per-expert gu packs are now freed after interleave
(was a ~13 GB host leak across 40 layers).

**Full-model selftest, ALL GREEN in BOTH affine modes:**

| mode | GREEDY32 | France | diverse logit (ref 15.7109) | TTFT 256 |
|------|----------|--------|------------------------------|----------|
| WICK_I8WMMA=1 | bit-exact | 16/16 | 15.6953 (Δ0.016) | **923 ms = 277 tok/s** |
| WICK_AFFINE=1 | bit-exact | 16/16 | 15.5938 (Δ0.117) | **894 ms = 286 tok/s** |

Down affine5 buys ~2-3% TTFT (i8wmma 944->923, affine 925->894): down is
~half the MoE weight traffic but MoE is only ~30% of prefill. Default mode
byte-identical (gu/dn null, pcgb skipped). 72/72 unit tests (new
q5kAffine-vs-dequantRange synthetic-block test). wick e6147a5.

Next levers (11.12 remainder): coalesced weight LDS staging in
i8wmma.gateUp (close the ~1.2x affine gap — affine now leads i8wmma on
TTFT), decode-path quantized experts, dense affine gemm integration (11.4),
>=600 tok/s prefill decision (11.6).

## 28. Sprint 12.1 — coalesced weight LDS staging in the fly integer-WMMA Q4_K kernel

The structural gap in `i8wmma.gateUp` was `weightFrag`: each lane loaded its
weight nibbles **per-lane from global**, strided by channel (plane-split 4B
dword + `shuffleXor(16)` join). Replaced with **cooperative coalesced staging**:
per 256-K block all 128 threads load the 128-channel x 128B packed-weight tile
from global with consecutive threads on consecutive 16B (along K within a
channel row), store transposed to LDS `[g][ks][chan][8B]`, then each lane reads
its WMMA A-fragment conflict-free (lanes 0..15 consecutive channels -> 32
distinct banks; lanes 16..31 broadcast). No cross-lane shuffle for weights.

**Bank-conflict fix:** the naive `[g][ks][chan(128)]` layout has group stride
512 dwords = 0 mod 32 -> 8-way store conflict (8 threads, same channel, different
groups alias). Padding the channel dim to **129** breaks the aliasing.

**Measured (examples/q4k_moe_fly, E256/M16/I512/K2048, gfx1151, ratios vs
affine-f16 in the same process; GPU clock idles 609MHz so ratios are the honest
metric, absolute ms drifts):**

| variant | fly/affine | fused/affine | rel_RMS vs Q8 | spills |
|---|---|---|---|---|
| baseline per-lane global weightFrag | 0.75x | 0.89x | 2.1e-4 | 0 |
| **LDS staging, chan pad 129 (KEPT)** | **0.87x** | **0.93x** | **2.1e-4** | **0** |
| LDS + scale/min staged to LDS | 0.80x | 0.86x | 2.1e-4 | 0 |
| LDS chunked 4-group (occupancy 2->4/CU) | 0.63x | 0.65x | 2.1e-4 | 0 |
| LDS + scale vector preload | 0.72x | 0.75x | 2.1e-4 | 0 |
| LDS + `setFastMath(true)` | 0.66x | 0.73x | 2.1e-4 | 0 |

`scratch_memory_size = 0` in the XLA dump confirms **0 VGPR spills**. Correctness
unchanged throughout (close_frac 1.0, rel_RMS 2.1e-4 < 1e-3).

**Finding (honest):** coalesced LDS staging lifts the fly Q4_K affine kernel
0.75x -> 0.87x (fused 0.93x) — parity-class with affine-f16, NOT a compute beat
at M=16. The **affine min-correction is the wall**: 32 cross-lane shuffles +
~112 f32 ops per group (sc/mn for gate+up applied to 8 acc elements each) vs 32
WMMA. The f16-dequant path fuses scale/min into the MMA operand load and avoids
this. Occupancy chunking, scale-LDS, scale-preload and fastmath all REGRESS
(extra barriers / register pressure). The inkspren **HIP** reference (BENCH §25)
hits 1.56x with `-ffp-contract=fast` + a tighter schedule — fly-MLIR codegen does
not match that schedule; the gap is codegen, not algorithm.

**Consequence for the sprint:** the integer compute BEAT lives in the
**symmetric Q8_0** path (dense attn/ssm/shared/hc, 37% of prefill per the Metal
profile): no min, no qsum -> correction is just `dx*sc*idot` (~4x cheaper), and
weights stay packed i8 (1 B/wt) + f16 scale. The Q4_K affine gate_up integer
kernel is kept for **packed residency** (0.625 B/wt vs 2 B/wt f16 = 3.2x less
weight memory, the 72GB->~22GB lever) and decode bandwidth, where it is
bandwidth-bound and wins. 12.1 reusable staging infrastructure lands here;
the symmetric GEMM + beat follows in 12.3.

**Symmetric Q8_0 GEMM — the integer compute BEAT (12.1 reusable-dense deliverable).**
`i8wmma.gemmSym` (single dense [M,K]x[N,K], Q8_0 symmetric i8 codes + f16
per-group scale) reuses the coalesced LDS staging with the **symmetric epilogue
`y = dx*sc*idot`** — no min, no qsum, 8 shuffles/group (vs 32) and ~24 f32 ops
(vs ~112). Probe `examples/q8_gemm_probe` (M16/N2048/K2048, gfx1151):

| path | ms/iter | rel_RMS vs Q8 | close_frac |
|---|---|---|---|
| **sym i8-WMMA (gemmSym)** | **0.20-0.22** | **2.08e-4** | **1.0** |
| f16-dequant XLA gemm | 0.27-0.30 | — | — |

**sym integer vs f16-dequant = 1.33-1.41x** (stable across runs). **M-masking**
added (clamp masked activation rows + guarded epilogue stores, grid.y=ceil(M/16)):
verified at M=20 (non-multiple of 16) close_frac 1.0 / rel_RMS 2.07e-4, so the
kernel handles arbitrary prefill token counts (M=B*T) and the T=1 tail. This is the
native-integer-compute-through-MLIR beat the pivot demands: weights stay packed
i8 (1 B/wt + 0.0625 B/wt scale = 1.0625 vs 2 B/wt f16), compute is i8xi8->i32
WMMA, and the cheap symmetric correction beats the f16-dequant path. Covers the
**dense Q8_0 weights (attn/ssm/shared/hc = 37% of prefill** per the Metal
profile). 12.3 integrates gemmSym into the model dense layers + measures
residency drop + logit-closeness gate.

## 29. Sprint 12.3 — native Q8_0 packed loading + integer dense GEMM on REAL weights

`gguf.q80Pack(raw, out_q, out_sc)`: lossless extract of Q8_0 blocks (f16 scale @0,
32 i8 codes @2, 34 B/block) — no dequant, no requant. Keeps GGUF `[out,in]`
row-major = gemmSym `[N,K]` layout (NO transpose; group-of-32 along in=K).
`Loader.q80packed(name,in,out)` emits `q[out,in] i8 + sc[out,in/32] f16`.

**q8_dense_probe (real UD-Q4_K_M shards, gfx1151):**
- Lossless: ALL **413 Q8_0 2D dense tensors, 2,259,943,424 elements**, worst
  rel RMS vs f32 dequant = **0.0** (exact codes + exact f16 scale bits).
- Real-weight GEMM, `blk.0.attn_qkv_gate` **N=12288 K=2048, M=16** (the dominant
  dense weight: 30 GDN layers x 12288x2048):

| path | ms (M16) | rel_RMS vs Q8 ref | close_frac |
|---|---|---|---|
| **gemmSym i8-WMMA (packed Q8_0)** | **0.317-0.321** | **2.07e-4** | **1.0** |
| f16-dequant XLA gemm | 0.961-0.987 | — | — |

**= 3.0-3.1x on the real dominant dense weight** (bigger than the 1.33-1.41x
synthetic N2048/K2048 beat: larger N amortizes the quantize prologue + better
grid occupancy; f16 path pays dequant of 25M weights per call). Shallow K=256
(output_hc_up N8192) is 0.96x — quantize prologue dominates; keep f16 there or
fold into 12.5 fusion. Q8_0 dense inventory: attn_qkv_gate (2048,12288) x30,
attn_q (2048,8192) x10, attn_k/v (2048,512) x10, attn_output/ssm_out (4096,2048)
x40, ssm_beta_alpha (2048,64) x30, shexp gate/up (2048,512) + down (512,2048) x40,
hc up (256,8192) x80, hc down_inject (8192,260) x80 (N=260 not %64 — stays f16
or pad), output.weight (2048,248320) = lm_head (already i8 path).



## 30. Sprint 12.3 — WICK_I8DENSE end-to-end: model integration, gates, HONEST baseline

`Loader.t2part` gate (`WICK_I8DENSE=1`, rows%64==0, in>=512, in%256==0, Q8_0):
`q80packedPart` packs the raw block range losslessly -> `QW{.q=i8[rows,in],
.s=null, .sym=.{.sc=f16[rows,in/32]}}`. **331 sym dense weights, residency
85.77 GB vs 87.24 GB f16 (-1.47 GB)**. Excluded: beta_alpha (N32), hc inject
(N260), shallow K256 hc/output up, router, lm_head (already i8).

`dense()` dispatches `QW.sym` -> `denseSym`: **M<=8 exact-dequant gemvSym**
(split-K KS=clamp(4096/N,1,16) doubled while K%(ks*2*128)==0; partials
[KS,M,N] f32 reduced by XLA sumAxis(0), fixed order) — NO activation
quantization; **M>8 quantize+gemmSym** (affine-style tolerance gates).
**f32-native in/out: zero f32<->f16 convert dispatches per dense gemm.**

**Selftest gates (WICK_SELFTEST=1 WICK_I8WMMA=1 WICK_I8DENSE=1): ALL GREEN.**
GREEDY32 bit-exact ✓, France 16/16 ✓, diverse top logit 15.8516 vs f16-grouped
ref 15.7109 (Δ0.14 < 0.5) ✓. 72 tests pass.

**GREEDY32 flip root cause (run1):** Q8 activation-quant noise at M=1 flips
near-tie argmax (Rome→Madrid 2-token skip, greedy chaos). Fix: exact-dequant
gemvSym for M<=8 restored bit-exactness. Large-M prefill keeps Q8 gemmSym.

**HONEST end-to-end vs back-to-back baseline (SAME binary, gate OFF,
/tmp/wick_baseline_selftest.log):**

| metric | f16 baseline | WICK_I8DENSE | ratio |
|---|---|---|---|
| decode tok/s | **22.59** | 18.19 | **0.81x** |
| TTFT 256 chunked | **916 ms** | 1021 ms | +11% |
| residency | 87.24 GB | 85.77 GB | -1.47 GB |
| gemvSym M1 vs f16-resident (probe) | 0.51 ms | 0.364-0.377 ms | **1.35-1.42x** |
| gemmSym M16 vs f16-resident (probe) | 0.50 ms | 0.31-0.33 ms | **1.6x** |

**Per-gemm beats are REAL; end-to-end is dispatch-overhead-bound.** ~320 dense
gemms/token; split-K adds a sumAxis reduce dispatch per small-N dense, and the
standalone dispatch floor is ~0.2 ms (small N=512: ALL paths ~0.20-0.21 ms).
The compute savings (~1% of TTFT) cannot pay for extra dispatches. Decode
progression: gemmSym-M1 9.36 (FAIL gate) -> gemvSym v2 14.22 -> split-K+f32-
native v3 18.19. **12.5 fusion/whole-step capture is the lever that realizes
the per-gemm wins** (kill per-gemm dispatch count, not per-gemm ms).

**XLA does NOT fuse group-of-32 repeatInterleave dequant** ([in,out] i8+sc ->
0.98 ms = 0.51x REGRESSION vs f16-resident; materializes f16). BENCH §9
per-channel fusion does not generalize to group-32. Custom kernels required.
## 31. Sprint 12.4 — FLASH ATTENTION for QSA (fly f16-WMMA, online softmax)

`src/flash.zig` `flash.attn(hd, B, heads, kv, N, L, q, k, v, pos)` — ONE kernel
for decode (N=1), spec (N=2), MTP catchup (N=32), chunked prefill stepN (N=256).

**Key structural insight:** indexer_budget=2048 >= MAXLEN=512, so the indexer
selection mask is EXACTLY causal (all complete groups + tail selected). Query
t attends keys j <= pos+t over the FINAL KV cache == per-token causal
snapshots. This kills, per QSA layer: the indexer-membership expansion
([B,1,S=2051,L=512] cmp+convert+sum PER TOKEN in stepN — ~10 GB of i32
traffic at C=256), the repeatInterleave of the full KV cache to 16 heads
(~20 GB f16 traffic at C=256), and the materialized S=QK^T + softmax.

**Kernel:** 128 threads/4 waves, CTA = (head, 16-query tile), f16 WMMA
16x16x16 (f32 acc). Q staged once [16][258] f16 LDS; per 16-key block: K/V
cooperative staging (V transposed [d][k] stride-18 for conflict-free B-frags),
QK^T split-hd across waves (4 k-steps each) + LDS cross-wave S reduce,
redundant online softmax per wave (shuffle-xor row max/sum over lane16),
P f16 -> P·V split-d (4 WMMA tiles/wave, O acc 32 f32/lane). Causal mask
inline (j <= pos+t). **Split-K over key blocks (grid.z, KS up to 8) for small
N** (decode: 16 CTAs -> 128); partials (O UNNORMALIZED, m, l) merged by XLA
max/exp/mul/sum in fixed order — deterministic, fully-masked slices
contribute exact zeros (no 0/0). LDS ~30 KB, 3 barriers/block.

**flash_probe (synthetic QSA shapes, gfx1151, vs XLA materialized path):**

| case | flash ms | XLA ms | speedup | rel_RMS | max|Δ| |
|---|---|---|---|---|---|
| N=1 L=512 (decode) | 0.213 | 0.209-0.216 | ~1.0x (dispatch floor) | 1.58e-4 | 5e-6 |
| N=2 L=512 (spec) | 0.211-0.214 | 0.305-0.325 | **1.45-1.52x** | 1.58e-4 | 5e-6 |
| N=32 L=512 (MTP) | 0.225-0.244 | 0.376-0.378 | **1.55-1.67x** | 1.54e-4 | 7e-6 |
| N=256 L=512 (prefill) | 0.563-0.584 | 0.855-0.875 | **1.50-1.52x** | 1.44e-4 | 7e-6 |

Parity = f16 noise class (P rounded to f16 for the PV WMMA; inputs f16).
NOTE: the XLA reference here is ONE fused attention — in the model the flash
kernel replaces N per-token attention chains + mask expansion, so the
end-to-end win is much larger than the probe ratio.

Integration: QSA.forward/step/stepN behind **WICK_FLASH=1** (trace-time gate;
requires budget >= KV length, comptime-true for this deployment). pos scalar
reshaped to [1] (fly needs a memref, not a scalar ptr). 72 tests pass.
**Server selftest (WICK_SELFTEST=1 WICK_I8WMMA=1 WICK_FLASH=1, f16 dense):**
GREEDY32 bit-exact ✓ (both runs), France 16/16 ✓, diverse Δ0.117/0.172 < 0.5 ✓.
**TTFT 256 chunked: 737-742 ms vs 916 ms baseline = 1.24x (-19%)** — stable
across runs. Decode: 17.13 / 20.53 tok/s across two identical runs vs 22.59
baseline — the 32-token burst has NO warmup and GPU clock ramps during it
(±20% run-to-run variance measured); flash decode is ~neutral (N=1 probe is
parity at the dispatch floor; the KS=8 merge adds ~8 small dispatches/layer
that offset the attention savings). T=1 prefill: 46.1 vs 47.6 ms/tok (~parity).
**Decode lever remains 12.5 whole-step capture** (per-layer exe launches
dominate: ~50 runner.run/token). 72 tests pass; odd-L (272) probe case passes.

**Combined gate (WICK_SELFTEST=1 WICK_I8WMMA=1 WICK_I8DENSE=1 WICK_FLASH=1):**
GREEDY32 bit-exact ✓, France affine ≥75% ✓, diverse i8wmma-chunked logit 15.8906
vs f16-grouped ref 15.7109 → Δ0.18 < 0.5 ✓ (the 0.64 printed is vs f16-T1, a
different informational reference). TTFT 256 chunked 869 ms (3.4 ms/tok);
T=1 56.5 ms/tok = 16.7x. Decode 16.86 tok/s (clock-ramp variance band).
Confirms i8dense+flash interaction is clean: f32 activations into the flash
kernel's .to(.f16) path reproduce GREEDY32 exactly. All three levers compose.

## 32. Sprint 12.5 — whole-step decode capture (correct; perf investigation)

**Infrastructure landed (gated WICK_WHOLESTEP=1, default off):**
- `Model.VerifyAll2(cfg, ple_at)`: ALL 40 layers + PLE + head + the two MTP
  h_prev rows in ONE exe. Per-layer weights are separate inputs (~1100 buffers);
  recurrent/KV state threaded through the trace; returns logits[2,V], row0/row1,
  and both rollback snapshots st1/st2. `DraftAll`/`CatchAll` fold embed+RoPE into
  the MTP draft/catch. `specGenerateWS` = 3 launches/iteration vs ~50.
- **Heap-stable Engine + runners (robustness fix, all paths):** init now
  heap-allocates the Engine (`!*Engine`) and creates every runner pointing at the
  Engine's own exe fields. Previously runners pointed at init-local exe copies
  (dangling); the huge whole-step compile reused those stack slots and corrupted
  num_partitions (0xAAAAAAAA) in the per-layer/prefill runners. Heap storage
  eliminates the whole bug class. Also fixed: union output arrays (st1s/st2s)
  must have their tags initialized before results.fill (it reads the tag to pick
  the payload); a fn argument tensor id may appear only once (pos_a/pos_b need
  distinct specs).

**Correctness: FULL selftest GREEN** — GREEDY32 bit-exact, France chunked==T1
bit-exact (300-tok prompt), diverse passed. The fused verify reproduces the
per-layer math exactly.

**HONEST PERF: decode 11.64 tok/s vs 22.59 baseline (~0.5x — SLOWER).** TTFT 967ms
(~baseline). The per-layer path already hides host launch overhead behind GPU
execution via async chaining (wait=false), so collapsing launches does not help;
the single giant exe is slower per iteration (fresh 2x85MB state alloc per call
without donation + constrained cross-layer fusion). Whole-step capture is NOT
the decode lever for Wick as-is. Next: donation (reuseBuffer st2<-st) to remove
the alloc, and XLA-dump profiling of the giant exe vs per-layer kernel counts;
if still slower, the real decode bottleneck is GPU compute (MoE expert
gather/dequant + M=2 gemms) -> 12.2/12.6 integer MoE + dispatch reuse.



## 33. Sprint 12.5 decode profiling — integer MoE decode tested, phase breakdown (WICK_PROF)

**Integer MoE decode (WICK_MOEINT).** Decode MoE.step/step2 read the packed
affine experts in-kernel via idx-indexed kernels (no f16 gather, no dequant
dispatch): first tiled `batchedIdx/batched5Idx` (64af7f4), then the BENCH §18
row-per-CTA GEMV shape `gemvIdx/gemv5Idx` (56e2305, no MFMA, BN16/BK512).
Selftest gates GREEN both times (GREEDY32 bit-exact, France 16/16, diverse
Δ<0.5, TTFT 861-864ms). **Warmed 256-token A/B (essay prompt, 3 reqs, same
binary gates): f16-expert baseline 17.80 tok/s; MOEINT tiled 15.54 (0.87x);
MOEINT gemv 16.55 (0.93x).** Correct but NOT a win: XLA's gather+bmm over the
16 expert matrices is already efficient; the Triton dequant-GEMV path is
slower end-to-end despite 3x less weight bytes.

**Phase timers (WICK_PROF=1, specGenerate, 32-iter cumulative averages, ms
per iteration; ~1.8 tokens accepted/iter):**

| config | draft | verify | (ple I/O) | commit | total |
|---|---|---|---|---|---|
| baseline (f16 MoE) | 6.0 | 86.2 | 4.2 | 1.6 | 93.8 |
| MOEINT gemv | 7.1 | 92.6 | 4.4 | 2.7 | 102.4 |
| WICK_NOMOE (profiling hook, MoE skipped) | 5.7 | 66.1 | 3.7 | 0.5 | 72.3 |

**MoE cost = 86.2 - 66.1 = 20.1 ms/verify (23%).** The f16 gather+bmm moves
its ~11.5 GB/verify far faster than the naive 256 GB/s model predicts; the
integer path's ceiling is therefore ~20 ms, and the Triton gemv lands at
~26.5 ms. **The dominant decode cost is the 66 ms non-MoE verify: ~1400 GPU
kernels/verify (~35/layer) at ~47 µs/kernel — dispatch-bound, not
bandwidth-bound.** The lever is kernel-COUNT reduction (epilogue fusion into
fly matmul stores; in-kernel cross-KS reduction to delete the split-K
sumAxis dispatches), not capture (§32) and not integer experts (this
section). pleEmbed host file I/O is 4.2 ms/iter (4%) — secondary.

**Profiling tooling notes.** rocprofv3 launch-mode panics pre-load
("start index N > end N-1", no stack); `--attach` needs the WICK_PTRACE=1
PR_SET_PTRACER_ANY hook under yama ptrace_scope=1, and even then collects
nothing on already-initialized HSA. Host phase timers (WICK_PROF) +
WICK_NOMOE ablation are the working profiling path on this stack.

## 34. Sprint 12.6 — MoE dispatch scan kernel + BM32 down tile (TTFT 843->826ms)

Three sub-items, all in the grouped-prefill dispatch path:

1. **ID-map reuse gate<->up**: already satisfied — `flat_idx` (expert*cap+slot)
   is computed once and drives both the scatter into [E,cap,H] and the gather
   back; i8wmma.gateUp fuses gate+up into one kernel. No change needed.
2. **Bitmap/popcount-style stable rank**: `affine.expertStarts` — one fly scan
   kernel (grid E=256, BA=1024 chunks, masked compare+reduce over the sorted
   assignment ids) computes starts[e] = #{a: se[a] < e}. Replaces the
   onehot[A,E] compare + sumAxis + triangular[E,E] bmm chain (~6 dispatches,
   ~2MB f32 intermediates at A=2048). Exact integer math (A < 2^24 so the old
   f32 path was exact too — bit-identical starts).
3. **Idle-lane packing in K=512 Q5_K down**: `affine.batched5` BM 16->32.
   cap=32 now fits one M-tile: each down weight tile is read ONCE instead of
   twice (the second BM16 tile was mostly padding — mean occupancy 8/32).
   Masked ceil-div grid keeps it correct for any cap.

**Measured (canonical gate WICK_I8WMMA=1 WICK_I8DENSE=1 WICK_FLASH=1, same-day
back-to-back selftests):** TTFT 256-token chunked prefill **843ms -> 826ms
(1.02x, -17ms)**. Quality gates GREEN: GREEDY32 bit-exact, France 16/16,
diverse top-logit 15.7109 == f16-grouped ref (delta 0.0). The win is modest
because prefill is bandwidth-bound (§10.11): the dispatch savings (~6
kernels/layer) and halved down-weight traffic (partly L2-absorbed before)
are incremental, not structural. Commit 99efdbc.

## 35. Sprint 12.5 PLE prefetch + Sprint 12 close-out (honest target status)

**PLE n-gram table prefetch (8b66d44).** pleEmbed gathers ~128 random 72-byte
IQ4_NL rows/iter from the 11GB PLE table; cold preads cost ~4ms/iter host time.
`Engine.plePrefetch` issues `POSIX_FADV_WILLNEED` on the table range AFTER
compilation (an upload-time hint is evicted by compile-time host memory
pressure; post-compile there is ~34GB headroom so the readahead sticks).
Bit-identical. Canonical selftest GREEN (GREEDY32 bit-exact, France 16/16,
diverse<0.5, TTFT 825ms). Warmed greedy decode: ple host time **0.05ms/iter**,
**17.75 tok/s — end-to-end NEUTRAL** vs 17.80 baseline: warmed greedy repeats
cache the rows anyway, and ple I/O partly overlaps the async draft tail. The
prefetch removes a host I/O stall for cold/diverse workloads; it is not a
tok/s lever for the warmed greedy bench.

### Sprint 12 lever ledger (all measured, canonical gate I8WMMA+I8DENSE+FLASH)

| lever | result | verdict |
|---|---|---|
| 12.1 integer-WMMA Q4_K gate_up (LDS staging) | parity M=16, packed residency | kept (residency) |
| 12.2 MoE.grouped integer (i8wmma gateUp + batched5 down) | TTFT 869 vs 894ms | kept (+3%) |
| 12.3 integer dense Q8_0 (gemvSym/gemmSym) | per-gemm 1.35-1.6x, residency -1.47GB; e2e decode 0.81x | kept (residency); decode dispatch-bound |
| 12.4 flash attention (fly f16-WMMA online softmax) | TTFT 1.24x, probe 1.45-1.71x | kept (+24% prefill) |
| 12.5 whole-step capture (3 exes) | decode 0.5x; XLA fusion 1696>1400 | NOT VIABLE (§32) |
| 12.5 integer MoE decode (gemvIdx/gemv5Idx) | warmed 0.87x/0.93x | NOT VIABLE (§33) |
| 12.5 PLE table prefetch | ple host 4.2->0.05ms; e2e neutral | kept (cold I/O) |
| 12.6 dispatch scan kernel + BM32 down tile | TTFT 843->826ms (1.02x) | kept (+2%) |

### Final measured state (this sprint, same-day back-to-back)

- **Prefill:** TTFT 256-token chunked **825ms ~= 310 tok/s** (T=1 unchunked
  14.4s = 17.5x slower). Target >=600 tok/s: **NOT MET** (~0.52x of target).
- **Decode (warmed 256-token essay, 3 reqs):** **17.75 tok/s**. Target >=40
  tok/s: **NOT MET** (~0.44x of target).
- **Quality (all intact):** GREEDY32 bit-exact, France 16/16, diverse top-logit
  within 0.5 of f16-grouped ref 15.7109, **72/72 unit tests pass**.

### Why the targets are not met (measured root cause)

Decode is **GPU-dispatch-bound**, not compute- or bandwidth-bound: WICK_PROF +
WICK_NOMOE ablation give non-MoE verify **66.1ms = ~1400 GPU kernels at
~47us/kernel** (77% of iter), MoE only 20.1ms (23%). Async chaining already
hides HOST launch overhead; collapsing runner.run into a whole-step graph
makes XLA fusion WORSE (1696 fusions in the giant exe vs ~1400 per-layer sum),
so capture is 0.5x. Integer MoE can't win because f16 gather+bmm is already
efficient and MoE is the minority cost. The prefill is bandwidth-bound
(§10.11): native-quant compute parity + dispatch trims give incremental gains,
not the 2x needed for 600 tok/s on a 256GB/s part (bandwidth-scaled parity
~640 assumes the Metal reference's 400GB/s bus).

**Remaining structural lever (open-ended, not attempted this sprint):** a
hand-fused decoder-layer megakernel that owns norm+rope+recurrence/attention
+MoE+residual in ONE launch per layer (cutting ~35 kernels/layer to ~1), or
in-kernel cross-KS reduction in gemvSym (deletes ~200 split-K sumAxis
dispatches/verify, ~7ms ceiling) — the latter risks GREEDY32 bit-exactness
(f32 reduce-order vs XLA sumAxis) and needs release/acquire ordering across
CTAs. CONCRETE BLOCKER (verified): fly's only atomic is `ptrAtomicAdd` lowered
to `llvm.atomicrmw add .monotonic syncscope(workgroup|agent)` — monotonic,
NO acquire/release and NO global fence exposed. The deterministic last-CTA
reduce requires release (partial writer) + acquire (reducer) ordering or it
races on stale partials; doing it safely means forking fly to add acq_rel
atomics + a system fence, then re-verifying the gfx1151 memory model AND
GREEDY32 bit-exactness — for a ~2-7ms ceiling that still leaves decode far
below 40 tok/s. Both remaining levers are open-ended kernel-engineering
projects; the bounded sprint levers are exhausted and documented above.
**SUPERSEDED by Sprint 12.8 (§36): the megakernel is being written, not blocked.**

## §36 Sprint 12.8 — hand-fused decoder-layer megakernel + native Q8_0 (IN PROGRESS)

User directive: "you must write hand-fused decoder-layer megakernel", "STOP
DEQUANTING… implement q4… abandon f16." The §35 "blocker" framing is rejected:
fly's monotonic-only atomics rule out cross-CTA producer/consumer spins, but the
megakernel is built as a set of dependent fused launches (no grid sync needed),
each collapsing many XLA dispatches into ONE fly kernel with the SAME f32 math.

**Native quantization (lossless, no dequant, no requant):** the GGUF stores
mix_up (hc_*_up [256,8192]), ssm b/a (ssm_beta_alpha [2048,64]), and inject_w
(hc_*_down_inject rows 256..260) as **Q8_0 (type=8)**. The 12.3 loader left them
f16-dequantized behind guards (`in>=512`, `rows%64==0`). 12.8 relaxes the guards
and packs them natively (i8 codes + f16 group-of-32 scales, straight from the
GGUF blocks — bit-identical storage, zero quantization error):
- mix_up: K=256 now native (gemvSym decode KSPLIT=1 / gemmSym prefill). Was f16.
- ssm b/a (N=32), inject_w (N=4): new `i8wmma.gemvSymSmall` — single-CTA 128-thread
  exact-dequant GEMV (N channels x 128/N K-splits, LDS left-fold). decode M=1
  native; prefill/MTP dequantizes the tiny weight to f16 (negligible).
- inject_w field ?Tensor -> ?QW; loader t2partTQW packs it.

**Fused fly kernels (src/fused.zig), each ONE launch replacing many dispatches:**
- `gdnProj` (WICK_FUSED=1): concat Q8_0 in_proj_qkv+in_proj_z codes, exact f32
  dequant dot (KSPLIT=1 ⇒ bit-identical to gemvSym), fused depthwise-conv(K4)+SiLU
  epilogue + new_conv state. Replaces ~8 dispatches/GDN-layer. **GATES GREEN:
  GREEDY32 bit-exact, France 16/16, diverse<0.5, TTFT 826ms.**
- `gdnRec` (WICK_FUSED2=1): delta-rule recurrence (decay→kv_mem→delta→S update→
  ot) + gated RMSNorm, one CTA/head (grid 32, 128 threads=dv cols), q/k in LDS,
  sequential dk + LDS-tree RMS. Replaces ~14 dispatches/GDN-layer. **GATES GREEN:
  GREEDY32 bit-exact** (reordered f32 reductions preserve greedy equivalence —
  the recurrence is non-expansive, fresh rounding ~1e-7). Caught+fixed a real
  decay-ordering bug via Astra review (kv_mem must use DECAYED S).
- `hcNorm`/`hcMix` (WICK_FUSED3=1): hyper-connection group-RMSNorm (4 CTAs) and
  sigmoid(mix_up)*normed branch-sum (64 feature-tile CTAs). 80x/token leverage.
- `hcDown` (WICK_FUSED4=1): mix_down virtual split-K-in-CTA (32 CTAs, 8ch x 16
  splits, gemvSym-identical partials) + LDS left-fold + scale(1/4) + SiLU.

**Method:** Astra (openai/gpt-6.3-astra via OpenRouter, max_tokens=16000) reviews
each kernel before/after wiring (AGENTS.md protocol). It caught the gdnRec decay
bug and gave the mix_down packed-staging index math. Quality gates bisect per
kernel via independent env flags. Decode is dispatch-bound (~1400 kernels/verify
@ ~47us); each fused launch removes dispatches without changing the math.

**Status (VERIFIED GREEN, committed cded747):** full canonical selftest with all
four fused flags + I8WMMA/I8DENSE/FLASH: GREEDY32 bit-exact (16.81 tok/s selftest
stream), France/affine 16/16, diverse top-logit 15.7891 vs f16-grouped ref 15.7109
(Δ0.078<0.5), TTFT-256 chunked 837ms (~306 tok/s), clean exit. The fly
pointer-offset bug class (`.add(x)` on a pointer = coerceArith panic, must be
`.addOffset(x)`) was scrubbed across hcDown/hcMix/gemvSymSmall (AGENTS.md trap).
Targets (prefill>=600, decode>=40) NOT yet met — megakernel extension ongoing.

## 37. Sprint 12.9 — PREFILL priority: inkspren gfx1151 kernel port

User pivot: PREFILL speed is the priority (>=600 tok/s; Wick ~306). User pointed
to **inkspren** (remote `~/src/inkspren`, built gfx1151) — its prefill kernels are
the reference. inkspren hits **3574-3904 tok/s prefill on gfx1201** (9070 XT,
640GB/s; docs/rocm-optimization-notes.md); llama.cpp-qwen4 (same box/model) hits
749-967 tok/s with `-ub 2048`.

**Key finding — dense GEMM token tiling.** inkspren `k_mv_q8_wmma`
(crates/inkspren-gpu/src/kernels/q8_wmma.hip) tiles **64 channels x 64 tokens per
128-thread CTA** (NT=4 token tiles of 16), LDS-staged prequantized activations
(36B/32-group, 9-dword bank-conflict-free padding) + raw Q8_0 int8 WMMA (zero
weight dequant) + multi-segment single launch. Wick `gemmSym` tiles **64x16** —
at PREFILL_C=256 (M=256) grid.y=16, so every dense GEMM re-reads its weights
**16x** from global vs inkspren's **4x**. The §36 "bandwidth-bound" framing
under-counted this re-read traffic.

**Ported:** `i8wmma.gemmSymW` (WICK_GEMM_W=1, M>=64) — 64ch x 64tok CTAs, weights
staged to LDS once per 8-group iter and reused across 4 token tiles (4x less
global weight traffic). Per-element accumulation order identical to gemmSym ⇒
bit-exact. LDS ~35KB (1 CTA/CU) vs inkspren's deliberate 9.2KB (12 waves/SIMD,
Wave 2 note: 47KB→9.2KB was a big occupancy win) — refine if occupancy-bound.

**inkspren recipe backlog (measured wins on their part):** counted expert dispatch
(device counting sort, busy experts count>=8 → Q8 WMMA, sparse tails → vector);
shared quantized activation buffer gate/up/down; multi-segment single launch;
whole-step HIP graphs; INT8 WMMA attention S=K*Q^T; `#pragma unroll 1` outer K
loop (icache); address_space(1) global ptrs (kill flat_load). Next: gemmW A/B
TTFT, PREFILL_C 256→512, rocprofv3 prefill timeline to rank levers.




## 38. Sprint 12.9 landed — persistent GDN prefill recurrence + padded tail (ee5a370)

**Two prefill levers verified green** (WICK_FUSED5=1 + all fused gates;
GREEDY32 bit-exact, affine 16/16 on the 300-token prompt which exercises the
padded tail, diverse top-logit 15.8203 vs 15.7109 f16-grouped ref, Δ0.109<0.5):

**1. gdnRecPrefill (WICK_FUSED5) — the GDN state-traffic lever.**
stepN's 256-step unrolled recurrence flowed the 2MiB S[1,32,128,128] f32 tensor
through GLOBAL memory every token (~30GiB/chunk state traffic, Astra's #1
hypothesis). `fused.gdnRecPrefill` is ONE launch for all C tokens: grid NV=32
heads x 128 threads (one DV column/thread), S[DK,DV] carried in REGISTERS
(fly splat(DK) loop-carried through openFor), k/q staged in LDS, per-token math
identical to gdnRec (decay -> kv_mem -> delta -> rank-1 update -> ot -> gated
RMSNorm LDS tree). S read once, written once. `GatedDeltaNet.prefillN` batches
proj+conv+l2norm+beta/decay and returns only the FINAL state.
**TTFT 256: 837 -> 672-678ms; PREFILL_BENCH 256: 308.8 -> 383.4 tok/s (+24%).**

**2. Padded tail (P0) — the tail-cliff fix.**
Before: any prompt not a multiple of 256 ran its tail as T=1 prefillOne steps
(~62ms/tok): 510 tok = 256-chunk + 254 steps = **16.5s (30.6 tok/s, 10x
collapse)**. Now: tail>13 runs as ONE padded C=256 chunk with runtime n_valid
(crossover ~830/62≈13; below that T=1 stays cheaper). State-neutral padding:
- GDN: identity transition for pad tokens (decay=1, beta=0 applied AFTER
  parameterization — softplus(0)≠0, sigmoid(0)=0.5); S bit-exact preserved.
- GDN/PLE conv state: dynSlice1d at n_valid (new tensor.dynSlice1d, zml Slice.dyn).
- QSA: indexer kgr/psum updates select-masked (pad must not corrupt compressed
  key groups); pad KV rows are dirty but causally masked for valid queries and
  overwritten by decode at pos_val (design B).
- MoE grouped: pad assignments sort LAST within each expert (key=2*eidx+is_pad,
  stable argsort) so they never consume capacity slots, and vf zeroes their
  dispatch/combine. nv==N => key=2*eidx => identical order (bit-exact).
- PLE: pleEmbed called with the valid range only, emb zero-padded to C rows.
- Server: hist/resid/pos_val advance by n_valid; RowDyn selects last VALID row
  for the head; MTP catch-up consumes valid resid rows unchanged.
**PREFILL_BENCH 510: 16533.6ms (30.8 tok/s) -> **1295.5ms = 393.7 tok/s (12.8x)**; 256 = 677.5ms = 377.9 tok/s.**

**Neutral: gemmSymW (WICK_GEMM_W).** inkspren 64ch x 64tok tile port: v1 35KB
LDS 977ms (slower), v2 GU=4 17.5KB LDS 866ms (neutral vs 837). Dense weight
re-read is NOT the prefill bottleneck. Kept env-gated as documented-neutral.

**Next levers (383 -> 600 needs another ~36% wall reduction):** per-layer host
timing (WICK_PREFILL_PROF) to rank GDN-rec vs QSA-stepN vs dense vs HC; QSA
stepN is still a 256-step unrolled writeRow+indexer loop (10 layers); chunkwise
(blockwise delta-rule) GDN with WMMA if the persistent recurrence still
dominates; HC 8192-wide f32 residual fusion gaps (Astra #3).

## 39. Sprint 12.10 diagnosis — where the 625ms chunk actually goes (1a26194)

**Tooling landed:** `WICK_PREFILL_PROF=1` (per-layer host timers in
prefillChunk, serialized wait=true), `WICK_NOREC=1` (skip gdnRecPrefill,
timing-only ablation), `examples/gemm_time_probe.zig` (exact-shape
quantize/gemmSym/gemmSymW, 50 synced reps, us + TOPS).

**Compact q/k (speed-neutral, kept):** prefillN drops repeatTile — q l2norm
on nk=16 heads, gdnRecPrefill takes NK (qbase=h%NK). Gates green (GREEDY32
bit-exact, affine 16/16, diverse 15.4766 Δ0.234, TTFT 679ms). Less memory,
same wall — like gemmSymW, the GDN GEMM path is not traffic-bound on q/k.

**PF_PROF steady-state 256-chunk (~625ms serialized):**
GDN ~14ms/layer x30 = 425ms (68%); QSA ~20ms/layer x10 = 200ms (32%).

**NOREC ablation:** GDN 14 -> 11ms/layer (recurrence only ~3ms/layer, ~95ms
total; chunk 677 -> 654ms, only 23ms end-to-end — serialized != additive).
**The persistent recurrence is CHEAP; the GDN projection path ~11ms/layer
dominates.** (Astra caveat: the 11ms includes MoE/HC/residuals, not just
projections.)

**GEMM probe (M256, exact GDN shapes):**
| shape | quantize | gemmSym | gemmSymW |
|---|---|---|---|
| qkv N8192 K2048 | 113-116us | 862-1179us (7.3-10.0 TOPS) | 624-720us (11.9-13.8) |
| z N4096 K2048 | 116-131us | 417-426us | 414-457us |
| out N2048 K4096 | 110us | 431-477us | 387-424us |
| b/a N32 K2048 | 119us | n/a (N<64 tile) | f16-dequant 110.9us |

b/a never reaches gemmSym in the model: denseSym N<128 dequants the tiny
weight to f16 + matmul (probe now benches that path; gemmSym @divExact
panics N<64 — guarded). GEMM+quantize ~2.2-2.7ms/layer of the ~11ms non-rec
GDN cost: **~8ms/layer is conv/norms/dispatch/MoE/HC — NOT the GEMM.**
gemmSymW faster in isolation but neutral end-to-end (weight re-read is not
the bottleneck).

**Astra #6 priorities for 383->600 (~250ms / 37% cut needed):**
1. **Batched QSA indexer+KV (80-150ms, HIGH confidence)** — group ratio=4,
   chunk pos multiple of 256 so groups align; batch qk GEMM, group-mean keys
   (reshape[64,4,D].reduce), ONE dynamicUpdateSlice for KV instead of 256
   writeRow (each a 1MB full-cache select), batched causal scoring+topk.
   Partial-group trap: scalar kgr/psum evolves k0,(k0+k1)/2,... — don't leak
   future; padded tail complete_groups=nv/4, remainder=nv%4, pos+=nv.
   v1=batch proj+KV writes (keep indexer), v2=batch group construction,
   v3=batch scoring.
2. GEMM tile/dequant/occupancy (60-160ms): 64ch x 32tok tile, VGPR watch,
   K_STAGE=64, one-time weights repack; disassemble gemmSym K loop.
3. Selective GDN fusion (15-70ms): quantize X ONCE for qkv/z/b/a; Stage B
   fused conv+SiLU+l2norm fly kernel (CTA=one head x B tokens).
4. Chunkwise GDN — lowest priority (recurrence already cheap).
Targets: GDN non-rec 11->6ms/layer, QSA 20->9ms/layer.

## 40. Sprint 12.10b — batched QSA prefill (df8428d)

**QSA.prefillN (WICK_QSAB=1)** replaces the C=256 unrolled writeRow +
indexer.step loop (the 32% QSA share from §39):
- **KV: ONE dynamicUpdateSlice1d** append of all C rope'd K/V rows at pos
  (vs 256 full-cache 1MB selects/layer). New `tensor.dynUpdate1d`.
- **Indexer state batched:** qk proj once (M=256 gemm vs 256 gemvs); group
  keys via sequential ratio-add (matches scalar psum order; st.psum==0 at
  group-aligned chunk start so the fold-in adds exact zero); rope at group
  starts via cosC.gatherRows; write only COMPLETE groups (g < nv/ratio) at
  runtime offset pos/ratio (select mask); final psum = sequential sum of the
  partial group's rem=nv%ratio keys (0 when rem==0). Padded-tail correct:
  pad keys zeroed, partial groups never leak future tokens.
- **Attention:** same flash.attnDyn over the final cache (budget>=L =>
  exactly causal; indexer selection is unused for prefill attention — only
  decode reads kgr/psum, so v3 batched scoring is unnecessary).
Decode stepN untouched; dispatched in QsaPrefill/QsaPrefillG via useQsaBatch().

**Gates green** (QSAB + all fused): GREEDY32 bit-exact, affine 16/16, diverse
15.8359 (Δ0.125<0.5 vs ref 15.7109), TTFT 256 679->635ms.
**PF_PROF: QSA 20->~11ms/layer; serialized chunk 625->497ms.**
**PREFILL_BENCH 256: 383.4->397.4 tok/s; 510: 393.7->417.4 tok/s.**

Now GDN ~12ms/layer x30 = 360ms (72%) dominates; QSA ~11ms x10 = 110ms (22%).
Next: GDN non-rec ~8ms conv/norms/MoE/HC (12.10c), GEMM occupancy (12.10d).

## 41. Sprint 12.10c — orchestration accounting + padded MTP catch-up (9c98ce6..c81e524)

**Astra #7 pivot:** stop guessing layer kernels; account the WHOLE prefill.
rocprofv3 segfaults at Zig startup (instrumentation incompat) — used PF_WHOLE
host timers instead. Added the 3 HC GEMM shapes to gemm_time_probe.

**PF_WHOLE accounting (256 tok):** chunks ~510ms + **catchupMtp ~136ms** =
646ms. The MTP catch-up (sync MTP KV state after prefill, inside the timed
prefill()) was the 147ms "orchestration gap" Astra ranked #1: CATCH_N=32 ran
7 full batches + **31 T=1 MTP steps (~93ms)**.

**HC GEMM probe (M256):** mix_down N256K8192 = 315us (5.4 TOPS, small-N grid);
mix_up N8192K256 = 270us; inject_w N4K8192 = 109us (f16-dequant). ~0.7ms GEMM
per HC invocation x2/layer x40 = **56ms/chunk**. HC runs 80x/chunk (shared
GDN+QSA) — strongest shared kernel lever (fusion pending). Head is already
last-valid-row-only (RowDyn->HeadF M1), not M256.

**Padded MTP catch-up (2135d56):** all batches CATCH_N wide; last zero-padded
to nv=rem (state-neutral: QSA indexer/MoE mask pad, dirty pad KV causally
masked + overwritten by decode — design B). trunkN/MtpCatchN take nv; mc_exe
gains nvC_spec. Eliminates the T=1 remainder loop. catchupMtp 136->89ms.

**CATCH_N sweep (c81e524):** 32->89ms, 64->56ms, 128->37ms, **256->24ms**
(256 tok, one grouped-MoE trunk batch, weights read once; sublinear per-batch
cost). 510 tok: 176->117->73->47ms. CATCH_N=256 best (MOE_CAP=32 at 256 tok
matches prefill; pad KV positions > MAXLEN clamp to no-op writeRow).

**Gates green** (QSAB + all fused): GREEDY32 bit-exact, affine 16/16, diverse
15.8828 (Δ0.172<0.5), TTFT 256 679->520ms.
**PREFILL_BENCH 256: 383->479 tok/s (+25%); 510: 394->479 tok/s (+22%).**

**Remaining toward 600 (534->426ms, -20%):** chunks ~510ms serialized now
dominate (GDN ~12ms x30 + QSA ~11ms x10). Levers: HC prefill fusion (hcNorm/
hcMix, 80x/chunk, ~56ms GEMM + elementwise), GDN rec occupancy (32 CTAs on 40
CUs, 128 VGPR/thread S — Astra flags spills), GDN conv+q/k-norm fusion,
quantize-once QKV/Z (~4ms). Astra #7 conservative target ~500, 600 achievable
but needs the unexplained layer work reduced ~59%.
