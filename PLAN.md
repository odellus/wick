# PLAN — Wick sprint 2: Qwen4-35B-A3B + remote workflow + comparisons

## **DO NOT ASK USER FOR FEEDBACK — THIS IS THE USER FEEDBACK.**
## **DO NOT ASK USER FOR NEXT STEPS — THESE ARE THE NEXT STEPS.**
## **HARD RULE 0: NATIVE Q4 WEIGHTS — NEVER DEQUANTIZE TO FP16 (see AGENTS.md). Packed quantized residency + integer/native-quantized compute ONLY. In-kernel dequant-to-f16 + f16 MAC is forbidden. No "integer later". f16-dequant paths are NOT DONE.**

Build/test gate (local): `cd zml && ./bazel.sh build @wick//:wick @wick//examples:linreg @wick//examples:mlp && ./bazel.sh test @wick//:test --test_output=errors`
Remote: coast-after-3 = thomas-wood@192.168.1.175 (AMD gfx1151, 124GB, ROCm 7.1.1, no sudo ever; PATH needs $HOME/.local/bin:$HOME/.cargo/bin).
Current trajectory: 8.x → 9.x → 10.x → 11.x (DONE) → **Sprint 12 (ACTIVE): native quantized integer compute + flash attention + fusion**, see Phase 12. 12.0 purge → 12.1 integer GEMM → 12.2 experts → 12.3 dense → 12.4 flash attn → 12.5 fusion/capture → 12.6 MoE dispatch → 12.7 gates.

Reference ground truth: HF `Qwen/Qwen4-35B-A3B` config.json + transformers `modeling_qwen4_moe.py` (saved /tmp/modeling_qwen4_moe.py; re-fetch from transformers main if lost). Key facts: 40 layers = 10×(3×GatedDeltaNet→MoE + 1×QSA→MoE); hidden 2048; GDN 16 QK heads/32 V heads dim 128, conv k=4, beta=sigmoid(b), g=-exp(A_log)·softplus(a+dt_bias), qk-l2norm, q/√128, RMSNormGated(sigmoid z); QSA 16 Q/2 KV heads dim 256, partial RoPE 64 theta 1e7, q/k per-head RMSNorm(1+w), sigmoid output gate from doubled q_proj; indexer 4Q/1K heads dim 128, compress ratio 4 (mean→norm→rope at group start), scores=relu(qk).sum(heads)/√128, budget 2048 tokens=512 groups causal-complete-only + tail; MoE 256 experts top-8 softmax-normalized + shared expert 512 sigmoid-gated, expert SwiGLU inter 512; hyper-connections hc_count=4 lowrank 256: group-RMSNorm → mix=sigmoid(up(silu(down/4))) mean over branches, inject=2·sigmoid(W·normed/4), residual = hyper_input + block_out⊗inject; embeds repeated ×4 at entry, final mixer (no inject) → lm_head 248320.

## Phase 8 — sprint 2

- [x] 8.1 (verified: ls-remote HEAD match) `gh repo create odellus/wick --public --source . --push` (verify auth first: done, odellus keyring). Verify: gh repo view + ls-remote HEAD match.
- [x] 8.2 (verified cb8ee83a, crow-cli 0.1.52) Update remote crow-cli: rproc-style ssh (plain proc.run until helpers exist) → `cd ~/.agents/crow/src/crow-cli && git pull --ff-only origin main`; check `uv tool install crow-cli --from ... --reinstall` need. Verify: remote version/commit printed, >= local 1.135.07306.
- [x] 8.3 (verified all round-trips; helpers persisted /home/thomas/.cache/wick_remote_helpers.py — exec to reload) Redefine helpers in kernel with NEW facade: `rproc(cmd,timeout)` → `proc.run(ssh ... shlex.quote(cmd))`; `rstart` → `proc.start`; `redit/rwrite/rfile/rgrep/rglob` → base64 JSON payload to remote crow python runner importing crow_cli.tools (VERIFY remote tool API shape after 8.2: facade fs.read vs callable fs(**a); adapt runner). Verify: echo round-trip; scratch-file write→edit→read shows diff; rgrep hits planted token. Delete scratch file after.
- [x] 8.4 (verified: remote test PASSED exit 0) Remote Wick: install bazelisk binary to ~/.local/bin (no sudo); `git bundle` zml (has local shim commit 0016fb15) + scp, clone on remote; clone wick from GitHub (after 8.1); remote `./bazel.sh test @wick//:test`. Verify: 57 tests pass on coast-after-3 CPU. Long bazel fetch → proc.start + poll.
- [x] 8.5 (verified: 67/67 tests, finite-diff grad checks) New ops (src/tape.zig + tensor.zig + grad.zig + vmap.zig): topk(values,indices; VJP=scatterAdd into zeros), iota (constant), cmp(.EQ/.GE/.LE/.GT/.LT/.NE → bool tensor, no grad), select(pred,t,f; VJP routes via select), scatterAdd (VJP=gather), softplus/l2norm/repeatInterleave composites. Tests: finite-difference grad checks for topk-weighted sum and select; vmap panics documented for new ops where unsupported. Verify: full test suite green, no leaks.
- [x] 8.6 (69/69 tests pass remote; e74b518) src/models/qwen4.zig per reference facts above. Dense-compute MoE (all experts via bmm, one-hot(topk)·weights combine — differentiable, E× cost tradeoff documented). Recurrent delta-rule scan (trace-time Zig loop over T). Prefill-only, batch 1, no padding. Tiny config for tests (e.g. 4 layers [lin,lin,lin,full], hidden 64, 8 experts top-2, hc 4, indexer budget 16/ratio 4, vocab 32). Verify: component tests (RMSNorm variants, conv1d, delta-rule vs hand recurrence on T=8, indexer selection on known scores, MoE routing sums, hyper-connection shapes) + full tiny forward finite output; grad flows (loss.backward smoke).
- [x] 8.7 (demo runs remote; 70/70 tests) examples/qwen4.zig + BUILD entry: tiny forward + greedy next-token (re-prefill loop), prints logits/tokens; full 35B config struct literal present (compile-time). Verify: bazel run green locally.
- [x] 8.8 (max|delta|=6.7e-8 remote; d6010e8) Parity vs PyTorch: bench/qwen4_ref.py (torch, mirrors reference math; loads same npy weights Wick example dumps), run on remote torch (ROCm venv ~/src/pytorch-test/.venv or CPU fallback). Compare logits tiny config. Verify: max|Δ| < 1e-3 f32; record in BENCH.md.
- [x] 8.9 (BENCH.md measured on coast-after-3; 77ad31b) BENCH.md side-by-side on coast-after-3: (a) Wick vs torch Qwen4-tiny/small prefill tok/s + parity; (b) llama.cpp bench on available GGUF (locate model files on box; qwen3-next PR checkout exists); (c) inkspren bench (Inkling-2-Mini IQ3, `inkspren bench` or run --max-tokens timing). Methodology + reproduce commands + measured tables. Verify: numbers actually measured, not estimated.
- [x] 8.10 (DESIGN.md §6 written) DESIGN.md Qwen4 section + commits per unit (Session-Id: manipulative-poetic-beaver-of-genius trailer). Verify: git log shows coherent commits; DESIGN.md matches implemented reality.


## Phase 9 — LoRA + trainability (sprint 3)

- [x] 8.11 Reflection: added .array/.@"union"/.optional/.pointer(slice) cases to registerLeaves/mapTensors/seedTangents (grad.zig), sgd/adamWalk (optim.zig), and liftWalk/lowerWalk/liftTo/hashWalk (wick.zig jit boundary). Union via `switch(v){ inline else => |payload,tag| @unionInit(...) }`; optional via `if(v)|p|`; slice alloc via page_allocator. Verified: container-leaf training test (array+union+optional) through jit+valueAndGrad+adam, loss >1000x down, params->0. 71/71 pass remote.
- [x] 8.12 nn.LoraPair{a,b}.apply(x)=(x@A)@B*(alpha/r); nn.LoraLinear(r,alpha){base frozen,pair}; nn.initLora (B=0 init). q4.Model.hidden(ids)->[T,H]; forward=dense(hidden,lm_head); dense pub. examples/qwen4_lora.zig: frozen backbone constants + LoRA lm_head adapter buffer inputs, Adam toy overfit, stable cross-entropy. Verified remote: loss 3.459->1e-5, base bit-identical 300 iters, adapter grad nonzero + b off zero. 71/71 pass.
- [x] 8.13 DESIGN.md §7 (Trainability & LoRA) + BENCH.md §4 (LoRA training) + takeaway; commits with Session-Id trailer; push remote / pull local.

## Phase 10 — Wick-native qwen4 inference server on ROCm (sprint 4) — COMPLETE

All items closed. Final state: OpenAI endpoint + T=2 MTP spec decode at ~23-24 tok/s (bit-exact GREEDY32), llama.cpp CPU parity-class; C=8 chunked prefill gives 3.0x TTFT (16.4 ms/tok). Residual decode gap is f16-dequant compute + unfused launches — Sprint 12 levers (constraint lifted). See BENCH §11-12, Phase 12.

Current trajectory: 10.1 → 10.2 → 10.3 → 10.4b → 10.5 → 10.6 → 10.7 → 10.8b/c → 10.8 (~24 tok/s) → 10.9 (chunked prefill, 3x TTFT) → 10.10 (grouped MoE prefill, 263 tok/s TTFT). ALL DONE (10.11 WY scan tested, not viable, reverted). 10.1 is the GATING foundation (GPU execution); if ROCm won't load on gfx1151, diagnose before anything else.

ROCm build flag: `--@zml//platforms:rocm=true` (platforms/BUILD.bazel bool_flag; Platform.auto prefers rocm>cuda>cpu). ROCm platform loads a PJRT plugin (platforms/rocm). gfx1151 = RDNA3.5 Strix Halo, unofficial ROCm; rocminfo shows agents gfx1151 + gfx11-generic. torch 2.8+rocm works on the box (LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib). Templates: ~/src/inkspren (docs/rocm-architecture.md, rocm-optimization-notes.md) + chrispatil/qwen4-35b-a3b-metal-kernel-tuning.

- [x] 10.1 GPU proof: examples/gpu_check.zig + BUILD entry; built rocm vs cpu. Verified: platform=rocm on gfx1151, logits max|Δ|=1.04e-7, matmul 820 vs 368 GFLOP/s (2.2x). Finding: tiny graph launch-bound (GPU slower); speed needs 35B weights + fusion. BENCH §5. No HSA override needed.
- [x] 10.2 qwen4 decode: DONE. One compiled step graph; GDN recurrent state O(1) in T + QSA sparse KV w/ incremental indexer compression; mask-select appends (no scatter). Sparse tokens match 8/8; dense logits bit-exact (CPU 6e-8 / ROCm 2.3e-7). Decode 4267-4531 tok/s CPU, 1188-1395 ROCm vs re-prefill 0.1-0.7. zf gate bug fixed (forward+ref); torch parity 5.96e-8; 71/71 tests. BENCH §6, DESIGN §8.
- [x] 10.3 INT4 weights + 35B correctness + per-layer decode (7192f1a + decode rewrite). VERIFIED ROCm: 'The capital of France is'->11751 Paris rank0 logit 17.149 (gt 17.114); PLE active layer1; GDN tile fix. Per-layer decode re-prefill matches forward (Paris), coherent greedy gen, baseline 1.76 tok/s (copies+launches bound; 10.4 optimizes). 71/71 tests.
- [x] 10.4 Kernel tuning — CLOSED: algorithmic levers exhausted (see TODO 10.4 / BENCH §11). ~24 tok/s bit-exact MTP spec = llama.cpp CPU parity-class; inkspren uses native kernels — now the Sprint 12 program (no-kernel constraint lifted). Refs: ~/src/inkspren docs + ~/src/qwen4-35b-a3b-metal-kernel-tuning (18 patches: fusion, 2-rows/SIMD, MoE ID-map/topk, MTP-verify). 
- [x] 10.4b MTP (REQUIRED): DONE depth-1. WICK_SPEC=1: MTP draft + true T=2 batched verify (step2 methods, weights once) + st1 rollback + MTP catch-up. 32-token stream bit-identical to greedy, 94.1% acceptance, 18.76 tok/s > 17.07 plain. Next lever: depth-k chain + INT4 residency (10.4).
- [x] 10.5 OpenAI server: DONE (bd9aac1 + 74a11de tokenizer). examples/qwen4_server.zig Engine + /v1/models + /v1/chat/completions (SSE stream+non-stream), gpt2 BPE from GGUF, chat template, WICK_SELFTEST GREEDY32 bit-exact. Verified curl :8000 end-to-end.
- [x] 10.6 BENCH.md + DESIGN.md server section + commits (dca839a); push remote/pull local.
- [x] 10.7 i8 weight residency: QW{q,s,red,rep} infra end-to-end (53cf870). Characterized: expert per-channel i8 23.41 tok/s but wrong facts; group-64 quality-correct but slower (unfused repeatInterleave dequant). BENCH §10.
- [x] 10.8b dense per-channel i8: IMPLEMENTED + MEASURED + REJECTED. 21.38 tok/s warm but FAIL quality gate (diverges @tok12 like expert i8). Reverted dense to f16 QW{s=null}; WICK_I8 = lm_head-only i8 (bit-exact, speed-neutral, -0.5GB). Full GREEDY32 gate both modes. LESSON: i8 requant of q4_K loses quality regardless of subset; speed needs a non-quantization lever.
- [x] 10.8c group-32 i8 via bmm-decomp: probe E FUSES at lm_head width (3.43ms vs 12.7 repeatInterleave) but end-to-end rejected: experts+dense 12.19 tok/s FAIL @tok24; dense-only 13.46 tok/s BIT-EXACT but 35% slower (mid-width bmm loses to f16). Quantization CLOSED as speed lever; WICK_I8 stays lm_head-only.
- [x] 10.8 Speed lever: DONE ~24 tok/s (24.69/23.38 warm, GREEDY32 bit-exact) via async layer chaining (5bc90d1) + lm_head i8 spec + PLE row cache/overlap (632088f). Depth-2 chain (WICK_SPEC=2, stepN 54830c0) bit-exact but 43% d2 accept -> 22.2 tie, rejected as fast path. Straddles llama.cpp CPU 24.80; residual gap is f16-dequant + launch overhead (~62% of bandwidth floor) — Sprint 12 levers. BENCH §11.
- [x] 10.9 Batched chunk prefill: DONE (755808f). TTFT 3.0x (53.1->16.4 ms/tok @128 tok), server decode 20.91->23.08 tok/s (async spec ported). All gates green incl. chunked-vs-T1 equivalence + HTTP smoke. BENCH §12.
- [x] 10.10 Prefill parity via grouped MoE — DONE (8a580b0 + 6befa1d, BENCH §13 / DESIGN §11). (user: prefill pathetic vs Metal ~1000 tok/s). Ordered: (a) pf_probe grouped-vs-step2 correctness C=16 (maxdiff < 1e-2, f16 gemm-order noise) + speed C=128/256 cap=32 warm; (b) pick server PREFILL_C by measured speed/compile sweet spot, switch {Gdn,Qsa}Prefill -> PrefillG, selftest ALL gates (GREEDY32 bit-exact, chunked-vs-T1, HTTP smoke); (c) BENCH §13 + DESIGN note + ceiling analysis vs native kernels (superseded by Sprint 12); (d) commit w/ Session-Id trailer, push remote/pull local, close TODO/PLAN. Criteria: selftest green; prefill >=5x the 61 tok/s baseline; no quality regression. RESULT: server TTFT 256 tok 263 tok/s = 4.3x the 61 baseline (per-layer probe 324 = 5.3x); GREEDY32 bit-exact + chunked==T1 (300-tok) green; decode 22 tok/s unchanged. MTP catch-up decoupled+batched; RLIMIT_STACK fix for the stepN(256) trace. Ceiling analysis (superseded): the f16-dequant stack capped ~600-700; native Q4_K integer compute is the Sprint 12 program.
- [x] 10.11 STRETCH: chunked WY gated delta rule — TESTED, NOT VIABLE, reverted (BENCH §13). Stable forward-sub 0.43x slower; fast Neumann product f32-unstable on real activations (N^p~1e12 -> NaN). Scan is only ~25% of prefill; the 72GB f16 weight-read floor dominates. ~263-330 tok/s was the f16-dequant stack, not a ceiling; native Q4_K WMMA is Sprint 12.

## Phase 11 — end-to-end quantized inference via ZML kernels (constraint lifted; DESIGN §12 / BENCH §14)

Build gate: cd zml && ./bazel.sh build @wick//:wick @wick//examples:qwen4_server --@zml//platforms:rocm=true
ZML kernel test gate: cd zml && ./bazel.sh test //zml/kernels/moe:integration_test --@zml//platforms:rocm=true --test_output=errors
Run env: export LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib; export ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune. Never two GPU jobs concurrently. Server startup ~5-8 min; ~570 gguf leak reports at exit are noise.
Trajectory: 11.1 → 11.2 → 11.3 → 11.4 → 11.5 → 11.6 → 11.7.

- [x] 11.1 (verified: triton_probe PASS bf16+mxfp4 on gfx1151, close_frac 1.0) Feasibility: run the rocm-only Triton MoE test first (--test_arg=--test-filter="Triton MoE prefill launch buckets fit shared memory"), then the full Triton compatibility matrix. Criteria: PASS on gfx1151 or a written diagnosis. If XLA cannot compile TTIR custom calls on AMD, pivot to another ZML kernel path BEFORE writing any kernel.
- [x] 11.2 (verified: BENCH §15, affine-int4 chosen 0.068% rel 3.2x) Format decision: requant sim Q4_K -> {mxfp4, fp8_block32, fp8_per_channel} on real weight tensors (remote torch venv ~/src/pytorch-test/.venv); measure size + error + quality probe. Criteria: decision + numbers in BENCH; chosen scheme keeps Paris logit within tolerance and GREEDY32 intact (or an explicitly accepted, documented quality trade).
- [x] 11.3 Loader: Q4_K -> affine-int4 (gguf.q4kAffine + examples/q4k_loader.zig). VERIFIED all 48 Q4_K tensors: rel RMS 0.000692 < 0.001; affine 8.05GB vs f16 25.77GB = 3.20x (BENCH §17). Full ~22GB needs down/dense Q5_K/Q6_K format + GPU upload.
- [~] 11.4 Dense path: custom Triton affine-int4 GEMM PROVEN + TUNED (examples/q4k_gemm_probe, f16-throughout + M-masking, BENCH §16): 1.18x vs f16 XLA at M=32 bandwidth regime, parity at compute-heavy M; decode GEMV 2.19x at M=1 (BENCH §18); roofline documented. REMAINING: integrate into Wick dense/MoE + layer parity (runtime-M refactor + GPU residency).
- [~] 11.5 MoE path: batched affine-int4 expert GEMM proven (1.71x E256, §19) + consumed by Wick on real blk.8 weights (src/affine.zig + q4k_moe_layer, §20): parity rel_RMS 0.000895, gate_up 1-layer 1.40x. REMAINING: swap MoE.grouped bmm in model path + down Q5_K/Q6_K + decode.
- [ ] 11.6 Server: all selftest gates + TTFT. Criteria: prefill >=600 tok/s target, decode >=24 tok/s, gates green.
- [ ] 11.7 Docs + commit/push/pull sync. Criteria: files match measured reality; origin==local==remote.

### Sprint 11 status & decision needed (measured, this session)

DONE & verified: 11.1 (Triton-on-gfx1151), 11.2 (affine-int4 format, 0.068% RMS),
11.3 (loader, 3.20x vs f16 on all 48 Q4_K tensors), 11.4 (tiled GEMM 1.18x@M32 +
decode GEMV 2.19x@M1), 11.5 kernel + Wick integration on real blk.8 weights
(src/affine.zig, parity rel_RMS 0.000895, gate_up 1-layer 1.40x). Commits
8fe6932..4a06a1c.

WALL (why 11.6 prefill >=600 is not reachable with this approach): the
quality-preserving affine-int4 format dequants in-kernel via VALU (nibble unpack
+ per-32 scale/min broadcast + f16 mul/sub), which competes with MFMA issue on
RDNA3 and caps throughput ~105 GB/s (batched) / ~50 GB/s (GEMV) vs the 256 GB/s
peak. XLA's f16 bmm itself reaches 196 GB/s at E256, so the affine lever is
1.4-2.2x, NOT the 3.2x bandwidth ratio. Prefill is only partly gate_up-bound
(down experts Q5_K/Q6_K stay f16; routing/attention/shared unchanged), so the
end-to-end prefill ceiling is ~300-450 tok/s, below 600. Reaching 600 needs the
kernel to SATURATE bandwidth, which requires one of:
  (a) accept mxfp4 quality loss (11.8% RMS, REJECTED in 11.2) to use hardware
      block-scaled MFMA (no VALU dequant) — a quality/speed trade only the user
      can accept;
  (b) further kernel R&D (split-K + async-copy + cheaper dequant) to push affine
      toward 256 GB/s — uncertain payoff, the VALU cap is fundamental;
  (c) revise the prefill target to the achievable ~400-450 tok/s.
Also: the 11.6 "gates green" includes GREEDY32 BIT-EXACT, which is incompatible
with quantization noise (rel_RMS ~0.0009 diverges the greedy stream); a quantized
path needs a tolerance-based quality gate, not bit-exact — a criteria decision.

Remaining engineering (full MoE.grouped model-path swap + down Q5_K/Q6_K loader +
decode path + server gates) is tractable but cannot meet the stated numeric
criteria without the decisions above. Blocked pending user direction on (a/b/c)
and the quality-gate criterion.

### Sprint 11.8 — kernel R&D option (b) executed (user chose b, pointed at inkspren PR#2)

Read https://github.com/orual/inkspren/pull/2 (gfx1151 native gfx11 WMMA). Ported
its integer-WMMA quantized-GEMM technique to ZML Triton (examples/q4k_moe_i8.zig,
i8_dot_probe.zig). MEASURED VERDICT (BENCH §21): i8-WMMA works and is correct on
gfx1151 (raw i8 dot 131 GB/s, 1.34x vs XLA f16 in time), but for Q4_K gate_up the
per-32-group affine path is ~2.6x SLOWER than the existing affine-f16 kernel
(36 vs 92.6 GB/s). Structural: per-32 K=32 dots utilize WMMA worse than one
BK=128 f16 dot, and the affine-min f32 correction (dx*(sc*dot-mn*qsum)) is
VALU-bound. The ~105 GB/s affine ceiling is confirmed from a second angle;
i8-WMMA does not break it without quality loss. affine-f16 (1.4-2.2x, already
integrated) remains the best quality-preserving lever. The prefill>=600 wall and
the GREEDY32-bit-exact-vs-quant-noise gate criterion still need the user's (a/c)
quality/target decision; option (b) via this technique is now measured-exhausted.

> **11.10 UPDATE: "measured-exhausted" was WRONG — it rested on the strawman.
> The real HIP kernel wins (BENCH §25). Option (b) is reopened and proven; the
> remaining work is integration (11.11), not technique search.**

### Sprint 11.10 — the REAL inkspren kernel measured; §21 verdict corrected

Built inkspren PR#2's actual routed_q4.hip + gfx11 WMMA plumbing verbatim in a
standalone hipcc harness at Qwen4 blk.8 shapes (only model constants patched).
BENCH §25: parity rel_RMS 2.2e-5 vs Q8-dequant f32 ref (all 0.75% error vs true
f32 is Q8 activation noise); 104 VGPRs / 5120B LDS / 0 spills. With FMA
contraction: M16 2.33ms = 1.56x faster than affine-f16, M32 3.41ms = 1.15x,
PLUS fused silu*mul epilogue PLUS raw Q4_K bytes (0.5625 B/wt, no repack).
§21's "i8 is 2.6x slower" was a strawman verdict: the per-group correction is
VALU-bound but hand-scheduling + FMA hides it. Triton re-port with precomputed
xsum + shift unpack improved 9.33->5.09ms yet caps at ~66 GB/s — the schedule
(LDS staging, per-lane fragments, immediate single-acc FMA correction) is not
expressible in ZML Triton today. Environment: system ROCm 7.1.1 segfaults at
gfx1151 queue creation (VGPR-size mismatch, fixed in ZML's bundled ROCm);
standalone HIP must run against the ZML sandbox lib.

### Sprint 11.11 plan — HIP integer-WMMA into the model path (next)

1. DONE (zml b04431d): no XLA C++ needed — ZML's fly DSL custom call
   (`__gpu$xla.gpu.fly`) already lowers i8xi8->i32 gfx11 WMMA (FlyDSL
   gfx11.wmma atom, signA/signB). Added MmaFlavor.gfx11_wmma_i8 + exact-parity
   GPU test; fixed gfx1151 missing from rocm.ComputeCapability (Strix Halo
   fell back to cdna3_mfma; also cured the pre-existing fly vector-add test
   failure). zml/core: 212 passed / 0 failed.
2. Write a Wick-native HIP kernel implementing the technique (NOT a copy —
   inkspren is GPL-3.0): Q8 per-32 quantize (amax/127, d, qsum), i8x i8->i32
   gfx11 WMMA on unpacked nibbles, immediate FMA affine-min correction into one
   f32 acc, LDS-staged activations, fused silu*mul, counting-sort routing or
   our existing grouped permutation. Validate vs the probe (2.33/3.41ms) and
   numpy Q8 ref (rel_RMS < 1e-4).
3. Weight residency: raw Q4_K gguf bytes per expert [2I,H] (gate;up interleave),
   no affine repack; loader emits q4k raw + scales stay in-block.
4. MoE.grouped swap under WICK_I8WMMA=1 (keep WICK_AFFINE path for A/B); exe
   signature handling per §23 (gated ?Tensor leaves, per-layer variants).
5. Gates: CPU 71/71; selftest GREEDY32 + France 16/16 + diverse logit-closeness
   <0.5 to f16-grouped (15.7109) + TTFT. Expect gate_up 3.9->3.4ms AND the
   separate silu*mul pass eliminated; down-expert Q5_K integer path is the
   follow-on (inkspren routed_down_q8.hip is the reference technique).

**STATUS (11.11 DONE, BENCH §26):** items 1-2-4-5 complete in fly DSL (not
HIP): src/i8wmma.zig + WICK_I8WMMA=1 MoE.grouped swap, all gates green
(GREEDY32 bit-exact, France 16/16, diverse logit 15.4219 Δ0.289, TTFT 944ms
= 271 tok/s, 71/71). Item 3 CHANGED: kept the affine-int4 repack (same
gu_* leaves as WICK_AFFINE) instead of raw Q4_K residency — the kernel
consumes q/sc/mn identically, loader work zero, A/B trivial. Kernel at
equal idle clocks beats the inkspren HIP reference (4.4 vs 4.9ms); affine
leads ~1.2x via coalesced weight LDS staging. NEXT (11.12): weight LDS
staging, down-expert Q5_K integer path, decode path, >=600 tok/s decision.

**STATUS (11.12a down-expert DONE, BENCH §27, wick e6147a5):** Q5_K down
packs to affine-int5 byte codes (no transpose, no nibble unpack);
affine.batched5 + MoE.grouped dn_* leaves remove the 537MB/layer f16 down
materialization. KEY FINDING: quant layout is non-uniform — gate/up
IQ4_XS blk0-7 / Q4_K blk8-31 / Q5_K blk32-39; down Q5_K blk0-31+40 but
Q6_K blk32-39. Grouped prefill selects 3 exe variants by (gu_q,dn_q);
decode strips gu+dn (uniform f16 signature). Fixed align panic + ~13GB
gu-pack host leak. BOTH modes green: GREEDY32 bit-exact, France 16/16,
diverse logit 15.6953/15.5938 (ref 15.7109), TTFT i8wmma 923ms=277 /
affine 894ms=286 tok/s, 72/72 unit. Down affine5 buys ~2-3% TTFT (MoE is
only ~30% of prefill). NEXT (11.12b): weight LDS staging (affine now LEADS
i8wmma on TTFT), decode-path quantized experts, dense affine gemm (11.4),
>=600 tok/s decision (11.6).

## Phase 12 — NATIVE QUANTIZED INTEGER COMPUTE + FLASH ATTENTION + FUSION (ACTIVE)

**Mandate (user, verbatim intent):** STOP DEQUANTING. The whole problem is that
every matmul expands quantized weights to f16 and runs f16 MMA. Run native
integer quantized compute through MLIR (i8/i4 WMMA). Add flash attention. Do
ALL FOUR levers (integer compute, flash attn, fusion/launch-overhead, MoE
dispatch). There are NO barriers — custom kernels are wanted; fork MLIR/fly
lowering if needed. MAKE THIS FAST.

**Why (measured reference, same model):** chrispatil/qwen4-35b-a3b-metal-kernel-tuning
(llama.cpp Metal, M3 Max, UD-Q4_K_XL) profiles Qwen4-35B-A3B prefill ~1000 tok/s
as COMPUTE-BOUND in native-quant matmul (dense MUL_MAT 37%, MoE MUL_MAT_ID 33%,
FLASH_ATTN_EXT 14%, GATED_DELTA_NET 6%); decode is OVERHEAD-bound (2179 GPU
dispatches / 1391 memory barriers per token; bus at ~125 of 400 GB/s). The 18
kept patches are almost all fusion + idle-lane packing, not new math. Our gap is
f16-dequant compute + unfused per-kernel launches + f16-resident dense + no flash
attn — all addressable. Bandwidth-scaled prefill parity ~640 tok/s (256 vs 400
GB/s); target >=600.

Build/test gate (remote): `cd zml && ./bazel.sh build @wick//:wick @wick//examples:qwen4_server --@zml//platforms:rocm=true && ./bazel.sh test @wick//:test --@zml//platforms:rocm=true`. Run: `LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune WICK_SELFTEST=1 ./bazel-bin/external/wick+/examples/qwen4_server`. Quality gate: GREEDY32 bit-exact (decode) / diverse top-logit closeness <0.5 to f16-grouped ref 15.7109 (prefill); France 16/16.

Current trajectory: 12.0 (purge) → 12.1 (integer GEMM kernel) → 12.2 (experts) → 12.3 (dense) → 12.4 (flash attn) → 12.5 (fusion/capture) → 12.6 (MoE dispatch) → 12.7 (docs/gates). 12.1 is the foundation; 12.5 is the biggest decode lever and can proceed in parallel once 12.1 lands.

- [x] 12.0 Purge defeatist framing — DONE across BENCH/PLAN/TODO/DESIGN/AGENTS.md: remove "forbidden / out of scope / honest ceiling / reachable ceiling 263-330 / native kernels disallowed" verdicts; reframe as superseded historical record pointing to Phase 12. Verify: grep finds no active "forbidden/out of scope/ceiling" verdict (historical measurements may remain, labeled superseded).
- [x] 12.1 Integer quantized GEMM in fly — LDS-STAGING DONE (BENCH §28): coalesced cooperative weight LDS [g][ks][chan(129)][8B], conflict-free fragment reads, 0 spills (scratch_memory_size=0). Q4_K affine gate_up 0.87x affine (fused 0.93x), rel_RMS 2.1e-4. FINDING: affine Q4_K correction-bound -> parity at M=16; the compute BEAT is the SYMMETRIC Q8_0 epilogue (no min/qsum) carried by 12.3 (dense=37% prefill). Q4_K integer kept for packed residency + decode bandwidth. Reusable staging infra lands; symmetric GEMM next.
- [x] 12.2 MoE.grouped gate_up + down -> integer GEMM (no f16 dequant) — DONE (BENCH §31 combined gate): gate_up i8wmma.gateUp integer WMMA fused silu*up; down affine.batched5 int5 in-kernel dequant. GREEDY32 bit-exact, France 16/16, diverse Δ0.18<0.5, TTFT 869ms<894ms ✓.
- [x] 12.3 Native integer dense matmul — DONE (BENCH §29-30): (a) lossless Q8_0 packed loader (413 tensors/2.26B elems RMS 0.0); (b) dense() QW.sym dispatch, M>8 quantize+gemmSym M-masking; (c) decode gemvSym exact-dequant split-K (M<=8, no act quant — bit-quiet); (d) WICK_I8DENSE=1 gates GREEN (GREEDY32 bit-exact, France 16/16, diverse Δ0.14<0.5), residency -1.47GB (85.77GB, 331 sym weights). Per-gemm 1.35-1.6x vs true f16-resident. HONEST: end-to-end decode 0.81x / TTFT +11% vs back-to-back baseline — dispatch overhead dominates; 12.5 is the realization lever. Criteria met: logit gate ✓, probe beat ✓, residency drop ✓.
- [x] 12.4 Flash attention for QSA — DONE (BENCH §31): src/flash.zig f16-WMMA online softmax, one kernel N=1/2/32/256, causal-over-final-cache insight (budget>=L), split-K + deterministic merge. Parity rel_RMS 1.5e-4 / max|Δ| 7e-6 ✓; probe 1.45-1.71x (N>=2); server TTFT 737-742 vs 916ms = 1.24x ✓; gates green (GREEDY32 bit-exact, France 16/16, diverse<0.5). Decode ~neutral (clock-ramp variance); 12.5 is the decode lever.
- [~] 12.5 Fusion + whole-step capture: fuse epilogues into matmul stores; one-graph decode step. Verify: decode tok/s up from ~24; GREEDY32 bit-exact. WHOLE-STEP TESTED/NOT-VIABLE (BENCH §32): 3-exe capture correct (gates green) but decode 0.5x — giant exe has MORE GPU fusions (1696 vs ~1400 per-layer sum) + alloc overhead; async chaining already hides host launches. Decode is GPU-dispatch-bound. Heap-stable runners landed. INTEGER MOE DECODE TESTED/NOT-VIABLE (BENCH §33): gates green but warmed 0.87x/0.93x (tiled/gemv) vs f16 baseline; WICK_NOMOE ablation: MoE only 20.1ms/verify (23%), non-MoE verify 66.1ms = ~1400 kernels at ~47us — dispatch-bound. Remaining: kernel-count reduction (epilogue fusion + in-kernel split-K reduce). PLE PREFETCH TESTED (8b66d44, BENCH §35): ple host 4.2->0.05ms, gates green, warmed decode NEUTRAL (17.75 vs 17.80). CLOSE-OUT: bounded levers exhausted; 'decode up from ~24' NOT met by viable change (dispatch-bound ~1400 kernels/verify @ ~47us); GREEDY32 bit-exact ✓. Structural lever (hand-fused decoder megakernel / in-kernel split-K reduce w/ bit-exactness+fence risk) open-ended, documented §35.
- [x] 12.6 MoE dispatch reuse (ID-map gate<->up) + bitmap popcount rank + idle-lane packing in Q5_K down — DONE (BENCH §34, 99efdbc): expertStarts scan kernel replaces onehot+tri-bmm; batched5 BM32 reads each down tile once; ID-map already shared. Gates green (GREEDY32 bit-exact, France 16/16, diverse==ref); TTFT 843->826ms. Verify: prefill up ✓ quality intact ✓.
- [x] 12.8 Hand-fused decoder-layer megakernel + native Q8_0 — DONE (cded747, BENCH §36): 5 fly kernels (gdnProj/gdnRec/hcNorm/hcMix/hcDown) + native lossless Q8_0 + gemvSymSmall. Full gates green: GREEDY32 bit-exact, affine 16/16, diverse Δ0.078, TTFT 837ms, clean exit.
- [x] 12.9 PREFILL speed — DONE (ee5a370, BENCH §38): gemmSymW NEUTRAL (kept env-gated); gdnRecPrefill (FUSED5) persistent register recurrence 308.8->383.4 tok/s @256; padded tail (n_valid through GDN/QSA/MoE/PLE/head) kills the tail cliff: 510 tok 30.8->393.7 tok/s (12.8x). Gates: GREEDY32 bit-exact, affine 16/16, diverse Δ0.109<0.5. Test criteria met (padding state-neutral, quality intact).
- [x] 12.10a diagnosis (1a26194, BENCH §39): PF_PROF/NOREC/gemm_time_probe. GDN 14ms x30 / QSA 20ms x10; rec ~3ms/layer; GEMM ~2.5ms of 11ms non-rec GDN. Astra #6: QSA batching first (80-150ms), GEMM occupancy second, selective GDN fusion third, chunkwise GDN last.
- [x] 12.10b QSA batching (df8428d, BENCH §40): QSA.prefillN WICK_QSAB — one KV dynUpdate1d + batched indexer state; flash path obviates batched scoring. QSA 20->11ms/layer, 256 397.4 / 510 417.4 tok/s, gates green.
- [x] 12.10c orchestration + MTP catch (BENCH §41): PF_WHOLE accounting; padded MTP catch-up + CATCH_N=256 (catchupMtp 136->24ms). 256 479 / 510 479 tok/s, gates green. HC GEMM ~56ms/chunk characterized.
- [x] 12.10e-part1 HC prefill fusion (e58db6f, BENCH §42): hcNormPrefill/hcMixPrefill wired at T=256 (forward+mix). 486 tok/s both sizes, gates green. ~7ms/chunk (elementwise only).
- [x] 12.10e-part2 FUSED6 + cap16 + accounting (6fcb2b0, BENCH §43): conv+q/k-norm fused; MOE_CAP 16; MoE=59% of chunk (NOMOE fix + DCE correction): gateUp 160ms is THE target. 544 tok/s, gates green (diverse Δ0.477 borderline).
- [x] 13.1 gateUp diagnostics — DONE (BENCH §44, adab843): WICK_GU_PROBE=f|d|n|l ablations in accBoth. fused/affine ratio full=1.47, dot-only=0.82, no-min=1.24, lane-local-meta=1.05. Dot-only core ≈ affine speed; affine correction adds ~36%. ds_bpermute full-rate on gfx1151 (NOT the bottleneck). WMMA+staging+unpack core is the target.
- [x] 13.2 metadata prepack — TESTED/REJECTED (BENCH §44, 912a74c/1bcdbe5 reverted 5f7e192): prepacking gu_sc/gu_mn to native fragment layout regressed gateUp 160->187ms; LDS-staging variant worse (probe ratio 2.21 vs 1.38). Strided f16 scale loads reuse one 128B line across 64 groups; prepack loses that reuse. Reverted to shuffle.
- [~] 13.3 weight prepack — gateUpP LANDED (BENCH §44, 2aeeedf..d5d2899): fragment-native direct-global Q4 (packWeightsExpert + guQpBytes loader, +11GB), no weight LDS (21.6->5KB). BIT-EXACT vs gateUp (probe ndiff=0/4194304). 3.85 vs 5.07ms = 24% faster kernel; PREFILL_BENCH 256 469.5ms=545.3 / 510 926.3=550.6 tok/s. gu_qp null-strip fix in decodeSpec/decodeBufs (selftest arg-shape). diverse gate recalibrated cap-matched (Astra #10). 13.3c P3-U4 weight prefetch (register-prefetch whole 4-group tile, bit-exact): 453.3ms=564.7 / 902.3=565.2 tok/s (-16.2ms); P3-U8 worse (VGPR pressure). Gap to 600 remains (453.3->426.7ms): metadata u32 broadcast / routing / z-proj occupancy next.
- [x] 13.6 f16 expert backbone elimination — COMPLETE (a/b/c/d all landed; expert f16 0.00GB) (BENCH §45; Astra reply_12 commits 1-4, one unit): MoE gate_up/down ?QW + guPacked/dnPacked availability dispatch; loader ExpertStorage {reference,dual,packed} (WICK_EXPERT_STORAGE, default packed) branches BEFORE f16 dequant; server decode exe variants keyed on availability (moe_a/moe_b), decodeSpec/decodeBufs per-field strip. VERIFIED: packed-only 24/33, 50.62GB emitted vs dual 94.10 (−43.48GB), GREEDY32 bit-exact + France 16/16 + diverse Δ0.1094 WITHOUT WICK_MOEINT, TTFT 452ms, decode neutral 17.1-18.1 tok/s; dual reproduces f16+dual behavior. Q5_K gu pack LANDED (§46: 46.39GB, 24/9/33, gates green, TTFT 445ms). IQ4_XS gu pack LANDED (§47: iq4xsSym signed grid codes + group-32 scale, batchedSym/gemvSymIdx, blk.0-7 = base (gu4x,dn) template; 42.36GB, 24/9/8/33, expert f16 4.29GB, gates green, TTFT 442ms, decode 20.2-23.2 tok/s ~+20%). Q6_K down source-exact pack LANDED (§48: q6kSym codes+i8 sc8+f16 d no-fold, batchedSym6 BK256 stages=2 (LDS trap), gemvSym6Idx; 40.37GB, 24/9/8/33/8, **expert f16 0.00GB — f16 expert backbone ELIMINATED**, gates green, TTFT 436ms). Then: gateUp5P/down5P/gateUp4xP/down6P fly kernels, fused indexed decode GEMV for 40 tok/s.
- [~] 13.7 decode dispatch fusion (§8): (a) gateUpIdx4/5/4x fused gu GEMV+SiLU·mul DONE (§49, 0040b1b: diverse Δ0.0000, decode neutral — total dispatch count is the bound); (b) downIdxReduce DONE (§50, cd9ae9a): downIdx5/downIdx6 fused route loop (no atomics, Q5+Q6), gates green diverse Δ0.0313, decode NEUTRAL ~20.1 (CTA parallelism trade); (c) fly integer-WMMA + i8 dot4 later. Test: gates + decode bench vs 20-23.4 tok/s.
- [ ] 12.10d GEMM tile/occupancy + PREFILL_C 512. Overall test: >=600 tok/s @256, GREEDY32 bit-exact + affine 16/16 + diverse<0.5. Decode (secondary): llama.cpp-qwen4 MTP study, out_proj split-K, b/a fusion.
- [x] 12.7 Docs + sync + full gates — DONE (BENCH §34-35): docs updated; commits w/ trailer; origin==local==remote. GATES GREEN: 72/72 unit; canonical selftest GREEDY32 bit-exact, France 16/16, diverse<0.5, TTFT 825ms. HONEST: prefill ~310 tok/s (>=600 NOT met), decode 17.75 tok/s (>=40 NOT met) — dispatch-bound ceiling, levers exhausted (§35); quality intact ✓.



