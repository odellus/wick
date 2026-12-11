# PLAN — Wick sprint 2: Qwen4-35B-A3B + remote workflow + comparisons

## **DO NOT ASK USER FOR FEEDBACK — THIS IS THE USER FEEDBACK.**
## **DO NOT ASK USER FOR NEXT STEPS — THESE ARE THE NEXT STEPS.**

Build/test gate (local): `cd zml && ./bazel.sh build @wick//:wick @wick//examples:linreg @wick//examples:mlp && ./bazel.sh test @wick//:test --test_output=errors`
Remote: coast-after-3 = thomas-wood@192.168.1.175 (AMD gfx1151, 124GB, ROCm 7.1.1, no sudo ever; PATH needs $HOME/.local/bin:$HOME/.cargo/bin).
Current trajectory: 8.1 → 8.2 → 8.3 → 8.4 → 8.5 → 8.6 → 8.7 → 8.8 → 8.9 (8.10 continuous).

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

## Phase 10 — Wick-native qwen4 inference server on ROCm (sprint 4)

Current trajectory: 10.1 → 10.2 → 10.3 → 10.4 → 10.5 → 10.6. 10.1 is the GATING foundation (GPU execution); if ROCm won't load on gfx1151, diagnose before anything else.

ROCm build flag: `--@zml//platforms:rocm=true` (platforms/BUILD.bazel bool_flag; Platform.auto prefers rocm>cuda>cpu). ROCm platform loads a PJRT plugin (platforms/rocm). gfx1151 = RDNA3.5 Strix Halo, unofficial ROCm; rocminfo shows agents gfx1151 + gfx11-generic. torch 2.8+rocm works on the box (LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib). Templates: ~/src/inkspren (docs/rocm-architecture.md, rocm-optimization-notes.md) + chrispatil/qwen4-35b-a3b-metal-kernel-tuning.

- [x] 10.1 GPU proof: examples/gpu_check.zig + BUILD entry; built rocm vs cpu. Verified: platform=rocm on gfx1151, logits max|Δ|=1.04e-7, matmul 820 vs 368 GFLOP/s (2.2x). Finding: tiny graph launch-bound (GPU slower); speed needs 35B weights + fusion. BENCH §5. No HSA override needed.
- [ ] 10.2 qwen4 decode: GatedDeltaNet recurrent state (O(1)) + QSA bounded KV (top-2048); fixed-length decode step (no per-length recompile); greedy continuation logits == re-prefill reference. Verify: decode tok/s >> re-prefill; linear state constant in T; logits parity.
- [ ] 10.3 INT4 weights for 35B: reuse quant.zig; load real Qwen4-35B-A3B (HF/unsloth GGUF) or scale tiny->full; dequant parity within bound; fits 124GB. Verify: quantized forward matches dequant ref; resident.
- [ ] 10.4 Kernel tuning: matmul/WMMA tiling, fusion, MoE grouping, INT8 KV (inkspren-guided). Measure prefill/decode vs llama.cpp(qwen4 UD-Q4_K_XL)+inkspren. Verify: measured numbers, honest comparison; push decode past llama.cpp.
- [ ] 10.5 OpenAI server: std.http.Server /v1/chat/completions (SSE stream+non-stream), /v1/models, chat template, tokenizer. Verify: curl :8000 end-to-end on box.
- [ ] 10.6 BENCH.md + DESIGN.md server section + commits (Session-Id); push remote/pull local. Verify: docs match measured reality.
