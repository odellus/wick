# TODO — Wick sprint 2: Qwen4-35B-A3B + remote workflow + comparisons

## **DO NOT ASK USER FOR FEEDBACK — THIS IS THE USER FEEDBACK.**
## **DO NOT ASK USER FOR NEXT STEPS — THESE ARE THE NEXT STEPS.**

Sprint 1 (core Wick: tape/grad/vjp/jvp/vmap/jit/nn/optim/quant, 57 tests) is COMPLETE — see git history (fa4abda..0d7e9a3). This file is the new sprint.

## Scope capture (unordered)

- [x] 8.1 (2026-12: gh repo created, ls-remote master == local HEAD 36bd4a4) Create GitHub repo `odellus/wick` with `gh` CLI; push existing Wick history. Verify: `gh repo view odellus/wick` shows the repo; `git ls-remote origin` matches local HEAD.
- [x] 8.2 (remote checkout cb8ee83a == local; crow-cli 0.1.52 reinstalled from checkout) Update crow-cli on coast-after-3 (thomas-wood@192.168.1.175): `git pull --ff-only` in remote `~/.agents/crow/src/crow-cli`, reinstall bootloader if needed. Verify: remote `crow --version` >= local, remote checkout at origin/main HEAD.
- [x] 8.3 (rproc/rstart/redit/rwrite/rfile/rgrep/rglob verified round-trips; persisted /home/thomas/.cache/wick_remote_helpers.py) Redefine remote helpers `rproc/rstart/redit/rwrite/rfile/rgrep/rglob` in the kernel using the NEW `proc.run`/`proc.start` facade (old ones used `proc(mode,...)`). Verify: rproc echo round-trip; rwrite+redit+rfile round-trip on a remote scratch file (diff shows the edit); rgrep finds a planted token.
- [x] 8.4 (bazelisk auto-fetched by bazel.sh; zml bundle 0016fb15 cloned; @wick//:test PASSED remotely, 7147 actions) Set up Wick on coast-after-3: install bazelisk (no sudo), transfer wick repo + zml backend (git bundle for zml shim commit 0016fb15), build `@wick//:wick` and run `@wick//:test` on remote CPU. Verify: 57 tests pass remotely.
- [x] 8.5 (topk/iota/cmp/select + softplus/l2norm/repeatInterleave; 67 tests pass local+remote, no leaks) New tape ops needed by Qwen4: `topk` (values+indices, VJP scatter), `iota`, `cmp`/`select` (mask ops, VJP routes grad), `scatterAdd` (VJP of gather/topk), composite `softplus`, `l2norm`, `repeatInterleave`. Verify: unit tests incl. grad checks vs finite differences; all `switch(node.op)` sites updated (backward/jvp/vmap).
- [x] 8.6 (69/69 tests pass on coast-after-3; commit e74b518) Implement Qwen4-35B-A3B text architecture in `src/models/qwen4.zig`: config struct matching HF `Qwen/Qwen4-35B-A3B` config.json (40 layers, 3×GatedDeltaNet+1×QSA pattern, hidden 2048, 256 experts top-8 + 1 shared, hc_count 4 hyper-connections, indexer budget 2048/ratio 4). Components: group-RMSNorm(1+w), RMSNormGated, causal depthwise conv1d(k=4)+silu, gated delta rule (recurrent scan form, qk-l2norm), QSA attention (partial RoPE 64/256, theta 1e7, q/k norm, sigmoid output gate, GQA 16/2), QSA indexer (compress-4 mean→norm→rope, relu-sum scores, causal top-k groups + tail), dense-compute MoE (one-hot routing, norm_topk_prob), GatedResidual hyper-connections (mix/inject), decoder layer, final mixer, lm_head. Verify: tiny-config forward runs; per-component tests vs hand-computed values.
- [x] 8.7 (greedy 8-token re-prefill demo runs on coast-after-3, T=8..15; 70/70 tests) `examples/qwen4.zig`: tiny-config model forward + greedy next-token demo; full-size config expressible. Verify: bazel build + run green locally.
- [x] 8.8 (max|delta|=6.7e-8 on coast-after-3, shared seed-42 weights; d6010e8) PyTorch reference parity: torch script implementing the same math (from transformers modeling_qwen4_moe.py reference), shared random weights (npy/safetensors), compare Wick vs torch logits on tiny config. Verify: max abs diff < 1e-3 (f32) on remote or local torch.
- [x] 8.9 (BENCH.md: parity 6.7e-8; Wick/torch tiny tok/s; llama.cpp Vulkan/CPU; inkspren gfx1151 IQ3; 77ad31b) Side-by-side comparisons on coast-after-3: Wick vs PyTorch (same Qwen4 tiny/small config: parity + tok/s), llama.cpp (its supported GGUF model on the box), inkspren (Inkling-2-Mini IQ3 native engine). Write `BENCH.md` with the numbers + methodology. Verify: BENCH.md contains measured tables, commands to reproduce.
- [x] 8.10 (DESIGN.md §6 Qwen4 case study: arch mapping, new ops, dense-MoE + recurrent delta-rule tradeoffs, parity 6.7e-8) Keep DESIGN.md current (Qwen4 section: architecture mapping, new ops, dense-MoE tradeoff, recurrent-vs-chunked delta rule). Commit each coherent unit with Session-Id trailer.

## Explicitly deferred (with reasons)

- Vision encoder tower, MTP head, n-gram/PLE embeddings (20B-param bigram/trigram table): auxiliary modules outside the core LM decoder architecture; n-gram table is infeasible for an example (10M×2048 embeddings). The text decoder IS the Qwen4 architecture deliverable. Revisit if user asks.
- KV-cache / incremental decode for QSA indexer (compression-tail state machinery): prefill-only forward + re-prefill greedy loop covers the example; cache is an optimization, not architecture.
- Chunked delta-rule form (UT-transform): recurrent scan is mathematically identical (reference implements both) and fully tape-differentiable; chunked form is a perf optimization.
- ROCm execution of Wick on gfx1151: ZML ROCm platform support for gfx1151 unverified; remote Wick runs CPU first. Stretch item under 8.9 if time permits.


## Sprint 3 — LoRA + trainability (user directive: Wick was always meant to support LoRA)

- [x] 8.11 Extend param-tree reflection to arrays/unions/optionals/slices — matching zml.meta.MapType. Done in grad.zig (registerLeaves/mapTensors/seedTangents), optim.zig (sgd/adamWalk), AND wick.zig jit boundary (liftWalk/lowerWalk/liftTo/hashWalk). Verified: new test trains a param struct with array+union+optional leaves end-to-end through jit+valueAndGrad+adam (donated state); loss drops >1000x, params converge to ~0. 71/71 tests pass on coast-after-3. (Full-backbone LoRA training proof follows in 8.12.)
- [ ] 8.12 LoRA in Wick: nn.LoRA (frozen base + trainable low-rank A/B, scale=alpha/r); q4.Model.hidden split so lm_head can be adapted. Demo examples/qwen4_lora.zig: frozen tiny Qwen4 backbone + LoRA on lm_head, Adam overfit a toy prompt->target, loss decreases, base bit-identical, adapter grads nonzero. Verify on coast-after-3 (124GB RAM box).
- [ ] 8.13 DESIGN.md LoRA section + BENCH note; commits with Session-Id trailer.