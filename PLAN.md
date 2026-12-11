# PLAN — Wick sprint (ordered)

## **DO NOT ASK USER FOR FEEDBACK — THIS IS THE USER FEEDBACK.**
## **DO NOT ASK USER FOR NEXT STEPS — THESE ARE THE NEXT STEPS.**

Build/test gate (run from zml root):
`cd zml && ./bazel.sh build @wick//:wick @wick//examples:linreg && ./bazel.sh test @wick//:test --test_output=errors`
Trajectory: 4 → 5 → 6 → 7. Phases 1–3 done (see TODO evidence).

## Phase 4 — AD op coverage
4.1 [x] Unary smooth ops: exp, log, sqrt, rsqrt, sin, cos, tanh (+ VJPs).
    Verify: finite-diff tests per op. (2025-12-10: tests 7-13 pass)
4.2 [x] Piecewise/nonsmooth: abs, relu, sigmoid, maximum, minimum, clamp, pow.
    Verify: finite-diff away from kinks; subgradient convention documented.
    (2025-12-10: tests 14-16,20-23 pass; max/min ties->a, relu mask a>0, sign'=0)
4.3 [x] Activations as compositions: gelu, silu, erf (reuse ZML forward formulas,
    record primitive ops so AD is automatic). Verify: finite-diff.
    (2025-12-10: tests 17-19 pass; erf primitive, gelu/silu compositions)
4.4 [x] Reductions: maxAxis/minAxis (keepdims) + VJP (argmax mask, tie-split);
    softmax(axis) + closed-form VJP y*(c-sum(c*y)). Verify: finite-diff; softmax
    rows sum to 1. (2025-12-10: tests 24-27 pass)
4.5 [x] Structural: slice1d, padAxis (concat-of-zeros), concat, gatherRows.
    VJPs: slice<->pad, concat->slice pieces, gather->one-hot^T@c scatter-add.
    Verify: finite-diff incl. gather repeated indices. (2025-12-10: tests 28-31)
4.6 [x] Commit Phase 4. (31 tests total green)

## Phase 5 — transformations
5.1 [x] vjp(f) returning (value, pullback). Verify: pullback(one) == grad.
    (2025-12-10: backward refactored to take seed; tests 32-33 pass)
5.2 [x] jvp via forward walk of the Wengert tape (per-op JVP rules), not
    dual tracers — reuses tape, no tensor-op changes. Verify: directional
    derivative vs finite-diff. (2025-12-10: tests 34-36 pass; distinct arg
    specs required — same zml.Tensor id cannot be two arguments)
5.3 [x] jit caching keyed by shape signature (jit(f).cached -> borrowed
    *const Exe; per-instantiation threadlocal cache; page_allocator so cached
    exes are not leak-tracked). Verify: second compile is a hit.
    (2025-12-10: test 37 pass, no leaks)
5.4 [x] vmap via dry-trace + batched re-emission (src/vmap.zig): trace f on
    example-0 slices into a scratch tape, walk forward re-emitting batched ops
    (elementwise direct, matmul->bmm, reduction axes +1, reshape/broadcast
    prepend B). Re-emitted ops record into outer tapes -> grad(vmap(f)) works.
    Verify: vmap(relu/matmul/sumAll/softmax) == looped reference; grad through
    vmap == 2x. (2026-12-10: tests 41-46 pass; bmm primitive + VJP/JVP added)
5.5 [x] Commit Phase 5. (46 tests total green)

## Phase 6 — NN + optimizers
6.1 [x] Linear layer + He init; MLP(sizes) with comptime layer tuple +
    activation. Verify: forward shapes/values vs hand loops; MLP grad
    finite-diff over all params. (2026-12-10: tests 47-49 pass; @Tuple for
    the layer tuple, std.meta.Tuple is gone in Zig 0.17)
6.2 [x] Adam/AdamW bias-corrected, donated moment state (optim.State mirrors
    param struct via zml.meta.MapType Tensor->Moment). Verify: first step ==
    hand-computed x0-lr*sign(x0); quadratic convergence. (2026-12-10: tests
    50-51 pass; donated buffers MUST be returned or deinit segfaults)
6.3 [x] MLP end-to-end example fits sin(x) (1->16->1 tanh, Adam). Verify:
    loss 0.0553 -> 0.0001 (550x). (2026-12-10: examples/mlp.zig runs green)
6.4 [x] Commit Phase 6. (51 tests total green)

## Phase 7 — INT4 quantization
7.1 [x] Blockwise symmetric INT4 quantize/dequantize (src/quant.zig): block
    along contraction axis, scale=amax/7, round-nearest-even, clamp [-7,7];
    packed i4 two-per-byte (packI4/unpackI4) + f32 per-block scales. Matches
    zml.quantization blockwise conventions. Verify: roundtrip error <= scale/2;
    pack/unpack exact. (2026-12-10: tests 52-53 pass)
7.2 [x] Quantized linear forward (dequant-matmul). Verify: matches host
    dequantized reference. (2026-12-10: test 54 pass)
7.3 [x] STE grad path (tape .ste_quant, identity VJP/JVP). Verify: forward
    snaps to int4 grid; grad of sum == ones; grad flows through quantized value
    in a loss. (2026-12-10: tests 55-57 pass)
7.4 [x] Commit Phase 7; final DESIGN.md update; goal_done. (57 tests green)
