# TODO — Wick sprint

## **DO NOT ASK USER FOR FEEDBACK — THIS IS THE USER FEEDBACK.**
## **DO NOT ASK USER FOR NEXT STEPS — THESE ARE THE NEXT STEPS.**

Mission: JAX-inspired differentiable programming for Zig on ZML. ZML stays the
backend. Work autonomously through all phases; verify numerically; commit each
coherent unit with `Session-Id: manipulative-poetic-beaver-of-genius`.

- [x] Phase 1: investigate ZML/JAX/Candle (DESIGN.md §1)
- [x] Phase 2: architecture — trace-time tape + symbolic re-emission (DESIGN.md §2)
- [x] Phase 3: vertical slice — linreg trains, loss 5.58→2.1e-4, 6 tests pass
      incl. finite-diff (2025-12-10, commits wick 15130da / zml 0016fb15)
- [x] Phase 4: expand AD ops. Unary: exp, log, sqrt, rsqrt, sin, cos, tanh,
      abs, sigmoid, relu, gelu, silu, erf, sign. Binary/piecewise: maximum,
      minimum, pow, clamp. Reductions: maxAxis/minAxis (keepdims), softmax(axis).
      Structural: slice1d, padAxis, concat, gatherRows (embedding).
      Criteria: per-op finite-difference gradient tests through the real ZML
      compiler; broadcast/edge cases; `bazel test @wick//:test` green.
      (2025-12-10: 31 tests pass; commits 3ed6dee + Phase-4 structural commit)
      Note: gather VJP uses one-hot^T@c scatter-add (O(N*V)); a dedicated
      scatter kernel is a future optimization. pad is single-axis (padAxis).
- [x] Phase 5: transformations — vjp (pullback closure), jvp (forward tape
      walk), jit shape-keyed caching, vmap (dry-trace + batched re-emission).
      Criteria: jvp vs finite-diff directional derivatives; vjp matches grad;
      vmap of matmul/relu matches looped reference; cache hit avoids recompile.
      (2026-12-10: 46 tests pass; commits 7805657, 49c81dd, def44f2 + vmap commit.
      vmap covers elementwise/matmul/reductions/softmax/reshape/broadcast;
      structural ops under vmap panic as unsupported — future work.)
- [x] Phase 6: NN + optimizers — Linear layer + He init, MLP(sizes), Adam/AdamW
      (bias-corrected, donated moment state), end-to-end MLP regression.
      Criteria: MLP loss decreases; Adam matches hand-computed first step and
      converges on a quadratic; tests green.
      (2026-12-10: 51 tests pass; examples/mlp.zig fits sin(x), loss
      0.0553 -> 0.0001. Adam state mirrors params via MapType Tensor->Moment.)
- [x] Phase 7: INT4 quantization — blockwise symmetric packed i4 + per-block
      scales, dequant-matmul path, quantized linear inference + straight-through
      grad path. Criteria: dequant roundtrip error bounded; quantized forward
      matches dequantized reference; tests green.
      (2026-12-10: 57 tests pass; src/quant.zig. STE via tape .ste_quant with
      identity VJP/JVP. ZML's native schemes are FP4/FP8; INT4 follows the same
      blockwise conventions.)
- [x] Keep DESIGN.md log current; delete scratch files; commit at checkpoints.
