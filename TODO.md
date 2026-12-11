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
- [ ] Phase 4: expand AD ops. Unary: exp, log, sqrt, rsqrt, sin, cos, tanh,
      abs, neg(done), sigmoid, relu, gelu, silu, erf. Binary/piecewise:
      maximum, minimum, pow, clamp. Reductions: max/min over axes (keepdims),
      softmax(axis). Structural: slice, pad, concat, gather (embedding).
      Criteria: per-op finite-difference gradient tests through the real ZML
      compiler; broadcast/edge cases; `bazel test @wick//:test` green.
- [ ] Phase 5: transformations — vjp (pullback closure), jvp (forward-mode
      dual tracers), jit shape-keyed caching, vmap (batched tracers).
      Criteria: jvp vs finite-diff directional derivatives; vjp matches grad;
      vmap of matmul/relu matches looped reference; cache hit avoids recompile.
- [ ] Phase 6: NN + optimizers — Linear layer, MLP, Adam/AdamW (bias-corrected),
      end-to-end MLP regression/classification on synthetic data.
      Criteria: MLP loss decreases; Adam matches finite-diff-free reference
      trajectory on a quadratic; tests green.
- [ ] Phase 7: INT4 quantization — blockwise symmetric packed i4 + per-block
      scales, dequant-matmul path, quantized linear layer inference +
      straight-through or dequant grad path. Criteria: dequant roundtrip error
      bounded; quantized forward matches dequantized reference; tests green.
- [ ] Keep DESIGN.md log current; delete scratch files; commit at checkpoints.
