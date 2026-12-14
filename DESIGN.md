# Wick — Differentiable Programming for Zig on ZML

> **HARD RULE 0 (user directive): NATIVE Q4 WEIGHTS — NEVER DEQUANTIZE TO FP16.**
> Packed quantized residency + integer/native-quantized compute only (i8 WMMA).
> In-kernel dequant-to-f16 + f16 MAC is forbidden; "integer later" is not compliance.
> See AGENTS.md HARD RULE 0. Any section below describing f16-dequant weight paths
> is historical, not the target design.

Status: **All phases (1–7) complete and verified** — full AD op coverage,
composable transformations (`grad`/`valueAndGrad`/`vjp`/`jvp`/`jit` caching/
`vmap`), NN layers (`Linear`, `MLP`) + bias-corrected Adam/AdamW with donated
state, an end-to-end MLP example fitting sin(x) (loss 0.0553 → 0.0001), and
INT4 blockwise symmetric quantization (packed i4 + per-block scales,
dequant-matmul, straight-through grad). 57 passing numerical tests through the
real ZML compiler (finite-diff gates, no leaks). ZML remained the backend
throughout — no kernel/compiler/device reimplementation.
This is the living design document. Decisions are recorded with rationale;
incorrect assumptions from the original spec are called out explicitly.

## 1. Investigation findings (Phase 1)

### ZML as it actually is (checkout `zml/`, commit 159d5145, Zig 0.17.1, Bazel)

ZML today is an **inference stack** (its own words, `docs/learn/concepts.md`).
There is **no autodiff, no optimizer, no training loop** anywhere in the tree
(verified by grep). The NN layer (`zml/nn/nn.zig`) is inference-oriented:
Linear, TokenEmbedding, LayerNorm, rmsNorm, rope, scaledDot/attention,
activations, upsample/resize. Quantization (`zml/quantization/`) already
supports packed sub-byte weights (i4, fp4) with per-block scales.

Core facts that shape our architecture:

* **`Tensor` is a symbolic value, not data.** `zml/core/tensor.zig`:
  `Tensor = { id: Id (unique u64), _shape: Shape, _value: ?*const mlir.Value }`.
  `Shape` carries dims, dtype, *dimension tags*, and sharding. Outside a
  compilation a Tensor is pure metadata (used to describe exe inputs).
* **Compilation = tracing a Zig function.** `platform.compile(alloc, io,
  model, .forward, args_spec, opts)` → `Compiler.compile` → `emitMlir`:
  creates one MLIR block, registers input tensors as block arguments, then
  simply *calls the user function* with `Compiler.current()` active
  (thread-local). Every `Tensor` method emits StableHLO ops into the current
  block **immediately** (`binaryOp`, `dotGeneral`, `broadcast`, ... all end in
  `.appendTo(currentBlock())`). There is no intermediate graph data structure
  in ZML, no op dispatch hook, and no tape. The "graph" is the MLIR block.
* **Consequence (key architectural insight):** a function transformation in
  Wick is just a Zig higher-order function that wraps the traced function.
  Reverse-mode AD can record a tape *during* tracing and then emit backward
  ops into the *same* MLIR block, because tracing is ordinary Zig code and
  the block stays open until the function returns. No ZML modification is
  needed for AD. This validates the spec's central hypothesis.
* **Broadcasting is tag-based and restrictive.** `binaryOp` requires equal
  shapes, or matching tags with `canBroadcastTo`, or scalar-vs-tensor.
  NumPy-style implicit broadcasting is *not* general. Wick must materialize
  broadcasts explicitly (and track them for gradient reduction).
* **`dot` is tag-contracting; `dotGeneral(lhs, rhs, contracting, batching)`**
  takes explicit axis pairs — the right primitive for Wick matmul.
* **Execution:** `Exe` wraps a PJRT loaded executable. `Buffer` = device
  memory; `Slice` = host bytes + shape; `Bufferized(T)` mirrors a struct of
  Tensors into a struct of Buffers. `FnExe(f)` gives typed Input/Output.
* **Donation already exists.** `Tensor.reuseBuffer(origin)` marks
  input→output buffer aliasing (`tf.aliasing_output`); `Exe.Runner.run`
  destroys donated input handles and fills output destinations in place.
  This is exactly what a compiled training step needs: params in, updated
  params out, **zero host/device transfers per iteration**.
* **PJRT plugins are prebuilt** (`mirror.zml.ai/plugins/...` for CPU and
  CUDA, hermetic CUDA redist). Building Wick does **not** require building
  XLA. Local hardware: RTX 3070 Ti Laptop (CUDA target available), CPU
  fallback always available.
* **I/O:** safetensors registry + `io.Loader`/`TensorStore` for weights;
  `Buffer.fromSlice` / `Buffer.toSliceAlloc` for host transfer.
* **Zig 0.17 `std.Io`** is threaded through every API (compile, call,
  buffers). Wick follows the same convention.

### JAX programming model (what we take, what we leave)

JAX traces Python functions into a functional IR (jaxpr), then implements
`grad/jvp/vjp/vmap/jit` as *transformations of that IR*, with lowering to
StableHLO at the end. `grad` = `jvp` + partial-eval transpose; `vmap` =
batching interpreter; `jit` = trace + compile + cache. Transformations
compose because they all consume/produce the same IR.

We take: **transformations are composable operations on functions**, leaves
are marked explicitly (JAX differentiates w.r.t. arguments; Candle marks
`Var` nodes), reverse mode accumulates cotangents over a topologically
ordered tape, broadcasting gradients reduce over broadcast axes.

We leave: Python-style runtime dispatch, pytrees (Zig structs + comptime
reflection replace them), and a separate IR *for now* (see §2 decision).

### Prior art / alternatives considered

* **Candle** (`candle/candle-core/src/backprop.rs`): eager tensors, tape of
  `Op` enums attached to nodes, `sorted_nodes` topo-walk, `broadcast_back`
  for reduction. Good reference for VJP rules and gradient accumulation,
  but its eager model is wrong for us: ZML has no eager kernel dispatch.
* **Enzyme-JAX / Enzyme-MLIR**: compiler-level AD on MLIR/StableHLO.
  Powerful (differentiates through control flow, custom C++), but requires
  injecting C++ passes into ZML's pipeline — a heavy dependency that
  violates "ZML is the backend, don't recreate compiler infrastructure".
  Rejected as the primary mechanism; remains a possible future escape hatch
  for differentiating opaque fused kernels.
* **Direct MLIR-block differentiation** (walk the emitted StableHLO ops,
  reverse them): feasible since the block is linear SSA, but fragile —
  ZML emits sharding constraints, converts, custom_calls, and region ops
  (reduce/while/scatter bodies) that an AD pass would have to understand.
  Rejected in favor of recording at the Wick API level where semantics are
  known exactly.
* No existing Zig AD-on-ZML project was found (web search); the space is open.

## 2. Architecture (Phase 2)

Three layers, one direction of dependency: `nn → grad/tensor → zml`.

```
wick.zig            public namespace
├── tensor.zig      wick.Tensor: tracing wrapper over zml.Tensor + tape hooks
├── tape.zig        Wengert tape: nodes, ops, reverse traversal (grad/vjp)
├── grad.zig        grad / valueAndGrad / vjp / jvp function transformations
├── jit.zig         thin typed wrapper over platform.compile / FnExe
├── nn.zig          Linear, Embedding, norms, activations, attention, ...
├── optim.zig       SGD, Adam, AdamW (state as tensors, compiled updates)
└── quant.zig       (later) blockwise INT4 symmetric, packed, per-block scale
```

### Differentiation representation — decision

**Chosen: trace-time Wengert tape whose backward pass emits ordinary forward
ops ("tape + symbolic re-emission"), with no separate IR in v1.**

* `wick.Tensor` wraps `zml.Tensor` plus a tape-node id. Every Wick op
  (a) calls the underlying ZML op — MLIR is emitted immediately and ZML
  does all shape inference, (b) appends `{op, inputs, output, attrs}` to the
  active tape (if any).
* `grad(f)` returns a comptime-generated function-like struct. When traced
  inside `platform.compile`, it: opens a tape, traces `f` with argument
  tensors registered as leaves, then walks the tape in reverse, building
  cotangent `wick.Tensor`s **using the same Wick ops**. Backward ops are
  therefore themselves recorded by any *outer* tape → **higher-order
  differentiation works by construction** (`grad(grad(f))`), satisfying
  design principle 7 without extra machinery.
* Gradient accumulation: a node's cotangent is the sum of contributions
  from all consumers (handles shared params, multiple consumers, diamonds).
  Disconnected nodes get zero cotangent lazily (no ops emitted for
  unreachable subgraphs).
* Broadcasting: Wick binary ops compute the NumPy broadcast shape, emit
  explicit `broadcast`/`broadcastLeft` to equal shapes before the ZML op,
  and record per-input broadcast axes; the VJP reduces (sum) cotangents
  over exactly those axes and reshapes back. This sidesteps ZML's
  tag-restrictive broadcasting entirely.
* Differentiation metadata (tape) lives in a Wick-owned arena, keyed by
  tape-node ids — never by MLIR pointers. ZML keeps sole ownership of MLIR
  values, contexts, executables. Tapes are freed when the transformation
  returns; only the emitted MLIR survives.

Why not a separate functional IR (full jaxpr analog)? It is the cleaner
long-term design for `vmap` (IR rewriting) and checkpointing, but it doubles
every op's plumbing (shape rule + emitter + VJP) and re-implements shape
inference ZML already does. The tape design gets higher-order AD for free
and delegates all shape/dtype work to ZML. `vmap` is implemented
functorch-style (src/vmap.zig): dry-trace `f` on example-0 slices into a
scratch tape, then walk it forward re-emitting batched ops seeded with the
real batched inputs — no IR required. Re-emitted ops record into outer
tapes, so `grad(vmap(f))` composes by construction. If we later hit a wall (e.g. rematerialization
needs graph surgery), introducing an IR is an additive refactor: the tape
already *is* a linear SSA IR; we would just defer emission.

### Compilation & execution

* `jit` is intentionally thin: ZML's `platform.compile` already traces,
  compiles, and caches nothing per-call. Wick adds typed ergonomics
  (`FnExe`-based) and shape-keyed caching of compiled executables.
* Training step pattern (milestone 1):

  ```zig
  fn trainStep(p: Params, x: T, y: T) struct { Params, T } {
      const loss, const grads = valueAndGrad(lossFn)(p, x, y);
      const p2 = sgdUpdate(p, grads, lr);   // each field .reuseBuffer(p.field)
      return .{ p2, loss };
  }
  ```
  Compiled once; per iteration `Runner.run` swaps donated param buffers in
  place on device. Only the scalar loss is read back (optionally).
* No eager mode. Numerical tests compile tiny functions on the CPU platform
  and compare against host-side finite differences. This keeps one code
  path (design principle 3) and makes tests exercise the real compiler.

### NN / optimizers

* Layers are plain structs of `wick.Tensor` (or `zml.Tensor` for
  inference-only weights), `forward` methods — mirroring ZML conventions so
  `Bufferized` and safetensors loading keep working.
* Optimizer state is a struct of tensors; `init` builds symbolic state,
  `update` is a pure function `(params, grads, state) -> (params, state)`
  compiled into the step. Adam/AdamW follow Optax's scale-by-bias-correction
  formulation.

## 3. Risks

1. **Tag/shape friction at emission.** ZML ops assert on tags/shapes in
   debug mode. Mitigation: Wick emits fully-explicit shapes/broadcasts;
   early smoke test compiles a trivial add to validate the emission path.
2. **`reuseBuffer` propagation through struct returns.** Donation must
   propagate to *each* output field; verify with a two-iteration loop that
   buffers are actually donated (no growth in device memory).
3. **Bazel integration.** zml is a bzlmod root with many overrides that
   only apply at the root. Wick sources live in `wick/` (this repo); the
   zml checkout gets a minimal, documented `bazel_dep(wick)` +
   `local_path_override` so builds run from the zml root with all its
   overrides intact. (Alternative — wick as root copying zml's overrides —
   rejected as fragile.)
4. **Numerical correctness of broadcast reductions** — the classic AD bug
   farm. Mitigation: finite-difference tests per op, incl. rank-changing
   broadcasts, before any NN work.
5. **ZML API drift** (young, fast-moving repo, Zig 0.17 std.Io churn).
   Mitigation: pin the checkout; keep the Wick↔ZML surface small.

## 4. Implementation sequence

1. [x] Investigate ZML/JAX/Candle; establish architecture (this doc).
2. [x] Build integration: wick module builds against zml; smoke test
       compiles & runs on CPU (4-device replicated mesh).
3. [x] Vertical slice: tape + grad for {add, mul, sub, div, matmul, sum, mean,
       square, neg, transpose, reshape, broadcast, convert}; SGD; compiled
       linear-regression training loop (donated param buffers, zero host
       round-trips); loss 5.58 → 2.1e-4, weights/bias recovered;
       finite-difference gradient check passes. (Phase 3 gate met.)
4. [x] Expand AD coverage (Phase 4 list) + edge-case tests (shared params,
       multiple consumers, disconnected nodes, nested composition,
       grad-of-grad). (31 tests green; commits 3ed6dee, 0ba26fc.)
5. [x] `valueAndGrad`/`vjp` (pullback owns tape), `jvp` (forward tape walk,
       not dual tracers), `jit` shape-keyed caching, `vmap` (dry-trace +
       batched re-emission). (46 tests green; commits 7805657, 49c81dd,
       def44f2 + Phase-5.4 commit.)
6. [x] NN layer (`Linear`, `MLP(sizes)`) + bias-corrected Adam/AdamW with
       donated moment state; MLP end-to-end example fits sin(x). (51 tests
       green; examples/mlp.zig loss 0.0553 → 0.0001.)
7. [x] Quantization subsystem (INT4 symmetric blockwise, src/quant.zig) —
       packed i4 + per-block scales, dequant-matmul, STE grad via a dedicated
       tape op; no AD-layer compromises. (57 tests green.)

## 5. Log of corrected assumptions

* Spec assumed ZML might need graph-construction changes for AD — it does
  not; tracing is plain Zig and the block stays open (verified in
  `Compiler.emitMlir`).
* Spec's `zml.Tensor`-returning `grad(loss_fn)` sketch doesn't fit Zig/ZML:
  transformations are comptime higher-order functions returning typed
  callables; gradients are returned as structs mirroring the input struct
  (comptime reflection over Zig structs replaces pytrees).
* ZML has no `Context` object à la old candle-era ZML; the compilation
  context is `Compiler` (thread-local current), created per compile call.
* **`zml.Tensor.sum` is keepdims** (reduced axis → 1, rank preserved). The
  first `unbroadcast` used `while (rank > target.rank) sumAxis(0)` to drop
  leading axes — but keepdims never lowers rank, so this was an **infinite
  loop** whenever a cotangent had to reduce rank (the bias `[1]` case). It
  spun at 100% CPU growing the tape (~1 GB) and looked like a compiler hang.
  Fix: after each leading-axis sum, `reshape(dims[1..])` to squeeze it. This
  is why matmul-only and square-mean grads compiled fast but the bias loss
  hung. Lesson: never assume a reduce lowers rank; check keepdims semantics.
* **`grad` requires scalar output (JAX semantics).** `grad(grad(f))` for
  vector `x` is not directly well-typed: the inner `grad(f)` returns a vector,
  so the outer `grad` needs a scalar. The Hessian-diagonal idiom is
  `grad(x => grad(f)(x).sumAll())`. The higher-order test was corrected to
  sum the inner gradient; it still exercises the tape-stack (outer tape
  records the inner backward ops), which is the real higher-order mechanism.
* **Nominal struct typing at the jit boundary.** `MapType` produces anonymous
  struct types; a locally-declared `P` is not interchangeable with
  `Lowered(P)`. Executable specs must be typed `wick.Lowered(P)` (as linreg
  does) or `@call`/`compileFn` reject them.
* **Phase 4/5 op-coverage lessons.** `zml.Tensor.sum/max/min` are keepdims;
  `unbroadcast` must `sumAxis(0)` then `reshape(dims[1..])` to squeeze.
  `cmp` takes uppercase Direction and only auto-broadcasts scalars. Zig union
  multi-case capture (`.max, .min => |s|`) needs identical payload types, so
  max/min share a named `tape.AxisReduce`. gather VJP is one-hot^T@c
  scatter-add (O(N*V); a dedicated scatter kernel is future work).
* **jvp is a forward tape walk, not dual tracers.** Because the tape is a
  linear SSA record, forward-mode just walks it in order applying per-op JVP
  rules — no tensor-op changes, no second tracer type. Reverse and forward
  share the same tape and op inventory.
* **Each executable argument needs a DISTINCT spec tensor.** Passing the same
  `zml.Tensor` as two arguments panics "already been used once as an argument"
  (duplicate SSA id). jvp tests use separate `x_spec`/`t_spec`.
* **Cached executables must dodge the testing allocator.** `jit(f).cached`
  compiles with `std.heap.page_allocator`, not the tracking allocator: cached
  exes live for the program and are never freed, so the testing allocator's
  leak check would otherwise fail every test that touches the cache.
* **vmap dry-trace leaves are created BEFORE pushing the scratch tape.** The
  example-0 `slice1d(0,0,1).reshape(...)` leaves have real MLIR values (so ops
  don't panic) but are recorded only by outer tapes, where they are dead code
  (DCE'd). The scratch tape records `f`'s structure; re-emission then produces
  the live batched ops. Dead dry-trace nodes in outer tapes are harmless
  because `backward` skips any node without a cotangent (`orelse continue`).
* **vmap batching rules.** Elementwise ops apply directly (batch preserved);
  constants stay unbatched and rely on Wick's explicit NumPy broadcast;
  matmul -> bmm (broadcasting an unbatched operand over B first); sum/mean/
  max/min/softmax axes shift +1 to keep the batch axis; reshape/broadcast
  prepend B. mean re-emits as shifted-axis sum then scale(1/count) and
  reshapes to the target (handles meanAll's rank-0 output). Structural ops
  (slice/concat/gather) and bmm-under-vmap panic as unsupported — future work.* **Phase 6 NN/optimizer lessons.** Zig 0.17 removed `std.meta.Tuple`; the
  builtin `@Tuple(&types)` constructs a tuple type (used for MLP's layer
  tuple, with `@splat(Linear)` for the homogeneous field types). Optimizer
  state mirrors the param struct via `zml.meta.MapType(Tensor, Moment).map(P)`,
  so `grad`/`sgd`/`adam` all recurse it uniformly. **Donated buffers must be
  returned as outputs:** `adam` calls `reuseBuffer` on param/moment/step
  inputs; if a donated output is dropped, the input buffer is consumed by PJRT
  and a later `deinit` segfaults. Multi-output steps must use a `runner`, not
  `exe.eval` (which asserts a single output). Adam bias correction uses a
  runtime scalar `step` tensor (`t = step + 1`, `1 - beta^t` via `pow`), so the
  step threads through the compiled loop without recompilation.* **Phase 7 quantization lessons.** ZML's native quantization schemes are
  FP4/FP8 (nvfp4/mxfp8/...); there is no INT4 scheme, so Wick's INT4 follows the
  same *conventions* (block along the contraction axis, per-block scale =
  amax/max, symmetric clamp + round-to-nearest, dequant = q*scale) rather than a
  ZML scheme. Symmetric INT4 uses [-7,7] (not [-8,7]) with scale = amax/7, so
  the roundtrip error is bounded by half a step (scale/2). Quantized values are
  held as i8 and packed two-per-byte with nibble AND/mask + shift; unpack
  sign-extends nibbles >= 8. `packed` is a Zig keyword — not a valid identifier.
  Runtime i64 dims need `@divExact`, not `/`. The STE is a single tape op
  (`.ste_quant`) whose forward emits quantize+dequantize via raw zml ops (so it
  does not pollute the tape) while its VJP/JVP are the identity — gradients pass
  straight through the non-differentiable rounding. Adding a tape op requires
  updating every `switch (node.op)`: backward, jvp, and vmap's batchOp.

## 6. Qwen4-35B-A3B case study (sprint 2)

A full text-decoder implementation of HF `Qwen/Qwen4-35B-A3B` (`model_type
qwen4_moe`) lives in `src/models/qwen4.zig`, exercised by a tiny config in
tests and `examples/qwen4.zig`. It is the largest end-to-end model on the tape
and stress-tested every transformation. Ground truth: HF `config.json` +
transformers `modeling_qwen4_moe.py`.

### Architecture → Wick mapping

40 layers = 10 × (3 × GatedDeltaNet → MoE + 1 × QwenSparseAttention → MoE),
hidden 2048, hyper-connections `hc_count=4` (lowrank 256).

* **GatedDeltaNet** (linear attention): 16 QK / 32 V heads dim 128; depthwise
  causal conv k=4 (+silu) implemented as a sum of shifted slices (`causalConv1d`);
  `beta=sigmoid(b)`, `g=-exp(A_log)·softplus(a+dt_bias)`; q/k l2norm, q/√dk;
  the **gated delta rule in recurrent form** — a trace-time Zig loop over T
  updating state `S[B,nv,dk,dv]`: `S←S·exp(g_t)`, `delta=(v_t−S·k_t)·beta_t`,
  `S←S+k_t⊗delta`, `out_t=S·q_t`. RMSNormGated (plain w, sigmoid z gate) then
  out_proj. The recurrent scan is mathematically identical to the reference's
  chunked UT-transform form and is fully tape-differentiable (the loop unrolls
  into SSA); chunking is a perf optimization, deferred.
* **QSA**: 16 Q / 2 KV heads dim 256; partial RoPE rot=64 theta 1e7
  (rotate_half, half-split); per-head q/k RMSNorm(1+w); q_proj emits 2× width
  (query+gate), sigmoid output gate; GQA via `repeatInterleave`.
* **Indexer**: 4 Q / 1 K heads dim 128; compress ratio 4 (group mean → norm →
  RoPE at group start); `scores=relu(q·k).sum(heads)/√128`; causal
  complete-groups-only (`g < (t+1)/4`); top-k budget/4 groups expanded to tokens
  plus the unfinished-group tail; −1 padding. **Ceil groups**: `G=ceil(T/ratio)`
  with the trailing incomplete group zero-padded (`padAxis`), matching the
  reference `prepare_compression_groups`; the causal mask never selects it, so
  any T works (needed for greedy re-prefill).
* **MoE**: 256 experts top-8 (softmax, `norm_topk_prob`) + 1 shared expert
  (512, sigmoid-gated); expert SwiGLU inter 512. **Dense-compute tradeoff**: all
  experts run on all tokens via `bmm` over the expert axis, combined with a
  one-hot(topk)·weights routing mask. This is differentiable w.r.t. router
  probs (the gather/scatter top-k route is not) at **E× compute cost** — the
  example-friendly equivalent of the reference's per-expert token gather.
* **GatedResidual hyper-connections**: group-RMSNorm(1+w) over the 4 branches;
  `mix=sigmoid(up(silu(down/hc)))` mean over branches; `inject=2·sigmoid(W·
  normed/hc)`; `residual = hyper_input + block⊗inject`. Embeds tiled ×4 at
  entry; final mixer (no inject) → lm_head 248320.
* Text-only positions: the three M-RoPE grids coincide, so mrope recomposition
  is the identity and partial RoPE reduces to standard.

### New tape ops (8.5)

`topk` (last-axis; i32 indices no-grad, values VJP via one-hot scatter-add, JVP
via mask-gather), `iota` (typed constant), `cmp` (bool, no-grad), `select`
(grad routed to the chosen branch). Composites `softplus`, `l2norm`,
`repeatInterleave`. concat limit raised 16→512. Each new op updated **all three**
`switch(node.op)` sites (backward, jvp, vmap).

### Weight init on the tape

`constantTensor` emits MLIR and must run **inside a trace** (needs
`Compiler.current()`), so `q4.init` is called within the traced closure.
`randTensor`/`constTensor`/`A_log` all route through `tapedConst`, which embeds
the constant **and records a `.constant` tape node** — backward skips constants
for gradient but can still reference them as operands (an untaped `fromZml`
weight is `EXTERNAL` and panics `tape.operand` in matmul/bmm backward). An
optional dump hook (`dumpWeightsTo`/`stopDump`) writes every constant in creation
order for the torch parity check.

### Verification

* 70/70 tests pass on coast-after-3 (tiny full forward at T=8 and T=10, MoE
  grad-to-input, plus the op unit tests).
* **PyTorch parity** (`bench/qwen4_ref.py`, mirrors Wick op-for-op, loads the
  dumped seed-42 weights): **max|Δ| 6.7e-8**, mean 1.2e-8 on [8,32] logits —
  f32 rounding. Gate was 1e-3.
* `BENCH.md`: Wick compiled CPU prefill ≈4.2× torch eager on the same tiny
  graph; decode is compile-bound (no KV cache); llama.cpp/inkspren engine-level
  reference numbers on the box.

### Sprint-2 corrected assumptions

* **`bmmNd` must broadcast only b's *leading* dims to a's**, keeping b's own
  `[k,n]`. Broadcasting b to a's full shape forces b's last dim to a's last dim
  (k vs n) and panics in the indexer score matmul.
* **`cmp` requires matching dtypes** (`broadcastShape` asserts it). A bool
  membership mask must be `.convert(.i32)` before `sumAxis` + integer `cmp`.
* **Zig 0.17 removed `std.fs.cwd()`.** File IO is `std.Io.Dir.createFile(.cwd(),
  io, path, .{})` / `file.writePositionalAll(io, bytes, 0)` / `file.close(io)`;
  the dump hook stores `io` in a file-scope var. `Buffer.getValue(T)` returns T
  **by value** — `std.mem.asBytes(&result)`, not `asBytes(result)`.
* **`A_log` is created before the linear-mixer projection literals** in
  `initLayer`, so it is first in the weight dump order for linear layers; the
  torch loader mirrors this exact creation order.

## 7. Trainability & LoRA (sprint 3)

The user directive: Wick was always meant to support LoRA, and the box
(coast-after-3, Strix Halo, 124 GB RAM) can train it. Sprint 3 makes the full
Qwen4 architecture trainable and demonstrates LoRA fine-tuning end-to-end.

### Param-tree reflection over containers

`zml.meta.MapType(Tensor, Moment).map(P)` already maps structs, unions, arrays,
slices and optionals at the **type** level (so `optim.State(Model)` was always
correct). The gap was the **runtime** recursion, which walked only `.@"struct"`
+ `Tensor`. The full `q4.Model` has `layers: []const Layer` (slice),
`Layer.mixer: union(enum){linear, full}` (union) and `GatedResidual.inject_w:
?Tensor` (optional), so three runtime walkers needed the same container cases:

* `grad.zig` — `registerLeaves`, `mapTensors`, `seedTangents`.
* `optim.zig` — `sgd`, `adamWalk` (state rebuilt via `@unionInit` / `@field` /
  slice alloc, mirroring the param tree).
* `wick.zig` jit boundary — `liftWalk`, `lowerWalk`, `liftTo`, `hashWalk` (so
  containers cross the compile/lift/lower seam and the shape-cache key).

Union case: `switch (v) { inline else => |payload, tag| @unionInit(T,
@tagName(tag), ...) }`; optional: `if (v) |p|`; slice: `for` + `page_allocator`
alloc. Verified by a regression test that trains a param struct with
array+union+optional leaves through `jit`+`valueAndGrad`+`adam` (donated moment
state): loss drops >1000×, params converge to ~0. **71/71 tests pass.**

### LoRA

`nn.LoraPair{ a: [in, r], b: [r, out] }` with `apply(x) = (x @ a) @ b *
(alpha / r)`; `nn.LoraLinear(r, alpha)` wraps a **frozen** base plus the
trainable pair; `nn.initLora` sets `a ~ N(0, 1/in)`, `b = 0` so the initial
adapter delta is zero (adapted output == base bit-for-bit at step 0).

`q4.Model.hidden(ids) -> [T, H]` is split out from `forward`; `forward =
dense(hidden, lm_head)` and `dense` is now `pub`, so an adapter can sit at the
head without touching the backbone.

### Demonstration — `examples/qwen4_lora.zig`

The tiny Qwen4 backbone (embed, layers, final_mix, lm_head) is embedded as
trace-time **constants** (`tapedConst`, no gradient) and never updated. A LoRA
adapter on `lm_head` (`a:[16,4]`, `b:[4,32]`, rank 4, alpha 8) is the **only**
trainable parameter — a buffer input Adam updates with donated moment state.
The whole step (frozen forward + adapter + stable next-token cross-entropy +
`valueAndGrad` + Adam) compiles once; 300 iterations run on device with no
recompilation. Overfits a toy prompt → target next-token sequence.

**Verified on coast-after-3:**

* cross-entropy loss **3.459363 → 0.000010** (~345000× reduction);
* adapter `grad_norm = 0.0702` at step 0 (non-zero adapter gradients);
* frozen base logits **bit-identical across all 300 iterations** (the backbone
  is genuinely frozen — only adapter buffers are donated/updated);
* adapter `b` moved off its zero init (128/128 entries non-zero).

This is the concrete answer to "can we do LoRA with Wick on the box": yes —
real architecture, real reverse-mode AD, real Adam, frozen base + trainable
low-rank adapter, all compiled to StableHLO and run on the box.

### Sprint-3 corrected assumptions

* **Each exe arg leaf needs a DISTINCT spec tensor.** Reusing one `zml.Tensor`
  spec across multiple leaves panics `Tensor ... has already been used once as
  an argument` (the compiler tracks specs by id). Give every leaf its own
  `.init(...)`.
* **The jit boundary is a separate recursion from grad/optim.** Extending
  `grad.zig`/`optim.zig` alone is not enough — `liftWalk`/`lowerWalk`/`liftTo`/
  `hashWalk` in `wick.zig` must also handle the container, or the value never
  crosses the compile seam.
* **Zig 0.17 test runner takes no name filter** (rules_zig `test_runner`);
  run the whole suite via `bazel test`. A runtime `for` over a tuple literal
  needs `inline for` (comptime field index); pointer-capture `|*b|` over a
  tuple of values is illegal — iterate a tuple of pointers instead.

## 8. Incremental decode & state (sprint 4 / 10.2)

### State design — `DecodeState`

One compiled `Model.step(st, ids[1]) -> {st, logits[1,V]}` graph carries all
recurrent state; weights stay trace-time constants. Per layer:

* **GatedDeltaNet (30/40 layers):** `LinearState{S[B,nv,dk,dv], conv[B,K-1,P]}`.
  Per token: `S *= exp(g); delta = (v - S^T k) * beta; S += k ⊗ delta;
  out = S^T q`. Conv window rolls by concat: `concat(st.conv.slice1d(1,1,K-2),
  new_qkv)` — **K-2, not K-1** (the new token occupies the last slot). State is
  O(1) in sequence length.
* **QSA (10/40 layers):** `FullState{K,V,kgr,psum}`. K/V rows appended at `pos`
  via `writeRow` — a position-mask `select` (the tape has NO scatter /
  dynamic-update op, so decode needs no new tape op). The indexer compresses
  incrementally: `psum` accumulates raw k; a group completes when
  `(pos+1) % ratio == 0`, its candidate key is written at `g_write = pos/ratio`
  via mask (masked out until complete), `psum` resets. Top-k over
  `kG = min(budget/ratio, MAXGROUPS)` groups + tail, expanded to token mask.
* `DecodeState{layers: []LayerState, pos}` — `LayerState = union(enum){linear,
  full}`. **`layers` must be a mutable `[]` slice** (not `[]const`) so buffers
  can be filled/deinited across steps. `pos` advances by 1 per step;
  `ropeTablesAt(offset)` gives runtime-position RoPE.

### Verification strategy

Two gates against greedy re-prefill of the full sequence (`qwen4_decode.zig`):
sparse budget=8 asserts generated tokens match (logit diff 0.00355 is top-k
flipping on FP near-ties between sequential and tree group means); dense
budget=MAXLEN asserts logits bit-exact (CPU 6e-8, ROCm 2.3e-7), proving
`step == forward` mathematically. Decode compiles once; re-prefill recompiles
per length, so the tok/s ratio (~6000×) overstates the structural win — the
real win is O(1) linear-layer state.

### Sprint-4 corrected assumptions (10.2)

* **Latent gate bug:** `GatedDeltaNet.forward` used `z.transpose(.{0,2,1,3})`
  (head-major) while `core` is time-major — misaligned for T>1, coincident at
  T=1. Sprint-2 parity passed because the torch ref had the SAME bug. Fixed to
  `z.reshape(.{B*T*nv,dv})` in both; parity re-verified 5.96e-8 at T=8.
  Lesson: parity against a reference only proves the two agree, not that
  either is right — decode-vs-forward cross-checks catch what shared-bug
  parity cannot.
* **Comptime-generic jit fns:** `fn StepFn(comptime b: i64) type { return
  struct { pub fn f(...) ... }; }` then `wick.jit(StepFn(b).f)` — return the
  struct TYPE; `.f` is a fn value, not a type. Anonymous struct return types
  are nominal: construct `.{.st=..., .logits=...}` explicitly at the boundary.
* **Buffer-facing state:** use `zml.meta.MapType(Tensor, zml.Buffer).map(T)`
  for the executable IO struct (`Lowered(T)` maps to zml.Tensor leaves, which
  is the SPEC side). `Results.fill` needs slice fields pre-allocated with
  correct union tags; deinit old inputs manually (no implicit donation).

## 9. Inference server (sprint 10.5)

`examples/qwen4_server.zig` turns the verified decode path into an
OpenAI-compatible endpoint. The design lesson is **encapsulating the
state-threading driver into an `Engine`**: the bench `main` inlines weight
load, exe compile, and the re-prefill/spec loops; the server lifts these into
`Engine.init` (load + upload + compile once), `Engine.reset` (zero
recurrent/KV/PLE/MTP state per request), `Engine.prefill` (T=1 step-path
re-prefill filling state + MTP), and `Engine.specGenerate` (MTP draft + T=2
verify, emitting committed tokens to a `TokenSink`). The sink abstraction
(`ctx + emit fn + stop flag`) serves both non-stream (collect to a list) and
stream (write SSE chunks to `std.http.BodyWriter`) without duplicating the
decode loop.

* **Tokenizer:** gpt2 byte-level BPE from GGUF vocab+merges (`src/tokenizer.zig`):
  byte-encode -> pretokenize -> ranked merges -> ids; decode inverse-byte-encodes.
  Special tokens (im_start/im_end) are inserted as single ids, content tokenized
  as plain text (no special-token injection).
* **HTTP:** `std.Io.net.IpAddress.listen` + `std.http.Server.init(reader,writer)`;
  `receiveHead` routes, `readerExpectNone().readAllocAll` reads the body,
  `respond` (non-stream) / `respondStreaming` (SSE). `created` uses the `.real`
  (Unix epoch) clock.
* **Shutdown:** `std.process.exit(0)` after the selftest avoids the ROCm runtime
  `atexit` spin that the bench driver hits after its leak dump.
* **Correctness:** `WICK_SELFTEST=1` replays the France prompt and asserts the
  GREEDY32 stream — the same gate as the bench, so the server inherits the
  verified numerics.

## 10. Quantized weight leaves QW (sprint 10.7)

`QW{q: Tensor, s: ?Tensor, red: u3, rep: i64}` is a weight leaf that stores i8
values plus f16 scales and dequantizes in-graph:

```
dequant = q.convert(f16).mul( scales.broadcastTo(q.shape) )
```

`s == null` is the identity (plain f16/f32 weight), so the f16 path and the f32
parity tests are untouched. `dense(x, w: anytype)` comptime-dispatches a QW to
`dense(x, w.dequant())`; the MoE decode path gathers only the top-k experts'
i8 rows (`gatherExpert`) and dequantizes just those. Because QW is an ordinary
struct of `Tensor`/`?Tensor` leaves, **param-tree reflection, `wick.lower`,
`BufTree`/`uploadTree`, and exe arg-flattening handle it with no special
casing** — a `{q,s}` leaf flattens to two device buffers automatically.

Scales are per-output-channel (`s.dim(red)==1`, a plain broadcast) or group-wise
(`s.repeatInterleave(red, rep)`). The loader's `finishQW` quantizes the f16
Wick-layout bytes at load (max-abs per group, round-to-nearest i8), emitting q
then s in declaration order.

**The lesson (BENCH §10):** XLA fuses a per-channel scale broadcast into the
gemm operand load, but a group-wise `repeatInterleave` (reshape→broadcast→
reshape) breaks that fusion and materializes a full f16 temp. On the
routed-expert gather→bmm path, quality-preserving group-wise i8 is *slower*
than f16, and fast per-channel i8 loses quality. Extending per-channel i8 to
all dense projections (10.8b) fuses and is faster, but *also* flips greedy
argmax (quality gate failure at token 12) for only +0.7 tok/s. **i8
requantization of q4_K weights loses decode quality on this model regardless
of subset.** Final semantics: `WICK_I8=1` quantizes **lm_head only** (`t2q`,
per-channel, GREEDY32 bit-exact, speed-neutral, −0.5 GB resident); dense and
expert weights stay f16 `QW{s=null}`. The QW machinery remains for future
native-quantized-gemm backends. Quantization granularity is a fusion question
on this backend, not just a precision question.

## 11. Grouped MoE prefill + decoupled MTP catch-up (sprint 10.10)

Prefill throughput is weight-traffic-bound: the decode-style `step2` MoE gathers
each token's top-8 experts independently, so expert traffic scales with the chunk
width C and prefill plateaued at ~61 tok/s. `MoE.grouped(x, comptime cap, cfg)`
reads each expert weight **once** per chunk:

1. `argsort` tokens by expert id (stable); per-expert counts via one-hot sum.
2. Exclusive-prefix start offsets via a triangular matmul (`.LT` — `.GT` gives a
   suffix sum and mis-dispatches); `slot = rank - start[expert]`.
3. `flat_idx = expert*cap + slot`; **single-axis** `scatterSlices` with
   `update_fn=increment` dispatches tokens into a capacity-padded `[E*cap, H]`
   buffer (the untagged multi-axis scatter miscomputes the update kind → MLIR
   rank error). Overflow slots (`slot >= cap`) are dropped; cap=32 >> max tokens
   per expert at C<=256.
4. One batched gate_up/down bmm over `[E*cap, H]`, then `gatherRows` back and a
   weighted scatter-add per token (router probs).

`{Gdn,Qsa}PrefillG(cfg, C, cap)` wrap the same mixer/state math as `Prefill` but
call `grouped`. The server uses one C=256 grouped tier + T=1 tail.

**Decoupled MTP catch-up.** The chunk loop no longer runs MTP per token.
`prefillChunk`/`prefillOne` append the f32 residual rows (`[1,C,hcH]`) to
`Engine.resid`; after the whole prompt is committed, `catchupMtp` consumes each
committed token gi (embedding of gi+1 + residual row gi, position gi+1) in
`MtpCatchN` (CATCH_N=32, grouped MoE, `Mtp.trunkN`) batches plus a T=1 remainder,
threading the MTP KV state. `Model.EmbedRowsF` is the plain `[1,T,H]` embed.

**Stack lesson.** `stepN(C)` unrolls C recurrent steps at trace time; at C=256 the
MLIR-emission recursion exceeds the default 8 MB main-thread stack. PJRT/IO are
thread-affine (init on a spawned thread compiles, but execution then segfaults on
the main thread), so the fix is to raise `RLIMIT_STACK` to 64 MB at startup and
keep everything on one thread. The sequential scan was investigated as a
parallelization lever (chunked WY gated delta rule, 10.11) and found NOT viable:
the stable forward-substitution form is 0.43x slower than the XLA-optimized
unrolled stepN, and the fast nilpotent-Neumann-product form is f32-unstable on
real activations (intermediate N^p ~1e12 -> NaN). The scan is only ~25% of
prefill; the f16-dequant weight-read floor dominated that stack (superseded by Sprint 12 native quantized integer compute).

## 12. Mission pivot: end-to-end inference, custom kernels in ZML (2026-12-12)

**The no-kernel constraint is LIFTED (user directive).** Earlier sprints treated
"never reimplement kernels; ZML owns kernels" as a hard rule. The user's latest
direction supersedes it: this project is end-to-end inference, and custom
kernels are explicitly wanted. Division of labor:

- **Wick** — AD/trace layer + model declaration. Declares quantized weights and
  calls ZML execution paths; does not hand-roll gemm kernels in the AD layer.
- **ZML** — the inference backend. Quantized-gemm kernels, fusion, and device
  efficiency work happen here (Triton DSL + quantization infra).

**Frontend provenance (user question, answered by reading).**
`examples/qwen4_server.zig` is Wick-native, hand-rolled on `std.http` (commit
bd9aac1, sprint 10.5): `/v1/chat/completions` (stream + non-stream), `/v1/models`,
Qwen chat template, SSE. Nothing was lifted from ZML — ZML has no HTTP server at
all; its `examples/llm/` is a linenoise-based CLI chat (`main.zig` + `chat.zig`).

**Why f16 until now.** The GGUF is Q4_K_M (~20 GB on disk) but Q4_K is not a ZML
quantization scheme, so the loader dequantized to f16 (~72 GB resident). i8
requantization was tried (10.7/10.8): group-wise i8 preserves quality but
`repeatInterleave` breaks XLA fusion (materializes an f16 temp -> slower);
per-channel i8 fuses but flips greedy argmax (~token 12) for only +0.7 tok/s.
Result: `WICK_I8=1` = lm_head only. The 72 GB weight-read floor (BENCH §11/13)
is a *format* problem — now addressable in ZML.

**ZML assets for the kernel sprint (verified on the remote checkout).**
- `zml/quantization/quantization.zig`: `Scheme = {nvfp4, mxfp8, mxfp4,
  fp8_per_channel, fp8_block128, fp8_block32, fp8_per_tensor}` with
  `accepts/classify`; hardware block-scaled layouts (16/32-element blocks).
- `zml/nn/nn.zig`: `Linear.quantization`, `quantizeInput`,
  `forwardQuantized(QuantizedInput, output_dtype)` — native quantized linear.
- `dsl/triton/`: Zig builder for TTIR; `zml.kernel.triton.Kernel(Config, spec)`
  `.call(...)` emits TTIR + `stablehlo.custom_call` (XLA compiles it). Use
  `triton.newContext()`, never a Compiler's mlir_ctx.
- `zml/kernels/moe/`: `Backend.triton.isAvailable` = true on cuda/rocm/oneapi;
  `Backend.auto` on rocm gfx1151 selects triton for fp8/mxfp4/nvfp4 schemes;
  a ROCm-only test exists ("Triton MoE prefill launch buckets fit shared
  memory"). `zml/kernels/paged_attention/triton/` likewise.
- Q4_K is NOT among the schemes. The lever: requantize Q4_K -> a native scheme
  (mxfp4 / fp8_block32) or add a Q4_K Triton kernel. Sprint 11 decides by
  measurement (quality gates: Paris logit gt 17.114, GREEDY32 stream).

## 13. Sprint 11 quantization architecture — affine-int4 + custom Triton kernels

**Format decision (BENCH §15).** mxfp4 requant of Q4_K = 11.8% rel RMS (REJECTED:
e2m1 grid {0,.5,1,1.5,2,3,4,6} mismatched to Gaussian weights + lost min offset);
fp8 = 2.4% but 2x bandwidth. **Chosen: affine-int4** — Q4_K is *natively* affine
(w = (d*d_sub)*q - (min*m_sub), q in [0,15] per 32), so pre-decode the 6-bit
scales/mins to f16 on the host and keep packed 4-bit q + f16 scale/min resident
(0.625 B/wt = 3.2x less than f16). Round-trip vs f32 Q4_K = 0.069% rel RMS —
exact Q4_K quality, no requant grid mismatch.

**Loader (11.3, BENCH §17).** `gguf.q4kAffine` repacks Q4_K nibbles (Q4_K pairs
l/l+32; kernel pairs consecutive) + f16 scale/min. Verified on all 48 Q4_K
tensors (12.88B elems): worst rel RMS 0.000692; affine 8.05 GB vs f16 25.77 GB.

**Kernels (11.4, BENCH §16/18), hand-written in the ZML Triton DSL, proven on
gfx1151:**
- *Prefill tiled GEMM* `q4k_gemm_probe`: f16-throughout dequant-in-kernel,
  M-masked, BM16/BN64/BK128/w4/s3. ~1.2x vs f16 XLA at M=32 (MoE expert /
  bandwidth regime), parity at compute-heavy M=64. Dequant VALU competes with
  MFMA issue -> ~35 GB/s cap.
- *Decode GEMV* `q4k_gemv_probe`: row-per-CTA, elementwise mul + reduce (no
  MFMA), BN16/BK512/w4/s3. **2.19x vs f16 XLA at M=1** (~50 GB/s). Larger BK
  (wider loads, fewer iterations) is the dominant lever.

**Roofline (honest).** Packed weights only win when the read dominates AND the
kernel saturates bandwidth. At large M both paths are compute-bound at the same
rate (no win); the lever pays at small M (decode, MoE experts at cap=32). The
GEMV plateaus ~50 GB/s vs 256 peak — split-K / async-copy is the path to the full
3.2x. **Status: 11.1-11.4 done (feasibility, format, loader, kernels proven +
tuned). 11.5/11.6 (integrate into grouped MoE / dense + server quality gates)
pending — requires runtime-M kernel refactor (comptime Config dims today) and
GPU packed residency upload.**

## 14. Sprint 12 — native integer compute + flash attention (close-out)

Mission (user): stop dequanting to f16; run native quantized integer compute
through MLIR/fly, add flash attention, do all four levers (integer compute,
flash attn, fusion/launch-overhead, MoE dispatch). Targets: prefill >=600
tok/s, decode >=40 tok/s on ROCm gfx1151.

**What landed (all quality-gated: GREEDY32 bit-exact, France 16/16,
diverse<0.5, 72/72 unit):**
- `src/i8wmma.zig` — integer-WMMA Q4_K MoE gate_up (LDS-staged Q8 activations,
  plane-split weight dwords + shuffle, fused silu*up). `MoE.grouped` uses it
  under WICK_I8WMMA=1.
- `src/flash.zig` — f16-WMMA online-softmax flash attention, one kernel for
  N=1/2/32/256; causal-over-final-cache insight (indexer budget>=MAXLEN =>
  mask exactly causal). WICK_FLASH=1: TTFT 1.24x.
- `dense()` QW.sym path — lossless Q8_0 packed loader + `denseSym`
  (gemvSym exact-dequant split-K M<=8, gemmSym M>8). WICK_I8DENSE=1:
  residency -1.47GB; per-gemm 1.35-1.6x.
- `src/affine.zig` — `expertStarts` (one fly scan kernel replaces
  onehot+triangular-bmm dispatch chain), `batched5` BM32 (each Q5_K down tile
  read once), `gemvIdx/gemv5Idx` (idx-indexed integer MoE decode).
- PLE n-gram table `fadvise(WILLNEED)` post-compile prefetch (ple host I/O
  4.2->0.05ms/iter).

**Honest perf verdict (BENCH §28-35 ledger).** Prefill ~310 tok/s (TTFT
825ms/256), warmed decode 17.75 tok/s — targets NOT met. Root cause measured
by WICK_PROF phase timers + WICK_NOMOE ablation + XLA-dump fusion counts:
decode is **GPU-dispatch-bound** (~1400 kernels/verify at ~47us/kernel;
non-MoE 77%, MoE 23%), not compute/bandwidth-bound. Three structural levers
tested and measured NOT-VIABLE: whole-step capture (0.5x — XLA fusion
degrades on the giant graph, 1696>1400), integer MoE decode (0.87-0.93x —
f16 gather+bmm already efficient, MoE is minority cost), PLE prefetch
(end-to-end neutral — I/O overlaps draft tail). Prefill is bandwidth-bound
on a 256GB/s part; native-quant parity + dispatch trims are incremental.

**Remaining structural lever (open-ended):** a hand-fused decoder-layer
megakernel (norm+rope+recurrence/attention+MoE+residual in one launch/layer)
or in-kernel cross-KS reduction in gemvSym (~7ms ceiling, but risks GREEDY32
bit-exactness via f32 reduce-order and needs a system fence + persistent
zeroed counters fly/ROCm doesn't cleanly expose). The bounded sprint levers
are exhausted; this is the next project.




