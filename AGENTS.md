# AGENTS.md — Wick durable instructions

## HARD RULE 0 — NATIVE Q4 WEIGHTS. NEVER DEQUANTIZE TO FP16. (user directive, repeated daily since 2026-12-11)
- Weights load and stay resident as PACKED QUANTIZED CODES (Q4_K int4 / Q5_K int5 /
  Q6_K / Q8_0, exactly as the GGUF stores them). NEVER materialize f16/f32 weight
  tensors — not at load time, not as a cache, not "temporarily", not in a shipped
  reference path.
- Compute consumes the packed codes with INTEGER / native-quantized arithmetic
  (i8 WMMA; template src/i8wmma.zig). Loading packed codes and dequantizing to f16
  in-kernel for f16 multiply-accumulate IS dequantizing to fp16 and is FORBIDDEN.
  The affine f16-MAC kernels (src/affine.zig) are NOT compliance.
- "Integer version next unit / later" is NOT compliance. Every gemm/gemv/MoE kernel
  ships integer/native-quantized or the unit is NOT DONE. If the integer kernel is
  hard, WRITE IT (Astra rule below) — never fall back to f16 dequant.
- Benchmark wins never excuse violating this rule. This overrides any prior plan
  text that tolerates f16-dequant paths.

## Mission
Wick: JAX-style differentiable programming in Zig on ZML; end-to-end Qwen4-35B-A3B
inference on ROCm gfx1151 (remote coast-after-3, thomas-wood@192.168.1.175, repo
~/src/wick). Targets: prefill >=600 tok/s, decode >=40 tok/s. Work autonomously via
plan-todo loop (TODO.md / PLAN.md); verify numerically (GREEDY32 bit-exact, France
16/16, diverse <0.5); keep DESIGN/BENCH/TODO/PLAN living; commit each unit with
trailer `Session-Id: <your session id>`; keep origin==local==remote.

## HARD RULE: never declare blocked — consult Astra first
When stuck (persistent build error, failing quality gate, kernel-design uncertainty,
"this is hard" feeling): BEFORE ever calling goal_blocked or saying "I can't", send a
message to **openai/gpt-6.3-astra via OpenRouter** and act on its answer. Declaring
blocked because kernels need writing is itself the failure. WRITE THE KERNELS.

### Astra consultation protocol (execute kernel, persistent)
```python
from crow_cli.config import Config
import openai
cfg = Config.load()
provider = cfg.llm.providers['openrouter']
client = openai.OpenAI(api_key=provider.api_key, base_url=provider.base_url)
model = "openai/gpt-6.3-astra"

# Build the conversation: project layout + ACTUAL file contents + concrete questions.
messages = [{"role":"user","content": layout + files + questions}]
resp = client.chat.completions.create(model=model, messages=messages, max_tokens=16000)
answer = resp.choices[0].message.content
# IMPORTANT: save full reply to a file; tool stdout elides long prints.
open('/home/thomas/.cache/astra_reply_1.md','w').write(answer)
print(answer[:6000])   # then print further slices, or fs.read the file
# Multi-turn: messages.append({"role":"assistant","content":answer});
#             messages.append({"role":"user","content":followup}); re-create.
```
- **max_tokens=64000** read the whole response

## Compaction rule
When this session compacts, the handoff summary MUST point to this file
(./AGENTS.md) for the Astra protocol and hard rules. Read it before continuing.

## Environment quick reference
- Remote helpers: `exec(open('/home/thomas/.cache/wick_remote_helpers.py').read())`
  then `R='/home/thomas-wood/src/wick'`. rproc/rstart/redit/rwrite/rfile. Kernel
  resets frequently — reload if rproc undefined.
- Build: `cd zml && ./bazel.sh build @wick//:wick @wick//examples:<name>
  --@zml//platforms:rocm=true`. Run: `export LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib;
  export ZML_AUTOTUNE_CACHE_DIR=$HOME/.cache/zml_autotune;
  ./bazel-bin/external/wick+/examples/<name>`.
- Canonical gates: WICK_SELFTEST=1 WICK_I8WMMA=1 WICK_I8DENSE=1 WICK_FLASH=1
  (+WICK_FUSED=1 gdnProj, +WICK_FUSED2=1 gdnRec, +WICK_FUSED3=1 hcNorm/hcMix,
  +WICK_FUSED4=1 hcDown, +WICK_FUSED5=1 gdnRecPrefill prefill). Selftest ~10min. Warmed decode bench:
  /tmp/wick_decode_bench.sh (server WICK_PORT=8000).
- fly DSL: src/i8wmma.zig is the template; src/fused.zig the hand-fused kernels.
  fly atomics are monotonic-only (no fence/acq_rel) — cross-CTA producer/consumer
  spins are UNSAFE; use dependent kernel launches.
- **fly pointer trap (hit 4x): `Value.add(x)` is ARITHMETIC (coerceArith), NOT
  pointer offset. On a pointer from `emitIter().addOffset(...)`, offset with
  `.addOffset(x)` — `.add(x)` panics "unsupported scalar type !fly.ptr<...>".
  Scrub with `grep -nE '\.add\(@as\(i64' src/*.zig` — every hit must be INSIDE
  an addOffset arg (i64 index math), never `ptr.addOffset(B).add(s)`.**
- PREFILL priority (user): inkspren @ remote ~/src/inkspren studied; gemmSymW
  port NEUTRAL (weight re-read not the bottleneck). Real levers landed 12.9:
  gdnRecPrefill (FUSED5, S in registers across C tokens) + padded tail (n_valid
  through GDN/QSA/MoE/PLE; tail>13 = one C=256 chunk). 383-394 tok/s (was 308,
  tail cliff 30.6). Next: 12.10 per-layer prof + QSA/chunkwise-GDN. BENCH §38.
