//! Qwen4-35B-A3B text architecture (HF `Qwen/Qwen4-35B-A3B`, model_type
//! `qwen4_moe`) implemented in Wick on ZML.
//!
//! Architecture (from config.json + transformers modeling_qwen4_moe.py):
//!   40 layers = 10 x (3 x GatedDeltaNet -> MoE + 1 x QwenSparseAttention -> MoE)
//!   hidden 2048; hyper-connections hc_count=4 (gated residual branches);
//!   GatedDeltaNet: 16 QK / 32 V heads dim 128, depthwise causal conv k=4,
//!     beta=sigmoid(b), g=-exp(A_log)*softplus(a+dt_bias), qk-l2norm,
//!     gated delta rule recurrence, RMSNormGated(sigmoid z);
//!   QSA: 16 Q / 2 KV heads dim 256, partial RoPE 64 (theta 1e7), per-head
//!     q/k RMSNorm(1+w), sigmoid output gate, indexer (4Q/1K heads dim 128,
//!     compress-4 mean->norm->rope, relu-sum scores, causal top-k groups+tail);
//!   MoE: 256 experts top-8 (softmax, normalized) + 1 shared expert (512),
//!     expert SwiGLU intermediate 512.
//!
//! Implementation choices (documented tradeoffs):
//!   * Prefill-only, no padding, no KV cache. Greedy decode re-prefills.
//!   * Gated delta rule in RECURRENT form (mathematically identical to the
//!     chunked UT-transform reference; fully tape-differentiable).
//!   * MoE computes ALL experts densely (bmm over the expert axis) and
//!     combines with a one-hot routing mask: differentiable w.r.t. router
//!     probs, at E x compute cost. The real model gathers top-k tokens per
//!     expert; dense compute is the example-friendly equivalent.
//!   * Text-only positions: all three M-RoPE grids coincide, so the mrope
//!     recomposition is the identity and partial RoPE reduces to standard.
//!   * Vision tower, MTP head and n-gram/PLE embeddings are out of scope
//!     (auxiliary modules; the n-gram table alone is 20B parameters).
const std = @import("std");
const zml = @import("zml");
const Tensor = @import("../tensor.zig").Tensor;
const tape = @import("../tape.zig");
const affine = @import("../affine.zig");
const i8wmma = @import("../i8wmma.zig");
const flash = @import("../flash.zig");
const fused = @import("../fused.zig");
/// WICK_I8WMMA=1: grouped prefill uses the fly integer-WMMA Q4_K kernel with
/// fused silu*up (11.11); implies affine packing. WICK_AFFINE stays the A/B.
fn useI8Wmma() bool {
    return std.c.getenv("WICK_I8WMMA") != null;
}

/// WICK_FLASH=1: QSA attention uses the fly flash-attention kernel (12.4).
/// Requires indexer_budget >= KV length so the selection mask is exactly
/// causal (true for this deployment: budget 2048 >= MAXLEN 512).
fn useFlash() bool {
    return std.c.getenv("WICK_FLASH") != null;
}

/// WICK_WHOLESTEP=1: decode compiles the entire T=2 verify (all layers + PLE +
/// head + MTP rows) and the MTP draft/catch as single executables (12.5),
/// collapsing ~50 per-layer runner.run/token into 3 launches.
pub fn useWholeStep() bool {
    return std.c.getenv("WICK_WHOLESTEP") != null;
}

/// WICK_MOEINT=1: decode MoE reads the packed affine experts IN-KERNEL
/// (affine.batchedIdx/batched5Idx, idx-indexed into the full expert table —
/// no f16 gather, no dequant dispatch). 12.5 decode bandwidth lever.
pub fn useMoeInt() bool {
    return std.c.getenv("WICK_MOEINT") != null;
}

/// WICK_IDEC=1: decode/small-M dense uses the native integer-WMMA gemmSym
/// (i8xi8->i32, Q8-quantized activations) instead of the exact-dequant f32
/// elementwise gemvSym. Tests native-integer decode compute (12.8).
pub fn useIdec() bool {
    return std.c.getenv("WICK_IDEC") != null;
}

/// WICK_FUSED=1: hand-fused decoder-layer kernels (12.8). GDN decode uses
/// fused.gdnProj (projection + conv + SiLU in one launch, exact dequant).
pub fn useFused() bool {
    return std.c.getenv("WICK_FUSED") != null;
}

pub fn useFused2() bool {
    return std.c.getenv("WICK_FUSED2") != null;
}

pub fn useFused3() bool {
    return std.c.getenv("WICK_FUSED3") != null;
}

pub fn useFused4() bool {
    return std.c.getenv("WICK_FUSED4") != null;
}

pub fn useGemmW() bool {
    return std.c.getenv("WICK_GEMM_W") != null;
}

pub fn useFused5() bool {
    return std.c.getenv("WICK_FUSED5") != null;
}

/// WICK_FUSED6=1: prefill conv+SiLU+q/k-L2norm in one launch (12.10e).
pub fn useFused6() bool {
    return std.c.getenv("WICK_FUSED6") != null;
}

/// Ablations (timing only, break quality): skip GDN b/a gate projections +
/// chains, the HC mix/inject GEMMs, or the GDN z projection.
pub fn useNoGates() bool {
    return std.c.getenv("WICK_NOGATES") != null;
}

pub fn useNoHC() bool {
    return std.c.getenv("WICK_NOHC") != null;
}

pub fn useNoZ() bool {
    return std.c.getenv("WICK_NOZ") != null;
}

/// Ablation: skip GDN qkv + out projections (timing only).
pub fn useNoQO() bool {
    return std.c.getenv("WICK_NOQO") != null;
}

/// WICK_QSAB=1: QSA prefill batches the indexer group-state construction and
/// appends KV with ONE dynamicUpdateSlice (vs C writeRow full-cache selects +
/// C unrolled indexer.step). 12.10b prefill lever. Requires WICK_FLASH.
pub fn useQsaBatch() bool {
    return std.c.getenv("WICK_QSAB") != null;
}

pub fn usePrefillProf() bool {
    return std.c.getenv("WICK_PREFILL_PROF") != null;
}

/// Ablation: skip the persistent recurrence (timing only, breaks quality).
pub fn useNoRec() bool {
    return std.c.getenv("WICK_NOREC") != null;
}

const MAX_RANK = tape.MAX_RANK;

pub const Config = struct {
    vocab_size: i64 = 248320,
    hidden_size: i64 = 2048,
    num_layers: usize = 40,
    full_attention_interval: usize = 4,
    // Gated DeltaNet
    linear_num_key_heads: i64 = 16,
    linear_num_value_heads: i64 = 32,
    linear_key_head_dim: i64 = 128,
    linear_value_head_dim: i64 = 128,
    linear_conv_kernel_dim: i64 = 4,
    // Qwen Sparse Attention
    num_attention_heads: i64 = 16,
    num_key_value_heads: i64 = 2,
    head_dim: i64 = 256,
    rope_theta: f64 = 1e7,
    partial_rotary_factor: f64 = 0.25,
    indexer_n_heads: i64 = 4,
    indexer_kv_heads: i64 = 1,
    indexer_head_dim: i64 = 128,
    indexer_budget: i64 = 2048,
    indexer_compress_ratio: i64 = 4,
    // MoE
    num_experts: i64 = 256,
    num_experts_per_tok: i64 = 8,
    moe_intermediate_size: i64 = 512,
    shared_expert_intermediate_size: i64 = 512,
    norm_topk_prob: bool = true,
    // hyper-connections
    hc_count: i64 = 4,
    hc_lowrank: i64 = 256,
    rms_norm_eps: f64 = 1e-6,
    // PLE (per-layer n-gram hash embeddings); ple_layer=null disables it.
    ple_layer: ?usize = null,
    ple_ngram_size: i64 = 3,
    ple_conv_kernel: i64 = 4,
    ple_head_dim: i64 = 128,

    pub fn isFullAttention(self: Config, layer_idx: usize) bool {
        return (layer_idx + 1) % self.full_attention_interval == 0;
    }
    pub fn rotaryDim(self: Config) i64 {
        return @intFromFloat(@as(f64, @floatFromInt(self.head_dim)) * self.partial_rotary_factor);
    }
};

// ---- small tensor helpers ----

fn dimsCopy(t: Tensor) [MAX_RANK]i64 {
    var d: [MAX_RANK]i64 = undefined;
    for (0..t.rank()) |i| d[i] = t.dim(i);
    return d;
}

/// Quantized weight leaf: i8 values `q` + per-channel f16 scales `s`,
/// dequantized in-graph. XLA fuses the convert+scale into the gemm operand
/// load, halving weight traffic with correct f16 accumulate (see i8_probe).
/// `s == null` => `q` is a plain f16/f32 weight; dequant is the identity
/// (f32 parity tests and the non-i8 path).
pub const QW = struct {
    q: Tensor,
    s: ?Tensor,
    red: u3 = 0, // axis along which group scales repeat
    rep: i64 = 1, // quantization group size (elements per scale)
    /// Sprint 12.3: native Q8_0 symmetric pack (WICK_I8DENSE). When set, q is
    /// i8 codes [out,in] (GGUF order, NOT transposed) and sym.sc is f16
    /// [out,in/32]; dense() runs i8-WMMA gemmSym instead of dequant. s=null.
    sym: ?Sym = null,
    /// Sprint 13.6: native affine Q4_K pack (WICK_Q4KDENSE). When set, q is
    /// fragment-native packed qp [out/64,in/32,4,1,16,16] u8 (GGUF codes,
    /// lossless) and aff.sc/aff.mn are f16 [out,in/32]; dense() runs i8-WMMA
    /// gemmAffP. No f16 weight exists. s=null, sym=null.
    aff: ?Aff = null,

    pub const Sym = struct { sc: Tensor };
    pub const Aff = struct { sc: Tensor, mn: Tensor };

    pub fn dequant(self: QW) Tensor {
        if (self.aff != null) @panic("QW.dequant on native packed Q4_K; dispatch through dense()");
        const s = self.s orelse return self.q;
        if (self.q.dtype() != .i8) return self.q;
        // per-channel scale (s.dim(red)==1) broadcasts; group-wise scales
        // repeat-interleave along red. Both fuse into the gemm operand load.
        const sf = if (s.dim(self.red) == 1) s else s.repeatInterleave(self.red, self.rep);
        return self.q.convert(.f16).mul(sf.broadcastTo(self.q.shape()));
    }
};

/// x[..., In] @ w[In, Out] -> [..., Out]. Accepts a plain Tensor or a QW
/// (dequantized first).
pub fn dense(x: Tensor, w: anytype) Tensor {
    if (@TypeOf(w) == QW) {
        if (w.aff) |aff| return denseAff(x, w.q, aff.sc, aff.mn);
        if (w.sym) |sym| return denseSym(x, w.q, sym.sc);
        return dense(x, w.dequant());
    } else {
        return denseT(x, w);
    }
}

/// Sprint 12.3: symmetric Q8_0 integer-WMMA dense path. q[out,in] i8 codes +
/// sc[out,in/32] f16 stay packed on device; activations Q8-quantized per
/// group-of-32, i8xi8->i32 WMMA, cheap symmetric epilogue (BENCH §28-29:
/// 3.0-3.1x vs f16-dequant on attn_qkv_gate N12288/K2048). M-masking handles
/// any token count (prefill M=B*T, decode M=1, MTP M=2/3).
fn denseSym(x: Tensor, q: Tensor, sc: Tensor) Tensor {
    const in = x.dim(x.rank() - 1);
    const M: i64 = @intCast(@divExact(x.count(), @as(usize, @intCast(in))));
    const N = q.dim(0);
    const xdt = x.dtype();
    const xr = x.reshape(.{ M, in });
    // Small N (inject_w 4, ssm b/a 32): single-CTA exact-dequant GEMV at
    // decode M=1; otherwise dequant the tiny weight to f16 (negligible).
    if (N < 128) {
        if (M == 1) {
            var ys: ?Tensor = null;
            inline for (.{ .{ 32, 2048 }, .{ 4, 8192 } }) |pair| {
                if (N == pair[0] and in == pair[1]) ys = i8wmma.gemvSymSmall(pair[0], pair[1], xr, q, sc);
            }
            if (ys) |y| {
                var d = dimsCopy(x);
                d[x.rank() - 1] = N;
                const yr = if (y.dtype() != xdt) y.convert(xdt) else y;
                return yr.reshape(d[0..x.rank()]);
            }
        }
        const sf = sc.repeatInterleave(1, 32);
        const wf = q.convert(.f16).mul(sf.broadcastTo(q.shape()));
        return denseT(x, wf.transpose(.{ 1, 0 }));
    }
    // Small M (decode 1, spec 2, MTP 3, short prefill): exact-dequant GEMV,
    // no activation quantization noise. Split-K keeps >=32 CTAs for small N
    // (deterministic: partials reduced by XLA sumAxis in fixed order).
    // Large M: i8-WMMA gemmSym (1.6x vs f16-resident, 3.2x vs dequant).
    const y = if (M <= 8 and !useIdec()) blk: {
        const ks_want = std.math.clamp(@divTrunc(4096, N), 1, 16);
        var ks: i64 = 1;
        while (ks * 2 <= ks_want and @rem(in, ks * 2 * 128) == 0) ks *= 2;
        var part: Tensor = undefined;
        inline for (.{ 1, 2, 4, 8, 16 }) |KS| {
            if (ks == KS) {
                part = if (M == 1) i8wmma.gemvSym(1, KS, M, N, in, xr, q, sc)
                    else if (M == 2) i8wmma.gemvSym(2, KS, M, N, in, xr, q, sc)
                    else if (M <= 4) i8wmma.gemvSym(4, KS, M, N, in, xr, q, sc)
                    else i8wmma.gemvSym(8, KS, M, N, in, xr, q, sc);
            }
        }
        break :blk if (ks == 1) part.reshape(.{ M, N }) else part.sumAxis(0);
    } else blk: {
        const q8 = i8wmma.quantize(1, M, in, xr);
        // WICK_GEMM_W: 64-token CTAs (inkspren port) — 4x weight reuse at prefill.
        break :blk if (M >= 64 and useGemmW()) i8wmma.gemmSymW(M, N, in, q8.xq, q8.xd, q, sc)
            else i8wmma.gemmSym(M, N, in, q8.xq, q8.xd, q, sc);
    };
    var d = dimsCopy(x);
    d[x.rank() - 1] = N;
    const yr = if (y.dtype() != xdt) y.convert(xdt) else y;
    return yr.reshape(d[0..x.rank()]);
}

/// Sprint 13.6: native affine Q4_K dense path. qp[N/64,K/32,4,1,16,16] u8 +
/// sc/mn[N,K/32] f16 stay packed on device; activations Q8-quantized per
/// group-of-32 (same quantizer as the proven MoE/gemmSym path), i8xi8->i32
/// WMMA + affine correction. All M>=1 incl decode M=1 (row-clamped staging,
/// masked stores) — no f16-weight GEMV fallback. N comes from sc.dim(0):
/// qp.dim(0) is N/64.
fn denseAff(x: Tensor, qp: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const in = x.dim(x.rank() - 1);
    const M: i64 = @intCast(@divExact(x.count(), @as(usize, @intCast(in))));
    const N = sc.dim(0);
    const xdt = x.dtype();
    std.debug.assert(M > 0 and in > 0 and N > 0);
    std.debug.assert(@rem(in, 256) == 0 and @rem(N, 64) == 0);
    std.debug.assert(sc.dim(1) == @divExact(in, 32) and mn.dim(0) == N and mn.dim(1) == @divExact(in, 32));
    std.debug.assert(qp.dim(0) == @divExact(N, 64) and qp.dim(1) == @divExact(in, 32));
    const xr = x.reshape(.{ M, in });
    const q8 = i8wmma.quantize(1, M, in, xr);
    const y = i8wmma.gemmAffP(M, N, in, q8.xq, q8.xd, q8.xs, qp, sc, mn);
    var d = dimsCopy(x);
    d[x.rank() - 1] = N;
    const yr = if (y.dtype() != xdt) y.convert(xdt) else y;
    return yr.reshape(d[0..x.rank()]);
}

fn denseT(x: Tensor, w: Tensor) Tensor {
    const in = x.dim(x.rank() - 1);
    const n: i64 = @intCast(@divExact(x.count(), @as(usize, @intCast(in))));
    // Mixed precision: run the gemm in the weight's dtype (f16 resident weights,
    // f32 accumulate on GPU) so weights are never duplicated to f32; return to
    // the activation dtype. No-op when dtypes already match (f32 parity tests).
    const xdt = x.dtype();
    const wdt = w.dtype();
    // Compute in the WEIGHT dtype (f16 resident): convert the activation down,
    // gemm in f16 (f32 accumulate on GPU), return to the activation dtype. This
    // avoids materializing a full f32 copy of the weights every call — the
    // dominant decode memory traffic (e.g. lm_head 509M params -> 2GB f32 temp).
    const xm = if (xdt != wdt) x.convert(wdt) else x;
    const y = xm.reshape(.{ n, in }).matmul(w);
    var d = dimsCopy(x);
    d[x.rank() - 1] = w.dim(1);
    return y.convert(xdt).reshape(d[0..x.rank()]);
}

/// Batched matmul over any leading dims: a[..., m, k] @ b[..., k, n].
/// b's leading dims broadcast to a's; b keeps its own [k, n].
fn bmmNd(a: Tensor, b: Tensor) Tensor {
    const m = a.dim(a.rank() - 2);
    const k = a.dim(a.rank() - 1);
    const n = b.dim(b.rank() - 1);
    std.debug.assert(b.rank() <= a.rank() and b.dim(b.rank() - 2) == k);
    const lead: i64 = @intCast(@divExact(a.count(), @as(usize, @intCast(m * k))));
    const adt = a.dtype();
    const bdt = b.dtype();
    const am = if (adt != bdt) a.convert(bdt) else a;
    const af = am.reshape(.{ lead, m, k });
    var bd = dimsCopy(a);
    bd[a.rank() - 2] = k;
    bd[a.rank() - 1] = n;
    const bf = b.broadcastTo(.init(bd[0..a.rank()], bdt)).reshape(.{ lead, k, n });
    const y = af.bmm(bf);
    var d = dimsCopy(a);
    d[a.rank() - 1] = n;
    return y.convert(adt).reshape(d[0..a.rank()]);
}

/// RMSNorm over the last axis with plain gain w (llama.cpp build_norm: cur*w).
fn rmsNorm(x: Tensor, w: Tensor, eps: f64) Tensor {
    const d = x.dim(x.rank() - 1);
    const ms = x.square().sumAxis(@intCast(x.rank() - 1)).scale(1.0 / @as(f64, @floatFromInt(d)));
    const normed = x.mul(ms.add(Tensor.scalar(eps, x.dtype())).rsqrt());
    const wg = if (w.dtype() != x.dtype()) w.convert(x.dtype()) else w;
    return normed.mul(wg.broadcastTo(x.shape()));
}

/// RMSNorm then gate (DeltaNet output norm; weight is plain w, gate sigmoid).
fn rmsNormGated(x: Tensor, w: Tensor, gate: Tensor, eps: f64) Tensor {
    const d = x.dim(x.rank() - 1);
    const ms = x.square().sumAxis(@intCast(x.rank() - 1)).scale(1.0 / @as(f64, @floatFromInt(d)));
    const normed = x.mul(ms.add(Tensor.scalar(eps, x.dtype())).rsqrt());
    const wg = if (w.dtype() != x.dtype()) w.convert(x.dtype()) else w;
    return normed.mul(wg.broadcastTo(x.shape())).mul(gate.sigmoid());
}

/// Partial RoPE on the last axis. cos/sin must already broadcast to x's shape
/// with last dim = rot. rotate_half convention (half-split).
fn rope(x: Tensor, cos: Tensor, sin: Tensor, rot: i64) Tensor {
    const ax: u3 = @intCast(x.rank() - 1);
    const hd = x.dim(ax);
    const xr = x.slice1d(ax, 0, rot);
    const half = @divExact(rot, 2);
    const x1 = xr.slice1d(ax, 0, half);
    const x2 = xr.slice1d(ax, half, half);
    const rh = Tensor.concat(&.{ x2.neg(), x1 }, ax);
    const rotated = xr.mul(cos).add(rh.mul(sin));
    if (rot == hd) return rotated;
    return Tensor.concat(&.{ rotated, x.slice1d(ax, rot, hd - rot) }, ax);
}

/// Depthwise causal conv1d (kernel K, left pad K-1) + silu. x[B,T,C], w[C,K].
fn causalConv1d(x: Tensor, w: Tensor, K: i64) Tensor {
    const T = x.dim(1);
    const C = x.dim(2);
    const wg = if (w.dtype() != x.dtype()) w.convert(x.dtype()) else w;
    const padded = x.padAxis(1, K - 1, 0);
    var acc: ?Tensor = null;
    for (0..@intCast(K)) |j| {
        const win = padded.slice1d(1, @intCast(j), T);
        const wj = wg.slice1d(1, @intCast(j), 1).reshape(.{ 1, 1, C });
        const term = win.mul(wj);
        acc = if (acc) |a| a.add(term) else term;
    }
    return acc.?.silu();
}

/// Group-RMSNorm: x[B,T,hc*H] normalized per hc stream over H, gain w[hc*H].
fn groupNorm(x: Tensor, w: Tensor, cfg: Config) Tensor {
    const B = x.dim(0);
    const T = x.dim(1);
    const hc = cfg.hc_count;
    const H = cfg.hidden_size;
    const x4 = x.reshape(.{ B, T, hc, H });
    return rmsNorm(x4, w.reshape(.{ hc, H }), cfg.rms_norm_eps).reshape(.{ B, T, hc * H });
}

/// Depthwise causal conv1d with dilation `dil`, left pad (K-1)*dil. x[B,T,C],
/// w[C,K]. out[t,c] = sum_k w[c,k]*x[t-(K-1-k)*dil, c]. No activation (caller
/// applies silu). Generalizes causalConv1d (dil=1).
fn dilatedConv1d(x: Tensor, w: Tensor, K: i64, dil: i64) Tensor {
    const T = x.dim(1);
    const C = x.dim(2);
    const wg = if (w.dtype() != x.dtype()) w.convert(x.dtype()) else w;
    const hist = (K - 1) * dil;
    const padded = x.padAxis(1, hist, 0);
    var acc: ?Tensor = null;
    for (0..@intCast(K)) |j| {
        const start = hist - (@as(i64, @intCast(K)) - 1 - @as(i64, @intCast(j))) * dil;
        const win = padded.slice1d(1, start, T);
        const wj = wg.slice1d(1, @intCast(j), 1).reshape(.{ 1, 1, C });
        const term = win.mul(wj);
        acc = if (acc) |a| a.add(term) else term;
    }
    return acc.?;
}

/// Tile x[B,T,H] hc times along a new branch axis -> [B,T,hc*H] (torch.repeat).
fn tileHC(x: Tensor, hc: i64) Tensor {
    const B = x.dim(0);
    const T = x.dim(1);
    const H = x.dim(2);
    return x.reshape(.{ B, T, 1, H }).broadcastTo(.init(.{ B, T, hc, H }, x.dtype())).reshape(.{ B, T, hc * H });
}

/// cos/sin tables [T, rot] for text positions (mrope grids coincide).
fn ropeTables(T: i64, cfg: Config) struct { cos: Tensor, sin: Tensor } {
    const rot = cfg.rotaryDim();
    const half = @divExact(rot, 2);
    const i = Tensor.iota(.init(.{half}, .f32), 0);
    const inv = i.scale(2.0 / @as(f64, @floatFromInt(rot))).mul(Tensor.scalar(-@log(cfg.rope_theta), .f32)).exp();
    const pos = Tensor.iota(.init(.{T}, .f32), 0);
    const freqs = pos.reshape(.{ T, 1 }).mul(inv.reshape(.{ 1, half }));
    const c = freqs.cos();
    const s = freqs.sin();
    return .{ .cos = Tensor.concat(&.{ c, c }, 1), .sin = Tensor.concat(&.{ s, s }, 1) };
}

/// cos/sin tables [T, rot] for positions offset..offset+T-1 (runtime offset).
fn ropeTablesAt(offset: Tensor, T: i64, cfg: Config) struct { cos: Tensor, sin: Tensor } {
    const rot = cfg.rotaryDim();
    const half = @divExact(rot, 2);
    const i = Tensor.iota(.init(.{half}, .f32), 0);
    const inv = i.scale(2.0 / @as(f64, @floatFromInt(rot))).mul(Tensor.scalar(-@log(cfg.rope_theta), .f32)).exp();
    const pos = Tensor.iota(.init(.{T}, .f32), 0).add(offset.broadcastTo(.init(.{T}, .f32)));
    const freqs = pos.reshape(.{ T, 1 }).mul(inv.reshape(.{ 1, half }));
    const c = freqs.cos();
    const s = freqs.sin();
    return .{ .cos = Tensor.concat(&.{ c, c }, 1), .sin = Tensor.concat(&.{ s, s }, 1) };
}

// ---- Incremental decode state ----

/// Append one row at runtime position `pos` into a fixed-length cache using a
/// position mask (no scatter op needed): out[j] = (j==pos) ? row : cache[j].
fn writeRow(cache: Tensor, row: Tensor, pos: Tensor) Tensor {
    const L = cache.dim(2);
    const j = Tensor.iota(.init(.{L}, .i32), 0).reshape(.{ 1, 1, L, 1 });
    const mask = j.cmp(pos.reshape(.{ 1, 1, 1, 1 }), .EQ).broadcastTo(cache.shape());
    return Tensor.select(mask, row.broadcastTo(cache.shape()), cache);
}

pub const LinearState = struct {
    S: Tensor, // [B, nv, dk, dv] recurrent delta-rule state
    conv: Tensor, // [B, K-1, conv_dim] rolling conv history (projected qkv)
};
pub const FullState = struct {
    K: Tensor, // [B, kv, MAXLEN, hd] rope'd keys
    V: Tensor, // [B, kv, MAXLEN, hd] values
    kgr: Tensor, // [B, MAXGROUPS, idh] indexer compressed group keys (rope'd)
    psum: Tensor, // [B, idh] indexer current-group raw-key sum
};
pub const LayerState = union(enum) { linear: LinearState, full: FullState };
pub const DecodeState = struct {
    layers: []LayerState,
    pos: Tensor, // scalar i32: number of tokens already in the cache
};

// ---- Gated DeltaNet (linear attention) ----

pub const GatedDeltaNet = struct {
    in_proj_qkv: QW, // [H, 2*key_dim+value_dim]
    in_proj_z: QW, // [H, value_dim]
    in_proj_b: QW, // [H, nv]
    in_proj_a: QW, // [H, nv]
    conv_w: Tensor, // [conv_dim, K]
    dt_bias: Tensor, // [nv]
    A_log: Tensor, // [nv]
    norm_w: Tensor, // [dv]
    out_proj: QW, // [value_dim, H]

    pub fn forward(self: GatedDeltaNet, x: Tensor, cfg: Config) Tensor {
        const B = x.dim(0);
        const T = x.dim(1);
        const nk = cfg.linear_num_key_heads;
        const nv = cfg.linear_num_value_heads;
        const dk = cfg.linear_key_head_dim;
        const dv = cfg.linear_value_head_dim;
        const key_dim = nk * dk;
        const value_dim = nv * dv;

        var qkv = dense(x, self.in_proj_qkv);
        qkv = causalConv1d(qkv, self.conv_w, cfg.linear_conv_kernel_dim);
        const q = qkv.slice1d(2, 0, key_dim).reshape(.{ B, T, nk, dk });
        const k = qkv.slice1d(2, key_dim, key_dim).reshape(.{ B, T, nk, dk });
        const v = qkv.slice1d(2, 2 * key_dim, value_dim).reshape(.{ B, T, nv, dv });
        const z = dense(x, self.in_proj_z).reshape(.{ B, T, nv, dv });
        const beta = dense(x, self.in_proj_b).sigmoid();
        const a = dense(x, self.in_proj_a);
        const dtb = if (self.dt_bias.dtype() != x.dtype()) self.dt_bias.convert(x.dtype()) else self.dt_bias;
        const alg = if (self.A_log.dtype() != x.dtype()) self.A_log.convert(x.dtype()) else self.A_log;
        const g = a.add(dtb).softplus().mul(alg.exp()).neg();

        const reps = @divExact(nv, nk);
        const qh = q.repeatTile(2, reps).l2norm(3, 1e-6);
        const kh = k.repeatTile(2, reps).l2norm(3, 1e-6);

        // Recurrent gated delta rule. State S[B,nv,dk,dv]:
        //   S <- S*exp(g_t); delta = (v_t - S^T k_t)*beta_t;
        //   S <- S + k_t (x) delta; out_t = S^T q_t.
        var S = Tensor.scalar(0, x.dtype()).broadcastTo(.init(.{ B, nv, dk, dv }, x.dtype()));
        var outs: std.ArrayList(Tensor) = .empty;
        defer outs.deinit(std.heap.page_allocator);
        for (0..@intCast(T)) |t| {
            const ti: i64 = @intCast(t);
            const qt = qh.slice1d(1, ti, 1).reshape(.{ B, nv, dk, 1 });
            const kt = kh.slice1d(1, ti, 1).reshape(.{ B, nv, dk, 1 });
            const vt = v.slice1d(1, ti, 1).reshape(.{ B, nv, dv });
            const bt = beta.slice1d(1, ti, 1).reshape(.{ B, nv, 1 });
            const decay = g.slice1d(1, ti, 1).reshape(.{ B, nv }).exp().reshape(.{ B, nv, 1, 1 });
            S = S.mul(decay);
            const kv_mem = S.mul(kt).sumAxis(2).reshape(.{ B, nv, dv });
            const delta = vt.sub(kv_mem).mul(bt);
            S = S.add(kt.mul(delta.reshape(.{ B, nv, 1, dv })));
            const ot = S.mul(qt).sumAxis(2).reshape(.{ B, nv, 1, dv });
            outs.append(std.heap.page_allocator, ot) catch @panic("OOM");
        }
        // ggml_gated_delta_net scales the recurrent output by 1/sqrt(dv) before
        // the gated RMSNorm (the scale sets the magnitude relative to the norm eps).
        const core = Tensor.concat(outs.items, 2).transpose(.{ 0, 2, 1, 3 }).reshape(.{ B * T * nv, dv }).scale(1.0 / @sqrt(@as(f64, @floatFromInt(dv))));
        // z is already [B,T,nv,dv] (time-major) like core; no transpose, so the
        // gate aligns with the output for T>1 as well as T=1.
        const zf = z.reshape(.{ B * T * nv, dv });
        const normed = rmsNormGated(core, self.norm_w, zf, cfg.rms_norm_eps);
        return dense(normed.reshape(.{ B, T, value_dim }), self.out_proj);
    }

    /// O(1) decode step for one token. x[B,1,H]; carries S + conv history.
    pub fn step(self: GatedDeltaNet, x: Tensor, st: LinearState, cfg: Config) struct { out: Tensor, st: LinearState } {
        const B = x.dim(0);
        const nk = cfg.linear_num_key_heads;
        const nv = cfg.linear_num_value_heads;
        const dk = cfg.linear_key_head_dim;
        const dv = cfg.linear_value_head_dim;
        const key_dim = nk * dk;
        const value_dim = nv * dv;
        const conv_dim = 2 * key_dim + value_dim;
        const K = cfg.linear_conv_kernel_dim;

        const cw = if (self.conv_w.dtype() != x.dtype()) self.conv_w.convert(x.dtype()) else self.conv_w;
        const Proj = struct { qkv: Tensor, z: Tensor, new_conv: Tensor };
        const proj: Proj = if (useFused() and B == 1 and x.dim(1) == 1 and self.in_proj_qkv.sym != null and self.in_proj_z.sym != null) blk: {
            const pq = Tensor.concat(&.{ self.in_proj_qkv.q, self.in_proj_z.q }, 0);
            const psc = Tensor.concat(&.{ self.in_proj_qkv.sym.?.sc, self.in_proj_z.sym.?.sc }, 0);
            const fr = fused.gdnProj(4, conv_dim, value_dim, cfg.hidden_size, x.reshape(.{ 1, cfg.hidden_size }), pq, psc, st.conv.reshape(.{ K - 1, conv_dim }), cw);
            break :blk .{ .qkv = fr.qkv.reshape(.{ B, 1, conv_dim }), .z = fr.z.reshape(.{ B, 1, nv, dv }), .new_conv = fr.new_conv.reshape(.{ B, K - 1, conv_dim }) };
        } else blk: {
            const new_qkv = dense(x, self.in_proj_qkv); // [B,1,conv_dim]
            const win = Tensor.concat(&.{ st.conv, new_qkv }, 1); // [B,K,conv_dim]
            var acc: ?Tensor = null;
            for (0..@intCast(K)) |j| {
                const wj = cw.slice1d(1, @intCast(j), 1).reshape(.{ 1, 1, conv_dim });
                const term = win.slice1d(1, @intCast(j), 1).mul(wj);
                acc = if (acc) |a| a.add(term) else term;
            }
            break :blk .{ .qkv = acc.?.silu(), .z = dense(x, self.in_proj_z).reshape(.{ B, 1, nv, dv }), .new_conv = Tensor.concat(&.{ st.conv.slice1d(1, 1, K - 2), new_qkv }, 1) };
        };
        const qkv = proj.qkv;
        const new_conv = proj.new_conv;

        const q = qkv.slice1d(2, 0, key_dim).reshape(.{ B, 1, nk, dk });
        const k = qkv.slice1d(2, key_dim, key_dim).reshape(.{ B, 1, nk, dk });
        const v = qkv.slice1d(2, 2 * key_dim, value_dim).reshape(.{ B, 1, nv, dv });
        const z = proj.z;
        const beta = dense(x, self.in_proj_b).sigmoid(); // [B,1,nv]
        const a = dense(x, self.in_proj_a);
        const dtb = if (self.dt_bias.dtype() != x.dtype()) self.dt_bias.convert(x.dtype()) else self.dt_bias;
        const alg = if (self.A_log.dtype() != x.dtype()) self.A_log.convert(x.dtype()) else self.A_log;
        const g = a.add(dtb).softplus().mul(alg.exp()).neg(); // [B,1,nv]

        const reps = @divExact(nv, nk);
        const qh = q.repeatTile(2, reps).l2norm(3, 1e-6);
        const kh = k.repeatTile(2, reps).l2norm(3, 1e-6);

        const Rec = struct { S: Tensor, normed: Tensor };
        const rec: Rec = if (useFused2() and B == 1 and x.dim(1) == 1) blk: {
            const fr = fused.gdnRec(128, 128, 1e-6, nv, st.S.reshape(.{ nv, dk, dv }), qh.reshape(.{ nv, dk }), kh.reshape(.{ nv, dk }), v.reshape(.{ nv, dv }), beta.reshape(.{ nv }), g.exp().reshape(.{ nv }), z.reshape(.{ nv, dv }), self.norm_w);
            break :blk .{ .S = fr.Snew.reshape(.{ B, nv, dk, dv }), .normed = fr.normed.reshape(.{ B, 1, value_dim }) };
        } else blk: {
            const qt = qh.reshape(.{ B, nv, dk, 1 });
            const kt = kh.reshape(.{ B, nv, dk, 1 });
            const vt = v.reshape(.{ B, nv, dv });
            const bt = beta.reshape(.{ B, nv, 1 });
            const decay = g.reshape(.{ B, nv }).exp().reshape(.{ B, nv, 1, 1 });
            var S = st.S.mul(decay);
            const kv_mem = S.mul(kt).sumAxis(2).reshape(.{ B, nv, dv });
            const delta = vt.sub(kv_mem).mul(bt);
            S = S.add(kt.mul(delta.reshape(.{ B, nv, 1, dv })));
            const ot = S.mul(qt).sumAxis(2).reshape(.{ B, nv, dv }).scale(1.0 / @sqrt(@as(f64, @floatFromInt(dv))));
            const normed = rmsNormGated(ot, self.norm_w, z.reshape(.{ B, nv, dv }), cfg.rms_norm_eps);
            break :blk .{ .S = S, .normed = normed.reshape(.{ B, 1, value_dim }) };
        };
        const out = dense(rec.normed, self.out_proj);
        return .{ .out = out, .st = .{ .S = rec.S, .conv = new_conv } };
    }

    /// T=2 batched step: projections are M=2 gemms (each weight read once),
    /// the conv window covers both tokens, and the delta-rule scan is unrolled
    /// over the pair. st1 = state after token 0 only (speculative rollback).
    pub fn step2(self: GatedDeltaNet, x: Tensor, st: LinearState, cfg: Config) struct { out: Tensor, st1: LinearState, st2: LinearState } {
        const r = self.stepN(2, x, st, cfg);
        return .{ .out = r.out, .st1 = r.sts[0], .st2 = r.sts[1] };
    }

    /// T=N batched step: one per-layer exe reads each weight once for N tokens,
    /// returning the state snapshot after every token (rollback points).
    pub fn stepN(self: GatedDeltaNet, comptime N: usize, x: Tensor, st: LinearState, cfg: Config) struct { out: Tensor, sts: [N]LinearState } {
        const B = x.dim(0);
        const nk = cfg.linear_num_key_heads;
        const nv = cfg.linear_num_value_heads;
        const dk = cfg.linear_key_head_dim;
        const dv = cfg.linear_value_head_dim;
        const key_dim = nk * dk;
        const value_dim = nv * dv;
        const conv_dim = 2 * key_dim + value_dim;
        const K = cfg.linear_conv_kernel_dim;

        const qkv2 = dense(x, self.in_proj_qkv); // [B,N,conv_dim]
        const win = Tensor.concat(&.{ st.conv, qkv2 }, 1); // [B,K-1+N,conv_dim]
        const cw = if (self.conv_w.dtype() != x.dtype()) self.conv_w.convert(x.dtype()) else self.conv_w;
        const z2 = dense(x, self.in_proj_z).reshape(.{ B, N, nv, dv });
        const beta2 = dense(x, self.in_proj_b).sigmoid().reshape(.{ B, N, nv });
        const dtb = if (self.dt_bias.dtype() != x.dtype()) self.dt_bias.convert(x.dtype()) else self.dt_bias;
        const alg = if (self.A_log.dtype() != x.dtype()) self.A_log.convert(x.dtype()) else self.A_log;
        const g2 = dense(x, self.in_proj_a).add(dtb).softplus().mul(alg.exp()).neg().reshape(.{ B, N, nv });

        const reps = @divExact(nv, nk);
        var S = st.S;
        var norms: [N]Tensor = undefined;
        var convs: [N]Tensor = undefined;
        var sts: [N]LinearState = undefined;
        inline for (0..N) |t| {
            var acc: ?Tensor = null;
            for (0..@intCast(K)) |j| {
                const wj = cw.slice1d(1, @intCast(j), 1).reshape(.{ 1, 1, conv_dim });
                const term = win.slice1d(1, @intCast(t + j), 1).mul(wj);
                acc = if (acc) |a| a.add(term) else term;
            }
            const qkv = acc.?.silu(); // [B,1,conv_dim]
            const q = qkv.slice1d(2, 0, key_dim).reshape(.{ B, 1, nk, dk });
            const k = qkv.slice1d(2, key_dim, key_dim).reshape(.{ B, 1, nk, dk });
            const v = qkv.slice1d(2, 2 * key_dim, value_dim).reshape(.{ B, 1, nv, dv });
            const qh = q.repeatTile(2, reps).l2norm(3, 1e-6);
            const kh = k.repeatTile(2, reps).l2norm(3, 1e-6);
            const qt = qh.reshape(.{ B, nv, dk, 1 });
            const kt = kh.reshape(.{ B, nv, dk, 1 });
            const vt = v.reshape(.{ B, nv, dv });
            const bt = beta2.slice1d(1, t, 1).reshape(.{ B, nv, 1 });
            const decay = g2.slice1d(1, t, 1).reshape(.{ B, nv }).exp().reshape(.{ B, nv, 1, 1 });
            S = S.mul(decay);
            const kv_mem = S.mul(kt).sumAxis(2).reshape(.{ B, nv, dv });
            const delta = vt.sub(kv_mem).mul(bt);
            S = S.add(kt.mul(delta.reshape(.{ B, nv, 1, dv })));
            const ot = S.mul(qt).sumAxis(2).reshape(.{ B, nv, dv }).scale(1.0 / @sqrt(@as(f64, @floatFromInt(dv))));
            norms[t] = rmsNormGated(ot, self.norm_w, z2.slice1d(1, t, 1).reshape(.{ B, nv, dv }), cfg.rms_norm_eps).reshape(.{ B, 1, value_dim });
            convs[t] = win.slice1d(1, t + 1, K - 1);
            sts[t] = .{ .S = S, .conv = convs[t] };
        }
        const out = dense(Tensor.concat(&norms, 1), self.out_proj);
        return .{ .out = out, .sts = sts };
    }

    /// Persistent-recurrence prefill (WICK_FUSED5): batched projection + conv +
    /// ONE gdnRecPrefill launch keeping S in registers across all N tokens.
    /// Same math as stepN but returns only the FINAL state (no per-token S
    /// materialization). Bit-exact to stepN (verified GREEDY32).
    pub const PrefillResult = struct { out: Tensor, st: LinearState };

    pub fn prefillN(self: GatedDeltaNet, comptime N: usize, x: Tensor, st: LinearState, n_valid: Tensor, comptime cfg: Config) PrefillResult {
        const B = x.dim(0);
        const nk = cfg.linear_num_key_heads;
        const nv = cfg.linear_num_value_heads;
        const dk = cfg.linear_key_head_dim;
        const dv = cfg.linear_value_head_dim;
        const key_dim = nk * dk;
        const value_dim = nv * dv;
        const conv_dim = 2 * key_dim + value_dim;
        const K = cfg.linear_conv_kernel_dim;
        const Ni: i64 = @intCast(N);

        const qkv2 = if (useNoQO()) Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, N, conv_dim }, .f32)) else dense(x, self.in_proj_qkv); // [B,N,conv_dim]
        const win = Tensor.concat(&.{ st.conv, qkv2 }, 1); // [B,K-1+N,conv_dim]
        const cw = if (self.conv_w.dtype() != x.dtype()) self.conv_w.convert(x.dtype()) else self.conv_w;
        const f6 = useFused6() and B == 1 and N == 256 and K == 4 and nk == 16 and nv == 32 and dk == 128 and dv == 128;
        const CV = struct { qh: Tensor, kh: Tensor, vt: Tensor };
        const cv: CV = if (f6) blk: {
            const fr = fused.convQKNormPrefill(4, 16, 32, 128, 256, 1e-6, win.reshape(.{ K - 1 + Ni, conv_dim }), cw);
            const qk2 = fr.qk.reshape(.{ Ni, 2 * nk * dk });
            break :blk .{
                .qh = qk2.slice1d(1, 0, nk * dk).reshape(.{ Ni, nk, dk }),
                .kh = qk2.slice1d(1, nk * dk, nk * dk).reshape(.{ Ni, nk, dk }),
                .vt = fr.v.reshape(.{ Ni, nv, dv }),
            };
        } else blk: {
            var acc: ?Tensor = null;
            for (0..@intCast(K)) |j| {
                const wj = cw.slice1d(1, @intCast(j), 1).reshape(.{ 1, 1, conv_dim });
                const term = win.slice1d(1, @intCast(j), N).mul(wj);
                acc = if (acc) |a| a.add(term) else term;
            }
            const qkv = acc.?.silu(); // [B,N,conv_dim]
            const q = qkv.slice1d(2, 0, key_dim).reshape(.{ B, N, nk, dk });
            const k = qkv.slice1d(2, key_dim, key_dim).reshape(.{ B, N, nk, dk });
            const v = qkv.slice1d(2, 2 * key_dim, value_dim).reshape(.{ B, N, nv, dv });
            break :blk .{ .qh = q.l2norm(3, 1e-6).reshape(.{ Ni, nk, dk }), .kh = k.l2norm(3, 1e-6).reshape(.{ Ni, nk, dk }), .vt = v.reshape(.{ Ni, nv, dv }) };
        };
        const qh = cv.qh;
        const kh = cv.kh;
        const vt = cv.vt;
        // Padded-tail: tokens >= nv get identity transition (decay=1, beta=0)
        // so S is bit-exact preserved; pad rows stay finite (no NaN routing).
        const vf = Tensor.iota(.init(.{Ni}, .i32), 0).reshape(.{ Ni, 1 }).cmp(n_valid, .LT).convert(.f32).broadcastTo(.init(.{ Ni, nv }, .f32));
        const ng = useNoGates();
        const beta = if (ng) Tensor.scalar(0, .f32).broadcastTo(.init(.{ Ni, nv }, .f32)) else dense(x, self.in_proj_b).sigmoid().reshape(.{ Ni, nv }).mul(vf);
        const dtb = if (self.dt_bias.dtype() != x.dtype()) self.dt_bias.convert(x.dtype()) else self.dt_bias;
        const alg = if (self.A_log.dtype() != x.dtype()) self.A_log.convert(x.dtype()) else self.A_log;
        const decay = if (ng) Tensor.scalar(1, .f32).broadcastTo(.init(.{ Ni, nv }, .f32)) else dense(x, self.in_proj_a).add(dtb).softplus().mul(alg.exp()).neg().exp().reshape(.{ Ni, nv }).mul(vf).add(Tensor.scalar(1, .f32).sub(vf));
        const z = if (useNoZ()) Tensor.scalar(0, .f32).broadcastTo(.init(.{ Ni, nv, dv }, .f32)) else dense(x, self.in_proj_z).reshape(.{ Ni, nv, dv });
        const RecOut = @TypeOf(fused.gdnRecPrefill(dk, dv, cfg.rms_norm_eps, nv, nk, Ni, st.S, qh, kh, vt, beta, decay, z, self.norm_w));
        const rr = if (useNoRec())
            @as(RecOut, .{ .Snew = st.S.reshape(.{ nv, dk, dv }), .normed = Tensor.scalar(0, .f32).broadcastTo(.init(.{ Ni, nv, dv }, .f32)) })
        else
            fused.gdnRecPrefill(dk, dv, cfg.rms_norm_eps, nv, nk, Ni, st.S, qh, kh, vt, beta, decay, z, self.norm_w);
        const out = if (useNoQO()) Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, N, value_dim }, .f32)) else dense(rr.normed.reshape(.{ B, N, value_dim }), self.out_proj);
        const new_conv = win.dynSlice1d(1, n_valid, K - 1);
        return .{ .out = out, .st = .{ .S = rr.Snew.reshape(.{ B, nv, dk, dv }), .conv = new_conv } };
    }

};

// ---- Qwen Sparse Attention ----

pub const Indexer = struct {
    qk_proj: QW, // [H, (nq+nkv)*idh]
    q_norm_w: Tensor, // [idh]
    k_norm_w: Tensor, // [idh]

    /// Returns selected KV token indices [B, T, budget+ratio-1] (i32, -1 pad).
    pub fn forward(self: Indexer, x: Tensor, cos: Tensor, sin: Tensor, cfg: Config) Tensor {
        const B = x.dim(0);
        const T = x.dim(1);
        const nq = cfg.indexer_n_heads;
        const idh = cfg.indexer_head_dim;
        const ratio = cfg.indexer_compress_ratio;
        const budget = cfg.indexer_budget;
        const rot = cfg.rotaryDim();
        const eps = cfg.rms_norm_eps;
        const G = @divTrunc(T + ratio - 1, ratio); // ceil; incomplete group zero-padded

        const qk = dense(x, self.qk_proj);
        const q = qk.slice1d(2, 0, nq * idh).reshape(.{ B, T, nq, idh });
        const k = qk.slice1d(2, nq * idh, idh).reshape(.{ B, T, idh });
        const qn = rmsNorm(q, self.q_norm_w, eps);
        const qr = rope(qn, cos.reshape(.{ 1, T, 1, rot }), sin.reshape(.{ 1, T, 1, rot }), rot);

        // Compress keys: mean over groups of `ratio`, norm, rope at group start.
        // Right-pad to G*ratio so a trailing incomplete group is zero-filled;
        // the causal mask (g < (t+1)/ratio) never selects it.
        const kp = k.padAxis(1, 0, G * ratio - T);
        const kg = kp.reshape(.{ B, G, ratio, idh }).sumAxis(2).scale(1.0 / @as(f64, @floatFromInt(ratio))).reshape(.{ B, G, idh });
        const kgn = rmsNorm(kg, self.k_norm_w, eps);
        const starts = Tensor.iota(.init(.{G}, .i32), 0).mul(Tensor.scalar(ratio, .i32));
        const cos_g = cos.gatherRows(starts).reshape(.{ 1, G, 1, rot });
        const sin_g = sin.gatherRows(starts).reshape(.{ 1, G, 1, rot });
        const kgr = rope(kgn.reshape(.{ B, G, 1, idh }), cos_g, sin_g, rot).reshape(.{ B, G, idh });

        // scores = relu(q k^T).sum(heads) / sqrt(idh)
        const qt = qr.transpose(.{ 0, 2, 1, 3 }); // [B,nq,T,idh]
        const kt = kgr.transpose(.{ 0, 2, 1 }).reshape(.{ B, 1, idh, G }).broadcastTo(.init(.{ B, nq, idh, G }, x.dtype()));
        const sc = bmmNd(qt, kt).relu().sumAxis(1).reshape(.{ B, T, G }).scale(1.0 / @sqrt(@as(f64, @floatFromInt(idh))));

        // Causal: query t sees only complete groups g < (t+1)/ratio.
        const one_i = Tensor.scalar(1, .i32);
        const pos = Tensor.iota(.init(.{T}, .i32), 0);
        const complete = pos.add(one_i).div(Tensor.scalar(ratio, .i32)); // [T]
        const gidx = Tensor.iota(.init(.{G}, .i32), 0);
        const allowed = gidx.reshape(.{ 1, 1, G }).cmp(complete.reshape(.{ 1, T, 1 }), .LT).broadcastTo(sc.shape());
        const sc_masked = Tensor.select(allowed, sc, Tensor.scalar(-1e30, .f32).broadcastTo(sc.shape()));

        const kG: u32 = @intCast(@min(@divExact(budget, ratio), G));
        const tk = sc_masked.topk(kG);
        const valid = tk.values.cmp(Tensor.scalar(-1e29, .f32), .GT);
        const minus1 = Tensor.scalar(-1, .i32);
        const gsel = Tensor.select(valid, tk.indices, minus1.broadcastTo(tk.indices.shape()));

        // Expand groups to token indices; invalid selections stay -1.
        const off = Tensor.iota(.init(.{ratio}, .i32), 0);
        const tok4 = gsel.reshape(.{ B, T, kG, 1 }).mul(Tensor.scalar(ratio, .i32)).add(off.reshape(.{ 1, 1, 1, ratio }));
        const v4 = valid.reshape(.{ B, T, kG, 1 }).broadcastTo(tok4.shape());
        const tok = Tensor.select(v4, tok4, minus1.broadcastTo(tok4.shape())).reshape(.{ B, T, kG * ratio });
        var pieces: [2]Tensor = undefined;
        var np: usize = 0;
        pieces[np] = tok;
        np += 1;
        if (kG * ratio < budget) {
            pieces[np] = minus1.broadcastTo(.init(.{ B, T, budget - kG * ratio }, .i32));
            np += 1;
        }
        const budgeted = if (np == 2) Tensor.concat(pieces[0..2], 2) else pieces[0];

        // Tail: up to ratio-1 tokens of the unfinished current group.
        const start = complete.mul(Tensor.scalar(ratio, .i32)).reshape(.{ 1, T, 1 });
        const toff = Tensor.iota(.init(.{ ratio - 1 }, .i32), 0).reshape(.{ 1, 1, ratio - 1 });
        const tail = start.add(toff);
        const tvalid = tail.cmp(pos.add(one_i).reshape(.{ 1, T, 1 }), .LT);
        const tail_sel = Tensor.select(tvalid, tail, minus1.broadcastTo(tail.shape())).broadcastTo(.init(.{ B, T, ratio - 1 }, .i32));
        return Tensor.concat(&.{ budgeted, tail_sel }, 2);
    }

    /// O(1) decode step: selected token indices [B,1,budget+ratio-1] for the
    /// single query at position `pos`, plus updated indexer state (kgr, psum).
    pub fn step(self: Indexer, x: Tensor, cos: Tensor, sin: Tensor, kgr: Tensor, psum: Tensor, pos: Tensor, cfg: Config) struct { idx: Tensor, kgr: Tensor, psum: Tensor } {
        const B = x.dim(0);
        const nq = cfg.indexer_n_heads;
        const idh = cfg.indexer_head_dim;
        const ratio = cfg.indexer_compress_ratio;
        const budget = cfg.indexer_budget;
        const rot = cfg.rotaryDim();
        const eps = cfg.rms_norm_eps;
        const MG = kgr.dim(1); // MAXGROUPS

        const qk = dense(x, self.qk_proj); // [B,1,(nq+1)*idh]
        const q = qk.slice1d(2, 0, nq * idh).reshape(.{ B, 1, nq, idh });
        const k_new = qk.slice1d(2, nq * idh, idh).reshape(.{ B, idh });
        const qn = rmsNorm(q, self.q_norm_w, eps);
        const qr = rope(qn, cos.reshape(.{ 1, 1, 1, rot }), sin.reshape(.{ 1, 1, 1, rot }), rot);

        // Accumulate the current group's raw-key sum; a group completes when
        // (pos+1) % ratio == 0, at which point psum resets.
        const one_i = Tensor.scalar(1, .i32);
        const ratio_i = Tensor.scalar(ratio, .i32);
        const total = pos.add(one_i); // scalar i32
        const g_write = pos.div(ratio_i); // group this token belongs to
        const rem = total.sub(g_write.mul(ratio_i)); // total % ratio
        const psum_new = psum.add(k_new); // [B,idh]
        const complete = rem.cmp(Tensor.scalar(0, .i32), .EQ);
        const psum_out = Tensor.select(complete.broadcastTo(psum_new.shape()), Tensor.scalar(0, .f32).broadcastTo(psum_new.shape()), psum_new);

        // Candidate group key: correct only when the group just completed;
        // otherwise it is masked out below and overwritten at completion.
        const kg = psum_new.scale(1.0 / @as(f64, @floatFromInt(ratio)));
        const kgn = rmsNorm(kg, self.k_norm_w, eps); // [B,idh]
        const g_start = g_write.mul(ratio_i).convert(.f32);
        const gt = ropeTablesAt(g_start, 1, cfg);
        const kgr_row = rope(kgn.reshape(.{ B, 1, 1, idh }), gt.cos.reshape(.{ 1, 1, 1, rot }), gt.sin.reshape(.{ 1, 1, 1, rot }), rot).reshape(.{ B, 1, idh });
        const gidx = Tensor.iota(.init(.{MG}, .i32), 0);
        const wmask = gidx.reshape(.{ 1, MG, 1 }).cmp(g_write.reshape(.{ 1, 1, 1 }), .EQ).broadcastTo(kgr.shape());
        const kgr_out = Tensor.select(wmask, kgr_row.broadcastTo(kgr.shape()), kgr);

        // Score the query against all group slots; only complete groups
        // (g < total/ratio) are allowed.
        const G_c = total.div(ratio_i); // number of complete groups
        const qt = qr.transpose(.{ 0, 2, 1, 3 }); // [B,nq,1,idh]
        const kt = kgr_out.transpose(.{ 0, 2, 1 }).reshape(.{ B, 1, idh, MG }).broadcastTo(.init(.{ B, nq, idh, MG }, x.dtype()));
        const sc = bmmNd(qt, kt).relu().sumAxis(1).reshape(.{ B, 1, MG }).scale(1.0 / @sqrt(@as(f64, @floatFromInt(idh))));
        const allowed = gidx.reshape(.{ 1, 1, MG }).cmp(G_c.reshape(.{ 1, 1, 1 }), .LT).broadcastTo(sc.shape());
        const sc_masked = Tensor.select(allowed, sc, Tensor.scalar(-1e30, .f32).broadcastTo(sc.shape()));

        const kG: u32 = @intCast(@min(@divExact(budget, ratio), MG));
        const tk = sc_masked.topk(kG);
        const valid = tk.values.cmp(Tensor.scalar(-1e29, .f32), .GT);
        const minus1 = Tensor.scalar(-1, .i32);
        const gsel = Tensor.select(valid, tk.indices, minus1.broadcastTo(tk.indices.shape()));

        const off = Tensor.iota(.init(.{ratio}, .i32), 0);
        const tok4 = gsel.reshape(.{ B, 1, kG, 1 }).mul(ratio_i).add(off.reshape(.{ 1, 1, 1, ratio }));
        const v4 = valid.reshape(.{ B, 1, kG, 1 }).broadcastTo(tok4.shape());
        const tok = Tensor.select(v4, tok4, minus1.broadcastTo(tok4.shape())).reshape(.{ B, 1, kG * ratio });
        var pieces: [2]Tensor = undefined;
        var np: usize = 0;
        pieces[np] = tok;
        np += 1;
        if (kG * ratio < budget) {
            pieces[np] = minus1.broadcastTo(.init(.{ B, 1, budget - kG * ratio }, .i32));
            np += 1;
        }
        const budgeted = if (np == 2) Tensor.concat(pieces[0..2], 2) else pieces[0];

        const start = G_c.mul(ratio_i).reshape(.{ 1, 1, 1 });
        const toff = Tensor.iota(.init(.{ ratio - 1 }, .i32), 0).reshape(.{ 1, 1, ratio - 1 });
        const tail = start.add(toff);
        const tvalid = tail.cmp(total.reshape(.{ 1, 1, 1 }), .LT);
        const tail_sel = Tensor.select(tvalid, tail, minus1.broadcastTo(tail.shape())).broadcastTo(.init(.{ B, 1, ratio - 1 }, .i32));
        const idx = Tensor.concat(&.{ budgeted, tail_sel }, 2);
        return .{ .idx = idx, .kgr = kgr_out, .psum = psum_out };
    }
};

pub const QSA = struct {
    q_proj: QW, // [H, heads*2*hd] (query+gate per head)
    k_proj: QW, // [H, kv*hd]
    v_proj: QW, // [H, kv*hd]
    o_proj: QW, // [heads*hd, H]
    q_norm_w: Tensor, // [hd]
    k_norm_w: Tensor, // [hd]
    indexer: Indexer,

    pub fn forward(self: QSA, x: Tensor, cos: Tensor, sin: Tensor, cfg: Config) Tensor {
        const B = x.dim(0);
        const T = x.dim(1);
        const heads = cfg.num_attention_heads;
        const kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rot = cfg.rotaryDim();
        const eps = cfg.rms_norm_eps;

        const qg = dense(x, self.q_proj).reshape(.{ B, T, heads, 2 * hd });
        const q = qg.slice1d(3, 0, hd);
        const gate = qg.slice1d(3, hd, hd).reshape(.{ B, T, heads * hd });
        const qn = rmsNorm(q, self.q_norm_w, eps).transpose(.{ 0, 2, 1, 3 });
        const kn = rmsNorm(dense(x, self.k_proj).reshape(.{ B, T, kv, hd }), self.k_norm_w, eps).transpose(.{ 0, 2, 1, 3 });
        const vv = dense(x, self.v_proj).reshape(.{ B, T, kv, hd }).transpose(.{ 0, 2, 1, 3 });
        const cos4 = cos.reshape(.{ 1, 1, T, rot });
        const sin4 = sin.reshape(.{ 1, 1, T, rot });
        const qr = rope(qn, cos4, sin4, rot);
        const kr = rope(kn, cos4, sin4, rot);

        // 12.4: budget >= T => indexer selection is exactly causal; flash
        // kernel replaces indexer mask expansion + materialized attention.
        const out = if (useFlash() and cfg.indexer_budget >= T)
            flash.attnDyn(B, heads, kv, T, hd, T, qr, kr, vv, Tensor.scalar(0, .i32).reshape(.{1})).convert(qg.dtype())
        else blk: {
            // Sparse mask from indexer selections: allowed[b,t,j] = j in idx[b,t].
            const idx = self.indexer.forward(x, cos, sin, cfg);
            const S = idx.dim(2);
            const kvpos = Tensor.iota(.init(.{T}, .i32), 0).reshape(.{ 1, 1, 1, T });
            const member = idx.reshape(.{ B, T, S, 1 }).cmp(kvpos, .EQ);
            const allowed = member.convert(.i32).sumAxis(2).reshape(.{ B, T, T }).cmp(Tensor.scalar(0, .i32), .GT);
            const zero_f = Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, 1, T, T }, .f32));
            const neginf = Tensor.scalar(-1e9, .f32).broadcastTo(.init(.{ B, 1, T, T }, .f32));
            const mask_add = Tensor.select(allowed.reshape(.{ B, 1, T, T }), zero_f, neginf);
            const rep = @divExact(heads, kv);
            const kr2 = kr.repeatInterleave(1, rep);
            const vv2 = vv.repeatInterleave(1, rep);
            const att = bmmNd(qr, kr2.transpose(.{ 0, 1, 3, 2 })).scale(1.0 / @sqrt(@as(f64, @floatFromInt(hd)))).add(mask_add).softmax(3);
            break :blk bmmNd(att, vv2).transpose(.{ 0, 2, 1, 3 }).reshape(.{ B, T, heads * hd });
        };
        return dense(out.mul(gate.sigmoid()), self.o_proj);
    }

    /// O(1) decode step for one token at position `pos`; appends K/V and
    /// attends over the sparse indexer selection in the fixed KV cache.
    pub fn step(self: QSA, x: Tensor, cos: Tensor, sin: Tensor, st: FullState, pos: Tensor, cfg: Config) struct { out: Tensor, st: FullState } {
        const B = x.dim(0);
        const heads = cfg.num_attention_heads;
        const kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rot = cfg.rotaryDim();
        const eps = cfg.rms_norm_eps;
        const L = st.K.dim(2); // MAXLEN

        const qg = dense(x, self.q_proj).reshape(.{ B, 1, heads, 2 * hd });
        const q = qg.slice1d(3, 0, hd);
        const gate = qg.slice1d(3, hd, hd).reshape(.{ B, 1, heads * hd });
        const qn = rmsNorm(q, self.q_norm_w, eps).transpose(.{ 0, 2, 1, 3 }); // [B,heads,1,hd]
        const kn = rmsNorm(dense(x, self.k_proj).reshape(.{ B, 1, kv, hd }), self.k_norm_w, eps).transpose(.{ 0, 2, 1, 3 });
        const vv = dense(x, self.v_proj).reshape(.{ B, 1, kv, hd }).transpose(.{ 0, 2, 1, 3 });
        const cos4 = cos.reshape(.{ 1, 1, 1, rot });
        const sin4 = sin.reshape(.{ 1, 1, 1, rot });
        const qr = rope(qn, cos4, sin4, rot);
        const kr = rope(kn, cos4, sin4, rot);

        const K_new = writeRow(st.K, kr, pos);
        const V_new = writeRow(st.V, vv, pos);

        const ir = self.indexer.step(x, cos, sin, st.kgr, st.psum, pos, cfg);
        const out = if (useFlash() and cfg.indexer_budget >= L)
            flash.attnDyn(B, heads, kv, 1, hd, L, qr, K_new, V_new, pos).convert(qg.dtype())
        else blk: {
            const S = ir.idx.dim(2);
            const kvpos = Tensor.iota(.init(.{L}, .i32), 0).reshape(.{ 1, 1, 1, L });
            const member = ir.idx.reshape(.{ B, 1, S, 1 }).cmp(kvpos, .EQ);
            const allowed = member.convert(.i32).sumAxis(2).reshape(.{ B, 1, L }).cmp(Tensor.scalar(0, .i32), .GT);
            const zero_f = Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, 1, 1, L }, .f32));
            const neginf = Tensor.scalar(-1e9, .f32).broadcastTo(.init(.{ B, 1, 1, L }, .f32));
            const mask_add = Tensor.select(allowed.reshape(.{ B, 1, 1, L }), zero_f, neginf);
            const rep = @divExact(heads, kv);
            const kr2 = K_new.repeatInterleave(1, rep);
            const vv2 = V_new.repeatInterleave(1, rep);
            const att = bmmNd(qr, kr2.transpose(.{ 0, 1, 3, 2 })).scale(1.0 / @sqrt(@as(f64, @floatFromInt(hd)))).add(mask_add).softmax(3);
            break :blk bmmNd(att, vv2).transpose(.{ 0, 2, 1, 3 }).reshape(.{ B, 1, heads * hd });
        };
        const o = dense(out.mul(gate.sigmoid()), self.o_proj);
        return .{ .out = o, .st = .{ .K = K_new, .V = V_new, .kgr = ir.kgr, .psum = ir.psum } };
    }

    /// T=2 batched step: q/k/v/o projections are M=2 gemms (weights once);
    /// each token attends to its OWN causal KV snapshot (token 0 must not see
    /// token 1's key). cos2/sin2 are [2,rot] per-token tables. st1 = after
    /// token 0 only (speculative rollback point).
    pub fn step2(self: QSA, x: Tensor, cos2: Tensor, sin2: Tensor, st: FullState, pos: Tensor, cfg: Config) struct { out: Tensor, st1: FullState, st2: FullState } {
        const r = self.stepN(2, x, cos2, sin2, st, pos, Tensor.scalar(2, .i32), cfg);
        return .{ .out = r.out, .st1 = r.sts[0], .st2 = r.sts[1] };
    }

    pub fn stepN(self: QSA, comptime N: usize, x: Tensor, cos2: Tensor, sin2: Tensor, st: FullState, pos: Tensor, nv: Tensor, cfg: Config) struct { out: Tensor, sts: [N]FullState } {
        const B = x.dim(0);
        const heads = cfg.num_attention_heads;
        const kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rot = cfg.rotaryDim();
        const eps = cfg.rms_norm_eps;
        const L = st.K.dim(2);

        const qg = dense(x, self.q_proj).reshape(.{ B, N, heads, 2 * hd });
        const q = qg.slice1d(3, 0, hd);
        const gate = qg.slice1d(3, hd, hd).reshape(.{ B, N, heads * hd });
        const qn = rmsNorm(q, self.q_norm_w, eps).transpose(.{ 0, 2, 1, 3 }); // [B,heads,N,hd]
        const kn = rmsNorm(dense(x, self.k_proj).reshape(.{ B, N, kv, hd }), self.k_norm_w, eps).transpose(.{ 0, 2, 1, 3 });
        const vv = dense(x, self.v_proj).reshape(.{ B, N, kv, hd }).transpose(.{ 0, 2, 1, 3 });
        const cos4 = cos2.reshape(.{ 1, 1, N, rot });
        const sin4 = sin2.reshape(.{ 1, 1, N, rot });
        const qr = rope(qn, cos4, sin4, rot);
        const kr = rope(kn, cos4, sin4, rot);

        var Ks: [N]Tensor = undefined;
        var Vs: [N]Tensor = undefined;
        var idxs: [N]Tensor = undefined;
        var kgrs: [N]Tensor = undefined;
        var psums: [N]Tensor = undefined;
        var Kcur = st.K;
        var Vcur = st.V;
        var kgr = st.kgr;
        var psum = st.psum;
        inline for (0..N) |t| {
            const post = pos.add(Tensor.scalar(@as(i32, @intCast(t)), .i32));
            Kcur = writeRow(Kcur, kr.slice1d(2, t, 1), post);
            Vcur = writeRow(Vcur, vv.slice1d(2, t, 1), post);
            const ir = self.indexer.step(x.slice1d(1, t, 1), cos2.slice1d(0, t, 1), sin2.slice1d(0, t, 1), kgr, psum, post, cfg);
            // Padded tail: pad tokens must not corrupt the compressed-key
            // group state (KV rows they write are causally masked / overwritten).
            const tv = Tensor.scalar(@as(i32, @intCast(t)), .i32).cmp(nv, .LT);
            kgr = Tensor.select(tv.broadcastTo(ir.kgr.shape()), ir.kgr, kgr);
            psum = Tensor.select(tv.broadcastTo(ir.psum.shape()), ir.psum, psum);
            Ks[t] = Kcur;
            Vs[t] = Vcur;
            idxs[t] = ir.idx;
            kgrs[t] = kgr;
            psums[t] = psum;
        }

        // 12.4: one flash kernel over the FINAL KV cache with per-query causal
        // limit pos+t == per-token causal snapshots (budget >= L => mask is
        // exactly causal; no member expansion, no repeatInterleave).
        const out2 = if (useFlash() and cfg.indexer_budget >= L)
            flash.attnDyn(B, heads, kv, N, hd, L, qr, Kcur, Vcur, pos).convert(qg.dtype())
        else blk: {
            const rep = @divExact(heads, kv);
            const kvpos = Tensor.iota(.init(.{L}, .i32), 0).reshape(.{ 1, 1, 1, L });
            var att_outs: [N]Tensor = undefined;
            inline for (0..N) |t| {
                const Kt = Ks[t];
                const Vt = Vs[t];
                const S = idxs[t].dim(2);
                const member = idxs[t].reshape(.{ B, 1, S, 1 }).cmp(kvpos, .EQ);
                const allowed = member.convert(.i32).sumAxis(2).reshape(.{ B, 1, L }).cmp(Tensor.scalar(0, .i32), .GT);
                const zero_f = Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, 1, 1, L }, .f32));
                const neginf = Tensor.scalar(-1e9, .f32).broadcastTo(.init(.{ B, 1, 1, L }, .f32));
                const mask_add = Tensor.select(allowed.reshape(.{ B, 1, 1, L }), zero_f, neginf);
                const kr2 = Kt.repeatInterleave(1, rep);
                const vv2 = Vt.repeatInterleave(1, rep);
                const qt = qr.slice1d(2, t, 1); // [B,heads,1,hd]
                const att = bmmNd(qt, kr2.transpose(.{ 0, 1, 3, 2 })).scale(1.0 / @sqrt(@as(f64, @floatFromInt(hd)))).add(mask_add).softmax(3);
                att_outs[t] = bmmNd(att, vv2).transpose(.{ 0, 2, 1, 3 }).reshape(.{ B, 1, heads * hd });
            }
            break :blk Tensor.concat(&att_outs, 1); // [B,N,heads*hd]
        };
        const o = dense(out2.mul(gate.sigmoid()), self.o_proj);
        var sts: [N]FullState = undefined;
        inline for (0..N) |t| {
            sts[t] = .{ .K = Ks[t], .V = Vs[t], .kgr = kgrs[t], .psum = psums[t] };
        }
        return .{ .out = o, .sts = sts };
    }

    pub const PrefillResult = struct { out: Tensor, st: FullState };

    /// C-token prefill (WICK_QSAB): batched projections, ONE dynamicUpdateSlice
    /// KV append, and batched indexer group-state construction — replaces the
    /// C unrolled writeRow + indexer.step. Returns the FINAL state only.
    /// Invariant: pos % ratio == 0 (chunks start group-aligned; pos is a
    /// multiple of PREFILL_C=256) so st.psum belongs to group pos/ratio.
    /// Requires the flash path (budget >= L => selection exactly causal).
    pub fn prefillN(self: QSA, comptime N: usize, x: Tensor, cosC: Tensor, sinC: Tensor, st: FullState, pos: Tensor, nv: Tensor, comptime cfg: Config) PrefillResult {
        const B = x.dim(0);
        std.debug.assert(B == 1);
        const heads = cfg.num_attention_heads;
        const kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rot = cfg.rotaryDim();
        const eps = cfg.rms_norm_eps;
        const L = st.K.dim(2);
        const ratio = cfg.indexer_compress_ratio;
        const idh = cfg.indexer_head_dim;
        const nq = cfg.indexer_n_heads;
        const MG = st.kgr.dim(1);
        const NG: i64 = @divExact(@as(i64, @intCast(N)), ratio);
        std.debug.assert(useFlash() and cfg.indexer_budget >= L);

        const qg = dense(x, self.q_proj).reshape(.{ B, N, heads, 2 * hd });
        const q = qg.slice1d(3, 0, hd);
        const gate = qg.slice1d(3, hd, hd).reshape(.{ B, N, heads * hd });
        const qn = rmsNorm(q, self.q_norm_w, eps).transpose(.{ 0, 2, 1, 3 });
        const kn = rmsNorm(dense(x, self.k_proj).reshape(.{ B, N, kv, hd }), self.k_norm_w, eps).transpose(.{ 0, 2, 1, 3 });
        const vv = dense(x, self.v_proj).reshape(.{ B, N, kv, hd }).transpose(.{ 0, 2, 1, 3 });
        const cos4 = cosC.reshape(.{ 1, 1, N, rot });
        const sin4 = sinC.reshape(.{ 1, 1, N, rot });
        const qr = rope(qn, cos4, sin4, rot);
        const kr = rope(kn, cos4, sin4, rot);

        // ONE KV append (vs N writeRow full-cache selects). Pad rows are dirty
        // but causally masked for valid queries and overwritten by decode.
        const K_new = st.K.dynUpdate1d(2, kr, pos);
        const V_new = st.V.dynUpdate1d(2, vv, pos);

        // Batched indexer state: qk proj once (M=N); group keys via sequential
        // ratio-add (matches scalar psum accumulation order; st.psum == 0 at
        // group-aligned chunk start, so the fold-in adds exact zero).
        const qk = dense(x, self.indexer.qk_proj); // [B,N,(nq+1)*idh]
        const kraw = qk.slice1d(2, nq * idh, idh).reshape(.{ B, N, idh });
        const zero_f = Tensor.scalar(0, kraw.dtype());
        const tidx = Tensor.iota(.init(.{N}, .i32), 0).reshape(.{ 1, N, 1 });
        const kvm = tidx.cmp(nv.reshape(.{ 1, 1, 1 }), .LT).broadcastTo(kraw.shape());
        const kz = Tensor.select(kvm, kraw, zero_f.broadcastTo(kraw.shape()));
        const k4 = kz.reshape(.{ B, NG, ratio, idh });
        var gsum = k4.slice1d(2, 0, 1).reshape(.{ B, NG, idh });
        inline for (1..@as(usize, @intCast(ratio))) |j| {
            gsum = gsum.add(k4.slice1d(2, @intCast(j), 1).reshape(.{ B, NG, idh }));
        }
        const g0mask = Tensor.iota(.init(.{NG}, .i32), 0).reshape(.{ 1, NG, 1 }).cmp(Tensor.scalar(0, .i32), .EQ).broadcastTo(gsum.shape());
        gsum = gsum.add(Tensor.select(g0mask, st.psum.reshape(.{ B, 1, idh }).broadcastTo(gsum.shape()), zero_f.broadcastTo(gsum.shape())));
        const kg = gsum.scale(1.0 / @as(f64, @floatFromInt(ratio)));
        const kgn = rmsNorm(kg, self.indexer.k_norm_w, eps); // [B,NG,idh]
        const starts = Tensor.iota(.init(.{NG}, .i32), 0).mul(Tensor.scalar(ratio, .i32));
        const cos_g = cosC.gatherRows(starts).reshape(.{ 1, NG, 1, rot });
        const sin_g = sinC.gatherRows(starts).reshape(.{ 1, NG, 1, rot });
        const kgr_rows = rope(kgn.reshape(.{ B, NG, 1, idh }), cos_g, sin_g, rot).reshape(.{ B, NG, idh });

        // Write only COMPLETE groups (g < nv/ratio) at runtime offset pos/ratio.
        const ratio_i = Tensor.scalar(ratio, .i32);
        const zero_i = Tensor.scalar(0, .i32);
        const complete = nv.div(ratio_i); // scalar i32
        const g0 = pos.div(ratio_i);
        const gidx = Tensor.iota(.init(.{MG}, .i32), 0).reshape(.{ 1, MG, 1 });
        const rel = gidx.sub(g0.reshape(.{ 1, 1, 1 }));
        const relc = rel.clamp(zero_i, Tensor.scalar(NG - 1, .i32)).reshape(.{MG});
        const cand = kgr_rows.reshape(.{ NG, idh }).gatherRows(relc).reshape(.{ 1, MG, idh });
        const ge0 = rel.cmp(zero_i, .GE).convert(.i32);
        const ltc = rel.cmp(complete.reshape(.{ 1, 1, 1 }), .LT).convert(.i32);
        const wmask = ge0.mul(ltc).cmp(zero_i, .GT).broadcastTo(st.kgr.shape());
        const kgr_out = Tensor.select(wmask, cand.broadcastTo(st.kgr.shape()), st.kgr);

        // Final psum: sequential sum of the partial group's rem = nv%ratio keys
        // (kz already zero-pads beyond nv), reset to 0 when rem == 0.
        const rem = nv.sub(complete.mul(ratio_i));
        const pg_idx = Tensor.select(complete.cmp(Tensor.scalar(NG, .i32), .GE), Tensor.scalar(NG - 1, .i32), complete);
        const pgroup = k4.dynSlice1d(1, pg_idx, 1).reshape(.{ B, ratio, idh });
        var pacc = pgroup.slice1d(1, 0, 1).reshape(.{ B, idh });
        inline for (1..@as(usize, @intCast(ratio))) |j| {
            pacc = pacc.add(pgroup.slice1d(1, @intCast(j), 1).reshape(.{ B, idh }));
        }
        const psum_out = Tensor.select(rem.cmp(zero_i, .EQ).broadcastTo(pacc.shape()), zero_f.broadcastTo(pacc.shape()), pacc);

        const out2 = flash.attnDyn(B, heads, kv, N, hd, L, qr, K_new, V_new, pos).convert(qg.dtype());
        const o = dense(out2.mul(gate.sigmoid()), self.o_proj);
        return .{ .out = o, .st = .{ .K = K_new, .V = V_new, .kgr = kgr_out, .psum = psum_out } };
    }
};

// ---- Mixture of Experts ----

/// Gather the top-k selected experts' rows from a QW weight. q [E,M,C] ->
/// [k,M,C]; s [E,1,C] -> [k,1,C] (null stays null). i8 gather halves the
/// expert weight traffic; dequant happens after, on just the k gathered rows.
/// Gather rows of a 1-D tensor (gatherRows is 2-D): t[A] -> t[idx[A]].
fn gather1(t: Tensor, idx: Tensor) Tensor {
    return t.reshape(.{ t.dim(0), 1 }).gatherRows(idx).reshape(.{idx.dim(0)});
}

fn gatherExpert(w: QW, idx: Tensor, E: i64, M: i64, C: i64) QW {
    const k = idx.dim(0);
    const q = w.q.reshape(.{ E, M * C }).gatherRows(idx).reshape(.{ k, M, C });
    const s = if (w.s) |sv| blk: {
        const sm = sv.dim(1);
        break :blk sv.reshape(.{ E, sm * C }).gatherRows(idx).reshape(.{ k, sm, C });
    } else null;
    return .{ .q = q, .s = s, .red = w.red, .rep = w.rep };
}

pub const MoE = struct {
    router_w: Tensor, // [H, E]
    /// Reference f16 expert weights. NULL when the packed representation is
    /// the model weight (13.6 expert storage policy): Q4_K gate_up / Q5_K
    /// down layers carry gu_*/dn_* only. forward() is reference-only.
    gate_up: ?QW = null, // q [E, H, 2I], s [E, 1, 2I]
    down: ?QW = null, // q [E, I, H], s [E, 1, H]
    shared_gate: QW, // [H, I_shared]
    shared_up: QW,
    shared_down: QW, // [I_shared, H]
    shared_gate_w: Tensor, // [H, 1]
    // Affine-int4 packed gate_up (11.9): when set, grouped prefill dequants
    // in-kernel (0.625 B/wt vs 2 B/wt f16). q [E,2I,H/2] i8 codes 0..15;
    // sc/mn f16 [E,2I,H/32]. Null => f16 QW path (default, byte-identical).
    gu_q: ?Tensor = null,
    gu_sc: ?Tensor = null,
    gu_mn: ?Tensor = null,
    // 13.3b: fragment-native direct-global Q4 gate_up [E,I/64,H/32,4,2,16,16]
    // u8 (i8wmma.packWeightsExpert). gateUpP reads it with no weight LDS.
    gu_qp: ?Tensor = null,
    // 13.6b: Q5_K gate/up byte codes [E,2I,H] u8 (q in [0,31]) + f16 sc/mn
    // [E,2I,H/32]. Decode gemv5Idx(2I,H); prefill batched5 bridge (gateUp5P
    // fly kernel later). Null => f16 QW path.
    gu5_q: ?Tensor = null,
    gu5_sc: ?Tensor = null,
    gu5_mn: ?Tensor = null,
    // 13.6c: IQ4_XS gate/up symmetric signed-byte codes [E,2I,H] i8 (iq4nl
    // grid, -127..113) + f16 sc [E,2I,H/32]; w = q*sc, no min. Decode
    // gemvSymIdx(2I,H); prefill batchedSym bridge. Null => f16 QW path.
    gu4x_q: ?Tensor = null,
    gu4x_sc: ?Tensor = null,
    // Affine-int5 packed down (11.12): Q5_K is natively affine 5-bit
    // (w = d*q - min, q in [0,31]); byte codes [E,H,I] + f16 sc/mn [E,H,I/32].
    // Null => f16 QW path (default, byte-identical).
    dn_q: ?Tensor = null,
    dn_sc: ?Tensor = null,
    dn_mn: ?Tensor = null,
    // 13.6d: Q6_K down source-exact pack (Astra §5): signed codes [E,H,I]
    // i8 (-32..31) + sc8 i8 [E,H,I/16] + d f16 [E,H,I/256]; w = q*(d*sc8)
    // formed in-kernel. Decode gemvSym6Idx(H,I); prefill batchedSym6 bridge.
    dn6_q: ?Tensor = null,
    dn6_sc8: ?Tensor = null,
    dn6_d: ?Tensor = null,

    /// Decode gate/up uses packed affine when available and either the f16
    /// reference is absent (packed storage) or WICK_MOEINT prefers it.
    fn guPacked(self: MoE) bool {
        return self.gu_q != null and (self.gate_up == null or useMoeInt());
    }
    fn gu5Packed(self: MoE) bool {
        return self.gu5_q != null and (self.gate_up == null or useMoeInt());
    }
    fn gu4xPacked(self: MoE) bool {
        return self.gu4x_q != null and (self.gate_up == null or useMoeInt());
    }
    fn dnPacked(self: MoE) bool {
        return self.dn_q != null and (self.down == null or useMoeInt());
    }
    fn dn6Packed(self: MoE) bool {
        return self.dn6_q != null and (self.down == null or useMoeInt());
    }

    /// Reference-only dense all-experts forward (parity/training). Packed-only
    /// models must use step/step2/grouped.
    pub fn forward(self: MoE, x: Tensor, cfg: Config) Tensor {
        const guw = self.gate_up orelse @panic("MoE.forward requires reference gate_up weights");
        const dnw = self.down orelse @panic("MoE.forward requires reference down weights");
        const B = x.dim(0);
        const T = x.dim(1);
        const H = cfg.hidden_size;
        const E = cfg.num_experts;
        const I = cfg.moe_intermediate_size;
        const k: u32 = @intCast(cfg.num_experts_per_tok);
        const N = B * T;
        const flat = x.reshape(.{ N, H });

        const probs = dense(flat, self.router_w).softmax(1);
        const tk = probs.topk(k);
        var w = tk.values;
        if (cfg.norm_topk_prob) w = w.div(w.sumAxis(1).broadcastTo(w.shape()));
        const eiota = Tensor.iota(.init(.{E}, .i32), 0).reshape(.{ 1, 1, E });
        const mask = tk.indices.reshape(.{ N, k, 1 }).cmp(eiota, .EQ).convert(x.dtype());
        const route = mask.mul(w.reshape(.{ N, k, 1 })).sumAxis(1).reshape(.{ N, E });

        // Dense expert compute: all experts on all tokens, then route.
        const xe = flat.reshape(.{ 1, N, H }).broadcastTo(.init(.{ E, N, H }, x.dtype()));
        const gu = bmmNd(xe, guw.dequant()); // [E,N,2I]
        const act = gu.slice1d(2, 0, I).silu().mul(gu.slice1d(2, I, I));
        const eo = bmmNd(act, dnw.dequant()); // [E,N,H]
        const routed = eo.mul(route.transpose(.{ 1, 0 }).reshape(.{ E, N, 1 })).sumAxis(0).reshape(.{ N, H });

        const sh = dense(flat, self.shared_gate).silu().mul(dense(flat, self.shared_up));
        const sho = dense(sh, self.shared_down);
        const sg = dense(flat, self.shared_gate_w).sigmoid();
        return routed.add(sho.mul(sg)).reshape(.{ B, T, H });
    }


    /// O(1) decode (N=1): gather ONLY the top-k selected experts' weights and
    /// compute those, instead of all E densely. Cuts expert weight traffic by
    /// E/k (~32x for 256/top-8) — the dominant decode bottleneck. Same math as
    /// forward (non-selected experts contribute exactly 0 to the routed sum).
    pub fn step(self: MoE, x: Tensor, comptime cfg: Config) Tensor {
        if (std.c.getenv("WICK_NOMOE") != null) return x; // profiling only: isolate MoE cost
        const H = cfg.hidden_size;
        const E = cfg.num_experts;
        const I = cfg.moe_intermediate_size;
        const k: u32 = @intCast(cfg.num_experts_per_tok);
        const flat = x.reshape(.{ 1, H });
        const probs = dense(flat, self.router_w).softmax(1);
        const tk = probs.topk(k);
        var w = tk.values; // [1,k]
        if (cfg.norm_topk_prob) w = w.div(w.sumAxis(1).broadcastTo(w.shape()));
        const idx = tk.indices.reshape(.{k}); // [k] i32
        const xe = flat.reshape(.{ 1, 1, H }).broadcastTo(.init(.{ k, 1, H }, x.dtype()));
        // 13.7a: packed paths fuse gate/up GEMV + SiLU-product in one kernel
        // (gateUpIdx*, §8.3); f16 fallback keeps the split/silu/mul chain.
        const act = if (self.guPacked()) blk: {
            const x2 = flat.convert(.f16).broadcastTo(.init(.{ k, H }, .f16));
            break :blk affine.gateUpIdx4(2 * I, H, k, x2, idx, self.gu_q.?, self.gu_sc.?, self.gu_mn.?).reshape(.{ k, 1, I }).convert(x.dtype());
        } else if (self.gu5Packed()) blk: {
            const x2 = flat.convert(.f16).broadcastTo(.init(.{ k, H }, .f16));
            break :blk affine.gateUpIdx5(2 * I, H, k, x2, idx, self.gu5_q.?, self.gu5_sc.?, self.gu5_mn.?).reshape(.{ k, 1, I }).convert(x.dtype());
        } else if (self.gu4xPacked()) blk: {
            const x2 = flat.convert(.f16).broadcastTo(.init(.{ k, H }, .f16));
            break :blk affine.gateUpIdx4x(2 * I, H, k, x2, idx, self.gu4x_q.?, self.gu4x_sc.?).reshape(.{ k, 1, I }).convert(x.dtype());
        } else blk: {
            const g = bmmNd(xe, gatherExpert(self.gate_up orelse @panic("MoE.step: no gate_up weights"), idx, E, H, 2 * I).dequant()); // [k,1,2I]
            break :blk g.slice1d(2, 0, I).silu().mul(g.slice1d(2, I, I));
        };
        // 13.7b: packed down paths fuse down GEMV + route-weighted reduce
        // (downIdx*, §8.4) -> routed [1,H] directly, no [k,1,H] intermediate;
        // f16 fallback keeps the eo route-mul + sumAxis chain.
        const routed = if (self.dnPacked()) blk: {
            const a2 = act.reshape(.{ k, I }).convert(.f16);
            const w2 = w.reshape(.{k}).convert(.f16);
            break :blk affine.downIdx5(H, I, k, k, a2, idx, w2, self.dn_q.?, self.dn_sc.?, self.dn_mn.?).convert(x.dtype());
        } else if (self.dn6Packed()) blk: {
            const a2 = act.reshape(.{ k, I }).convert(.f16);
            const w2 = w.reshape(.{k}).convert(.f16);
            break :blk affine.downIdx6(H, I, k, k, a2, idx, w2, self.dn6_q.?, self.dn6_sc8.?, self.dn6_d.?).convert(x.dtype());
        } else blk: {
            const eo = bmmNd(act, gatherExpert(self.down orelse @panic("MoE.step: no down weights"), idx, E, I, H).dequant()); // [k,1,H]
            break :blk eo.mul(w.reshape(.{ k, 1, 1 })).sumAxis(0).reshape(.{ 1, H });
        };
        const sh = dense(flat, self.shared_gate).silu().mul(dense(flat, self.shared_up));
        const sho = dense(sh, self.shared_down);
        const sg = dense(flat, self.shared_gate_w).sigmoid();
        return routed.add(sho.mul(sg)).reshape(.{ 1, 1, H });
    }

    /// T=2 batched step: router/shared experts are M=2 gemms; the routed
    /// experts gather T*k distinct expert matrices and bmm over them, then
    /// reduce per token. Weights read once for the pair.
    pub fn step2(self: MoE, x: Tensor, comptime cfg: Config) Tensor {
        if (std.c.getenv("WICK_NOMOE") != null) return x; // profiling only: isolate MoE cost
        const H = cfg.hidden_size;
        const E = cfg.num_experts;
        const I = cfg.moe_intermediate_size;
        const k: i64 = @intCast(cfg.num_experts_per_tok);
        const T = x.dim(1);
        const Tk = T * k;
        const flat = x.reshape(.{ T, H });
        const probs = dense(flat, self.router_w).softmax(1);
        const tk = probs.topk(@intCast(k));
        var w = tk.values; // [T,k]
        if (cfg.norm_topk_prob) w = w.div(w.sumAxis(1).broadcastTo(w.shape()));
        const idx = tk.indices.reshape(.{Tk}); // [T*k] i32
        const xe = flat.reshape(.{ T, 1, 1, H }).broadcastTo(.init(.{ T, k, 1, H }, x.dtype())).reshape(.{ Tk, 1, H });
        const act = if (self.guPacked()) blk: {
            const x2 = flat.convert(.f16).reshape(.{ T, 1, H }).broadcastTo(.init(.{ T, k, H }, .f16)).reshape(.{ Tk, H });
            break :blk affine.gateUpIdx4(2 * I, H, Tk, x2, idx, self.gu_q.?, self.gu_sc.?, self.gu_mn.?).reshape(.{ Tk, 1, I }).convert(x.dtype());
        } else if (self.gu5Packed()) blk: {
            const x2 = flat.convert(.f16).reshape(.{ T, 1, H }).broadcastTo(.init(.{ T, k, H }, .f16)).reshape(.{ Tk, H });
            break :blk affine.gateUpIdx5(2 * I, H, Tk, x2, idx, self.gu5_q.?, self.gu5_sc.?, self.gu5_mn.?).reshape(.{ Tk, 1, I }).convert(x.dtype());
        } else if (self.gu4xPacked()) blk: {
            const x2 = flat.convert(.f16).reshape(.{ T, 1, H }).broadcastTo(.init(.{ T, k, H }, .f16)).reshape(.{ Tk, H });
            break :blk affine.gateUpIdx4x(2 * I, H, Tk, x2, idx, self.gu4x_q.?, self.gu4x_sc.?).reshape(.{ Tk, 1, I }).convert(x.dtype());
        } else blk: {
            const g = bmmNd(xe, gatherExpert(self.gate_up orelse @panic("MoE.step2: no gate_up weights"), idx, E, H, 2 * I).dequant()); // [Tk,1,2I]
            break :blk g.slice1d(2, 0, I).silu().mul(g.slice1d(2, I, I));
        };
        // 13.7b: fused down GEMV + route-weighted reduce -> routed [T,H].
        const routed = if (self.dnPacked()) blk: {
            const a2 = act.reshape(.{ Tk, I }).convert(.f16);
            const w2 = w.reshape(.{Tk}).convert(.f16);
            break :blk affine.downIdx5(H, I, k, Tk, a2, idx, w2, self.dn_q.?, self.dn_sc.?, self.dn_mn.?).convert(x.dtype());
        } else if (self.dn6Packed()) blk: {
            const a2 = act.reshape(.{ Tk, I }).convert(.f16);
            const w2 = w.reshape(.{Tk}).convert(.f16);
            break :blk affine.downIdx6(H, I, k, Tk, a2, idx, w2, self.dn6_q.?, self.dn6_sc8.?, self.dn6_d.?).convert(x.dtype());
        } else blk: {
            const eo = bmmNd(act, gatherExpert(self.down orelse @panic("MoE.step2: no down weights"), idx, E, I, H).dequant()); // [Tk,1,H]
            break :blk eo.mul(w.reshape(.{ Tk, 1, 1 })).reshape(.{ T, k, H }).sumAxis(1).reshape(.{ T, H });
        };
        const sh = dense(flat, self.shared_gate).silu().mul(dense(flat, self.shared_up));
        const sho = dense(sh, self.shared_down);
        const sg = dense(flat, self.shared_gate_w).sigmoid();
        return routed.add(sho.mul(sg)).reshape(.{ 1, T, H });
    }

    /// Grouped prefill MoE (large C): sort the N*k token->expert assignments
    /// by expert, scatter tokens into a capacity-padded [E,cap,H] buffer, run
    /// ONE bmm per expert weight (each weight read exactly once, vs C*k
    /// redundant gathers in step2), gather back and scatter-add per token.
    /// Assignments beyond `cap` for an expert are dropped (contribute 0);
    /// exact whenever no expert receives more than cap tokens. Inference
    /// only: sort/scatter are not taped for gradients.
    pub fn grouped(self: MoE, x: Tensor, comptime cap: i64, nv: Tensor, comptime cfg: Config) Tensor {
        if (std.c.getenv("WICK_NOMOE") != null) return x; // profiling only: isolate MoE cost
        const B = x.dim(0);
        const T = x.dim(1);
        const H = cfg.hidden_size;
        const E = cfg.num_experts;
        const I = cfg.moe_intermediate_size;
        const k: i64 = @intCast(cfg.num_experts_per_tok);
        const N = B * T;
        const A = N * k;
        const flat = x.reshape(.{ N, H });
        const probs = dense(flat, self.router_w).softmax(1);
        const tk = probs.topk(@intCast(k));
        var w = tk.values; // [N,k]
        if (cfg.norm_topk_prob) w = w.div(w.sumAxis(1).broadcastTo(w.shape()));
        const eidx = tk.indices.reshape(.{A}); // [A] expert per assignment
        const tidx = Tensor.iota(.init(.{ N, k }, .i32), 0).reshape(.{A});
        // Padded tail: pad assignments (token >= nv) sort AFTER valid ones
        // within each expert (never consume capacity) and are zeroed via vf.
        // nv == N => key = 2*eidx: same stable order as eidx (bit-exact).
        const tvalid = tidx.cmp(nv, .LT);
        const key = eidx.mul(Tensor.scalar(2, .i32)).add(Tensor.scalar(1, .i32).sub(tvalid.convert(.i32)));
        const perm = Tensor.fromZml(key.z.argsort(0, .{})); // stable
        const se = gather1(eidx, perm); // sorted expert ids
        const st = gather1(tidx, perm); // sorted token ids
        const sw = gather1(w.reshape(.{A}), perm); // sorted route weights
        // Exclusive per-expert starts (12.6): one scan kernel over the sorted
        // ids replaces onehot[A,E]+sumAxis+triangular[E,E] bmm (~6 dispatches).
        const starts = affine.expertStarts(E, se, Tensor.scalar(@as(i32, @intCast(A)), .i32).reshape(.{1}));
        const jota = Tensor.iota(.init(.{A}, .i32), 0);
        const slot = jota.sub(gather1(starts, se)); // within-expert rank
        const valid = slot.cmp(Tensor.scalar(cap, .i32), .LT).convert(.i32).mul(tvalid.convert(.i32)).cmp(Tensor.scalar(0, .i32), .GT);
        const slot_safe = slot.mul(valid.convert(.i32)); // overflow -> slot 0, zeroed update
        const vf = valid.convert(x.dtype()).reshape(.{ A, 1 });
        // Dispatch: scatter-add token rows into [E*cap,H] (zeros elsewhere),
        // addressed by flat_idx = expert*cap + slot (single index axis).
        const flat_idx = se.mul(Tensor.scalar(cap, .i32)).add(slot_safe);
        const xrows = flat.gatherRows(st).mul(vf);
        const xpad = Tensor.scalar(0, x.dtype()).broadcastTo(.init(.{ E * cap, H }, x.dtype()));
        const xpad2 = Tensor.fromZml(xpad.z.scatterSlices(@as([]const zml.Tensor, &.{flat_idx.z}), xrows.z, .{ .update_fn = zml.Tensor.ScatterOpts.increment })).reshape(.{ E, cap, H });
        // Expert compute: each weight matrix read once. Affine-int4 packed
        // gate_up (when present) dequants in the Triton kernel; else f16 QW.
        const i8w = useI8Wmma();
        // Packed when available and either the f16 reference is absent
        // (packed storage) or WICK_I8WMMA prefers the integer kernel.
        const gu_packed = self.gu_q != null and (self.gate_up == null or i8w);
        const gu_fused = gu_packed and self.gu_qp != null;
        const gu5_packed = self.gu5_q != null and (self.gate_up == null or i8w);
        const gu4x_packed = self.gu4x_q != null and (self.gate_up == null or i8w);
        const gu = if (std.c.getenv("WICK_NOMOE_GU") != null) Tensor.scalar(0, x.dtype()).broadcastTo(.init(.{ E, cap, if (gu_fused) I else 2 * I }, x.dtype())) else if (gu_packed) blk: {
            const xa = if (xpad2.dtype() != .f16) xpad2.convert(.f16) else xpad2;
            const ya = if (gu_fused) blk2: {
                const q8 = i8wmma.quantize(E, cap, H, xa);
                break :blk2 i8wmma.gateUpP(E, cap, I, H, true, q8.xq, q8.xd, q8.xs, self.gu_qp.?, self.gu_sc.?, self.gu_mn.?);
            } else affine.batched(cap, 2 * I, H, E, xa, self.gu_q.?, self.gu_sc.?, self.gu_mn.?);
            // bmmNd returns the activation dtype; match it so downstream
            // route-weight math (f32 in the server) sees the same dtype.
            break :blk if (ya.dtype() != x.dtype()) ya.convert(x.dtype()) else ya;
        } else if (gu5_packed) blk: {
            // Q5_K byte-code bridge (13.6b): in-kernel affine dequant, same
            // math as the f16 path; gateUp5P fly kernel is the final form.
            const xa = if (xpad2.dtype() != .f16) xpad2.convert(.f16) else xpad2;
            const ya = affine.batched5(cap, 2 * I, H, E, xa, self.gu5_q.?, self.gu5_sc.?, self.gu5_mn.?);
            break :blk if (ya.dtype() != x.dtype()) ya.convert(x.dtype()) else ya;
        } else if (gu4x_packed) blk: {
            // IQ4_XS symmetric byte-code bridge (13.6c): w = q*sc in-kernel.
            const xa = if (xpad2.dtype() != .f16) xpad2.convert(.f16) else xpad2;
            const ya = affine.batchedSym(cap, 2 * I, H, E, xa, self.gu4x_q.?, self.gu4x_sc.?);
            break :blk if (ya.dtype() != x.dtype()) ya.convert(x.dtype()) else ya;
        } else bmmNd(xpad2, (self.gate_up orelse @panic("MoE.grouped: no gate_up weights")).dequant()); // [E,cap,2I]
        // i8wmma fuse=true already applies silu(gate)*up -> [E,cap,I].
        const act = if (gu_fused) gu else gu.slice1d(2, 0, I).silu().mul(gu.slice1d(2, I, I));
        const eo = if (std.c.getenv("WICK_NOMOE_DN") != null) Tensor.scalar(0, x.dtype()).broadcastTo(.init(.{ E, cap, H }, x.dtype())) else if (self.dn_q) |dq| blk: {
            const aa = if (act.dtype() != .f16) act.convert(.f16) else act;
            const yd = affine.batched5(cap, H, I, E, aa, dq, self.dn_sc.?, self.dn_mn.?);
            break :blk if (yd.dtype() != x.dtype()) yd.convert(x.dtype()) else yd;
        } else if (self.dn6_q) |dq| blk: {
            // Q6_K source-exact bridge (13.6d): w = q*(d*sc8) in-kernel.
            const aa = if (act.dtype() != .f16) act.convert(.f16) else act;
            const yd = affine.batchedSym6(cap, H, I, E, aa, dq, self.dn6_sc8.?, self.dn6_d.?);
            break :blk if (yd.dtype() != x.dtype()) yd.convert(x.dtype()) else yd;
        } else bmmNd(act, (self.down orelse @panic("MoE.grouped: no down weights")).dequant()); // [E,cap,H]
        // Combine: gather each assignment's result, weight, scatter-add per token.
        const yrows = eo.reshape(.{ E * cap, H }).gatherRows(flat_idx);
        const contrib = yrows.mul(sw.reshape(.{ A, 1 })).mul(vf);
        const out0 = Tensor.scalar(0, x.dtype()).broadcastTo(.init(.{ N, H }, x.dtype()));
        const routed = Tensor.fromZml(out0.z.scatterSlices(@as([]const zml.Tensor, &.{st.z}), contrib.z, .{ .update_fn = zml.Tensor.ScatterOpts.increment }));
        if (std.c.getenv("WICK_NOMOE_SH") != null) return routed.reshape(.{ B, T, H });
        const sh = dense(flat, self.shared_gate).silu().mul(dense(flat, self.shared_up));
        const sho = dense(sh, self.shared_down);
        const sg = dense(flat, self.shared_gate_w).sigmoid();
        return routed.add(sho.mul(sg)).reshape(.{ B, T, H });
    }
};

// ---- Gated residual hyper-connections ----

pub const GatedResidual = struct {
    norm_w: Tensor, // [hc*H]
    mix_down: QW, // [hc*H, lowrank]
    mix_up: QW, // [lowrank, hc*H]
    inject_w: ?QW, // [hc*H, hc] packed Q8_0 or f16 (null for the final mixer)

    /// Group-RMSNorm over branches, gated low-rank input mix -> [B,T,H].
    pub fn mix(self: GatedResidual, hyper: Tensor, cfg: Config) Tensor {
        const B = hyper.dim(0);
        const T = hyper.dim(1);
        const hc = cfg.hc_count;
        const H = cfg.hidden_size;
        if (useNoHC()) return Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, T, H }, .f32));
        const h4 = hyper.reshape(.{ B, T, hc, H });
        const f3 = useFused3() and B == 1 and T == 1 and hc == 4 and H == 2048;
        const pf3 = useFused3() and B == 1 and T == 256 and hc == 4 and H == 2048;
        const normed = if (f3) fused.hcNorm(4, 2048, 1e-6, hyper.reshape(.{ 1, hc * H }), self.norm_w).reshape(.{ B, T, hc * H }) else if (pf3) fused.hcNormPrefill(4, 2048, 256, 1e-6, hyper.reshape(.{ 256, hc * H }), self.norm_w).reshape(.{ B, T, hc * H }) else rmsNorm(h4, self.norm_w.reshape(.{ hc, H }), cfg.rms_norm_eps).reshape(.{ B, T, hc * H });
        const f4 = f3 and useFused4() and self.mix_down.sym != null and cfg.hc_lowrank == 256;
        const hidden = if (f4) fused.hcDown(256, 8192, 4, normed.reshape(.{ 1, hc * H }), self.mix_down.q, self.mix_down.sym.?.sc).reshape(.{ B, T, cfg.hc_lowrank }) else dense(normed, self.mix_down).scale(1.0 / @as(f64, @floatFromInt(hc))).silu();
        const m_raw = dense(hidden, self.mix_up);
        if (f3) return fused.hcMix(4, 2048, m_raw.reshape(.{ 1, hc * H }), normed.reshape(.{ 1, hc * H })).reshape(.{ B, T, H });
        if (pf3) return fused.hcMixPrefill(4, 2048, 256, m_raw.reshape(.{ 256, hc * H }), normed.reshape(.{ 256, hc * H })).reshape(.{ B, T, H });
        return m_raw.sigmoid().reshape(.{ B, T, hc, H }).mul(normed.reshape(.{ B, T, hc, H })).sumAxis(2).scale(1.0 / @as(f64, @floatFromInt(hc))).reshape(.{ B, T, H });
    }

    pub const Mixed = struct { mixed: Tensor, hyper: Tensor, inject: Tensor };

    pub fn forward(self: GatedResidual, hyper: Tensor, cfg: Config) Mixed {
        const B = hyper.dim(0);
        const T = hyper.dim(1);
        const hc = cfg.hc_count;
        const H = cfg.hidden_size;
        if (useNoHC()) return .{ .mixed = Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, T, H }, .f32)), .hyper = hyper, .inject = Tensor.scalar(0, .f32).broadcastTo(.init(.{ B, T, hc }, .f32)) };
        const h4 = hyper.reshape(.{ B, T, hc, H });
        const f3 = useFused3() and B == 1 and T == 1 and hc == 4 and H == 2048;
        const pf3 = useFused3() and B == 1 and T == 256 and hc == 4 and H == 2048;
        const normed = if (f3) fused.hcNorm(4, 2048, 1e-6, hyper.reshape(.{ 1, hc * H }), self.norm_w).reshape(.{ B, T, hc * H }) else if (pf3) fused.hcNormPrefill(4, 2048, 256, 1e-6, hyper.reshape(.{ 256, hc * H }), self.norm_w).reshape(.{ B, T, hc * H }) else rmsNorm(h4, self.norm_w.reshape(.{ hc, H }), cfg.rms_norm_eps).reshape(.{ B, T, hc * H });
        const f4 = f3 and useFused4() and self.mix_down.sym != null and cfg.hc_lowrank == 256;
        const hidden = if (f4) fused.hcDown(256, 8192, 4, normed.reshape(.{ 1, hc * H }), self.mix_down.q, self.mix_down.sym.?.sc).reshape(.{ B, T, cfg.hc_lowrank }) else dense(normed, self.mix_down).scale(1.0 / @as(f64, @floatFromInt(hc))).silu();
        const m_raw = dense(hidden, self.mix_up);
        const mixed = if (f3) fused.hcMix(4, 2048, m_raw.reshape(.{ 1, hc * H }), normed.reshape(.{ 1, hc * H })).reshape(.{ B, T, H }) else if (pf3) fused.hcMixPrefill(4, 2048, 256, m_raw.reshape(.{ 256, hc * H }), normed.reshape(.{ 256, hc * H })).reshape(.{ B, T, H }) else m_raw.sigmoid().reshape(.{ B, T, hc, H }).mul(normed.reshape(.{ B, T, hc, H })).sumAxis(2).scale(1.0 / @as(f64, @floatFromInt(hc))).reshape(.{ B, T, H });
        const inj = dense(normed, self.inject_w.?).scale(1.0 / @as(f64, @floatFromInt(hc))).sigmoid().scale(2);
        return .{ .mixed = mixed, .hyper = hyper, .inject = inj };
    }
};

/// hyper + block (x) inject, flattened back to [B,T,hc*H].
fn inject(hyper: Tensor, block: Tensor, inj: Tensor, cfg: Config) Tensor {
    const B = hyper.dim(0);
    const T = hyper.dim(1);
    const hc = cfg.hc_count;
    const H = cfg.hidden_size;
    const b4 = block.reshape(.{ B, T, 1, H });
    const inj4 = inj.reshape(.{ B, T, hc, 1 });
    return hyper.add(b4.mul(inj4).reshape(.{ B, T, hc * H }));
}

/// PLE: per-layer n-gram hash embeddings (qwen4exp build_ple). The gathered
/// embedding `emb[B,T,n_heads*head_dim]` is computed on the host (n-gram hash
/// + IQ4_NL row gather, see gguf.pleEmbed) and fed as an input. PLE projects
/// it to a gated value plus a dilated-causal-conv term, added to the residual
/// `hidden[B,T,hc*H]` BEFORE the layer's hyper-connection mix. Applied at a
/// single layer (cfg.ple_layer); the staged driver inserts it as its own exe.
pub const Ple = struct {
    key: Tensor, // [H, hc*H]
    value: Tensor, // [H, H]
    norm_key: Tensor, // [hc*H]
    norm_query: Tensor, // [hc*H]
    norm_conv: Tensor, // [hc*H]
    conv_w: Tensor, // [hc*H, K]

    fn prep(self: Ple, emb: Tensor, hidden: Tensor, cfg: Config) struct { gated: Tensor, normed: Tensor } {
        const B = hidden.dim(0);
        const T = hidden.dim(1);
        const hc = cfg.hc_count;
        const H = cfg.hidden_size;
        const e = emb.convert(.f32);
        const key = dense(e, self.key);
        const val = dense(e, self.value);
        const keyn = groupNorm(key, self.norm_key, cfg).reshape(.{ B, T, hc, H });
        const query = groupNorm(hidden, self.norm_query, cfg).reshape(.{ B, T, hc, H });
        const s = keyn.mul(query).sumAxis(3).scale(1.0 / @sqrt(@as(f64, @floatFromInt(H))));
        const mag = s.abs().maximum(Tensor.scalar(1e-6, s.dtype())).sqrt();
        const gate = s.sign().mul(mag).sigmoid();
        const gated = val.reshape(.{ B, T, 1, H }).mul(gate.reshape(.{ B, T, hc, 1 })).reshape(.{ B, T, hc * H });
        const normed = groupNorm(gated, self.norm_conv, cfg);
        return .{ .gated = gated, .normed = normed };
    }

    /// Prefill: emb[B,T,E], hidden[B,T,hc*H] -> hidden'[B,T,hc*H].
    pub fn forward(self: Ple, emb: Tensor, hidden: Tensor, cfg: Config) Tensor {
        const p = self.prep(emb, hidden, cfg);
        const conv = dilatedConv1d(p.normed, self.conv_w, cfg.ple_conv_kernel, cfg.ple_ngram_size).silu();
        return hidden.add(p.gated).add(conv);
    }

    /// Decode conv history: the last (K-1)*dil normalized values [B,hist,hc*H].
    pub const State = struct { conv: Tensor };

    /// O(1) step: one token, threading the dilated-conv history.
    pub fn step(self: Ple, emb: Tensor, hidden: Tensor, st: State, cfg: Config) struct { out: Tensor, st: State } {
        const p = self.prep(emb, hidden, cfg);
        const K = cfg.ple_conv_kernel;
        const dil = cfg.ple_ngram_size;
        const hist = (K - 1) * dil;
        const C = p.normed.dim(2);
        const padded = Tensor.concat(&.{ st.conv, p.normed }, 1);
        const wg = if (self.conv_w.dtype() != p.normed.dtype()) self.conv_w.convert(p.normed.dtype()) else self.conv_w;
        var acc: ?Tensor = null;
        for (0..@intCast(K)) |j| {
            const start = hist - (K - 1 - @as(i64, @intCast(j))) * dil;
            const win = padded.slice1d(1, start, 1);
            const wj = wg.slice1d(1, @intCast(j), 1).reshape(.{ 1, 1, C });
            const term = win.mul(wj);
            acc = if (acc) |a| a.add(term) else term;
        }
        const conv_out = acc.?.silu();
        const new_conv = padded.slice1d(1, 1, hist);
        return .{ .out = hidden.add(p.gated).add(conv_out), .st = .{ .conv = new_conv } };
    }

    /// T=2 batched step: prep + dilated causal conv are T-generic; the two
    /// conv-history snapshots (after token 0 / after token 1) are slices of
    /// the padded window.
    pub fn step2(self: Ple, emb: Tensor, hidden: Tensor, st: State, cfg: Config) struct { out: Tensor, st1: State, st2: State } {
        const r = self.stepN(2, emb, hidden, st, Tensor.scalar(2, .i32), cfg);
        return .{ .out = r.out, .st1 = r.sts[0], .st2 = r.sts[1] };
    }

    pub fn stepN(self: Ple, comptime N: usize, emb: Tensor, hidden: Tensor, st: State, nv: Tensor, cfg: Config) struct { out: Tensor, sts: [N]State } {
        const p = self.prep(emb, hidden, cfg);
        const K = cfg.ple_conv_kernel;
        const dil = cfg.ple_ngram_size;
        const hist = (K - 1) * dil;
        const C = p.normed.dim(2);
        // History-aware dilated causal conv over the pair (NOT zero-padded:
        // the left context comes from st.conv, exactly as in the T=1 step).
        const padded = Tensor.concat(&.{ st.conv, p.normed }, 1); // [1,hist+N,C]
        const wg = if (self.conv_w.dtype() != p.normed.dtype()) self.conv_w.convert(p.normed.dtype()) else self.conv_w;
        var acc: ?Tensor = null;
        for (0..@intCast(K)) |j| {
            const start = hist - (K - 1 - @as(i64, @intCast(j))) * dil;
            const win = padded.slice1d(1, start, N); // [1,N,C]
            const wj = wg.slice1d(1, @intCast(j), 1).reshape(.{ 1, 1, C });
            const term = win.mul(wj);
            acc = if (acc) |a| a.add(term) else term;
        }
        const conv = acc.?.silu();
        var sts: [N]State = undefined;
        inline for (0..N) |t| {
            // Padded tail: final conv history ends at the last VALID token.
            sts[t] = .{ .conv = if (t == N - 1) padded.dynSlice1d(1, nv, hist) else padded.slice1d(1, t + 1, hist) };
        }
        return .{ .out = hidden.add(p.gated).add(conv), .sts = sts };
    }
};

/// Multi-Token Prediction head (blk.40.nextn): a full QSA decoder layer fed by
/// eh_proj([enorm(emb) ; hnorm(h_prev)]) per hc stream, plus a head mixer that
/// reuses the main lm_head. Drafts the next-next token from the candidate next
/// token's embedding + the main model's pre-final-mixer residual.
pub const Mtp = struct {
    layer: Layer, // QSA (blk.40 attn + moe + hc)
    eh_proj: QW, // [2H, H]
    enorm: Tensor, // [H]
    hnorm: Tensor, // [hc*H]
    head: GatedResidual, // hc_head_norm/down/up, inject_w = null

    /// Layer trunk without the vocab head: advances MTP KV state and produces
    /// the residual the next draft reads. Used for catch-up steps (state sync
    /// after accepted tokens) where logits are not needed — skips the 1GB
    /// lm_head read.
    pub fn trunk(self: Mtp, emb: Tensor, h_prev: Tensor, st: FullState, cos: Tensor, sin: Tensor, pos: Tensor, comptime cfg: Config) struct { h_next: Tensor, st: FullState } {
        const H = cfg.hidden_size;
        const hc = cfg.hc_count;
        const e = rmsNorm(emb.reshape(.{ 1, 1, H }), self.enorm, cfg.rms_norm_eps);
        const et = e.reshape(.{ 1, 1, 1, H }).broadcastTo(.init(.{ 1, 1, hc, H }, e.dtype()));
        const hn = groupNorm(h_prev, self.hnorm, cfg).reshape(.{ 1, 1, hc, H });
        const cat = Tensor.concat(&.{ et, hn }, 3); // [1,1,hc,2H]
        const res = dense(cat, self.eh_proj).reshape(.{ 1, 1, hc * H });
        const a = self.layer.attn_hc.forward(res, cfg);
        const r = self.layer.mixer.full.step(a.mixed, cos, sin, st, pos, cfg);
        const h = inject(a.hyper, r.out, a.inject, cfg);
        const m = self.layer.mlp_hc.forward(h, cfg);
        const mo = self.layer.moe.step(m.mixed, cfg);
        const h_next = inject(m.hyper, mo, m.inject, cfg);
        return .{ .h_next = h_next, .st = r.st };
    }


    /// N-token batched trunk (prefill catch-up): identical math to N
    /// sequential trunk calls in one graph. emb [1,N,H] = next-token
    /// embeddings, h_prev [1,N,hc*H] = main-model residual rows; MoE grouped
    /// (weights read once). Returns all N residuals + the FINAL KV state.
    pub fn trunkN(self: Mtp, comptime N: usize, emb: Tensor, h_prev: Tensor, st: FullState, cosN: Tensor, sinN: Tensor, pos: Tensor, nv: Tensor, comptime cap: i64, comptime cfg: Config) struct { h_next: Tensor, st: FullState } {
        const H = cfg.hidden_size;
        const hc = cfg.hc_count;
        const e = rmsNorm(emb, self.enorm, cfg.rms_norm_eps); // [1,N,H]
        const et = e.reshape(.{ 1, N, 1, H }).broadcastTo(.init(.{ 1, N, hc, H }, e.dtype()));
        const hn = groupNorm(h_prev, self.hnorm, cfg).reshape(.{ 1, N, hc, H });
        const cat = Tensor.concat(&.{ et, hn }, 3); // [1,N,hc,2H]
        const res = dense(cat, self.eh_proj).reshape(.{ 1, N, hc * H });
        const a = self.layer.attn_hc.forward(res, cfg);
        const r = self.layer.mixer.full.stepN(N, a.mixed, cosN, sinN, st, pos, nv, cfg);
        const h = inject(a.hyper, r.out, a.inject, cfg);
        const m = self.layer.mlp_hc.forward(h, cfg);
        const mo = self.layer.moe.grouped(m.mixed, cap, nv, cfg);
        const h_next = inject(m.hyper, mo, m.inject, cfg);
        return .{ .h_next = h_next, .st = r.sts[N - 1] };
    }

    pub fn step(self: Mtp, emb: Tensor, h_prev: Tensor, st: FullState, cos: Tensor, sin: Tensor, pos: Tensor, lm_head: QW, comptime cfg: Config) struct { logits: Tensor, h_next: Tensor, st: FullState } {
        const t = self.trunk(emb, h_prev, st, cos, sin, pos, cfg);
        const cur = self.head.mix(t.h_next, cfg);
        const logits = dense(cur.reshape(.{ 1, cfg.hidden_size }), lm_head);
        return .{ .logits = logits, .h_next = t.h_next, .st = t.st };
    }
};

/// Catch-up stage: MTP trunk only (no lm_head), for state sync after accept.
pub fn MtpCatchF(comptime cfg: Config) type {
    return struct {
        pub fn f(mtp: Mtp, emb: Tensor, h_prev: Tensor, st: FullState, cos: Tensor, sin: Tensor, pos: Tensor) struct { h_next: Tensor, st: FullState } {
            const t = mtp.trunk(emb, h_prev, st, cos, sin, pos, cfg);
            return .{ .h_next = t.h_next, .st = t.st };
        }
    };
}


/// Batched MTP catch-up over N committed tokens (state sync, no lm_head).
pub fn MtpCatchN(comptime cfg: Config, comptime N: usize, comptime cap: i64) type {
    return struct {
        pub fn f(mtp: Mtp, emb: Tensor, h_prev: Tensor, st: FullState, cosN: Tensor, sinN: Tensor, pos: Tensor, nv: Tensor) struct { h_next: Tensor, st: FullState } {
            const t = mtp.trunkN(N, emb, h_prev, st, cosN, sinN, pos, nv, cap, cfg);
            return .{ .h_next = t.h_next, .st = t.st };
        }
    };
}

pub fn MtpStep(comptime cfg: Config) type {
    return struct {
        pub fn f(mtp: Mtp, emb: Tensor, h_prev: Tensor, st: FullState, cos: Tensor, sin: Tensor, pos: Tensor, lm_head: QW) struct { logits: Tensor, h_next: Tensor, st: FullState } {
            const r = mtp.step(emb, h_prev, st, cos, sin, pos, lm_head, cfg);
            return .{ .logits = r.logits, .h_next = r.h_next, .st = r.st };
        }
    };
}

/// Whole MTP draft (12.5): embed row + RoPE + MTP step + lm_head in ONE exe.
/// Returns draft logits (host argmax -> d1) and the updated MTP KV state.
pub fn DraftAll(comptime cfg: Config) type {
    return struct {
        pub fn f(mtp: Mtp, embed: Tensor, lm_head: QW, ids: Tensor, h_prev: Tensor, st: FullState, pos: Tensor) struct { logits: Tensor, st: FullState } {
            const emb = embed.convert(.f32).gatherRows(ids).reshape(.{ 1, 1, cfg.hidden_size });
            const r = ropeTablesAt(pos.convert(.f32), 1, cfg);
            const t = mtp.step(emb, h_prev, st, r.cos, r.sin, pos, lm_head, cfg);
            return .{ .logits = t.logits, .st = t.st };
        }
    };
}

/// Whole MTP catch-up (12.5): embed row + RoPE + trunk in ONE exe (no head).
/// Syncs the MTP KV state after a committed draft token.
pub fn CatchAll(comptime cfg: Config) type {
    return struct {
        pub fn f(mtp: Mtp, embed: Tensor, ids: Tensor, h_prev: Tensor, st: FullState, pos: Tensor) struct { st: FullState } {
            const emb = embed.convert(.f32).gatherRows(ids).reshape(.{ 1, 1, cfg.hidden_size });
            const r = ropeTablesAt(pos.convert(.f32), 1, cfg);
            const t = mtp.trunk(emb, h_prev, st, r.cos, r.sin, pos, cfg);
            return .{ .st = t.st };
        }
    };
}

// ---- Decoder layer + model ----

pub const Layer = struct {
    mixer: union(enum) { linear: GatedDeltaNet, full: QSA },
    moe: MoE,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,

    pub fn forward(self: Layer, hyper: Tensor, cos: Tensor, sin: Tensor, cfg: Config) Tensor {
        const a = self.attn_hc.forward(hyper, cfg);
        const block = switch (self.mixer) {
            .linear => |gdn| gdn.forward(a.mixed, cfg),
            .full => |qsa| qsa.forward(a.mixed, cos, sin, cfg),
        };
        const h = inject(a.hyper, block, a.inject, cfg);
        const m = self.mlp_hc.forward(h, cfg);
        const mo = self.moe.forward(m.mixed, cfg);
        return inject(m.hyper, mo, m.inject, cfg);
    }
};

pub const Model = struct {
    cfg: Config,
    embed: Tensor, // [V, H]
    layers: []const Layer,
    final_mix: GatedResidual,
    lm_head: QW, // q [H, V], s [1, V]

    /// ids[T] (i32) -> hidden[T, H]. The frozen backbone up to (but not
    /// including) the lm_head projection. Split out so an adapter (e.g. LoRA)
    /// can be applied to the hidden state before the head.
    pub fn hidden(self: Model, ids: Tensor) Tensor {
        const T = ids.dim(0);
        const H = self.cfg.hidden_size;
        const emb = self.embed.convert(.f32).gatherRows(ids).reshape(.{ 1, T, H });
        var hyper = tileHC(emb, self.cfg.hc_count);
        const tables = ropeTables(T, self.cfg);
        for (self.layers) |layer| {
            hyper = layer.forward(hyper, tables.cos, tables.sin, self.cfg);
        }
        const h = self.final_mix.mix(hyper, self.cfg);
        return h.reshape(.{ T, H });
    }

    /// ids[T] (i32) -> logits[T, V]. Prefill, batch 1, no padding.
    pub fn forward(self: Model, ids: Tensor) Tensor {
        return dense(self.hidden(ids), self.lm_head);
    }

    // ---- staged execution (per-layer executables bound compile workspace) ----

    pub fn EmbedF(comptime cfg: Config) type {
        return struct {
            pub fn f(embed: Tensor, ids: Tensor) Tensor {
                const T = ids.dim(0);
                const emb = embed.convert(.f32).gatherRows(ids).reshape(.{ 1, T, cfg.hidden_size });
                return tileHC(emb, cfg.hc_count);
            }
        };
    }
    /// Raw token embeddings [1,T,H] (f32), untiled — batched MTP catch-up.
    pub fn EmbedRowsF(comptime cfg: Config) type {
        return struct {
            pub fn f(embed: Tensor, ids: Tensor) Tensor {
                const T = ids.dim(0);
                return embed.convert(.f32).gatherRows(ids).reshape(.{ 1, T, cfg.hidden_size });
            }
        };
    }
    /// Raw token embedding [1,1,H] (f32), untiled — MTP head input.
    pub fn EmbedRowF(comptime cfg: Config) type {
        return struct {
            pub fn f(embed: Tensor, ids: Tensor) Tensor {
                return embed.convert(.f32).gatherRows(ids).reshape(.{ 1, 1, cfg.hidden_size });
            }
        };
    }
    pub fn LayerFwd(comptime cfg: Config) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, cos: Tensor, sin: Tensor) Tensor {
                return layer.forward(hyper, cos, sin, cfg);
            }
        };
    }
    pub fn HeadF(comptime cfg: Config) type {
        return struct {
            pub fn f(final_mix: GatedResidual, lm_head: QW, hyper: Tensor) Tensor {
                const T = hyper.dim(1);
                const h = final_mix.mix(hyper, cfg);
                return dense(h.reshape(.{ T, cfg.hidden_size }), lm_head);
            }
        };
    }
    pub fn PleFwd(comptime cfg: Config) type {
        return struct {
            pub fn f(ple: Ple, emb: Tensor, hyper: Tensor) Tensor {
                return ple.forward(emb, hyper, cfg);
            }
        };
    }
    /// Per-layer decode stages (bound compile workspace; thread state on host).
    pub fn GdnStep(comptime cfg: Config) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: LinearState) struct { hyper: Tensor, st: LinearState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = layer.mixer.linear.step(a.mixed, st, cfg);
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const mo = layer.moe.step(m.mixed, cfg);
                return .{ .hyper = inject(m.hyper, mo, m.inject, cfg), .st = r.st };
            }
        };
    }
    pub fn QsaStep(comptime cfg: Config) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: FullState, cos: Tensor, sin: Tensor, pos: Tensor) struct { hyper: Tensor, st: FullState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = layer.mixer.full.step(a.mixed, cos, sin, st, pos, cfg);
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const mo = layer.moe.step(m.mixed, cfg);
                return .{ .hyper = inject(m.hyper, mo, m.inject, cfg), .st = r.st };
            }
        };
    }
    pub fn PleStep(comptime cfg: Config) type {
        return struct {
            pub fn f(ple: Ple, emb: Tensor, hyper: Tensor, st: Ple.State) struct { hyper: Tensor, st: Ple.State } {
                const r = ple.step(emb, hyper, st, cfg);
                return .{ .hyper = r.out, .st = r.st };
            }
        };
    }
    /// T=2 verify step: batched pair forward in ONE per-layer exe (M=2 gemms,
    /// each weight read once, one launch for 2 tokens). Returns the
    /// intermediate state st1 (after token 0 only — the rollback point when
    /// the draft is rejected) and final st2.
    pub fn GdnStep2(comptime cfg: Config) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: LinearState) struct { hyper: Tensor, st1: LinearState, st2: LinearState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = layer.mixer.linear.step2(a.mixed, st, cfg);
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.step2(m.mixed, cfg), m.inject, cfg);
                return .{ .hyper = o, .st1 = r.st1, .st2 = r.st2 };
            }
        };
    }
    pub fn QsaStep2(comptime cfg: Config) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: FullState, cos_a: Tensor, sin_a: Tensor, cos_b: Tensor, sin_b: Tensor, pos: Tensor) struct { hyper: Tensor, st1: FullState, st2: FullState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const cos2 = Tensor.concat(&.{ cos_a, cos_b }, 0);
                const sin2 = Tensor.concat(&.{ sin_a, sin_b }, 0);
                const r = layer.mixer.full.step2(a.mixed, cos2, sin2, st, pos, cfg);
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.step2(m.mixed, cfg), m.inject, cfg);
                return .{ .hyper = o, .st1 = r.st1, .st2 = r.st2 };
            }
        };
    }
    pub fn PleStep2(comptime cfg: Config) type {
        return struct {
            pub fn f(ple: Ple, emb: Tensor, hyper: Tensor, st: Ple.State) struct { hyper: Tensor, st1: Ple.State, st2: Ple.State } {
                const r = ple.step2(emb, hyper, st, cfg);
                return .{ .hyper = r.out, .st1 = r.st1, .st2 = r.st2 };
            }
        };
    }
    /// T=3 verify step (depth-2 MTP draft chain): same per-layer structure as
    /// Step2 with three rollback snapshots.
    pub fn GdnStep3(comptime cfg: Config) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: LinearState) struct { hyper: Tensor, st1: LinearState, st2: LinearState, st3: LinearState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = layer.mixer.linear.stepN(3, a.mixed, st, cfg);
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.step2(m.mixed, cfg), m.inject, cfg);
                return .{ .hyper = o, .st1 = r.sts[0], .st2 = r.sts[1], .st3 = r.sts[2] };
            }
        };
    }
    pub fn QsaStep3(comptime cfg: Config) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: FullState, cos_a: Tensor, sin_a: Tensor, cos_b: Tensor, sin_b: Tensor, cos_c: Tensor, sin_c: Tensor, pos: Tensor) struct { hyper: Tensor, st1: FullState, st2: FullState, st3: FullState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const cos3 = Tensor.concat(&.{ cos_a, cos_b, cos_c }, 0);
                const sin3 = Tensor.concat(&.{ sin_a, sin_b, sin_c }, 0);
                const r = layer.mixer.full.stepN(3, a.mixed, cos3, sin3, st, pos, Tensor.scalar(3, .i32), cfg);
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.step2(m.mixed, cfg), m.inject, cfg);
                return .{ .hyper = o, .st1 = r.sts[0], .st2 = r.sts[1], .st3 = r.sts[2] };
            }
        };
    }
    pub fn PleStep3(comptime cfg: Config) type {
        return struct {
            pub fn f(ple: Ple, emb: Tensor, hyper: Tensor, st: Ple.State) struct { hyper: Tensor, st1: Ple.State, st2: Ple.State, st3: Ple.State } {
                const r = ple.stepN(3, emb, hyper, st, Tensor.scalar(3, .i32), cfg);
                return .{ .hyper = r.out, .st1 = r.sts[0], .st2 = r.sts[1], .st3 = r.sts[2] };
            }
        };
    }
    /// Slice one token row out of a [1,N,hc*H] verify residual (MTP h_prev).
    pub fn RowF(comptime row: i64) type {
        return struct {
            pub fn f(hyper: Tensor) Tensor {
                return hyper.slice1d(1, row, 1);
            }
        };
    }
    /// Runtime row select (padded tail: last VALID token nv-1).
    pub fn RowDyn() type {
        return struct {
            pub fn f(hyper: Tensor, nv: Tensor) Tensor {
                return hyper.dynSlice1d(1, nv.sub(Tensor.scalar(1, .i32)), 1);
            }
        };
    }
    /// Whole T=2 verify step (12.5): ALL layers + PLE + head + the two MTP
    /// h_prev rows in ONE executable. Per-layer weights are separate inputs;
    /// recurrent/KV state is threaded through the trace. Returns logits[2,V],
    /// row0/row1 (MTP h_prev snapshots) and both rollback state snapshots
    /// (st1 = after token 0, st2 = after token 1). Collapses ~45 per-layer
    /// runner.run calls into a single launch.
    pub fn VerifyAll2(comptime cfg: Config, comptime ple_at: usize) type {
        return struct {
            pub fn f(
                layers: [cfg.num_layers]Layer,
                embed: Tensor,
                final_mix: GatedResidual,
                lm_head: QW,
                ple: Ple,
                st: [cfg.num_layers]LayerState,
                ple_st: Ple.State,
                ple_emb: Tensor,
                ids: Tensor,
                pos_a: Tensor,
                pos_b: Tensor,
            ) struct {
                logits: Tensor,
                row0: Tensor,
                row1: Tensor,
                st1: [cfg.num_layers]LayerState,
                st2: [cfg.num_layers]LayerState,
                ple1: Ple.State,
                ple2: Ple.State,
            } {
                @setEvalBranchQuota(4_000_000);
                const H = cfg.hidden_size;
                var hyper = tileHC(embed.convert(.f32).gatherRows(ids).reshape(.{ 1, 2, H }), cfg.hc_count);
                const ra = ropeTablesAt(pos_a.convert(.f32), 1, cfg);
                const rb = ropeTablesAt(pos_b.convert(.f32), 1, cfg);
                const cos2 = Tensor.concat(&.{ ra.cos, rb.cos }, 0);
                const sin2 = Tensor.concat(&.{ ra.sin, rb.sin }, 0);
                var o1: [cfg.num_layers]LayerState = undefined;
                var o2: [cfg.num_layers]LayerState = undefined;
                var p1: Ple.State = undefined;
                var p2: Ple.State = undefined;
                for (0..cfg.num_layers) |i| {
                    if (i == ple_at) {
                        const pr = ple.step2(ple_emb, hyper, ple_st, cfg);
                        hyper = pr.out;
                        p1 = pr.st1;
                        p2 = pr.st2;
                    }
                    const a = layers[i].attn_hc.forward(hyper, cfg);
                    switch (layers[i].mixer) {
                        .linear => |gdn| {
                            const r = gdn.step2(a.mixed, st[i].linear, cfg);
                            const h = inject(a.hyper, r.out, a.inject, cfg);
                            const m = layers[i].mlp_hc.forward(h, cfg);
                            hyper = inject(m.hyper, layers[i].moe.step2(m.mixed, cfg), m.inject, cfg);
                            o1[i] = .{ .linear = r.st1 };
                            o2[i] = .{ .linear = r.st2 };
                        },
                        .full => |qsa| {
                            const r = qsa.step2(a.mixed, cos2, sin2, st[i].full, pos_a, cfg);
                            const h = inject(a.hyper, r.out, a.inject, cfg);
                            const m = layers[i].mlp_hc.forward(h, cfg);
                            hyper = inject(m.hyper, layers[i].moe.step2(m.mixed, cfg), m.inject, cfg);
                            o1[i] = .{ .full = r.st1 };
                            o2[i] = .{ .full = r.st2 };
                        },
                    }
                }
                const h = final_mix.mix(hyper, cfg);
                return .{
                    .logits = dense(h.reshape(.{ 2, H }), lm_head),
                    .row0 = hyper.slice1d(1, 0, 1),
                    .row1 = hyper.slice1d(1, 1, 1),
                    .st1 = o1,
                    .st2 = o2,
                    .ple1 = p1,
                    .ple2 = p2,
                };
            }
        };
    }
    /// RoPE tables for a single decode token at runtime position pos.
    pub fn RopeAtF(comptime cfg: Config) type {
        return struct {
            pub fn f(pos: Tensor) struct { cos: Tensor, sin: Tensor } {
                const r = ropeTablesAt(pos.convert(.f32), 1, cfg);
                return .{ .cos = r.cos, .sin = r.sin };
            }
        };
    }
    pub fn RopeF(comptime cfg: Config, comptime T: i64) type {
        return struct {
            pub fn f() struct { cos: Tensor, sin: Tensor } {
                const r = ropeTables(T, cfg);
                return .{ .cos = r.cos, .sin = r.sin };
            }
        };
    }

    /// RoPE tables for C consecutive decode positions starting at pos.
    pub fn RopeSpanF(comptime cfg: Config, comptime C: i64) type {
        return struct {
            pub fn f(pos: Tensor) struct { cos: Tensor, sin: Tensor } {
                const r = ropeTablesAt(pos.convert(.f32), C, cfg);
                return .{ .cos = r.cos, .sin = r.sin };
            }
        };
    }

    /// C-token prefill chunks: same math as StepN(C) but only the FINAL
    /// state is returned — prefill commits every token, so the rollback
    /// snapshots spec decode needs would be dead output buffers here.
    pub fn GdnPrefill(comptime cfg: Config, comptime C: usize) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: LinearState, nv: Tensor) struct { hyper: Tensor, st: LinearState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = if (useFused5()) layer.mixer.linear.prefillN(C, a.mixed, st, nv, cfg) else blk: {
                    const rn = layer.mixer.linear.stepN(C, a.mixed, st, cfg);
                    break :blk GatedDeltaNet.PrefillResult{ .out = rn.out, .st = rn.sts[C - 1] };
                };
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.step2(m.mixed, cfg), m.inject, cfg);
                return .{ .hyper = o, .st = r.st };
            }
        };
    }
    pub fn QsaPrefill(comptime cfg: Config, comptime C: usize) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: FullState, cosC: Tensor, sinC: Tensor, pos: Tensor, nv: Tensor) struct { hyper: Tensor, st: FullState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = if (useQsaBatch()) layer.mixer.full.prefillN(C, a.mixed, cosC, sinC, st, pos, nv, cfg) else blk: {
                    const rn = layer.mixer.full.stepN(C, a.mixed, cosC, sinC, st, pos, nv, cfg);
                    break :blk QSA.PrefillResult{ .out = rn.out, .st = rn.sts[C - 1] };
                };
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.step2(m.mixed, cfg), m.inject, cfg);
                return .{ .hyper = o, .st = r.st };
            }
        };
    }
    pub fn PlePrefill(comptime cfg: Config, comptime C: usize) type {
        return struct {
            pub fn f(ple: Ple, emb: Tensor, hyper: Tensor, st: Ple.State, nv: Tensor) struct { hyper: Tensor, st: Ple.State } {
                const r = ple.stepN(C, emb, hyper, st, nv, cfg);
                return .{ .hyper = r.out, .st = r.sts[C - 1] };
            }
        };
    }

    /// Grouped-MoE prefill variants: identical mixer/state math, but the MoE
    /// reads each expert weight once (capacity-padded dispatch) instead of
    /// C*k redundant gathers. cap must exceed the max tokens per expert.
    pub fn GdnPrefillG(comptime cfg: Config, comptime C: usize, comptime cap: i64) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: LinearState, nv: Tensor) struct { hyper: Tensor, st: LinearState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = if (useFused5()) layer.mixer.linear.prefillN(C, a.mixed, st, nv, cfg) else blk: {
                    const rn = layer.mixer.linear.stepN(C, a.mixed, st, cfg);
                    break :blk GatedDeltaNet.PrefillResult{ .out = rn.out, .st = rn.sts[C - 1] };
                };
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.grouped(m.mixed, cap, nv, cfg), m.inject, cfg);
                return .{ .hyper = o, .st = r.st };
            }
        };
    }
    pub fn QsaPrefillG(comptime cfg: Config, comptime C: usize, comptime cap: i64) type {
        return struct {
            pub fn f(layer: Layer, hyper: Tensor, st: FullState, cosC: Tensor, sinC: Tensor, pos: Tensor, nv: Tensor) struct { hyper: Tensor, st: FullState } {
                const a = layer.attn_hc.forward(hyper, cfg);
                const r = if (useQsaBatch()) layer.mixer.full.prefillN(C, a.mixed, cosC, sinC, st, pos, nv, cfg) else blk: {
                    const rn = layer.mixer.full.stepN(C, a.mixed, cosC, sinC, st, pos, nv, cfg);
                    break :blk QSA.PrefillResult{ .out = rn.out, .st = rn.sts[C - 1] };
                };
                const h = inject(a.hyper, r.out, a.inject, cfg);
                const m = layer.mlp_hc.forward(h, cfg);
                const o = inject(m.hyper, layer.moe.grouped(m.mixed, cap, nv, cfg), m.inject, cfg);
                return .{ .hyper = o, .st = r.st };
            }
        };
    }

    /// embed + hyper-connection tiling: ids[T] -> hyper[1,T,hc*H].
    pub fn embedHyper(self: Model, ids: Tensor) Tensor {
        const T = ids.dim(0);
        const emb = self.embed.convert(.f32).gatherRows(ids).reshape(.{ 1, T, self.cfg.hidden_size });
        return tileHC(emb, self.cfg.hc_count);
    }

    /// RoPE tables for a prefill of length T.
    pub fn ropeTablesPub(T: i64, cfg: Config) struct { cos: Tensor, sin: Tensor } {
        return ropeTables(T, cfg);
    }

    /// final hyper-mix + lm_head: hyper[1,T,hc*H] -> logits[T,V].
    pub fn head(self: Model, hyper: Tensor) Tensor {
        const T = hyper.dim(1);
        const h = self.final_mix.mix(hyper, self.cfg);
        return dense(h.reshape(.{ T, self.cfg.hidden_size }), self.lm_head);
    }

    /// O(1) decode step: one token `ids[1]` at position st.pos, carrying the
    /// per-layer recurrent/KV state. Returns updated state + logits[1,V].
    pub fn step(self: Model, st: DecodeState, ids: Tensor) struct { st: DecodeState, logits: Tensor } {
        const H = self.cfg.hidden_size;
        const emb = self.embed.convert(.f32).gatherRows(ids).reshape(.{ 1, 1, H });
        var hyper = tileHC(emb, self.cfg.hc_count);
        const pos = st.pos;
        const tables = ropeTablesAt(pos.convert(.f32), 1, self.cfg);
        const new_layers = std.heap.page_allocator.alloc(LayerState, self.layers.len) catch @panic("OOM");
        for (self.layers, 0..) |layer, i| {
            const a = layer.attn_hc.forward(hyper, self.cfg);
            var block: Tensor = undefined;
            var ns: LayerState = undefined;
            switch (layer.mixer) {
                .linear => |gdn| {
                    const r = gdn.step(a.mixed, st.layers[i].linear, self.cfg);
                    block = r.out;
                    ns = .{ .linear = r.st };
                },
                .full => |qsa| {
                    const r = qsa.step(a.mixed, tables.cos, tables.sin, st.layers[i].full, pos, self.cfg);
                    block = r.out;
                    ns = .{ .full = r.st };
                },
            }
            const h = inject(a.hyper, block, a.inject, self.cfg);
            const m = layer.mlp_hc.forward(h, self.cfg);
            const mo = layer.moe.forward(m.mixed, self.cfg);
            hyper = inject(m.hyper, mo, m.inject, self.cfg);
            new_layers[i] = ns;
        }
        const h = self.final_mix.mix(hyper, self.cfg);
        const logits = dense(h.reshape(.{ 1, H }), self.lm_head);
        const new_pos = pos.add(Tensor.scalar(1, .i32));
        return .{ .st = .{ .layers = new_layers, .pos = new_pos }, .logits = logits };
    }
};
// ---- host-side initialization ----

// Optional weight dump (bench/qwen4_ref.py parity). Every embedded constant
// passes through tapedConst, so a single hook captures all weights in
// creation order: dir/NNNN.bin (raw f32 LE) + dir/manifest.txt ("idx {dims}").
var dump_io: ?std.Io = null;
var dump_dir: ?[]const u8 = null;
var dump_counter: usize = 0;
var dump_manifest: std.ArrayList(u8) = .empty;

pub fn dumpWeightsTo(dir: []const u8, io: std.Io) void {
    std.Io.Dir.cwd().createDirPath(io, dir) catch @panic("dump mkdir");
    dump_manifest.clearRetainingCapacity();
    dump_io = io;
    dump_dir = dir;
    dump_counter = 0;
}

pub fn stopDump() void {
    if (dump_dir) |dir| {
        var pb: [256]u8 = undefined;
        const mp = std.fmt.bufPrint(&pb, "{s}/manifest.txt", .{dir}) catch @panic("path");
        const mf = std.Io.Dir.createFile(.cwd(), dump_io.?, mp, .{}) catch @panic("dump manifest");
        defer mf.close(dump_io.?);
        mf.writePositionalAll(dump_io.?, dump_manifest.items, 0) catch @panic("dump manifest write");
    }
    dump_dir = null;
    dump_io = null;
}

pub fn dumpCount() usize {
    return dump_counter;
}

fn dumpConst(sh: zml.Shape, bytes: []const u8) void {
    const dir = dump_dir orelse return;
    const io = dump_io.?;
    var pb: [256]u8 = undefined;
    const bp = std.fmt.bufPrint(&pb, "{s}/{d:0>4}.bin", .{ dir, dump_counter }) catch @panic("path");
    const bf = std.Io.Dir.createFile(.cwd(), io, bp, .{}) catch @panic("dump bin");
    defer bf.close(io);
    bf.writePositionalAll(io, bytes, 0) catch @panic("dump write");
    var lb: [128]u8 = undefined;
    const line = std.fmt.bufPrint(&lb, "{d} {any}\n", .{ dump_counter, sh.dims() }) catch @panic("fmt");
    dump_manifest.appendSlice(std.heap.page_allocator, line) catch @panic("OOM");
    dump_counter += 1;
}

/// Embed a host constant into the trace AND record it as a tape constant
/// (no gradient), so backward can reference it as an operand.
fn tapedConst(sh: zml.Shape, bytes: []const u8) Tensor {
    dumpConst(sh, bytes);
    const out = Tensor.fromZml(zml.Tensor.constantTensor(sh, bytes));
    for (tape.active()) |t| t.put(out, .constant);
    return out;
}

fn randTensor(rnd: std.Random, dims: []const i64, stddev: f32) Tensor {
    var n: usize = 1;
    for (dims) |d| n *= @intCast(d);
    const buf = std.heap.page_allocator.alloc(f32, n) catch @panic("OOM");
    defer std.heap.page_allocator.free(buf);
    for (buf) |*v| v.* = rnd.floatNorm(f32) * stddev;
    return tapedConst(.init(dims, .f32), std.mem.sliceAsBytes(buf));
}

/// Wrap a plain weight as an unquantized QW leaf (s=null => dequant identity).
fn qw(t: Tensor) QW {
    return .{ .q = t, .s = null };
}

fn constTensor(dims: []const i64, val: f32) Tensor {
    var n: usize = 1;
    for (dims) |d| n *= @intCast(d);
    const buf = std.heap.page_allocator.alloc(f32, n) catch @panic("OOM");
    defer std.heap.page_allocator.free(buf);
    for (buf) |*v| v.* = val;
    return tapedConst(.init(dims, .f32), std.mem.sliceAsBytes(buf));
}

fn initGatedResidual(rnd: std.Random, cfg: Config, use_combine: bool) GatedResidual {
    const hcH = cfg.hc_count * cfg.hidden_size;
    return .{
        .norm_w = constTensor(&.{hcH}, 0),
        .mix_down = qw(randTensor(rnd, &.{ hcH, cfg.hc_lowrank }, 0.02)),
        .mix_up = qw(randTensor(rnd, &.{ cfg.hc_lowrank, hcH }, 0.02)),
        .inject_w = if (use_combine) QW{ .q = randTensor(rnd, &.{ hcH, cfg.hc_count }, 0.02), .s = null } else null,
    };
}

pub fn initMoE(rnd: std.Random, cfg: Config) MoE {
    const H = cfg.hidden_size;
    const E = cfg.num_experts;
    const I = cfg.moe_intermediate_size;
    const Is = cfg.shared_expert_intermediate_size;
    return .{
        .router_w = randTensor(rnd, &.{ H, E }, 0.02),
        .gate_up = .{ .q = randTensor(rnd, &.{ E, H, 2 * I }, 0.02), .s = null },
        .down = .{ .q = randTensor(rnd, &.{ E, I, H }, 0.02), .s = null },
        .shared_gate = qw(randTensor(rnd, &.{ H, Is }, 0.02)),
        .shared_up = qw(randTensor(rnd, &.{ H, Is }, 0.02)),
        .shared_down = qw(randTensor(rnd, &.{ Is, H }, 0.02)),
        .shared_gate_w = randTensor(rnd, &.{ H, 1 }, 0.02),
    };
}

fn initLayer(rnd: std.Random, cfg: Config, layer_idx: usize) Layer {
    const H = cfg.hidden_size;
    var layer: Layer = .{
        .mixer = undefined,
        .moe = initMoE(rnd, cfg),
        .attn_hc = initGatedResidual(rnd, cfg, true),
        .mlp_hc = initGatedResidual(rnd, cfg, true),
    };
    if (cfg.isFullAttention(layer_idx)) {
        const heads = cfg.num_attention_heads;
        const kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const idh = cfg.indexer_head_dim;
        layer.mixer = .{ .full = .{
            .q_proj = qw(randTensor(rnd, &.{ H, heads * 2 * hd }, 0.02)),
            .k_proj = qw(randTensor(rnd, &.{ H, kv * hd }, 0.02)),
            .v_proj = qw(randTensor(rnd, &.{ H, kv * hd }, 0.02)),
            .o_proj = qw(randTensor(rnd, &.{ heads * hd, H }, 0.02)),
            .q_norm_w = constTensor(&.{hd}, 0),
            .k_norm_w = constTensor(&.{hd}, 0),
            .indexer = .{
                .qk_proj = qw(randTensor(rnd, &.{ H, (cfg.indexer_n_heads + cfg.indexer_kv_heads) * idh }, 0.02)),
                .q_norm_w = constTensor(&.{idh}, 0),
                .k_norm_w = constTensor(&.{idh}, 0),
            },
        } };
    } else {
        const nk = cfg.linear_num_key_heads;
        const nv = cfg.linear_num_value_heads;
        const dk = cfg.linear_key_head_dim;
        const dv = cfg.linear_value_head_dim;
        const key_dim = nk * dk;
        const value_dim = nv * dv;
        const conv_dim = 2 * key_dim + value_dim;
        // A_log = log(uniform(0.01, 16)), host-side.
        var buf: [64]f32 = undefined;
        std.debug.assert(nv <= 64);
        for (buf[0..@intCast(nv)]) |*v| v.* = @log(0.01 + rnd.float(f32) * 15.99);
        const a_log = tapedConst(.init(.{nv}, .f32), std.mem.sliceAsBytes(buf[0..@intCast(nv)]));
        layer.mixer = .{ .linear = .{
            .in_proj_qkv = qw(randTensor(rnd, &.{ H, conv_dim }, 0.02)),
            .in_proj_z = qw(randTensor(rnd, &.{ H, value_dim }, 0.02)),
            .in_proj_b = qw(randTensor(rnd, &.{ H, nv }, 0.02)),
            .in_proj_a = qw(randTensor(rnd, &.{ H, nv }, 0.02)),
            .conv_w = randTensor(rnd, &.{ conv_dim, cfg.linear_conv_kernel_dim }, 0.5),
            .dt_bias = constTensor(&.{nv}, 1),
            .A_log = a_log,
            .norm_w = constTensor(&.{dv}, 1),
            .out_proj = qw(randTensor(rnd, &.{ value_dim, H }, 0.02)),
        } };
    }
    return layer;
}

/// Random-initialized model. MUST be called inside a traced function (weights
/// are embedded as MLIR constants via constantTensor). Layers live on `alloc`;
/// free with `deinit`. Deterministic for a given prng seed.
pub fn init(alloc: std.mem.Allocator, cfg: Config, rnd: std.Random) Model {
    const layers = alloc.alloc(Layer, cfg.num_layers) catch @panic("OOM");
    for (layers, 0..) |*l, i| l.* = initLayer(rnd, cfg, i);
    return .{
        .cfg = cfg,
        .embed = randTensor(rnd, &.{ cfg.vocab_size, cfg.hidden_size }, 0.02),
        .layers = layers,
        .final_mix = initGatedResidual(rnd, cfg, false),
        .lm_head = .{ .q = randTensor(rnd, &.{ cfg.hidden_size, cfg.vocab_size }, 0.02), .s = null },
    };
}

pub fn deinit(m: Model, alloc: std.mem.Allocator) void {
    alloc.free(m.layers);
}

/// Convert every weight leaf to `dt` (e.g. f16 resident weights -> f32
/// compute). Generic over the Model container tree; non-Tensor fields
/// (Config) pass through. Allocates fresh layer slices per call.
pub fn convertWeights(m: Model, dt: zml.DataType) Model {
    return mapT(Model, m, dt);
}

fn mapT(comptime T: type, v: T, dt: zml.DataType) T {
    if (T == Tensor) return v.convert(dt);
    switch (@typeInfo(T)) {
        .@"struct" => |s| {
            var out = v;
            inline for (s.field_names) |fname| {
                @field(out, fname) = mapT(@TypeOf(@field(v, fname)), @field(v, fname), dt);
            }
            return out;
        },
        .pointer => |p| {
            if (p.size != .slice) @compileError("mapT: only slices");
            const out = std.heap.page_allocator.alloc(p.child, v.len) catch @panic("OOM");
            for (v, 0..) |elem, i| out[i] = mapT(p.child, elem, dt);
            return out;
        },
        .optional => |o| {
            if (v) |payload| return mapT(o.child, payload, dt);
            return null;
        },
        .@"union" => {
            switch (v) {
                inline else => |payload, tag| return @unionInit(T, @tagName(tag), mapT(@TypeOf(payload), payload, dt)),
            }
        },
        else => return v,
    }
}

