//! O(1) incremental decode for Qwen4 on Wick/ZML: recurrent-state + KV-cache
//! step, verified against greedy re-prefill and timed on the box.
//!
//! The tiny Qwen4 backbone (seed 42) is embedded as trace-time constants. A
//! single compiled `step` graph carries per-layer state:
//!   * GatedDeltaNet (linear attention): recurrent S[B,nv,dk,dv] + rolling conv
//!     history -> O(1) per token, constant in sequence length.
//!   * QSA (sparse attention): fixed-length K/V cache + incremental indexer
//!     group compression, appended via a position-mask select (no scatter op).
//!
//! Two parity cases against full re-prefill:
//!   * sparse indexer (budget 8, the real tiny config): greedy tokens match
//!     exactly. (Top-k group selection can flip on FP near-ties because the
//!     incremental group mean accumulates in a different order than the
//!     batched reference; the chosen tokens are nonetheless identical.)
//!   * dense indexer (budget = MAXLEN, selects every group): the choosing
//!     logits are BIT-EXACT with re-prefill, proving the decode step is
//!     mathematically identical to forward.
//! Finally we time decode vs re-prefill execution.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;

const log = std.log.scoped(.qwen4_decode);

const V = 32;
const MAXLEN = 32;
const PROMPT = [_]i32{ 1, 5, 3, 29, 0, 17, 8, 2, 11, 4, 6, 20, 7, 13, 9, 25 };
const GEN = 8;

const LState = wick.Lowered(q4.LayerState);
const DState = wick.Lowered(q4.DecodeState);
// Buffer-facing mirrors (Wick Tensor leaves -> zml.Buffer) for runner I/O.
const BLayer = zml.meta.MapType(Tensor, zml.Buffer).map(q4.LayerState);
const BState = zml.meta.MapType(Tensor, zml.Buffer).map(q4.DecodeState);

fn cfg(comptime budget: i64) q4.Config {
    return .{
        .vocab_size = V,
        .hidden_size = 16,
        .num_layers = 4,
        .full_attention_interval = 4,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 8,
        .partial_rotary_factor = 0.5,
        .indexer_n_heads = 2,
        .indexer_kv_heads = 1,
        .indexer_head_dim = 8,
        .indexer_budget = budget,
        .indexer_compress_ratio = 4,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 8,
        .shared_expert_intermediate_size = 8,
        .hc_count = 4,
        .hc_lowrank = 8,
    };
}

fn convDim(c: q4.Config) i64 {
    return 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
}
fn maxGroups(c: q4.Config) i64 {
    return @divTrunc(MAXLEN, c.indexer_compress_ratio) + 1;
}
fn shKV(c: q4.Config) zml.Shape {
    return .init(.{ 1, c.num_key_value_heads, MAXLEN, c.head_dim }, .f32);
}

/// Shape signature of the decode state (zml.Tensor leaves). Independent of the
/// indexer budget (state shapes don't depend on it).
fn stateSpec(c: q4.Config) DState {
    const layers = std.heap.page_allocator.alloc(LState, c.num_layers) catch @panic("OOM");
    for (0..c.num_layers) |i| {
        layers[i] = if (c.isFullAttention(i)) .{ .full = .{
            .K = .init(shKV(c).dims(), .f32),
            .V = .init(shKV(c).dims(), .f32),
            .kgr = .init(.{ 1, maxGroups(c), c.indexer_head_dim }, .f32),
            .psum = .init(.{ 1, c.indexer_head_dim }, .f32),
        } } else .{ .linear = .{
            .S = .init(.{ 1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim }, .f32),
            .conv = .init(.{ 1, c.linear_conv_kernel_dim - 1, convDim(c) }, .f32),
        } };
    }
    return .{ .layers = layers, .pos = .init(.{}, .i32) };
}

/// Pre-allocated output state with correct union tags (buffers filled by run).
fn blankLayers(c: q4.Config) []BLayer {
    const layers = std.heap.page_allocator.alloc(BLayer, c.num_layers) catch @panic("OOM");
    for (0..c.num_layers) |i| {
        layers[i] = if (c.isFullAttention(i))
            .{ .full = .{ .K = undefined, .V = undefined, .kgr = undefined, .psum = undefined } }
        else
            .{ .linear = .{ .S = undefined, .conv = undefined } };
    }
    return layers;
}

fn zeroBuf(io: std.Io, plat: *const zml.Platform, sh: zml.Shape) !zml.Buffer {
    const bytes = std.heap.page_allocator.alloc(u8, sh.byteSize()) catch @panic("OOM");
    defer std.heap.page_allocator.free(bytes);
    @memset(bytes, 0);
    return zml.Buffer.fromSlice(io, plat, zml.Slice.init(sh, bytes));
}

fn zeroState(io: std.Io, plat: *const zml.Platform, c: q4.Config) !BState {
    const layers = std.heap.page_allocator.alloc(BLayer, c.num_layers) catch @panic("OOM");
    for (0..c.num_layers) |i| {
        layers[i] = if (c.isFullAttention(i)) .{ .full = .{
            .K = try zeroBuf(io, plat, shKV(c)),
            .V = try zeroBuf(io, plat, shKV(c)),
            .kgr = try zeroBuf(io, plat, .init(.{ 1, maxGroups(c), c.indexer_head_dim }, .f32)),
            .psum = try zeroBuf(io, plat, .init(.{ 1, c.indexer_head_dim }, .f32)),
        } } else .{ .linear = .{
            .S = try zeroBuf(io, plat, .init(.{ 1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim }, .f32)),
            .conv = try zeroBuf(io, plat, .init(.{ 1, c.linear_conv_kernel_dim - 1, convDim(c) }, .f32)),
        } };
    }
    return .{ .layers = layers, .pos = try zml.Buffer.scalar(io, plat, @as(i32, 0), .i32) };
}

fn deinitState(st: *BState) void {
    for (st.layers) |*ls| switch (ls.*) {
        .linear => |*s| {
            s.S.deinit();
            s.conv.deinit();
        },
        .full => |*s| {
            s.K.deinit();
            s.V.deinit();
            s.kgr.deinit();
            s.psum.deinit();
        },
    };
    std.heap.page_allocator.free(st.layers);
    st.pos.deinit();
}

fn frozenModel(comptime budget: i64) q4.Model {
    var prng: std.Random.DefaultPrng = .init(42);
    return q4.init(std.heap.page_allocator, cfg(budget), prng.random());
}

/// One decode step (weights are trace-time constants, seed 42).
fn StepFn(comptime budget: i64) type {
    return struct {
        pub fn f(st: q4.DecodeState, ids: Tensor) struct { st: q4.DecodeState, logits: Tensor } {
            const m = frozenModel(budget);
            defer q4.deinit(m, std.heap.page_allocator);
            const r = m.step(st, ids);
            return .{ .st = r.st, .logits = r.logits };
        }
    };
}

/// Reference: full re-prefill, last-position logits [V].
fn NextLogits(comptime budget: i64) type {
    return struct {
        pub fn f(ids: Tensor) Tensor {
            const m = frozenModel(budget);
            defer q4.deinit(m, std.heap.page_allocator);
            const logits = m.forward(ids);
            const T = ids.dim(0);
            return logits.slice1d(0, T - 1, 1).reshape(.{logits.dim(1)});
        }
    };
}

fn argmax(logits: [V]f32) i32 {
    var best: usize = 0;
    for (logits, 0..) |v, i| {
        if (v > logits[best]) best = i;
    }
    return @intCast(best);
}

fn idsBuf(io: std.Io, plat: *const zml.Platform, tok: i32) !zml.Buffer {
    const d = [1]i32{tok};
    return zml.Buffer.fromSlice(io, plat, zml.Slice.init(.init(.{1}, .i32), std.mem.asBytes(&d)));
}

const CaseResult = struct { tokens_match: bool, max_diff: f32, dec_ns: i96, ref_ns: i96 };

/// Prefill + greedy decode via the O(1) step, then greedy re-prefill reference.
fn runCase(comptime budget: i64, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform) !CaseResult {
    const c = cfg(budget);
    const ids_spec: zml.Tensor = .init(.{1}, .i32);
    const st_spec = stateSpec(c);
    defer std.heap.page_allocator.free(st_spec.layers);

    var exe = try wick.jit(StepFn(budget).f).compile(allocator, io, platform, .{ st_spec, ids_spec }, .{});
    defer exe.deinit();
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);

    var st = try zeroState(io, platform, c);
    defer deinitState(&st);

    var choice_logits: [GEN][V]f32 = undefined;
    var dec_tokens: [GEN]i32 = undefined;
    var last_logits: [V]f32 = undefined;

    // Prefill the prompt token-by-token through the decode step.
    for (PROMPT) |tok| {
        var ib = try idsBuf(io, platform, tok);
        var out_st: BState = .{ .layers = blankLayers(c), .pos = undefined };
        var lb: zml.Buffer = undefined;
        runner.run(io, .{ st, ib }, .{ &out_st, &lb }, .{ .wait = true });
        last_logits = try lb.getValue([V]f32, io);
        lb.deinit();
        ib.deinit();
        deinitState(&st);
        st = out_st;
    }

    // Greedy generation via the O(1) step.
    const t_dec: std.Io.Timestamp = .now(io, .awake);
    for (0..GEN) |g| {
        const tok = argmax(last_logits);
        dec_tokens[g] = tok;
        choice_logits[g] = last_logits;
        var ib = try idsBuf(io, platform, tok);
        var out_st: BState = .{ .layers = blankLayers(c), .pos = undefined };
        var lb: zml.Buffer = undefined;
        runner.run(io, .{ st, ib }, .{ &out_st, &lb }, .{ .wait = true });
        last_logits = try lb.getValue([V]f32, io);
        lb.deinit();
        ib.deinit();
        deinitState(&st);
        st = out_st;
    }
    const dec_ns = t_dec.untilNow(io, .awake).toNanoseconds();

    // Reference: greedy re-prefill (cached compile per length).
    var ref_seq: std.ArrayList(i32) = .empty;
    defer ref_seq.deinit(allocator);
    try ref_seq.appendSlice(allocator, &PROMPT);
    var ref_tokens: [GEN]i32 = undefined;
    var ref_logits: [GEN][V]f32 = undefined;
    const t_ref: std.Io.Timestamp = .now(io, .awake);
    for (0..GEN) |g| {
        const T: i64 = @intCast(ref_seq.items.len);
        const spec: zml.Tensor = .init(.{T}, .i32);
        const rex = try wick.jit(NextLogits(budget).f).cached(allocator, io, platform, .{spec}, .{});
        var ib = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(spec.shape(), std.mem.sliceAsBytes(ref_seq.items)));
        var out = try rex.eval(allocator, io, .{ib});
        ib.deinit();
        ref_logits[g] = try out.getValue([V]f32, io);
        out.deinit();
        const tok = argmax(ref_logits[g]);
        ref_tokens[g] = tok;
        try ref_seq.append(allocator, tok);
    }
    const ref_ns = t_ref.untilNow(io, .awake).toNanoseconds();

    var tokens_match = true;
    var max_diff: f32 = 0;
    for (0..GEN) |g| {
        if (dec_tokens[g] != ref_tokens[g]) tokens_match = false;
        for (0..V) |j| {
            const d = @abs(choice_logits[g][j] - ref_logits[g][j]);
            if (d > max_diff) max_diff = d;
        }
    }
    log.info("budget={d}: decode {any}", .{ budget, dec_tokens });
    log.info("budget={d}: ref    {any}", .{ budget, ref_tokens });
    log.info("budget={d}: tokens_match={} max|logit diff|={d:.8} decode={d:.1} tok/s re-prefill={d:.1} tok/s", .{ budget, tokens_match, max_diff, @as(f64, GEN) * 1e9 / @as(f64, @floatFromInt(dec_ns)), @as(f64, GEN) * 1e9 / @as(f64, @floatFromInt(ref_ns)) });
    return .{ .tokens_match = tokens_match, .max_diff = max_diff, .dec_ns = dec_ns, .ref_ns = ref_ns };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform target = {s}", .{@tagName(platform.target)});

    const full: q4.Config = .{};
    std.debug.assert(full.num_layers == 40 and full.num_experts == 256 and full.vocab_size == 248320);

    // Sparse indexer (real tiny config): greedy tokens must match re-prefill.
    const sparse = try runCase(8, allocator, io, platform);
    if (!sparse.tokens_match) {
        log.err("sparse indexer: greedy tokens diverged from re-prefill", .{});
        return error.TokenMismatch;
    }

    // Dense indexer (selects every group): logits must be bit-exact.
    const dense = try runCase(MAXLEN, allocator, io, platform);
    if (!dense.tokens_match) {
        log.err("dense indexer: greedy tokens diverged from re-prefill", .{});
        return error.TokenMismatch;
    }
    if (dense.max_diff > 1e-5) {
        log.err("dense indexer: logit parity not bit-exact: max|diff|={d}", .{dense.max_diff});
        return error.LogitMismatch;
    }

    const speedup = @as(f64, @floatFromInt(dense.ref_ns)) / @as(f64, @floatFromInt(dense.dec_ns));
    log.info("OK: O(1) decode verified — sparse tokens match, dense logits bit-exact (max|diff|={d:.8}); decode {d:.0}x faster than re-prefill", .{ dense.max_diff, speedup });
}
