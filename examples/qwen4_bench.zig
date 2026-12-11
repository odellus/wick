//! Wick Qwen4 tiny-model throughput bench (sprint 8.9). CPU backend.
//! Reports prefill tok/s (compiled once, T=64, 20 iters) and greedy
//! re-prefill decode tok/s (8 tokens from a 16-token prompt; each step
//! recompiles at the new length — compile cost is included, honestly).
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;

const log = std.log.scoped(.qwen4_bench);

fn tinyCfg() q4.Config {
    return .{
        .vocab_size = 32, .hidden_size = 16, .num_layers = 4, .full_attention_interval = 4,
        .linear_num_key_heads = 2, .linear_num_value_heads = 4, .linear_key_head_dim = 8,
        .linear_value_head_dim = 8, .linear_conv_kernel_dim = 4,
        .num_attention_heads = 4, .num_key_value_heads = 2, .head_dim = 8, .partial_rotary_factor = 0.5,
        .indexer_n_heads = 2, .indexer_kv_heads = 1, .indexer_head_dim = 8,
        .indexer_budget = 8, .indexer_compress_ratio = 4,
        .num_experts = 8, .num_experts_per_tok = 2, .moe_intermediate_size = 8,
        .shared_expert_intermediate_size = 8, .hc_count = 4, .hc_lowrank = 8,
    };
}

fn forward(ids: Tensor) Tensor {
    var prng: std.Random.DefaultPrng = .init(42);
    const m = q4.init(std.heap.page_allocator, tinyCfg(), prng.random());
    defer q4.deinit(m, std.heap.page_allocator);
    return m.forward(ids);
}

fn nextLogits(ids: Tensor) Tensor {
    const logits = forward(ids);
    const T = ids.dim(0);
    return logits.slice1d(0, T - 1, 1).reshape(.{logits.dim(1)});
}

fn elapsedS(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / std.time.ns_per_s;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    // ---- Prefill: T=64, compile once, 20 timed iters ----
    const PT: i64 = 64;
    const ITERS = 20;
    const spec: zml.Tensor = .init(.{PT}, .i32);
    var exe = try wick.jit(forward).compile(allocator, io, platform, .{spec}, .{});
    defer exe.deinit();
    var ids: [64]i32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(i % 32);
    var ib = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(spec.shape(), std.mem.asBytes(&ids)));
    defer ib.deinit();
    { // warmup
        var w = try exe.eval(allocator, io, .{ib});
        w.deinit();
    }
    const t0: std.Io.Timestamp = .now(io, .awake);
    for (0..ITERS) |_| {
        var out = try exe.eval(allocator, io, .{ib});
        defer out.deinit();
        const lg = try out.getValue([64][32]f32, io);
        std.mem.doNotOptimizeAway(lg[0][0]);
    }
    const pre_s = elapsedS(t0, io);
    const pre_tps = @as(f64, @floatFromInt(PT * ITERS)) / pre_s;
    log.info("PREFILL T={d} iters={d}: {d:.3}s total, {d:.1} tok/s ({d:.2} ms/forward)", .{ PT, ITERS, pre_s, pre_tps, pre_s / ITERS * 1000 });

    // ---- Decode: greedy re-prefill, 8 tokens from 16-token prompt ----
    var seq: std.ArrayList(i32) = .empty;
    defer seq.deinit(allocator);
    for (0..16) |i| try seq.append(allocator, @intCast(i % 32));
    const GEN = 8;
    const d0: std.Io.Timestamp = .now(io, .awake);
    for (0..GEN) |_| {
        const T: i64 = @intCast(seq.items.len);
        const ds: zml.Tensor = .init(.{T}, .i32);
        var de = try wick.jit(nextLogits).compile(allocator, io, platform, .{ds}, .{});
        defer de.deinit();
        var db = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ds.shape(), std.mem.sliceAsBytes(seq.items)));
        defer db.deinit();
        var out = try de.eval(allocator, io, .{db});
        defer out.deinit();
        const lg = try out.getValue([32]f32, io);
        var best: usize = 0;
        for (lg, 0..) |v, i| {
            if (v > lg[best]) best = i;
        }
        try seq.append(allocator, @intCast(best));
    }
    const dec_s = elapsedS(d0, io);
    log.info("DECODE re-prefill {d} tokens (incl. per-step compile): {d:.3}s total, {d:.2} tok/s", .{ GEN, dec_s, @as(f64, GEN) / dec_s });
    log.info("NOTE: Wick runs the ZML CPU backend; decode recompiles each length (no KV cache).", .{});
}
