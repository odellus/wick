//! GPU execution proof + raw kernel speed (sprint 10.1). Runs on whatever
//! Platform.auto selects (ROCm when built --@zml//platforms:rocm=true, else CPU).
//! Reports: platform target, a compute-bound matmul GFLOP/s, and the Qwen4-tiny
//! forward logits (dumped to /tmp/wick_gpu_check_logits.bin for GPU-vs-CPU
//! numerical parity) with eval timing.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;

const log = std.log.scoped(.gpu_check);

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

fn mm(a: Tensor, b: Tensor) Tensor {
    return a.matmul(b);
}

fn forward(ids: Tensor) Tensor {
    var prng: std.Random.DefaultPrng = .init(42);
    const m = q4.init(std.heap.page_allocator, tinyCfg(), prng.random());
    defer q4.deinit(m, std.heap.page_allocator);
    return m.forward(ids);
}

fn elapsedS(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / std.time.ns_per_s;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform target = {s}", .{@tagName(platform.target)});

    // ---- Compute-bound matmul: [N,N]@[N,N], GFLOP/s ----
    const N: i64 = 1024;
    const MITERS = 50;
    const sa: zml.Tensor = .init(.{ N, N }, .f32);
    const sb: zml.Tensor = .init(.{ N, N }, .f32);
    var exe = try wick.jit(mm).compile(allocator, io, platform, .{ sa, sb }, .{});
    defer exe.deinit();
    const nn: usize = @intCast(N * N);
    const ad = try allocator.alloc(f32, nn);
    defer allocator.free(ad);
    const bd = try allocator.alloc(f32, nn);
    defer allocator.free(bd);
    var prng: std.Random.DefaultPrng = .init(3);
    const rnd = prng.random();
    for (ad) |*v| v.* = rnd.float(f32) - 0.5;
    for (bd) |*v| v.* = rnd.float(f32) - 0.5;
    var ab = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sa.shape(), std.mem.sliceAsBytes(ad)));
    defer ab.deinit();
    var bb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sb.shape(), std.mem.sliceAsBytes(bd)));
    defer bb.deinit();
    {
        var w = try exe.eval(allocator, io, .{ ab, bb });
        w.deinit();
    }
    const t0: std.Io.Timestamp = .now(io, .awake);
    for (0..MITERS) |_| {
        var out = try exe.eval(allocator, io, .{ ab, bb });
        defer out.deinit();
        const sl = try out.toSliceAlloc(allocator, io);
        defer sl.free(allocator);
        std.mem.doNotOptimizeAway(sl.data()[0]);
    }
    const mm_s = elapsedS(t0, io);
    const flops = 2.0 * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(MITERS));
    log.info("MATMUL {d}x{d} iters={d}: {d:.3}s, {d:.1} GFLOP/s ({d:.3} ms/mm)", .{ N, N, MITERS, mm_s, flops / mm_s / 1e9, mm_s / MITERS * 1000 });

    // ---- Qwen4-tiny forward: logits dump + timing ----
    const T: i64 = 8;
    const spec: zml.Tensor = .init(.{T}, .i32);
    var fexe = try wick.jit(forward).compile(allocator, io, platform, .{spec}, .{});
    defer fexe.deinit();
    var ids: [T]i32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(i);
    var ib = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(spec.shape(), std.mem.asBytes(&ids)));
    defer ib.deinit();
    {
        var w = try fexe.eval(allocator, io, .{ib});
        w.deinit();
    }
    const f0: std.Io.Timestamp = .now(io, .awake);
    var logits: [T][32]f32 = undefined;
    const FITERS = 20;
    for (0..FITERS) |_| {
        var out = try fexe.eval(allocator, io, .{ib});
        defer out.deinit();
        logits = try out.getValue([T][32]f32, io);
    }
    const f_s = elapsedS(f0, io);
    var sum: f64 = 0;
    var amax: f32 = 0;
    for (logits) |row| for (row) |v| {
        sum += v;
        amax = @max(amax, @abs(v));
    };
    log.info("QWEN4 T={d} iters={d}: {d:.3}s ({d:.2} ms/forward), logit sum={d:.6} max|logit|={d:.6}", .{ T, FITERS, f_s, f_s / FITERS * 1000, sum, amax });

    const path = "/tmp/wick_gpu_check_logits.bin";
    const file = try std.Io.Dir.createFile(.cwd(), io, path, .{});
    defer file.close(io);
    try file.writePositionalAll(io, std.mem.asBytes(&logits), 0);
    log.info("dumped logits to {s}", .{path});
}
