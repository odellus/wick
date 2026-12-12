//! 11.1 feasibility gate: ZML Triton MoE custom-call kernels on gfx1151 (ROCm).
//! Compiles ONE exe per scheme returning {actual=Triton, expected=StableHLO ref},
//! runs on deterministic input, compares on host. Proves TTIR custom_call
//! compiles+executes on AMD and that packed 4-bit (mxfp4) weights work.
const std = @import("std");
const zml = @import("zml");
const Tensor = zml.Tensor;
const Shape = zml.Shape;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.triton_probe);

const TOKENS: i64 = 256;
const WIDTH: i64 = 256;
const INTER: i64 = 128;
const TOPK: i64 = 2;
const EXPERTS: i64 = 8;

fn detTensor(shape: Shape, multiplier: i64, divisor: f64) Tensor {
    return Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32)
        .mul(Tensor.scalar(multiplier, .i32)).addConstant(3)
        .remainder(Tensor.scalar(17, .i32)).addConstant(-8)
        .convert(.f32).scale(1 / divisor).reshape(shape.withDtype(.f32));
}

fn fp4Tensor(shape: Shape, multiplier: i64) Tensor {
    const values = Tensor.constantTensor(.init(.{ .value = 16 }, .f32), std.mem.sliceAsBytes(&[_]f32{
        0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6,
    }));
    const index = Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32);
    const pair = index.div(Tensor.scalar(2, .i32));
    const even = pair.mul(Tensor.scalar(multiplier, .i32)).addConstant(3)
        .remainder(Tensor.scalar(17, .i32)).remainder(Tensor.scalar(16, .i32));
    const odd = pair.mul(Tensor.scalar(3, .i32)).addConstant(7)
        .remainder(Tensor.scalar(19, .i32)).remainder(Tensor.scalar(16, .i32));
    const indices = index.remainder(Tensor.scalar(2, .i32)).cmp(.EQ, Tensor.scalar(0, .i32)).select(even, odd);
    return values.gather(.{ .value = indices }, .{}).convert(.f4e2m1).reshape(shape.withDtype(.f4e2m1));
}

fn linear(shape: Shape, scheme: ?zml.Quantization.Scheme, multiplier: i64) zml.nn.Linear {
    const s = scheme orelse return .{
        .weight = detTensor(shape, multiplier, 16).convert(shape.dtype()),
        .tag = shape.tag(2),
    };
    const weight = switch (s) {
        .mxfp4, .nvfp4 => fp4Tensor(shape, multiplier),
        else => detTensor(shape, multiplier, 16).convert(.f8e4m3fn),
    };
    const scale_shape: Shape = switch (s) {
        .mxfp4, .mxfp8 => .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 32) }, .f8e8m0),
        .nvfp4 => .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 16) }, .f8e4m3fn),
        .fp8_per_tensor => .init(.{ shape.dim(0), 1, 1 }, .f32),
        .fp8_per_channel => .init(.{ shape.dim(0), shape.dim(1), 1 }, .f32),
        .fp8_block128 => .init(.{ shape.dim(0), @divExact(shape.dim(1), 128), @divExact(shape.dim(2), 128) }, .f32),
        .fp8_block32 => .init(.{ shape.dim(0), @divExact(shape.dim(1), 32), @divExact(shape.dim(2), 32) }, .f32),
    };
    const scales = Tensor.arange(.{ .end = @intCast(scale_shape.count()) }, .i32)
        .remainder(Tensor.scalar(2, .i32)).convert(.f32).addConstant(1).scale(1.0 / 16.0)
        .reshape(scale_shape.withDtype(.f32)).convert(scale_shape.dtype());
    return .{ .weight = weight, .tag = shape.tag(2), .quantization = .{ .scheme = s, .scales = scales } };
}

fn interleave(tensor: Tensor, rows: i64) Tensor {
    return tensor.reshape(.{ .expert = tensor.dim(0), .projection = 2, .row_block = @divExact(tensor.dim(1), 2 * rows), .row = rows, .column = tensor.dim(2) })
        .transpose(.{ .expert, .row_block, .projection, .row, .column }).reshape(tensor.shape());
}

fn packFp4Bytes(weight: Tensor) Tensor {
    return weight.reshape(weight.shape().setDim(2, @divExact(weight.dim(2), 2)).append(.{ .nibble = 2 })).bitCast(.u8);
}

const Outputs = struct { actual: Tensor, expected: Tensor };

fn moeForward(scheme: ?zml.Quantization.Scheme, input: Tensor) Outputs {
    const mesh = zml.Compiler.current().platform.replicated_mesh;
    const act: zml.moe.Activation = .{ .swiglu = .{} };
    const proj_w = INTER * act.widthDivisor();
    const gate_up = linear(.init(.{ .expert = EXPERTS, .dout = proj_w, .d = WIDTH }, .bf16), scheme, 7);
    const down = linear(.init(.{ .expert = EXPERTS, .d = WIDTH, .dout = INTER }, .bf16), scheme, 11);

    // Triton storage contract: mxfp4 -> row_interleaved_1 gate_up + packed bytes.
    var p_gu = gate_up;
    var p_dn = down;
    if (scheme == .mxfp4) {
        p_gu.weight = interleave(gate_up.weight, 1);
        p_gu.quantization.?.scales = interleave(gate_up.quantization.?.scales, 1);
        p_gu.weight = packFp4Bytes(p_gu.weight);
        p_dn.weight = packFp4Bytes(down.weight);
    }

    const route_shape = Shape.init(.{ .t = TOKENS, .topk = TOPK }, .i32);
    const route = Tensor.arange(.{ .end = @intCast(route_shape.count()) }, .i32).reshape(route_shape);
    const ids = route.mul(Tensor.scalar(5, .i32)).addConstant(2).remainder(Tensor.scalar(6, .i32));
    const weights = route.remainder(Tensor.scalar(3, .i32)).convert(.f32).addConstant(1).scale(0.25);

    const opts: zml.moe.Options = .{ .activation = act, .quantize_input = false, .routing_weight_placement = .after_down };
    const part: zml.moe.Partitioning = .{
        .in_specs = .{ .input = .replicated, .ids = .replicated, .weights = .replicated, .gate_up = .replicated, .down = .replicated },
        .out_specs = .replicated,
    };
    const actual = zml.moe.forwardMoe(input, ids, weights, p_gu, p_dn, .triton, mesh, part, opts);
    const expected = zml.moe.forwardMoe(input, ids, weights, gate_up, down, .stablehlo, mesh, part, opts);
    return .{ .actual = actual.convert(.f32), .expected = expected.convert(.f32) };
}

fn runCase(comptime scheme: ?zml.Quantization.Scheme, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform) !void {
    const name = if (scheme) |s| @tagName(s) else "bf16";
    const x_spec: Tensor = .init(.{ .t = TOKENS, .d = WIDTH }, .bf16);
    var exe = try platform.compileFn(allocator, io, moeForward, .{ scheme, x_spec }, .{});
    defer exe.deinit();

    const n: usize = @intCast(TOKENS * WIDTH);
    const host = try allocator.alloc(zml.floats.BFloat16, n);
    defer allocator.free(host);
    for (host, 0..) |*v, i| {
        const f = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + i / 128) % 23)) - 11)) / 32;
        v.* = .fromF32(f);
    }
    var input = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(x_spec.shape(), std.mem.sliceAsBytes(host)));
    defer input.deinit();

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var out: zml.Bufferized(Outputs) = undefined;
    runner.run(io, .{input}, .{&out}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Outputs, &out);

    const a = try out.actual.toSliceAlloc(allocator, io);
    defer a.free(allocator);
    const e = try out.expected.toSliceAlloc(allocator, io);
    defer e.free(allocator);
    var max_abs: f32 = 0;
    var close: usize = 0;
    for (a.constItems(f32), e.constItems(f32)) |av, ev| {
        const d = @abs(av - ev);
        max_abs = @max(max_abs, d);
        if (d <= 0.015625 or d <= 0.02 * @abs(ev)) close += 1;
    }
    const frac = @as(f64, @floatFromInt(close)) / @as(f64, @floatFromInt(n));
    log.info("{s}: tokens={d} max_abs={d:.6} close_frac={d:.4}", .{ name, TOKENS, max_abs, frac });
    if (frac < 1.0) return error.TritonMismatch;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform target = {s}", .{@tagName(platform.target)});
    if (platform.target != .rocm) {
        log.err("expected rocm, got {s}", .{@tagName(platform.target)});
        return error.NotRocm;
    }
    try runCase(null, allocator, io, platform);
    try runCase(.mxfp4, allocator, io, platform);
    log.info("TRITON-ON-GFX1151 FEASIBILITY: PASS (bf16 + mxfp4)", .{});
}
