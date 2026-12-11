//! Dump Qwen4 tiny-model weights (seed 42) + reference logits to /tmp/q4w
//! for the PyTorch parity check (bench/qwen4_ref.py). Weights are written in
//! creation order as raw f32 LE with a manifest; logits.bin is [8][32] f32.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;

fn tinyCfg() q4.Config {
    return .{
        .vocab_size = 32,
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
        .indexer_budget = 8,
        .indexer_compress_ratio = 4,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 8,
        .shared_expert_intermediate_size = 8,
        .hc_count = 4,
        .hc_lowrank = 8,
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    const dir = "/tmp/q4w";
    q4.dumpWeightsTo(dir, io);
    const f = struct {
        fn f(ids: Tensor) Tensor {
            var prng: std.Random.DefaultPrng = .init(42);
            const m = q4.init(std.heap.page_allocator, tinyCfg(), prng.random());
            defer q4.deinit(m, std.heap.page_allocator);
            return m.forward(ids);
        }
    }.f;
    const ids_spec: zml.Tensor = .init(.{8}, .i32);
    var exe = try wick.jit(f).compile(allocator, io, platform, .{ids_spec}, .{});
    defer exe.deinit();
    q4.stopDump();

    const ids = [8]i32{ 1, 5, 3, 29, 0, 17, 8, 2 };
    var ib = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ids_spec.shape(), std.mem.asBytes(&ids)));
    defer ib.deinit();
    var out = try exe.eval(allocator, io, .{ib});
    defer out.deinit();
    const logits = try out.getValue([8][32]f32, io);

    const lf = try std.Io.Dir.createFile(.cwd(), io, dir ++ "/logits.bin", .{});
    defer lf.close(io);
    try lf.writePositionalAll(io, std.mem.asBytes(&logits), 0);
    const idf = try std.Io.Dir.createFile(.cwd(), io, dir ++ "/ids.bin", .{});
    defer idf.close(io);
    try idf.writePositionalAll(io, std.mem.asBytes(&ids), 0);
    std.log.info("dumped {d} weight tensors + logits to {s}", .{ q4.dumpCount(), dir });
}
