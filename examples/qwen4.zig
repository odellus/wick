//! Qwen4-35B-A3B text architecture on Wick/ZML: tiny-config forward +
//! greedy next-token generation by re-prefill (no KV cache yet).
//!
//! The full 35B config is expressible as `q4.Config{}` (defaults match HF
//! Qwen/Qwen4-35B-A3B); this demo runs a tiny config so it compiles in
//! seconds on CPU. Weights are random (seed 42) — the demo exercises the
//! architecture, not trained quality. Each greedy step re-prefills the
//! whole sequence at its new length (the indexer supports any T).
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;

const log = std.log.scoped(.qwen4);

const V = 32;
const GEN_TOKENS = 8;

fn tinyCfg() q4.Config {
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

/// Last-position logits [V] for a prompt of any length T. Model init runs
/// INSIDE the trace (weights become MLIR constants); seed 42 keeps weights
/// identical across the per-length compilations of the greedy loop.
fn nextLogits(ids: Tensor) Tensor {
    var prng: std.Random.DefaultPrng = .init(42);
    const m = q4.init(std.heap.page_allocator, tinyCfg(), prng.random());
    defer q4.deinit(m, std.heap.page_allocator);
    const logits = m.forward(ids);
    const T = ids.dim(0);
    return logits.slice1d(0, T - 1, 1).reshape(.{logits.dim(1)});
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    // Full-size config is expressible; sanity-check the HF defaults.
    const full: q4.Config = .{};
    std.debug.assert(full.num_layers == 40 and full.num_experts == 256 and full.vocab_size == 248320);
    log.info("full Qwen4-35B-A3B config: {d} layers, hidden {d}, {d} experts top-{d}, vocab {d}", .{ full.num_layers, full.hidden_size, full.num_experts, full.num_experts_per_tok, full.vocab_size });

    var seq: std.ArrayList(i32) = .empty;
    defer seq.deinit(allocator);
    try seq.appendSlice(allocator, &.{ 1, 5, 3, 29, 0, 17, 8, 2 });
    log.info("prompt: {any}", .{seq.items});

    for (0..GEN_TOKENS) |step| {
        const T: i64 = @intCast(seq.items.len);
        const ids_spec: zml.Tensor = .init(.{T}, .i32);
        var exe = try wick.jit(nextLogits).compile(allocator, io, platform, .{ids_spec}, .{});
        defer exe.deinit();
        var ib = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ids_spec.shape(), std.mem.sliceAsBytes(seq.items)));
        defer ib.deinit();
        var out = try exe.eval(allocator, io, .{ib});
        defer out.deinit();
        const logits = try out.getValue([V]f32, io);
        var best: usize = 0;
        for (logits, 0..) |v, i| {
            if (v > logits[best]) best = i;
        }
        try seq.append(allocator, @intCast(best));
        log.info("step {d}: T={d} -> token {d}", .{ step, T, best });
    }
    log.info("generated: {any}", .{seq.items[8..]});
    log.info("OK: Qwen4 tiny greedy re-prefill generation ({d} tokens)", .{GEN_TOKENS});
}
