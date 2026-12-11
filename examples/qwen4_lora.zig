//! LoRA fine-tuning of a frozen Qwen4 backbone with Wick AD + Adam on ZML.
//!
//! The tiny Qwen4 backbone (embed, layers, final_mix, lm_head) is embedded as
//! trace-time CONSTANTS and never updated. A LoRA adapter (a:[H,r], b:[r,V])
//! on the lm_head is the only trainable parameter: it is a buffer input that
//! Adam updates with donated moment state. We overfit a toy prompt -> target
//! next-token sequence and assert:
//!   * cross-entropy loss decreases,
//!   * the frozen base logits are bit-identical across all iterations,
//!   * adapter gradients are non-zero and the adapter moves off its zero init.
//! This is the "LoRA on the box" proof: real architecture, real AD, real Adam.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;
const LoraPair = wick.nn.LoraPair;

const log = std.log.scoped(.qwen4_lora);

const H = 16; // hidden_size
const V = 32; // vocab_size
const T = 4; // prompt length
const R = 4; // LoRA rank
const ALPHA: f32 = 8.0; // scale = alpha/r = 2
const ITERS = 300;
const CFG = wick.optim.AdamConfig{ .lr = 0.05 };

const S = wick.optim.State(LoraPair);

fn cfg() q4.Config {
    return .{
        .vocab_size = V,
        .hidden_size = H,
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

/// Stable next-token cross-entropy: -mean_i log_softmax(logits)[i, target[i]].
fn crossEntropy(logits: Tensor, target: Tensor) Tensor {
    const m = logits.maxAxis(1); // [T,1]
    const lse = logits.sub(m).exp().sumAxis(1).log().add(m); // [T,1]
    const logp = logits.sub(lse); // [T,V]
    const cols = Tensor.iota(.init(.{ T, V }, .i32), 1); // [T,V]
    const onehot = cols.cmp(target.reshape(.{ T, 1 }), .EQ).convert(.f32);
    return logp.mul(onehot).sumAll().scale(-1.0 / @as(f64, @floatFromInt(T)));
}

fn frozenModel() q4.Model {
    var prng: std.Random.DefaultPrng = .init(42);
    return q4.init(std.heap.page_allocator, cfg(), prng.random());
}

fn lossFn(pair: LoraPair, ids: Tensor, target: Tensor) Tensor {
    const model = frozenModel();
    const h = model.hidden(ids); // [T,H]
    const base = q4.dense(h, model.lm_head); // [T,V]
    const logits = base.add(pair.apply(h, ALPHA, R));
    return crossEntropy(logits, target);
}

fn trainStep(pair: LoraPair, s: S, step: Tensor, ids: Tensor, target: Tensor) struct { LoraPair, S, Tensor, Tensor, Tensor, Tensor } {
    const r = wick.valueAndGrad(lossFn).call(.{ pair, ids, target });
    const a = wick.optim.adam(pair, r.grads, s, step, CFG);
    const base = frozenModel().forward(ids); // frozen logits, for the bit-identical check
    const gnorm = r.grads.a.square().sumAll().add(r.grads.b.square().sumAll());
    return .{ a.params, a.state, a.step, r.value, base, gnorm };
}

fn buf(comptime BT: type, io: std.Io, plat: *const zml.Platform, shape: zml.Shape, data: *const BT) !zml.Buffer {
    return zml.Buffer.fromSlice(io, plat, zml.Slice.init(shape, std.mem.asBytes(data)));
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();

    // Toy task: prompt ids, target next-token ids.
    const ids_d = [T]i32{ 3, 1, 4, 1 };
    const tgt_d = [T]i32{ 5, 9, 2, 6 };

    // LoRA init: a random, b zero (adapter starts as identity on the base).
    var a0: [H][R]f32 = undefined;
    var b0: [R][V]f32 = undefined;
    wick.nn.initLora(rnd, H, V, R, &a0, &b0);
    var ma: [H][R]f32 = @splat(@splat(0));
    var va: [H][R]f32 = @splat(@splat(0));
    var mb: [R][V]f32 = @splat(@splat(0));
    var vb: [R][V]f32 = @splat(@splat(0));

    const sh_a: zml.Shape = .init(.{ H, R }, .f32);
    const sh_b: zml.Shape = .init(.{ R, V }, .f32);
    const ids_spec: zml.Tensor = .init(.{T}, .i32);
    const tgt_spec: zml.Tensor = .init(.{T}, .i32);
    const s_spec: zml.Tensor = .init(.{}, .f32);
    const p_spec: wick.Lowered(LoraPair) = .{ .a = .init(.{ H, R }, .f32), .b = .init(.{ R, V }, .f32) };
    const st_spec: wick.Lowered(S) = .{
        .a = .{ .m = .init(.{ H, R }, .f32), .v = .init(.{ H, R }, .f32) },
        .b = .{ .m = .init(.{ R, V }, .f32), .v = .init(.{ R, V }, .f32) },
    };

    log.info("compiling LoRA training step (frozen Qwen4 backbone + lm_head adapter)...", .{});
    var exe = try wick.jit(trainStep).compile(allocator, io, platform, .{ p_spec, st_spec, s_spec, ids_spec, tgt_spec }, .{});
    defer exe.deinit();
    log.info("compiled.", .{});

    var ab = try buf([H][R]f32, io, platform, sh_a, &a0);
    var bb = try buf([R][V]f32, io, platform, sh_b, &b0);
    var mab = try buf([H][R]f32, io, platform, sh_a, &ma);
    var vab = try buf([H][R]f32, io, platform, sh_a, &va);
    var mbb = try buf([R][V]f32, io, platform, sh_b, &mb);
    var vbb = try buf([R][V]f32, io, platform, sh_b, &vb);
    var sb = try zml.Buffer.scalar(io, platform, @as(f32, 0), .f32);
    var idsb = try buf([T]i32, io, platform, ids_spec.shape(), &ids_d);
    var tgtb = try buf([T]i32, io, platform, tgt_spec.shape(), &tgt_d);

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);

    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    var first_gnorm: f32 = 0;
    var first_base: [T][V]f32 = undefined;
    var last_base: [T][V]f32 = undefined;
    for (0..ITERS) |it| {
        var loss_buf: zml.Buffer = undefined;
        var base_buf: zml.Buffer = undefined;
        var gnorm_buf: zml.Buffer = undefined;
        runner.run(
            io,
            .{ .{ ab, bb }, .{ .{ mab, vab }, .{ mbb, vbb } }, sb, idsb, tgtb },
            .{ .{ &ab, &bb }, .{ .{ &mab, &vab }, .{ &mbb, &vbb } }, &sb, &loss_buf, &base_buf, &gnorm_buf },
            .{ .wait = true },
        );
        const l = try loss_buf.getValue(f32, io);
        const gn = try gnorm_buf.getValue(f32, io);
        const bv = try base_buf.getValue([T][V]f32, io);
        loss_buf.deinit();
        gnorm_buf.deinit();
        base_buf.deinit();
        if (it == 0) {
            first_loss = l;
            first_gnorm = gn;
            first_base = bv;
        }
        last_loss = l;
        last_base = bv;
        if (it % 50 == 0 or it == ITERS - 1) log.info("iter {d:3}: loss = {d:.6}  grad_norm = {d:.4}", .{ it, l, gn });
    }

    // Adapter moved off its zero init (b started at zero).
    const bfinal = try bb.getValue([R][V]f32, io);
    var b_nonzero: usize = 0;
    for (bfinal) |row| for (row) |v| {
        if (v != 0) b_nonzero += 1;
    };

    ab.deinit();
    bb.deinit();
    mab.deinit();
    vab.deinit();
    mbb.deinit();
    vbb.deinit();
    sb.deinit();
    idsb.deinit();
    tgtb.deinit();

    // Assertions.
    if (!(last_loss < first_loss * 0.1)) {
        log.err("loss did not decrease enough: {d} -> {d}", .{ first_loss, last_loss });
        return error.LossDidNotDecrease;
    }
    if (!(first_gnorm > 0)) {
        log.err("adapter gradient was zero at step 0", .{});
        return error.ZeroAdapterGrad;
    }
    if (b_nonzero == 0) {
        log.err("adapter b did not move off zero init", .{});
        return error.AdapterDidNotTrain;
    }
    for (first_base, last_base) |fr, lr| for (fr, lr) |a, b| {
        if (a != b) {
            log.err("frozen base logits changed during training", .{});
            return error.BaseNotFrozen;
        }
    };
    log.info("OK: LoRA overfit toy task, loss {d:.6} -> {d:.6}; base bit-identical; adapter trained ({d} nonzero b entries)", .{ first_loss, last_loss, b_nonzero });
}
