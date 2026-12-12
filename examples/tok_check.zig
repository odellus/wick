//! Tokenizer gate: gpt2 BPE from GGUF must reproduce the France prompt ids.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const gguf = wick.gguf;
const log = std.log.scoped(.tok_check);
const SHARD = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const alloc = init.gpa;
    const io = init.io;
    var file = try gguf.File.open(alloc, io, SHARD);
    defer file.close(io);
    log.info("vocab={d} merges={d} eos={?} bos={?} chat_template={}", .{ file.tokens.len, file.merges.len, file.eos_id, file.bos_id, file.chat_template != null });
    var tk = try wick.tokenizer.Gpt2.init(alloc, file.tokens, file.merges, file.eos_id, file.bos_id, file.pad_id);
    defer tk.deinit();

    const text = "The capital of France is";
    const ids = try tk.encodeAlloc(text);
    defer alloc.free(ids);
    log.info("encode '{s}' -> {any}", .{ text, ids });
    const expect = [_]u32{ 760, 6511, 314, 9338, 369 };
    if (!std.mem.eql(u32, ids, &expect)) {
        log.err("FAIL: expected {any}", .{expect});
        return error.BadTokenization;
    }
    const back = try tk.decodeAlloc(ids);
    defer alloc.free(back);
    log.info("decode -> '{s}'", .{back});
    if (!std.mem.eql(u8, back, text)) return error.BadRoundtrip;

    // a longer chat-ish roundtrip
    const t2 = "Hello, world! The quick brown fox jumps over 13 lazy dogs.";
    const ids2 = try tk.encodeAlloc(t2);
    defer alloc.free(ids2);
    const back2 = try tk.decodeAlloc(ids2);
    defer alloc.free(back2);
    log.info("roundtrip2 '{s}' -> {d} ids -> '{s}'", .{ t2, ids2.len, back2 });
    if (!std.mem.eql(u8, back2, t2)) return error.BadRoundtrip2;
    log.info("OK: tokenizer gate passed", .{});
    std.process.exit(0);
}
