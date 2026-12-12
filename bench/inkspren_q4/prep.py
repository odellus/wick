import numpy as np, struct, sys
SHARD = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
f = open(SHARD, "rb")
magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
assert magic == b"GGUF" and ver == 3, (magic, ver)
def rd_str():
    n = struct.unpack("<Q", f.read(8))[0]; return f.read(n).decode()
def rd_val(t):
    if t == 8: return rd_str()
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12)); return [rd_val(et) for _ in range(n)]
    fmt = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
align = 32
for _ in range(nkv):
    k = rd_str(); t = struct.unpack("<I", f.read(4))[0]; v = rd_val(t)
    if k == "general.alignment": align = v
infos = {}
for _ in range(nt):
    name = rd_str(); nd = struct.unpack("<I", f.read(4))[0]
    dims = struct.unpack("<" + "Q"*nd, f.read(8*nd))
    dt, off = struct.unpack("<IQ", f.read(12))
    infos[name] = (dims, dt, off)
data_start = (f.tell() + align - 1) // align * align
def raw(name):
    dims, dt, off = infos[name]
    assert dt == 12, (name, dt)  # Q4_K
    n = 1
    for d in dims: n *= d
    nb = n // 256
    f.seek(data_start + off); b = f.read(nb * 144)
    assert len(b) == nb * 144
    return np.frombuffer(b, dtype=np.uint8).reshape(nb, 144), dims
g, gd = raw("blk.8.ffn_gate_exps.weight")
u, ud = raw("blk.8.ffn_up_exps.weight")
print("gate dims", gd, "up dims", ud)
H, I, NEXP = gd
assert (H, I, NEXP) == (2048, 512, 256)
bpe = I * (H // 256)  # blocks per expert
# interleave: per expert [gate rows (I); up rows (I)] -> [NEXP, 2I, H/256, 144]
gu = np.concatenate([g.reshape(NEXP, bpe, 144), u.reshape(NEXP, bpe, 144)], axis=1)
gu.tofile("/tmp/inkq4/gu_blk8.q4k")
print("wrote gu_blk8.q4k", gu.nbytes, "bytes; row_bytes", (H//256)*144, "expert_bytes", 2*I*(H//256)*144)
rng = np.random.default_rng(42)
x = rng.standard_normal((1024, H)).astype(np.float32)
x.tofile("/tmp/inkq4/x.f32")
print("wrote x.f32", x.shape)
