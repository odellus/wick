import numpy as np, sys
T = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
H, I, NEXP, TOPK = 2048, 512, 256, 8
gu = np.fromfile("/tmp/inkq4/gu_blk8.q4k", dtype=np.uint8).reshape(-1, 144)
x = np.fromfile("/tmp/inkq4/x.f32", dtype=np.float32).reshape(1024, H)[:T]
# --- Q4_K dequant (ggml spec, matches ink_routed_q4::scale_min/nibble_word) ---
d = gu[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
dm = gu[:, 2:4].copy().view("<f2").astype(np.float32)[:, 0]
sc_b = gu[:, 4:16]
qs = gu[:, 16:144].reshape(-1, 4, 32)
nib = np.stack([qs & 15, qs >> 4], axis=2).reshape(-1, 8, 32).astype(np.float32)
sc = np.empty((len(gu), 8), np.float32); mn = np.empty_like(sc)
for g in range(8):
    if g < 4:
        sc[:, g] = sc_b[:, g] & 63; mn[:, g] = sc_b[:, g + 4] & 63
    else:
        sc[:, g] = (sc_b[:, g + 4] & 15) | ((sc_b[:, g - 4] >> 6) << 4)
        mn[:, g] = (sc_b[:, g + 4] >> 4) | ((sc_b[:, g] >> 6) << 4)
W = (d[:, None, None] * sc[:, :, None] * nib - dm[:, None, None] * mn[:, :, None]).reshape(NEXP, 2 * I, H)
print("dequant done", W.shape)
# --- Q8 activation quant (per-32 amax/127, round-half-away like roundf) ---
xg = x.reshape(T, H // 32, 32)
amax = np.abs(xg).max(axis=2, keepdims=True)
inv = np.where(amax > 0, 127.0 / amax, 0.0)
q = np.clip(np.round(xg * inv), -127, 127)
dq = np.where(amax > 0, 1.0 / np.where(inv > 0, inv, 1.0), 0.0)
xq = (q * dq).reshape(T, H).astype(np.float32)
def sigm(v): return 1.0 / (1.0 + np.exp(-v))
out_q8 = np.zeros((T, TOPK, I), np.float32)
out_f32 = np.zeros((T, TOPK, I), np.float32)
for e in range(NEXP):
    t, s = np.where((np.arange(T)[:, None] * TOPK + np.arange(TOPK)[None, :]) % NEXP == e)
    if len(t) == 0: continue
    Wg, Wu = W[e, :I], W[e, I:]
    g8 = xq[t] @ Wg.T; u8 = xq[t] @ Wu.T
    out_q8[t, s] = (g8 * sigm(g8) * u8).astype(np.float32)
    g0 = x[t] @ Wg.T; u0 = x[t] @ Wu.T
    out_f32[t, s] = (g0 * sigm(g0) * u0).astype(np.float32)
out_q8.tofile("/tmp/inkq4/ref_q8.f32"); out_f32.tofile("/tmp/inkq4/ref_f32.f32")
out = np.fromfile("/tmp/inkq4/out.f32", dtype=np.float32).reshape(T, TOPK, I)
def relrms(a, b):
    d = (a.astype(np.float64) - b.astype(np.float64))
    return float(np.sqrt((d * d).sum() / (b.astype(np.float64) ** 2).sum())), float(np.abs(d).max())
r1 = relrms(out, out_q8); r2 = relrms(out, out_f32)
print("kernel vs Q8-ref : rel_RMS %.6f max_abs %.6f" % r1)
print("kernel vs f32-ref: rel_RMS %.6f max_abs %.6f" % r2)
print("Q8 noise vs f32  : rel_RMS %.6f" % relrms(out_q8, out_f32)[0])
