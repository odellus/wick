#!/usr/bin/env python3
"""PyTorch reference parity for Wick's Qwen4 tiny model (sprint 8.8).

Mirrors src/models/qwen4.zig op-for-op (recurrent delta rule, dense-compute
MoE, indexer ceil-groups, hyper-connections). Loads the weights Wick dumped
via examples/qwen4_dump.zig (/tmp/q4w) so both sides use IDENTICAL weights,
then compares logits on the same prompt. Gate: max|delta| < 1e-3 (f32).

Run (ROCm torch needs the 7.1.1 libs on the loader path):
  LD_LIBRARY_PATH=/opt/rocm-7.1.1/lib \
  ~/src/pytorch-test/.venv/bin/python bench/qwen4_ref.py
"""
import math, re, sys
import numpy as np
import torch
import torch.nn.functional as F

DUMP = "/tmp/q4w"
CFG = dict(V=32, H=16, L=4, interval=4,
           nk=2, nv=4, dk=8, dv=8, convK=4,
           heads=4, kv=2, hd=8, partial=0.5, theta=1e7,
           inq=2, inkv=1, idh=8, budget=8, ratio=4,
           E=8, topk=2, I=8, Is=8, norm_topk=True,
           hc=4, lowrank=8, eps=1e-6)


def rms_norm(x, w, eps):
    ms = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * (1.0 + w)


def rms_norm_gated(x, w, gate, eps):
    ms = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * w * torch.sigmoid(gate)


def softplus(x):
    return x.clamp(min=0) + torch.log1p(torch.exp(-x.abs()))


def l2norm(x, dim, eps):
    return x * torch.rsqrt(x.pow(2).sum(dim, keepdim=True) + eps)


def rope(x, cos, sin, rot):
    xr = x[..., :rot]
    half = rot // 2
    x1, x2 = xr[..., :half], xr[..., half:]
    rh = torch.cat([-x2, x1], -1)
    rotated = xr * cos + rh * sin
    if rot == x.shape[-1]:
        return rotated
    return torch.cat([rotated, x[..., rot:]], -1)


def rope_tables(T, cfg):
    rot = int(cfg['hd'] * cfg['partial'])
    half = rot // 2
    i = torch.arange(half, dtype=torch.float32)
    inv = torch.exp(i * (2.0 / rot) * (-math.log(cfg['theta'])))
    pos = torch.arange(T, dtype=torch.float32)
    freqs = pos[:, None] * inv[None, :]
    c, s = freqs.cos(), freqs.sin()
    return torch.cat([c, c], 1), torch.cat([s, s], 1)


def causal_conv(x, w, K):
    T = x.shape[1]
    xp = F.pad(x, (0, 0, K - 1, 0))
    acc = 0
    for j in range(K):
        acc = acc + xp[:, j:j + T, :] * w[:, j].reshape(1, 1, -1)
    return F.silu(acc)


def gdn(x, p, cfg):
    B, T, H = x.shape
    nk, nv, dk, dv = cfg['nk'], cfg['nv'], cfg['dk'], cfg['dv']
    key_dim, value_dim = nk * dk, nv * dv
    qkv = causal_conv(x @ p['in_proj_qkv'], p['conv_w'], cfg['convK'])
    q = qkv[..., :key_dim].reshape(B, T, nk, dk)
    k = qkv[..., key_dim:2 * key_dim].reshape(B, T, nk, dk)
    v = qkv[..., 2 * key_dim:].reshape(B, T, nv, dv)
    z = (x @ p['in_proj_z']).reshape(B, T, nv, dv)
    beta = torch.sigmoid(x @ p['in_proj_b'])
    a = x @ p['in_proj_a']
    g = -torch.exp(p['A_log']) * softplus(a + p['dt_bias'])
    reps = nv // nk
    qh = l2norm(q.repeat_interleave(reps, dim=2), 3, 1e-6) / math.sqrt(dk)
    kh = l2norm(k.repeat_interleave(reps, dim=2), 3, 1e-6)
    S = torch.zeros(B, nv, dk, dv)
    outs = []
    for t in range(T):
        qt = qh[:, t].reshape(B, nv, dk, 1)
        kt = kh[:, t].reshape(B, nv, dk, 1)
        vt = v[:, t].reshape(B, nv, dv)
        bt = beta[:, t].reshape(B, nv, 1)
        decay = torch.exp(g[:, t]).reshape(B, nv, 1, 1)
        S = S * decay
        kv_mem = (S * kt).sum(2).reshape(B, nv, dv)
        delta = (vt - kv_mem) * bt
        S = S + kt * delta.reshape(B, nv, 1, dv)
        ot = (S * qt).sum(2).reshape(B, nv, 1, dv)
        outs.append(ot)
    core = torch.cat(outs, dim=2).transpose(1, 2).reshape(B * T * nv, dv)
    zf = z.reshape(B * T * nv, dv)  # time-major, aligned with core (T>1 safe)
    normed = rms_norm_gated(core, p['norm_w'], zf, cfg['eps'])
    return normed.reshape(B, T, value_dim) @ p['out_proj']


def indexer(x, cos, sin, p, cfg):
    B, T, H = x.shape
    nq, idh, ratio, budget = cfg['inq'], cfg['idh'], cfg['ratio'], cfg['budget']
    rot = int(cfg['hd'] * cfg['partial']); eps = cfg['eps']
    G = (T + ratio - 1) // ratio
    qk = x @ p['qk_proj']
    q = qk[..., :nq * idh].reshape(B, T, nq, idh)
    k = qk[..., nq * idh:].reshape(B, T, idh)
    qn = rms_norm(q, p['q_norm_w'], eps)
    qr = rope(qn, cos.reshape(1, T, 1, rot), sin.reshape(1, T, 1, rot), rot)
    kp = F.pad(k, (0, 0, 0, G * ratio - T))
    kg = kp.reshape(B, G, ratio, idh).sum(2).mul(1.0 / ratio).reshape(B, G, idh)
    kgn = rms_norm(kg, p['k_norm_w'], eps)
    starts = torch.arange(G) * ratio
    cos_g = cos[starts].reshape(1, G, 1, rot)
    sin_g = sin[starts].reshape(1, G, 1, rot)
    kgr = rope(kgn.reshape(B, G, 1, idh), cos_g, sin_g, rot).reshape(B, G, idh)
    qt = qr.transpose(1, 2)
    kt = kgr.transpose(1, 2).reshape(B, 1, idh, G).expand(B, nq, idh, G)
    sc = (qt @ kt).relu().sum(1).reshape(B, T, G) / math.sqrt(idh)
    pos = torch.arange(T)
    complete = (pos + 1) // ratio
    gidx = torch.arange(G)
    allowed = gidx.reshape(1, 1, G) < complete.reshape(1, T, 1)
    sc_masked = torch.where(allowed, sc, torch.tensor(-1e30))
    kG = min(budget // ratio, G)
    tk = sc_masked.topk(kG, dim=-1)
    valid = tk.values > -1e29
    gsel = torch.where(valid, tk.indices, torch.tensor(-1))
    off = torch.arange(ratio)
    tok4 = gsel.reshape(B, T, kG, 1) * ratio + off.reshape(1, 1, 1, ratio)
    v4 = valid.reshape(B, T, kG, 1).expand_as(tok4)
    tok = torch.where(v4, tok4, torch.tensor(-1)).reshape(B, T, kG * ratio)
    if kG * ratio < budget:
        tok = torch.cat([tok, torch.full((B, T, budget - kG * ratio), -1)], -1)
    start = (complete * ratio).reshape(1, T, 1)
    toff = torch.arange(ratio - 1).reshape(1, 1, ratio - 1)
    tail = start + toff
    tvalid = tail < (pos + 1).reshape(1, T, 1)
    tail_sel = torch.where(tvalid, tail, torch.tensor(-1)).expand(B, T, ratio - 1)
    return torch.cat([tok, tail_sel], -1)


def qsa(x, cos, sin, p, cfg):
    B, T, H = x.shape
    heads, kv, hd = cfg['heads'], cfg['kv'], cfg['hd']
    rot = int(hd * cfg['partial']); eps = cfg['eps']
    qg = (x @ p['q_proj']).reshape(B, T, heads, 2 * hd)
    q = qg[..., :hd]
    gate = qg[..., hd:].reshape(B, T, heads * hd)
    qn = rms_norm(q, p['q_norm_w'], eps).transpose(1, 2)
    kn = rms_norm((x @ p['k_proj']).reshape(B, T, kv, hd), p['k_norm_w'], eps).transpose(1, 2)
    vv = (x @ p['v_proj']).reshape(B, T, kv, hd).transpose(1, 2)
    cos4 = cos.reshape(1, 1, T, rot); sin4 = sin.reshape(1, 1, T, rot)
    qr = rope(qn, cos4, sin4, rot); kr = rope(kn, cos4, sin4, rot)
    idx = indexer(x, cos, sin, p['indexer'], cfg)
    S = idx.shape[2]
    kvpos = torch.arange(T).reshape(1, 1, 1, T)
    member = idx.reshape(B, T, S, 1) == kvpos
    allowed = member.int().sum(2).reshape(B, T, T) > 0
    mask_add = torch.where(allowed.reshape(B, 1, T, T), torch.tensor(0.0), torch.tensor(-1e9))
    rep = heads // kv
    kr2 = kr.repeat_interleave(rep, dim=1)
    vv2 = vv.repeat_interleave(rep, dim=1)
    att = (qr @ kr2.transpose(-1, -2)) / math.sqrt(hd) + mask_add
    att = att.softmax(-1)
    out = (att @ vv2).transpose(1, 2).reshape(B, T, heads * hd)
    return (out * gate.sigmoid()) @ p['o_proj']


def moe(x, p, cfg):
    B, T, H = x.shape
    E, I, k = cfg['E'], cfg['I'], cfg['topk']
    N = B * T
    flat = x.reshape(N, H)
    probs = (flat @ p['router_w']).softmax(1)
    tk = probs.topk(k, dim=1)
    w = tk.values
    if cfg['norm_topk']:
        w = w / w.sum(1, keepdim=True)
    eiota = torch.arange(E).reshape(1, 1, E)
    mask = (tk.indices.reshape(N, k, 1) == eiota).float()
    route = (mask * w.reshape(N, k, 1)).sum(1).reshape(N, E)
    xe = flat.reshape(1, N, H).expand(E, N, H).contiguous()
    gu = torch.bmm(xe, p['gate_up'])
    act = F.silu(gu[..., :I]) * gu[..., I:]
    eo = torch.bmm(act, p['down'])
    routed = (eo * route.t().reshape(E, N, 1)).sum(0).reshape(N, H)
    sh = F.silu(flat @ p['shared_gate']) * (flat @ p['shared_up'])
    sho = sh @ p['shared_down']
    sg = (flat @ p['shared_gate_w']).sigmoid()
    return (routed + sho * sg).reshape(B, T, H)


def hc_normed(hyper, p, cfg):
    B, T, _ = hyper.shape
    hc, H = cfg['hc'], cfg['H']
    h4 = hyper.reshape(B, T, hc, H)
    return rms_norm(h4, p['norm_w'].reshape(hc, H), cfg['eps']).reshape(B, T, hc * H)


def hc_mix(hyper, p, cfg):
    B, T, _ = hyper.shape
    hc, H = cfg['hc'], cfg['H']
    normed = hc_normed(hyper, p, cfg)
    m = F.silu((normed @ p['mix_down']) / hc) @ p['mix_up']
    m = m.sigmoid()
    return (m.reshape(B, T, hc, H) * normed.reshape(B, T, hc, H)).sum(2) / hc


def hc_forward(hyper, p, cfg):
    B, T, _ = hyper.shape
    hc, H = cfg['hc'], cfg['H']
    normed = hc_normed(hyper, p, cfg)
    m = F.silu((normed @ p['mix_down']) / hc) @ p['mix_up']
    m = m.sigmoid()
    mixed = (m.reshape(B, T, hc, H) * normed.reshape(B, T, hc, H)).sum(2) / hc
    inj = ((normed @ p['inject_w']) / hc).sigmoid() * 2
    return mixed, hyper, inj


def inject(hyper, block, inj, cfg):
    B, T, _ = hyper.shape
    hc, H = cfg['hc'], cfg['H']
    b4 = block.reshape(B, T, 1, H)
    inj4 = inj.reshape(B, T, hc, 1)
    return hyper + (b4 * inj4).reshape(B, T, hc * H)


def layer(hyper, cos, sin, W, i, cfg):
    a_mixed, a_hyper, a_inj = hc_forward(hyper, W[f'L{i}']['attn_hc'], cfg)
    if (i + 1) % cfg['interval'] == 0:
        block = qsa(a_mixed, cos, sin, W[f'L{i}']['mixer'], cfg)
    else:
        block = gdn(a_mixed, W[f'L{i}']['mixer'], cfg)
    h = inject(a_hyper, block, a_inj, cfg)
    m_mixed, m_hyper, m_inj = hc_forward(h, W[f'L{i}']['mlp_hc'], cfg)
    mo = moe(m_mixed, W[f'L{i}']['moe'], cfg)
    return inject(m_hyper, mo, m_inj, cfg)


def forward(ids, W, cfg):
    T = len(ids); H = cfg['H']
    emb = W['embed'][ids].reshape(1, T, H)
    hyper = emb.reshape(1, T, 1, H).expand(1, T, cfg['hc'], H).reshape(1, T, cfg['hc'] * H)
    cos, sin = rope_tables(T, cfg)
    for i in range(cfg['L']):
        hyper = layer(hyper, cos, sin, W, i, cfg)
    h = hc_mix(hyper, W['final_mix'], cfg)
    return h.reshape(T, H) @ W['lm_head']


def ordered_keys(cfg):
    keys = []
    def moe(p):
        return [p + k for k in ['router_w', 'gate_up', 'down', 'shared_gate',
                                'shared_up', 'shared_down', 'shared_gate_w']]
    def hc(p, combine):
        ks = [p + 'norm_w', p + 'mix_down', p + 'mix_up']
        if combine:
            ks.append(p + 'inject_w')
        return ks
    for i in range(cfg['L']):
        pre = f'L{i}.'
        keys += moe(pre + 'moe.')
        keys += hc(pre + 'attn_hc.', True)
        keys += hc(pre + 'mlp_hc.', True)
        mp = pre + 'mixer.'
        if (i + 1) % cfg['interval'] == 0:
            keys += [mp + k for k in ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm_w', 'k_norm_w']]
            keys += [mp + 'indexer.' + k for k in ['qk_proj', 'q_norm_w', 'k_norm_w']]
        else:
            keys += [mp + k for k in ['A_log', 'in_proj_qkv', 'in_proj_z', 'in_proj_b',
                                      'in_proj_a', 'conv_w', 'dt_bias', 'norm_w', 'out_proj']]
    keys.append('embed')
    keys += hc('final_mix.', False)
    keys.append('lm_head')
    return keys


def parse_dims(s):
    return tuple(int(x) for x in re.findall(r'-?\d+', s))


def load_weights(cfg):
    lines = open(f'{DUMP}/manifest.txt').read().splitlines()
    entries = [(int(l.split(None, 1)[0]), parse_dims(l.split(None, 1)[1])) for l in lines if l.strip()]
    keys = ordered_keys(cfg)
    assert len(keys) == len(entries), f'key count {len(keys)} != dump {len(entries)}'
    W = {}
    for key, (idx, dims) in zip(keys, entries):
        data = np.fromfile(f'{DUMP}/{idx:04d}.bin', dtype=np.float32)
        assert data.size == math.prod(dims), f'{key}: {data.size} vs {dims}'
        W[key] = torch.from_numpy(data.reshape(dims)).clone()
    root = {}
    for k, v in W.items():
        parts = k.split('.')
        d = root
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return root


def main():
    torch.manual_seed(0)
    W = load_weights(CFG)
    ids = np.fromfile(f'{DUMP}/ids.bin', dtype=np.int32)
    ref = np.fromfile(f'{DUMP}/logits.bin', dtype=np.float32).reshape(len(ids), CFG['V'])
    with torch.no_grad():
        out = forward(torch.from_numpy(ids.astype(np.int64)), W, CFG).numpy()
    diff = np.abs(out - ref)
    md = float(diff.max())
    print(f'logits shape: {out.shape}')
    print(f'max|delta| = {md:.3e}   mean|delta| = {float(diff.mean()):.3e}')
    print(f'wick logits[0,:4] = {ref[0,:4]}')
    print(f'torch logits[0,:4] = {out[0,:4]}')
    if md < 1e-3:
        print('PASS: Wick <-> PyTorch Qwen4 parity < 1e-3')
        return 0
    print('FAIL: parity exceeded 1e-3')
    return 1


if __name__ == '__main__':
    sys.exit(main())
