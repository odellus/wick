#!/usr/bin/env python3
"""Minimal GGUF inspector: metadata + tensor directory."""
import struct, sys, collections

def rd(f, fmt):
    sz = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(sz))

def rd_str(f):
    (n,) = rd(f, "<Q")
    return f.read(n).decode("utf-8", "replace")

def rd_val(f, t):
    if t == 0: return rd(f, "<B")[0]
    if t == 1: return rd(f, "<b")[0]
    if t == 2: return rd(f, "<H")[0]
    if t == 3: return rd(f, "<h")[0]
    if t == 4: return rd(f, "<I")[0]
    if t == 5: return rd(f, "<i")[0]
    if t == 6: return rd(f, "<f")[0]
    if t == 7: return rd(f, "<?")[0]
    if t == 8: return rd_str(f)
    if t == 9:
        (et, n) = rd(f, "<IQ")
        vals = [rd_val(f, et) for _ in range(n)]
        return vals[:8] + (["...(%d)" % n] if n > 8 else [])
    if t == 10: return rd(f, "<Q")[0]
    if t == 11: return rd(f, "<q")[0]
    if t == 12: return rd(f, "<d")[0]
    raise ValueError(t)

path = sys.argv[1]
with open(path, "rb") as f:
    magic, ver, nten, nkv = rd(f, "<IIQQ")
    print(f"magic={magic:#x} ver={ver} tensors={nten} kv={nkv}")
    meta = {}
    for i in range(nkv):
        k = rd_str(f); (t,) = rd(f, "<I")
        v = rd_val(f, t)
        meta[k] = v
    for k, v in meta.items():
        if isinstance(v, list) and len(v) > 8: v = v[:8] + ["..."]
        print(f"  {k} = {v}")
    types = collections.Counter()
    infos = []
    for _ in range(nten):
        name = rd_str(f); (nd,) = rd(f, "<I")
        dims = rd(f, f"<{nd}Q"); (tt,) = rd(f, "<I"); (off,) = rd(f, "<Q")
        types[tt] += 1
        infos.append((name, dims, tt, off))
    print("type counts:", dict(types))
    for name, dims, tt, off in infos:
        print(f"  {name}  dims={dims} type={tt} off={off}")
