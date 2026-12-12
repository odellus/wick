#!/usr/bin/env bash
# Fetch inkspren's GPL-3.0 kernel sources (NOT vendored) at the pinned PR#2 merge
# SHA, patch ONLY the model-dimension constants to Qwen4-35B blk.8 shapes, build
# and run the standalone integer-WMMA Q4_K MoE probe on gfx1151. See BENCH §25.
set -euo
cd "$(dirname "$0")"
SHA=0c3db63e970b2f0d826321eae82ce354699badb8
BASE="https://raw.githubusercontent.com/orual/inkspren/$SHA/crates/inkspren-gpu/src/kernels"
for f in gpu_compat.h decode_common.h routed_gu_layout.h routed_q8.h \
         routed_q4_layout.h routed_q4_scratch.h routed_q4.hip; do
    [ -f "$f" ] || curl -sf "$BASE/$f" -o "$f"
done
# Qwen4-35B-A3B: K(H)=2048, FF(I)=512, NEXP=256 (inkspren: 2304/1152/128)
sed -i 's/constexpr int E = 2304,/constexpr int E = 2048,/' decode_common.h
sed -i 's/NEXP = 128, TOPK = 8, FF = 1152;/NEXP = 256, TOPK = 8, FF = 512;/' decode_common.h
PY=${PY:-$HOME/src/pytorch-test/.venv/bin/python}
"$PY" prep.py
HIPCC=${HIPCC:-/opt/rocm-7.1.1/bin/hipcc}
"$HIPCC" --offload-arch=gfx1151 -mno-wavefrontsize64 -std=c++17 -O3 \
    -ffp-contract=fast q4_wmma_probe.hip -o q4_wmma_probe
# System ROCm 7.1.1 libhsa segfaults at gfx1151 queue creation (VGPR-size
# mismatch); ZML's patched ROCm runtime works. See BENCH §25.
S=${ZML_ROCM_LIB:-$HOME/src/wick/zml/bazel-bin/external/+rocm_packages+libzml_rocm/sandbox/lib}
LD_LIBRARY_PATH="$S" ./q4_wmma_probe "${1:-1024}" "${2:-512}" "${3:-20}"
"$PY" ref.py "${1:-1024}"
