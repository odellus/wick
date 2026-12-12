// Standalone harness: inkspren routed_q4 integer-WMMA MoE kernel (PR#2 merge
// 0c3db63) on gfx1151 at Qwen4-35B-A3B blk.8 shapes (E=2048 K, FF=512, NEXP=256,
// TOPK=8). Kernel sources verbatim; only decode_common.h model constants patched.
// Workload matches examples/q4k_moe_layer.zig: 256 experts x 32 tokens (T=1024,
// uniform round-robin routing), fused silu(g)*u epilogue (beta=1e6, lbeta=0).
#include "routed_q4.hip"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

static std::vector<char> read_file(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> v(n);
    if (fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p); exit(1); }
    fclose(f);
    return v;
}

int main(int argc, char **argv) {
    const int T      = argc > 1 ? atoi(argv[1]) : 1024;  // tokens
    const int grid_y = argc > 2 ? atoi(argv[2]) : 128;   // persistent tile loop width
    const int iters  = argc > 3 ? atoi(argv[3]) : 20;
    const uint stride  = E + TOPK + TOPK * FF;           // f32 elements per token
    const uint x_off = 0, sel_off = E, act_off = E + TOPK;
    const uint gu_row_bytes = (E / 256) * 144;
    const uint gu_expert_bytes = 2 * FF * gu_row_bytes;

    fprintf(stderr, "[cp] start T=%d\n", T);
    auto wbytes = read_file("/tmp/inkq4/gu_blk8.q4k");
    fprintf(stderr, "[cp] weights read %zu\n", wbytes.size());
    if (wbytes.size() != (size_t)NEXP * gu_expert_bytes) {
        fprintf(stderr, "weight size %zu != %u\n", wbytes.size(), NEXP * gu_expert_bytes);
        return 1;
    }
    auto xbytes = read_file("/tmp/inkq4/x.f32");
    fprintf(stderr, "[cp] x read\n");
    if (xbytes.size() < (size_t)T * E * 4) { fprintf(stderr, "x too small\n"); return 1; }
    const float *x = reinterpret_cast<const float *>(xbytes.data());

    // Host arena: token t lives at (T-1-t)*stride (inkspren descending layout).
    std::vector<float> arena((size_t)T * stride, 0.f);
    for (int t = 0; t < T; ++t) {
        float *a = arena.data() + (size_t)(T - 1 - t) * stride;
        memcpy(a + x_off, x + (size_t)t * E, E * 4);
        for (int s = 0; s < TOPK; ++s)
            a[sel_off + s] = float((t * TOPK + s) % NEXP);  // uniform: 32/expert at T=1024
    }

    fprintf(stderr, "[cp] arena filled\n");
    uchar *d_w; float *d_a; uint *d_s;
    HIP_CHECK(hipMalloc(&d_w, wbytes.size()));
    HIP_CHECK(hipMalloc(&d_a, arena.size() * 4));
    const size_t scratch_words = 2 + 2 * (size_t)T * TOPK + 3 * (size_t)T + (size_t)T * (E / 32) * 10 + 64;
    HIP_CHECK(hipMalloc(&d_s, scratch_words * 4));
    fprintf(stderr, "[cp] mallocs done\n");
    HIP_CHECK(hipMemcpy(d_w, wbytes.data(), wbytes.size(), hipMemcpyHostToDevice));
    fprintf(stderr, "[cp] w copied\n");
    HIP_CHECK(hipMemcpy(d_a, arena.data(), arena.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_s, 0, scratch_words * 4));

    MoeBatchArgs batch{};
    batch.moe.sel_off = sel_off; batch.moe.x_off = x_off; batch.moe.act_off = act_off;
    batch.moe.gu_lo = 0; batch.moe.gu_hi = 0;  // gu addr is an OFFSET from the weights arg
    batch.moe.gu_expert_bytes = gu_expert_bytes; batch.moe.gu_row_bytes = gu_row_bytes;
    batch.moe.beta = 1e6f; batch.moe.lbeta = 0.f;  // tanh softcap -> identity: silu(g)*u
    batch.arena_base = (T - 1) * stride; batch.arena_stride = stride; batch.token_count = T;
    HotArgs<MoeBatchArgs> args{};  // hot masks zero -> fallback weight pointer
    args.moe = batch;

    hipEvent_t e0, e1, e2;
    HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1)); HIP_CHECK(hipEventCreate(&e2));

    fprintf(stderr, "[cp] uploads done, launching plan\n");
    k_q4_route_plan<<<1, 256>>>(d_a, batch, d_s);
    HIP_CHECK(hipDeviceSynchronize());
    uint totals[2];
    HIP_CHECK(hipMemcpy(totals, d_s, 8, hipMemcpyDeviceToHost));
    printf("T=%d grid_y=%d tiles=%u sparse=%u scratch=%zuKiB\n",
           T, grid_y, totals[1], totals[0], scratch_words * 4 / 1024);
    if (totals[0] != 0) { fprintf(stderr, "unexpected sparse rows\n"); return 1; }

    fprintf(stderr, "[cp] plan ok tiles=%u\n", totals[1]);
    const dim3 qgrid((E / 32) / 16, T), mgrid(FF / 64, grid_y);
    float ms_q = 0, ms_m = 0;
    for (int it = 0; it < iters + 3; ++it) {
        HIP_CHECK(hipEventRecord(e0));
        if (it == 0) fprintf(stderr, "[cp] quantize launch\n");
        k_q4_route_quantize<<<qgrid, 128>>>(d_a, batch, d_s);
        HIP_CHECK(hipEventRecord(e1));
        if (it == 0) fprintf(stderr, "[cp] matrix launch\n");
        k_q4_route_matrix<<<mgrid, 128>>>(d_w, d_a, args, d_s);
        HIP_CHECK(hipEventRecord(e2));
        HIP_CHECK(hipDeviceSynchronize());
        if (it >= 3) {
            float a, b;
            HIP_CHECK(hipEventElapsedTime(&a, e0, e1));
            HIP_CHECK(hipEventElapsedTime(&b, e1, e2));
            ms_q += a; ms_m += b;
        }
    }
    ms_q /= iters; ms_m /= iters;
    const double uniq_gb = double(NEXP) * gu_expert_bytes / 1e9;
    printf("quantize %.3f ms | matrix %.3f ms | total %.3f ms | uniq-W %.1f MB -> %.1f GB/s (matrix)\n",
           ms_q, ms_m, ms_q + ms_m, uniq_gb * 1e3, uniq_gb / (ms_m / 1e3));

    HIP_CHECK(hipMemcpy(arena.data(), d_a, arena.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> out((size_t)T * TOPK * FF);
    for (int t = 0; t < T; ++t) {
        const float *a = arena.data() + (size_t)(T - 1 - t) * stride + act_off;
        memcpy(out.data() + (size_t)t * TOPK * FF, a, TOPK * FF * 4);
    }
    FILE *f = fopen("/tmp/inkq4/out.f32", "wb");
    fwrite(out.data(), 4, out.size(), f); fclose(f);
    printf("wrote /tmp/inkq4/out.f32 (%zu floats)\n", out.size());
    HIP_CHECK(hipFree(d_w)); HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_s));
    return 0;
}
