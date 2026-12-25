// =============================================================================
// grad_check.cu — Numeric gradient / reduction correctness harness
//
// Opt-in target. Not part of the default build:
//     cmake --build build --target grad_check && ./build/grad_check
//
// Motivation: two real bugs shipped for ~37k training steps and were invisible
// because the reported loss stayed accurate (the cross-entropy kernels use
// their own correct reduction, so only RMSNorm was affected):
//
//   1. block_reduce_sum used `s > 32`, leaving 64 live partials while the
//      warp-shuffle stage only folded shared[0..31]. Half of every reduction
//      was discarded -> RMSNorm summed 384 of 768 dims but divided by D.
//      Caught here by REDUCER all-ones (exact).
//
//   2. RMSNorm backward applied gamma *outside* the mean-subtraction. Only
//      equivalent when gamma is uniform, so the test below deliberately uses
//      a NON-UNIFORM gamma. A uniform gamma hides this bug entirely.
//
// Tolerances: the project builds with -use_fast_math and all kernel I/O is
// FP16, so exact equality is not meaningful for the finite-difference tests.
// We require cosine similarity > 0.99 and relative L2 error < 0.02. The
// reducer test uses integral values and is checked exactly.
// =============================================================================
#include "cuda_kernels.cuh"
#include "cuda_context.h"
#include "cuda_allocator.h"
#include "cuda_tensor.h"
#include "cuda_ops.h"
#include "ce_embed_kernels.cuh"
#include "transformer/adamw_cuda.cuh"
#include "transformer/train_step.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <random>
#include <string>

// ─── Small helpers ─────────────────────────────────────────────────────────
static int g_failures = 0;

#define CUDA_OK(expr)                                                          \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            printf("  [CUDA ERROR] %s -> %s\n", #expr, cudaGetErrorString(_e)); \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static float* dev_f32(const std::vector<float>& h) {
    float* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(float));
    cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

static __half* dev_f16(const std::vector<float>& h) {
    std::vector<__half> tmp(h.size());
    for (size_t i = 0; i < h.size(); i++) tmp[i] = __float2half(h[i]);
    __half* d = nullptr;
    cudaMalloc(&d, tmp.size() * sizeof(__half));
    cudaMemcpy(d, tmp.data(), tmp.size() * sizeof(__half), cudaMemcpyHostToDevice);
    return d;
}

static __half* dev_f16_empty(size_t n) {
    __half* d = nullptr;
    cudaMalloc(&d, n * sizeof(__half));
    cudaMemset(d, 0, n * sizeof(__half));
    return d;
}

static std::vector<float> host_f16(const __half* d, size_t n) {
    std::vector<__half> tmp(n);
    cudaMemcpy(tmp.data(), d, n * sizeof(__half), cudaMemcpyDeviceToHost);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; i++) out[i] = __half2float(tmp[i]);
    return out;
}

// Compare against a reference: cosine similarity + relative L2 error.
static void check_vec(const char* name,
                      const std::vector<float>& got,
                      const std::vector<float>& ref,
                      double cos_min = 0.99, double rel_max = 0.02) {
    double dot = 0, na = 0, nb = 0, diff = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        dot  += (double)got[i] * ref[i];
        na   += (double)got[i] * got[i];
        nb   += (double)ref[i] * ref[i];
        diff += (double)(got[i] - ref[i]) * (got[i] - ref[i]);
    }
    double cos = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    double rel = (nb > 0) ? std::sqrt(diff) / std::sqrt(nb) : std::sqrt(diff);
    bool ok = (cos > cos_min) && (rel < rel_max);
    printf("  %-34s cos=%.6f relerr=%.5f  %s\n",
           name, cos, rel, ok ? "PASS" : "*** FAIL ***");
    if (!ok) g_failures++;
}

// =============================================================================
// TEST 1 — block_reduce_sum via RMSNorm forward, all-ones input (EXACT)
//
// With x[i] = 1 and gamma[i] = 1:  mean(x^2) = 1  ->  rsqrt = 1/sqrt(1+eps).
// If the reducer drops partials, mean(x^2) < 1 and rsqrt grows. Recovering
// the summed element count is exact:  n_summed = D / rsqrt^2  (eps ~ 0).
//
// The historical bug reported 384 of 768. This runs across several D values
// and both call-site-relevant shapes.
// =============================================================================
static void test_reducer_exact() {
    printf("[TEST 1] block_reduce_sum — all-ones exactness (RMSNorm fwd)\n");
    const float eps = 0.0f;
    const int Ds[] = {64, 128, 256, 512, 768, 1024, 3072};

    for (int D : Ds) {
        const int rows = 4;
        std::vector<float> x(rows * D, 1.0f), gamma(D, 1.0f);
        __half* d_x = dev_f16(x);
        __half* d_g = dev_f16(gamma);
        __half* d_y = dev_f16_empty(rows * D);
        __half* d_rs = dev_f16_empty(rows);
        __half* d_nm = dev_f16_empty(rows * D);

        rms_norm_fused_kernel_forward(d_x, d_g, d_y, d_rs, d_nm,
                                      rows, 1, D, eps, 0);
        CUDA_OK(cudaDeviceSynchronize());

        auto rs = host_f16(d_rs, rows);
        // n_summed = D * mean(x^2) = D / rsqrt^2
        double n_summed = (double)D / ((double)rs[0] * rs[0]);
        long   rounded  = std::lround(n_summed);
        bool ok = (rounded == D);
        printf("    D=%-5d summed %4ld / %-5d dims   rsqrt=%.5f  %s\n",
               D, rounded, D, rs[0], ok ? "PASS" : "*** FAIL ***");
        if (!ok) g_failures++;

        cudaFree(d_x); cudaFree(d_g); cudaFree(d_y);
        cudaFree(d_rs); cudaFree(d_nm);
    }
}

// =============================================================================
// TEST 2 — RMSNorm backward vs finite differences, NON-UNIFORM gamma
//
// Two properties are required for this test to actually catch bug #2
// (gamma applied outside the mean-subtraction):
//
//   a) gamma must be NON-UNIFORM. With uniform gamma the two formulations are
//      algebraically identical.
//
//   b) dy must be CORRELATED with the normalized activation. The erroneous
//      term is rank-1 along `normed` and scales with mean(dy*gamma*normed).
//      For i.i.d. random dy that mean concentrates at 0 as D grows (measured
//      relerr at D=768 is only ~0.015 — under the 0.02 threshold, i.e. the
//      bug would PASS). Real backprop dy is strongly correlated with the
//      activation, where the same variant shows ~0.34 relerr. We therefore
//      inject an explicit component along `normed`.
//
// Finite differences are evaluated in FP64 on the host against the same
// mathematical forward the kernel implements.
// =============================================================================
static std::vector<double> rmsnorm_fwd_host(const std::vector<double>& x,
                                            const std::vector<double>& g,
                                            int D, double eps) {
    double ss = 0;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    double r = 1.0 / std::sqrt(ss / D + eps);
    std::vector<double> y(D);
    for (int i = 0; i < D; i++) y[i] = x[i] * r * g[i];
    return y;
}

static void test_rmsnorm_backward() {
    printf("[TEST 2] RMSNorm backward vs finite differences (non-uniform gamma)\n");
    const int D = 768;
    const double eps = 1e-5;
    std::mt19937 rng(1234);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.6, 3.2);   // non-uniform gamma

    std::vector<double> x(D), g(D), dy(D);
    for (int i = 0; i < D; i++) {
        x[i]  = nrm(rng);
        g[i]  = uni(rng);
    }
    // dy must correlate with `normed` — see (b) in the comment above.
    {
        double ss0 = 0;
        for (int i = 0; i < D; i++) ss0 += x[i] * x[i];
        double r0 = 1.0 / std::sqrt(ss0 / D + eps);
        for (int i = 0; i < D; i++)
            dy[i] = 0.05 * nrm(rng) + 0.05 * (x[i] * r0);
    }

    // ── Host finite-difference reference for dx ──
    std::vector<double> dx_ref(D);
    const double h = 1e-5;
    for (int i = 0; i < D; i++) {
        std::vector<double> xp = x, xm = x;
        xp[i] += h; xm[i] -= h;
        auto yp = rmsnorm_fwd_host(xp, g, D, eps);
        auto ym = rmsnorm_fwd_host(xm, g, D, eps);
        double acc = 0;
        for (int j = 0; j < D; j++) acc += (yp[j] - ym[j]) / (2 * h) * dy[j];
        dx_ref[i] = acc;
    }
    // dgamma reference: dy * normed
    double ss = 0;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    double r = 1.0 / std::sqrt(ss / D + eps);
    std::vector<double> dgamma_ref(D);
    for (int i = 0; i < D; i++) dgamma_ref[i] = dy[i] * (x[i] * r);

    // ── Run the real kernels ──
    std::vector<float> xf(D), gf(D), dyf(D);
    for (int i = 0; i < D; i++) { xf[i] = (float)x[i]; gf[i] = (float)g[i]; dyf[i] = (float)dy[i]; }

    __half* d_x  = dev_f16(xf);
    __half* d_g  = dev_f16(gf);
    __half* d_dy = dev_f16(dyf);
    __half* d_y  = dev_f16_empty(D);
    __half* d_rs = dev_f16_empty(1);
    __half* d_nm = dev_f16_empty(D);

    rms_norm_fused_kernel_forward(d_x, d_g, d_y, d_rs, d_nm, 1, 1, D, (float)eps, 0);
    CUDA_OK(cudaDeviceSynchronize());

    __half* d_dx = dev_f16_empty(D);
    __half* d_dg = dev_f16_empty(D);
    rms_norm_fused_kernel_backward(d_dy, d_g, d_rs, d_nm, d_dx, d_dg,
                                   1, 1, D, (float)eps, 0);
    CUDA_OK(cudaDeviceSynchronize());

    auto dx_got = host_f16(d_dx, D);
    auto dg_got = host_f16(d_dg, D);

    std::vector<float> dx_r(D), dg_r(D);
    for (int i = 0; i < D; i++) { dx_r[i] = (float)dx_ref[i]; dg_r[i] = (float)dgamma_ref[i]; }

    check_vec("dx   vs finite-difference", dx_got, dx_r);
    check_vec("dgamma vs analytic",        dg_got, dg_r);

    // Explicit guard against the historical bug: gamma applied outside the
    // mean-subtraction. Report how that variant would score, so a regression
    // is obvious rather than silent.
    {
        double mean_dyn = 0;
        for (int i = 0; i < D; i++) mean_dyn += dy[i] * (x[i] * r);
        mean_dyn /= D;
        std::vector<float> buggy(D);
        for (int i = 0; i < D; i++)
            buggy[i] = (float)(r * (dy[i] - (x[i] * r) * mean_dyn) * g[i]);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < D; i++) {
            dot += (double)buggy[i] * dx_r[i];
            na  += (double)buggy[i] * buggy[i];
            nb  += (double)dx_r[i]  * dx_r[i];
        }
        printf("    (reference: gamma-outside variant would score cos=%.6f)\n",
               dot / (std::sqrt(na) * std::sqrt(nb)));
    }

    cudaFree(d_x); cudaFree(d_g); cudaFree(d_dy); cudaFree(d_y);
    cudaFree(d_rs); cudaFree(d_nm); cudaFree(d_dx); cudaFree(d_dg);
}

// =============================================================================
// TEST 3 — SwiGLU backward vs finite differences
// Convention in this codebase: y = gate * silu(up)   (see train_step.cuh)
// =============================================================================
static void test_swiglu_backward() {
    printf("[TEST 3] SwiGLU backward vs finite differences\n");
    const int FD = 1024;
    std::mt19937 rng(99);
    std::normal_distribution<double> nrm(0.0, 1.0);

    std::vector<double> gate(FD), up(FD), dy(FD);
    for (int i = 0; i < FD; i++) {
        gate[i] = nrm(rng);
        up[i]   = nrm(rng);
        dy[i]   = nrm(rng) * 0.1;
    }
    auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };

    // Elementwise -> analytic reference is exact and cheap.
    std::vector<float> dgate_ref(FD), dup_ref(FD);
    for (int i = 0; i < FD; i++) {
        double s   = 1.0 / (1.0 + std::exp(-up[i]));
        double sl  = up[i] * s;
        double dsl = s * (1.0 + up[i] * (1.0 - s));      // d/du [u*sigmoid(u)]
        dgate_ref[i] = (float)(dy[i] * sl);
        dup_ref[i]   = (float)(dy[i] * gate[i] * dsl);
    }

    std::vector<float> gf(FD), uf(FD), dyf(FD);
    for (int i = 0; i < FD; i++) { gf[i]=(float)gate[i]; uf[i]=(float)up[i]; dyf[i]=(float)dy[i]; }

    __half* d_gate = dev_f16(gf);
    __half* d_up   = dev_f16(uf);
    __half* d_dy   = dev_f16(dyf);
    __half* d_y    = dev_f16_empty(FD);
    __half* d_silu = dev_f16_empty(FD);

    swiglu_fused_forward(d_gate, d_up, d_y, d_silu, 1, 1, FD, 0);
    CUDA_OK(cudaDeviceSynchronize());

    // Sanity: forward must equal gate * silu(up)
    {
        auto y = host_f16(d_y, FD);
        std::vector<float> yref(FD);
        for (int i = 0; i < FD; i++) yref[i] = (float)(gate[i] * silu(up[i]));
        check_vec("forward y = gate*silu(up)", y, yref);
    }

    __half* d_dgate = dev_f16_empty(FD);
    __half* d_dup   = dev_f16_empty(FD);
    swiglu_fused_backward(d_dy, d_gate, d_up, d_silu, d_dgate, d_dup, 1, 1, FD, 0);
    CUDA_OK(cudaDeviceSynchronize());

    check_vec("dgate vs analytic", host_f16(d_dgate, FD), dgate_ref);
    check_vec("dup   vs analytic", host_f16(d_dup,   FD), dup_ref);

    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_dy); cudaFree(d_y);
    cudaFree(d_silu); cudaFree(d_dgate); cudaFree(d_dup);
}

// =============================================================================
// TEST 4 — RoPE backward is the transpose of the forward rotation
//
// RoPE forward is an orthogonal rotation R. Backward must apply R^T, so
// backward(forward(v)) == v for any v. This is a strong, tolerance-free
// structural property that catches sign/pairing mistakes.
// =============================================================================
static void test_rope_transpose() {
    printf("[TEST 4] RoPE backward == transpose of forward (round-trip)\n");
    const int B = 2, S = 8, H = 4, DH = 64;
    const int n = B * S * H * DH;
    const int half = DH / 2;
    const float theta = 500000.0f;

    std::vector<float> cosv(S * half), sinv(S * half);
    for (int p = 0; p < S; p++)
        for (int j = 0; j < half; j++) {
            float freq = 1.0f / std::pow(theta, (2.0f * j) / DH);
            cosv[p * half + j] = std::cos(p * freq);
            sinv[p * half + j] = std::sin(p * freq);
        }

    std::mt19937 rng(7);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    std::vector<float> v(n);
    for (int i = 0; i < n; i++) v[i] = nrm(rng);

    float* d_cos = dev_f32(cosv);
    float* d_sin = dev_f32(sinv);
    __half* d_v  = dev_f16(v);

    rope_fused_forward(d_v, d_cos, d_sin, B, S, H, DH, 0, 0);
    CUDA_OK(cudaDeviceSynchronize());
    rope_fused_backward(d_v, d_cos, d_sin, B, S, H, DH, 0, 0);
    CUDA_OK(cudaDeviceSynchronize());

    check_vec("R^T(R(v)) == v", host_f16(d_v, n), v);

    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_v);
}

// =============================================================================
// TEST 5 — Phase 1: Multi-shape 2-Stage RMSNorm Backward Parity, Determinism,
//          No-FillZero Independence, & Zero Dynamic Allocation
// =============================================================================
static void test_rmsnorm_bwd_phase1_multishape() {
    printf("[TEST 5] Phase 1 — 2-Stage RMSNorm bwd (multi-shape FP64 parity + determinism + 0-alloc)\n");
    cuda::ctx.init(0);

    struct ShapeCase { int B; int S; int D; const char* label; };
    const ShapeCase cases[] = {
        {1,    1, 1280, "[1,1,1280]    single-row fast path"},
        {17,   1, 1280, "[17,1,1280]   prime rows < blocks"},
        {64,   8, 1280, "[64,8,1280]   BS=512  seq=512"},
        {2, 2048, 1280, "[2,2048,1280] BS=4096 seq=2048"},
        {19,   1, 3072, "[19,1,3072]   wide D=3072 (MAX_COLS=16)"},
    };
    const double eps = 1e-6;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.5f, 2.5f);

    for (const auto& tc : cases) {
        const int BS = tc.B * tc.S;
        const int D  = tc.D;
        const size_t N = (size_t)BS * (size_t)D;

        std::vector<float> xf(N), gf(D), dyf(N);
        for (int j = 0; j < D; j++) gf[j] = __half2float(__float2half(uni(rng)));
        for (size_t i = 0; i < N; i++) xf[i] = __half2float(__float2half(nrm(rng)));

        // Correlate dy with normed x so rank-1 gamma-placement bugs cannot hide
        for (int r = 0; r < BS; r++) {
            double ss = 0.0;
            for (int j = 0; j < D; j++) ss += (double)xf[(size_t)r * D + j] * xf[(size_t)r * D + j];
            double inv = 1.0 / std::sqrt(ss / D + eps);
            for (int j = 0; j < D; j++) {
                float raw = 0.08f * nrm(rng) + 0.06f * (float)(xf[(size_t)r * D + j] * inv);
                dyf[(size_t)r * D + j] = __half2float(__float2half(raw));
            }
        }

        // Exact FP64 analytical reference over FP16-quantized inputs
        std::vector<float> dx_ref(N, 0.0f), dg_ref(D, 0.0f);
        std::vector<double> dg_acc64(D, 0.0);
        for (int r = 0; r < BS; r++) {
            double ss = 0.0;
            for (int j = 0; j < D; j++) {
                double xv = (double)xf[(size_t)r * D + j];
                ss += xv * xv;
            }
            double rsqrt = 1.0 / std::sqrt(ss / D + eps);
            double mean_dyn = 0.0;
            for (int j = 0; j < D; j++) {
                double dyv = (double)dyf[(size_t)r * D + j];
                double gv  = (double)gf[j];
                double nv  = (double)xf[(size_t)r * D + j] * rsqrt;
                mean_dyn     += dyv * gv * nv;
                dg_acc64[j]  += dyv * nv;
            }
            mean_dyn /= (double)D;
            for (int j = 0; j < D; j++) {
                double dyv = (double)dyf[(size_t)r * D + j];
                double gv  = (double)gf[j];
                double nv  = (double)xf[(size_t)r * D + j] * rsqrt;
                dx_ref[(size_t)r * D + j] = (float)((dyv * gv - nv * mean_dyn) * rsqrt);
            }
        }
        for (int j = 0; j < D; j++) dg_ref[j] = (float)dg_acc64[j];

        __half* d_x  = dev_f16(xf);
        __half* d_g  = dev_f16(gf);
        __half* d_dy = dev_f16(dyf);
        __half* d_y  = dev_f16_empty(N);
        __half* d_rs = dev_f16_empty(BS);
        __half* d_nm = dev_f16_empty(N);

        // Deliberately poison dx and dgamma with non-zero garbage (-77.0) to verify
        // rms_norm_backward does NOT depend on prior fill_zero!
        std::vector<float> poison_dx(N, -77.0f), poison_dg(D, -77.0f);
        __half* d_dx = dev_f16(poison_dx);
        __half* d_dg = dev_f16(poison_dg);

        rms_norm_fused_kernel_forward(d_x, d_g, d_y, d_rs, d_nm,
                                      tc.B, tc.S, D, (float)eps, cuda::ctx.compute_stream);
        rms_norm_fused_kernel_backward(d_dy, d_g, d_rs, d_nm, d_dx, d_dg,
                                       tc.B, tc.S, D, (float)eps, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        auto dx_got = host_f16(d_dx, N);
        auto dg_got = host_f16(d_dg, D);

        std::string dx_lbl = std::string("dx ") + tc.label;
        std::string dg_lbl = std::string("dg ") + tc.label;
        check_vec(dx_lbl.c_str(), dx_got, dx_ref, 0.9999, 0.006);
        check_vec(dg_lbl.c_str(), dg_got, dg_ref, 0.9999, 0.006);

        // On BS=4096, D=1280: also verify bitwise determinism & zero scratch reallocation
        if (BS == 4096 && D == 1280) {
            std::vector<__half> raw_dx1(N), raw_dg1(D), raw_dx2(N), raw_dg2(D);
            cudaMemcpy(raw_dx1.data(), d_dx, N * sizeof(__half), cudaMemcpyDeviceToHost);
            cudaMemcpy(raw_dg1.data(), d_dg, D * sizeof(__half), cudaMemcpyDeviceToHost);

            float* scratch_before = cuda::ctx.rmsnorm_bwd_scratch;
            size_t cap_before     = cuda::ctx.rmsnorm_bwd_scratch_floats;
            for (int rep = 0; rep < 20; rep++) {
                rms_norm_fused_kernel_backward(d_dy, d_g, d_rs, d_nm, d_dx, d_dg,
                                               tc.B, tc.S, D, (float)eps, cuda::ctx.compute_stream);
            }
            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
            cudaMemcpy(raw_dx2.data(), d_dx, N * sizeof(__half), cudaMemcpyDeviceToHost);
            cudaMemcpy(raw_dg2.data(), d_dg, D * sizeof(__half), cudaMemcpyDeviceToHost);

            bool bit_exact = (std::memcmp(raw_dx1.data(), raw_dx2.data(), N * sizeof(__half)) == 0) &&
                             (std::memcmp(raw_dg1.data(), raw_dg2.data(), D * sizeof(__half)) == 0);
            bool zero_alloc = (cuda::ctx.rmsnorm_bwd_scratch == scratch_before) &&
                              (cuda::ctx.rmsnorm_bwd_scratch_floats == cap_before);
            printf("  %-34s %s\n", "bitwise determinism (20x BS=4096)", bit_exact ? "PASS" : "*** FAIL ***");
            printf("  %-34s %s\n", "zero dynamic alloc (workspace)",    zero_alloc ? "PASS" : "*** FAIL ***");
            if (!bit_exact)  g_failures++;
            if (!zero_alloc) g_failures++;
        }

        cudaFree(d_x); cudaFree(d_g); cudaFree(d_dy); cudaFree(d_y);
        cudaFree(d_rs); cudaFree(d_nm); cudaFree(d_dx); cudaFree(d_dg);
    }
}

// =============================================================================
// TEST 6 — Phase 1: ArenaScope Lifecycle + Persistent matmul_into TensorOp Parity
// =============================================================================
static void test_arena_scope_and_matmul_into() {
    printf("[TEST 6] Phase 1 — ArenaScope mark/rewind + persistent matmul_into TensorOp\n");
    cuda::ctx.init(0);

    // 1. Allocate persistent weight-grad buffer BEFORE arena init (must stay from_pool=false)
    const int M = 128, K = 256, N = 128;
    cuda::CudaTensor persistent_dw({K, N}, cuda::DType::FP16);
    void* orig_dw_ptr = persistent_dw.data;
    bool  orig_pool   = persistent_dw.from_pool;

    // 2. Initialize 32 MiB test arena
    cuda::arena.destroy();
    bool arena_ok = cuda::arena.init(32ULL * 1024 * 1024);
    if (!arena_ok) {
        printf("  [FAIL] arena.init(32 MiB) failed\n");
        g_failures++;
        return;
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> nrm(0.0f, 0.2f);
    std::vector<float> hA(M * K), hB(M * N);
    for (auto& v : hA) v = __half2float(__float2half(nrm(rng)));
    for (auto& v : hB) v = __half2float(__float2half(nrm(rng)));

    // FP64 reference for A^T @ B -> [K, N]
    std::vector<float> ref_dw(K * N, 0.0f);
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int m = 0; m < M; m++)
                acc += (double)hA[m * K + k] * (double)hB[m * N + n];
            ref_dw[k * N + n] = (float)acc;
        }
    }

    size_t peak_step1 = 0;
    bool scope_clean = true;
    for (int step = 0; step < 15; step++) {
        cuda::arena.reset();
        // Outer step tensor below sub-pass scopes
        cuda::CudaTensor outer_tok({64}, cuda::DType::I32);
        size_t base_mark = cuda::arena.mark();

        for (int sub = 0; sub < 4; sub++) {
            cuda::ArenaScope scope;
            cuda::CudaTensor A({M, K}, cuda::DType::FP16);
            cuda::CudaTensor B({M, N}, cuda::DType::FP16);
            std::vector<__half> hA16(M * K), hB16(M * N);
            for (int i = 0; i < M * K; i++) hA16[i] = __float2half(hA[i]);
            for (int i = 0; i < M * N; i++) hB16[i] = __float2half(hB[i]);
            cuda::ctx.copy_h2d_async(A.data, hA16.data(), A.nbytes);
            cuda::ctx.copy_h2d_async(B.data, hB16.data(), B.nbytes);

            if (!A.from_pool || !B.from_pool) scope_clean = false;
            cuda::matmul_into(persistent_dw, A, B, true, false, 0.0f);
        }

        if (cuda::arena.used() != base_mark) scope_clean = false;
        if (step == 0) peak_step1 = cuda::arena.peak_used();
        else if (cuda::arena.peak_used() != peak_step1) scope_clean = false;
    }
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    bool ptr_preserved = (persistent_dw.data == orig_dw_ptr) &&
                         (!orig_pool) && (!persistent_dw.from_pool);
    bool ws_ready      = (cuda::ctx.cublas_workspace != nullptr) &&
                         (cuda::ctx.cublas_workspace_bytes >= (8ULL << 20));

    printf("  %-34s %s\n", "cuBLAS TensorOp workspace active",  ws_ready      ? "PASS" : "*** FAIL ***");
    printf("  %-34s %s\n", "persistent grad ptr preserved",     ptr_preserved ? "PASS" : "*** FAIL ***");
    printf("  %-34s %s\n", "ArenaScope zero-leak (15x4 sub)",   scope_clean   ? "PASS" : "*** FAIL ***");
    if (!ws_ready)      g_failures++;
    if (!ptr_preserved) g_failures++;
    if (!scope_clean)   g_failures++;

    auto got_dw = host_f16((const __half*)persistent_dw.data, K * N);
    check_vec("matmul_into A^T@B vs FP64", got_dw, ref_dw, 0.9999, 0.005);

    cuda::arena.destroy();
}

// =============================================================================
// TEST 7 — Phase 1: Async Pinned H2D Ring (24x wraparound) + Async D2H Loss Staging
// =============================================================================
static void test_pinned_async_h2d_d2h_staging() {
    printf("[TEST 7] Phase 1 — Pinned H2D 8-slot ring wraparound & async D2H loss staging\n");
    cuda::ctx.init(0);

    bool ring_ok = true;
    const int BS = 4096;
    // 24 consecutive uploads wrap the 8-slot H2D ring 3 full times without manual sync
    std::vector<cuda::CudaTensor> uploaded;
    std::vector<std::vector<float>> expected(24, std::vector<float>(BS));
    uploaded.reserve(24);

    for (int k = 0; k < 24; k++) {
        for (int i = 0; i < BS; i++) expected[k][i] = (float)(k * 10000 + i) * 0.25f;
        uploaded.push_back(cuda::CudaTensor::from_host(expected[k].data(), {BS}));
    }

    // Verify async D2H loss staging on the 24th tensor + exact integrity on all 24 tensors
    float* staged = cuda::ctx.stage_loss_d2h_async((const float*)uploaded.back().data, BS);
    if (!staged) {
        ring_ok = false;
    } else {
        cuda::ctx.wait_loss_ready();
        for (int i = 0; i < BS; i++) {
            if (staged[i] != expected.back()[i]) { ring_ok = false; break; }
        }
    }

    for (int k = 0; k < 24 && ring_ok; k++) {
        std::vector<float> got;
        uploaded[k].copy_to_host(got);
        if (got != expected[k]) ring_ok = false;
    }

    printf("  %-34s %s\n", "24x H2D ring + D2H event readback", ring_ok ? "PASS" : "*** FAIL ***");
    if (!ring_ok) g_failures++;
}

// =============================================================================
// TEST 8 — Phase 2: Fused Add + RMSNorm Forward & Backward-Add Bit-Exactness
// =============================================================================
static void test_fused_add_rmsnorm_fwd_bwd() {
    printf("[TEST 8] Phase 2 — Fused Residual+RMSNorm fwd & bwd-add (bit-exact + FP64 parity)\n");
    cuda::ctx.init(0);

    const int Ds[] = {1280, 772}; // 1280 = uint4 fast path, 772 = unaligned scalar path
    const int B = 2, S = 64;
    const float eps = 1e-6f;
    std::mt19937 rng(8080);
    std::normal_distribution<float> nrm(0.0f, 0.8f);
    std::uniform_real_distribution<float> uni(0.5f, 2.2f);

    for (int D : Ds) {
        const size_t N = (size_t)B * S * D;
        std::vector<float> x0(N), sub(N), g(D), dy(N), d_upstream(N);
        for (size_t i = 0; i < N; i++) {
            x0[i]         = __half2float(__float2half(nrm(rng)));
            sub[i]        = __half2float(__float2half(nrm(rng)));
            dy[i]         = __half2float(__float2half(0.1f * nrm(rng)));
            d_upstream[i] = __half2float(__float2half(0.1f * nrm(rng)));
        }
        for (int j = 0; j < D; j++) g[j] = __half2float(__float2half(uni(rng)));

        // Path A: Unfused reference (elementwise_add_fp16 + rms_norm_fwd + rms_norm_bwd + add)
        __half *d_xa = dev_f16(x0), *d_sa = dev_f16(sub), *d_g = dev_f16(g), *d_dy = dev_f16(dy);
        __half *d_ya = dev_f16_empty(N), *d_rsa = dev_f16_empty(B * S), *d_nma = dev_f16_empty(N);
        elementwise_add_fp16(d_xa, d_sa, d_xa, N, cuda::ctx.compute_stream);
        rms_norm_fused_kernel_forward(d_xa, d_g, d_ya, d_rsa, d_nma, B, S, D, eps, cuda::ctx.compute_stream);

        __half *d_dxa_tmp = dev_f16_empty(N), *d_dga = dev_f16_empty(D), *d_dxa = dev_f16(d_upstream);
        rms_norm_fused_kernel_backward(d_dy, d_g, d_rsa, d_nma, d_dxa_tmp, d_dga, B, S, D, eps, cuda::ctx.compute_stream);
        elementwise_add_fp16(d_dxa, d_dxa_tmp, d_dxa, N, cuda::ctx.compute_stream);

        // Path B: Fused Add+RMSNorm forward & Fused RMSNorm Backward-Add
        __half *d_xb = dev_f16(x0), *d_yb = dev_f16_empty(N), *d_rsb = dev_f16_empty(B * S), *d_nmb = dev_f16_empty(N);
        fused_add_rms_norm_kernel_forward(d_xb, d_sa, d_g, d_yb, d_rsb, d_nmb, B, S, D, eps, cuda::ctx.compute_stream);

        __half *d_dxb = dev_f16(d_upstream), *d_dgb = dev_f16_empty(D);
        rms_norm_fused_kernel_backward_add(d_dy, d_g, d_rsb, d_nmb, d_dxb, d_dgb, B, S, D, eps, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<__half> h_xa(N), h_xb(N), h_ya(N), h_yb(N), h_dxa(N), h_dxb(N), h_dga(D), h_dgb(D);
        cudaMemcpy(h_xa.data(),  d_xa,  N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_xb.data(),  d_xb,  N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ya.data(),  d_ya,  N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_yb.data(),  d_yb,  N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dxa.data(), d_dxa, N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dxb.data(), d_dxb, N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dga.data(), d_dga, D * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dgb.data(), d_dgb, D * 2, cudaMemcpyDeviceToHost);

        bool fwd_exact = (std::memcmp(h_xa.data(), h_xb.data(), N * 2) == 0) &&
                         (std::memcmp(h_ya.data(), h_yb.data(), N * 2) == 0);
        bool bwd_exact = (std::memcmp(h_dxa.data(), h_dxb.data(), N * 2) == 0) &&
                         (std::memcmp(h_dga.data(), h_dgb.data(), D * 2) == 0);

        char lbl1[64], lbl2[64];
        std::snprintf(lbl1, sizeof(lbl1), "D=%-4d fused fwd bit-exact", D);
        std::snprintf(lbl2, sizeof(lbl2), "D=%-4d fused bwd-add bit-exact", D);
        printf("  %-34s %s\n", lbl1, fwd_exact ? "PASS" : "*** FAIL ***");
        printf("  %-34s %s\n", lbl2, bwd_exact ? "PASS" : "*** FAIL ***");
        if (!fwd_exact) g_failures++;
        if (!bwd_exact) g_failures++;

        cudaFree(d_xa); cudaFree(d_sa); cudaFree(d_g); cudaFree(d_dy);
        cudaFree(d_ya); cudaFree(d_rsa); cudaFree(d_nma);
        cudaFree(d_dxa_tmp); cudaFree(d_dga); cudaFree(d_dxa);
        cudaFree(d_xb); cudaFree(d_yb); cudaFree(d_rsb); cudaFree(d_nmb);
        cudaFree(d_dxb); cudaFree(d_dgb);
    }
}

// =============================================================================
// TEST 9 — Phase 2: Vectorized Embedding Gather & Scatter-Add (Duplicate Tokens)
// =============================================================================
static void test_vectorized_embedding_gather_and_scatter() {
    printf("[TEST 9] Phase 2 — Vectorized Embedding Gather & Scatter-Add (duplicate + OOB ids)\n");
    cuda::ctx.init(0);

    const int V = 256, D = 1280, B = 8, S = 32, BS = B * S;
    std::mt19937 rng(909);
    std::normal_distribution<float> nrm(0.0f, 0.5f);

    std::vector<float> emb_h((size_t)V * D), dx_h((size_t)BS * D);
    for (auto& v : emb_h) v = __half2float(__float2half(nrm(rng)));
    for (auto& v : dx_h)  v = __half2float(__float2half(nrm(rng)));

    // Include heavy token duplicates (ids in [0..15]) plus out-of-bounds (-3, V+5)
    std::vector<int> ids_h(BS);
    for (int i = 0; i < BS; i++) ids_h[i] = i % 16;
    ids_h[3]  = -3;
    ids_h[19] = V + 5;

    std::vector<float> gather_ref((size_t)BS * D);
    std::vector<float> scatter_ref((size_t)V * D, 0.0f);
    for (int i = 0; i < BS; i++) {
        int gid = (ids_h[i] < 0 || ids_h[i] >= V) ? 0 : ids_h[i];
        for (int d = 0; d < D; d++)
            gather_ref[(size_t)i * D + d] = emb_h[(size_t)gid * D + d];

        if (ids_h[i] >= 0 && ids_h[i] < V) {
            for (int d = 0; d < D; d++)
                scatter_ref[(size_t)ids_h[i] * D + d] += dx_h[(size_t)i * D + d];
        }
    }

    __half* d_emb = dev_f16(emb_h);
    __half* d_dx  = dev_f16(dx_h);
    __half* d_out = dev_f16_empty((size_t)BS * D);
    int* d_ids = nullptr;
    cudaMalloc(&d_ids, BS * sizeof(int));
    cudaMemcpy(d_ids, ids_h.data(), BS * sizeof(int), cudaMemcpyHostToDevice);
    float* d_accum = nullptr;
    cudaMalloc(&d_accum, (size_t)V * D * sizeof(float));
    cudaMemset(d_accum, 0, (size_t)V * D * sizeof(float));

    embedding_gather_forward(d_emb, d_ids, d_out, B, S, D, V, cuda::ctx.compute_stream);
    launch_embed_scatter_add(d_dx, d_ids, d_accum, BS, D, V, cuda::ctx.compute_stream);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    auto got_gather = host_f16(d_out, (size_t)BS * D);
    std::vector<float> got_scatter((size_t)V * D);
    cudaMemcpy(got_scatter.data(), d_accum, (size_t)V * D * sizeof(float), cudaMemcpyDeviceToHost);

    bool gather_exact = (got_gather == gather_ref);
    printf("  %-34s %s\n", "vec8 embedding_gather bit-exact", gather_exact ? "PASS" : "*** FAIL ***");
    if (!gather_exact) g_failures++;
    check_vec("vec8 embed_scatter_add (dups)", got_scatter, scatter_ref, 0.999999, 1e-5);

    cudaFree(d_emb); cudaFree(d_dx); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_accum);
}

// =============================================================================
// TEST 10 — Phase 2: Vectorized RoPE (offset), SwiGLU (tail), & Transpose 0213
// =============================================================================
static void test_vectorized_rope_swiglu_transpose() {
    printf("[TEST 10] Phase 2 — Vectorized RoPE (with offset), SwiGLU (tail), & Transpose 0213\n");
    cuda::ctx.init(0);
    std::mt19937 rng(1010);
    std::normal_distribution<float> nrm(0.0f, 1.0f);

    // 1. RoPE vec8 (DH=64) with non-zero offset=11 vs exact FP64 CPU reference
    {
        const int B = 2, S = 17, H = 20, DH = 64, off = 11, max_pos = S + off + 4;
        const int half_d = DH / 2;
        const size_t N = (size_t)B * S * H * DH;
        std::vector<float> cos_t(max_pos * half_d), sin_t(max_pos * half_d);
        for (int p = 0; p < max_pos; p++) {
            for (int j = 0; j < half_d; j++) {
                float freq = (float)p / std::pow(500000.0f, (2.0f * j) / DH);
                cos_t[p * half_d + j] = std::cos(freq);
                sin_t[p * half_d + j] = std::sin(freq);
            }
        }
        std::vector<float> x0(N), x_ref(N);
        for (size_t i = 0; i < N; i++) x0[i] = __half2float(__float2half(nrm(rng)));
        for (int b = 0; b < B; b++)
            for (int s = 0; s < S; s++)
                for (int h = 0; h < H; h++)
                    for (int j = 0; j < half_d; j++) {
                        size_t base = (((size_t)b * S + s) * H + h) * DH + j * 2;
                        float c = cos_t[(s + off) * half_d + j];
                        float sn = sin_t[(s + off) * half_d + j];
                        x_ref[base]     = __half2float(__float2half(x0[base] * c - x0[base + 1] * sn));
                        x_ref[base + 1] = __half2float(__float2half(x0[base] * sn + x0[base + 1] * c));
                    }

        float *d_cos = dev_f32(cos_t), *d_sin = dev_f32(sin_t);
        __half* d_x = dev_f16(x0);
        rope_fused_forward(d_x, d_cos, d_sin, B, S, H, DH, off, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        auto got_fwd = host_f16(d_x, N);
        check_vec("vec8 RoPE fwd (offset=11) vs ref", got_fwd, x_ref, 0.999999, 1e-5);

        rope_fused_backward(d_x, d_cos, d_sin, B, S, H, DH, off, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        check_vec("vec8 RoPE bwd(fwd(x)) == x", host_f16(d_x, N), x0, 0.9999, 0.003);
        cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_x);
    }

    // 2. SwiGLU vec8 + non-multiple-of-8 tail (FD=1029 -> N=2058, tail=2 elements!)
    {
        const int B = 2, S = 1, FD = 1029, N = B * S * FD;
        std::vector<float> gate(N), up(N), dy(N), y_ref(N), dg_ref(N), du_ref(N);
        for (int i = 0; i < N; i++) {
            gate[i] = __half2float(__float2half(nrm(rng)));
            up[i]   = __half2float(__float2half(nrm(rng)));
            dy[i]   = __half2float(__float2half(0.2f * nrm(rng)));
            double sig = 1.0 / (1.0 + std::exp(-(double)up[i]));
            double sl  = (double)up[i] * sig;
            double dsl = sl + sig * (1.0 - sl);
            y_ref[i]  = (float)((double)gate[i] * sl);
            dg_ref[i] = (float)((double)dy[i] * sl);
            du_ref[i] = (float)((double)dy[i] * (double)gate[i] * dsl);
        }
        __half *dg = dev_f16(gate), *du = dev_f16(up), *ddy = dev_f16(dy);
        __half *dy_out = dev_f16_empty(N), *dsilu = dev_f16_empty(N);
        __half *ddg = dev_f16_empty(N), *ddu = dev_f16_empty(N);
        swiglu_fused_forward(dg, du, dy_out, dsilu, B, S, FD, cuda::ctx.compute_stream);
        swiglu_fused_backward(ddy, dg, du, dsilu, ddg, ddu, B, S, FD, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        check_vec("vec8+tail SwiGLU fwd (N=2058)", host_f16(dy_out, N), y_ref, 0.99999, 0.002);
        check_vec("vec8+tail SwiGLU dgate",        host_f16(ddg, N),    dg_ref, 0.99999, 0.002);
        check_vec("vec8+tail SwiGLU dup",          host_f16(ddu, N),    du_ref, 0.99999, 0.002);
        cudaFree(dg); cudaFree(du); cudaFree(ddy); cudaFree(dy_out); cudaFree(dsilu); cudaFree(ddg); cudaFree(ddu);
    }

    // 3. Transpose 0213 vec8 ([2, 13, 20, 64] -> [2, 20, 13, 64] -> [2, 13, 20, 64])
    {
        const int B = 2, S = 13, H = 20, DH = 64;
        const size_t N = (size_t)B * S * H * DH;
        std::vector<float> src(N), ref_t(N);
        for (size_t i = 0; i < N; i++) src[i] = __half2float(__float2half((float)(i % 1024) * 0.01f));
        for (int b = 0; b < B; b++)
            for (int s = 0; s < S; s++)
                for (int h = 0; h < H; h++)
                    for (int d = 0; d < DH; d++)
                        ref_t[(((size_t)b * H + h) * S + s) * DH + d] =
                            src[(((size_t)b * S + s) * H + h) * DH + d];

        __half *d_a = dev_f16(src), *d_b = dev_f16_empty(N), *d_c = dev_f16_empty(N);
        transpose_0213_fp16(d_a, d_b, B, S, H, DH, cuda::ctx.compute_stream);
        transpose_0213_fp16(d_b, d_c, B, H, S, DH, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        bool t_ok = (host_f16(d_b, N) == ref_t) && (host_f16(d_c, N) == src);
        printf("  %-34s %s\n", "vec8 transpose_0213 exact+inv", t_ok ? "PASS" : "*** FAIL ***");
        if (!t_ok) g_failures++;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }
}

// =============================================================================
// TEST 11 — Phase 2: Multi-Tensor Fused GradNorm + Unscale + Clip + AdamW
//           (Unclipped, Clipped, wd_mult=0 vs 1, & Inf Injection Skip on Tensor #9)
// =============================================================================
static void test_multi_tensor_fused_optimizer() {
    printf("[TEST 11] Phase 2 — Multi-Tensor Fused Optimizer (unscale + clip + wd_mult + Inf skip)\n");
    cuda::ctx.init(0);
    cuda::arena.destroy(); // allocate persistent test tensors outside arena

    const int64_t shapes[][2] = {
        {256, 1280}, {1280, 1280}, {1280, 320}, {1280, 320},
        {1280, 3584}, {3584, 1280}, {1280, 3584}, {1280, 1},
        {1280, 1}, {512, 1280}, {1280, 1}, {131, 1} // #11 has unaligned 131 tail!
    };
    const float wds[] = {1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1};
    const int NT = 12;

    std::mt19937 rng(2027);
    std::normal_distribution<float> wdist(0.0f, 0.05f);
    std::normal_distribution<float> gdist(0.0f, 0.002f);

    std::vector<cuda::CudaTensor> params, master, opt_m, opt_v, grads;
    std::vector<cuda::CudaTensor*> grad_ptrs;
    std::vector<float> wd_mults(wds, wds + NT);

    std::vector<std::vector<float>> ref_mp(NT), ref_m(NT), ref_v(NT), h_grads(NT);

    for (int t = 0; t < NT; t++) {
        std::vector<int64_t> sh = (shapes[t][1] == 1)
            ? std::vector<int64_t>{shapes[t][0]}
            : std::vector<int64_t>{shapes[t][0], shapes[t][1]};
        size_t n = (size_t)(shapes[t][0] * shapes[t][1]);
        ref_mp[t].resize(n);
        ref_m[t].assign(n, 0.0f);
        ref_v[t].assign(n, 0.0f);
        h_grads[t].resize(n);
        std::vector<__half> hp(n), hg(n);
        for (size_t i = 0; i < n; i++) {
            hp[i] = __float2half(wdist(rng));
            ref_mp[t][i] = __half2float(hp[i]);
            // Store scaled gradient (loss_scale = 4096) in FP16
            hg[i] = __float2half(gdist(rng) * 4096.0f);
            h_grads[t][i] = __half2float(hg[i]);
        }
        params.emplace_back(sh, cuda::DType::FP16);
        master.emplace_back(sh, cuda::DType::F32);
        opt_m.emplace_back(sh, cuda::DType::F32);
        opt_v.emplace_back(sh, cuda::DType::F32);
        grads.emplace_back(sh, cuda::DType::FP16);

        cudaMemcpy(params[t].data, hp.data(), n * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(master[t].data, ref_mp[t].data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(opt_m[t].data, 0, n * sizeof(float));
        cudaMemset(opt_v[t].data, 0, n * sizeof(float));
        cudaMemcpy(grads[t].data, hg.data(), n * sizeof(__half), cudaMemcpyHostToDevice);
    }
    for (int t = 0; t < NT; t++) grad_ptrs.push_back(&grads[t]);

    cuda::MultiTensorAdamW mt;
    mt.init(params, master, opt_m, opt_v, grad_ptrs, wd_mults);

    const float lr = 2e-4f, b1 = 0.9f, b2 = 0.95f, eps = 1e-8f, wd = 0.1f;
    const float loss_scale = 4096.0f, clip = 0.5f;

    auto cpu_step = [&](int step_num) {
        double sq = 0.0;
        for (int t = 0; t < NT; t++)
            for (float gv : h_grads[t]) {
                double u = (double)gv / loss_scale;
                sq += u * u;
            }
        float gnorm = (float)std::sqrt(sq);
        float ccoef = (gnorm > clip) ? (clip / (gnorm + 1e-6f)) : 1.0f;
        float eff   = ccoef / loss_scale;
        float ibc1  = 1.0f / (1.0f - std::pow(b1, (float)step_num));
        float ibc2  = 1.0f / (1.0f - std::pow(b2, (float)step_num));
        for (int t = 0; t < NT; t++) {
            float wde = lr * wd * wd_mults[t];
            for (size_t i = 0; i < ref_mp[t].size(); i++) {
                float g = h_grads[t][i] * eff;
                ref_m[t][i] = ref_m[t][i] * b1 + g * (1.0f - b1);
                ref_v[t][i] = ref_v[t][i] * b2 + g * g * (1.0f - b2);
                float mh = ref_m[t][i] * ibc1;
                float vh = ref_v[t][i] * ibc2;
                ref_mp[t][i] = ref_mp[t][i] - lr * mh / (std::sqrt(vh) + eps) - wde * ref_mp[t][i];
            }
        }
        return gnorm;
    };

    // Case 1 & 2: Step 1 (clipped: norm > 0.5) & Step 2 (unclipped: scale grads down 0.05x)
    float ref_gn1 = cpu_step(1);
    mt.launch_grad_norm_and_check(loss_scale, true);
    mt.launch_adamw(lr, b1, b2, eps, wd, 1, loss_scale, clip);
    float got_gn1 = 0.0f; unsigned int nan1 = 0, inf1 = 0;
    mt.wait_and_read_stats(got_gn1, nan1, inf1);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    bool gn1_ok = (nan1 == 0 && inf1 == 0 && ref_gn1 > clip &&
                   std::abs(got_gn1 - ref_gn1) / ref_gn1 < 1e-4f);
    printf("  %-34s got=%.4f ref=%.4f  %s\n", "clipped step grad_norm",
           got_gn1, ref_gn1, gn1_ok ? "PASS" : "*** FAIL ***");
    if (!gn1_ok) g_failures++;

    // Scale gradients down 25x so Step 2 is UNCLIPPED (norm < 0.5)
    for (int t = 0; t < NT; t++) {
        std::vector<__half> hg(h_grads[t].size());
        for (size_t i = 0; i < hg.size(); i++) {
            hg[i] = __float2half(h_grads[t][i] * 0.04f);
            h_grads[t][i] = __half2float(hg[i]);
        }
        cudaMemcpy(grads[t].data, hg.data(), hg.size() * sizeof(__half), cudaMemcpyHostToDevice);
    }
    float ref_gn2 = cpu_step(2);
    mt.launch_grad_norm_and_check(loss_scale, true);
    mt.launch_adamw(lr, b1, b2, eps, wd, 2, loss_scale, clip);
    float got_gn2 = 0.0f; unsigned int nan2 = 0, inf2 = 0;
    mt.wait_and_read_stats(got_gn2, nan2, inf2);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    bool gn2_ok = (nan2 == 0 && inf2 == 0 && ref_gn2 < clip &&
                   std::abs(got_gn2 - ref_gn2) / ref_gn2 < 1e-4f);
    printf("  %-34s got=%.4f ref=%.4f  %s\n", "unclipped step grad_norm",
           got_gn2, ref_gn2, gn2_ok ? "PASS" : "*** FAIL ***");
    if (!gn2_ok) g_failures++;

    // Verify FP32 master weights match CPU reference across decayed, undecayed (wd=0), and tail tensors
    bool master_ok = true;
    double max_mp_err = 0.0;
    for (int t = 0; t < NT; t++) {
        std::vector<float> got_mp;
        master[t].copy_to_host(got_mp);
        for (size_t i = 0; i < got_mp.size(); i++) {
            double e = std::abs((double)got_mp[i] - (double)ref_mp[t][i]);
            if (e > max_mp_err) max_mp_err = e;
            if (e > 5e-6) master_ok = false;
        }
    }
    printf("  %-34s max_err=%.2e  %s\n", "12-tensor master_param parity",
           max_mp_err, master_ok ? "PASS" : "*** FAIL ***");
    if (!master_ok) g_failures++;

    // Case 3: Inject +Inf into tensor #9's gradient and verify GPU-side skip preserves ALL state!
    std::vector<std::vector<__half>> snap_p(NT);
    std::vector<std::vector<float>>  snap_mp(NT), snap_m(NT), snap_v(NT);
    for (int t = 0; t < NT; t++) {
        params[t].copy_to_host(snap_p[t]);
        master[t].copy_to_host(snap_mp[t]);
        opt_m[t].copy_to_host(snap_m[t]);
        opt_v[t].copy_to_host(snap_v[t]);
    }
    __half inf_half = __float2half(INFINITY);
    cudaMemcpy((__half*)grads[9].data + 333, &inf_half, sizeof(__half), cudaMemcpyHostToDevice);

    // Enqueue both kernels back-to-back with NO host sync in between!
    mt.launch_grad_norm_and_check(loss_scale, true);
    mt.launch_adamw(lr, b1, b2, eps, wd, 3, loss_scale, clip);
    float got_gn3 = 0.0f; unsigned int nan3 = 0, inf3 = 0;
    mt.wait_and_read_stats(got_gn3, nan3, inf3);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    bool skip_clean = (inf3 == 1u && nan3 == 0u);
    for (int t = 0; t < NT && skip_clean; t++) {
        std::vector<__half> gp; std::vector<float> gmp, gm, gv;
        params[t].copy_to_host(gp);
        master[t].copy_to_host(gmp);
        opt_m[t].copy_to_host(gm);
        opt_v[t].copy_to_host(gv);
        if (std::memcmp(gp.data(), snap_p[t].data(), gp.size() * sizeof(__half)) != 0 ||
            gmp != snap_mp[t] || gm != snap_m[t] || gv != snap_v[t]) {
            skip_clean = false;
        }
    }
    printf("  %-34s inf=%u  %s\n", "Inf injection GPU auto-skip",
           inf3, skip_clean ? "PASS" : "*** FAIL ***");
    if (!skip_clean) g_failures++;
}

// =============================================================================
// TEST 12 — Phase 3: Vectorized Online-Softmax CE (aligned + tail V, uniform/row
//           grad_scale, forward-only mode, GPU scalar loss sum, & cuda_ops CE fix)
// =============================================================================
static void test_phase3_online_softmax_ce() {
    printf("[TEST 12] Phase 3 — Online-Softmax CE (vec8 + tail V, fused scales, fwd-only, scalar sum)\n");
    cuda::ctx.init(0);

    const int Vs[] = {2048, 1031}; // aligned vec8 + odd tail V
    const int BS   = 29;
    std::mt19937 rng(3012);
    std::uniform_real_distribution<float> logit_dist(-40.0f, 55.0f); // wide dynamic range
    std::uniform_real_distribution<float> rscale_dist(-0.75f, 1.25f);

    for (int V : Vs) {
        std::vector<float> h_logits((size_t)BS * V);
        std::vector<int>   h_targets(BS);
        std::vector<float> h_mask(BS);
        std::vector<float> h_rscale(BS);

        for (size_t i = 0; i < h_logits.size(); i++) {
            h_logits[i] = __half2float(__float2half(logit_dist(rng)));
        }
        for (int r = 0; r < BS; r++) {
            h_targets[r] = (r * 37 + 13) % V;
            h_mask[r]    = (r % 4 == 0) ? 0.0f : ((r % 7 == 0) ? 0.5f : 1.0f);
            h_rscale[r]  = (r % 5 == 0) ? 0.0f : rscale_dist(rng);
        }

        const float grad_scale = 8.5f;

        // Exact FP64 CPU reference
        std::vector<float> ref_losses(BS, 0.0f);
        std::vector<float> ref_dlogits_scaled((size_t)BS * V, 0.0f);
        std::vector<float> ref_dlogits_unit((size_t)BS * V, 0.0f);
        double ref_loss_sum = 0.0;

        for (int r = 0; r < BS; r++) {
            const float* row = h_logits.data() + (size_t)r * V;
            double mval = -1e300;
            for (int j = 0; j < V; j++) mval = std::max(mval, (double)row[j]);
            double sexp = 0.0;
            for (int j = 0; j < V; j++) sexp += std::exp((double)row[j] - mval);

            int tgt = h_targets[r];
            double m = h_mask[r];
            if (m > 0.0) {
                double l = -((double)row[tgt] - mval - std::log(sexp)) * m;
                ref_losses[r] = (float)l;
                ref_loss_sum += l;
            }
            double eff = m * (double)h_rscale[r] * (double)grad_scale;
            for (int j = 0; j < V; j++) {
                double p = std::exp((double)row[j] - mval) / sexp;
                double oh = (j == tgt) ? 1.0 : 0.0;
                ref_dlogits_scaled[(size_t)r * V + j] = __half2float(__float2half((float)((p - oh) * eff)));
                ref_dlogits_unit[(size_t)r * V + j]   = __half2float(__float2half((float)((p - oh) * m)));
            }
        }

        std::vector<__half> h_logits_f16(h_logits.size());
        for (size_t i = 0; i < h_logits.size(); i++) h_logits_f16[i] = __float2half(h_logits[i]);

        cuda::CudaTensor d_logits_in({BS, V}, cuda::DType::FP16);
        cuda::ctx.copy_h2d_async(d_logits_in.data, h_logits_f16.data(), d_logits_in.nbytes);
        cuda::CudaTensor d_targets = cuda::CudaTensor::from_host(h_targets.data(), {BS});
        cuda::CudaTensor d_mask    = cuda::CudaTensor::from_host(h_mask.data(),    {BS});
        cuda::CudaTensor d_rscale  = cuda::CudaTensor::from_host(h_rscale.data(),  {BS});

        // 1. Fused forward + row/scalar-scaled backward + GPU scalar sum
        cuda::CudaTensor d_losses({BS}, cuda::DType::F32);
        cuda::CudaTensor d_loss_sum({1}, cuda::DType::F32);
        d_loss_sum.fill_zero(cuda::ctx.compute_stream);
        cuda::CudaTensor d_dl({BS, V}, cuda::DType::FP16);
        // Pre-poison d_dl so masked/zero-scale rows must be explicitly zeroed
        CUDA_OK(cudaMemsetAsync(d_dl.data, 0x3C, d_dl.nbytes, cuda::ctx.compute_stream));

        launch_ce_fwd_bwd_scaled(
            (const __half*)d_logits_in.data, (const int*)d_targets.data,
            (const float*)d_mask.data, grad_scale, (const float*)d_rscale.data,
            (float*)d_losses.data, (float*)d_loss_sum.data, (__half*)d_dl.data,
            BS, V, cuda::ctx.compute_stream);

        // 2. Forward-only 1-pass mode (d_logits == nullptr)
        cuda::CudaTensor d_losses_fwd({BS}, cuda::DType::F32);
        cuda::CudaTensor d_sum_fwd({1}, cuda::DType::F32);
        d_sum_fwd.fill_zero(cuda::ctx.compute_stream);
        launch_ce_fwd_only(
            (const __half*)d_logits_in.data, (const int*)d_targets.data,
            (const float*)d_mask.data,
            (float*)d_losses_fwd.data, (float*)d_sum_fwd.data,
            BS, V, cuda::ctx.compute_stream);

        // 3. Public cuda_ops cross_entropy_loss & cross_entropy_backward ([1, BS, V])
        cuda::CudaTensor logits_3d = ts::view_as(d_logits_in, {1, BS, V});
        cuda::CudaTensor targets_2d = ts::view_as(d_targets, {1, BS});
        cuda::CudaTensor mask_2d    = ts::view_as(d_mask,    {1, BS});
        cuda::CudaTensor ops_loss   = cuda::cross_entropy_loss(logits_3d, targets_2d, mask_2d);
        cuda::CudaTensor ops_dl({1, BS, V}, cuda::DType::FP16);
        cuda::cross_entropy_backward(logits_3d, targets_2d, mask_2d, ops_dl);

        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<float> got_losses, got_losses_fwd, got_sum, got_sum_fwd, got_ops_sum;
        d_losses.copy_to_host(got_losses);
        d_losses_fwd.copy_to_host(got_losses_fwd);
        d_loss_sum.copy_to_host(got_sum);
        d_sum_fwd.copy_to_host(got_sum_fwd);
        ops_loss.copy_to_host(got_ops_sum);

        auto got_dl     = host_f16((const __half*)d_dl.data, (size_t)BS * V);
        auto got_ops_dl = host_f16((const __half*)ops_dl.data, (size_t)BS * V);

        double denom = std::max(1.0, std::abs(ref_loss_sum));
        bool scalar_ok = (std::abs((double)got_sum[0]     - ref_loss_sum) / denom < 1e-5) &&
                         (std::abs((double)got_sum_fwd[0] - ref_loss_sum) / denom < 1e-5) &&
                         (std::abs((double)got_ops_sum[0] - ref_loss_sum) / denom < 1e-5) &&
                         (got_losses == got_losses_fwd);

        // Verify masked / zero-scale rows in d_dl are exact 0.0f
        bool zero_rows_exact = true;
        for (int r = 0; r < BS && zero_rows_exact; r++) {
            if (h_mask[r] == 0.0f || h_rscale[r] == 0.0f) {
                for (int j = 0; j < V; j++) {
                    if (got_dl[(size_t)r * V + j] != 0.0f) { zero_rows_exact = false; break; }
                }
            }
        }

        char lbl1[64], lbl2[64], lbl3[64];
        std::snprintf(lbl1, sizeof(lbl1), "V=%d scalar/fwd-only/ops loss", V);
        std::snprintf(lbl2, sizeof(lbl2), "V=%d fused scaled d_logits", V);
        std::snprintf(lbl3, sizeof(lbl3), "V=%d cuda_ops ce_backward", V);

        printf("  %-34s sum=%.4f ref=%.4f  %s\n", lbl1, got_sum[0], (float)ref_loss_sum,
               (scalar_ok && zero_rows_exact) ? "PASS" : "*** FAIL ***");
        if (!scalar_ok || !zero_rows_exact) g_failures++;

        check_vec(lbl2, got_dl,     ref_dlogits_scaled, 0.99999, 0.003);
        check_vec(lbl3, got_ops_dl, ref_dlogits_unit,   0.99999, 0.003);
    }
}

// =============================================================================
// TEST 13 — Phase 3: Online-Softmax masked_log_probs & masked_log_probs_batch_into
// =============================================================================
static void test_phase3_masked_log_probs() {
    printf("[TEST 13] Phase 3 — Online-Softmax masked_log_probs & masked_log_probs_batch_into\n");
    cuda::ctx.init(0);

    const int B = 6, S = 19, V = 1543; // exercises unaligned tail + multi-row + fully-masked seq
    const int BS = B * S;
    std::mt19937 rng(3013);
    std::uniform_real_distribution<float> ldist(-30.0f, 45.0f);

    std::vector<__half> h_logits_f16((size_t)BS * V);
    std::vector<float>  h_logits((size_t)BS * V);
    std::vector<int>    h_targets(BS);
    std::vector<float>  h_mask(BS, 0.0f);

    for (size_t i = 0; i < h_logits.size(); i++) {
        h_logits_f16[i] = __float2half(ldist(rng));
        h_logits[i]     = __half2float(h_logits_f16[i]);
    }
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < S; t++) {
            int pos = b * S + t;
            h_targets[pos] = (pos * 53 + 7) % V;
            // Sequence b == 2 is 100% masked out -> must cleanly return 0.0f (no NaN!)
            h_mask[pos] = (b == 2) ? 0.0f : ((t >= 5 && (t % 3 != 0)) ? 1.0f : 0.0f);
        }
    }

    std::vector<float> ref_seq(B, 0.0f);
    double global_sum = 0.0;
    int    global_cnt = 0;
    for (int b = 0; b < B; b++) {
        double bsum = 0.0;
        int    bcnt = 0;
        for (int t = 0; t < S; t++) {
            int pos = b * S + t;
            if (h_mask[pos] <= 0.0f) continue;
            const float* row = h_logits.data() + (size_t)pos * V;
            double mval = -1e300;
            for (int j = 0; j < V; j++) mval = std::max(mval, (double)row[j]);
            double sexp = 0.0;
            for (int j = 0; j < V; j++) sexp += std::exp((double)row[j] - mval);
            double lp = (double)row[h_targets[pos]] - mval - std::log(sexp);
            bsum += lp; bcnt++;
            global_sum += lp; global_cnt++;
        }
        ref_seq[b] = (bcnt > 0) ? (float)(bsum / bcnt) : 0.0f;
    }
    float ref_mean = (global_cnt > 0) ? (float)(global_sum / global_cnt) : 0.0f;

    cuda::CudaTensor d_logits({B, S, V}, cuda::DType::FP16);
    cuda::ctx.copy_h2d_async(d_logits.data, h_logits_f16.data(), d_logits.nbytes);
    cuda::CudaTensor d_targets = cuda::CudaTensor::from_host(h_targets.data(), {B, S});
    cuda::CudaTensor d_mask    = cuda::CudaTensor::from_host(h_mask.data(),    {B, S});

    cuda::CudaTensor d_mean = cuda::masked_log_probs(d_logits, d_targets, d_mask);
    cuda::CudaTensor d_batch({B}, cuda::DType::F32);
    cuda::masked_log_probs_batch_into(d_logits, d_targets, d_mask, B, S, d_batch);

    std::vector<float> got_mean, got_batch;
    d_mean.copy_to_host(got_mean);
    d_batch.copy_to_host(got_batch);

    double max_seq_err = 0.0;
    bool finite_ok = std::isfinite(got_mean[0]);
    for (int b = 0; b < B; b++) {
        if (!std::isfinite(got_batch[b])) finite_ok = false;
        max_seq_err = std::max(max_seq_err, std::abs((double)got_batch[b] - (double)ref_seq[b]));
    }
    double mean_err = std::abs((double)got_mean[0] - (double)ref_mean);
    bool ok = finite_ok && (got_batch[2] == 0.0f) && (mean_err < 1e-4) && (max_seq_err < 1e-4);

    printf("  %-34s mean_err=%.2e seq_err=%.2e  %s\n",
           "masked_log_probs + batch_into", mean_err, max_seq_err, ok ? "PASS" : "*** FAIL ***");
    if (!ok) g_failures++;
}

// =============================================================================
// TEST 14 — Phase 3: matmul_into(beta=1.0f), direct FP32 embed_accum GEMM
//           (anti-FP16-overflow), and matmul_pair_into / matmul_triple_into
// =============================================================================
static void test_phase3_gemm_accum_and_batched() {
    printf("[TEST 14] Phase 3 — matmul_into(beta=1), FP32 embed_accum GEMM, & batched projections\n");
    cuda::ctx.init(0);

    std::mt19937 rng(3014);
    std::normal_distribution<float> nrm(0.0f, 0.25f);

    auto rand_fp16_tensor = [&](int r, int c, float scale, std::vector<float>& h_out) {
        h_out.resize((size_t)r * c);
        std::vector<__half> h16((size_t)r * c);
        for (size_t i = 0; i < h16.size(); i++) {
            h16[i]   = __float2half(nrm(rng) * scale);
            h_out[i] = __half2float(h16[i]);
        }
        cuda::CudaTensor t({r, c}, cuda::DType::FP16);
        cuda::ctx.copy_h2d_async(t.data, h16.data(), t.nbytes);
        return t;
    };

    // 1. 3-way beta=1.0f accumulation: dn1 = dQ @ Wq^T + dK @ Wk^T + dV @ Wv^T
    const int M = 96, D = 128, DKV = 64;
    std::vector<float> hdQ, hdK, hdV, hWq, hWk, hWv;
    auto dQ = rand_fp16_tensor(M, D,   1.0f, hdQ);
    auto dK = rand_fp16_tensor(M, DKV, 1.0f, hdK);
    auto dV = rand_fp16_tensor(M, DKV, 1.0f, hdV);
    auto Wq = rand_fp16_tensor(D, D,   1.0f, hWq);
    auto Wk = rand_fp16_tensor(D, DKV, 1.0f, hWk);
    auto Wv = rand_fp16_tensor(D, DKV, 1.0f, hWv);

    cuda::CudaTensor dn1({M, D}, cuda::DType::FP16);
    cuda::matmul_into(dn1, dQ, Wq, false, true, 0.0f);
    cuda::matmul_into(dn1, dK, Wk, false, true, 1.0f);
    cuda::matmul_into(dn1, dV, Wv, false, true, 1.0f);

    std::vector<float> ref_dn1(M * D, 0.0f);
    for (int m = 0; m < M; m++) {
        for (int d = 0; d < D; d++) {
            double acc = 0.0;
            for (int k = 0; k < D; k++)   acc += (double)hdQ[m * D + k]   * (double)hWq[d * D + k];
            for (int k = 0; k < DKV; k++) acc += (double)hdK[m * DKV + k] * (double)hWk[d * DKV + k];
            for (int k = 0; k < DKV; k++) acc += (double)hdV[m * DKV + k] * (double)hWv[d * DKV + k];
            ref_dn1[m * D + d] = (float)acc;
        }
    }
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
    check_vec("3-way matmul_into(beta=1.0f)", host_f16((const __half*)dn1.data, M * D), ref_dn1, 0.9999, 0.005);

    // 2. Direct FP32 output GEMM (d_logits^T @ x_final -> embed_accum [V, D] F32)
    //    Deliberately sets row 0 dot-product > 80,000 (> FP16 max 65,504): an intermediate
    //    FP16 buffer would overflow to +Inf, whereas direct CUDA_R_32F stays exact!
    const int BS = 64, V = 32;
    std::vector<__half> h_dl(BS * V, __float2half(0.0f)), h_xf(BS * D, __float2half(0.0f));
    for (int i = 0; i < BS; i++) {
        h_dl[i * V + 0] = __float2half(50.0f);
        h_xf[i * D + 0] = __float2half(30.0f); // 64 * 50 * 30 = 96,000.0f (> 65504 FP16 max!)
        h_dl[i * V + 7] = __float2half(-12.5f);
        h_xf[i * D + 3] = __float2half(4.0f);  // 64 * (-12.5) * 4 = -3,200.0f
    }
    cuda::CudaTensor d_dl({BS, V}, cuda::DType::FP16);
    cuda::CudaTensor d_xf({BS, D}, cuda::DType::FP16);
    cuda::ctx.copy_h2d_async(d_dl.data, h_dl.data(), d_dl.nbytes);
    cuda::ctx.copy_h2d_async(d_xf.data, h_xf.data(), d_xf.nbytes);

    cuda::CudaTensor embed_accum({V, D}, cuda::DType::F32);
    void* orig_accum_ptr = embed_accum.data;
    cuda::matmul_into(embed_accum, d_dl, d_xf, true, false, 0.0f);
    std::vector<float> got_accum;
    embed_accum.copy_to_host(got_accum);

    bool f32_gemm_ok = (embed_accum.dtype == cuda::DType::F32) &&
                       (embed_accum.data == orig_accum_ptr) &&
                       std::isfinite(got_accum[0]) &&
                       (std::abs(got_accum[0 * D + 0] - 96000.0f) < 1.0f) &&
                       (std::abs(got_accum[7 * D + 3] - (-3200.0f)) < 0.5f);
    printf("  %-34s v[0,0]=%.1f (FP16-safe)  %s\n",
           "FP16xFP16->F32 embed_accum GEMM", got_accum[0], f32_gemm_ok ? "PASS" : "*** FAIL ***");
    if (!f32_gemm_ok) g_failures++;

    // 3. matmul_pair_into & matmul_triple_into (batched pointer ring parity)
    std::vector<float> hX, hB0, hB1, hB2;
    auto X  = rand_fp16_tensor(64, 128, 1.0f, hX);
    auto B0 = rand_fp16_tensor(128, 64, 1.0f, hB0);
    auto B1 = rand_fp16_tensor(128, 64, 1.0f, hB1);
    auto B2 = rand_fp16_tensor(128, 64, 1.0f, hB2);

    cuda::CudaTensor P0, P1, T0, T1, T2;
    cuda::matmul_pair_into(P0, P1, X, X, B0, B1, false, false, 0.0f);
    cuda::matmul_triple_into(T0, T1, T2, X, X, X, B0, B1, B2, false, false, 0.0f);

    auto R0 = cuda::matmul(X, B0);
    auto R1 = cuda::matmul(X, B1);
    auto R2 = cuda::matmul(X, B2);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    check_vec("matmul_pair_into vs single",   host_f16((const __half*)P1.data, 64 * 64),
              host_f16((const __half*)R1.data, 64 * 64), 0.999999, 0.001);
    check_vec("matmul_triple_into vs single", host_f16((const __half*)T2.data, 64 * 64),
              host_f16((const __half*)R2.data, 64 * 64), 0.999999, 0.001);
}

// =============================================================================
// TEST 15 — Phase 3: End-to-End 2-Layer GQA ts::forward + Fused CE + ts::backward
//           (20-Tensor Layout + Central Finite-Difference Gradient Check)
// =============================================================================
static void test_phase3_end_to_end_gqa_step() {
    printf("[TEST 15] Phase 3 — 2-Layer GQA ts::forward + fused CE + ts::backward vs finite diff\n");
    cuda::ctx.init(0);
    ts::g_debug_fwd_count = 0;

    ts::ModelDims m{};
    m.B = 2; m.S = 6; m.D = 64; m.L = 2;
    m.HQ = 4; m.HKV = 2; m.DH = 16; m.FFN = 128; m.V = 96;
    m.rope_theta = 10000.0f;
    const int BS = m.B * m.S;

    // Build RoPE tables [S, DH/2]
    const int half_dh = m.DH / 2;
    std::vector<float> h_cos(m.S * half_dh), h_sin(m.S * half_dh);
    for (int p = 0; p < m.S; p++) {
        for (int j = 0; j < half_dh; j++) {
            float freq = 1.0f / std::pow(m.rope_theta, (2.0f * j) / m.DH);
            h_cos[p * half_dh + j] = std::cos(p * freq);
            h_sin[p * half_dh + j] = std::sin(p * freq);
        }
    }
    float* d_cos = dev_f32(h_cos);
    float* d_sin = dev_f32(h_sin);

    std::mt19937 rng(3015);
    std::normal_distribution<float> wnrm(0.0f, 0.12f);
    std::uniform_real_distribution<float> guni(0.7f, 1.4f);

    auto make_param = [&](std::initializer_list<int64_t> shp, bool is_rms) {
        cuda::CudaTensor t(shp, cuda::DType::FP16);
        std::vector<__half> h(t.numel());
        for (size_t i = 0; i < h.size(); i++)
            h[i] = __float2half(is_rms ? guni(rng) : wnrm(rng));
        cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
        return t;
    };

    // Exact 1 + L*11 + 1 parameter layout (24 tensors for L=2 with QK-Norm)
    m.qk_norm = true;
    std::vector<cuda::CudaTensor> params;
    params.push_back(make_param({m.V, m.D}, false)); // [0] embed
    for (int l = 0; l < m.L; l++) {
        params.push_back(make_param({m.D, m.HQ * m.DH},  false)); // wq
        params.push_back(make_param({m.D, m.HKV * m.DH}, false)); // wk
        params.push_back(make_param({m.D, m.HKV * m.DH}, false)); // wv
        params.push_back(make_param({m.D, m.D},          false)); // wo
        params.push_back(make_param({m.D, m.FFN},        false)); // w1
        params.push_back(make_param({m.FFN, m.D},        false)); // w2
        params.push_back(make_param({m.D, m.FFN},        false)); // w3
        params.push_back(make_param({m.D},               true));  // rms_attn
        params.push_back(make_param({m.D},               true));  // rms_ffn
        params.push_back(make_param({m.DH},              true));  // q_norm
        params.push_back(make_param({m.DH},              true));  // k_norm
    }
    params.push_back(make_param({m.D}, true)); // [23] final_rms

    ts::Grads grads;
    grads.d_embed     = cuda::CudaTensor({m.V, m.D}, cuda::DType::FP16);
    grads.embed_accum = cuda::CudaTensor({m.V, m.D}, cuda::DType::F32);
    grads.d_final_rms = cuda::CudaTensor({m.D},      cuda::DType::FP16);
    grads.layers.resize(m.L);
    for (int l = 0; l < m.L; l++) {
        int base = ts::layer_base(l);
        auto& lg = grads.layers[l];
        lg.dwq       = cuda::CudaTensor(params[base + 0].shape_vec(), cuda::DType::FP16);
        lg.dwk       = cuda::CudaTensor(params[base + 1].shape_vec(), cuda::DType::FP16);
        lg.dwv       = cuda::CudaTensor(params[base + 2].shape_vec(), cuda::DType::FP16);
        lg.dwo       = cuda::CudaTensor(params[base + 3].shape_vec(), cuda::DType::FP16);
        lg.dw1       = cuda::CudaTensor(params[base + 4].shape_vec(), cuda::DType::FP16);
        lg.dw2       = cuda::CudaTensor(params[base + 5].shape_vec(), cuda::DType::FP16);
        lg.dw3       = cuda::CudaTensor(params[base + 6].shape_vec(), cuda::DType::FP16);
        lg.drms_attn = cuda::CudaTensor(params[base + 7].shape_vec(), cuda::DType::FP16);
        lg.drms_ffn  = cuda::CudaTensor(params[base + 8].shape_vec(), cuda::DType::FP16);
        lg.dq_norm   = cuda::CudaTensor(params[base + 9].shape_vec(), cuda::DType::FP16);
        lg.dk_norm   = cuda::CudaTensor(params[base + 10].shape_vec(), cuda::DType::FP16);
    }

    std::vector<cuda::CudaTensor*> grad_table;
    std::vector<float>             wd_mults;
    ts::build_param_grad_table(m.L, grads, grad_table, wd_mults);

    std::vector<int>   h_tokens(BS), h_targets(BS);
    std::vector<float> h_mask(BS);
    int tok_count = 0;
    for (int i = 0; i < BS; i++) {
        h_tokens[i]  = (i * 11 + 3) % m.V;
        h_targets[i] = (i * 17 + 9) % m.V;
        h_mask[i]    = (i % 4 == 0) ? 0.0f : 1.0f;
        if (h_mask[i] > 0.0f) tok_count++;
    }
    auto d_tokens  = cuda::CudaTensor::from_host(h_tokens.data(),  {m.B, m.S});
    auto d_targets = cuda::CudaTensor::from_host(h_targets.data(), {m.B, m.S});
    auto d_mask    = cuda::CudaTensor::from_host(h_mask.data(),    {m.B, m.S});

    // Analytical forward + fused scaled CE + direct FP32 embed_accum + backward
    const float loss_scale = 4.0f;
    const float ce_scale   = loss_scale / (float)tok_count;
    std::vector<float> h_gpu_logits;
    {
        ts::FwdCache cache;
        auto x_final = ts::forward(params, d_tokens, m, d_cos, d_sin, cache);
        cuda::CudaTensor d_loss_sum({1}, cuda::DType::F32);
        d_loss_sum.fill_zero(cuda::ctx.compute_stream);
        cuda::CudaTensor d_logits({BS, m.V}, cuda::DType::FP16);
        {
            auto logits = cuda::matmul_transb(x_final, params[0]);
            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
            h_gpu_logits = host_f16((const __half*)logits.data, (size_t)BS * m.V);
            launch_ce_fwd_bwd_scaled((const __half*)logits.data, (const int*)d_targets.data,
                                     (const float*)d_mask.data, ce_scale, nullptr,
                                     nullptr, (float*)d_loss_sum.data, (__half*)d_logits.data,
                                     BS, m.V, cuda::ctx.compute_stream);
        }
        auto dx_final = cuda::matmul(d_logits, params[0]);
        cuda::matmul_into(grads.embed_accum, d_logits, x_final, true, false, 0.0f);
        ts::backward(params, d_tokens, x_final, dx_final, m, d_cos, d_sin, cache, grads);
    }
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    // Exact FP64 CPU reference of the same 2-layer GQA forward pass.
    // Perturbing a single scalar weight inside FP16 GPU ts::forward causes ~1e-3 FP16
    // activation rounding jitter across 2 layers, which explodes to ~16% relerr when
    // divided by 2*eps_fd even for an exact analytical gradient. Evaluating central FD
    // in FP64 (eps=1e-6) from the exact same FP16 initial weights eliminates oracle
    // quantization noise while we also explicitly verify GPU forward logits vs FP64.
    std::vector<std::vector<double>> p64(params.size());
    for (size_t p_idx = 0; p_idx < params.size(); p_idx++) {
        auto hp_f = host_f16((const __half*)params[p_idx].data, params[p_idx].numel());
        p64[p_idx].resize(hp_f.size());
        for (size_t i = 0; i < hp_f.size(); i++) p64[p_idx][i] = (double)hp_f[i];
    }

    auto matmul_f64 = [](const std::vector<double>& A, const std::vector<double>& B,
                         int M, int K, int N, bool transB = false) {
        std::vector<double> C((size_t)M * N, 0.0);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                double acc = 0.0;
                if (!transB) {
                    for (int k = 0; k < K; k++) acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
                } else {
                    for (int k = 0; k < K; k++) acc += A[(size_t)i * K + k] * B[(size_t)j * K + k];
                }
                C[(size_t)i * N + j] = acc;
            }
        }
        return C;
    };

    auto rms_norm_f64 = [&](const std::vector<double>& x, const std::vector<double>& g) {
        std::vector<double> y((size_t)BS * m.D);
        for (int r = 0; r < BS; r++) {
            double ss = 0.0;
            for (int d = 0; d < m.D; d++) {
                double v = x[(size_t)r * m.D + d];
                ss += v * v;
            }
            double inv = 1.0 / std::sqrt(ss / (double)m.D + 1e-6);
            for (int d = 0; d < m.D; d++) {
                y[(size_t)r * m.D + d] = x[(size_t)r * m.D + d] * inv * g[d];
            }
        }
        return y;
    };

    auto rope_inplace_f64 = [&](std::vector<double>& x, int H) {
        for (int b = 0; b < m.B; b++) {
            for (int s = 0; s < m.S; s++) {
                for (int h = 0; h < H; h++) {
                    size_t off = (((size_t)b * m.S + s) * H + h) * m.DH;
                    for (int j = 0; j < half_dh; j++) {
                        double c  = (double)h_cos[s * half_dh + j];
                        double sn = (double)h_sin[s * half_dh + j];
                        double x0 = x[off + 2 * j];
                        double x1 = x[off + 2 * j + 1];
                        x[off + 2 * j]     = x0 * c - x1 * sn;
                        x[off + 2 * j + 1] = x0 * sn + x1 * c;
                    }
                }
            }
        }
    };

    auto eval_cpu_fp64_loss = [&](std::vector<float>* out_logits) -> double {
        std::vector<double> x((size_t)BS * m.D);
        for (int r = 0; r < BS; r++) {
            int tid = h_tokens[r];
            for (int d = 0; d < m.D; d++) x[(size_t)r * m.D + d] = p64[0][(size_t)tid * m.D + d];
        }
        std::vector<double> n1 = rms_norm_f64(x, p64[ts::layer_base(0) + 7]);
        const double attn_scale = 1.0 / std::sqrt((double)m.DH);
        const int gqa_group = m.HQ / m.HKV;

        auto qk_norm_inplace_f64 = [&](std::vector<double>& v, int H, const std::vector<double>& g) {
            int n_rows = BS * H;
            for (int r = 0; r < n_rows; r++) {
                double ss = 0.0;
                for (int d = 0; d < m.DH; d++) {
                    double val = v[(size_t)r * m.DH + d];
                    ss += val * val;
                }
                double inv = 1.0 / std::sqrt(ss / (double)m.DH + 1e-6);
                for (int d = 0; d < m.DH; d++) {
                    v[(size_t)r * m.DH + d] = v[(size_t)r * m.DH + d] * inv * g[d];
                }
            }
        };

        for (int l = 0; l < m.L; l++) {
            int base = ts::layer_base(l);
            auto Q  = matmul_f64(n1, p64[base + 0], BS, m.D, m.HQ  * m.DH);
            auto K  = matmul_f64(n1, p64[base + 1], BS, m.D, m.HKV * m.DH);
            auto V_ = matmul_f64(n1, p64[base + 2], BS, m.D, m.HKV * m.DH);
            if (m.qk_norm) {
                qk_norm_inplace_f64(Q, m.HQ,  p64[base + 9]);
                qk_norm_inplace_f64(K, m.HKV, p64[base + 10]);
            }
            rope_inplace_f64(Q, m.HQ);
            rope_inplace_f64(K, m.HKV);

            std::vector<double> O((size_t)BS * m.D, 0.0);
            for (int b = 0; b < m.B; b++) {
                for (int hq = 0; hq < m.HQ; hq++) {
                    int hkv = hq / gqa_group;
                    for (int qs = 0; qs < m.S; qs++) {
                        std::vector<double> scores(qs + 1);
                        double mv = -1e300;
                        size_t q_off = (((size_t)b * m.S + qs) * m.HQ + hq) * m.DH;
                        for (int ks = 0; ks <= qs; ks++) {
                            size_t k_off = (((size_t)b * m.S + ks) * m.HKV + hkv) * m.DH;
                            double dot = 0.0;
                            for (int d = 0; d < m.DH; d++) dot += Q[q_off + d] * K[k_off + d];
                            scores[ks] = dot * attn_scale;
                            mv = std::max(mv, scores[ks]);
                        }
                        double se = 0.0;
                        for (int ks = 0; ks <= qs; ks++) {
                            scores[ks] = std::exp(scores[ks] - mv);
                            se += scores[ks];
                        }
                        for (int ks = 0; ks <= qs; ks++) {
                            double w = scores[ks] / se;
                            size_t v_off = (((size_t)b * m.S + ks) * m.HKV + hkv) * m.DH;
                            for (int d = 0; d < m.DH; d++) O[q_off + d] += w * V_[v_off + d];
                        }
                    }
                }
            }

            auto o_proj = matmul_f64(O, p64[base + 3], BS, m.D, m.D);
            for (size_t i = 0; i < x.size(); i++) x[i] += o_proj[i];

            auto n2   = rms_norm_f64(x, p64[base + 8]);
            auto gate = matmul_f64(n2, p64[base + 4], BS, m.D, m.FFN);
            auto up   = matmul_f64(n2, p64[base + 6], BS, m.D, m.FFN);
            std::vector<double> ff((size_t)BS * m.FFN);
            for (size_t i = 0; i < ff.size(); i++) {
                double u = up[i];
                double su = u / (1.0 + std::exp(-u));
                ff[i] = gate[i] * su;
            }
            auto down = matmul_f64(ff, p64[base + 5], BS, m.FFN, m.D);
            for (size_t i = 0; i < x.size(); i++) x[i] += down[i];

            if (l + 1 < m.L) {
                n1 = rms_norm_f64(x, p64[ts::layer_base(l + 1) + 7]);
            } else {
                n1 = rms_norm_f64(x, p64[ts::final_rms_index(m.L)]);
            }
        }

        auto logits = matmul_f64(n1, p64[0], BS, m.D, m.V, true);
        if (out_logits) {
            out_logits->resize(logits.size());
            for (size_t i = 0; i < logits.size(); i++) (*out_logits)[i] = (float)logits[i];
        }
        double total = 0.0;
        for (int r = 0; r < BS; r++) {
            if (h_mask[r] <= 0.0f) continue;
            const double* row = logits.data() + (size_t)r * m.V;
            double mv = -1e300;
            for (int j = 0; j < m.V; j++) mv = std::max(mv, row[j]);
            double se = 0.0;
            for (int j = 0; j < m.V; j++) se += std::exp(row[j] - mv);
            total += -(row[h_targets[r]] - mv - std::log(se));
        }
        return total / (double)tok_count;
    };

    std::vector<float> h_cpu_logits;
    (void)eval_cpu_fp64_loss(&h_cpu_logits);
    check_vec("2-layer GQA fwd logits vs FP64", h_gpu_logits, h_cpu_logits, 0.9999, 0.01);

    // Sample 4 coordinates from each of the 20 parameter tensors (80 total FD probes
    // spanning weight-tied embed, Q/K/V/O, Gate/Down/Up, RMSNorm attn/ffn, and final_rms!)
    std::vector<float> got_probes, fd_probes;
    bool all_grads_finite = (grad_table.size() == params.size());
    const double eps_fd = 1.0e-6;

    for (size_t p_idx = 0; p_idx < params.size(); p_idx++) {
        auto h_g = host_f16((const __half*)grad_table[p_idx]->data, grad_table[p_idx]->numel());
        for (float v : h_g) {
            if (!std::isfinite(v)) { all_grads_finite = false; break; }
        }

        for (int s = 0; s < 4; s++) {
            size_t coord = (p_idx == 0)
                ? ((size_t)h_tokens[s % BS] * m.D + (size_t)(s * 13) % m.D) // hit active token row!
                : ((size_t)(s * 29 + 5) % p64[p_idx].size());

            double orig = p64[p_idx][coord];
            p64[p_idx][coord] = orig + eps_fd;
            double lp = eval_cpu_fp64_loss(nullptr);
            p64[p_idx][coord] = orig - eps_fd;
            double lm = eval_cpu_fp64_loss(nullptr);
            p64[p_idx][coord] = orig;

            got_probes.push_back(h_g[coord] / loss_scale);
            fd_probes.push_back((float)((lp - lm) / (2.0 * eps_fd)));
        }
    }

    printf("  %-34s n_params=%zu  %s\n", "24-tensor grad layout & finite",
           grad_table.size(), all_grads_finite ? "PASS" : "FAIL");
    if (!all_grads_finite) g_failures++;

    check_vec("96-probe 2-layer GQA+QK-Norm vs FD", got_probes, fd_probes, 0.99, 0.035);

    cudaFree(d_cos);
    cudaFree(d_sin);
}

// =============================================================================
// TEST 16 — Phase 4: Tiled Tensor-Core WMMA FlashAttention-2 GQA (DH=64, HQ=20, HKV=5)
//           Forward + Backward Parity vs Reference, Unaligned S, & Small-Scale dO
// =============================================================================
static void test_phase4_wmma_flash_attn_gqa() {
    printf("[TEST 16] Phase 4 — Tiled WMMA FlashAttention-2 GQA (DH=64, HQ=20/HKV=5, aligned & tail S)\n");
    cuda::ctx.init(0);

    struct Case { int B; int S; float do_scale; const char* tag; };
    const Case cases[] = {
        {2, 128, 1.0f,   "S=128 aligned dO=1.0"},
        {2,  77, 1.0e-4f,"S=77  tail    dO=1e-4"} // also exercises ds_max FP16 anti-underflow!
    };
    const int HQ = 20, HKV = 5, DH = 64;
    const float scale = 1.0f / std::sqrt((float)DH);

    std::mt19937 rng(4016);
    std::normal_distribution<float> nrm(0.0f, 0.5f);

    for (const auto& tc : cases) {
        const size_t n_q   = (size_t)tc.B * tc.S * HQ  * DH;
        const size_t n_kv  = (size_t)tc.B * tc.S * HKV * DH;
        const size_t n_lse = (size_t)tc.B * HQ * tc.S;

        auto fill_fp16 = [&](size_t n, float mul) {
            cuda::CudaTensor t({(int64_t)n}, cuda::DType::FP16);
            std::vector<__half> h(n);
            for (size_t i = 0; i < n; i++) h[i] = __float2half(nrm(rng) * mul);
            cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
            return t;
        };

        auto d_Q  = fill_fp16(n_q,  1.0f);
        auto d_K  = fill_fp16(n_kv, 1.0f);
        auto d_V  = fill_fp16(n_kv, 1.0f);
        auto d_dO = fill_fp16(n_q,  tc.do_scale);

        // 1. Tiled WMMA path (run twice on backward to verify deterministic zero-atomic output)
        cuda::CudaTensor O_tc({(int64_t)n_q},   cuda::DType::FP16);
        cuda::CudaTensor LSE_tc({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQ_tc({(int64_t)n_q},  cuda::DType::FP16);
        cuda::CudaTensor dK_tc({(int64_t)n_kv}, cuda::DType::FP16);
        cuda::CudaTensor dV_tc({(int64_t)n_kv}, cuda::DType::FP16);
        cuda::CudaTensor dK_tc2({(int64_t)n_kv}, cuda::DType::FP16);

        size_t arena_before = cuda::arena.used();
        launch_gqa_attn_fwd(
            (const __half*)d_Q.data, (const __half*)d_K.data, (const __half*)d_V.data,
            (__half*)O_tc.data, (float*)LSE_tc.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        launch_gqa_attn_bwd_fp16(
            (const __half*)d_Q.data, (const __half*)d_K.data, (const __half*)d_V.data,
            (const __half*)O_tc.data, (const __half*)d_dO.data, (const float*)LSE_tc.data,
            (__half*)dQ_tc.data, (__half*)dK_tc.data, (__half*)dV_tc.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        launch_gqa_attn_bwd_fp16(
            (const __half*)d_Q.data, (const __half*)d_K.data, (const __half*)d_V.data,
            (const __half*)O_tc.data, (const __half*)d_dO.data, (const float*)LSE_tc.data,
            (__half*)dQ_tc.data, (__half*)dK_tc2.data, (__half*)dV_tc.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        size_t arena_after = cuda::arena.used();

        // 2. Reference warp-per-query path
        cuda::CudaTensor O_ref({(int64_t)n_q},    cuda::DType::FP16);
        cuda::CudaTensor LSE_ref({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQf_ref({(int64_t)n_q},  cuda::DType::F32);
        cuda::CudaTensor dKf_ref({(int64_t)n_kv}, cuda::DType::F32);
        cuda::CudaTensor dVf_ref({(int64_t)n_kv}, cuda::DType::F32);
        dQf_ref.fill_zero(cuda::ctx.compute_stream);
        dKf_ref.fill_zero(cuda::ctx.compute_stream);
        dVf_ref.fill_zero(cuda::ctx.compute_stream);

        launch_gqa_attn_fwd_ref(
            (const __half*)d_Q.data, (const __half*)d_K.data, (const __half*)d_V.data,
            (__half*)O_ref.data, (float*)LSE_ref.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        launch_gqa_attn_bwd_ref(
            (const __half*)d_Q.data, (const __half*)d_K.data, (const __half*)d_V.data,
            (const __half*)d_dO.data, (const float*)LSE_ref.data,
            (float*)dQf_ref.data, (float*)dKf_ref.data, (float*)dVf_ref.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<float> lse_got, lse_ref, dq_ref, dk_ref, dv_ref;
        LSE_tc.copy_to_host(lse_got);
        LSE_ref.copy_to_host(lse_ref);
        dQf_ref.copy_to_host(dq_ref);
        dKf_ref.copy_to_host(dk_ref);
        dVf_ref.copy_to_host(dv_ref);
        for (float& x : dq_ref) x = __half2float(__float2half(x));
        for (float& x : dk_ref) x = __half2float(__float2half(x));
        for (float& x : dv_ref) x = __half2float(__float2half(x));

        auto dk1 = host_f16((const __half*)dK_tc.data,  n_kv);
        auto dk2 = host_f16((const __half*)dK_tc2.data, n_kv);
        bool det_and_arena_ok = (dk1 == dk2) && (arena_after == arena_before);

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s O",   tc.tag);
        check_vec(lbl, host_f16((const __half*)O_tc.data, n_q), host_f16((const __half*)O_ref.data, n_q), 0.9999, 0.004);
        std::snprintf(lbl, sizeof(lbl), "%s LSE", tc.tag);
        check_vec(lbl, lse_got, lse_ref, 0.99999, 0.002);
        std::snprintf(lbl, sizeof(lbl), "%s dQ",  tc.tag);
        check_vec(lbl, host_f16((const __half*)dQ_tc.data, n_q), dq_ref, 0.9995, 0.01);
        std::snprintf(lbl, sizeof(lbl), "%s dK",  tc.tag);
        check_vec(lbl, dk1, dk_ref, 0.9995, 0.01);
        std::snprintf(lbl, sizeof(lbl), "%s dV",  tc.tag);
        check_vec(lbl, host_f16((const __half*)dV_tc.data, n_kv), dv_ref, 0.9995, 0.01);

        printf("  %-34s det=%d arena_rewind=%d  %s\n", tc.tag,
               (int)(dk1 == dk2), (int)(arena_after == arena_before),
               det_and_arena_ok ? "PASS" : "*** FAIL ***");
        if (!det_and_arena_ok) g_failures++;
    }
}

// =============================================================================
int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        printf("No CUDA device available — cannot run grad_check.\n");
        return 77;   // distinct from a real failure
    }
    cudaSetDevice(0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    printf("==========================================================\n");
    printf(" grad_check — kernel correctness harness\n");
    printf(" device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf("==========================================================\n\n");

    test_reducer_exact();   printf("\n");
    test_rmsnorm_backward(); printf("\n");
    test_swiglu_backward();  printf("\n");
    test_rope_transpose();   printf("\n");
    test_rmsnorm_bwd_phase1_multishape(); printf("\n");
    test_arena_scope_and_matmul_into();   printf("\n");
    test_pinned_async_h2d_d2h_staging();  printf("\n");
    test_fused_add_rmsnorm_fwd_bwd();     printf("\n");
    test_vectorized_embedding_gather_and_scatter(); printf("\n");
    test_vectorized_rope_swiglu_transpose();        printf("\n");
    test_multi_tensor_fused_optimizer();            printf("\n");
    test_phase3_online_softmax_ce();                printf("\n");
    test_phase3_masked_log_probs();                 printf("\n");
    test_phase3_gemm_accum_and_batched();           printf("\n");
    test_phase3_end_to_end_gqa_step();              printf("\n");
    test_phase4_wmma_flash_attn_gqa();              printf("\n");

    printf("==========================================================\n");
    if (g_failures == 0) printf(" ALL CHECKS PASSED\n");
    else                 printf(" %d CHECK(S) FAILED\n", g_failures);
    printf("==========================================================\n");
    return g_failures == 0 ? 0 : 1;
}
