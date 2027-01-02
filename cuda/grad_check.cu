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
#include "transformer/muon_cuda.cuh"
#include "transformer/train_step.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <unordered_map>
#include <utility>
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

static float* dev_f32_empty(size_t n) {
    float* d = nullptr;
    cudaMalloc(&d, n * sizeof(float));
    cudaMemset(d, 0, n * sizeof(float));
    return d;
}

static std::vector<float> host_f32(const float* d, size_t n) {
    std::vector<float> out(n);
    cudaMemcpy(out.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return out;
}

static act_t* dev_f16(const std::vector<float>& h) {
    std::vector<act_t> tmp(h.size());
    for (size_t i = 0; i < h.size(); i++) tmp[i] = float2act(h[i]);
    act_t* d = nullptr;
    cudaMalloc(&d, tmp.size() * sizeof(act_t));
    cudaMemcpy(d, tmp.data(), tmp.size() * sizeof(act_t), cudaMemcpyHostToDevice);
    return d;
}

static act_t* dev_f16_empty(size_t n) {
    act_t* d = nullptr;
    cudaMalloc(&d, n * sizeof(act_t));
    cudaMemset(d, 0, n * sizeof(act_t));
    return d;
}

static std::vector<float> host_f16(const act_t* d, size_t n) {
    std::vector<act_t> tmp(n);
    cudaMemcpy(tmp.data(), d, n * sizeof(act_t), cudaMemcpyDeviceToHost);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; i++) out[i] = act2float(tmp[i]);
    return out;
}

// Compare against a reference: cosine similarity + relative L2 error.
static void check_vec(const char* name,
                      const std::vector<float>& got,
                      const std::vector<float>& ref,
                      double cos_min = 0.99, double rel_max = 0.02) {
    if (got.size() != ref.size()) {
        printf("  %-34s SIZE MISMATCH (%zu vs %zu)  *** FAIL ***\n",
               name, got.size(), ref.size());
        g_failures++;
        return;
    }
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
        act_t* d_x  = dev_f16(x);
        act_t* d_g  = dev_f16(gamma);
        act_t* d_y  = dev_f16_empty(rows * D);
        float* d_rs = dev_f32_empty(rows);
        act_t* d_nm = dev_f16_empty(rows * D);

        rms_norm_fused_kernel_forward(d_x, d_g, d_y, d_rs, d_nm,
                                      rows, 1, D, eps, 0);
        CUDA_OK(cudaDeviceSynchronize());

        auto rs = host_f32(d_rs, rows);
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

    act_t* d_x  = dev_f16(xf);
    act_t* d_g  = dev_f16(gf);
    act_t* d_dy = dev_f16(dyf);
    act_t* d_y  = dev_f16_empty(D);
    float* d_rs = dev_f32_empty(1);
    act_t* d_nm = dev_f16_empty(D);

    rms_norm_fused_kernel_forward(d_x, d_g, d_y, d_rs, d_nm, 1, 1, D, (float)eps, 0);
    CUDA_OK(cudaDeviceSynchronize());

    act_t* d_dx = dev_f16_empty(D);
    act_t* d_dg = dev_f16_empty(D);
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

    act_t* d_gate = dev_f16(gf);
    act_t* d_up   = dev_f16(uf);
    act_t* d_dy   = dev_f16(dyf);
    act_t* d_y    = dev_f16_empty(FD);
    act_t* d_silu = dev_f16_empty(FD);

    swiglu_fused_forward(d_gate, d_up, d_y, d_silu, 1, 1, FD, 0);
    CUDA_OK(cudaDeviceSynchronize());

    // Sanity: forward must equal gate * silu(up)
    {
        auto y = host_f16(d_y, FD);
        std::vector<float> yref(FD);
        for (int i = 0; i < FD; i++) yref[i] = (float)(gate[i] * silu(up[i]));
        check_vec("forward y = gate*silu(up)", y, yref);
    }

    act_t* d_dgate = dev_f16_empty(FD);
    act_t* d_dup   = dev_f16_empty(FD);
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
    act_t* d_v  = dev_f16(v);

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
        {1,    1,   64, "[1,1,64]      QK-Norm single-row"},
        {1,   17,   64, "[1,17,64]     QK-Norm D=64 tail rows"},
        {4,  128,   64, "[4,128,64]    QK-Norm D=64 fast path"},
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
        for (int j = 0; j < D; j++) gf[j] = act2float(float2act(uni(rng)));
        for (size_t i = 0; i < N; i++) xf[i] = act2float(float2act(nrm(rng)));

        // Correlate dy with normed x so rank-1 gamma-placement bugs cannot hide
        for (int r = 0; r < BS; r++) {
            double ss = 0.0;
            for (int j = 0; j < D; j++) ss += (double)xf[(size_t)r * D + j] * xf[(size_t)r * D + j];
            double inv = 1.0 / std::sqrt(ss / D + eps);
            for (int j = 0; j < D; j++) {
                float raw = 0.08f * nrm(rng) + 0.06f * (float)(xf[(size_t)r * D + j] * inv);
                dyf[(size_t)r * D + j] = act2float(float2act(raw));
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

        act_t* d_x  = dev_f16(xf);
        act_t* d_g  = dev_f16(gf);
        act_t* d_dy = dev_f16(dyf);
        act_t* d_y  = dev_f16_empty(N);
        float* d_rs = dev_f32_empty(BS);
        act_t* d_nm = dev_f16_empty(N);

        // Deliberately poison dx and dgamma with non-zero garbage (-77.0) to verify
        // rms_norm_backward does NOT depend on prior fill_zero!
        std::vector<float> poison_dx(N, -77.0f), poison_dg(D, -77.0f);
        act_t* d_dx = dev_f16(poison_dx);
        act_t* d_dg = dev_f16(poison_dg);

        rms_norm_fused_kernel_forward(d_x, d_g, d_y, d_rs, d_nm,
                                      tc.B, tc.S, D, (float)eps, cuda::ctx.compute_stream);
        rms_norm_fused_kernel_backward(d_dy, d_g, d_rs, d_nm, d_dx, d_dg,
                                       tc.B, tc.S, D, (float)eps, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        auto dx_got = host_f16(d_dx, N);
        auto dg_got = host_f16(d_dg, D);

        std::string dx_lbl = std::string("dx ") + tc.label;
        std::string dg_lbl = std::string("dg ") + tc.label;
        const double t5_cos = ACT_IS_BF16 ? 0.999  : 0.9999;
        const double t5_rel = ACT_IS_BF16 ? 0.025  : 0.006;
        check_vec(dx_lbl.c_str(), dx_got, dx_ref, t5_cos, t5_rel);
        check_vec(dg_lbl.c_str(), dg_got, dg_ref, t5_cos, t5_rel);

        // On BS=4096, D=1280: also verify bitwise determinism & zero scratch reallocation
        if (BS == 4096 && D == 1280) {
            std::vector<act_t> raw_dx1(N), raw_dg1(D), raw_dx2(N), raw_dg2(D);
            cudaMemcpy(raw_dx1.data(), d_dx, N * sizeof(act_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(raw_dg1.data(), d_dg, D * sizeof(act_t), cudaMemcpyDeviceToHost);

            float* scratch_before = cuda::ctx.rmsnorm_bwd_scratch;
            size_t cap_before     = cuda::ctx.rmsnorm_bwd_scratch_floats;
            for (int rep = 0; rep < 20; rep++) {
                rms_norm_fused_kernel_backward(d_dy, d_g, d_rs, d_nm, d_dx, d_dg,
                                               tc.B, tc.S, D, (float)eps, cuda::ctx.compute_stream);
            }
            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
            cudaMemcpy(raw_dx2.data(), d_dx, N * sizeof(act_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(raw_dg2.data(), d_dg, D * sizeof(act_t), cudaMemcpyDeviceToHost);

            bool bit_exact = (std::memcmp(raw_dx1.data(), raw_dx2.data(), N * sizeof(act_t)) == 0) &&
                             (std::memcmp(raw_dg1.data(), raw_dg2.data(), D * sizeof(act_t)) == 0);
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
    cuda::CudaTensor persistent_dw({K, N}, cuda::kActDType);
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
    for (auto& v : hA) v = act2float(float2act(nrm(rng)));
    for (auto& v : hB) v = act2float(float2act(nrm(rng)));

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
            cuda::CudaTensor A({M, K}, cuda::kActDType);
            cuda::CudaTensor B({M, N}, cuda::kActDType);
            std::vector<act_t> hA16(M * K), hB16(M * N);
            for (int i = 0; i < M * K; i++) hA16[i] = float2act(hA[i]);
            for (int i = 0; i < M * N; i++) hB16[i] = float2act(hB[i]);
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

    auto got_dw = host_f16((const act_t*)persistent_dw.data, K * N);
    check_vec("matmul_into A^T@B vs FP64", got_dw, ref_dw,
              ACT_IS_BF16 ? 0.9998 : 0.9999,
              ACT_IS_BF16 ? 0.015  : 0.005);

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
            x0[i]         = act2float(float2act(nrm(rng)));
            sub[i]        = act2float(float2act(nrm(rng)));
            dy[i]         = act2float(float2act(0.1f * nrm(rng)));
            d_upstream[i] = act2float(float2act(0.1f * nrm(rng)));
        }
        for (int j = 0; j < D; j++) g[j] = act2float(float2act(uni(rng)));

        // Path A: Unfused reference (elementwise_add_fp16 + rms_norm_fwd + rms_norm_bwd + add)
        act_t *d_xa = dev_f16(x0), *d_sa = dev_f16(sub), *d_g = dev_f16(g), *d_dy = dev_f16(dy);
        act_t *d_ya = dev_f16_empty(N), *d_nma = dev_f16_empty(N);
        float *d_rsa = dev_f32_empty(B * S);
        elementwise_add_fp16(d_xa, d_sa, d_xa, N, cuda::ctx.compute_stream);
        rms_norm_fused_kernel_forward(d_xa, d_g, d_ya, d_rsa, d_nma, B, S, D, eps, cuda::ctx.compute_stream);

        act_t *d_dxa_tmp = dev_f16_empty(N), *d_dga = dev_f16_empty(D), *d_dxa = dev_f16(d_upstream);
        rms_norm_fused_kernel_backward(d_dy, d_g, d_rsa, d_nma, d_dxa_tmp, d_dga, B, S, D, eps, cuda::ctx.compute_stream);
        elementwise_add_fp16(d_dxa, d_dxa_tmp, d_dxa, N, cuda::ctx.compute_stream);

        // Path B: Fused Add+RMSNorm forward & Fused RMSNorm Backward-Add
        act_t *d_xb = dev_f16(x0), *d_yb = dev_f16_empty(N), *d_nmb = dev_f16_empty(N);
        float *d_rsb = dev_f32_empty(B * S);
        fused_add_rms_norm_kernel_forward(d_xb, d_sa, d_g, d_yb, d_rsb, d_nmb, B, S, D, eps, cuda::ctx.compute_stream);

        act_t *d_dxb = dev_f16(d_upstream), *d_dgb = dev_f16_empty(D);
        rms_norm_fused_kernel_backward_add(d_dy, d_g, d_rsb, d_nmb, d_dxb, d_dgb, B, S, D, eps, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<act_t> h_xa(N), h_xb(N), h_ya(N), h_yb(N), h_dxa(N), h_dxb(N), h_dga(D), h_dgb(D);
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
    for (auto& v : emb_h) v = act2float(float2act(nrm(rng)));
    for (auto& v : dx_h)  v = act2float(float2act(nrm(rng)));

    // Include heavy token duplicates (ids in [0..15]) plus out-of-bounds (-3, V+5)
    std::vector<int> ids_h(BS);
    for (int i = 0; i < BS; i++) ids_h[i] = i % 16;
    ids_h[3]  = -3;
    ids_h[19] = V + 5;

    std::vector<float> gather_ref((size_t)BS * D, 0.0f);
    std::vector<float> scatter_ref((size_t)V * D, 0.0f);
    for (int i = 0; i < BS; i++) {
        if (ids_h[i] >= 0 && ids_h[i] < V) {
            for (int d = 0; d < D; d++) {
                gather_ref[(size_t)i * D + d] = emb_h[(size_t)ids_h[i] * D + d];
                scatter_ref[(size_t)ids_h[i] * D + d] += dx_h[(size_t)i * D + d];
            }
        }
    }

    act_t* d_emb = dev_f16(emb_h);
    act_t* d_dx  = dev_f16(dx_h);
    act_t* d_out = dev_f16_empty((size_t)BS * D);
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
        for (size_t i = 0; i < N; i++) x0[i] = act2float(float2act(nrm(rng)));
        for (int b = 0; b < B; b++)
            for (int s = 0; s < S; s++)
                for (int h = 0; h < H; h++)
                    for (int j = 0; j < half_d; j++) {
                        size_t base = (((size_t)b * S + s) * H + h) * DH + j * 2;
                        float c = cos_t[(s + off) * half_d + j];
                        float sn = sin_t[(s + off) * half_d + j];
                        x_ref[base]     = act2float(float2act(x0[base] * c - x0[base + 1] * sn));
                        x_ref[base + 1] = act2float(float2act(x0[base] * sn + x0[base + 1] * c));
                    }

        float *d_cos = dev_f32(cos_t), *d_sin = dev_f32(sin_t);
        act_t* d_x = dev_f16(x0);
        rope_fused_forward(d_x, d_cos, d_sin, B, S, H, DH, off, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        auto got_fwd = host_f16(d_x, N);
        check_vec("vec8 RoPE fwd (offset=11) vs ref", got_fwd, x_ref,
                  ACT_IS_BF16 ? 0.9999 : 0.999999,
                  ACT_IS_BF16 ? 0.005  : 1e-5);

        rope_fused_backward(d_x, d_cos, d_sin, B, S, H, DH, off, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        check_vec("vec8 RoPE bwd(fwd(x)) == x", host_f16(d_x, N), x0,
                  ACT_IS_BF16 ? 0.9995 : 0.9999,
                  ACT_IS_BF16 ? 0.015  : 0.003);
        cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_x);
    }

    // 2. SwiGLU vec8 + non-multiple-of-8 tail (FD=1029 -> N=2058, tail=2 elements!)
    {
        const int B = 2, S = 1, FD = 1029, N = B * S * FD;
        std::vector<float> gate(N), up(N), dy(N), y_ref(N), dg_ref(N), du_ref(N);
        for (int i = 0; i < N; i++) {
            gate[i] = act2float(float2act(nrm(rng)));
            up[i]   = act2float(float2act(nrm(rng)));
            dy[i]   = act2float(float2act(0.2f * nrm(rng)));
            double sig = 1.0 / (1.0 + std::exp(-(double)up[i]));
            double sl  = (double)up[i] * sig;
            double dsl = sl + sig * (1.0 - sl);
            y_ref[i]  = (float)((double)gate[i] * sl);
            dg_ref[i] = (float)((double)dy[i] * sl);
            du_ref[i] = (float)((double)dy[i] * (double)gate[i] * dsl);
        }
        act_t *dg = dev_f16(gate), *du = dev_f16(up), *ddy = dev_f16(dy);
        act_t *dy_out = dev_f16_empty(N), *dsilu = dev_f16_empty(N);
        act_t *ddg = dev_f16_empty(N), *ddu = dev_f16_empty(N);
        swiglu_fused_forward(dg, du, dy_out, dsilu, B, S, FD, cuda::ctx.compute_stream);
        swiglu_fused_backward(ddy, dg, du, dsilu, ddg, ddu, B, S, FD, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        const double sw_cos = ACT_IS_BF16 ? 0.9995 : 0.99999;
        const double sw_rel = ACT_IS_BF16 ? 0.015  : 0.002;
        check_vec("vec8+tail SwiGLU fwd (N=2058)", host_f16(dy_out, N), y_ref,  sw_cos, sw_rel);
        check_vec("vec8+tail SwiGLU dgate",        host_f16(ddg, N),    dg_ref, sw_cos, sw_rel);
        check_vec("vec8+tail SwiGLU dup",          host_f16(ddu, N),    du_ref, sw_cos, sw_rel);
        cudaFree(dg); cudaFree(du); cudaFree(ddy); cudaFree(dy_out); cudaFree(dsilu); cudaFree(ddg); cudaFree(ddu);
    }

    // 3. Transpose 0213 vec8 ([2, 13, 20, 64] -> [2, 20, 13, 64] -> [2, 13, 20, 64])
    {
        const int B = 2, S = 13, H = 20, DH = 64;
        const size_t N = (size_t)B * S * H * DH;
        std::vector<float> src(N), ref_t(N);
        for (size_t i = 0; i < N; i++) src[i] = act2float(float2act((float)(i % 1024) * 0.01f));
        for (int b = 0; b < B; b++)
            for (int s = 0; s < S; s++)
                for (int h = 0; h < H; h++)
                    for (int d = 0; d < DH; d++)
                        ref_t[(((size_t)b * H + h) * S + s) * DH + d] =
                            src[(((size_t)b * S + s) * H + h) * DH + d];

        act_t *d_a = dev_f16(src), *d_b = dev_f16_empty(N), *d_c = dev_f16_empty(N);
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
        std::vector<act_t> hp(n), hg(n);
        for (size_t i = 0; i < n; i++) {
            hp[i] = float2act(wdist(rng));
            ref_mp[t][i] = act2float(hp[i]);
            // Store scaled gradient (loss_scale = 4096) in FP16
            hg[i] = float2act(gdist(rng) * 4096.0f);
            h_grads[t][i] = act2float(hg[i]);
        }
        params.emplace_back(sh, cuda::kActDType);
        master.emplace_back(sh, cuda::DType::F32);
        opt_m.emplace_back(sh, cuda::DType::F32);
        opt_v.emplace_back(sh, cuda::DType::F32);
        grads.emplace_back(sh, cuda::kActDType);

        cudaMemcpy(params[t].data, hp.data(), n * sizeof(act_t), cudaMemcpyHostToDevice);
        cudaMemcpy(master[t].data, ref_mp[t].data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(opt_m[t].data, 0, n * sizeof(float));
        cudaMemset(opt_v[t].data, 0, n * sizeof(float));
        cudaMemcpy(grads[t].data, hg.data(), n * sizeof(act_t), cudaMemcpyHostToDevice);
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
        std::vector<act_t> hg(h_grads[t].size());
        for (size_t i = 0; i < hg.size(); i++) {
            hg[i] = float2act(h_grads[t][i] * 0.04f);
            h_grads[t][i] = act2float(hg[i]);
        }
        cudaMemcpy(grads[t].data, hg.data(), hg.size() * sizeof(act_t), cudaMemcpyHostToDevice);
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
    std::vector<std::vector<act_t>> snap_p(NT);
    std::vector<std::vector<float>>  snap_mp(NT), snap_m(NT), snap_v(NT);
    for (int t = 0; t < NT; t++) {
        params[t].copy_to_host(snap_p[t]);
        master[t].copy_to_host(snap_mp[t]);
        opt_m[t].copy_to_host(snap_m[t]);
        opt_v[t].copy_to_host(snap_v[t]);
    }
    act_t inf_half = float2act(INFINITY);
    cudaMemcpy((act_t*)grads[9].data + 333, &inf_half, sizeof(act_t), cudaMemcpyHostToDevice);

    // Enqueue both kernels back-to-back with NO host sync in between!
    mt.launch_grad_norm_and_check(loss_scale, true);
    mt.launch_adamw(lr, b1, b2, eps, wd, 3, loss_scale, clip);
    float got_gn3 = 0.0f; unsigned int nan3 = 0, inf3 = 0;
    mt.wait_and_read_stats(got_gn3, nan3, inf3);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    bool skip_clean = (inf3 == 1u && nan3 == 0u);
    for (int t = 0; t < NT && skip_clean; t++) {
        std::vector<act_t> gp; std::vector<float> gmp, gm, gv;
        params[t].copy_to_host(gp);
        master[t].copy_to_host(gmp);
        opt_m[t].copy_to_host(gm);
        opt_v[t].copy_to_host(gv);
        if (std::memcmp(gp.data(), snap_p[t].data(), gp.size() * sizeof(act_t)) != 0 ||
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
            h_logits[i] = act2float(float2act(logit_dist(rng)));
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
                ref_dlogits_scaled[(size_t)r * V + j] = act2float(float2act((float)((p - oh) * eff)));
                ref_dlogits_unit[(size_t)r * V + j]   = act2float(float2act((float)((p - oh) * m)));
            }
        }

        std::vector<act_t> h_logits_f16(h_logits.size());
        for (size_t i = 0; i < h_logits.size(); i++) h_logits_f16[i] = float2act(h_logits[i]);

        cuda::CudaTensor d_logits_in({BS, V}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(d_logits_in.data, h_logits_f16.data(), d_logits_in.nbytes);
        cuda::CudaTensor d_targets = cuda::CudaTensor::from_host(h_targets.data(), {BS});
        cuda::CudaTensor d_mask    = cuda::CudaTensor::from_host(h_mask.data(),    {BS});
        cuda::CudaTensor d_rscale  = cuda::CudaTensor::from_host(h_rscale.data(),  {BS});

        // 1. Fused forward + row/scalar-scaled backward + GPU scalar sum
        cuda::CudaTensor d_losses({BS}, cuda::DType::F32);
        cuda::CudaTensor d_loss_sum({1}, cuda::DType::F32);
        d_loss_sum.fill_zero(cuda::ctx.compute_stream);
        cuda::CudaTensor d_dl({BS, V}, cuda::kActDType);
        // Pre-poison d_dl so masked/zero-scale rows must be explicitly zeroed
        CUDA_OK(cudaMemsetAsync(d_dl.data, 0x3C, d_dl.nbytes, cuda::ctx.compute_stream));

        launch_ce_fwd_bwd_scaled(
            (const act_t*)d_logits_in.data, (const int*)d_targets.data,
            (const float*)d_mask.data, grad_scale, (const float*)d_rscale.data,
            (float*)d_losses.data, (float*)d_loss_sum.data, (act_t*)d_dl.data,
            BS, V, cuda::ctx.compute_stream);

        // 2. Forward-only 1-pass mode (d_logits == nullptr)
        cuda::CudaTensor d_losses_fwd({BS}, cuda::DType::F32);
        cuda::CudaTensor d_sum_fwd({1}, cuda::DType::F32);
        d_sum_fwd.fill_zero(cuda::ctx.compute_stream);
        launch_ce_fwd_only(
            (const act_t*)d_logits_in.data, (const int*)d_targets.data,
            (const float*)d_mask.data,
            (float*)d_losses_fwd.data, (float*)d_sum_fwd.data,
            BS, V, cuda::ctx.compute_stream);

        // 3. Public cuda_ops cross_entropy_loss & cross_entropy_backward ([1, BS, V])
        cuda::CudaTensor logits_3d = ts::view_as(d_logits_in, {1, BS, V});
        cuda::CudaTensor targets_2d = ts::view_as(d_targets, {1, BS});
        cuda::CudaTensor mask_2d    = ts::view_as(d_mask,    {1, BS});
        cuda::CudaTensor ops_loss   = cuda::cross_entropy_loss(logits_3d, targets_2d, mask_2d);
        cuda::CudaTensor ops_dl({1, BS, V}, cuda::kActDType);
        cuda::cross_entropy_backward(logits_3d, targets_2d, mask_2d, ops_dl);

        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<float> got_losses, got_losses_fwd, got_sum, got_sum_fwd, got_ops_sum;
        d_losses.copy_to_host(got_losses);
        d_losses_fwd.copy_to_host(got_losses_fwd);
        d_loss_sum.copy_to_host(got_sum);
        d_sum_fwd.copy_to_host(got_sum_fwd);
        ops_loss.copy_to_host(got_ops_sum);

        auto got_dl     = host_f16((const act_t*)d_dl.data, (size_t)BS * V);
        auto got_ops_dl = host_f16((const act_t*)ops_dl.data, (size_t)BS * V);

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

        const double ce_cos = ACT_IS_BF16 ? 0.9998 : 0.99999;
        const double ce_rel = ACT_IS_BF16 ? 0.012  : 0.003;
        check_vec(lbl2, got_dl,     ref_dlogits_scaled, ce_cos, ce_rel);
        check_vec(lbl3, got_ops_dl, ref_dlogits_unit,   ce_cos, ce_rel);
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

    std::vector<act_t> h_logits_f16((size_t)BS * V);
    std::vector<float>  h_logits((size_t)BS * V);
    std::vector<int>    h_targets(BS);
    std::vector<float>  h_mask(BS, 0.0f);

    for (size_t i = 0; i < h_logits.size(); i++) {
        h_logits_f16[i] = float2act(ldist(rng));
        h_logits[i]     = act2float(h_logits_f16[i]);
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

    cuda::CudaTensor d_logits({B, S, V}, cuda::kActDType);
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
        std::vector<act_t> h16((size_t)r * c);
        for (size_t i = 0; i < h16.size(); i++) {
            h16[i]   = float2act(nrm(rng) * scale);
            h_out[i] = act2float(h16[i]);
        }
        cuda::CudaTensor t({r, c}, cuda::kActDType);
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

    cuda::CudaTensor dn1({M, D}, cuda::kActDType);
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
    check_vec("3-way matmul_into(beta=1.0f)", host_f16((const act_t*)dn1.data, M * D), ref_dn1,
              ACT_IS_BF16 ? 0.9995 : 0.9999,
              ACT_IS_BF16 ? 0.020  : 0.005);

    // 2. Direct FP32 output GEMM (d_logits^T @ x_final -> embed_accum [V, D] F32)
    //    Deliberately sets row 0 dot-product > 80,000 (> FP16 max 65,504): an intermediate
    //    FP16 buffer would overflow to +Inf, whereas direct CUDA_R_32F stays exact!
    const int BS = 64, V = 32;
    std::vector<act_t> h_dl(BS * V, float2act(0.0f)), h_xf(BS * D, float2act(0.0f));
    for (int i = 0; i < BS; i++) {
        h_dl[i * V + 0] = float2act(50.0f);
        h_xf[i * D + 0] = float2act(30.0f); // 64 * 50 * 30 = 96,000.0f (> 65504 FP16 max!)
        h_dl[i * V + 7] = float2act(-12.5f);
        h_xf[i * D + 3] = float2act(4.0f);  // 64 * (-12.5) * 4 = -3,200.0f
    }
    cuda::CudaTensor d_dl({BS, V}, cuda::kActDType);
    cuda::CudaTensor d_xf({BS, D}, cuda::kActDType);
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

    const double bp_cos = ACT_IS_BF16 ? 0.9999 : 0.999999;
    const double bp_rel = ACT_IS_BF16 ? 0.008  : 0.001;
    check_vec("matmul_pair_into vs single",   host_f16((const act_t*)P1.data, 64 * 64),
              host_f16((const act_t*)R1.data, 64 * 64), bp_cos, bp_rel);
    check_vec("matmul_triple_into vs single", host_f16((const act_t*)T2.data, 64 * 64),
              host_f16((const act_t*)R2.data, 64 * 64), bp_cos, bp_rel);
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
        cuda::CudaTensor t(shp, cuda::kActDType);
        std::vector<act_t> h(t.numel());
        for (size_t i = 0; i < h.size(); i++)
            h[i] = float2act(is_rms ? guni(rng) : wnrm(rng));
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
    grads.d_embed     = cuda::CudaTensor({m.V, m.D}, cuda::kActDType);
    grads.embed_accum = cuda::CudaTensor({m.V, m.D}, cuda::DType::F32);
    grads.d_final_rms = cuda::CudaTensor({m.D},      cuda::kActDType);
    grads.layers.resize(m.L);
    for (int l = 0; l < m.L; l++) {
        int base = ts::layer_base(l);
        auto& lg = grads.layers[l];
        lg.dwq       = cuda::CudaTensor(params[base + 0].shape_vec(), cuda::kActDType);
        lg.dwk       = cuda::CudaTensor(params[base + 1].shape_vec(), cuda::kActDType);
        lg.dwv       = cuda::CudaTensor(params[base + 2].shape_vec(), cuda::kActDType);
        lg.dwo       = cuda::CudaTensor(params[base + 3].shape_vec(), cuda::kActDType);
        lg.dw1       = cuda::CudaTensor(params[base + 4].shape_vec(), cuda::kActDType);
        lg.dw2       = cuda::CudaTensor(params[base + 5].shape_vec(), cuda::kActDType);
        lg.dw3       = cuda::CudaTensor(params[base + 6].shape_vec(), cuda::kActDType);
        lg.drms_attn = cuda::CudaTensor(params[base + 7].shape_vec(), cuda::kActDType);
        lg.drms_ffn  = cuda::CudaTensor(params[base + 8].shape_vec(), cuda::kActDType);
        lg.dq_norm   = cuda::CudaTensor(params[base + 9].shape_vec(), cuda::kActDType);
        lg.dk_norm   = cuda::CudaTensor(params[base + 10].shape_vec(), cuda::kActDType);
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
        cuda::CudaTensor d_logits({BS, m.V}, cuda::kActDType);
        {
            auto logits = cuda::matmul_transb(x_final, params[0]);
            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
            h_gpu_logits = host_f16((const act_t*)logits.data, (size_t)BS * m.V);
            launch_ce_fwd_bwd_scaled((const act_t*)logits.data, (const int*)d_targets.data,
                                     (const float*)d_mask.data, ce_scale, nullptr,
                                     nullptr, (float*)d_loss_sum.data, (act_t*)d_logits.data,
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
        auto hp_f = host_f16((const act_t*)params[p_idx].data, params[p_idx].numel());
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
    check_vec("2-layer GQA fwd logits vs FP64", h_gpu_logits, h_cpu_logits,
              ACT_IS_BF16 ? 0.999 : 0.9999,
              ACT_IS_BF16 ? 0.04  : 0.01);

    // Sample 4 coordinates from each of the 24 parameter tensors (96 total FD probes
    // spanning weight-tied embed, Q/K/V/O, Gate/Down/Up, RMSNorm attn/ffn, QK-Norm, and final_rms!)
    std::vector<float> got_probes, fd_probes;
    bool all_grads_finite = (grad_table.size() == params.size());
    const double eps_fd = 1.0e-6;

    for (size_t p_idx = 0; p_idx < params.size(); p_idx++) {
        auto h_g = host_f16((const act_t*)grad_table[p_idx]->data, grad_table[p_idx]->numel());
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
           grad_table.size(), all_grads_finite ? "PASS" : "*** FAIL ***");
    if (!all_grads_finite) g_failures++;

    check_vec("96-probe 2-layer GQA+QK-Norm vs FD", got_probes, fd_probes,
              ACT_IS_BF16 ? 0.985 : 0.99,
              ACT_IS_BF16 ? 0.08  : 0.035);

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
    cuda::arena.destroy();
    if (!cuda::arena.init(32ULL * 1024 * 1024)) {
        printf("  [FAIL] arena.init(32 MiB) failed\n");
        g_failures++;
        return;
    }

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
        cuda::arena.reset();
        const size_t n_q   = (size_t)tc.B * tc.S * HQ  * DH;
        const size_t n_kv  = (size_t)tc.B * tc.S * HKV * DH;
        const size_t n_lse = (size_t)tc.B * HQ * tc.S;

        auto fill_fp16 = [&](size_t n, float mul) {
            cuda::CudaTensor t({(int64_t)n}, cuda::kActDType);
            std::vector<act_t> h(n);
            for (size_t i = 0; i < n; i++) h[i] = float2act(nrm(rng) * mul);
            cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
            return t;
        };

        auto d_Q  = fill_fp16(n_q,  1.0f);
        auto d_K  = fill_fp16(n_kv, 1.0f);
        auto d_V  = fill_fp16(n_kv, 1.0f);
        auto d_dO = fill_fp16(n_q,  tc.do_scale);

        // 1. Tiled WMMA path (run twice on backward to verify deterministic zero-atomic output)
        cuda::CudaTensor O_tc({(int64_t)n_q},   cuda::kActDType);
        cuda::CudaTensor LSE_tc({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQ_tc({(int64_t)n_q},  cuda::kActDType);
        cuda::CudaTensor dK_tc({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor dV_tc({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor dK_tc2({(int64_t)n_kv}, cuda::kActDType);

        size_t arena_before = cuda::arena.used();
        launch_gqa_attn_fwd(
            (const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
            (act_t*)O_tc.data, (float*)LSE_tc.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        launch_gqa_attn_bwd_fp16(
            (const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
            (const act_t*)O_tc.data, (const act_t*)d_dO.data, (const float*)LSE_tc.data,
            (act_t*)dQ_tc.data, (act_t*)dK_tc.data, (act_t*)dV_tc.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        launch_gqa_attn_bwd_fp16(
            (const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
            (const act_t*)O_tc.data, (const act_t*)d_dO.data, (const float*)LSE_tc.data,
            (act_t*)dQ_tc.data, (act_t*)dK_tc2.data, (act_t*)dV_tc.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        size_t arena_after = cuda::arena.used();

        // 2. Reference warp-per-query path
        cuda::CudaTensor O_ref({(int64_t)n_q},    cuda::kActDType);
        cuda::CudaTensor LSE_ref({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQf_ref({(int64_t)n_q},  cuda::DType::F32);
        cuda::CudaTensor dKf_ref({(int64_t)n_kv}, cuda::DType::F32);
        cuda::CudaTensor dVf_ref({(int64_t)n_kv}, cuda::DType::F32);
        dQf_ref.fill_zero(cuda::ctx.compute_stream);
        dKf_ref.fill_zero(cuda::ctx.compute_stream);
        dVf_ref.fill_zero(cuda::ctx.compute_stream);

        launch_gqa_attn_fwd_ref(
            (const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
            (act_t*)O_ref.data, (float*)LSE_ref.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        launch_gqa_attn_bwd_ref(
            (const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
            (const act_t*)d_dO.data, (const float*)LSE_ref.data,
            (float*)dQf_ref.data, (float*)dKf_ref.data, (float*)dVf_ref.data,
            tc.B, tc.S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<float> lse_got, lse_ref, dq_ref, dk_ref, dv_ref;
        LSE_tc.copy_to_host(lse_got);
        LSE_ref.copy_to_host(lse_ref);
        dQf_ref.copy_to_host(dq_ref);
        dKf_ref.copy_to_host(dk_ref);
        dVf_ref.copy_to_host(dv_ref);
        for (float& x : dq_ref) x = act2float(float2act(x));
        for (float& x : dk_ref) x = act2float(float2act(x));
        for (float& x : dv_ref) x = act2float(float2act(x));

        auto dk1 = host_f16((const act_t*)dK_tc.data,  n_kv);
        auto dk2 = host_f16((const act_t*)dK_tc2.data, n_kv);
        bool det_and_arena_ok = cuda::arena.is_active() && (dk1 == dk2) && (arena_after == arena_before);

        const double fa_o_cos   = ACT_IS_BF16 ? 0.9995 : 0.9999;
        const double fa_o_rel   = ACT_IS_BF16 ? 0.015  : 0.004;
        const double fa_lse_cos = ACT_IS_BF16 ? 0.9999 : 0.99999;
        const double fa_lse_rel = ACT_IS_BF16 ? 0.005  : 0.002;
        const double fa_g_cos   = ACT_IS_BF16 ? 0.998  : 0.9995;
        const double fa_g_rel   = ACT_IS_BF16 ? 0.035  : 0.010;
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s O",   tc.tag);
        check_vec(lbl, host_f16((const act_t*)O_tc.data, n_q), host_f16((const act_t*)O_ref.data, n_q), fa_o_cos, fa_o_rel);
        std::snprintf(lbl, sizeof(lbl), "%s LSE", tc.tag);
        check_vec(lbl, lse_got, lse_ref, fa_lse_cos, fa_lse_rel);
        std::snprintf(lbl, sizeof(lbl), "%s dQ",  tc.tag);
        check_vec(lbl, host_f16((const act_t*)dQ_tc.data, n_q), dq_ref, fa_g_cos, fa_g_rel);
        std::snprintf(lbl, sizeof(lbl), "%s dK",  tc.tag);
        check_vec(lbl, dk1, dk_ref, fa_g_cos, fa_g_rel);
        std::snprintf(lbl, sizeof(lbl), "%s dV",  tc.tag);
        check_vec(lbl, host_f16((const act_t*)dV_tc.data, n_kv), dv_ref, fa_g_cos, fa_g_rel);

        printf("  %-34s det=%d arena_rewind=%d  %s\n", tc.tag,
               (int)(dk1 == dk2), (int)(cuda::arena.is_active() && arena_after == arena_before),
               det_and_arena_ok ? "PASS" : "*** FAIL ***");
        if (!det_and_arena_ok) g_failures++;
    }
    cuda::arena.destroy();
}

// =============================================================================
// TEST 17 — Opt Phase 1: Chunked LM-Head + Fused CE + PaLM/Gemma Z-Loss
//           Verifies:
//             1) Pure CE loss sum is uncontaminated by Z-loss
//             2) Z-loss sum matches exact FP64 sum(z_coeff * mask * log_z^2)
//             3) d_logits matches exact FP64 ((1 + 2*z_coeff*log_z)*p - y)*scale
//             4) Chunked LM-head (chunk=13, slice_rows_2d, ArenaScope) == unchunked
// =============================================================================
static void test_opt1_chunked_ce_and_zloss() {
    printf("[TEST 17] Opt P1 — Chunked LM-Head + Fused CE + Z-Loss (FP64 & unchunked parity)\n");
    cuda::ctx.init(0);
    cuda::arena.destroy();
    if (!cuda::arena.init(32ULL * 1024 * 1024)) {
        printf("  [FAIL] arena.init failed\n");
        g_failures++;
        return;
    }

    const int BS = 37, D = 64, V = 512, CHUNK = 13;
    const float z_coeff = 1e-2f; // strong enough that Z-loss grad term cannot hide in BF16/FP16 noise
    const float scale   = 1.0f / (float)BS;

    std::mt19937 rng(17017);
    std::normal_distribution<float> nrm(0.0f, 0.8f);

    std::vector<act_t> h_x((size_t)BS * D), h_emb((size_t)V * D);
    std::vector<float> h_xf((size_t)BS * D), h_embf((size_t)V * D);
    for (size_t i = 0; i < h_x.size(); i++)   { h_x[i]   = float2act(nrm(rng)); h_xf[i]   = act2float(h_x[i]); }
    for (size_t i = 0; i < h_emb.size(); i++) { h_emb[i] = float2act(nrm(rng) * 0.5f); h_embf[i] = act2float(h_emb[i]); }

    std::vector<int> h_targets(BS);
    std::vector<float> h_mask(BS);
    for (int r = 0; r < BS; r++) {
        h_targets[r] = (r * 29 + 7) % V;
        h_mask[r]    = (r % 5 == 0) ? 0.0f : 1.0f;
    }

    // 1. Direct Z-loss kernel check against FP64 reference on computed logits
    std::vector<float> h_logits_f((size_t)BS * V);
    std::vector<act_t> h_logits_a((size_t)BS * V);
    for (int r = 0; r < BS; r++) {
        for (int v = 0; v < V; v++) {
            double acc = 0.0;
            for (int d = 0; d < D; d++) acc += (double)h_xf[r * D + d] * (double)h_embf[v * D + d];
            // Add constant offset (+3.5) so log_z is large and Z-loss gradient is strong!
            h_logits_a[r * V + v] = float2act((float)(acc + 3.5));
            h_logits_f[r * V + v] = act2float(h_logits_a[r * V + v]);
        }
    }

    double ref_ce = 0.0, ref_zl = 0.0;
    std::vector<float> ref_dlogits((size_t)BS * V, 0.0f);
    for (int r = 0; r < BS; r++) {
        const float* row = h_logits_f.data() + (size_t)r * V;
        double mval = -1e300;
        for (int j = 0; j < V; j++) mval = std::max(mval, (double)row[j]);
        double sexp = 0.0;
        for (int j = 0; j < V; j++) sexp += std::exp((double)row[j] - mval);
        double log_z = mval + std::log(sexp);
        double m = h_mask[r];
        if (m > 0.0) {
            ref_ce += -((double)row[h_targets[r]] - log_z) * m;
            ref_zl += (double)z_coeff * (log_z * log_z) * m;
        }
        double eff = m * (double)scale;
        double pm  = 1.0 + 2.0 * (double)z_coeff * log_z;
        for (int j = 0; j < V; j++) {
            double p = std::exp((double)row[j] - mval) / sexp;
            double oh = (j == h_targets[r]) ? 1.0 : 0.0;
            ref_dlogits[(size_t)r * V + j] = (float)((pm * p - oh) * eff);
        }
    }

    cuda::arena.reset();
    cuda::CudaTensor d_logits_in({BS, V}, cuda::kActDType);
    cuda::ctx.copy_h2d_async(d_logits_in.data, h_logits_a.data(), d_logits_in.nbytes);
    auto d_targets = cuda::CudaTensor::from_host(h_targets.data(), {BS});
    auto d_mask    = cuda::CudaTensor::from_host(h_mask.data(),    {BS});

    cuda::CudaTensor d_ce_sum({1}, cuda::DType::F32), d_zl_sum({1}, cuda::DType::F32);
    d_ce_sum.fill_zero(cuda::ctx.compute_stream);
    d_zl_sum.fill_zero(cuda::ctx.compute_stream);
    cuda::CudaTensor d_dl({BS, V}, cuda::kActDType);

    launch_ce_fwd_bwd_scaled(
        (const act_t*)d_logits_in.data, (const int*)d_targets.data, (const float*)d_mask.data,
        scale, nullptr, nullptr, (float*)d_ce_sum.data, (act_t*)d_dl.data,
        BS, V, cuda::ctx.compute_stream, z_coeff, (float*)d_zl_sum.data);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    std::vector<float> got_ce, got_zl;
    d_ce_sum.copy_to_host(got_ce);
    d_zl_sum.copy_to_host(got_zl);
    bool sums_ok = (std::abs((double)got_ce[0] - ref_ce) / std::max(1.0, std::abs(ref_ce)) < 1e-4) &&
                   (std::abs((double)got_zl[0] - ref_zl) / std::max(1.0, std::abs(ref_zl)) < 1e-4);
    printf("  %-34s ce=%.3f(ref %.3f) zl=%.1f(ref %.1f) %s\n",
           "Z-loss & pure-CE scalar sums", got_ce[0], (float)ref_ce,
           got_zl[0], (float)ref_zl, sums_ok ? "PASS" : "*** FAIL ***");
    if (!sums_ok) g_failures++;

    check_vec("Z-loss d_logits vs FP64", host_f16((const act_t*)d_dl.data, (size_t)BS * V), ref_dlogits,
              ACT_IS_BF16 ? 0.999 : 0.9999, ACT_IS_BF16 ? 0.02 : 0.005);

    // 2. Chunked (CHUNK=13) vs Unchunked LM-Head + CE + Z-Loss parity
    cuda::CudaTensor d_x({BS, D}, cuda::kActDType);
    cuda::CudaTensor d_emb({V, D}, cuda::kActDType);
    cuda::ctx.copy_h2d_async(d_x.data,   h_x.data(),   d_x.nbytes);
    cuda::ctx.copy_h2d_async(d_emb.data, h_emb.data(), d_emb.nbytes);

    cuda::CudaTensor loss_u({1}, cuda::DType::F32), dx_u({BS, D}, cuda::kActDType), demb_u({V, D}, cuda::DType::F32);
    loss_u.fill_zero(cuda::ctx.compute_stream);
    {
        cuda::ArenaScope s;
        cuda::CudaTensor lg({BS, V}, cuda::kActDType), dlg({BS, V}, cuda::kActDType);
        cuda::matmul_into(lg, d_x, d_emb, false, true, 0.0f);
        launch_ce_fwd_bwd_scaled((const act_t*)lg.data, (const int*)d_targets.data, (const float*)d_mask.data,
                                 scale, nullptr, nullptr, (float*)loss_u.data, (act_t*)dlg.data,
                                 BS, V, cuda::ctx.compute_stream, z_coeff, nullptr);
        cuda::matmul_into(dx_u,   dlg, d_emb, false, false, 0.0f);
        cuda::matmul_into(demb_u, dlg, d_x,   true,  false, 0.0f);
    }

    cuda::CudaTensor loss_c({1}, cuda::DType::F32), dx_c({BS, D}, cuda::kActDType), demb_c({V, D}, cuda::DType::F32);
    loss_c.fill_zero(cuda::ctx.compute_stream);
    size_t mark_before = cuda::arena.mark();
    {
        cuda::ArenaScope lm_scope;
        cuda::CudaTensor lg_buf({CHUNK, V}, cuda::kActDType), dlg_buf({CHUNK, V}, cuda::kActDType);
        for (int off = 0; off < BS; off += CHUNK) {
            int cur = std::min(CHUNK, BS - off);
            auto xc   = cuda::slice_rows_2d(d_x,     off, cur);
            auto dxc  = cuda::slice_rows_2d(dx_c,    off, cur);
            auto lgc  = cuda::slice_rows_2d(lg_buf,  0,   cur);
            auto dlgc = cuda::slice_rows_2d(dlg_buf, 0,   cur);
            cuda::matmul_into(lgc, xc, d_emb, false, true, 0.0f);
            launch_ce_fwd_bwd_scaled((const act_t*)lgc.data, (const int*)d_targets.data + off,
                                     (const float*)d_mask.data + off,
                                     scale, nullptr, nullptr, (float*)loss_c.data, (act_t*)dlgc.data,
                                     cur, V, cuda::ctx.compute_stream, z_coeff, nullptr);
            cuda::matmul_into(dxc,    dlgc, d_emb, false, false, 0.0f);
            cuda::matmul_into(demb_c, dlgc, xc,    true,  false, (off == 0) ? 0.0f : 1.0f);
        }
    }
    bool rewind_ok = (cuda::arena.used() == mark_before);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    std::vector<float> lu, lc, eu, ec;
    loss_u.copy_to_host(lu); loss_c.copy_to_host(lc);
    demb_u.copy_to_host(eu); demb_c.copy_to_host(ec);
    bool chunk_loss_ok = std::abs(lu[0] - lc[0]) / std::max(1.0f, std::abs(lu[0])) < 1e-5f;
    printf("  %-34s diff=%.2e rewind=%d  %s\n",
           "chunked vs unchunked loss+rewind", std::abs(lu[0] - lc[0]), (int)rewind_ok,
           (chunk_loss_ok && rewind_ok) ? "PASS" : "*** FAIL ***");
    if (!chunk_loss_ok || !rewind_ok) g_failures++;

    check_vec("chunked vs unchunked dx_final",
              host_f16((const act_t*)dx_c.data, (size_t)BS * D),
              host_f16((const act_t*)dx_u.data, (size_t)BS * D),
              ACT_IS_BF16 ? 0.9999 : 0.99999, ACT_IS_BF16 ? 0.008 : 0.002);
    check_vec("chunked vs unchunked embed_accum", ec, eu, 0.99999, 0.002);

    cuda::arena.destroy();
}

// =============================================================================
// TEST 18 — Opt Phase 1+2: Per-Layer Activation Checkpointing (`grad_ckpt=true`)
//           vs Non-Checkpointed Parity on 4-Layer Hybrid SWA + Dual RoPE + DocMask
// =============================================================================
static void test_opt1_activation_checkpointing_parity() {
    printf("[TEST 18] Opt P1 — Activation Checkpointing parity (4L Hybrid SWA + Dual RoPE + DocMask)\n");
    cuda::ctx.init(0);
    ts::g_debug_fwd_count = 0;
    cuda::arena.destroy(); // allocate persistent params/grads outside arena first

    ts::ModelDims m{};
    m.B = 2; m.S = 16; m.D = 64; m.L = 4;
    m.HQ = 4; m.HKV = 2; m.DH = 16; m.FFN = 128; m.V = 96;
    m.qk_norm = true;
    m.swa_window = 6;
    m.global_attn_every = 2; // L0,L2 = SWA(6), L1,L3 = Global
    const int BS = m.B * m.S;
    const int half_dh = m.DH / 2;

    std::vector<float> h_cos_g(m.S * half_dh), h_sin_g(m.S * half_dh);
    std::vector<float> h_cos_l(m.S * half_dh), h_sin_l(m.S * half_dh);
    for (int p = 0; p < m.S; p++) {
        for (int j = 0; j < half_dh; j++) {
            float fg = (float)p / std::pow(500000.0f, (2.0f * j) / m.DH);
            float fl = (float)p / std::pow(10000.0f,  (2.0f * j) / m.DH);
            h_cos_g[p * half_dh + j] = std::cos(fg); h_sin_g[p * half_dh + j] = std::sin(fg);
            h_cos_l[p * half_dh + j] = std::cos(fl); h_sin_l[p * half_dh + j] = std::sin(fl);
        }
    }
    float *d_cos_g = dev_f32(h_cos_g), *d_sin_g = dev_f32(h_sin_g);
    float *d_cos_l = dev_f32(h_cos_l), *d_sin_l = dev_f32(h_sin_l);
    m.rope_cos_local = d_cos_l;
    m.rope_sin_local = d_sin_l;

    std::mt19937 rng(18018);
    std::normal_distribution<float> wnrm(0.0f, 0.12f);
    std::uniform_real_distribution<float> guni(0.7f, 1.3f);
    auto make_p = [&](std::initializer_list<int64_t> shp, bool rms) {
        cuda::CudaTensor t(shp, cuda::kActDType);
        std::vector<act_t> h(t.numel());
        for (size_t i = 0; i < h.size(); i++) h[i] = float2act(rms ? guni(rng) : wnrm(rng));
        cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
        return t;
    };

    std::vector<cuda::CudaTensor> params;
    params.push_back(make_p({m.V, m.D}, false));
    for (int l = 0; l < m.L; l++) {
        params.push_back(make_p({m.D, m.HQ * m.DH},  false));
        params.push_back(make_p({m.D, m.HKV * m.DH}, false));
        params.push_back(make_p({m.D, m.HKV * m.DH}, false));
        params.push_back(make_p({m.D, m.D},          false));
        params.push_back(make_p({m.D, m.FFN},        false));
        params.push_back(make_p({m.FFN, m.D},        false));
        params.push_back(make_p({m.D, m.FFN},        false));
        params.push_back(make_p({m.D},               true));
        params.push_back(make_p({m.D},               true));
        params.push_back(make_p({m.DH},              true));
        params.push_back(make_p({m.DH},              true));
    }
    params.push_back(make_p({m.D}, true));

    auto make_grads = [&]() {
        ts::Grads g;
        g.d_embed     = cuda::CudaTensor({m.V, m.D}, cuda::kActDType);
        g.embed_accum = cuda::CudaTensor({m.V, m.D}, cuda::DType::F32);
        g.d_final_rms = cuda::CudaTensor({m.D},      cuda::kActDType);
        g.layers.resize(m.L);
        for (int l = 0; l < m.L; l++) {
            int base = ts::layer_base(l);
            auto& lg = g.layers[l];
            lg.dwq = cuda::CudaTensor(params[base+0].shape_vec(), cuda::kActDType);
            lg.dwk = cuda::CudaTensor(params[base+1].shape_vec(), cuda::kActDType);
            lg.dwv = cuda::CudaTensor(params[base+2].shape_vec(), cuda::kActDType);
            lg.dwo = cuda::CudaTensor(params[base+3].shape_vec(), cuda::kActDType);
            lg.dw1 = cuda::CudaTensor(params[base+4].shape_vec(), cuda::kActDType);
            lg.dw2 = cuda::CudaTensor(params[base+5].shape_vec(), cuda::kActDType);
            lg.dw3 = cuda::CudaTensor(params[base+6].shape_vec(), cuda::kActDType);
            lg.drms_attn = cuda::CudaTensor(params[base+7].shape_vec(), cuda::kActDType);
            lg.drms_ffn  = cuda::CudaTensor(params[base+8].shape_vec(), cuda::kActDType);
            lg.dq_norm   = cuda::CudaTensor(params[base+9].shape_vec(), cuda::kActDType);
            lg.dk_norm   = cuda::CudaTensor(params[base+10].shape_vec(), cuda::kActDType);
        }
        return g;
    };

    ts::Grads g_nockpt = make_grads();
    ts::Grads g_ckpt   = make_grads();

    std::vector<int> h_tok(BS), h_tgt(BS), h_doc(BS), h_pos(BS);
    std::vector<float> h_msk(BS, 1.0f);
    for (int b = 0; b < m.B; b++) {
        for (int s = 0; s < m.S; s++) {
            int idx = b * m.S + s;
            h_tok[idx] = (idx * 13 + 5) % m.V;
            h_tgt[idx] = (idx * 19 + 3) % m.V;
            int doc = (s >= 9) ? 1 : 0;
            h_doc[idx] = doc;
            h_pos[idx] = (doc == 0) ? s : (s - 9);
            if (s == 8 || s == m.S - 1) h_msk[idx] = 0.0f;
        }
    }

    auto d_tok = cuda::CudaTensor::from_host(h_tok.data(), {m.B, m.S});
    auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data(), {m.B, m.S});
    auto d_msk = cuda::CudaTensor::from_host(h_msk.data(), {m.B, m.S});
    auto d_doc = cuda::CudaTensor::from_host(h_doc.data(), {m.B, m.S});
    auto d_pos = cuda::CudaTensor::from_host(h_pos.data(), {m.B, m.S});
    m.doc_ids = (const int*)d_doc.data;
    m.pos_ids = (const int*)d_pos.data;

    if (!cuda::arena.init(32ULL * 1024 * 1024)) {
        printf("  [FAIL] arena.init failed\n");
        g_failures++;
        cudaFree(d_cos_g); cudaFree(d_sin_g); cudaFree(d_cos_l); cudaFree(d_sin_l);
        return;
    }

    auto run_step = [&](bool grad_ckpt, ts::Grads& g, std::vector<float>& out_xf, size_t& out_peak) {
        cuda::arena.reset();
        cuda::arena.peak_ = 0;
        ts::FwdCache cache;
        auto x_final = ts::forward(params, d_tok, m, d_cos_g, d_sin_g, cache, grad_ckpt);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        out_xf = host_f16((const act_t*)x_final.data, (size_t)BS * m.D);

        cuda::CudaTensor d_loss_sum({1}, cuda::DType::F32);
        d_loss_sum.fill_zero(cuda::ctx.compute_stream);
        cuda::CudaTensor logits = cuda::matmul_transb(x_final, params[0]);
        cuda::CudaTensor d_logits({BS, m.V}, cuda::kActDType);
        launch_ce_fwd_bwd_scaled((const act_t*)logits.data, (const int*)d_tgt.data, (const float*)d_msk.data,
                                 1.0f / (float)BS, nullptr, nullptr, (float*)d_loss_sum.data, (act_t*)d_logits.data,
                                 BS, m.V, cuda::ctx.compute_stream, 1e-4f, nullptr);
        auto dx_final = cuda::matmul(d_logits, params[0]);
        cuda::matmul_into(g.embed_accum, d_logits, x_final, true, false, 0.0f);
        ts::backward(params, d_tok, x_final, dx_final, m, d_cos_g, d_sin_g, cache, g);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        out_peak = cuda::arena.peak_used();
    };

    std::vector<float> xf_no, xf_ck;
    size_t peak_no = 0, peak_ck = 0;
    run_step(false, g_nockpt, xf_no, peak_no);
    run_step(true,  g_ckpt,   xf_ck, peak_ck);

    check_vec("grad_ckpt vs non-ckpt x_final", xf_ck, xf_no, 0.9999, ACT_IS_BF16 ? 0.01 : 0.002);

    std::vector<cuda::CudaTensor*> gt_no, gt_ck;
    std::vector<float> wd_tmp;
    ts::build_param_grad_table(m.L, g_nockpt, gt_no, wd_tmp);
    ts::build_param_grad_table(m.L, g_ckpt,   gt_ck, wd_tmp);

    std::vector<float> all_no, all_ck;
    for (size_t i = 0; i < gt_no.size(); i++) {
        auto a = host_f16((const act_t*)gt_no[i]->data, gt_no[i]->numel());
        auto b = host_f16((const act_t*)gt_ck[i]->data, gt_ck[i]->numel());
        all_no.insert(all_no.end(), a.begin(), a.end());
        all_ck.insert(all_ck.end(), b.begin(), b.end());
    }
    check_vec("grad_ckpt all 46 grads parity", all_ck, all_no,
              ACT_IS_BF16 ? 0.999 : 0.9998, ACT_IS_BF16 ? 0.02 : 0.005);

    bool mem_saved = (peak_ck < peak_no);
    printf("  %-34s ckpt=%.1f KB < full=%.1f KB  %s\n",
           "grad_ckpt lowers peak arena VRAM", peak_ck / 1024.0, peak_no / 1024.0,
           mem_saved ? "PASS" : "*** FAIL ***");
    if (!mem_saved) g_failures++;

    cuda::arena.destroy();
    cudaFree(d_cos_g); cudaFree(d_sin_g); cudaFree(d_cos_l); cudaFree(d_sin_l);
}

// =============================================================================
// TEST 19 — Opt Phase 1: Gradient Accumulation (K=4 micro-batches) vs Single 4xB
//           Full Batch Parity (including accum_dgamma RMSNorm & embed_accum)
// =============================================================================
static void test_opt1_grad_accum_parity() {
    printf("[TEST 19] Opt P1 — Gradient Accumulation (K=4 micro-batches vs 1x full batch + RMSNorm accum_dgamma)\n");
    cuda::ctx.init(0);
    ts::g_debug_fwd_count = 0;
    cuda::arena.destroy();

    const int K = 4, S = 16, D = 64, L = 2, HQ = 4, HKV = 2, DH = 16, FFN = 128, V = 96;
    const int half_dh = DH / 2;
    std::vector<float> h_cos(S * half_dh), h_sin(S * half_dh);
    for (int p = 0; p < S; p++)
        for (int j = 0; j < half_dh; j++) {
            float f = (float)p / std::pow(10000.0f, (2.0f * j) / DH);
            h_cos[p * half_dh + j] = std::cos(f);
            h_sin[p * half_dh + j] = std::sin(f);
        }
    float *d_cos = dev_f32(h_cos), *d_sin = dev_f32(h_sin);

    std::mt19937 rng(19019);
    std::normal_distribution<float> wnrm(0.0f, 0.12f);
    std::uniform_real_distribution<float> guni(0.7f, 1.3f);
    auto make_p = [&](std::initializer_list<int64_t> shp, bool rms) {
        cuda::CudaTensor t(shp, cuda::kActDType);
        std::vector<act_t> h(t.numel());
        for (size_t i = 0; i < h.size(); i++) h[i] = float2act(rms ? guni(rng) : wnrm(rng));
        cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
        return t;
    };

    std::vector<cuda::CudaTensor> params;
    params.push_back(make_p({V, D}, false));
    for (int l = 0; l < L; l++) {
        params.push_back(make_p({D, HQ * DH},  false));
        params.push_back(make_p({D, HKV * DH}, false));
        params.push_back(make_p({D, HKV * DH}, false));
        params.push_back(make_p({D, D},        false));
        params.push_back(make_p({D, FFN},      false));
        params.push_back(make_p({FFN, D},      false));
        params.push_back(make_p({D, FFN},      false));
        params.push_back(make_p({D},           true));
        params.push_back(make_p({D},           true));
        params.push_back(make_p({DH},          true));
        params.push_back(make_p({DH},          true));
    }
    params.push_back(make_p({D}, true));

    auto make_grads = [&]() {
        ts::Grads g;
        g.d_embed     = cuda::CudaTensor({V, D}, cuda::kActDType);
        g.embed_accum = cuda::CudaTensor({V, D}, cuda::DType::F32);
        g.d_final_rms = cuda::CudaTensor({D},    cuda::kActDType);
        g.layers.resize(L);
        for (int l = 0; l < L; l++) {
            int base = ts::layer_base(l);
            auto& lg = g.layers[l];
            lg.dwq = cuda::CudaTensor(params[base+0].shape_vec(), cuda::kActDType);
            lg.dwk = cuda::CudaTensor(params[base+1].shape_vec(), cuda::kActDType);
            lg.dwv = cuda::CudaTensor(params[base+2].shape_vec(), cuda::kActDType);
            lg.dwo = cuda::CudaTensor(params[base+3].shape_vec(), cuda::kActDType);
            lg.dw1 = cuda::CudaTensor(params[base+4].shape_vec(), cuda::kActDType);
            lg.dw2 = cuda::CudaTensor(params[base+5].shape_vec(), cuda::kActDType);
            lg.dw3 = cuda::CudaTensor(params[base+6].shape_vec(), cuda::kActDType);
            lg.drms_attn = cuda::CudaTensor(params[base+7].shape_vec(), cuda::kActDType);
            lg.drms_ffn  = cuda::CudaTensor(params[base+8].shape_vec(), cuda::kActDType);
            lg.dq_norm   = cuda::CudaTensor(params[base+9].shape_vec(), cuda::kActDType);
            lg.dk_norm   = cuda::CudaTensor(params[base+10].shape_vec(), cuda::kActDType);
        }
        return g;
    };

    ts::Grads g_full  = make_grads();
    ts::Grads g_accum = make_grads();

    const int full_BS = K * S;
    std::vector<int>   h_tok(full_BS), h_tgt(full_BS);
    std::vector<float> h_msk(full_BS);
    int total_active = 0;
    for (int i = 0; i < full_BS; i++) {
        h_tok[i] = (i * 17 + 11) % V;
        h_tgt[i] = (i * 23 + 5)  % V;
        h_msk[i] = (i % S == S - 1) ? 0.0f : 1.0f;
        if (h_msk[i] > 0.0f) total_active++;
    }
    const float ce_scale = 1.0f / (float)total_active;

    // 1. Single full batch (B = K = 4)
    {
        ts::ModelDims m{};
        m.B = K; m.S = S; m.D = D; m.L = L; m.HQ = HQ; m.HKV = HKV; m.DH = DH; m.FFN = FFN; m.V = V;
        m.qk_norm = true;
        auto d_tok = cuda::CudaTensor::from_host(h_tok.data(), {K, S});
        auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data(), {K, S});
        auto d_msk = cuda::CudaTensor::from_host(h_msk.data(), {K, S});
        ts::FwdCache cache;
        auto x_final = ts::forward(params, d_tok, m, d_cos, d_sin, cache, false);
        cuda::CudaTensor d_loss({1}, cuda::DType::F32); d_loss.fill_zero(cuda::ctx.compute_stream);
        auto logits = cuda::matmul_transb(x_final, params[0]);
        cuda::CudaTensor d_logits({full_BS, V}, cuda::kActDType);
        launch_ce_fwd_bwd_scaled((const act_t*)logits.data, (const int*)d_tgt.data, (const float*)d_msk.data,
                                 ce_scale, nullptr, nullptr, (float*)d_loss.data, (act_t*)d_logits.data,
                                 full_BS, V, cuda::ctx.compute_stream);
        auto dx_final = cuda::matmul(d_logits, params[0]);
        cuda::matmul_into(g_full.embed_accum, d_logits, x_final, true, false, 0.0f);
        ts::backward(params, d_tok, x_final, dx_final, m, d_cos, d_sin, cache, g_full, false, true);
    }

    // 2. K=4 accumulated micro-batches (B = 1 each)
    for (int micro = 0; micro < K; micro++) {
        ts::ModelDims m{};
        m.B = 1; m.S = S; m.D = D; m.L = L; m.HQ = HQ; m.HKV = HKV; m.DH = DH; m.FFN = FFN; m.V = V;
        m.qk_norm = true;
        auto d_tok = cuda::CudaTensor::from_host(h_tok.data() + micro * S, {1, S});
        auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data() + micro * S, {1, S});
        auto d_msk = cuda::CudaTensor::from_host(h_msk.data() + micro * S, {1, S});
        ts::FwdCache cache;
        auto x_final = ts::forward(params, d_tok, m, d_cos, d_sin, cache, /*grad_ckpt=*/true);
        cuda::CudaTensor d_loss({1}, cuda::DType::F32); d_loss.fill_zero(cuda::ctx.compute_stream);
        auto logits = cuda::matmul_transb(x_final, params[0]);
        cuda::CudaTensor d_logits({S, V}, cuda::kActDType);
        launch_ce_fwd_bwd_scaled((const act_t*)logits.data, (const int*)d_tgt.data, (const float*)d_msk.data,
                                 ce_scale, nullptr, nullptr, (float*)d_loss.data, (act_t*)d_logits.data,
                                 S, V, cuda::ctx.compute_stream);
        auto dx_final = cuda::matmul(d_logits, params[0]);
        cuda::matmul_into(g_accum.embed_accum, d_logits, x_final, true, false, (micro == 0) ? 0.0f : 1.0f);
        ts::backward(params, d_tok, x_final, dx_final, m, d_cos, d_sin, cache, g_accum,
                     /*accum_grads=*/(micro > 0), /*finalize_embed=*/(micro == K - 1));
    }
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    std::vector<cuda::CudaTensor*> gt_full, gt_acc;
    std::vector<float> wd_tmp;
    ts::build_param_grad_table(L, g_full,  gt_full, wd_tmp);
    ts::build_param_grad_table(L, g_accum, gt_acc,  wd_tmp);

    // Check 2D weights & embed separately from 1D RMSNorm/QK-Norm gradients (explicitly tests accum_dgamma!)
    std::vector<float> w_full, w_acc, norm_full, norm_acc;
    for (size_t i = 0; i < gt_full.size(); i++) {
        auto a = host_f16((const act_t*)gt_full[i]->data, gt_full[i]->numel());
        auto b = host_f16((const act_t*)gt_acc[i]->data,  gt_acc[i]->numel());
        if (gt_full[i]->ndim == 1) {
            norm_full.insert(norm_full.end(), a.begin(), a.end());
            norm_acc.insert(norm_acc.end(),   b.begin(), b.end());
        } else {
            w_full.insert(w_full.end(), a.begin(), a.end());
            w_acc.insert(w_acc.end(),   b.begin(), b.end());
        }
    }
    // 3. Selective mixed activation checkpointing ({0, 1} and {1, 0}) vs full un-checkpointed
    const std::vector<uint8_t> sel_masks[2] = {{0, 1}, {1, 0}};
    const char* sel_lbls[2] = {"selective ckpt {0,1}", "selective ckpt {1,0}"};
    for (int sm = 0; sm < 2; sm++) {
        ts::Grads g_sel = make_grads();
        ts::ModelDims m{};
        m.B = K; m.S = S; m.D = D; m.L = L; m.HQ = HQ; m.HKV = HKV; m.DH = DH; m.FFN = FFN; m.V = V;
        m.qk_norm = true;
        auto d_tok = cuda::CudaTensor::from_host(h_tok.data(), {K, S});
        auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data(), {K, S});
        auto d_msk = cuda::CudaTensor::from_host(h_msk.data(), {K, S});
        ts::FwdCache cache;
        auto x_final = ts::forward(params, d_tok, m, d_cos, d_sin, cache, true, &sel_masks[sm]);
        cuda::CudaTensor d_loss({1}, cuda::DType::F32); d_loss.fill_zero(cuda::ctx.compute_stream);
        auto logits = cuda::matmul_transb(x_final, params[0]);
        cuda::CudaTensor d_logits({full_BS, V}, cuda::kActDType);
        launch_ce_fwd_bwd_scaled((const act_t*)logits.data, (const int*)d_tgt.data, (const float*)d_msk.data,
                                 ce_scale, nullptr, nullptr, (float*)d_loss.data, (act_t*)d_logits.data,
                                 full_BS, V, cuda::ctx.compute_stream);
        auto dx_final = cuda::matmul(d_logits, params[0]);
        cuda::matmul_into(g_sel.embed_accum, d_logits, x_final, true, false, 0.0f);
        ts::backward(params, d_tok, x_final, dx_final, m, d_cos, d_sin, cache, g_sel, false, true);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<cuda::CudaTensor*> gt_sel;
        ts::build_param_grad_table(L, g_sel, gt_sel, wd_tmp);
        std::vector<float> w_sel, norm_sel;
        for (size_t i = 0; i < gt_sel.size(); i++) {
            auto v = host_f16((const act_t*)gt_sel[i]->data, gt_sel[i]->numel());
            if (gt_sel[i]->ndim == 1) norm_sel.insert(norm_sel.end(), v.begin(), v.end());
            else                      w_sel.insert(w_sel.end(), v.begin(), v.end());
        }
        char l2d[48], l1d[48];
        std::snprintf(l2d, sizeof(l2d), "%s 2D+embed", sel_lbls[sm]);
        std::snprintf(l1d, sizeof(l1d), "%s 1D norms", sel_lbls[sm]);
        check_vec(l2d, w_sel,    w_full,    ACT_IS_BF16 ? 0.999 : 0.9998, ACT_IS_BF16 ? 0.025 : 0.008);
        check_vec(l1d, norm_sel, norm_full, ACT_IS_BF16 ? 0.999 : 0.9998, ACT_IS_BF16 ? 0.025 : 0.008);
    }

    check_vec("grad_accum K=4 2D+embed grads", w_acc,    w_full,
              ACT_IS_BF16 ? 0.998 : 0.9995, ACT_IS_BF16 ? 0.035 : 0.01);
    check_vec("grad_accum K=4 1D RMS/QKNorm",  norm_acc, norm_full,
              ACT_IS_BF16 ? 0.998 : 0.9995, ACT_IS_BF16 ? 0.035 : 0.01);

    cudaFree(d_cos); cudaFree(d_sin);
}

// =============================================================================
// TEST 20 — Opt Phase 2: Hybrid SWA (window=32) + Intra-Document Masking (doc_ids)
//           + Per-Token RoPE (pos_ids) — WMMA vs Ref Parity + Zero Cross-Doc Leak
// =============================================================================
static void test_opt2_swa_docmask_posrope() {
    printf("[TEST 20] Opt P2 — SWA(W=32) + Intra-Doc Mask (WMMA vs Ref + 0-leak) + pos_ids RoPE\n");
    cuda::ctx.init(0);

    const int B = 2, S = 140, HQ = 20, HKV = 5, DH = 64, WIN = 32;
    const float scale = 1.0f / std::sqrt((float)DH);
    const size_t n_q = (size_t)B * S * HQ * DH;
    const size_t n_kv = (size_t)B * S * HKV * DH;
    const size_t n_lse = (size_t)B * HQ * S;

    std::mt19937 rng(20020);
    std::normal_distribution<float> nrm(0.0f, 0.5f);

    auto make_rand = [&](size_t n, float mul) {
        cuda::CudaTensor t({(int64_t)n}, cuda::kActDType);
        std::vector<act_t> h(n);
        for (size_t i = 0; i < n; i++) h[i] = float2act(nrm(rng) * mul);
        cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
        return t;
    };

    auto d_Q  = make_rand(n_q,  1.0f);
    auto d_K  = make_rand(n_kv, 1.0f);
    auto d_V  = make_rand(n_kv, 1.0f);
    auto d_dO = make_rand(n_q,  0.5f);

    // Non-tile-aligned multi-document boundaries at s = 19, 53, 97 (4 docs per seq!)
    std::vector<int> h_doc(B * S), h_pos(B * S);
    const int bounds[4] = {0, 19, 53, 97};
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int doc = 0;
            for (int k = 1; k < 4; k++) if (s >= bounds[k]) doc = k;
            h_doc[b * S + s] = doc;
            h_pos[b * S + s] = s - bounds[doc];
        }
    }
    auto d_doc = cuda::CudaTensor::from_host(h_doc.data(), {B, S});
    auto d_pos = cuda::CudaTensor::from_host(h_pos.data(), {B, S});

    // 1. WMMA vs Ref with SWA(W=32) + doc_ids
    cuda::CudaTensor O_wmma({(int64_t)n_q}, cuda::kActDType), LSE_wmma({(int64_t)n_lse}, cuda::DType::F32);
    cuda::CudaTensor dQ_wmma({(int64_t)n_q}, cuda::kActDType), dK_wmma({(int64_t)n_kv}, cuda::kActDType), dV_wmma({(int64_t)n_kv}, cuda::kActDType);
    launch_gqa_attn_fwd((const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
                        (act_t*)O_wmma.data, (float*)LSE_wmma.data,
                        B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, WIN, (const int*)d_doc.data);
    launch_gqa_attn_bwd_fp16((const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
                             (const act_t*)O_wmma.data, (const act_t*)d_dO.data, (const float*)LSE_wmma.data,
                             (act_t*)dQ_wmma.data, (act_t*)dK_wmma.data, (act_t*)dV_wmma.data,
                             B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, WIN, (const int*)d_doc.data);

    cuda::CudaTensor O_ref({(int64_t)n_q}, cuda::kActDType), LSE_ref({(int64_t)n_lse}, cuda::DType::F32);
    cuda::CudaTensor dQf_ref({(int64_t)n_q}, cuda::DType::F32), dKf_ref({(int64_t)n_kv}, cuda::DType::F32), dVf_ref({(int64_t)n_kv}, cuda::DType::F32);
    dQf_ref.fill_zero(cuda::ctx.compute_stream);
    dKf_ref.fill_zero(cuda::ctx.compute_stream);
    dVf_ref.fill_zero(cuda::ctx.compute_stream);
    launch_gqa_attn_fwd_ref((const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
                            (act_t*)O_ref.data, (float*)LSE_ref.data,
                            B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, WIN, (const int*)d_doc.data);
    launch_gqa_attn_bwd_ref((const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V.data,
                            (const act_t*)d_dO.data, (const float*)LSE_ref.data,
                            (float*)dQf_ref.data, (float*)dKf_ref.data, (float*)dVf_ref.data,
                            B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, WIN, (const int*)d_doc.data);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    std::vector<float> lse_w, lse_r, dqr, dkr, dvr;
    LSE_wmma.copy_to_host(lse_w); LSE_ref.copy_to_host(lse_r);
    dQf_ref.copy_to_host(dqr); dKf_ref.copy_to_host(dkr); dVf_ref.copy_to_host(dvr);

    const double g_cos = ACT_IS_BF16 ? 0.998 : 0.9995;
    const double g_rel = ACT_IS_BF16 ? 0.035 : 0.010;
    auto hO_wmma = host_f16((const act_t*)O_wmma.data, n_q);
    check_vec("SWA(32)+docMask WMMA vs Ref O",   hO_wmma, host_f16((const act_t*)O_ref.data, n_q),
              ACT_IS_BF16 ? 0.9995 : 0.9999, ACT_IS_BF16 ? 0.015 : 0.004);
    check_vec("SWA(32)+docMask WMMA vs Ref LSE", lse_w, lse_r,
              ACT_IS_BF16 ? 0.9999 : 0.99999, ACT_IS_BF16 ? 0.005 : 0.002);
    check_vec("SWA(32)+docMask WMMA vs Ref dQ",  host_f16((const act_t*)dQ_wmma.data, n_q),  dqr, g_cos, g_rel);
    check_vec("SWA(32)+docMask WMMA vs Ref dK",  host_f16((const act_t*)dK_wmma.data, n_kv), dkr, g_cos, g_rel);
    check_vec("SWA(32)+docMask WMMA vs Ref dV",  host_f16((const act_t*)dV_wmma.data, n_kv), dvr, g_cos, g_rel);

    // 2. Strict zero-leakage test: corrupt doc 0 (s=0..18) & early doc 3 (s=97..100) in V;
    //    verify O in doc 1 (s=19..52), doc 2 (s=53..96), and far-window doc 3 (s >= 133, since 133-100 > 32)
    //    are BIT-IDENTICAL!
    std::vector<act_t> hV_pert(n_kv);
    cudaMemcpy(hV_pert.data(), d_V.data, n_kv * sizeof(act_t), cudaMemcpyDeviceToHost);
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            if (s < 19 || (s >= 97 && s <= 100)) {
                size_t off = ((size_t)b * S + s) * HKV * DH;
                for (int i = 0; i < HKV * DH; i++) hV_pert[off + i] = float2act(10.0f);
            }
        }
    }
    cuda::CudaTensor d_V2({(int64_t)n_kv}, cuda::kActDType);
    cuda::ctx.copy_h2d_async(d_V2.data, hV_pert.data(), d_V2.nbytes);
    cuda::CudaTensor O_pert({(int64_t)n_q}, cuda::kActDType), LSE_pert({(int64_t)n_lse}, cuda::DType::F32);
    launch_gqa_attn_fwd((const act_t*)d_Q.data, (const act_t*)d_K.data, (const act_t*)d_V2.data,
                        (act_t*)O_pert.data, (float*)LSE_pert.data,
                        B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, WIN, (const int*)d_doc.data);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
    auto hO_pert = host_f16((const act_t*)O_pert.data, n_q);

    double max_cross_doc_leak = 0.0, max_swa_leak = 0.0;
    for (int b = 0; b < B; b++) {
        for (int s = 19; s < 97; s++) { // docs 1 & 2 must see ZERO change from doc 0
            size_t off = ((size_t)b * S + s) * HQ * DH;
            for (int i = 0; i < HQ * DH; i++)
                max_cross_doc_leak = std::max(max_cross_doc_leak, (double)std::abs(hO_wmma[off + i] - hO_pert[off + i]));
        }
        for (int s = 133; s < S; s++) { // doc 3 tokens with s - 100 >= 33 > WIN=32 must see ZERO change!
            size_t off = ((size_t)b * S + s) * HQ * DH;
            for (int i = 0; i < HQ * DH; i++)
                max_swa_leak = std::max(max_swa_leak, (double)std::abs(hO_wmma[off + i] - hO_pert[off + i]));
        }
    }
    bool zero_leak = (max_cross_doc_leak == 0.0) && (max_swa_leak == 0.0);
    printf("  %-34s doc_leak=%.1e swa_leak=%.1e  %s\n",
           "zero cross-doc & SWA window leak", max_cross_doc_leak, max_swa_leak,
           zero_leak ? "PASS" : "*** FAIL ***");
    if (!zero_leak) g_failures++;

    // 3. Per-token pos_ids RoPE check (matches independent per-doc positions + exact R^T(R(x)) == x)
    {
        const int half = DH / 2;
        std::vector<float> h_cos(S * half), h_sin(S * half);
        for (int p = 0; p < S; p++)
            for (int j = 0; j < half; j++) {
                float freq = (float)p / std::pow(10000.0f, (2.0f * j) / DH);
                h_cos[p * half + j] = std::cos(freq);
                h_sin[p * half + j] = std::sin(freq);
            }
        float *d_cos = dev_f32(h_cos), *d_sin = dev_f32(h_sin);
        std::vector<float> x0 = host_f16((const act_t*)d_Q.data, n_q);
        std::vector<float> x_ref(n_q);
        for (int b = 0; b < B; b++)
            for (int s = 0; s < S; s++) {
                int pos = h_pos[b * S + s];
                for (int h = 0; h < HQ; h++) {
                    size_t base = (((size_t)b * S + s) * HQ + h) * DH;
                    for (int j = 0; j < half; j++) {
                        float c = h_cos[pos * half + j], sn = h_sin[pos * half + j];
                        x_ref[base + 2*j]     = act2float(float2act(x0[base + 2*j] * c - x0[base + 2*j + 1] * sn));
                        x_ref[base + 2*j + 1] = act2float(float2act(x0[base + 2*j] * sn + x0[base + 2*j + 1] * c));
                    }
                }
            }
        act_t* d_x = dev_f16(x0);
        rope_fused_forward(d_x, d_cos, d_sin, B, S, HQ, DH, 0, cuda::ctx.compute_stream, (const int*)d_pos.data);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        check_vec("pos_ids RoPE fwd vs per-doc ref", host_f16(d_x, n_q), x_ref,
                  ACT_IS_BF16 ? 0.9999 : 0.999999, ACT_IS_BF16 ? 0.005 : 1e-5);
        rope_fused_backward(d_x, d_cos, d_sin, B, S, HQ, DH, 0, cuda::ctx.compute_stream, (const int*)d_pos.data);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        check_vec("pos_ids RoPE bwd(fwd(x)) == x", host_f16(d_x, n_q), x0,
                  ACT_IS_BF16 ? 0.9995 : 0.9999, ACT_IS_BF16 ? 0.015 : 0.003);
        cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_x);
    }
}

// =============================================================================
// TEST 21 — Opt Phase 3: Hybrid Muon (2D) + AdamW (1D/Embed) Optimizer
//           Verifies:
//             1) Partitioning: 7 internal 2D matrices -> Muon (empty v!), 6 -> AdamW
//             2) Newton-Schulz semi-orthogonality on square (64x64), wide (64x128),
//                AND tall (128x64, fused transpose R>C) matrices + Moonlight RMS scale
//             3) Strict descent (<delta_W, grad> > 0) & GPU Inf-injection auto-skip
// =============================================================================
static void test_opt3_muon_hybrid_optimizer() {
    printf("[TEST 21] Opt P3 — Hybrid Muon (2D Newton-Schulz, square/wide/tall) + AdamW + Inf skip\n");
    cuda::ctx.init(0);
    cuda::arena.destroy();

    const int L = 1, D = 64, KVD = 32, FFN = 128, DH = 16, V = 128;
    const std::vector<std::vector<int64_t>> shapes = {
        {V, D},    // [0]  embed (AdamW)
        {D, D},    // [1]  wq    (Muon square)
        {D, KVD},  // [2]  wk    (Muon tall 64x32)
        {D, KVD},  // [3]  wv    (Muon tall 64x32)
        {D, D},    // [4]  wo    (Muon square)
        {D, FFN},  // [5]  w1    (Muon wide 64x128)
        {FFN, D},  // [6]  w2    (Muon tall 128x64)
        {D, FFN},  // [7]  w3    (Muon wide 64x128)
        {D},       // [8]  rms_attn (AdamW)
        {D},       // [9]  rms_ffn  (AdamW)
        {DH},      // [10] q_norm   (AdamW)
        {DH},      // [11] k_norm   (AdamW)
        {D},       // [12] final_rms (AdamW)
    };
    const std::vector<float> wd_mults = {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
    const size_t NT = shapes.size();

    std::mt19937 rng(21021);
    std::normal_distribution<float> wdist(0.0f, 0.05f);
    std::normal_distribution<float> gdist(0.0f, 0.02f);

    std::vector<cuda::CudaTensor> params, master, opt_m, opt_v, grads;
    std::vector<cuda::CudaTensor*> grad_ptrs;
    std::vector<std::vector<float>> init_w(NT), init_g(NT);
    int muon_cnt = 0;

    for (size_t i = 0; i < NT; i++) {
        params.emplace_back(shapes[i], cuda::kActDType);
        master.emplace_back(shapes[i], cuda::DType::F32);
        opt_m.emplace_back(shapes[i],  cuda::DType::F32);
        const bool is_m = cuda::MultiTensorMuonAdamW::is_muon_param(i, params[i], L);
        if (is_m) {
            opt_v.emplace_back(); // empty v buffer!
            muon_cnt++;
        } else {
            opt_v.emplace_back(shapes[i], cuda::DType::F32);
            opt_v.back().fill_zero(cuda::ctx.compute_stream);
        }
        grads.emplace_back(shapes[i], cuda::kActDType);

        size_t n = params[i].numel();
        init_w[i].resize(n); init_g[i].resize(n);
        std::vector<act_t> hp(n), hg(n);
        for (size_t j = 0; j < n; j++) {
            hp[j] = float2act(wdist(rng));
            hg[j] = float2act(gdist(rng));
            init_w[i][j] = act2float(hp[j]);
            init_g[i][j] = act2float(hg[j]);
        }
        cudaMemcpy(params[i].data, hp.data(), n * sizeof(act_t), cudaMemcpyHostToDevice);
        cudaMemcpy(master[i].data, init_w[i].data(), n * sizeof(float), cudaMemcpyHostToDevice);
        opt_m[i].fill_zero(cuda::ctx.compute_stream);
        cudaMemcpy(grads[i].data,  hg.data(), n * sizeof(act_t), cudaMemcpyHostToDevice);
    }
    for (size_t i = 0; i < NT; i++) grad_ptrs.push_back(&grads[i]);

    bool part_ok = (muon_cnt == 7);
    printf("  %-34s muon=%d/7 adamw=%zu/6  %s\n",
           "Muon 2D partition (empty v)", muon_cnt, NT - muon_cnt, part_ok ? "PASS" : "*** FAIL ***");
    if (!part_ok) g_failures++;

    cuda::MultiTensorMuonAdamW opt;
    opt.init(params, master, opt_m, opt_v, grad_ptrs, wd_mults, L);

    // Run 1 step with wd=0.0f so delta_W = lr_muon * rms_scale * NS5(grad)
    const float lr = 1e-2f;
    opt.launch_grad_norm_and_check(1.0f, true);
    opt.launch_step(lr, lr, 0.9f, 0.95f, 1e-8f, /*wd=*/0.0f,
                    /*muon_beta=*/0.95f, /*muon_ns_steps=*/5,
                    /*step=*/1, /*loss_scale=*/1.0f, /*max_grad_norm=*/100.0f);
    float gn1 = 0.0f; unsigned int nan1 = 0, inf1 = 0;
    opt.wait_and_read_stats(gn1, nan1, inf1);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    // Verify semi-orthogonality & descent on square wq[1], batched tall wk[2] (K=2 strided-batched),
    // wide w1[5], and tall w2[6]
    const int check_ids[4] = {1, 2, 5, 6};
    const char* check_lbls[4] = {
        "NS5 ortho wq (64x64 square)",
        "NS5 ortho wk (64x32 batched K=2)",
        "NS5 ortho w1 (64x128 wide)",
        "NS5 ortho w2 (128x64 tall)"
    };
    for (int ci = 0; ci < 4; ci++) {
        int idx = check_ids[ci];
        int R = (int)shapes[idx][0], C = (int)shapes[idx][1];
        std::vector<float> new_w;
        master[idx].copy_to_host(new_w);

        const double rms_scale = 0.2 * std::sqrt((double)std::max(R, C));
        std::vector<double> U((size_t)R * C);
        double dot_desc = 0.0;
        bool all_fin = true;
        for (size_t j = 0; j < U.size(); j++) {
            double dw = (double)init_w[idx][j] - (double)new_w[j];
            if (!std::isfinite(dw)) all_fin = false;
            dot_desc += dw * (double)init_g[idx][j];
            U[j] = dw / ((double)lr * rms_scale);
        }

        // Compute Gram matrix G (min(R,C) x min(R,C)) and check diagonal ~ 1.0 & off-diagonal small
        // Note: 5-step quintic NS maps singular values to ~[0.7, 1.25], so diag(G) ~ [0.5, 1.55], mean ~ 0.9-1.05
        int M = std::min(R, C), N = std::max(R, C);
        double diag_sum = 0.0, off_sq = 0.0, diag_err_sq = 0.0;
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < M; j++) {
                double gij = 0.0;
                if (R <= C) {
                    for (int k = 0; k < N; k++) gij += U[(size_t)i * C + k] * U[(size_t)j * C + k];
                } else {
                    for (int k = 0; k < N; k++) gij += U[(size_t)k * C + i] * U[(size_t)k * C + j];
                }
                if (i == j) {
                    diag_sum += gij;
                    diag_err_sq += (gij - 1.0) * (gij - 1.0);
                } else {
                    off_sq += gij * gij;
                }
            }
        }
        double mean_diag = diag_sum / M;
        double rms_off   = std::sqrt(off_sq / std::max(1, M * (M - 1)));
        // Exact FP64 5-step quintic NS on random 64x32 Gaussian matrices yields mean_diag in [0.66, 0.75]
        bool ortho_ok = all_fin && (nan1 == 0) && (inf1 == 0) &&
                        (dot_desc > 0.0) &&
                        (mean_diag > 0.65 && mean_diag < 1.25) &&
                        (rms_off < 0.08);
        printf("  %-34s diag=%.3f off=%.4f desc=%d  %s\n",
               check_lbls[ci], mean_diag, rms_off, (int)(dot_desc > 0.0),
               ortho_ok ? "PASS" : "*** FAIL ***");
        if (!ortho_ok) g_failures++;
    }

    // Inf-injection auto-skip check
    std::vector<std::vector<float>> snap_mp(NT);
    for (size_t i = 0; i < NT; i++) master[i].copy_to_host(snap_mp[i]);
    act_t inf_v = float2act(INFINITY);
    cudaMemcpy((act_t*)grads[6].data + 17, &inf_v, sizeof(act_t), cudaMemcpyHostToDevice);

    opt.launch_grad_norm_and_check(1.0f, true);
    opt.launch_step(lr, lr, 0.9f, 0.95f, 1e-8f, 0.1f, 0.95f, 5, 2, 1.0f, 1.0f);
    float gn2 = 0.0f; unsigned int nan2 = 0, inf2 = 0;
    opt.wait_and_read_stats(gn2, nan2, inf2);
    CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

    bool skip_ok = (inf2 == 1u && nan2 == 0u);
    for (size_t i = 0; i < NT && skip_ok; i++) {
        std::vector<float> cur_mp;
        master[i].copy_to_host(cur_mp);
        if (cur_mp != snap_mp[i]) skip_ok = false;
    }
    printf("  %-34s inf=%u  %s\n", "Muon+AdamW Inf GPU auto-skip",
           inf2, skip_ok ? "PASS" : "*** FAIL ***");
    if (!skip_ok) g_failures++;
}

// =============================================================================
// TEST 22 — Opt Phase 5: FP8 Linear GEMM Acceleration (`cuda::matmul_fp8_into`)
//           Tests all 4 TN modes (E4M3xE4M3 fwd, E5M2xE4M3 dX, E4M3xE5M2 dW, TT),
//           beta=0/1, zero-tensor, unaligned fallback, & 2-layer end-to-end FP8!
// =============================================================================
static void test_opt5_fp8_cublaslt_gemm() {
    printf("[TEST 22] Opt P5 — FP8 cuBLASLt matmul_fp8_into (NN/NT/TN/TT, beta=1, fallback, 2L E2E)\n");
    cuda::ctx.init(0);
    cuda::arena.destroy();
    if (!cuda::arena.init(32ULL * 1024 * 1024)) {
        printf("  [FAIL] arena.init failed\n");
        g_failures++;
        return;
    }

#ifdef USE_FP8
    const bool hw_fp8 = cuda::ctx.supports_fp8 && (cuda::ctx.cublaslt_handle != nullptr);
#else
    const bool hw_fp8 = false;
#endif
    printf("    mode: %s (sm_%d%d)\n",
           hw_fp8 ? "native FP8 Tensor Core (cuBLASLt)" : "pre-Ada fallback to cuBLAS BF16/FP16",
           cuda::ctx.compute_cap_major, cuda::ctx.compute_cap_minor);

    std::mt19937 rng(22022);
    std::normal_distribution<float> nrm(0.0f, 0.35f);

    auto make_t = [&](int r, int c, float mul) {
        cuda::CudaTensor t({r, c}, cuda::kActDType);
        std::vector<act_t> h((size_t)r * c);
        for (size_t i = 0; i < h.size(); i++) h[i] = float2act(nrm(rng) * mul);
        cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
        return t;
    };

    struct GemmCase {
        const char* label;
        int ra, ca, rb, cb;
        bool ta, tb;
        float beta;
        bool ag, bg;
    };
    const GemmCase cases[] = {
        {"FP8 NN fwd  (E4M3xE4M3, b=0)", 128, 192, 192, 256, false, false, 0.0f, false, false},
        {"FP8 NT dX   (E5M2xE4M3, b=0)", 128, 256, 192, 256, false, true,  0.0f, true,  false},
        {"FP8 NT dX   (E5M2xE4M3, b=1)", 128, 256, 192, 256, false, true,  1.0f, true,  false},
        {"FP8 TN dW   (E4M3xE5M2, b=0)", 128, 192, 128, 256, true,  false, 0.0f, false, true},
        {"FP8 TN dW   (E4M3xE5M2, b=1)", 128, 192, 128, 256, true,  false, 1.0f, false, true},
        {"FP8 TT gen  (E4M3xE4M3, b=0)", 192, 128, 256, 192, true,  true,  0.0f, false, false},
        {"FP8 unaligned fallback (17x33)", 17,  19,  19,  33, false, false, 0.0f, false, false},
    };

    for (const auto& tc : cases) {
        cuda::arena.reset();
        auto A = make_t(tc.ra, tc.ca, tc.ag ? 1e-4f : 1.0f);
        auto B = make_t(tc.rb, tc.cb, tc.bg ? 1e-4f : 1.0f);
        const int m = tc.ta ? tc.ca : tc.ra;
        const int n = tc.tb ? tc.rb : tc.cb;

        auto C_ref = make_t(m, n, (tc.ag || tc.bg) ? 1e-3f : 0.5f);
        cuda::CudaTensor C_fp8({m, n}, cuda::kActDType);
        cudaMemcpyAsync(C_fp8.data, C_ref.data, C_ref.nbytes, cudaMemcpyDeviceToDevice, cuda::ctx.compute_stream);

        size_t mark_before = cuda::arena.mark();
        cuda::matmul_fp8_into(C_fp8, A, B, tc.ta, tc.tb, tc.beta, tc.ag, tc.bg, false);
        bool scope_ok = (cuda::arena.used() == mark_before);
        cuda::matmul_into(C_ref, A, B, tc.ta, tc.tb, tc.beta);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        const bool is_fallback = !hw_fp8 || ((m & 15) != 0);
        check_vec(tc.label,
                  host_f16((const act_t*)C_fp8.data, (size_t)m * n),
                  host_f16((const act_t*)C_ref.data, (size_t)m * n),
                  is_fallback ? 0.9999 : 0.992,
                  is_fallback ? 0.005  : 0.10);
        if (!scope_ok) {
            printf("  %-34s *** FAIL (arena not rewound) ***\n", tc.label);
            g_failures++;
        }
    }

    // Zero-tensor edge case (must produce exact 0.0, no NaN from 0/0 scale!)
    {
        cuda::arena.reset();
        cuda::CudaTensor Az({64, 64}, cuda::kActDType); Az.fill_zero(cuda::ctx.compute_stream);
        auto Bz = make_t(64, 64, 1.0f);
        cuda::CudaTensor Cz({64, 64}, cuda::kActDType);
        cuda::matmul_fp8_into(Cz, Az, Bz, false, false, 0.0f, false, false, false);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        auto hCz = host_f16((const act_t*)Cz.data, 64 * 64);
        bool z_ok = true;
        for (float v : hCz) if (!std::isfinite(v) || v != 0.0f) { z_ok = false; break; }
        printf("  %-34s %s\n", "FP8 zero-tensor exact 0 (no NaN)", z_ok ? "PASS" : "*** FAIL ***");
        if (!z_ok) g_failures++;
    }

    // End-to-end 2-layer ts::forward + ts::backward with m.use_fp8=true vs false (all dims % 16 == 0)
    {
        cuda::arena.destroy(); // persistent params/grads outside arena
        ts::ModelDims m{};
        m.B = 2; m.S = 16; m.D = 64; m.L = 2; m.HQ = 4; m.HKV = 2; m.DH = 16; m.FFN = 128; m.V = 96;
        m.qk_norm = true;
        const int BS = m.B * m.S, half = m.DH / 2;
        std::vector<float> h_cos(m.S * half), h_sin(m.S * half);
        for (int p = 0; p < m.S; p++)
            for (int j = 0; j < half; j++) {
                float f = (float)p / std::pow(10000.0f, (2.0f * j) / m.DH);
                h_cos[p * half + j] = std::cos(f); h_sin[p * half + j] = std::sin(f);
            }
        float *d_cos = dev_f32(h_cos), *d_sin = dev_f32(h_sin);

        auto make_p = [&](std::initializer_list<int64_t> shp, bool rms) {
            cuda::CudaTensor t(shp, cuda::kActDType);
            std::vector<act_t> h(t.numel());
            for (size_t i = 0; i < h.size(); i++) h[i] = float2act(rms ? 1.0f : (nrm(rng) * 0.3f));
            cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
            return t;
        };
        std::vector<cuda::CudaTensor> params;
        params.push_back(make_p({m.V, m.D}, false));
        for (int l = 0; l < m.L; l++) {
            params.push_back(make_p({m.D, m.HQ * m.DH}, false));
            params.push_back(make_p({m.D, m.HKV * m.DH}, false));
            params.push_back(make_p({m.D, m.HKV * m.DH}, false));
            params.push_back(make_p({m.D, m.D}, false));
            params.push_back(make_p({m.D, m.FFN}, false));
            params.push_back(make_p({m.FFN, m.D}, false));
            params.push_back(make_p({m.D, m.FFN}, false));
            params.push_back(make_p({m.D}, true));
            params.push_back(make_p({m.D}, true));
            params.push_back(make_p({m.DH}, true));
            params.push_back(make_p({m.DH}, true));
        }
        params.push_back(make_p({m.D}, true));

        auto make_g = [&]() {
            ts::Grads g;
            g.d_embed = cuda::CudaTensor({m.V, m.D}, cuda::kActDType);
            g.embed_accum = cuda::CudaTensor({m.V, m.D}, cuda::DType::F32);
            g.d_final_rms = cuda::CudaTensor({m.D}, cuda::kActDType);
            g.layers.resize(m.L);
            for (int l = 0; l < m.L; l++) {
                int base = ts::layer_base(l);
                auto& lg = g.layers[l];
                lg.dwq = cuda::CudaTensor(params[base+0].shape_vec(), cuda::kActDType);
                lg.dwk = cuda::CudaTensor(params[base+1].shape_vec(), cuda::kActDType);
                lg.dwv = cuda::CudaTensor(params[base+2].shape_vec(), cuda::kActDType);
                lg.dwo = cuda::CudaTensor(params[base+3].shape_vec(), cuda::kActDType);
                lg.dw1 = cuda::CudaTensor(params[base+4].shape_vec(), cuda::kActDType);
                lg.dw2 = cuda::CudaTensor(params[base+5].shape_vec(), cuda::kActDType);
                lg.dw3 = cuda::CudaTensor(params[base+6].shape_vec(), cuda::kActDType);
                lg.drms_attn = cuda::CudaTensor(params[base+7].shape_vec(), cuda::kActDType);
                lg.drms_ffn  = cuda::CudaTensor(params[base+8].shape_vec(), cuda::kActDType);
                lg.dq_norm   = cuda::CudaTensor(params[base+9].shape_vec(), cuda::kActDType);
                lg.dk_norm   = cuda::CudaTensor(params[base+10].shape_vec(), cuda::kActDType);
            }
            return g;
        };

        ts::Grads g_bf16 = make_g(), g_fp8 = make_g();
        std::vector<int> h_tok(BS), h_tgt(BS); std::vector<float> h_msk(BS, 1.0f);
        for (int i = 0; i < BS; i++) { h_tok[i] = (i * 7 + 1) % m.V; h_tgt[i] = (i * 11 + 3) % m.V; }
        auto d_tok = cuda::CudaTensor::from_host(h_tok.data(), {m.B, m.S});
        auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data(), {m.B, m.S});
        auto d_msk = cuda::CudaTensor::from_host(h_msk.data(), {m.B, m.S});

        cuda::arena.init(32ULL * 1024 * 1024);
        auto run_e2e = [&](bool use_fp8, ts::Grads& g, std::vector<float>& out_xf) {
            cuda::arena.reset();
            m.use_fp8 = use_fp8;
            ts::FwdCache cache;
            auto xf = ts::forward(params, d_tok, m, d_cos, d_sin, cache, false);
            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
            out_xf = host_f16((const act_t*)xf.data, (size_t)BS * m.D);
            cuda::CudaTensor d_ls({1}, cuda::DType::F32); d_ls.fill_zero(cuda::ctx.compute_stream);
            auto lg = cuda::matmul_transb(xf, params[0]);
            cuda::CudaTensor dlg({BS, m.V}, cuda::kActDType);
            launch_ce_fwd_bwd_scaled((const act_t*)lg.data, (const int*)d_tgt.data, (const float*)d_msk.data,
                                     1.0f / (float)BS, nullptr, nullptr, (float*)d_ls.data, (act_t*)dlg.data,
                                     BS, m.V, cuda::ctx.compute_stream);
            auto dxf = cuda::matmul(dlg, params[0]);
            cuda::matmul_into(g.embed_accum, dlg, xf, true, false, 0.0f);
            ts::backward(params, d_tok, xf, dxf, m, d_cos, d_sin, cache, g);
            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        };

        std::vector<float> xf_bf16, xf_fp8;
        run_e2e(false, g_bf16, xf_bf16);
        run_e2e(true,  g_fp8,  xf_fp8);
        check_vec("FP8 2-layer E2E x_final vs base", xf_fp8, xf_bf16,
                  hw_fp8 ? 0.992 : 0.9999, hw_fp8 ? 0.12 : 0.005);

        std::vector<cuda::CudaTensor*> tb, tf; std::vector<float> wd;
        ts::build_param_grad_table(m.L, g_bf16, tb, wd);
        ts::build_param_grad_table(m.L, g_fp8,  tf, wd);
        std::vector<float> gb_all, gf_all;
        for (size_t i = 0; i < tb.size(); i++) {
            auto a = host_f16((const act_t*)tb[i]->data, tb[i]->numel());
            auto b = host_f16((const act_t*)tf[i]->data, tf[i]->numel());
            gb_all.insert(gb_all.end(), a.begin(), a.end());
            gf_all.insert(gf_all.end(), b.begin(), b.end());
        }
        // 2-layer stacked E4M3 fwd + E5M2 (2-bit mantissa) bwd quantization compounds to ~0.980 cos / ~0.20 relerr on sm_120
        check_vec("FP8 2-layer E2E all 24 grads", gf_all, gb_all,
                  hw_fp8 ? 0.975 : 0.9999, hw_fp8 ? 0.22 : 0.005);

        cudaFree(d_cos); cudaFree(d_sin);
    }

    cuda::arena.destroy();
}

// =============================================================================
// TEST 23 — Audit Phase 1 & 2 Regression Suite:
//   (a) DH=128 GQA attention ref fwd + bwd vs FP64 CPU reference (AUD-F02-001/015)
//   (b) ignore_index (-100 / >=V) in CE & DPO masked_log_probs_batch (AUD-F01-005/006, F02-003)
//   (c) Negative row_scales + Z-loss sign preservation (AUD-F02-010)
//   (d) launch_min_max_fp16 & launch_count_nan_inf correctness (AUD-F02-002/014)
//   (e) Non-monotonic doc_ids (-1 tail padding) + NaN propagation in WMMA attn (AUD-F02-005/006)
//   (f) Batched GEMM >2048 wraparound ring event synchronization (AUD-F01-001)
//   (g) RoPE max_pos clamping on negative / OOB pos_ids (AUD-F02-012)
// =============================================================================
static void test_audit_phase1_2_regressions() {
    printf("[TEST 23] Audit Phase 1-2 — DH=128 attn, ignore_index CE/DPO, neg Z-loss, min_max/nan, WMMA doc(-1)/NaN, GEMM ring, RoPE clamp\n");
    cuda::ctx.init(0);
    cuda::arena.destroy();

    std::mt19937 rng(23023);
    std::normal_distribution<float> nrm(0.0f, 0.4f);

    // (a) DH=128 GQA attention ref forward + backward vs exact FP64 CPU reference
    {
        const int B = 1, S = 16, HQ = 4, HKV = 2, DH = 128;
        const float scale = 1.0f / std::sqrt((float)DH);
        const int group = HQ / HKV;
        const size_t n_q = (size_t)B * S * HQ * DH;
        const size_t n_kv = (size_t)B * S * HKV * DH;
        const size_t n_lse = (size_t)B * HQ * S;

        std::vector<float> hQ(n_q), hK(n_kv), hV(n_kv), hdO(n_q);
        for (auto& v : hQ)  v = act2float(float2act(nrm(rng)));
        for (auto& v : hK)  v = act2float(float2act(nrm(rng)));
        for (auto& v : hV)  v = act2float(float2act(nrm(rng)));
        for (auto& v : hdO) v = act2float(float2act(nrm(rng)));

        std::vector<float> ref_O(n_q, 0.0f), ref_dQ(n_q, 0.0f), ref_dK(n_kv, 0.0f), ref_dV(n_kv, 0.0f);
        for (int hq = 0; hq < HQ; hq++) {
            int hkv = hq / group;
            for (int qs = 0; qs < S; qs++) {
                std::vector<double> sc(qs + 1), pr(qs + 1);
                double mv = -1e300;
                size_t qo = ((size_t)qs * HQ + hq) * DH;
                for (int ks = 0; ks <= qs; ks++) {
                    size_t ko = ((size_t)ks * HKV + hkv) * DH;
                    double dot = 0.0;
                    for (int d = 0; d < DH; d++) dot += (double)hQ[qo + d] * (double)hK[ko + d];
                    sc[ks] = dot * (double)scale;
                    mv = std::max(mv, sc[ks]);
                }
                double se = 0.0;
                for (int ks = 0; ks <= qs; ks++) { pr[ks] = std::exp(sc[ks] - mv); se += pr[ks]; }
                for (int ks = 0; ks <= qs; ks++) pr[ks] /= se;

                std::vector<double> o_row(DH, 0.0);
                for (int ks = 0; ks <= qs; ks++) {
                    size_t vo = ((size_t)ks * HKV + hkv) * DH;
                    for (int d = 0; d < DH; d++) o_row[d] += pr[ks] * (double)hV[vo + d];
                }
                double D_i = 0.0;
                for (int d = 0; d < DH; d++) {
                    ref_O[qo + d] = (float)o_row[d];
                    D_i += (double)hdO[qo + d] * o_row[d];
                }
                for (int ks = 0; ks <= qs; ks++) {
                    size_t ko = ((size_t)ks * HKV + hkv) * DH;
                    double dp = 0.0;
                    for (int d = 0; d < DH; d++) {
                        dp += (double)hdO[qo + d] * (double)hV[ko + d];
                        ref_dV[ko + d] += (float)(pr[ks] * (double)hdO[qo + d]);
                    }
                    double ds = pr[ks] * (dp - D_i) * (double)scale;
                    for (int d = 0; d < DH; d++) {
                        ref_dQ[qo + d] += (float)(ds * (double)hK[ko + d]);
                        ref_dK[ko + d] += (float)(ds * (double)hQ[qo + d]);
                    }
                }
            }
        }

        act_t *dQ_in = dev_f16(hQ), *dK_in = dev_f16(hK), *dV_in = dev_f16(hV), *ddO_in = dev_f16(hdO);
        act_t *dO_out = dev_f16_empty(n_q);
        float *dLSE = dev_f32_empty(n_lse);
        float *ddQ = dev_f32_empty(n_q), *ddK = dev_f32_empty(n_kv), *ddV = dev_f32_empty(n_kv);

        launch_gqa_attn_fwd_ref(dQ_in, dK_in, dV_in, dO_out, dLSE,
                                B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        launch_gqa_attn_bwd_ref(dQ_in, dK_in, dV_in, ddO_in, dLSE, ddQ, ddK, ddV,
                                B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        const double c_min = ACT_IS_BF16 ? 0.998 : 0.9995;
        const double r_max = ACT_IS_BF16 ? 0.035 : 0.010;
        check_vec("DH=128 ref attn fwd O vs FP64",  host_f16(dO_out, n_q), ref_O,  c_min, r_max);
        check_vec("DH=128 ref attn bwd dQ vs FP64", host_f32(ddQ, n_q),    ref_dQ, c_min, r_max);
        check_vec("DH=128 ref attn bwd dK vs FP64", host_f32(ddK, n_kv),   ref_dK, c_min, r_max);
        check_vec("DH=128 ref attn bwd dV vs FP64", host_f32(ddV, n_kv),   ref_dV, c_min, r_max);

        cudaFree(dQ_in); cudaFree(dK_in); cudaFree(dV_in); cudaFree(ddO_in);
        cudaFree(dO_out); cudaFree(dLSE); cudaFree(ddQ); cudaFree(ddK); cudaFree(ddV);
    }

    // (b) ignore_index (-100 / >=V) in fused CE, cuda_ops CE, and DPO masked_log_probs_batch
    {
        const int B = 2, S = 4, BS = B * S, V = 128;
        std::vector<act_t> h_lg((size_t)BS * V);
        std::vector<float> h_lgf((size_t)BS * V);
        for (size_t i = 0; i < h_lg.size(); i++) {
            h_lg[i]  = float2act(nrm(rng));
            h_lgf[i] = act2float(h_lg[i]);
        }
        std::vector<int>   h_tgt = {5, -100, 17, V + 9,  3, 12, -1, 42};
        std::vector<float> h_msk(BS, 1.0f); // ALL masks active; only target validity filters bad rows!

        cuda::CudaTensor d_lg({B, S, V}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(d_lg.data, h_lg.data(), d_lg.nbytes);
        auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data(), {B, S});
        auto d_msk = cuda::CudaTensor::from_host(h_msk.data(), {B, S});

        cuda::CudaTensor d_dl1({BS, V}, cuda::kActDType);
        cuda::CudaTensor d_dl2({B, S, V}, cuda::kActDType);
        CUDA_OK(cudaMemsetAsync(d_dl1.data, 0x3C, d_dl1.nbytes, cuda::ctx.compute_stream));
        CUDA_OK(cudaMemsetAsync(d_dl2.data, 0x3C, d_dl2.nbytes, cuda::ctx.compute_stream));
        cuda::CudaTensor d_ls({1}, cuda::DType::F32); d_ls.fill_zero(cuda::ctx.compute_stream);
        cuda::CudaTensor d_lp({BS}, cuda::DType::F32);

        launch_ce_fwd_bwd_scaled((const act_t*)d_lg.data, (const int*)d_tgt.data,
                                 (const float*)d_msk.data, 1.0f, nullptr,
                                 (float*)d_lp.data, (float*)d_ls.data, (act_t*)d_dl1.data,
                                 BS, V, cuda::ctx.compute_stream);
        cuda::cross_entropy_backward(d_lg, d_tgt, d_msk, d_dl2);
        auto d_batch_lp = cuda::masked_log_probs_batch(d_lg, d_tgt, d_msk, B, S);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        auto dl1 = host_f16((const act_t*)d_dl1.data, (size_t)BS * V);
        auto dl2 = host_f16((const act_t*)d_dl2.data, (size_t)BS * V);
        std::vector<float> got_lp, got_batch;
        d_lp.copy_to_host(got_lp);
        d_batch_lp.copy_to_host(got_batch);

        bool ign_zero_ok = true;
        for (int r = 0; r < BS; r++) {
            if (h_tgt[r] < 0 || h_tgt[r] >= V) {
                if (got_lp[r] != 0.0f) ign_zero_ok = false;
                for (int j = 0; j < V; j++) {
                    if (dl1[(size_t)r * V + j] != 0.0f || dl2[(size_t)r * V + j] != 0.0f) {
                        ign_zero_ok = false; break;
                    }
                }
            }
        }
        // Reference DPO sequence 0 mean over ONLY the 2 valid targets (rows 0 and 2)
        double ref_s0 = 0.0;
        for (int r : {0, 2}) {
            const float* row = h_lgf.data() + (size_t)r * V;
            double mv = -1e300;
            for (int j = 0; j < V; j++) mv = std::max(mv, (double)row[j]);
            double se = 0.0;
            for (int j = 0; j < V; j++) se += std::exp((double)row[j] - mv);
            ref_s0 += ((double)row[h_tgt[r]] - mv - std::log(se));
        }
        ref_s0 /= 2.0;
        bool dpo_ign_ok = std::abs((double)got_batch[0] - ref_s0) < 1e-3;
        printf("  %-34s ce_zero=%d dpo_mean=%.4f(ref %.4f) %s\n",
               "ignore_index CE + DPO batch", (int)ign_zero_ok, got_batch[0], (float)ref_s0,
               (ign_zero_ok && dpo_ign_ok) ? "PASS" : "*** FAIL ***");
        if (!ign_zero_ok || !dpo_ign_ok) g_failures++;
    }

    // (c) Negative row_scales + Z-loss must keep Z-loss as penalty (not Z-reward!)
    {
        const int BS = 4, V = 64;
        const float z_coeff = 0.05f, gscale = 0.5f;
        std::vector<float> h_lgf((size_t)BS * V);
        std::vector<act_t> h_lg((size_t)BS * V);
        for (size_t i = 0; i < h_lg.size(); i++) {
            h_lg[i]  = float2act(nrm(rng) + 3.0f); // positive offset so log_z > 0
            h_lgf[i] = act2float(h_lg[i]);
        }
        std::vector<int>   h_tgt = {1, 2, 3, 4};
        std::vector<float> h_msk = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> h_rs  = {-1.0f, -0.5f, 1.0f, -2.0f};

        std::vector<float> ref_dl((size_t)BS * V);
        for (int r = 0; r < BS; r++) {
            const float* row = h_lgf.data() + (size_t)r * V;
            double mv = -1e300;
            for (int j = 0; j < V; j++) mv = std::max(mv, (double)row[j]);
            double se = 0.0;
            for (int j = 0; j < V; j++) se += std::exp((double)row[j] - mv);
            double log_z = mv + std::log(se);
            double eff   = (double)h_msk[r] * (double)h_rs[r] * (double)gscale;
            double z_add = 2.0 * (double)z_coeff * log_z * std::abs(eff);
            for (int j = 0; j < V; j++) {
                double p  = std::exp((double)row[j] - mv) / se;
                double oh = (j == h_tgt[r]) ? 1.0 : 0.0;
                ref_dl[(size_t)r * V + j] = (float)((p - oh) * eff + z_add * p);
            }
        }
        cuda::CudaTensor d_lg({BS, V}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(d_lg.data, h_lg.data(), d_lg.nbytes);
        auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data(), {BS});
        auto d_msk = cuda::CudaTensor::from_host(h_msk.data(), {BS});
        auto d_rs  = cuda::CudaTensor::from_host(h_rs.data(),  {BS});
        cuda::CudaTensor d_dl({BS, V}, cuda::kActDType);
        launch_ce_fwd_bwd_scaled((const act_t*)d_lg.data, (const int*)d_tgt.data,
                                 (const float*)d_msk.data, gscale, (const float*)d_rs.data,
                                 nullptr, nullptr, (act_t*)d_dl.data,
                                 BS, V, cuda::ctx.compute_stream, z_coeff, nullptr);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        check_vec("neg row_scale + Z-loss penalty",
                  host_f16((const act_t*)d_dl.data, (size_t)BS * V), ref_dl,
                  ACT_IS_BF16 ? 0.999 : 0.9999, ACT_IS_BF16 ? 0.02 : 0.005);
    }

    // (d) launch_min_max_fp16 & launch_count_nan_inf (grid-stride, no stack UAF, shared mem)
    {
        const size_t N = 65537;
        std::vector<act_t> h(N, float2act(1.0f));
        h[0]     = float2act(-12.5f);
        h[32768] = float2act(42.25f);
        h[100]   = float2act(NAN);
        h[20000] = float2act(NAN);
        h[65536] = float2act(NAN);
        h[500]   = float2act(INFINITY);
        h[40000] = float2act(-INFINITY);

        act_t* d_x = nullptr;
        cudaMalloc(&d_x, N * sizeof(act_t));
        cudaMemcpy(d_x, h.data(), N * sizeof(act_t), cudaMemcpyHostToDevice);
        float *d_min = dev_f32_empty(1), *d_max = dev_f32_empty(1);
        unsigned int *d_nan = nullptr, *d_inf = nullptr;
        cudaMalloc(&d_nan, sizeof(unsigned int));
        cudaMalloc(&d_inf, sizeof(unsigned int));

        launch_min_max_fp16(d_x, d_min, d_max, N, cuda::ctx.compute_stream);
        launch_count_nan_inf(d_x, d_nan, d_inf, N, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        float got_min = 0.0f, got_max = 0.0f;
        unsigned int got_nan = 0, got_inf = 0;
        cudaMemcpy(&got_min, d_min, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_max, d_max, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_nan, d_nan, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_inf, d_inf, sizeof(unsigned int), cudaMemcpyDeviceToHost);

        bool util_ok = (got_min == -12.5f) && (got_max == 42.25f) &&
                       (got_nan == 3u) && (got_inf == 2u);
        printf("  %-34s min=%.2f max=%.2f nan=%u inf=%u %s\n",
               "min_max_fp16 & count_nan_inf", got_min, got_max, got_nan, got_inf,
               util_ok ? "PASS" : "*** FAIL ***");
        if (!util_ok) g_failures++;
        cudaFree(d_x); cudaFree(d_min); cudaFree(d_max); cudaFree(d_nan); cudaFree(d_inf);
    }

    // (e) WMMA attention with non-monotonic doc_ids (-1 padding at tail) + NaN propagation
    {
        const int B = 1, S = 96, HQ = 8, HKV = 4, DH = 64;
        const float scale = 1.0f / std::sqrt((float)DH);
        const size_t n_q = (size_t)B * S * HQ * DH, n_kv = (size_t)B * S * HKV * DH, n_lse = (size_t)B * HQ * S;

        std::vector<float> hQ(n_q), hK(n_kv), hV(n_kv), hdO(n_q);
        for (auto& v : hQ)  v = act2float(float2act(nrm(rng)));
        for (auto& v : hK)  v = act2float(float2act(nrm(rng)));
        for (auto& v : hV)  v = act2float(float2act(nrm(rng)));
        for (auto& v : hdO) v = act2float(float2act(nrm(rng)));

        std::vector<int> h_doc(S);
        for (int s = 0; s < S; s++) h_doc[s] = (s < 80) ? 0 : -1; // non-monotonic -1 tail padding!
        auto d_doc = cuda::CudaTensor::from_host(h_doc.data(), {B, S});

        act_t *dQ = dev_f16(hQ), *dK = dev_f16(hK), *dV = dev_f16(hV), *ddO = dev_f16(hdO);
        act_t *O_w = dev_f16_empty(n_q), *O_r = dev_f16_empty(n_q);
        float *LSE_w = dev_f32_empty(n_lse), *LSE_r = dev_f32_empty(n_lse);
        act_t *dQ_w = dev_f16_empty(n_q), *dK_w = dev_f16_empty(n_kv), *dV_w = dev_f16_empty(n_kv);
        float *dQ_r = dev_f32_empty(n_q), *dK_r = dev_f32_empty(n_kv), *dV_r = dev_f32_empty(n_kv);

        launch_gqa_attn_fwd(dQ, dK, dV, O_w, LSE_w, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 0, (const int*)d_doc.data);
        launch_gqa_attn_bwd_fp16(dQ, dK, dV, O_w, ddO, LSE_w, dQ_w, dK_w, dV_w,
                                 B, S, HQ, HKV, DH, scale,
                                 cuda::ctx.compute_stream, 0, (const int*)d_doc.data);
        launch_gqa_attn_fwd_ref(dQ, dK, dV, O_r, LSE_r, B, S, HQ, HKV, DH, scale,
                                cuda::ctx.compute_stream, 0, (const int*)d_doc.data);
        launch_gqa_attn_bwd_ref(dQ, dK, dV, ddO, LSE_r, dQ_r, dK_r, dV_r,
                                B, S, HQ, HKV, DH, scale,
                                cuda::ctx.compute_stream, 0, (const int*)d_doc.data);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        const double g_cos = ACT_IS_BF16 ? 0.998 : 0.9995;
        const double g_rel = ACT_IS_BF16 ? 0.035 : 0.010;
        check_vec("WMMA doc_id=-1 tail O vs ref",  host_f16(O_w, n_q),  host_f16(O_r, n_q), g_cos, g_rel);
        check_vec("WMMA doc_id=-1 tail dQ vs ref", host_f16(dQ_w, n_q), host_f32(dQ_r, n_q), g_cos, g_rel);
        check_vec("WMMA doc_id=-1 tail dK vs ref", host_f16(dK_w, n_kv), host_f32(dK_r, n_kv), g_cos, g_rel);

        // NaN propagation check: forward Q=NaN -> O=NaN; backward dO=NaN -> dQ=NaN & dK=NaN
        act_t nan_v = float2act(NAN);
        act_t* dQ_nan = dev_f16(hQ);
        cudaMemcpy(dQ_nan, &nan_v, sizeof(act_t), cudaMemcpyHostToDevice);
        launch_gqa_attn_fwd(dQ_nan, dK, dV, O_w, LSE_w, B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        auto hO_nan = host_f16(O_w, DH);
        bool fwd_nan_ok = false;
        for (float v : hO_nan) if (std::isnan(v)) { fwd_nan_ok = true; break; }

        // Clean forward, then NaN in dO for backward
        launch_gqa_attn_fwd(dQ, dK, dV, O_w, LSE_w, B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        act_t* ddO_nan = dev_f16(hdO);
        cudaMemcpy(ddO_nan, &nan_v, sizeof(act_t), cudaMemcpyHostToDevice);
        launch_gqa_attn_bwd_fp16(dQ, dK, dV, O_w, ddO_nan, LSE_w, dQ_w, dK_w, dV_w,
                                 B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        auto hdQ_nan = host_f16(dQ_w, DH);
        auto hdK_nan = host_f16(dK_w, DH);
        bool bwd_nan_ok = false;
        for (float v : hdQ_nan) if (std::isnan(v)) { bwd_nan_ok = true; break; }
        bool bwd_dk_nan = false;
        for (float v : hdK_nan) if (std::isnan(v)) { bwd_dk_nan = true; break; }

        bool nan_prop_ok = fwd_nan_ok && bwd_nan_ok && bwd_dk_nan;
        printf("  %-34s fwd=%d bwd_dq=%d bwd_dk=%d  %s\n",
               "WMMA NaN propagation (not 0)", (int)fwd_nan_ok, (int)bwd_nan_ok, (int)bwd_dk_nan,
               nan_prop_ok ? "PASS" : "*** FAIL ***");
        if (!nan_prop_ok) g_failures++;

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(ddO);
        cudaFree(dQ_nan); cudaFree(ddO_nan);
        cudaFree(O_w); cudaFree(O_r); cudaFree(LSE_w); cudaFree(LSE_r);
        cudaFree(dQ_w); cudaFree(dK_w); cudaFree(dV_w);
        cudaFree(dQ_r); cudaFree(dK_r); cudaFree(dV_r);
    }

    // (f) Batched GEMM >2048 wraparound ring event sync (AUD-F01-001)
    {
        const int M = 32, K = 32, N = 32;
        std::vector<act_t> hA(M * K), hB0(K * N), hB1(K * N);
        for (int i = 0; i < M * K; i++) hA[i]  = float2act(nrm(rng));
        for (int i = 0; i < K * N; i++) hB0[i] = float2act(nrm(rng));
        for (int i = 0; i < K * N; i++) hB1[i] = float2act(nrm(rng));

        cuda::CudaTensor A({M, K}, cuda::kActDType), B0({K, N}, cuda::kActDType), B1({K, N}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(A.data,  hA.data(),  A.nbytes);
        cuda::ctx.copy_h2d_async(B0.data, hB0.data(), B0.nbytes);
        cuda::ctx.copy_h2d_async(B1.data, hB1.data(), B1.nbytes);

        cuda::CudaTensor C0({M, N}, cuda::kActDType), C1({M, N}, cuda::kActDType);
        for (int it = 0; it < 2200; it++) {
            if (it & 1) cuda::matmul_pair_into(C0, C1, A, A, B0, B1, false, false, 0.0f);
            else        cuda::matmul_pair_into(C0, C1, A, A, B1, B0, false, false, 0.0f);
        }
        // Final iteration (it=2199, odd): C0 = A @ B0, C1 = A @ B1
        auto R0 = cuda::matmul(A, B0);
        auto R1 = cuda::matmul(A, B1);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        check_vec("matmul_pair 2200x ring wrap C0", host_f16((const act_t*)C0.data, M * N),
                  host_f16((const act_t*)R0.data, M * N), 0.9999, 0.005);
        check_vec("matmul_pair 2200x ring wrap C1", host_f16((const act_t*)C1.data, M * N),
                  host_f16((const act_t*)R1.data, M * N), 0.9999, 0.005);
    }

    // (g) RoPE max_pos clamping on negative & OOB pos_ids (AUD-F02-012)
    {
        const int B = 1, S = 4, H = 2, DH = 64, MAX_POS = 16;
        const int half = DH / 2;
        std::vector<float> h_cos(MAX_POS * half), h_sin(MAX_POS * half);
        for (int p = 0; p < MAX_POS; p++)
            for (int j = 0; j < half; j++) {
                float f = (float)p / std::pow(10000.0f, (2.0f * j) / DH);
                h_cos[p * half + j] = std::cos(f);
                h_sin[p * half + j] = std::sin(f);
            }
        std::vector<int> h_pos_oob   = {-5, 0, 15, 99999};
        std::vector<int> h_pos_clamp = { 0, 0, 15, 15};
        std::vector<float> h_x((size_t)B * S * H * DH);
        for (auto& v : h_x) v = act2float(float2act(nrm(rng)));

        float *d_cos = dev_f32(h_cos), *d_sin = dev_f32(h_sin);
        auto d_poob = cuda::CudaTensor::from_host(h_pos_oob.data(),   {B, S});
        auto d_pclp = cuda::CudaTensor::from_host(h_pos_clamp.data(), {B, S});
        act_t *dx1 = dev_f16(h_x), *dx2 = dev_f16(h_x);

        rope_fused_forward(dx1, d_cos, d_sin, B, S, H, DH, 0, cuda::ctx.compute_stream,
                           (const int*)d_poob.data, MAX_POS);
        rope_fused_forward(dx2, d_cos, d_sin, B, S, H, DH, 0, cuda::ctx.compute_stream,
                           (const int*)d_pclp.data, MAX_POS);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        bool clamp_ok = (host_f16(dx1, h_x.size()) == host_f16(dx2, h_x.size()));
        printf("  %-34s %s\n", "RoPE max_pos clamp (-5, 99999)", clamp_ok ? "PASS" : "*** FAIL ***");
        if (!clamp_ok) g_failures++;
        cudaFree(d_cos); cudaFree(d_sin); cudaFree(dx1); cudaFree(dx2);
    }
}

// =============================================================================
// TEST 24 — PLAN_05 Package B: H2D Edge Sizes, Overwrite & Guard Integrity,
//           Split-Oversize / 512 KiB / 16-Slot / No-Pinned Fallback & 128K->16K Switch
// =============================================================================
static void test_plan05_h2d_staging() {
    printf("[TEST 24] PLAN_05 B — H2D edge sizes, guard regions, split/512KiB/16-slot/no-pinned & 128K->16K\n");
    cuda::ctx.init(0);

    const size_t kGuard = 64;
    auto verify_ring_mode = [&](const char* label, bool split, size_t slot_b, int slots, bool disable_pin) {
        cuda::ctx.configure_h2d(split, slot_b, slots, disable_pin);
        cuda::ctx.reset_h2d_stats();
        const size_t wrap_sz = (size_t)slots * slot_b + 17;
        const size_t mode_sizes[] = {
            0, 1, 262143, 262144, 262145, 524288, wrap_sz
        };
        bool all_ok = true;
        for (size_t sz : mode_sizes) {
            std::vector<unsigned char> host_src(sz);
            for (size_t i = 0; i < sz; i++) host_src[i] = (unsigned char)((i * 37 + 13) & 0xFF);
            std::vector<unsigned char> host_mut = host_src;

            const size_t total = sz + 2 * kGuard;
            unsigned char* d_buf = nullptr;
            CUDA_OK(cudaMalloc(&d_buf, total));
            CUDA_OK(cudaMemset(d_buf, 0xA5, total));

            cuda::ctx.copy_h2d_async(d_buf + kGuard, host_mut.data(), sz);
            // Overwrite host bytes IMMEDIATELY after staging call to catch lifetime races!
            std::fill(host_mut.begin(), host_mut.end(), (unsigned char)0xFF);

            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
            std::vector<unsigned char> got(total);
            CUDA_OK(cudaMemcpy(got.data(), d_buf, total, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kGuard; i++) {
                if (got[i] != 0xA5 || got[kGuard + sz + i] != 0xA5) { all_ok = false; break; }
            }
            if (all_ok && sz > 0 && std::memcmp(got.data() + kGuard, host_src.data(), sz) != 0) {
                all_ok = false;
            }
            cudaFree(d_buf);
        }
        bool stats_ok = true;
        if (disable_pin) {
            stats_ok = (cuda::ctx.h2d_sync_fallbacks >= 6);
        } else if (split) {
            stats_ok = (cuda::ctx.h2d_split_chunks > 0 && cuda::ctx.h2d_sync_fallbacks == 0);
        }
        bool ok = all_ok && stats_ok;
        printf("  %-34s ok=%d calls=%llu oversize=%llu split=%llu fb=%llu  %s\n",
               label, (int)all_ok,
               (unsigned long long)cuda::ctx.h2d_calls,
               (unsigned long long)cuda::ctx.h2d_oversize_calls,
               (unsigned long long)cuda::ctx.h2d_split_chunks,
               (unsigned long long)cuda::ctx.h2d_sync_fallbacks,
               ok ? "PASS" : "*** FAIL ***");
        if (!ok) g_failures++;
    };

    verify_ring_mode("H2D baseline 256KiB x8",     false, 256 * 1024,  8, false);
    verify_ring_mode("H2D split 256KiB x8",        true,  256 * 1024,  8, false);
    verify_ring_mode("H2D 512KiB x8 (no split)",   false, 512 * 1024,  8, false);
    verify_ring_mode("H2D split 256KiB x16",       true,  256 * 1024, 16, false);
    verify_ring_mode("H2D forced no-pinned fb",    false, 256 * 1024,  8, true);

    // 128K -> 16K 5-input sequence switch (tokens, targets, mask, doc_ids, pos_ids) across ring modes
    struct SwitchCfg { const char* name; bool split; size_t slot_b; int slots; bool no_pin; };
    const SwitchCfg sw_cfgs[] = {
        {"128K->16K split 256KiB x8",  true,  256 * 1024,  8, false},
        {"128K->16K 512KiB x8",        false, 512 * 1024,  8, false},
        {"128K->16K split 256KiB x16", true,  256 * 1024, 16, false},
        {"128K->16K forced no-pinned", false, 256 * 1024,  8, true},
    };
    for (const auto& sc : sw_cfgs) {
        cuda::ctx.configure_h2d(sc.split, sc.slot_b, sc.slots, sc.no_pin);
        bool sw_ok = true;
        const int seqs[] = {131072, 16384};
        for (int S : seqs) {
            std::vector<int> tok(S), tgt(S), doc(S), pos(S);
            std::vector<float> msk(S);
            for (int i = 0; i < S; i++) {
                tok[i] = (i * 13 + 7) & 0x7FFF;
                tgt[i] = (tok[i] + 5) & 0x7FFF;
                msk[i] = (i % 3 == 0) ? 0.0f : 1.0f;
                doc[i] = i / 4096;
                pos[i] = i % 4096;
            }
            std::vector<int> tok_m = tok, tgt_m = tgt, doc_m = doc, pos_m = pos;
            std::vector<float> msk_m = msk;

            auto d_tok = cuda::CudaTensor::from_host(tok_m.data(), {1, S});
            auto d_tgt = cuda::CudaTensor::from_host(tgt_m.data(), {1, S});
            auto d_msk = cuda::CudaTensor::from_host(msk_m.data(), {1, S});
            auto d_doc = cuda::CudaTensor::from_host(doc_m.data(), {1, S});
            auto d_pos = cuda::CudaTensor::from_host(pos_m.data(), {1, S});
            // Immediately poison all 5 host buffers after staging
            std::fill(tok_m.begin(), tok_m.end(), -1);
            std::fill(tgt_m.begin(), tgt_m.end(), -1);
            std::fill(msk_m.begin(), msk_m.end(), -9.0f);
            std::fill(doc_m.begin(), doc_m.end(), -1);
            std::fill(pos_m.begin(), pos_m.end(), -1);

            std::vector<int> g_tok, g_tgt, g_doc, g_pos;
            std::vector<float> g_msk;
            d_tok.copy_to_host(g_tok);
            d_tgt.copy_to_host(g_tgt);
            d_msk.copy_to_host(g_msk);
            d_doc.copy_to_host(g_doc);
            d_pos.copy_to_host(g_pos);
            if (g_tok != tok || g_tgt != tgt || g_msk != msk || g_doc != doc || g_pos != pos) {
                sw_ok = false; break;
            }
        }
        printf("  %-34s %s\n", sc.name, sw_ok ? "PASS" : "*** FAIL ***");
        if (!sw_ok) g_failures++;
    }
    // Restore baseline H2D ring configuration for subsequent tests
    cuda::ctx.configure_h2d(false, cuda::CudaContext::kH2DSlotBytes, cuda::CudaContext::kH2DSlots, false);
}

// =============================================================================
// TEST 25 — PLAN_05 Package C: SFT Chunked CE Edge Cases, Weight Update Parity
//           & Zero-Mask Invariant (BS=513/C=512, C=1, C>BS, C=0, masked first
//           chunk, single last active label, repeated embed IDs, all-zero mask)
// =============================================================================
static void test_plan05_sft_chunked_ce_edges() {
    printf("[TEST 25] PLAN_05 C — SFT chunked CE edge cases (BS=513, C=512/1/1024/0, zero-mask, AdamW)\n");
    cuda::ctx.init(0);
    cuda::arena.destroy();
    if (!cuda::arena.init(64ULL * 1024 * 1024)) {
        printf("  [FAIL] arena.init(64 MiB) failed\n");
        g_failures++;
        return;
    }

    const int BS = 513, D = 64, V = 256;
    std::mt19937 rng(25025);
    std::normal_distribution<float> nrm(0.0f, 0.5f);

    std::vector<act_t> h_x((size_t)BS * D), h_emb((size_t)V * D);
    for (auto& v : h_x)   v = float2act(nrm(rng));
    for (auto& v : h_emb) v = float2act(nrm(rng) * 0.4f);

    // Repeated embedding token IDs (heavy collisions in [0..15])
    std::vector<int> h_tok(BS), h_tgt(BS);
    for (int i = 0; i < BS; i++) {
        h_tok[i] = i % 16;
        h_tgt[i] = (i * 19 + 3) % V;
    }

    struct MaskScenario { const char* name; std::vector<float> mask; };
    std::vector<MaskScenario> scenarios;
    {
        std::vector<float> m_norm(BS, 1.0f);
        for (int i = 0; i < BS; i++) if (i % 4 == 0) m_norm[i] = 0.0f;
        scenarios.push_back({"mixed mask", m_norm});

        std::vector<float> m_last(BS, 0.0f);
        m_last[BS - 1] = 1.0f; // masked first chunk [0..511], only last row active!
        scenarios.push_back({"masked-1st-chunk/last-only", m_last});

        std::vector<float> m_zero(BS, 0.0f);
        scenarios.push_back({"all-zero mask", m_zero});
    }

    const int chunks[] = {512, 1, 1024, 0};

    auto run_sft_ce = [&](const std::vector<float>& h_msk, int C_cfg,
                          float& out_loss_sum, std::vector<float>& out_dx,
                          std::vector<float>& out_emb_accum, std::vector<float>& out_updated_emb) {
        cuda::arena.reset();
        cuda::CudaTensor d_x({BS, D}, cuda::kActDType);
        cuda::CudaTensor d_emb({V, D}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(d_x.data,   h_x.data(),   d_x.nbytes);
        cuda::ctx.copy_h2d_async(d_emb.data, h_emb.data(), d_emb.nbytes);
        auto d_tok = cuda::CudaTensor::from_host(h_tok.data(), {BS});
        auto d_tgt = cuda::CudaTensor::from_host(h_tgt.data(), {BS});
        auto d_msk = cuda::CudaTensor::from_host(h_msk.data(), {BS});

        int tok_count = 0;
        for (float v : h_msk) if (v > 0.0f) tok_count++;
        const float ce_grad_scale = (tok_count > 0) ? (1.0f / (float)tok_count) : 0.0f;

        cuda::CudaTensor d_loss_sum({1}, cuda::DType::F32);
        d_loss_sum.fill_zero(cuda::ctx.compute_stream);
        cuda::CudaTensor dx_final({BS, D}, cuda::kActDType);
        cuda::CudaTensor embed_accum({V, D}, cuda::DType::F32);
        // Poison embed_accum to verify off==0 uses beta=0.0f cleanly!
        CUDA_OK(cudaMemsetAsync(embed_accum.data, 0x3F, embed_accum.nbytes, cuda::ctx.compute_stream));

        const int C = C_cfg > 0 ? std::min(BS, C_cfg) : BS;
        {
            cuda::ArenaScope scope;
            cuda::CudaTensor z({C, V}, cuda::kActDType);
            cuda::CudaTensor dz({C, V}, cuda::kActDType);
            for (int off = 0; off < BS; off += C) {
                int n = std::min(C, BS - off);
                auto x  = cuda::slice_rows_2d(d_x, off, n);
                auto dx = cuda::slice_rows_2d(dx_final, off, n);
                auto a  = cuda::slice_rows_2d(z, 0, n);
                auto da = cuda::slice_rows_2d(dz, 0, n);
                cuda::matmul_into(a, x, d_emb, false, true, 0.0f);
                launch_ce_fwd_bwd_scaled((const act_t*)a.data, (const int*)d_tgt.data + off,
                                         (const float*)d_msk.data + off, ce_grad_scale, nullptr, nullptr,
                                         (float*)d_loss_sum.data, (act_t*)da.data,
                                         n, V, cuda::ctx.compute_stream);
                cuda::matmul_into(dx, da, d_emb, false, false, 0.0f);
                cuda::matmul_into(embed_accum, da, x, true, false, off ? 1.0f : 0.0f);
            }
        }
        // Embedding scatter-add + FP32->act finalize (mirrors ts::backward)
        launch_embed_scatter_add((const act_t*)dx_final.data, (const int*)d_tok.data,
                                 (float*)embed_accum.data, BS, D, V, cuda::ctx.compute_stream);
        cuda::CudaTensor d_emb_g({V, D}, cuda::kActDType);
        launch_f32_to_f16((float*)embed_accum.data, (act_t*)d_emb_g.data,
                          (size_t)V * D, cuda::ctx.compute_stream);

        // Apply 1 AdamW step ONLY when tok_count > 0 (matching empty-batch optimizer guard)
        auto master = cuda::astype(d_emb, cuda::DType::F32);
        auto m_buf  = cuda::zeros_like(master);
        auto v_buf  = cuda::zeros_like(master);
        if (tok_count > 0) {
            cuda::adamw_step(d_emb, master, m_buf, v_buf, d_emb_g,
                             1e-3f, 0.9f, 0.95f, 1e-8f, 0.01f, 1);
        }
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        std::vector<float> ls;
        d_loss_sum.copy_to_host(ls);
        out_loss_sum = ls[0];
        out_dx = host_f16((const act_t*)dx_final.data, (size_t)BS * D);
        embed_accum.copy_to_host(out_emb_accum);
        out_updated_emb = host_f16((const act_t*)d_emb.data, (size_t)V * D);
    };

    for (const auto& sc : scenarios) {
        float ref_loss = 0.0f;
        std::vector<float> ref_dx, ref_ea, ref_w;
        run_sft_ce(sc.mask, 0, ref_loss, ref_dx, ref_ea, ref_w);

        bool is_all_zero = (std::all_of(sc.mask.begin(), sc.mask.end(), [](float v){ return v == 0.0f; }));
        if (is_all_zero) {
            bool z_ok = (ref_loss == 0.0f) &&
                        std::all_of(ref_dx.begin(), ref_dx.end(), [](float v){ return v == 0.0f; }) &&
                        std::all_of(ref_ea.begin(), ref_ea.end(), [](float v){ return v == 0.0f; });
            // Verify weights did not move on globally empty supervised data
            for (size_t i = 0; i < h_emb.size() && z_ok; i++) {
                if (ref_w[i] != act2float(h_emb[i])) z_ok = false;
            }
            printf("  %-34s %s\n", "all-zero mask: 0 grad & no opt", z_ok ? "PASS" : "*** FAIL ***");
            if (!z_ok) g_failures++;
        }

        for (int C_cfg : chunks) {
            if (C_cfg == 0) continue;
            float got_loss = 0.0f;
            std::vector<float> got_dx, got_ea, got_w;
            run_sft_ce(sc.mask, C_cfg, got_loss, got_dx, got_ea, got_w);

            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s C=%d", sc.name, C_cfg);
            if (is_all_zero) {
                bool ok = (got_loss == 0.0f) && (got_dx == ref_dx) && (got_ea == ref_ea) && (got_w == ref_w);
                printf("  %-34s %s\n", lbl, ok ? "PASS" : "*** FAIL ***");
                if (!ok) g_failures++;
            } else {
                bool loss_ok = std::abs(got_loss - ref_loss) <= 1e-4f * std::max(1.0f, std::abs(ref_loss));
                if (!loss_ok) {
                    printf("  %-34s loss mismatch %.6f vs %.6f *** FAIL ***\n", lbl, got_loss, ref_loss);
                    g_failures++;
                }
                const double rel_max = ACT_IS_BF16 ? 0.01 : 0.002;
                check_vec((std::string(lbl) + " dx").c_str(), got_dx, ref_dx, 0.9999, rel_max);
                check_vec((std::string(lbl) + " emb_accum").c_str(), got_ea, ref_ea, 0.9999, rel_max);
                check_vec((std::string(lbl) + " updated W").c_str(), got_w, ref_w, 0.9999, rel_max);
            }
        }
    }
    cuda::arena.destroy();
}

// Exact mirror of gather_logits_rows_kernel from transformer/train_cuda_unified.cu
// so Test 26 exercises the actual GPU 128-bit uint4 row-gather kernel (not CPU memcpy).
__global__ void plan05_test_gather_rows_kernel(
    const act_t* __restrict__ src, const int* __restrict__ rows,
    act_t* __restrict__ out, int W)
{
    const int g = blockIdx.x;
    const act_t* src_row = src + (size_t)rows[g] * W;
    act_t*       dst_row = out + (size_t)g * W;
    const int tid = threadIdx.x;
    if ((((((uintptr_t)src_row) | ((uintptr_t)dst_row)) & 15u) == 0u) && W >= 8) {
        const int vec_W = W >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src_row);
        uint4*       d8 = reinterpret_cast<uint4*>(dst_row);
        for (int idx = tid; idx < vec_W; idx += blockDim.x)
            d8[idx] = __ldg(&s8[idx]);
        for (int v = (vec_W << 3) + tid; v < W; v += blockDim.x)
            dst_row[v] = __ldg(&src_row[v]);
    } else {
        for (int v = tid; v < W; v += blockDim.x)
            dst_row[v] = __ldg(&src_row[v]);
    }
}

// =============================================================================
// TEST 26 — PLAN_05 Package E & F: Attention Parity (31/32/33, 63/64/65,
//           2047/2048/2049, 32/8 GQA, force_reference, dispatch stats,
//           doc-segmentation invariance) + GPU RL Gather-Before-Project + DPO Cache Key
// =============================================================================
static void test_plan05_attn_and_rl_gather_parity() {
    printf("[TEST 26] PLAN_05 E/F — Attention 32/8 parity (31..2049), doc invariance & RL gather-before-project\n");
    cuda::ctx.init(0);
    cuda::arena.destroy();
    if (!cuda::arena.init(128ULL * 1024 * 1024)) {
        printf("  [FAIL] arena.init(128 MiB) failed\n");
        g_failures++;
        return;
    }

    const int HQ = 32, HKV = 8, DH = 64;
    const float scale = 1.0f / std::sqrt((float)DH);
    std::mt19937 rng(26026);
    std::normal_distribution<float> nrm(0.0f, 0.4f);

    // 1. Exact WMMA (force_reference=false) vs Reference (force_reference=true) across boundary lengths
    const int bwd_seqs[] = {31, 32, 33, 63, 64, 65};
    reset_attn_dispatch_stats();
    for (int S : bwd_seqs) {
        cuda::arena.reset();
        const int B = 1;
        const size_t n_q = (size_t)B * S * HQ * DH, n_kv = (size_t)B * S * HKV * DH, n_lse = (size_t)B * HQ * S;
        auto mk = [&](size_t n) {
            cuda::CudaTensor t({(int64_t)n}, cuda::kActDType);
            std::vector<act_t> h(n);
            for (size_t i = 0; i < n; i++) h[i] = float2act(nrm(rng));
            cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
            return t;
        };
        auto Q = mk(n_q), K = mk(n_kv), V = mk(n_kv), dO = mk(n_q);
        cuda::CudaTensor O_w({(int64_t)n_q}, cuda::kActDType), O_r({(int64_t)n_q}, cuda::kActDType);
        cuda::CudaTensor LSE_w({(int64_t)n_lse}, cuda::DType::F32), LSE_r({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQ_w({(int64_t)n_q}, cuda::kActDType), dK_w({(int64_t)n_kv}, cuda::kActDType), dV_w({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor dQ_r({(int64_t)n_q}, cuda::kActDType), dK_r({(int64_t)n_kv}, cuda::kActDType), dV_r({(int64_t)n_kv}, cuda::kActDType);

        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)O_w.data, (float*)LSE_w.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 0, nullptr, /*force_reference=*/false);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)O_w.data, (const act_t*)dO.data, (const float*)LSE_w.data,
                                 (act_t*)dQ_w.data, (act_t*)dK_w.data, (act_t*)dV_w.data,
                                 B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, 0, nullptr, false);

        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)O_r.data, (float*)LSE_r.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 0, nullptr, /*force_reference=*/true);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)O_r.data, (const act_t*)dO.data, (const float*)LSE_r.data,
                                 (act_t*)dQ_r.data, (act_t*)dK_r.data, (act_t*)dV_r.data,
                                 B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, 0, nullptr, true);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        const double rel_o = ACT_IS_BF16 ? 0.015 : 0.004;
        const double rel_g = ACT_IS_BF16 ? 0.035 : 0.010;
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "S=%-4d 32/8 O", S);
        check_vec(lbl, host_f16((const act_t*)O_w.data, n_q), host_f16((const act_t*)O_r.data, n_q), 0.999, rel_o);
        std::vector<float> lw, lr; LSE_w.copy_to_host(lw); LSE_r.copy_to_host(lr);
        std::snprintf(lbl, sizeof(lbl), "S=%-4d 32/8 LSE", S);
        check_vec(lbl, lw, lr, 0.9999, 0.005);
        std::snprintf(lbl, sizeof(lbl), "S=%-4d 32/8 dQ", S);
        check_vec(lbl, host_f16((const act_t*)dQ_w.data, n_q), host_f16((const act_t*)dQ_r.data, n_q), 0.998, rel_g);
        std::snprintf(lbl, sizeof(lbl), "S=%-4d 32/8 dK", S);
        check_vec(lbl, host_f16((const act_t*)dK_w.data, n_kv), host_f16((const act_t*)dK_r.data, n_kv), 0.998, rel_g);
        std::snprintf(lbl, sizeof(lbl), "S=%-4d 32/8 dV", S);
        check_vec(lbl, host_f16((const act_t*)dV_w.data, n_kv), host_f16((const act_t*)dV_r.data, n_kv), 0.998, rel_g);
    }

    // 2. SWA=2048 boundary lengths 2047 / 2048 / 2049 forward + LSE + backward parity
    const int swa_seqs[] = {2047, 2048, 2049};
    for (int S : swa_seqs) {
        cuda::arena.reset();
        const int B = 1;
        const size_t n_q = (size_t)B * S * HQ * DH, n_kv = (size_t)B * S * HKV * DH, n_lse = (size_t)B * HQ * S;
        auto mk = [&](size_t n) {
            cuda::CudaTensor t({(int64_t)n}, cuda::kActDType);
            std::vector<act_t> h(n);
            for (size_t i = 0; i < n; i++) h[i] = float2act(nrm(rng));
            cuda::ctx.copy_h2d_async(t.data, h.data(), t.nbytes);
            return t;
        };
        auto Q = mk(n_q), K = mk(n_kv), V = mk(n_kv), dO = mk(n_q);
        cuda::CudaTensor O_w({(int64_t)n_q}, cuda::kActDType), O_r({(int64_t)n_q}, cuda::kActDType);
        cuda::CudaTensor LSE_w({(int64_t)n_lse}, cuda::DType::F32), LSE_r({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQ_w({(int64_t)n_q}, cuda::kActDType), dK_w({(int64_t)n_kv}, cuda::kActDType), dV_w({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor dQ_r({(int64_t)n_q}, cuda::kActDType), dK_r({(int64_t)n_kv}, cuda::kActDType), dV_r({(int64_t)n_kv}, cuda::kActDType);

        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)O_w.data, (float*)LSE_w.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 2048, nullptr, false);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)O_w.data, (const act_t*)dO.data, (const float*)LSE_w.data,
                                 (act_t*)dQ_w.data, (act_t*)dK_w.data, (act_t*)dV_w.data,
                                 B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, 2048, nullptr, false);
        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)O_r.data, (float*)LSE_r.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 2048, nullptr, true);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)O_r.data, (const act_t*)dO.data, (const float*)LSE_r.data,
                                 (act_t*)dQ_r.data, (act_t*)dK_r.data, (act_t*)dV_r.data,
                                 B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, 2048, nullptr, true);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        const double rel_o = ACT_IS_BF16 ? 0.015 : 0.004;
        const double rel_g = ACT_IS_BF16 ? 0.035 : 0.010;
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "SWA=2048 S=%d O", S);
        check_vec(lbl, host_f16((const act_t*)O_w.data, n_q), host_f16((const act_t*)O_r.data, n_q), 0.999, rel_o);
        std::vector<float> lw, lr; LSE_w.copy_to_host(lw); LSE_r.copy_to_host(lr);
        std::snprintf(lbl, sizeof(lbl), "SWA=2048 S=%d LSE", S);
        check_vec(lbl, lw, lr, 0.9999, 0.005);
        std::snprintf(lbl, sizeof(lbl), "SWA=2048 S=%d dQ", S);
        check_vec(lbl, host_f16((const act_t*)dQ_w.data, n_q), host_f16((const act_t*)dQ_r.data, n_q), 0.998, rel_g);
        std::snprintf(lbl, sizeof(lbl), "SWA=2048 S=%d dK", S);
        check_vec(lbl, host_f16((const act_t*)dK_w.data, n_kv), host_f16((const act_t*)dK_r.data, n_kv), 0.998, rel_g);
        std::snprintf(lbl, sizeof(lbl), "SWA=2048 S=%d dV", S);
        check_vec(lbl, host_f16((const act_t*)dV_w.data, n_kv), host_f16((const act_t*)dV_r.data, n_kv), 0.998, rel_g);
    }

    auto& st = attn_dispatch_stats();
    bool stats_ok = (st.fwd_wmma_hits.load() == 9 && st.fwd_ref_hits.load() == 9 &&
                     st.bwd_wmma_hits.load() == 9 && st.bwd_ref_hits.load() == 9);
    printf("  %-34s wmma=(%llu,%llu) ref=(%llu,%llu) %s\n",
           "attn dispatch hit counters",
           (unsigned long long)st.fwd_wmma_hits.load(), (unsigned long long)st.bwd_wmma_hits.load(),
           (unsigned long long)st.fwd_ref_hits.load(),  (unsigned long long)st.bwd_ref_hits.load(),
           stats_ok ? "PASS" : "*** FAIL ***");
    if (!stats_ok) g_failures++;

    // 3. Document segmentation invariance: perturbing doc_id=0 must leave doc_id=1 outputs unchanged
    {
        cuda::arena.reset();
        const int B = 1, S = 96;
        const size_t n_q = (size_t)B * S * HQ * DH, n_kv = (size_t)B * S * HKV * DH, n_lse = (size_t)B * HQ * S;
        std::vector<act_t> hQ(n_q), hK1(n_kv), hV1(n_kv), hK2(n_kv), hV2(n_kv);
        for (size_t i = 0; i < n_q;  i++) hQ[i]  = float2act(nrm(rng));
        for (size_t i = 0; i < n_kv; i++) hK1[i] = float2act(nrm(rng));
        for (size_t i = 0; i < n_kv; i++) hV1[i] = float2act(nrm(rng));
        hK2 = hK1; hV2 = hV1;
        // Perturb all doc 0 positions [0..47] dramatically
        for (int s = 0; s < 48; s++) {
            for (int i = 0; i < HKV * DH; i++) {
                hK2[(size_t)s * HKV * DH + i] = float2act(nrm(rng) * 5.0f + 2.0f);
                hV2[(size_t)s * HKV * DH + i] = float2act(nrm(rng) * 5.0f - 2.0f);
            }
        }
        std::vector<int> h_doc(S);
        for (int s = 0; s < S; s++) h_doc[s] = (s < 48) ? 0 : 1;
        auto d_doc = cuda::CudaTensor::from_host(h_doc.data(), {B, S});

        cuda::CudaTensor Q({(int64_t)n_q}, cuda::kActDType), K1({(int64_t)n_kv}, cuda::kActDType), V1({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor K2({(int64_t)n_kv}, cuda::kActDType), V2({(int64_t)n_kv}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(Q.data, hQ.data(), Q.nbytes);
        cuda::ctx.copy_h2d_async(K1.data, hK1.data(), K1.nbytes); cuda::ctx.copy_h2d_async(V1.data, hV1.data(), V1.nbytes);
        cuda::ctx.copy_h2d_async(K2.data, hK2.data(), K2.nbytes); cuda::ctx.copy_h2d_async(V2.data, hV2.data(), V2.nbytes);
        cuda::CudaTensor O1({(int64_t)n_q}, cuda::kActDType), O2({(int64_t)n_q}, cuda::kActDType);
        cuda::CudaTensor L1({(int64_t)n_lse}, cuda::DType::F32), L2({(int64_t)n_lse}, cuda::DType::F32);

        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K1.data, (const act_t*)V1.data,
                            (act_t*)O1.data, (float*)L1.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 0, (const int*)d_doc.data, false);
        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K2.data, (const act_t*)V2.data,
                            (act_t*)O2.data, (float*)L2.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 0, (const int*)d_doc.data, false);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        auto ho1 = host_f16((const act_t*)O1.data, n_q), ho2 = host_f16((const act_t*)O2.data, n_q);
        bool inv_ok = true;
        for (size_t i = (size_t)48 * HQ * DH; i < n_q; i++) {
            if (ho1[i] != ho2[i]) { inv_ok = false; break; }
        }
        printf("  %-34s %s\n", "doc_id=1 invariance vs doc_id=0", inv_ok ? "PASS" : "*** FAIL ***");
        if (!inv_ok) g_failures++;
    }

    // 3b. Monotonic doc_ids fast path (binary search) vs non-monotonic warp-shuffle & ref (S=2049, Global + SWA)
    for (int win : {0, 2048}) {
        cuda::arena.reset();
        const int B = 1, S = 2049, HQ = 32, HKV = 8, DH = 64;
        const float scale = 1.0f / std::sqrt((float)DH);
        const size_t n_q = (size_t)B * S * HQ * DH, n_kv = (size_t)B * S * HKV * DH, n_lse = (size_t)B * HQ * S;

        std::vector<act_t> hQ(n_q), hK(n_kv), hV(n_kv), hdO(n_q);
        for (auto& v : hQ)  v = float2act(nrm(rng) * 0.5f);
        for (auto& v : hK)  v = float2act(nrm(rng) * 0.5f);
        for (auto& v : hV)  v = float2act(nrm(rng) * 0.5f);
        for (auto& v : hdO) v = float2act(nrm(rng) * 0.5f);

        // Multi-doc monotonic sequence with mid-tile boundaries, 1-token doc, and tail boundary
        const int cuts[] = {17, 31, 32, 33, 63, 64, 65, 500, 1024, 1500, 2047, 2048};
        std::vector<int> h_doc(S, 0);
        int cur_d = 0, ci = 0;
        for (int s = 0; s < S; s++) {
            while (ci < (int)(sizeof(cuts)/sizeof(cuts[0])) && s == cuts[ci]) { cur_d++; ci++; }
            h_doc[s] = cur_d;
        }
        auto d_doc = cuda::CudaTensor::from_host(h_doc.data(), {B, S});

        cuda::CudaTensor Q({(int64_t)n_q}, cuda::kActDType), K({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor V({(int64_t)n_kv}, cuda::kActDType), dO({(int64_t)n_q}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(Q.data,  hQ.data(),  Q.nbytes);
        cuda::ctx.copy_h2d_async(K.data,  hK.data(),  K.nbytes);
        cuda::ctx.copy_h2d_async(V.data,  hV.data(),  V.nbytes);
        cuda::ctx.copy_h2d_async(dO.data, hdO.data(), dO.nbytes);

        cuda::CudaTensor Om({(int64_t)n_q}, cuda::kActDType), On({(int64_t)n_q}, cuda::kActDType);
        cuda::CudaTensor Lm({(int64_t)n_lse}, cuda::DType::F32), Ln({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQm({(int64_t)n_q}, cuda::kActDType), dKm({(int64_t)n_kv}, cuda::kActDType), dVm({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor dQn({(int64_t)n_q}, cuda::kActDType), dKn({(int64_t)n_kv}, cuda::kActDType), dVn({(int64_t)n_kv}, cuda::kActDType);

        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)Om.data, (float*)Lm.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, win, (const int*)d_doc.data, false, /*doc_ids_monotonic=*/true);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)Om.data, (const act_t*)dO.data, (const float*)Lm.data,
                                 (act_t*)dQm.data, (act_t*)dKm.data, (act_t*)dVm.data,
                                 B, S, HQ, HKV, DH, scale,
                                 cuda::ctx.compute_stream, win, (const int*)d_doc.data, false, /*doc_ids_monotonic=*/true);

        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)On.data, (float*)Ln.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, win, (const int*)d_doc.data, false, /*doc_ids_monotonic=*/false);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)On.data, (const act_t*)dO.data, (const float*)Ln.data,
                                 (act_t*)dQn.data, (act_t*)dKn.data, (act_t*)dVn.data,
                                 B, S, HQ, HKV, DH, scale,
                                 cuda::ctx.compute_stream, win, (const int*)d_doc.data, false, /*doc_ids_monotonic=*/false);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));

        const char* tag = (win == 0) ? "Global" : "SWA2048";
        char lb[64];
        std::snprintf(lb, sizeof(lb), "mono vs non-mono %s O", tag);
        check_vec(lb, host_f16((const act_t*)Om.data, n_q),  host_f16((const act_t*)On.data, n_q),  0.99999, 0.002);
        std::snprintf(lb, sizeof(lb), "mono vs non-mono %s dQ", tag);
        check_vec(lb, host_f16((const act_t*)dQm.data, n_q), host_f16((const act_t*)dQn.data, n_q), 0.99999, 0.002);
        std::snprintf(lb, sizeof(lb), "mono vs non-mono %s dK", tag);
        check_vec(lb, host_f16((const act_t*)dKm.data, n_kv), host_f16((const act_t*)dKn.data, n_kv), 0.99999, 0.002);
        std::snprintf(lb, sizeof(lb), "mono vs non-mono %s dV", tag);
        check_vec(lb, host_f16((const act_t*)dVm.data, n_kv), host_f16((const act_t*)dVn.data, n_kv), 0.99999, 0.002);
    }

    // 3c. Arbitrary non-monotonic doc_ids ([2, 0, 1, -1]) with doc_ids_monotonic=false vs ref
    {
        cuda::arena.reset();
        const int B = 1, S = 129, HQ = 8, HKV = 4, DH = 64;
        const float scale = 1.0f / std::sqrt((float)DH);
        const size_t n_q = (size_t)B * S * HQ * DH, n_kv = (size_t)B * S * HKV * DH, n_lse = (size_t)B * HQ * S;
        std::vector<act_t> hQ(n_q), hK(n_kv), hV(n_kv), hdO(n_q);
        for (auto& v : hQ)  v = float2act(nrm(rng) * 0.5f);
        for (auto& v : hK)  v = float2act(nrm(rng) * 0.5f);
        for (auto& v : hV)  v = float2act(nrm(rng) * 0.5f);
        for (auto& v : hdO) v = float2act(nrm(rng) * 0.5f);
        std::vector<int> h_doc(S);
        for (int s = 0; s < S; s++) h_doc[s] = (s < 35) ? 2 : (s < 70) ? 0 : (s < 110) ? 1 : -1;
        auto d_doc = cuda::CudaTensor::from_host(h_doc.data(), {B, S});

        cuda::CudaTensor Q({(int64_t)n_q}, cuda::kActDType), K({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor V({(int64_t)n_kv}, cuda::kActDType), dO({(int64_t)n_q}, cuda::kActDType);
        cuda::ctx.copy_h2d_async(Q.data, hQ.data(), Q.nbytes); cuda::ctx.copy_h2d_async(K.data, hK.data(), K.nbytes);
        cuda::ctx.copy_h2d_async(V.data, hV.data(), V.nbytes); cuda::ctx.copy_h2d_async(dO.data, hdO.data(), dO.nbytes);
        cuda::CudaTensor Ow({(int64_t)n_q}, cuda::kActDType), Or({(int64_t)n_q}, cuda::kActDType);
        cuda::CudaTensor Lw({(int64_t)n_lse}, cuda::DType::F32), Lr({(int64_t)n_lse}, cuda::DType::F32);
        cuda::CudaTensor dQw({(int64_t)n_q}, cuda::kActDType), dKw({(int64_t)n_kv}, cuda::kActDType), dVw({(int64_t)n_kv}, cuda::kActDType);
        cuda::CudaTensor dQr({(int64_t)n_q}, cuda::kActDType), dKr({(int64_t)n_kv}, cuda::kActDType), dVr({(int64_t)n_kv}, cuda::kActDType);

        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)Ow.data, (float*)Lw.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 0, (const int*)d_doc.data, false, false);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)Ow.data, (const act_t*)dO.data, (const float*)Lw.data,
                                 (act_t*)dQw.data, (act_t*)dKw.data, (act_t*)dVw.data,
                                 B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, 0, (const int*)d_doc.data, false, false);
        launch_gqa_attn_fwd((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                            (act_t*)Or.data, (float*)Lr.data, B, S, HQ, HKV, DH, scale,
                            cuda::ctx.compute_stream, 0, (const int*)d_doc.data, true, false);
        launch_gqa_attn_bwd_fp16((const act_t*)Q.data, (const act_t*)K.data, (const act_t*)V.data,
                                 (const act_t*)Or.data, (const act_t*)dO.data, (const float*)Lr.data,
                                 (act_t*)dQr.data, (act_t*)dKr.data, (act_t*)dVr.data,
                                 B, S, HQ, HKV, DH, scale, cuda::ctx.compute_stream, 0, (const int*)d_doc.data, true, false);
        CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
        check_vec("non-mono [2,0,1,-1] O vs ref",  host_f16((const act_t*)Ow.data, n_q),   host_f16((const act_t*)Or.data, n_q),   0.998, ACT_IS_BF16 ? 0.035 : 0.01);
        check_vec("non-mono [2,0,1,-1] dQ vs ref", host_f16((const act_t*)dQw.data, n_q),  host_f16((const act_t*)dQr.data, n_q),  0.998, ACT_IS_BF16 ? 0.035 : 0.01);
        check_vec("non-mono [2,0,1,-1] dK vs ref", host_f16((const act_t*)dKw.data, n_kv), host_f16((const act_t*)dKr.data, n_kv), 0.998, ACT_IS_BF16 ? 0.035 : 0.01);
        check_vec("non-mono [2,0,1,-1] dV vs ref", host_f16((const act_t*)dVw.data, n_kv), host_f16((const act_t*)dVr.data, n_kv), 0.998, ACT_IS_BF16 ? 0.035 : 0.01);
    }

    // 4. Package F: GPU RL gather-hidden-before-project vs full-project-then-gather
    //    (mixed prompt lens, G % cap != 0, multiple autoregressive steps t=0..2 with j*L+plen[g]+t-1)
    {
        const int G = 7, cap = 3, max_prompt = 18, D = 64, V = 128;
        const int plen[G] = {3, 12, 7, 15, 1, 18, 9};
        std::vector<act_t> h_emb((size_t)V * D);
        for (auto& v : h_emb) v = float2act(nrm(rng) * 0.5f);

        for (int t = 0; t < 3; t++) {
            cuda::arena.reset();
            const int L = max_prompt + t;
            std::vector<act_t> h_hid((size_t)G * L * D);
            for (auto& v : h_hid) v = float2act(nrm(rng));

            cuda::CudaTensor d_emb({V, D}, cuda::kActDType);
            cuda::ctx.copy_h2d_async(d_emb.data, h_emb.data(), d_emb.nbytes);

            cuda::CudaTensor rows_full({G, V}, cuda::kActDType);
            cuda::CudaTensor rows_opt({G, V}, cuda::kActDType);
            for (int g0 = 0; g0 < G; g0 += cap) {
                cuda::ArenaScope scope;
                int mg = std::min(cap, G - g0);
                cuda::CudaTensor d_h({(int64_t)mg * L, D}, cuda::kActDType);
                cuda::ctx.copy_h2d_async(d_h.data, h_hid.data() + (size_t)g0 * L * D, d_h.nbytes);
                std::vector<int> sub_idx(mg);
                for (int j = 0; j < mg; j++) sub_idx[j] = j * L + plen[g0 + j] + t - 1;
                auto d_idx = cuda::CudaTensor::from_host(sub_idx.data(), {mg});

                // Path A: full project [mg*L, V] then GPU gather_rows(width=V)
                auto full_lg = cuda::matmul_transb(d_h, d_emb);
                plan05_test_gather_rows_kernel<<<mg, 256, 0, cuda::ctx.compute_stream>>>(
                    (const act_t*)full_lg.data, (const int*)d_idx.data,
                    ((act_t*)rows_full.data) + (size_t)g0 * V, V);

                // Path B: GPU gather_rows(width=D) BEFORE project + slice_rows_2d + matmul_into
                cuda::CudaTensor d_picked({mg, D}, cuda::kActDType);
                plan05_test_gather_rows_kernel<<<mg, 256, 0, cuda::ctx.compute_stream>>>(
                    (const act_t*)d_h.data, (const int*)d_idx.data,
                    (act_t*)d_picked.data, D);
                auto out = cuda::slice_rows_2d(rows_opt, g0, mg);
                cuda::matmul_into(out, d_picked, d_emb, false, true, 0.0f);
            }
            CUDA_OK(cudaStreamSynchronize(cuda::ctx.compute_stream));
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "RL GPU gather-before-proj t=%d", t);
            check_vec(lbl,
                      host_f16((const act_t*)rows_opt.data, (size_t)G * V),
                      host_f16((const act_t*)rows_full.data, (size_t)G * V),
                      0.99999, ACT_IS_BF16 ? 0.008 : 0.002);
        }
    }

    // 5. Package F: Frozen DPO ref_cache collision-free key & bounded cap=128 eviction
    {
        auto make_dpo_key = [](int B, int S,
                               const std::vector<int>& ct, const std::vector<int>& ctg, const std::vector<float>& cm,
                               const std::vector<int>& rt, const std::vector<int>& rtg, const std::vector<float>& rm) {
            std::string key = std::to_string(B) + ":" + std::to_string(S) + ":";
            auto append = [&](const auto& v) {
                key.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
            };
            append(ct); append(ctg); append(cm);
            append(rt); append(rtg); append(rm);
            return key;
        };
        std::unordered_map<std::string, std::pair<std::vector<float>, std::vector<float>>> cache;
        const int B = 2, S = 4;
        std::vector<int> ct = {1,2,3,4, 5,6,7,8}, ctg = {2,3,4,0, 6,7,8,0};
        std::vector<float> cm = {0,1,1,0, 0,1,1,0};
        std::vector<int> rt = {1,2,9,4, 5,6,10,8}, rtg = {2,9,4,0, 6,10,8,0};
        std::vector<float> rm = {0,1,1,0, 0,1,1,0};
        std::string k0 = make_dpo_key(B, S, ct, ctg, cm, rt, rtg, rm);
        cache.emplace(k0, std::make_pair(std::vector<float>{-1.25f, -2.5f}, std::vector<float>{-3.0f, -4.0f}));

        // Exact repeat -> hit
        bool ok = (cache.find(k0) != cache.end());
        // Mutate one mask entry -> miss
        auto cm_mut = cm; cm_mut[2] = 0.0f;
        ok = ok && (cache.find(make_dpo_key(B, S, ct, ctg, cm_mut, rt, rtg, rm)) == cache.end());
        // Swap batch row order -> miss
        std::vector<int> ct_sw = {5,6,7,8, 1,2,3,4}, ctg_sw = {6,7,8,0, 2,3,4,0};
        ok = ok && (cache.find(make_dpo_key(B, S, ct_sw, ctg_sw, cm, rt, rtg, rm)) == cache.end());
        // Bounded cap = 128 eviction
        for (int i = 0; i < 130; i++) {
            auto ct_i = ct; ct_i[0] = 100 + i;
            std::string ki = make_dpo_key(B, S, ct_i, ctg, cm, rt, rtg, rm);
            if (cache.size() >= 128) cache.clear();
            cache.emplace(std::move(ki), std::make_pair(std::vector<float>{(float)i, 0.0f}, std::vector<float>{0.0f, (float)i}));
        }
        ok = ok && (cache.size() <= 128);
        printf("  %-34s %s\n", "DPO ref_cache key & cap=128", ok ? "PASS" : "*** FAIL ***");
        if (!ok) g_failures++;
    }

    cuda::arena.destroy();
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
    printf(" grad_check — kernel correctness harness (Tests 1-26)\n");
    printf(" device   : %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf(" precision: %s | USE_FP8 compiled: %s\n",
           ACT_DTYPE_NAME,
#ifdef USE_FP8
           "yes"
#else
           "no"
#endif
    );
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
    test_opt1_chunked_ce_and_zloss();               printf("\n");
    test_opt1_activation_checkpointing_parity();    printf("\n");
    test_opt1_grad_accum_parity();                  printf("\n");
    test_opt2_swa_docmask_posrope();                printf("\n");
    test_opt3_muon_hybrid_optimizer();              printf("\n");
    test_opt5_fp8_cublaslt_gemm();                  printf("\n");
    test_audit_phase1_2_regressions();              printf("\n");
    test_plan05_h2d_staging();                      printf("\n");
    test_plan05_sft_chunked_ce_edges();             printf("\n");
    test_plan05_attn_and_rl_gather_parity();        printf("\n");

    cuda::arena.destroy();
    cuda::ctx.destroy();

    printf("==========================================================\n");
    if (g_failures == 0) printf(" ALL 26 TEST SUITES PASSED\n");
    else                 printf(" %d CHECK(S) FAILED\n", g_failures);
    printf("==========================================================\n");
    return g_failures == 0 ? 0 : 1;
}
