// lookahead_greedy.cu -- CUDA (NVIDIA GPU) version of the look-ahead greedy for QUBO ground states.
// The plain C version is ../c/lookahead_greedy.c. Both run the same algorithm with the same operations; built as
// below, they give identical solutions on every instance.
//
// Problem:  minimize E(x) = - sum_{i,j} q_ij x_i x_j over x_i in {0,1}; q symmetric. The double sum runs over both
//           orders of each off-diagonal pair and includes each diagonal term once (-q_ii x_i).
//           Reported energy density: e = E / N^{3/2}.
//
// Algorithm (strictly greedy, O(N^2)): see ../c/lookahead_greedy.c. On the GPU, one thread block solves one
// instance: each step's scan for the next spin is a block-wide reduction, and each field update is one row of q
// spread over the block's threads. With -gen, many instances are solved at once, one per block.
//
// Build:    nvcc -O3 -fmad=false -o lookahead_greedy lookahead_greedy.cu
//           (-fmad=false keeps the floating-point rounding identical to the C version)
// Run:      ./lookahead_greedy instance.txt           same input format and output as the C version
//           ./lookahead_greedy -gen N ninst seed      same instances as the C version (generated on the CPU)
//
// [1] S. Boettcher, Phys. Rev. Research 1, 033142 (2019), doi:10.1103/PhysRevResearch.1.033142
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define THREADS 256
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// Block-wide argmax of (v, i): larger v wins; on equal v the smaller index wins (as the C scan does).
__device__ void block_argmax(double &v, int &i, double *sv, int *si) {
    for (int o = 16; o > 0; o >>= 1) {
        double v2 = __shfl_down_sync(0xffffffffu, v, o); int i2 = __shfl_down_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 >= 0 && (i < 0 || i2 < i))) { v = v2; i = i2; }
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = v; si[w] = i; }
    __syncthreads();
    if (w == 0) {
        v = lane < THREADS / 32 ? sv[lane] : -HUGE_VAL; i = lane < THREADS / 32 ? si[lane] : -1;
        for (int o = 16; o > 0; o >>= 1) {
            double v2 = __shfl_down_sync(0xffffffffu, v, o); int i2 = __shfl_down_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 >= 0 && (i < 0 || i2 < i))) { v = v2; i = i2; }
        }
        if (lane == 0) { sv[0] = v; si[0] = i; }
    }
    __syncthreads();
    v = sv[0]; i = si[0];
    __syncthreads();
}
__device__ double block_sum(double a, double *sv) {   // sums of integers here, so the order does not matter
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sv[w] = a;
    __syncthreads();
    if (w == 0) { a = lane < THREADS / 32 ? sv[lane] : 0.0; for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) sv[0] = a; }
    __syncthreads();
    a = sv[0];
    __syncthreads();
    return a;
}

// One block per instance. q: n*n row-major, symmetric, zero diagonal. h: field bias (diagonal included).
// p: predicted signs, Pf: predicted field, both per instance. A: strength of the predicted field (computed on the host).
__global__ void __launch_bounds__(THREADS) greedy_kernel(int n, double A, const double *__restrict__ Q, const double *__restrict__ H,
                                                         signed char *S, double *F, double *Rg, signed char *Pg, double *PFg) {
    __shared__ double sv[THREADS / 32]; __shared__ int si[THREADS / 32];
    const size_t inst = blockIdx.x;
    const double *q = Q + inst * (size_t)n * n, *h = H + inst * n;
    signed char *s = S + inst * n, *p = Pg + inst * n; double *f = F + inst * n, *R = Rg + inst * n, *Pf = PFg + inst * n;
    double part = 0;
    for (int i = threadIdx.x; i < n; i += THREADS) {
        s[i] = 0; f[i] = h[i]; p[i] = h[i] >= 0 ? 1 : -1;
        const double *r = q + (size_t)i * n; double a = 0;
        for (int j = 0; j < n; j++) a += r[j] * r[j];
        R[i] = a; part += a;
    }
    double sumR = block_sum(part, sv);   // ends with __syncthreads, so all of p is set
    const double c = 0.01 * sumR / n + 1.0;
    for (int i = threadIdx.x; i < n; i += THREADS) {
        const double *r = q + (size_t)i * n; double a = 0;
        for (int j = 0; j < n; j++) a += r[j] * p[j];
        Pf[i] = a;
    }
    __syncthreads();

    for (int t = 0, nu = n; t < n; t++, nu--) {
        double Ae = A * (0.6 + 2.0 * nu / n);
        double bv = -1, mv = -1; int b = -1, m = -1;
        for (int i = threadIdx.x; i < n; i += THREADS) if (!s[i]) {
            double fi = f[i], u = fi + Ae * Pf[i], rc = R[i] + c;
            double v = (u * fi > 0 ? u * u : 0.1 * fi * fi) / (rc * sqrt(sqrt(rc)));
            if (v > bv) { bv = v; b = i; }
            if (u * p[i] < 0 && fabs(u) > mv) { mv = fabs(u); m = i; }
        }
        block_argmax(bv, b, sv, si);
        block_argmax(mv, m, sv, si);
        signed char sb = f[b] >= 0 ? 1 : -1;
        double pb = p[b];
        bool corr = m >= 0 && m != b;
        signed char pm = corr ? -p[m] : 0;
        __syncthreads();
        if (threadIdx.x == 0) { s[b] = sb; if (corr) p[m] = pm; }
        const double *rb = q + (size_t)b * n;
        if (corr) {
            const double *rm = q + (size_t)m * n; double d = 2.0 * pm;
            for (int j = threadIdx.x; j < n; j += THREADS) { double x = rb[j]; f[j] += x * sb; R[j] -= x * x; Pf[j] += d * rm[j] - x * pb; }
        } else {
            for (int j = threadIdx.x; j < n; j += THREADS) { double x = rb[j]; f[j] += x * sb; R[j] -= x * x; Pf[j] -= x * pb; }
        }
        __syncthreads();
    }

    for (;;) {                           // steepest descent: most negative s_i f_i, lowest index on ties
        double bv = 1e-9; int b = -1;    // argmax of -s_i f_i above 1e-9  <=>  C's  s_i f_i < -1e-9
        for (int i = threadIdx.x; i < n; i += THREADS) { double v = -(s[i] * f[i]); if (v > bv) { bv = v; b = i; } }
        block_argmax(bv, b, sv, si);
        if (b < 0) break;
        double d = -2.0 * s[b];
        __syncthreads();
        if (threadIdx.x == 0) s[b] = -s[b];
        const double *rb = q + (size_t)b * n;
        for (int j = threadIdx.x; j < n; j += THREADS) f[j] += d * rb[j];
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------
// Host side: instance generation and energies, identical to the C version.
static uint64_t splitmix(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (splitmix(s) >> 11) * (1.0 / 9007199254740992.0); }   // 53-bit uniform in [0,1)
static double value(uint64_t *s) { return (double)(int)(200.0 * (0.5 - unif(s))); }   // as in the program behind Fig. 6 of [1]
static void generate(int n, double *q, double *d, double *h, uint64_t seed) {   // the Fig. 6 ensemble of [1]
    uint64_t s = seed;
    memset(q, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++)
        if (unif(&s) < 0.1) { double v = value(&s); q[(size_t)i * n + j] = q[(size_t)j * n + i] = v; }
    for (int i = 0; i < n; i++) d[i] = unif(&s) < 0.1 ? value(&s) : 0.0;
    for (int i = 0; i < n; i++) { double a = d[i]; for (int j = 0; j < n; j++) a += q[(size_t)i * n + j]; h[i] = a; }
}
static double energy(int n, const double *q, const double *d, const signed char *s) {
    double E = 0;
    for (int i = 0; i < n; i++) if (s[i] > 0) { E -= d[i]; for (int j = 0; j < n; j++) if (s[j] > 0) E -= q[(size_t)i * n + j]; }
    return E;
}
static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }

// Solve B instances already on the host (q, h contiguous); returns spins in s.
static void solve_batch(int n, int B, const double *q, const double *h, signed char *s) {
    double *dq, *dh, *df, *dR, *dP; signed char *ds, *dp; size_t nn = (size_t)n * n;
    double A = fmin(0.4, 0.05 * log2((double)n) - 0.12);
    CK(cudaMalloc(&dq, B * nn * sizeof(double))); CK(cudaMalloc(&dh, (size_t)B * n * sizeof(double)));
    CK(cudaMalloc(&df, (size_t)B * n * sizeof(double))); CK(cudaMalloc(&dR, (size_t)B * n * sizeof(double)));
    CK(cudaMalloc(&ds, (size_t)B * n)); CK(cudaMalloc(&dp, (size_t)B * n)); CK(cudaMalloc(&dP, (size_t)B * n * sizeof(double)));
    CK(cudaMemcpy(dq, q, B * nn * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dh, h, (size_t)B * n * sizeof(double), cudaMemcpyHostToDevice));
    greedy_kernel<<<B, THREADS>>>(n, A, dq, dh, ds, df, dR, dp, dP);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(s, ds, (size_t)B * n, cudaMemcpyDeviceToHost));
    cudaFree(dq); cudaFree(dh); cudaFree(df); cudaFree(dR); cudaFree(ds); cudaFree(dp); cudaFree(dP);
}

static const double REF[][2] = { {31, -9.666594}, {44, -10.073529}, {63, -10.317722}, {80, -10.425666}, {100, -10.508364},
    {127, -10.563889}, {160, -10.611198}, {255, -10.678669}, {511, -10.749101}, {1023, -10.775857}, {4095, -10.790297} };

int main(int argc, char **argv) {
    if (argc >= 5 && !strcmp(argv[1], "-gen")) {
        int n = atoi(argv[2]), K = atoi(argv[3]); uint64_t seed0 = strtoull(argv[4], 0, 10);
        size_t nn = (size_t)n * n, freeb, totb; CK(cudaMemGetInfo(&freeb, &totb));
        int Bmax = (int)(0.7 * freeb / ((nn + 6.0 * n) * sizeof(double))); if (Bmax > (int)(2e9 / (nn * sizeof(double)))) Bmax = (int)(2e9 / (nn * sizeof(double)));
        if (Bmax < 1) Bmax = 1; if (Bmax > 4096) Bmax = 4096;
        double a = 0, aa = 0, T = 0, N15 = pow(n, 1.5);
        for (int k0 = 0; k0 < K; k0 += Bmax) {
            int B = K - k0 < Bmax ? K - k0 : Bmax;
            double *q = (double *)malloc(B * nn * sizeof(double)), *d = (double *)malloc((size_t)B * n * sizeof(double));
            double *h = (double *)malloc((size_t)B * n * sizeof(double)); signed char *s = (signed char *)malloc((size_t)B * n);
            for (int b = 0; b < B; b++) generate(n, q + b * nn, d + (size_t)b * n, h + (size_t)b * n, seed0 * 1000003ULL + k0 + b);
            double t0 = now(); solve_batch(n, B, q, h, s); T += now() - t0;
            for (int b = 0; b < B; b++) {
                double e = energy(n, q + b * nn, d + (size_t)b * n, s + (size_t)b * n) / N15; a += e; aa += e * e;
                if (getenv("PER")) printf("%d %d %.6f\n", n, k0 + b, e);
            }
            free(q); free(d); free(h); free(s);
        }
        double mu = a / K, se = K > 1 ? sqrt((aa / K - mu * mu) / (K - 1)) : 0;
        printf("N=%d  instances=%d  <E/N^1.5> = %.4f +- %.4f   %.3f ms/instance (GPU, incl. transfer)\n", n, K, mu, se, 1e3 * T / K);
        for (size_t r = 0; r < sizeof REF / sizeof REF[0]; r++) if ((int)REF[r][0] == n)
            printf("Fig. 6 table: %.4f   difference: %+.2f%% (positive = higher energy than the table)\n",
                   REF[r][1], 100 * (mu - REF[r][1]) / -REF[r][1]);
        return 0;
    }
    if (argc < 2) { fprintf(stderr, "usage: %s instance.txt  |  %s -gen N ninst seed\n", argv[0], argv[0]); return 1; }
    FILE *fp = fopen(argv[1], "r"); if (!fp) { perror(argv[1]); return 1; }
    int n; if (fscanf(fp, "%d", &n) != 1 || n < 2) { fprintf(stderr, "bad header\n"); return 1; }
    size_t nn = (size_t)n * n;
    double *q = (double *)calloc(nn, sizeof(double)), *d = (double *)calloc(n, sizeof(double)), *h = (double *)malloc(n * sizeof(double));
    signed char *s = (signed char *)malloc(n); int i, j; double v;
    while (fscanf(fp, "%d %d %lf", &i, &j, &v) == 3) {
        if (i < 1 || j < 1 || i > n || j > n) { fprintf(stderr, "bad pair %d %d\n", i, j); return 1; }
        if (i == j) d[i - 1] = v; else q[(size_t)(i - 1) * n + (j - 1)] = q[(size_t)(j - 1) * n + (i - 1)] = v;
    }
    fclose(fp);
    for (int r = 0; r < n; r++) { double a = d[r]; for (int c = 0; c < n; c++) a += q[(size_t)r * n + c]; h[r] = a; }
    double t0 = now(); solve_batch(n, 1, q, h, s); double t = now() - t0, E = energy(n, q, d, s);
    printf("N=%d  E=%.10g  E/N^1.5=%.6f  time=%.3f ms (GPU, incl. transfer)\nx=", n, E, E / pow(n, 1.5), 1e3 * t);
    for (int k = 0; k < n; k++) putchar(s[k] > 0 ? '1' : '0');
    putchar('\n'); return 0;
}
