// confidence_greedy.c -- plain C (CPU) version of the confidence-ordered greedy for QUBO ground states.
// A CUDA version of the same algorithm is in ../cuda/confidence_greedy.cu; both give identical results.
//
// Problem:  minimize E(x) = - sum_{i,j} q_ij x_i x_j over x_i in {0,1}; q symmetric. The double sum runs over both
//           orders of each off-diagonal pair and includes each diagonal term once (-q_ii x_i).
//           Reported energy density: e = E / N^{3/2}.
//
// Algorithm (strictly greedy, O(N^2)): spins s_i = 2x_i - 1 start unfixed (s_i = 0). Field bias h_i = sum_j q_ij
// (diagonal included), local field f_i = h_i + sum_{j != i} q_ij s_j, remaining coupling strength
// R_i = sum_{unfixed j != i} q_ij^2, c = 0.01 * mean(R) + 1. Repeat N times: fix the unfixed spin with the largest
// f_i^2 / (R_i + c)^{5/4} to s_b = sign(f_b), and update f and R. Then flip the spin with the most negative s_i f_i
// until no single flip lowers E. Ties are broken by the lowest index.
//
// Build:    cc -O3 -ffp-contract=off -o confidence_greedy confidence_greedy.c -lm
//           (-ffp-contract=off keeps the floating-point rounding identical to the CUDA version)
// Run:      ./confidence_greedy instance.txt
//              instance.txt: first line N, then one line "i j q_ij" per nonzero entry (1-based, i <= j; i == j is a
//              diagonal entry). Prints E, E/N^{3/2}, the time, and the 0/1 solution.
//           ./confidence_greedy -gen N ninst seed
//              Solves ninst random instances of the Fig. 6 ensemble of [1], generated as in the program behind it: every entry
//              on or below the diagonal is nonzero with probability 0.1, and a nonzero entry is (int)(200*(0.5-u)),
//              truncated toward zero, u uniform in [0,1) (values -99..99, 0 twice as likely). Prints the mean of
//              E/N^{3/2} +- standard error and the Fig. 6 table value where available.
//
// [1] S. Boettcher, Phys. Rev. Research 1, 033142 (2019), doi:10.1103/PhysRevResearch.1.033142
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int n;
    double *q;          // n*n, row-major, symmetric, ZERO diagonal (the diagonal is kept in d)
    double *d;          // diagonal q_ii
    double *h;          // field bias h_i = sum_j q_ij + q_ii
    signed char *s;     // spins: 0 = unfixed, +1 (x=1) or -1 (x=0)
    double *f;          // local field f_i = h_i + sum_{j != i} q_ij s_j
} Qubo;

static void assign(Qubo *P, int i) {     // fix spin i along its field (once, final): one O(N) row
    int n = P->n; signed char v = P->f[i] >= 0 ? 1 : -1; P->s[i] = v;
    const double *r = P->q + (size_t)i * n;
    for (int j = 0; j < n; j++) P->f[j] += r[j] * v;
}
static void flip(Qubo *P, int i) {       // flip spin i (only when it strictly lowers E): one O(N) row
    int n = P->n; double d = -2.0 * P->s[i]; const double *r = P->q + (size_t)i * n;
    for (int j = 0; j < n; j++) P->f[j] += d * r[j];
    P->s[i] = -P->s[i];
}

static void greedy(Qubo *P) {
    int n = P->n;
    for (int i = 0; i < n; i++) { P->s[i] = 0; P->f[i] = P->h[i]; }
    double *R = malloc(n * sizeof *R), sumR = 0;
    for (int i = 0; i < n; i++) { const double *r = P->q + (size_t)i * n; double a = 0;
        for (int j = 0; j < n; j++) a += r[j] * r[j]; R[i] = a; sumR += a; }
    double c = 0.01 * sumR / n + 1.0;

    for (int t = 0; t < n; t++) {
        int b = -1; double bv = -1;      // most confident unfixed spin; strict '>' keeps the lowest index on ties
        for (int i = 0; i < n; i++) if (!P->s[i]) {
            double rc = R[i] + c, v = P->f[i] * P->f[i] / (rc * sqrt(sqrt(rc)));
            if (v > bv) { bv = v; b = i; }
        }
        assign(P, b);
        const double *rb = P->q + (size_t)b * n;
        for (int j = 0; j < n; j++) R[j] -= rb[j] * rb[j];
    }
    free(R);

    for (;;) {                           // steepest descent: most negative s_i f_i first, lowest index on ties
        int b = -1; double bv = -1e-9;
        for (int i = 0; i < n; i++) { double v = P->s[i] * P->f[i]; if (v < bv) { bv = v; b = i; } }
        if (b < 0) break;
        flip(P, b);
    }
}

// ---------------------------------------------------------------------------------------------------------
static double energy(const Qubo *P) {    // E = -sum_{i,j} q_ij x_i x_j, diagonal once, from scratch
    int n = P->n; double E = 0;
    for (int i = 0; i < n; i++) if (P->s[i] > 0) { const double *r = P->q + (size_t)i * n; E -= P->d[i];
        for (int j = 0; j < n; j++) if (P->s[j] > 0) E -= r[j]; }
    return E;
}
static void alloc(Qubo *P, int n) {
    P->n = n; P->q = calloc((size_t)n * n, sizeof(double)); P->d = calloc(n, sizeof(double));
    P->h = malloc(n * sizeof(double)); P->s = malloc(n); P->f = malloc(n * sizeof(double));
}
static void fields(Qubo *P) {
    for (int i = 0; i < P->n; i++) { const double *r = P->q + (size_t)i * P->n; double a = P->d[i];
        for (int j = 0; j < P->n; j++) a += r[j]; P->h[i] = a; }
}
static uint64_t splitmix(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (splitmix(s) >> 11) * (1.0 / 9007199254740992.0); }   // 53-bit uniform in [0,1)
static double value(uint64_t *s) { return (double)(int)(200.0 * (0.5 - unif(s))); }   // as in the program behind Fig. 6 of [1]
static void generate(Qubo *P, uint64_t seed) {   // one instance of the Fig. 6 ensemble of [1]
    int n = P->n; uint64_t s = seed;
    memset(P->q, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++)
        if (unif(&s) < 0.1) { double v = value(&s); P->q[(size_t)i * n + j] = P->q[(size_t)j * n + i] = v; }
    for (int i = 0; i < n; i++) P->d[i] = unif(&s) < 0.1 ? value(&s) : 0.0;
    fields(P);
}
static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }

// <E/N^{3/2}> in the Fig. 6 table of [1]
static const double REF[][2] = { {31, -9.666594}, {44, -10.073529}, {63, -10.317722}, {80, -10.425666}, {100, -10.508364},
    {127, -10.563889}, {160, -10.611198}, {255, -10.678669}, {511, -10.749101}, {1023, -10.775857}, {4095, -10.790297} };

int main(int argc, char **argv) {
    if (argc >= 5 && !strcmp(argv[1], "-gen")) {
        int n = atoi(argv[2]), K = atoi(argv[3]); uint64_t seed0 = strtoull(argv[4], 0, 10);
        double a = 0, aa = 0, T = 0, N15 = pow(n, 1.5); Qubo P; alloc(&P, n);
        for (int k = 0; k < K; k++) {
            generate(&P, seed0 * 1000003ULL + k);
            double t0 = now(); greedy(&P); T += now() - t0;
            double e = energy(&P) / N15; a += e; aa += e * e;
            if (getenv("PER")) printf("%d %d %.6f\n", n, k, e);
        }
        double mu = a / K, se = K > 1 ? sqrt((aa / K - mu * mu) / (K - 1)) : 0;
        printf("N=%d  instances=%d  <E/N^1.5> = %.4f +- %.4f   %.3f ms/instance\n", n, K, mu, se, 1e3 * T / K);
        for (size_t r = 0; r < sizeof REF / sizeof REF[0]; r++) if ((int)REF[r][0] == n)
            printf("Fig. 6 table: %.4f   difference: %+.2f%% (positive = higher energy than the table)\n",
                   REF[r][1], 100 * (mu - REF[r][1]) / -REF[r][1]);
        return 0;
    }
    if (argc < 2) { fprintf(stderr, "usage: %s instance.txt  |  %s -gen N ninst seed\n", argv[0], argv[0]); return 1; }
    FILE *fp = fopen(argv[1], "r"); if (!fp) { perror(argv[1]); return 1; }
    int n; if (fscanf(fp, "%d", &n) != 1 || n < 2) { fprintf(stderr, "bad header\n"); return 1; }
    Qubo P; alloc(&P, n); int i, j; double v;
    while (fscanf(fp, "%d %d %lf", &i, &j, &v) == 3) {
        if (i < 1 || j < 1 || i > n || j > n) { fprintf(stderr, "bad pair %d %d\n", i, j); return 1; }
        if (i == j) P.d[i - 1] = v;
        else P.q[(size_t)(i - 1) * n + (j - 1)] = P.q[(size_t)(j - 1) * n + (i - 1)] = v;
    }
    fclose(fp); fields(&P);
    double t0 = now(); greedy(&P); double t = now() - t0, E = energy(&P);
    printf("N=%d  E=%.10g  E/N^1.5=%.6f  time=%.3f ms\nx=", n, E, E / pow(n, 1.5), 1e3 * t);
    for (int k = 0; k < n; k++) putchar(P.s[k] > 0 ? '1' : '0');
    putchar('\n'); return 0;
}
