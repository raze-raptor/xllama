// expert_major.c: synthetic MoE prefill, token-major vs expert-major (grouped) order, single thread.
// 128 experts, top-8, hidden 2048, expert rows 768 (one projection, f32 = 6 MiB per expert, 768 MiB total).
// Expert-major reads each used expert's rows once and dots them with every token routed to it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
enum { E = 128, K = 8, H = 2048, F = 768, TMAX = 512 };
static double now(void) { LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f); return (double)c.QuadPart / f.QuadPart; }
static unsigned rs = 1; static float rnd(void) { rs = rs * 1664525u + 1013904223u; return ((rs >> 8) / 16777216.0f) - 0.5f; }
int main(void) {
    float *W = malloc((size_t)E * F * H * 4), *X = malloc((size_t)TMAX * H * 4);
    float *A = malloc((size_t)TMAX * K * F * 4), *B = malloc((size_t)TMAX * K * F * 4);
    int *top = malloc(TMAX * K * sizeof(int)), *ids = malloc(TMAX * K * sizeof(int));
    for (size_t i = 0; i < (size_t)E * F * H; i++) W[i] = rnd() * 0.04f;
    for (size_t i = 0; i < (size_t)TMAX * H; i++) X[i] = rnd();
    int Ts[] = {1, 8, 64, 512};
    for (int ti = 0; ti < 4; ti++) {
        int T = Ts[ti];
        for (int t = 0; t < T; t++) {            // top-8 distinct experts, skewed toward low ids (x^2)
            for (int k = 0; k < K; k++) {
                int e, dup;
                do { float u = rnd() + 0.5f; e = (int)(u * u * E) % E; dup = 0; for (int j = 0; j < k; j++) dup |= top[t * K + j] == e; } while (dup);
                top[t * K + k] = e;
            }
        }
        double t0 = now();
        for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) {
            const float *w = W + (size_t)top[t * K + k] * F * H, *x = X + (size_t)t * H;
            for (int r = 0; r < F; r++) { float s = 0; for (int h = 0; h < H; h++) s += w[(size_t)r * H + h] * x[h]; A[((size_t)t * K + k) * F + r] = s; }
        }
        double tm = now() - t0; t0 = now(); int used = 0;
        for (int e = 0; e < E; e++) {
            int n = 0; for (int i = 0; i < T * K; i++) if (top[i] == e) ids[n++] = i;
            if (!n) continue; used++;
            const float *w = W + (size_t)e * F * H;
            for (int r = 0; r < F; r++) {
                const float *wr = w + (size_t)r * H;
                for (int j = 0; j < n; j++) { const float *x = X + (size_t)(ids[j] / K) * H; float s = 0; for (int h = 0; h < H; h++) s += wr[h] * x[h]; B[(size_t)ids[j] * F + r] = s; }
            }
        }
        double em = now() - t0; double md = 0;
        for (size_t i = 0; i < (size_t)T * K * F; i++) { double d = fabs(A[i] - B[i]); if (d > md) md = d; }
        double mib = (double)F * H * 4 / 1048576.0;
        printf("T=%4d token-major %8.1f ms reads %7.0f MiB | expert-major %8.1f ms reads %5.0f MiB (%3d experts) | %5.2fx | maxdiff %.1e\n",
               T, tm * 1e3, T * K * mib, em * 1e3, used * mib, used, tm / em, md);
    }
    return 0;
}
