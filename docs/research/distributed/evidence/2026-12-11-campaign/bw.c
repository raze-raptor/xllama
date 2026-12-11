// bw.c: read-bandwidth probe (sum over a 1 GiB buffer, OpenMP), best of 5.
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
int main(int c, char **v) {
    size_t n = (1ull << 30) / 8; double *a = malloc(n * 8); double best = 0;
    for (size_t i = 0; i < n; i++) a[i] = i;
    for (int r = 0; r < 5; r++) {
        double t = omp_get_wtime(), s = 0;
        #pragma omp parallel for reduction(+:s)
        for (size_t i = 0; i < n; i++) s += a[i];
        t = omp_get_wtime() - t; double gbs = (n * 8) / t / 1e9; if (gbs > best) best = gbs;
        if (s < 0) printf("x");
    }
    printf("threads=%d read_GBps=%.1f\n", omp_get_max_threads(), best);
}
