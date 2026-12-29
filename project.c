// Blood passes bounded slices. This bridge is the only backbone GEMM ABI.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
int bw_apple(int, const unsigned char *, const float *, float *, unsigned long, unsigned long, unsigned long);
#else
int bw_cuda(const unsigned char *, const float *, float *, unsigned long, unsigned long, unsigned long);
#if __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#else
#include <cblas.h>
#endif
#endif

int bw_project(int device, const unsigned char *bf, size_t bytes,
               const float *x, size_t nx, float *y, size_t ny,
               uint64_t rows, uint64_t k, uint64_t n) {
    if (!rows || !k || !n || rows > 2048 || k > 12288 || n > 12288 ||
        bytes != k*n*2 || nx != rows*k || ny != rows*n) return 1;
#ifdef __APPLE__
    if (device == 2 || device == 3) return bw_apple(device, bf, x, y, rows, k, n);
#else
    if (device == 1) return bw_cuda(bf, x, y, rows, k, n);
#endif
    if (device != 0) return 2;
    // Keep only one FP32 projection live, even for the 12288-wide MLP.
    float *w = malloc(k*n*sizeof(float));
    if (!w) return 3;
    for (size_t i = 0; i < k*n; ++i) {
        uint32_t bits = ((uint32_t)bf[2*i] << 16) | ((uint32_t)bf[2*i+1] << 24);
        memcpy(w+i, &bits, sizeof(bits));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, n, k,
                1, x, k, w, k, 0, y, n);
    free(w);
    return 0;
}
