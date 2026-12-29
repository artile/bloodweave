/* CUDA driver/cuBLAS FFI; no CUDA SDK headers or link-time CUDA dependency. */
#include <dlfcn.h>
#include <limits.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;
typedef void *cublasHandle_t;

/* Each output tile is expanded on the device, not staged as FP32 on the host. */
static const char expand_ptx[] =
    ".version 6.0\n.target sm_60\n.address_size 64\n"
    ".visible .entry expand(.param .u64 src, .param .u64 dst, .param .u64 n) {\n"
    " .reg .pred p; .reg .b32 t,b,d,v; .reg .b64 i,s,o,c,a;\n"
    " ld.param.u64 s,[src]; ld.param.u64 o,[dst]; ld.param.u64 c,[n];\n"
    " mov.u32 t,%tid.x; mov.u32 b,%ctaid.x; mov.u32 d,%ntid.x;\n"
    " mul.wide.u32 i,b,d; cvt.u64.u32 a,t; add.u64 i,i,a;\n"
    " setp.ge.u64 p,i,c; @p bra DONE;\n"
    " shl.b64 a,i,1; add.u64 a,s,a; ld.global.u16 v,[a];\n"
    " shl.b32 v,v,16; shl.b64 a,i,2; add.u64 a,o,a; st.global.u32 [a],v;\n"
    "DONE: ret; }\n";

/*
 * Return 0 on success. All pointers refer to host memory.
 * Single-threaded API: calls must not overlap, including initialization.
 * CUDA libraries, the primary context, module and cuBLAS handle remain alive
 * for the process lifetime. Do not unload this library before process exit.
 */
int bw_cuda(const unsigned char *bf16, const float *x, float *y,
            unsigned long rows, unsigned long in_dim, unsigned long out_dim)
{
    static void *cuda = NULL, *blas = NULL;
    static CUdevice dev = 0;
    static CUcontext ctx = NULL;
    CUcontext popped = NULL;
    static CUmodule module = NULL;
    static CUfunction kernel = NULL;
    CUdeviceptr dx = 0, dy = 0, db = 0, dw = 0;
    static cublasHandle_t handle = NULL;
    static int initialized = 0;
    int retained = 0, pushed = 0, result = 1;
    size_t nx, ny, max_weights, tile, nweight;
    const float alpha = 1.0f, beta = 0.0f;
#define FN(name, ret, args) static ret (*name) args = NULL
    FN(cuInit, CUresult, (unsigned));
    FN(cuDeviceGet, CUresult, (CUdevice *, int));
    FN(cuDevicePrimaryCtxRetain, CUresult, (CUcontext *, CUdevice));
    FN(cuDevicePrimaryCtxRelease, CUresult, (CUdevice));
    FN(cuCtxPushCurrent, CUresult, (CUcontext));
    FN(cuCtxPopCurrent, CUresult, (CUcontext *));
    FN(cuMemAlloc, CUresult, (CUdeviceptr *, size_t));
    FN(cuMemFree, CUresult, (CUdeviceptr));
    FN(cuMemcpyHtoD, CUresult, (CUdeviceptr, const void *, size_t));
    FN(cuMemcpyDtoH, CUresult, (void *, CUdeviceptr, size_t));
    FN(cuModuleLoadData, CUresult, (CUmodule *, const void *));
    FN(cuModuleGetFunction, CUresult, (CUfunction *, CUmodule, const char *));
    FN(cuModuleUnload, CUresult, (CUmodule));
    FN(cuLaunchKernel, CUresult, (CUfunction, unsigned, unsigned, unsigned,
        unsigned, unsigned, unsigned, unsigned, void *, void **, void **));
    FN(cublasCreate, int, (cublasHandle_t *));
    FN(cublasDestroy, int, (cublasHandle_t));
    FN(cublasSgemm, int, (cublasHandle_t, int, int, int, int, int,
        const float *, const float *, int, const float *, int,
        const float *, float *, int));
#undef FN
#define LOAD(lib, fn, symbol) do { \
    void *sym = dlsym((lib), (symbol)); \
    if (!sym || sizeof(fn) != sizeof(sym)) goto cleanup; \
    memcpy(&(fn), &sym, sizeof(fn)); \
} while (0)
    if (!bf16 || !x || !y || !rows || !in_dim || !out_dim ||
        rows > INT_MAX || in_dim > INT_MAX || out_dim > INT_MAX ||
        rows > SIZE_MAX / in_dim || rows * in_dim > SIZE_MAX / sizeof(float) ||
        rows > SIZE_MAX / out_dim || rows * out_dim > SIZE_MAX / sizeof(float) ||
        out_dim > SIZE_MAX / in_dim || out_dim * in_dim > SIZE_MAX / 2)
        return 1;
    nx = (size_t)rows * in_dim * sizeof(float);
    ny = (size_t)rows * out_dim * sizeof(float);
    tile = (32u * 1024u * 1024u) / sizeof(float) / in_dim;
    if (!tile) tile = 1;
    if (tile > out_dim) tile = out_dim;
    if (tile > SIZE_MAX / in_dim || tile * in_dim > SIZE_MAX / sizeof(float)) return 1;
    max_weights = tile * in_dim;
    /* Grid dimension is bounded even for an exceptionally wide single row. */
    if ((max_weights + 255) / 256 > INT_MAX) return 1;
    if (!initialized) {
        cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!cuda) goto cleanup;
        blas = dlopen("libcublas.so.11", RTLD_NOW | RTLD_LOCAL);
        if (!blas) blas = dlopen("libcublas.so.12", RTLD_NOW | RTLD_LOCAL);
        if (!blas) blas = dlopen("libcublas.so.13", RTLD_NOW | RTLD_LOCAL);
        if (!blas) blas = dlopen("libcublas.so", RTLD_NOW | RTLD_LOCAL);
        if (!blas) goto cleanup;
        LOAD(cuda, cuInit, "cuInit");
        LOAD(cuda, cuDeviceGet, "cuDeviceGet");
        LOAD(cuda, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        LOAD(cuda, cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
        LOAD(cuda, cuCtxPushCurrent, "cuCtxPushCurrent_v2");
        LOAD(cuda, cuCtxPopCurrent, "cuCtxPopCurrent_v2");
        LOAD(cuda, cuMemAlloc, "cuMemAlloc_v2");
        LOAD(cuda, cuMemFree, "cuMemFree_v2");
        LOAD(cuda, cuMemcpyHtoD, "cuMemcpyHtoD_v2");
        LOAD(cuda, cuMemcpyDtoH, "cuMemcpyDtoH_v2");
        LOAD(cuda, cuModuleLoadData, "cuModuleLoadData");
        LOAD(cuda, cuModuleGetFunction, "cuModuleGetFunction");
        LOAD(cuda, cuModuleUnload, "cuModuleUnload");
        LOAD(cuda, cuLaunchKernel, "cuLaunchKernel");
        LOAD(blas, cublasCreate, "cublasCreate_v2");
        LOAD(blas, cublasDestroy, "cublasDestroy_v2");
        LOAD(blas, cublasSgemm, "cublasSgemm_v2");
        if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev)) goto cleanup;
        retained = 1;
        if (cuCtxPushCurrent(ctx)) goto cleanup;
        pushed = 1;
        if (cuModuleLoadData(&module, expand_ptx) ||
            cuModuleGetFunction(&kernel, module, "expand") ||
            cublasCreate(&handle)) goto cleanup;
        initialized = 1;
    } else {
        if (cuCtxPushCurrent(ctx)) goto cleanup;
        pushed = 1;
    }
    if (cuMemAlloc(&dx, nx) || cuMemAlloc(&dy, ny) ||
        cuMemAlloc(&db, max_weights * 2) || cuMemAlloc(&dw, max_weights * 4) ||
        cuMemcpyHtoD(dx, x, nx)) goto cleanup;
    for (size_t start = 0; start < out_dim; start += tile) {
        size_t count = out_dim - start < tile ? out_dim - start : tile;
        nweight = count * in_dim;
        uint64_t n = nweight;
        void *args[] = { &db, &dw, &n };
        if (cuMemcpyHtoD(db, bf16 + start * in_dim * 2, nweight * 2) ||
            cuLaunchKernel(kernel, (unsigned)((nweight + 255) / 256), 1, 1,
                           256, 1, 1, 0, NULL, args, NULL) ||
            cublasSgemm(handle, 1, 0, (int)count, (int)rows, (int)in_dim,
                        &alpha, (const float *)(uintptr_t)dw, (int)in_dim,
                        (const float *)(uintptr_t)dx, (int)in_dim, &beta,
                        (float *)(uintptr_t)(dy + start * sizeof(float)), (int)out_dim))
            goto cleanup;
    }
    if (cuMemcpyDtoH(y, dy, ny)) goto cleanup;
    result = 0;
cleanup:
    if (dw) cuMemFree(dw);
    if (db) cuMemFree(db);
    if (dy) cuMemFree(dy);
    if (dx) cuMemFree(dx);
    if (!initialized && handle) { cublasDestroy(handle); handle = NULL; }
    if (!initialized && module) { cuModuleUnload(module); module = NULL; }
    if (pushed) cuCtxPopCurrent(&popped);
    if (!initialized && retained) cuDevicePrimaryCtxRelease(dev);
    if (!initialized && blas) { dlclose(blas); blas = NULL; }
    if (!initialized && cuda) { dlclose(cuda); cuda = NULL; }
    return result;
#undef LOAD
}
