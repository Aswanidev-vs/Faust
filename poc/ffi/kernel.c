// kernel.c - tiny C kernel for Phase 0 FFI benchmarks B1-B3.
//
// Build (MSYS2 gcc, Windows), from poc/ffi:
//   gcc -shared -O3 -o kernel.dll kernel.c -Wl,--out-implib,libkernel.dll.a
//   gcc -O3 -c kernel.c -o kernel.o
//
// kernel.dll is loaded at run time by the purego path (LoadLibrary +
// RegisterLibFunc). kernel.o is linked into the CGO path so the same C body
// is exercised both ways without needing kernel.dll next to the test binary.
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// B1: empty no-op, the pure call/transition cost.
EXPORT void empty_call(void) {}

// B2: callback invoker. Calls fn(arg) `times` times in C and accumulates the
// int64 results, so one Go->C transition measures `times` C->Go callbacks.
typedef int64_t (*cb_fn)(int64_t);

EXPORT int64_t call_cb(cb_fn fn, int64_t arg, int64_t times) {
    int64_t acc = 0;
    for (int64_t i = 0; i < times; i++) {
        acc += fn(arg);
    }
    return acc;
}

// B3 helper: plain int8 dot product.
EXPORT int32_t dot_i8(const int8_t *a, const int8_t *b, int64_t n) {
    int32_t acc = 0;
    for (int64_t i = 0; i < n; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

// Simplified half -> float32 (normals only; subnormals/inf/nan map to 0).
// Kept identical to the Go scalar reference in bench_test.go so the three
// B3 paths (scalar, purego-C, CGO-C) can be compared bit-for-bit.
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    int exp = (int)((h >> 10) & 0x1f);
    uint32_t mant = h & 0x3ff;
    if (exp == 0 || exp == 31) {
        return 0.0f;
    }
    uint32_t bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// B3: Q8_0 dot product. Block layout (34 bytes): uint16 half scale + 32 int8
// weights - the ggml block_q8_0 shape. `nblocks` counts blocks, so the
// element count is nblocks*32. Scalar body on purpose: B3 measures the FFI
// transition, not C-level SIMD tuning.
EXPORT float dot_q8_0(const void *x, const void *y, int64_t nblocks) {
    const uint8_t *xb = (const uint8_t *)x;
    const uint8_t *yb = (const uint8_t *)y;
    float acc = 0.0f;
    for (int64_t blk = 0; blk < nblocks; blk++) {
        const uint8_t *xp = xb + blk * 34;
        const uint8_t *yp = yb + blk * 34;
        float xd = half_to_float((uint16_t)xp[0] | ((uint16_t)xp[1] << 8));
        float yd = half_to_float((uint16_t)yp[0] | ((uint16_t)yp[1] << 8));
        const int8_t *xq = (const int8_t *)(xp + 2);
        const int8_t *yq = (const int8_t *)(yp + 2);
        int32_t s = 0;
        for (int i = 0; i < 32; i++) {
            s += (int32_t)xq[i] * (int32_t)yq[i];
        }
        acc += (float)s * xd * yd;
    }
    return acc;
}
