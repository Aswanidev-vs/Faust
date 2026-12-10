// kernel.c — tiny C kernel for Phase 0 FFI benchmarks B1-B3.
// Build (MSYS2 gcc, Windows): gcc -shared -O3 -o kernel.dll kernel.c
// Exports used by both the CGO path (via #cgo LDFLAGS -L. -lkernel) and
// the purego path (LoadLibrary + RegisterLibFunc).
#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// Empty no-op used for B1 overhead measurement (same signature via both FFI paths).
EXPORT void noop(void) {}

// Callback invoker for B2: calls fn(n_calls) exactly `times` times in C,
// accumulating the int64 results. Lets us measure Go-callback round-trip
// cost with one Go->C transition per benchmark op instead of per callback.
typedef int64_t (*cb_fn)(int64_t);
EXPORT int64_t call_cb(cb_fn fn, int64_t n_calls, int64_t times) {
    int64_t acc = 0;
    for (int64_t i = 0; i < times; i++) {
        acc += fn(n_calls);
    }
    return acc;
}

// Scalar int8 dot product (plain C, -O3 may auto-vectorize; that is fine —
// it is the same kernel body exercised via CGO and via purego).
EXPORT int32_t dot_i8(const int8_t *a, const int8_t *b, int64_t n) {
    int32_t acc = 0;
    for (int64_t i = 0; i < n; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

// Q8_0 dot: block of 32 int8 with a float32 scale (the ggml block_q8_0
// layout: 2-byte scale + 32 int8 weights). n is in blocks.
// Returns float32 dot(x_block, y_block) accumulated in float32, mirroring
// ggml's ggml_vec_dot_q8_0_f32 shape. Straightforward scalar loop; the
// point of B3 is the FFI transition cost, not C-level SIMD tuning.
EXPORT float dot_q8_0(const void *x, const void *y, int64_t nblocks) {
    const uint8_t *xb = (const uint8_t *)x;
    const uint8_t *yb = (const uint8_t *)y;
    float acc = 0.0f;
    for (int64_t blk = 0; blk < nblocks; blk++) {
        // ggml block_q8_0: float d (2 bytes in file, ggml_half) + int8 qs[32].
        // We use a simplified layout here: uint16 scale bits = float16 d,
        // matching ggml's on-disk 34-byte block. Convert via a small table-free
        // half->float routine to keep the kernel self-contained.
        const uint8_t *xp = xb + blk * 34;
        const uint8_t *yp = yb + blk * 34;
        uint16_t xh = (uint16_t)xp[0] | ((uint16_t)xp[1] << 8);
        uint16_t yh = (uint16_t)yp[0] | ((uint16_t)yp[1] << 8);
        // half -> float
        uint32_t sign = (uint32_t)(xh >> 15) << 31;
        int exp = (int)((xh >> 10) & 0x1f);
        uint32_t mant = xh & 0x3ff;
        float xd;
        if (exp == 0) {
            xd = 0.0f;
        } else if (exp == 31) {
            xd = 0.0f;
        } else {
            uint32_t bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
            __builtin_memcpy(&xd, &bits, 4);
        }
        sign = (uint32_t)(yh >> 15) << 31;
        exp = (int)((yh >> 10) & 0x1f);
        mant = yh & 0x3ff;
        float yd;
        if (exp == 0) {
            yd = 0.0f;
        } else if (exp == 31) {
            yd = 0.0f;
        } else {
            uint32_t bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
            __builtin_memcpy(&yd, &bits, 4);
        }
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
