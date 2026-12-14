// faustkern.c - AVX2 quantized matvec kernels for Faust's decode path.
//
// Loaded at run time through purego (no cgo, no link-time dependency). The
// design follows llama.cpp's ggml CPU vec_dot kernels (Q4_0/Q8_0 weights
// against Q8_0 activations, Q6_K weights against Q8_K activations):
//
//   - Activations are quantized ONCE per matvec into int8 blocks with a
//     per-block float scale (faust_quantize_q8_0 / faust_quantize_q8_k).
//     Their int8 codes are clamped to [-127,127] (never -128; the
//     sign/magnitude tricks below rely on |code| <= 127).
//   - Each weight block is then dotted against the activation block in
//     INTEGER arithmetic with _mm256_maddubs_epi16 (unsigned x signed
//     bytes, pairwise into int16) + _mm256_madd_epi16 (into int32), and
//     the two block scales are applied to the finished integer dot only.
//     No weight is ever converted to float per element, which is what
//     made the previous float-conversion kernels ~4x slower than this.
//
// Pairwise saturation of maddubs cannot trigger: Q4_0 codes-8 lie in
// [-8,7], Q8_0 weights/acts in [-127,127] with the sign trick (worst
// pair 128*127*2 = 32512 < 32767), Q6_K codes in [0,63] (worst pair
// 63*127*2 = 16002).
//
// Every export takes flat pointers plus integer dims and handles rows of
// contiguous weight rows, writing one float32 per row. Parallelism belongs
// to the caller (quant.runRows splits rows across workers; each worker
// quantizes its own activation scratch), so these bodies are
// single-threaded, stateless and allocate nothing.
//
// Activation scratch layouts (Go owns the buffers, C only fills/reads):
//   Q8_0 block  (36 B):  float32 d, int8 qs[32]
//   Q8_K block (292 B):  float32 d, int8 qs[256], int16 bsums[16]
//                        (bsums[t] = sum of qs[16t..16t+15])
//
// Weight block layouts mirror internal/quant (== llama.cpp ggml-common.h):
//   Q4_0 (18 B): d:f16, qs[16] nibbles (low nibble = value j, high = j+16)
//   Q8_0 (34 B): d:f16, qs[32]:int8
//   Q6_K (210 B): ql[128], qh[64], scales[16]:int8, d:f16; code =
//                 (nibble | (2-bit lane << 4)) - 32, scale per 16 values.
//
// Build (from internal/native/csrc, or `make native`):
//   gcc -O3 -mavx2 -mfma -mf16c -shared -o faustkern.dll faustkern.c
//   gcc -O3 -mavx2 -mfma -mf16c -shared -fPIC -o libfaustkern.so faustkern.c
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// FAUST_KERN_ABI is bumped whenever a signature or a layout assumption
// changes; the Go loader refuses a library whose ABI differs, so a stale
// DLL next to the binary degrades to the Go kernels instead of corrupting
// results. v3: single-entry matvecs (quantize+dot in one call). v2: integer vec_dot kernels + activation quantizers (v1 was
// per-element float conversion).
#define FAUST_KERN_ABI 3

#define Q4_0_BLOCK_VALUES 32
#define Q4_0_BLOCK_BYTES 18
#define Q8_0_BLOCK_VALUES 32
#define Q8_0_BLOCK_BYTES 34
#define Q6_K_BLOCK_VALUES 256
#define Q6_K_BLOCK_BYTES 210

#define Q8_0_ACT_BYTES 36   // f32 d + qs[32]
#define Q8_K_ACT_BYTES 292  // f32 d + qs[256] + bsums[16]

// _mm256_set_m128i equivalent (some compilers lack the intrinsic name).
#define MM256_SET_M128I(hi, lo) _mm256_insertf128_si256(_mm256_castsi128_si256(lo), (hi), 1)

static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }

// hsum256 reduces the eight lanes of v to one float.
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// mul_sum_i8_pairs_float-style integer dot: acc += scale * sum(x_i * y_i)
// where x and y are signed int8 vectors. Signs are folded into y
// (sy = sign(y, x)) and magnitudes into x (ax = |x|), so maddubs sees
// unsigned magnitudes in ax and correctly signed bytes in sy.
static inline __m256i mul_sum_i8_epi32(__m256i x, __m256i y, __m256i ones16) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16);
}

// ---------------------------------------------------------------------------
// Activation quantization
// ---------------------------------------------------------------------------

// Quantize one block of n floats: find max|v|, emit d = max/127 and
// qs = round(v/d) clamped to [-127,127]. A zero (or non-finite) block
// emits d = 0 and zero codes, which the dot reads back as zeros.
static inline void quantize_block(const float *x, int n, float *d_out, int8_t *qs) {
    float max = 0.0f;
    for (int i = 0; i < n; i++) {
        const float a = x[i] < 0.0f ? -x[i] : x[i];
        if (a > max) max = a;
    }
    if (!(max > 0.0f)) {
        *d_out = 0.0f;
        memset(qs, 0, (size_t)n);
        return;
    }
    const float d = max / 127.0f;
    *d_out = d;
    const float inv = 1.0f / d;
    for (int i = 0; i < n; i++) {
        int q = _mm_cvtss_si32(_mm_set_ss(x[i] * inv));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qs[i] = (int8_t)q;
    }
}

static inline void quantize_q8_0_into(const float *x, int cols, uint8_t *out) {
    const int blocks = cols / Q8_0_BLOCK_VALUES;
    for (int b = 0; b < blocks; b++) {
        uint8_t *blk = out + (size_t)b * Q8_0_ACT_BYTES;
        quantize_block(x + (size_t)b * Q8_0_BLOCK_VALUES, Q8_0_BLOCK_VALUES,
                       (float *)blk, (int8_t *)(blk + 4));
    }
}

static inline void quantize_q8_k_into(const float *x, int cols, uint8_t *out) {
    const int blocks = cols / Q6_K_BLOCK_VALUES;
    for (int b = 0; b < blocks; b++) {
        uint8_t *blk = out + (size_t)b * Q8_K_ACT_BYTES;
        int8_t *qs = (int8_t *)(blk + 4);
        quantize_block(x + (size_t)b * Q6_K_BLOCK_VALUES, Q6_K_BLOCK_VALUES,
                       (float *)blk, qs);
        int16_t *bsums = (int16_t *)(blk + 4 + Q6_K_BLOCK_VALUES);
        for (int t = 0; t < 16; t++) {
            int s = 0;
            for (int j = 0; j < 16; j++) s += qs[t * 16 + j];
            bsums[t] = (int16_t)s;
        }
    }
}

// ---------------------------------------------------------------------------
// Q4_0 / Q8_0 vec_dot against Q8_0 activations
// ---------------------------------------------------------------------------

// Unpack 16 nibble bytes into 32 value bytes in [0,15]: low 128-bit lane
// holds values 0..15 (low nibbles), high lane values 16..31 (high nibbles),
// matching the activation code order.
static inline __m256i bytes_from_nibbles_32(const uint8_t *rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i *)rsi);
    const __m256i bytes = MM256_SET_M128I(_mm_srli_epi16(tmp, 4), tmp);
    return _mm256_and_si256(bytes, _mm256_set1_epi8(0x0F));
}

static inline float q4_0_dot_row_q8(const uint8_t *row, const uint8_t *act, int blocks) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i off8 = _mm256_set1_epi8(8);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 1 < blocks; b += 2) {
        for (int k = 0; k < 2; k++) {
            const uint8_t *blk = row + (size_t)(b + k) * Q4_0_BLOCK_BYTES;
            const uint8_t *a = act + (size_t)(b + k) * Q8_0_ACT_BYTES;
            float da;
            float scale = f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
            memcpy(&da, a, sizeof(da));
            scale *= da;
            __m256i codes = _mm256_sub_epi8(bytes_from_nibbles_32(blk + 2), off8);
            __m256i y = _mm256_loadu_si256((const __m256i *)(a + 4));
            __m256i s32 = mul_sum_i8_epi32(codes, y, ones16);
            __m256 term = _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(s32));
            if (k == 0) acc0 = _mm256_add_ps(acc0, term);
            else        acc1 = _mm256_add_ps(acc1, term);
        }
    }
    for (; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * Q4_0_BLOCK_BYTES;
        const uint8_t *a = act + (size_t)b * Q8_0_ACT_BYTES;
        float da;
        memcpy(&da, a, sizeof(da));
        const float scale = f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * da;
        __m256i codes = _mm256_sub_epi8(bytes_from_nibbles_32(blk + 2), off8);
        __m256i y = _mm256_loadu_si256((const __m256i *)(a + 4));
        __m256i s32 = mul_sum_i8_epi32(codes, y, ones16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(s32), acc0);
    }
    return hsum256(_mm256_add_ps(acc0, acc1));
}

static inline float q8_0_dot_row_q8(const uint8_t *row, const uint8_t *act, int blocks) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 1 < blocks; b += 2) {
        for (int k = 0; k < 2; k++) {
            const uint8_t *blk = row + (size_t)(b + k) * Q8_0_BLOCK_BYTES;
            const uint8_t *a = act + (size_t)(b + k) * Q8_0_ACT_BYTES;
            float da;
            memcpy(&da, a, sizeof(da));
            const float scale = f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * da;
            __m256i w = _mm256_loadu_si256((const __m256i *)(blk + 2));
            __m256i y = _mm256_loadu_si256((const __m256i *)(a + 4));
            __m256i s32 = mul_sum_i8_epi32(w, y, ones16);
            __m256 term = _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(s32));
            if (k == 0) acc0 = _mm256_add_ps(acc0, term);
            else        acc1 = _mm256_add_ps(acc1, term);
        }
    }
    for (; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * Q8_0_BLOCK_BYTES;
        const uint8_t *a = act + (size_t)b * Q8_0_ACT_BYTES;
        float da;
        memcpy(&da, a, sizeof(da));
        const float scale = f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * da;
        __m256i w = _mm256_loadu_si256((const __m256i *)(blk + 2));
        __m256i y = _mm256_loadu_si256((const __m256i *)(a + 4));
        __m256i s32 = mul_sum_i8_epi32(w, y, ones16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(s32), acc0);
    }
    return hsum256(_mm256_add_ps(acc0, acc1));
}

// ---------------------------------------------------------------------------
// Q6_K vec_dot against Q8_K activations
// ---------------------------------------------------------------------------

// Shuffle rows selecting, for pair p, sub-block scales (2p, 2p+1): the
// first 8 bytes (epi16 lanes 0..7, values 0..15) take scale 2p, the last
// 8 bytes (lanes 8..15, values 16..31) take scale 2p+1.
static const uint8_t kScaleMask[8][16] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
    {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
    {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
    {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9},
    {10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13},
    {14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15},
};

static inline float q6_k_dot_row_q8k(const uint8_t *row, const uint8_t *act, int blocks) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0c = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i mc0 = _mm256_set1_epi8((char)0xC0);
    __m256 acc = _mm256_setzero_ps();

    for (int b = 0; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * Q6_K_BLOCK_BYTES;
        const uint8_t *a = act + (size_t)b * Q8_K_ACT_BYTES;
        float da;
        memcpy(&da, a, sizeof(da));
        const float d = da * f16_to_f32((uint16_t)(blk[208] | ((uint16_t)blk[209] << 8)));
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const __m128i scales = _mm_loadu_si128((const __m128i *)(blk + 192));
        const int8_t *q8 = (const int8_t *)(a + 4);

        // Bias correction for the "-32" in every code: 32 * sum_t
        // scale[t]*bsums[t], distributed over epi32 lanes. Any lane
        // partition is fine because the lanes are summed at the end.
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)(a + 4 + Q6_K_BLOCK_VALUES));
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales16), 5);

        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 2; j++) {
            const __m256i qb1 = _mm256_loadu_si256((const __m256i *)(ql + j * 64));
            const __m256i qb2 = _mm256_loadu_si256((const __m256i *)(ql + j * 64 + 32));
            const __m256i qhb = _mm256_loadu_si256((const __m256i *)(qh + j * 32));

            const __m256i code0 = _mm256_or_si256(_mm256_and_si256(qb1, m0f),
                _mm256_slli_epi16(_mm256_and_si256(qhb, m03), 4));
            const __m256i code1 = _mm256_or_si256(_mm256_and_si256(qb2, m0f),
                _mm256_slli_epi16(_mm256_and_si256(qhb, m0c), 2));
            const __m256i code2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m0f),
                _mm256_and_si256(qhb, m30));
            const __m256i code3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(qb2, 4), m0f),
                _mm256_srli_epi16(_mm256_and_si256(qhb, mc0), 2));

            const __m256i codes[4] = {code0, code1, code2, code3};
            for (int g = 0; g < 4; g++) {
                const __m256i y = _mm256_loadu_si256((const __m256i *)(q8 + j * 128 + g * 32));
                const __m256i p16 = _mm256_maddubs_epi16(codes[g], y);
                const __m128i mask = _mm_loadu_si128((const __m128i *)kScaleMask[j * 4 + g]);
                const __m128i sc = _mm_shuffle_epi8(scales, mask);
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_cvtepi8_epi16(sc), p16));
            }
        }
        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum256(acc);
}

// ---------------------------------------------------------------------------
// Exports. faust_abi returns FAUST_KERN_ABI so the loader can reject a
// stale library. Matvec arguments are validated by the Go caller
// (internal/quant), which owns the error messages and exact lengths.
// ---------------------------------------------------------------------------

EXPORT int32_t faust_abi(void) { return FAUST_KERN_ABI; }

// Each matvec quantizes the float activations into the caller's act
// scratch (one FFI crossing per matvec), then dots every row against
// them. In the parallel Go path each worker chunk re-quantizes into its
// own pooled scratch; cols is at most a few thousand, so the redundant
// quantization is negligible next to the row dots.
EXPORT void faust_q4_0_matvec(float *dst, const uint8_t *w, const float *x, uint8_t *act,
                              int32_t rows, int32_t cols) {
    if (dst == NULL || w == NULL || x == NULL || act == NULL || rows <= 0 || cols <= 0) return;
    quantize_q8_0_into(x, cols, act);
    const int blocks = cols / Q4_0_BLOCK_VALUES;
    const size_t rowBytes = (size_t)blocks * Q4_0_BLOCK_BYTES;
    for (int32_t i = 0; i < rows; i++) {
        dst[i] = q4_0_dot_row_q8(w + (size_t)i * rowBytes, act, blocks);
    }
}

EXPORT void faust_q8_0_matvec(float *dst, const uint8_t *w, const float *x, uint8_t *act,
                              int32_t rows, int32_t cols) {
    if (dst == NULL || w == NULL || x == NULL || act == NULL || rows <= 0 || cols <= 0) return;
    quantize_q8_0_into(x, cols, act);
    const int blocks = cols / Q8_0_BLOCK_VALUES;
    const size_t rowBytes = (size_t)blocks * Q8_0_BLOCK_BYTES;
    for (int32_t i = 0; i < rows; i++) {
        dst[i] = q8_0_dot_row_q8(w + (size_t)i * rowBytes, act, blocks);
    }
}

EXPORT void faust_q6_k_matvec(float *dst, const uint8_t *w, const float *x, uint8_t *act,
                              int32_t rows, int32_t cols) {
    if (dst == NULL || w == NULL || x == NULL || act == NULL || rows <= 0 || cols <= 0) return;
    quantize_q8_k_into(x, cols, act);
    const int blocks = cols / Q6_K_BLOCK_VALUES;
    const size_t rowBytes = (size_t)blocks * Q6_K_BLOCK_BYTES;
    for (int32_t i = 0; i < rows; i++) {
        dst[i] = q6_k_dot_row_q8k(w + (size_t)i * rowBytes, act, blocks);
    }
}
