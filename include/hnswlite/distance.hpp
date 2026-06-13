// hnswlite — distance kernels.
// AVX2+FMA paths compiled when the translation unit is built with
// /arch:AVX2 (MSVC) or -mavx2 -mfma (GCC/Clang); scalar fallback otherwise.
#pragma once

#include <cstddef>
#include <cmath>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace hnswlite {

#if defined(__AVX2__)

namespace detail {
// Sum the 8 lanes of an __m256.
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);                  // 4 lanes
    __m128 shuf = _mm_movehdup_ps(lo);        // [1 1 3 3]
    __m128 sums = _mm_add_ps(lo, shuf);       // [0+1, _, 2+3, _]
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
} // namespace detail

inline float l2_sq(const float* a, const float* b, std::size_t dim) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }
    float sum = detail::hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float dot(const float* a, const float* b, std::size_t dim) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = detail::hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

#else // scalar fallback

inline float l2_sq(const float* a, const float* b, std::size_t dim) {
    float sum = 0.f;
    for (std::size_t i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float dot(const float* a, const float* b, std::size_t dim) {
    float sum = 0.f;
    for (std::size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

#endif

// Inner-product "distance": smaller is more similar.
inline float ip_distance(const float* a, const float* b, std::size_t dim) {
    return 1.f - dot(a, b, dim);
}

inline bool simd_enabled() {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

} // namespace hnswlite
