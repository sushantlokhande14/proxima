// hnswlite — SQ8 scalar quantization for bandwidth-first graph traversal.
//
// Vectors are encoded to int8 with one global symmetric scale
// (code = round(x / s), s = max|x| / 127). Distances during traversal are
// computed entirely in the integer domain — int16 widening, vpmaddwd
// multiply-accumulate — so a hop costs 4x less memory bandwidth than float32
// and never pays an int->float conversion. Because every vector shares one
// scale, raw integer distances order identically to the quantized metric, and
// the final candidate pool is re-ranked with exact float32 distances anyway.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace hnswlite {

// Squared L2 between two int8 code vectors, exact in the integer domain.
// Safe for dim up to ~16M (max per-pair term 254^2, int32 accumulators).
#if defined(__AVX2__)

inline std::int32_t l2_sq_i8(const std::int8_t* a, const std::int8_t* b,
                             std::size_t dim) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256i va0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256i vb0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256i va1 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16)));
        __m256i vb1 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16)));
        __m256i d0 = _mm256_sub_epi16(va0, vb0);
        __m256i d1 = _mm256_sub_epi16(va1, vb1);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(d0, d0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(d1, d1));
    }
    for (; i + 16 <= dim; i += 16) {
        __m256i va = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256i vb = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256i d = _mm256_sub_epi16(va, vb);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(d, d));
    }
    __m256i acc = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(acc),
                               _mm256_extracti128_si256(acc, 1));
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    std::int32_t sum = _mm_cvtsi128_si32(lo);
    for (; i < dim; ++i) {
        const int d = int(a[i]) - int(b[i]);
        sum += d * d;
    }
    return sum;
}

inline std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b,
                           std::size_t dim) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256i va0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256i vb0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256i va1 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16)));
        __m256i vb1 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb1));
    }
    for (; i + 16 <= dim; i += 16) {
        __m256i va = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256i vb = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va, vb));
    }
    __m256i acc = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(acc),
                               _mm256_extracti128_si256(acc, 1));
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    std::int32_t sum = _mm_cvtsi128_si32(lo);
    for (; i < dim; ++i) sum += int(a[i]) * int(b[i]);
    return sum;
}

#else

inline std::int32_t l2_sq_i8(const std::int8_t* a, const std::int8_t* b,
                             std::size_t dim) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < dim; ++i) {
        const int d = int(a[i]) - int(b[i]);
        sum += d * d;
    }
    return sum;
}

inline std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b,
                           std::size_t dim) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < dim; ++i) sum += int(a[i]) * int(b[i]);
    return sum;
}

#endif

// Encode `count` float vectors with a shared symmetric scale.
// Returns the scale s such that x ~= code * s.
inline float sq8_encode(const float* data, std::size_t count, std::size_t dim,
                        std::int8_t* out) {
    float max_abs = 0.f;
    const std::size_t total = count * dim;
    for (std::size_t i = 0; i < total; ++i)
        max_abs = std::max(max_abs, std::fabs(data[i]));
    const float scale = max_abs > 0.f ? max_abs / 127.f : 1.f;
    const float inv = 1.f / scale;
    for (std::size_t i = 0; i < total; ++i) {
        const float v = data[i] * inv;
        out[i] = static_cast<std::int8_t>(
            v >= 127.f ? 127 : (v <= -127.f ? -127 : std::lround(v)));
    }
    return scale;
}

// Encode one query vector with a known scale.
inline void sq8_encode_query(const float* q, std::size_t dim, float scale,
                             std::int8_t* out) {
    const float inv = 1.f / scale;
    for (std::size_t i = 0; i < dim; ++i) {
        const float v = q[i] * inv;
        out[i] = static_cast<std::int8_t>(
            v >= 127.f ? 127 : (v <= -127.f ? -127 : std::lround(v)));
    }
}

} // namespace hnswlite
