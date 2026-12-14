/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <assert.h>
#include <emmintrin.h>  // SSE2
#include <smmintrin.h>  /* SSE4.1 */
#include <immintrin.h>  /* AVX2 */

#include "avm/avm_integer.h"
#include "avm_dsp/x86/mem_sse2.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/txb_common.h"
#include "avm_dsp/x86/synonyms.h"
#include "avm_dsp/x86/synonyms_avx2.h"

static INLINE void _yy256_fill_buffer(__m256i *buff, __m256i *end,
                                      __m256i zeros) {
  do {
    _mm256_storeu_si256(buff, zeros);
    buff++;
  } while (buff < end);
}

void av2_txb_init_levels_skip_avx2(const tran_low_t *const coeff,
                                   const int width, const int height,
                                   uint8_t *const levels) {
  const int stride = width + TX_PAD_LEFT;
  const __m256i y_zeros = _mm256_setzero_si256();
  const __m128i x_zeros = _mm_setzero_si128();
  uint8_t *lvl_top_buf = levels;
  uint8_t *lvl_top_buf_end =
      lvl_top_buf + sizeof(*levels) * (TX_PAD_TOP * stride);
  _yy256_fill_buffer((__m256i *)lvl_top_buf, (__m256i *)lvl_top_buf_end,
                     y_zeros);
  int i = 0;
  uint8_t *ls = levels;
  const tran_low_t *cf = coeff;
  ls += TX_PAD_TOP * stride;
  if (width == 4) {
    do {
      const __m256i c0 = yy_loadu_256(cf);
      const __m256i c1 = yy_loadu_256(cf + 8);
      const __m256i abs01 = _mm256_abs_epi16(_mm256_packs_epi32(c0, c1));
      const __m256i abs01_8 = _mm256_packs_epi16(y_zeros, abs01);
      const __m256i res_ = _mm256_shuffle_epi32(abs01_8, 0xd8);
      const __m256i res = _mm256_permute4x64_epi64(res_, 0xd8);
      yy_storeu_256(ls, res);
      ls += 32;
      cf += 16;
      i += 4;
    } while (i < height);
  } else if (width == 8) {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      const __m128i res0 = _mm256_castsi256_si128(res);
      const __m128i res1 = _mm256_extracti128_si256(res, 1);
      xx_storel_32(ls, x_zeros);
      xx_storel_64(ls + TX_PAD_LEFT, res0);
      xx_storel_32(ls + stride, x_zeros);
      xx_storel_64(ls + stride + TX_PAD_LEFT, _mm_srli_si128(res0, 8));
      xx_storel_32(ls + stride * 2, x_zeros);
      xx_storel_64(ls + stride * 2 + TX_PAD_LEFT, res1);
      xx_storel_32(ls + stride * 3, x_zeros);
      xx_storel_64(ls + stride * 3 + TX_PAD_LEFT, _mm_srli_si128(res1, 8));
      cf += 32;
      ls += stride << 2;
      i += 4;
    } while (i < height);
  } else if (width == 16) {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      xx_storel_32(ls, x_zeros);
      xx_storeu_128(ls + TX_PAD_LEFT, _mm256_castsi256_si128(res));
      xx_storel_32(ls + stride, x_zeros);
      xx_storeu_128(ls + stride + TX_PAD_LEFT,
                    _mm256_extracti128_si256(res, 1));
      cf += 32;
      ls += stride << 1;
      i += 2;
    } while (i < height);
  } else {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      xx_storel_32(ls, x_zeros);
      yy_storeu_256(ls + TX_PAD_LEFT, res);
      cf += 32;
      ls += stride;
      i += 1;
    } while (i < height);
  }
}

void av2_txb_init_levels_signs_avx2(const tran_low_t *const coeff,
                                    const int width, const int height,
                                    uint8_t *const levels,
                                    int8_t *const signs) {
  const int stride = width + TX_PAD_HOR;
  const __m256i y_zeros = _mm256_setzero_si256();
  const __m128i x_zeros = _mm_setzero_si128();
  const __m256i one16 = _mm256_set1_epi16(1);
  uint8_t *lvl_top_buf = levels;
  uint8_t *lvl_top_buf_end =
      lvl_top_buf + sizeof(*levels) * (TX_PAD_TOP * stride);
  _yy256_fill_buffer((__m256i *)lvl_top_buf, (__m256i *)lvl_top_buf_end,
                     y_zeros);
  int8_t *si_bot_buf =
      signs + stride * height + sizeof(*signs) * (TX_PAD_TOP * stride);
  int8_t *si_bot_buf_end =
      si_bot_buf + sizeof(*signs) * (TX_PAD_BOTTOM * stride);
  _yy256_fill_buffer((__m256i *)si_bot_buf, (__m256i *)si_bot_buf_end, y_zeros);

  const int32_t lvl_bot_len = sizeof(*levels) * (TX_PAD_BOTTOM * stride);
  uint8_t *lvl_bot_buf_end = levels + (height + TX_PAD_VER) * stride;
  uint8_t *lvl_bot_buf = lvl_bot_buf_end - ((lvl_bot_len + 31) & (~31));
  do {
    yy_storeu_256(lvl_bot_buf, y_zeros);
    lvl_bot_buf += 32;
  } while (lvl_bot_buf < lvl_bot_buf_end);

  int i = 0;
  uint8_t *ls = levels;
  int8_t *si = signs;
  const tran_low_t *cf = coeff;

  ls += TX_PAD_TOP * stride;
  si += TX_PAD_TOP * stride;

  if (width == 4) {
    do {
      const __m256i c0 = yy_loadu_256(cf);
      const __m256i c1 = yy_loadu_256(cf + 8);
      const __m256i c0c1 = _mm256_packs_epi32(c0, c1);
      const __m256i abs01 = _mm256_abs_epi16(c0c1);
      const __m256i abs01_8 = _mm256_packs_epi16(y_zeros, abs01);
      const __m256i sig01 = _mm256_sign_epi16(one16, c0c1);
      const __m256i sig01_8 = _mm256_packs_epi16(y_zeros, sig01);
      const __m256i res_ = _mm256_shuffle_epi32(abs01_8, 0xd8);
      const __m256i res = _mm256_permute4x64_epi64(res_, 0xd8);
      const __m256i res_sig_ = _mm256_shuffle_epi32(sig01_8, 0xd8);
      const __m256i res_sig = _mm256_permute4x64_epi64(res_sig_, 0xd8);
      yy_storeu_256(ls, res);
      yy_storeu_256(si, res_sig);
      ls += 32;
      si += 32;
      cf += 16;
      i += 4;
    } while (i < height);
  } else if (width == 8) {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      const __m128i res0 = _mm256_castsi256_si128(res);
      const __m128i res1 = _mm256_extracti128_si256(res, 1);
      const __m256i sigAB = _mm256_sign_epi16(one16, coeffAB);
      const __m256i sigCD = _mm256_sign_epi16(one16, coeffCD);
      const __m256i sigABCD = _mm256_packs_epi16(sigAB, sigCD);
      const __m256i sig_ = _mm256_permute4x64_epi64(sigABCD, 0xd8);
      const __m256i sig = _mm256_shuffle_epi32(sig_, 0xd8);
      const __m128i sig0 = _mm256_castsi256_si128(sig);
      const __m128i sig1 = _mm256_extracti128_si256(sig, 1);
      xx_storel_32(ls, x_zeros);
      xx_storel_64(ls + TX_PAD_LEFT, res0);
      xx_storel_32(ls + stride, x_zeros);
      xx_storel_64(ls + stride + TX_PAD_LEFT, _mm_srli_si128(res0, 8));
      xx_storel_32(ls + stride * 2, x_zeros);
      xx_storel_64(ls + stride * 2 + TX_PAD_LEFT, res1);
      xx_storel_32(ls + stride * 3, x_zeros);
      xx_storel_64(ls + stride * 3 + TX_PAD_LEFT, _mm_srli_si128(res1, 8));
      xx_storel_32(si, x_zeros);
      xx_storel_64(si + TX_PAD_LEFT, sig0);
      xx_storel_32(si + stride, x_zeros);
      xx_storel_64(si + stride + TX_PAD_LEFT, _mm_srli_si128(sig0, 8));
      xx_storel_32(si + stride * 2, x_zeros);
      xx_storel_64(si + stride * 2 + TX_PAD_LEFT, sig1);
      xx_storel_32(si + stride * 3, x_zeros);
      xx_storel_64(si + stride * 3 + TX_PAD_LEFT, _mm_srli_si128(sig1, 8));
      cf += 32;
      ls += stride << 2;
      si += stride << 2;
      i += 4;
    } while (i < height);
  } else if (width == 16) {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      const __m256i sigAB = _mm256_sign_epi16(one16, coeffAB);
      const __m256i sigCD = _mm256_sign_epi16(one16, coeffCD);
      const __m256i sigABCD = _mm256_packs_epi16(sigAB, sigCD);
      const __m256i sig_ = _mm256_permute4x64_epi64(sigABCD, 0xd8);
      const __m256i sig = _mm256_shuffle_epi32(sig_, 0xd8);
      xx_storel_32(ls, x_zeros);
      xx_storeu_128(ls + TX_PAD_LEFT, _mm256_castsi256_si128(res));
      xx_storel_32(ls + stride, x_zeros);
      xx_storeu_128(ls + stride + TX_PAD_LEFT,
                    _mm256_extracti128_si256(res, 1));
      xx_storel_32(si, x_zeros);
      xx_storeu_128(si + TX_PAD_LEFT, _mm256_castsi256_si128(sig));
      xx_storel_32(si + stride, x_zeros);
      xx_storeu_128(si + stride + TX_PAD_LEFT,
                    _mm256_extracti128_si256(sig, 1));
      cf += 32;
      ls += stride << 1;
      si += stride << 1;
      i += 2;
    } while (i < height);
  } else {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      const __m256i sigAB = _mm256_sign_epi16(one16, coeffAB);
      const __m256i sigCD = _mm256_sign_epi16(one16, coeffCD);
      const __m256i sigABCD = _mm256_packs_epi16(sigAB, sigCD);
      const __m256i sig_ = _mm256_permute4x64_epi64(sigABCD, 0xd8);
      const __m256i sig = _mm256_shuffle_epi32(sig_, 0xd8);
      xx_storel_32(ls, x_zeros);
      yy_storeu_256(ls + TX_PAD_LEFT, res);
      xx_storel_32(si, x_zeros);
      yy_storeu_256(si + TX_PAD_LEFT, sig);
      cf += 32;
      ls += stride;
      si += stride;
      i += 1;
    } while (i < height);
  }
}

void av2_txb_init_levels_avx2(const tran_low_t *const coeff, const int width,
                              const int height, uint8_t *const levels) {
  const int stride = width + TX_PAD_HOR;
  const __m256i y_zeros = _mm256_setzero_si256();

  const int32_t bottom_len = sizeof(*levels) * (TX_PAD_BOTTOM * stride);
  uint8_t *bottom_buf_end = levels + (height + TX_PAD_BOTTOM) * stride;
  uint8_t *bottom_buf = bottom_buf_end - ((bottom_len + 31) & (~31));

  do {
    yy_storeu_256(bottom_buf, y_zeros);
    bottom_buf += 32;
  } while (bottom_buf < bottom_buf_end);

  int i = 0;
  uint8_t *ls = levels;
  const tran_low_t *cf = coeff;
  if (width == 4) {
    do {
      const __m256i c0 = yy_loadu_256(cf);
      const __m256i c1 = yy_loadu_256(cf + 8);
      const __m256i abs01 = _mm256_abs_epi16(_mm256_packs_epi32(c0, c1));
      const __m256i abs01_8 = _mm256_packs_epi16(abs01, y_zeros);
      const __m256i res_ = _mm256_shuffle_epi32(abs01_8, 0xd8);
      const __m256i res = _mm256_permute4x64_epi64(res_, 0xd8);
      yy_storeu_256(ls, res);
      ls += 32;
      cf += 16;
      i += 4;
    } while (i < height);
  } else if (width == 8) {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      const __m128i res0 = _mm256_castsi256_si128(res);
      const __m128i res1 = _mm256_extracti128_si256(res, 1);
      xx_storel_64(ls, res0);
      *(int32_t *)(ls + width) = 0;
      xx_storel_64(ls + stride, _mm_srli_si128(res0, 8));
      *(int32_t *)(ls + width + stride) = 0;
      xx_storel_64(ls + stride * 2, res1);
      *(int32_t *)(ls + width + stride * 2) = 0;
      xx_storel_64(ls + stride * 3, _mm_srli_si128(res1, 8));
      *(int32_t *)(ls + width + stride * 3) = 0;
      cf += 32;
      ls += stride << 2;
      i += 4;
    } while (i < height);
  } else if (width == 16) {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      xx_storeu_128(ls, _mm256_castsi256_si128(res));
      xx_storeu_128(ls + stride, _mm256_extracti128_si256(res, 1));
      cf += 32;
      *(int32_t *)(ls + width) = 0;
      *(int32_t *)(ls + stride + width) = 0;
      ls += stride << 1;
      i += 2;
    } while (i < height);
  } else {
    do {
      const __m256i coeffA = yy_loadu_256(cf);
      const __m256i coeffB = yy_loadu_256(cf + 8);
      const __m256i coeffC = yy_loadu_256(cf + 16);
      const __m256i coeffD = yy_loadu_256(cf + 24);
      const __m256i coeffAB = _mm256_packs_epi32(coeffA, coeffB);
      const __m256i coeffCD = _mm256_packs_epi32(coeffC, coeffD);
      const __m256i absAB = _mm256_abs_epi16(coeffAB);
      const __m256i absCD = _mm256_abs_epi16(coeffCD);
      const __m256i absABCD = _mm256_packs_epi16(absAB, absCD);
      const __m256i res_ = _mm256_permute4x64_epi64(absABCD, 0xd8);
      const __m256i res = _mm256_shuffle_epi32(res_, 0xd8);
      yy_storeu_256(ls, res);
      cf += 32;
      *(int32_t *)(ls + width) = 0;
      ls += stride;
      i += 1;
    } while (i < height);
  }
}

// =============================================================================
// av2_get_nz_map_contexts_avx2
// =============================================================================

static AVM_FORCE_INLINE __m128i load_8bit_4x4_s8_avx2(const uint8_t *src) {
  const __m256i v = _mm256_loadu_si256((const __m256i *)src);
  const __m128 lo = _mm_castsi128_ps(_mm256_castsi256_si128(v));
  const __m128 hi = _mm_castsi128_ps(_mm256_extracti128_si256(v, 1));
  return _mm_castps_si128(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0)));
}

static AVM_FORCE_INLINE __m256i load_8bit_4x8_s8_avx2(const uint8_t *src) {
  const __m256 v0 =
      _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)src));
  const __m256 v1 =
      _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(src + 32)));
  const __m256 shuf = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
  return _mm256_permute4x64_epi64(_mm256_castps_si256(shuf), 0xd8);
}

static AVM_FORCE_INLINE __m128i load_8bit_8x2_avx2(const uint8_t *src,
                                                   const int stride) {
  const __m128i r0 = _mm_loadl_epi64((const __m128i *)src);
  const __m128i r1 = _mm_loadl_epi64((const __m128i *)(src + stride));
  return _mm_unpacklo_epi64(r0, r1);
}

static AVM_FORCE_INLINE __m256i load_8bit_8x4_avx2(const uint8_t *src,
                                                   const int stride) {
  const __m128i r01 = load_8bit_8x2_avx2(src, stride);
  const __m128i r23 = load_8bit_8x2_avx2(src + 2 * stride, stride);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(r01), r23, 1);
}

static AVM_FORCE_INLINE __m256i load_8bit_16x2_avx2(const uint8_t *src,
                                                    const int stride) {
  const __m128i r0 = _mm_loadu_si128((const __m128i *)src);
  const __m128i r1 = _mm_loadu_si128((const __m128i *)(src + stride));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
}

static AVM_FORCE_INLINE void load_levels_4x4x5_avx2(
    const uint8_t *const src, const ptrdiff_t *const offsets,
    __m128i *const level) {
  const int stride = 4 + TX_PAD_HOR;
  level[0] = load_8bit_4x4_s8_avx2(src + 1);
  level[1] = load_8bit_4x4_s8_avx2(src + stride);
  level[2] = load_8bit_4x4_s8_avx2(src + offsets[0]);
  level[3] = load_8bit_4x4_s8_avx2(src + offsets[1]);
  level[4] = load_8bit_4x4_s8_avx2(src + offsets[2]);
}

static AVM_FORCE_INLINE void load_levels_4x8x5_avx2(
    const uint8_t *const src, const ptrdiff_t *const offsets,
    __m256i *const level) {
  const int stride = 4 + TX_PAD_HOR;
  level[0] = load_8bit_4x8_s8_avx2(src + 1);
  level[1] = load_8bit_4x8_s8_avx2(src + stride);
  level[2] = load_8bit_4x8_s8_avx2(src + offsets[0]);
  level[3] = load_8bit_4x8_s8_avx2(src + offsets[1]);
  level[4] = load_8bit_4x8_s8_avx2(src + offsets[2]);
}

static AVM_FORCE_INLINE void load_levels_8x2x5_avx2(
    const uint8_t *const src, const int stride, const ptrdiff_t *const offsets,
    __m128i *const level) {
  level[0] = load_8bit_8x2_avx2(src + 1, stride);
  level[1] = load_8bit_8x2_avx2(src + stride, stride);
  level[2] = load_8bit_8x2_avx2(src + offsets[0], stride);
  level[3] = load_8bit_8x2_avx2(src + offsets[1], stride);
  level[4] = load_8bit_8x2_avx2(src + offsets[2], stride);
}

static AVM_FORCE_INLINE void load_levels_8x4x5_avx2(
    const uint8_t *const src, const int stride, const ptrdiff_t *const offsets,
    __m256i *const level) {
  level[0] = load_8bit_8x4_avx2(src + 1, stride);
  level[1] = load_8bit_8x4_avx2(src + stride, stride);
  level[2] = load_8bit_8x4_avx2(src + offsets[0], stride);
  level[3] = load_8bit_8x4_avx2(src + offsets[1], stride);
  level[4] = load_8bit_8x4_avx2(src + offsets[2], stride);
}

static AVM_FORCE_INLINE void load_levels_16x1x5_avx2(
    const uint8_t *const src, const int stride, const ptrdiff_t *const offsets,
    __m128i *const level) {
  level[0] = _mm_loadu_si128((const __m128i *)(src + 1));
  level[1] = _mm_loadu_si128((const __m128i *)(src + stride));
  level[2] = _mm_loadu_si128((const __m128i *)(src + offsets[0]));
  level[3] = _mm_loadu_si128((const __m128i *)(src + offsets[1]));
  level[4] = _mm_loadu_si128((const __m128i *)(src + offsets[2]));
}

static AVM_FORCE_INLINE void load_levels_16x2x5_avx2(
    const uint8_t *const src, const int stride, const ptrdiff_t *const offsets,
    __m256i *const level) {
  level[0] = load_8bit_16x2_avx2(src + 1, stride);
  level[1] = load_8bit_16x2_avx2(src + stride, stride);
  level[2] = load_8bit_16x2_avx2(src + offsets[0], stride);
  level[3] = load_8bit_16x2_avx2(src + offsets[1], stride);
  level[4] = load_8bit_16x2_avx2(src + offsets[2], stride);
}

static AVM_FORCE_INLINE void load_levels_32x1x5_avx2(
    const uint8_t *const src, const int stride, const ptrdiff_t *const offsets,
    __m256i *const level) {
  level[0] = _mm256_loadu_si256((const __m256i *)(src + 1));
  level[1] = _mm256_loadu_si256((const __m256i *)(src + stride));
  level[2] = _mm256_loadu_si256((const __m256i *)(src + offsets[0]));
  level[3] = _mm256_loadu_si256((const __m256i *)(src + offsets[1]));
  level[4] = _mm256_loadu_si256((const __m256i *)(src + offsets[2]));
}

static AVM_FORCE_INLINE __m128i ctx_2d_kernel_128(const __m128i *const level,
                                                  const __m128i clip1,
                                                  const __m128i clip2) {
  __m128i count = _mm_min_epu8(level[0], clip1);
  count = _mm_add_epi8(count, _mm_min_epu8(level[1], clip1));
  count = _mm_add_epi8(count, _mm_min_epu8(level[2], clip1));
  count = _mm_add_epi8(count, _mm_min_epu8(level[3], clip1));
  count = _mm_add_epi8(count, _mm_min_epu8(level[4], clip1));
  count = _mm_avg_epu8(count, _mm_setzero_si128());
  return _mm_min_epu8(count, clip2);
}

static AVM_FORCE_INLINE __m256i ctx_2d_kernel_256(const __m256i *const level,
                                                  const __m256i clip1,
                                                  const __m256i clip2) {
  __m256i count = _mm256_min_epu8(level[0], clip1);
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[1], clip1));
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[2], clip1));
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[3], clip1));
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[4], clip1));
  count = _mm256_avg_epu8(count, _mm256_setzero_si256());
  return _mm256_min_epu8(count, clip2);
}

static AVM_FORCE_INLINE __m128i ctx_1d_kernel_128(const __m128i *const level,
                                                  const __m128i clip1,
                                                  const __m128i clip2) {
  const __m128i c3 = _mm_set1_epi8(3);
  __m128i count = _mm_min_epu8(level[0], clip1);
  count = _mm_add_epi8(count, _mm_min_epu8(level[1], clip1));
  count = _mm_add_epi8(count, _mm_min_epu8(level[2], c3));
  count = _mm_add_epi8(count, _mm_min_epu8(level[3], c3));
  count = _mm_add_epi8(count, _mm_min_epu8(level[4], c3));
  count = _mm_avg_epu8(count, _mm_setzero_si128());
  return _mm_min_epu8(count, clip2);
}

static AVM_FORCE_INLINE __m256i ctx_1d_kernel_256(const __m256i *const level,
                                                  const __m256i clip1,
                                                  const __m256i clip2) {
  const __m256i c3 = _mm256_set1_epi8(3);
  __m256i count = _mm256_min_epu8(level[0], clip1);
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[1], clip1));
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[2], c3));
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[3], c3));
  count = _mm256_add_epi8(count, _mm256_min_epu8(level[4], c3));
  count = _mm256_avg_epu8(count, _mm256_setzero_si256());
  return _mm256_min_epu8(count, clip2);
}

static AVM_FORCE_INLINE __m128i
ctx_2d_chroma_kernel_128(const __m128i l0, const __m128i l1, const __m128i l2,
                         const __m128i clip, const __m128i offset) {
  const __m128i c3 = _mm_set1_epi8(3);
  __m128i count = _mm_min_epu8(l0, clip);
  count = _mm_add_epi8(count, _mm_min_epu8(l1, clip));
  count = _mm_add_epi8(count, _mm_min_epu8(l2, clip));
  count = _mm_avg_epu8(count, _mm_setzero_si128());
  count = _mm_min_epu8(count, c3);
  return _mm_add_epi8(count, offset);
}

static AVM_FORCE_INLINE __m256i
ctx_2d_chroma_kernel_256(const __m256i l0, const __m256i l1, const __m256i l2,
                         const __m256i clip, const __m256i offset) {
  const __m256i c3 = _mm256_set1_epi8(3);
  __m256i count = _mm256_min_epu8(l0, clip);
  count = _mm256_add_epi8(count, _mm256_min_epu8(l1, clip));
  count = _mm256_add_epi8(count, _mm256_min_epu8(l2, clip));
  count = _mm256_avg_epu8(count, _mm256_setzero_si256());
  count = _mm256_min_epu8(count, c3);
  return _mm256_add_epi8(count, offset);
}

static AVM_FORCE_INLINE __m128i ctx_1d_chroma_kernel_128(const __m128i l0,
                                                         const __m128i l1,
                                                         const __m128i clip,
                                                         const __m128i offset) {
  const __m128i c3 = _mm_set1_epi8(3);
  __m128i count = _mm_min_epu8(l0, clip);
  count = _mm_add_epi8(count, _mm_min_epu8(l1, clip));
  count = _mm_avg_epu8(count, _mm_setzero_si128());
  count = _mm_min_epu8(count, c3);
  return _mm_add_epi8(count, offset);
}

static AVM_FORCE_INLINE __m256i ctx_1d_chroma_kernel_256(const __m256i l0,
                                                         const __m256i l1,
                                                         const __m256i clip,
                                                         const __m256i offset) {
  const __m256i c3 = _mm256_set1_epi8(3);
  __m256i count = _mm256_min_epu8(l0, clip);
  count = _mm256_add_epi8(count, _mm256_min_epu8(l1, clip));
  count = _mm256_avg_epu8(count, _mm256_setzero_si256());
  count = _mm256_min_epu8(count, c3);
  return _mm256_add_epi8(count, offset);
}

static AVM_FORCE_INLINE void store_16x2_avx2(int8_t *const cc,
                                             const __m256i val,
                                             const int dst_stride) {
  if (dst_stride == 16) {
    _mm256_storeu_si256((__m256i *)cc, val);
  } else {
    _mm_store_si128((__m128i *)cc, _mm256_castsi256_si128(val));
    _mm_store_si128((__m128i *)(cc + dst_stride),
                    _mm256_extracti128_si256(val, 1));
  }
}

// Static lookup tables for 2D luma context offsets & clips (function of row+col).
static const DECLARE_ALIGNED(32, uint8_t, kOffset2d4[8][4]) = {
  { 0, 9, 16, 16 },   { 9, 16, 16, 0 },   { 16, 16, 0, 0 },  { 16, 0, 0, 5 },
  { 0, 0, 5, 5 },     { 0, 5, 5, 10 },    { 5, 5, 10, 10 },  { 5, 10, 10, 10 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip1_2d4[8][4]) = {
  { 5, 5, 5, 5 }, { 5, 5, 5, 3 }, { 5, 5, 3, 3 }, { 5, 3, 3, 3 },
  { 3, 3, 3, 3 }, { 3, 3, 3, 3 }, { 3, 3, 3, 3 }, { 3, 3, 3, 3 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip2_2d4[8][4]) = {
  { 8, 6, 4, 4 }, { 6, 4, 4, 4 }, { 4, 4, 4, 4 }, { 4, 4, 4, 4 },
  { 4, 4, 4, 4 }, { 4, 4, 4, 4 }, { 4, 4, 4, 4 }, { 4, 4, 4, 4 }
};

static const DECLARE_ALIGNED(32, uint8_t, kOffset2d8[8][8]) = {
  { 0, 9, 16, 16, 0, 0, 5, 5 },     { 9, 16, 16, 0, 0, 5, 5, 10 },
  { 16, 16, 0, 0, 5, 5, 10, 10 },   { 16, 0, 0, 5, 5, 10, 10, 10 },
  { 0, 0, 5, 5, 10, 10, 10, 10 },   { 0, 5, 5, 10, 10, 10, 10, 10 },
  { 5, 5, 10, 10, 10, 10, 10, 10 }, { 5, 10, 10, 10, 10, 10, 10, 10 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip1_2d8[4][8]) = {
  { 5, 5, 5, 5, 3, 3, 3, 3 },
  { 5, 5, 5, 3, 3, 3, 3, 3 },
  { 5, 5, 3, 3, 3, 3, 3, 3 },
  { 5, 3, 3, 3, 3, 3, 3, 3 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip2_2d8[4][8]) = {
  { 8, 6, 4, 4, 4, 4, 4, 4 },
  { 6, 4, 4, 4, 4, 4, 4, 4 },
  { 4, 4, 4, 4, 4, 4, 4, 4 },
  { 4, 4, 4, 4, 4, 4, 4, 4 }
};

static const DECLARE_ALIGNED(32, uint8_t, kOffset2d16[8][16]) = {
  { 0, 9, 16, 16, 0, 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 9, 16, 16, 0, 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 16, 16, 0, 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 16, 0, 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 0, 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 0, 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 5, 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip1_2d16[4][16]) = {
  { 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 },
  { 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 },
  { 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 },
  { 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip2_2d16[2][16]) = {
  { 8, 6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 },
  { 6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 }
};

static const DECLARE_ALIGNED(32, uint8_t, kOffset2d32[8][32]) = {
  { 0,  9,  16, 16, 0,  0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 9,  16, 16, 0,  0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 16, 16, 0,  0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 16, 0,  0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 0,  0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 0,  5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 5,  5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 },
  { 5,  10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip1_2d32[4][32]) = {
  { 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 },
  { 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 },
  { 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 },
  { 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 }
};
static const DECLARE_ALIGNED(32, uint8_t, kClip2_2d32[2][32]) = {
  { 8, 6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 },
  { 6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 }
};

static INLINE void get_4_nz_map_contexts_2d_avx2(const uint8_t *levels,
                                                 const int active_h,
                                                 const ptrdiff_t *const offsets,
                                                 int8_t *cc) {
  const int stride = 4 + TX_PAD_HOR;
  int rem = (active_h + 3) & ~3;
  if (rem == 4) {
    __m128i level[5];
    load_levels_4x4x5_avx2(levels, offsets, level);
    __m128i count = ctx_2d_kernel_128(
        level, _mm_load_si128((const __m128i *)kClip1_2d4[0]),
        _mm_load_si128((const __m128i *)kClip2_2d4[0]));
    count = _mm_add_epi8(count, _mm_load_si128((const __m128i *)kOffset2d4[0]));
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  {
    __m256i level[5];
    load_levels_4x8x5_avx2(levels, offsets, level);
    __m256i count = ctx_2d_kernel_256(
        level, _mm256_load_si256((const __m256i *)kClip1_2d4[0]),
        _mm256_load_si256((const __m256i *)kClip2_2d4[0]));
    count =
        _mm256_add_epi8(count, _mm256_load_si256((const __m256i *)kOffset2d4[0]));
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 8 * stride;
    cc += 32;
    rem -= 8;
  }
  if (rem > 0) {
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i c4 = _mm256_set1_epi8(4);
    const __m256i off10 = _mm256_set1_epi8(10);
    while (rem >= 8) {
      __m256i level[5];
      load_levels_4x8x5_avx2(levels, offsets, level);
      __m256i count = _mm256_add_epi8(ctx_2d_kernel_256(level, c3, c4), off10);
      _mm256_storeu_si256((__m256i *)cc, count);
      levels += 8 * stride;
      cc += 32;
      rem -= 8;
    }
    if (rem) {
      __m128i level[5];
      load_levels_4x4x5_avx2(levels, offsets, level);
      __m128i count = _mm_add_epi8(
          ctx_2d_kernel_128(level, _mm_set1_epi8(3), _mm_set1_epi8(4)),
          _mm_set1_epi8(10));
      _mm_store_si128((__m128i *)cc, count);
    }
  }
}

static INLINE void get_8_nz_map_contexts_2d_avx2(const uint8_t *levels,
                                                 const int active_h,
                                                 const ptrdiff_t *const offsets,
                                                 int8_t *cc) {
  const int stride = 8 + TX_PAD_HOR;
  int rem = (active_h + 1) & ~1;
  int r = 0;
  if (rem >= 4) {
    __m256i level[5];
    load_levels_8x4x5_avx2(levels, stride, offsets, level);
    __m256i count = ctx_2d_kernel_256(
        level, _mm256_load_si256((const __m256i *)kClip1_2d8[0]),
        _mm256_load_si256((const __m256i *)kClip2_2d8[0]));
    count =
        _mm256_add_epi8(count, _mm256_load_si256((const __m256i *)kOffset2d8[0]));
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
    r = 4;
  }
  const __m256i c3 = _mm256_set1_epi8(3);
  const __m256i c4 = _mm256_set1_epi8(4);
  if (rem >= 4) {
    __m256i level[5];
    load_levels_8x4x5_avx2(levels, stride, offsets, level);
    __m256i count = ctx_2d_kernel_256(level, c3, c4);
    count =
        _mm256_add_epi8(count, _mm256_load_si256((const __m256i *)kOffset2d8[4]));
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
    r = 8;
  }
  const __m256i off10 = _mm256_set1_epi8(10);
  while (rem >= 4) {
    __m256i level[5];
    load_levels_8x4x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(ctx_2d_kernel_256(level, c3, c4), off10);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
    r += 4;
  }
  if (rem) {
    __m128i level[5];
    load_levels_8x2x5_avx2(levels, stride, offsets, level);
    const __m128i clip1 = r < 4
                              ? _mm_load_si128((const __m128i *)kClip1_2d8[r])
                              : _mm_set1_epi8(3);
    const __m128i clip2 = r == 0
                              ? _mm_load_si128((const __m128i *)kClip2_2d8[0])
                              : _mm_set1_epi8(4);
    const __m128i off = r < 8
                            ? _mm_load_si128((const __m128i *)kOffset2d8[r])
                            : _mm_set1_epi8(10);
    __m128i count = _mm_add_epi8(ctx_2d_kernel_128(level, clip1, clip2), off);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static AVM_FORCE_INLINE void get_16_nz_map_contexts_2d_avx2(
    const uint8_t *levels, const int stride, const int active_h,
    const ptrdiff_t *const offsets, int8_t *cc, const int dst_stride) {
  const __m256i c3 = _mm256_set1_epi8(3);
  const __m256i c4 = _mm256_set1_epi8(4);
  const __m256i off10 = _mm256_set1_epi8(10);
  int r = 0;
  const int lim = active_h < 8 ? (active_h & ~1) : 8;
  for (; r < lim; r += 2) {
    __m256i level[5];
    load_levels_16x2x5_avx2(levels, stride, offsets, level);
    const __m256i clip1 =
        r < 4 ? _mm256_load_si256((const __m256i *)kClip1_2d16[r]) : c3;
    const __m256i clip2 =
        r == 0 ? _mm256_load_si256((const __m256i *)kClip2_2d16[0]) : c4;
    const __m256i off = _mm256_load_si256((const __m256i *)kOffset2d16[r]);
    __m256i count = _mm256_add_epi8(ctx_2d_kernel_256(level, clip1, clip2), off);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
  }
  for (; r + 2 <= active_h; r += 2) {
    __m256i level[5];
    load_levels_16x2x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(ctx_2d_kernel_256(level, c3, c4), off10);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
  }
  if (r < active_h) {
    __m128i level[5];
    load_levels_16x1x5_avx2(levels, stride, offsets, level);
    const __m128i clip1 = r < 4
                              ? _mm_load_si128((const __m128i *)kClip1_2d16[r])
                              : _mm_set1_epi8(3);
    const __m128i clip2 = r < 2
                              ? _mm_load_si128((const __m128i *)kClip2_2d16[r])
                              : _mm_set1_epi8(4);
    const __m128i off = r < 8
                            ? _mm_load_si128((const __m128i *)kOffset2d16[r])
                            : _mm_set1_epi8(10);
    __m128i count = _mm_add_epi8(ctx_2d_kernel_128(level, clip1, clip2), off);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_32_nz_map_contexts_2d_avx2(
    const uint8_t *levels, const int active_h, const ptrdiff_t *const offsets,
    int8_t *cc) {
  const int stride = 32 + TX_PAD_HOR;
  const __m256i c3 = _mm256_set1_epi8(3);
  const __m256i c4 = _mm256_set1_epi8(4);
  const __m256i off10 = _mm256_set1_epi8(10);
  const int lim = active_h < 8 ? active_h : 8;
  int r = 0;
  for (; r < lim; ++r) {
    __m256i level[5];
    load_levels_32x1x5_avx2(levels, stride, offsets, level);
    const __m256i clip1 =
        r < 4 ? _mm256_load_si256((const __m256i *)kClip1_2d32[r]) : c3;
    const __m256i clip2 =
        r < 2 ? _mm256_load_si256((const __m256i *)kClip2_2d32[r]) : c4;
    const __m256i off = _mm256_load_si256((const __m256i *)kOffset2d32[r]);
    __m256i count = _mm256_add_epi8(ctx_2d_kernel_256(level, clip1, clip2), off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
  }
  for (; r < active_h; ++r) {
    __m256i level[5];
    load_levels_32x1x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(ctx_2d_kernel_256(level, c3, c4), off10);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
  }
}

static INLINE void get_4_nz_map_contexts_hor_avx2(
    const uint8_t *levels, const int active_h, const ptrdiff_t *const offsets,
    int8_t *cc) {
  const int stride = 4 + TX_PAD_HOR;
  const __m128i clip1_128 =
      _mm_setr_epi8(5, 5, 3, 3, 5, 5, 3, 3, 5, 5, 3, 3, 5, 5, 3, 3);
  const __m128i clip2_128 =
      _mm_setr_epi8(6, 4, 4, 4, 6, 4, 4, 4, 6, 4, 4, 4, 6, 4, 4, 4);
  const __m128i off_128 = _mm_setr_epi8(
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7, 15, 15,
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7, 15, 15,
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7, 15, 15,
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7, 15, 15);
  int rem = (active_h + 3) & ~3;
  if (rem >= 8) {
    const __m256i clip1 = _mm256_broadcastsi128_si256(clip1_128);
    const __m256i clip2 = _mm256_broadcastsi128_si256(clip2_128);
    const __m256i off = _mm256_broadcastsi128_si256(off_128);
    do {
      __m256i level[5];
      load_levels_4x8x5_avx2(levels, offsets, level);
      __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, clip1, clip2), off);
      _mm256_storeu_si256((__m256i *)cc, count);
      levels += 8 * stride;
      cc += 32;
      rem -= 8;
    } while (rem >= 8);
  }
  if (rem) {
    __m128i level[5];
    load_levels_4x4x5_avx2(levels, offsets, level);
    __m128i count =
        _mm_add_epi8(ctx_1d_kernel_128(level, clip1_128, clip2_128), off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_8_nz_map_contexts_hor_avx2(
    const uint8_t *levels, const int active_h, const ptrdiff_t *const offsets,
    int8_t *cc) {
  const int stride = 8 + TX_PAD_HOR;
  const __m128i clip1_128 =
      _mm_setr_epi8(5, 5, 3, 3, 3, 3, 3, 3, 5, 5, 3, 3, 3, 3, 3, 3);
  const __m128i clip2_128 =
      _mm_setr_epi8(6, 4, 4, 4, 4, 4, 4, 4, 6, 4, 4, 4, 4, 4, 4, 4);
  const __m128i off_128 =
      _mm_setr_epi8(LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7, 15,
                    15, 15, 15, 15, 15, LF_SIG_COEF_CONTEXTS_2D,
                    LF_SIG_COEF_CONTEXTS_2D + 7, 15, 15, 15, 15, 15, 15);
  int rem = (active_h + 1) & ~1;
  if (rem >= 4) {
    const __m256i clip1 = _mm256_broadcastsi128_si256(clip1_128);
    const __m256i clip2 = _mm256_broadcastsi128_si256(clip2_128);
    const __m256i off = _mm256_broadcastsi128_si256(off_128);
    do {
      __m256i level[5];
      load_levels_8x4x5_avx2(levels, stride, offsets, level);
      __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, clip1, clip2), off);
      _mm256_storeu_si256((__m256i *)cc, count);
      levels += 4 * stride;
      cc += 32;
      rem -= 4;
    } while (rem >= 4);
  }
  if (rem) {
    __m128i level[5];
    load_levels_8x2x5_avx2(levels, stride, offsets, level);
    __m128i count =
        _mm_add_epi8(ctx_1d_kernel_128(level, clip1_128, clip2_128), off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static AVM_FORCE_INLINE void get_16_nz_map_contexts_hor_avx2(
    const uint8_t *levels, const int stride, const int active_h,
    const ptrdiff_t *const offsets, int8_t *cc, const int dst_stride) {
  const __m128i clip1_128 =
      _mm_setr_epi8(5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m128i clip2_128 =
      _mm_setr_epi8(6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4);
  const __m128i off_128 =
      _mm_setr_epi8(LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7, 15,
                    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15);
  int rem = active_h;
  if (rem >= 2) {
    const __m256i clip1 = _mm256_broadcastsi128_si256(clip1_128);
    const __m256i clip2 = _mm256_broadcastsi128_si256(clip2_128);
    const __m256i off = _mm256_broadcastsi128_si256(off_128);
    do {
      __m256i level[5];
      load_levels_16x2x5_avx2(levels, stride, offsets, level);
      __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, clip1, clip2), off);
      store_16x2_avx2(cc, count, dst_stride);
      levels += 2 * stride;
      cc += 2 * dst_stride;
      rem -= 2;
    } while (rem >= 2);
  }
  if (rem) {
    __m128i level[5];
    load_levels_16x1x5_avx2(levels, stride, offsets, level);
    __m128i count =
        _mm_add_epi8(ctx_1d_kernel_128(level, clip1_128, clip2_128), off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_32_nz_map_contexts_hor_avx2(
    const uint8_t *levels, const int active_h, const ptrdiff_t *const offsets,
    int8_t *cc) {
  const int stride = 32 + TX_PAD_HOR;
  const __m256i clip1 = _mm256_setr_epi8(
      5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
      3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i clip2 = _mm256_setr_epi8(
      6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
      4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4);
  const __m256i off = _mm256_setr_epi8(
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7, 15, 15, 15, 15, 15,
      15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
      15, 15, 15, 15, 15, 15, 15);
  int rem = active_h;
  do {
    __m256i level[5];
    load_levels_32x1x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, clip1, clip2), off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
  } while (--rem);
}

static INLINE void get_4_nz_map_contexts_ver_avx2(
    const uint8_t *levels, const int active_h, const ptrdiff_t *const offsets,
    int8_t *cc) {
  const int stride = 4 + TX_PAD_HOR;
  const __m128i clip1_0 =
      _mm_setr_epi8(5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m128i clip2_0 =
      _mm_setr_epi8(6, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4);
  const __m128i off_0 = _mm_setr_epi8(
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D,
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D + 7,
      LF_SIG_COEF_CONTEXTS_2D + 7, LF_SIG_COEF_CONTEXTS_2D + 7,
      LF_SIG_COEF_CONTEXTS_2D + 7, 15, 15, 15, 15, 15, 15, 15, 15);
  int rem = (active_h + 3) & ~3;
  if (rem == 4) {
    __m128i level[5];
    load_levels_4x4x5_avx2(levels, offsets, level);
    __m128i count =
        _mm_add_epi8(ctx_1d_kernel_128(level, clip1_0, clip2_0), off_0);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i c3 = _mm256_set1_epi8(3);
  const __m256i c4 = _mm256_set1_epi8(4);
  const __m256i off15 = _mm256_set1_epi8(15);
  {
    __m256i level[5];
    load_levels_4x8x5_avx2(levels, offsets, level);
    const __m256i clip1 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(clip1_0), _mm_set1_epi8(3), 1);
    const __m256i clip2 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(clip2_0), _mm_set1_epi8(4), 1);
    const __m256i off =
        _mm256_inserti128_si256(_mm256_castsi128_si256(off_0), _mm_set1_epi8(15), 1);
    __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, clip1, clip2), off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 8 * stride;
    cc += 32;
    rem -= 8;
  }
  while (rem >= 8) {
    __m256i level[5];
    load_levels_4x8x5_avx2(levels, offsets, level);
    __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, c3, c4), off15);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 8 * stride;
    cc += 32;
    rem -= 8;
  }
  if (rem) {
    __m128i level[5];
    load_levels_4x4x5_avx2(levels, offsets, level);
    __m128i count = _mm_add_epi8(
        ctx_1d_kernel_128(level, _mm_set1_epi8(3), _mm_set1_epi8(4)),
        _mm_set1_epi8(15));
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_8_nz_map_contexts_ver_avx2(
    const uint8_t *levels, const int active_h, const ptrdiff_t *const offsets,
    int8_t *cc) {
  const int stride = 8 + TX_PAD_HOR;
  const __m128i clip1_0 = _mm_set1_epi8(5);
  const __m128i clip2_0 =
      _mm_setr_epi8(6, 6, 6, 6, 6, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 4);
  const __m128i off_0 = _mm_setr_epi8(
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D,
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D,
      LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D,
      LF_SIG_COEF_CONTEXTS_2D + 7, LF_SIG_COEF_CONTEXTS_2D + 7,
      LF_SIG_COEF_CONTEXTS_2D + 7, LF_SIG_COEF_CONTEXTS_2D + 7,
      LF_SIG_COEF_CONTEXTS_2D + 7, LF_SIG_COEF_CONTEXTS_2D + 7,
      LF_SIG_COEF_CONTEXTS_2D + 7, LF_SIG_COEF_CONTEXTS_2D + 7);
  int rem = (active_h + 1) & ~1;
  if (rem == 2) {
    __m128i level[5];
    load_levels_8x2x5_avx2(levels, stride, offsets, level);
    __m128i count =
        _mm_add_epi8(ctx_1d_kernel_128(level, clip1_0, clip2_0), off_0);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i c3 = _mm256_set1_epi8(3);
  const __m256i c4 = _mm256_set1_epi8(4);
  const __m256i off15 = _mm256_set1_epi8(15);
  {
    __m256i level[5];
    load_levels_8x4x5_avx2(levels, stride, offsets, level);
    const __m256i clip1 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(clip1_0), _mm_set1_epi8(3), 1);
    const __m256i clip2 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(clip2_0), _mm_set1_epi8(4), 1);
    const __m256i off =
        _mm256_inserti128_si256(_mm256_castsi128_si256(off_0), _mm_set1_epi8(15), 1);
    __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, clip1, clip2), off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
  }
  while (rem >= 4) {
    __m256i level[5];
    load_levels_8x4x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, c3, c4), off15);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
  }
  if (rem) {
    __m128i level[5];
    load_levels_8x2x5_avx2(levels, stride, offsets, level);
    __m128i count = _mm_add_epi8(
        ctx_1d_kernel_128(level, _mm_set1_epi8(3), _mm_set1_epi8(4)),
        _mm_set1_epi8(15));
    _mm_store_si128((__m128i *)cc, count);
  }
}

static AVM_FORCE_INLINE void get_16_nz_map_contexts_ver_avx2(
    const uint8_t *levels, const int stride, const int active_h,
    const ptrdiff_t *const offsets, int8_t *cc, const int dst_stride) {
  int rem = active_h;
  if (rem == 1) {
    __m128i level[5];
    load_levels_16x1x5_avx2(levels, stride, offsets, level);
    __m128i count = _mm_add_epi8(
        ctx_1d_kernel_128(level, _mm_set1_epi8(5), _mm_set1_epi8(6)),
        _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D));
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  {
    __m256i level[5];
    load_levels_16x2x5_avx2(levels, stride, offsets, level);
    const __m256i clip1 = _mm256_set1_epi8(5);
    const __m256i clip2 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8(6)), _mm_set1_epi8(4), 1);
    const __m256i off = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D)),
        _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D + 7), 1);
    __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, clip1, clip2), off);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
    rem -= 2;
  }
  const __m256i c3 = _mm256_set1_epi8(3);
  const __m256i c4 = _mm256_set1_epi8(4);
  const __m256i off15 = _mm256_set1_epi8(15);
  while (rem >= 2) {
    __m256i level[5];
    load_levels_16x2x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, c3, c4), off15);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
    rem -= 2;
  }
  if (rem) {
    __m128i level[5];
    load_levels_16x1x5_avx2(levels, stride, offsets, level);
    __m128i count = _mm_add_epi8(
        ctx_1d_kernel_128(level, _mm_set1_epi8(3), _mm_set1_epi8(4)),
        _mm_set1_epi8(15));
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_32_nz_map_contexts_ver_avx2(
    const uint8_t *levels, const int active_h, const ptrdiff_t *const offsets,
    int8_t *cc) {
  const int stride = 32 + TX_PAD_HOR;
  int r = 0;
  {
    __m256i level[5];
    load_levels_32x1x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(
        ctx_1d_kernel_256(level, _mm256_set1_epi8(5), _mm256_set1_epi8(6)),
        _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D));
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
    r = 1;
  }
  if (r < active_h) {
    __m256i level[5];
    load_levels_32x1x5_avx2(levels, stride, offsets, level);
    __m256i count = _mm256_add_epi8(
        ctx_1d_kernel_256(level, _mm256_set1_epi8(5), _mm256_set1_epi8(4)),
        _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D + 7));
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
    r = 2;
  }
  if (r < active_h) {
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i c4 = _mm256_set1_epi8(4);
    const __m256i off15 = _mm256_set1_epi8(15);
    do {
      __m256i level[5];
      load_levels_32x1x5_avx2(levels, stride, offsets, level);
      __m256i count = _mm256_add_epi8(ctx_1d_kernel_256(level, c3, c4), off15);
      _mm256_storeu_si256((__m256i *)cc, count);
      levels += stride;
      cc += 32;
      ++r;
    } while (r < active_h);
  }
}

static INLINE void get_4_nz_map_contexts_2d_chroma_avx2(
    const uint8_t *levels, const int active_h, int8_t *cc, const int plane) {
  const int stride = 4 + TX_PAD_HOR;
  const int8_t off_val = (plane == AVM_PLANE_U) ? 0 : 4;
  const __m128i off_128 = _mm_set1_epi8(off_val);
  const __m128i clip0_128 =
      _mm_setr_epi8(5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  int rem = (active_h + 3) & ~3;
  if (rem == 4) {
    __m128i count = ctx_2d_chroma_kernel_128(
        load_8bit_4x4_s8_avx2(levels + 1),
        load_8bit_4x4_s8_avx2(levels + stride),
        load_8bit_4x4_s8_avx2(levels + stride + 1), clip0_128, off_128);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i off_256 = _mm256_set1_epi8(off_val);
  const __m256i c3 = _mm256_set1_epi8(3);
  {
    const __m256i clip0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(clip0_128), _mm_set1_epi8(3), 1);
    __m256i count = ctx_2d_chroma_kernel_256(
        load_8bit_4x8_s8_avx2(levels + 1),
        load_8bit_4x8_s8_avx2(levels + stride),
        load_8bit_4x8_s8_avx2(levels + stride + 1), clip0, off_256);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 8 * stride;
    cc += 32;
    rem -= 8;
  }
  while (rem >= 8) {
    __m256i count = ctx_2d_chroma_kernel_256(
        load_8bit_4x8_s8_avx2(levels + 1),
        load_8bit_4x8_s8_avx2(levels + stride),
        load_8bit_4x8_s8_avx2(levels + stride + 1), c3, off_256);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 8 * stride;
    cc += 32;
    rem -= 8;
  }
  if (rem) {
    __m128i count = ctx_2d_chroma_kernel_128(
        load_8bit_4x4_s8_avx2(levels + 1),
        load_8bit_4x4_s8_avx2(levels + stride),
        load_8bit_4x4_s8_avx2(levels + stride + 1), _mm_set1_epi8(3), off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_8_nz_map_contexts_2d_chroma_avx2(
    const uint8_t *levels, const int active_h, int8_t *cc, const int plane) {
  const int stride = 8 + TX_PAD_HOR;
  const int8_t off_val = (plane == AVM_PLANE_U) ? 0 : 4;
  const __m128i off_128 = _mm_set1_epi8(off_val);
  const __m128i clip0_128 =
      _mm_setr_epi8(5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  int rem = (active_h + 1) & ~1;
  if (rem == 2) {
    __m128i count = ctx_2d_chroma_kernel_128(
        load_8bit_8x2_avx2(levels + 1, stride),
        load_8bit_8x2_avx2(levels + stride, stride),
        load_8bit_8x2_avx2(levels + stride + 1, stride), clip0_128, off_128);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i off_256 = _mm256_set1_epi8(off_val);
  const __m256i c3 = _mm256_set1_epi8(3);
  {
    const __m256i clip0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(clip0_128), _mm_set1_epi8(3), 1);
    __m256i count = ctx_2d_chroma_kernel_256(
        load_8bit_8x4_avx2(levels + 1, stride),
        load_8bit_8x4_avx2(levels + stride, stride),
        load_8bit_8x4_avx2(levels + stride + 1, stride), clip0, off_256);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
  }
  while (rem >= 4) {
    __m256i count = ctx_2d_chroma_kernel_256(
        load_8bit_8x4_avx2(levels + 1, stride),
        load_8bit_8x4_avx2(levels + stride, stride),
        load_8bit_8x4_avx2(levels + stride + 1, stride), c3, off_256);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
  }
  if (rem) {
    __m128i count = ctx_2d_chroma_kernel_128(
        load_8bit_8x2_avx2(levels + 1, stride),
        load_8bit_8x2_avx2(levels + stride, stride),
        load_8bit_8x2_avx2(levels + stride + 1, stride), _mm_set1_epi8(3),
        off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static AVM_FORCE_INLINE void get_16_nz_map_contexts_2d_chroma_avx2(
    const uint8_t *levels, const int stride, const int active_h, int8_t *cc,
    const int plane, const int dst_stride) {
  const int8_t off_val = (plane == AVM_PLANE_U) ? 0 : 4;
  const __m128i off_128 = _mm_set1_epi8(off_val);
  const __m128i clip0_128 =
      _mm_setr_epi8(5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  int rem = active_h;
  if (rem == 1) {
    __m128i count = ctx_2d_chroma_kernel_128(
        _mm_loadu_si128((const __m128i *)(levels + 1)),
        _mm_loadu_si128((const __m128i *)(levels + stride)),
        _mm_loadu_si128((const __m128i *)(levels + stride + 1)), clip0_128,
        off_128);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i off_256 = _mm256_set1_epi8(off_val);
  const __m256i c3 = _mm256_set1_epi8(3);
  {
    const __m256i clip0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(clip0_128), _mm_set1_epi8(3), 1);
    __m256i count = ctx_2d_chroma_kernel_256(
        load_8bit_16x2_avx2(levels + 1, stride),
        load_8bit_16x2_avx2(levels + stride, stride),
        load_8bit_16x2_avx2(levels + stride + 1, stride), clip0, off_256);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
    rem -= 2;
  }
  while (rem >= 2) {
    __m256i count = ctx_2d_chroma_kernel_256(
        load_8bit_16x2_avx2(levels + 1, stride),
        load_8bit_16x2_avx2(levels + stride, stride),
        load_8bit_16x2_avx2(levels + stride + 1, stride), c3, off_256);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
    rem -= 2;
  }
  if (rem) {
    __m128i count = ctx_2d_chroma_kernel_128(
        _mm_loadu_si128((const __m128i *)(levels + 1)),
        _mm_loadu_si128((const __m128i *)(levels + stride)),
        _mm_loadu_si128((const __m128i *)(levels + stride + 1)),
        _mm_set1_epi8(3), off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_32_nz_map_contexts_2d_chroma_avx2(
    const uint8_t *levels, const int active_h, int8_t *cc, const int plane) {
  const int stride = 32 + TX_PAD_HOR;
  const __m256i off = _mm256_set1_epi8((plane == AVM_PLANE_U) ? 0 : 4);
  const __m256i clip0 = _mm256_setr_epi8(
      5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
      3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i c3 = _mm256_set1_epi8(3);
  int rem = active_h;
  {
    __m256i count = ctx_2d_chroma_kernel_256(
        _mm256_loadu_si256((const __m256i *)(levels + 1)),
        _mm256_loadu_si256((const __m256i *)(levels + stride)),
        _mm256_loadu_si256((const __m256i *)(levels + stride + 1)), clip0, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
    --rem;
  }
  while (rem > 0) {
    __m256i count = ctx_2d_chroma_kernel_256(
        _mm256_loadu_si256((const __m256i *)(levels + 1)),
        _mm256_loadu_si256((const __m256i *)(levels + stride)),
        _mm256_loadu_si256((const __m256i *)(levels + stride + 1)), c3, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
    --rem;
  }
}

static INLINE void get_4_nz_map_contexts_hor_chroma_avx2(const uint8_t *levels,
                                                         const int active_h,
                                                         int8_t *cc) {
  const int stride = 4 + TX_PAD_HOR;
  const __m128i off_128 = _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m128i clip_128 =
      _mm_setr_epi8(5, 3, 3, 3, 5, 3, 3, 3, 5, 3, 3, 3, 5, 3, 3, 3);
  int rem = (active_h + 3) & ~3;
  if (rem >= 8) {
    const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
    const __m256i clip = _mm256_broadcastsi128_si256(clip_128);
    do {
      __m256i count = ctx_1d_chroma_kernel_256(
          load_8bit_4x8_s8_avx2(levels + 1),
          load_8bit_4x8_s8_avx2(levels + stride), clip, off);
      _mm256_storeu_si256((__m256i *)cc, count);
      levels += 8 * stride;
      cc += 32;
      rem -= 8;
    } while (rem >= 8);
  }
  if (rem) {
    __m128i count = ctx_1d_chroma_kernel_128(
        load_8bit_4x4_s8_avx2(levels + 1),
        load_8bit_4x4_s8_avx2(levels + stride), clip_128, off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_8_nz_map_contexts_hor_chroma_avx2(const uint8_t *levels,
                                                         const int active_h,
                                                         int8_t *cc) {
  const int stride = 8 + TX_PAD_HOR;
  const __m128i off_128 = _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m128i clip_128 =
      _mm_setr_epi8(5, 3, 3, 3, 3, 3, 3, 3, 5, 3, 3, 3, 3, 3, 3, 3);
  int rem = (active_h + 1) & ~1;
  if (rem >= 4) {
    const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
    const __m256i clip = _mm256_broadcastsi128_si256(clip_128);
    do {
      __m256i count = ctx_1d_chroma_kernel_256(
          load_8bit_8x4_avx2(levels + 1, stride),
          load_8bit_8x4_avx2(levels + stride, stride), clip, off);
      _mm256_storeu_si256((__m256i *)cc, count);
      levels += 4 * stride;
      cc += 32;
      rem -= 4;
    } while (rem >= 4);
  }
  if (rem) {
    __m128i count = ctx_1d_chroma_kernel_128(
        load_8bit_8x2_avx2(levels + 1, stride),
        load_8bit_8x2_avx2(levels + stride, stride), clip_128, off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static AVM_FORCE_INLINE void get_16_nz_map_contexts_hor_chroma_avx2(
    const uint8_t *levels, const int stride, const int active_h, int8_t *cc,
    const int dst_stride) {
  const __m128i off_128 = _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m128i clip_128 =
      _mm_setr_epi8(5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  int rem = active_h;
  if (rem >= 2) {
    const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
    const __m256i clip = _mm256_broadcastsi128_si256(clip_128);
    do {
      __m256i count = ctx_1d_chroma_kernel_256(
          load_8bit_16x2_avx2(levels + 1, stride),
          load_8bit_16x2_avx2(levels + stride, stride), clip, off);
      store_16x2_avx2(cc, count, dst_stride);
      levels += 2 * stride;
      cc += 2 * dst_stride;
      rem -= 2;
    } while (rem >= 2);
  }
  if (rem) {
    __m128i count = ctx_1d_chroma_kernel_128(
        _mm_loadu_si128((const __m128i *)(levels + 1)),
        _mm_loadu_si128((const __m128i *)(levels + stride)), clip_128, off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_32_nz_map_contexts_hor_chroma_avx2(const uint8_t *levels,
                                                          const int active_h,
                                                          int8_t *cc) {
  const int stride = 32 + TX_PAD_HOR;
  const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m256i clip = _mm256_setr_epi8(
      5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
      3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  int rem = active_h;
  do {
    __m256i count = ctx_1d_chroma_kernel_256(
        _mm256_loadu_si256((const __m256i *)(levels + 1)),
        _mm256_loadu_si256((const __m256i *)(levels + stride)), clip, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
  } while (--rem);
}

static INLINE void get_4_nz_map_contexts_ver_chroma_avx2(const uint8_t *levels,
                                                         const int active_h,
                                                         int8_t *cc) {
  const int stride = 4 + TX_PAD_HOR;
  const __m128i off_128 = _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m128i clip0_128 =
      _mm_setr_epi8(5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
  int rem = (active_h + 3) & ~3;
  if (rem == 4) {
    __m128i count = ctx_1d_chroma_kernel_128(
        load_8bit_4x4_s8_avx2(levels + 1),
        load_8bit_4x4_s8_avx2(levels + stride), clip0_128, off_128);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m256i c3 = _mm256_set1_epi8(3);
  {
    const __m256i clip0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(clip0_128), _mm_set1_epi8(3), 1);
    __m256i count = ctx_1d_chroma_kernel_256(
        load_8bit_4x8_s8_avx2(levels + 1),
        load_8bit_4x8_s8_avx2(levels + stride), clip0, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 8 * stride;
    cc += 32;
    rem -= 8;
  }
  while (rem >= 8) {
    __m256i count = ctx_1d_chroma_kernel_256(
        load_8bit_4x8_s8_avx2(levels + 1),
        load_8bit_4x8_s8_avx2(levels + stride), c3, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 8 * stride;
    cc += 32;
    rem -= 8;
  }
  if (rem) {
    __m128i count = ctx_1d_chroma_kernel_128(
        load_8bit_4x4_s8_avx2(levels + 1),
        load_8bit_4x4_s8_avx2(levels + stride), _mm_set1_epi8(3), off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_8_nz_map_contexts_ver_chroma_avx2(const uint8_t *levels,
                                                         const int active_h,
                                                         int8_t *cc) {
  const int stride = 8 + TX_PAD_HOR;
  const __m128i off_128 = _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m128i clip0_128 =
      _mm_setr_epi8(5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3);
  int rem = (active_h + 1) & ~1;
  if (rem == 2) {
    __m128i count = ctx_1d_chroma_kernel_128(
        load_8bit_8x2_avx2(levels + 1, stride),
        load_8bit_8x2_avx2(levels + stride, stride), clip0_128, off_128);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m256i c3 = _mm256_set1_epi8(3);
  {
    const __m256i clip0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(clip0_128), _mm_set1_epi8(3), 1);
    __m256i count = ctx_1d_chroma_kernel_256(
        load_8bit_8x4_avx2(levels + 1, stride),
        load_8bit_8x4_avx2(levels + stride, stride), clip0, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
  }
  while (rem >= 4) {
    __m256i count = ctx_1d_chroma_kernel_256(
        load_8bit_8x4_avx2(levels + 1, stride),
        load_8bit_8x4_avx2(levels + stride, stride), c3, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += 4 * stride;
    cc += 32;
    rem -= 4;
  }
  if (rem) {
    __m128i count = ctx_1d_chroma_kernel_128(
        load_8bit_8x2_avx2(levels + 1, stride),
        load_8bit_8x2_avx2(levels + stride, stride), _mm_set1_epi8(3), off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static AVM_FORCE_INLINE void get_16_nz_map_contexts_ver_chroma_avx2(
    const uint8_t *levels, const int stride, const int active_h, int8_t *cc,
    const int dst_stride) {
  const __m128i off_128 = _mm_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  int rem = active_h;
  if (rem == 1) {
    __m128i count = ctx_1d_chroma_kernel_128(
        _mm_loadu_si128((const __m128i *)(levels + 1)),
        _mm_loadu_si128((const __m128i *)(levels + stride)), _mm_set1_epi8(5),
        off_128);
    _mm_store_si128((__m128i *)cc, count);
    return;
  }
  const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m256i c3 = _mm256_set1_epi8(3);
  {
    const __m256i clip0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8(5)), _mm_set1_epi8(3), 1);
    __m256i count = ctx_1d_chroma_kernel_256(
        load_8bit_16x2_avx2(levels + 1, stride),
        load_8bit_16x2_avx2(levels + stride, stride), clip0, off);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
    rem -= 2;
  }
  while (rem >= 2) {
    __m256i count = ctx_1d_chroma_kernel_256(
        load_8bit_16x2_avx2(levels + 1, stride),
        load_8bit_16x2_avx2(levels + stride, stride), c3, off);
    store_16x2_avx2(cc, count, dst_stride);
    levels += 2 * stride;
    cc += 2 * dst_stride;
    rem -= 2;
  }
  if (rem) {
    __m128i count = ctx_1d_chroma_kernel_128(
        _mm_loadu_si128((const __m128i *)(levels + 1)),
        _mm_loadu_si128((const __m128i *)(levels + stride)), _mm_set1_epi8(3),
        off_128);
    _mm_store_si128((__m128i *)cc, count);
  }
}

static INLINE void get_32_nz_map_contexts_ver_chroma_avx2(const uint8_t *levels,
                                                          const int active_h,
                                                          int8_t *cc) {
  const int stride = 32 + TX_PAD_HOR;
  const __m256i off = _mm256_set1_epi8(LF_SIG_COEF_CONTEXTS_2D_UV);
  const __m256i c3 = _mm256_set1_epi8(3);
  int rem = active_h;
  {
    __m256i count = ctx_1d_chroma_kernel_256(
        _mm256_loadu_si256((const __m256i *)(levels + 1)),
        _mm256_loadu_si256((const __m256i *)(levels + stride)),
        _mm256_set1_epi8(5), off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
    --rem;
  }
  while (rem > 0) {
    __m256i count = ctx_1d_chroma_kernel_256(
        _mm256_loadu_si256((const __m256i *)(levels + 1)),
        _mm256_loadu_si256((const __m256i *)(levels + stride)), c3, off);
    _mm256_storeu_si256((__m256i *)cc, count);
    levels += stride;
    cc += 32;
    --rem;
  }
}

// Note: levels[] must be in the range [0, 127], inclusive.
void av2_get_nz_map_contexts_avx2(const uint8_t *const levels,
                                  const int16_t *const scan, const uint16_t eob,
                                  const TX_SIZE tx_size,
                                  const TX_CLASS tx_class,
                                  int8_t *const coeff_contexts,
                                  const int plane) {
  const int last_idx = eob - 1;
  if (!last_idx) {
    coeff_contexts[0] = 0;
    return;
  }
  const TX_SIZE adj_tx_size = av2_get_adjusted_tx_size(tx_size);
  const int width = tx_size_wide[adj_tx_size];
  const int height = tx_size_high[adj_tx_size];
  const int bwl = tx_size_wide_log2[adj_tx_size];
  const int stride = width + TX_PAD_HOR;
  /* coeff_contexts must be 16 byte aligned. */
  assert(!((intptr_t)coeff_contexts & 0xf));

  // Fast scalar path for eob == 2: only DC (pos 0) and scan[1] are needed.
  if (last_idx == 1) {
    int sum;
    if (plane == 0) {
      if (tx_class == TX_CLASS_2D) {
        sum = AVMMIN(levels[1], 5) + AVMMIN(levels[stride], 5) +
              AVMMIN(levels[2], 5) + AVMMIN(levels[stride + 1], 5) +
              AVMMIN(levels[2 * stride], 5);
        coeff_contexts[0] = (int8_t)AVMMIN((sum + 1) >> 1, 8);
      } else if (tx_class == TX_CLASS_HORIZ) {
        sum = AVMMIN(levels[1], 5) + AVMMIN(levels[stride], 5) +
              AVMMIN(levels[2], 3) + AVMMIN(levels[3], 3) +
              AVMMIN(levels[4], 3);
        coeff_contexts[0] =
            (int8_t)(AVMMIN((sum + 1) >> 1, 6) + LF_SIG_COEF_CONTEXTS_2D);
      } else {
        sum = AVMMIN(levels[1], 5) + AVMMIN(levels[stride], 5) +
              AVMMIN(levels[2 * stride], 3) + AVMMIN(levels[3 * stride], 3) +
              AVMMIN(levels[4 * stride], 3);
        coeff_contexts[0] =
            (int8_t)(AVMMIN((sum + 1) >> 1, 6) + LF_SIG_COEF_CONTEXTS_2D);
      }
    } else {
      if (tx_class == TX_CLASS_2D) {
        sum = AVMMIN(levels[1], 5) + AVMMIN(levels[stride], 5) +
              AVMMIN(levels[stride + 1], 5);
        coeff_contexts[0] = (int8_t)(AVMMIN((sum + 1) >> 1, 3) +
                                     (plane == AVM_PLANE_U ? 0 : 4));
      } else {
        sum = AVMMIN(levels[1], 5) + AVMMIN(levels[stride], 5);
        coeff_contexts[0] =
            (int8_t)(AVMMIN((sum + 1) >> 1, 3) + LF_SIG_COEF_CONTEXTS_2D_UV);
      }
    }
    coeff_contexts[scan[1]] = 1;
    return;
  }

  // Exact bounding box of scan[0 .. last_idx - 1]. scan[last_idx] is set below.
  int active_h, active_w;
  if (tx_class == TX_CLASS_2D) {
    const int prev_pos = scan[last_idx - 1];
    const int diag = (prev_pos >> bwl) + (prev_pos & (width - 1));
    active_h = AVMMIN(height, diag + 1);
    active_w = AVMMIN(width, diag + 1);
  } else if (tx_class == TX_CLASS_VERT) {
    active_h = ((last_idx - 1) >> bwl) + 1;
    active_w = AVMMIN(width, last_idx);
  } else {
    const int bhl = tx_size_high_log2[adj_tx_size];
    active_w = ((last_idx - 1) >> bhl) + 1;
    active_h = AVMMIN(height, last_idx);
  }

  if (plane == 0) {
    ptrdiff_t offsets[3];

    if (tx_class == TX_CLASS_2D) {
      offsets[0] = 2;
      offsets[1] = stride + 1;
      offsets[2] = 2 * stride;
      if (width == 4) {
        get_4_nz_map_contexts_2d_avx2(levels, active_h, offsets,
                                      coeff_contexts);
      } else if (width == 8) {
        get_8_nz_map_contexts_2d_avx2(levels, active_h, offsets,
                                      coeff_contexts);
      } else if (width == 16) {
        get_16_nz_map_contexts_2d_avx2(levels, stride, active_h, offsets,
                                       coeff_contexts, 16);
      } else if (active_w <= 16) {
        get_16_nz_map_contexts_2d_avx2(levels, stride, active_h, offsets,
                                       coeff_contexts, 32);
      } else {
        get_32_nz_map_contexts_2d_avx2(levels, active_h, offsets,
                                       coeff_contexts);
      }
    } else if (tx_class == TX_CLASS_HORIZ) {
      offsets[0] = 2;
      offsets[1] = 3;
      offsets[2] = 4;
      if (width == 4) {
        get_4_nz_map_contexts_hor_avx2(levels, active_h, offsets,
                                       coeff_contexts);
      } else if (width == 8) {
        get_8_nz_map_contexts_hor_avx2(levels, active_h, offsets,
                                       coeff_contexts);
      } else if (width == 16) {
        get_16_nz_map_contexts_hor_avx2(levels, stride, active_h, offsets,
                                        coeff_contexts, 16);
      } else if (active_w <= 16) {
        get_16_nz_map_contexts_hor_avx2(levels, stride, active_h, offsets,
                                        coeff_contexts, 32);
      } else {
        get_32_nz_map_contexts_hor_avx2(levels, active_h, offsets,
                                        coeff_contexts);
      }
    } else {  // TX_CLASS_VERT
      offsets[0] = 2 * stride;
      offsets[1] = 3 * stride;
      offsets[2] = 4 * stride;
      if (width == 4) {
        get_4_nz_map_contexts_ver_avx2(levels, active_h, offsets,
                                       coeff_contexts);
      } else if (width == 8) {
        get_8_nz_map_contexts_ver_avx2(levels, active_h, offsets,
                                       coeff_contexts);
      } else if (width == 16) {
        get_16_nz_map_contexts_ver_avx2(levels, stride, active_h, offsets,
                                        coeff_contexts, 16);
      } else if (active_w <= 16) {
        get_16_nz_map_contexts_ver_avx2(levels, stride, active_h, offsets,
                                        coeff_contexts, 32);
      } else {
        get_32_nz_map_contexts_ver_avx2(levels, active_h, offsets,
                                        coeff_contexts);
      }
    }
  } else {
    if (tx_class == TX_CLASS_2D) {
      if (width == 4) {
        get_4_nz_map_contexts_2d_chroma_avx2(levels, active_h, coeff_contexts,
                                             plane);
      } else if (width == 8) {
        get_8_nz_map_contexts_2d_chroma_avx2(levels, active_h, coeff_contexts,
                                             plane);
      } else if (width == 16) {
        get_16_nz_map_contexts_2d_chroma_avx2(levels, stride, active_h,
                                              coeff_contexts, plane, 16);
      } else if (active_w <= 16) {
        get_16_nz_map_contexts_2d_chroma_avx2(levels, stride, active_h,
                                              coeff_contexts, plane, 32);
      } else {
        get_32_nz_map_contexts_2d_chroma_avx2(levels, active_h, coeff_contexts,
                                              plane);
      }
    } else if (tx_class == TX_CLASS_HORIZ) {
      if (width == 4) {
        get_4_nz_map_contexts_hor_chroma_avx2(levels, active_h, coeff_contexts);
      } else if (width == 8) {
        get_8_nz_map_contexts_hor_chroma_avx2(levels, active_h, coeff_contexts);
      } else if (width == 16) {
        get_16_nz_map_contexts_hor_chroma_avx2(levels, stride, active_h,
                                               coeff_contexts, 16);
      } else if (active_w <= 16) {
        get_16_nz_map_contexts_hor_chroma_avx2(levels, stride, active_h,
                                               coeff_contexts, 32);
      } else {
        get_32_nz_map_contexts_hor_chroma_avx2(levels, active_h,
                                               coeff_contexts);
      }
    } else {  // TX_CLASS_VERT
      if (width == 4) {
        get_4_nz_map_contexts_ver_chroma_avx2(levels, active_h, coeff_contexts);
      } else if (width == 8) {
        get_8_nz_map_contexts_ver_chroma_avx2(levels, active_h, coeff_contexts);
      } else if (width == 16) {
        get_16_nz_map_contexts_ver_chroma_avx2(levels, stride, active_h,
                                               coeff_contexts, 16);
      } else if (active_w <= 16) {
        get_16_nz_map_contexts_ver_chroma_avx2(levels, stride, active_h,
                                               coeff_contexts, 32);
      } else {
        get_32_nz_map_contexts_ver_chroma_avx2(levels, active_h,
                                               coeff_contexts);
      }
    }
  }

  const int pos = scan[last_idx];
  if (last_idx <= (height << bwl) / 8)
    coeff_contexts[pos] = 1;
  else if (last_idx <= (height << bwl) / 4)
    coeff_contexts[pos] = 2;
  else
    coeff_contexts[pos] = 3;
}
