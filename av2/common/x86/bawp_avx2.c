/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <immintrin.h>

#include "config/avm_config.h"
#include "config/av2_rtcd.h"

static const uint8_t kBlkSizeLog2Bawp[17] = { 0, 0, 0, 2, 2, 2, 2, 3, 3,
                                              3, 3, 3, 3, 4, 4, 4, 4 };
static const uint8_t kLogToBlkSize[5] = { 0, 2, 4, 8, 16 };

static AVM_FORCE_INLINE __m128i load_col4_epi16(const uint16_t *p, int step) {
  __m128i v = _mm_cvtsi32_si128((int)p[0]);
  v = _mm_insert_epi16(v, (int)p[step], 1);
  v = _mm_insert_epi16(v, (int)p[2 * step], 2);
  v = _mm_insert_epi16(v, (int)p[3 * step], 3);
  return v;
}

static AVM_FORCE_INLINE __m128i load_col8_epi16(const uint16_t *p, int step) {
  __m128i v = load_col4_epi16(p, step);
  const uint16_t *p4 = p + 4 * step;
  v = _mm_insert_epi16(v, (int)p4[0], 4);
  v = _mm_insert_epi16(v, (int)p4[step], 5);
  v = _mm_insert_epi16(v, (int)p4[2 * step], 6);
  v = _mm_insert_epi16(v, (int)p4[3 * step], 7);
  return v;
}

void av2_bawp_compute_sums_avx2(
    const uint16_t *recon_top, const uint16_t *recon_left, int rec_stride,
    const uint16_t *ref_top, const uint16_t *ref_left, int ref_stride, int bw,
    int bh, int up_available, int left_available, int need_quad, int *sum_x_out,
    int *sum_y_out, int *sum_xx_out, int *sum_xy_out, int *count_out) {
  const int width = kLogToBlkSize[kBlkSizeLog2Bawp[bw]];
  const int height = kLogToBlkSize[kBlkSizeLog2Bawp[bh]];
  const int above_avail = width ? (up_available != 0) : 0;
  const int left_avail = height ? (left_available != 0) : 0;

  int numb_up = 0, numb_left = 0;
  if (above_avail && left_avail) {
    if (width == 16 && height == 16) {
      numb_up = 16;
      numb_left = 16;
    } else if (width > 4 && height > 4) {
      numb_up = 8;
      numb_left = 8;
    } else if (width < 16 && height < 16) {
      numb_up = 4;
      numb_left = 4;
    } else if (width == 16) {
      numb_up = 16;
      numb_left = 0;
    } else {
      numb_up = 0;
      numb_left = 16;
    }
  } else if (above_avail) {
    numb_up = width;
  } else if (left_avail) {
    numb_left = height;
  }

  // Rare frame-edge padding case: delegate to C reference.
  if ((numb_up && bw < width) || (numb_left && bh < height)) {
    av2_bawp_compute_sums_c(recon_top, recon_left, rec_stride, ref_top,
                            ref_left, ref_stride, bw, bh, up_available,
                            left_available, need_quad, sum_x_out, sum_y_out,
                            sum_xx_out, sum_xy_out, count_out);
    return;
  }

  const int count = numb_up + numb_left;
  if (count == 0) {
    *sum_x_out = 0;
    *sum_y_out = 0;
    *sum_xx_out = 0;
    *sum_xy_out = 0;
    *count_out = 0;
    return;
  }

  const __m256i ones256 = _mm256_set1_epi16(1);
  const __m128i ones128 = _mm256_castsi256_si128(ones256);
  __m256i acc_x = _mm256_setzero_si256();
  __m256i acc_y = _mm256_setzero_si256();
  __m256i acc_xx = _mm256_setzero_si256();
  __m256i acc_xy = _mm256_setzero_si256();

  if (numb_up == 16) {
    const __m256i vr = _mm256_loadu_si256((const __m256i *)ref_top);
    const __m256i vc = _mm256_loadu_si256((const __m256i *)recon_top);
    acc_x = _mm256_madd_epi16(vr, ones256);
    acc_y = _mm256_madd_epi16(vc, ones256);
    if (need_quad) {
      acc_xx = _mm256_madd_epi16(vr, vr);
      acc_xy = _mm256_madd_epi16(vr, vc);
    }
  } else if (numb_up == 8) {
    if (width == 16) {
      // Odd samples 1, 3, ..., 15 sit in the high 16 bits of each 32-bit lane.
      const __m256i vr =
          _mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)ref_top), 16);
      const __m256i vc =
          _mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)recon_top), 16);
      acc_x = vr;
      acc_y = vc;
      if (need_quad) {
        acc_xx = _mm256_madd_epi16(vr, vr);
        acc_xy = _mm256_madd_epi16(vr, vc);
      }
    } else {
      const __m128i vr = _mm_loadu_si128((const __m128i *)ref_top);
      const __m128i vc = _mm_loadu_si128((const __m128i *)recon_top);
      acc_x = _mm256_zextsi128_si256(_mm_madd_epi16(vr, ones128));
      acc_y = _mm256_zextsi128_si256(_mm_madd_epi16(vc, ones128));
      if (need_quad) {
        acc_xx = _mm256_zextsi128_si256(_mm_madd_epi16(vr, vr));
        acc_xy = _mm256_zextsi128_si256(_mm_madd_epi16(vr, vc));
      }
    }
  } else if (numb_up == 4) {
    if (width == 8) {
      const __m128i vr =
          _mm_srli_epi32(_mm_loadu_si128((const __m128i *)ref_top), 16);
      const __m128i vc =
          _mm_srli_epi32(_mm_loadu_si128((const __m128i *)recon_top), 16);
      acc_x = _mm256_zextsi128_si256(vr);
      acc_y = _mm256_zextsi128_si256(vc);
      if (need_quad) {
        acc_xx = _mm256_zextsi128_si256(_mm_madd_epi16(vr, vr));
        acc_xy = _mm256_zextsi128_si256(_mm_madd_epi16(vr, vc));
      }
    } else {
      const __m128i vr = _mm_loadl_epi64((const __m128i *)ref_top);
      const __m128i vc = _mm_loadl_epi64((const __m128i *)recon_top);
      acc_x = _mm256_zextsi128_si256(_mm_madd_epi16(vr, ones128));
      acc_y = _mm256_zextsi128_si256(_mm_madd_epi16(vc, ones128));
      if (need_quad) {
        acc_xx = _mm256_zextsi128_si256(_mm_madd_epi16(vr, vr));
        acc_xy = _mm256_zextsi128_si256(_mm_madd_epi16(vr, vc));
      }
    }
  }

  if (numb_left > 0) {
    const int step_left = height / numb_left;
    const int start_left = step_left == 1 ? 0 : step_left >> 1;
    const uint16_t *r_ptr = ref_left + start_left * ref_stride;
    const uint16_t *c_ptr = recon_left + start_left * rec_stride;
    const int r_step = step_left * ref_stride;
    const int c_step = step_left * rec_stride;

    if (numb_left == 16) {
      const __m128i r_lo = load_col8_epi16(r_ptr, r_step);
      const __m128i r_hi = load_col8_epi16(r_ptr + 8 * r_step, r_step);
      const __m128i c_lo = load_col8_epi16(c_ptr, c_step);
      const __m128i c_hi = load_col8_epi16(c_ptr + 8 * c_step, c_step);
      const __m256i vr =
          _mm256_inserti128_si256(_mm256_castsi128_si256(r_lo), r_hi, 1);
      const __m256i vc =
          _mm256_inserti128_si256(_mm256_castsi128_si256(c_lo), c_hi, 1);
      acc_x = _mm256_add_epi32(acc_x, _mm256_madd_epi16(vr, ones256));
      acc_y = _mm256_add_epi32(acc_y, _mm256_madd_epi16(vc, ones256));
      if (need_quad) {
        acc_xx = _mm256_add_epi32(acc_xx, _mm256_madd_epi16(vr, vr));
        acc_xy = _mm256_add_epi32(acc_xy, _mm256_madd_epi16(vr, vc));
      }
    } else {
      const __m128i vr = (numb_left == 8) ? load_col8_epi16(r_ptr, r_step)
                                          : load_col4_epi16(r_ptr, r_step);
      const __m128i vc = (numb_left == 8) ? load_col8_epi16(c_ptr, c_step)
                                          : load_col4_epi16(c_ptr, c_step);
      acc_x = _mm256_add_epi32(
          acc_x, _mm256_zextsi128_si256(_mm_madd_epi16(vr, ones128)));
      acc_y = _mm256_add_epi32(
          acc_y, _mm256_zextsi128_si256(_mm_madd_epi16(vc, ones128)));
      if (need_quad) {
        acc_xx = _mm256_add_epi32(
            acc_xx, _mm256_zextsi128_si256(_mm_madd_epi16(vr, vr)));
        acc_xy = _mm256_add_epi32(
            acc_xy, _mm256_zextsi128_si256(_mm_madd_epi16(vr, vc)));
      }
    }
  }

  // Horizontal sum of all four 8-lane accumulators in one pass.
  const __m256i t0 = _mm256_hadd_epi32(acc_x, acc_y);
  const __m256i t1 = _mm256_hadd_epi32(acc_xx, acc_xy);
  const __m256i t2 = _mm256_hadd_epi32(t0, t1);
  const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(t2),
                                     _mm256_extracti128_si256(t2, 1));
  *sum_x_out = _mm_cvtsi128_si32(sum4);
  *sum_y_out = _mm_extract_epi32(sum4, 1);
  *sum_xx_out = _mm_extract_epi32(sum4, 2);
  *sum_xy_out = _mm_extract_epi32(sum4, 3);
  *count_out = count;
}

void av2_make_bawp_block_src_avx2(const uint16_t *src, int src_stride,
                                  uint16_t *dst, int dst_stride, int16_t alpha,
                                  int32_t beta, int shift, int bw, int bh,
                                  int bd) {
  const __m256i clip_pixel =
      _mm256_set1_epi16(bd == 10 ? 1023 : (bd == 12 ? 4095 : 255));

  // Fast path when alpha == 256 (unit scale, shift == 8): pure 16-bit add/sub.
  if (alpha == 256 && shift == 8 && (bw & 15) == 0) {
    const int32_t delta = beta >> 8;
    if (delta >= 0 && delta <= 65535) {
      const __m256i v_delta = _mm256_set1_epi16((int16_t)(uint16_t)delta);
      for (int j = 0; j < bh; ++j) {
        const uint16_t *s_row = src + j * src_stride;
        uint16_t *d_row = dst + j * dst_stride;
        for (int i = 0; i < bw; i += 16) {
          const __m256i p = _mm256_loadu_si256((const __m256i *)(s_row + i));
          const __m256i r =
              _mm256_min_epu16(_mm256_adds_epu16(p, v_delta), clip_pixel);
          _mm256_storeu_si256((__m256i *)(d_row + i), r);
        }
      }
      return;
    } else if (delta < 0 && delta >= -65535) {
      const __m256i v_delta = _mm256_set1_epi16((int16_t)(uint16_t)(-delta));
      for (int j = 0; j < bh; ++j) {
        const uint16_t *s_row = src + j * src_stride;
        uint16_t *d_row = dst + j * dst_stride;
        for (int i = 0; i < bw; i += 16) {
          const __m256i p = _mm256_loadu_si256((const __m256i *)(s_row + i));
          const __m256i r =
              _mm256_min_epu16(_mm256_subs_epu16(p, v_delta), clip_pixel);
          _mm256_storeu_si256((__m256i *)(d_row + i), r);
        }
      }
      return;
    }
  }

  const __m256i alpha_reg = _mm256_set1_epi32((int)alpha);
  const __m256i beta_reg = _mm256_set1_epi32(beta);

  if ((bw & 15) == 0) {
    for (int j = 0; j < bh; ++j) {
      const uint16_t *s_row = src + j * src_stride;
      uint16_t *d_row = dst + j * dst_stride;
      for (int i = 0; i < bw; i += 16) {
        const __m256i s0 = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(s_row + i)));
        const __m256i s1 = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(s_row + i + 8)));
        const __m256i r0 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s0, alpha_reg)),
            shift);
        const __m256i r1 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s1, alpha_reg)),
            shift);
        const __m256i packed =
            _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
        const __m256i res = _mm256_min_epu16(packed, clip_pixel);
        _mm256_storeu_si256((__m256i *)(d_row + i), res);
      }
    }
  } else if (bw == 4 && ((bh & 3) == 0)) {
    if (src_stride == 4) {
      for (int j = 0; j < bh; j += 4) {
        const __m256i s_01 = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(src + j * 4)));
        const __m256i s_23 = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(src + j * 4 + 8)));
        const __m256i res_0 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s_01, alpha_reg)),
            shift);
        const __m256i res_1 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s_23, alpha_reg)),
            shift);
        // 00 01 02 03 | 20 21 22 23 | 10 11 12 13 | 30 31 32 33
        const __m256i res =
            _mm256_min_epu16(_mm256_packus_epi32(res_0, res_1), clip_pixel);
        const __m128i res_lo = _mm256_castsi256_si128(res);
        const __m128i res_hi = _mm256_extracti128_si256(res, 1);

        _mm_storel_epi64((__m128i *)(&dst[j * dst_stride]), res_lo);
        _mm_storel_epi64((__m128i *)(&dst[(j + 1) * dst_stride]), res_hi);
        _mm_storel_epi64((__m128i *)(&dst[(j + 2) * dst_stride]),
                         _mm_srli_si128(res_lo, 8));
        _mm_storel_epi64((__m128i *)(&dst[(j + 3) * dst_stride]),
                         _mm_srli_si128(res_hi, 8));
      }
    } else {
      for (int j = 0; j < bh; j += 4) {
        const __m128i s_0 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64((const __m128i *)(&src[j * src_stride])));
        const __m128i s_1 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64((const __m128i *)(&src[(j + 1) * src_stride])));
        const __m256i s_01 =
            _mm256_inserti128_si256(_mm256_castsi128_si256(s_0), s_1, 1);
        const __m128i s_2 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64((const __m128i *)(&src[(j + 2) * src_stride])));
        const __m128i s_3 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64((const __m128i *)(&src[(j + 3) * src_stride])));
        const __m256i s_23 =
            _mm256_inserti128_si256(_mm256_castsi128_si256(s_2), s_3, 1);

        const __m256i res_0 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s_01, alpha_reg)),
            shift);
        const __m256i res_1 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s_23, alpha_reg)),
            shift);
        const __m256i res =
            _mm256_min_epu16(_mm256_packus_epi32(res_0, res_1), clip_pixel);
        const __m128i res_lo = _mm256_castsi256_si128(res);
        const __m128i res_hi = _mm256_extracti128_si256(res, 1);

        _mm_storel_epi64((__m128i *)(&dst[j * dst_stride]), res_lo);
        _mm_storel_epi64((__m128i *)(&dst[(j + 1) * dst_stride]), res_hi);
        _mm_storel_epi64((__m128i *)(&dst[(j + 2) * dst_stride]),
                         _mm_srli_si128(res_lo, 8));
        _mm_storel_epi64((__m128i *)(&dst[(j + 3) * dst_stride]),
                         _mm_srli_si128(res_hi, 8));
      }
    }
  } else if (((bw & 7) == 0) && ((bh & 1) == 0)) {
    for (int j = 0; j < bh; j += 2) {
      for (int i = 0; i < bw; i += 8) {
        const __m256i s_0 = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(&src[j * src_stride + i])));
        const __m256i s_1 = _mm256_cvtepu16_epi32(
            _mm_loadu_si128((const __m128i *)(&src[(j + 1) * src_stride + i])));

        const __m256i res_0 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s_0, alpha_reg)),
            shift);
        const __m256i res_1 = _mm256_srai_epi32(
            _mm256_add_epi32(beta_reg, _mm256_mullo_epi32(s_1, alpha_reg)),
            shift);
        const __m256i res_2 =
            _mm256_permute4x64_epi64(_mm256_packus_epi32(res_0, res_1), 0xD8);
        const __m256i res = _mm256_min_epu16(res_2, clip_pixel);

        _mm_storeu_si128((__m128i *)(&dst[j * dst_stride + i]),
                         _mm256_castsi256_si128(res));
        _mm_storeu_si128((__m128i *)(&dst[(j + 1) * dst_stride + i]),
                         _mm256_extracti128_si256(res, 1));
      }
    }
  } else {
    av2_make_bawp_block_src_c(src, src_stride, dst, dst_stride, alpha, beta,
                              shift, bw, bh, bd);
  }
}

void av2_make_bawp_block_avx2(uint16_t *dst, int dst_stride, int16_t alpha,
                              int32_t beta, int shift, int bw, int bh, int bd) {
  av2_make_bawp_block_src_avx2(dst, dst_stride, dst, dst_stride, alpha, beta,
                               shift, bw, bh, bd);
}
