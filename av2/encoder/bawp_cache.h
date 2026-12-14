/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#ifndef AVM_AV2_ENCODER_BAWP_CACHE_H_
#define AVM_AV2_ENCODER_BAWP_CACHE_H_

#include <stdint.h>

#include "av2/common/blockd.h"
#include "av2/common/enums.h"
#include "av2/common/mv.h"
#include "avm_ports/mem.h"

#ifdef __cplusplus
extern "C" {
#endif

// Per-plane unweighted MC slot caps and pixel pools (in uint16_t elements).
// Y pool = 224K pels (3 slots of 256x256, 12 slots of <= 128x128).
// U, V pools = 32K pels each (2 slots of 128x128, 4 slots of <= 64x64).
#define BAWP_MC_MAX_SLOTS_Y 12
#define BAWP_MC_MAX_SLOTS_UV 4
#define BAWP_MC_POOL_PELS_Y (224 * 1024)
#define BAWP_MC_POOL_PELS_UV (32 * 1024)
#define BAWP_PARAM_CACHE_SLOTS 8

typedef struct {
  MV_DATA_TYPE mv_int;
  int interp_fltr;
  int bw;
  int bh;
  const uint16_t *pre_buf;
  int pre_stride;
  uint16_t *buf;  // Contiguous (stride == bw), 32-byte aligned inside pool.
} BawpMcCacheEntry;

typedef struct {
  const uint16_t *recon_buf;
  int recon_stride;
  const uint16_t *ref_buf;
  int ref_stride;
  int ref_w;
  int ref_h;
  uint8_t up_avail;
  uint8_t left_avail;
  uint8_t has_quad;
  int count;
  int sum_x;
  int sum_y;
  int sum_xx;
  int sum_xy;
} BawpParamCacheEntry;

typedef struct BawpPredCache {
  int active;
  int mi_row;
  int mi_col;
  BLOCK_SIZE bsize;
  BLOCK_SIZE uv_bsize;
  MV_REFERENCE_FRAME ref_frame;
  TREE_TYPE tree_type;
  int bd;

  int num_mc[MAX_MB_PLANE];
  int next_mc[MAX_MB_PLANE];
  BawpMcCacheEntry mc_y[BAWP_MC_MAX_SLOTS_Y];
  BawpMcCacheEntry mc_u[BAWP_MC_MAX_SLOTS_UV];
  BawpMcCacheEntry mc_v[BAWP_MC_MAX_SLOTS_UV];

  int num_params[MAX_MB_PLANE];
  int next_params[MAX_MB_PLANE];
  BawpParamCacheEntry params[MAX_MB_PLANE][BAWP_PARAM_CACHE_SLOTS];

  DECLARE_ALIGNED(32, uint16_t, pool_y[BAWP_MC_POOL_PELS_Y]);
  DECLARE_ALIGNED(32, uint16_t, pool_u[BAWP_MC_POOL_PELS_UV]);
  DECLARE_ALIGNED(32, uint16_t, pool_v[BAWP_MC_POOL_PELS_UV]);
} BawpPredCache;

static AVM_INLINE void av2_bawp_cache_reset(BawpPredCache *cache) {
  for (int p = 0; p < MAX_MB_PLANE; ++p) {
    cache->num_mc[p] = 0;
    cache->next_mc[p] = 0;
    cache->num_params[p] = 0;
    cache->next_params[p] = 0;
  }
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AVM_AV2_ENCODER_BAWP_CACHE_H_
