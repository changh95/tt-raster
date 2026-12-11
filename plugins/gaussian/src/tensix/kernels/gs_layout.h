// SPDX-License-Identifier: Apache-2.0
//
// DRAM / L1 record layout for the dedicated FP32 3D Gaussian Splatting Tensix kernel.
// Shared between the host encoder (gs_tensix.cpp) and the Tensix kernels.
//
// Every DRAM page is 4096 bytes = 1024 uint32 words = 64 slots of 64 bytes (16 uint32 words).
// Each tile block starts on a page boundary:
//   slot 0 of page 0: block header
//     word 0: n_splats (number of splat records that follow in this block)
//     word 1: tile_x   (32 * tx, for debugging)
//     word 2: tile_y   (32 * ty)
//   slots 1..63 of page 0, slots 0..63 of pages 1..: one 64-byte splat record each:
//     word 0: mx_rel   (mean X relative to tile origin 32 * tx, in pixels)
//     word 1: my_rel   (mean Y relative to tile origin 32 * ty, in pixels)
//     word 2: k0       (-0.5 * conic[0] * log2(e))
//     word 3: k1       (-conic[1] * log2(e))
//     word 4: k2       (-0.5 * conic[2] * log2(e))
//     word 5: opacity
//     word 6: r
//     word 7: g
//     word 8: b
//     word 9: submask  (32-bit bitmask of SFPU vectors 0..31 touched by the splat's AABB)
//     words 10..15: padding (zero)

#pragma once

#include <cstdint>

namespace ttr::gs_layout {

constexpr uint32_t kPageBytes = 4096;
constexpr uint32_t kTileBytes = 4096;
constexpr uint32_t kTileWords = 1024;
constexpr uint32_t kRecordBytes = 64;
constexpr uint32_t kRecordWords = 16;
constexpr uint32_t kRecordsPerPage = kPageBytes / kRecordBytes;  // 64

constexpr uint32_t kHdrSplats = 0;
constexpr uint32_t kHdrTileX = 1;
constexpr uint32_t kHdrTileY = 2;

constexpr uint32_t kRecMx = 0;
constexpr uint32_t kRecMy = 1;
constexpr uint32_t kRecK0 = 2;
constexpr uint32_t kRecK1 = 3;
constexpr uint32_t kRecK2 = 4;
constexpr uint32_t kRecOpacity = 5;
constexpr uint32_t kRecR = 6;
constexpr uint32_t kRecG = 7;
constexpr uint32_t kRecB = 8;
constexpr uint32_t kRecSubmask = 9;

inline constexpr uint32_t pages_for_splats(uint32_t n_splats) {
    return (1u + n_splats + kRecordsPerPage - 1u) / kRecordsPerPage;
}

}  // namespace ttr::gs_layout
