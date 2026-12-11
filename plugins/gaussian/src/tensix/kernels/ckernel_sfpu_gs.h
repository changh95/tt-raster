// SPDX-License-Identifier: Apache-2.0
//
// Dedicated FP32 Dest SFPU kernel for 3D Gaussian Splatting (front-to-back alpha blending).
//
// Dest layout (FP32, full sync, 8 tiles):
//   0 R (accumulated FP32 red; finalized to packed RGBA8 at end of tile)
//   1 G (accumulated FP32 green)
//   2 B (accumulated FP32 blue)
//   3 T (FP32 transmittance in [1e-4, 1.0]; negated to -T when a pixel stops early)
//   4 px (tile-relative pixel centre X: col + 0.5f, in [0.5, 31.5])
//   5 py (tile-relative pixel centre Y: row + 0.5f, in [0.5, 31.5])
//
// Lane map (Blackhole Spike A): vector v (0..31) covers face v/8 (TL, TR, BL, BR), rows
// 4*((v%8)>>1) + (lane>>3) and columns 2*(lane&7) + (v&1).

#pragma once

#include <cstdint>

#include "gs_layout.h"
#include "sfpi.h"

namespace ckernel::sfpu {

constexpr uint32_t kGsR = 0, kGsG = 1, kGsB = 2, kGsT = 3, kGsPx = 4, kGsPy = 5;
constexpr uint32_t kGsVectors = 32;

inline void gs_clear_tile() {
    sfpi::vInt tid = sfpi::vConstTileId;  // 2 * lane
    sfpi::vInt col_base = tid & 0xE;
    sfpi::vInt row_base = tid >> 4;
#pragma GCC unroll 32
    for (uint32_t v = 0; v < kGsVectors; v++) {
        const uint32_t face = v / 8, vv = v % 8;
        const int col_off = 16 * (face & 1) + (vv & 1);
        const int row_off = 16 * (face >> 1) + 4 * (vv >> 1);
        sfpi::vFloat col = sfpi::convert<sfpi::vFloat>(col_base + col_off, sfpi::RoundMode::Nearest);
        sfpi::vFloat row = sfpi::convert<sfpi::vFloat>(row_base + row_off, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[kGsPx * kGsVectors + v] = col + 0.5f;
        sfpi::dst_reg[kGsPy * kGsVectors + v] = row + 0.5f;
        sfpi::dst_reg[kGsR * kGsVectors + v] = 0.0f;
        sfpi::dst_reg[kGsG * kGsVectors + v] = 0.0f;
        sfpi::dst_reg[kGsB * kGsVectors + v] = 0.0f;
        sfpi::dst_reg[kGsT * kGsVectors + v] = 1.0f;
    }
}

__attribute__((always_inline)) inline void gs_blend_vector(
    float mx, float my, float k0, float k1, float k2, float op, float sr, float sg, float sb) {
    sfpi::vFloat T = sfpi::dst_reg[kGsT * kGsVectors];
    v_if (T > 0.0f) {
        sfpi::vFloat dx = sfpi::dst_reg[kGsPx * kGsVectors] - mx;
        sfpi::vFloat dy = sfpi::dst_reg[kGsPy * kGsVectors] - my;
        sfpi::vFloat u = k0 * dx + k1 * dy;
        sfpi::vFloat p = dy * (k2 * dy) + dx * u;
        p = p + 0.0f;  // normalize -0 to +0 for sign-bit comparisons
        v_if (p <= 0.0f) {
            // Clamp p >= -16 so exp2 stays in [2^-16, 1] (below -16 gives alpha < 1.6e-5 < 1/255).
            v_if (p < -16.0f) { p = -16.0f; }
            v_endif;
            sfpi::vFloat t_rnd = p + 12582912.0f;
            sfpi::vFloat n = t_rnd - 12582912.0f;
            v_if (n > p) { n = n - 1.0f; }
            v_endif;
            sfpi::vFloat f = p - n;
            sfpi::vFloat poly = f * 0.0018951073f + 0.0089462148f;
            poly = poly * f + 0.055863284f;
            poly = poly * f + 0.24014077f;
            poly = poly * f + 0.69315463f;
            poly = poly * f + 0.99999988f;
            sfpi::vUInt e = sfpi::convert<sfpi::vUInt16>(n + 127.0f, sfpi::RoundMode::Nearest);
            sfpi::vFloat alpha = op * (poly * sfpi::setexp(sfpi::vFloat(1.0f), sfpi::as<sfpi::vInt>(e)));
            v_if (alpha > 0.99f) { alpha = 0.99f; }
            v_endif;
            v_if (alpha >= (1.0f / 255.0f)) {
                sfpi::vFloat w = T * alpha;
                sfpi::vFloat next_T = T - w;
                v_if (next_T < 0.0001f) {
                    // Pixel stopped: negate T so subsequent splats skip this lane while preserving T for bg.
                    sfpi::dst_reg[kGsT * kGsVectors] = -T;
                }
                v_else {
                    sfpi::dst_reg[kGsT * kGsVectors] = next_T;
                    sfpi::dst_reg[kGsR * kGsVectors] = sfpi::dst_reg[kGsR * kGsVectors] + sr * w;
                    sfpi::dst_reg[kGsG * kGsVectors] = sfpi::dst_reg[kGsG * kGsVectors] + sg * w;
                    sfpi::dst_reg[kGsB * kGsVectors] = sfpi::dst_reg[kGsB * kGsVectors] + sb * w;
                }
                v_endif;
            }
            v_endif;
        }
        v_endif;
    }
    v_endif;
}

inline void gs_splat(const volatile float* rec) {
    uint32_t mask = reinterpret_cast<const volatile uint32_t*>(rec)[ttr::gs_layout::kRecSubmask];
    if (mask == 0u) return;
    const float mx = rec[ttr::gs_layout::kRecMx];
    const float my = rec[ttr::gs_layout::kRecMy];
    const float k0 = rec[ttr::gs_layout::kRecK0];
    const float k1 = rec[ttr::gs_layout::kRecK1];
    const float k2 = rec[ttr::gs_layout::kRecK2];
    const float op = rec[ttr::gs_layout::kRecOpacity];
    const float sr = rec[ttr::gs_layout::kRecR];
    const float sg = rec[ttr::gs_layout::kRecG];
    const float sb = rec[ttr::gs_layout::kRecB];
    while (mask != 0u) {
        if (mask & 1u) {
            gs_blend_vector(mx, my, k0, k1, k2, op, sr, sg, sb);
        }
        mask >>= 1;
        sfpi::dst_reg++;
    }
}

__attribute__((always_inline)) inline sfpi::vUInt gs_quantize(sfpi::vFloat v) {
    sfpi::vFloat t = v * 255.0f;
    v_if (t < 0.0f) { t = 0.0f; }
    v_endif;
    v_if (t > 255.0f) { t = 255.0f; }
    v_endif;
    return sfpi::convert<sfpi::vUInt16>(t, sfpi::RoundMode::Nearest);
}

// Add remaining transmittance * background and pack opaque RGBA8 into Dest slot 0.
inline void gs_finalize_tile(float bg_r, float bg_g, float bg_b) {
#pragma GCC unroll 4
    for (uint32_t v = 0; v < kGsVectors; v++) {
        sfpi::vFloat t_raw = sfpi::dst_reg[kGsT * kGsVectors + v];
        sfpi::vFloat T = sfpi::abs(t_raw);
        sfpi::vUInt r = gs_quantize(sfpi::dst_reg[kGsR * kGsVectors + v] + T * bg_r);
        sfpi::vUInt g = gs_quantize(sfpi::dst_reg[kGsG * kGsVectors + v] + T * bg_g);
        sfpi::vUInt b = gs_quantize(sfpi::dst_reg[kGsB * kGsVectors + v] + T * bg_b);
        sfpi::vUInt packed = r | (g << 8) | (b << 16) | sfpi::vUInt(0xFF000000u);
        sfpi::dst_reg[kGsR * kGsVectors + v] = packed;
    }
}

}  // namespace ckernel::sfpu
