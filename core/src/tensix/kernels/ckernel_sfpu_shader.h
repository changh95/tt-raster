// SPDX-License-Identifier: Apache-2.0
//
// Fragment shader interpreter for the SFPU (docs/FINDINGS.md, "Fragment shaders"). Frames with shader triangles use
// this path for every triangle: a fixed-function triangle is a program with four inputs, no instructions and its
// colour in registers 0..3.
//
// Dest layout (FP32, full sync): as ckernel_sfpu_raster.h, but colour is one packed RGBA8 word per pixel in the R slot
// and the G, B and A slots are the shader's scratch registers. A tile slot has 32 vector rows and the destination counter
// advances one vector per iteration, so register r of vector v is row 64 + r + v: registers of different vectors overlap,
// which is harmless because a register is always written before it is read (validate_shader guarantees it). The highest
// row is 64 + 64 + 31 = 159, inside the three scratch slots, so at most kMaxRegs + 3 rows of registers exist.
//   0 depth   1 packed colour   2..4 shader registers   5 dx   6 dy   7 triangle id
//
// The interpreter runs per vector (32 lanes): it fetches an instruction from the program table in L1, reads its operands
// with runtime-indexed dst_reg, and issues the SFPU operations. Conditionals are lane predication (v_if), as everywhere
// else in the kernels.

#pragma once

#include <cstdint>

#include "ckernel_sfpu_raster.h"
#include "raster_layout.h"
#include "shader_isa.h"

namespace ckernel::sfpu {

constexpr uint32_t kRegBase = kSlotG * kVectors;                     // first scratch row (Dest slot 2)
// Device-internal registers above the program's: the "active" flag of the lanes (>= 0: the pixel is inside the triangle,
// passed the depth test and has not been killed; -1 otherwise) and two blend coefficients kept in Dest.
constexpr uint32_t kKillReg = ttr::shader::kMaxRegs;
constexpr uint32_t kTmpA = kKillReg + 1, kTmpB = kKillReg + 2, kTmpC = kKillReg + 3;

struct ShTri;
using ShJitHelperFn = void (*)(const ShTri*, uint32_t, uint32_t, uint32_t);
using ShJitFn = void (*)(const ShTri*, ShJitHelperFn);

// ---- Scalar state of one triangle, loaded from its record and program once ---------------------------------------
struct ShTri {
    float a0, b0, c0, a1, b1, c1, a2, b2, c2;       // edges
    float zc, zx, zy;                               // depth plane
    float wc, wx, wy;                               // rhw plane
    float id, cx, cy;                               // triangle id, tile centre in window pixels
    uint32_t depth_func, depth_write, no_color_write, blend_mode;
    float ka_c, ka_sa, kb_c, kb_sa, kb_s;
    uint32_t b_rgb_src, b_rgb_dst, b_rgb_op, b_a_src, b_a_dst, b_a_op;
    float b_const[4];
    bool blend, persp;
    const volatile float* rec;                      // the record: input planes at words 12.. (first four) and 32.. (the rest)
    const volatile uint32_t* code;
    const volatile float* consts;
    uint32_t n_instr, n_in, out_reg, uses_kill;
    uint32_t prog;                                  // index of the program in the frame (selects compiled code), ~0 for fixed function
    int32_t fc_reg;
    uint32_t vec_idx;                               // current SFPU vector index (0..31)
    uint32_t active_mask;                           // 32-bit mask of active (non-killed) lanes in this vector
    uint32_t tex_mbx;                               // L1 byte address of cb_tex_mbx (0 when RASTER_TEXTURES is off)
    ShJitFn jit_fn;                                 // native in-L1 binary JIT (x1), or nullptr
    ShJitFn jit_x2_fn;                              // native in-L1 binary JIT (x2 lockstep), or nullptr
};

inline void load_shader_tri(ShTri& s, const volatile float* rec, const volatile uint32_t* table, float cx, float cy) {
    using namespace ttr::layout;
    const volatile uint32_t* u = reinterpret_cast<const volatile uint32_t*>(rec);
    s.a0 = rec[0]; s.b0 = rec[1]; s.c0 = rec[2];
    s.a1 = rec[3]; s.b1 = rec[4]; s.c1 = rec[5];
    s.a2 = rec[6]; s.b2 = rec[7]; s.c2 = rec[8];
    s.zc = rec[9]; s.zx = rec[10]; s.zy = rec[11];
    s.id = rec[kId];
    s.cx = cx;
    s.cy = cy;
    const uint32_t flags = u[kFlags];
    s.persp = (flags & kFlagPersp) != 0u;
    s.depth_func = (flags >> kDepthFuncShift) & 7u;
    s.depth_write = (flags & kFlagDepthWrite) != 0u;
    s.no_color_write = (flags & kFlagNoColorWrite) != 0u;
    const uint32_t mode = (flags >> kBlendShift) & 31u;
    s.blend_mode = mode;
    s.blend = mode != 0u;
    if (mode < 6u) {
        s.ka_c = kBlendCoef[mode][0];
        s.ka_sa = kBlendCoef[mode][1];
        s.kb_c = kBlendCoef[mode][2];
        s.kb_sa = kBlendCoef[mode][3];
        s.kb_s = kBlendCoef[mode][4];
    } else {
        const uint32_t btab = table[0] >> 16;
        const volatile uint32_t* bd = table + btab + (mode - 6u) * kBlendDescWords;
        const uint32_t w0 = bd[0], w1 = bd[1];
        s.b_rgb_src = w0 & 0xFFu;
        s.b_rgb_dst = (w0 >> 8) & 0xFFu;
        s.b_rgb_op = (w0 >> 16) & 0xFFu;
        s.b_a_src = w1 & 0xFFu;
        s.b_a_dst = (w1 >> 8) & 0xFFu;
        s.b_a_op = (w1 >> 16) & 0xFFu;
        const volatile float* bf = reinterpret_cast<const volatile float*>(bd + 2);
        s.b_const[0] = bf[0]; s.b_const[1] = bf[1]; s.b_const[2] = bf[2]; s.b_const[3] = bf[3];
    }
    s.rec = rec;
    s.vec_idx = 0;
    s.tex_mbx = 0;
    s.wc = rec[kWPlane]; s.wx = rec[kWPlane + 1]; s.wy = rec[kWPlane + 2];
    if (flags & kFlagShader) {
        const volatile uint32_t* dir = table + kTabDirectory + kTabEntryWords * u[kProgramId];
        s.code = table + dir[0];
        s.n_instr = dir[1];
        s.consts = reinterpret_cast<const volatile float*>(table + dir[2]);
        s.n_in = dir[3];
        s.fc_reg = static_cast<int32_t>(dir[4]) - 1;
        s.out_reg = dir[5];
        s.uses_kill = dir[6];
        s.prog = u[kProgramId];
        const uint32_t jw = dir[7];
        const uint32_t j1 = jw & 0xFFFFu;
        const uint32_t j2 = jw >> 16;
        const uintptr_t tbase = reinterpret_cast<uintptr_t>(table);
        s.jit_fn = j1 != 0u ? reinterpret_cast<ShJitFn>(tbase + static_cast<uintptr_t>(j1) * 16u) : nullptr;
        s.jit_x2_fn = j2 != 0u ? reinterpret_cast<ShJitFn>(tbase + static_cast<uintptr_t>(j2) * 16u) : nullptr;
    } else {
        s.code = nullptr;
        s.consts = nullptr;
        s.n_instr = 0;
        s.n_in = 4;            // the colour planes are the inputs, the colour is the output
        s.fc_reg = -1;
        s.out_reg = 0;
        s.uses_kill = 0;
        s.prog = 0xFFFFFFFFu;
        s.jit_fn = nullptr;
        s.jit_x2_fn = nullptr;
    }
}

// ---- Arithmetic helpers (documented tolerances in docs/FINDINGS.md) ----------------------------------------------

// Round to nearest integer value, |x| < 2^22 (the magic constant 1.5 * 2^23 puts the sum in [2^23, 2^24), ulp 1).
__attribute__((always_inline)) inline sfpi::vFloat sh_round(sfpi::vFloat x) {
    sfpi::vFloat t = x + 12582912.0f;
    return t - 12582912.0f;
}

__attribute__((always_inline)) inline sfpi::vFloat sh_floor(sfpi::vFloat x) {
    sfpi::vFloat r = sh_round(x);
    v_if (r > x) { r = r - 1.0f; }
    v_endif;
    return r;
}

// floor for every finite x (the Flr instruction). Adding +0 turns -0 into +0; for |x| < 2^23,
// |x| + 2^23 - 2^23 rounds to the nearest integer (ties to even), copysgn restores the sign, and subtracting 1
// when tmp > x gives floor(x). Every IEEE float with |x| >= 2^23 (exexp >= 23) is already an exact integer.
// Uses only 3 LREGs total (x, tmp, exp).
__attribute__((always_inline)) inline sfpi::vFloat sh_floor_any(sfpi::vFloat x) {
    x = x + 0.0f;
    sfpi::vFloat tmp = sfpi::setsgn(x, 0);
    tmp = tmp + 8388608.0f;
    sfpi::vInt exp = sfpi::exexp(x);
    tmp = tmp - 8388608.0f;
    v_if (exp < 23) {
        tmp = sfpi::copysgn(tmp, x);
        v_if (tmp > x) { tmp = tmp - 1.0f; }
        v_endif;
        x = tmp;
    }
    v_endif;
    return x;
}

// fract(x) = x - floor(x) for every finite x (the Frc instruction), using only 3 LREGs total.
__attribute__((always_inline)) inline sfpi::vFloat sh_frc_any(sfpi::vFloat x) {
    x = x + 0.0f;
    sfpi::vFloat tmp = sfpi::setsgn(x, 0);
    tmp = tmp + 8388608.0f;
    sfpi::vInt exp = sfpi::exexp(x);
    tmp = tmp - 8388608.0f;
    v_if (exp < 23) {
        tmp = sfpi::copysgn(tmp, x);
        v_if (tmp > x) { tmp = tmp - 1.0f; }
        v_endif;
        x = x - tmp;
    }
    v_else {
        x = 0.0f;
    }
    v_endif;
    return x;
}

// 2-vector lockstep fract / floor (64 pixels): interleaves +0, setsgn, +2^23, -2^23 to hide
// 2-cycle SFPMAD/SFPADD latency and shares the 8388608.0f immediate across both vectors.
__attribute__((always_inline)) inline void sh_frc_any_x2(
    sfpi::vFloat x0, sfpi::vFloat x1, sfpi::vFloat& r0, sfpi::vFloat& r1) {
    x0 = x0 + 0.0f;
    x1 = x1 + 0.0f;
    sfpi::vFloat t0 = sfpi::setsgn(x0, 0);
    sfpi::vFloat t1 = sfpi::setsgn(x1, 0);
    {
        sfpi::vFloat m = 8388608.0f;
        t0 = t0 + m;
        t1 = t1 + m;
        t0 = t0 - m;
        t1 = t1 - m;
    }
    {
        sfpi::vInt e0 = sfpi::exexp(x0);
        v_if (e0 < 23) {
            t0 = sfpi::copysgn(t0, x0);
            v_if (t0 > x0) { t0 = t0 - 1.0f; }
            v_endif;
            x0 = x0 - t0;
        }
        v_else { x0 = 0.0f; }
        v_endif;
    }
    {
        sfpi::vInt e1 = sfpi::exexp(x1);
        v_if (e1 < 23) {
            t1 = sfpi::copysgn(t1, x1);
            v_if (t1 > x1) { t1 = t1 - 1.0f; }
            v_endif;
            x1 = x1 - t1;
        }
        v_else { x1 = 0.0f; }
        v_endif;
    }
    r0 = x0;
    r1 = x1;
}

__attribute__((always_inline)) inline void sh_floor_any_x2(
    sfpi::vFloat x0, sfpi::vFloat x1, sfpi::vFloat& r0, sfpi::vFloat& r1) {
    x0 = x0 + 0.0f;
    x1 = x1 + 0.0f;
    sfpi::vFloat t0 = sfpi::setsgn(x0, 0);
    sfpi::vFloat t1 = sfpi::setsgn(x1, 0);
    {
        sfpi::vFloat m = 8388608.0f;
        t0 = t0 + m;
        t1 = t1 + m;
        t0 = t0 - m;
        t1 = t1 - m;
    }
    {
        sfpi::vInt e0 = sfpi::exexp(x0);
        v_if (e0 < 23) {
            t0 = sfpi::copysgn(t0, x0);
            v_if (t0 > x0) { t0 = t0 - 1.0f; }
            v_endif;
            x0 = t0;
        }
        v_endif;
    }
    {
        sfpi::vInt e1 = sfpi::exexp(x1);
        v_if (e1 < 23) {
            t1 = sfpi::copysgn(t1, x1);
            v_if (t1 > x1) { t1 = t1 - 1.0f; }
            v_endif;
            x1 = t1;
        }
        v_endif;
    }
    r0 = x0;
    r1 = x1;
}

// 1/x for any non-zero x: the sign is handled here, the magnitude by the Newton-refined reciprocal estimate.
__attribute__((always_inline)) inline sfpi::vFloat sh_rcp(sfpi::vFloat x) {
    sfpi::vFloat ax = sfpi::abs(x);
    sfpi::vFloat y = raster_reciprocal(ax);
    v_if (x < 0.0f) { y = -y; }
    v_endif;
    v_if (ax == 0.0f) { y = 3.0e38f * 10.0f; }   // +inf
    v_endif;
    return y;
}

// 1/sqrt(x) for x > 0: bit-pattern estimate refined by three Newton steps.
__attribute__((always_inline)) inline sfpi::vFloat sh_rsq(sfpi::vFloat x) {
    sfpi::vInt i = sfpi::as<sfpi::vInt>(x);
    i = sfpi::vInt(0x5f3759df) - (i >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(i);
    sfpi::vFloat hx = x * 0.5f;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

// 2^x: x clamped to [-126, 127], integer part into the exponent, fraction by a degree 5 polynomial (relative error
// 1.2e-7, one ulp).
__attribute__((always_inline)) inline sfpi::vFloat sh_ex2(sfpi::vFloat x) {
    v_if (x < -126.0f) { x = -126.0f; }
    v_endif;
    v_if (x > 127.0f) { x = 127.0f; }
    v_endif;
    sfpi::vFloat n = sh_floor(x);
    sfpi::vFloat f = x - n;
    sfpi::vFloat p = f * 0.0018951073f + 0.0089462148f;
    p = p * f + 0.055863284f;
    p = p * f + 0.24014077f;
    p = p * f + 0.69315463f;
    p = p * f + 0.99999988f;
    sfpi::vUInt e = sfpi::convert<sfpi::vUInt16>(n + 127.0f, sfpi::RoundMode::Nearest);
    sfpi::vFloat scale = sfpi::setexp(sfpi::vFloat(1.0f), sfpi::as<sfpi::vInt>(e));
    return p * scale;
}

// log2(|x|), x != 0: exponent plus an odd series in (m - 1) / (m + 1) for the mantissa m in [sqrt(1/2), sqrt(2)).
__attribute__((always_inline)) inline sfpi::vFloat sh_lg2(sfpi::vFloat x) {
    x = sfpi::abs(x);
    sfpi::vInt ei = sfpi::exexp(x);
    sfpi::vFloat e = sfpi::convert<sfpi::vFloat>(ei, sfpi::RoundMode::Nearest);
    sfpi::vFloat m = sfpi::setexp(x, 127);
    v_if (m > 1.41421356f) {
        m = m * 0.5f;
        e = e + 1.0f;
    }
    v_endif;
    sfpi::vFloat t = (m - 1.0f) * raster_reciprocal(m + 1.0f);
    sfpi::vFloat t2 = t * t;
    sfpi::vFloat s = t2 * 0.142857143f + 0.2f;
    s = s * t2 + 0.333333333f;
    s = s * t2 + 1.0f;
    return e + t * s * 2.88539008f;   // 2 / ln 2
}

// sin and cos: reduce the argument to [-pi, pi] (a multiple of 2 pi in two parts), shift by pi/2 for cos, fold to
// [-pi/2, pi/2] and evaluate an odd Taylor polynomial of degree 11 (error 6e-8 at pi/2). Shifting after the reduction keeps
// the cos error at that of sin (shifting before would add the rounding error of the large argument).
__attribute__((always_inline)) inline sfpi::vFloat sh_reduce(sfpi::vFloat x) {
    sfpi::vFloat k = sh_round(x * 0.159154943f);
    sfpi::vFloat r = x - k * 6.28318548f;
    return r + k * 1.74845553e-7f;             // 2 pi = 6.28318548 - 1.7484555e-7 (second part of the constant)
}

__attribute__((always_inline)) inline sfpi::vFloat sh_sin_folded(sfpi::vFloat r) {
    v_if (r > 1.57079633f) { r = 3.14159265f - r; }
    v_endif;
    v_if (r < -1.57079633f) { r = -3.14159265f - r; }
    v_endif;
    sfpi::vFloat r2 = r * r;
    sfpi::vFloat p = r2 * -2.50521084e-8f + 2.75573192e-6f;
    p = p * r2 + -1.98412698e-4f;
    p = p * r2 + 8.33333333e-3f;
    p = p * r2 + -1.66666667e-1f;
    p = p * r2 + 1.0f;
    return r * p;
}

__attribute__((always_inline)) inline sfpi::vFloat sh_sat(sfpi::vFloat v) {
    v_if (v < 0.0f) { v = 0.0f; }
    v_endif;
    v_if (v > 1.0f) { v = 1.0f; }
    v_endif;
    return v;
}

__attribute__((always_inline)) inline sfpi::vFloat sh_unpack_byte(sfpi::vUInt packed, uint32_t ch) {
    sfpi::vUInt b = (packed >> (8 * ch)) & 0xFFu;
    return sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vInt>(b), sfpi::RoundMode::Nearest) * (1.0f / 255.0f);
}

// Exact IEC 61966-2-1 sRGB <-> linear on [0, 1] (deg-4 minimax polynomials, 0/256 round-trip error).
__attribute__((always_inline)) inline sfpi::vFloat sh_srgb_to_linear(sfpi::vFloat s) {
    sfpi::vFloat r = s * (1.0f / 12.92f);
    v_if (s > 0.04045f) {
        sfpi::vFloat p = -0.084013827f * s + 0.46152458f;
        p = p * s + 0.60141563f;
        p = p * s + 0.01936370f;
        r = p * s + 0.00156690f;
    }
    v_endif;
    return r;
}

__attribute__((always_inline)) inline sfpi::vFloat sh_linear_to_srgb(sfpi::vFloat x) {
    x = sh_sat(x);
    sfpi::vFloat r = x * 12.92f;
    v_if (x > 0.0031308f) {
        sfpi::vFloat s1 = x * sh_rsq(x);          // x^(1/2)
        sfpi::vFloat u = s1 * sh_rsq(s1);         // x^(1/4)
        sfpi::vFloat p = 0.065585636f * u - 0.29364794f;
        p = p * u + 1.0829904f;
        p = p * u + 0.21187885f;
        r = sh_sat(p * u - 0.06678728f);
    }
    v_endif;
    return r;
}

#ifdef RASTER_TARGET_RGBA16F
// Bit-exact IEEE 754 binary16 <-> binary32 (RNE, full normal + subnormal + Inf/NaN, 0 mismatches over all 65536 values).
__attribute__((always_inline)) inline sfpi::vUInt sh_f32_to_f16(sfpi::vFloat x) {
    sfpi::vUInt u = sfpi::as<sfpi::vUInt>(x);
    sfpi::vUInt sign = (u >> 16) & 0x8000u;
    sfpi::vUInt au = u & 0x7FFFFFFFu;
    sfpi::vUInt h = 0u;
    sfpi::vInt ai = sfpi::as<sfpi::vInt>(au);
    v_if (ai >= 0x47800000) {
        h = 0x7C00u;
        v_if (ai > 0x7F800000) { h = 0x7E00u; } v_endif;
    } v_elseif (ai < 0x38800000) {
        sfpi::vFloat sub = sfpi::as<sfpi::vFloat>(au) + 0.5f;
        h = sfpi::as<sfpi::vUInt>(sub) - 0x3F000000u;
    } v_else {
        sfpi::vUInt rb = 0x0FFFu + ((au >> 13) & 1u);
        h = ((au + rb) - 0x38000000u) >> 13;
    }
    v_endif;
    return sign | h;
}

__attribute__((always_inline)) inline sfpi::vFloat sh_f16_to_f32(sfpi::vUInt h) {
    sfpi::vUInt sign = (h & 0x8000u) << 16;
    sfpi::vUInt em = h & 0x7FFFu;
    sfpi::vUInt f_bits = 0u;
    sfpi::vInt ei = sfpi::as<sfpi::vInt>(em);
    v_if (ei >= 0x7C00) {
        f_bits = 0x7F800000u | ((em & 0x03FFu) << 13);
    } v_elseif (ei < 0x0400) {
        sfpi::vFloat sub = sfpi::as<sfpi::vFloat>(0x3F000000u | em) - 0.5f;
        f_bits = sfpi::as<sfpi::vUInt>(sub);
    } v_else {
        f_bits = (em << 13) + 0x38000000u;
    }
    v_endif;
    return sfpi::as<sfpi::vFloat>(sign | f_bits);
}
#endif

// Direct Blackhole Dest MMIO read/write for one 32-lane SFPU vector at combined slot index `idx = slot_off + vec_idx`.
__attribute__((always_inline)) inline void sh_dest_read_vec32(uint32_t idx, uint32_t* __restrict__ out32) {
    const volatile uint32_t* dest = reinterpret_cast<const volatile uint32_t*>(0xFFBD8000u);
    const uint32_t base = ((idx & ~1u) << 5) | (idx & 1u);
    for (uint32_t r = 0; r < 4u; r++) {
        const volatile uint32_t* row = dest + base + (r << 4);
        uint32_t* __restrict__ dst = out32 + (r << 3);
        dst[0] = row[0];  dst[1] = row[2];  dst[2] = row[4];  dst[3] = row[6];
        dst[4] = row[8];  dst[5] = row[10]; dst[6] = row[12]; dst[7] = row[14];
    }
}

__attribute__((always_inline)) inline void sh_dest_write_vec32(uint32_t idx, const uint32_t* __restrict__ in32) {
    volatile uint32_t* dest = reinterpret_cast<volatile uint32_t*>(0xFFBD8000u);
    const uint32_t base = ((idx & ~1u) << 5) | (idx & 1u);
    for (uint32_t r = 0; r < 4u; r++) {
        volatile uint32_t* row = dest + base + (r << 4);
        const uint32_t* __restrict__ src = in32 + (r << 3);
        row[0]  = src[0]; row[2]  = src[1]; row[4]  = src[2]; row[6]  = src[3];
        row[8]  = src[4]; row[10] = src[5]; row[12] = src[6]; row[14] = src[7];
    }
}

__attribute__((always_inline)) inline void sh_dest_read_vec32_masked(uint32_t idx, uint32_t* __restrict__ out32, uint32_t am) {
    if (am == 0xFFFFFFFFu) {
        sh_dest_read_vec32(idx, out32);
        return;
    }
    const volatile uint32_t* dest = reinterpret_cast<const volatile uint32_t*>(0xFFBD8000u) + (((idx & ~1u) << 5) | (idx & 1u));
    for (uint32_t m = am; m != 0u; m &= m - 1u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
        out32[i] = dest[i << 1];
    }
}

__attribute__((always_inline)) inline void sh_dest_write_vec32_masked(uint32_t idx, const uint32_t* __restrict__ in32, uint32_t am) {
    if (am == 0xFFFFFFFFu) {
        sh_dest_write_vec32(idx, in32);
        return;
    }
    volatile uint32_t* dest = reinterpret_cast<volatile uint32_t*>(0xFFBD8000u) + (((idx & ~1u) << 5) | (idx & 1u));
    for (uint32_t m = am; m != 0u; m &= m - 1u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
        dest[i << 1] = in32[i];
    }
}

// Screen-space coarse derivative (dFdx / dFdy) via raw Dest MMIO lane swizzle + hardware FP32 SFPU subtract.
// Dispatched at CC depth 0; works identically regardless of Dest swizzle mode (raw words preserve exact bits).
__attribute__((noinline)) inline void sh_deriv_vec(
    uint32_t dst_row, uint32_t src_row, uint32_t vec_idx, uint32_t is_dy) {
    uint32_t raw[32], lo[32], hi[32];
    ckernel::tensix_sync();
    sh_dest_read_vec32(src_row + vec_idx, raw);
    if (is_dy == 0u) {
        const bool odd_cols = (vec_idx & 1u) != 0u;
        for (uint32_t r = 0; r < 4u; r++) {
            const uint32_t base = r << 3;
            for (uint32_t k = 0; k < 8u; k++) {
                const uint32_t a = odd_cols ? (k > 0u ? k - 1u : 0u) : (k < 7u ? k : 6u);
                lo[base + k] = raw[base + a];
                hi[base + k] = raw[base + a + 1u];
            }
        }
    } else {
        for (uint32_t i = 0; i < 32u; i++) {
            lo[i] = raw[i & ~8u];
            hi[i] = raw[i | 8u];
        }
    }
    sh_dest_write_vec32(kRegBase + kTmpA + vec_idx, lo);
    sh_dest_write_vec32(kRegBase + kTmpB + vec_idx, hi);
    ckernel::tensix_sync();
    sfpi::vFloat diff = sfpi::vFloat(sfpi::dst_reg[kRegBase + kTmpB]) - sfpi::vFloat(sfpi::dst_reg[kRegBase + kTmpA]);
    if (is_dy == 0u) diff = diff * 0.5f;
    sfpi::dst_reg[dst_row] = diff;
}

#ifdef RASTER_TEXTURES

// Scatter 32 contiguous 16-byte {c00, c10, c01, c11} bilinear quads into 4 consecutive Dest rows (idx..idx+3).
// Temporarily enables TRISC1's 64B L0 data cache so each 16B quad is 1 L1 fill + 3x 2-cycle L0 hits.
__attribute__((always_inline)) inline void sh_trisc_l0_on() {
    asm volatile("li t1, 0x8\ncsrrc zero, 0x7c0, t1\nfence\n" ::: "t1", "memory");
}
__attribute__((always_inline)) inline void sh_trisc_l0_off() {
    asm volatile("fence\nli t1, 0x8\ncsrrs zero, 0x7c0, t1\n" ::: "t1", "memory");
}

__attribute__((always_inline)) inline void sh_dest_write_quad32(uint32_t idx, const uint32_t* __restrict__ quads) {
    sh_trisc_l0_on();
    volatile uint32_t* dest = reinterpret_cast<volatile uint32_t*>(0xFFBD8000u);
    const uint32_t b0 = (((idx + 0u) & ~1u) << 5) | ((idx + 0u) & 1u);
    const uint32_t b1 = (((idx + 1u) & ~1u) << 5) | ((idx + 1u) & 1u);
    const uint32_t b2 = (((idx + 2u) & ~1u) << 5) | ((idx + 2u) & 1u);
    const uint32_t b3 = (((idx + 3u) & ~1u) << 5) | ((idx + 3u) & 1u);
    const uint32_t* __restrict__ q = quads;
    for (uint32_t r = 0; r < 4u; r++) {
        const uint32_t ro = r << 4;
        volatile uint32_t* r0 = dest + b0 + ro;
        volatile uint32_t* r1 = dest + b1 + ro;
        volatile uint32_t* r2 = dest + b2 + ro;
        volatile uint32_t* r3 = dest + b3 + ro;
#pragma GCC unroll 8
        for (uint32_t c = 0; c < 16u; c += 2u) {
            const uint32_t v0 = q[0], v1 = q[1], v2 = q[2], v3 = q[3];
            q += 4;
            r0[c] = v0; r1[c] = v1; r2[c] = v2; r3[c] = v3;
        }
    }
    sh_trisc_l0_off();
}

__attribute__((always_inline)) inline void sh_dest_write_quad32_masked(uint32_t idx, const uint32_t* __restrict__ quads, uint32_t am) {
    if (am == 0xFFFFFFFFu) {
        sh_dest_write_quad32(idx, quads);
        return;
    }
    sh_trisc_l0_on();
    volatile uint32_t* dest = reinterpret_cast<volatile uint32_t*>(0xFFBD8000u);
    const uint32_t b0 = (((idx + 0u) & ~1u) << 5) | ((idx + 0u) & 1u);
    const uint32_t b1 = (((idx + 1u) & ~1u) << 5) | ((idx + 1u) & 1u);
    const uint32_t b2 = (((idx + 2u) & ~1u) << 5) | ((idx + 2u) & 1u);
    const uint32_t b3 = (((idx + 3u) & ~1u) << 5) | ((idx + 3u) & 1u);
    for (uint32_t m = am; m != 0u; m &= m - 1u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
        const uint32_t o2 = i << 1;
        const uint32_t* __restrict__ q = quads + (i << 2);
        dest[b0 + o2] = q[0];
        dest[b1 + o2] = q[1];
        dest[b2 + o2] = q[2];
        dest[b3 + o2] = q[3];
    }
    sh_trisc_l0_off();
}

__attribute__((always_inline)) inline sfpi::vFloat sh_tex_wrap_norm(sfpi::vFloat u, uint32_t wrap) {
    if (wrap == ttr::shader::kWrapRepeat) {
        return sh_frc_any(u);
    }
    if (wrap == ttr::shader::kWrapMirror) {
        sfpi::vFloat t = sh_frc_any(u * 0.5f) * 2.0f;
        v_if (t >= 1.0f) { t = 2.0f - t; }
        v_endif;
        return sh_sat(t);
    }
    return sh_sat(u);
}

__attribute__((always_inline)) inline sfpi::vFloat sh_bilin_ch(uint32_t d, uint32_t ch, bool is_srgb) {
    sfpi::vFloat p00 = sh_unpack_byte(sfpi::vUInt(sfpi::dst_reg[d + 0]), ch);
    if (is_srgb) p00 = sh_srgb_to_linear(p00);
    sfpi::vFloat p10 = sh_unpack_byte(sfpi::vUInt(sfpi::dst_reg[d + 1]), ch);
    if (is_srgb) p10 = sh_srgb_to_linear(p10);
    sfpi::vFloat fx = sfpi::dst_reg[kRegBase + kTmpA];
    sfpi::vFloat top = (p10 - p00) * fx + p00;
    sfpi::vFloat p01 = sh_unpack_byte(sfpi::vUInt(sfpi::dst_reg[d + 2]), ch);
    if (is_srgb) p01 = sh_srgb_to_linear(p01);
    sfpi::vFloat p11 = sh_unpack_byte(sfpi::vUInt(sfpi::dst_reg[d + 3]), ch);
    if (is_srgb) p11 = sh_srgb_to_linear(p11);
    sfpi::vFloat bot = (p11 - p01) * fx + p01;
    sfpi::vFloat fy = sfpi::dst_reg[kRegBase + kTmpB];
    return (bot - top) * fy + top;
}

__attribute__((always_inline)) inline float sh_u32_to_f32(uint32_t w) {
    union { uint32_t u; float f; } x;
    x.u = w;
    return x.f;
}

__attribute__((always_inline)) inline sfpi::vFloat sh_shadow_cmp_tap(
    sfpi::vUInt packed, sfpi::vFloat ref_z, uint32_t cmp_func) {
    sfpi::vUInt z16 = packed & 0xFFFFu;
    sfpi::vFloat d = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vInt>(z16), sfpi::RoundMode::Nearest) * (1.0f / 65535.0f);
    sfpi::vFloat r = ref_z + 0.0f;
    sfpi::vFloat out = 0.0f;
    if (cmp_func == 0u) {
        v_if (r < d) { out = 1.0f; } v_endif;
    } else if (cmp_func == 1u) {
        v_if (r <= d) { out = 1.0f; } v_endif;
    } else if (cmp_func == 2u) {
        out = 1.0f;
    } else if (cmp_func == 3u) {
        v_if (r > d) { out = 1.0f; } v_endif;
    } else if (cmp_func == 4u) {
        v_if (r >= d) { out = 1.0f; } v_endif;
    } else if (cmp_func == 5u) {
        v_if (r == d) { out = 1.0f; } v_endif;
    } else if (cmp_func == 6u) {
        v_if (r != d) { out = 1.0f; } v_endif;
    }
    return out;
}

// Hardware 2x2 PCF / Nearest shadow-map comparison into Dest rows d..d+3
// (reads wrapped uw, vw from kTmpA, kTmpB and ref_z from kTmpC). Dispatched at CC stack depth 0.
__attribute__((noinline)) inline void sh_tex_sample_shadow_core(
    const ShTri& s, uint32_t d, uint32_t sampler, uint32_t filt, uint32_t cmp_func, uint32_t W, uint32_t H) {
    using namespace ttr::layout;
    using namespace ttr::shader;
    volatile uint32_t* mbx = reinterpret_cast<volatile uint32_t*>(s.tex_mbx);
    const float fw = static_cast<float>(W);
    const float fh = static_cast<float>(H);
    sfpi::vFloat uw = sfpi::dst_reg[kRegBase + kTmpA];
    sfpi::vFloat vw = sfpi::dst_reg[kRegBase + kTmpB];
    if (filt == kFilterNearest) {
        sfpi::vFloat ux_f = sh_floor_any(uw * fw);
        sfpi::vFloat vy_f = sh_floor_any(vw * fh);
        v_if (ux_f < 0.0f) { ux_f = 0.0f; } v_endif;
        v_if (vy_f < 0.0f) { vy_f = 0.0f; } v_endif;
        sfpi::vUInt ux = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(ux_f, sfpi::RoundMode::Nearest));
        sfpi::vUInt vy = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(vy_f, sfpi::RoundMode::Nearest));
        sfpi::dst_reg[d] = (vy << 16) | ux;
    } else {
        sfpi::vFloat fu = uw * fw - 0.5f;
        sfpi::vFloat x0f = sh_floor_any(fu);
        sfpi::dst_reg[kRegBase + kTmpA] = fu - x0f;
        sfpi::vFloat fv = vw * fh - 0.5f;
        sfpi::vFloat y0f = sh_floor_any(fv);
        sfpi::dst_reg[kRegBase + kTmpB] = fv - y0f;
        sfpi::vFloat ix_f = x0f + 1.0f;
        sfpi::vFloat iy_f = y0f + 1.0f;
        v_if (ix_f < 0.0f) { ix_f = 0.0f; } v_endif;
        v_if (iy_f < 0.0f) { iy_f = 0.0f; } v_endif;
        sfpi::vUInt ux = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(ix_f, sfpi::RoundMode::Nearest));
        sfpi::vUInt vy = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(iy_f, sfpi::RoundMode::Nearest));
        sfpi::dst_reg[d] = (vy << 16) | ux;
    }

    ckernel::tensix_sync();
    while (mbx[kTexMbxCmd] != 0u) {}
    mbx[kTexMbxSampler] = sampler;
    mbx[kTexMbxFilter] = filt;
    mbx[kTexMbxMip] = 0u;
    mbx[kTexMbxActiveMask] = s.active_mask;
    sh_dest_read_vec32(d + s.vec_idx, reinterpret_cast<uint32_t*>(s.tex_mbx + kTexMbxCoords * 4u));
    asm volatile("fence" ::: "memory");
    mbx[kTexMbxCmd] = 1u;
    while (mbx[kTexMbxCmd] != 0u) {}
    asm volatile("fence" ::: "memory");

    const uint32_t* taps_ptr = reinterpret_cast<const uint32_t*>(s.tex_mbx + kTexMbxTaps * 4u);
    if (filt == kFilterNearest) {
        sh_dest_write_vec32(d + s.vec_idx, taps_ptr);
        ckernel::tensix_sync();
        sfpi::vFloat ref_z = sfpi::dst_reg[kRegBase + kTmpC];
        sfpi::vFloat res = sh_shadow_cmp_tap(sfpi::vUInt(sfpi::dst_reg[d]), ref_z, cmp_func);
        sfpi::dst_reg[d + 0] = res;
        sfpi::dst_reg[d + 1] = res;
        sfpi::dst_reg[d + 2] = res;
        sfpi::dst_reg[d + 3] = res;
    } else {
        sh_dest_write_quad32(d + s.vec_idx, taps_ptr);
        ckernel::tensix_sync();
        sfpi::vFloat ref_z = sfpi::dst_reg[kRegBase + kTmpC];
        sfpi::vFloat c00 = sh_shadow_cmp_tap(sfpi::vUInt(sfpi::dst_reg[d + 0]), ref_z, cmp_func);
        sfpi::vFloat c10 = sh_shadow_cmp_tap(sfpi::vUInt(sfpi::dst_reg[d + 1]), ref_z, cmp_func);
        sfpi::vFloat fx = sfpi::dst_reg[kRegBase + kTmpA];
        sfpi::vFloat top = (c10 - c00) * fx + c00;
        sfpi::vFloat c01 = sh_shadow_cmp_tap(sfpi::vUInt(sfpi::dst_reg[d + 2]), ref_z, cmp_func);
        sfpi::vFloat c11 = sh_shadow_cmp_tap(sfpi::vUInt(sfpi::dst_reg[d + 3]), ref_z, cmp_func);
        sfpi::vFloat bot = (c11 - c01) * fx + c01;
        sfpi::vFloat fy = sfpi::dst_reg[kRegBase + kTmpB];
        sfpi::vFloat res = (bot - top) * fy + top;
        sfpi::dst_reg[d + 0] = res;
        sfpi::dst_reg[d + 1] = res;
        sfpi::dst_reg[d + 2] = res;
        sfpi::dst_reg[d + 3] = res;
    }
}

// Single-mip gather + unpack/sRGB/bilinear into Dest rows d..d+3 (reads wrapped uw, vw from kTmpA, kTmpB).
// Dispatched at CC stack depth 0 so both non-mipmapped (mip=0) and mipmapped paths share one copy.
__attribute__((noinline)) inline void sh_tex_sample_mip_core(
    const ShTri& s, uint32_t d, uint32_t sampler, uint32_t mip, uint32_t filt, bool is_srgb, uint32_t W, uint32_t H, bool sat) {
    using namespace ttr::layout;
    using namespace ttr::shader;
    volatile uint32_t* mbx = reinterpret_cast<volatile uint32_t*>(s.tex_mbx);
    const float fw = static_cast<float>(W);
    const float fh = static_cast<float>(H);
    sfpi::vFloat uw = sfpi::dst_reg[kRegBase + kTmpA];
    sfpi::vFloat vw = sfpi::dst_reg[kRegBase + kTmpB];
    if (filt == kFilterNearest) {
        sfpi::vFloat ux_f = sh_floor_any(uw * fw);
        sfpi::vFloat vy_f = sh_floor_any(vw * fh);
        v_if (ux_f < 0.0f) { ux_f = 0.0f; } v_endif;
        v_if (vy_f < 0.0f) { vy_f = 0.0f; } v_endif;
        sfpi::vUInt ux = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(ux_f, sfpi::RoundMode::Nearest));
        sfpi::vUInt vy = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(vy_f, sfpi::RoundMode::Nearest));
        sfpi::dst_reg[d] = (vy << 16) | ux;
    } else {
        sfpi::vFloat fu = uw * fw - 0.5f;
        sfpi::vFloat x0f = sh_floor_any(fu);
        sfpi::dst_reg[kRegBase + kTmpA] = fu - x0f;
        sfpi::vFloat fv = vw * fh - 0.5f;
        sfpi::vFloat y0f = sh_floor_any(fv);
        sfpi::dst_reg[kRegBase + kTmpB] = fv - y0f;
        sfpi::vFloat ix_f = x0f + 1.0f;
        sfpi::vFloat iy_f = y0f + 1.0f;
        v_if (ix_f < 0.0f) { ix_f = 0.0f; } v_endif;
        v_if (iy_f < 0.0f) { iy_f = 0.0f; } v_endif;
        sfpi::vUInt ux = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(ix_f, sfpi::RoundMode::Nearest));
        sfpi::vUInt vy = sfpi::vUInt(sfpi::convert<sfpi::vUInt16>(iy_f, sfpi::RoundMode::Nearest));
        sfpi::dst_reg[d] = (vy << 16) | ux;
    }

    ckernel::tensix_sync();
    while (mbx[kTexMbxCmd] != 0u) {}
    mbx[kTexMbxSampler] = sampler;
    mbx[kTexMbxFilter] = filt;
    mbx[kTexMbxMip] = mip;
    mbx[kTexMbxActiveMask] = s.active_mask;
    sh_dest_read_vec32_masked(d + s.vec_idx, reinterpret_cast<uint32_t*>(s.tex_mbx + kTexMbxCoords * 4u), s.active_mask);
    asm volatile("fence" ::: "memory");
    mbx[kTexMbxCmd] = 1u;
    while (mbx[kTexMbxCmd] != 0u) {}
    asm volatile("fence" ::: "memory");

    const uint32_t* taps_ptr = reinterpret_cast<const uint32_t*>(s.tex_mbx + kTexMbxTaps * 4u);
    if (filt == kFilterNearest) {
        sh_dest_write_vec32_masked(d + s.vec_idx, taps_ptr, s.active_mask);
        ckernel::tensix_sync();
        sfpi::vUInt p = sfpi::dst_reg[d];
        sfpi::dst_reg[d + 3] = sh_unpack_byte(p, 3);
        sfpi::vFloat b = sh_unpack_byte(p, 2);
        sfpi::vFloat g = sh_unpack_byte(p, 1);
        sfpi::vFloat r = sh_unpack_byte(p, 0);
        if (is_srgb) {
            r = sh_srgb_to_linear(r);
            g = sh_srgb_to_linear(g);
            b = sh_srgb_to_linear(b);
        }
        sfpi::dst_reg[d + 2] = b;
        sfpi::dst_reg[d + 1] = g;
        sfpi::dst_reg[d + 0] = r;
    } else {
        sh_dest_write_quad32_masked(d + s.vec_idx, taps_ptr, s.active_mask);
        ckernel::tensix_sync();
        sfpi::dst_reg[kRegBase + kTmpC] = sh_bilin_ch(d, 0, is_srgb);
        sfpi::vFloat g = sh_bilin_ch(d, 1, is_srgb);
        sfpi::vFloat b = sh_bilin_ch(d, 2, is_srgb);
        sfpi::vFloat a = sh_bilin_ch(d, 3, false);
        sfpi::vFloat r = sfpi::dst_reg[kRegBase + kTmpC];
        if (sat) {
            r = sh_sat(r);
            g = sh_sat(g);
            b = sh_sat(b);
            a = sh_sat(a);
        }
        sfpi::dst_reg[d + 0] = r;
        sfpi::dst_reg[d + 1] = g;
        sfpi::dst_reg[d + 2] = b;
        sfpi::dst_reg[d + 3] = a;
    }
}

// Straight-line SFPU micro-helpers for mipmap LOD & trilinear blending (kept separate from scalar
// control flow so sfpi GCC's rvtt_live pass sees trivial loop-free CFGs).
__attribute__((noinline)) inline void sh_mip_compute_dfdx_lod(
    uint32_t d, float fw0, float fh0, float lod_bias) {
    sfpi::vFloat u = sfpi::dst_reg[kRegBase + kTmpA];
    sfpi::vFloat v = sfpi::dst_reg[kRegBase + kTmpB];
    sfpi::vFloat dudx = (sfpi::vFloat(sfpi::dst_reg[d + 0]) - u) * (0.5f * fw0);
    sfpi::vFloat dvdx = (sfpi::vFloat(sfpi::dst_reg[d + 1]) - v) * (0.5f * fh0);
    sfpi::vFloat rx2 = dudx * dudx + dvdx * dvdx;
    sfpi::vFloat dudy = (sfpi::vFloat(sfpi::dst_reg[d + 2]) - u) * fw0;
    sfpi::vFloat dvdy = (sfpi::vFloat(sfpi::dst_reg[d + 3]) - v) * fh0;
    sfpi::vFloat ry2 = dudy * dudy + dvdy * dvdy;
    v_if (ry2 > rx2) { rx2 = ry2; } v_endif;
    sfpi::vFloat lod = -16.0f;
    v_if (rx2 > 1.0e-18f) { lod = 0.5f * sh_lg2(rx2); } v_endif;
    sfpi::dst_reg[kRegBase + kTmpC] = lod + lod_bias;
}

__attribute__((noinline)) inline void sh_mip_clamp_and_wrap(
    uint32_t d, uint32_t ws, uint32_t wt, float lo_lod, float hi_lod, uint32_t add_bias_d0) {
    if (add_bias_d0 != 0u) {
        sfpi::dst_reg[kRegBase + kTmpC] =
            sfpi::vFloat(sfpi::dst_reg[kRegBase + kTmpC]) + sfpi::vFloat(sfpi::dst_reg[d + 0]);
    }
    sfpi::vFloat lod = sfpi::dst_reg[kRegBase + kTmpC];
    sfpi::vFloat vlo = lo_lod;
    sfpi::vFloat vhi = hi_lod;
    v_if (lod < vlo) { lod = vlo; } v_endif;
    v_if (lod > vhi) { lod = vhi; } v_endif;
    sfpi::dst_reg[kRegBase + kTmpC] = lod;
    sfpi::dst_reg[kRegBase + kTmpA] = sh_tex_wrap_norm(sfpi::dst_reg[kRegBase + kTmpA], ws);
    sfpi::dst_reg[kRegBase + kTmpB] = sh_tex_wrap_norm(sfpi::dst_reg[kRegBase + kTmpB], wt);
}

__attribute__((noinline)) inline void sh_mip_quantize_lod(
    uint32_t d, float max_mip_f, float add_half) {
    sfpi::vFloat lod = sfpi::dst_reg[kRegBase + kTmpC];
    sfpi::vFloat mf = sh_floor(lod + add_half);
    sfpi::vFloat vmax = max_mip_f;
    v_if (mf < 0.0f) { mf = 0.0f; } v_endif;
    v_if (mf > vmax) { mf = vmax; } v_endif;
    sfpi::dst_reg[kRegBase + kTmpC] = lod - mf;
    sfpi::vUInt mu = sfpi::convert<sfpi::vUInt16>(mf, sfpi::RoundMode::Nearest);
    sfpi::dst_reg[d] = mu;
}

__attribute__((noinline)) inline void sh_mip_lerp_ch(uint32_t d_ch, bool sat) {
    sfpi::vFloat c0 = sfpi::dst_reg[kRegBase + kTmpA];
    sfpi::vFloat c1 = sfpi::dst_reg[d_ch];
    sfpi::vFloat f = sfpi::dst_reg[kRegBase + kTmpB];
    sfpi::vFloat r = (c1 - c0) * f + c0;
    sfpi::dst_reg[d_ch] = r;
    if (sat) {
        sfpi::dst_reg[d_ch] = sh_sat(sfpi::dst_reg[d_ch]);
    }
}

// Single-lane raw Dest MMIO read for fast per-vector scalar LOD estimation.
__attribute__((always_inline)) inline uint32_t sh_dest_read_lane(uint32_t idx, uint32_t lane) {
    const volatile uint32_t* dest = reinterpret_cast<const volatile uint32_t*>(0xFFBD8000u);
    const uint32_t base = ((idx & ~1u) << 5) | (idx & 1u);
    const uint32_t r = lane >> 3;
    const uint32_t c = lane & 7u;
    return dest[base + (r << 4) + (c << 1)];
}

__attribute__((noinline)) inline void sh_mip_wrap_uv(uint32_t ws, uint32_t wt) {
    sfpi::dst_reg[kRegBase + kTmpA] = sh_tex_wrap_norm(sfpi::dst_reg[kRegBase + kTmpA], ws);
    sfpi::dst_reg[kRegBase + kTmpB] = sh_tex_wrap_norm(sfpi::dst_reg[kRegBase + kTmpB], wt);
}

__attribute__((noinline)) inline void sh_mip_lerp_ch_scalar(uint32_t d_ch, float frac_val, bool sat) {
    sfpi::vFloat c0 = sfpi::dst_reg[kRegBase + kTmpA];
    sfpi::vFloat c1 = sfpi::dst_reg[d_ch];
    sfpi::vFloat f = frac_val;
    sfpi::vFloat r = (c1 - c0) * f + c0;
    sfpi::dst_reg[d_ch] = r;
    if (sat) {
        sfpi::dst_reg[d_ch] = sh_sat(sfpi::dst_reg[d_ch]);
    }
}

__attribute__((noinline)) inline void sh_mip_lerp_rgb_scalar(uint32_t d, float frac_val, bool sat) {
    sfpi::vFloat f = frac_val;
    {
        sfpi::vFloat c0 = sfpi::dst_reg[kRegBase + kTmpA];
        sfpi::vFloat c1 = sfpi::dst_reg[d + 0];
        sfpi::vFloat r = (c1 - c0) * f + c0;
        if (sat) r = sh_sat(r);
        sfpi::dst_reg[d + 0] = r;
    }
    {
        sfpi::vFloat c0 = sfpi::dst_reg[kRegBase + kTmpB];
        sfpi::vFloat c1 = sfpi::dst_reg[d + 1];
        sfpi::vFloat r = (c1 - c0) * f + c0;
        if (sat) r = sh_sat(r);
        sfpi::dst_reg[d + 1] = r;
    }
    {
        sfpi::vFloat c0 = sfpi::dst_reg[kRegBase + kTmpC];
        sfpi::vFloat c1 = sfpi::dst_reg[d + 2];
        sfpi::vFloat r = (c1 - c0) * f + c0;
        if (sat) r = sh_sat(r);
        sfpi::dst_reg[d + 2] = r;
    }
}

// Fast per-vector uniform-mip sampling (Nearest-mip & Trilinear, TXL / TXB / implicit screen-space dFdx/dFdy).
// A 32-lane SFPU vector covers one 4x8 pixel block, so a single representative-quad LOD + uniform (m0, m1)
// pair avoids 6-8x multi-mip scatter/gather loops and ~30 tensix_sync() stalls while preserving smooth trilinear!
__attribute__((noinline)) inline void sh_tex2d_mip_slow(
    const ShTri& s, uint32_t d, uint32_t sampler, uint32_t tex_mode, bool sat) {
    using namespace ttr::layout;
    using namespace ttr::shader;
    volatile uint32_t* mbx = reinterpret_cast<volatile uint32_t*>(s.tex_mbx);
    const volatile uint32_t* td = mbx + kTexMbxDescs + sampler * kTexDescWords;
    const uint32_t W0 = td[kTdWidth];
    const uint32_t H0 = td[kTdHeight];
    const uint32_t ws = td[kTdWrapS];
    const uint32_t wt = td[kTdWrapT];
    const uint32_t filt_word = td[kTdFilter];
    const uint32_t filt = filt_word & 3u;
    const uint32_t mip_filt = (filt_word >> 2) & 3u;
    const uint32_t max_mip = (filt_word >> 4) & 0xFu;
    const bool is_srgb = (td[kTdFlags] & 4u) != 0u;
    const float lod_bias = sh_u32_to_f32(mbx[kTexMbxLodParams + sampler * 3u + 0u]);
    const float min_lod = sh_u32_to_f32(mbx[kTexMbxLodParams + sampler * 3u + 1u]);
    const float max_lod_s = sh_u32_to_f32(mbx[kTexMbxLodParams + sampler * 3u + 2u]);
    const float lo_lod = min_lod > 0.0f ? min_lod : 0.0f;
    const float max_mip_f = static_cast<float>(max_mip);
    const float hi_lod = max_lod_s < max_mip_f ? max_lod_s : max_mip_f;

    auto read_lane_f = [&](uint32_t row, uint32_t lane) -> float {
        return sh_u32_to_f32(tex_from_dest_raw(sh_dest_read_lane(row + s.vec_idx, lane)));
    };

    // 1. Compute scalar LOD from center quad (lanes 12, 13, 20) — 1 tensix_sync, 7 MMIO reads!
    ckernel::tensix_sync();
    float lod = 0.0f;
    if (tex_mode == 1u) {
        lod = read_lane_f(kRegBase + kTmpC, 12u);
    } else {
        const float u0 = read_lane_f(kRegBase + kTmpA, 12u);
        const float u1 = read_lane_f(kRegBase + kTmpA, 13u);
        const float u2 = read_lane_f(kRegBase + kTmpA, 20u);
        const float v0 = read_lane_f(kRegBase + kTmpB, 12u);
        const float v1 = read_lane_f(kRegBase + kTmpB, 13u);
        const float v2 = read_lane_f(kRegBase + kTmpB, 20u);
        const float fw0 = static_cast<float>(W0);
        const float fh0 = static_cast<float>(H0);
        const float dudx = (u1 - u0) * (0.5f * fw0);
        const float dvdx = (v1 - v0) * (0.5f * fh0);
        const float dudy = (u2 - u0) * fw0;
        const float dvdy = (v2 - v0) * fh0;
        const float rx2 = dudx * dudx + dvdx * dvdx;
        const float ry2 = dudy * dudy + dvdy * dvdy;
        const float r2 = ry2 > rx2 ? ry2 : rx2;
        if (r2 > 1.0e-18f) {
            union { float f; uint32_t u; } ru;
            ru.f = r2;
            const int32_t exp = static_cast<int32_t>((ru.u >> 23) & 0xFFu) - 127;
            const float mant = static_cast<float>(ru.u & 0x007FFFFFu) * (1.0f / 8388608.0f);
            lod = 0.5f * (static_cast<float>(exp) + mant);
        } else {
            lod = -16.0f;
        }
        lod += lod_bias;
        if (tex_mode == 2u) {
            lod += read_lane_f(kRegBase + kTmpC, 12u);
        }
    }
    if (lod < lo_lod) lod = lo_lod;
    if (lod > hi_lod) lod = hi_lod;

    auto get_mip_wh = [&](uint32_t m, uint32_t& lw, uint32_t& lh) {
        const uint32_t packed_wh = mbx[kTexMbxMips + (sampler * kTexMaxMips + m) * 2u + 1u];
        lw = (packed_wh & 0xFFFu) + 1u;
        lh = ((packed_wh >> 12) & 0xFFFu) + 1u;
    };

    sh_mip_wrap_uv(ws, wt);

    // 2. Nearest-mip (or near-integer trilinear LOD): single texture gather, zero scratch copies!
    uint32_t m0 = static_cast<uint32_t>(lod);
    if (m0 > max_mip) m0 = max_mip;
    const float frac = lod - static_cast<float>(m0);
    if (mip_filt == kMipNearest) {
        uint32_t mn = static_cast<uint32_t>(lod + 0.5f);
        if (mn > max_mip) mn = max_mip;
        uint32_t lw = W0, lh = H0;
        get_mip_wh(mn, lw, lh);
        sh_tex_sample_mip_core(s, d, sampler, mn, filt, is_srgb, lw, lh, sat);
        return;
    }
    const uint32_t m1 = m0 < max_mip ? (m0 + 1u) : max_mip;
    if (m1 == m0 || frac < 0.04f) {
        uint32_t lw = W0, lh = H0;
        get_mip_wh(m0, lw, lh);
        sh_tex_sample_mip_core(s, d, sampler, m0, filt, is_srgb, lw, lh, sat);
        return;
    }
    if (frac > 0.96f) {
        uint32_t lw = W0, lh = H0;
        get_mip_wh(m1, lw, lh);
        sh_tex_sample_mip_core(s, d, sampler, m1, filt, is_srgb, lw, lh, sat);
        return;
    }

    // 3. True trilinear (exactly 2 gathers: m0 and m1, blended by scalar frac; sparse-masked Dest MMIO + batched RGB blend).
    uint32_t* uw_buf = reinterpret_cast<uint32_t*>(s.tex_mbx + (kTexMbxUvScratch + 0u) * 4u);
    uint32_t* vw_buf = reinterpret_cast<uint32_t*>(s.tex_mbx + (kTexMbxUvScratch + 32u) * 4u);
    uint32_t* c0_buf = reinterpret_cast<uint32_t*>(s.tex_mbx + (kTexMbxMipScratch + 0u) * 4u);
    ckernel::tensix_sync();
    sh_dest_read_vec32_masked(kRegBase + kTmpA + s.vec_idx, uw_buf, s.active_mask);
    sh_dest_read_vec32_masked(kRegBase + kTmpB + s.vec_idx, vw_buf, s.active_mask);

    uint32_t lw0 = W0, lh0 = H0;
    get_mip_wh(m0, lw0, lh0);
    sh_tex_sample_mip_core(s, d, sampler, m0, filt, is_srgb, lw0, lh0, false);
    ckernel::tensix_sync();
    for (uint32_t ch = 0; ch < 4u; ch++) {
        sh_dest_read_vec32_masked(d + ch + s.vec_idx, c0_buf + ch * 32u, s.active_mask);
    }

    uint32_t lw1 = W0, lh1 = H0;
    get_mip_wh(m1, lw1, lh1);
    sh_dest_write_vec32_masked(kRegBase + kTmpA + s.vec_idx, uw_buf, s.active_mask);
    sh_dest_write_vec32_masked(kRegBase + kTmpB + s.vec_idx, vw_buf, s.active_mask);
    ckernel::tensix_sync();
    sh_tex_sample_mip_core(s, d, sampler, m1, filt, is_srgb, lw1, lh1, false);
    ckernel::tensix_sync();
    sh_dest_write_vec32_masked(kRegBase + kTmpA + s.vec_idx, c0_buf + 0u * 32u, s.active_mask);
    sh_dest_write_vec32_masked(kRegBase + kTmpB + s.vec_idx, c0_buf + 1u * 32u, s.active_mask);
    sh_dest_write_vec32_masked(kRegBase + kTmpC + s.vec_idx, c0_buf + 2u * 32u, s.active_mask);
    ckernel::tensix_sync();
    sh_mip_lerp_rgb_scalar(d, frac, sat);
    ckernel::tensix_sync();
    sh_dest_write_vec32_masked(kRegBase + kTmpA + s.vec_idx, c0_buf + 3u * 32u, s.active_mask);
    ckernel::tensix_sync();
    sh_mip_lerp_ch_scalar(d + 3u, frac, sat);
}

// Software Texture Unit (Workstream 2 + Wave 2B Mipmaps): fast path for non-mipmapped textures
// (zero overhead), full per-pixel Nearest-mip / Trilinear + TXL / TXB / implicit dFdx/dFdy for mipchains.
__attribute__((always_inline)) inline void sh_tex2d(
    const ShTri& s, uint32_t dst_reg_idx, sfpi::vFloat u, sfpi::vFloat v, uint32_t sampler, bool sat, uint32_t tex_mode = 0u) {
    using namespace ttr::layout;
    using namespace ttr::shader;
    const uint32_t d = kRegBase + dst_reg_idx;
    if (s.tex_mbx == 0u || sampler >= kTexMaxSamplers) {
        sfpi::dst_reg[d + 0] = 0.0f;
        sfpi::dst_reg[d + 1] = 0.0f;
        sfpi::dst_reg[d + 2] = 0.0f;
        sfpi::dst_reg[d + 3] = 1.0f;
        return;
    }
    volatile uint32_t* mbx = reinterpret_cast<volatile uint32_t*>(s.tex_mbx);
    const volatile uint32_t* td = mbx + kTexMbxDescs + sampler * kTexDescWords;
    const uint32_t W = td[kTdWidth];
    const uint32_t H = td[kTdHeight];
    if (W == 0u || H == 0u) {
        sfpi::dst_reg[d + 0] = 0.0f;
        sfpi::dst_reg[d + 1] = 0.0f;
        sfpi::dst_reg[d + 2] = 0.0f;
        sfpi::dst_reg[d + 3] = 1.0f;
        return;
    }
    const uint32_t filt_word = td[kTdFilter];
    const uint32_t mip_filt = (filt_word >> 2) & 3u;
    const uint32_t max_mip = (filt_word >> 4) & 0xFu;
    if (tex_mode == 3u) {
        const uint32_t ws = td[kTdWrapS];
        const uint32_t wt = td[kTdWrapT];
        const uint32_t filt = filt_word & 3u;
        const uint32_t cmp_func = (td[kTdFlags] >> 4) & 7u;
        sfpi::dst_reg[kRegBase + kTmpA] = sh_tex_wrap_norm(u, ws);
        sfpi::dst_reg[kRegBase + kTmpB] = sh_tex_wrap_norm(v, wt);
        sh_tex_sample_shadow_core(s, d, sampler, filt, cmp_func, W, H);
        return;
    }
    if (max_mip > 0u && mip_filt != kMipNone) {
        sfpi::dst_reg[kRegBase + kTmpA] = u;
        sfpi::dst_reg[kRegBase + kTmpB] = v;
        sh_tex2d_mip_slow(s, d, sampler, tex_mode, sat);
        return;
    }
    const uint32_t ws = td[kTdWrapS];
    const uint32_t wt = td[kTdWrapT];
    const uint32_t filt = filt_word & 3u;
    const bool is_srgb = (td[kTdFlags] & 4u) != 0u;
    sfpi::dst_reg[kRegBase + kTmpA] = sh_tex_wrap_norm(u, ws);
    sfpi::dst_reg[kRegBase + kTmpB] = sh_tex_wrap_norm(v, wt);
    sh_tex_sample_mip_core(s, d, sampler, 0u, filt, is_srgb, W, H, sat);
}
#else
__attribute__((always_inline)) inline void sh_tex2d(
    const ShTri&, uint32_t dst_reg_idx, sfpi::vFloat, sfpi::vFloat, uint32_t, bool, uint32_t = 0u) {
    const uint32_t d = kRegBase + dst_reg_idx;
    sfpi::dst_reg[d + 0] = 0.0f;
    sfpi::dst_reg[d + 1] = 0.0f;
    sfpi::dst_reg[d + 2] = 0.0f;
    sfpi::dst_reg[d + 3] = 1.0f;
}
#endif

// Operand: register or constant, with the absolute value and negate modifiers.
__attribute__((always_inline)) inline sfpi::vFloat sh_src(uint32_t w, const volatile float* consts) {
    using namespace ttr::shader;
    sfpi::vFloat v;
    const uint32_t idx = w & kSrcIndexMask;
    if (w & kSrcConst) {
        v = consts[idx];
    } else {
        v = sfpi::dst_reg[kRegBase + idx];
    }
    if (w & kSrcAbs) { v = sfpi::abs(v); }
    if (w & kSrcNeg) { v = -v; }
    return v;
}

// Run the program for the current vector on all lanes (results of lanes that are not active are never used); Kill clears the
// active flag. Inlined at its single call site: a call from inside predicated code does not keep the lane predicate.
__attribute__((always_inline)) inline void sh_run(const ShTri& s) {
    using namespace ttr::shader;
    for (uint32_t n = 0; n < s.n_instr; n++) {
        const volatile uint32_t* in = s.code + n * kInstrWords;
        const uint32_t w0 = in[0];
        const uint32_t op = instr_op(w0);
#ifdef RASTER_EXP_SH_DECODE_ONLY   // timing experiment: read the instruction, issue nothing
        if (op == kOpCount) { sfpi::dst_reg[kRegBase] = 0.0f; }
        (void)in[1]; (void)in[2]; (void)in[3];
        continue;
#endif
        // Every case fetches the operands it needs: a fetch is a runtime-indexed load that the RISC-V core assembles and issues
        // (about 8 ns each), and most instructions have one or two sources. (A vector value that is defined on some paths only
        // and used after the join crashes the compiler: d is defined first, a, b and c live inside their case.)
#define SH_A sfpi::vFloat a = sh_src(in[1], s.consts);
#define SH_B sfpi::vFloat b = sh_src(in[2], s.consts);
#define SH_C sfpi::vFloat c = sh_src(in[3], s.consts);
        sfpi::vFloat d = 0.0f;
        switch (op) {
            case kOpMov: { SH_A d = a; break; }
            case kOpAdd: { SH_A SH_B d = a + b; break; }
            case kOpMul: { SH_A SH_B d = a * b; break; }
            case kOpMad: { SH_A SH_B SH_C d = a * b + c; break; }
            case kOpMin: { SH_A SH_B d = a; v_if (b < a) { d = b; } v_endif; break; }
            case kOpMax: { SH_A SH_B d = a; v_if (b > a) { d = b; } v_endif; break; }
            case kOpFrc: { SH_A d = sh_frc_any(a); break; }
            case kOpFlr: { SH_A d = sh_floor_any(a); break; }
            case kOpRcp: { SH_A d = sh_rcp(a); break; }
            case kOpRsq: { SH_A d = sh_rsq(sfpi::abs(a)); break; }
            case kOpSqrt: {
                SH_A
                sfpi::vFloat x = sfpi::abs(a);
                d = x * sh_rsq(x);
                v_if (x == 0.0f) { d = 0.0f; }
                v_endif;
                break;
            }
            case kOpEx2: { SH_A d = sh_ex2(a); break; }
            case kOpLg2: { SH_A d = sh_lg2(a); break; }
            case kOpSin: { SH_A d = sh_sin_folded(sh_reduce(a)); break; }
            case kOpCos: { SH_A d = sh_sin_folded(sh_reduce(a) + 1.57079633f); break; }
            // The SFPU tests the sign bit (and the raw bits for != 0), so a real -0 (a product of a negative number and zero,
            // the negate modifier on +0) would compare as negative or non-zero. Adding +0 turns -0 into +0 (round to nearest)
            // and leaves everything else alone: the compares then agree with IEEE (-0 == +0).
            case kOpSlt: { SH_A SH_B sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x < y) { d = 1.0f; } v_endif; break; }
            case kOpSge: { SH_A SH_B sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x >= y) { d = 1.0f; } v_endif; break; }
            case kOpSeq: { SH_A SH_B sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x == y) { d = 1.0f; } v_endif; break; }
            case kOpSne: { SH_A SH_B sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x != y) { d = 1.0f; } v_endif; break; }
            case kOpCmp: { SH_A SH_B SH_C sfpi::vFloat x = a + 0.0f; d = c; v_if (x < 0.0f) { d = b; } v_endif; break; }
            case kOpSel: { SH_A SH_B SH_C sfpi::vFloat x = a + 0.0f; d = c; v_if (x != 0.0f) { d = b; } v_endif; break; }
            case kOpKill: {
                SH_A
                sfpi::vFloat x = a + 0.0f;
                v_if (x < 0.0f) { sfpi::dst_reg[kRegBase + kKillReg] = -1.0f; }
                v_endif;
                continue;
            }
            case kOpTex: {
                SH_A SH_B
                const uint32_t fl = instr_flags(w0);
                const uint32_t tex_mode = (fl & kFlagTexShadow) ? 3u : (fl & kFlagTexLod) ? 1u : (fl & kFlagTexBias) ? 2u : 0u;
                if (tex_mode != 0u) {
                    sfpi::dst_reg[kRegBase + kTmpC] = sh_src(tex_lod_operand(in[3]), s.consts);
                }
                sh_tex2d(s, instr_dst(w0), a, b, tex_sampler_id(in[3]), (fl & kFlagSat) != 0u, tex_mode);
                continue;
            }
            case kOpDdx:
            case kOpDdy: {
                SH_A
                sfpi::dst_reg[kRegBase + kTmpC] = a;
                sh_deriv_vec(kRegBase + instr_dst(w0), kRegBase + kTmpC, s.vec_idx, op == kOpDdy ? 1u : 0u);
                if (instr_flags(w0) & kFlagSat) {
                    sfpi::dst_reg[kRegBase + instr_dst(w0)] = sh_sat(sfpi::dst_reg[kRegBase + instr_dst(w0)]);
                }
                continue;
            }
            default: break;
        }
#undef SH_A
#undef SH_B
#undef SH_C
        if (instr_flags(w0) & kFlagSat) { d = sh_sat(d); }
#ifndef RASTER_EXP_SH_NOSTORE
        sfpi::dst_reg[kRegBase + instr_dst(w0)] = d;
#else
        if (op == kOpCount) { sfpi::dst_reg[kRegBase + instr_dst(w0)] = d; }
#endif
    }
}

// Paired 2-vector Dest scratch layout (for compiled/JIT shaders with num_regs <= 30 and no Kill):
// vector 0 uses registers [0..29] + kill slot 30, vector 1 uses [31..60] + kill slot 61 (max row 64+61+30=155 < 160).
constexpr uint32_t kPairRegStride = 31;
constexpr uint32_t kPairKill0 = 30;
constexpr uint32_t kPairKill1 = 61;

// Native in-L1 binary JIT helper dispatcher (core/src/tensix/shader_jit.cpp): single PC-relative
// function pointer passed in RV32 register a1 (zero static pointer tables / dynamic relocations).
__attribute__((noinline)) inline void sh_jit_helper_dispatch(
    const ShTri* s, uint32_t op_arg, uint32_t dst_row, uint32_t src_row) {
    switch (op_arg & 0xFFu) {
        case 0u: sfpi::dst_reg[dst_row] = sh_rcp(sfpi::dst_reg[src_row]); break;
        case 1u: {
            sfpi::vFloat x = sfpi::dst_reg[src_row];
            sfpi::dst_reg[dst_row] = sh_rsq(sfpi::abs(x));
            break;
        }
        case 2u: {
            sfpi::vFloat x = sfpi::dst_reg[src_row];
            x = sfpi::abs(x);
            sfpi::vFloat d = x * sh_rsq(x);
            v_if (x == 0.0f) { d = 0.0f; }
            v_endif;
            sfpi::dst_reg[dst_row] = d;
            break;
        }
        case 3u: sfpi::dst_reg[dst_row] = sh_ex2(sfpi::dst_reg[src_row]); break;
        case 4u: sfpi::dst_reg[dst_row] = sh_lg2(sfpi::dst_reg[src_row]); break;
        case 5u: sfpi::dst_reg[dst_row] = sh_sin_folded(sh_reduce(sfpi::dst_reg[src_row])); break;
        case 6u: sfpi::dst_reg[dst_row] = sh_sin_folded(sh_reduce(sfpi::dst_reg[src_row]) + 1.57079633f); break;
        case 7u: {
            sfpi::vFloat u = sfpi::dst_reg[kRegBase + kTmpA];
            sfpi::vFloat v = sfpi::dst_reg[kRegBase + kTmpB];
            const uint32_t samp = (op_arg >> 8) & 0xFFu;
            const uint32_t tex_mode = (op_arg >> 16) & 0x3u;
            sh_tex2d(*s, dst_row, u, v, samp, (op_arg >> 20) != 0u, tex_mode);
            break;
        }
        case 8u: sh_deriv_vec(dst_row, src_row, s->vec_idx, 0u); break;
        case 9u: sh_deriv_vec(dst_row, src_row, s->vec_idx, 1u); break;
        default: break;
    }
}

// Shaders compiled to straight SFPI (core/src/tensix/shader_codegen.cpp): the generated header defines sh_dispatch(),
// sh_has_pair(), and sh_dispatch_x2() for 2-vector lockstep execution. Without it, dispatch native L1 binary JIT
// (core/src/tensix/shader_jit.cpp) when present, falling back to the interpreter otherwise.
#ifdef RASTER_COMPILED_SHADERS
#include "shader_compiled.h"
#else
__attribute__((always_inline)) inline void sh_dispatch(const ShTri& s) {
    if (s.jit_fn != nullptr) {
        s.jit_fn(&s, sh_jit_helper_dispatch);
    } else {
        sh_run(s);
    }
}
__attribute__((always_inline)) inline bool sh_has_pair(uint32_t) { return false; }
__attribute__((always_inline)) inline void sh_dispatch_x2(const ShTri& s) {
    if (s.jit_x2_fn != nullptr) {
        s.jit_x2_fn(&s, sh_jit_helper_dispatch);
    }
}
#endif

// Quantize like core/src/ttraster/frame.cpp (see raster_quantize) and pack R in the low byte.
__attribute__((always_inline)) inline sfpi::vUInt sh_pack(sfpi::vFloat r, sfpi::vFloat g, sfpi::vFloat b, sfpi::vFloat a) {
    sfpi::vUInt qr = raster_quantize(r);
    sfpi::vUInt qg = raster_quantize(g);
    sfpi::vUInt qb = raster_quantize(b);
    sfpi::vUInt qa = raster_quantize(a);
    return qr | (qg << 8) | (qb << 16) | (qa << 24);
}

// Unpack channel ch (0..3) of a packed RGBA8/sRGB8 word to linear [0, 1], as the reference.
__attribute__((always_inline)) inline sfpi::vFloat sh_unpack(sfpi::vUInt packed, uint32_t ch) {
    sfpi::vUInt byte = (packed >> (8 * ch)) & 0xFFu;
    sfpi::vFloat v = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vInt>(byte), sfpi::RoundMode::Nearest) * (1.0f / 255.0f);
#ifdef RASTER_TARGET_SRGB
    if (ch < 3u) return sh_srgb_to_linear(v);
#endif
    return v;
}

__attribute__((always_inline)) inline sfpi::vFloat sh_eval_bf(
    uint32_t factor, sfpi::vFloat sc, sfpi::vFloat dc, uint32_t ch, const ShTri& s) {
    if (factor == 0u) return 0.0f;                                          // Zero
    if (factor == 1u) return 1.0f;                                          // One
    if (factor == 2u) return sc;                                            // SrcColor
    if (factor == 3u) return 1.0f - sc;                                     // InvSrcColor
    if (factor == 4u) return dc;                                            // DstColor
    if (factor == 5u) return 1.0f - dc;                                     // InvDstColor
    if (factor == 6u) return sfpi::dst_reg[kRegBase + kTmpA];               // SrcAlpha
    if (factor == 7u) return 1.0f - sfpi::dst_reg[kRegBase + kTmpA];        // InvSrcAlpha
    if (factor == 8u) return sfpi::dst_reg[kRegBase + kTmpB];               // DstAlpha
    if (factor == 9u) return 1.0f - sfpi::dst_reg[kRegBase + kTmpB];        // InvDstAlpha
    if (factor == 10u) return s.b_const[ch];                                // ConstColor
    if (factor == 11u) return 1.0f - s.b_const[ch];                         // InvConstColor
    if (factor == 12u) return s.b_const[3];                                 // ConstAlpha
    if (factor == 13u) return 1.0f - s.b_const[3];                          // InvConstAlpha
    if (factor == 14u) {                                                    // SrcAlphaSaturate
        if (ch == 3u) return 1.0f;
        sfpi::vFloat a = sfpi::dst_reg[kRegBase + kTmpA];
        sfpi::vFloat b = 1.0f - sfpi::dst_reg[kRegBase + kTmpB];
        v_if (b < a) { a = b; } v_endif;
        return a;
    }
    return 0.0f;
}

#ifdef RASTER_TARGET_RGBA16F
// Full HDR RGBA16F write/blend helper (dispatched outside v_if at CC stack depth 0).
// RG16F lives in Dest slot 1 (rg_row), BA16F lives in Dest slot 7 (ba_row); zero [0, 1] clamping.
__attribute__((noinline)) inline void sh_write_rgba16f(
    const ShTri& s, uint32_t o, uint32_t rg_row, uint32_t ba_row, uint32_t kill_row) {
    sfpi::vFloat active = sfpi::dst_reg[kill_row];
    if (!s.blend) {
        v_if (active >= 0.0f) {
            sfpi::vUInt r16 = sh_f32_to_f16(sfpi::dst_reg[o + 0]);
            sfpi::vUInt g16 = sh_f32_to_f16(sfpi::dst_reg[o + 1]);
            sfpi::dst_reg[rg_row] = r16 | (g16 << 16);
            sfpi::vUInt b16 = sh_f32_to_f16(sfpi::dst_reg[o + 2]);
#ifdef RASTER_VIS_NONNEG_ALPHA
            sfpi::vFloat av = sfpi::vFloat(sfpi::dst_reg[o + 3]) + 0.0f;
            v_if (av < 0.0f) { av = 0.0f; } v_endif;
            sfpi::vUInt a16 = sh_f32_to_f16(av) & 0x7FFFu;
#else
            sfpi::vUInt a16 = sh_f32_to_f16(sfpi::dst_reg[o + 3]);
#endif
            sfpi::dst_reg[ba_row] = b16 | (a16 << 16);
        }
        v_endif;
    } else {
        v_if (active >= 0.0f) {
            sfpi::dst_reg[kRegBase + kTmpA] = sfpi::vFloat(sfpi::dst_reg[o + 3]);
            sfpi::vUInt ba_w = sfpi::vUInt(sfpi::dst_reg[ba_row]);
            sfpi::dst_reg[kRegBase + kTmpB] = sh_f16_to_f32(ba_w >> 16);
            sfpi::vUInt out_pair = 0u;
            for (uint32_t ch = 0; ch < 4; ch++) {
                sfpi::vFloat c = sfpi::dst_reg[o + ch];
                sfpi::vUInt dw = sfpi::vUInt(sfpi::dst_reg[ch < 2u ? rg_row : ba_row]);
                sfpi::vFloat d = sh_f16_to_f32((ch & 1u) ? (dw >> 16) : (dw & 0xFFFFu));
                sfpi::vFloat r = c;
                if (s.blend_mode < 6u) {
                    sfpi::vFloat sa = sfpi::dst_reg[kRegBase + kTmpA];
                    sfpi::vFloat ka = sa * s.ka_sa + s.ka_c;
                    sfpi::vFloat kb = c * s.kb_s + (sa * s.kb_sa + s.kb_c);
                    r = c * ka + d * kb;
                } else {
                    const uint32_t f_s = (ch == 3u) ? s.b_a_src : s.b_rgb_src;
                    const uint32_t f_d = (ch == 3u) ? s.b_a_dst : s.b_rgb_dst;
                    const uint32_t b_o = (ch == 3u) ? s.b_a_op : s.b_rgb_op;
                    if (b_o == 3u) {
                        v_if (d < c) { r = d; } v_endif;
                    } else if (b_o == 4u) {
                        v_if (d > c) { r = d; } v_endif;
                    } else {
                        sfpi::vFloat fs = sh_eval_bf(f_s, c, d, ch, s);
                        sfpi::vFloat fd = sh_eval_bf(f_d, c, d, ch, s);
                        if (b_o == 0u) r = c * fs + d * fd;
                        else if (b_o == 1u) r = c * fs - d * fd;
                        else r = d * fd - c * fs;
                    }
                }
                sfpi::vUInt h16 = sh_f32_to_f16(r);
                if ((ch & 1u) == 0u) {
                    out_pair = h16;
                } else {
                    sfpi::dst_reg[ch < 2u ? rg_row : ba_row] = out_pair | (h16 << 16);
                }
            }
        }
        v_endif;
    }
}
#else
__attribute__((noinline)) inline void sh_blend_general(const ShTri& s, uint32_t o, uint32_t c_row, uint32_t kill_row) {
    sfpi::vFloat active = sfpi::dst_reg[kill_row];
    v_if (active >= 0.0f) {
        sfpi::dst_reg[kRegBase + kTmpA] = sh_sat(sfpi::dst_reg[o + 3]);
        sfpi::dst_reg[kRegBase + kTmpB] = sh_unpack(sfpi::vUInt(sfpi::dst_reg[c_row]), 3);
        sfpi::vUInt acc = 0u;
        for (uint32_t ch = 0; ch < 4; ch++) {
            sfpi::vFloat c = sh_sat(sfpi::dst_reg[o + ch]);
            sfpi::vFloat d = sh_unpack(sfpi::vUInt(sfpi::dst_reg[c_row]), ch);
            const uint32_t f_s = (ch == 3u) ? s.b_a_src : s.b_rgb_src;
            const uint32_t f_d = (ch == 3u) ? s.b_a_dst : s.b_rgb_dst;
            const uint32_t b_o = (ch == 3u) ? s.b_a_op : s.b_rgb_op;
            sfpi::vFloat r = c;
            if (b_o == 3u) {
                v_if (d < c) { r = d; } v_endif;
            } else if (b_o == 4u) {
                v_if (d > c) { r = d; } v_endif;
            } else {
                sfpi::vFloat fs = sh_eval_bf(f_s, c, d, ch, s);
                sfpi::vFloat fd = sh_eval_bf(f_d, c, d, ch, s);
                if (b_o == 0u) r = c * fs + d * fd;
                else if (b_o == 1u) r = c * fs - d * fd;
                else r = d * fd - c * fs;
            }
#ifdef RASTER_TARGET_SRGB
            sfpi::vFloat enc = ch < 3u ? sh_linear_to_srgb(r) : sh_sat(r);
            acc = acc | (raster_quantize(enc) << (8 * ch));
#else
            acc = acc | (raster_quantize(sh_sat(r)) << (8 * ch));
#endif
        }
        sfpi::dst_reg[c_row] = acc;
    }
    v_endif;
}
#endif

// The fragment colour in registers out..out+3, written to the packed colour, blended with it if the triangle blends
// (ttr::blend_channel / BlendDesc, core/src/ttraster/tile.h & frame.h).
// Note: custom blend_mode >= 6 (and all RGBA16F writes) are dispatched outside v_if at CC stack depth 0.
template <uint32_t REG_OFF, uint32_t VEC_OFF, bool BLEND>
__attribute__((always_inline)) inline void sh_write_colour_at(const ShTri& s) {
#if !(RASTER_PLANE_MASK & 1) || defined(RASTER_TARGET_RGBA16F)
    (void)s;
    return;
#else
    const uint32_t o = kRegBase + REG_OFF + s.out_reg;
    if constexpr (!BLEND) {
#ifdef RASTER_TARGET_SRGB
        sfpi::vUInt acc = raster_quantize(sh_linear_to_srgb(sfpi::dst_reg[o + 0]));
        acc = acc | (raster_quantize(sh_linear_to_srgb(sfpi::dst_reg[o + 1])) << 8);
        acc = acc | (raster_quantize(sh_linear_to_srgb(sfpi::dst_reg[o + 2])) << 16);
        acc = acc | (raster_quantize(sfpi::dst_reg[o + 3]) << 24);
        sfpi::dst_reg[kSlotR * kVectors + VEC_OFF] = acc;
#else
        sfpi::vFloat r = sfpi::dst_reg[o], g = sfpi::dst_reg[o + 1], b = sfpi::dst_reg[o + 2], a = sfpi::dst_reg[o + 3];
        sfpi::dst_reg[kSlotR * kVectors + VEC_OFF] = sh_pack(r, g, b, a);
#endif
    } else {
        sfpi::vFloat sa = sh_sat(sfpi::dst_reg[o + 3]);
        sfpi::dst_reg[kRegBase + kTmpA] = sa * s.ka_sa + s.ka_c;
        sfpi::dst_reg[kRegBase + kTmpB] = sa * s.kb_sa + s.kb_c;
        sfpi::vUInt acc = 0u;
#pragma GCC unroll 4
        for (uint32_t ch = 0; ch < 4; ch++) {
            sfpi::vFloat c = sh_sat(sfpi::dst_reg[o + ch]);
            sfpi::vFloat d = sh_unpack(sfpi::vUInt(sfpi::dst_reg[kSlotR * kVectors + VEC_OFF]), ch);
            sfpi::vFloat bb = c * s.kb_s + sfpi::dst_reg[kRegBase + kTmpB];
            sfpi::vFloat r = c * sfpi::dst_reg[kRegBase + kTmpA] + d * bb;
#ifdef RASTER_TARGET_SRGB
            sfpi::vFloat enc = ch < 3u ? sh_linear_to_srgb(r) : sh_sat(r);
            acc = acc | (raster_quantize(enc) << (8 * ch));
#else
            acc = acc | (raster_quantize(sh_sat(r)) << (8 * ch));
#endif
        }
        sfpi::dst_reg[kSlotR * kVectors + VEC_OFF] = acc;
    }
#endif
}

template <bool BLEND>
__attribute__((always_inline)) inline void sh_write_colour(const ShTri& s) { sh_write_colour_at<0, 0, BLEND>(s); }

// Phase 1 of a vector: the active flag. Lanes inside the triangle (edge tests, unless the whole vector is inside) that pass the
// depth test (all 8 OpenGL/Vulkan compare ops: Less, LEqual, Always, Greater, GEqual, Equal, NotEqual, Never) get 0, others -1.
template <uint32_t VEC_OFF, uint32_t KILL_REG>
__attribute__((always_inline)) inline void sh_depth_pass_at(const ShTri& s, sfpi::vFloat dx, sfpi::vFloat dy) {
    if (s.depth_func == 2u) { sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f; return; }
    if (s.depth_func == 7u) { return; }
    sfpi::vFloat z = s.zx * dx + (s.zy * dy + s.zc);
    sfpi::vFloat zo = sfpi::dst_reg[kSlotZ * kVectors + VEC_OFF];
    if (s.depth_func == 0u) {
        v_if (z < zo) { sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f; } v_endif;
    } else if (s.depth_func == 1u) {
        v_if (z <= zo) { sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f; } v_endif;
    } else if (s.depth_func == 3u) {
        v_if (z > zo) { sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f; } v_endif;
    } else if (s.depth_func == 4u) {
        v_if (z >= zo) { sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f; } v_endif;
    } else if (s.depth_func == 5u) {
        sfpi::vFloat a = z + 0.0f, b = zo + 0.0f;
        v_if (a == b) { sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f; } v_endif;
    } else if (s.depth_func == 6u) {
        sfpi::vFloat a = z + 0.0f, b = zo + 0.0f;
        v_if (a != b) { sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f; } v_endif;
    }
}

template <uint32_t VEC_OFF, uint32_t KILL_REG>
__attribute__((always_inline)) inline void sh_active_partial_at(const ShTri& s) {
    sfpi::dst_reg[kRegBase + KILL_REG] = -1.0f;
    sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors + VEC_OFF];
    sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors + VEC_OFF];
    sfpi::vFloat e0 = s.a0 * dx + (s.b0 * dy + s.c0);
    v_if (e0 >= 0.0f) {
        sfpi::vFloat e1 = s.a1 * dx + (s.b1 * dy + s.c1);
        v_if (e1 >= 0.0f) {
            sfpi::vFloat e2 = s.a2 * dx + (s.b2 * dy + s.c2);
            v_if (e2 >= 0.0f) { sh_depth_pass_at<VEC_OFF, KILL_REG>(s, dx, dy); }
            v_endif;
        }
        v_endif;
    }
    v_endif;
}

template <uint32_t VEC_OFF, uint32_t KILL_REG>
__attribute__((always_inline)) inline void sh_active_full_at(const ShTri& s) {
    if (s.depth_func == 2u) {
        sfpi::dst_reg[kRegBase + KILL_REG] = 0.0f;
        return;
    }
    sfpi::dst_reg[kRegBase + KILL_REG] = -1.0f;
    sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors + VEC_OFF];
    sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors + VEC_OFF];
    sh_depth_pass_at<VEC_OFF, KILL_REG>(s, dx, dy);
}

__attribute__((always_inline)) inline void sh_active_partial(const ShTri& s) { sh_active_partial_at<0, kKillReg>(s); }
__attribute__((always_inline)) inline void sh_active_full(const ShTri& s) { sh_active_full_at<0, kKillReg>(s); }

template <uint32_t REG_OFF, uint32_t VEC_OFF>
__attribute__((always_inline)) inline void sh_load_inputs_at(const ShTri& s) {
    sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors + VEC_OFF];
    sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors + VEC_OFF];
    if (s.persp) {
        sfpi::vFloat q = raster_reciprocal(s.wx * dx + (s.wy * dy + s.wc));
        for (uint32_t k = 0; k < s.n_in; k++) {
            const volatile float* p = k < 4 ? s.rec + ttr::layout::kColor + 3 * k : s.rec + 32 + 3 * (k - 4);
            sfpi::dst_reg[kRegBase + REG_OFF + k] = (p[1] * dx + (p[2] * dy + p[0])) * q;
        }
    } else {
        for (uint32_t k = 0; k < s.n_in; k++) {
            const volatile float* p = k < 4 ? s.rec + ttr::layout::kColor + 3 * k : s.rec + 32 + 3 * (k - 4);
            sfpi::dst_reg[kRegBase + REG_OFF + k] = p[1] * dx + (p[2] * dy + p[0]);
        }
    }
    if (s.fc_reg >= 0) {
        const uint32_t f = kRegBase + REG_OFF + static_cast<uint32_t>(s.fc_reg);
        sfpi::dst_reg[f] = dx * 0.0625f + s.cx;
        sfpi::dst_reg[f + 1] = dy * 0.0625f + s.cy;
        sfpi::dst_reg[f + 2] = s.zx * dx + (s.zy * dy + s.zc);
        sfpi::dst_reg[f + 3] = s.wx * dx + (s.wy * dy + s.wc);
    }
}

template <uint32_t REG_OFF, uint32_t VEC_OFF, uint32_t KILL_REG>
__attribute__((always_inline)) inline void sh_commit_at(const ShTri& s) {
    sfpi::vFloat active = sfpi::dst_reg[kRegBase + KILL_REG];
    if (s.depth_write) {
        v_if (active >= 0.0f) {
            sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors + VEC_OFF];
            sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors + VEC_OFF];
            sfpi::dst_reg[kSlotZ * kVectors + VEC_OFF] = s.zx * dx + (s.zy * dy + s.zc);
        }
        v_endif;
    }
    if (!s.no_color_write) {
#if (RASTER_PLANE_MASK & 4) && !defined(RASTER_TARGET_RGBA16F)
        v_if (active >= 0.0f) {
            sfpi::dst_reg[kSlotId * kVectors + VEC_OFF] = s.id;
        }
        v_endif;
#endif
#ifndef RASTER_TARGET_RGBA16F
        if (s.blend_mode < 6u) {
            if (!s.blend) {
                v_if (active >= 0.0f) {
                    sh_write_colour_at<REG_OFF, VEC_OFF, false>(s);
                }
                v_endif;
            } else {
                v_if (active >= 0.0f) {
                    sh_write_colour_at<REG_OFF, VEC_OFF, true>(s);
                }
                v_endif;
            }
        }
#endif
    }
#if (RASTER_PLANE_MASK & 1)
#ifdef RASTER_TARGET_RGBA16F
    if (!s.no_color_write) {
        sh_write_rgba16f(s, kRegBase + REG_OFF + s.out_reg, kSlotR * kVectors + VEC_OFF, kSlotId * kVectors + VEC_OFF, kRegBase + KILL_REG);
    }
#else
    if (!s.no_color_write && s.blend_mode >= 6u) {
        sh_blend_general(s, kRegBase + REG_OFF + s.out_reg, kSlotR * kVectors + VEC_OFF, kRegBase + KILL_REG);
    }
#endif
#endif
}

// 2-vector lockstep shading: evaluates vector pair (v0, v0+1) simultaneously to hide 2-cycle SFPU latency.
__attribute__((always_inline)) inline void sh_shade_pair(const ShTri& s) {
    sh_load_inputs_at<0, 0>(s);
    sh_load_inputs_at<kPairRegStride, 1>(s);
    sh_dispatch_x2(s);
    sh_commit_at<0, 0, kPairKill0>(s);
    sh_commit_at<kPairRegStride, 1, kPairKill1>(s);
}

// Phases 2 and 3: inputs, program, then the writes of the lanes that are still active.
__attribute__((always_inline)) inline void sh_shade(const ShTri& s) {
    using namespace ttr::shader;
    {
        sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors];
        sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors];
        if (s.persp) {
            sfpi::vFloat q = raster_reciprocal(s.wx * dx + (s.wy * dy + s.wc));
            for (uint32_t k = 0; k < s.n_in; k++) {
                const volatile float* p = k < 4 ? s.rec + ttr::layout::kColor + 3 * k : s.rec + 32 + 3 * (k - 4);
                sfpi::dst_reg[kRegBase + k] = (p[1] * dx + (p[2] * dy + p[0])) * q;
            }
        } else {
            for (uint32_t k = 0; k < s.n_in; k++) {
                const volatile float* p = k < 4 ? s.rec + ttr::layout::kColor + 3 * k : s.rec + 32 + 3 * (k - 4);
                sfpi::dst_reg[kRegBase + k] = p[1] * dx + (p[2] * dy + p[0]);
            }
        }
        if (s.fc_reg >= 0) {
            const uint32_t f = kRegBase + static_cast<uint32_t>(s.fc_reg);
            sfpi::dst_reg[f] = dx * 0.0625f + s.cx;
            sfpi::dst_reg[f + 1] = dy * 0.0625f + s.cy;
            sfpi::dst_reg[f + 2] = s.zx * dx + (s.zy * dy + s.zc);
            sfpi::dst_reg[f + 3] = s.wx * dx + (s.wy * dy + s.wc);
        }
    }
#ifdef RASTER_EXP_SH_COMPILED_K
    // Timing experiment (docs/EVALUATION_GL_VULKAN.md): the chain program of ttr_shader_bench written as straight SFPI, with registers and
    // constants known at compile time, the way a shader compiler would emit it, instead of the interpreter. KIND 0: K dependent Mads;
    // KIND 1: K / 2 steps of Mad then Frc. The program's inputs are r0 (u) and r1 (v), its colour is r2..r5 (ttr_shader_bench make_chain).
    {
        sfpi::vFloat in1 = sfpi::dst_reg[kRegBase + 1];
        sfpi::vFloat acc = sfpi::dst_reg[kRegBase + 0];
#if RASTER_EXP_SH_COMPILED_KIND == 1
#pragma GCC unroll 64
        for (uint32_t i = 0; i < RASTER_EXP_SH_COMPILED_K / 2; i++) {
            acc = acc * 1.37f + in1;
            acc = acc - sh_floor_any(acc);
        }
#else
#pragma GCC unroll 128
        for (uint32_t i = 0; i < RASTER_EXP_SH_COMPILED_K; i++) { acc = acc * 0.9f + in1; }
#endif
        sfpi::dst_reg[kRegBase + 2] = sh_sat(acc);
        sfpi::dst_reg[kRegBase + 3] = in1;
        sfpi::dst_reg[kRegBase + 4] = 0.2f;
        sfpi::dst_reg[kRegBase + 5] = 1.0f;
    }
#else
    sh_dispatch(s);
#endif
    sfpi::vFloat active = sfpi::dst_reg[kRegBase + kKillReg];
    if (s.depth_write) {
        v_if (active >= 0.0f) {
            sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors];
            sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors];
            sfpi::dst_reg[kSlotZ * kVectors] = s.zx * dx + (s.zy * dy + s.zc);
        }
        v_endif;
    }
    if (!s.no_color_write) {
#if (RASTER_PLANE_MASK & 4) && !defined(RASTER_TARGET_RGBA16F)
        v_if (active >= 0.0f) {
            sfpi::dst_reg[kSlotId * kVectors] = s.id;
        }
        v_endif;
#endif
#ifndef RASTER_TARGET_RGBA16F
        if (s.blend_mode < 6u) {
            if (!s.blend) {
                v_if (active >= 0.0f) {
                    sh_write_colour<false>(s);
                }
                v_endif;
            } else {
                v_if (active >= 0.0f) {
                    sh_write_colour<true>(s);
                }
                v_endif;
            }
        }
#endif
    }
#if (RASTER_PLANE_MASK & 1)
#ifdef RASTER_TARGET_RGBA16F
    if (!s.no_color_write) {
        sh_write_rgba16f(s, kRegBase + s.out_reg, kSlotR * kVectors, kSlotId * kVectors, kRegBase + kKillReg);
    }
#else
    if (!s.no_color_write && s.blend_mode >= 6u) {
        sh_blend_general(s, kRegBase + s.out_reg, kSlotR * kVectors, kRegBase + kKillReg);
    }
#endif
#endif
}

// Pass 1 of the in-L1 Visibility Buffer (TBDR): resolve edge + depth tests only for an opaque,
// non-blended, non-discard record, writing negative tag (-float(r + 1)) into kSlotId (Dest slot 7)
// when color_write is enabled, and updating kSlotZ when depth_write is enabled.
// Depth-only pre-pass records (no_color_write != 0) update kSlotZ only without overwriting kSlotId.
__attribute__((always_inline)) inline void sh_vis_depth(
    uint32_t depth_func, uint32_t depth_write, uint32_t no_color_write, float zc, float zx, float zy, float vis_tag,
    sfpi::vFloat dx, sfpi::vFloat dy) {
    if (depth_func == 7u) return;  // Never
    if (depth_func == 2u) {        // Always
        if (depth_write) { sfpi::dst_reg[kSlotZ * kVectors] = zx * dx + (zy * dy + zc); }
        if (!no_color_write) { sfpi::dst_reg[kSlotId * kVectors] = vis_tag; }
        return;
    }
    sfpi::vFloat z = zx * dx + (zy * dy + zc);
    sfpi::vFloat zo = sfpi::dst_reg[kSlotZ * kVectors];
#define VIS_WRITE_HIT()                                                  \
    if (depth_write) { sfpi::dst_reg[kSlotZ * kVectors] = z; }           \
    if (!no_color_write) { sfpi::dst_reg[kSlotId * kVectors] = vis_tag; }
    if (depth_func == 0u) {
        v_if (z < zo) { VIS_WRITE_HIT() } v_endif;
    } else if (depth_func == 1u) {
        v_if (z <= zo) { VIS_WRITE_HIT() } v_endif;
    } else if (depth_func == 3u) {
        v_if (z > zo) { VIS_WRITE_HIT() } v_endif;
    } else if (depth_func == 4u) {
        v_if (z >= zo) { VIS_WRITE_HIT() } v_endif;
    } else if (depth_func == 5u) {
        sfpi::vFloat a = z + 0.0f, b = zo + 0.0f;
        v_if (a == b) { VIS_WRITE_HIT() } v_endif;
    } else if (depth_func == 6u) {
        sfpi::vFloat a = z + 0.0f, b = zo + 0.0f;
        v_if (a != b) { VIS_WRITE_HIT() } v_endif;
    }
#undef VIS_WRITE_HIT
}

__attribute__((always_inline)) inline void sh_dst_skip_8() {
    sfpi::dst_reg += 3;
    sfpi::dst_reg += 3;
    sfpi::dst_reg += 2;
}

__attribute__((always_inline)) inline void sh_dst_skip_16() {
    sh_dst_skip_8();
    sh_dst_skip_8();
}

inline void raster_vis_shader(const volatile float* rec, float vis_tag) {
    using namespace ttr::layout;
    const volatile uint32_t* u = reinterpret_cast<const volatile uint32_t*>(rec);
    const uint32_t flags = u[kFlags];
    const uint32_t depth_func = (flags >> kDepthFuncShift) & 7u;
    const uint32_t depth_write = (flags & kFlagDepthWrite) != 0u;
    const uint32_t no_color_write = (flags & kFlagNoColorWrite) != 0u;
    if (depth_func == 7u || (!depth_write && no_color_write)) return;
    const float a0 = rec[0], b0 = rec[1], c0 = rec[2];
    const float a1 = rec[3], b1 = rec[4], c1 = rec[5];
    const float a2 = rec[6], b2 = rec[7], c2 = rec[8];
    const float zc = rec[9], zx = rec[10], zy = rec[11];
    const volatile uint32_t* classes = u + kVecClass;
    for (uint32_t half = 0; half < 2; half++) {
        const uint32_t hbits = classes[half];
        if (hbits == 0u) {
            sh_dst_skip_16();
            continue;
        }
        for (uint32_t face = 0; face < 2; face++) {
            uint32_t fbits = (hbits >> (face * 16u)) & 0xFFFFu;
            if (fbits == 0u) {
                sh_dst_skip_8();
                continue;
            }
            for (uint32_t p = 0; p < 4; p++) {
                uint32_t pbits = fbits & 0xFu;
                fbits >>= 4;
                if (pbits == 0u) {
                    sfpi::dst_reg += 2;
                    continue;
                }
                for (uint32_t lane = 0; lane < 2; lane++) {
                    const uint32_t cls = pbits & 3u;
                    pbits >>= 2;
                    if (cls == 2u) {
                        if (depth_func == 2u && !depth_write) {
                            if (!no_color_write) { sfpi::dst_reg[kSlotId * kVectors] = vis_tag; }
                        } else {
                            sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors];
                            sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors];
                            sh_vis_depth(depth_func, depth_write, no_color_write, zc, zx, zy, vis_tag, dx, dy);
                        }
                    } else if (cls == 1u) {
                        sfpi::vFloat dx = sfpi::dst_reg[kSlotDx * kVectors];
                        sfpi::vFloat dy = sfpi::dst_reg[kSlotDy * kVectors];
                        sfpi::vFloat e0 = a0 * dx + (b0 * dy + c0);
                        v_if (e0 >= 0.0f) {
                            sfpi::vFloat e1 = a1 * dx + (b1 * dy + c1);
                            v_if (e1 >= 0.0f) {
                                sfpi::vFloat e2 = a2 * dx + (b2 * dy + c2);
                                v_if (e2 >= 0.0f) {
                                    sh_vis_depth(depth_func, depth_write, no_color_write, zc, zx, zy, vis_tag, dx, dy);
                                }
                                v_endif;
                            }
                            v_endif;
                        }
                        v_endif;
                    }
                    sfpi::dst_reg++;
                }
            }
        }
    }
}

// Entry point for the SFPU call macro: one triangle record of a shader frame.
// When vis_mask == 0: standard forward shading using record vector classes.
// When vis_mask != 0: Visibility Buffer Pass 2 — shade only vectors in vis_mask where kSlotId == vis_tag
// (depth was already resolved in Pass 1). Keeps a single sh_shade() call site so compiled shader code is not duplicated.
inline void raster_triangle_shader(
    const volatile float* rec, const volatile uint32_t* table, float cx, float cy, uint32_t vis_mask = 0u, float vis_tag = 0.0f,
    uint32_t tex_mbx = 0u) {
    ShTri s;
    load_shader_tri(s, rec, table, cx, cy);
    if (s.depth_func == 7u || (s.no_color_write && !s.depth_write)) return;
    s.tex_mbx = tex_mbx;
    s.active_mask = 0xFFFFFFFFu;
    if (vis_mask != 0u) {
        s.depth_write = 0u;  // depth already written in Visibility Pass 1
    }
    const bool use_pair = sh_has_pair(s.prog) || (s.jit_x2_fn != nullptr);
    const volatile uint32_t* classes = reinterpret_cast<const volatile uint32_t*>(rec) + ttr::layout::kVecClass;
    for (uint32_t half = 0; half < 2; half++) {
        const uint32_t hbits = classes[half];
        const uint32_t hvm = (vis_mask >> (half * 16u)) & 0xFFFFu;
        if ((vis_mask != 0u && hvm == 0u) || (vis_mask == 0u && hbits == 0u)) {
            sh_dst_skip_16();
            continue;
        }
        for (uint32_t face = 0; face < 2; face++) {
            uint32_t bits = (hbits >> (face * 16u)) & 0xFFFFu;
            uint32_t vm = (hvm >> (face * 8u)) & 0xFFu;
            if ((vis_mask != 0u && vm == 0u) || (vis_mask == 0u && bits == 0u)) {
                sh_dst_skip_8();
                continue;
            }
            for (uint32_t fp = 0; fp < 4; fp++) {
                const uint32_t p = face * 4u + fp;
                const uint32_t cls0 = bits & 3u;
                const uint32_t cls1 = (bits >> 2) & 3u;
                bits >>= 4;
                const uint32_t vm0 = vm & 1u;
                const uint32_t vm1 = (vm >> 1) & 1u;
                vm >>= 2;
                const bool active0 = vis_mask != 0u ? (vm0 != 0u) : (cls0 != 0u);
                const bool active1 = vis_mask != 0u ? (vm1 != 0u) : (cls1 != 0u);
                if (!active0 && !active1) {
                    sfpi::dst_reg += 2;
                    continue;
                }
                if (use_pair && active0 && active1) {
                    s.vec_idx = half * 16u + p * 2u;
                    if (vis_mask != 0u) {
                        sfpi::dst_reg[kRegBase + kPairKill0] = -1.0f;
                        sfpi::vFloat c0 = sfpi::dst_reg[kSlotId * kVectors + 0];
                        v_if (c0 == vis_tag) { sfpi::dst_reg[kRegBase + kPairKill0] = 0.0f; }
                        v_endif;
                        sfpi::dst_reg[kRegBase + kPairKill1] = -1.0f;
                        sfpi::vFloat c1 = sfpi::dst_reg[kSlotId * kVectors + 1];
                        v_if (c1 == vis_tag) { sfpi::dst_reg[kRegBase + kPairKill1] = 0.0f; }
                        v_endif;
                    } else {
                        if (cls0 == 1u) sh_active_partial_at<0, kPairKill0>(s);
                        else sh_active_full_at<0, kPairKill0>(s);
                        if (cls1 == 1u) sh_active_partial_at<1, kPairKill1>(s);
                        else sh_active_full_at<1, kPairKill1>(s);
                    }
                    sh_shade_pair(s);
                    sfpi::dst_reg += 2;
                    continue;
                }
                const uint32_t cls_arr[2] = {cls0, cls1};
                const bool act_arr[2] = {active0, active1};
                for (uint32_t lane = 0; lane < 2; lane++) {
                    if (act_arr[lane]) {
                        s.vec_idx = half * 16u + p * 2u + lane;
                        s.active_mask = 0xFFFFFFFFu;
                        if (vis_mask != 0u) {
                            sfpi::dst_reg[kRegBase + kKillReg] = -1.0f;
                            sfpi::vFloat cur = sfpi::dst_reg[kSlotId * kVectors];
                            v_if (cur == vis_tag) { sfpi::dst_reg[kRegBase + kKillReg] = 0.0f; }
                            v_endif;
                        } else if (cls_arr[lane] == 1u) {
                            sh_active_partial(s);
                        } else {
                            sh_active_full(s);
                        }
#ifdef RASTER_TEXTURES
                        // Build 32-bit active lane mask from kKillReg sign bits: skips completely-occluded Pass 3
                        // vectors AND stops NCRISC writer.cpp from gathering GDDR6 texels for dead/extrapolated pixels!
                        if (vis_mask != 0u || cls_arr[lane] == 1u || s.depth_func != 2u) {
                            uint32_t kbuf[32];
                            ckernel::tensix_sync();
                            sh_dest_read_vec32(kRegBase + kKillReg + s.vec_idx, kbuf);
                            uint32_t am = 0u;
                            for (uint32_t bi = 0; bi < 32u; bi++) {
                                if ((kbuf[bi] & 0x80000000u) == 0u) am |= (1u << bi);
                            }
                            if (am == 0u) {
                                sfpi::dst_reg++;
                                continue;
                            }
                            s.active_mask = am;
                        }
#endif
                        sh_shade(s);   // the only single-vector call site
                    }
                    sfpi::dst_reg++;
                }
            }
        }
    }
}

}  // namespace ckernel::sfpu
