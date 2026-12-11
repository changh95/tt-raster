// SPDX-License-Identifier: Apache-2.0
//
// Spike F2 kernel: redesigned Blackhole software texture unit benchmark.
// Fixes all seven anti-patterns of Spike F:
//   1. Enables Baby RISC-V L0 data cache (set_l1_data_cache<true>()) for 2-cycle hits.
//   2. Uses non-volatile read-only texture pointers + unrolled loops (no store-queue RAW drains).
//   3. Stores textures in 32x32 (4 KiB) macro-tiles with 2x2 Morton micro-blocks (16 B = 1 L0 line).
//   4. Runs BOTH data-movement cores concurrently (BRISC on NoC 0 + NCRISC on NoC 1), splitting
//      pixels 50/50 and doubling both RISC-V issue and GDDR6/NoC bandwidth.
//   5. Uses a 512 KiB/core-side (= 1.0 MiB/core = 120 MiB chip-wide) L1 software texture cache
//      with a direct-mapped tag directory in 2-cycle private local RAM (stack at 0xFFB0_0000).
//   6. Uses 16-byte coalesced {c00, c10, c01, c11} writes for the SFPU gather path (1 cyc/store).
//   7. Walks 32x32 screen tiles with a non-axis-aligned 1:1 affine UV Jacobian (realistic 3D).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "risc_common.h"

constexpr uint32_t kMode = get_compile_time_arg_val(0);      // 0: L1 resident (256x256), 1: DRAM 2048x2048 w/ L1 cache
constexpr uint32_t kOp = get_compile_time_arg_val(1);        // 0: nearest, 1: bilinear lerp8, 2: bilinear 16B gather
constexpr uint32_t kRole = get_compile_time_arg_val(2);      // 0: BRISC (NoC 0), 1: NCRISC (NoC 1)
constexpr uint32_t kCacheSlots = get_compile_time_arg_val(3);// power-of-2 4 KiB slots per DM core (e.g. 128 = 512 KiB/core -> 1 MiB/Tensix)

static inline uint64_t wall_clock() {
    volatile tt_reg_ptr uint32_t* lo = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    volatile tt_reg_ptr uint32_t* hi = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    uint32_t h = hi[0], l = lo[0];
    if (hi[0] != h) {
        h = hi[0];
        l = lo[0];
    }
    return (static_cast<uint64_t>(h) << 32) | l;
}

static inline __attribute__((always_inline)) uint32_t swiz32(uint32_t tx, uint32_t ty) {
    return ((ty & 30u) << 5) | ((tx & 30u) << 1) | ((ty & 1u) << 1) | (tx & 1u);
}

static inline __attribute__((always_inline)) uint32_t lerp8(uint32_t a, uint32_t b, uint32_t f) {
    const uint32_t inv = 256u - f;
    const uint32_t rb = (((a & 0x00FF00FFu) * inv + (b & 0x00FF00FFu) * f) >> 8) & 0x00FF00FFu;
    const uint32_t ga = (((a >> 8) & 0x00FF00FFu) * inv + ((b >> 8) & 0x00FF00FFu) * f) & 0xFF00FF00u;
    return rb | ga;
}

void kernel_main() {
    const uint32_t n_tiles = get_arg_val<uint32_t>(0);  // number of 32x32 screen tiles handled by THIS DM core
    const uint32_t u0_base = get_arg_val<uint32_t>(1);
    const uint32_t v0_base = get_arg_val<uint32_t>(2);
    const uint32_t dudx = get_arg_val<uint32_t>(3);     // 16.16 fixed-point affine Jacobian
    const uint32_t dvdx = get_arg_val<uint32_t>(4);
    const uint32_t dudy = get_arg_val<uint32_t>(5);
    const uint32_t dvdy = get_arg_val<uint32_t>(6);
    const uint32_t out_addr = get_arg_val<uint32_t>(7);
    const uint32_t tex_addr = get_arg_val<uint32_t>(8);
    const uint32_t out_page = get_arg_val<uint32_t>(9);

    constexpr auto out_args = TensorAccessorArgs<4>();
    const auto out = TensorAccessor(out_args, out_addr);
    constexpr auto tex_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto tex = TensorAccessor(tex_args, tex_addr);

    // CB 0: L1 texture (mode 0, 256 KiB = 256x256 in 2x2 Morton) or BRISC L1 cache (mode 1, 512 KiB)
    // CB 1: NCRISC L1 cache (mode 1, 512 KiB)
    // CB 2: BRISC 8 KiB coalesced gather output ring
    // CB 3: NCRISC 8 KiB coalesced gather output ring
    // CB 4: BRISC 64 B result record; CB 5: NCRISC 64 B result record
    const uint32_t cache_base = (kMode == 0) ? get_write_ptr(0) : get_write_ptr(kRole == 0 ? 0 : 1);
    uint32_t* ring = reinterpret_cast<uint32_t*>(get_write_ptr(kRole == 0 ? 2 : 3));

    if constexpr (kMode == 0) {
        if constexpr (kRole == 0) {
            cb_reserve_back(0, 1);
            volatile tt_l1_ptr uint32_t* tinit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cache_base);
            for (uint32_t i = 0; i < 65536u; i++) tinit[i] = (i + 1u) * 2654435761u;
            cb_push_back(0, 1);
        } else {
            cb_wait_front(0, 1);
        }
    }

    // Direct-mapped cache tag directory + Morton swizzle LUTs in 2-cycle private local RAM (0xFFB0_0000 stack!).
    constexpr uint32_t kSlotMask = (kCacheSlots > 0) ? (kCacheSlots - 1u) : 0u;
    uint32_t tags[kCacheSlots > 0 ? kCacheSlots : 1];
    for (uint32_t i = 0; i < (kCacheSlots > 0 ? kCacheSlots : 1); i++) tags[i] = 0xFFFFFFFFu;
    uint16_t rx32[32], ry32[32];
    for (uint32_t i = 0; i < 32u; i++) {
        rx32[i] = static_cast<uint16_t>(((i & 30u) << 1) | (i & 1u));
        ry32[i] = static_cast<uint16_t>(((i & 30u) << 5) | ((i & 1u) << 1));
    }

    uint32_t misses = 0;
    uint32_t acc = 0;

    // Enable Blackhole Baby RISC-V 64-byte L0 data cache (2-cycle hits vs >=8-cycle uncached L1 loads).
    set_l1_data_cache<true>();

    const uint64_t t0 = wall_clock();

    if constexpr (kMode == 0) {
        // 256x256 RGBA8 resident in L1, 2x2 Morton micro-swizzled (8x8 macro tiles of 32x32 or flat 2x2 Morton).
        // Flat 2x2 Morton over 256x256: block index = ((y>>1)<<7) | (x>>1), word = (block<<2) | ((y&1)<<1) | (x&1).
        const uint32_t* __restrict__ l1_tex = reinterpret_cast<const uint32_t*>(cache_base);
        for (uint32_t tile = 0; tile < n_tiles; tile++) {
            const uint32_t tx_off = (tile & 15u) << 5;
            const uint32_t ty_off = (tile >> 4) << 5;
            uint32_t u_row = u0_base + tx_off * dudx + ty_off * dudy;
            uint32_t v_row = v0_base + tx_off * dvdx + ty_off * dvdy;
            for (uint32_t py = 0; py < 32u; py++) {
                uint32_t u = u_row;
                uint32_t v = v_row;
                u_row += dudy;
                v_row += dvdy;
                uint32_t* __restrict__ o = ring + ((py & 3u) << 7);  // 32 pixels * 4 words = 128 words/row
                for (uint32_t px = 0; px < 32u; px++) {
                    const uint32_t x = (u >> 16) & 255u;
                    const uint32_t y = (v >> 16) & 255u;
                    if constexpr (kOp == 0) {
                        const uint32_t idx = ((y & 254u) << 8) | ((x & 254u) << 1) | ((y & 1u) << 1) | (x & 1u);
                        acc += l1_tex[idx];
                    } else {
                        const uint32_t fx = (u >> 8) & 255u;
                        const uint32_t fy = (v >> 8) & 255u;
                        uint32_t c00, c10, c01, c11;
                        if (((x | y) & 1u) == 0u) {
                            // Exact 2x2 Morton quad: all 4 taps live in one 16-byte L0 cache line!
                            const uint32_t base = ((y & 254u) << 8) | ((x & 254u) << 1);
                            c00 = l1_tex[base + 0];
                            c10 = l1_tex[base + 1];
                            c01 = l1_tex[base + 2];
                            c11 = l1_tex[base + 3];
                        } else {
                            const uint32_t x1 = (x + 1u) & 255u;
                            const uint32_t y1 = (y + 1u) & 255u;
                            const uint32_t yr0 = (y & 254u) << 8, yb0 = (y & 1u) << 1;
                            const uint32_t yr1 = (y1 & 254u) << 8, yb1 = (y1 & 1u) << 1;
                            const uint32_t xr0 = (x & 254u) << 1, xb0 = x & 1u;
                            const uint32_t xr1 = (x1 & 254u) << 1, xb1 = x1 & 1u;
                            c00 = l1_tex[yr0 | xr0 | yb0 | xb0];
                            c10 = l1_tex[yr0 | xr1 | yb0 | xb1];
                            c01 = l1_tex[yr1 | xr0 | yb1 | xb0];
                            c11 = l1_tex[yr1 | xr1 | yb1 | xb1];
                        }
                        if constexpr (kOp == 1) {
                            acc += lerp8(lerp8(c00, c10, fx), lerp8(c01, c11, fx), fy);
                        } else {
                            // 16-byte coalesced store (4 contiguous words = 1 cyc/store!).
                            o[0] = c00;
                            o[1] = c10;
                            o[2] = c01;
                            o[3] = c11;
                            o += 4;
                        }
                    }
                    u += dudx;
                    v += dvdx;
                }
                if constexpr (kOp == 2) acc += o[-4];
            }
        }
    } else {
        // Mode 1: 2048x2048 RGBA8 (16 MiB) in GDDR6 as 64x64 = 4,096 macro-tiles of 32x32 (4 KiB),
        // each micro-swizzled in 2x2 Morton blocks. Cached in kCacheSlots x 4 KiB L1 slots per DM core.
        constexpr uint32_t kMask = 2047u;
        constexpr uint32_t kTileShift = 5u;   // 32x32 macro-tile
        constexpr uint32_t kTilesPerRow = 64u;

        auto fetch_tile = [&](uint32_t tile_id) -> const uint32_t* {
            const uint32_t slot = (tile_id ^ (tile_id >> 6)) & kSlotMask;
            const uint32_t dst = cache_base + (slot << 12);
            if (__builtin_expect(tags[slot] != tile_id, 0)) {
                noc_async_read(tex.get_noc_addr(tile_id), dst, 4096);
                noc_async_read_barrier();
                invalidate_l1_cache();
                tags[slot] = tile_id;
                misses++;
            }
            return reinterpret_cast<const uint32_t*>(dst);
        };

        for (uint32_t tile = 0; tile < n_tiles; tile++) {
            // Walk 32x32 screen tiles over a realistic 1080p-like grid with slight perspective/rotation Jacobian.
            const uint32_t stx = tile & 31u;
            const uint32_t sty = tile >> 5;
            uint32_t u_row = u0_base + (stx << 5) * dudx + (sty << 5) * dudy;
            uint32_t v_row = v0_base + (stx << 5) * dvdx + (sty << 5) * dvdy;

            // Keep last accessed tile cached in register to avoid even the 2-cycle tag lookup on sequential pixels!
            uint32_t cur_tid = 0xFFFFFFFFu;
            const uint32_t* __restrict__ cur_ptr = nullptr;

            for (uint32_t py = 0; py < 32u; py++) {
                uint32_t u = u_row;
                uint32_t v = v_row;
                u_row += dudy;
                v_row += dvdy;
                uint32_t* __restrict__ o = ring + ((py & 3u) << 7);
                for (uint32_t px = 0; px < 32u; px++) {
                    const uint32_t x = (u >> 16) & kMask;
                    const uint32_t y = (v >> 16) & kMask;
                    const uint32_t bx = x >> kTileShift;
                    const uint32_t by = y >> kTileShift;
                    const uint32_t tid = (by << 6) | bx;
                    if (__builtin_expect(tid != cur_tid, 0)) {
                        cur_ptr = fetch_tile(tid);
                        cur_tid = tid;
                    }
                    const uint32_t lx = x & 31u;
                    const uint32_t ly = y & 31u;
                    if constexpr (kOp == 0) {
                        acc += cur_ptr[swiz32(lx, ly)];
                    } else {
                        const uint32_t fx = (u >> 8) & 255u;
                        const uint32_t fy = (v >> 8) & 255u;
                        uint32_t c00, c10, c01, c11;
                        if (__builtin_expect(lx < 31u && ly < 31u, 1)) {
                            // 93.85% fast path: all 4 bilinear taps inside cur_ptr via 2-cycle local-RAM Morton LUTs.
                            const uint32_t x0 = rx32[lx], x1 = rx32[lx + 1u];
                            const uint32_t y0 = ry32[ly], y1 = ry32[ly + 1u];
                            c00 = cur_ptr[y0 | x0];
                            c10 = cur_ptr[y0 | x1];
                            c01 = cur_ptr[y1 | x0];
                            c11 = cur_ptr[y1 | x1];
                        } else {
                            // 6.15% tile-boundary path: fetch neighbor tile(s) from L1 cache.
                            const uint32_t x1 = (x + 1u) & kMask;
                            const uint32_t y1 = (y + 1u) & kMask;
                            const uint32_t bx1 = x1 >> kTileShift;
                            const uint32_t by1 = y1 >> kTileShift;
                            const uint32_t* p10 = (bx1 == bx) ? cur_ptr : fetch_tile((by << 6) | bx1);
                            const uint32_t* p01 = (by1 == by) ? cur_ptr : fetch_tile((by1 << 6) | bx);
                            const uint32_t* p11 = (bx1 == bx && by1 == by) ? cur_ptr
                                                : (by1 == by) ? p10
                                                : (bx1 == bx) ? p01
                                                              : fetch_tile((by1 << 6) | bx1);
                            // Re-check cur_ptr in case an eviction collided on the same slot (rare).
                            const uint32_t* p00 = (tags[(tid ^ (tid >> 6)) & kSlotMask] == tid) ? cur_ptr : fetch_tile(tid);
                            c00 = p00[swiz32(lx, ly)];
                            c10 = p10[swiz32(x1 & 31u, ly)];
                            c01 = p01[swiz32(lx, y1 & 31u)];
                            c11 = p11[swiz32(x1 & 31u, y1 & 31u)];
                            cur_tid = 0xFFFFFFFFu;
                        }
                        if constexpr (kOp == 1) {
                            acc += lerp8(lerp8(c00, c10, fx), lerp8(c01, c11, fx), fy);
                        } else {
                            o[0] = c00;
                            o[1] = c10;
                            o[2] = c01;
                            o[3] = c11;
                            o += 4;
                        }
                    }
                    u += dudx;
                    v += dvdx;
                }
                if constexpr (kOp == 2) acc += o[-4];
            }
        }
    }

    const uint64_t t1 = wall_clock();
    set_l1_data_cache<false>();

    const uint32_t rec = get_write_ptr(kRole == 0 ? 4 : 5);
    volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec);
    r[0] = static_cast<uint32_t>(t1 - t0);
    r[1] = n_tiles * 1024u;
    r[2] = acc;
    r[3] = misses;
    for (uint32_t i = 4; i < 16; i++) r[i] = 0;
    noc_async_write(rec, out.get_noc_addr(out_page), 64);
    noc_async_write_barrier();
}
