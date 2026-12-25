// SPDX-License-Identifier: Apache-2.0
//
// Writes the output planes of every tile block to DRAM: block k of this core, plane p goes to
// page (first_block + k) * (number of planes) + rank of the plane among those in RASTER_PLANE_MASK. The
// planes come from CBs c_16 (colour), c_17 (depth), c_18 (id), c_19 (G), c_20 (B).
// Runtime args: DRAM buffer address, first block, number of blocks [, texture DRAM buffer address].
//
// When RASTER_TEXTURES is defined, NCRISC also acts as the core's L0-cached Software Texture Unit
// (Spike F2 engine: 512 KiB/core L1 cache in c_4 = 60 MiB chip-wide, 2-cycle private local-RAM tags
// and 2x2 Morton LUTs, serving 32-lane nearest/bilinear gather requests from TRISC1 via c_5 mailbox
// while the tile is being shaded).

#include <cstdint>

#include "raster_layout.h"
#ifdef RASTER_TEXTURES
#include "risc_common.h"
#endif

#ifdef RASTER_TEXTURES
namespace {

struct TexDescLocal {
    uint32_t base_page;
    int32_t width;
    int32_t height;
    uint32_t tiles_x;
    uint32_t wrap_s;
    uint32_t wrap_t;
    uint32_t filter;
};

static inline __attribute__((always_inline)) int32_t wrap_idx(int32_t i, int32_t n, uint32_t wrap) {
    if (n <= 1) return 0;
    if (wrap == 0u) {  // Repeat
        if (i < 0) return n - 1;
        if (i >= n) return i - n;
        return i;
    }
    return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

}  // namespace
#endif

void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first_block = get_arg_val<uint32_t>(1);
    const uint32_t n_blocks = get_arg_val<uint32_t>(2);
    if (n_blocks == 0) {
        return;
    }

    constexpr uint32_t kMask = RASTER_PLANE_MASK;
    constexpr uint32_t cb_plane[5] = {tt::CBIndex::c_16, tt::CBIndex::c_17, tt::CBIndex::c_18, tt::CBIndex::c_19, tt::CBIndex::c_20};
    constexpr uint32_t kPlanes = __builtin_popcount(kMask);
    constexpr auto args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(args, addr);

#ifdef RASTER_TEXTURES
    using namespace ttr::layout;
    const uint32_t tex_addr = get_arg_val<uint32_t>(3);
    constexpr auto tex_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto tex = TensorAccessor(tex_args, tex_addr);

    constexpr uint32_t cb_tex_cache = tt::CBIndex::c_4;
    constexpr uint32_t cb_tex_mbx = tt::CBIndex::c_5;
    const uint32_t cache_base = get_write_ptr(cb_tex_cache);
    cb_reserve_back(cb_tex_mbx, 2);
    const uint32_t mbx_addr = get_write_ptr(cb_tex_mbx);
    volatile uint32_t* mbx = reinterpret_cast<volatile uint32_t*>(mbx_addr);

    // Read page 0 of tex_buf_ (TexDesc[16] + TexLodParams[16] + MipTable[16][12]) into L1 cache slot 0 temporarily,
    // copy into mbx (readable by both NCRISC and TRISC1) and private 2-cycle local-RAM `descs[]` (level 0 fast path).
    noc_async_read_page(0, tex, cache_base);
    noc_async_read_barrier();
    const volatile uint32_t* src_td = reinterpret_cast<const volatile uint32_t*>(cache_base);
    TexDescLocal descs[kTexMaxSamplers];
    for (uint32_t s = 0; s < kTexMaxSamplers; s++) {
        const uint32_t o = s * kTexDescWords;
        for (uint32_t w = 0; w < kTexDescWords; w++) {
            mbx[kTexMbxDescs + o + w] = src_td[o + w];
        }
        descs[s].base_page = src_td[o + kTdBasePage];
        descs[s].width = static_cast<int32_t>(src_td[o + kTdWidth]);
        descs[s].height = static_cast<int32_t>(src_td[o + kTdHeight]);
        descs[s].tiles_x = src_td[o + kTdTilesX];
        descs[s].wrap_s = src_td[o + kTdWrapS];
        descs[s].wrap_t = src_td[o + kTdWrapT];
        descs[s].filter = src_td[o + kTdFilter];
    }
    for (uint32_t i = 0; i < kTexMaxSamplers * 3u; i++) {
        mbx[kTexMbxLodParams + i] = src_td[kTexPageLodParams + i];
    }
    for (uint32_t i = 0; i < kTexMaxSamplers * kTexMaxMips * 2u; i++) {
        mbx[kTexMbxMips + i] = src_td[kTexPageMips + i];
    }
    mbx[kTexMbxCmd] = 0u;
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_tex_mbx, 2);

    // Direct-mapped 128 x 4 KiB (512 KiB) cache tag directory + Morton LUTs in 2-cycle local RAM (stack).
    constexpr uint32_t kSlotMask = kTexCacheSlots - 1u;
    uint32_t tags[kTexCacheSlots];
    for (uint32_t i = 0; i < kTexCacheSlots; i++) tags[i] = 0xFFFFFFFFu;
    uint16_t rx32[32], ry32[32];
    for (uint32_t i = 0; i < 32u; i++) {
        rx32[i] = static_cast<uint16_t>(((i & 30u) << 1) | (i & 1u));
        ry32[i] = static_cast<uint16_t>(((i & 30u) << 5) | ((i & 1u) << 1));
    }

    auto fetch_page = [&](uint32_t page_id) -> const uint32_t* {
        const uint32_t slot = (page_id ^ (page_id >> 7)) & kSlotMask;
        const uint32_t slot_addr = cache_base + (slot << 12);
        if (__builtin_expect(tags[slot] != page_id, 0)) {
            noc_async_read_page(page_id, tex, slot_addr);
            noc_async_read_barrier();
            invalidate_l1_cache();
            tags[slot] = page_id;
        }
        return reinterpret_cast<const uint32_t*>(slot_addr);
    };

    // Enable Blackhole Baby RISC-V L0 data cache for 2-cycle L1 texture cache hits.
    set_l1_data_cache<true>();

    for (uint32_t k = 0; k < n_blocks; k++) {
        for (;;) {
            invalidate_l1_cache();
            const uint32_t cmd = mbx[kTexMbxCmd];
            if (cmd == 2u) {
                break;
            }
            if (cmd == 1u) {
                const uint32_t samp_raw = mbx[kTexMbxSampler];
                const uint32_t samp = samp_raw < kTexMaxSamplers ? samp_raw : 0u;
                const uint32_t filt = mbx[kTexMbxFilter];
                const uint32_t mip = mbx[kTexMbxMip];
                const TexDescLocal& td = descs[samp];
                int32_t W = td.width;
                int32_t H = td.height;
                uint32_t tx_stride = td.tiles_x;
                uint32_t base_pg = td.base_page;
                if (mip > 0u && mip < kTexMaxMips) {
                    const uint32_t mo = kTexMbxMips + (samp * kTexMaxMips + mip) * 2u;
                    base_pg = mbx[mo + 0];
                    const uint32_t packed_wh = mbx[mo + 1];
                    W = static_cast<int32_t>((packed_wh & 0xFFFu) + 1u);
                    H = static_cast<int32_t>(((packed_wh >> 12) & 0xFFFu) + 1u);
                    tx_stride = packed_wh >> 24;
                }
                const uint32_t ws = td.wrap_s;
                const uint32_t wt = td.wrap_t;
                const uint32_t am = mbx[kTexMbxActiveMask];
                const uint32_t* __restrict__ coords = reinterpret_cast<const uint32_t*>(mbx_addr + kTexMbxCoords * 4u);
                uint32_t* __restrict__ taps = reinterpret_cast<uint32_t*>(mbx_addr + kTexMbxTaps * 4u);

                uint32_t cur_pg = 0xFFFFFFFFu;
                const uint32_t* __restrict__ cur_ptr = nullptr;

                if (filt == 0u) {
                    // Nearest: sparse __builtin_ctz gather of active lanes only!
                    for (uint32_t m = am; m != 0u; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
                        const uint32_t c = tex_from_dest_raw(coords[i]);
                        const uint32_t x = static_cast<uint32_t>(wrap_idx(static_cast<int32_t>(c & 0xFFFFu), W, ws));
                        const uint32_t y = static_cast<uint32_t>(wrap_idx(static_cast<int32_t>(c >> 16), H, wt));
                        const uint32_t pg = base_pg + (y >> 5) * tx_stride + (x >> 5);
                        if (__builtin_expect(pg != cur_pg, 0)) {
                            cur_ptr = fetch_page(pg);
                            cur_pg = pg;
                        }
                        taps[i] = cur_ptr[ry32[y & 31u] | rx32[x & 31u]];
                    }
                } else if (W > 0 && H > 0 && tx_stride > 0u &&
                           ((W & (W - 1)) == 0) && ((H & (H - 1)) == 0) && ((tx_stride & (tx_stride - 1u)) == 0u) &&
                           ws == 0u && wt == 0u) {
                    // Fast PoT Repeat Bilinear: 1-cycle bitmask wrap + shift page addressing + sparse ctz loop!
                    const uint32_t wm = static_cast<uint32_t>(W - 1);
                    const uint32_t hm = static_cast<uint32_t>(H - 1);
                    const uint32_t tx_sh = static_cast<uint32_t>(__builtin_ctz(tx_stride));
                    for (uint32_t m = am; m != 0u; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
                        uint32_t* __restrict__ o = taps + (i << 2);
                        const uint32_t c = tex_from_dest_raw(coords[i]);
                        const uint32_t ix = (c & 0xFFFFu) - 1u;
                        const uint32_t iy = (c >> 16) - 1u;
                        const uint32_t x0 = ix & wm;
                        const uint32_t x1 = (ix + 1u) & wm;
                        const uint32_t y0 = iy & hm;
                        const uint32_t y1 = (iy + 1u) & hm;
                        const uint32_t bx0 = x0 >> 5, by0 = y0 >> 5;
                        const uint32_t pg00 = base_pg + (by0 << tx_sh) + bx0;
                        if (__builtin_expect(pg00 != cur_pg, 0)) {
                            cur_ptr = fetch_page(pg00);
                            cur_pg = pg00;
                        }
                        const uint32_t lx0 = x0 & 31u, ly0 = y0 & 31u;
                        const uint32_t bx1 = x1 >> 5, by1 = y1 >> 5;
                        if (__builtin_expect(bx1 == bx0 && by1 == by0, 1)) {
                            const uint32_t rx0 = rx32[lx0], rx1 = rx32[x1 & 31u];
                            const uint32_t ry0 = ry32[ly0], ry1 = ry32[y1 & 31u];
                            o[0] = cur_ptr[ry0 | rx0];
                            o[1] = cur_ptr[ry0 | rx1];
                            o[2] = cur_ptr[ry1 | rx0];
                            o[3] = cur_ptr[ry1 | rx1];
                        } else {
                            const uint32_t lx1 = x1 & 31u, ly1 = y1 & 31u;
                            const uint32_t pg10 = base_pg + (by0 << tx_sh) + bx1;
                            const uint32_t pg01 = base_pg + (by1 << tx_sh) + bx0;
                            const uint32_t pg11 = base_pg + (by1 << tx_sh) + bx1;
                            const uint32_t* p10 = (pg10 == pg00) ? cur_ptr : fetch_page(pg10);
                            const uint32_t* p01 = (pg01 == pg00) ? cur_ptr : fetch_page(pg01);
                            const uint32_t* p11 = (pg11 == pg00) ? cur_ptr : (pg11 == pg10) ? p10 : (pg11 == pg01) ? p01 : fetch_page(pg11);
                            const uint32_t* p00 = (tags[(pg00 ^ (pg00 >> 7)) & kSlotMask] == pg00) ? cur_ptr : fetch_page(pg00);
                            o[0] = p00[ry32[ly0] | rx32[lx0]];
                            o[1] = p10[ry32[ly0] | rx32[lx1]];
                            o[2] = p01[ry32[ly1] | rx32[lx0]];
                            o[3] = p11[ry32[ly1] | rx32[lx1]];
                            cur_pg = 0xFFFFFFFFu;
                        }
                    }
                } else {
                    // General Bilinear 16B coalesced gather with sparse ctz loop.
                    for (uint32_t m = am; m != 0u; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
                        uint32_t* __restrict__ o = taps + (i << 2);
                        const uint32_t c = tex_from_dest_raw(coords[i]);
                        const int32_t ix = static_cast<int32_t>(c & 0xFFFFu) - 1;
                        const int32_t iy = static_cast<int32_t>(c >> 16) - 1;
                        const uint32_t x0 = static_cast<uint32_t>(wrap_idx(ix, W, ws));
                        const uint32_t x1 = static_cast<uint32_t>(wrap_idx(ix + 1, W, ws));
                        const uint32_t y0 = static_cast<uint32_t>(wrap_idx(iy, H, wt));
                        const uint32_t y1 = static_cast<uint32_t>(wrap_idx(iy + 1, H, wt));
                        const uint32_t bx0 = x0 >> 5, by0 = y0 >> 5;
                        const uint32_t pg00 = base_pg + by0 * tx_stride + bx0;
                        if (__builtin_expect(pg00 != cur_pg, 0)) {
                            cur_ptr = fetch_page(pg00);
                            cur_pg = pg00;
                        }
                        const uint32_t lx0 = x0 & 31u, ly0 = y0 & 31u;
                        const uint32_t bx1 = x1 >> 5, by1 = y1 >> 5;
                        if (__builtin_expect(bx1 == bx0 && by1 == by0, 1)) {
                            const uint32_t rx0 = rx32[lx0], rx1 = rx32[x1 & 31u];
                            const uint32_t ry0 = ry32[ly0], ry1 = ry32[y1 & 31u];
                            o[0] = cur_ptr[ry0 | rx0];
                            o[1] = cur_ptr[ry0 | rx1];
                            o[2] = cur_ptr[ry1 | rx0];
                            o[3] = cur_ptr[ry1 | rx1];
                        } else {
                            const uint32_t lx1 = x1 & 31u, ly1 = y1 & 31u;
                            const uint32_t pg10 = base_pg + by0 * tx_stride + bx1;
                            const uint32_t pg01 = base_pg + by1 * tx_stride + bx0;
                            const uint32_t pg11 = base_pg + by1 * tx_stride + bx1;
                            const uint32_t* p10 = (pg10 == pg00) ? cur_ptr : fetch_page(pg10);
                            const uint32_t* p01 = (pg01 == pg00) ? cur_ptr : fetch_page(pg01);
                            const uint32_t* p11 = (pg11 == pg00) ? cur_ptr : (pg11 == pg10) ? p10 : (pg11 == pg01) ? p01 : fetch_page(pg11);
                            const uint32_t* p00 = (tags[(pg00 ^ (pg00 >> 7)) & kSlotMask] == pg00) ? cur_ptr : fetch_page(pg00);
                            o[0] = p00[ry32[ly0] | rx32[lx0]];
                            o[1] = p10[ry32[ly0] | rx32[lx1]];
                            o[2] = p01[ry32[ly1] | rx32[lx0]];
                            o[3] = p11[ry32[ly1] | rx32[lx1]];
                            cur_pg = 0xFFFFFFFFu;
                        }
                    }
                }
                asm volatile("fence" ::: "memory");
                mbx[kTexMbxCmd] = 0u;
            }
        }

        // Issue all output planes of tile k before one write barrier, overlapping multi-plane DRAM writes.
        uint32_t rank = 0;
        for (uint32_t p = 0; p < 5; p++) {
            if (!(kMask & (1u << p))) {
                continue;
            }
            cb_wait_front(cb_plane[p], 1);
            noc_async_write_page((first_block + k) * kPlanes + rank, dst, get_read_ptr(cb_plane[p]));
            rank++;
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < 5; p++) {
            if (kMask & (1u << p)) {
                cb_pop_front(cb_plane[p], 1);
            }
        }
        asm volatile("fence" ::: "memory");
        mbx[kTexMbxCmd] = 0u;
    }

    set_l1_data_cache<false>();
#else
    // Issue all output planes of a tile before one write barrier, overlapping multi-plane DRAM writes.
    for (uint32_t k = 0; k < n_blocks; k++) {
        uint32_t rank = 0;
        for (uint32_t p = 0; p < 5; p++) {
            if (!(kMask & (1u << p))) {
                continue;
            }
            cb_wait_front(cb_plane[p], 1);
            noc_async_write_page((first_block + k) * kPlanes + rank, dst, get_read_ptr(cb_plane[p]));
            rank++;
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < 5; p++) {
            if (kMask & (1u << p)) {
                cb_pop_front(cb_plane[p], 1);
            }
        }
    }
#endif
}
