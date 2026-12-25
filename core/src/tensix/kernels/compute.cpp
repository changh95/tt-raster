// SPDX-License-Identifier: Apache-2.0
//
// Compute kernel: for every tile block, clear the tile in Dest, draw every triangle record of
// the block with the SFPU, quantize colour, pack three planes.
//
// The math thread reads the triangle records straight from the L1 page. A page may only be
// popped (and refilled by the reader) after the math thread's last load of it has returned, and
// the CB does not synchronize those threads, so the math thread posts a release on the
// MATH -> UNPACK mailbox and the unpack thread consumes it before cb_pop_front, the same
// handshake tt-metal's triangle_solve_tile uses.
//
// Runtime args: number of blocks, clear depth, clear R, G, B, A (floats as raw words), clear colour packed, program table pages.
// Defines (set by the host): RASTER_PLANE_MASK (bit 0 colour, 1 depth, 2 triangle id, 3 G, 4 B planes to write
// back; without colour nothing is quantized and no colour is computed), RASTER_FLOAT_PLANES (colour,
// G and B are unquantized floats), RASTER_LESS_EQUAL (depth function), RASTER_PACKED_COLOUR (Phase 2.4 variant: colour is packed to
// RGBA8 per pixel as triangles are drawn instead of once per tile), RASTER_COVER_COUNT (debug: every
// covering triangle adds 1 to the id plane and the depth test is skipped, so the plane is the
// coverage count of the reference). RASTER_SHADERS (frames with fragment shaders, implies RASTER_PACKED_COLOUR):
// every triangle goes through the shader interpreter (ckernel_sfpu_shader.h); the program table is in CB c_1,
// read once by the reader.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "raster_layout.h"

#ifdef TRISC_MATH
#include "ckernel_dest.h"
#ifdef RASTER_SHADERS
#include "ckernel_sfpu_shader.h"
#else
#include "ckernel_sfpu_raster.h"
#endif
#endif

namespace {
constexpr uint32_t kPageReleased = 0x52414C53;  // 'RALS'

inline float word_to_float(uint32_t w) {
    union { uint32_t u; float f; } x;
    x.u = w;
    return x.f;
}
}  // namespace

void kernel_main() {
    using namespace ttr::layout;
    const uint32_t n_blocks = get_arg_val<uint32_t>(0);
    const float clear_depth = word_to_float(get_arg_val<uint32_t>(1));
    const float clear_r = word_to_float(get_arg_val<uint32_t>(2));
    const float clear_g = word_to_float(get_arg_val<uint32_t>(3));
    const float clear_b = word_to_float(get_arg_val<uint32_t>(4));
    const float clear_a = word_to_float(get_arg_val<uint32_t>(5));
    const uint32_t clear_hi = get_arg_val<uint32_t>(5);
    const uint32_t clear_packed = get_arg_val<uint32_t>(6);
    const uint32_t raw_arg7 = get_arg_val<uint32_t>(7);
    const uint32_t table_pages = raw_arg7 & 0x7FFFFFFFu;     // shader frames: pages of the program table
    const bool preload_depth = (raw_arg7 & 0x80000000u) != 0u;
    (void)clear_hi;

    constexpr auto cb_tri = tt::CBIndex::c_0;
    constexpr auto cb_color = tt::CBIndex::c_16;
    constexpr auto cb_depth = tt::CBIndex::c_17;
    constexpr auto cb_id = tt::CBIndex::c_18;
    constexpr auto cb_g = tt::CBIndex::c_19;
    constexpr auto cb_b = tt::CBIndex::c_20;

    // The packer is configured from one output buffer; it must be one that exists, i.e. the first
    // requested plane's (all planes share one format).
#if RASTER_PLANE_MASK & 1
    constexpr auto cb_first = cb_color;
#elif RASTER_PLANE_MASK & 2
    constexpr auto cb_first = cb_depth;
#else
    constexpr auto cb_first = cb_id;
#endif
    compute_kernel_hw_startup(cb_tri, cb_first);
    if (n_blocks == 0) {
        return;
    }

#ifdef RASTER_SHADERS
    // The program table: filled once by the reader, never popped. get_tile_address hands the address to the math thread
    // through a mailbox, so that thread starts reading only after the unpack thread has seen the table arrive.
    constexpr auto cb_prog = tt::CBIndex::c_1;
    constexpr auto cb_vis_rec = tt::CBIndex::c_2;
    constexpr auto cb_vis_meta = tt::CBIndex::c_3;
    cb_wait_front(cb_prog, table_pages);
    const volatile uint32_t* prog_table = reinterpret_cast<const volatile uint32_t*>(get_tile_address(cb_prog, 0));
    const uint32_t vis_buf = get_tile_address(cb_vis_rec, 0);
    const uint32_t vis_meta = get_tile_address(cb_vis_meta, 0);
    (void)vis_buf;
    (void)vis_meta;
#ifdef RASTER_TEXTURES
    constexpr auto cb_tex_mbx = tt::CBIndex::c_5;
    cb_wait_front(cb_tex_mbx, 2);
    const uint32_t tex_mbx = get_tile_address(cb_tex_mbx, 0);
    MATH({
        ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::UInt32, false);
        ckernel::tensix_sync();
    });
#else
    const uint32_t tex_mbx = 0u;
#endif
    (void)tex_mbx;
#endif

    for (uint32_t blk = 0; blk < n_blocks; blk++) {
        tile_regs_acquire();
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, raster_clear_tile, 0, VectorMode::RC_custom, clear_depth, clear_r, clear_g,
            clear_b, clear_a, clear_packed, clear_hi));

        if (preload_depth) {
            cb_wait_front(cb_tri, 1);
            const uint32_t zpage = get_tile_address(cb_tri, 0);
            MATH({
                ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::Float32, true);
                ckernel::tensix_sync();
                volatile uint32_t* zdst =
                    reinterpret_cast<volatile uint32_t*>(0xFFBD8000u) + ckernel::sfpu::kSlotZ * kTileWords;
                const volatile uint32_t* zsrc = reinterpret_cast<const volatile uint32_t*>(zpage);
                for (uint32_t w = 0; w < kTileWords; w += 4u) {
                    zdst[w + 0u] = zsrc[w + 0u];
                    zdst[w + 1u] = zsrc[w + 1u];
                    zdst[w + 2u] = zsrc[w + 2u];
                    zdst[w + 3u] = zsrc[w + 3u];
                }
                ckernel::tensix_sync();
#ifdef RASTER_TEXTURES
                ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::UInt32, false);
                ckernel::tensix_sync();
#endif
                ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, kPageReleased);
            });
            UNPACK((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);)
            cb_pop_front(cb_tri, 1);
        }

        uint32_t remaining = 0;  // records still to draw in this block
        uint32_t n_pages = 1;
#ifdef RASTER_SHADERS
        float tile_cx = 0.0f, tile_cy = 0.0f;   // the tile centre in window pixels
        uint32_t vis_count = 0, vis_pages = 0, vis_done = 0, face_mask = 0xFFFFu;
        uint32_t chunk_pages = 0, chunk_recs = 0;
        (void)tile_cx; (void)tile_cy; (void)vis_count; (void)vis_pages; (void)vis_done; (void)face_mask;
        (void)chunk_pages; (void)chunk_recs;
#endif
        for (uint32_t p = 0; p < n_pages; p++) {
            cb_wait_front(cb_tri, 1);
            const uint32_t page = get_tile_address(cb_tri, 0);  // L1 byte address, same on all threads
            const volatile uint32_t* words = reinterpret_cast<const volatile uint32_t*>(page);
            uint32_t first = 0;  // first record slot of this page holding a triangle
            (void)first;
            (void)remaining;
            if (p == 0) {
                remaining = words[kHdrRecords];
#ifdef RASTER_SHADERS
                n_pages = words[kHdrPages];
                tile_cx = word_to_float(words[kHdrCx]);
                tile_cy = word_to_float(words[kHdrCy]);
                vis_count = words[kHdrVisCount];
                vis_pages = words[kHdrVisPages];
                face_mask = words[kHdrFaceMask];
                if (face_mask == 0u) face_mask = 0xFFFFu;
                vis_done = 0;
                chunk_pages = 0;
                chunk_recs = 0;
#else
                n_pages = pages_for_records(remaining);
#endif
                first = 1;
            }
#ifdef RASTER_SHADERS
            MATH({
                uint32_t* vis_mask = reinterpret_cast<uint32_t*>(vis_meta);
                uint16_t* rec_slot = reinterpret_cast<uint16_t*>(vis_meta + kVisMaxRecords * 4u);
                (void)vis_mask;
                (void)rec_slot;
                if (vis_count > 0u && p < vis_pages) {
#if (RASTER_PLANE_MASK & 5)
                    // Copy this page into contiguous L1 chunk scratch so Pass 2 can shade surviving records without a second DRAM read.
                    uint32_t* dst_p = reinterpret_cast<uint32_t*>(vis_buf + chunk_pages * kPageBytes);
                    const uint32_t* src_p = reinterpret_cast<const uint32_t*>(page);
                    for (uint32_t w = 0; w < kTileWords; w += 4) {
                        dst_p[w + 0] = src_p[w + 0];
                        dst_p[w + 1] = src_p[w + 1];
                        dst_p[w + 2] = src_p[w + 2];
                        dst_p[w + 3] = src_p[w + 3];
                    }
#endif
                    uint32_t slot = first;
                    for (; slot < kRecordsPerPage && vis_done < vis_count && remaining > 0;) {
                        const volatile float* rec = reinterpret_cast<const volatile float*>(page + slot * kRecordBytes);
                        const uint32_t flags = words[slot * kRecordWords + kFlags];
                        if (flags == kPageEnd) break;
                        rec_slot[chunk_recs] = static_cast<uint16_t>(chunk_pages * kRecordsPerPage + slot);
                        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, raster_vis_shader, 0, VectorMode::RC_custom, rec,
                            -static_cast<float>(chunk_recs + 1u));
                        slot += 1u + ((flags >> kExtShift) & 3u);
                        chunk_recs++;
                        vis_done++;
                        remaining--;
                    }
                    chunk_pages++;
                    const bool flush_chunk =
                        (vis_done == vis_count) ||
                        (chunk_pages >= kVisMaxPages) ||
                        (chunk_recs + kRecordsPerPage > kVisMaxRecords);
                    if (flush_chunk) {
#if (RASTER_PLANE_MASK & 5)
                        // Pass 1 chunk complete: scan Dest slot 7 (kSlotId) via Blackhole MMIO to find surviving
                        // records and their exact 32-bit vector masks, then run Pass 2 once per visible pixel.
                        ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::Float32, true);
                        ckernel::tensix_sync();
                        for (uint32_t r = 0; r < chunk_recs; r++) vis_mask[r] = 0u;
                        volatile uint32_t* vd =
                            reinterpret_cast<volatile uint32_t*>(0xFFBD8000u) + ckernel::sfpu::kSlotId * kTileWords;
                        for (uint32_t f = 0; f < 4u; f++) {
                            const uint32_t fm = (face_mask >> (f * 4u)) & 0xFu;
                            if (fm == 0u) continue;
                            const uint32_t f_base = f << 8;
                            const uint32_t v_face = f << 3;
                            for (uint32_t band = 0; band < 4u; band++) {
                                if ((fm & (1u << band)) == 0u) continue;
                                const uint32_t r0 = band << 2;
                                const uint32_t v_row = v_face | (band << 1);
                                for (uint32_t dr = 0; dr < 4u; dr++) {
                                    const uint32_t r_base = f_base | ((r0 + dr) << 4);
                                    for (uint32_t col = 0; col < 16u; col++) {
                                        const uint32_t w = vd[r_base | col];
                                        if (w & 0x80000000u) {
                                            const uint32_t exp = ((w >> 23) & 0xFFu) - 127u;
                                            const uint32_t mant = (w & 0x007FFFFFu) | 0x00800000u;
                                            const uint32_t ri = (mant >> (23u - exp)) - 1u;
                                            if (ri < chunk_recs) vis_mask[ri] |= 1u << (v_row | (col & 1u));
                                        }
                                    }
                                }
                            }
                        }
#ifdef RASTER_TEXTURES
                        ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::UInt32, false);
                        ckernel::tensix_sync();
#endif
                        for (uint32_t r = 0; r < chunk_recs; r++) {
                            const uint32_t vm = vis_mask[r];
                            if (vm == 0u) continue;
                            const volatile float* rec =
                                reinterpret_cast<const volatile float*>(vis_buf + static_cast<uint32_t>(rec_slot[r]) * kRecordBytes);
                            SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                                DST_SYNC_MODE, DST_ACCUM_MODE, raster_triangle_shader, 0, VectorMode::RC_custom, rec,
                                prog_table, tile_cx, tile_cy, vm, -static_cast<float>(r + 1u), tex_mbx);
                        }
#if !defined(RASTER_TARGET_RGBA16F)
                        // On non-RGBA16F targets, Pass 2 writes colour to kSlotR and leaves negative vis_tags in
                        // kSlotId; clear kSlotId before starting the next visibility chunk so old tags are ignored.
                        // (On RGBA16F+VIS_NONNEG_ALPHA, Pass 2 already overwrote every negative tag with non-negative BA16F!)
                        if (vis_done < vis_count) {
                            ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::Float32, true);
                            ckernel::tensix_sync();
                            for (uint32_t w = 0; w < kTileWords; w += 4u) {
                                vd[w + 0u] = 0u;
                                vd[w + 1u] = 0u;
                                vd[w + 2u] = 0u;
                                vd[w + 3u] = 0u;
                            }
                            ckernel::tensix_sync();
#ifdef RASTER_TEXTURES
                            ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::UInt32, false);
                            ckernel::tensix_sync();
#endif
                        }
#endif
#endif
                        chunk_pages = 0;
                        chunk_recs = 0;
                        if (vis_done == vis_count) {
                            // Pass 3 (same page tail): any transparent or discard records following on this page.
                            for (; slot < kRecordsPerPage && remaining > 0;) {
                                const volatile float* rec = reinterpret_cast<const volatile float*>(page + slot * kRecordBytes);
                                const uint32_t flags = words[slot * kRecordWords + kFlags];
                                if (flags == kPageEnd) break;
                                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                                    DST_SYNC_MODE, DST_ACCUM_MODE, raster_triangle_shader, 0, VectorMode::RC_custom, rec,
                                    prog_table, tile_cx, tile_cy, 0u, 0.0f, tex_mbx);
                                slot += 1u + ((flags >> kExtShift) & 3u);
                                remaining--;
                            }
                        }
                    }
                } else {
                    for (uint32_t slot = first; slot < kRecordsPerPage && remaining > 0;) {
                        const volatile float* rec = reinterpret_cast<const volatile float*>(page + slot * kRecordBytes);
                        const uint32_t flags = words[slot * kRecordWords + kFlags];
                        if (flags == kPageEnd) break;
                        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, raster_triangle_shader, 0, VectorMode::RC_custom, rec,
                            prog_table, tile_cx, tile_cy, 0u, 0.0f, tex_mbx);
                        slot += 1u + ((flags >> kExtShift) & 3u);
                        remaining--;
                    }
                }
            });
#else
            uint32_t n_here = kRecordsPerPage - first;  // records in this page
            if (n_here > remaining) {
                n_here = remaining;
            }
            remaining -= n_here;
#ifdef RASTER_EXP_SKIP_TRIANGLES
            n_here = 0;  // experiment: no drawing, measures clear + finalize + dataflow
#endif
            for (uint32_t k = 0; k < n_here; k++) {
                const volatile float* rec = reinterpret_cast<const volatile float*>(page + (first + k) * kRecordBytes);
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                    DST_SYNC_MODE, DST_ACCUM_MODE, raster_triangle, 0, VectorMode::RC_custom, rec));
            }
#endif
            MATH(ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, kPageReleased);)
            UNPACK((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);)
            cb_pop_front(cb_tri, 1);
        }

#if !defined(RASTER_FLOAT_PLANES) && (RASTER_PLANE_MASK & 1)
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, raster_finalize_tile, 0, VectorMode::RC_custom));
#endif
        tile_regs_commit();
#ifdef RASTER_TEXTURES
        MATH({
            volatile uint32_t* mbx = reinterpret_cast<volatile uint32_t*>(tex_mbx);
            while (mbx[kTexMbxCmd] != 0u) {}
            asm volatile("fence" ::: "memory");
            mbx[kTexMbxCmd] = 2u;
        });
#endif
        tile_regs_wait();
        // Planes present in RASTER_PLANE_MASK, in this order: colour (Dest slot 1: packed RGBA8, or R as a
        // float), depth (0), triangle id (7), G (2), B (3); each goes to its own circular buffer c_16 + bit.
#if RASTER_PLANE_MASK & 1
        cb_reserve_back(cb_color, 1);
        pack_tile(1, cb_color);
        cb_push_back(cb_color, 1);
#endif
#if RASTER_PLANE_MASK & 2
        cb_reserve_back(cb_depth, 1);
        pack_tile(0, cb_depth);
        cb_push_back(cb_depth, 1);
#endif
#if RASTER_PLANE_MASK & 4
        cb_reserve_back(cb_id, 1);
        pack_tile(7, cb_id);
        cb_push_back(cb_id, 1);
#endif
#if RASTER_PLANE_MASK & 8
        cb_reserve_back(cb_g, 1);
        pack_tile(2, cb_g);
        cb_push_back(cb_g, 1);
#endif
#if RASTER_PLANE_MASK & 16
        cb_reserve_back(cb_b, 1);
        pack_tile(3, cb_b);
        cb_push_back(cb_b, 1);
#endif
        tile_regs_release();
    }
#ifdef RASTER_TEXTURES
    // Leave RISC_DEST_ACCESS_CTRL in the hardware default (Float32, swizzle enabled) for subsequent kernels.
    MATH({
        ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(DataFormat::Float32, true);
        ckernel::tensix_sync();
    });
#endif
}
