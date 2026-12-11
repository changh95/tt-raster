// SPDX-License-Identifier: Apache-2.0
//
// Dedicated FP32 Dest compute kernel for 3D Gaussian Splatting: clears Dest, streams 64-byte splat
// records from L1 CB c_0, blends front-to-back in FP32 with per-vector AABB submasks and early
// termination, adds background, packs opaque RGBA8 to CB c_16.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "gs_layout.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_gs.h"
#endif

namespace {
constexpr uint32_t kGsPageReleased = 0x4753524Cu;  // 'GSRL'

inline float word_to_float(uint32_t w) {
    union { uint32_t u; float f; } x;
    x.u = w;
    return x.f;
}
}  // namespace

void kernel_main() {
    using namespace ttr::gs_layout;
    const uint32_t n_blocks = get_arg_val<uint32_t>(0);
    const float bg_r = word_to_float(get_arg_val<uint32_t>(1));
    const float bg_g = word_to_float(get_arg_val<uint32_t>(2));
    const float bg_b = word_to_float(get_arg_val<uint32_t>(3));

    constexpr auto cb_splat = tt::CBIndex::c_0;
    constexpr auto cb_out = tt::CBIndex::c_16;
    compute_kernel_hw_startup(cb_splat, cb_out);
    if (n_blocks == 0) {
        return;
    }

    for (uint32_t blk = 0; blk < n_blocks; blk++) {
        tile_regs_acquire();
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gs_clear_tile, 0, VectorMode::RC_custom));

        uint32_t remaining = 0;
        uint32_t n_pages = 1;
        for (uint32_t p = 0; p < n_pages; p++) {
            cb_wait_front(cb_splat, 1);
            const uint32_t page = get_tile_address(cb_splat, 0);
            const volatile uint32_t* words = reinterpret_cast<const volatile uint32_t*>(page);
            uint32_t first = 0;
            if (p == 0) {
                remaining = words[kHdrSplats];
                n_pages = pages_for_splats(remaining);
                first = 1;
            }
            uint32_t n_here = kRecordsPerPage - first;
            if (n_here > remaining) n_here = remaining;
            remaining -= n_here;
            for (uint32_t k = 0; k < n_here; k++) {
                const volatile float* rec = reinterpret_cast<const volatile float*>(page + (first + k) * kRecordBytes);
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gs_splat, 0, VectorMode::RC_custom, rec));
            }
            MATH(ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, kGsPageReleased);)
            UNPACK((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);)
            cb_pop_front(cb_splat, 1);
        }

        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, gs_finalize_tile, 0, VectorMode::RC_custom, bg_r, bg_g, bg_b));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
    }
}
