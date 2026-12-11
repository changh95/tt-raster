// SPDX-License-Identifier: Apache-2.0
//
// Streams a core's pages of tile blocks from DRAM into CB c_0, in order.
// Runtime args: DRAM buffer address, first page, number of pages.
// RASTER_SHADERS: arg 3 is the number of pages of the program table (the first pages of the buffer): they go into CB c_1, once.

#include <cstdint>

#include "raster_layout.h"

void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first_page = get_arg_val<uint32_t>(1);
    const uint32_t n_pages = get_arg_val<uint32_t>(2);
    if (n_pages == 0) {
        return;
    }
#ifdef RASTER_SHADERS
    const uint32_t table_pages = get_arg_val<uint32_t>(3);
#endif

    constexpr uint32_t cb_tri = tt::CBIndex::c_0;
    constexpr auto args = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(args, addr);

#ifdef RASTER_SHADERS
    {
        constexpr uint32_t cb_prog = tt::CBIndex::c_1;
        cb_reserve_back(cb_prog, table_pages);
        const uint32_t wp = get_write_ptr(cb_prog);
        for (uint32_t p = 0; p < table_pages; p++) {
            noc_async_read_page(p, src, wp + p * ttr::layout::kPageBytes);
        }
        noc_async_read_barrier();
        // Invalidate TRISC1 I-cache so native binary JIT shaders streamed into cb_prog execute fresh from L1.
        volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(0xFFEF0000u);
        cfg[185] = 0x4u;  // RISCV_IC_INVALIDATE_InvalidateAll_ADDR32 = RISCV_IC_TRISC1_MASK
        cb_push_back(cb_prog, table_pages);
    }
#endif
    // cb_tri holds 4 pages: read in pairs so two 4 KiB DRAM transfers are in flight per barrier.
    for (uint32_t p = 0; p < n_pages;) {
        const uint32_t batch = (n_pages - p >= 2u) ? 2u : 1u;
        cb_reserve_back(cb_tri, batch);
        const uint32_t wp = get_write_ptr(cb_tri);
        for (uint32_t i = 0; i < batch; i++) {
            noc_async_read_page(first_page + p + i, src, wp + i * ttr::layout::kPageBytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_tri, batch);
        p += batch;
    }
}
