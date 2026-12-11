// SPDX-License-Identifier: Apache-2.0
//
// Streams a core's 4 KiB pages of 64-byte Gaussian splat records from DRAM into CB c_0 (4 pages deep,
// read in pairs so two 4 KiB DRAM transfers overlap per barrier).

#include <cstdint>

#include "gs_layout.h"

void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first_page = get_arg_val<uint32_t>(1);
    const uint32_t n_pages = get_arg_val<uint32_t>(2);
    if (n_pages == 0) {
        return;
    }

    constexpr uint32_t cb_splat = tt::CBIndex::c_0;
    constexpr auto args = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(args, addr);

    for (uint32_t p = 0; p < n_pages;) {
        const uint32_t batch = (n_pages - p >= 2u) ? 2u : 1u;
        cb_reserve_back(cb_splat, batch);
        const uint32_t wp = get_write_ptr(cb_splat);
        for (uint32_t i = 0; i < batch; i++) {
            noc_async_read_page(first_page + p + i, src, wp + i * ttr::gs_layout::kPageBytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_splat, batch);
        p += batch;
    }
}
