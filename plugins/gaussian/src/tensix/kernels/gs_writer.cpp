// SPDX-License-Identifier: Apache-2.0
//
// Writes packed RGBA8 output tiles from CB c_16 to DRAM.

#include <cstdint>

#include "gs_layout.h"

void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first_block = get_arg_val<uint32_t>(1);
    const uint32_t n_blocks = get_arg_val<uint32_t>(2);
    if (n_blocks == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(args, addr);

    for (uint32_t k = 0; k < n_blocks; k++) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(first_block + k, dst, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
