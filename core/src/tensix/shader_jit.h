// SPDX-License-Identifier: Apache-2.0
//
// In-process native Blackhole binary JIT compiler (ShaderProgram -> RV32I + .ttinsn machine code).
// Compiles fragment shaders directly to executable TRISC1 L1 machine words in < 0.1 ms (vs ~4-9 s
// for GCC LTO), eliminating first-frame stalls while matching or beating compiled SFPI throughput
// (including LREG register allocation, constant hoisting, immediate FP32 constants, and 2-vector
// lockstep execution).

#pragma once

#include <cstdint>
#include <vector>

#include "ttraster/shader.h"

namespace ttr {

// Compile `p` into native Blackhole TRISC1 machine words (4-byte instructions, ending with RV32I `ret`).
// If `pair_x2` is true, compiles a 2-vector lockstep (64-pixel) variant using Dest scratch stride 31
// (requires p.num_regs <= 30, !p.uses_kill(), !p.uses_textures(), and no transcendental helpers).
// Returns an empty vector if `p` cannot be compiled in the requested mode (caller falls back cleanly).
std::vector<uint32_t> jit_compile_shader(const ShaderProgram& p, bool pair_x2 = false);

}  // namespace ttr
