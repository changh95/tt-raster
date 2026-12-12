// SPDX-License-Identifier: Apache-2.0
//
// Fragment shader programs (instruction set: tensix/kernels/shader_isa.h), their validation, the CPU interpreter
// that defines their meaning, and a small builder for programs written by hand (tests, tools).

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tensix/kernels/shader_isa.h"

namespace ttr {

struct ShaderInstr {
    uint32_t w[shader::kInstrWords] = {};
};

struct TexMip {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> pixels;
    const uint32_t* pixels_ptr = nullptr;

    const uint32_t* data() const { return pixels_ptr != nullptr ? pixels_ptr : pixels.data(); }
    size_t pixel_count() const { return pixels_ptr != nullptr ? static_cast<size_t>(width) * height : pixels.size(); }
};

// A 2D RGBA8 UNORM or sRGB texture (R in low byte, row-major top-to-bottom), with optional mipmap chain (levels 1..11).
struct Texture2D {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t wrap_s = shader::kWrapRepeat;
    uint32_t wrap_t = shader::kWrapRepeat;
    uint32_t filter = shader::kFilterLinear;
    uint32_t mip_filter = shader::kMipNone;  // 0: None (level 0 only), 1: Nearest mip, 2: Linear (trilinear)
    float min_lod = 0.0f;
    float max_lod = 1000.0f;
    float lod_bias = 0.0f;
    bool srgb = false;                 // decode RGB from sRGB to linear before filtering (alpha stays linear)
    bool is_array = false;             // mips[] holds equal-size 2D array layers (selected via TXL)
    bool is_shadow = false;            // low 16 bits of each texel hold 16-bit UNORM depth for shadow compare
    uint8_t shadow_func = 0;           // DepthFunc (0..7) for shadow compare (ref_z op tex_z)
    uint64_t cache_key = 0;            // optional stable key so unchanged textures stay resident in device GDDR6
    std::vector<uint32_t> pixels;      // owned width * height packed RGBA8 words (if pixels_ptr == nullptr)
    const uint32_t* pixels_ptr = nullptr;  // optional borrowed view valid until frame end (zero-copy fast path)
    std::vector<TexMip> mips;          // optional extra mip levels 1..num_levels-1 (up to kMaxMipLevels-1 entries)

    const uint32_t* data() const { return pixels_ptr != nullptr ? pixels_ptr : pixels.data(); }
    size_t pixel_count() const { return pixels_ptr != nullptr ? static_cast<size_t>(width) * height : pixels.size(); }
    uint32_t num_levels() const {
        const uint32_t total = 1u + static_cast<uint32_t>(mips.size());
        return total > shader::kMaxMipLevels ? shader::kMaxMipLevels : total;
    }
    uint32_t level_width(uint32_t lvl) const { return lvl == 0u ? width : mips[lvl - 1u].width; }
    uint32_t level_height(uint32_t lvl) const { return lvl == 0u ? height : mips[lvl - 1u].height; }
    const uint32_t* level_data(uint32_t lvl) const { return lvl == 0u ? data() : mips[lvl - 1u].data(); }
    size_t level_pixel_count(uint32_t lvl) const { return lvl == 0u ? pixel_count() : mips[lvl - 1u].pixel_count(); }
};

// A program together with its uniforms. A draw that changes a uniform uses another instance with another constant
// table; the code can be identical.
struct ShaderProgram {
    std::vector<ShaderInstr> code;
    std::vector<float> consts;
    uint32_t num_inputs = 0;      // varying components, interpolated into r[0 .. num_inputs)
    uint32_t num_regs = 0;        // registers used, at least num_inputs
    uint32_t out_reg = 0;         // fragment colour R, G, B, A in r[out_reg .. out_reg + 4)
    int32_t fragcoord_reg = -1;   // >= 0: x, y, z, 1/w of the pixel in r[fragcoord_reg .. +4); x, y are window pixel
                                  // coordinates of the pixel centre (y down), z the interpolated depth, 1/w the
                                  // interpolated rhw
    bool uses_kill() const;
    bool uses_textures() const;
    bool uses_derivatives() const;
};

// Empty string if the program is well formed, otherwise what is wrong: register and constant indices in range, only
// registers that were written (or are inputs) are read, operand fields of unused operands are zero, limits respected.
std::string validate_shader(const ShaderProgram& p);

struct ShaderResult {
    float rgba[4];
    bool killed;
};

// Run `p` for one pixel. `inputs` holds num_inputs interpolated components, `fragcoord` x, y, z, 1/w (ignored unless the
// program uses it). `scratch` must hold p.num_regs floats. The program must have passed validate_shader(). If `hazard` is
// given, it is set when an instruction produces a NaN, an infinity or a subnormal: values on which the device is allowed to
// differ from this interpreter (it flushes subnormals and its NaN handling is its own), so a test that needs exact agreement
// can discard such programs.
ShaderResult run_shader(const ShaderProgram& p, const float* inputs, const float* fragcoord, float* scratch,
                        bool* hazard = nullptr, const Texture2D* textures = nullptr, size_t n_textures = 0);

// Evaluate a 2x2 pixel quad (lanes: 0=(x,y), 1=(x+1,y), 2=(x,y+1), 3=(x+1,y+1)) in lockstep so implicit
// mipmapped texture ops (kOpTex without kFlagTexLod) compute exact screen-space UV derivatives (dFdx/dFdy).
void run_shader_quad(const ShaderProgram& p, const float* inputs4[4], const float* fragcoord4[4], float* scratch4,
                     ShaderResult out[4], const Texture2D* textures = nullptr, size_t n_textures = 0);

// Register-allocation-free builder: every instruction result goes to a register chosen by the caller.
class ShaderBuilder {
public:
    // Operand constructors.
    struct Src {
        uint32_t bits;
        Src operator-() const { return {bits ^ shader::kSrcNeg}; }
        Src abs() const { return {(bits | shader::kSrcAbs) & ~shader::kSrcNeg}; }
    };
    explicit ShaderBuilder(uint32_t num_inputs) { p_.num_inputs = num_inputs; p_.num_regs = num_inputs; }

    Src in(uint32_t k) const { return {k}; }                   // input component k (register k)
    Src reg(uint32_t r) const { return {r}; }
    Src constant(float v);                                      // literal in the constant table (deduplicated)
    uint32_t alloc() { return p_.num_regs++; }                  // a fresh register
    uint32_t alloc4() { uint32_t r = p_.num_regs; p_.num_regs += 4; return r; }
    uint32_t fragcoord() { p_.fragcoord_reg = static_cast<int32_t>(alloc4()); return static_cast<uint32_t>(p_.fragcoord_reg); }   // returns the first of its four registers

    // Emit `dst = op(a, b, c)` into a fresh register (emit) or into the given one (emit_to); both return dst. Operands
    // are Src values (in, reg, constant): a bare register number does not convert. sat clamps the result to [0, 1].
    uint32_t emit_to(uint32_t op, uint32_t dst, Src a = {0}, Src b = {0}, Src c = {0}, bool sat = false);
    uint32_t emit(uint32_t op, Src a = {0}, Src b = {0}, Src c = {0}, bool sat = false) {
        return emit_to(op, alloc(), a, b, c, sat);
    }
    uint32_t tex2d(uint32_t dst4, Src u, Src v, uint32_t sampler, bool sat = false);
    void kill(Src a);
    // The fragment colour is r[out .. out + 4); finish() returns the program.
    ShaderProgram finish(uint32_t out_reg);

private:
    ShaderProgram p_;
};

}  // namespace ttr
