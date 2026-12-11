// SPDX-License-Identifier: Apache-2.0

#include "ttraster/shader.h"

#include <cfloat>
#include <cmath>
#include <cstring>

namespace ttr {

using namespace shader;

bool ShaderProgram::uses_kill() const {
    for (const ShaderInstr& i : code) {
        if (instr_op(i.w[0]) == kOpKill) return true;
    }
    return false;
}

bool ShaderProgram::uses_textures() const {
    for (const ShaderInstr& i : code) {
        if (instr_op(i.w[0]) == kOpTex) return true;
    }
    return false;
}

std::string validate_shader(const ShaderProgram& p) {
    if (p.code.empty() || p.code.size() > kMaxInstructions) return "program length out of range";
    if (p.consts.size() > kMaxConsts) return "too many constants";
    if (p.num_inputs > kMaxInputs) return "too many inputs";
    if (p.num_regs < p.num_inputs || p.num_regs > kMaxRegs) return "register count out of range";
    if (p.out_reg + 4 > p.num_regs) return "output registers out of range";
    std::vector<uint8_t> defined(p.num_regs, 0);
    for (uint32_t i = 0; i < p.num_inputs; i++) defined[i] = 1;
    if (p.fragcoord_reg >= 0) {
        if (static_cast<uint32_t>(p.fragcoord_reg) < p.num_inputs || static_cast<uint32_t>(p.fragcoord_reg) + 4 > p.num_regs)
            return "fragcoord registers out of range";
        for (int k = 0; k < 4; k++) defined[p.fragcoord_reg + k] = 1;
    }
    for (size_t n = 0; n < p.code.size(); n++) {
        const ShaderInstr& in = p.code[n];
        const std::string where = "instruction " + std::to_string(n) + ": ";
        const uint32_t op = instr_op(in.w[0]);
        if (op == kOpNop || op >= kOpCount) return where + "bad opcode";
        if (instr_flags(in.w[0]) & ~kFlagSat) return where + "unknown flag";
        const uint32_t ns = op_sources(op);
        for (uint32_t s = 0; s < 3; s++) {
            const uint32_t w = in.w[1 + s];
            if (op == kOpTex && s == 2) {
                if (w >= kMaxTextures) return where + "sampler index out of range";
                continue;
            }
            if (s >= ns) {
                if (w != 0) return where + "unused operand is not zero";
                continue;
            }
            if (w & ~(kSrcIndexMask | kSrcConst | kSrcNeg | kSrcAbs)) return where + "reserved operand bits";
            const uint32_t idx = w & kSrcIndexMask;
            if (w & kSrcConst) {
                if (idx >= p.consts.size()) return where + "constant index out of range";
            } else {
                if (idx >= p.num_regs) return where + "register index out of range";
                if (!defined[idx]) return where + "register r" + std::to_string(idx) + " is read before it is written";
            }
        }
        if (op_writes(op)) {
            const uint32_t d = instr_dst(in.w[0]);
            const uint32_t nw = op_write_count(op);
            if (d + nw > p.num_regs) return where + "destination out of range";
            for (uint32_t k = 0; k < nw; k++) defined[d + k] = 1;
        } else if (instr_dst(in.w[0]) != 0) {
            return where + "instruction without a destination has one";
        }
    }
    for (uint32_t k = 0; k < 4; k++) {
        if (!defined[p.out_reg + k]) return "output register r" + std::to_string(p.out_reg + k) + " is never written";
    }
    return {};
}

namespace {

inline float apply_sat(float v) { return v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f; }   // NaN -> 0

inline float wrap_coord_norm(float u, uint32_t wrap) {
    if (wrap == kWrapRepeat) {
        return u - std::floor(u);
    }
    if (wrap == kWrapMirror) {
        float t = (u * 0.5f - std::floor(u * 0.5f)) * 2.0f;
        if (t >= 1.0f) t = 2.0f - t;
        return apply_sat(t);
    }
    return apply_sat(u);
}

inline int32_t wrap_texel_idx(int32_t i, int32_t n, uint32_t wrap) {
    if (n <= 1) return 0;
    if (wrap == kWrapRepeat) {
        if (i < 0) return n - 1;
        if (i >= n) return i - n;
        return i;
    }
    return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

inline void sample_tex2d(const Texture2D* textures, size_t n_textures, uint32_t sampler, float u, float v, float out[4]) {
    if (textures == nullptr || sampler >= n_textures || textures[sampler].width == 0 || textures[sampler].height == 0 ||
        textures[sampler].pixel_count() < static_cast<size_t>(textures[sampler].width) * textures[sampler].height) {
        out[0] = out[1] = out[2] = 0.0f;
        out[3] = 1.0f;
        return;
    }
    const Texture2D& tex = textures[sampler];
    const uint32_t* px_data = tex.data();
    const int32_t w = static_cast<int32_t>(tex.width);
    const int32_t h = static_cast<int32_t>(tex.height);
    const float uw = wrap_coord_norm(u, tex.wrap_s);
    const float vw = wrap_coord_norm(v, tex.wrap_t);
    constexpr float kInv255 = 1.0f / 255.0f;
    if (tex.filter == kFilterNearest) {
        const int32_t ix = wrap_texel_idx(static_cast<int32_t>(std::floor(uw * static_cast<float>(w))), w, tex.wrap_s);
        const int32_t iy = wrap_texel_idx(static_cast<int32_t>(std::floor(vw * static_cast<float>(h))), h, tex.wrap_t);
        const uint32_t px = px_data[static_cast<size_t>(iy) * tex.width + static_cast<size_t>(ix)];
        for (int ch = 0; ch < 4; ch++) out[ch] = static_cast<float>((px >> (8 * ch)) & 0xFFu) * kInv255;
        return;
    }
    const float fu = uw * static_cast<float>(w) - 0.5f;
    const float fv = vw * static_cast<float>(h) - 0.5f;
    const float x0f = std::floor(fu);
    const float y0f = std::floor(fv);
    const float fx = fu - x0f;
    const float fy = fv - y0f;
    const int32_t x0 = wrap_texel_idx(static_cast<int32_t>(x0f), w, tex.wrap_s);
    const int32_t x1 = wrap_texel_idx(static_cast<int32_t>(x0f) + 1, w, tex.wrap_s);
    const int32_t y0 = wrap_texel_idx(static_cast<int32_t>(y0f), h, tex.wrap_t);
    const int32_t y1 = wrap_texel_idx(static_cast<int32_t>(y0f) + 1, h, tex.wrap_t);
    const uint32_t c00 = px_data[static_cast<size_t>(y0) * tex.width + static_cast<size_t>(x0)];
    const uint32_t c10 = px_data[static_cast<size_t>(y0) * tex.width + static_cast<size_t>(x1)];
    const uint32_t c01 = px_data[static_cast<size_t>(y1) * tex.width + static_cast<size_t>(x0)];
    const uint32_t c11 = px_data[static_cast<size_t>(y1) * tex.width + static_cast<size_t>(x1)];
    for (int ch = 0; ch < 4; ch++) {
        const float p00 = static_cast<float>((c00 >> (8 * ch)) & 0xFFu) * kInv255;
        const float p10 = static_cast<float>((c10 >> (8 * ch)) & 0xFFu) * kInv255;
        const float p01 = static_cast<float>((c01 >> (8 * ch)) & 0xFFu) * kInv255;
        const float p11 = static_cast<float>((c11 >> (8 * ch)) & 0xFFu) * kInv255;
        const float top = std::fmaf(p10 - p00, fx, p00);
        const float bot = std::fmaf(p11 - p01, fx, p01);
        out[ch] = std::fmaf(bot - top, fy, top);
    }
}

}  // namespace

ShaderResult run_shader(const ShaderProgram& p, const float* inputs, const float* fragcoord, float* r, bool* hazard,
                        const Texture2D* textures, size_t n_textures) {
    for (uint32_t k = 0; k < p.num_inputs; k++) r[k] = inputs[k];
    if (p.fragcoord_reg >= 0) {
        for (int k = 0; k < 4; k++) r[p.fragcoord_reg + k] = fragcoord[k];
    }
    bool killed = false;
    for (const ShaderInstr& in : p.code) {
        const uint32_t op = instr_op(in.w[0]);
        float v[3] = {0.0f, 0.0f, 0.0f};
        const uint32_t ns = op_sources(op);
        for (uint32_t s = 0; s < ns; s++) {
            const uint32_t w = in.w[1 + s];
            float x = (w & kSrcConst) ? p.consts[w & kSrcIndexMask] : r[w & kSrcIndexMask];
            if (w & kSrcAbs) x = std::fabs(x);
            if (w & kSrcNeg) x = -x;
            v[s] = x;
        }
        const float a = v[0], b = v[1], c = v[2];
        if (op == kOpTex) {
            float rgba[4];
            sample_tex2d(textures, n_textures, in.w[3], a, b, rgba);
            const uint32_t dst = instr_dst(in.w[0]);
            const bool sat = (instr_flags(in.w[0]) & kFlagSat) != 0;
            for (uint32_t ch = 0; ch < 4; ch++) {
                float val = sat ? apply_sat(rgba[ch]) : rgba[ch];
                if (hazard && (!std::isfinite(val) || (val != 0.0f && std::fabs(val) < FLT_MIN))) *hazard = true;
                r[dst + ch] = val;
            }
            continue;
        }
        float d = 0.0f;
        switch (op) {
            case kOpMov: d = a; break;
            case kOpAdd: d = a + b; break;
            case kOpMul: d = a * b; break;
            case kOpMad: d = std::fmaf(a, b, c); break;
            case kOpMin: d = b < a ? b : a; break;
            case kOpMax: d = b > a ? b : a; break;
            case kOpFrc: d = a - std::floor(a); break;
            case kOpFlr: d = std::floor(a); break;
            case kOpRcp: d = 1.0f / a; break;
            case kOpRsq: d = 1.0f / std::sqrt(std::fabs(a)); break;
            case kOpSqrt: d = std::sqrt(std::fabs(a)); break;
            case kOpEx2: d = std::exp2(a); break;
            case kOpLg2: d = std::log2(std::fabs(a)); break;
            case kOpSin: d = std::sin(a); break;
            case kOpCos: d = std::cos(a); break;
            case kOpSlt: d = a < b ? 1.0f : 0.0f; break;
            case kOpSge: d = a >= b ? 1.0f : 0.0f; break;
            case kOpSeq: d = a == b ? 1.0f : 0.0f; break;
            case kOpSne: d = a != b ? 1.0f : 0.0f; break;
            case kOpCmp: d = a < 0.0f ? b : c; break;
            case kOpSel: d = a != 0.0f ? b : c; break;
            case kOpKill: killed |= a < 0.0f; continue;
            default: break;
        }
        if (instr_flags(in.w[0]) & kFlagSat) d = apply_sat(d);
        if (hazard && (!std::isfinite(d) || (d != 0.0f && std::fabs(d) < FLT_MIN))) *hazard = true;
        r[instr_dst(in.w[0])] = d;
    }
    ShaderResult out;
    for (int k = 0; k < 4; k++) out.rgba[k] = r[p.out_reg + k];
    out.killed = killed;
    return out;
}

ShaderBuilder::Src ShaderBuilder::constant(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    for (size_t i = 0; i < p_.consts.size(); i++) {
        uint32_t b;
        std::memcpy(&b, &p_.consts[i], 4);
        if (b == bits) return {static_cast<uint32_t>(i) | kSrcConst};
    }
    p_.consts.push_back(v);
    return {static_cast<uint32_t>(p_.consts.size() - 1) | kSrcConst};
}

uint32_t ShaderBuilder::emit_to(uint32_t op, uint32_t dst, Src a, Src b, Src c, bool sat) {
    ShaderInstr in;
    in.w[0] = make_word0(op, sat ? kFlagSat : 0u, dst);
    in.w[1] = a.bits;
    in.w[2] = b.bits;
    in.w[3] = c.bits;
    p_.code.push_back(in);
    return dst;
}

uint32_t ShaderBuilder::tex2d(uint32_t dst4, Src u, Src v, uint32_t sampler, bool sat) {
    ShaderInstr in;
    in.w[0] = make_word0(kOpTex, sat ? kFlagSat : 0u, dst4);
    in.w[1] = u.bits;
    in.w[2] = v.bits;
    in.w[3] = sampler;
    p_.code.push_back(in);
    return dst4;
}

void ShaderBuilder::kill(Src a) {
    ShaderInstr in;
    in.w[0] = make_word0(kOpKill, 0, 0);
    in.w[1] = a.bits;
    p_.code.push_back(in);
}

ShaderProgram ShaderBuilder::finish(uint32_t out_reg) {
    p_.out_reg = out_reg;
    return p_;
}

}  // namespace ttr
