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

bool ShaderProgram::uses_derivatives() const {
    for (const ShaderInstr& i : code) {
        const uint32_t op = instr_op(i.w[0]);
        if (op == kOpDdx || op == kOpDdy) return true;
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
        const uint32_t fl = instr_flags(in.w[0]);
        const uint32_t allowed_fl = op == kOpTex ? (kFlagSat | kFlagTexLod | kFlagTexBias | kFlagTexShadow) : kFlagSat;
        if (fl & ~allowed_fl) return where + "unknown flag";
        const uint32_t tex_mode_bits = fl & (kFlagTexLod | kFlagTexBias | kFlagTexShadow);
        if (op == kOpTex && (tex_mode_bits & (tex_mode_bits - 1u)) != 0u) return where + "mutually exclusive texture flags";
        const uint32_t ns = op_sources(op);
        for (uint32_t s = 0; s < 3; s++) {
            const uint32_t w = in.w[1 + s];
            if (op == kOpTex && s == 2) {
                if (w & 0xFFC00000u) return where + "reserved sampler bits";
                const uint32_t samp = tex_sampler_id(w);
                const uint32_t lod_op = tex_lod_operand(w);
                if (samp >= kMaxTextures) return where + "sampler index out of range";
                if (fl & (kFlagTexLod | kFlagTexBias | kFlagTexShadow)) {
                    if (lod_op & ~(kSrcIndexMask | kSrcConst | kSrcNeg | kSrcAbs)) return where + "reserved lod operand bits";
                    const uint32_t idx = lod_op & kSrcIndexMask;
                    if (lod_op & kSrcConst) {
                        if (idx >= p.consts.size()) return where + "lod constant index out of range";
                    } else {
                        if (idx >= p.num_regs) return where + "lod register index out of range";
                        if (!defined[idx]) return where + "lod register r" + std::to_string(idx) + " is read before it is written";
                    }
                } else if (lod_op != 0) {
                    return where + "unexpected lod operand on plain TEX";
                }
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

inline float decode_tex_ch(uint32_t px, int ch, bool srgb) {
    const float v = static_cast<float>((px >> (8 * ch)) & 0xFFu) * (1.0f / 255.0f);
    if (!srgb || ch == 3) return v;
    return v <= 0.04045f ? v * (1.0f / 12.92f) : std::pow((v + 0.055f) * (1.0f / 1.055f), 2.4f);
}

inline void sample_tex2d_level(const Texture2D& tex, uint32_t lvl, float uw, float vw, float out[4]) {
    const uint32_t lw = tex.level_width(lvl);
    const uint32_t lh = tex.level_height(lvl);
    const uint32_t* px_data = tex.level_data(lvl);
    if (lw == 0u || lh == 0u || px_data == nullptr || tex.level_pixel_count(lvl) < static_cast<size_t>(lw) * lh) {
        out[0] = out[1] = out[2] = 0.0f;
        out[3] = 1.0f;
        return;
    }
    const int32_t w = static_cast<int32_t>(lw);
    const int32_t h = static_cast<int32_t>(lh);
    if (tex.filter == kFilterNearest) {
        const int32_t ix = wrap_texel_idx(static_cast<int32_t>(std::floor(uw * static_cast<float>(w))), w, tex.wrap_s);
        const int32_t iy = wrap_texel_idx(static_cast<int32_t>(std::floor(vw * static_cast<float>(h))), h, tex.wrap_t);
        const uint32_t px = px_data[static_cast<size_t>(iy) * lw + static_cast<size_t>(ix)];
        for (int ch = 0; ch < 4; ch++) out[ch] = decode_tex_ch(px, ch, tex.srgb);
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
    const uint32_t c00 = px_data[static_cast<size_t>(y0) * lw + static_cast<size_t>(x0)];
    const uint32_t c10 = px_data[static_cast<size_t>(y0) * lw + static_cast<size_t>(x1)];
    const uint32_t c01 = px_data[static_cast<size_t>(y1) * lw + static_cast<size_t>(x0)];
    const uint32_t c11 = px_data[static_cast<size_t>(y1) * lw + static_cast<size_t>(x1)];
    for (int ch = 0; ch < 4; ch++) {
        const float p00 = decode_tex_ch(c00, ch, tex.srgb);
        const float p10 = decode_tex_ch(c10, ch, tex.srgb);
        const float p01 = decode_tex_ch(c01, ch, tex.srgb);
        const float p11 = decode_tex_ch(c11, ch, tex.srgb);
        const float top = std::fmaf(p10 - p00, fx, p00);
        const float bot = std::fmaf(p11 - p01, fx, p01);
        out[ch] = std::fmaf(bot - top, fy, top);
    }
}

inline void sample_tex2d_lod(
    const Texture2D* textures, size_t n_textures, uint32_t sampler, float u, float v, float lod, bool explicit_lod, float out[4]) {
    if (textures == nullptr || sampler >= n_textures || textures[sampler].width == 0 || textures[sampler].height == 0 ||
        textures[sampler].pixel_count() < static_cast<size_t>(textures[sampler].width) * textures[sampler].height) {
        out[0] = out[1] = out[2] = 0.0f;
        out[3] = 1.0f;
        return;
    }
    const Texture2D& tex = textures[sampler];
    const float uw = wrap_coord_norm(u, tex.wrap_s);
    const float vw = wrap_coord_norm(v, tex.wrap_t);
    const uint32_t max_mip = tex.num_levels() - 1u;
    if (max_mip == 0u || tex.mip_filter == kMipNone) {
        sample_tex2d_level(tex, 0u, uw, vw, out);
        return;
    }
    float lambda = explicit_lod ? lod : (lod + tex.lod_bias);
    const float lo = tex.min_lod > 0.0f ? tex.min_lod : 0.0f;
    const float hi = std::min(tex.max_lod, static_cast<float>(max_mip));
    if (!(lambda >= lo)) lambda = lo;
    if (lambda > hi) lambda = hi;
    if (tex.mip_filter == kMipNearest) {
        int32_t lvl = static_cast<int32_t>(std::floor(lambda + 0.5f));
        if (lvl < 0) lvl = 0;
        if (lvl > static_cast<int32_t>(max_mip)) lvl = static_cast<int32_t>(max_mip);
        sample_tex2d_level(tex, static_cast<uint32_t>(lvl), uw, vw, out);
        return;
    }
    int32_t l0 = static_cast<int32_t>(std::floor(lambda));
    if (l0 < 0) l0 = 0;
    if (l0 > static_cast<int32_t>(max_mip)) l0 = static_cast<int32_t>(max_mip);
    const uint32_t u0 = static_cast<uint32_t>(l0);
    const uint32_t u1 = u0 < max_mip ? u0 + 1u : max_mip;
    const float f = lambda - static_cast<float>(u0);
    if (u0 == u1 || f <= 0.0f) {
        sample_tex2d_level(tex, u0, uw, vw, out);
        return;
    }
    float c0[4], c1[4];
    sample_tex2d_level(tex, u0, uw, vw, c0);
    sample_tex2d_level(tex, u1, uw, vw, c1);
    for (int ch = 0; ch < 4; ch++) out[ch] = std::fmaf(c1[ch] - c0[ch], f, c0[ch]);
}

inline float shadow_cmp(float ref_z, float d, uint8_t func) {
    switch (func) {
        case 0: return ref_z < d ? 1.0f : 0.0f;
        case 1: return ref_z <= d ? 1.0f : 0.0f;
        case 2: return 1.0f;
        case 3: return ref_z > d ? 1.0f : 0.0f;
        case 4: return ref_z >= d ? 1.0f : 0.0f;
        case 5: return ref_z == d ? 1.0f : 0.0f;
        case 6: return ref_z != d ? 1.0f : 0.0f;
        default: return 0.0f;
    }
}

inline void sample_tex2d_shadow(
    const Texture2D* textures, size_t n_textures, uint32_t sampler, float u, float v, float ref_z, float out[4]) {
    if (textures == nullptr || sampler >= n_textures || textures[sampler].width == 0 || textures[sampler].height == 0 ||
        textures[sampler].pixel_count() < static_cast<size_t>(textures[sampler].width) * textures[sampler].height) {
        out[0] = out[1] = out[2] = out[3] = 1.0f;
        return;
    }
    const Texture2D& tex = textures[sampler];
    const float uw = wrap_coord_norm(u, tex.wrap_s);
    const float vw = wrap_coord_norm(v, tex.wrap_t);
    const int32_t W = static_cast<int32_t>(tex.width), H = static_cast<int32_t>(tex.height);
    const uint32_t* px_data = tex.data();
    const float kInv65535 = 1.0f / 65535.0f;
    float res = 0.0f;
    if (tex.filter == kFilterNearest) {
        const int32_t ix = wrap_texel_idx(static_cast<int32_t>(std::floor(uw * static_cast<float>(W))), W, tex.wrap_s);
        const int32_t iy = wrap_texel_idx(static_cast<int32_t>(std::floor(vw * static_cast<float>(H))), H, tex.wrap_t);
        const float d = static_cast<float>(px_data[static_cast<size_t>(iy) * W + static_cast<size_t>(ix)] & 0xFFFFu) * kInv65535;
        res = shadow_cmp(ref_z, d, tex.shadow_func);
    } else {
        const float fu = uw * static_cast<float>(W) - 0.5f;
        const float fv = vw * static_cast<float>(H) - 0.5f;
        const int32_t x0i = static_cast<int32_t>(std::floor(fu));
        const int32_t y0i = static_cast<int32_t>(std::floor(fv));
        const float fx = fu - static_cast<float>(x0i);
        const float fy = fv - static_cast<float>(y0i);
        const int32_t x0 = wrap_texel_idx(x0i, W, tex.wrap_s), x1 = wrap_texel_idx(x0i + 1, W, tex.wrap_s);
        const int32_t y0 = wrap_texel_idx(y0i, H, tex.wrap_t), y1 = wrap_texel_idx(y0i + 1, H, tex.wrap_t);
        const float c00 = shadow_cmp(ref_z, static_cast<float>(px_data[static_cast<size_t>(y0) * W + static_cast<size_t>(x0)] & 0xFFFFu) * kInv65535, tex.shadow_func);
        const float c10 = shadow_cmp(ref_z, static_cast<float>(px_data[static_cast<size_t>(y0) * W + static_cast<size_t>(x1)] & 0xFFFFu) * kInv65535, tex.shadow_func);
        const float c01 = shadow_cmp(ref_z, static_cast<float>(px_data[static_cast<size_t>(y1) * W + static_cast<size_t>(x0)] & 0xFFFFu) * kInv65535, tex.shadow_func);
        const float c11 = shadow_cmp(ref_z, static_cast<float>(px_data[static_cast<size_t>(y1) * W + static_cast<size_t>(x1)] & 0xFFFFu) * kInv65535, tex.shadow_func);
        const float top = std::fmaf(c10 - c00, fx, c00);
        const float bot = std::fmaf(c11 - c01, fx, c01);
        res = std::fmaf(bot - top, fy, top);
    }
    out[0] = out[1] = out[2] = out[3] = res;
}

inline float eval_src_val(uint32_t w, const ShaderProgram& p, const float* r) {
    float x = (w & kSrcConst) ? p.consts[w & kSrcIndexMask] : r[w & kSrcIndexMask];
    if (w & kSrcAbs) x = std::fabs(x);
    if (w & kSrcNeg) x = -x;
    return x;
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
            const uint32_t fl = instr_flags(in.w[0]);
            const uint32_t samp = tex_sampler_id(in.w[3]);
            const bool is_txl = (fl & kFlagTexLod) != 0u;
            const bool is_txb = (fl & kFlagTexBias) != 0u;
            const bool is_shd = (fl & kFlagTexShadow) != 0u;
            const float arg3 = (is_txl || is_txb || is_shd) ? eval_src_val(tex_lod_operand(in.w[3]), p, r) : 0.0f;
            float rgba[4];
            if (is_shd) sample_tex2d_shadow(textures, n_textures, samp, a, b, arg3, rgba);
            else sample_tex2d_lod(textures, n_textures, samp, a, b, arg3, is_txl, rgba);
            const uint32_t dst = instr_dst(in.w[0]);
            const bool sat = (fl & kFlagSat) != 0;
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
            case kOpDdx: case kOpDdy: d = 0.0f; break;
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

void run_shader_quad(
    const ShaderProgram& p, const float* inputs4[4], const float* fragcoord4[4], float* scratch4,
    ShaderResult out[4], const Texture2D* textures, size_t n_textures) {
    float* rq[4] = {
        scratch4 + 0 * p.num_regs, scratch4 + 1 * p.num_regs,
        scratch4 + 2 * p.num_regs, scratch4 + 3 * p.num_regs,
    };
    bool killed[4] = {false, false, false, false};
    for (int q = 0; q < 4; q++) {
        for (uint32_t k = 0; k < p.num_inputs; k++) rq[q][k] = inputs4[q][k];
        if (p.fragcoord_reg >= 0) {
            for (int k = 0; k < 4; k++) rq[q][p.fragcoord_reg + k] = fragcoord4[q][k];
        }
    }
    for (const ShaderInstr& in : p.code) {
        const uint32_t op = instr_op(in.w[0]);
        const uint32_t fl = instr_flags(in.w[0]);
        if (op == kOpDdx || op == kOpDdy) {
            const uint32_t dst = instr_dst(in.w[0]);
            const bool sat = (fl & kFlagSat) != 0u;
            float aq[4];
            for (int q = 0; q < 4; q++) aq[q] = eval_src_val(in.w[1], p, rq[q]);
            for (int q = 0; q < 4; q++) {
                const float d = (op == kOpDdx) ? (aq[q | 1] - aq[q & ~1]) : (aq[q | 2] - aq[q & ~2]);
                rq[q][dst] = sat ? apply_sat(d) : d;
            }
            continue;
        }
        if (op == kOpTex) {
            const uint32_t samp = tex_sampler_id(in.w[3]);
            const bool is_txl = (fl & kFlagTexLod) != 0u;
            const bool is_txb = (fl & kFlagTexBias) != 0u;
            const bool is_shd = (fl & kFlagTexShadow) != 0u;
            const uint32_t dst = instr_dst(in.w[0]);
            const bool sat = (fl & kFlagSat) != 0u;
            float uq[4], vq[4], lod_arg[4];
            for (int q = 0; q < 4; q++) {
                uq[q] = eval_src_val(in.w[1], p, rq[q]);
                vq[q] = eval_src_val(in.w[2], p, rq[q]);
                lod_arg[q] = (is_txl || is_txb || is_shd) ? eval_src_val(tex_lod_operand(in.w[3]), p, rq[q]) : 0.0f;
            }
            if (is_shd) {
                for (int q = 0; q < 4; q++) {
                    float rgba[4];
                    sample_tex2d_shadow(textures, n_textures, samp, uq[q], vq[q], lod_arg[q], rgba);
                    for (uint32_t ch = 0; ch < 4; ch++) rq[q][dst + ch] = sat ? apply_sat(rgba[ch]) : rgba[ch];
                }
                continue;
            }
            const float fw = (textures != nullptr && samp < n_textures) ? static_cast<float>(textures[samp].width) : 1.0f;
            const float fh = (textures != nullptr && samp < n_textures) ? static_cast<float>(textures[samp].height) : 1.0f;
            for (int q = 0; q < 4; q++) {
                float lod = lod_arg[q];
                if (!is_txl) {
                    const float dudx = (uq[q ^ 1] - uq[q]) * fw;
                    const float dvdx = (vq[q ^ 1] - vq[q]) * fh;
                    const float dudy = (uq[q ^ 2] - uq[q]) * fw;
                    const float dvdy = (vq[q ^ 2] - vq[q]) * fh;
                    const float rho2 = std::max(dudx * dudx + dvdx * dvdx, dudy * dudy + dvdy * dvdy);
                    const float impl_lod = rho2 > 1e-18f ? 0.5f * std::log2(rho2) : -16.0f;
                    lod = impl_lod + (is_txb ? lod_arg[q] : 0.0f);
                }
                float rgba[4];
                sample_tex2d_lod(textures, n_textures, samp, uq[q], vq[q], lod, is_txl, rgba);
                for (uint32_t ch = 0; ch < 4; ch++) rq[q][dst + ch] = sat ? apply_sat(rgba[ch]) : rgba[ch];
            }
            continue;
        }
        const uint32_t ns = op_sources(op);
        for (int q = 0; q < 4; q++) {
            float v[3] = {0.0f, 0.0f, 0.0f};
            for (uint32_t s = 0; s < ns; s++) v[s] = eval_src_val(in.w[1 + s], p, rq[q]);
            const float a = v[0], b = v[1], c = v[2];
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
                case kOpKill: killed[q] |= a < 0.0f; continue;
                default: break;
            }
            if (fl & kFlagSat) d = apply_sat(d);
            rq[q][instr_dst(in.w[0])] = d;
        }
    }
    for (int q = 0; q < 4; q++) {
        for (int k = 0; k < 4; k++) out[q].rgba[k] = rq[q][p.out_reg + k];
        out[q].killed = killed[q];
    }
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
    in.w[3] = tex_pack_w3(sampler);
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
