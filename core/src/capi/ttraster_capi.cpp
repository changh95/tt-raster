// SPDX-License-Identifier: Apache-2.0
//
// The C interface of the renderer core: contexts and frames (core/include/ttraster/ttraster.h).

#include "tensix/kernels/raster_layout.h"
#include "ttraster/ttraster.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "ttraster/backend.h"
#include "ttraster/frame.h"
#include "ttraster/parallel.h"
#include "ttraster/remote.h"
#ifdef TT_RASTER_WITH_TENSIX
#include "tensix/tensix_backend.h"
#endif

namespace {
thread_local std::string g_error;
}

extern "C" {

const char* ttr_last_error(void) { return g_error.c_str(); }

// ---- Raster API ----------------------------------------------------------------------------------------

struct ttr_context {
    std::unique_ptr<ttr::Backend> backend;
    ttr::Frame frame;
    bool open = false;
    bool ended = false;       // the last frame was rendered; its triangles are still in `frame` (ttr_frame_depth renders it again)
    std::string report;
    size_t table_words = 0;   // size of the device's program table for the frame's shaders (raster_layout.h)
    uint32_t cur_viewport = 0;
    bool scissor_empty = false;
    bool color_write = true;
    uint8_t cur_blend_ex = 0; // 0: use ttr_state::blend; 1..16: frame.blends[cur_blend_ex - 1]
};

ttr_context* ttr_context_create(const char* backend, uint32_t n_chips) {
    try {
        auto c = std::make_unique<ttr_context>();
        const std::string b = backend ? backend : "reference";
        if (b == "reference") {
            c->backend = std::make_unique<ttr::ReferenceBackend>();
        } else if (b == "remote" || (b == "tensix" && std::getenv("TTR_SERVER") != nullptr && std::getenv("TTR_SERVER")[0] != '\0')) {
            // A device server (tools/ttr_serverd) owns the chip; this process never opens one (and falls back to the CPU if it is gone).
            c->backend = std::make_unique<ttr::RemoteBackend>();
        } else if (b == "tensix") {
#ifdef TT_RASTER_WITH_TENSIX
            c->backend = ttr::make_tensix_backend(n_chips == 0 ? 1 : n_chips);
#else
            g_error = "this libttraster was built without Tensix support";
            return nullptr;
#endif
        } else {
            g_error = "unknown backend '" + b + "'";
            return nullptr;
        }
        return c.release();
    } catch (const std::exception& e) {
        g_error = e.what();
        return nullptr;
    }
}

void ttr_context_destroy(ttr_context* ctx) { delete ctx; }
const char* ttr_context_report(ttr_context* ctx) { return ctx->report.c_str(); }

int ttr_frame_begin(
    ttr_context* ctx, uint32_t width, uint32_t height, const float clear_color[4], float clear_depth, int depth_func) {
    if (width == 0 || height == 0 || width > static_cast<uint32_t>(ttr::kMaxTargetSize) || height > static_cast<uint32_t>(ttr::kMaxTargetSize)) {
        g_error = "frame size must be 1 to 2048 pixels in each direction";
        return -1;
    }
    ctx->frame.width = width;
    ctx->frame.height = height;
    std::memcpy(ctx->frame.clear_color, clear_color, 4 * sizeof(float));
    ctx->frame.clear_depth = clear_depth;
    ctx->frame.depth_func = (depth_func >= 0 && depth_func <= TTR_DEPTH_NEVER)
                                ? static_cast<ttr::DepthFunc>(depth_func)
                                : ttr::DepthFunc::LessEqual;
    ctx->frame.cull = ttr::CullMode::None;
    ctx->frame.triangles.clear();   // keeps the capacity
    ctx->frame.viewports.clear();
    ctx->frame.shaders.clear();
    ctx->frame.attrs.clear();
    ctx->frame.textures.clear();
    ctx->frame.blends.clear();
    ctx->frame.target_format = ttr::TargetFormat::Rgba8;
    ctx->table_words = 0;
    ctx->cur_viewport = 0;
    ctx->scissor_empty = false;
    ctx->color_write = true;
    ctx->cur_blend_ex = 0;
    ctx->open = true;
    ctx->ended = false;
    return 0;
}

int ttr_frame_set_target_format(ttr_context* ctx, int format) {
    if (!ctx->open) {
        g_error = "ttr_frame_set_target_format outside a frame";
        return -1;
    }
    if (format < TTR_TARGET_RGBA8 || format > TTR_TARGET_RGBA16F) {
        g_error = "invalid target format";
        return -1;
    }
    ctx->frame.target_format = static_cast<ttr::TargetFormat>(format);
    return 0;
}

int ttr_frame_set_scissor(ttr_context* ctx, int32_t x, int32_t y, int32_t width, int32_t height) {
    if (!ctx->open) {
        g_error = "ttr_frame_set_scissor outside a frame";
        return -1;
    }
    const int32_t fw = static_cast<int32_t>(ctx->frame.width);
    const int32_t fh = static_cast<int32_t>(ctx->frame.height);
    const int32_t x0 = std::max<int32_t>(0, x);
    const int32_t y0 = std::max<int32_t>(0, y);
    const int32_t x1 = std::min<int32_t>(fw, x + width);
    const int32_t y1 = std::min<int32_t>(fh, y + height);
    if (x1 <= x0 || y1 <= y0) {
        ctx->scissor_empty = true;
        return 0;
    }
    ctx->scissor_empty = false;
    const ttr::Viewport vp{x0, y0, x1 - x0, y1 - y0};
    if (ctx->frame.viewports.empty()) {
        if (x0 == 0 && y0 == 0 && vp.width == fw && vp.height == fh) {
            ctx->cur_viewport = 0;
            return 0;
        }
        // Keep viewport 0 as the full frame so earlier unscissored triangles stay unchanged.
        ctx->frame.viewports.push_back(ttr::Viewport{0, 0, fw, fh});
    }
    for (size_t i = 0; i < ctx->frame.viewports.size(); i++) {
        const ttr::Viewport& e = ctx->frame.viewports[i];
        if (e.x == vp.x && e.y == vp.y && e.width == vp.width && e.height == vp.height) {
            ctx->cur_viewport = static_cast<uint32_t>(i);
            return 0;
        }
    }
    ctx->frame.viewports.push_back(vp);
    ctx->cur_viewport = static_cast<uint32_t>(ctx->frame.viewports.size() - 1);
    return 0;
}

int ttr_frame_set_color_mask(ttr_context* ctx, uint32_t mask) {
    if (!ctx->open) {
        g_error = "ttr_frame_set_color_mask outside a frame";
        return -1;
    }
    if (mask != 0x0u && mask != 0xFu) {
        g_error = "only colour mask 0x0 (depth-only) and 0xF (RGBA) are supported";
        return -1;
    }
    ctx->color_write = (mask == 0xFu);
    return 0;
}

int ttr_frame_set_blend_ex(ttr_context* ctx, const ttr_blend_desc* desc) {
    if (!ctx->open) {
        g_error = "ttr_frame_set_blend_ex outside a frame";
        return -1;
    }
    if (desc == nullptr) {
        ctx->cur_blend_ex = 0;
        return 0;
    }
    if (desc->rgb_src < 0 || desc->rgb_src > TTR_BF_SRC_ALPHA_SATURATE ||
        desc->rgb_dst < 0 || desc->rgb_dst > TTR_BF_SRC_ALPHA_SATURATE ||
        desc->rgb_op < 0 || desc->rgb_op > TTR_BOP_MAX ||
        desc->alpha_src < 0 || desc->alpha_src > TTR_BF_SRC_ALPHA_SATURATE ||
        desc->alpha_dst < 0 || desc->alpha_dst > TTR_BF_SRC_ALPHA_SATURATE ||
        desc->alpha_op < 0 || desc->alpha_op > TTR_BOP_MAX) {
        g_error = "invalid blend descriptor";
        return -1;
    }
    ttr::BlendDesc b;
    b.rgb_src = static_cast<ttr::BlendFactor>(desc->rgb_src);
    b.rgb_dst = static_cast<ttr::BlendFactor>(desc->rgb_dst);
    b.rgb_op = static_cast<ttr::BlendOp>(desc->rgb_op);
    b.alpha_src = static_cast<ttr::BlendFactor>(desc->alpha_src);
    b.alpha_dst = static_cast<ttr::BlendFactor>(desc->alpha_dst);
    b.alpha_op = static_cast<ttr::BlendOp>(desc->alpha_op);
    std::memcpy(b.const_color, desc->const_color, sizeof b.const_color);
    for (size_t i = 0; i < ctx->frame.blends.size(); i++) {
        const ttr::BlendDesc& e = ctx->frame.blends[i];
        if (e.rgb_src == b.rgb_src && e.rgb_dst == b.rgb_dst && e.rgb_op == b.rgb_op &&
            e.alpha_src == b.alpha_src && e.alpha_dst == b.alpha_dst && e.alpha_op == b.alpha_op &&
            std::memcmp(e.const_color, b.const_color, sizeof b.const_color) == 0) {
            ctx->cur_blend_ex = static_cast<uint8_t>(i + 1);
            return 0;
        }
    }
    if (ctx->frame.blends.size() >= ttr::kMaxBlends) {
        g_error = "too many custom blend states in frame";
        return -1;
    }
    ctx->frame.blends.push_back(b);
    ctx->cur_blend_ex = static_cast<uint8_t>(ctx->frame.blends.size());
    return 0;
}

namespace {

// Append triangles to the open frame. shader == 0: fixed function (vertex colours); otherwise `attrs` holds the varyings.
int append_triangles(
    ttr_context* ctx, const ttr_vertex* verts, uint32_t n_triangles, int shading, int cull, const ttr_state* state,
    uint32_t shader, const float* attrs) {
    if (!ctx->open) {
        g_error = "triangles outside a frame";
        return -1;
    }
    if (ctx->scissor_empty) {
        return 0;
    }
    // Culling is per frame in the rasterizer: draws with different cull modes cannot share a frame, so the
    // caller must end the frame (or the driver must cull before submitting). Mixed modes are refused.
    const ttr::CullMode mode = cull == TTR_CULL_POSITIVE_AREA ? ttr::CullMode::Positive
                               : cull == TTR_CULL_NEGATIVE_AREA ? ttr::CullMode::Negative : ttr::CullMode::None;
    if (!ctx->frame.triangles.empty() && ctx->frame.cull != mode) {
        g_error = "all triangles of a frame must use the same cull mode";
        return -1;
    }
    uint32_t n_in = 0;
    if (shader != 0) {
        if (shader > ctx->frame.shaders.size()) {
            g_error = "unknown shader id";
            return -1;
        }
        n_in = ctx->frame.shaders[shader - 1].num_inputs;
        if (n_in != 0 && attrs == nullptr) {
            g_error = "shader triangles need their varyings";
            return -1;
        }
    }
    ctx->frame.cull = mode;
    const size_t base = ctx->frame.triangles.size();
    ctx->frame.triangles.resize(base + n_triangles);
    for (uint32_t t = 0; t < n_triangles; t++) {
        ttr::Triangle& tri = ctx->frame.triangles[base + t];
        tri.viewport = ctx->cur_viewport;
        tri.flat = shading == TTR_SHADE_FLAT && shader == 0;
        tri.perspective = shading == TTR_SHADE_PERSPECTIVE;
        if (state || !ctx->color_write || ctx->cur_blend_ex != 0) {
            tri.own_state = true;
            if (state) {
                tri.depth_func = (state->depth_func >= 0 && state->depth_func <= TTR_DEPTH_NEVER)
                                     ? static_cast<ttr::DepthFunc>(state->depth_func)
                                     : ttr::DepthFunc::LessEqual;
                tri.depth_write = state->depth_write != 0;
                tri.blend = static_cast<ttr::BlendMode>(state->blend >= 0 && state->blend <= TTR_BLEND_ALPHA_ADD ? state->blend : 0);
            } else {
                tri.depth_func = ctx->frame.depth_func;
                tri.depth_write = true;
                tri.blend = ttr::BlendMode::None;
            }
            tri.color_write = ctx->color_write;
            tri.blend_ex = ctx->cur_blend_ex;
        }
        for (int k = 0; k < 3; k++) {
            const ttr_vertex& v = verts[3 * t + k];
            tri.v[k].x = v.x;
            tri.v[k].y = v.y;
            tri.v[k].z = v.z;
            tri.v[k].rhw = v.rhw;
            std::memcpy(tri.v[k].color, v.color, sizeof v.color);
        }
        if (shader != 0) {
            tri.shader = static_cast<uint16_t>(shader);
            tri.attr_offset = static_cast<uint32_t>(ctx->frame.attrs.size());
            ctx->frame.attrs.insert(ctx->frame.attrs.end(), attrs + static_cast<size_t>(t) * 3 * n_in, attrs + static_cast<size_t>(t + 1) * 3 * n_in);
        }
    }
    return 0;
}

bool same_program(const ttr::ShaderProgram& a, const ttr::ShaderProgram& b) {
    if (a.num_inputs != b.num_inputs || a.num_regs != b.num_regs || a.out_reg != b.out_reg || a.fragcoord_reg != b.fragcoord_reg ||
        a.code.size() != b.code.size() || a.consts.size() != b.consts.size()) {
        return false;
    }
    for (size_t i = 0; i < a.code.size(); i++) {
        if (std::memcmp(a.code[i].w, b.code[i].w, sizeof a.code[i].w) != 0) return false;
    }
    return a.consts.empty() || std::memcmp(a.consts.data(), b.consts.data(), a.consts.size() * sizeof(float)) == 0;
}

}  // namespace

int ttr_frame_triangles(
    ttr_context* ctx, const ttr_vertex* verts, uint32_t n_triangles, int shading, int cull, const ttr_state* state) {
    return append_triangles(ctx, verts, n_triangles, shading, cull, state, 0, nullptr);
}

int ttr_frame_triangles_shaded(
    ttr_context* ctx, const ttr_vertex* verts, uint32_t n_triangles, uint32_t shader, const float* attrs, int perspective,
    int cull, const ttr_state* state) {
    return append_triangles(ctx, verts, n_triangles, perspective ? TTR_SHADE_PERSPECTIVE : TTR_SHADE_LINEAR, cull, state, shader, attrs);
}

uint32_t ttr_frame_shader(ttr_context* ctx, const ttr_shader_desc* desc) {
    try {
        if (!ctx->open) {
            g_error = "ttr_frame_shader outside a frame";
            return 0;
        }
        ttr::ShaderProgram p;
        p.code.resize(desc->n_instr);
        for (uint32_t i = 0; i < desc->n_instr; i++) {
            std::memcpy(p.code[i].w, desc->code + static_cast<size_t>(i) * TTR_INSTR_WORDS, sizeof p.code[i].w);
        }
        p.consts.assign(desc->consts, desc->consts + desc->n_consts);
        p.num_inputs = desc->num_inputs;
        p.num_regs = desc->num_regs;
        p.out_reg = desc->out_reg;
        p.fragcoord_reg = desc->fragcoord_reg;
        for (size_t k = 0; k < ctx->frame.shaders.size(); k++) {
            if (same_program(ctx->frame.shaders[k], p)) return static_cast<uint32_t>(k + 1);
        }
        const std::string err = ttr::validate_shader(p);
        if (!err.empty()) {
            g_error = "invalid shader: " + err;
            return 0;
        }
        // The device's program table (raster_layout.h): a header word, a directory entry per program, code and constants.
        const size_t words = ctx->table_words == 0 ? ttr::layout::kTabDirectory : ctx->table_words;
        const size_t add = ttr::layout::kTabEntryWords + p.code.size() * TTR_INSTR_WORDS + p.consts.size();
        const size_t blend_reserve = static_cast<size_t>(ttr::kMaxBlends) * ttr::layout::kBlendDescWords;
        if (words + add + blend_reserve > static_cast<size_t>(ttr::layout::kMaxTablePages) * ttr::layout::kTileWords || ctx->frame.shaders.size() >= 65535) {
            g_error = "the shader programs of the frame do not fit the program table";
            return 0;
        }
        ctx->table_words = words + add;
        ctx->frame.shaders.push_back(std::move(p));
        return static_cast<uint32_t>(ctx->frame.shaders.size());
    } catch (const std::exception& e) {
        g_error = e.what();
        return 0;
    }
}

uint32_t ttr_frame_texture_mips(ttr_context* ctx, const ttr_texture_desc* desc, const ttr_texture_mips_desc* mips) {
    try {
        if (!ctx->open) {
            g_error = "ttr_frame_texture outside a frame";
            return UINT32_MAX;
        }
        if (desc == nullptr || desc->width == 0 || desc->height == 0 ||
            desc->width > 4096u || desc->height > 4096u) {
            g_error = "texture size must be 1 to 4096 pixels in each direction";
            return UINT32_MAX;
        }
        if (ctx->frame.textures.size() >= ttr::shader::kMaxTextures) {
            g_error = "too many textures in frame";
            return UINT32_MAX;
        }
        if (desc->wrap_s > TTR_WRAP_MIRROR || desc->wrap_t > TTR_WRAP_MIRROR || desc->filter > TTR_FILTER_LINEAR) {
            g_error = "invalid texture wrap or filter mode";
            return UINT32_MAX;
        }
        const uint8_t* base_rgba = desc->rgba;
        uint32_t base_stride = desc->stride_bytes != 0 ? desc->stride_bytes : desc->width * 4u;
        if (mips != nullptr && mips->n_levels > 0 && mips->level_rgba != nullptr && mips->level_rgba[0] != nullptr) {
            base_rgba = mips->level_rgba[0];
            if (mips->level_strides != nullptr && mips->level_strides[0] != 0) base_stride = mips->level_strides[0];
        }
        if (base_rgba == nullptr) {
            g_error = "texture level 0 pixels are null";
            return UINT32_MAX;
        }
        ttr::Texture2D tex;
        tex.width = desc->width;
        tex.height = desc->height;
        tex.wrap_s = desc->wrap_s;
        tex.wrap_t = desc->wrap_t;
        tex.filter = desc->filter;
        tex.srgb = (desc->flags & TTR_TEX_SRGB) != 0;
        tex.is_array = (desc->flags & TTR_TEX_ARRAY) != 0;
        tex.is_shadow = (desc->flags & TTR_TEX_SHADOW) != 0;
        tex.shadow_func = static_cast<uint8_t>((desc->flags >> TTR_TEX_COMPARE_SHIFT) & 7u);
        tex.cache_key = desc->cache_key;
        if ((desc->flags & TTR_TEX_BORROW) != 0 && base_stride == desc->width * 4u &&
            (reinterpret_cast<uintptr_t>(base_rgba) & 3u) == 0u) {
            tex.pixels_ptr = reinterpret_cast<const uint32_t*>(base_rgba);
        } else {
            tex.pixels.resize(static_cast<size_t>(desc->width) * desc->height);
            for (uint32_t y = 0; y < desc->height; y++) {
                std::memcpy(&tex.pixels[static_cast<size_t>(y) * desc->width], base_rgba + static_cast<size_t>(y) * base_stride,
                            static_cast<size_t>(desc->width) * 4u);
            }
        }
        if (mips != nullptr && mips->n_levels > 1) {
            if (mips->mip_filter > TTR_MIP_LINEAR || mips->level_rgba == nullptr) {
                g_error = "invalid mipmap descriptor";
                return UINT32_MAX;
            }
            tex.mip_filter = mips->mip_filter;
            tex.min_lod = mips->min_lod;
            tex.max_lod = mips->max_lod;
            tex.lod_bias = mips->lod_bias;
            const uint32_t nl = std::min<uint32_t>(mips->n_levels, ttr::shader::kMaxMipLevels);
            tex.mips.resize(nl - 1u);
            uint32_t mw = desc->width, mh = desc->height;
            for (uint32_t l = 1; l < nl; l++) {
                if (!tex.is_array) {
                    mw = std::max(1u, mw >> 1);
                    mh = std::max(1u, mh >> 1);
                }
                const uint8_t* lptr = mips->level_rgba[l];
                if (lptr == nullptr) {
                    g_error = "null mip level pointer";
                    return UINT32_MAX;
                }
                const uint32_t lstride = (mips->level_strides != nullptr && mips->level_strides[l] != 0)
                                             ? mips->level_strides[l]
                                             : mw * 4u;
                ttr::TexMip& m = tex.mips[l - 1u];
                m.width = mw;
                m.height = mh;
                if ((desc->flags & TTR_TEX_BORROW) != 0 && lstride == mw * 4u &&
                    (reinterpret_cast<uintptr_t>(lptr) & 3u) == 0u) {
                    m.pixels_ptr = reinterpret_cast<const uint32_t*>(lptr);
                } else {
                    m.pixels.resize(static_cast<size_t>(mw) * mh);
                    for (uint32_t y = 0; y < mh; y++) {
                        std::memcpy(&m.pixels[static_cast<size_t>(y) * mw], lptr + static_cast<size_t>(y) * lstride,
                                    static_cast<size_t>(mw) * 4u);
                    }
                }
            }
        }
        ctx->frame.textures.push_back(std::move(tex));
        return static_cast<uint32_t>(ctx->frame.textures.size() - 1);
    } catch (const std::exception& e) {
        g_error = e.what();
        return UINT32_MAX;
    }
}

uint32_t ttr_frame_texture(ttr_context* ctx, const ttr_texture_desc* desc) {
    return ttr_frame_texture_mips(ctx, desc, nullptr);
}

namespace {

// Copy rows of a rendered plane into the caller's buffer on the worker pool. `color` fixes up the packed RGBA8 words
// (R in the low byte) for the destination format on the way; the depth plane is copied as it is.
inline uint32_t pack_rgb10a2_from_f16(uint32_t rg, uint32_t ba, bool opaque) {
    auto qn = [](float v, float mx) -> uint32_t {
        if (!(v > 0.0f)) return 0u;
        if (v >= 1.0f) return static_cast<uint32_t>(mx);
        return static_cast<uint32_t>(std::floor(v * mx + 0.5f));
    };
    const uint32_t r = qn(ttr::f16_to_float(static_cast<uint16_t>(rg & 0xFFFFu)), 1023.0f);
    const uint32_t g = qn(ttr::f16_to_float(static_cast<uint16_t>(rg >> 16)), 1023.0f);
    const uint32_t b = qn(ttr::f16_to_float(static_cast<uint16_t>(ba & 0xFFFFu)), 1023.0f);
    const uint32_t a = opaque ? 3u : qn(ttr::f16_to_float(static_cast<uint16_t>(ba >> 16)), 3.0f);
    return r | (g << 10) | (b << 20) | (a << 30);
}

void copy_planes(
    const ttr::Framebuffer& fb, ttr::TargetFormat fmt, uint32_t width, uint32_t height, uint8_t* rgba, uint32_t pitch,
    uint32_t color_flags, float* depth, int flip_y) {
    constexpr uint32_t kRowsPerItem = 32;
    const size_t items = (height + kRowsPerItem - 1) / kRowsPerItem;
    ttr::parallel_for(items, 0, [&](size_t item) {
        const uint32_t y0 = static_cast<uint32_t>(item) * kRowsPerItem, y1 = std::min(height, y0 + kRowsPerItem);
        for (uint32_t y = y0; y < y1; y++) {
            const uint32_t src_y = flip_y ? height - 1 - y : y;
            if (rgba) {
                const uint32_t* src = &fb.color[fb.index(0, src_y)];
                uint8_t* dst = rgba + static_cast<size_t>(y) * pitch;
                if (fmt == ttr::TargetFormat::Rgba16F && !fb.color_hi.empty()) {
                    const uint32_t* src_hi = &fb.color_hi[fb.index(0, src_y)];
                    uint32_t* out32 = reinterpret_cast<uint32_t*>(dst);
                    const bool swap_rb = (color_flags & TTR_OUT_SWAP_RB) != 0u;
                    const bool opaque = (color_flags & TTR_OUT_OPAQUE) != 0u;
                    if (color_flags & TTR_OUT_RGB10A2) {
                        for (uint32_t x = 0; x < width; x++) {
                            out32[x] = pack_rgb10a2_from_f16(src[x], src_hi[x], opaque);
                        }
                    } else if (color_flags & TTR_OUT_R11G11B10F) {
                        for (uint32_t x = 0; x < width; x++) {
                            out32[x] = ttr::pack_r11g11b10f_from_f16(src[x], src_hi[x]);
                        }
                    } else {
                        for (uint32_t x = 0; x < width; x++) {
                            uint32_t rg = src[x], ba = src_hi[x];
                            if (swap_rb) {
                                const uint32_t r = rg & 0xFFFFu, g = rg >> 16, b = ba & 0xFFFFu, a = ba >> 16;
                                rg = b | (g << 16);
                                ba = r | (a << 16);
                            }
                            if (opaque) ba = (ba & 0xFFFFu) | (0x3C00u << 16);
                            out32[2 * x + 0] = rg;
                            out32[2 * x + 1] = ba;
                        }
                    }
                } else if (color_flags == 0) {
                    std::memcpy(dst, src, static_cast<size_t>(width) * 4);
                } else {
                    const uint32_t opaque = (color_flags & TTR_OUT_OPAQUE) ? 0xff000000u : 0u;
                    uint32_t* out = reinterpret_cast<uint32_t*>(dst);
                    if (color_flags & TTR_OUT_SWAP_RB) {
                        for (uint32_t x = 0; x < width; x++) {
                            const uint32_t c = src[x];
                            out[x] = ((c & 0xffu) << 16) | (c & 0xff00u) | ((c >> 16) & 0xffu) | (c & 0xff000000u) | opaque;
                        }
                    } else {
                        for (uint32_t x = 0; x < width; x++) out[x] = src[x] | opaque;
                    }
                }
            }
            if (depth) {
                std::memcpy(depth + static_cast<size_t>(y) * width, &fb.depth[fb.index(0, src_y)], static_cast<size_t>(width) * 4);
            }
        }
    });
}

}  // namespace

namespace {

// Depth rows into a driver's surface (ttr_depth_target): float as it is, unorm formats rounded like the drivers do (double: 1.0 * 16777215 + 0.5
// must not round up to 2^24), stencil bits of the combined formats kept.
void write_depth_rows(const ttr::Framebuffer& fb, uint32_t width, uint32_t height, const ttr_depth_target& d, int flip_y) {
    constexpr uint32_t kRowsPerItem = 32;
    const size_t items = (height + kRowsPerItem - 1) / kRowsPerItem;
    ttr::parallel_for(items, 0, [&](size_t item) {
        const uint32_t y0 = static_cast<uint32_t>(item) * kRowsPerItem, y1 = std::min(height, y0 + kRowsPerItem);
        for (uint32_t y = y0; y < y1; y++) {
            const uint32_t src_y = flip_y ? height - 1 - y : y;
            const float* src = &fb.depth[fb.index(0, src_y)];
            uint8_t* row = d.data + static_cast<size_t>(y) * d.stride_bytes;
            if (d.format == TTR_DEPTH_F32) {
                std::memcpy(row, src, static_cast<size_t>(width) * 4);
                continue;
            }
            if (d.format == TTR_DEPTH_F32_S8X24) {
                for (uint32_t x = 0; x < width; x++) std::memcpy(row + static_cast<size_t>(x) * 8u, &src[x], 4);
                continue;
            }
            uint32_t* d32 = reinterpret_cast<uint32_t*>(row);
            uint16_t* d16 = reinterpret_cast<uint16_t*>(row);
            for (uint32_t x = 0; x < width; x++) {
                const double z = src[x] < 0.0f ? 0.0 : src[x] > 1.0f ? 1.0 : static_cast<double>(src[x]);
                switch (d.format) {
                    case TTR_DEPTH_U32: d32[x] = static_cast<uint32_t>(z * 4294967295.0 + 0.5); break;
                    case TTR_DEPTH_U16: d16[x] = static_cast<uint16_t>(z * 65535.0 + 0.5); break;
                    case TTR_DEPTH_U24_LOW: d32[x] = (d32[x] & 0xff000000u) | static_cast<uint32_t>(z * 16777215.0 + 0.5); break;
                    case TTR_DEPTH_U24_HIGH: d32[x] = (d32[x] & 0xffu) | (static_cast<uint32_t>(z * 16777215.0 + 0.5) << 8); break;
                    case TTR_DEPTH_U24_LOW_X: d32[x] = static_cast<uint32_t>(z * 16777215.0 + 0.5); break;
                    case TTR_DEPTH_U24_HIGH_X: d32[x] = static_cast<uint32_t>(z * 16777215.0 + 0.5) << 8; break;
                    default: break;
                }
            }
        }
    });
}

}  // namespace

int ttr_frame_end_depth(
    ttr_context* ctx, uint8_t* rgba, uint32_t stride_bytes, uint32_t color_flags, const ttr_depth_target* depth, int flip_y) {
    try {
        if (!ctx->open) {
            g_error = "ttr_frame_end outside a frame";
            return -1;
        }
        ctx->open = false;
        const ttr::Frame& f = ctx->frame;
        const uint32_t bpp = (f.target_format == ttr::TargetFormat::Rgba16F && !(color_flags & (TTR_OUT_RGB10A2 | TTR_OUT_R11G11B10F))) ? 8u : 4u;
        const uint32_t pitch = stride_bytes != 0 ? stride_bytes : f.width * bpp;
        const auto t0 = std::chrono::steady_clock::now();
        ttr::DirectOutput dout;
        dout.rgba = rgba;
        dout.rgba_stride = pitch;
        dout.color_flags = color_flags;
        if (depth != nullptr) {
            dout.depth = depth->data;
            dout.depth_stride = depth->stride_bytes;
            dout.depth_format = depth->format;
        }
        dout.flip_y = flip_y != 0;
        if (ctx->backend->render_direct(f, dout)) {
            const auto t1 = std::chrono::steady_clock::now();
            ctx->report = ctx->backend->report();
            ctx->ended = true;
            char buf[96];
            std::snprintf(buf, sizeof buf, " | render %.1f copy-out 0.0 ms",
                          std::chrono::duration<double, std::milli>(t1 - t0).count());
            ctx->report += buf;
            return 0;
        }
        const uint32_t planes = (rgba || !depth ? ttr::kRenderColor : 0u) | (depth ? ttr::kRenderDepth : 0u);
        const ttr::Framebuffer& fb = ctx->backend->render(f, planes);
        const auto t1 = std::chrono::steady_clock::now();
        ctx->report = ctx->backend->report();
        ctx->ended = true;
        copy_planes(fb, f.target_format, f.width, f.height, rgba, pitch, color_flags, nullptr, flip_y);
        if (depth) write_depth_rows(fb, f.width, f.height, *depth, flip_y);
        const auto t2 = std::chrono::steady_clock::now();
        char buf[96];
        std::snprintf(buf, sizeof buf, " | render %.1f copy-out %.1f ms", std::chrono::duration<double, std::milli>(t1 - t0).count(),
                      std::chrono::duration<double, std::milli>(t2 - t1).count());
        ctx->report += buf;
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return -1;
    } catch (...) {
        g_error = "unknown C++ exception";
        return -1;
    }
}

int ttr_frame_end_ex(ttr_context* ctx, uint8_t* rgba, uint32_t stride_bytes, uint32_t color_flags, float* depth, int flip_y) {
    try {
        if (!ctx->open) {
            g_error = "ttr_frame_end outside a frame";
            return -1;
        }
        ctx->open = false;
        const ttr::Frame& f = ctx->frame;
        const uint32_t bpp = (f.target_format == ttr::TargetFormat::Rgba16F && !(color_flags & (TTR_OUT_RGB10A2 | TTR_OUT_R11G11B10F))) ? 8u : 4u;
        const uint32_t pitch = stride_bytes != 0 ? stride_bytes : f.width * bpp;
        const auto t0 = std::chrono::steady_clock::now();
        ttr::DirectOutput dout;
        dout.rgba = rgba;
        dout.rgba_stride = pitch;
        dout.color_flags = color_flags;
        if (depth != nullptr) {
            dout.depth = reinterpret_cast<uint8_t*>(depth);
            dout.depth_stride = f.width * 4u;
            dout.depth_format = TTR_DEPTH_F32;
        }
        dout.flip_y = flip_y != 0;
        if (ctx->backend->render_direct(f, dout)) {
            const auto t1 = std::chrono::steady_clock::now();
            ctx->report = ctx->backend->report();
            ctx->ended = true;
            char buf[96];
            std::snprintf(buf, sizeof buf, " | render %.1f copy-out 0.0 ms",
                          std::chrono::duration<double, std::milli>(t1 - t0).count());
            ctx->report += buf;
            return 0;
        }
        const uint32_t planes = (rgba || !depth ? ttr::kRenderColor : 0u) | (depth ? ttr::kRenderDepth : 0u);
        const ttr::Framebuffer& fb = ctx->backend->render(f, planes);
        const auto t1 = std::chrono::steady_clock::now();
        ctx->report = ctx->backend->report();
        ctx->ended = true;
        copy_planes(fb, f.target_format, f.width, f.height, rgba, pitch, color_flags, depth, flip_y);
        const auto t2 = std::chrono::steady_clock::now();
        char buf[96];
        std::snprintf(buf, sizeof buf, " | render %.1f copy-out %.1f ms", std::chrono::duration<double, std::milli>(t1 - t0).count(),
                      std::chrono::duration<double, std::milli>(t2 - t1).count());
        ctx->report += buf;
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return -1;
    } catch (...) {
        g_error = "unknown C++ exception";
        return -1;
    }
}

int ttr_frame_end(ttr_context* ctx, uint8_t* rgba, uint32_t stride_bytes, float* depth, int flip_y) {
    return ttr_frame_end_ex(ctx, rgba, stride_bytes, 0, depth, flip_y);
}

int ttr_frame_depth(ttr_context* ctx, float* depth, int flip_y) {
    try {
        if (ctx->open || !ctx->ended || !depth) {
            g_error = "ttr_frame_depth needs a rendered frame and a buffer";
            return -1;
        }
        const ttr::Frame& f = ctx->frame;
        const ttr::Framebuffer& fb = ctx->backend->render(f, ttr::kRenderDepth);
        copy_planes(fb, f.target_format, f.width, f.height, nullptr, 0, 0, depth, flip_y);
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return -1;
    } catch (...) {
        g_error = "unknown C++ exception";
        return -1;
    }
}

}  // extern "C"
