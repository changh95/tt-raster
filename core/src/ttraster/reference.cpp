// SPDX-License-Identifier: Apache-2.0

#include "ttraster/reference.h"

#include <algorithm>
#include <cmath>

namespace ttr {

namespace {

inline bool depth_test_pass(DepthFunc df, float z, float zo) {
    switch (df) {
        case DepthFunc::Less: return z < zo;
        case DepthFunc::LessEqual: return z <= zo;
        case DepthFunc::Always: return true;
        case DepthFunc::Greater: return z > zo;
        case DepthFunc::GreaterEqual: return z >= zo;
        case DepthFunc::Equal: return z == zo;
        case DepthFunc::NotEqual: return z != zo;
        case DepthFunc::Never: return false;
    }
    return false;
}

inline float blend_factor_val(BlendFactor f, float sc, float sa, float dc, float da, float cc, float ca, bool is_alpha) {
    switch (f) {
        case BlendFactor::Zero: return 0.0f;
        case BlendFactor::One: return 1.0f;
        case BlendFactor::SrcColor: return sc;
        case BlendFactor::InvSrcColor: return 1.0f - sc;
        case BlendFactor::DstColor: return dc;
        case BlendFactor::InvDstColor: return 1.0f - dc;
        case BlendFactor::SrcAlpha: return sa;
        case BlendFactor::InvSrcAlpha: return 1.0f - sa;
        case BlendFactor::DstAlpha: return da;
        case BlendFactor::InvDstAlpha: return 1.0f - da;
        case BlendFactor::ConstColor: return cc;
        case BlendFactor::InvConstColor: return 1.0f - cc;
        case BlendFactor::ConstAlpha: return ca;
        case BlendFactor::InvConstAlpha: return 1.0f - ca;
        case BlendFactor::SrcAlphaSaturate: return is_alpha ? 1.0f : std::min(sa, 1.0f - da);
    }
    return 0.0f;
}

inline float blend_op_eval(BlendOp op, float s, float fs, float d, float fd) {
    switch (op) {
        case BlendOp::Add: return std::fmaf(s, fs, d * fd);
        case BlendOp::Subtract: return std::fmaf(s, fs, -d * fd);
        case BlendOp::ReverseSubtract: return std::fmaf(d, fd, -s * fs);
        case BlendOp::Min: return std::min(s, d);
        case BlendOp::Max: return std::max(s, d);
    }
    return s;
}

inline void apply_blend_desc(const BlendDesc& bd, const float src[4], const float dst[4], float out[4], bool clamp_out) {
    const float sc[4] = {clamp_out ? clamp01(src[0]) : src[0], clamp_out ? clamp01(src[1]) : src[1],
                         clamp_out ? clamp01(src[2]) : src[2], clamp_out ? clamp01(src[3]) : src[3]};
    const float sa = sc[3], da = dst[3], ca = bd.const_color[3];
    for (int ch = 0; ch < 4; ch++) {
        const bool is_a = (ch == 3);
        const BlendFactor fs_f = is_a ? bd.alpha_src : bd.rgb_src;
        const BlendFactor fd_f = is_a ? bd.alpha_dst : bd.rgb_dst;
        const BlendOp bop = is_a ? bd.alpha_op : bd.rgb_op;
        const float fs = blend_factor_val(fs_f, sc[ch], sa, dst[ch], da, bd.const_color[ch], ca, is_a);
        const float fd = blend_factor_val(fd_f, sc[ch], sa, dst[ch], da, bd.const_color[ch], ca, is_a);
        const float r = blend_op_eval(bop, sc[ch], fs, dst[ch], fd);
        out[ch] = clamp_out ? clamp01(r) : r;
    }
}

}  // namespace

Framebuffer render_reference(
    const Frame& frame, const SetupResult& setup, const TileBins& bins, const ReferenceOptions& opt,
    ReferenceStats* stats) {
    Framebuffer fb;
    fb.width = frame.padded_width();
    fb.height = frame.padded_height();
    const size_t n = static_cast<size_t>(fb.width) * fb.height;
    fb.color.assign(n, pack_rgba8(frame.clear_color));
    fb.depth.assign(n, frame.clear_depth);
    fb.id.assign(n, 0);
    fb.cover.assign(n, 0);
    fb.ambiguous.assign(n, 0);
    if (opt.float_planes) {
        for (int c = 0; c < 4; c++) {
            fb.plane[c].assign(n, frame.clear_color[c]);
        }
    }

    ReferenceStats local;

    // Blending reads the colour already in the target. The device keeps unquantized FP32 colour planes while it
    // draws and quantizes at the end, so a frame with blended triangles keeps the same floats here. A frame with
    // fragment shaders (or custom separate blends / extended depth / depth pre-pass) uses the RGBA8 shader target.
    bool any_blend = false, rgba8 = false;
    for (const SetupTriangle& t : setup.tris) {
        any_blend |= t.blend != BlendMode::None || t.blend_ex != 0;
        rgba8 |= t.shader != 0 || t.blend_ex != 0 || !t.color_write || static_cast<uint8_t>(t.depth_func) >= 3u;
    }
    const bool float_target = any_blend && !rgba8;
    std::vector<float> cf;
    if (float_target) {
        cf.resize(n * 4);
        for (size_t i = 0; i < n; i++) {
            for (int ch = 0; ch < 4; ch++) cf[4 * i + ch] = frame.clear_color[ch];
        }
    }

    std::vector<TilePlane> sh_planes;
    TilePlane sh_w{};
    std::vector<float> sh_regs, sh_in;
    for (uint32_t ty = 0; ty < bins.tiles_y; ty++) {
        for (uint32_t tx = 0; tx < bins.tiles_x; tx++) {
            for (const BinEntry& entry : bins.tile(tx, ty)) {
                const SetupTriangle& tri = setup.tris[entry.tri];
                const TileParams p = make_tile_params(tri, static_cast<int>(tx), static_cast<int>(ty));
                const ShaderProgram* shader = tri.shader != 0 ? &frame.shaders[tri.shader - 1] : nullptr;
                if (shader != nullptr) {
                    sh_planes.resize(shader->num_inputs);
                    for (uint32_t k = 0; k < shader->num_inputs; k++) {
                        sh_planes[k] = make_tile_plane(setup.attr_planes[tri.plane_base + k], static_cast<int>(tx), static_cast<int>(ty));
                    }
                    sh_w = make_tile_plane(tri.inv_w, static_cast<int>(tx), static_cast<int>(ty));
                    sh_regs.resize(shader->num_regs);
                    sh_in.resize(shader->num_inputs);
                }
                const bool skip_tests = opt.trust_full_tiles && entry.coverage == TileCoverage::Full;
                const DepthFunc df = tri.depth_func;
                local.tile_triangle_pairs++;
                local.full_pairs += entry.coverage == TileCoverage::Full;

                for (int j = 0; j < kTileSize; j++) {
                    const float ddy = tile_offset(j);
                    const size_t row = fb.index(tx * kTileSize, ty * kTileSize + j);
                    for (int i = 0; i < kTileSize; i++) {
                        const float ddx = tile_offset(i);
                        local.pixels_evaluated++;
                        if (!skip_tests && !(edge_inside(p.edge[0], ddx, ddy) && edge_inside(p.edge[1], ddx, ddy) &&
                                             edge_inside(p.edge[2], ddx, ddy))) {
                            continue;
                        }
                        const size_t idx = row + i;
                        fb.cover[idx] = static_cast<uint8_t>(std::min(255, fb.cover[idx] + 1));

                        const float z = std::fmaf(p.depth_gx, ddx, std::fmaf(p.depth_gy, ddy, p.depth_c));
                        const float zo = fb.depth[idx];
                        if (df != DepthFunc::Always) {
                            const float diff = std::fabs(z - zo);
                            if (diff <= kDepthAmbiguity * std::max(std::fabs(z), std::fabs(zo))) {
                                fb.ambiguous[idx] = 1;
                            }
                            if (!depth_test_pass(df, z, zo)) {
                                continue;
                            }
                        }
                        if (!tri.color_write && (shader == nullptr || !shader->uses_kill())) {
                            if (tri.depth_write) fb.depth[idx] = z;
                            local.fragments_written++;
                            continue;
                        }
                        float rgba[4];
                        if (shader != nullptr) {
                            // Varyings at the pixel: plane values, divided by the interpolated rhw for perspective triangles.
                            const float wv = std::fmaf(sh_w.gx, ddx, std::fmaf(sh_w.gy, ddy, sh_w.c));
                            const float q = tri.perspective ? 1.0f / wv : 1.0f;
                            for (uint32_t k = 0; k < shader->num_inputs; k++) {
                                const float v = std::fmaf(sh_planes[k].gx, ddx, std::fmaf(sh_planes[k].gy, ddy, sh_planes[k].c));
                                sh_in[k] = tri.perspective ? v * q : v;
                            }
                            // Window coordinates of the pixel centre: the tile centre is 16 pixels from its corner.
                            const float fc[4] = {std::fmaf(ddx, 0.0625f, static_cast<float>(tx * kTileSize + kTileSize / 2)),
                                                 std::fmaf(ddy, 0.0625f, static_cast<float>(ty * kTileSize + kTileSize / 2)), z, wv};
                            const ShaderResult r = run_shader(
                                *shader, sh_in.data(), fc, sh_regs.data(), nullptr,
                                frame.textures.empty() ? nullptr : frame.textures.data(), frame.textures.size());
                            if (r.killed) {
                                continue;
                            }
                            for (int ch = 0; ch < 4; ch++) rgba[ch] = r.rgba[ch];
                        } else {
                            for (int ch = 0; ch < 4; ch++) {
                                rgba[ch] = std::fmaf(p.color_gx[ch], ddx, std::fmaf(p.color_gy[ch], ddy, p.color_c[ch]));
                            }
                            if (p.perspective) {
                                // colour * rhw and rhw were interpolated: divide (the device multiplies by a
                                // Newton-refined reciprocal, which can differ in the last float bit)
                                const float q = 1.0f / std::fmaf(p.w_gx, ddx, std::fmaf(p.w_gy, ddy, p.w_c));
                                for (int ch = 0; ch < 4; ch++) {
                                    rgba[ch] *= q;
                                }
                            }
                        }
                        if (!tri.color_write) {
                            if (tri.depth_write) fb.depth[idx] = z;
                            local.fragments_written++;
                            continue;
                        }
                        if (tri.blend_ex != 0 && tri.blend_ex <= frame.blends.size()) {
                            float dst[4];
                            const uint32_t packed = fb.color[idx];
                            for (int ch = 0; ch < 4; ch++) dst[ch] = static_cast<float>((packed >> (8 * ch)) & 0xFFu) * (1.0f / 255.0f);
                            float out[4];
                            apply_blend_desc(frame.blends[tri.blend_ex - 1], rgba, dst, out, true);
                            for (int ch = 0; ch < 4; ch++) rgba[ch] = out[ch];
                        } else if (tri.blend != BlendMode::None) {
                            const float sa = clamp01(rgba[3]);
                            float dst[4];
                            if (rgba8) {
                                const uint32_t packed = fb.color[idx];
                                for (int ch = 0; ch < 4; ch++) dst[ch] = static_cast<float>((packed >> (8 * ch)) & 0xFFu) * (1.0f / 255.0f);
                            } else {
                                for (int ch = 0; ch < 4; ch++) dst[ch] = cf[4 * idx + ch];
                            }
                            float out[4];
                            for (int ch = 0; ch < 4; ch++) {
                                out[ch] = blend_channel(tri.blend, clamp01(rgba[ch]), sa, dst[ch]);
                            }
                            for (int ch = 0; ch < 4; ch++) rgba[ch] = out[ch];
                        }
                        if (float_target) {
                            for (int ch = 0; ch < 4; ch++) cf[4 * idx + ch] = rgba[ch];
                        }
                        if (tri.depth_write) {
                            fb.depth[idx] = z;
                        }
                        if (opt.float_planes) {
                            for (int ch = 0; ch < 4; ch++) {
                                fb.plane[ch][idx] = rgba[ch];
                            }
                        }
                        fb.color[idx] = pack_rgba8(rgba);
                        fb.id[idx] = tri.source + 1;
                        local.fragments_written++;
                    }
                }
            }
        }
    }
    if (stats != nullptr) {
        *stats = local;
    }
    return fb;
}

Framebuffer render_reference(const Frame& frame, const ReferenceOptions& opt, ReferenceStats* stats) {
    const SetupResult setup = setup_frame(frame);
    const TileBins bins = bin_triangles(setup, frame.tiles_x(), frame.tiles_y());
    return render_reference(frame, setup, bins, opt, stats);
}

}  // namespace ttr
