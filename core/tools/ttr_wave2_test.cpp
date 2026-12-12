// SPDX-License-Identifier: Apache-2.0
//
// Device verification for Tier 1 Wave 2A GPU features on Blackhole:
//   - TargetFormat::Srgb8 render target (clear, opaque, preset alpha blend, custom separate blend)
//   - TargetFormat::Rgba16F HDR render target (values > 1.0 and < 0.0, unclamped preset & custom blend, DirectOutput)
//   - sRGB textures (Nearest & Bilinear, sRGB->linear decode before filtering)

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>

#include "tensix/tensix_renderer.h"
#include "ttraster/frame.h"
#include "ttraster/reference.h"
#include "ttraster/setup.h"
#include "ttraster/tile.h"
#include "ttraster/ttraster.h"

using namespace ttr;
using namespace ttr::shader;

namespace {

inline uint32_t r_op(uint32_t r) { return r; }
inline uint32_t c_op(uint32_t c) { return kSrcConst | c; }
inline ShaderInstr instr(uint32_t op, uint32_t dst, uint32_t a, uint32_t b = 0, uint32_t c = 0) {
    return ShaderInstr{{make_word0(op, 0, dst), a, b, c}};
}

Vertex V(float x, float y, float z, const float c[4]) {
    Vertex v{};
    v.x = x; v.y = y; v.z = z; v.rhw = 1.0f;
    for (int i = 0; i < 4; i++) v.color[i] = c[i];
    return v;
}

void add_quad(
    Frame& f, float x0, float y0, float x1, float y1, float z, const float c[4],
    DepthFunc df = DepthFunc::Less, bool dw = true,
    BlendMode bm = BlendMode::None, uint8_t bex = 0, uint16_t shader = 0) {
    Triangle t[2];
    t[0].v[0] = V(x0, y0, z, c); t[0].v[1] = V(x1, y0, z, c); t[0].v[2] = V(x1, y1, z, c);
    t[1].v[0] = V(x0, y0, z, c); t[1].v[1] = V(x1, y1, z, c); t[1].v[2] = V(x0, y1, z, c);
    for (Triangle& tri : t) {
        tri.flat = (shader == 0);
        tri.own_state = true;
        tri.depth_func = df;
        tri.depth_write = dw;
        tri.blend = bm;
        tri.blend_ex = bex;
        tri.shader = shader;
        if (shader != 0) {
            tri.attr_offset = static_cast<uint32_t>(f.attrs.size());
            const uint32_t n_in = f.shaders[shader - 1].num_inputs;
            for (int k = 0; k < 3; k++) {
                const float uv[4] = {
                    (tri.v[k].x - x0) / (x1 - x0),
                    (tri.v[k].y - y0) / (y1 - y0),
                    c[0], c[1]
                };
                for (uint32_t a = 0; a < n_in; a++) f.attrs.push_back(a < 4 ? uv[a] : c[a & 3]);
            }
        }
        f.triangles.push_back(tri);
    }
}

// HDR shader: outputs (u * 8.0 - 2.0, v * 12.0 - 1.0, (u + v) * 4.0, 0.5)
ShaderProgram make_hdr_shader() {
    ShaderProgram p;
    p.num_inputs = 2;
    p.num_regs = 7;
    p.out_reg = 2;
    p.consts = {8.0f, -2.0f, 12.0f, -1.0f, 4.0f, 0.5f};
    p.code.push_back(instr(kOpMad, 2, r_op(0), c_op(0), c_op(1)));  // r2 = u*8 - 2
    p.code.push_back(instr(kOpMad, 3, r_op(1), c_op(2), c_op(3)));  // r3 = v*12 - 1
    p.code.push_back(instr(kOpAdd, 6, r_op(0), r_op(1)));           // r6 = u + v
    p.code.push_back(instr(kOpMul, 4, r_op(6), c_op(4)));           // r4 = (u+v)*4
    p.code.push_back(instr(kOpMov, 5, c_op(5)));                    // r5 = 0.5
    return p;
}

// Linear gradient shader: outputs (u, v, 0.25 + 0.5*u, 0.6)
ShaderProgram make_grad_shader(float a_val) {
    ShaderProgram p;
    p.num_inputs = 2;
    p.num_regs = 6;
    p.out_reg = 2;
    p.consts = {0.5f, 0.25f, a_val};
    p.code.push_back(instr(kOpMov, 2, r_op(0)));
    p.code.push_back(instr(kOpMov, 3, r_op(1)));
    p.code.push_back(instr(kOpMad, 4, r_op(0), c_op(0), c_op(1)));
    p.code.push_back(instr(kOpMov, 5, c_op(2)));
    return p;
}

ShaderProgram make_tex_shader(uint32_t sampler) {
    ShaderProgram p;
    p.num_inputs = 2;
    p.num_regs = 6;
    p.out_reg = 2;
    p.code.push_back(instr(kOpTex, 2, r_op(0), r_op(1), sampler));
    return p;
}

// Varying TXL shader: lod = u * scale + offset
ShaderProgram make_txl_shader(uint32_t sampler, float scale, float offset) {
    ShaderProgram p;
    p.num_inputs = 2;
    p.num_regs = 7;
    p.out_reg = 2;
    p.consts = {scale, offset};
    p.code.push_back(instr(kOpMad, 6, r_op(0), c_op(0), c_op(1)));  // r6 = u * scale + offset
    p.code.push_back(ShaderInstr{{make_word0(kOpTex, kFlagTexLod, 2), r_op(0), r_op(1), sampler | (r_op(6) << 4)}});
    return p;
}

// Implicit TEX with UV scale (triggers minification mip selection) + optional TXB bias
ShaderProgram make_scaled_tex_shader(uint32_t sampler, float uv_scale, bool use_bias, float bias) {
    ShaderProgram p;
    p.num_inputs = 2;
    p.num_regs = 8;
    p.out_reg = 2;
    p.consts = {uv_scale, bias};
    p.code.push_back(instr(kOpMul, 6, r_op(0), c_op(0)));
    p.code.push_back(instr(kOpMul, 7, r_op(1), c_op(0)));
    if (use_bias) {
        p.code.push_back(ShaderInstr{{make_word0(kOpTex, kFlagTexBias, 2), r_op(6), r_op(7), sampler | (c_op(1) << 4)}});
    } else {
        p.code.push_back(instr(kOpTex, 2, r_op(6), r_op(7), sampler));
    }
    return p;
}

// 7-level 64x64->1x1 mipmap chain with a distinct colour per level (0=Red, 1=Green, 2=Blue, 3=Yellow, 4=Cyan, 5=Magenta, 6=White)
Texture2D make_mip_tex(uint32_t mip_filter, uint64_t key) {
    static const uint32_t kLvlCol[7] = {
        0xFF2020E0u, 0xFF20E020u, 0xFFE02020u, 0xFF20E0E0u, 0xFFE0E020u, 0xFFE020E0u, 0xFFFFFFFFu
    };
    Texture2D t;
    t.width = 64; t.height = 64;
    t.wrap_s = kWrapRepeat; t.wrap_t = kWrapRepeat;
    t.filter = kFilterLinear;
    t.mip_filter = mip_filter;
    t.min_lod = 0.0f; t.max_lod = 6.0f; t.lod_bias = 0.0f;
    t.cache_key = key;
    t.pixels.assign(64u * 64u, kLvlCol[0]);
    uint32_t w = 32, h = 32;
    for (uint32_t l = 1; l < 7; l++) {
        TexMip m;
        m.width = w; m.height = h;
        m.pixels.assign(static_cast<size_t>(w) * h, kLvlCol[l]);
        t.mips.push_back(std::move(m));
        w = std::max(1u, w >> 1);
        h = std::max(1u, h >> 1);
    }
    return t;
}

Texture2D make_srgb_tex(uint32_t w, uint32_t h, uint32_t filter, bool srgb, uint64_t key) {
    Texture2D t;
    t.width = w; t.height = h;
    t.wrap_s = kWrapRepeat; t.wrap_t = kWrapRepeat;
    t.filter = filter;
    t.srgb = srgb;
    t.cache_key = key;
    t.pixels.resize(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const uint32_t r = (x * 255u) / std::max(1u, w - 1u);
            const uint32_t g = (y * 255u) / std::max(1u, h - 1u);
            const uint32_t b = ((x ^ y) * 19u) & 255u;
            const uint32_t a = 64u + (((x + y) * 3u) & 127u);
            t.pixels[static_cast<size_t>(y) * w + x] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
    return t;
}

int compare_8bit(TensixRenderer& dev, const char* name, const Frame& frame, int tol_lsb = 1) {
    const SetupResult setup = setup_frame(frame);
    const TileBins bins = bin_triangles(setup, frame.tiles_x(), frame.tiles_y());
    const Framebuffer ref = render_reference(frame, setup, bins);
    const auto plan = plan_row_major(dev.worker_cores(), frame.tiles_x(), frame.tiles_y());
    DeviceOptions opt;
    opt.plane_mask = 3u;
    opt.debug_planes = false;
    const DeviceFrame df = dev.render(frame, setup, bins, plan, opt);
    int bad = 0, lsb1 = 0, worst = 0;
    for (uint32_t y = 0; y < frame.height; y++) {
        for (uint32_t x = 0; x < frame.width; x++) {
            const size_t idx = ref.index(x, y);
            const uint32_t rc = ref.color[idx], dc = df.fb.color[idx];
            if (rc != dc) {
                int md = 0;
                for (int ch = 0; ch < 4; ch++) {
                    int d = std::abs(int((rc >> (8 * ch)) & 255u) - int((dc >> (8 * ch)) & 255u));
                    if (d > md) md = d;
                }
                if (md > worst) worst = md;
                if (md <= tol_lsb) lsb1++;
                else {
                    if (bad < 4) std::printf("  [%s] (%u,%u) ref=%08x dev=%08x\n", name, x, y, rc, dc);
                    bad++;
                }
            }
        }
    }
    if (bad > 0) {
        std::printf("  row y=0 sample:");
        for (uint32_t x = 0; x < frame.width; x += 16) {
            const size_t idx = ref.index(x, 0);
            std::printf(" x=%u(r=%08x,d=%08x)", x, ref.color[idx], df.fb.color[idx]);
        }
        std::printf("\n");
    }
    std::printf("%-34s %s  worst=%d  <=%dlsb=%d  bad=%d\n", name, bad == 0 ? "PASS" : "FAIL", worst, tol_lsb, lsb1, bad);
    return bad == 0 ? 0 : 1;
}

int compare_f16(TensixRenderer& dev, const char* name, const Frame& frame) {
    const SetupResult setup = setup_frame(frame);
    const TileBins bins = bin_triangles(setup, frame.tiles_x(), frame.tiles_y());
    const Framebuffer ref = render_reference(frame, setup, bins);
    const auto plan = plan_row_major(dev.worker_cores(), frame.tiles_x(), frame.tiles_y());
    DeviceOptions opt;
    opt.plane_mask = 3u;
    opt.debug_planes = false;
    const DeviceFrame df = dev.render(frame, setup, bins, plan, opt);
    int bad = 0, exact_bits = 0;
    float max_rel = 0.0f;
    for (uint32_t y = 0; y < frame.height; y++) {
        for (uint32_t x = 0; x < frame.width; x++) {
            const size_t idx = ref.index(x, y);
            const uint32_t r_rg = ref.color[idx], r_ba = ref.color_hi[idx];
            const uint32_t d_rg = df.fb.color[idx], d_ba = df.fb.color_hi[idx];
            if (r_rg == d_rg && r_ba == d_ba) {
                exact_bits++;
                continue;
            }
            const uint16_t rh[4] = {uint16_t(r_rg & 0xFFFFu), uint16_t(r_rg >> 16), uint16_t(r_ba & 0xFFFFu), uint16_t(r_ba >> 16)};
            const uint16_t dh[4] = {uint16_t(d_rg & 0xFFFFu), uint16_t(d_rg >> 16), uint16_t(d_ba & 0xFFFFu), uint16_t(d_ba >> 16)};
            bool px_bad = false;
            for (int c = 0; c < 4; c++) {
                const float rf = f16_to_float(rh[c]), dfv = f16_to_float(dh[c]);
                const float err = std::fabs(rf - dfv);
                const float scale = std::max(1.0f, std::fabs(rf));
                const float rel = err / scale;
                if (rel > max_rel) max_rel = rel;
                if (err > 1e-2f * scale) px_bad = true;
            }
            if (px_bad) {
                if (bad < 4) {
                    std::printf("  [%s] (%u,%u) ref=(%g,%g,%g,%g) dev=(%g,%g,%g,%g)\n", name, x, y,
                                f16_to_float(rh[0]), f16_to_float(rh[1]), f16_to_float(rh[2]), f16_to_float(rh[3]),
                                f16_to_float(dh[0]), f16_to_float(dh[1]), f16_to_float(dh[2]), f16_to_float(dh[3]));
                }
                bad++;
            }
        }
    }
    const int total = static_cast<int>(frame.width * frame.height);
    std::printf("%-34s %s  bit_exact=%d/%d  max_rel=%.2e  bad=%d\n", name, bad == 0 ? "PASS" : "FAIL", exact_bits, total, max_rel, bad);
    return bad == 0 ? 0 : 1;
}

}  // namespace

int main() {
    int fails = 0;
    const float dummy[4] = {0.5f, 0.2f, 0.8f, 1.0f};
    {
        using namespace tt::tt_metal;
        const DispatchCoreConfig dcfg = (GetNumAvailableDevices() == 1)
                                            ? DispatchCoreConfig{DispatchCoreType::ETH}
                                            : DispatchCoreConfig{DispatchCoreType::WORKER};
        auto mesh = distributed::MeshDevice::create_unit_mesh(
            0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dcfg, {}, 1280 * 1024);
        TensixRenderer dev(mesh);

        // 1. sRGB8 target: opaque + preset alpha blend + separate BlendDesc (all blended in linear!)
        {
            Frame f;
            f.width = f.height = 128;
            f.target_format = TargetFormat::Srgb8;
            f.clear_color[0] = 0.05f; f.clear_color[1] = 0.2f; f.clear_color[2] = 0.5f; f.clear_color[3] = 0.8f;
            f.shaders.push_back(make_grad_shader(1.0f));
            f.shaders.push_back(make_grad_shader(0.45f));
            BlendDesc bd;
            bd.rgb_src = BlendFactor::SrcAlpha; bd.rgb_dst = BlendFactor::InvSrcAlpha; bd.rgb_op = BlendOp::Add;
            bd.alpha_src = BlendFactor::One;    bd.alpha_dst = BlendFactor::InvSrcAlpha; bd.alpha_op = BlendOp::Add;
            f.blends.push_back(bd);
            add_quad(f, 8, 8, 120, 120, 0.7f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            add_quad(f, 16, 16, 96, 96, 0.4f, dummy, DepthFunc::Less, false, BlendMode::Alpha, 0, 2);
            add_quad(f, 48, 48, 116, 116, 0.2f, dummy, DepthFunc::Less, false, BlendMode::None, 1, 2);
            fails += compare_8bit(dev, "srgb8_target_opaque_and_blend", f, 1);
        }

        // 2. HDR RGBA16F target: values > 1.0 & < 0.0, unclamped preset Add + custom BlendDesc
        {
            Frame f;
            f.width = f.height = 128;
            f.target_format = TargetFormat::Rgba16F;
            f.clear_color[0] = 2.5f; f.clear_color[1] = -0.5f; f.clear_color[2] = 10.0f; f.clear_color[3] = 1.0f;
            f.shaders.push_back(make_hdr_shader());
            BlendDesc bd;
            bd.rgb_src = BlendFactor::One;      bd.rgb_dst = BlendFactor::SrcAlpha; bd.rgb_op = BlendOp::Add;
            bd.alpha_src = BlendFactor::One;    bd.alpha_dst = BlendFactor::One;    bd.alpha_op = BlendOp::Max;
            f.blends.push_back(bd);
            add_quad(f, 10, 10, 100, 100, 0.6f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            add_quad(f, 30, 30, 110, 110, 0.4f, dummy, DepthFunc::Less, false, BlendMode::Add, 0, 1);
            add_quad(f, 50, 50, 120, 120, 0.2f, dummy, DepthFunc::Less, false, BlendMode::None, 1, 1);
            fails += compare_f16(dev, "rgba16f_hdr_opaque_and_blend", f);
        }

        // 3. sRGB texture Nearest -> linear RGBA8 target
        {
            Frame f;
            f.width = f.height = 128;
            f.textures.push_back(make_srgb_tex(64, 64, kFilterNearest, true, 9001));
            f.shaders.push_back(make_tex_shader(0));
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "srgb_tex_nearest_to_rgba8", f, 1);
        }

        // 4. sRGB texture Bilinear -> sRGB8 target (full sRGB pipeline!)
        {
            Frame f;
            f.width = f.height = 128;
            f.target_format = TargetFormat::Srgb8;
            f.textures.push_back(make_srgb_tex(64, 64, kFilterLinear, true, 9002));
            f.shaders.push_back(make_tex_shader(0));
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "srgb_tex_bilinear_to_srgb8", f, 1);
        }

        // 5. Wave 2B: TXL varying per-pixel LOD (0..6) with Nearest-mip (mixed mips inside one 32-lane vector!)
        {
            Frame f;
            f.width = f.height = 128;
            f.textures.push_back(make_mip_tex(kMipNearest, 9010));
            f.shaders.push_back(make_txl_shader(0, 6.0f, 0.0f));
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "mip_txl_varying_nearest", f, 1);
        }

        // 6. Wave 2B: TXL varying per-pixel LOD (0..6) with Trilinear (kMipLinear, mixed m0 & m1!)
        {
            Frame f;
            f.width = f.height = 128;
            f.textures.push_back(make_mip_tex(kMipLinear, 9011));
            f.shaders.push_back(make_txl_shader(0, 6.0f, 0.0f));
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "mip_txl_varying_trilinear", f, 1);
        }

        // 7. Wave 2B: Implicit TEX screen-space dFdx/dFdy LOD (uv_scale=8 -> 512 texels across 128 px -> lod=2.0!)
        {
            Frame f;
            f.width = f.height = 128;
            f.textures.push_back(make_mip_tex(kMipLinear, 9012));
            f.shaders.push_back(make_scaled_tex_shader(0, 8.0f, false, 0.0f));
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "mip_implicit_dfdx_trilinear", f, 1);
        }

        // 8. Wave 2B: TXB explicit LOD bias (+1.5 on top of implicit lod=2.0 -> lod=3.5 trilinear blend of mip 3 & 4!)
        {
            Frame f;
            f.width = f.height = 128;
            f.textures.push_back(make_mip_tex(kMipLinear, 9013));
            f.shaders.push_back(make_scaled_tex_shader(0, 8.0f, true, 1.5f));
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "mip_txb_bias_trilinear", f, 1);
        }

        // 9a. Tier 2C: Explicit screen-space derivatives (kOpDdx, kOpDdy) on linear varyings (bit-exact!)
        {
            Frame f;
            f.width = f.height = 128;
            ShaderProgram p;
            p.num_inputs = 2; p.num_regs = 8; p.out_reg = 2;
            p.consts = {64.0f, 32.0f, 1.0f};
            p.code.push_back(instr(kOpMul, 6, r_op(0), c_op(0)));          // r6 = 64*u -> dFdx = 0.5
            p.code.push_back(instr(kOpMul, 7, r_op(1), c_op(1)));          // r7 = 32*v -> dFdy = 0.25
            p.code.push_back(instr(kOpDdx, 2, r_op(6)));
            p.code.push_back(instr(kOpDdy, 3, r_op(7)));
            p.code.push_back(instr(kOpDdx, 4, r_op(7)));                   // 0.0
            p.code.push_back(instr(kOpMov, 5, c_op(2)));
            f.shaders.push_back(p);
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "deriv_ddx_ddy_linear", f, 0);
        }

        // 9b. Tier 2C: Explicit screen-space derivatives on nonlinear varying 32*(u^2, v^2)
        // (stride-2 single-vector X difference has <= 1 LSB interior, <= 2 LSB at 16px face edge)
        {
            Frame f;
            f.width = f.height = 128;
            ShaderProgram p;
            p.num_inputs = 2; p.num_regs = 8; p.out_reg = 2;
            p.consts = {32.0f, 1.0f};
            p.code.push_back(instr(kOpMul, 6, r_op(0), r_op(0)));          // r6 = u^2
            p.code.push_back(instr(kOpMul, 7, r_op(1), r_op(1)));          // r7 = v^2
            p.code.push_back(instr(kOpMul, 6, r_op(6), c_op(0)));          // r6 = 32*u^2
            p.code.push_back(instr(kOpMul, 7, r_op(7), c_op(0)));          // r7 = 32*v^2
            p.code.push_back(instr(kOpDdx, 2, r_op(6)));                   // out.r = dFdx(32*u^2)
            p.code.push_back(instr(kOpDdy, 3, r_op(7)));                   // out.g = dFdy(32*v^2)
            p.code.push_back(instr(kOpAdd, 4, r_op(2), r_op(3)));          // out.b = r + g
            p.code.push_back(instr(kOpMov, 5, c_op(1)));                   // out.a = 1
            f.shaders.push_back(p);
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "deriv_ddx_ddy_nonlinear", f, 2);
        }

        // 10. Tier 2C: Hardware 2x2 PCF shadow-map comparison (sampler2DShadow, DepthFunc::LessEqual)
        {
            Frame f;
            f.width = f.height = 128;
            Texture2D sh;
            sh.width = 16; sh.height = 16;
            sh.wrap_s = sh.wrap_t = kWrapClamp;
            sh.filter = kFilterLinear;
            sh.is_shadow = true;
            sh.shadow_func = static_cast<uint8_t>(DepthFunc::LessEqual);
            sh.cache_key = 9014;
            sh.pixels.resize(256);
            for (int y = 0; y < 16; y++) {
                for (int x = 0; x < 16; x++) {
                    const float d = ((x + y) & 1) ? 0.25f : 0.75f;
                    sh.pixels[y * 16 + x] = static_cast<uint32_t>(d * 65535.0f + 0.5f);
                }
            }
            f.textures.push_back(sh);
            ShaderProgram p;
            p.num_inputs = 2; p.num_regs = 7; p.out_reg = 2;
            p.code.push_back(instr(kOpMov, 6, r_op(0)));  // ref_z = u
            p.code.push_back(ShaderInstr{{make_word0(kOpTex, kFlagTexShadow, 2), r_op(0), r_op(1), 0u | (r_op(6) << 4)}});
            f.shaders.push_back(p);
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "shadow_2d_pcf_compare", f, 1);
        }

        // 11. Tier 2C: sampler2DArray multi-layer sampling via MipTable + MipNearest
        {
            Frame f;
            f.width = f.height = 128;
            Texture2D arr;
            arr.width = 32; arr.height = 32;
            arr.wrap_s = arr.wrap_t = kWrapClamp;
            arr.filter = kFilterLinear;
            arr.mip_filter = kMipNearest;
            arr.is_array = true;
            arr.max_lod = 3.0f;
            arr.cache_key = 9015;
            const uint32_t lcols[4] = {0xFF2020E0u, 0xFF20E020u, 0xFFE02020u, 0xFF20E0E0u};
            arr.pixels.assign(32 * 32, lcols[0]);
            for (int l = 1; l < 4; l++) {
                arr.mips.push_back(TexMip{32, 32, std::vector<uint32_t>(32 * 32, lcols[l]), nullptr});
            }
            f.textures.push_back(arr);
            ShaderProgram p;
            p.num_inputs = 2; p.num_regs = 7; p.out_reg = 2;
            p.consts = {3.99f};
            p.code.push_back(instr(kOpMul, 6, r_op(0), c_op(0)));
            p.code.push_back(instr(kOpFlr, 6, r_op(6)));
            p.code.push_back(ShaderInstr{{make_word0(kOpTex, kFlagTexLod, 2), r_op(0), r_op(1), 0u | (r_op(6) << 4)}});
            f.shaders.push_back(p);
            add_quad(f, 0, 0, 128, 128, 0.5f, dummy, DepthFunc::Less, true, BlendMode::None, 0, 1);
            fails += compare_8bit(dev, "tex2d_array_layers", f, 1);
        }

        mesh->close();
    }

    // 5. C API DirectOutput 8 B/px RGBA16F (tensix vs reference, including empty tiles!)
    {
        auto run_f16 = [](const char* backend, std::vector<uint16_t>& out) -> bool {
            ttr_context* ctx = ttr_context_create(backend, 1);
            if (!ctx) { std::fprintf(stderr, "ctx fail %s: %s\n", backend, ttr_last_error()); return false; }
            const float cc[4] = {3.25f, -1.5f, 8.0f, 1.0f};
            ttr_frame_begin(ctx, 128, 128, cc, 1.0f, TTR_DEPTH_LESS);
            ttr_frame_set_target_format(ctx, TTR_TARGET_RGBA16F);
            // Draw only in the center so outer tiles exercise empty-tile DirectOutput HDR fill!
            const ttr_vertex q[6] = {
                {40, 40, 0.5f, 1, {6.5f, -2.25f, 15.0f, 0.5f}},
                {88, 40, 0.5f, 1, {6.5f, -2.25f, 15.0f, 0.5f}},
                {88, 88, 0.5f, 1, {6.5f, -2.25f, 15.0f, 0.5f}},
                {40, 40, 0.5f, 1, {6.5f, -2.25f, 15.0f, 0.5f}},
                {88, 88, 0.5f, 1, {6.5f, -2.25f, 15.0f, 0.5f}},
                {40, 88, 0.5f, 1, {6.5f, -2.25f, 15.0f, 0.5f}},
            };
            const ttr_state st = {TTR_DEPTH_LESS, 1, TTR_BLEND_ADD};
            ttr_frame_triangles(ctx, q, 2, TTR_SHADE_FLAT, TTR_CULL_NONE, &st);
            out.resize(128 * 128 * 4);
            const int rc = ttr_frame_end(ctx, reinterpret_cast<uint8_t*>(out.data()), 128 * 8, nullptr, 0);
            ttr_context_destroy(ctx);
            return rc == 0;
        };
        std::vector<uint16_t> r_out, d_out;
        bool ok = run_f16("reference", r_out) && run_f16("tensix", d_out);
        int bad = 0;
        if (ok) {
            for (size_t i = 0; i < r_out.size(); i++) if (r_out[i] != d_out[i]) bad++;
            ok = (bad == 0);
        }
        std::printf("%-34s %s  f16_mismatches=%d\n", "capi_rgba16f_direct_empty_tiles", ok ? "PASS" : "FAIL", bad);
        if (!ok) fails++;
    }

    std::printf("\nWave 2 device tests: %s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
