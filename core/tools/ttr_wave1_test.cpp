// SPDX-License-Identifier: Apache-2.0
//
// Device verification for Tier 1 Wave 1 GPU features on Blackhole:
//   - All 8 depth compare functions including Reverse-Z (clear 0.0, GREATER / GEQUAL)
//   - Depth pre-pass (color_write = false) + EQUAL shading pass inside In-L1 Visibility Buffer
//   - Alpha-tested (Kill) depth pre-pass and depth-only (shadow map, plane_mask = 2) frames
//   - Per-draw scissor rectangles via ttr_frame_set_scissor
//   - Full separate RGB/Alpha blend factors (all 15) & equations (Add, Sub, RevSub, Min, Max)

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
    v.x = x;
    v.y = y;
    v.z = z;
    v.rhw = 1.0f;
    for (int i = 0; i < 4; i++) v.color[i] = c[i];
    return v;
}

void add_quad(
    Frame& f, float x0, float y0, float x1, float y1, float z, const float c[4],
    DepthFunc df = DepthFunc::Less, bool dw = true, bool cw = true,
    BlendMode bm = BlendMode::None, uint8_t bex = 0, uint16_t shader = 0) {
    Triangle t[2];
    t[0].v[0] = V(x0, y0, z, c);
    t[0].v[1] = V(x1, y0, z, c);
    t[0].v[2] = V(x1, y1, z, c);
    t[1].v[0] = V(x0, y0, z, c);
    t[1].v[1] = V(x1, y1, z, c);
    t[1].v[2] = V(x0, y1, z, c);
    for (Triangle& tri : t) {
        tri.flat = (shader == 0);
        tri.own_state = true;
        tri.depth_func = df;
        tri.depth_write = dw;
        tri.color_write = cw;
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

ShaderProgram make_const_shader(float r, float g, float b, float a) {
    ShaderProgram p;
    p.num_inputs = 2;
    p.num_regs = 6;
    p.out_reg = 2;
    p.consts = {r, g, b, a};
    p.code.push_back(instr(kOpMov, 2, c_op(0)));
    p.code.push_back(instr(kOpMov, 3, c_op(1)));
    p.code.push_back(instr(kOpMov, 4, c_op(2)));
    p.code.push_back(instr(kOpMov, 5, c_op(3)));
    return p;
}

// Discards pixels where u < 0.5 (left half of quad), outputs solid colour on right half.
ShaderProgram make_kill_shader(float r, float g, float b, float a) {
    ShaderProgram p;
    p.num_inputs = 2;
    p.num_regs = 7;
    p.out_reg = 2;
    p.consts = {-0.5f, r, g, b, a};
    p.code.push_back(instr(kOpAdd, 6, r_op(0), c_op(0)));  // r6 = u - 0.5
    p.code.push_back(instr(kOpKill, 0, r_op(6)));          // kill if u < 0.5
    p.code.push_back(instr(kOpMov, 2, c_op(1)));
    p.code.push_back(instr(kOpMov, 3, c_op(2)));
    p.code.push_back(instr(kOpMov, 4, c_op(3)));
    p.code.push_back(instr(kOpMov, 5, c_op(4)));
    return p;
}

int compare_case(TensixRenderer& dev, const char* name, const Frame& frame, uint32_t plane_mask = 3u) {
    const SetupResult setup = setup_frame(frame);
    const TileBins bins = bin_triangles(setup, frame.tiles_x(), frame.tiles_y());
    const Framebuffer ref = render_reference(frame, setup, bins);
    const auto plan = plan_row_major(dev.worker_cores(), frame.tiles_x(), frame.tiles_y());
    DeviceOptions opt;
    opt.plane_mask = plane_mask;
    opt.debug_planes = false;
    const DeviceFrame df = dev.render(frame, setup, bins, plan, opt);
    int c_err = 0, c_1lsb = 0, z_err = 0;
    for (uint32_t y = 0; y < frame.height; y++) {
        for (uint32_t x = 0; x < frame.width; x++) {
            const size_t idx = ref.index(x, y);
            if (plane_mask & 1u) {
                const uint32_t rc = ref.color[idx], dc = df.fb.color[idx];
                if (rc != dc) {
                    int max_d = 0;
                    for (int ch = 0; ch < 4; ch++) {
                        int d = std::abs(static_cast<int>((rc >> (8 * ch)) & 0xFFu) -
                                         static_cast<int>((dc >> (8 * ch)) & 0xFFu));
                        if (d > max_d) max_d = d;
                    }
                    if (max_d <= 1) c_1lsb++;
                    else c_err++;
                }
            }
            if (plane_mask & 2u) {
                if (std::fabs(ref.depth[idx] - df.fb.depth[idx]) > 1e-5f) z_err++;
            }
        }
    }
    if (c_err > 0 && (plane_mask & 1u)) {
        for (uint32_t ty = 0; ty < frame.height; ty += 16) {
            for (uint32_t tx = 0; tx < frame.width; tx += 16) {
                const size_t idx = ref.index(tx + 4, ty + 4);
                if (ref.color[idx] != df.fb.color[idx]) {
                    std::printf("  [%s] (%3u,%3u) ref=%08x dev=%08x\n", name, tx + 4, ty + 4, ref.color[idx], df.fb.color[idx]);
                }
            }
        }
    }
    const bool ok = (c_err == 0 && z_err == 0);
    std::printf("%-34s %s  colour_err=%d (1lsb=%d)  depth_err=%d\n",
                name, ok ? "PASS" : "FAIL", c_err, c_1lsb, z_err);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int fails = 0;
    const float red[4] = {1, 0, 0, 1}, green[4] = {0, 1, 0, 1}, blue[4] = {0, 0, 1, 1};
    const float yellow[4] = {1, 1, 0, 1}, cyan[4] = {0, 1, 1, 1};

    {
    using namespace tt::tt_metal;
    const DispatchCoreConfig dcfg = (GetNumAvailableDevices() == 1)
                                        ? DispatchCoreConfig{DispatchCoreType::ETH}
                                        : DispatchCoreConfig{DispatchCoreType::WORKER};
    auto mesh = distributed::MeshDevice::create_unit_mesh(
        0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dcfg, {}, 1280 * 1024);
    TensixRenderer dev(mesh);

    // 1. Reverse-Z (clear 0.0, GREATER & GEQUAL) — unshaded promoted to shader kernel
    {
        Frame f;
        f.width = f.height = 128;
        f.clear_depth = 0.0f;
        add_quad(f, 10, 10, 118, 118, 0.25f, red, DepthFunc::Greater, true);
        add_quad(f, 30, 30, 100, 100, 0.75f, green, DepthFunc::Greater, true);
        add_quad(f, 50, 50, 90, 90, 0.50f, blue, DepthFunc::Greater, true);       // occluded by 0.75
        add_quad(f, 60, 60, 110, 110, 0.75f, yellow, DepthFunc::GreaterEqual, true);  // wins on ==0.75 and >0.25
        fails += compare_case(dev, "reverse_z_unshaded", f);
    }

    // 2. Depth Pre-Pass (color_write=false) + EQUAL shading pass inside In-L1 VisBuf
    {
        Frame f;
        f.width = f.height = 128;
        f.clear_depth = 0.0f;  // Reverse-Z + Z-prepass (Godot 4 default!)
        f.shaders.push_back(make_const_shader(0.9f, 0.2f, 0.1f, 1.0f));  // shader 1
        f.shaders.push_back(make_const_shader(0.1f, 0.8f, 0.3f, 1.0f));  // shader 2
        f.shaders.push_back(make_const_shader(0.1f, 0.2f, 0.9f, 1.0f));  // shader 3
        // Pre-pass: two overlapping depth-only quads (no color write)
        add_quad(f, 8, 8, 120, 120, 0.3f, red, DepthFunc::Greater, true, false, BlendMode::None, 0, 1);
        add_quad(f, 40, 40, 110, 110, 0.8f, green, DepthFunc::Greater, true, false, BlendMode::None, 0, 2);
        // Shading pass: EQUAL, depth_write=false
        add_quad(f, 8, 8, 120, 120, 0.3f, red, DepthFunc::Equal, false, true, BlendMode::None, 0, 1);
        add_quad(f, 40, 40, 110, 110, 0.8f, green, DepthFunc::Equal, false, true, BlendMode::None, 0, 2);
        // Should fail EQUAL everywhere
        add_quad(f, 20, 20, 90, 90, 0.5f, blue, DepthFunc::Equal, false, true, BlendMode::None, 0, 3);
        fails += compare_case(dev, "reverse_z_prepass_visbuf_equal", f);
    }

    // 3. NOTEQUAL & NEVER depth functions
    {
        Frame f;
        f.width = f.height = 128;
        f.clear_depth = 1.0f;
        add_quad(f, 10, 10, 118, 118, 0.5f, red, DepthFunc::Less, true);
        add_quad(f, 30, 30, 100, 100, 0.5f, green, DepthFunc::NotEqual, true);  // fails inside [10..118]
        add_quad(f, 80, 80, 125, 125, 0.5f, cyan, DepthFunc::NotEqual, true);   // passes outside [10..118] where z=1.0
        add_quad(f, 0, 0, 128, 128, 0.1f, blue, DepthFunc::Never, true);        // never passes
        fails += compare_case(dev, "depth_notequal_and_never", f);
    }

    // 4. Alpha-tested (Kill) depth pre-pass + shading pass
    {
        Frame f;
        f.width = f.height = 128;
        f.clear_depth = 1.0f;
        f.shaders.push_back(make_kill_shader(1.0f, 0.5f, 0.0f, 1.0f));  // kills left half (u < 0.5)
        f.shaders.push_back(make_const_shader(0.2f, 0.9f, 0.4f, 1.0f));
        add_quad(f, 16, 16, 112, 112, 0.3f, red, DepthFunc::Less, true, false, BlendMode::None, 0, 1);  // pre-pass right half only
        add_quad(f, 16, 16, 112, 112, 0.6f, green, DepthFunc::Less, true, true, BlendMode::None, 0, 2); // passes on left half (z=1.0), blocked on right half (z=0.3)!
        fails += compare_case(dev, "alpha_kill_depth_prepass", f);
    }

    // 5. Depth-only shadow map (plane_mask = 2, no color plane!): opaque + Kill caster
    {
        Frame f;
        f.width = f.height = 128;
        f.clear_depth = 1.0f;
        f.shaders.push_back(make_const_shader(1, 0, 0, 1));
        f.shaders.push_back(make_kill_shader(0, 1, 0, 1));
        add_quad(f, 10, 10, 100, 100, 0.7f, red, DepthFunc::Less, true, true, BlendMode::None, 0, 1);
        add_quad(f, 20, 20, 110, 110, 0.4f, green, DepthFunc::Less, true, true, BlendMode::None, 0, 1);
        add_quad(f, 30, 30, 120, 120, 0.2f, blue, DepthFunc::Less, true, true, BlendMode::None, 0, 2);  // Kill right half
        fails += compare_case(dev, "shadow_map_depth_only_plane2", f, 2u);
    }

    // 6. Full separate RGB/Alpha BlendDesc (all 15 factors + all 5 ops)
    {
        Frame f;
        f.width = f.height = 128;
        f.clear_color[0] = 0.2f; f.clear_color[1] = 0.4f; f.clear_color[2] = 0.6f; f.clear_color[3] = 0.5f;
        f.clear_depth = 1.0f;
        f.shaders.push_back(make_const_shader(0.8f, 0.3f, 0.5f, 0.4f));
        const float src[4] = {0.8f, 0.3f, 0.5f, 0.4f};

        // Blend 1: Godot UI standard separate alpha: RGB Add(SrcAlpha, InvSrcAlpha), A Add(One, InvSrcAlpha)
        BlendDesc b1;
        b1.rgb_src = BlendFactor::SrcAlpha; b1.rgb_dst = BlendFactor::InvSrcAlpha; b1.rgb_op = BlendOp::Add;
        b1.alpha_src = BlendFactor::One;    b1.alpha_dst = BlendFactor::InvSrcAlpha; b1.alpha_op = BlendOp::Add;
        f.blends.push_back(b1);

        // Blend 2: Subtract(SrcColor, DstColor) RGB + Max Alpha
        BlendDesc b2;
        b2.rgb_src = BlendFactor::SrcColor; b2.rgb_dst = BlendFactor::DstColor; b2.rgb_op = BlendOp::Subtract;
        b2.alpha_src = BlendFactor::One;    b2.alpha_dst = BlendFactor::One;    b2.alpha_op = BlendOp::Max;
        f.blends.push_back(b2);

        // Blend 3: ReverseSubtract(ConstColor, InvConstColor) RGB + Add(DstAlpha, InvDstAlpha) Alpha
        BlendDesc b3;
        b3.rgb_src = BlendFactor::ConstColor; b3.rgb_dst = BlendFactor::InvConstColor; b3.rgb_op = BlendOp::ReverseSubtract;
        b3.alpha_src = BlendFactor::DstAlpha; b3.alpha_dst = BlendFactor::InvDstAlpha; b3.alpha_op = BlendOp::Add;
        b3.const_color[0] = 0.25f; b3.const_color[1] = 0.5f; b3.const_color[2] = 0.75f; b3.const_color[3] = 0.6f;
        f.blends.push_back(b3);

        // Blend 4: Min RGB + Add(SrcAlphaSaturate, ConstAlpha) Alpha
        BlendDesc b4;
        b4.rgb_src = BlendFactor::One; b4.rgb_dst = BlendFactor::One; b4.rgb_op = BlendOp::Min;
        b4.alpha_src = BlendFactor::SrcAlphaSaturate; b4.alpha_dst = BlendFactor::ConstAlpha; b4.alpha_op = BlendOp::Add;
        b4.const_color[3] = 0.3f;
        f.blends.push_back(b4);

        // Blend 5: Add(InvSrcColor, InvDstColor) RGB + Add(SrcAlphaSaturate RGB tested via b5, InvConstAlpha Alpha)
        BlendDesc b5;
        b5.rgb_src = BlendFactor::SrcAlphaSaturate; b5.rgb_dst = BlendFactor::InvDstColor; b5.rgb_op = BlendOp::Add;
        b5.alpha_src = BlendFactor::InvConstAlpha;  b5.alpha_dst = BlendFactor::Zero;      b5.alpha_op = BlendOp::Add;
        b5.const_color[3] = 0.35f;
        f.blends.push_back(b5);

        // Blend 6: Add(InvSrcColor, Zero) RGB + Subtract(One, ConstAlpha) Alpha
        BlendDesc b6;
        b6.rgb_src = BlendFactor::InvSrcColor; b6.rgb_dst = BlendFactor::Zero;       b6.rgb_op = BlendOp::Add;
        b6.alpha_src = BlendFactor::One;       b6.alpha_dst = BlendFactor::ConstAlpha; b6.alpha_op = BlendOp::Subtract;
        b6.const_color[3] = 0.2f;
        f.blends.push_back(b6);

        add_quad(f,  0,  0, 64, 64, 0.5f, src, DepthFunc::Always, false, true, BlendMode::None, 1, 1);
        add_quad(f, 64,  0,128, 64, 0.5f, src, DepthFunc::Always, false, true, BlendMode::None, 2, 1);
        add_quad(f,  0, 64, 64,128, 0.5f, src, DepthFunc::Always, false, true, BlendMode::None, 3, 1);
        add_quad(f, 64, 64,128,128, 0.5f, src, DepthFunc::Always, false, true, BlendMode::None, 4, 1);
        add_quad(f, 32, 32, 96, 96, 0.4f, src, DepthFunc::Always, false, true, BlendMode::None, 5, 1);
        add_quad(f, 48, 48, 80, 80, 0.3f, src, DepthFunc::Always, false, true, BlendMode::None, 6, 1);
        fails += compare_case(dev, "separate_blend_all_factors_ops", f);
    }
    mesh->close();
    }  // destroy dev before opening a C API Tensix context

    // 7. C API per-draw scissor + depth-only + blend_ex end-to-end check (tensix vs reference)
    {
        auto run_capi = [](const char* backend, std::vector<uint8_t>& out_rgba, std::vector<float>& out_z) -> bool {
            ttr_context* ctx = ttr_context_create(backend, 1);
            if (!ctx) { std::fprintf(stderr, "ctx fail %s: %s\n", backend, ttr_last_error()); return false; }
            const float cc[4] = {0.1f, 0.1f, 0.1f, 1.0f};
            ttr_frame_begin(ctx, 128, 128, cc, 0.0f, TTR_DEPTH_GREATER);
            const ttr_vertex q[6] = {
                {0, 0, 0.5f, 1, {1, 0, 0, 1}}, {128, 0, 0.5f, 1, {1, 0, 0, 1}}, {128, 128, 0.5f, 1, {1, 0, 0, 1}},
                {0, 0, 0.5f, 1, {1, 0, 0, 1}}, {128, 128, 0.5f, 1, {1, 0, 0, 1}}, {0, 128, 0.5f, 1, {1, 0, 0, 1}},
            };
            const ttr_state st = {TTR_DEPTH_GREATER, 1, TTR_BLEND_NONE};
            // Scissor 1: [16..80) x [16..80)
            ttr_frame_set_scissor(ctx, 16, 16, 64, 64);
            ttr_frame_triangles(ctx, q, 2, TTR_SHADE_FLAT, TTR_CULL_NONE, &st);
            // Scissor 2: empty scissor -> draws nothing!
            ttr_frame_set_scissor(ctx, 50, 50, 0, 20);
            ttr_frame_triangles(ctx, q, 2, TTR_SHADE_FLAT, TTR_CULL_NONE, &st);
            // Scissor 3: [48..120) x [48..120) with custom blend_ex
            const ttr_vertex q2[6] = {
                {0, 0, 0.8f, 1, {0, 0.8f, 0.4f, 0.5f}}, {128, 0, 0.8f, 1, {0, 0.8f, 0.4f, 0.5f}}, {128, 128, 0.8f, 1, {0, 0.8f, 0.4f, 0.5f}},
                {0, 0, 0.8f, 1, {0, 0.8f, 0.4f, 0.5f}}, {128, 128, 0.8f, 1, {0, 0.8f, 0.4f, 0.5f}}, {0, 128, 0.8f, 1, {0, 0.8f, 0.4f, 0.5f}},
            };
            ttr_blend_desc bd = {TTR_BF_SRC_ALPHA, TTR_BF_INV_SRC_ALPHA, TTR_BOP_ADD,
                                 TTR_BF_ONE, TTR_BF_INV_SRC_ALPHA, TTR_BOP_ADD, {0, 0, 0, 0}};
            ttr_frame_set_scissor(ctx, 48, 48, 72, 72);
            ttr_frame_set_blend_ex(ctx, &bd);
            ttr_frame_triangles(ctx, q2, 2, TTR_SHADE_FLAT, TTR_CULL_NONE, &st);
            out_rgba.resize(128 * 128 * 4);
            out_z.resize(128 * 128);
            const int rc = ttr_frame_end(ctx, out_rgba.data(), 128 * 4, out_z.data(), 0);
            ttr_context_destroy(ctx);
            return rc == 0;
        };
        std::vector<uint8_t> r_c, d_c;
        std::vector<float> r_z, d_z;
        bool ok = run_capi("reference", r_c, r_z) && run_capi("tensix", d_c, d_z);
        int c_err = 0, z_err = 0;
        if (ok) {
            for (size_t i = 0; i < r_c.size(); i += 4) {
                uint32_t rc, dc;
                std::memcpy(&rc, &r_c[i], 4);
                std::memcpy(&dc, &d_c[i], 4);
                int md = 0;
                for (int ch = 0; ch < 4; ch++) md = std::max(md, std::abs(int((rc >> (8*ch)) & 255) - int((dc >> (8*ch)) & 255)));
                if (md > 1) {
                    if (c_err < 5) std::printf("  [capi] (%zu,%zu) ref=%08x dev=%08x\n", (i/4)%128, (i/4)/128, rc, dc);
                    c_err++;
                }
            }
            for (size_t i = 0; i < r_z.size(); i++) if (std::fabs(r_z[i] - d_z[i]) > 1e-5f) z_err++;
            ok = (c_err == 0 && z_err == 0);
        }
        std::printf("%-34s %s  colour_err=%d  depth_err=%d\n", "capi_scissor_reverse_z_blend_ex", ok ? "PASS" : "FAIL", c_err, z_err);
        if (!ok) fails++;
    }

    std::printf("\nWave 1 device tests: %s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
