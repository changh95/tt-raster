// SPDX-License-Identifier: Apache-2.0
//
// End-to-end verification and 1080p throughput benchmark for the Blackhole Software Texture Unit (Workstream 2):
// tests Nearest, Bilinear, Repeat/Clamp/Mirror wrap modes, PoT and non-PoT textures, multi-sampler + dependent
// texture reads, VisBuf opaque layers, and alpha-blended layers (compiled & interpreted) pixel-for-pixel against
// the CPU reference, then benchmarks 1920x1088 2048x2048 GDDR6 textured rendering.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>

#include "tensix/tensix_renderer.h"
#include "ttraster/reference.h"
#include "ttraster/setup.h"
#include "ttraster/tile.h"

using namespace ttr;
using namespace ttr::shader;

namespace {

Texture2D make_test_texture(uint32_t w, uint32_t h, uint32_t ws, uint32_t wt, uint32_t filt, uint64_t key, uint32_t seed) {
    Texture2D t;
    t.width = w;
    t.height = h;
    t.wrap_s = ws;
    t.wrap_t = wt;
    t.filter = filt;
    t.cache_key = key;
    t.pixels.resize(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const uint32_t hval = (x * 73856093u) ^ (y * 19349663u) ^ (seed * 83492791u);
            const uint32_t r = ((x * 255u) / std::max(1u, w - 1u) + (hval & 31u)) & 255u;
            const uint32_t g = ((y * 255u) / std::max(1u, h - 1u) + ((hval >> 8) & 31u)) & 255u;
            const uint32_t b = (((x ^ y) * 17u) + ((hval >> 16) & 63u)) & 255u;
            const uint32_t a = 128u + ((hval >> 24) & 127u);
            t.pixels[static_cast<size_t>(y) * w + x] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
    // Corner bit-pattern tests: 0x00000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF
    if (w >= 4 && h >= 1) {
        t.pixels[0] = 0x00000000u;
        t.pixels[1] = 0x7FFFFFFFu;
        t.pixels[2] = 0x80000000u;
        t.pixels[3] = 0xFFFFFFFFu;
    }
    return t;
}

void add_quad(Frame& f, uint16_t shader, float x0, float y0, float x1, float y1, float z,
              float u0, float v0, float u1, float v1, BlendMode blend = BlendMode::None) {
    const float px[4] = {x0, x1, x1, x0}, py[4] = {y0, y0, y1, y1};
    const float pu[4] = {u0, u1, u1, u0}, pv[4] = {v0, v0, v1, v1};
    const int tris[2][3] = {{0, 1, 2}, {0, 2, 3}};
    for (const auto& t : tris) {
        Triangle tri;
        tri.shader = shader;
        tri.own_state = true;
        tri.depth_func = DepthFunc::LessEqual;
        tri.depth_write = (blend == BlendMode::None);
        tri.blend = blend;
        tri.attr_offset = static_cast<uint32_t>(f.attrs.size());
        for (int k = 0; k < 3; k++) {
            tri.v[k] = Vertex{px[t[k]], py[t[k]], z, 1.0f, {0, 0, 0, 1}};
            f.attrs.push_back(pu[t[k]]);
            f.attrs.push_back(pv[t[k]]);
        }
        f.triangles.push_back(tri);
    }
}

ShaderProgram make_tex_shader(uint32_t sampler = 0) {
    ShaderBuilder sb(2);
    const uint32_t out = sb.alloc4();
    sb.tex2d(out, sb.in(0), sb.in(1), sampler);
    return sb.finish(out);
}

ShaderProgram make_dependent_shader() {
    // Dependent read: sample sampler 0, use its RG as offset into sampler 1, average both!
    ShaderBuilder sb(2);
    const uint32_t t0 = sb.alloc4();
    const uint32_t t1 = sb.alloc4();
    const uint32_t out = sb.alloc4();
    sb.tex2d(t0, sb.in(0), sb.in(1), 0);
    const uint32_t u2 = sb.emit(kOpMad, sb.reg(t0 + 0), sb.constant(0.5f), sb.in(0));
    const uint32_t v2 = sb.emit(kOpMad, sb.reg(t0 + 1), sb.constant(0.5f), sb.in(1));
    sb.tex2d(t1, sb.reg(u2), sb.reg(v2), 1);
    for (uint32_t c = 0; c < 4; c++) {
        const uint32_t s = sb.emit(kOpAdd, sb.reg(t0 + c), sb.reg(t1 + c));
        sb.emit_to(kOpMul, out + c, sb.reg(s), sb.constant(0.5f));
    }
    return sb.finish(out);
}

bool check_frame(TensixRenderer& renderer, const char* name, const Frame& frame, bool compiled, int max_tol) {
    const SetupResult setup = setup_frame(frame);
    const TileBins bins = bin_triangles(setup, frame.tiles_x(), frame.tiles_y());
    const Framebuffer ref = render_reference(frame, setup, bins);
    const auto plan = plan_balanced(renderer.worker_cores(), all_tiles(frame.tiles_x(), frame.tiles_y()), bins);
    DeviceOptions opt;
    opt.debug_planes = false;
    opt.plane_mask = 1u;
    opt.compile_shaders = compiled;
    const DeviceFrame dev = renderer.render(frame, setup, bins, plan, opt);

    int worst = 0;
    size_t diff_gt_tol = 0, diff_any = 0;
    for (uint32_t y = 0; y < frame.height; y++) {
        for (uint32_t x = 0; x < frame.width; x++) {
            const uint32_t a = ref.color[ref.index(x, y)];
            const uint32_t b = dev.fb.color[dev.fb.index(x, y)];
            if (a != b) {
                diff_any++;
                int d = 0;
                for (int c = 0; c < 4; c++) {
                    const int ca = static_cast<int>((a >> (8 * c)) & 0xFFu);
                    const int cb = static_cast<int>((b >> (8 * c)) & 0xFFu);
                    d = std::max(d, std::abs(ca - cb));
                }
                worst = std::max(worst, d);
                if (d > max_tol) diff_gt_tol++;
            }
        }
    }
    std::printf("  [%-42s] compiled=%d max_err=%d diff_any=%zu diff>%d=%zu  %s\n",
                name, compiled ? 1 : 0, worst, diff_any, max_tol, diff_gt_tol, diff_gt_tol == 0 ? "PASS" : "FAIL");
    if (diff_gt_tol > 0) {
        for (int k = 0; k < 4; k++) {
            const uint32_t px = k * 31, py = k * 29;
            std::printf("    (%u,%u) ref=%08x dev=%08x\n", px, py, ref.color[ref.index(px, py)], dev.fb.color[dev.fb.index(px, py)]);
        }
    }
    return diff_gt_tol == 0;
}

}  // namespace

int main() {
    using namespace tt::tt_metal;
    const char* disp = std::getenv("TTR_DISPATCH_CORE");
    const bool use_eth = disp != nullptr ? (std::strcmp(disp, "eth") == 0) : (GetNumAvailableDevices() == 1);
    const DispatchCoreConfig dcfg =
        use_eth ? DispatchCoreConfig{DispatchCoreType::ETH} : DispatchCoreConfig{DispatchCoreType::WORKER};
    auto mesh = distributed::MeshDevice::create_unit_mesh(
        0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dcfg, {}, 1280 * 1024);
    TensixRenderer renderer(mesh);

    bool ok = true;
    std::printf("=== Software Texture Unit: device vs CPU reference correctness ===\n");
    for (int compiled = 0; compiled <= 1; compiled++) {
        // 1. Nearest + Repeat/Clamp/Mirror + non-PoT
        for (uint32_t wrap = 0; wrap < 3; wrap++) {
            Frame f;
            f.width = 256; f.height = 256;
            f.textures.push_back(make_test_texture(173, 99, wrap, (wrap + 1) % 3, kFilterNearest, 100 + wrap, 1 + wrap));
            f.shaders.push_back(make_tex_shader(0));
            add_quad(f, 1, 0, 0, 256, 256, 0.5f, -0.75f, -0.5f, 2.25f, 1.75f);
            char label[64];
            std::snprintf(label, sizeof label, "nearest non-PoT 173x99 wrap=%u", wrap);
            ok &= check_frame(renderer, label, f, compiled != 0, 0);
        }
        // 2. Bilinear + Repeat/Clamp/Mirror + non-PoT
        for (uint32_t wrap = 0; wrap < 3; wrap++) {
            Frame f;
            f.width = 256; f.height = 256;
            f.textures.push_back(make_test_texture(173, 99, wrap, (wrap + 2) % 3, kFilterLinear, 200 + wrap, 11 + wrap));
            f.shaders.push_back(make_tex_shader(0));
            add_quad(f, 1, 0, 0, 256, 256, 0.5f, -0.75f, -0.5f, 2.25f, 1.75f);
            char label[64];
            std::snprintf(label, sizeof label, "bilinear non-PoT 173x99 wrap=%u", wrap);
            ok &= check_frame(renderer, label, f, compiled != 0, 1);
        }
        // 3. Multi-sampler dependent texture read + VisBuf multi-layer + alpha-blended overlay
        {
            Frame f;
            f.width = 256; f.height = 256;
            f.textures.push_back(make_test_texture(256, 256, kWrapRepeat, kWrapRepeat, kFilterLinear, 301, 42));
            f.textures.push_back(make_test_texture(128, 128, kWrapMirror, kWrapClamp, kFilterLinear, 302, 99));
            f.shaders.push_back(make_dependent_shader());
            add_quad(f, 1, 0, 0, 256, 256, 0.8f, 0.0f, 0.0f, 2.0f, 2.0f);
            add_quad(f, 1, 32, 32, 224, 224, 0.4f, -0.5f, 0.25f, 1.5f, 1.75f);
            add_quad(f, 1, 64, 64, 192, 192, 0.2f, 0.1f, 0.1f, 1.1f, 1.1f, BlendMode::Alpha);
            ok &= check_frame(renderer, "dependent 2-tex + VisBuf + blend", f, compiled != 0, 1);
        }
    }

    if (!ok) {
        std::printf("FAILED correctness checks!\n");
        renderer.release_device_resources();
        mesh->close();
        return 1;
    }

    std::printf("\n=== 1920x1088 2048x2048 (16 MiB GDDR6) Textured Throughput Benchmark ===\n");
    for (uint32_t filt : {kFilterNearest, kFilterLinear}) {
        Texture2D tex2k = make_test_texture(2048, 2048, kWrapRepeat, kWrapRepeat, filt, 9000 + filt, 777 + filt);
        for (int blended : {0, 1}) {
            for (int layers : {1, 4, 8, 16}) {
                Frame f;
                f.width = 1920; f.height = 1088;
                f.textures.push_back(tex2k);
                f.shaders.push_back(make_tex_shader(0));
                for (int l = 0; l < layers; l++) {
                    const float z = 0.9f - 0.02f * static_cast<float>(l);
                    add_quad(f, 1, 0, 0, 1920, 1088, z, 0.0f, 0.0f, 1.0f, 1.0f,
                             blended ? BlendMode::Alpha : BlendMode::None);
                }
                const SetupResult setup = setup_frame(f);
                const TileBins bins = bin_triangles(setup, f.tiles_x(), f.tiles_y());
                const auto plan = plan_balanced(renderer.worker_cores(), all_tiles(f.tiles_x(), f.tiles_y()), bins);
                DeviceOptions opt;
                opt.debug_planes = false;
                opt.plane_mask = 1u;
                opt.compile_shaders = true;
                opt.sync_stages = true;
                Framebuffer target;
                target.width = f.padded_width();
                target.height = f.padded_height();
                target.color.assign(static_cast<size_t>(target.width) * target.height, 0u);
                // Warmup (includes VRAM upload on 1st call + JIT cache)
                renderer.render(f, setup, bins, plan, opt, &target);
                renderer.render(f, setup, bins, plan, opt, &target);
                std::vector<double> totals, devs;
                for (int it = 0; it < 7; it++) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const DeviceFrame df = renderer.render(f, setup, bins, plan, opt, &target);
                    const double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    totals.push_back(tot);
                    devs.push_back(df.times.device_ms);
                }
                std::sort(totals.begin(), totals.end());
                std::sort(devs.begin(), devs.end());
                const double med_tot = totals[totals.size() / 2];
                const double med_dev = devs[devs.size() / 2];
                const double gpix = (1920.0 * 1088.0 * layers) / (med_dev * 1e6);
                std::printf("  %-8s %-7s layers=%2d: total=%6.2f ms (%5.1f FPS)  dev=%6.2f ms  eff=%.2f Gpix/s\n",
                            filt == kFilterNearest ? "NEAREST" : "LINEAR",
                            blended ? "BLENDED" : "OPAQUE",
                            layers, med_tot, 1000.0 / med_tot, med_dev, gpix);
            }
        }
    }

    renderer.release_device_resources();
    mesh->close();
    return 0;
}
