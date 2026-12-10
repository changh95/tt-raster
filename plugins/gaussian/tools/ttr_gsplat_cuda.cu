// SPDX-License-Identifier: Apache-2.0
//
// CUDA 3D Gaussian Splatting forward rasterizer benchmark on an NVIDIA GPU (docs/PLAN.md, R1).
// Implements the standard Kerbl et al. (SIGGRAPH 2023) GPU forward pipeline — EWA projection + SH
// evaluation, 16x16 tile key expansion, CUB/Thrust radix sort by (tile, depth), shared-memory
// front-to-back blending — on the exact same scene, camera and PLY reader as `plugins/gaussian`,
// checks PSNR against `ttr::gs::render_reference`, and reports the frame-time split
// (upload, project, sort, raster, read-back).
//
// Build (against built libttraster_gaussian.a and libttraster_core.a):
//   nvcc -O3 -std=c++20 -arch=native -Icore/src -Iplugins/gaussian/src plugins/gaussian/tools/ttr_gsplat_cuda.cu \
//        build/plugins/gaussian/libttraster_gaussian.a build/core/libttraster_core.a -lz -lpthread -o build/plugins/gaussian/ttr_gsplat_cuda
// Run:
//   build/plugins/gaussian/ttr_gsplat_cuda [--ply FILE | --demo N | --synth N] [--size 1280x720] [--runs 20]

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gs/ply.h"
#include "gs/render.h"

using namespace ttr;
using namespace ttr::gs;
using Clock = std::chrono::steady_clock;

namespace {

#define CUDA_CHECK(call)                                                                                      \
    do {                                                                                                      \
        const cudaError_t err__ = (call);                                                                     \
        if (err__ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            std::exit(1);                                                                                     \
        }                                                                                                     \
    } while (0)

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

constexpr uint32_t kTile = 16;
constexpr uint32_t kBlockPx = kTile * kTile;  // 256 threads per 16x16 tile

struct GpuCam {
    float view[16];
    float campos[3];
    float fx, fy, cx, cy, znear, limx, limy;
    uint32_t width, height, tx_n, ty_n;
    uint32_t sh_degree, sh_coeffs;
};

struct alignas(16) ProjSplat {
    float mx, my, depth, opacity;
    float conic0, conic1, conic2, radius;
    float r, g, b;
    uint32_t tile_box;  // packed x0, y0, x1, y1 (1 byte each, up to 255x255 tiles = 4080x4080 px)
};

__device__ __forceinline__ void d_sh_to_rgb(uint32_t degree, const float* __restrict__ sh, float x, float y, float z, float rgb[3]) {
    constexpr float kC0 = 0.28209479177387814f;
    constexpr float kC1 = 0.4886025119029199f;
    constexpr float kC2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f, -1.0925484305920792f, 0.5462742152960396f};
    constexpr float kC3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f, 0.3731763325901154f,
                              -0.4570457994644658f, 1.445305721320277f, -0.5900435899266435f};
    for (int c = 0; c < 3; c++) {
        float v = kC0 * sh[0 * 3 + c];
        if (degree > 0) {
            v += -kC1 * y * sh[1 * 3 + c] + kC1 * z * sh[2 * 3 + c] - kC1 * x * sh[3 * 3 + c];
            if (degree > 1) {
                const float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
                v += kC2[0] * xy * sh[4 * 3 + c] + kC2[1] * yz * sh[5 * 3 + c] + kC2[2] * (2.0f * zz - xx - yy) * sh[6 * 3 + c] +
                     kC2[3] * xz * sh[7 * 3 + c] + kC2[4] * (xx - yy) * sh[8 * 3 + c];
                if (degree > 2) {
                    v += kC3[0] * y * (3.0f * xx - yy) * sh[9 * 3 + c] + kC3[1] * xy * z * sh[10 * 3 + c] +
                         kC3[2] * y * (4.0f * zz - xx - yy) * sh[11 * 3 + c] + kC3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12 * 3 + c] +
                         kC3[4] * x * (4.0f * zz - xx - yy) * sh[13 * 3 + c] + kC3[5] * z * (xx - yy) * sh[14 * 3 + c] +
                         kC3[6] * x * (xx - 3.0f * yy) * sh[15 * 3 + c];
                }
            }
        }
        rgb[c] = fmaxf(v + 0.5f, 0.0f);
    }
}

__global__ void project_kernel(
    uint32_t n, GpuCam cam, const float* __restrict__ xyz, const float* __restrict__ scale,
    const float* __restrict__ rot, const float* __restrict__ opacity, const float* __restrict__ sh,
    ProjSplat* __restrict__ out, uint32_t* __restrict__ tile_counts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float px = xyz[3 * i], py = xyz[3 * i + 1], pz = xyz[3 * i + 2];
    const float tx = cam.view[0] * px + cam.view[1] * py + cam.view[2] * pz + cam.view[3];
    const float ty = cam.view[4] * px + cam.view[5] * py + cam.view[6] * pz + cam.view[7];
    const float tz = cam.view[8] * px + cam.view[9] * py + cam.view[10] * pz + cam.view[11];
    const float o = opacity[i];
    if (!(tz > cam.znear) || o < (1.0f / 255.0f)) {
        tile_counts[i] = 0;
        return;
    }

    const float r = rot[4 * i], x = rot[4 * i + 1], y = rot[4 * i + 2], z = rot[4 * i + 3];
    const float R[9] = {1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
                        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
                        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)};
    const float sx = scale[3 * i], sy = scale[3 * i + 1], sz = scale[3 * i + 2];
    const float s[3] = {sx, sy, sz};
    float M[9], cov3[9];
    for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) M[a * 3 + c] = R[a * 3 + c] * s[c];
    for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) cov3[a * 3 + c] = M[a * 3] * M[c * 3] + M[a * 3 + 1] * M[c * 3 + 1] + M[a * 3 + 2] * M[c * 3 + 2];

    const float cxz = fminf(fmaxf(tx / tz, -cam.limx), cam.limx) * tz;
    const float cyz = fminf(fmaxf(ty / tz, -cam.limy), cam.limy) * tz;
    const float J[6] = {cam.fx / tz, 0.0f, -cam.fx * cxz / (tz * tz), 0.0f, cam.fy / tz, -cam.fy * cyz / (tz * tz)};
    float T[6], TC[6];
    for (int a = 0; a < 2; a++) for (int c = 0; c < 3; c++) T[a * 3 + c] = J[a * 3] * cam.view[c] + J[a * 3 + 1] * cam.view[4 + c] + J[a * 3 + 2] * cam.view[8 + c];
    for (int a = 0; a < 2; a++) for (int c = 0; c < 3; c++) TC[a * 3 + c] = T[a * 3] * cov3[c] + T[a * 3 + 1] * cov3[3 + c] + T[a * 3 + 2] * cov3[6 + c];
    const float ca = TC[0] * T[0] + TC[1] * T[1] + TC[2] * T[2] + 0.3f;
    const float cb = TC[0] * T[3] + TC[1] * T[4] + TC[2] * T[5];
    const float cc = TC[3] * T[3] + TC[4] * T[4] + TC[5] * T[5] + 0.3f;
    const float det = ca * cc - cb * cb;
    if (!(det > 0.0f) || !isfinite(det)) {
        tile_counts[i] = 0;
        return;
    }
    const float mid = 0.5f * (ca + cc);
    const float lambda1 = mid + sqrtf(fmaxf(0.1f, mid * mid - det));
    const float radius = sqrtf(2.0f * logf(255.0f * o) * lambda1) + 1.0f;
    const float mx = cam.fx * tx / tz + cam.cx, my = cam.fy * ty / tz + cam.cy;
    if (mx + radius < 0.0f || mx - radius > static_cast<float>(cam.width) || my + radius < 0.0f || my - radius > static_cast<float>(cam.height)) {
        tile_counts[i] = 0;
        return;
    }

    const int x0 = max(0, static_cast<int>(floorf((mx - radius) / kTile)));
    const int x1 = min(static_cast<int>(cam.tx_n) - 1, static_cast<int>(floorf((mx + radius) / kTile)));
    const int y0 = max(0, static_cast<int>(floorf((my - radius) / kTile)));
    const int y1 = min(static_cast<int>(cam.ty_n) - 1, static_cast<int>(floorf((my + radius) / kTile)));
    if (x0 > x1 || y0 > y1) {
        tile_counts[i] = 0;
        return;
    }

    float dx = px - cam.campos[0], dy = py - cam.campos[1], dz = pz - cam.campos[2];
    const float inv_l = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-20f);
    float rgb[3];
    d_sh_to_rgb(cam.sh_degree, sh + static_cast<size_t>(i) * cam.sh_coeffs * 3, dx * inv_l, dy * inv_l, dz * inv_l, rgb);

    ProjSplat sp;
    sp.mx = mx; sp.my = my; sp.depth = tz; sp.opacity = o;
    sp.conic0 = cc / det; sp.conic1 = -cb / det; sp.conic2 = ca / det; sp.radius = radius;
    sp.r = rgb[0]; sp.g = rgb[1]; sp.b = rgb[2];
    sp.tile_box = static_cast<uint32_t>(x0) | (static_cast<uint32_t>(y0) << 8) | (static_cast<uint32_t>(x1) << 16) | (static_cast<uint32_t>(y1) << 24);
    out[i] = sp;
    tile_counts[i] = static_cast<uint32_t>((x1 - x0 + 1) * (y1 - y0 + 1));
}

__global__ void emit_keys_kernel(
    uint32_t n, uint32_t tx_n, const ProjSplat* __restrict__ splats, const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ counts, uint64_t* __restrict__ keys, uint32_t* __restrict__ vals) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || counts[i] == 0) return;
    const ProjSplat sp = splats[i];
    const uint32_t x0 = sp.tile_box & 0xFFu, y0 = (sp.tile_box >> 8) & 0xFFu;
    const uint32_t x1 = (sp.tile_box >> 16) & 0xFFu, y1 = (sp.tile_box >> 24) & 0xFFu;
    const uint32_t depth_bits = __float_as_uint(sp.depth);  // positive float -> unsigned order matches float order
    uint32_t off = offsets[i];
    for (uint32_t ty = y0; ty <= y1; ty++) {
        for (uint32_t tx = x0; tx <= x1; tx++) {
            const uint64_t tile = static_cast<uint64_t>(ty * tx_n + tx);
            keys[off] = (tile << 32) | static_cast<uint64_t>(depth_bits);
            vals[off] = i;
            off++;
        }
    }
}

__global__ void find_ranges_kernel(uint32_t total, const uint64_t* __restrict__ keys, uint2* __restrict__ ranges) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t tile = static_cast<uint32_t>(keys[i] >> 32);
    if (i == 0) {
        ranges[tile].x = 0;
    } else {
        const uint32_t prev = static_cast<uint32_t>(keys[i - 1] >> 32);
        if (tile != prev) {
            ranges[prev].y = i;
            ranges[tile].x = i;
        }
    }
    if (i + 1 == total) ranges[tile].y = total;
}

__global__ void blend_tiles_kernel(
    uint32_t W, uint32_t H, uint32_t tx_n, float bg_r, float bg_g, float bg_b,
    const uint2* __restrict__ ranges, const uint32_t* __restrict__ vals, const ProjSplat* __restrict__ splats,
    uint8_t* __restrict__ out_rgba) {
    const uint32_t tx = blockIdx.x, ty = blockIdx.y;
    const uint32_t tile = ty * tx_n + tx;
    const uint32_t px = tx * kTile + threadIdx.x;
    const uint32_t py = ty * kTile + threadIdx.y;
    const uint32_t tid = threadIdx.y * kTile + threadIdx.x;
    const bool inside = px < W && py < H;
    const float fx = static_cast<float>(px) + 0.5f, fy = static_cast<float>(py) + 0.5f;

    const uint2 rng = ranges[tile];
    const uint32_t count = rng.y - rng.x;

    __shared__ float s_mx[kBlockPx], s_my[kBlockPx], s_op[kBlockPx];
    __shared__ float s_c0[kBlockPx], s_c1[kBlockPx], s_c2[kBlockPx];
    __shared__ float s_r[kBlockPx], s_g[kBlockPx], s_b[kBlockPx];

    float T = 1.0f, cr = 0.0f, cg = 0.0f, cb = 0.0f;
    bool done = !inside;

    for (uint32_t base = 0; base < count; base += kBlockPx) {
        if (__syncthreads_and(done)) break;
        const uint32_t batch = min(kBlockPx, count - base);
        if (tid < batch) {
            const ProjSplat sp = splats[vals[rng.x + base + tid]];
            s_mx[tid] = sp.mx; s_my[tid] = sp.my; s_op[tid] = sp.opacity;
            s_c0[tid] = sp.conic0; s_c1[tid] = sp.conic1; s_c2[tid] = sp.conic2;
            s_r[tid] = sp.r; s_g[tid] = sp.g; s_b[tid] = sp.b;
        }
        __syncthreads();
        if (!done) {
            for (uint32_t k = 0; k < batch; k++) {
                const float dx = fx - s_mx[k], dy = fy - s_my[k];
                const float power = -0.5f * (s_c0[k] * dx * dx + s_c2[k] * dy * dy) - s_c1[k] * dx * dy;
                if (power > 0.0f) continue;
                const float alpha = fminf(0.99f, s_op[k] * expf(power));
                if (alpha < (1.0f / 255.0f)) continue;
                const float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) { done = true; break; }
                const float w = alpha * T;
                cr += s_r[k] * w; cg += s_g[k] * w; cb += s_b[k] * w;
                T = test_T;
            }
        }
    }

    if (inside) {
        const size_t o = (static_cast<size_t>(py) * W + px) * 4;
        auto q = [](float v) -> uint8_t { return static_cast<uint8_t>(lrintf(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f)); };
        out_rgba[o + 0] = q(cr + T * bg_r);
        out_rgba[o + 1] = q(cg + T * bg_g);
        out_rgba[o + 2] = q(cb + T * bg_b);
        out_rgba[o + 3] = 255;
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::string ply, out_prefix;
    size_t synth = 0, demo = 0;
    uint32_t seed = 1, sh_degree = 3, W = 1280, H = 720;
    float fov = 60, azimuth = 30, elevation = 20, distance = 0;
    float bg[3] = {0, 0, 0};
    int runs = 20;
    bool no_ref = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--ply") ply = next();
        else if (a == "--synth") synth = static_cast<size_t>(std::atoll(next()));
        else if (a == "--demo") demo = static_cast<size_t>(std::atoll(next()));
        else if (a == "--seed") seed = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "--sh-degree") sh_degree = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "--size") std::sscanf(next(), "%ux%u", &W, &H);
        else if (a == "--fov") fov = static_cast<float>(std::atof(next()));
        else if (a == "--azimuth") azimuth = static_cast<float>(std::atof(next()));
        else if (a == "--elevation") elevation = static_cast<float>(std::atof(next()));
        else if (a == "--distance") distance = static_cast<float>(std::atof(next()));
        else if (a == "--bg") std::sscanf(next(), "%f,%f,%f", &bg[0], &bg[1], &bg[2]);
        else if (a == "--runs") runs = std::atoi(next());
        else if (a == "--no-ref") no_ref = true;
        else if (a == "--out") out_prefix = next();
        else { std::fprintf(stderr, "ttr_gsplat_cuda: unknown option %s\n", a.c_str()); return 2; }
    }

    GaussianScene scene;
    std::string err;
    if (!ply.empty()) {
        if (!read_ply(ply, &scene, &err)) { std::fprintf(stderr, "ttr_gsplat_cuda: %s\n", err.c_str()); return 1; }
    } else if (demo > 0) {
        scene = make_demo_scene(demo, seed);
    } else if (synth > 0) {
        scene = make_synthetic_scene(synth, seed, sh_degree);
    } else {
        std::fprintf(stderr, "ttr_gsplat_cuda: give --ply FILE, --synth N or --demo N\n");
        return 2;
    }

    // Same camera placement as ttr_gsplat.cpp.
    std::vector<float> xs, ys, zs;
    for (size_t i = 0; i < scene.size(); i += std::max<size_t>(1, scene.size() / 20000)) {
        xs.push_back(scene.xyz[3 * i]); ys.push_back(scene.xyz[3 * i + 1]); zs.push_back(scene.xyz[3 * i + 2]);
    }
    auto medf = [](std::vector<float> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
    const float centre[3] = {medf(xs), medf(ys), medf(zs)};
    if (distance <= 0) {
        std::vector<float> r;
        for (size_t i = 0; i < xs.size(); i++)
            r.push_back(std::sqrt((xs[i] - centre[0]) * (xs[i] - centre[0]) + (ys[i] - centre[1]) * (ys[i] - centre[1]) + (zs[i] - centre[2]) * (zs[i] - centre[2])));
        std::nth_element(r.begin(), r.begin() + r.size() * 9 / 10, r.end());
        distance = 2.2f * r[r.size() * 9 / 10] / std::tan(0.5f * fov * 3.14159265f / 180.0f) * 0.5f + r[r.size() * 9 / 10];
    }
    const float az = azimuth * 3.14159265f / 180.0f, el = elevation * 3.14159265f / 180.0f;
    const float eye[3] = {centre[0] + distance * std::cos(el) * std::sin(az), centre[1] + distance * std::sin(el), centre[2] + distance * std::cos(el) * std::cos(az)};
    const float up[3] = {0, 1, 0};
    const Camera cam = Camera::look_at(eye, centre, up, fov, W, H);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("CUDA device 0: %s | scene: %zu Gaussians, SH degree %u, %ux%u\n", prop.name, scene.size(), scene.sh_degree, W, H);

    Image ref_img;
    if (!no_ref) {
        auto t0 = Clock::now();
        ProjectStats ps;
        const std::vector<Splat> splats = project(scene, cam, &ps);
        const double proj_ms = ms_since(t0);
        RenderStats rs;
        const FloatImage f = render_reference(splats, cam, bg, &rs);
        ref_img = to_image(f);
        std::printf("CPU float reference: project %.1f ms (%zu kept), bin %.1f ms, raster %.1f ms (%zu 32x32 records)\n",
                    proj_ms, ps.kept, rs.bin_ms, rs.raster_ms, rs.tile_records);
        if (!out_prefix.empty()) write_png(out_prefix + "_ref.png", ref_img);
    }

    const uint32_t n = static_cast<uint32_t>(scene.size());
    const uint32_t tx_n = (W + kTile - 1) / kTile, ty_n = (H + kTile - 1) / kTile;
    const uint32_t n_tiles = tx_n * ty_n;
    GpuCam gcam{};
    std::memcpy(gcam.view, cam.view, sizeof gcam.view);
    cam.position(gcam.campos);
    gcam.fx = cam.fx; gcam.fy = cam.fy; gcam.cx = cam.cx; gcam.cy = cam.cy; gcam.znear = cam.znear;
    gcam.limx = 1.3f * 0.5f * static_cast<float>(W) / cam.fx;
    gcam.limy = 1.3f * 0.5f * static_cast<float>(H) / cam.fy;
    gcam.width = W; gcam.height = H; gcam.tx_n = tx_n; gcam.ty_n = ty_n;
    gcam.sh_degree = scene.sh_degree; gcam.sh_coeffs = scene.sh_coeffs();

    // Scene upload (one-time for static scene, timed separately).
    auto tu0 = Clock::now();
    thrust::device_vector<float> d_xyz(scene.xyz), d_scale(scene.scale), d_rot(scene.rot), d_op(scene.opacity), d_sh(scene.sh);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double upload_scene_ms = ms_since(tu0);

    thrust::device_vector<ProjSplat> d_splats(n);
    thrust::device_vector<uint32_t> d_counts(n), d_offsets(n);
    thrust::device_vector<uint2> d_ranges(n_tiles);
    thrust::device_vector<uint64_t> d_keys;
    thrust::device_vector<uint32_t> d_vals;
    uint8_t* d_rgba = nullptr;
    uint8_t* h_rgba = nullptr;
    const size_t img_bytes = static_cast<size_t>(W) * H * 4;
    CUDA_CHECK(cudaMalloc(&d_rgba, img_bytes));
    CUDA_CHECK(cudaHostAlloc(&h_rgba, img_bytes, cudaHostAllocDefault));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    auto run_frame = [&](double& proj_ms, double& sort_ms, double& rast_ms, double& rb_ms, uint32_t& total_keys) {
        const uint32_t blk = (n + 255) / 256;
        CUDA_CHECK(cudaEventRecord(e0));
        project_kernel<<<blk, 256>>>(
            n, gcam, thrust::raw_pointer_cast(d_xyz.data()), thrust::raw_pointer_cast(d_scale.data()),
            thrust::raw_pointer_cast(d_rot.data()), thrust::raw_pointer_cast(d_op.data()),
            thrust::raw_pointer_cast(d_sh.data()), thrust::raw_pointer_cast(d_splats.data()),
            thrust::raw_pointer_cast(d_counts.data()));
        thrust::exclusive_scan(d_counts.begin(), d_counts.end(), d_offsets.begin());
        uint32_t last_off = 0, last_cnt = 0;
        CUDA_CHECK(cudaMemcpy(&last_off, thrust::raw_pointer_cast(d_offsets.data()) + n - 1, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&last_cnt, thrust::raw_pointer_cast(d_counts.data()) + n - 1, 4, cudaMemcpyDeviceToHost));
        total_keys = last_off + last_cnt;
        CUDA_CHECK(cudaEventRecord(e1));

        if (d_keys.size() < total_keys) { d_keys.resize(total_keys); d_vals.resize(total_keys); }
        CUDA_CHECK(cudaMemset(thrust::raw_pointer_cast(d_ranges.data()), 0, n_tiles * sizeof(uint2)));
        if (total_keys > 0) {
            emit_keys_kernel<<<blk, 256>>>(
                n, tx_n, thrust::raw_pointer_cast(d_splats.data()), thrust::raw_pointer_cast(d_offsets.data()),
                thrust::raw_pointer_cast(d_counts.data()), thrust::raw_pointer_cast(d_keys.data()),
                thrust::raw_pointer_cast(d_vals.data()));
            thrust::sort_by_key(d_keys.begin(), d_keys.begin() + total_keys, d_vals.begin());
            find_ranges_kernel<<<(total_keys + 255) / 256, 256>>>(
                total_keys, thrust::raw_pointer_cast(d_keys.data()), thrust::raw_pointer_cast(d_ranges.data()));
        }
        CUDA_CHECK(cudaEventRecord(e2));

        blend_tiles_kernel<<<dim3(tx_n, ty_n), dim3(kTile, kTile)>>>(
            W, H, tx_n, bg[0], bg[1], bg[2], thrust::raw_pointer_cast(d_ranges.data()),
            thrust::raw_pointer_cast(d_vals.data()), thrust::raw_pointer_cast(d_splats.data()), d_rgba);
        CUDA_CHECK(cudaEventRecord(e3));
        CUDA_CHECK(cudaEventSynchronize(e3));

        float p = 0, s = 0, r = 0;
        CUDA_CHECK(cudaEventElapsedTime(&p, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&s, e1, e2));
        CUDA_CHECK(cudaEventElapsedTime(&r, e2, e3));
        proj_ms = p; sort_ms = s; rast_ms = r;

        auto tr0 = Clock::now();
        CUDA_CHECK(cudaMemcpy(h_rgba, d_rgba, img_bytes, cudaMemcpyDeviceToHost));
        rb_ms = ms_since(tr0);
    };

    double dp = 0, ds = 0, dr = 0, drb = 0;
    uint32_t total_keys = 0;
    for (int w_i = 0; w_i < 3; w_i++) run_frame(dp, ds, dr, drb, total_keys);

    std::vector<double> vp, vs, vr, vrb, vgpu, vtot;
    for (int i = 0; i < runs; i++) {
        run_frame(dp, ds, dr, drb, total_keys);
        vp.push_back(dp); vs.push_back(ds); vr.push_back(dr); vrb.push_back(drb);
        vgpu.push_back(dp + ds + dr);
        vtot.push_back(dp + ds + dr + drb);
    }

    Image gpu_img;
    gpu_img.width = W; gpu_img.height = H;
    gpu_img.rgba.assign(h_rgba, h_rgba + img_bytes);
    if (!out_prefix.empty()) write_png(out_prefix + "_cuda.png", gpu_img);

    std::printf("CUDA 3DGS (median x%d): one-time scene upload %.2f ms | %u 16x16 keys | "
                "project %.2f ms  sort %.2f ms  raster %.2f ms (device %.2f ms)  readback %.2f ms | "
                "total with readback %.2f ms (%.0f FPS)\n",
                runs, upload_scene_ms, total_keys, median(vp), median(vs), median(vr), median(vgpu),
                median(vrb), median(vtot), 1000.0 / median(vtot));
    if (!no_ref) {
        uint32_t maxerr = 0;
        const double p = psnr_rgb(ref_img, gpu_img, &maxerr);
        std::printf("CUDA vs CPU float reference: PSNR %.2f dB, max error %u levels\n", p, maxerr);
    }

    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaEventDestroy(e2)); CUDA_CHECK(cudaEventDestroy(e3));
    CUDA_CHECK(cudaFree(d_rgba));
    CUDA_CHECK(cudaFreeHost(h_rgba));
    return 0;
}
