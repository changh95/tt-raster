// SPDX-License-Identifier: Apache-2.0
//
// CUDA reference benchmark for the core test scenes on an NVIDIA GPU (docs/PLAN.md, R1).
// Implements the same tile-based 32x32 software rasterizer contract (FP32 tile-relative edge
// functions, depth tests, perspective colours, per-triangle blend state and fragment shader ISA)
// on CUDA, checks every pixel against the CPU reference and committed goldens, and reports the
// frame-time split (setup, bin, encode, upload, device, readback).
//
// Build (against a built core/libttraster_core.a):
//   nvcc -O3 -std=c++20 -arch=native -Icore/src core/tools/ttr_cuda_bench.cu build/core/libttraster_core.a -lz -lpthread -o build/core/tools/ttr_cuda_bench
// Run:
//   build/core/tools/ttr_cuda_bench [scene|all] [--size 1920x1088] [--bench 20] [--golden]

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tensix/kernels/raster_layout.h"
#include "ttraster/image.h"
#include "ttraster/parallel.h"
#include "ttraster/reference.h"
#include "ttraster/scenes.h"
#include "ttraster/shader.h"
#include "ttraster/tile.h"

using namespace ttr;
using Clock = std::chrono::steady_clock;

namespace {

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        const cudaError_t err__ = (call);                                                                   \
        if (err__ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            std::exit(1);                                                                                   \
        }                                                                                                   \
    } while (0)

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct alignas(16) CudaTriRecord {
    float ea[3], eb[3], ec[3];
    float zc, zx, zy;
    float cc[4], cgx[4], cgy[4];
    float wc, wx, wy;
    uint32_t flags;       // bit 0 flat, bit 1 full, bit 2 persp, bit 3 depth_write, bits 4..5 depth_func, bits 6..8 blend, bit 9 shader
    uint32_t shader_id;   // 0-based index into program table when bit 9 set
    uint32_t plane_off;   // offset into extra_planes (3 floats per varying) when bit 9 set
    uint32_t pad;
};

struct CudaShaderMeta {
    uint32_t code_off;
    uint32_t n_instr;
    uint32_t const_off;
    uint32_t num_inputs;
    uint32_t out_reg;
    int32_t fragcoord_reg;
};

__device__ __forceinline__ uint8_t d_quantize(float v) {
    if (!(v >= 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(floorf(fmaf(v, 255.0f, 0.5f)));
}

__device__ __forceinline__ uint32_t d_pack_rgba8(float r, float g, float b, float a) {
    return static_cast<uint32_t>(d_quantize(r)) | (static_cast<uint32_t>(d_quantize(g)) << 8) |
           (static_cast<uint32_t>(d_quantize(b)) << 16) | (static_cast<uint32_t>(d_quantize(a)) << 24);
}

__device__ __forceinline__ float d_clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

__device__ __forceinline__ float d_sat(float v) { return v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f; }

__device__ __forceinline__ float d_blend(uint32_t mode, float s, float sa, float d) {
    // Matches ttr::layout::kBlendCoef: {ka_c, ka_sa, kb_c, kb_sa, kb_s}
    float ka_c = 0.0f, ka_sa = 0.0f, kb_c = 0.0f, kb_sa = 0.0f, kb_s = 0.0f;
    switch (mode) {
        case 1: ka_sa = 1.0f; kb_c = 1.0f; kb_sa = -1.0f; break;   // Alpha
        case 2: ka_c = 1.0f; kb_c = 1.0f; break;                   // Add
        case 3: ka_c = 1.0f; kb_c = 1.0f; kb_sa = -1.0f; break;    // Premultiplied
        case 4: kb_s = 1.0f; break;                                // Multiply
        case 5: ka_sa = 1.0f; kb_c = 1.0f; break;                  // AlphaAdd
        default: return s;
    }
    const float a = fmaf(sa, ka_sa, ka_c);
    const float bp = fmaf(sa, kb_sa, kb_c);
    const float b = fmaf(s, kb_s, bp);
    return d_clamp01(fmaf(s, a, d * b));
}

__device__ bool d_run_shader(
    const CudaShaderMeta& m, const uint32_t* __restrict__ code, const float* __restrict__ consts,
    const float* __restrict__ planes, uint32_t plane_off, bool persp, float ddx, float ddy,
    float fx, float fy, float z, float wv, float out_rgba[4]) {
    using namespace ttr::shader;
    float r[kMaxRegs];
    const float q = persp ? 1.0f / wv : 1.0f;
    for (uint32_t k = 0; k < m.num_inputs; k++) {
        const float c = planes[plane_off + 3 * k + 0];
        const float gx = planes[plane_off + 3 * k + 1];
        const float gy = planes[plane_off + 3 * k + 2];
        const float v = fmaf(gx, ddx, fmaf(gy, ddy, c));
        r[k] = persp ? v * q : v;
    }
    if (m.fragcoord_reg >= 0) {
        r[m.fragcoord_reg + 0] = fx;
        r[m.fragcoord_reg + 1] = fy;
        r[m.fragcoord_reg + 2] = z;
        r[m.fragcoord_reg + 3] = wv;
    }
    bool killed = false;
    const uint32_t* prog = code + m.code_off;
    const float* kc = consts + m.const_off;
    for (uint32_t n = 0; n < m.n_instr; n++) {
        const uint32_t w0 = prog[n * kInstrWords + 0];
        const uint32_t op = instr_op(w0);
        const uint32_t ns = op_sources(op);
        float v[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0; s < ns; s++) {
            const uint32_t w = prog[n * kInstrWords + 1 + s];
            float x = (w & kSrcConst) ? kc[w & kSrcIndexMask] : r[w & kSrcIndexMask];
            if (w & kSrcAbs) x = fabsf(x);
            if (w & kSrcNeg) x = -x;
            v[s] = x;
        }
        const float a = v[0], b = v[1], c = v[2];
        float d = 0.0f;
        switch (op) {
            case kOpMov: d = a; break;
            case kOpAdd: d = a + b; break;
            case kOpMul: d = a * b; break;
            case kOpMad: d = fmaf(a, b, c); break;
            case kOpMin: d = b < a ? b : a; break;
            case kOpMax: d = b > a ? b : a; break;
            case kOpFrc: d = a - floorf(a); break;
            case kOpFlr: d = floorf(a); break;
            case kOpRcp: d = 1.0f / a; break;
            case kOpRsq: d = 1.0f / sqrtf(fabsf(a)); break;
            case kOpSqrt: d = sqrtf(fabsf(a)); break;
            case kOpEx2: d = exp2f(a); break;
            case kOpLg2: d = log2f(fabsf(a)); break;
            case kOpSin: d = sinf(a); break;
            case kOpCos: d = cosf(a); break;
            case kOpSlt: d = a < b ? 1.0f : 0.0f; break;
            case kOpSge: d = a >= b ? 1.0f : 0.0f; break;
            case kOpSeq: d = a == b ? 1.0f : 0.0f; break;
            case kOpSne: d = a != b ? 1.0f : 0.0f; break;
            case kOpCmp: d = a < 0.0f ? b : c; break;
            case kOpSel: d = a != 0.0f ? b : c; break;
            case kOpKill: killed |= a < 0.0f; continue;
            default: break;
        }
        if (instr_flags(w0) & kFlagSat) d = d_sat(d);
        r[instr_dst(w0)] = d;
    }
    if (killed) return true;
    for (int k = 0; k < 4; k++) out_rgba[k] = r[m.out_reg + k];
    return false;
}

// One 256-thread block per 32x32 tile (each thread handles 4 pixels in a column).
__global__ void raster_tiles_kernel(
    uint32_t tiles_x, uint32_t padded_w, uint32_t clear_packed, float clear_r, float clear_g, float clear_b, float clear_a,
    float clear_depth, bool float_target, bool rgba8_target,
    const uint32_t* __restrict__ tile_off, const CudaTriRecord* __restrict__ recs,
    const CudaShaderMeta* __restrict__ metas, const uint32_t* __restrict__ sh_code, const float* __restrict__ sh_consts,
    const float* __restrict__ sh_planes, uint32_t* __restrict__ out_color) {
    const uint32_t tile = blockIdx.x;
    const uint32_t tx = tile % tiles_x;
    const uint32_t ty = tile / tiles_x;
    const uint32_t beg = tile_off[tile], end = tile_off[tile + 1];

    const uint32_t lx = threadIdx.x;        // 0..31
    const uint32_t ly0 = threadIdx.y * 4;   // 0, 4, ..., 28
    const float ddx = static_cast<float>(16 * static_cast<int>(lx) - 248);

    if (beg == end) {
        const uint32_t px = tx * 32 + lx;
        for (int k = 0; k < 4; k++) {
            const uint32_t py = ty * 32 + ly0 + k;
            out_color[static_cast<size_t>(py) * padded_w + px] = clear_packed;
        }
        return;
    }

    float zbuf[4], cr[4], cg[4], cb[4], ca[4];
    uint32_t pcol[4];
    for (int k = 0; k < 4; k++) {
        zbuf[k] = clear_depth;
        cr[k] = clear_r; cg[k] = clear_g; cb[k] = clear_b; ca[k] = clear_a;
        pcol[k] = clear_packed;
    }
    const float tcx = static_cast<float>(tx * 32 + 16);
    const float tcy = static_cast<float>(ty * 32 + 16);

    for (uint32_t r = beg; r < end; r++) {
        const CudaTriRecord rec = recs[r];
        const bool flat = (rec.flags & 1u) != 0;
        const bool full = (rec.flags & 2u) != 0;
        const bool persp = (rec.flags & 4u) != 0;
        const bool dwrite = (rec.flags & 8u) != 0;
        const uint32_t df = (rec.flags >> 4) & 3u;
        const uint32_t blend = (rec.flags >> 6) & 7u;
        const bool shaded = (rec.flags & 512u) != 0;

        for (int k = 0; k < 4; k++) {
            const float ddy = static_cast<float>(16 * static_cast<int>(ly0 + k) - 248);
            if (!full) {
                if (fmaf(rec.ea[0], ddx, fmaf(rec.eb[0], ddy, rec.ec[0])) < 0.0f) continue;
                if (fmaf(rec.ea[1], ddx, fmaf(rec.eb[1], ddy, rec.ec[1])) < 0.0f) continue;
                if (fmaf(rec.ea[2], ddx, fmaf(rec.eb[2], ddy, rec.ec[2])) < 0.0f) continue;
            }
            const float z = fmaf(rec.zx, ddx, fmaf(rec.zy, ddy, rec.zc));
            if (df == 0u) {
                if (!(z < zbuf[k])) continue;
            } else if (df == 1u) {
                if (!(z <= zbuf[k])) continue;
            }
            float rgba[4];
            if (shaded) {
                const float wv = fmaf(rec.wx, ddx, fmaf(rec.wy, ddy, rec.wc));
                const float fx = fmaf(ddx, 0.0625f, tcx);
                const float fy = fmaf(ddy, 0.0625f, tcy);
                if (d_run_shader(metas[rec.shader_id], sh_code, sh_consts, sh_planes, rec.plane_off, persp, ddx, ddy, fx, fy, z, wv, rgba)) {
                    continue;
                }
            } else if (flat) {
                rgba[0] = rec.cc[0]; rgba[1] = rec.cc[1]; rgba[2] = rec.cc[2]; rgba[3] = rec.cc[3];
            } else {
                for (int ch = 0; ch < 4; ch++) rgba[ch] = fmaf(rec.cgx[ch], ddx, fmaf(rec.cgy[ch], ddy, rec.cc[ch]));
                if (persp) {
                    const float q = 1.0f / fmaf(rec.wx, ddx, fmaf(rec.wy, ddy, rec.wc));
                    for (int ch = 0; ch < 4; ch++) rgba[ch] *= q;
                }
            }
            if (blend != 0u) {
                const float sa = d_clamp01(rgba[3]);
                float dst[4];
                if (rgba8_target) {
                    const uint32_t pk = pcol[k];
                    dst[0] = static_cast<float>(pk & 0xFFu) * (1.0f / 255.0f);
                    dst[1] = static_cast<float>((pk >> 8) & 0xFFu) * (1.0f / 255.0f);
                    dst[2] = static_cast<float>((pk >> 16) & 0xFFu) * (1.0f / 255.0f);
                    dst[3] = static_cast<float>((pk >> 24) & 0xFFu) * (1.0f / 255.0f);
                } else {
                    dst[0] = cr[k]; dst[1] = cg[k]; dst[2] = cb[k]; dst[3] = ca[k];
                }
                for (int ch = 0; ch < 4; ch++) rgba[ch] = d_blend(blend, d_clamp01(rgba[ch]), sa, dst[ch]);
            }
            if (float_target) {
                cr[k] = rgba[0]; cg[k] = rgba[1]; cb[k] = rgba[2]; ca[k] = rgba[3];
            }
            pcol[k] = d_pack_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
            if (dwrite) zbuf[k] = z;
        }
    }

    const uint32_t px = tx * 32 + lx;
    for (int k = 0; k < 4; k++) {
        const uint32_t py = ty * 32 + ly0 + k;
        out_color[static_cast<size_t>(py) * padded_w + px] = pcol[k];
    }
}

struct PinnedBufs {
    uint32_t* h_off = nullptr;      size_t off_cap = 0;
    CudaTriRecord* h_rec = nullptr; size_t rec_cap = 0;
    float* h_planes = nullptr;      size_t planes_cap = 0;
    uint32_t* h_color = nullptr;    size_t color_cap = 0;

    uint32_t* d_off = nullptr;
    CudaTriRecord* d_rec = nullptr;
    float* d_planes = nullptr;
    uint32_t* d_color = nullptr;
    CudaShaderMeta* d_metas = nullptr; size_t meta_cap = 0;
    uint32_t* d_code = nullptr;        size_t code_cap = 0;
    float* d_consts = nullptr;         size_t const_cap = 0;

    template <typename T>
    void ensure_pair(T*& h, T*& d, size_t& cap, size_t need) {
        if (need <= cap) return;
        if (h) CUDA_CHECK(cudaFreeHost(h));
        if (d) CUDA_CHECK(cudaFree(d));
        cap = std::max(need, cap * 2 + 1024);
        CUDA_CHECK(cudaHostAlloc(&h, cap * sizeof(T), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&d, cap * sizeof(T)));
    }
    template <typename T>
    void ensure_dev(T*& d, size_t& cap, size_t need) {
        if (need <= cap) return;
        if (d) CUDA_CHECK(cudaFree(d));
        cap = std::max(need, cap * 2 + 256);
        CUDA_CHECK(cudaMalloc(&d, cap * sizeof(T)));
    }
    ~PinnedBufs() {
        if (h_off) cudaFreeHost(h_off);
        if (h_rec) cudaFreeHost(h_rec);
        if (h_planes) cudaFreeHost(h_planes);
        if (h_color) cudaFreeHost(h_color);
        if (d_off) cudaFree(d_off);
        if (d_rec) cudaFree(d_rec);
        if (d_planes) cudaFree(d_planes);
        if (d_color) cudaFree(d_color);
        if (d_metas) cudaFree(d_metas);
        if (d_code) cudaFree(d_code);
        if (d_consts) cudaFree(d_consts);
    }
};

struct Timings {
    double setup_ms = 0, bin_ms = 0, encode_ms = 0, upload_ms = 0, device_ms = 0, readback_ms = 0, frame_ms = 0;
};

Timings run_once(
    const Frame& frame, SetupResult& setup, SetupWorkspace& ws, TileBins& bins, PinnedBufs& bufs,
    cudaEvent_t ev0, cudaEvent_t ev1, bool redo_setup_bin) {
    Timings tm;
    auto t0 = Clock::now();
    if (redo_setup_bin) {
        setup_frame(frame, setup, ws);
        tm.setup_ms = ms_since(t0);
        t0 = Clock::now();
        bin_triangles(setup, frame.tiles_x(), frame.tiles_y(), bins);
        tm.bin_ms = ms_since(t0);
    }

    const auto tf = Clock::now();
    const uint32_t tx_n = frame.tiles_x(), ty_n = frame.tiles_y();
    const uint32_t n_tiles = tx_n * ty_n;
    const uint32_t pw = frame.padded_width(), ph = frame.padded_height();
    const bool shaded = !frame.shaders.empty();

    bufs.ensure_pair(bufs.h_off, bufs.d_off, bufs.off_cap, n_tiles + 1);
    bufs.ensure_pair(bufs.h_color, bufs.d_color, bufs.color_cap, static_cast<size_t>(pw) * ph);

    std::vector<uint32_t> tile_plane_off(n_tiles + 1, 0);
    uint32_t total_recs = 0, total_planes = 0;
    for (uint32_t t = 0; t < n_tiles; t++) {
        bufs.h_off[t] = total_recs;
        tile_plane_off[t] = total_planes;
        const auto& bin = bins.bins[t];
        total_recs += static_cast<uint32_t>(bin.size());
        if (shaded) {
            for (const BinEntry& e : bin) {
                const SetupTriangle& tri = setup.tris[e.tri];
                if (tri.shader != 0) total_planes += 3 * frame.shaders[tri.shader - 1].num_inputs;
            }
        }
    }
    bufs.h_off[n_tiles] = total_recs;
    tile_plane_off[n_tiles] = total_planes;

    bufs.ensure_pair(bufs.h_rec, bufs.d_rec, bufs.rec_cap, std::max<size_t>(total_recs, 1));
    bufs.ensure_pair(bufs.h_planes, bufs.d_planes, bufs.planes_cap, std::max<size_t>(total_planes, 1));

    bool any_blend = false;
    for (const SetupTriangle& t : setup.tris) any_blend |= t.blend != BlendMode::None;
    const bool float_target = any_blend && !shaded;

    t0 = Clock::now();
    constexpr uint32_t kGroup = 16;
    parallel_for((n_tiles + kGroup - 1) / kGroup, 0, [&](size_t g) {
        const uint32_t t_end = std::min<uint32_t>(n_tiles, static_cast<uint32_t>((g + 1) * kGroup));
        for (uint32_t tile = static_cast<uint32_t>(g * kGroup); tile < t_end; tile++) {
            const int tx = static_cast<int>(tile % tx_n), ty = static_cast<int>(tile / tx_n);
            const auto& bin = bins.bins[tile];
            uint32_t roff = bufs.h_off[tile];
            uint32_t poff = tile_plane_off[tile];
            for (const BinEntry& e : bin) {
                const SetupTriangle& tri = setup.tris[e.tri];
                const TileParams p = make_tile_params(tri, tx, ty);
                CudaTriRecord& r = bufs.h_rec[roff++];
                for (int i = 0; i < 3; i++) { r.ea[i] = p.edge[i].a; r.eb[i] = p.edge[i].b; r.ec[i] = p.edge[i].c; }
                r.zc = p.depth_c; r.zx = p.depth_gx; r.zy = p.depth_gy;
                for (int c = 0; c < 4; c++) { r.cc[c] = p.color_c[c]; r.cgx[c] = p.color_gx[c]; r.cgy[c] = p.color_gy[c]; }
                if (tri.shader != 0) {
                    const TilePlane wp = make_tile_plane(tri.inv_w, tx, ty);
                    r.wc = wp.c; r.wx = wp.gx; r.wy = wp.gy;
                    r.shader_id = tri.shader - 1;
                    r.plane_off = poff;
                    const uint32_t nin = frame.shaders[tri.shader - 1].num_inputs;
                    for (uint32_t k = 0; k < nin; k++) {
                        const TilePlane tp = make_tile_plane(setup.attr_planes[tri.plane_base + k], tx, ty);
                        bufs.h_planes[poff++] = tp.c;
                        bufs.h_planes[poff++] = tp.gx;
                        bufs.h_planes[poff++] = tp.gy;
                    }
                } else {
                    r.wc = p.w_c; r.wx = p.w_gx; r.wy = p.w_gy;
                    r.shader_id = 0;
                    r.plane_off = 0;
                }
                r.flags = (tri.flat ? 1u : 0u) | (e.coverage == TileCoverage::Full ? 2u : 0u) | (p.perspective ? 4u : 0u) |
                          (tri.depth_write ? 8u : 0u) | (static_cast<uint32_t>(tri.depth_func) << 4) |
                          (static_cast<uint32_t>(tri.blend) << 6) | (tri.shader != 0 ? 512u : 0u);
            }
        }
    });

    std::vector<CudaShaderMeta> metas;
    std::vector<uint32_t> code;
    std::vector<float> consts;
    if (shaded) {
        metas.resize(frame.shaders.size());
        for (size_t k = 0; k < frame.shaders.size(); k++) {
            const ShaderProgram& p = frame.shaders[k];
            metas[k] = {static_cast<uint32_t>(code.size()), static_cast<uint32_t>(p.code.size()),
                        static_cast<uint32_t>(consts.size()), p.num_inputs, p.out_reg, p.fragcoord_reg};
            for (const ShaderInstr& in : p.code) for (uint32_t w : in.w) code.push_back(w);
            for (float c : p.consts) consts.push_back(c);
        }
        bufs.ensure_dev(bufs.d_metas, bufs.meta_cap, metas.size());
        bufs.ensure_dev(bufs.d_code, bufs.code_cap, std::max<size_t>(code.size(), 1));
        bufs.ensure_dev(bufs.d_consts, bufs.const_cap, std::max<size_t>(consts.size(), 1));
    }
    tm.encode_ms = ms_since(t0);

    // Upload (H2D).
    t0 = Clock::now();
    CUDA_CHECK(cudaMemcpy(bufs.d_off, bufs.h_off, (n_tiles + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (total_recs > 0) CUDA_CHECK(cudaMemcpy(bufs.d_rec, bufs.h_rec, total_recs * sizeof(CudaTriRecord), cudaMemcpyHostToDevice));
    if (total_planes > 0) CUDA_CHECK(cudaMemcpy(bufs.d_planes, bufs.h_planes, total_planes * sizeof(float), cudaMemcpyHostToDevice));
    if (shaded) {
        CUDA_CHECK(cudaMemcpy(bufs.d_metas, metas.data(), metas.size() * sizeof(CudaShaderMeta), cudaMemcpyHostToDevice));
        if (!code.empty()) CUDA_CHECK(cudaMemcpy(bufs.d_code, code.data(), code.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (!consts.empty()) CUDA_CHECK(cudaMemcpy(bufs.d_consts, consts.data(), consts.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    tm.upload_ms = ms_since(t0);

    // Device kernel.
    const uint32_t clear_pk = pack_rgba8(frame.clear_color);
    CUDA_CHECK(cudaEventRecord(ev0));
    raster_tiles_kernel<<<n_tiles, dim3(32, 8)>>>(
        tx_n, pw, clear_pk, frame.clear_color[0], frame.clear_color[1], frame.clear_color[2], frame.clear_color[3],
        frame.clear_depth, float_target, shaded, bufs.d_off, bufs.d_rec, bufs.d_metas, bufs.d_code, bufs.d_consts,
        bufs.d_planes, bufs.d_color);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float dev_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&dev_ms, ev0, ev1));
    tm.device_ms = dev_ms;

    // Read-back (D2H).
    t0 = Clock::now();
    CUDA_CHECK(cudaMemcpy(bufs.h_color, bufs.d_color, static_cast<size_t>(pw) * ph * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    tm.readback_ms = ms_since(t0);
    tm.frame_ms = ms_since(tf);
    return tm;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::string which = "all";
    uint32_t w = 1920, h = 1088;
    int bench = 20;
    bool golden = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--size" && i + 1 < argc) { if (std::sscanf(argv[++i], "%ux%u", &w, &h) != 2) return 2; }
        else if (a == "--bench" && i + 1 < argc) bench = std::atoi(argv[++i]);
        else if (a == "--golden") golden = true;
        else if (a[0] != '-') which = a;
        else { std::fprintf(stderr, "usage: ttr_cuda_bench [scene|all] [--size WxH] [--bench R] [--golden]\n"); return 2; }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("CUDA device 0: %s (SM %d.%d, %d SMs), target %ux%u, median of %d warm frames\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, w, h, bench);
    std::printf("%-17s  %7s  %6s  %6s  %6s  %6s  %6s  %6s  %6s  %8s\n",
                "scene", "status", "setup", "bin", "encode", "upload", "device", "readbk", "frame", "total_ms");

    PinnedBufs bufs;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    SetupResult setup;
    SetupWorkspace ws;
    TileBins bins;

    bool all_ok = true;
    for (const SceneInfo& info : scene_list()) {
        if (which != "all" && which != info.name) continue;
        Frame frame;
        make_scene(info.name, w, h, frame);
        setup_frame(frame, setup, ws);
        bin_triangles(setup, frame.tiles_x(), frame.tiles_y(), bins);
        const Framebuffer ref = render_reference(frame, setup, bins);

        // Warm-up + correctness check.
        run_once(frame, setup, ws, bins, bufs, ev0, ev1, false);
        bool allow_1lsb = false;
        for (const Triangle& t : frame.triangles) allow_1lsb |= (t.perspective && !t.flat) || t.blend != BlendMode::None || t.shader != 0;
        uint64_t bad = 0, off1 = 0;
        const uint32_t pw = frame.padded_width();
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                const size_t i = static_cast<size_t>(y) * pw + x;
                if (ref.ambiguous[i]) continue;
                const uint32_t a = bufs.h_color[i], b = ref.color[i];
                if (a == b) continue;
                int worst = 0;
                for (int ch = 0; ch < 4; ch++)
                    worst = std::max(worst, std::abs(static_cast<int>((a >> (8 * ch)) & 255) - static_cast<int>((b >> (8 * ch)) & 255)));
                if (allow_1lsb && worst <= 1) off1++; else bad++;
            }
        }
        bool ok = bad == 0;
        if (golden && ok) {
            Image g;
            const std::string path = std::string("core/tests/golden/") + info.name + "_" + std::to_string(w) + "x" + std::to_string(h) + ".png";
            if (!read_png(path, g) || g.width != w || g.height != h) {
                ok = false;
            } else {
                uint64_t gbad = 0;
                for (uint32_t y = 0; y < h; y++)
                    for (uint32_t x = 0; x < w; x++) {
                        if (ref.ambiguous[static_cast<size_t>(y) * pw + x]) continue;
                        const uint32_t a = bufs.h_color[static_cast<size_t>(y) * pw + x];
                        const uint8_t* gp = g.pixel(x, y);
                        int worst = 0;
                        for (int ch = 0; ch < 4; ch++) worst = std::max(worst, std::abs(static_cast<int>((a >> (8 * ch)) & 255) - static_cast<int>(gp[ch])));
                        if (!(allow_1lsb && worst <= 1) && worst > 0) gbad++;
                    }
                ok = gbad == 0;
            }
        }
        all_ok &= ok;

        std::vector<double> t_set, t_bin, t_enc, t_up, t_dev, t_rb, t_fr, t_tot;
        for (int r = 0; r < bench; r++) {
            const Timings tm = run_once(frame, setup, ws, bins, bufs, ev0, ev1, true);
            t_set.push_back(tm.setup_ms); t_bin.push_back(tm.bin_ms);
            t_enc.push_back(tm.encode_ms); t_up.push_back(tm.upload_ms);
            t_dev.push_back(tm.device_ms); t_rb.push_back(tm.readback_ms);
            t_fr.push_back(tm.frame_ms);
            t_tot.push_back(tm.setup_ms + tm.bin_ms + tm.frame_ms);
        }
        std::printf("%-17s  %7s  %6.2f  %6.2f  %6.2f  %6.2f  %6.3f  %6.2f  %6.2f  %8.2f",
                    info.name, ok ? "OK" : "FAILED", median(t_set), median(t_bin), median(t_enc), median(t_up),
                    median(t_dev), median(t_rb), median(t_fr), median(t_tot));
        if (off1 > 0 || bad > 0) std::printf("  (1LSB=%llu, bad=%llu)", static_cast<unsigned long long>(off1), static_cast<unsigned long long>(bad));
        std::printf("\n");
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    std::printf("\n%s\n", all_ok ? "OK" : "FAILED");
    return all_ok ? 0 : 1;
}
