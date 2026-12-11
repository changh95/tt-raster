// SPDX-License-Identifier: Apache-2.0

#include "tensix/gs_tensix.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "tensix/chip_lock.h"
#include "tensix/kernels/gs_layout.h"
#include "ttraster/parallel.h"

using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace ttr::gs {

namespace {

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint8_t quantize_u8(float v) {
    if (!(v >= 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

// 3-pass 11-bit LSD radix sort on positive float depth (stable -> preserves scene-index tie-breaking).
void radix_sort_depth(const std::vector<Splat>& splats, std::vector<uint32_t>& order, std::vector<uint32_t>& tmp) {
    const size_t n = splats.size();
    order.resize(n);
    tmp.resize(n);
    if (n <= 1) {
        if (n == 1) order[0] = 0;
        return;
    }
    std::vector<uint32_t> keys(n);
    constexpr size_t kChunk = 8192;
    parallel_for((n + kChunk - 1) / kChunk, 0, [&](size_t c) {
        const size_t lo = c * kChunk, hi = std::min(n, lo + kChunk);
        for (size_t i = lo; i < hi; i++) {
            order[i] = static_cast<uint32_t>(i);
            const uint32_t u = float_bits(splats[i].depth);
            keys[i] = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }
    });
    constexpr uint32_t kBits = 11;
    constexpr uint32_t kRadix = 1u << kBits;
    constexpr uint32_t kMask = kRadix - 1u;
    uint32_t counts[3][kRadix] = {};
    for (size_t i = 0; i < n; i++) {
        const uint32_t k = keys[i];
        counts[0][k & kMask]++;
        counts[1][(k >> 11) & kMask]++;
        counts[2][(k >> 22) & 0x3FFu]++;
    }
    uint32_t* src = order.data();
    uint32_t* dst = tmp.data();
    for (int pass = 0; pass < 3; pass++) {
        const uint32_t shift = static_cast<uint32_t>(pass * 11);
        const uint32_t buckets = pass < 2 ? kRadix : 1024u;
        uint32_t sum = 0;
        for (uint32_t b = 0; b < buckets; b++) {
            const uint32_t c = counts[pass][b];
            counts[pass][b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; i++) {
            const uint32_t idx = src[i];
            const uint32_t b = (keys[idx] >> shift) & (buckets - 1u);
            dst[counts[pass][b]++] = idx;
        }
        std::swap(src, dst);
    }
    if (src != order.data()) order.swap(tmp);
}

// Expand a 4-bit row-band mask (bits 0..3 -> row bands 0..3 of a 16x16 face) to an 8-bit face vector mask
// (both even and odd column parities enabled per touched row band).
constexpr uint8_t kBandToFace[16] = {
    0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F,
    0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF,
};

inline uint32_t compute_submask(float rx0, float rx1, float ry0, float ry1) {
    const bool left = rx0 <= 15.5f && rx1 >= 0.5f;
    const bool right = rx0 <= 31.5f && rx1 >= 16.5f;
    if (!left && !right) return 0u;
    uint32_t top_b = 0, bot_b = 0;
    if (ry0 <= 15.5f && ry1 >= 0.5f) {
        if (ry1 >= 0.5f && ry0 <= 3.5f) top_b |= 1u;
        if (ry1 >= 4.5f && ry0 <= 7.5f) top_b |= 2u;
        if (ry1 >= 8.5f && ry0 <= 11.5f) top_b |= 4u;
        if (ry1 >= 12.5f && ry0 <= 15.5f) top_b |= 8u;
    }
    if (ry0 <= 31.5f && ry1 >= 16.5f) {
        if (ry1 >= 16.5f && ry0 <= 19.5f) bot_b |= 1u;
        if (ry1 >= 20.5f && ry0 <= 23.5f) bot_b |= 2u;
        if (ry1 >= 24.5f && ry0 <= 27.5f) bot_b |= 4u;
        if (ry1 >= 28.5f && ry0 <= 31.5f) bot_b |= 8u;
    }
    const uint32_t tf = kBandToFace[top_b];
    const uint32_t bf = kBandToFace[bot_b];
    return (left ? tf : 0u) | (right ? (tf << 8) : 0u) | (left ? (bf << 16) : 0u) | (right ? (bf << 24) : 0u);
}

struct TileSplat {
    uint32_t splat_idx;
    uint32_t submask;
};

struct ChipState {
    std::shared_ptr<distributed::MeshDevice> mesh;
    CoreCoord grid;
    std::vector<CoreCoord> cores;
    std::shared_ptr<distributed::MeshBuffer> in_buf, out_buf;
    size_t in_pages_cap = 0, out_pages_cap = 0;
    std::unique_ptr<distributed::MeshWorkload> workload;
    KernelHandle reader = 0, writer = 0, compute = 0;
    std::vector<uint32_t> words, raw;

    void ensure_program() {
        if (workload) return;
        const std::string kdir = std::string(TT_RASTER_GS_KERNELS);
        const tt::tt_metal::CoreRange all_cores({0, 0}, {grid.x - 1, grid.y - 1});
        const tt::tt_metal::CoreRangeSet core_set(all_cores);
        Program program = CreateProgram();
        CreateCircularBuffer(
            program, core_set,
            CircularBufferConfig(4 * gs_layout::kPageBytes, {{tt::CBIndex::c_0, tt::DataFormat::Float32}})
                .set_page_size(tt::CBIndex::c_0, gs_layout::kPageBytes));
        CreateCircularBuffer(
            program, core_set,
            CircularBufferConfig(2 * gs_layout::kTileBytes, {{tt::CBIndex::c_16, tt::DataFormat::Float32}})
                .set_page_size(tt::CBIndex::c_16, gs_layout::kTileBytes));
        std::vector<uint32_t> r_args, w_args;
        TensorAccessorArgs(*in_buf->get_backing_buffer()).append_to(r_args);
        TensorAccessorArgs(*out_buf->get_backing_buffer()).append_to(w_args);
        reader = CreateKernel(
            program, kdir + "gs_reader.cpp", core_set,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = r_args});
        writer = CreateKernel(
            program, kdir + "gs_writer.cpp", core_set,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = w_args});
        compute = CreateKernel(
            program, kdir + "gs_compute.cpp", core_set,
            ComputeConfig{.fp32_dest_acc_en = true, .dst_full_sync_en = true});
        workload = std::make_unique<distributed::MeshWorkload>();
        workload->add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    }

    void release() {
        workload.reset();
        in_buf.reset();
        out_buf.reset();
        in_pages_cap = out_pages_cap = 0;
    }
};

}  // namespace

struct TensixGsRenderer::Impl {
    ChipLock lock;
    std::vector<ChipState> chips;
    std::vector<uint32_t> order, tmp_order;
    std::vector<std::vector<TileSplat>> tile_lists;
    std::vector<uint64_t> tile_weights;

    explicit Impl(size_t n_chips) : lock(n_chips == 0 ? 1 : n_chips) {
        const size_t n = n_chips == 0 ? 1 : n_chips;
        std::vector<int> ids(n);
        for (size_t i = 0; i < n; i++) ids[i] = static_cast<int>(i);
        const char* disp = std::getenv("TTR_DISPATCH_CORE");
        const bool use_eth = disp != nullptr ? (std::strcmp(disp, "eth") == 0)
                                             : (n == 1 && GetNumAvailableDevices() == 1);
        const DispatchCoreConfig dcfg =
            use_eth ? DispatchCoreConfig{DispatchCoreType::ETH} : DispatchCoreConfig{DispatchCoreType::WORKER};
        auto opened = distributed::MeshDevice::create_unit_meshes(
            ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dcfg);
        chips.resize(n);
        for (size_t i = 0; i < n; i++) {
            chips[i].mesh = opened.at(static_cast<int>(i));
            chips[i].grid = chips[i].mesh->compute_with_storage_grid_size();
            for (size_t y = 0; y < chips[i].grid.y; y++) {
                for (size_t x = 0; x < chips[i].grid.x; x++) {
                    chips[i].cores.push_back(CoreCoord(x, y));
                }
            }
        }
    }

    ~Impl() {
        for (auto& c : chips) c.release();
        for (auto& c : chips) {
            if (c.mesh) c.mesh->close();
        }
    }
};

TensixGsRenderer::TensixGsRenderer(size_t n_chips) : impl_(std::make_unique<Impl>(n_chips)) {}
TensixGsRenderer::~TensixGsRenderer() = default;
size_t TensixGsRenderer::chips() const { return impl_->chips.size(); }

Image TensixGsRenderer::render(const std::vector<Splat>& splats, const Camera& cam, const float bg[3], TensixGsStats* stats) {
    using namespace gs_layout;
    constexpr uint32_t kTile = 32;
    const auto t_start = Clock::now();
    const uint32_t W = cam.width, H = cam.height;
    const uint32_t tx_n = (W + kTile - 1) / kTile;
    const uint32_t ty_n = (H + kTile - 1) / kTile;
    const size_t n_tiles = static_cast<size_t>(tx_n) * ty_n;

    Image img;
    img.width = W;
    img.height = H;
    img.rgba.resize(static_cast<size_t>(W) * H * 4);
    if (W == 0 || H == 0) {
        if (stats) *stats = TensixGsStats{};
        return img;
    }
    const uint8_t bg_u8[4] = {quantize_u8(bg[0]), quantize_u8(bg[1]), quantize_u8(bg[2]), 255};
    uint32_t bg_packed;
    std::memcpy(&bg_packed, bg_u8, 4);

    if (splats.empty()) {
        uint32_t* p = reinterpret_cast<uint32_t*>(img.rgba.data());
        std::fill_n(p, static_cast<size_t>(W) * H, bg_packed);
        if (stats) *stats = TensixGsStats{};
        return img;
    }

    // ---- 1. Depth sort (front to back, stable) --------------------------------------------------
    auto t0 = Clock::now();
    radix_sort_depth(splats, impl_->order, impl_->tmp_order);
    const double sort_ms = ms_since(t0);

    // ---- 2. Parallel tile binning by tile rows + compact 32-bit submasks ------------------------
    t0 = Clock::now();
    const size_t ns = splats.size();
    struct SplatBox {
        uint16_t x0, x1, y0, y1;
    };
    std::vector<SplatBox> boxes(ns);
    constexpr size_t kChunk = 4096;
    parallel_for((ns + kChunk - 1) / kChunk, 0, [&](size_t c) {
        const size_t lo = c * kChunk, hi = std::min(ns, lo + kChunk);
        for (size_t k = lo; k < hi; k++) {
            const Splat& s = splats[impl_->order[k]];
            const int x0 = std::max(0, static_cast<int>(std::floor((s.mx - s.radius) / kTile)));
            const int x1 = std::min(static_cast<int>(tx_n) - 1, static_cast<int>(std::floor((s.mx + s.radius) / kTile)));
            const int y0 = std::max(0, static_cast<int>(std::floor((s.my - s.radius) / kTile)));
            const int y1 = std::min(static_cast<int>(ty_n) - 1, static_cast<int>(std::floor((s.my + s.radius) / kTile)));
            if (x0 > x1 || y0 > y1) {
                boxes[k] = {1, 0, 1, 0};
            } else {
                boxes[k] = {static_cast<uint16_t>(x0), static_cast<uint16_t>(x1), static_cast<uint16_t>(y0), static_cast<uint16_t>(y1)};
            }
        }
    });

    impl_->tile_lists.resize(n_tiles);
    impl_->tile_weights.assign(n_tiles, 0);
    for (auto& v : impl_->tile_lists) v.clear();

    parallel_for(ty_n, 0, [&](size_t ty_s) {
        const uint32_t ty = static_cast<uint32_t>(ty_s);
        const float ty_px = static_cast<float>(ty * kTile);
        for (size_t k = 0; k < ns; k++) {
            const SplatBox b = boxes[k];
            if (ty < b.y0 || ty > b.y1) continue;
            const uint32_t id = impl_->order[k];
            const Splat& s = splats[id];
            const float ry0 = s.my - s.radius - ty_px, ry1 = s.my + s.radius - ty_px;
            for (uint32_t tx = b.x0; tx <= b.x1; tx++) {
                const float tx_px = static_cast<float>(tx * kTile);
                const uint32_t sub = compute_submask(s.mx - s.radius - tx_px, s.mx + s.radius - tx_px, ry0, ry1);
                if (sub == 0u) continue;
                const size_t tid = static_cast<size_t>(ty) * tx_n + tx;
                impl_->tile_lists[tid].push_back({id, sub});
                impl_->tile_weights[tid] += static_cast<uint64_t>(__builtin_popcount(sub));
            }
        }
    });

    std::vector<uint32_t> active_tiles;
    active_tiles.reserve(n_tiles);
    size_t total_records = 0;
    for (size_t t = 0; t < n_tiles; t++) {
        if (!impl_->tile_lists[t].empty()) {
            active_tiles.push_back(static_cast<uint32_t>(t));
            total_records += impl_->tile_lists[t].size();
        }
    }
    const double bin_ms = ms_since(t0);

    // Fill empty tiles with the background colour on the host (only active tiles run on device).
    parallel_for(ty_n, 0, [&](size_t ty_s) {
        const uint32_t ty = static_cast<uint32_t>(ty_s);
        const uint32_t py0 = ty * kTile, py1 = std::min(H, py0 + kTile);
        for (uint32_t tx = 0; tx < tx_n; tx++) {
            if (!impl_->tile_lists[static_cast<size_t>(ty) * tx_n + tx].empty()) continue;
            const uint32_t px0 = tx * kTile, px1 = std::min(W, px0 + kTile);
            for (uint32_t y = py0; y < py1; y++) {
                uint32_t* row = reinterpret_cast<uint32_t*>(img.rgba.data()) + static_cast<size_t>(y) * W + px0;
                std::fill_n(row, px1 - px0, bg_packed);
            }
        }
    });

    if (active_tiles.empty()) {
        if (stats) {
            *stats = TensixGsStats{ns, 0, 0, sort_ms, bin_ms, 0, 0, 0, 0, ms_since(t_start)};
        }
        return img;
    }

    // ---- 3. LPT greedy load balancing across all chips and worker cores -------------------------
    // Sort active tiles by vector-update weight descending, then place each onto the lightest core.
    const size_t n_chips = impl_->chips.size();
    std::sort(active_tiles.begin(), active_tiles.end(), [&](uint32_t a, uint32_t b) {
        return impl_->tile_weights[a] > impl_->tile_weights[b];
    });
    struct ChipPlan {
        std::vector<std::vector<uint32_t>> core_tiles;
        size_t total_blocks = 0;
    };
    std::vector<ChipPlan> chip_plans(n_chips);
    struct CoreLoad {
        uint64_t load;
        uint32_t chip;
        uint32_t core;
        bool operator>(const CoreLoad& o) const { return load > o.load; }
    };
    std::priority_queue<CoreLoad, std::vector<CoreLoad>, std::greater<CoreLoad>> pq;
    for (size_t c = 0; c < n_chips; c++) {
        chip_plans[c].core_tiles.resize(impl_->chips[c].cores.size());
        for (size_t k = 0; k < impl_->chips[c].cores.size(); k++) {
            pq.push({0, static_cast<uint32_t>(c), static_cast<uint32_t>(k)});
        }
    }
    for (uint32_t tile : active_tiles) {
        CoreLoad cl = pq.top();
        pq.pop();
        chip_plans[cl.chip].core_tiles[cl.core].push_back(tile);
        chip_plans[cl.chip].total_blocks++;
        cl.load += 32ull + impl_->tile_weights[tile];
        pq.push(cl);
    }

    // ---- 4. Encode, upload, run, readback, untile per chip in parallel --------------------------
    constexpr float kLog2E = 1.4426950408889634f;
    const uint32_t bg_r_bits = float_bits(bg[0]), bg_g_bits = float_bits(bg[1]), bg_b_bits = float_bits(bg[2]);
    const bool sync_stages = std::getenv("TTR_TIMING_BARRIERS") != nullptr && std::getenv("TTR_TIMING_BARRIERS")[0] == '1';

    struct ChipTimes {
        double encode_ms = 0, upload_ms = 0, device_ms = 0, readback_ms = 0;
    };
    std::vector<ChipTimes> ctimes(n_chips);
    std::vector<std::exception_ptr> errors(n_chips);

    auto run_chip = [&](size_t ci) {
        try {
            ChipState& cs = impl_->chips[ci];
            const ChipPlan& cp = chip_plans[ci];
            if (cp.total_blocks == 0) return;

            const size_t n_cores = cs.cores.size();
            std::vector<uint32_t> first_page(n_cores), n_pages(n_cores), first_block(n_cores);
            uint32_t pages_total = 0, blocks_total = 0;
            for (size_t k = 0; k < n_cores; k++) {
                first_page[k] = pages_total;
                first_block[k] = blocks_total;
                for (uint32_t tile : cp.core_tiles[k]) {
                    pages_total += pages_for_splats(static_cast<uint32_t>(impl_->tile_lists[tile].size()));
                }
                n_pages[k] = pages_total - first_page[k];
                blocks_total += static_cast<uint32_t>(cp.core_tiles[k].size());
            }

            auto tc0 = Clock::now();
            cs.words.resize(static_cast<size_t>(pages_total) * kTileWords);
            const size_t host_threads = std::max<size_t>(1, std::thread::hardware_concurrency() / n_chips);
            parallel_for(n_cores, host_threads, [&](size_t k) {
                size_t base = static_cast<size_t>(first_page[k]) * kTileWords;
                for (uint32_t tile : cp.core_tiles[k]) {
                    const uint32_t tx = tile % tx_n, ty = tile / tx_n;
                    const float tx_px = static_cast<float>(tx * kTile), ty_px = static_cast<float>(ty * kTile);
                    const auto& list = impl_->tile_lists[tile];
                    const uint32_t n_sp = static_cast<uint32_t>(list.size());
                    const uint32_t bp = pages_for_splats(n_sp);
                    cs.words[base + kHdrSplats] = n_sp;
                    cs.words[base + kHdrTileX] = tx * kTile;
                    cs.words[base + kHdrTileY] = ty * kTile;
                    for (uint32_t i = 0; i < n_sp; i++) {
                        const Splat& s = splats[list[i].splat_idx];
                        const size_t at = base + static_cast<size_t>(i + 1) * kRecordWords;
                        cs.words[at + kRecMx] = float_bits(s.mx - tx_px);
                        cs.words[at + kRecMy] = float_bits(s.my - ty_px);
                        cs.words[at + kRecK0] = float_bits(-0.5f * s.conic[0] * kLog2E);
                        cs.words[at + kRecK1] = float_bits(-s.conic[1] * kLog2E);
                        cs.words[at + kRecK2] = float_bits(-0.5f * s.conic[2] * kLog2E);
                        cs.words[at + kRecOpacity] = float_bits(s.opacity);
                        cs.words[at + kRecR] = float_bits(s.rgb[0]);
                        cs.words[at + kRecG] = float_bits(s.rgb[1]);
                        cs.words[at + kRecB] = float_bits(s.rgb[2]);
                        cs.words[at + kRecSubmask] = list[i].submask;
                    }
                    base += static_cast<size_t>(bp) * kTileWords;
                }
            });
            ctimes[ci].encode_ms = ms_since(tc0);

            tc0 = Clock::now();
            auto& cq = cs.mesh->mesh_command_queue();
            const distributed::DeviceLocalBufferConfig bcfg{.page_size = kPageBytes, .buffer_type = BufferType::DRAM};
            if (!cs.in_buf || pages_total > cs.in_pages_cap) {
                cs.in_pages_cap = std::max<size_t>(pages_total, std::max<size_t>(4096, cs.in_pages_cap * 2));
                cs.in_buf = distributed::MeshBuffer::create(
                    distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(cs.in_pages_cap) * kPageBytes}, bcfg, cs.mesh.get());
            }
            if (!cs.out_buf || blocks_total > cs.out_pages_cap) {
                cs.out_pages_cap = std::max<size_t>(blocks_total, std::max<size_t>(2048, cs.out_pages_cap * 2));
                cs.out_buf = distributed::MeshBuffer::create(
                    distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(cs.out_pages_cap) * kTileBytes}, bcfg, cs.mesh.get());
            }
            cs.ensure_program();

            const distributed::MeshCoordinate shard0(0, 0);
            const uint64_t in_bytes = static_cast<uint64_t>(pages_total) * kPageBytes;
            const uint64_t out_bytes = static_cast<uint64_t>(blocks_total) * kTileBytes;
            cq.enqueue_write_shards(
                cs.in_buf, {distributed::ShardDataTransfer{shard0}.host_data(cs.words.data()).region(BufferRegion(0, in_bytes))}, false);

            Program& prog = cs.workload->get_programs().begin()->second;
            const uint32_t in_addr = static_cast<uint32_t>(cs.in_buf->address());
            const uint32_t out_addr = static_cast<uint32_t>(cs.out_buf->address());
            for (size_t k = 0; k < n_cores; k++) {
                const CoreCoord core = cs.cores[k];
                const uint32_t nt = static_cast<uint32_t>(cp.core_tiles[k].size());
                SetRuntimeArgs(prog, cs.reader, core, {in_addr, first_page[k], n_pages[k]});
                SetRuntimeArgs(prog, cs.writer, core, {out_addr, first_block[k], nt});
                SetRuntimeArgs(prog, cs.compute, core, {nt, bg_r_bits, bg_g_bits, bg_b_bits});
            }
            if (sync_stages) distributed::Finish(cq);
            ctimes[ci].upload_ms = ms_since(tc0);

            tc0 = Clock::now();
            distributed::EnqueueMeshWorkload(cq, *cs.workload, false);
            if (sync_stages) distributed::Finish(cq);
            ctimes[ci].device_ms = ms_since(tc0);

            tc0 = Clock::now();
            cs.raw.resize(static_cast<size_t>(blocks_total) * kTileWords);
            cq.enqueue_read_shards(
                {distributed::ShardDataTransfer{shard0}.host_data(cs.raw.data()).region(BufferRegion(0, out_bytes))}, cs.out_buf, true);

            // Untile packed RGBA8 tiles straight into the output image (cropping edge tiles to W x H).
            struct OutJob {
                uint32_t block;
                uint32_t tx, ty;
            };
            std::vector<OutJob> jobs;
            jobs.reserve(blocks_total);
            uint32_t blk = 0;
            for (size_t k = 0; k < n_cores; k++) {
                for (uint32_t tile : cp.core_tiles[k]) {
                    jobs.push_back({blk++, tile % tx_n, tile / tx_n});
                }
            }
            uint32_t* dst_img = reinterpret_cast<uint32_t*>(img.rgba.data());
            parallel_for(jobs.size(), host_threads, [&](size_t ji) {
                const OutJob j = jobs[ji];
                const uint32_t* tile = &cs.raw[static_cast<size_t>(j.block) * kTileWords];
                for (uint32_t face = 0; face < 4; face++) {
                    const uint32_t x0 = j.tx * 32 + (face & 1) * 16;
                    if (x0 >= W) continue;
                    const uint32_t copy_w = std::min(16u, W - x0);
                    const uint32_t y0 = j.ty * 32 + (face >> 1) * 16;
                    for (uint32_t r = 0; r < 16; r++) {
                        const uint32_t y = y0 + r;
                        if (y >= H) break;
                        std::memcpy(dst_img + static_cast<size_t>(y) * W + x0, tile + face * 256 + r * 16, copy_w * 4);
                    }
                }
            });
            ctimes[ci].readback_ms = ms_since(tc0);
        } catch (...) {
            errors[ci] = std::current_exception();
        }
    };

    if (n_chips == 1) {
        run_chip(0);
    } else {
        std::vector<std::thread> threads;
        for (size_t c = 0; c < n_chips; c++) threads.emplace_back(run_chip, c);
        for (auto& t : threads) t.join();
    }
    for (auto& e : errors) {
        if (e) std::rethrow_exception(e);
    }

    if (stats) {
        TensixGsStats st;
        st.splats = ns;
        st.tile_records = total_records;
        st.active_tiles = active_tiles.size();
        st.sort_ms = sort_ms;
        st.bin_ms = bin_ms;
        for (const auto& ct : ctimes) {
            st.encode_ms = std::max(st.encode_ms, ct.encode_ms);
            st.upload_ms = std::max(st.upload_ms, ct.upload_ms);
            st.device_ms = std::max(st.device_ms, ct.device_ms);
            st.readback_ms = std::max(st.readback_ms, ct.readback_ms);
        }
        st.total_ms = ms_since(t_start);
        *stats = st;
    }
    return img;
}

}  // namespace ttr::gs
