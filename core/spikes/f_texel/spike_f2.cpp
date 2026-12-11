// SPDX-License-Identifier: Apache-2.0
//
// Spike F2: redesigned Blackhole software texture unit empirical validation.
// Measures 120-core ETH dispatch, dual DM cores (BRISC+NCRISC over NoC 0+1), L0 data cache ON,
// 2x2 Morton micro-blocks inside 32x32 (4 KiB) GDDR6 macro-tiles, 1.0 MiB/core L1 software
// texture cache (120 MiB chip-wide) with 2-cycle local-RAM tags, and 16B coalesced gather.
//
//   scripts/run.sh 0 build/core/spikes/f_texel/spike_f2

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

using namespace tt;
using namespace tt::tt_metal;

namespace {
constexpr double kClockGhz = 1.35;

struct Cfg {
    const char* name;
    uint32_t mode;        // 0: L1 256x256, 1: DRAM 2048x2048 w/ L1 cache
    uint32_t op;          // 0: nearest, 1: bilinear lerp8, 2: bilinear 16B coalesced gather
    uint32_t cache_slots; // 4 KiB slots per DM core (128 = 512 KiB/DM = 1 MiB/Tensix)
    bool dual_dm;
    bool all_cores;
    uint32_t tiles_per_tensix;  // 32x32 screen tiles per Tensix core
};
}  // namespace

int main() {
    const DispatchCoreConfig dcfg = (GetNumAvailableDevices() == 1)
                                        ? DispatchCoreConfig{DispatchCoreType::ETH}
                                        : DispatchCoreConfig{DispatchCoreType::WORKER};
    auto mesh = distributed::MeshDevice::create_unit_mesh(
        0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dcfg);
    auto& cq = mesh->mesh_command_queue();
    const CoreCoord grid = mesh->compute_with_storage_grid_size();
    const uint32_t ncores_all = grid.x * grid.y;
    std::printf("Spike F2: worker grid %ux%u = %u cores (1.35 GHz)\n",
                static_cast<unsigned>(grid.x), static_cast<unsigned>(grid.y), ncores_all);

    const std::string kdir = std::string(TT_RASTER_SPIKE_F_KERNELS);
    // 2048x2048 RGBA8 = 16 MiB stored as 4,096 macro-tiles of 32x32 (4 KiB pages, 2x2 Morton micro-swizzled).
    constexpr uint32_t kTexPages = 64u * 64u;
    distributed::DeviceLocalBufferConfig out_cfg{.page_size = 64, .buffer_type = BufferType::DRAM};
    distributed::DeviceLocalBufferConfig tex_cfg{.page_size = 4096, .buffer_type = BufferType::DRAM};
    auto out_buf = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = ncores_all * 2ull * 64}, out_cfg, mesh.get());
    auto tex_buf = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(kTexPages) * 4096}, tex_cfg, mesh.get());
    {
        std::vector<uint32_t> fill(static_cast<size_t>(kTexPages) * 1024);
        for (size_t i = 0; i < fill.size(); i++) fill[i] = static_cast<uint32_t>((i + 1) * 2654435761u);
        distributed::EnqueueWriteMeshBuffer(cq, tex_buf, fill, true);
    }

    const std::vector<Cfg> cfgs = {
        {"L1 256x256 nearest (dual DM, L0+Morton)",        0, 0,   0, true,  true, 1024},
        {"L1 256x256 bilinear lerp8 (dual DM, L0+Morton)", 0, 1,   0, true,  true, 1024},
        {"L1 256x256 bilinear gather 16B (dual DM, L0)",   0, 2,   0, true,  true, 1024},
        {"DRAM 2K nearest (1 core, 1 MiB L1 cache)",       1, 0, 128, true,  false, 512},
        {"DRAM 2K bilinear lerp8 (1 core, 1 MiB L1)",      1, 1, 128, true,  false, 512},
        {"DRAM 2K bilinear gather 16B (1 core, 1 MiB L1)", 1, 2, 128, true,  false, 512},
        {"DRAM 2K nearest (all cores, 120 MiB L1 cache)",  1, 0, 128, true,  true,  512},
        {"DRAM 2K bilinear lerp8 (all cores, 120 MiB L1)", 1, 1, 128, true,  true,  512},
        {"DRAM 2K bilinear gather (all cores, 120 MiB L1)",1, 2, 128, true,  true,  512},
    };

    std::printf("%-50s %5s %9s %10s %11s %9s\n", "configuration", "cores", "cyc/pix", "Mpix/s/c", "Gpix/s tot", "misses/c");
    for (const Cfg& c : cfgs) {
        const tt::tt_metal::CoreRange range =
            c.all_cores ? tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1}) : tt::tt_metal::CoreRange({0, 0}, {0, 0});
        const uint32_t ncores = static_cast<uint32_t>(range.size());
        Program program = CreateProgram();

        const uint32_t cb0_bytes = (c.mode == 0) ? (256u * 256u * 4u) : (c.cache_slots * 4096u);
        const uint32_t cb1_bytes = (c.mode == 0) ? 64u : (c.cache_slots * 4096u);
        CreateCircularBuffer(program, range, CircularBufferConfig(cb0_bytes, {{tt::CBIndex::c_0, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_0, cb0_bytes));
        CreateCircularBuffer(program, range, CircularBufferConfig(cb1_bytes, {{tt::CBIndex::c_1, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_1, cb1_bytes));
        CreateCircularBuffer(program, range, CircularBufferConfig(8192, {{tt::CBIndex::c_2, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_2, 8192));
        CreateCircularBuffer(program, range, CircularBufferConfig(8192, {{tt::CBIndex::c_3, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_3, 8192));
        CreateCircularBuffer(program, range, CircularBufferConfig(64, {{tt::CBIndex::c_4, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_4, 64));
        CreateCircularBuffer(program, range, CircularBufferConfig(64, {{tt::CBIndex::c_5, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_5, 64));

        auto make_cargs = [&](uint32_t role) {
            std::vector<uint32_t> a = {c.mode, c.op, role, c.cache_slots};
            TensorAccessorArgs(*out_buf->get_backing_buffer()).append_to(a);
            TensorAccessorArgs(*tex_buf->get_backing_buffer()).append_to(a);
            return a;
        };
        auto k0 = CreateKernel(program, kdir + "texel_f2.cpp", range,
                               DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = make_cargs(0)});
        KernelHandle k1 = 0;
        if (c.dual_dm) {
            k1 = CreateKernel(program, kdir + "texel_f2.cpp", range,
                              DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = make_cargs(1)});
        }

        const uint32_t out_addr = static_cast<uint32_t>(out_buf->address());
        const uint32_t tex_addr = static_cast<uint32_t>(tex_buf->address());
        const uint32_t tiles_each = c.dual_dm ? (c.tiles_per_tensix / 2u) : c.tiles_per_tensix;
        // Rotated ~37 deg 1:1 mipmapped Jacobian: cos=0.8 (52429), sin=0.6 (39321) in 16.16 fixed point.
        constexpr uint32_t kDudx = 52429u, kDvdx = 39321u, kDudy = static_cast<uint32_t>(-39321), kDvdy = 52429u;
        for (uint32_t y = 0; y <= range.end_coord.y; y++) {
            for (uint32_t x = 0; x <= range.end_coord.x; x++) {
                const uint32_t idx = y * grid.x + x;
                const uint32_t u0 = ((idx * 137u) & 2047u) << 16;
                const uint32_t v0 = ((idx * 251u) & 2047u) << 16;
                SetRuntimeArgs(program, k0, CoreCoord{x, y},
                               {tiles_each, u0, v0, kDudx, kDvdx, kDudy, kDvdy, out_addr, tex_addr, idx * 2u});
                if (c.dual_dm) {
                    const uint32_t u1 = u0 + (16u << 16);
                    const uint32_t v1 = v0 + (16u << 16);
                    SetRuntimeArgs(program, k1, CoreCoord{x, y},
                                   {tiles_each, u1, v1, kDudx, kDvdx, kDudy, kDvdy, out_addr, tex_addr, idx * 2u + 1u});
                }
            }
        }
        std::vector<uint32_t> zeros(ncores_all * 2u * 16u, 0);
        distributed::EnqueueWriteMeshBuffer(cq, out_buf, zeros, true);
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        std::vector<uint32_t> raw;
        distributed::EnqueueReadMeshBuffer(cq, raw, out_buf, true);

        uint32_t slowest = 0;
        uint64_t total_misses = 0;
        for (uint32_t i = 0; i < ncores; i++) {
            const uint32_t t_brisc = raw[(i * 2u) * 16u];
            const uint32_t t_ncrisc = c.dual_dm ? raw[(i * 2u + 1u) * 16u] : 0u;
            slowest = std::max(slowest, std::max(t_brisc, t_ncrisc));
            total_misses += raw[(i * 2u) * 16u + 3u] + (c.dual_dm ? raw[(i * 2u + 1u) * 16u + 3u] : 0u);
        }
        const uint32_t pix_per_tensix = c.tiles_per_tensix * 1024u;
        const double cyc = static_cast<double>(slowest) / pix_per_tensix;
        const double mpix_core = pix_per_tensix / (slowest / (kClockGhz * 1e9)) / 1e6;
        const double gpix_total = mpix_core * ncores / 1000.0;
        std::printf("%-50s %5u %9.2f %10.1f %11.2f %9.0f\n",
                    c.name, ncores, cyc, mpix_core, gpix_total, static_cast<double>(total_misses) / ncores);
    }

    mesh->close();
    return 0;
}
