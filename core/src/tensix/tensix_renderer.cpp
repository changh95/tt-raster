// SPDX-License-Identifier: Apache-2.0

#include "tensix/tensix_renderer.h"
#include "tensix/shader_codegen.h"
#include "tensix/shader_jit.h"
#include "tensix/shader_warm.h"

#include "ttraster/parallel.h"
#include "ttraster/trace.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

#include <unistd.h>

#include <tt-metalium/tensor_accessor_args.hpp>

#include "tensix/kernels/raster_layout.h"

using namespace tt;
using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace ttr {

namespace {

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

void put_float(std::vector<uint32_t>& w, size_t at, float f) { w[at] = float_bits(f); }

// Slots a (tile, triangle) record takes in a page: one, plus the extension slots of a shader triangle's varyings.
uint32_t record_slots(const Frame& frame, const SetupTriangle& tri) {
    return tri.shader != 0 ? 1 + layout::ext_slots(frame.shaders[tri.shader - 1].num_inputs) : 1;
}

// Where the records of a tile go in a shader frame: slot positions (page * kRecordsPerPage + slot, the header taking slot 0
// of page 0), padding so that no record straddles a page. Returns the pages of the block.
uint32_t layout_shader_block(const Frame& frame, const SetupResult& setup, const std::vector<BinEntry>& entries,
                             std::vector<uint32_t>* position) {
    using namespace layout;
    uint32_t page = 0, slot = 1;
    if (position != nullptr) position->resize(entries.size());
    for (size_t i = 0; i < entries.size(); i++) {
        const uint32_t n = record_slots(frame, setup.tris[entries[i].tri]);
        if (slot + n > kRecordsPerPage) {
            page++;
            slot = 0;
        }
        if (position != nullptr) (*position)[i] = page * kRecordsPerPage + slot;
        slot += n;
    }
    return page + 1;
}

// The program table of a frame (raster_layout.h): directory, optional bytecode/constants for shaders without JIT,
// and native Blackhole binary JIT machine code (x1 and x2 lockstep) compiled in < 0.1 ms.
std::vector<uint32_t> build_program_table(const Frame& frame, bool enable_jit) {
    using namespace layout;
    const size_t n = frame.shaders.size();
    const size_t max_words = static_cast<size_t>(kMaxTablePages) * kTileWords;
    std::vector<uint32_t> t(kTabDirectory + n * kTabEntryWords, 0);
    t[0] = static_cast<uint32_t>(n);

    // Compile x1 native JIT first so JIT-compiled shaders do not waste cb_prog space on unused interpreter bytecode/consts.
    std::vector<std::vector<uint32_t>> jit_x1(n);
    if (enable_jit) {
        for (size_t k = 0; k < n; k++) {
            jit_x1[k] = jit_compile_shader(frame.shaders[k], false);
        }
    }

    // Reserve space for custom BlendDesc table first (small, must always fit).
    if (!frame.blends.empty()) {
        const uint32_t btab = static_cast<uint32_t>(t.size());
        t[0] |= (btab << 16);
        for (const BlendDesc& b : frame.blends) {
            t.push_back(static_cast<uint32_t>(b.rgb_src) | (static_cast<uint32_t>(b.rgb_dst) << 8) |
                        (static_cast<uint32_t>(b.rgb_op) << 16));
            t.push_back(static_cast<uint32_t>(b.alpha_src) | (static_cast<uint32_t>(b.alpha_dst) << 8) |
                        (static_cast<uint32_t>(b.alpha_op) << 16));
            for (int c = 0; c < 4; c++) t.push_back(float_bits(b.const_color[c]));
        }
    }

    std::vector<size_t> raw_suffix(n + 1u, 0u);
    for (size_t k = n; k-- > 0;) {
        const ShaderProgram& p = frame.shaders[k];
        raw_suffix[k] = raw_suffix[k + 1u] + p.code.size() * 4u + p.consts.size();
    }
    std::vector<uint32_t> j1_offs(n, 0u);
    for (size_t k = 0; k < n; k++) {
        const ShaderProgram& p = frame.shaders[k];
        const size_t dir = kTabDirectory + k * kTabEntryWords;
        t[dir + 3] = p.num_inputs;
        t[dir + 4] = static_cast<uint32_t>(p.fragcoord_reg + 1);
        t[dir + 5] = p.out_reg;
        t[dir + 6] = p.uses_kill() ? 1u : 0u;
        t[dir + 7] = 0u;
        const size_t pad = (4u - (t.size() & 3u)) & 3u;
        if (!jit_x1[k].empty() && t.size() + pad + jit_x1[k].size() + raw_suffix[k + 1u] <= max_words &&
            ((t.size() + pad) >> 2) <= 0xFFFFu) {
            for (size_t z = 0; z < pad; z++) t.push_back(0u);
            j1_offs[k] = static_cast<uint32_t>(t.size() >> 2);
            t.insert(t.end(), jit_x1[k].begin(), jit_x1[k].end());
            t[dir + 0] = 0u;
            t[dir + 1] = 0u;
            t[dir + 2] = 0u;
        } else {
            t[dir + 0] = static_cast<uint32_t>(t.size());
            t[dir + 1] = static_cast<uint32_t>(p.code.size());
            for (const ShaderInstr& in : p.code) {
                for (uint32_t w : in.w) t.push_back(w);
            }
            t[dir + 2] = static_cast<uint32_t>(t.size());
            for (float c : p.consts) t.push_back(float_bits(c));
        }
    }
    if (enable_jit) {
        for (size_t k = 0; k < n; k++) {
            const size_t dir = kTabDirectory + k * kTabEntryWords;
            uint32_t j2_off = 0u;
            const std::vector<uint32_t> c2 = jit_compile_shader(frame.shaders[k], true);
            const size_t pad = (4u - (t.size() & 3u)) & 3u;
            if (!c2.empty() && t.size() + pad + c2.size() <= max_words && ((t.size() + pad) >> 2) <= 0xFFFFu) {
                for (size_t z = 0; z < pad; z++) t.push_back(0u);
                j2_off = static_cast<uint32_t>(t.size() >> 2);
                t.insert(t.end(), c2.begin(), c2.end());
            }
            t[dir + 7] = j1_offs[k] | (j2_off << 16);
        }
    }
    return t;
}

inline void face_vec_mask(uint16_t smask, uint32_t& m0, uint32_t& m1) {
    uint32_t w0 = 0u, w1 = 0u;
    for (uint32_t s = 0; s < 8u; s++) {
        if (smask & (1u << s)) w0 |= (0xFu << (s * 4u));
        if (smask & (1u << (s + 8u))) w1 |= (0xFu << (s * 4u));
    }
    m0 = w0;
    m1 = w1;
}

// Encode one (tile, triangle) record at word offset `at` of `w`. `shaded`: the frame has shader triangles, so every record
// carries its depth and blend state in the flags and the kernel's shader path draws it.
void encode_record(
    std::vector<uint32_t>& w, size_t at, const Frame& frame, const SetupResult& setup, const SetupTriangle& tri,
    TileCoverage cov, int tx, int ty, DepthFunc frame_depth, bool shaded, uint32_t plane_mask, uint64_t* vec_counts = nullptr,
    const VectorClasses* pre_vc = nullptr) {
    using namespace layout;
    for (int e = 0; e < 3; e++) {
        const TileEdge te = make_tile_edge(tri.edge[e], tx, ty);
        put_float(w, at + kEdge + 3 * e + 0, te.a);
        put_float(w, at + kEdge + 3 * e + 1, te.b);
        put_float(w, at + kEdge + 3 * e + 2, te.c);
    }
    const TilePlane dp = make_tile_plane(tri.depth, tx, ty);
    put_float(w, at + kDepth + 0, dp.c);
    put_float(w, at + kDepth + 1, dp.gx);
    put_float(w, at + kDepth + 2, dp.gy);

    const bool want_color = (plane_mask & 1u) != 0;
    if (tri.shader == 0 && want_color) {
        if (tri.flat) {
            float flat_c[4];
            for (int ch = 0; ch < 4; ch++) {
                flat_c[ch] = static_cast<float>(tri.color[ch].c);
                put_float(w, at + kColor + 3 * ch + 0, flat_c[ch]);
                w[at + kColor + 3 * ch + 1] = 0u;
                w[at + kColor + 3 * ch + 2] = 0u;
            }
            w[at + kFlatPacked] = pack_rgba8(flat_c);
        } else {
            for (int ch = 0; ch < 4; ch++) {
                const TilePlane cp = make_tile_plane(tri.color[ch], tx, ty);
                put_float(w, at + kColor + 3 * ch + 0, cp.c);
                put_float(w, at + kColor + 3 * ch + 1, cp.gx);
                put_float(w, at + kColor + 3 * ch + 2, cp.gy);
            }
            if (tri.perspective) {
                const TilePlane wp = make_tile_plane(tri.inv_w, tx, ty);
                put_float(w, at + kWPlane + 0, wp.c);
                put_float(w, at + kWPlane + 1, wp.gx);
                put_float(w, at + kWPlane + 2, wp.gy);
            }
        }
    }
    if (plane_mask & 4u) {
        put_float(w, at + kId, static_cast<float>(tri.source + 1));
    }
    uint32_t flags = (tri.flat ? kFlagFlat : 0u) | (cov == TileCoverage::Full ? kFlagFull : 0u) | (tri.perspective ? kFlagPersp : 0u);
    if (tri.shader != 0) {
        // Varyings: the first four planes where the colour planes are, the rest in the extension slots; the rhw plane
        // (always: gl_FragCoord.w and the perspective divisor) in its usual place.
        const ShaderProgram& prog = frame.shaders[tri.shader - 1];
        for (uint32_t k = 0; k < prog.num_inputs; k++) {
            const TilePlane tp = make_tile_plane(setup.attr_planes[tri.plane_base + k], tx, ty);
            const size_t o = k < kInputsInRecord ? at + kColor + 3 * k : at + kRecordWords + 3 * (k - kInputsInRecord);
            put_float(w, o, tp.c);
            put_float(w, o + 1, tp.gx);
            put_float(w, o + 2, tp.gy);
        }
        const TilePlane wp = make_tile_plane(tri.inv_w, tx, ty);
        put_float(w, at + kWPlane + 0, wp.c);
        put_float(w, at + kWPlane + 1, wp.gx);
        put_float(w, at + kWPlane + 2, wp.gy);
        w[at + kProgramId] = tri.shader - 1;
        flags |= kFlagShader | (ext_slots(prog.num_inputs) << kExtShift);
    }
    const uint32_t blend_code = tri.blend_ex != 0 ? (5u + tri.blend_ex) : static_cast<uint32_t>(tri.blend);
    if (shaded || tri.depth_func != frame_depth || !tri.depth_write || !tri.color_write || blend_code != 0u) {
        // Own depth/blend state: the kernel's general path decodes it (the common case keeps the specialized path).
        flags |= kFlagStateful | (static_cast<uint32_t>(tri.depth_func) << kDepthFuncShift) |
                 (tri.depth_write ? kFlagDepthWrite : 0u) | (blend_code << kBlendShift) |
                 (!tri.color_write ? kFlagNoColorWrite : 0u);
    }
    w[at + kFlags] = flags;
    const VectorClasses vc = pre_vc != nullptr ? *pre_vc : classify_vectors(tri, tx, ty, cov);
    w[at + kVecClass + 0] = vc.word[0];
    w[at + kVecClass + 1] = vc.word[1];
    if (vec_counts != nullptr) {
        vec_counts[0] += static_cast<uint64_t>(__builtin_popcount(vc.word[0] & 0x55555555u) +
                                               __builtin_popcount(vc.word[1] & 0x55555555u));
        vec_counts[1] += static_cast<uint64_t>(__builtin_popcount(vc.word[0] & 0xAAAAAAAAu) +
                                               __builtin_popcount(vc.word[1] & 0xAAAAAAAAu));
    }
}

}  // namespace

std::vector<CoreCoord> TensixRenderer::worker_cores() const {
    const CoreCoord grid = mesh_->compute_with_storage_grid_size();
    std::vector<CoreCoord> cores;
    for (size_t y = 0; y < grid.y; y++) {
        for (size_t x = 0; x < grid.x; x++) {
            cores.push_back(CoreCoord(x, y));
        }
    }
    return cores;
}

void TensixRenderer::release_device_resources() {
    std::lock_guard<std::mutex> device_lock(device_mutex_);
    program_cache_.clear();
    in_buf_.reset();
    out_buf_.reset();
    tex_buf_.reset();
    in_pages_cap_ = 0;
    out_pages_cap_ = 0;
    tex_pages_cap_ = 0;
    tex_cache_sig_ = 0;
    tex_cache_valid_ = false;
}

std::vector<CorePlan> plan_row_major(const std::vector<CoreCoord>& cores, uint32_t tiles_x, uint32_t tiles_y) {
    const size_t n_tiles = static_cast<size_t>(tiles_x) * tiles_y;
    const size_t n_cores = std::min(cores.size(), n_tiles);
    std::vector<CorePlan> plan(n_cores);
    for (size_t i = 0; i < n_cores; i++) {
        plan[i].core = cores[i];
        const size_t lo = n_tiles * i / n_cores, hi = n_tiles * (i + 1) / n_cores;
        for (size_t t = lo; t < hi; t++) {
            plan[i].tiles.emplace_back(static_cast<int>(t % tiles_x), static_cast<int>(t / tiles_x));
        }
    }
    return plan;
}

std::vector<std::pair<int, int>> all_tiles(uint32_t tiles_x, uint32_t tiles_y) {
    std::vector<std::pair<int, int>> t;
    t.reserve(static_cast<size_t>(tiles_x) * tiles_y);
    for (uint32_t y = 0; y < tiles_y; y++) {
        for (uint32_t x = 0; x < tiles_x; x++) {
            t.emplace_back(static_cast<int>(x), static_cast<int>(y));
        }
    }
    return t;
}

double tile_weight(const TileBins& bins, int tx, int ty, bool shaded) {
    // Fixed-function: ~5 us per tile + ~3.5 us per record (~1.5 records/tile).
    // Shaded VisBuf: Pass 1 edge/Z-test is ~1 us/record while Pass 2 full PBR fragment shading
    // is high fixed cost per covered tile (~250 records equivalent), so spreading 1 tile per core
    // across all available Tensix cores is critical before any core takes a 2nd shaded tile!
    const double base = shaded ? 250.0 : 1.5;
    return base + static_cast<double>(bins.tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty)).size());
}

std::vector<std::vector<std::pair<int, int>>> split_balanced(
    const std::vector<std::pair<int, int>>& tiles, const TileBins& bins, size_t parts, bool shaded) {
    std::vector<std::vector<std::pair<int, int>>> out(parts);
    if (parts == 0 || tiles.empty()) return out;
    if (tiles.size() <= parts) {
        // Every active tile gets its own dedicated core/bucket (1 tile per core, zero stacking!).
        for (size_t i = 0; i < tiles.size(); i++) {
            out[i].push_back(tiles[i]);
        }
        return out;
    }
    // Longest-Processing-Time-First (LPT) min-load assignment: sort heaviest tiles first and place
    // each tile on the least-loaded bucket, eliminating empty-core skipping caused by outlier tiles.
    struct WeightedTile {
        std::pair<int, int> xy;
        double w;
    };
    std::vector<WeightedTile> wt;
    wt.reserve(tiles.size());
    for (const auto& t : tiles) {
        wt.push_back({t, tile_weight(bins, t.first, t.second, shaded)});
    }
    std::stable_sort(wt.begin(), wt.end(), [](const WeightedTile& a, const WeightedTile& b) { return a.w > b.w; });
    std::vector<double> load(parts, 0.0);
    for (const WeightedTile& item : wt) {
        size_t best = 0;
        double best_load = load[0];
        for (size_t p = 1; p < parts; p++) {
            if (load[p] < best_load) {
                best_load = load[p];
                best = p;
            }
        }
        out[best].push_back(item.xy);
        load[best] += item.w;
    }
    return out;
}

std::vector<CorePlan> plan_balanced(
    const std::vector<CoreCoord>& cores, const std::vector<std::pair<int, int>>& tiles, const TileBins& bins, bool shaded) {
    const size_t parts = std::max<size_t>(1, std::min(cores.size(), tiles.size()));
    auto chunks = split_balanced(tiles, bins, parts, shaded);
    std::vector<CorePlan> plan;
    plan.reserve(parts);
    for (size_t i = 0; i < parts; i++) {
        if (chunks[i].empty()) {
            continue;
        }
        CorePlan cp;
        cp.core = cores[i];
        cp.tiles = std::move(chunks[i]);
        plan.push_back(std::move(cp));
    }
    return plan;
}

namespace {

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

// The directory the kernels come from (create_raster_kernels uses the same one).
std::string kernel_source_dir() {
    const char* kdir_env = std::getenv("TT_RASTER_KERNEL_DIR");
    return kdir_env != nullptr ? std::string(kdir_env) + "/" : std::string(TT_RASTER_TENSIX_KERNELS);
}

CodegenOptions codegen_options(const DeviceOptions& opt) {
    if (opt.codegen) {
        CodegenOptions c = *opt.codegen;
        c.level = opt.compile_level;
        return c;
    }
    CodegenOptions copt;
    copt.level = opt.compile_level;
    if (const char* v = std::getenv("TTR_SHADER_COMPILE_BYTES")) copt.max_code_bytes = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));   // tests
    if (const char* v = std::getenv("TTR_SHADER_COMPILE_MIN")) copt.min_instructions = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    if (const char* v = std::getenv("TTR_SHADER_COMPILE_PROGRAMS")) copt.max_programs = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    return copt;
}

// A copy of the kernel directory plus the generated shader header, in a cache directory named after the contents (tt-metal caches the
// kernel binaries by their source, so a program set that was built before costs nothing). TT_RASTER_SHADER_CACHE overrides the
// location (default ~/.cache/tt-raster/shader-kernels).
std::string prepare_kernel_dir(const std::string& kernel_dir, const std::string& header) {
    namespace fs = std::filesystem;
    uint64_t h = 1469598103934665603ull;   // FNV-1a over the header and the kernel directory name
    for (char c : header + kernel_dir) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    // The kernel sources are part of the key too (sorted so the hash does not depend on directory order).
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(kernel_dir)) {
        if (e.is_regular_file()) files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    for (const fs::path& fpath : files) {
        std::ifstream f(fpath, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char c : text) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    }
    const fs::path root = shader_cache_root();
    char name[32];
    std::snprintf(name, sizeof name, "%016llx", static_cast<unsigned long long>(h));
    const fs::path dir = root / name;
    static std::mutex cache_mutex;
    static std::atomic<uint64_t> tmp_seq{0};
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!fs::exists(dir / "shader_compiled.h")) {
        const fs::path tmp = root / (std::string(name) + ".tmp" + std::to_string(::getpid()) + "_" + std::to_string(tmp_seq.fetch_add(1)));
        fs::create_directories(tmp);
        for (const fs::path& fpath : files) {
            fs::copy_file(fpath, tmp / fpath.filename(), fs::copy_options::overwrite_existing);
        }
        std::ofstream(tmp / "shader_compiled.h") << header;
        std::error_code ec;
        fs::rename(tmp, dir, ec);   // another process may have won the race: then its copy is as good as ours
        if (ec) fs::remove_all(tmp);
    }
    return dir.string() + "/";
}

}  // namespace

namespace {

struct RasterKernels {
    tt::tt_metal::KernelHandle reader, writer, compute;
};

// The three kernels of a frame (reader, writer, compute) with their compile-time arguments and defines; with compiled shaders the compute
// kernel comes from the generated copy of the kernel directory.
RasterKernels create_raster_kernels(
    Program& program, const CoreRangeSet& core_set, const TensorAccessorArgs& in_args, const TensorAccessorArgs& out_args,
    const TensorAccessorArgs* tex_args, const Frame& frame, uint32_t mask, bool shaded, bool textured, const DeviceOptions& opt) {
    using namespace tt::tt_metal;
    // TT_RASTER_KERNEL_DIR overrides the kernel directory (A/B runs of older kernel versions).
    const std::string kdir = kernel_source_dir();
    std::vector<uint32_t> reader_args, writer_args;
    in_args.append_to(reader_args);
    out_args.append_to(writer_args);
    if (textured && tex_args != nullptr) tex_args->append_to(writer_args);
    std::map<std::string, std::string> reader_defines;
    if (shaded) reader_defines["RASTER_SHADERS"] = "1";
    auto reader = CreateKernel(
        program, kdir + "reader.cpp", core_set,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_args,
            .defines = reader_defines});
    std::map<std::string, std::string> defines = opt.defines;
    if (shaded) {
        defines["RASTER_SHADERS"] = "1";
        defines["RASTER_PACKED_COLOUR"] = "1";   // colour in one Dest slot frees three tiles for shader registers
    }
    if (textured) {
        defines["RASTER_TEXTURES"] = "1";
    }
    defines["RASTER_PLANE_MASK"] = std::to_string(mask);
    if (opt.float_planes) {
        defines["RASTER_FLOAT_PLANES"] = "1";
    }
    auto writer = CreateKernel(
        program, kdir + "writer.cpp", core_set,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = writer_args,
            .defines = defines});

    if (frame.target_format == TargetFormat::Srgb8) {
        defines["RASTER_TARGET_SRGB"] = "1";
    } else if (frame.target_format == TargetFormat::Rgba16F) {
        defines["RASTER_TARGET_RGBA16F"] = "1";
        if (opt.direct != nullptr && (opt.direct->color_flags & (2u | 4u | 8u | 16u)) != 0u) {
            defines["RASTER_VIS_NONNEG_ALPHA"] = "1";
        }
    }
    if (frame.depth_func == DepthFunc::LessEqual) {   // the specialized path's comparison; Always is per-triangle state
        defines["RASTER_LESS_EQUAL"] = "1";
    }
    if (opt.cover_count) {
        defines["RASTER_COVER_COUNT"] = "1";
    }
    std::string compute_dir = kdir;
    if (shaded && !opt.no_compile && (opt.compile_shaders || env_flag("TTR_SHADER_COMPILE"))) {
        uint32_t n_compiled = 0;
        const CodegenOptions copt = codegen_options(opt);
        const std::string header = generate_shader_header(frame.shaders, copt, &n_compiled);
        if (n_compiled > 0) {
            compute_dir = prepare_kernel_dir(kdir, header);
            defines["RASTER_COMPILED_SHADERS"] = "1";
            if (const char* v = std::getenv("TTR_SHADER_COMPILE"); v != nullptr && v[0] == '2') {
                std::fprintf(stderr, "tensix: compiled %u of %zu shader programs, kernels in %s\n", n_compiled, frame.shaders.size(), compute_dir.c_str());
            }
        }
    }
    auto compute = CreateKernel(
        program, compute_dir + "compute.cpp", core_set,
        ComputeConfig{.fp32_dest_acc_en = true, .dst_full_sync_en = true, .defines = defines});

    return {reader, writer, compute};
}

}  // namespace

namespace {

// A hash over the kernel sources, so that what is remembered about program sets that did not build ends with an edit of a kernel.
uint64_t kernel_sources_hash() {
    static const uint64_t h = [] {
        namespace fs = std::filesystem;
        uint64_t v = 1469598103934665603ull;
        std::vector<fs::path> files;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(kernel_source_dir(), ec)) {
            if (e.is_regular_file()) files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        for (const fs::path& f : files) {
            std::ifstream in(f, std::ios::binary);
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            for (char c : text) v = (v ^ static_cast<unsigned char>(c)) * 1099511628211ull;
        }
        return v;
    }();
    return h;
}

}  // namespace

DeviceFrame TensixRenderer::render(
    const Frame& frame, const SetupResult& setup, const TileBins& bins, const std::vector<CorePlan>& plan,
    const DeviceOptions& opt, Framebuffer* target) {
    const bool compiling = !frame.shaders.empty() && !opt.no_compile && (opt.compile_shaders || env_flag("TTR_SHADER_COMPILE"));
    if (!compiling) return render_impl(frame, setup, bins, plan, opt, target);
    // Compiled kernels may not build (the code does not fit the core's kernel text, or the compiler runs out of local registers):
    // try level 2 (values kept in local registers), then level 1 (everything through Dest), then the interpreter, and remember what failed
    // (in this process, and in the cache directory for the next one).
    const uint32_t mask = effective_plane_mask(opt);
    const bool less_equal = frame.depth_func == DepthFunc::LessEqual;
    for (uint32_t level = std::min<uint32_t>(opt.compile_level, 2); level >= 1; level--) {
        DeviceOptions o = opt;
        o.compile_level = level;
        const CodegenOptions copt = codegen_options(o);
        const uint64_t disk_key = shader_set_hash(frame.shaders, mask, less_equal, level, copt) ^ kernel_sources_hash();
        {
            std::lock_guard<std::mutex> lock(failed_mutex_);
            if (failed_.count(disk_key) != 0) continue;
            if (failed_checked_.insert(disk_key).second && shader_set_known_failed(disk_key)) {
                failed_.insert(disk_key);
                continue;
            }
        }
        try {
            DeviceFrame out = render_impl(frame, setup, bins, plan, o, target);
            record_shader_set(frame.shaders, mask, less_equal, level, copt);
            return out;
        } catch (const std::runtime_error& e) {
            std::string why = e.what();
            why = why.substr(0, why.find('\n'));
            std::fprintf(stderr, "tensix: kernel with compiled shaders (level %u) failed (%s); trying the next level\n", level, why.c_str());
            std::lock_guard<std::mutex> lock(failed_mutex_);
            failed_.insert(disk_key);
            remember_shader_set_failed(disk_key);
        }
    }
    DeviceOptions plain = opt;
    plain.no_compile = true;
    return render_impl(frame, setup, bins, plan, plain, target);
}

double TensixRenderer::prewarm(const ShaderSetRecord& record) {
    const auto t0 = std::chrono::steady_clock::now();
    Frame f;
    f.width = 64;
    f.height = 64;
    f.depth_func = record.less_equal ? DepthFunc::LessEqual : DepthFunc::Less;
    f.shaders = record.programs;
    // One triangle over the whole frame that runs the first program (program indices count from 1); the kernel does not depend on it.
    Triangle tri;
    tri.shader = 1;
    tri.attr_offset = 0;
    const float x[3] = {0, 128, 0}, y[3] = {0, 0, 128};
    for (int j = 0; j < 3; j++) {
        tri.v[j] = Vertex{};
        tri.v[j].x = x[j];
        tri.v[j].y = y[j];
        tri.v[j].z = 0.5f;
        tri.v[j].rhw = 1.0f;
        for (uint32_t k = 0; k < record.programs.front().num_inputs; k++) f.attrs.push_back(0.5f);
    }
    f.triangles.push_back(tri);
    const SetupResult setup = setup_frame(f);
    const TileBins bins = bin_triangles(setup, f.tiles_x(), f.tiles_y());
    const auto plan = plan_row_major(worker_cores(), f.tiles_x(), f.tiles_y());
    DeviceOptions opt;
    opt.compile_shaders = true;
    opt.compile_level = record.level;
    opt.codegen = record.codegen;
    opt.plane_mask = record.plane_mask;
    opt.debug_planes = false;
    render(f, setup, bins, plan, opt);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

DeviceFrame TensixRenderer::render_impl(
    const Frame& frame, const SetupResult& setup, const TileBins& bins, const std::vector<CorePlan>& plan,
    const DeviceOptions& opt, Framebuffer* target) {
    using namespace layout;
    bool shaded = !frame.shaders.empty() || !frame.blends.empty() || frame.target_format != TargetFormat::Rgba8 ||
                  static_cast<uint32_t>(frame.depth_func) >= 3u;
    if (!shaded) {
        for (const SetupTriangle& tri : setup.tris) {
            if (tri.blend_ex != 0 || !tri.color_write || static_cast<uint32_t>(tri.depth_func) >= 3u) {
                shaded = true;
                break;
            }
        }
    }
    const bool is_srgb = frame.target_format == TargetFormat::Srgb8;
    const bool is_f16 = frame.target_format == TargetFormat::Rgba16F;
    const uint32_t user_mask = effective_plane_mask(opt);
    if (is_f16 && (user_mask & 4u)) {
        throw std::runtime_error("RGBA16F target uses Dest slot 7 for BA16F and cannot also output the triangle id plane");
    }
    const uint32_t mask = (is_f16 && (user_mask & 1u)) ? (user_mask | 4u) : user_mask;
    if (shaded) {
        if (opt.float_planes || opt.cover_count) {
            throw std::runtime_error("frames with fragment shaders need no float planes and no coverage count");
        }
        if (frame.shaders.size() > 65535) throw std::runtime_error("too many shader programs");
    }
    DeviceFrame out;
    const uint32_t pw = frame.padded_width(), ph = frame.padded_height();
    if (target == nullptr) {
        out.fb.width = pw;
        out.fb.height = ph;
        const size_t n_px = static_cast<size_t>(pw) * ph;
        if ((user_mask & 1) && !opt.float_planes) {
            if (is_f16) {
                out.fb.color.assign(n_px, pack_f16_pair(frame.clear_color[0], frame.clear_color[1]));
                out.fb.color_hi.assign(n_px, pack_f16_pair(frame.clear_color[2], frame.clear_color[3]));
            } else if (is_srgb) {
                out.fb.color.assign(n_px, pack_srgb8(frame.clear_color));
            } else {
                out.fb.color.assign(n_px, pack_rgba8(frame.clear_color));
            }
        }
        if (opt.float_planes) {
            for (int c = 0; c < 3; c++) {
                out.fb.plane[c].assign(n_px, frame.clear_color[c]);
            }
        }
        if (user_mask & 2) {
            out.fb.depth.assign(n_px, frame.clear_depth);
        }
        if (user_mask & 4) {
            out.fb.id.assign(n_px, 0);
            out.fb.cover.assign(n_px, 0);
            out.fb.ambiguous.assign(n_px, 0);
        }
        target = &out.fb;
    }
    Framebuffer& fb = *target;
    out.tile_rendered.assign(static_cast<size_t>(frame.tiles_x()) * frame.tiles_y(), 0);

    // ---- 1. Work lists ------------------------------------------------------------------------
    // Page counts are known from the bins alone, so every core's slice of the final buffer has a
    // fixed offset and the cores are encoded in parallel straight into it.
    auto t0 = Clock::now();
    std::vector<uint32_t> table;   // shader frames: the program table goes first in the buffer, cores' pages after it
    uint32_t table_pages = 0;
    const bool use_gcc_compile = shaded && !opt.no_compile && (opt.compile_shaders || env_flag("TTR_SHADER_COMPILE"));
    const bool jit_disabled_env = [] {
        const char* v = std::getenv("TTR_SHADER_JIT");
        return v != nullptr && v[0] == '0';
    }();
    const bool enable_binary_jit = shaded && !use_gcc_compile && !jit_disabled_env && opt.defines.empty();
    if (shaded) {
        table = build_program_table(frame, enable_binary_jit);
        table_pages = static_cast<uint32_t>((table.size() + kTileWords - 1) / kTileWords);
        if (table_pages > kMaxTablePages) {
            throw std::runtime_error("the shader programs of the frame do not fit the program table (" + std::to_string(kMaxTablePages) + " pages)");
        }
    }
    const bool preload_depth =
        (opt.direct != nullptr) && (opt.direct->depth != nullptr) && ((opt.direct->color_flags & 32u) != 0u);
    auto pack_preload_depth_tile = [&](uint32_t* dst, uint32_t tx, uint32_t ty) {
        const DirectOutput& dout = *opt.direct;
        const uint32_t fw = frame.width, fh = frame.height;
        const uint32_t clear_z_bits = float_bits(frame.clear_depth);
        for (uint32_t face = 0; face < 4u; face++) {
            const uint32_t px0 = tx * 32u + (face & 1u) * 16u;
            const uint32_t py0 = ty * 32u + (face >> 1) * 16u;
            uint32_t* fdst = dst + face * 256u;
            for (uint32_t r = 0; r < 16u; r++) {
                const uint32_t py = py0 + r;
                uint32_t* rdst = fdst + r * 16u;
                if (py >= fh) {
                    std::fill_n(rdst, 16u, clear_z_bits);
                    continue;
                }
                const uint32_t sy = dout.flip_y ? (fh - 1u - py) : py;
                const uint8_t* srow = dout.depth + static_cast<size_t>(sy) * dout.depth_stride;
                const uint32_t count = px0 < fw ? std::min(16u, fw - px0) : 0u;
                for (uint32_t i = 0; i < count; i++) {
                    const uint32_t x = px0 + i;
                    float zf = frame.clear_depth;
                    switch (dout.depth_format) {
                        case 0:
                            std::memcpy(&zf, srow + static_cast<size_t>(x) * 4u, 4u);
                            break;
                        case 7:
                            std::memcpy(&zf, srow + static_cast<size_t>(x) * 8u, 4u);
                            break;
                        case 1: {
                            uint32_t w;
                            std::memcpy(&w, srow + static_cast<size_t>(x) * 4u, 4u);
                            zf = static_cast<float>(static_cast<double>(w) / 4294967295.0);
                            break;
                        }
                        case 2: {
                            uint16_t w;
                            std::memcpy(&w, srow + static_cast<size_t>(x) * 2u, 2u);
                            zf = static_cast<float>(static_cast<double>(w) / 65535.0);
                            break;
                        }
                        case 3:
                        case 5: {
                            uint32_t w;
                            std::memcpy(&w, srow + static_cast<size_t>(x) * 4u, 4u);
                            zf = static_cast<float>(static_cast<double>(w & 0x00FFFFFFu) / 16777215.0);
                            break;
                        }
                        case 4:
                        case 6: {
                            uint32_t w;
                            std::memcpy(&w, srow + static_cast<size_t>(x) * 4u, 4u);
                            zf = static_cast<float>(static_cast<double>(w >> 8) / 16777215.0);
                            break;
                        }
                        default: break;
                    }
                    rdst[i] = float_bits(zf);
                }
                for (uint32_t i = count; i < 16u; i++) rdst[i] = clear_z_bits;
            }
        }
    };

    auto plan_face_mask = [&](size_t c, size_t ti) -> uint16_t {
        if (ti < plan[c].face_masks.size()) {
            const uint16_t fm = plan[c].face_masks[ti];
            if (fm != 0u) return fm;
        }
        return 0xFFFFu;
    };

    // For sub-tile strip-split jobs (strip_mask != 0xFFFF), filter triangles to those intersecting
    // the assigned 16x4 strip(s) in parallel across host threads before sizing DRAM pages.
    struct FilteredTile {
        std::vector<BinEntry> entries;
        std::vector<VectorClasses> vcs;
    };
    struct SubJobRef {
        int tx, ty;
        uint16_t fmask;
    };
    std::vector<std::vector<int>> sub_map(plan.size());
    std::vector<SubJobRef> sub_refs;
    for (size_t c = 0; c < plan.size(); c++) {
        sub_map[c].assign(plan[c].tiles.size(), -1);
        for (size_t ti = 0; ti < plan[c].tiles.size(); ti++) {
            const uint16_t fm = plan_face_mask(c, ti);
            if (fm != 0xFFFFu) {
                sub_map[c][ti] = static_cast<int>(sub_refs.size());
                sub_refs.push_back({plan[c].tiles[ti].first, plan[c].tiles[ti].second, fm});
            }
        }
    }
    std::vector<FilteredTile> filtered_tiles(sub_refs.size());
    if (!sub_refs.empty()) {
        parallel_for(sub_refs.size(), opt.host_threads, [&](size_t si) {
            const SubJobRef& sr = sub_refs[si];
            const auto& raw_entries = bins.tile(static_cast<uint32_t>(sr.tx), static_cast<uint32_t>(sr.ty));
            uint32_t m0 = 0u, m1 = 0u;
            face_vec_mask(sr.fmask, m0, m1);
            FilteredTile& ft = filtered_tiles[si];
            ft.entries.reserve(raw_entries.size());
            ft.vcs.reserve(raw_entries.size());
            // Compute exact subpixel bounding box [bx0, bx1) x [by0, by1) of all active strips in sr.fmask!
            const int32_t tx0 = sr.tx * 32 * 16;
            const int32_t ty0 = sr.ty * 32 * 16;
            const bool want_l = (sr.fmask & 0x0F0Fu) != 0u, want_r = (sr.fmask & 0xF0F0u) != 0u;
            const int32_t bx0 = want_l ? tx0 : (tx0 + 16 * 16);
            const int32_t bx1 = want_r ? (tx0 + 32 * 16) : (tx0 + 16 * 16);
            const uint32_t row_bands = ((sr.fmask & 0xFu) | ((sr.fmask >> 4) & 0xFu)) |
                                       ((((sr.fmask >> 8) & 0xFu) | ((sr.fmask >> 12) & 0xFu)) << 4);
            const int32_t b_lo = __builtin_ctz(row_bands);
            const int32_t b_hi = 31 - __builtin_clz(row_bands);
            const int32_t by0 = ty0 + b_lo * 4 * 16;
            const int32_t by1 = ty0 + (b_hi + 1) * 4 * 16;
            for (const BinEntry& e : raw_entries) {
                const SetupTriangle& tri = setup.tris[e.tri];
                if (e.coverage != TileCoverage::Full) {
                    const int32_t xmin = std::min({tri.x[0], tri.x[1], tri.x[2]});
                    const int32_t xmax = std::max({tri.x[0], tri.x[1], tri.x[2]});
                    const int32_t ymin = std::min({tri.y[0], tri.y[1], tri.y[2]});
                    const int32_t ymax = std::max({tri.y[0], tri.y[1], tri.y[2]});
                    if (xmax < bx0 || xmin >= bx1 || ymax < by0 || ymin >= by1)
                        continue;
                }
                VectorClasses vc = classify_vectors(tri, sr.tx, sr.ty, e.coverage);
                vc.word[0] &= m0;
                vc.word[1] &= m1;
                if (vc.word[0] == 0u && vc.word[1] == 0u) continue;
                ft.entries.push_back(e);
                ft.vcs.push_back(vc);
            }
        });
    }

    std::vector<uint32_t>& first_page = first_page_scratch_[opt.slot];
    std::vector<uint32_t>& n_pages = n_pages_scratch_[opt.slot];
    std::vector<uint32_t>& first_block = first_block_scratch_[opt.slot];
    first_page.resize(plan.size());
    n_pages.resize(plan.size());
    first_block.resize(plan.size());
    uint32_t blocks_total = 0, pages_total = table_pages;
    const uint32_t preload_pg = preload_depth ? 1u : 0u;
    for (size_t c = 0; c < plan.size(); c++) {
        first_page[c] = pages_total;
        first_block[c] = blocks_total;
        for (size_t ti = 0; ti < plan[c].tiles.size(); ti++) {
            const auto [tx, ty] = plan[c].tiles[ti];
            const int si = sub_map[c][ti];
            const auto& entries = si >= 0 ? filtered_tiles[static_cast<size_t>(si)].entries
                                          : bins.tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty));
            pages_total += preload_pg + (shaded ? layout_shader_block(frame, setup, entries, nullptr)
                                                : pages_for_records(static_cast<uint32_t>(entries.size())));
            out.tile_rendered[static_cast<size_t>(ty) * frame.tiles_x() + tx] = 1;
        }
        n_pages[c] = pages_total - first_page[c];
        blocks_total += static_cast<uint32_t>(plan[c].tiles.size());
        out.times.blocks += plan[c].tiles.size();
    }
    // Only headers and the records' words are written; padding is never read by the kernels, so the
    // buffer is not cleared between frames.
    std::vector<uint32_t>& words = words_[opt.slot];
    words.resize(static_cast<size_t>(pages_total) * (kPageBytes / 4));
    std::copy(table.begin(), table.end(), words.begin());
    // The specialized kernel path compares with LESS, or LESS_EQUAL when the frame says so (RASTER_LESS_EQUAL);
    // a triangle with any other depth function takes the general path.
    const DepthFunc kernel_depth = frame.depth_func == DepthFunc::LessEqual ? DepthFunc::LessEqual : DepthFunc::Less;
    struct CoreCounts {
        uint64_t records = 0, vec_partial = 0, vec_full = 0, vis_tiles = 0, vis_recs = 0;
    };
    std::vector<CoreCounts> counts(plan.size());
    auto encode_core = [&](size_t c) {
        CoreCounts& cc = counts[c];
        size_t base = static_cast<size_t>(first_page[c]) * (kPageBytes / 4);
        std::vector<uint32_t> position;
        for (size_t ti = 0; ti < plan[c].tiles.size(); ti++) {
            const auto [tx, ty] = plan[c].tiles[ti];
            const uint16_t fm = plan_face_mask(c, ti);
            const int si = sub_map[c][ti];
            if (preload_depth) {
                pack_preload_depth_tile(&words[base], static_cast<uint32_t>(tx), static_cast<uint32_t>(ty));
                base += kTileWords;
            }
            const auto& entries = si >= 0 ? filtered_tiles[static_cast<size_t>(si)].entries
                                          : bins.tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty));
            const auto* pre_vcs = si >= 0 ? &filtered_tiles[static_cast<size_t>(si)].vcs : nullptr;
            const uint32_t block_pages = shaded ? layout_shader_block(frame, setup, entries, &position)
                                                : pages_for_records(static_cast<uint32_t>(entries.size()));
            words[base + kHdrRecords] = static_cast<uint32_t>(entries.size());
            words[base + kHdrTileX] = static_cast<uint32_t>(tx);
            words[base + kHdrTileY] = static_cast<uint32_t>(ty);
            words[base + kHdrPages] = block_pages;
            put_float(words, base + kHdrCx, static_cast<float>(tx * kTileSize + kTileSize / 2));
            put_float(words, base + kHdrCy, static_cast<float>(ty * kTileSize + kTileSize / 2));
            words[base + kHdrFaceMask] = static_cast<uint32_t>(fm);
            if (shaded) {
                uint32_t vis_count = 0, vis_pages = 0;
                const bool vis_nonneg_alpha = is_f16 && opt.direct != nullptr && (opt.direct->color_flags & (2u | 4u | 8u | 16u)) != 0u;
                if (!is_f16 || vis_nonneg_alpha) {
                    // Chunked In-L1 Visibility Buffer: ALL leading opaque non-blend non-kill records run in
                    // 2-pass Early-Z chunks (kVisMaxPages per chunk) — unlimited triangles per tile!
                    for (size_t i = 0; i < entries.size(); i++) {
                        const SetupTriangle& tri = setup.tris[entries[i].tri];
                        if (tri.color_write && (tri.blend != BlendMode::None || tri.blend_ex != 0)) break;
                        if (tri.shader != 0 && frame.shaders[tri.shader - 1].uses_kill()) break;
                        const uint32_t pg = position[i] / kRecordsPerPage + 1u;
                        vis_count++;
                        vis_pages = pg;
                    }
                    if (vis_count < 2u) {
                        vis_count = 0u;
                        vis_pages = 0u;
                    }
                }
                words[base + kHdrVisCount] = vis_count;
                words[base + kHdrVisPages] = vis_pages;
                if (vis_count > 0u) {
                    cc.vis_tiles++;
                    cc.vis_recs += vis_count;
                }
            }
            for (size_t i = 0; i < entries.size(); i++) {
                const SetupTriangle& tri = setup.tris[entries[i].tri];
                uint64_t vc[2] = {0, 0};
                const size_t at = shaded ? base + static_cast<size_t>(position[i]) * kRecordWords : base + (i + 1) * kRecordWords;
                encode_record(words, at, frame, setup, tri, entries[i].coverage, tx, ty, kernel_depth, shaded, mask, vc,
                              pre_vcs != nullptr ? &(*pre_vcs)[i] : nullptr);
                if (shaded) {
                    // The next record starts on the next page: mark the unused tail of this one.
                    const uint32_t slot_end = position[i] % kRecordsPerPage + record_slots(frame, tri);
                    if (i + 1 < entries.size() && position[i + 1] / kRecordsPerPage != position[i] / kRecordsPerPage &&
                        slot_end < kRecordsPerPage) {
                        words[base + (position[i] - position[i] % kRecordsPerPage + slot_end) * kRecordWords + kFlags] = kPageEnd;
                    }
                }
                cc.vec_partial += vc[0];
                cc.vec_full += vc[1];
            }
            cc.records += entries.size();
            base += static_cast<size_t>(block_pages) * (kPageBytes / 4);
        }
    };
    parallel_for(plan.size(), opt.host_threads, [&](size_t c) { encode_core(c); });
    for (const CoreCounts& cc : counts) {
        out.times.records += cc.records;
        out.times.vec_partial += cc.vec_partial;
        out.times.vec_full += cc.vec_full;
    }
    if (blocks_total == 0 || words.empty()) {
        return out;
    }
    out.times.build_ms = ms_since(t0);

    const uint32_t planes = static_cast<uint32_t>(__builtin_popcount(mask));
    std::vector<uint32_t>& raw = raw_[opt.slot];
    {   // The chip serves one frame at a time; persistent buffers and cached workloads stay warm across frames.
    trace("  device lock wait", opt.slot);
    std::lock_guard<std::mutex> device_lock(device_mutex_);
    trace("  device lock held", opt.slot);
    // ---- 2. Buffers, program (persistent / cached) ----------------------------------------------
    t0 = Clock::now();
    auto& cq = mesh_->mesh_command_queue();
    const uint32_t total_pages = static_cast<uint32_t>(words.size() / (kPageBytes / 4));
    const size_t out_pages = static_cast<size_t>(blocks_total) * planes;
    const distributed::DeviceLocalBufferConfig cfg{.page_size = kPageBytes, .buffer_type = BufferType::DRAM};
    if (!in_buf_ || total_pages > in_pages_cap_) {
        in_pages_cap_ = std::max<size_t>(total_pages, std::max<size_t>(2048, in_pages_cap_ * 2));
        in_buf_ = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(in_pages_cap_) * kPageBytes}, cfg, mesh_.get());
    }
    if (!out_buf_ || out_pages > out_pages_cap_) {
        out_pages_cap_ = std::max<size_t>(out_pages, std::max<size_t>(2048, out_pages_cap_ * 2));
        out_buf_ = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(out_pages_cap_) * kTileBytes}, cfg, mesh_.get());
    }
    const bool sync_stages = opt.sync_stages || env_flag("TTR_TIMING_BARRIERS");
    const uint64_t in_bytes = static_cast<uint64_t>(total_pages) * kPageBytes;
    const uint64_t out_bytes = static_cast<uint64_t>(out_pages) * kTileBytes;
    const distributed::MeshCoordinate shard0(0, 0);
    cq.enqueue_write_shards(
        in_buf_, {distributed::ShardDataTransfer{shard0}.host_data(words.data()).region(BufferRegion(0, in_bytes))}, false);

    // Software Texture Unit (Workstream 2): pack textures into 32x32 (4 KiB) 2x2-Morton macro-tiles
    // in persistent GDDR6 `tex_buf_`, skipping swizzle + PCIe upload whenever textures are unchanged.
    bool textured = false;
    if (shaded) {
        for (const ShaderProgram& sp : frame.shaders) {
            if (sp.uses_textures()) {
                textured = true;
                break;
            }
        }
    }
    if (textured) {
        const size_t n_tex = std::min<size_t>(frame.textures.size(), kTexMaxSamplers);
        bool any_keyed = false;
        for (size_t s = 0; s < n_tex; s++) {
            if (frame.textures[s].cache_key != 0) {
                any_keyed = true;
                break;
            }
        }
        if (any_keyed || tex_gddr_mode_) {
            // Hybrid Persistent + Ephemeral GDDR6 Texture Pool (80 MiB: 64 MiB persistent static cache
            // for cache_key != 0 + 16 MiB ephemeral scratch tail for dynamic cache_key == 0 render targets).
            // Dynamic textures NEVER evict or invalidate persistent static textures across cameras/passes!
            constexpr size_t kStaticPoolPages = 16384;     // 64 MiB persistent static pool
            constexpr size_t kEphemeralPoolPages = 4096;   // 16 MiB per-frame dynamic tail
            constexpr size_t kTexPoolPages = kStaticPoolPages + kEphemeralPoolPages;  // 80 MiB
            if (!tex_buf_ || tex_pages_cap_ < kTexPoolPages) {
                tex_pages_cap_ = std::max<size_t>(kTexPoolPages, tex_pages_cap_);
                tex_buf_ = distributed::MeshBuffer::create(
                    distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(tex_pages_cap_) * kPageBytes}, cfg, mesh_.get());
                tex_gddr_map_.clear();
                tex_gddr_next_page_ = 1u;
                tex_desc_sig_ = 0;
                tex_cache_valid_ = false;
                tex_gddr_mode_ = true;
            } else if (!tex_gddr_mode_) {
                tex_gddr_map_.clear();
                tex_gddr_next_page_ = 1u;
                tex_desc_sig_ = 0;
                tex_gddr_mode_ = true;
            }
            if (tex_desc_page_.size() != kTileWords) tex_desc_page_.resize(kTileWords);
            uint64_t dsig = 1469598103934665603ull;
            auto dmix = [&](uint64_t v) { dsig = (dsig ^ v) * 1099511628211ull; };
            bool any_ephemeral = false;
            for (int attempt = 0; attempt < 2; attempt++) {
                bool overflowed = false;
                any_ephemeral = false;
                const size_t static_cap = (tex_pages_cap_ > kEphemeralPoolPages + 64u)
                                              ? (tex_pages_cap_ - kEphemeralPoolPages)
                                              : (tex_pages_cap_ / 2u);
                uint32_t eph_next_page = static_cast<uint32_t>(static_cap);
                std::memset(tex_desc_page_.data(), 0, kPageBytes);
                dsig = 1469598103934665603ull;
                dmix(n_tex);
                for (size_t s = 0; s < n_tex; s++) {
                    const Texture2D& tx = frame.textures[s];
                    if (tx.width == 0 || tx.height == 0 || tx.pixel_count() < static_cast<size_t>(tx.width) * tx.height) continue;
                    const uint32_t nl = std::min<uint32_t>(tx.num_levels(), kTexMaxMips);
                    const uint32_t max_mip = nl > 0u ? (nl - 1u) : 0u;
                    const bool is_static = (tx.cache_key != 0u);
                    ResidentTex rtex;
                    bool hit = false;
                    if (is_static) {
                        auto it_r = tex_gddr_map_.find(tx.cache_key);
                        if (it_r != tex_gddr_map_.end() && it_r->second.width == tx.width &&
                            it_r->second.height == tx.height && it_r->second.nl == nl) {
                            rtex = it_r->second;
                            hit = true;
                        }
                    } else {
                        any_ephemeral = true;
                    }
                    if (!hit) {
                        uint32_t need_pg = 0u;
                        for (uint32_t l = 0; l < nl; l++) {
                            const uint32_t lw = tx.level_width(l), lh = tx.level_height(l);
                            if (lw > 0 && lh > 0 && tx.level_pixel_count(l) >= static_cast<size_t>(lw) * lh) {
                                need_pg += ((lw + 31u) / 32u) * ((lh + 31u) / 32u);
                            }
                        }
                        if (need_pg == 0u) continue;
                        uint32_t base_pg = 0u;
                        if (is_static) {
                            if (static_cast<size_t>(tex_gddr_next_page_) + need_pg > static_cap) {
                                if (attempt == 0) {
                                    tex_gddr_map_.clear();
                                    tex_gddr_next_page_ = 1u;
                                    tex_desc_sig_ = 0;
                                    overflowed = true;
                                    break;
                                }
                                tex_pages_cap_ = std::max<size_t>(
                                    tex_pages_cap_ * 2, static_cast<size_t>(tex_gddr_next_page_) + need_pg + kEphemeralPoolPages + 64u);
                                tex_buf_ = distributed::MeshBuffer::create(
                                    distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(tex_pages_cap_) * kPageBytes}, cfg, mesh_.get());
                                tex_gddr_map_.clear();
                                tex_gddr_next_page_ = 1u;
                                tex_desc_sig_ = 0;
                                overflowed = true;
                                break;
                            }
                            base_pg = tex_gddr_next_page_;
                            tex_gddr_next_page_ += need_pg;
                        } else {
                            if (static_cast<size_t>(eph_next_page) + need_pg > tex_pages_cap_) {
                                tex_pages_cap_ = std::max<size_t>(
                                    tex_pages_cap_ * 2, static_cast<size_t>(eph_next_page) + need_pg + 64u);
                                tex_buf_ = distributed::MeshBuffer::create(
                                    distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(tex_pages_cap_) * kPageBytes}, cfg, mesh_.get());
                                tex_gddr_map_.clear();
                                tex_gddr_next_page_ = 1u;
                                tex_desc_sig_ = 0;
                                overflowed = true;
                                break;
                            }
                            base_pg = eph_next_page;
                            eph_next_page += need_pg;
                        }
                        tex_upload_.resize(static_cast<size_t>(need_pg) * kTileWords);
                        rtex.base_page = base_pg;
                        rtex.total_pages = need_pg;
                        rtex.width = tx.width;
                        rtex.height = tx.height;
                        rtex.nl = nl;
                        uint32_t local_pg = 0u;
                        for (uint32_t l = 0; l < nl; l++) {
                            const uint32_t lw = tx.level_width(l), lh = tx.level_height(l);
                            const uint32_t* px_data = tx.level_data(l);
                            if (lw == 0 || lh == 0 || px_data == nullptr || tx.level_pixel_count(l) < static_cast<size_t>(lw) * lh) {
                                rtex.mip_pages[l] = base_pg;
                                continue;
                            }
                            const uint32_t tx_x = (lw + 31u) / 32u;
                            const uint32_t tx_y = (lh + 31u) / 32u;
                            rtex.mip_pages[l] = base_pg + local_pg;
                            const uint32_t dst_local = local_pg;
                            local_pg += tx_x * tx_y;
                            parallel_for(static_cast<size_t>(tx_y) * tx_x, opt.host_threads, [&](size_t ti) {
                                const uint32_t ty = static_cast<uint32_t>(ti / tx_x), tx_i = static_cast<uint32_t>(ti % tx_x);
                                uint32_t* dst_pg = &tex_upload_[static_cast<size_t>(dst_local + ti) * kTileWords];
                                const uint32_t y0 = ty * 32u, x0 = tx_i * 32u;
                                const uint32_t h_max = std::min(32u, lh - y0);
                                const uint32_t w_max = std::min(32u, lw - x0);
                                if (h_max < 32u || w_max < 32u) std::memset(dst_pg, 0, kPageBytes);
                                for (uint32_t ly = 0; ly < h_max; ly++) {
                                    const uint32_t* src_row = &px_data[static_cast<size_t>(y0 + ly) * lw + x0];
                                    for (uint32_t lx = 0; lx < w_max; lx++) {
                                        dst_pg[tex_swiz32(lx, ly)] = tex_to_dest_raw(src_row[lx]);
                                    }
                                }
                            });
                        }
                        cq.enqueue_write_shards(
                            tex_buf_,
                            {distributed::ShardDataTransfer{shard0}
                                 .host_data(tex_upload_.data())
                                 .region(BufferRegion(static_cast<uint64_t>(base_pg) * kPageBytes, static_cast<uint64_t>(need_pg) * kPageBytes))},
                            false);
                        if (is_static) tex_gddr_map_[tx.cache_key] = rtex;
                    }
                    const uint32_t tx_x0 = (tx.width + 31u) / 32u;
                    const size_t doff = s * kTexDescWords;
                    tex_desc_page_[doff + kTdBasePage] = rtex.base_page;
                    tex_desc_page_[doff + kTdWidth] = tx.width;
                    tex_desc_page_[doff + kTdHeight] = tx.height;
                    tex_desc_page_[doff + kTdTilesX] = tx_x0;
                    tex_desc_page_[doff + kTdWrapS] = tx.wrap_s;
                    tex_desc_page_[doff + kTdWrapT] = tx.wrap_t;
                    tex_desc_page_[doff + kTdFilter] =
                        (tx.filter & 3u) | ((tx.mip_filter & 3u) << 2) | ((max_mip & 0xFu) << 4);
                    tex_desc_page_[doff + kTdFlags] =
                        (((tx.width & (tx.width - 1u)) == 0u) ? 1u : 0u) |
                        (((tx.height & (tx.height - 1u)) == 0u) ? 2u : 0u) |
                        (tx.srgb ? 4u : 0u) |
                        (tx.is_shadow ? 8u : 0u) |
                        ((static_cast<uint32_t>(tx.shadow_func) & 7u) << 4);
                    const size_t loff = kTexPageLodParams + s * 3u;
                    tex_desc_page_[loff + 0] = float_bits(tx.lod_bias);
                    tex_desc_page_[loff + 1] = float_bits(tx.min_lod);
                    tex_desc_page_[loff + 2] = float_bits(tx.max_lod);
                    for (uint32_t l = 0; l < nl; l++) {
                        const uint32_t lw = tx.level_width(l), lh = tx.level_height(l);
                        if (lw == 0 || lh == 0) continue;
                        const uint32_t tx_x = (lw + 31u) / 32u;
                        const size_t moff = kTexPageMips + (s * kTexMaxMips + l) * 2u;
                        tex_desc_page_[moff + 0] = rtex.mip_pages[l];
                        tex_desc_page_[moff + 1] = ((lw - 1u) & 0xFFFu) | (((lh - 1u) & 0xFFFu) << 12) | (tx_x << 24);
                    }
                    dmix(rtex.base_page); dmix(tx.cache_key);
                    dmix(tex_desc_page_[doff + kTdWrapS]); dmix(tex_desc_page_[doff + kTdWrapT]);
                    dmix(tex_desc_page_[doff + kTdFilter]); dmix(tex_desc_page_[doff + kTdFlags]);
                    dmix(tex_desc_page_[loff + 0]); dmix(tex_desc_page_[loff + 1]); dmix(tex_desc_page_[loff + 2]);
                }
                if (!overflowed) break;
            }
            if (!tex_cache_valid_ || any_ephemeral || dsig != tex_desc_sig_) {
                cq.enqueue_write_shards(
                    tex_buf_,
                    {distributed::ShardDataTransfer{shard0}.host_data(tex_desc_page_.data()).region(BufferRegion(0, kPageBytes))},
                    false);
                tex_desc_sig_ = any_ephemeral ? 0u : dsig;
                tex_cache_valid_ = true;
            }
        } else {
            tex_gddr_mode_ = false;
            uint64_t sig = 1469598103934665603ull;
            auto mix = [&](uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
            mix(n_tex);
            size_t total_tex_pages = 1;  // page 0: TexDesc[16]
            for (size_t s = 0; s < n_tex; s++) {
                const Texture2D& tx = frame.textures[s];
                const uint32_t nl = tx.num_levels();
                mix(tx.width); mix(tx.height); mix(tx.wrap_s); mix(tx.wrap_t);
                mix(tx.filter); mix(tx.mip_filter); mix(nl);
                mix((tx.srgb ? 1u : 0u) | (tx.is_array ? 2u : 0u) | (tx.is_shadow ? 4u : 0u) | (static_cast<uint32_t>(tx.shadow_func) << 3));
                mix(float_bits(tx.min_lod)); mix(float_bits(tx.max_lod)); mix(float_bits(tx.lod_bias));
                if (tx.cache_key != 0) {
                    mix(tx.cache_key);
                } else {
                    for (uint32_t l = 0; l < nl; l++) {
                        const size_t np = tx.level_pixel_count(l);
                        const uint32_t* px_data = tx.level_data(l);
                        mix(np);
                        if (px_data == nullptr) continue;
                        const size_t n64 = np / 2;
                        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(px_data);
                        if (n64 >= 32768) {
                            constexpr size_t kChunks = 32;
                            uint64_t partial[kChunks];
                            parallel_for(kChunks, opt.host_threads, [&](size_t c) {
                                const size_t lo = n64 * c / kChunks, hi = n64 * (c + 1) / kChunks;
                                uint64_t h = 1469598103934665603ull ^ c;
                                for (size_t i = lo; i < hi; i++) h = (h ^ p64[i]) * 1099511628211ull;
                                partial[c] = h;
                            });
                            for (size_t c = 0; c < kChunks; c++) mix(partial[c]);
                        } else {
                            for (size_t i = 0; i < n64; i++) mix(p64[i]);
                        }
                        if (np & 1u) mix(px_data[np - 1]);
                    }
                }
                for (uint32_t l = 0; l < nl; l++) {
                    const uint32_t lw = tx.level_width(l), lh = tx.level_height(l);
                    if (lw > 0 && lh > 0 && tx.level_pixel_count(l) >= static_cast<size_t>(lw) * lh) {
                        const size_t tx_x = (lw + 31u) / 32u;
                        const size_t tx_y = (lh + 31u) / 32u;
                        total_tex_pages += tx_x * tx_y;
                    }
                }
            }
            const bool need_alloc = !tex_buf_ || total_tex_pages > tex_pages_cap_;
            if (need_alloc) {
                tex_pages_cap_ = std::max<size_t>(total_tex_pages, std::max<size_t>(64, tex_pages_cap_ * 2));
                tex_buf_ = distributed::MeshBuffer::create(
                    distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(tex_pages_cap_) * kPageBytes}, cfg, mesh_.get());
                tex_cache_valid_ = false;
            }
            if (!tex_cache_valid_ || sig != tex_cache_sig_) {
                tex_upload_.resize(total_tex_pages * kTileWords);
                std::memset(tex_upload_.data(), 0, kPageBytes);
                uint32_t cur_page = 1u;
                for (size_t s = 0; s < n_tex; s++) {
                    const Texture2D& tx = frame.textures[s];
                    if (tx.width == 0 || tx.height == 0 || tx.pixel_count() < static_cast<size_t>(tx.width) * tx.height) continue;
                    const uint32_t nl = tx.num_levels();
                    const uint32_t max_mip = nl > 0u ? (nl - 1u) : 0u;
                    const uint32_t tx_x0 = (tx.width + 31u) / 32u;
                    const size_t doff = s * kTexDescWords;
                    tex_upload_[doff + kTdBasePage] = cur_page;
                    tex_upload_[doff + kTdWidth] = tx.width;
                    tex_upload_[doff + kTdHeight] = tx.height;
                    tex_upload_[doff + kTdTilesX] = tx_x0;
                    tex_upload_[doff + kTdWrapS] = tx.wrap_s;
                    tex_upload_[doff + kTdWrapT] = tx.wrap_t;
                    tex_upload_[doff + kTdFilter] =
                        (tx.filter & 3u) | ((tx.mip_filter & 3u) << 2) | ((max_mip & 0xFu) << 4);
                    tex_upload_[doff + kTdFlags] =
                        (((tx.width & (tx.width - 1u)) == 0u) ? 1u : 0u) |
                        (((tx.height & (tx.height - 1u)) == 0u) ? 2u : 0u) |
                        (tx.srgb ? 4u : 0u) |
                        (tx.is_shadow ? 8u : 0u) |
                        ((static_cast<uint32_t>(tx.shadow_func) & 7u) << 4);
                    const size_t loff = kTexPageLodParams + s * 3u;
                    tex_upload_[loff + 0] = float_bits(tx.lod_bias);
                    tex_upload_[loff + 1] = float_bits(tx.min_lod);
                    tex_upload_[loff + 2] = float_bits(tx.max_lod);
                    for (uint32_t l = 0; l < nl; l++) {
                        const uint32_t lw = tx.level_width(l), lh = tx.level_height(l);
                        const uint32_t* px_data = tx.level_data(l);
                        if (lw == 0 || lh == 0 || px_data == nullptr || tx.level_pixel_count(l) < static_cast<size_t>(lw) * lh) continue;
                        const uint32_t tx_x = (lw + 31u) / 32u;
                        const uint32_t tx_y = (lh + 31u) / 32u;
                        const size_t moff = kTexPageMips + (s * kTexMaxMips + l) * 2u;
                        tex_upload_[moff + 0] = cur_page;
                        tex_upload_[moff + 1] = ((lw - 1u) & 0xFFFu) | (((lh - 1u) & 0xFFFu) << 12) | (tx_x << 24);
                        const uint32_t base_pg = cur_page;
                        cur_page += tx_x * tx_y;
                        parallel_for(static_cast<size_t>(tx_y) * tx_x, opt.host_threads, [&](size_t ti) {
                            const uint32_t ty = static_cast<uint32_t>(ti / tx_x), tx_i = static_cast<uint32_t>(ti % tx_x);
                            uint32_t* dst_pg = &tex_upload_[static_cast<size_t>(base_pg + ti) * kTileWords];
                            const uint32_t y0 = ty * 32u, x0 = tx_i * 32u;
                            const uint32_t h_max = std::min(32u, lh - y0);
                            const uint32_t w_max = std::min(32u, lw - x0);
                            if (h_max < 32u || w_max < 32u) std::memset(dst_pg, 0, kPageBytes);
                            for (uint32_t ly = 0; ly < h_max; ly++) {
                                const uint32_t* src_row = &px_data[static_cast<size_t>(y0 + ly) * lw + x0];
                                for (uint32_t lx = 0; lx < w_max; lx++) {
                                    dst_pg[tex_swiz32(lx, ly)] = tex_to_dest_raw(src_row[lx]);
                                }
                            }
                        });
                    }
                }
                const uint64_t tex_bytes = static_cast<uint64_t>(total_tex_pages) * kPageBytes;
                cq.enqueue_write_shards(
                    tex_buf_, {distributed::ShardDataTransfer{shard0}.host_data(tex_upload_.data()).region(BufferRegion(0, tex_bytes))}, false);
                tex_cache_sig_ = sig;
                tex_cache_valid_ = true;
            }
        }
    }

    // Prepare compiled shader header (if enabled) before looking up the cached MeshWorkload.
    const std::string kdir = kernel_source_dir();
    std::string compute_dir = kdir;
    bool compiled = false;
    if (shaded && !opt.no_compile && (opt.compile_shaders || env_flag("TTR_SHADER_COMPILE"))) {
        uint32_t n_compiled = 0;
        const CodegenOptions copt = codegen_options(opt);
        const std::string header = generate_shader_header(frame.shaders, copt, &n_compiled);
        if (n_compiled > 0) {
            compute_dir = prepare_kernel_dir(kdir, header);
            compiled = true;
            if (const char* v = std::getenv("TTR_SHADER_COMPILE"); v != nullptr && v[0] == '2') {
                std::fprintf(stderr, "tensix: compiled %u of %zu shader programs, kernels in %s\n", n_compiled, frame.shaders.size(), compute_dir.c_str());
            }
        }
    }

    // Build a cache key over every compile-time parameter of the program.
    std::string pkey;
    pkey.reserve(128);
    const bool vis_nonneg_key = is_f16 && opt.direct != nullptr && (opt.direct->color_flags & (2u | 4u | 8u | 16u)) != 0u;
    pkey += std::to_string(mask) + "|" + (opt.float_planes ? "1" : "0") + "|" +
            (frame.depth_func == DepthFunc::LessEqual ? "1" : "0") + "|" + (opt.cover_count ? "1" : "0") + "|" +
            (shaded ? "1" : "0") + "|" + (textured ? "1" : "0") + "|" + (compiled ? "1" : "0") + "|" +
            std::to_string(static_cast<uint32_t>(frame.target_format)) + "|" + (vis_nonneg_key ? "1" : "0") + "|" + compute_dir;
    for (const auto& [k, v] : opt.defines) {
        pkey += "|" + k + "=" + v;
    }

    auto it = program_cache_.find(pkey);
    bool freshly_built = false;
    CachedProgram fresh_entry;
    CachedProgram* entry = nullptr;
    const CoreCoord grid = mesh_->compute_with_storage_grid_size();
    const tt::tt_metal::CoreRange all_cores({0, 0}, {grid.x - 1, grid.y - 1});
    if (it != program_cache_.end()) {
        entry = &it->second;
    } else {
        const tt::tt_metal::CoreRangeSet core_set(all_cores);
        Program program = CreateProgram();
        auto make_cb = [&](tt::CBIndex idx, uint32_t pages) {
            CreateCircularBuffer(
                program, core_set,
                CircularBufferConfig(pages * kPageBytes, {{idx, tt::DataFormat::Float32}}).set_page_size(idx, kPageBytes));
        };
        make_cb(tt::CBIndex::c_0, 4);
        if (shaded) {
            make_cb(tt::CBIndex::c_1, kMaxTablePages);
            make_cb(tt::CBIndex::c_2, kVisMaxPages);
            make_cb(tt::CBIndex::c_3, 3);  // kVisMaxRecords * 6 bytes = 12 KiB (vis_mask + rec_slot)
            if (textured) {
                make_cb(tt::CBIndex::c_4, kTexCacheSlots);
                make_cb(tt::CBIndex::c_5, 2);
            }
        }
        for (uint32_t bit = 0; bit < 5; bit++) {
            if (mask & (1u << bit)) {
                make_cb(static_cast<tt::CBIndex>(static_cast<uint32_t>(tt::CBIndex::c_16) + bit), 2);
            }
        }
        std::optional<TensorAccessorArgs> tex_accessor_args;
        if (textured) tex_accessor_args.emplace(*tex_buf_->get_backing_buffer());
        const RasterKernels kernels = create_raster_kernels(
            program, core_set, TensorAccessorArgs(*in_buf_->get_backing_buffer()), TensorAccessorArgs(*out_buf_->get_backing_buffer()),
            textured ? &*tex_accessor_args : nullptr, frame, mask, shaded, textured, opt);
        fresh_entry.reader = kernels.reader;
        fresh_entry.writer = kernels.writer;
        fresh_entry.compute = kernels.compute;
        fresh_entry.workload = std::make_unique<distributed::MeshWorkload>();
        fresh_entry.workload->add_program(distributed::MeshCoordinateRange(mesh_->shape()), std::move(program));
        entry = &fresh_entry;
        freshly_built = true;
    }

    Program& prog = entry->workload->get_programs().begin()->second;
    const uint32_t in_addr = static_cast<uint32_t>(in_buf_->address());
    const uint32_t out_addr = static_cast<uint32_t>(out_buf_->address());
    const uint32_t tex_addr = textured ? static_cast<uint32_t>(tex_buf_->address()) : 0u;
    const uint32_t clear_d_bits = float_bits(frame.clear_depth);
    const uint32_t clear_r_bits = float_bits(frame.clear_color[0]);
    const uint32_t clear_g_bits = float_bits(frame.clear_color[1]);
    const uint32_t clear_b_bits = float_bits(frame.clear_color[2]);
    const bool vis_nonneg_alpha = is_f16 && opt.direct != nullptr && (opt.direct->color_flags & (2u | 4u | 8u | 16u)) != 0u;
    const float clear_a_f16 = vis_nonneg_alpha ? (std::max(0.0f, frame.clear_color[3]) + 0.0f) : frame.clear_color[3];
    const uint32_t clear_a_bits = is_f16 ? pack_f16_pair(frame.clear_color[2], clear_a_f16)
                                         : float_bits(frame.clear_color[3]);
    const uint32_t clear_pk = is_f16 ? pack_f16_pair(frame.clear_color[0], frame.clear_color[1])
                                     : is_srgb ? pack_srgb8(frame.clear_color)
                                               : pack_rgba8(frame.clear_color);
    const uint32_t comp_arg7 = table_pages | (preload_depth ? 0x80000000u : 0u);

    // Map active cores from `plan`, and only update runtime args on active cores or cores transitioning to idle!
    const size_t n_grid = static_cast<size_t>(grid.x) * grid.y;
    plan_idx_scratch_.assign(n_grid, -1);
    for (size_t c = 0; c < plan.size(); c++) {
        plan_idx_scratch_[plan[c].core.y * grid.x + plan[c].core.x] = static_cast<int>(c);
    }
    if (entry->core_was_active.size() != n_grid) {
        entry->core_was_active.assign(n_grid, 1u);
        entry->args_initialized = false;
    }
    for (size_t y = 0; y < grid.y; y++) {
        for (size_t x = 0; x < grid.x; x++) {
            const size_t gidx = y * grid.x + x;
            const int pi = plan_idx_scratch_[gidx];
            if (pi >= 0) {
                const CoreCoord core(x, y);
                const size_t c = static_cast<size_t>(pi);
                const uint32_t nt = static_cast<uint32_t>(plan[c].tiles.size());
                SetRuntimeArgs(prog, entry->reader, core, {in_addr, first_page[c], n_pages[c], table_pages});
                if (textured) SetRuntimeArgs(prog, entry->writer, core, {out_addr, first_block[c], nt, tex_addr});
                else SetRuntimeArgs(prog, entry->writer, core, {out_addr, first_block[c], nt});
                SetRuntimeArgs(
                    prog, entry->compute, core,
                    {nt, clear_d_bits, clear_r_bits, clear_g_bits, clear_b_bits, clear_a_bits, clear_pk, comp_arg7});
                entry->core_was_active[gidx] = 1u;
            } else if (!entry->args_initialized || entry->core_was_active[gidx]) {
                const CoreCoord core(x, y);
                SetRuntimeArgs(prog, entry->reader, core, {in_addr, 0u, 0u, 0u});
                if (textured) SetRuntimeArgs(prog, entry->writer, core, {out_addr, 0u, 0u, tex_addr});
                else SetRuntimeArgs(prog, entry->writer, core, {out_addr, 0u, 0u});
                SetRuntimeArgs(prog, entry->compute, core, {0u, clear_d_bits, clear_r_bits, clear_g_bits, clear_b_bits, clear_a_bits, clear_pk, 0u});
                entry->core_was_active[gidx] = 0u;
            }
        }
    }
    entry->args_initialized = true;
    if (sync_stages) distributed::Finish(cq);  // optional barrier to isolate upload time
    out.times.upload_ms = ms_since(t0);

    // ---- 3. Run ---------------------------------------------------------------------------------
    t0 = Clock::now();
    distributed::EnqueueMeshWorkload(cq, *entry->workload, false);
    if (sync_stages || freshly_built) distributed::Finish(cq);
    if (freshly_built) {
        if (program_cache_.size() >= 32) program_cache_.clear();
        program_cache_.emplace(std::move(pkey), std::move(fresh_entry));
    }
    out.times.device_ms = ms_since(t0);

    // ---- 4. Read back ---------------------------------------------------------------------------
    t0 = Clock::now();
    raw.resize(out_pages * kTileWords);
    cq.enqueue_read_shards(
        {distributed::ShardDataTransfer{shard0}.host_data(raw.data()).region(BufferRegion(0, out_bytes))}, out_buf_, true);
    out.times.read_ms = ms_since(t0);
    trace("  device section done", opt.slot);
    if (env_flag("TTR_TENSIX_STATS") && out.times.records > 50) {
        uint32_t j1_cnt = 0, j2_cnt = 0;
        if (shaded) {
            for (size_t k = 0; k < frame.shaders.size(); k++) {
                const uint32_t w7 = table[kTabDirectory + k * kTabEntryWords + 7];
                if (w7 & 0xFFFFu) j1_cnt++;
                if (w7 >> 16) j2_cnt++;
            }
        }
        uint64_t vt = 0, vr = 0, max_cr = 0;
        for (const CoreCounts& cc : counts) {
            vt += cc.vis_tiles;
            vr += cc.vis_recs;
            if (cc.records > max_cr) max_cr = cc.records;
        }
        std::fprintf(
            stderr,
            "[TTR_STATS] %ux%u tiles=%u cores=%zu recs=%llu (max_core=%llu) vis=%llu/%u(%llu recs) "
            "sh=%zu(j1=%u j2=%u tab_pg=%u/%u) tex=%zu preZ=%d | bld=%.1f up=%.1f dev=%.1f rd=%.1f ms%s\n",
            frame.width, frame.height, blocks_total, plan.size(),
            static_cast<unsigned long long>(out.times.records), static_cast<unsigned long long>(max_cr),
            static_cast<unsigned long long>(vt), blocks_total, static_cast<unsigned long long>(vr),
            frame.shaders.size(), j1_cnt, j2_cnt, table_pages, kMaxTablePages,
            frame.textures.size(), preload_depth ? 1 : 0,
            out.times.build_ms, out.times.upload_ms, out.times.device_ms, out.times.read_ms,
            freshly_built ? " [FRESH]" : "");
    }
    }   // device_lock released
    // Untile: a tile holds four 16x16 faces (TL, TR, BL, BR), each row-major, so every face row is a
    // 16-word copy into the frame. Colour is a plain copy; depth is a plain copy; the id plane is
    // stored as floats and converted.
    struct Job {
        uint32_t block;
        int tx, ty;
        uint16_t face_mask;
    };
    std::vector<Job> jobs;
    jobs.reserve(blocks_total);
    {
        uint32_t block = 0;
        for (size_t c = 0; c < plan.size(); c++) {
            for (size_t ti = 0; ti < plan[c].tiles.size(); ti++) {
                const auto [tx, ty] = plan[c].tiles[ti];
                jobs.push_back({block++, tx, ty, plan_face_mask(c, ti)});
            }
        }
    }
    auto decode = [&](const Job& job) {
        const uint32_t block = job.block;
        const int tx = job.tx, ty = job.ty;
        const uint16_t fmask = job.face_mask;
        uint32_t rank = 0;
        if (opt.direct != nullptr) {
            const DirectOutput& dout = *opt.direct;
            const uint32_t fw = frame.width, fh = frame.height;
            const uint32_t cflags = dout.color_flags;
            const uint32_t opaque = (cflags & 2u) ? 0xFF000000u : 0u;
            const bool swap_rb = (cflags & 1u) != 0u;
            for (uint32_t bit = 0; bit < 5; bit++) {
                if (!(mask & (1u << bit))) continue;
                const uint32_t* tile = &raw[(static_cast<size_t>(block) * planes + rank++) * kTileWords];
                if (bit == 0 && dout.rgba != nullptr) {
                    if (is_f16) {
                        const uint32_t ba_rank = (mask & 2u) ? 2u : 1u;
                        const uint32_t* tile_ba = &raw[(static_cast<size_t>(block) * planes + ba_rank) * kTileWords];
                        const bool opq16 = (cflags & 2u) != 0u;
                        const bool to_rgb10a2 = (cflags & 4u) != 0u;
                        const bool to_r11g11b10f = (cflags & 8u) != 0u;
                        auto qn = [](float v, float mx) -> uint32_t {
                            if (!(v > 0.0f)) return 0u;
                            if (v >= 1.0f) return static_cast<uint32_t>(mx);
                            return static_cast<uint32_t>(std::floor(v * mx + 0.5f));
                        };
                        for (uint32_t face = 0; face < 4; face++) {
                            const uint32_t fm = (fmask >> (face * 4u)) & 0xFu;
                            if (fm == 0u) continue;
                            const uint32_t px = static_cast<uint32_t>(tx) * 32u + (face & 1u) * 16u;
                            if (px >= fw) continue;
                            const uint32_t count = std::min(16u, fw - px);
                            const uint32_t py0 = static_cast<uint32_t>(ty) * 32u + (face >> 1) * 16u;
                            const uint32_t rmax = py0 < fh ? std::min(16u, fh - py0) : 0u;
                            for (uint32_t r = 0; r < rmax; r++) {
                                if ((fm & (1u << (r >> 2))) == 0u) continue;
                                const uint32_t* src_rg = tile + face * 256u + r * 16u;
                                const uint32_t* src_ba = tile_ba + face * 256u + r * 16u;
                                const uint32_t dy = dout.flip_y ? (fh - 1u - (py0 + r)) : (py0 + r);
                                if (to_rgb10a2) {
                                    uint32_t* out32 = reinterpret_cast<uint32_t*>(
                                        dout.rgba + static_cast<size_t>(dy) * dout.rgba_stride + static_cast<size_t>(px) * 4u);
                                    for (uint32_t i = 0; i < count; i++) {
                                        const uint32_t rg = src_rg[i], ba = src_ba[i];
                                        const uint32_t rv = qn(f16_to_float(static_cast<uint16_t>(rg & 0xFFFFu)), 1023.0f);
                                        const uint32_t gv = qn(f16_to_float(static_cast<uint16_t>(rg >> 16)), 1023.0f);
                                        const uint32_t bv = qn(f16_to_float(static_cast<uint16_t>(ba & 0xFFFFu)), 1023.0f);
                                        const uint32_t av = opq16 ? 3u : qn(f16_to_float(static_cast<uint16_t>(ba >> 16)), 3.0f);
                                        out32[i] = rv | (gv << 10) | (bv << 20) | (av << 30);
                                    }
                                    continue;
                                }
                                if (to_r11g11b10f) {
                                    uint32_t* out32 = reinterpret_cast<uint32_t*>(
                                        dout.rgba + static_cast<size_t>(dy) * dout.rgba_stride + static_cast<size_t>(px) * 4u);
                                    for (uint32_t i = 0; i < count; i++) {
                                        out32[i] = pack_r11g11b10f_from_f16(src_rg[i], src_ba[i]);
                                    }
                                    continue;
                                }
                                uint32_t* out32 = reinterpret_cast<uint32_t*>(
                                    dout.rgba + static_cast<size_t>(dy) * dout.rgba_stride + static_cast<size_t>(px) * 8u);
                                if (!swap_rb && !opq16) {
                                    for (uint32_t i = 0; i < count; i++) {
                                        out32[2 * i + 0] = src_rg[i];
                                        out32[2 * i + 1] = src_ba[i];
                                    }
                                } else {
                                    for (uint32_t i = 0; i < count; i++) {
                                        uint32_t rg = src_rg[i], ba = src_ba[i];
                                        if (swap_rb) {
                                            const uint32_t rv = rg & 0xFFFFu, gv = rg >> 16, bv = ba & 0xFFFFu, av = ba >> 16;
                                            rg = bv | (gv << 16);
                                            ba = rv | (av << 16);
                                        }
                                        if (opq16) ba = (ba & 0xFFFFu) | (0x3C00u << 16);
                                        out32[2 * i + 0] = rg;
                                        out32[2 * i + 1] = ba;
                                    }
                                }
                            }
                        }
                    } else {
                        for (uint32_t face = 0; face < 4; face++) {
                            const uint32_t fm = (fmask >> (face * 4u)) & 0xFu;
                            if (fm == 0u) continue;
                            const uint32_t px = static_cast<uint32_t>(tx) * 32u + (face & 1u) * 16u;
                            if (px >= fw) continue;
                            const uint32_t count = std::min(16u, fw - px);
                            const uint32_t py0 = static_cast<uint32_t>(ty) * 32u + (face >> 1) * 16u;
                            const uint32_t rmax = py0 < fh ? std::min(16u, fh - py0) : 0u;
                            for (uint32_t r = 0; r < rmax; r++) {
                                if ((fm & (1u << (r >> 2))) == 0u) continue;
                                const uint32_t* src = tile + face * 256u + r * 16u;
                                const uint32_t dy = dout.flip_y ? (fh - 1u - (py0 + r)) : (py0 + r);
                                uint8_t* dst = dout.rgba + static_cast<size_t>(dy) * dout.rgba_stride + static_cast<size_t>(px) * 4u;
                                if (cflags == 0u) {
                                    std::memcpy(dst, src, static_cast<size_t>(count) * 4u);
                                } else {
                                    uint32_t* out32 = reinterpret_cast<uint32_t*>(dst);
                                    if (swap_rb) {
                                        for (uint32_t i = 0; i < count; i++) {
                                            const uint32_t c = src[i];
                                            out32[i] = ((c & 0xffu) << 16) | (c & 0xff00u) | ((c >> 16) & 0xffu) | (c & 0xff000000u) | opaque;
                                        }
                                    } else {
                                        for (uint32_t i = 0; i < count; i++) out32[i] = src[i] | opaque;
                                    }
                                }
                            }
                        }
                    }
                } else if (bit == 1 && dout.depth != nullptr) {
                    for (uint32_t face = 0; face < 4; face++) {
                        const uint32_t fm = (fmask >> (face * 4u)) & 0xFu;
                        if (fm == 0u) continue;
                        const uint32_t px = static_cast<uint32_t>(tx) * 32u + (face & 1u) * 16u;
                        if (px >= fw) continue;
                        const uint32_t count = std::min(16u, fw - px);
                        const uint32_t py0 = static_cast<uint32_t>(ty) * 32u + (face >> 1) * 16u;
                        const uint32_t rmax = py0 < fh ? std::min(16u, fh - py0) : 0u;
                        for (uint32_t r = 0; r < rmax; r++) {
                            if ((fm & (1u << (r >> 2))) == 0u) continue;
                            const float* src = reinterpret_cast<const float*>(tile + face * 256u + r * 16u);
                            const uint32_t dy = dout.flip_y ? (fh - 1u - (py0 + r)) : (py0 + r);
                            uint8_t* row = dout.depth + static_cast<size_t>(dy) * dout.depth_stride;
                            if (dout.depth_format == 0) {
                                std::memcpy(row + static_cast<size_t>(px) * 4u, src, static_cast<size_t>(count) * 4u);
                            } else if (dout.depth_format == 7) {
                                for (uint32_t i = 0; i < count; i++) {
                                    std::memcpy(row + static_cast<size_t>(px + i) * 8u, &src[i], 4u);
                                }
                            } else if (dout.depth_format == 2) {
                                uint16_t* d16 = reinterpret_cast<uint16_t*>(row) + px;
                                for (uint32_t i = 0; i < count; i++) {
                                    const double z = src[i] < 0.0f ? 0.0 : src[i] > 1.0f ? 1.0 : static_cast<double>(src[i]);
                                    d16[i] = static_cast<uint16_t>(z * 65535.0 + 0.5);
                                }
                            } else {
                                uint32_t* d32 = reinterpret_cast<uint32_t*>(row) + px;
                                for (uint32_t i = 0; i < count; i++) {
                                    const double z = src[i] < 0.0f ? 0.0 : src[i] > 1.0f ? 1.0 : static_cast<double>(src[i]);
                                    switch (dout.depth_format) {
                                        case 1: d32[i] = static_cast<uint32_t>(z * 4294967295.0 + 0.5); break;
                                        case 3: d32[i] = (d32[i] & 0xff000000u) | static_cast<uint32_t>(z * 16777215.0 + 0.5); break;
                                        case 4: d32[i] = (d32[i] & 0xffu) | (static_cast<uint32_t>(z * 16777215.0 + 0.5) << 8); break;
                                        case 5: d32[i] = static_cast<uint32_t>(z * 16777215.0 + 0.5); break;
                                        case 6: d32[i] = static_cast<uint32_t>(z * 16777215.0 + 0.5) << 8; break;
                                        default: break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        for (uint32_t bit = 0; bit < 5; bit++) {
            if (!(mask & (1u << bit))) {
                continue;
            }
            const uint32_t* tile = &raw[(static_cast<size_t>(block) * planes + rank++) * kTileWords];
            for (uint32_t face = 0; face < 4; face++) {
                const uint32_t fm = (fmask >> (face * 4u)) & 0xFu;
                if (fm == 0u) continue;
                for (uint32_t r = 0; r < 16; r++) {
                    if ((fm & (1u << (r >> 2))) == 0u) continue;
                    const uint32_t* src = tile + face * 256 + r * 16;
                    const size_t idx = fb.index(tx * 32 + (face & 1) * 16, ty * 32 + (face >> 1) * 16 + r);
                    if (bit == 0) {
                        std::memcpy(opt.float_planes ? static_cast<void*>(&fb.plane[0][idx]) : static_cast<void*>(&fb.color[idx]), src, 64);
                    } else if (bit == 3 || bit == 4) {
                        std::memcpy(&fb.plane[bit - 2][idx], src, 64);   // G -> plane[1], B -> plane[2]
                    } else if (bit == 1) {
                        std::memcpy(&fb.depth[idx], src, 64);
                    } else if (is_f16 && bit == 2) {
                        std::memcpy(&fb.color_hi[idx], src, 64);
                    } else {
                        for (uint32_t i = 0; i < 16; i++) {
                            float id;
                            std::memcpy(&id, &src[i], 4);
                            if (opt.cover_count) {
                                fb.cover[idx + i] = static_cast<uint8_t>(std::min(255.0f, id));
                            } else {
                                fb.id[idx + i] = static_cast<uint32_t>(id);
                            }
                        }
                    }
                }
            }
        }
    };
    {   // Blocks are independent tiles of the frame: untile them in groups on the host threads of this chip.
        constexpr size_t kGroup = 16;
        parallel_for((jobs.size() + kGroup - 1) / kGroup, opt.host_threads, [&](size_t g) {
            for (size_t i = g * kGroup; i < std::min(jobs.size(), (g + 1) * kGroup); i++) {
                decode(jobs[i]);
            }
        });
    }
    out.times.readback_ms = ms_since(t0);
    return out;
}

}  // namespace ttr
