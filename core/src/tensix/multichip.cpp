// SPDX-License-Identifier: Apache-2.0

#include "tensix/multichip.h"

#include "ttraster/parallel.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>

using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace ttr {

namespace {
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
}  // namespace

MultiChipRenderer::MultiChipRenderer(size_t n_chips) {
    // Devices must be opened together: opening unit meshes one after the other in a process leaves
    // the first chip's first program hanging (see docs/FINDINGS.md, "Multi-chip").
    std::vector<int> ids;
    for (size_t i = 0; i < n_chips; i++) {
        ids.push_back(static_cast<int>(i));
    }
    const char* disp = std::getenv("TTR_DISPATCH_CORE");
    const bool use_eth = disp != nullptr ? (std::strcmp(disp, "eth") == 0)
                                         : (n_chips == 1 && GetNumAvailableDevices() == 1);
    const DispatchCoreConfig dcfg =
        use_eth ? DispatchCoreConfig{DispatchCoreType::ETH} : DispatchCoreConfig{DispatchCoreType::WORKER};
    // Leave 1280 KiB/core for CBs (we use <256 KiB), expanding the L1 kernel config buffer from 69 KiB to ~217 KiB
    // so large JIT-compiled GLSL/SPIR-V fragment shaders stay compiled instead of falling back to the interpreter.
    constexpr size_t kWorkerL1Size = 1280 * 1024;
    auto opened = distributed::MeshDevice::create_unit_meshes(
        ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dcfg, {}, kWorkerL1Size);
    for (int id : ids) {
        meshes_.push_back(opened.at(id));
        renderers_.push_back(std::make_unique<TensixRenderer>(meshes_.back()));
    }
    active_ = renderers_.size();
    // Spawn persistent worker threads for chips 1..N-1 once (chip 0 executes inline -> 0 OS thread spawns per pass!)
    for (size_t c = 1; c < renderers_.size(); c++) {
        auto w = std::make_unique<ChipWorker>();
        ChipWorker* wp = w.get();
        w->th = std::thread([wp]() {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lk(wp->mu);
                    wp->cv_go.wait(lk, [wp]() { return wp->has_job || wp->stop; });
                    if (wp->stop && !wp->has_job) return;
                    task = std::move(wp->fn);
                }
                if (task) task();
                {
                    std::lock_guard<std::mutex> lk(wp->mu);
                    wp->has_job = false;
                }
                wp->cv_done.notify_one();
            }
        });
        workers_.push_back(std::move(w));
    }
}

MultiChipRenderer::~MultiChipRenderer() {
    for (auto& w : workers_) {
        {
            std::lock_guard<std::mutex> lk(w->mu);
            w->stop = true;
        }
        w->cv_go.notify_one();
        if (w->th.joinable()) w->th.join();
    }
    workers_.clear();
    renderers_.clear();
    for (auto& m : meshes_) {
        m->close();
    }
}

MultiChipFrame MultiChipRenderer::render(
    const Frame& frame, const SetupResult& setup, const TileBins& bins, const DeviceOptions& opt) {
    MultiChipFrame out;
    const auto t_start = Clock::now();

    // Every tile belongs to exactly one band, so the chips can write the shared framebuffer
    // concurrently. Size it once; later frames overwrite it.
    Framebuffer& fb_ = fb_slots_[opt.slot];
    SlotFill& fill = fill_[opt.slot];
    const uint32_t pw = frame.padded_width(), ph = frame.padded_height();
    const size_t n_px = static_cast<size_t>(pw) * ph;
    const bool is_srgb = frame.target_format == TargetFormat::Srgb8;
    const bool is_f16 = frame.target_format == TargetFormat::Rgba16F;
    const uint32_t m = effective_plane_mask(opt);
    const bool want_color = (m & 1) && !opt.float_planes, want_depth = m & 2, want_id = m & 4, want_float = opt.float_planes;
    if (opt.direct == nullptr &&
        (fb_.width != pw || fb_.height != ph || (want_color && fb_.color.size() != n_px) ||
         (want_color && is_f16 && fb_.color_hi.size() != n_px) || (want_depth && fb_.depth.size() != n_px) ||
         (want_id && fb_.id.size() != n_px) || (want_float && fb_.plane[0].size() != n_px))) {
        fb_.width = pw;
        fb_.height = ph;
        if (want_color) {
            fb_.color.assign(n_px, 0);
            if (is_f16) fb_.color_hi.assign(n_px, 0);
            else fb_.color_hi.clear();
        }
        if (want_float) for (int c = 0; c < 3; c++) fb_.plane[c].assign(n_px, 0.0f);
        if (want_depth) fb_.depth.assign(n_px, 0.0f);
        if (want_id) {
            fb_.id.assign(n_px, 0);
            fb_.cover.assign(n_px, 0);
            fb_.ambiguous.assign(n_px, 0);
        }
        fill.valid = false;   // contents unknown: every empty tile must be written once
    }

    // Tiles without a single record show only the clear values. They are not sent to the chip (no encoding, no
    // draw, no read-back); the host writes the clear values into them, and only when they do not hold them
    // already (`fill.clean`, reset whenever the clear values, the planes or the target size change).
    auto t0 = Clock::now();
    const size_t tiles_x = frame.tiles_x(), tiles_y = frame.tiles_y();
    uint32_t clear_bits[3];
    std::memcpy(&clear_bits[0], &frame.clear_depth, 4);
    clear_bits[1] = is_f16 ? pack_f16_pair(frame.clear_color[0], frame.clear_color[1])
                           : is_srgb ? pack_srgb8(frame.clear_color)
                                     : pack_rgba8(frame.clear_color);
    clear_bits[2] = is_f16 ? pack_f16_pair(frame.clear_color[2], frame.clear_color[3]) : 0u;
    std::vector<std::pair<int, int>> active;
    std::vector<size_t> to_fill;
    active.reserve(tiles_x * tiles_y);
    if (opt.direct != nullptr) {
        const DirectOutput& dout = *opt.direct;
        for (size_t ty = 0; ty < tiles_y; ty++) {
            for (size_t tx = 0; tx < tiles_x; tx++) {
                if (bins.tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty)).empty()) {
                    to_fill.push_back(ty * tiles_x + tx);
                } else {
                    active.emplace_back(static_cast<int>(tx), static_cast<int>(ty));
                }
            }
        }
        uint32_t clear_c = clear_bits[1];
        uint32_t clear_hi = clear_bits[2];
        const bool to_rgb10a2 = is_f16 && ((dout.color_flags & 4u) != 0u);
        const bool to_r11g11b10f = is_f16 && ((dout.color_flags & 8u) != 0u);
        const bool packed_f16_4b = to_rgb10a2 || to_r11g11b10f;
        if (to_rgb10a2) {
            auto qn = [](float v, float mx) -> uint32_t {
                if (!(v > 0.0f)) return 0u;
                if (v >= 1.0f) return static_cast<uint32_t>(mx);
                return static_cast<uint32_t>(std::floor(v * mx + 0.5f));
            };
            const uint32_t rv = qn(frame.clear_color[0], 1023.0f);
            const uint32_t gv = qn(frame.clear_color[1], 1023.0f);
            const uint32_t bv = qn(frame.clear_color[2], 1023.0f);
            const uint32_t av = (dout.color_flags & 2u) ? 3u : qn(frame.clear_color[3], 3.0f);
            clear_c = rv | (gv << 10) | (bv << 20) | (av << 30);
        } else if (to_r11g11b10f) {
            clear_c = pack_r11g11b10f_from_f16(clear_c, clear_hi);
        } else if (is_f16) {
            if (dout.color_flags & 1u) {
                const uint32_t r = clear_c & 0xFFFFu, g = clear_c >> 16, b = clear_hi & 0xFFFFu, a = clear_hi >> 16;
                clear_c = b | (g << 16);
                clear_hi = r | (a << 16);
            }
            if (dout.color_flags & 2u) clear_hi = (clear_hi & 0xFFFFu) | (0x3C00u << 16);
        } else {
            if (dout.color_flags & 1u) {
                clear_c = ((clear_c & 0xffu) << 16) | (clear_c & 0xff00u) | ((clear_c >> 16) & 0xffu) | (clear_c & 0xff000000u);
            }
            if (dout.color_flags & 2u) clear_c |= 0xff000000u;
        }
        const double zd = frame.clear_depth < 0.0f ? 0.0 : frame.clear_depth > 1.0f ? 1.0 : static_cast<double>(frame.clear_depth);
        uint32_t clear_d32 = 0;
        uint16_t clear_d16 = 0;
        switch (dout.depth_format) {
            case 0: case 7: clear_d32 = clear_bits[0]; break;
            case 1: clear_d32 = static_cast<uint32_t>(zd * 4294967295.0 + 0.5); break;
            case 2: clear_d16 = static_cast<uint16_t>(zd * 65535.0 + 0.5); break;
            case 3: case 5: clear_d32 = static_cast<uint32_t>(zd * 16777215.0 + 0.5); break;
            case 4: case 6: clear_d32 = static_cast<uint32_t>(zd * 16777215.0 + 0.5) << 8; break;
            default: break;
        }
        const uint32_t fw = frame.width, fh = frame.height;
        if ((dout.color_flags & 128u) == 0u)
        parallel_for(to_fill.size(), 0, [&](size_t k) {
            const uint32_t tx = static_cast<uint32_t>(to_fill[k] % tiles_x) * kTileSize;
            const uint32_t ty = static_cast<uint32_t>(to_fill[k] / tiles_x) * kTileSize;
            if (tx >= fw || ty >= fh) return;
            const uint32_t cw = std::min<uint32_t>(kTileSize, fw - tx);
            const uint32_t ch = std::min<uint32_t>(kTileSize, fh - ty);
            for (uint32_t j = 0; j < ch; j++) {
                const uint32_t dy = dout.flip_y ? (fh - 1u - (ty + j)) : (ty + j);
                if (dout.rgba != nullptr) {
                    if (is_f16 && !packed_f16_4b) {
                        uint32_t* row = reinterpret_cast<uint32_t*>(
                            dout.rgba + static_cast<size_t>(dy) * dout.rgba_stride + static_cast<size_t>(tx) * 8u);
                        for (uint32_t i = 0; i < cw; i++) {
                            row[2 * i + 0] = clear_c;
                            row[2 * i + 1] = clear_hi;
                        }
                    } else {
                        uint32_t* row = reinterpret_cast<uint32_t*>(dout.rgba + static_cast<size_t>(dy) * dout.rgba_stride) + tx;
                        std::fill_n(row, cw, clear_c);
                    }
                }
                if (dout.depth != nullptr && ((dout.color_flags & 32u) == 0u)) {
                    uint8_t* row = dout.depth + static_cast<size_t>(dy) * dout.depth_stride;
                    if (dout.depth_format == 7) {
                        for (uint32_t i = 0; i < cw; i++) std::memcpy(row + static_cast<size_t>(tx + i) * 8u, &clear_d32, 4u);
                    } else if (dout.depth_format == 2) {
                        std::fill_n(reinterpret_cast<uint16_t*>(row) + tx, cw, clear_d16);
                    } else if (dout.depth_format == 3) {
                        uint32_t* p = reinterpret_cast<uint32_t*>(row) + tx;
                        for (uint32_t i = 0; i < cw; i++) p[i] = (p[i] & 0xff000000u) | clear_d32;
                    } else if (dout.depth_format == 4) {
                        uint32_t* p = reinterpret_cast<uint32_t*>(row) + tx;
                        for (uint32_t i = 0; i < cw; i++) p[i] = (p[i] & 0xffu) | clear_d32;
                    } else {
                        std::fill_n(reinterpret_cast<uint32_t*>(row) + tx, cw, clear_d32);
                    }
                }
            }
        });
    } else {
        uint32_t key[SlotFill::kKeyWords] = {
            clear_bits[0], clear_bits[1], m, opt.float_planes ? 1u : 0u, pw, ph, 0u, 0u, 0u,
            static_cast<uint32_t>(frame.target_format), clear_bits[2]};
        for (int c = 0; c < 3; c++) {
            std::memcpy(&key[6 + c], &frame.clear_color[c], 4);   // the unquantized clear colour matters for float planes
        }
        if (!fill.valid || std::memcmp(fill.key, key, sizeof key) != 0 || fill.clean.size() != tiles_x * tiles_y) {
            fill.clean.assign(tiles_x * tiles_y, 0);
            std::memcpy(fill.key, key, sizeof key);
            fill.valid = true;
        }
        for (size_t ty = 0; ty < tiles_y; ty++) {
            for (size_t tx = 0; tx < tiles_x; tx++) {
                const size_t i = ty * tiles_x + tx;
                if (bins.tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty)).empty()) {
                    if (!fill.clean[i]) to_fill.push_back(i);
                    fill.clean[i] = 1;
                } else {
                    active.emplace_back(static_cast<int>(tx), static_cast<int>(ty));
                    fill.clean[i] = 0;
                }
            }
        }
        parallel_for(to_fill.size(), 0, [&](size_t k) {
            const size_t tx = to_fill[k] % tiles_x, ty = to_fill[k] / tiles_x;
            for (int j = 0; j < kTileSize; j++) {
                const size_t row = fb_.index(static_cast<uint32_t>(tx * kTileSize), static_cast<uint32_t>(ty * kTileSize + j));
                if (want_color) {
                    std::fill_n(fb_.color.begin() + static_cast<std::ptrdiff_t>(row), kTileSize, clear_bits[1]);
                    if (is_f16) std::fill_n(fb_.color_hi.begin() + static_cast<std::ptrdiff_t>(row), kTileSize, clear_bits[2]);
                }
                if (want_float) for (int c = 0; c < 3; c++) std::fill_n(fb_.plane[c].begin() + static_cast<std::ptrdiff_t>(row), kTileSize, frame.clear_color[c]);
                if (want_depth) std::fill_n(fb_.depth.begin() + static_cast<std::ptrdiff_t>(row), kTileSize, frame.clear_depth);
                if (want_id) {
                    std::fill_n(fb_.id.begin() + static_cast<std::ptrdiff_t>(row), kTileSize, 0u);
                    std::fill_n(fb_.cover.begin() + static_cast<std::ptrdiff_t>(row), kTileSize, static_cast<uint8_t>(0));
                }
            }
        });
    }
    out.times.chip.resize(chips());
    out.times.chip_tiles.resize(chips());
    out.times.chip_records.resize(chips());

    // Smart single-chip vs multi-chip dispatch:
    // Each Blackhole chip has 110 worker cores (11x10). When a pass has <= 110 active tiles and modest
    // record count (e.g. 192x124 = 24 tiles, 384x204 = 84 tiles), one chip finishes all tiles in a
    // single hardware wave without paying 2x PCIe upload/dispatch/readback round-trips!
    // Larger frames (> 110 tiles, e.g. 768x384 = 288 tiles, 1024x512 = 512 tiles) split balanced across all chips.
    static int s_force_split = -1;
    if (s_force_split < 0) {
        const char* fs = std::getenv("TTR_MC_FORCE_SPLIT");
        s_force_split = (fs != nullptr && fs[0] != '\0' && fs[0] != '0') ? 1 : 0;
    }
    static int s_subtile_split = -1;
    if (s_subtile_split < 0) {
        const char* ss = std::getenv("TTR_SUBTILE_SPLIT");
        s_subtile_split = (ss != nullptr && ss[0] == '0') ? 0 : 1;
    }
    size_t total_recs = 0;
    for (const auto& [tx, ty] : active) {
        total_recs += bins.tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty)).size();
    }
    const bool shaded = !frame.shaders.empty();
    const size_t cores_per_chip = renderers_[0]->worker_cores().size();
    const bool do_subtile = shaded && s_subtile_split != 0 && !active.empty();

    struct SubTileItem {
        int tx, ty;
        uint16_t smask;     // 16-bit mask of 16x4 pixel strips (4 strips/face x 4 faces TL,TR,BL,BR)
        uint32_t sc[16];    // exact per-strip record count
        double w;
    };
    auto strip_subset_weight = [&](uint16_t sm, const uint32_t sc[16]) -> double {
        double w = 0.0;
        for (int s = 0; s < 16; s++) {
            if (!(sm & (1u << s))) continue;
            w += (sc[s] > 0u) ? (16.0 + static_cast<double>(sc[s])) : 0.25;
        }
        return w;
    };
    auto build_items = [&](size_t core_budget) -> std::vector<SubTileItem> {
        std::vector<SubTileItem> items;
        items.reserve(std::max(active.size(), core_budget));
        for (const auto& [tx, ty] : active) {
            SubTileItem it{tx, ty, 0xFFFFu, {}, 0.0};
            if (do_subtile && active.size() < core_budget) {
                const auto& entries = bins.tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty));
                const int32_t mx = (tx * 32 + 16) * 16;
                const int32_t ty_px = ty * 32;
                for (const BinEntry& e : entries) {
                    if (e.coverage == TileCoverage::Full) {
                        for (int s = 0; s < 16; s++) it.sc[s]++;
                        continue;
                    }
                    const SetupTriangle& tri = setup.tris[e.tri];
                    const int32_t xmin = std::min({tri.x[0], tri.x[1], tri.x[2]});
                    const int32_t xmax = std::max({tri.x[0], tri.x[1], tri.x[2]});
                    const int32_t ymin = std::min({tri.y[0], tri.y[1], tri.y[2]});
                    const int32_t ymax = std::max({tri.y[0], tri.y[1], tri.y[2]});
                    const bool hl = xmin < mx, hr = xmax >= mx;
                    int b0 = ((ymin >> 4) - ty_px) >> 2;
                    int b1 = ((ymax >> 4) - ty_px) >> 2;
                    if (b0 < 0) b0 = 0;
                    if (b1 > 7) b1 = 7;
                    for (int b = b0; b <= b1; b++) {
                        const int row_base = (b < 4) ? b : (8 + (b - 4));
                        if (hl) it.sc[row_base]++;
                        if (hr) it.sc[row_base + 4]++;
                    }
                }
                it.w = strip_subset_weight(0xFFFFu, it.sc);
            } else {
                it.w = tile_weight(bins, tx, ty, shaded);
            }
            items.push_back(it);
        }
        if (!do_subtile || items.size() >= core_budget) return items;
        // Greedily split heaviest tiles 2-way down to individual 16x4 strips (up to 16x parallelism per
        // 32x32 horizon car outlier tile!) using exact per-strip bbox weights until all Blackhole cores are full!
        while (items.size() < core_budget) {
            size_t best = items.size();
            double best_w = 0.0;
            for (size_t i = 0; i < items.size(); i++) {
                const uint16_t sm = items[i].smask;
                if (__builtin_popcount(sm) < 2) continue;
                int non_empty = 0;
                for (int s = 0; s < 16; s++) if ((sm & (1u << s)) && items[i].sc[s] > 0u) non_empty++;
                if (non_empty < 2) continue;
                if (items[i].w > best_w) {
                    best_w = items[i].w;
                    best = i;
                }
            }
            if (best >= items.size() || best_w < 36.0) break;
            const SubTileItem cur = items[best];
            // Pick best balanced split: compare vertical (L/R columns) vs horizontal (balanced strip-weight prefix)
            uint16_t best_a = 0, best_b = 0;
            double best_max = 1e300;
            const uint16_t vl = static_cast<uint16_t>(cur.smask & 0x0F0Fu);
            const uint16_t vr = static_cast<uint16_t>(cur.smask & 0xF0F0u);
            if (vl != 0u && vr != 0u) {
                const double vm = std::max(strip_subset_weight(vl, cur.sc), strip_subset_weight(vr, cur.sc));
                if (vm < best_max) { best_max = vm; best_a = vl; best_b = vr; }
            }
            // Horizontal cut across row bands 0..7 (where top faces=0..3, bottom faces=4..7)
            uint16_t pref = 0u;
            for (int cut = 0; cut < 7; cut++) {
                const int rb = (cut < 4) ? cut : (8 + (cut - 4));
                pref = static_cast<uint16_t>(pref | ((1u << rb) | (1u << (rb + 4))));
                const uint16_t ha = static_cast<uint16_t>(cur.smask & pref);
                const uint16_t hb = static_cast<uint16_t>(cur.smask & static_cast<uint16_t>(~pref));
                if (ha == 0u || hb == 0u) continue;
                const double hm = std::max(strip_subset_weight(ha, cur.sc), strip_subset_weight(hb, cur.sc));
                if (hm < best_max) { best_max = hm; best_a = ha; best_b = hb; }
            }
            if (best_a == 0u || best_b == 0u) break;
            SubTileItem a = cur, b = cur;
            a.smask = best_a; a.w = strip_subset_weight(best_a, cur.sc);
            b.smask = best_b; b.w = strip_subset_weight(best_b, cur.sc);
            items[best] = a;
            items.push_back(b);
        }
        return items;
    };
    auto plan_items = [&](const std::vector<CoreCoord>& cores, const std::vector<SubTileItem>& items) -> std::vector<CorePlan> {
        if (items.empty() || cores.empty()) return {};
        const size_t parts = std::min(cores.size(), items.size());
        std::vector<CorePlan> plan(parts);
        for (size_t i = 0; i < parts; i++) plan[i].core = cores[i];
        if (items.size() <= parts) {
            for (size_t i = 0; i < items.size(); i++) {
                plan[i].tiles.emplace_back(items[i].tx, items[i].ty);
                plan[i].face_masks.push_back(items[i].smask);
            }
            return plan;
        }
        std::vector<SubTileItem> sorted = items;
        std::stable_sort(sorted.begin(), sorted.end(), [](const SubTileItem& a, const SubTileItem& b) { return a.w > b.w; });
        std::vector<double> load(parts, 0.0);
        for (const SubTileItem& it : sorted) {
            size_t best = 0;
            for (size_t p = 1; p < parts; p++) if (load[p] < load[best]) best = p;
            plan[best].tiles.emplace_back(it.tx, it.ty);
            plan[best].face_masks.push_back(it.smask);
            load[best] += it.w;
        }
        return plan;
    };

    const bool use_single_chip =
        !s_force_split && chips() > 1 && !active.empty() &&
        (do_subtile ? (active.size() * 4u <= cores_per_chip) : (active.size() <= cores_per_chip)) &&
        total_recs <= 2400;

    if (use_single_chip) {
        const size_t chosen = rr_chip_.fetch_add(1, std::memory_order_relaxed) % chips();
        const auto items = build_items(cores_per_chip);
        out.times.partition_ms = ms_since(t0);
        DeviceOptions chip_opt = opt;
        if (chip_opt.host_threads == 0) {
            chip_opt.host_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
        }
        const auto plan = plan_items(renderers_[chosen]->worker_cores(), items);
        DeviceFrame part = renderers_[chosen]->render(frame, setup, bins, plan, chip_opt, &fb_);
        out.times.chip[chosen] = part.times;
        out.times.chip_tiles[chosen] = items.size();
        out.times.chip_records[chosen] = part.times.records;
        out.fb = &fb_;
        out.times.wall_ms = ms_since(t_start);
        return out;
    }

    const size_t total_cores = chips() * cores_per_chip;
    std::vector<SubTileItem> items = build_items(total_cores);
    std::stable_sort(items.begin(), items.end(), [](const SubTileItem& a, const SubTileItem& b) { return a.w > b.w; });
    std::vector<std::vector<SubTileItem>> bands(chips());
    std::vector<double> chip_load(chips(), 0.0);
    const bool cap_by_cores = items.size() <= total_cores;
    for (const SubTileItem& it : items) {
        size_t best = 0;
        double best_l = 1e300;
        for (size_t c = 0; c < chips(); c++) {
            if (cap_by_cores && bands[c].size() >= cores_per_chip) continue;
            if (chip_load[c] < best_l) {
                best_l = chip_load[c];
                best = c;
            }
        }
        bands[best].push_back(it);
        chip_load[best] += it.w;
    }
    out.times.partition_ms = ms_since(t0);

    DeviceOptions chip_opt = opt;
    if (chip_opt.host_threads == 0) {
        chip_opt.host_threads = std::max<size_t>(1, std::thread::hardware_concurrency() / chips());
    }
    std::vector<DeviceFrame> parts(chips());
    std::vector<std::exception_ptr> errors(chips());
    // Dispatch chips 1..N-1 onto persistent worker threads (0 OS thread spawns!) and run chip 0 inline.
    for (size_t c = 1; c < chips(); c++) {
        ChipWorker* wp = workers_[c - 1].get();
        {
            std::lock_guard<std::mutex> lk(wp->mu);
            wp->fn = [&, c]() {
                try {
                    const auto plan = plan_items(renderers_[c]->worker_cores(), bands[c]);
                    parts[c] = renderers_[c]->render(frame, setup, bins, plan, chip_opt, &fb_);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[TTR_EXC chip=%zu] %s\n", c, ex.what());
                    errors[c] = std::current_exception();
                } catch (...) {
                    std::fprintf(stderr, "[TTR_EXC chip=%zu] unknown\n", c);
                    errors[c] = std::current_exception();
                }
            };
            wp->has_job = true;
        }
        wp->cv_go.notify_one();
    }
    if (chips() > 0) {
        try {
            const auto plan0 = plan_items(renderers_[0]->worker_cores(), bands[0]);
            parts[0] = renderers_[0]->render(frame, setup, bins, plan0, chip_opt, &fb_);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[TTR_EXC chip=0] %s\n", ex.what());
            errors[0] = std::current_exception();
        } catch (...) {
            std::fprintf(stderr, "[TTR_EXC chip=0] unknown\n");
            errors[0] = std::current_exception();
        }
    }
    for (size_t c = 1; c < chips(); c++) {
        ChipWorker* wp = workers_[c - 1].get();
        std::unique_lock<std::mutex> lk(wp->mu);
        wp->cv_done.wait(lk, [wp]() { return !wp->has_job; });
    }
    for (auto& e : errors) {
        if (e) {
            std::rethrow_exception(e);
        }
    }
    for (size_t c = 0; c < chips(); c++) {
        out.times.chip[c] = parts[c].times;
        out.times.chip_tiles[c] = bands[c].size();
        out.times.chip_records[c] = parts[c].times.records;
    }
    out.fb = &fb_;
    out.times.wall_ms = ms_since(t_start);
    return out;
}

}  // namespace ttr
