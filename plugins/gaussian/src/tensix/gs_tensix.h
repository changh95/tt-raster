// SPDX-License-Identifier: Apache-2.0
//
// Dedicated FP32 Dest Tensix renderer for 3D Gaussian Splatting (plugins/gaussian).
// Bypasses the generic triangle pipeline: radix-sorts splats front-to-back, bins directly into 32x32
// tiles with 32-bit per-vector AABB submasks, balances tiles across chips and cores (LPT), and runs
// the FP32 Dest alpha-blending SFPU kernel with persistent MeshBuffers and cached MeshWorkloads.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gs/gaussians.h"
#include "gs/render.h"
#include "ttraster/image.h"

namespace ttr::gs {

struct TensixGsStats {
    size_t splats = 0;
    size_t tile_records = 0;
    size_t active_tiles = 0;
    double sort_ms = 0;
    double bin_ms = 0;
    double encode_ms = 0;
    double upload_ms = 0;
    double device_ms = 0;
    double readback_ms = 0;
    double total_ms = 0;
};

class TensixGsRenderer {
public:
    explicit TensixGsRenderer(size_t n_chips = 1);
    ~TensixGsRenderer();
    TensixGsRenderer(const TensixGsRenderer&) = delete;
    TensixGsRenderer& operator=(const TensixGsRenderer&) = delete;

    size_t chips() const;
    Image render(const std::vector<Splat>& splats, const Camera& camera, const float background[3], TensixGsStats* stats = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttr::gs
