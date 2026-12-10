#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Phase 2 acceptance on the assigned tray (needs chips and TT_METAL_HOME):
#   crops      one core draws 32x32 tiles of every scene            (node 0)
#   grid       the whole 1920x1088 frame on all worker cores, also against the golden PNGs (node 0)
#   strict     exact depth ties under LESS_EQUAL, no tolerance       (node 0)
#   shader     every fragment shader instruction against its definition, in units of the last place (node 0)
#   multichip  1, 2, 4 and 8 chips, identical to the single-chip frame (nodes 0-7)
# Each step prints per-scene results and fails on the first mismatch. TT_RASTER_NODE, TT_RASTER_MC_NODES and
# TT_RASTER_MC_CHIPS select other chips (a chip subset must be a connected part of the tray mesh).
set -euo pipefail
: "${TT_METAL_HOME:?set TT_METAL_HOME to a built tt-metal checkout}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
# shellcheck source=host_env.sh
source "$root/scripts/host_env.sh"
export TT_RASTER_TIMEOUT="${TT_RASTER_TIMEOUT:-900}"
bin="${TT_RASTER_BUILD_DIR:-$root/build}/core/tools"
node="${TT_RASTER_NODE:-$TT_RASTER_DEFAULT_NODE}"
mc_nodes="${TT_RASTER_MC_NODES:-$TT_RASTER_DETECTED_NODES}"
mc_chips="${TT_RASTER_MC_CHIPS:-$TT_RASTER_DEFAULT_MC_CHIPS}"
max_chips="$(tr ',' '\n' <<<"$mc_chips" | sort -n | tail -n 1)"

scripts/run.sh "$node" "$bin/ttr_device" all --mode crops
scripts/run.sh "$node" "$bin/ttr_device" all --mode grid --golden
scripts/run.sh "$node" "$bin/ttr_device" coplanar_lequal --mode grid --strict
scripts/run.sh "$node" "$bin/ttr_shader_ops" all
scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --iters 60 --seed 1
scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --iters 30 --seed 1000 --blend
scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --mode smooth --iters 30 --seed 2000 --blend
scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --iters 4 --seed 3000 --size 1920 1088 --tris 1500
if (( max_chips > 1 )); then
    scripts/run.sh "$mc_nodes" "$bin/ttr_device" all --mode balanced --chips "$max_chips" --golden
    scripts/run.sh "$mc_nodes" "$bin/ttr_shader_fuzz" --chips "$max_chips" --iters 20 --seed 4000 --blend
fi
# The same programs compiled to straight SFPI (core/src/tensix/shader_codegen.cpp) must stay bit-identical to the CPU reference; each frame
# builds a kernel for its program set (about ten seconds each), so fewer iterations. Includes frames whose code does not fit and falls back.
TTR_SHADER_COMPILE=1 scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --iters 12 --seed 1
TTR_SHADER_COMPILE=1 scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --iters 6 --seed 1000 --blend
TTR_SHADER_COMPILE=1 TTR_SHADER_COMPILE_BYTES=2000000 TTR_SHADER_COMPILE_PROGRAMS=100 scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --iters 8 --seed 1000 --blend
# Every program compiled, however short (and the per-instruction accuracy tests through the compiled path: a product that stays in a local
# register can be fused with the next add by the compiler, which the reference does not do), including smooth mode with Mad.
TTR_SHADER_COMPILE=1 TTR_SHADER_COMPILE_MIN=1 scripts/run.sh "$node" "$bin/ttr_shader_ops" all
TTR_SHADER_COMPILE=1 TTR_SHADER_COMPILE_MIN=1 scripts/run.sh "$node" "$bin/ttr_shader_fuzz" --mode smooth --iters 8 --seed 2000 --blend
scripts/run.sh "$mc_nodes" "$bin/ttr_multichip" all --chips "$mc_chips" --bench 5
