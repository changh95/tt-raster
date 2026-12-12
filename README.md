# tt-raster

A tile-based graphics rasterizer, programmable shader engine, software texture unit, and OpenGL 4.6 / Vulkan 1.4 offload driver for Tenstorrent Blackhole Tensix cores — verified pixel by pixel against a CPU reference and Khronos Vulkan CTS.

Work is planned in `docs/PLAN.md` and `docs/FULL_COVERAGE_PLAN.md`; evidence and architectural decisions are in `docs/FINDINGS.md`, and detailed benchmarks are in `docs/PERF.md`.

## Highlights

- **120-core Blackhole p150a tile-based rasterizer (TBDR):** runs across all 12 × 10 = 120 worker cores (`DispatchCoreType::ETH`), bit-exact against the CPU reference at 1080p (**0.58 ms** single triangle, **2.82 ms** 4k-tri watertight grid, **5.74 ms** 10k random triangles, **3.33 ms** shaded) with single-pass `DirectOutput` untile and 1–8 chip scaling.
- **In-process native Blackhole Binary Shader JIT (`< 0.1 ms` compile):** compiles fragment shaders directly on the host into native 4-byte `.ttinsn` + RV32I machine code streamed into 256 KiB L1 (`cb_prog`, omitting bytecode for JIT'd shaders) with 2-vector lockstep (`x2`) execution — zero GCC compile stall, **50–78× faster** than the SFPU interpreter (`Mul` 0.9 ns / ~3.9 TFLOPS), and **5.13× faster** than 32-thread Mesa `lavapipe` on 1080p 32-layer Vulkan shaders (**11.83 ms** vs 60.74 ms).
- **In-L1 Visibility Buffer (Hybrid TBDR):** two-pass opaque occlusion culling using direct Blackhole Dest MMIO (`0xFFBD8000`) on `TRISC1`, shading only surviving visible fragments with seamless transparent/discard tails.
- **End-to-end Software Texture Unit (`10.2–13.7 Gpix/s`):** 60 MiB chip-wide L0-cached 32×32 / 2×2 Morton L1 texture cache on `NCRISC` + lossless Dest MMIO bijection + exact FP32 SFPU bilinear/trilinear filtering. Supports textures up to **4096 × 4096**, full 12-level mipmaps (`TXL`, `TXB`, implicit & explicit screen-space `dFdx`/`dFdy`), **`sampler2DArray`** (sky radiance octahedron maps), hardware 2×2 PCF & Nearest **`sampler2DShadow`** depth comparison, sRGB, `R8`/`RG8`/`A8`/`L8`/`LA8`/`I8`/`R10G10B10A2`/`R11G11B10F`/`RGBA16F`, and arbitrary `VkComponentMapping` swizzles. Beats 32-thread `lavapipe` by **1.75×** on 1080p 32-layer 2K linear-textured Vulkan (**11.02 ms** vs 19.31 ms).
- **OpenGL 4.6 & Vulkan 1.4 Mesa 26.3.0 offload + Live Godot Engine 4.8:** supports all 8 depth functions (Reverse-Z), Z-prepass, sub-rect 4096×4096 shadow atlases, dynamic scissor, separate RGB/Alpha blend (all 15 factors + 5 ops), sRGB8, unclamped HDR `RGBA16F`, `R10G10B10A2` (with full In-L1 VisBuf TBDR), `Z32_FLOAT_S8X24`, stencil clears, Vulkan descriptor-set UBO/read-only SSBO lowering, draw-time NIR control-uniform specialization & loop unrolling, structured-CFG TGSI liveness + 61-register SSA allocator, `flat` `unpackHalf2x16`/bitmask unpacking, `gl_FrontFacing`, and uint32 uniform bitmask/shift compares. Runs real **Godot Engine 4.8** live on Blackhole p150a: **2D games 100% on-chip at 65.6 FPS (`max_diff = 0`, 0 CPU triangles)**, **3D Lit scenes 100% on-chip at 48.3 FPS (`max_diff = 0`, beating 32T CPU `46.3 FPS`)**, and full **built-in `StandardMaterial3D` PBR + Procedural Sky IBL + 2 Omni Lights + 4×2K PCF Directional Shadows + Translucent Glass** in Vulkan 1.4 Mobile (**122 frames / 1,950 draws / >99% tris offloaded, 0 draws refused, 0 fallbacks, 46.22 dB PSNR** vs CPU `lavapipe`), plus Vulkan 1.4 Forward+ and OpenGL 4.6 Compatibility.
- **Dedicated FP32 Dest 3D Gaussian Splatting (`15–17×` faster than 32T CPU):** renders a real trained 228k `.ply` scene at 1280×720 in **12.4–13.7 ms (73–80 FPS)** at **104.10 dB PSNR** (max 1 LSB vs float CPU reference).
- **Batched-camera RL rendering (Track I — Isaac Lab / Newton Warp):** renders 1,024 × 96 × 96 depth frames in **23.2–24.5 ms** (**41.8–44.1k img/s**, ~54k img/s double-buffered) and per-pixel lit PBR RGB in **38.4 ms**.

## Layout

The repository is split by consumer so `core/` can be used standalone without Mesa, Vulkan, Isaac Lab, or 3DGS dependencies.

```
core/       the renderer: frame format, CPU reference, native Blackhole binary shader JIT,
            SFPU rasterizer & software texture unit kernels, multi-chip driver, C frame API
            (libttraster.so), tools, tests, and Phase 0 / F2 hardware spikes.
api/        graphics API drivers on top of the core
  gl/         Mesa 26.3.0 hooks: llvmpipe/lavapipe Tensix offload (OpenGL 4.6 + Vulkan 1.4)
              and softpipe Tensix fast path (OpenGL 3.3), NIR/TGSI shader translator, tests
  vulkan/     Vulkan tests, benchmarks, and Khronos CTS integration (see api/vulkan/README.md)
plugins/    non-graphics-API consumers
  isaaclab/   batched-camera scene renderer (libttraster_scene.so), Python bindings,
              Newton Warp bridge, Isaac Lab BaseRenderer package
  gaussian/   3D Gaussian Splatting: projection, float CPU oracle, dedicated FP32 Dest
              Tensix kernel (TensixGsRenderer), PLY I/O (libttraster_gaussian.so, ttr_gsplat)
docs/       plans, findings, measurements (PERF.md), evaluation, Gaussian splatting, images
scripts/    build, test, Mesa build, Vulkan/GL launch, device server, and CTS farm scripts
```

### Quick start

Requires a C++20 compiler, CMake, Ninja, and zlib (plus `TT_METAL_HOME` for Blackhole device builds).

```bash
scripts/build.sh                                   # host library, tools, tests
scripts/test.sh                                    # 17 host tests (~10 s)
scripts/test_sanitizers.sh                         # ASan + UBSan (and device fuzz with TT_METAL_HOME)
TT_METAL_HOME=/path/to/tt-metal scripts/build.sh   # core + Blackhole Tensix renderer & device tools
scripts/test_device.sh                             # device scenes vs reference, multi-chip, shader ops & fuzz
scripts/build_mesa.sh --llvm                       # Mesa 26.3.0 (llvmpipe GL 4.6 + lavapipe Vulkan 1.4 + Tensix offload)
```

## Live Godot Engine 4.8 on Blackhole p150a

Godot Engine 4.8 runs live on Blackhole p150a through our Mesa 26.3.0 Vulkan 1.4 (`lavapipe` + `lp_tensix`) and OpenGL 4.6 (`llvmpipe` + `lp_tensix`) offload with **0 mid-frame fallbacks**.

**100% Blackhole p150a — Godot 4.8 3D Lit (`48.3 FPS`, `max_diff = 0`) & 2D (`65.6 FPS`, `0` CPU triangles, `max_diff = 0`):**

![Godot Engine 4.8 3D Lit scene running 100% on Blackhole p150a at 48.3 FPS](docs/images/godot48_3d_lit_blackhole.gif)

![Godot Engine 4.8 2D Sprites & Fonts running 100% on Blackhole p150a at 65.6 FPS](docs/images/godot48_2d_blackhole.gif)

**Godot 4.8 Full Built-in `StandardMaterial3D` PBR + Procedural Sky IBL + 2 Omni Lights + 4×2K PCF Directional Shadows + Translucent Glass (Vulkan 1.4 Mobile — 0 refused draws, 0 fallbacks):**

![Godot Engine 4.8 StandardMaterial3D PBR + 4x2K PCF Shadows on Blackhole p150a](docs/images/godot48_blackhole.gif)

| Godot 4.8 workload (`1280 × 720`, `vsync=0`) | Blackhole p150a offload & speed | Accuracy vs CPU `lavapipe` / `llvmpipe` |
| --- | --- | --- |
| **Godot 4.8 2D Game** (60 rotating sprites + TrueType fonts + UI, Vulkan Mobile) | **100% offloaded (53 frames, 3,199 draws, 0 CPU tris, 0 fallbacks) — 65.6 FPS** (`15.2 ms`) | **`max_diff = 0`** (921,600 / 921,600 px 100% bit-exact) |
| **Godot 4.8 3D Lit** (Blinn-Phong + Rim + Mipmaps + Reverse-Z + `RGB10A2` VisBuf TBDR + Filmic Tonemap) | **100% steady-state offloaded (0 refused, 0 fallbacks) — 48.3 FPS** (`20.7 ms`, **beats 32T CPU `46.3 FPS`**) | **`max_diff = 0`** (921,600 / 921,600 px 100% bit-exact) |
| **Godot 4.8 Built-in `StandardMaterial3D` PBR** (Vulkan 1.4 Mobile: Procedural Sky IBL, 4096×4096 4-cascade PCF shadows, 2 omni lights, metallic PBR, translucent glass) | **>99% tris offloaded (122 frames / 1,950 draws, 0 draws refused, 0 fallbacks)** — **6.2 FPS** (`64.7 ms` 3D PBR pass on Blackhole) | **`46.22 dB PSNR`** (`mean_abs = 0.55`, **99.97%** px within ±8 LSB) |
| **Godot 4.8 3D+2D StandardMaterial3D PBR** (Vulkan 1.4 Forward+) | **33 frames / 405 draws offloaded** (Procedural Sky + 4×2K shadows + swapchain, 0 refused, 0 fallbacks) | **`gt2 = 1` px** (0.0001%) |
| **Godot 4.8 3D+2D** (OpenGL 4.6 Compatibility) | **9 frames offloaded** (0 refused, 0 fallbacks) | **`max_diff = 0`** (100% bit-exact) |

Active next work targets non-uniform `LOAD_OP_LOAD` overlays (eliminating the final ~106 CPU HUD tris/frame), MRT (`nr_cbufs = 3` for Forward+), and GPU-resident shadow atlas / zero-copy texture upload to accelerate built-in PBR from 6.2 FPS toward 15–20+ FPS.

## Core rasterizer: Blackhole p150a against the CPU reference

Every image below is rendered at **1920 × 1088** on one Blackhole p150a (all 120 worker cores @ 1.35 GHz, PCIe Gen5 x8) and verified pixel by pixel against the CPU reference. Left to right: **CPU reference | Tensix device | difference** (black = identical).

| Scene (`1920 × 1088`) | Pixels that differ | Device kernel | Whole frame (1 chip) | Comparison |
| --- | --- | --- | --- | --- |
| one smooth triangle | 0 of 2,088,960 | 0.07 ms | **0.58 ms** | ![one_triangle](docs/images/one_triangle.png) |
| 96-triangle fan (shared edges) | 0 | 0.16 ms | **1.51 ms** | ![fan](docs/images/fan.png) |
| jittered grid mesh, 4,080 triangles (watertight) | 0 | 0.26 ms | **2.82 ms** | ![grid](docs/images/grid.png) |
| 24 interpenetrating triangles | 0 | 0.09 ms | **1.77 ms** | ![interpenetrating](docs/images/interpenetrating.png) |
| one screen-covering triangle (guard-band clipping) | 0 | 0.11 ms | **2.95 ms** | ![fullscreen](docs/images/fullscreen.png) |
| coplanar triangles, `LESS_EQUAL` depth ties | 0 | 0.06 ms | **0.70 ms** | ![coplanar](docs/images/coplanar_lequal.png) |
| 10,000 tiny triangles | 0 | 0.15 ms | **2.88 ms** | ![tiny](docs/images/tiny_10k.png) |
| 10,000 random triangles (80,668 tile records) | 0 | 1.61 ms | **5.74 ms** | ![random](docs/images/random_10k.png) |

The `shader` scene (1920 × 1088, compiled on the fly by the `< 0.1 ms` Binary Shader JIT) renders in **3.33 ms** whole-frame (**1.24 ms** device, 0 mismatches). Multi-chip renders (1/2/4/8 chips via `ttr_multichip`) are bit-identical across chip counts.

## OpenGL 4.6 & Vulkan 1.4 through Mesa 26.3.0 (Track G)

`scripts/build_mesa.sh --llvm` builds Mesa 26.3.0's conformant **llvmpipe** (OpenGL 4.6) and **lavapipe** (Vulkan 1.4) drivers with our Tensix offload (`api/gl/llvmpipe_tensix`), alongside the **softpipe** Tensix fast path (`api/gl/softpipe_tensix`). Any draw using an unsupported feature falls back cleanly to Mesa's CPU path so output remains correct.

### Supported GPU pipeline features (Tier 1)
- **Depth & raster state:** all 8 depth functions (including Reverse-Z `GREATER`/`GEQUAL`), Z-prepass (`colormask = 0` + `Kill`), depth-only shadow maps (`Z16`/`Z24`/`Z32`/`Z32F`/`Z32F_S8X24`), stencil clear preservation, per-draw dynamic scissor, perspective-correct & orthographic interpolation.
- **Colour targets & blending:** `RGBA8`/`BGRA8`/`RGBX8`/`BGRX8`, `sRGB8` (linear-space blend + exact IEC 61966-2-1 SFPU curve), unclamped HDR `RGBA16F`, `R10G10B10A2_UNORM`, and full separate RGB/Alpha blending (all 15 factors, all 5 equations, `blendConstants`).
- **Shaders & textures:** NIR/TGSI fragment shader translator (`USEQ`/`USNE`/`USGE`/`USLT` uint uniform compares, draw-time NIR control-uniform specialization & loop unrolling, structured-CFG liveness + 61-reg SSA allocator, `DDX`/`DDY` derivatives, nested `IF`/`ELSE`, `discard`, `gl_FragCoord`, multi-UBO/SSBO loads) compiled in `< 0.1 ms` by the Blackhole Binary Shader JIT (up to 2,048 instructions, 256 KiB `cb_prog`); 2D / 2D-Array / 2D-Shadow textures up to **4096×4096** with full 12-level mipmaps (`TEX` implicit `dFdx`/`dFdy`, `TXL`, `TXB`, `SAMPLE_C` 2×2 PCF, Nearest/Linear/Trilinear), sRGB decode, `R8`/`RG8`/`A8`/`L8`/`LA8`/`I8`/`R10G10B10A2`/`R11G11B10F`/`RGBA16F`, and arbitrary swizzles.

### Measured Vulkan 1.4 & Texture throughput (1 × Blackhole p150a, 120 cores)

| Workload (1920 × 1080, zero compile stall) | 32T Mesa 26.3.0 `lavapipe` | **p150a offload (Binary JIT + TBDR + SW TMU)** | Speedup vs 32T CPU |
| --- | --- | --- | --- |
| `vk_offscreen` ALU: 8 / 16 / **32 layers** | 15.94 / 30.96 / **60.74 ms** | **8.57 / 8.45 / 11.83 ms** (`0` differing bytes) | **1.86× / 3.66× / 5.13×** |
| `vk_tex_test` 2K Linear textured: 16 / **32 layers** | 10.24 / **19.31 ms** | **9.76 / 11.02 ms** (max 1 LSB) | **1.05× / 1.75×** |
| Direct `ttr_tex_bench` 2K 16L opaque (Nearest / Linear) | — | **5.62 ms (13.71 Gpix/s) / 6.14 ms (10.18 Gpix/s)** | — |
| `ttr_wave1_test` & `ttr_wave2_test` + `vk_wave1/2a/2b` | — | **20/20 device tests PASS, 0 fallbacks** | bit-exact / ≤1–2 LSB |

**Conformance & multi-process sharing:** Khronos Vulkan CTS 1.4.7.1 (`scripts/cts_farm.py`) ran all 12 drawing groups (**168,980 cases** in 4.4 minutes on 8 chips) with no regressions over stock `lavapipe`. Multi-process chip sharing is supported via `TTR_DEVICE_POOL` (`scripts/test_pool.sh`) and the persistent device server `ttr_serverd` (`scripts/serverd.sh`, `scripts/test_serverd.sh`).

### OpenGL demos (recorded live on Blackhole p150a)

`glxgears` at **1920 × 1080**: **218–236 FPS** on Blackhole p150a vs **31 FPS** on stock softpipe (**7.5×**); at **800 × 800**: **521 FPS** vs **120 FPS** (**4.3×**).

![glxgears recorded side by side: stock softpipe on CPU (120 FPS) and Tensix fast path on Blackhole p150a (521 FPS) at 800x800](docs/images/glxgears_stock_vs_tensix.gif)

![GLSL fragment shaders rendered live on Blackhole p150a via Native Binary Shader JIT](docs/images/gl_fragment_shaders.gif)

![OpenGL test scene: stock softpipe, Blackhole p150a Tensix, and difference x16](docs/images/gl_scene_softpipe_vs_tensix.png)

## Track S: 3D Gaussian Splatting (Dedicated FP32 Dest Kernel)

`plugins/gaussian` provides full 3D Gaussian Splatting (EWA projection, spherical harmonics up to degree 3, PLY I/O, float CPU oracle) powered by a dedicated front-to-back **FP32 Dest SFPU kernel** (`plugins/gaussian/src/tensix/gs_tensix.cpp`, default `--backend tensix`) with 3-pass LSD radix sort, per-vector AABB masks, and sign-bit early transmittance termination.

| Scene (`1280 × 720`, excl. projection) | 32T CPU float oracle | **Blackhole p150a (FP32 Dest)** | Speedup vs 32T CPU | PSNR (max err) |
| --- | --- | --- | --- | --- |
| Trained roadway `.ply` (228k, SH0) | 209.2 ms | **12.4–13.7 ms** (73–80 FPS) | **15.3–16.9×** | **104.10 dB** (1 LSB) |
| Demo 200k (SH1) | 166.0 ms | **27.8 ms** (36 FPS) | **6.0×** | **103.52 dB** (1 LSB) |
| Demo 800k (SH1) | 748.5 ms | **115.5 ms** | **6.5×** | **99.76 dB** (1 LSB) |

![3D Gaussian Splatting: CPU float reference, Blackhole p150a FP32 Dest kernel (103.5 dB), and difference x16](docs/images/gaussians_reference_vs_tensix.png)

## Track I: Batched-camera rendering for Isaac Lab & Newton Warp

`libttraster_scene` (`plugins/isaaclab/`) renders one camera per RL environment in a single Tensix dispatch, outputting depth, shape IDs, albedo, per-pixel lit PBR RGB, and world normals matching Isaac Lab and Newton's Warp ray tracer.

![Cartpole simulated with MuJoCo Warp, rendered by Newton Warp (CPU) and libttraster (Tensix chip)](docs/images/cartpole_newton_vs_tensix.gif)

| Metric (1,024 × 96 × 96 batched cameras, 1 × p150a) | Value |
| --- | --- |
| Depth throughput (single-frame / double-buffered) | **23.2–24.5 ms (41.8–44.1k img/s)** / **~19 ms (~54k img/s)** |
| Per-pixel lit PBR + sRGB RGB (323k triangles) | **38.4 ms** (device ~4.5 ms) |
| Agreement vs Newton Warp ray tracer | **99.6%** shape ID, **1.7e-4** median depth rel. err, **0.05°** normal err, **49 dB** RGB PSNR |

An Isaac Lab `BaseRenderer` backend (`plugins/isaaclab/isaaclab_ttraster`) and Newton model bridge (`plugins/isaaclab/python/ttraster/newton_bridge.py`) are verified against Newton's tiled camera in `scripts/test_python.sh`.
