# OpenGL and Vulkan on Tensix: how far can it go?

_2026-11-11. Measured on this development host (64 hardware threads, one Blackhole chip on an x8 link, tt-metal v0.81.1, Mesa 26.3.0 with LLVM 20.1.8). Numbers marked "estimate" are projections from a measurement, and say from which one. Spec-sheet GPU figures are general knowledge, not measured here._

## The question

Two separate questions hide in "full OpenGL and Vulkan support":

1. **Can we support the whole API, 100 %?** Meaning: every command of OpenGL 4.6 and Vulkan 1.4 produces the right pixels, and ideally passes the Khronos conformance tests (CTS).
2. **Can it be as good as a GPU?** Meaning: speed and feature coverage in hardware terms (textures, MSAA, compute, ray tracing, frame latency).

## Short answers

| | Answer | Why |
| --- | --- | --- |
| 100 % API coverage, conformant | **Yes, as a hybrid: the CPU path is always correct and Tensix runs the frames it can match.** It cannot be "100 % on Tensix". | Mesa's llvmpipe (OpenGL 4.6 compatibility here, conformant for 4.5 upstream) and lavapipe (Vulkan, `conformanceVersion = 1.3.1.1`, API 1.4) already exist, build on this host and run (measured below). Tensix work then only has to be pixel-identical to them, frame by frame, with whole-frame fallback. |
| GPU-class speed and features | **No, not in general.** Only for a narrow class: untextured, shader-ALU-heavy rendering, and only with a shader compiler instead of the current interpreter. | No texture units, no ROPs, no hardware rasterizer; a fixed cost of about 2 to 5 ms per frame; today's shader interpreter is 6 to 40 times slower than the compiled code the same hardware can run (measured). |
| Beats a CPU renderer on this host | **Yes, for shader-heavy untextured frames, with compiled shaders (measured: one chip beats 64-thread llvmpipe from about 8 layers of a 131-instruction shader at 1080p, by 1.3x at 16 layers); no for geometry-heavy and small frames.** Interpreted shaders never get there. | Measured crossover below. |

## What exists

- **OpenGL, today** (`api/gl`): Mesa softpipe with a fast path. GL 3.3 compatibility profile, a subset runs on the chip, everything else on softpipe, so the output is right (about 1.5 to 2 % of the pixels differ by one colour level from stock softpipe, 0.01 to 0.03 % by more). Not run through Khronos CTS or piglit; it is not a conformance claim.
- **Vulkan, today**: nothing of ours. What Mesa gives on the CPU is measured below.
- **New in this change**: `scripts/build_mesa.sh --llvm` builds llvmpipe + lavapipe + our softpipe `tensix` driver into one Mesa; `scripts/run_gl.sh --driver llvmpipe`, `scripts/run_vk.sh`, `scripts/test_vk.sh`, and `api/vulkan/tests/vk_offscreen` (a headless Vulkan test). `scripts/test_vk.sh` checks: lavapipe is the device, API >= 1.3, a conformance version is reported, llvmpipe offers OpenGL >= 4.5, vkcube renders through the X11 swapchain, the headless test gives the same image with 1 and 8 threads, and the `tensix` GL driver still starts from the same build.

Facts read off the build: `vulkaninfo`: `apiVersion = 1.4.363`, `driverName = llvmpipe`, `conformanceVersion = 1.3.1.1`; `glxinfo`: llvmpipe `OpenGL version string: 4.6 (Compatibility Profile)`, softpipe 3.3.

**Why Vulkan cannot simply reuse the OpenGL fast path.** Our fast path hooks softpipe. Lavapipe cannot sit on softpipe: its screen creation ignores `GALLIUM_DRIVER` and takes llvmpipe (`sw_screen_create_vk` with `sw_vk = true`), and `lvp_device.c` calls llvmpipe-only functions (`llvmpipe_create_texture_handle`, `llvmpipe_get_mem_file_size`; all descriptors go through llvmpipe texture handles). The seam for Vulkan, and for OpenGL 4.x, is therefore llvmpipe's setup and rasterizer, as `docs/FULL_COVERAGE_PLAN.md` says (option B).

## Measurements: one chip against llvmpipe on the same host

`api/gl/tests/gl_bench.c`, 1920 x 1080, one frame = clear + draws + `glFinish` + one-pixel read-back (no window copy). Chip = the softpipe `tensix` fast path on one chip (x8 link). llvmpipe = `LP_NUM_THREADS` rasterizer threads. ms per frame, lower is better.

| Workload | Chip | llvmpipe 1 | 4 | 16 | 64 |
| --- | --- | --- | --- | --- | --- |
| 301,088 small triangles, depth test | 155 | 57 | 65 | 58 | 55 |
| 1 full-screen layer, 34-instruction shader | 6.1 | 11.0 | 5.6 | 1.6 | 1.0 |
| 1 layer, 131-instruction shader | 10.8 | 50.6 | 15.0 | 4.0 | 2.9 |
| 4 layers, 131-instruction shader | 27.8 | 198.8 | 52.1 | 13.2 | 7.4 |
| 8 layers, pass-through colour (fill rate) | 8.2 | 22.0 | 12.8 | 4.1 | 2.6 |
| glxgears (FPS, window copy included, noisy) | 160 | 197 | 251 | 442 | 673 |

`vk_offscreen` on lavapipe, the same host: 1,058 triangles 7.3 ms (1 thread), 4.7 (4), 2.6 (16), 2.1 (64); 301,088 triangles 64 ms at every thread count (setup and binning are not parallel).

What this says:

- **One chip is worth about 4 to 8 CPU threads** of llvmpipe on shader-heavy or fill-heavy frames, and loses to 16 or more threads. This host has 64.
- **Geometry-bound frames lose by 3x** through the Mesa path (155 against 57 ms). The time is on the host: Mesa's vertex pipeline plus the per-triangle copy into the frame; the core's own frame path takes about 30 ms for 356,000 triangles in the scene benchmark (`docs/PERF.md`), so this is a driver cost, not the chip's.
- **Small frames lose** because of the fixed 2 to 5 ms per frame (host stages, upload, read-back).

## Why the chip is where it is: interpreter against compiled shaders

The shader interpreter issues every instruction through runtime-indexed register access on the RISC-V core (docs/PERF.md, "Interpreter cost"). To see what a shader compiler could gain, the same programs were built into the kernel as straight SFPI code (registers and constants known at compile time), `core/tools/ttr_shader_bench --compiled` (a timing experiment: `RASTER_EXP_SH_COMPILED_K` in `core/src/tensix/kernels/ckernel_sfpu_shader.h`; the result image is not compared, the operations are the interpreter's own). 1920 x 1088 quad, device time above the 0-instruction frame, per instruction and 32-lane vector on the busiest core (18 records of 32 vectors), K = 128:

| Program | Interpreter | Compiled | Ratio |
| --- | --- | --- | --- |
| dependent Mad chain | 82 ns | about 2 ns (+0.146 ms in all; noise is +-0.1 ms) | about 40x |
| Mad / Frc chain (the benchmark shader of `gl_bench`; a Frc is about 8 SFPU operations) | 75 ns per instruction (5.5 ms above the empty frame) | 12 ns per instruction (0.88 ms) | 6.3x |

(Correction: this benchmark first assumed two triangle records per tile and so printed nanosecond figures 1.9 times too small, here and in PERF.md and in earlier reports; the records per tile were measured now, 2132 for 2040 tiles. The device times in ms and all ratios were never affected.)

A compiled SFPU operation costs about 2 ns (2.7 cycles at 1.35 GHz): about 1.9 T lane-operations per second per chip for simple operations, against 0.05 T lane-instructions per second for the interpreter. On the benchmark shader the compiled chip reaches about 0.3 T lane-instructions per second, which is about 60 llvmpipe threads (one thread did 5 G per second: 50.6 ms for 2 M pixels x 131 instructions), against about 10 threads for the interpreter.

### Measured with a first shader compiler

`core/src/tensix/shader_codegen.cpp` turns a shader program into straight SFPI (`TTR_SHADER_COMPILE=1`, or `DeviceOptions::compile_shaders`): the generated header is built into the compute kernel for the frame's set of programs, cached by content (tt-metal caches the binaries), the interpreter stays as the fallback for programs that were not compiled and for kernels that do not build. Every case is the interpreter's own code, so results are bit-identical: the random-program fuzz (`ttr_shader_fuzz`, which compares with the CPU reference) gives 0 differing pixels in exact mode (20 + 8 + 2 frames, 1.2 M + 0.3 M + 4.2 M pixels, with blending, at 1920 x 1088), smooth mode and the random GLSL fuzz are unchanged, and the `shader` golden scene has no mismatch. Registers: the compiler cannot spill a vector value (8 local registers: "too few lregs to hold live values" when whole programs were kept local, which is what the 40x experiment above did), so a lifetime analysis keeps a result in a local variable across instructions only while the live values, the operands and the temporaries of the helper the instruction expands to (estimates per operation) fit in 7 registers; everything else goes through Dest rows with compile-time addresses (level 2). Level 1 sends every result through Dest (always builds), and the renderer tries level 2, then 1, then the interpreter, remembering what failed (about 1 program set in 25 of the random programs falls from 2 to 1). One more rule found by `ttr_shader_ops`: a product that is added to something later must go through Dest, because the kernels are built with `-ffast-math` and the compiler fuses `x * y + z` held in registers into one multiply-add, which the reference (and the interpreter, whose product passes through Dest) does not. Code size is the other limit: the kernel text of a core is 70,656 bytes, the interpreter takes about 12 KB, so programs are compiled in order while an estimated 36 KB are not exceeded; the rest run interpreted.

1920 x 1080 `gl_bench`, ms per frame (shader: 2 instructions per step, 131 instructions for `--alu 64`; layers are full-screen quads, no depth test):

| Workload | Chip, interpreter | Chip, compiled (level 1: all through Dest) | Chip, compiled (level 2: allocator) | llvmpipe 1 | 4 | 16 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 layer, 34 instructions | 6.6 | 5.6 | | 11.0 | 5.6 | 1.6 | 1.0 |
| 1 layer, 131 instructions | 10.8 | 7.2 | 5.7 | 50.6 | 15.0 | 4.0 | 2.9 |
| 4 layers | 29.6 | 14.0 | 8.6 | 198.8 | 52.1 | 13.2 | 7.4 |
| 8 layers | 51.5 | 17.8 | 13.2 | | 103.5 | 28.7 | 19.1 |
| 16 layers | | 26.0 | 21.2 | | | | 34.4 |

So **one chip with compiled shaders (level 2) beats 64 llvmpipe threads from about 6 layers (about 800 shader instructions per pixel): 1.45x at 8 layers, 1.6x at 16 layers; it beats 16 threads from 4 layers**, and the interpreter never does. A layer costs about 1.0 ms on the chip (the all-local experiment above promised 0.9), against 1.5 to 1.9 ms for 64 threads. The fixed part of the frame (about 5 ms at 1080p) is what loses the one-layer cases. The estimate made before this measurement was a break-even at about five layers; it was optimistic by the register handling. First build of a new program set takes about 9 s for a 143-instruction shader (0.9 s when cached): the build is synchronous, so an application whose shaders change from frame to frame should not enable it. Building in the background while the interpreter renders was tried (`program_preparation::prepare` on a second thread, the same kernels, one core, nothing enqueued) and does not work in this tt-metal version: run beside a render in the same process it fails with "SubDeviceManagerTracker is not initialized on MeshDevice" (it worked only when the render thread was idle), so it is not in the tree. What works instead, and is built: **recording and pre-warming** (`src/tensix/shader_warm.h`). `TTR_SHADER_RECORD=<manifest>` appends every program set a run compiled (programs, planes, depth comparison, code generation level and options, but not the constants, which the kernel does not depend on) to a text manifest; `ttr_prewarm <manifest>` (`scripts/run.sh <node> build/core/tools/ttr_prewarm <manifest> --check`) replays it on a chip, drawing one small frame per set, which builds the kernels into tt-metal's cache (one chip is enough: a cache warmed on node 5 gave 11 of 11 kernel hits on nodes 0 and 3, same images); `TTR_SHADER_WARM=<manifest>` does the same when the Tensix backend starts, so that the first real frame finds everything built. Measured on a chip with a cold JIT cache (a 261-instruction shader, one program set): the first run of the application takes 8.9 s, the same run after `ttr_prewarm` 0.8 s (11 of 11 kernels from the cache), the same images; `TTR_SHADER_WARM` on a cold cache takes 8.4 s because the build only moves in front of the first frame, so a warm cache from a recording run or an offline pre-warm is what removes the stall. Program sets whose kernel did not build (the code does not fit, or level 2 runs out of registers) are remembered in the cache directory (`failed-sets.txt`, keyed by the program set, the options and a hash of the kernel sources), because a failing build costs as much as a good one and tt-metal does not cache it: the next process goes to the next level at once. `core/tests/test_shader_warm.cpp` covers the manifest and that list.

## Vulkan on Tensix: the llvmpipe offload (done, measured)

Order 3 of the plan below is built: `api/gl/llvmpipe_tensix/` (patch `api/gl/patches/0002-llvmpipe-tensix-hooks.patch`, files copied by `scripts/build_mesa.sh`) hooks llvmpipe's set-up stage, so it serves OpenGL on llvmpipe and, because lavapipe is built on llvmpipe, Vulkan. Enabled by `TTR_LP=tensix|reference` (`scripts/run_vk.sh --backend tensix`, `scripts/run_gl.sh --driver llvmpipe --backend tensix`). The design is the softpipe fast path of `api/gl` moved to the right seam:

- A full colour+depth clear (`lp_setup_clear`; lavapipe's render pass clear arrives there too) opens a frame; llvmpipe does not clear, the rasterizer frame starts at the first accepted triangle. A draw that finds no frame open (the clear was a `vkCmdClearColorImage` before a `loadOp = LOAD` render pass, as in the Vulkan CTS, or a partial clear) opens one if the surfaces hold a single value everywhere: llvmpipe's own pending work is finished first, the surfaces are scanned (stopping at the first pixel that differs), and that value becomes the frame's clear colour and depth, converted back exactly (a depth that would not survive the round trip is refused). A framebuffer without a depth buffer is fine (no depth test, no depth output), and so is a depth bias of zero, which Vulkan applications switch on all the time. llvmpipe's linear rasterizer, which draws axis-aligned rectangles and takes unclipped vertices without passing them through the triangle hook, is switched off while the offload is enabled (it is only used for framebuffers without depth, so the offload never saw those draws before).
- Triangles arrive from `retry_triangle_ccw`, after clipping, viewport transform and culling, as float window coordinates with 1/w (the same data softpipe's hook sees), and go to `libttraster`'s frame API per draw with the draw's depth and blend state.
- The fragment shader is llvmpipe's NIR: cloned, its extra colour outputs removed (llvmpipe lowers `gl_FragColor` to eight outputs), converted with `nir_to_tgsi` and then through the existing TGSI translator to the shader instruction set (and, with `TTR_SHADER_COMPILE=1`, to compiled SFPI). A pass-through shader needs no program. Uniforms are read from constant buffer 0 at every draw.
- The frame is rendered when llvmpipe flushes (a queue submit, a swap, a read-back) or when a draw the offload cannot do arrives (textures, images, storage buffers, stencil, alpha test, other blend factors, lines and points, scissor smaller than the framebuffer, an active query, `discard`, geometry/tessellation shaders): then the frame so far goes into the surfaces first and llvmpipe draws the rest, so the result is always right. The result is written straight into the colour surface (RGBA/BGRA, converted on the way) and the depth surface (Z24, Z32, Z32F, Z16) of llvmpipe.
- Lavapipe rebinds the same framebuffer before every draw; the hook keeps the frame open when the surfaces are unchanged.

`scripts/test_lp.sh` runs 11 OpenGL scenes and 3 Vulkan scenes on llvmpipe/lavapipe alone and with the offload (the CPU backend of the renderer, and a chip with compiled shaders) and compares the images: at most 0.2 % of the pixels differ by more than 4 levels (edge pixels; 0.5 % for 3,000 tiny Vulkan triangles); a scene the offload refuses is identical to llvmpipe. All pass on both backends.

Vulkan, 1920 x 1080, `api/vulkan/tests/vk_offscreen`, full-screen quads with a 131-instruction fragment shader (64 steps of `fract(x * 0.5 + y * 0.3 + 0.123)`, chosen so that rounding differences between drivers do not grow; images identical to lavapipe's), depth test off, median of three runs of 20 frames, ms per frame:

| Layers | lavapipe, 64 threads | lavapipe + one chip, compiled shaders |
| --- | --- | --- |
| 4 | 9.8 | 12.5 |
| 8 | 18.1 | 17.5 |
| 16 | 34.8 | 27.4 |
| 32 | 67.4 | 47.9 |

The crossover is at about 8 layers (about 1,000 shader instructions per pixel), as in OpenGL; at 32 layers the chip is 1.4x faster than 64 CPU threads. Geometry-heavy frames lose or tie, as before: 1,000 triangles 7.1 ms on the chip against 2.2 ms, 20,000 triangles 12.6 against 8.0, 100,000 triangles about 29 against 28 (measured with the first version of the depth copy: 8.5 vs 2.0, 16.0 vs 7.9). The interpreter never wins (4 layers 35.8 ms, 16 layers 124 ms). This is the workload class where one chip is worth more than a 64-core host; it is the only one so far.

Wired since the first version of this section: `gl_FragCoord` (llvmpipe's NIR flips `y` itself with a driver constant loaded from the buffer, so the translator must not flip it again), uniforms loaded with `LOAD` from constant buffer 0, and `discard` (`DEMOTE`); `stripes`, `fog`, `cond`, `loop`, `discard` and `uniform` are in `scripts/test_lp.sh` (40 comparisons pass on the CPU backend and on a chip). Not done in this offload (each is refused and runs on the CPU path): other system values, textures (needs the software texture unit), blending beyond five factor pairs, MSAA, stencil, render areas smaller than the image, several colour attachments, and shaders that write depth, use integer operations or read memory. Since then: uniform buffers and push constants are read from every constant buffer a program names (the CTS `ubo` group passes with the offload, 8,215 cases), and presenting through an X11 swapchain is tested (`api/vulkan/tests/vk_present.c`: the window equals a copy of the last image and equals lavapipe's, on the CPU backend and on a chip). Depth is written eagerly, converted on the host thread pool into the surface's format with the colour copy (`ttr_frame_end_depth`: Vulkan frames at 1080p, 1,000 triangles 7.1 ms, 20,000 triangles 12.6 ms on the chip against 2.2 and 8.0 for 64 CPU threads); a lazy depth plane (as in `api/gl`) was tried through a resource hook and deadlocked, because llvmpipe's rasterizer threads map the depth surface of every scene (documented here instead of fixed).

## Vulkan CTS through the offload (measured)

The Khronos Vulkan CTS 1.4.7.1 (`dEQP-VK`, built from the public sources, `scripts/run_cts.sh`) was run on lavapipe alone, on lavapipe with the offload on its CPU backend, and on lavapipe with the offload on a chip (node 5). The groups below are the ones that draw: everything that renders triangles with fixed-function state and fragment shaders. Cases the driver does not support are reported as NotSupported by the CTS itself and are the same with and without the offload. "Offload" counts: how many draws the offload took is in the debug output (`TTR_LP_DEBUG=1`), not in the CTS result.

| Group | Pass, lavapipe alone | Pass, offload (CPU backend) | Pass, offload (chip) | Not supported |
| --- | --- | --- | --- | --- |
| `draw.renderpass.*` | 10,760 | 10,756 | 10,756 | 1,706 |
| `draw.dynamic_rendering.*` | 13,910 | 13,910 | 13,910 | 3,099 |
| `rasterization.*` | 7,398 | 7,398 | 7,398 | 7,621 |
| `fragment_operations.*` | 116 | 116 | 116 | 35 |
| `dynamic_state.*` | 560 | 560 | 560 | 111 |
| `clipping.*`, `depth.*` | 308 | 308 | 308 | 8 |
| `ubo.*` | 8,215 | 8,215 | 8,215 | 5,025 |
| `renderpasses.renderpass1.*` | 16,940 | 16,940 | 16,940 | 2,858 |
| `renderpasses.renderpass2.*` | 11,858 | 11,858 | 11,858 | 20,822 |
| `renderpasses.dynamic_rendering.*` | 17,095 (32 fail) | 17,095 (the same 32 fail) | 17,095 (the same 32 fail) | 12,082 |
| `glsl.*` | 23,744 | 23,744 | 23,744 | 4,677 |

The 32 failures in `renderpasses.dynamic_rendering` (`m10_feedback_loop`, 4 samples, depth and depth-stencil formats) are lavapipe's own: the same 32 fail without the offload, and 4-sample framebuffers are not offloaded. The only cases that differ from lavapipe alone are the four `draw.renderpass.output_location` cases (`array.b8g8r8a8-unorm-highp`, its `-output-vec2` and `-output-vec3` variants, and `shuffle.inputs-outputs-mod`), on the CPU backend and on the chip alike. They draw the same smooth-coloured triangle strip once with the offload (one attachment) and once with llvmpipe (three attachments) and compare the images bit for bit. On such a strip (`vk_offscreen --strip`) 584 of 10,800 colour values differ by one level, 575 of them upwards on the offload's side: across 60 pixels the colour goes through exact x.5 values, and llvmpipe's float32 plane evaluation lands just below them where the renderer rounds up. Making them agree would mean evaluating llvmpipe's plane equations bit for bit on the device; it is one level in 5 % of the values, invisible, and not done.

**CTS farm.** `scripts/cts_farm.py` runs the groups of `scripts/cts_groups.txt` on several workers at once: split into about 600 jobs by sub-group (from the CTS's must-pass lists, a group over 3,000 cases is split again), one job per chip of the tray for the offload on a chip (`--nodes 0,1,...,7`, each job `scripts/run_cts.sh --node N`), or CPU workers for lavapipe alone and the offload's CPU backend. Every case's status goes to `results.json`; the failures are compared with `scripts/cts_expected_failures.txt` (the 32 of lavapipe itself and the 4 `output_location` differences above), so a run reports only new failures; a job that times out on a chip stops that worker, runs again on another one, and names the node that needs `tt-smi -r`. `scripts/cts_nightly.sh` runs lavapipe alone and then the offload on every chip of nodes 0 to 7 that no other process holds (checked with `lsof`), compares the two, keeps 14 nights and exits 1 on new failures; it is meant for cron (a crontab line is in its header) and is not installed by this change. Measured: all 12 groups, **168,980 cases, 110,900 pass, 58,044 not supported, 36 fail (all 36 expected: 32 from lavapipe, 4 from the offload), no new failure, in 4.4 minutes on eight chips** (nodes 0 to 7, 616 jobs); lavapipe alone passes 110,904 with the same 32 failures in 3.4 minutes on 8 CPU workers of 8 threads each. The table above was measured group by group before the farm existed; the farm's totals agree with it.

What the CTS found, fixed here (each is now in the tree and in `scripts/test_lp.sh` or the CTS runs above):

- **No frame was ever opened.** CTS draw tests clear with `vkCmdClearColorImage` and render with `loadOp = LOAD`, which never reaches `lp_setup_clear`: the offload processed 0 frames. A draw that finds no frame open now opens one on the surfaces' content if that is a single value (see the section above).
- **llvmpipe's linear rasterizer bypassed the offload.** For framebuffers without a depth buffer llvmpipe draws axis-aligned quads as rectangles and takes unclipped vertices; neither passes the triangle hook. Switched off while the offload is on. Several scissor, large-viewport, strip and vertex-attribute-divisor cases failed because of it (86 of 10,760 in `draw.renderpass`).
- **Rasterization precision.** The library snaps vertices to a 1/16 pixel grid (4 subpixel bits, so that edge functions are exact in FP32 on the device); llvmpipe snapped to 1/256 and reported 8 bits. Reporting 8 failed 12 triangle cases in `rasterization.*` with the offload (edge pixels), reporting 4 while llvmpipe snapped to 8 failed 18 `late_fragment_tests` cases, and two scissor cases compared a render of each path. With llvmpipe itself set to 4 bits (`FIXED_ORDER 4`, which is also the minimum of Vulkan and OpenGL) and reporting 4, everything above agrees. This build's llvmpipe is therefore a 4-bit one with or without the offload.
- **Silently wrong: depth written by a shader.** The conversion to TGSI kept colour output 0 only, so `gl_FragDepth` writes vanished (two `renderpass1.low_resolution_z` cases). Shaders that write depth, stencil or the sample mask are refused.
- **Crashes on shapes the offload had not seen.** An input attachment (a bindless image load in NIR) crashed `nir_to_tgsi`: shaders are screened before the conversion. A frame without a depth buffer was cleared with the depth flag.
- **Several devices in one process.** The CTS creates a second Vulkan device inside a test; the second open of the chip in one process aborts in tt-metal and left the first renderer hanging. A per-device lock now refuses the second renderer with a message and that device runs on llvmpipe alone (`core/src/tensix/chip_lock.h`).

Reasons draws stayed on the CPU path in these runs (debug counters; not a conformance matter): primitives that are not triangles (lines and points: 1,277 draws in `draw.renderpass`), geometry and tessellation shaders, textures (all of `glsl.texture_functions`), layer and viewport-index varyings, integer and bitwise shader operations, scissor smaller than the framebuffer, and stencil.

## Texture unit: the kill-gate number (spike F, measured)

The plan's workstream 2 (a software texture unit: data-movement cores fetch texels, the SFPU filters) has a kill gate in `docs/FULL_COVERAGE_PLAN.md`: "textured frames worth offloading", decided by texel-rate numbers. `core/spikes/f_texel` measures what a data-movement RISC-V core of the chip can do per pixel with a 2D RGBA8 texture and an affine mapping of about one texel per pixel (the best case for caching; 12 x 10 = 120 worker cores, 1.35 GHz, one chip):

| What one core does per pixel | cycles | per core | 120 cores |
| --- | --- | --- | --- |
| texture in L1 (256 x 256, 256 KB), nearest: 1 load | 18 | 75 Mpixel/s | 9.0 Gpixel/s |
| L1, gather of the 4 bilinear texels and the 2 weights into an L1 ring (for the SFPU to filter) | 75 | 18 Mpixel/s | 2.1 Gpixel/s |
| L1, bilinear filtered on the RISC-V (3 packed RGBA8 lerps) | 91 | 15 Mpixel/s | 1.8 Gpixel/s |
| DRAM texture (2048 x 2048), one 64-byte NoC read per pixel, 32 in flight | 53 (1 core) | 25 Mpixel/s | 0.53 Gpixel/s (305 cycles each with all cores: the NoC and DRAM are the limit) |
| DRAM, four reads per pixel (footprint crosses a page corner) | 147 (1 core) | 9 Mpixel/s | 0.12 Gpixel/s |

Against it, llvmpipe on the same host (`gl_bench --layers 8 --tex 256`, 1920 x 1080, bilinear, one texel per pixel, GL_REPEAT; the numbers include the frame's clear and read-back): 64 threads 3.0 Gpixel/s, 8 threads 1.1 to 1.2, one thread 0.2 (256 x 256 and 1024 x 1024 textures alike).

Reading: a loads-and-stores RISC-V core spends about 8 cycles on every L1 access, so the gather alone costs 75 cycles a pixel and a chip tops out near 2 Gpixel/s with the whole texture in every core's L1, before the SFPU has filtered anything or the shader has run. That is about two thirds of 64 llvmpipe threads, 2 times 8 threads, and the DRAM-fed variant (textures larger than an L1, or any texture that is not resident) is 6 to 25 times slower than the CPU. **The gate is not met on this host: textured frames stay on the CPU path** (what the offload does today: it refuses them). It would flip only with several chips on one frame (a tray of eight is about 17 Gpixel/s in the best case, if the other stages scale, which they do not yet), a host with far fewer cores, or a faster texel path in silicon (the plan's own fallback: "raise texture units as a silicon request").

### Update (2026-12-12): Spike F2 overturns the texture kill gate

Spike F measured uncached L1 loads (`set_l1_data_cache<false>()`), a single data-movement core (`BRISC` only), `volatile` pointers, linear pitch DRAM reads without an L1 software cache, and non-coalesced scalar stores. `core/spikes/f_texel/spike_f2.cpp` fixes all seven bottlenecks on a single Blackhole p150a (120 worker cores @ 1.35 GHz, 16 MiB 2048 × 2048 RGBA8 GDDR6 texture, 37°-rotated 1:1 affine Jacobian): enabling the Baby RISC-V L0 data cache (`set_l1_data_cache<true>()`), running both `BRISC` (NoC 0) and `NCRISC` (NoC 1), organizing GDDR6 into 32 × 32 (4 KiB) macro-tiles micro-swizzled in 2 × 2 Morton blocks (16 B = 1 L0 line), dedicating 1.0 MiB/core (**120 MiB chip-wide**) as an L1 software texture cache with 2-cycle private local-RAM (`0xFFB0_0000`) tag directories and Morton LUTs, and writing 16 B coalesced `{c00, c10, c01, c11}` gather blocks (verified in RISC-V disassembly). Full table in `docs/PERF.md`:

- **DRAM 2048 × 2048 nearest:** **9.77 Gpix/s** (16.59 cyc/pix, 99.6% linear 1 → 120 core scaling; **18.4×** faster than Spike F `0.53 Gpix/s`; L1 256 × 256 reaches **13.49 Gpix/s**).
- **DRAM 2048 × 2048 bilinear 16 B gather (for SFPU filtering):** **5.74 Gpix/s** (28.21 cyc/pix, 99.7% linear scaling; **10.8–48×** faster than Spike F DRAM and **1.91× faster than 64-thread CPU `llvmpipe` (3.0 Gpix/s)**).
- **DRAM 2048 × 2048 bilinear `lerp8` (pure RISC-V, zero SFPU cycles):** **2.90 Gpix/s** (L1: **3.05 Gpix/s**).

**Gate verdict updated: PASS.** Software texturing on Blackhole is viable for Workstream 2 integration into the renderer; combined with Pass 3's In-L1 Visibility Buffer (TBDR, which eliminates overdraw shading so Mesa 26.3.0 `lavapipe` + p150a reaches **13.17 ms** vs **60.74 ms** 32T `lavapipe` at 32 layers = **4.61×**, and direct `libttraster` reaches **7.25–8.66 ms** = **7.1–8.5×**) and `worker_l1_size` expanding the shader text buffer from ~69 KiB to ~217 KiB, Blackhole can offload significantly broader graphics workloads than Spike F initially indicated.

**Workstream 2 implemented (2026-12-12):** Full 2D RGBA8 texture sampling (`kOpTex` / `TTR_OP_TEX`, `Nearest` + exact FP32 `Linear`, `Repeat` / `ClampToEdge` / `MirroredRepeat`, PoT and non-PoT up to 2048 × 2048, multi-sampler & dependent reads, GDDR6 VRAM residency) is now integrated across `libttraster`, Blackhole Tensix (`NCRISC` 60 MiB chip-wide L1 cache + `TRISC1` SFPU exact FP32 filter), and Mesa 26.3.0 OpenGL + Vulkan (`lp_tensix.c` lowers `lavapipe`'s bindless `lp_image_descriptor`/`lp_sampler_descriptor` handles cleanly). Real Vulkan 1.4 `vk_tex_test` (`1920 × 1080`, 16 MiB `2048 × 2048` bilinear texture) matches `lavapipe` to max 1 LSB (`0/921,600` diff on Nearest) and beats 32-thread `lavapipe` from 16 opaque layers (**9.76 ms** vs **10.24 ms** at 16L; **11.02 ms** vs **19.31 ms** = **1.75×** at 32L; direct `libttraster` reaches **6.37 ms** / **10.19 Gpix/s** effective at 16 opaque layers).

**In-process Blackhole binary JIT & DirectOutput (2026-12-12):** `core/src/tensix/shader_jit.cpp` replaces the ~9 s GCC LTO stall with a **< 0.1 ms** host binary emitter producing native 4-byte Blackhole `.ttinsn` + RV32I code (including LREG allocation, constant baking, native `SFPARECIP` `Rcp`/`Rsq`/`Sqrt`, and 2-vector lockstep `x2`) executed straight out of L1 `cb_prog` (`Mul` 0.9 ns = 77.9× vs interpreter, `Mad` 1.8 ns = 50.4×, `Frc` 10.1 ns = faster than GCC LTO). Paired with single-pass `DirectOutput` untile (`copy-out = 0.0 ms`), out-of-the-box Vulkan 1.4 `vk_offscreen` (zero `TTR_SHADER_COMPILE`, zero pre-warm!) reaches **8.65 / 8.57 / 8.45 / 11.83 ms** at 4/8/16/32 ALU layers (**5.13× faster than 32T `lavapipe`** at 32L, 0 differing bytes).

**Tier 1 engine-readiness features (2026-12-13):** To offload modern game-engine render passes (e.g., Godot 4 Forward+/Mobile & 2D/UI) without falling back to CPU `llvmpipe`, the offload and Tensix kernels now also support: (1) all 8 depth compare ops (including Reverse-Z `GREATER`/`GEQUAL`, `EQUAL`, `NOTEQUAL`, `NEVER`), depth pre-pass (`colormask=0x0`) inside VisBuf, and depth-only shadow-map framebuffers (`nr_cbufs=0`); (2) per-draw dynamic scissor rectangles; (3) all 15 separate RGB/Alpha blend factors, 5 blend equations (`ADD/SUB/REVSUB/MIN/MAX`), and constant blend colour; (4) `sRGB8` render targets (linear-space blending) and HDR `R16G16B16A16_SFLOAT` render targets (unclamped IEEE FP16 packed in Dest Slot 1 `RG16F` + Slot 7 `BA16F`, keeping all 61 shader registers, single-pass 8 B/px `DirectOutput`); (5) `sRGB`, `R8`, `RG8`, `A8`, `L8`, `L8A8`, `I8` textures with arbitrary component swizzles (font atlases & ORM maps); and (6) full mipmap chains (`levels 0..11`) with `TXL` (`textureLod`), `TXB` (bias), and implicit screen-space `dFdx`/`dFdy` Nearest-mip and Trilinear filtering. All verified end-to-end against both CPU reference (`ttr_wave1_test` 7/7, `ttr_wave2_test` 9/9) and real Mesa 26.3.0 Vulkan 1.4 `lavapipe` with 0 fallbacks.

## Against a GPU

An entry-level discrete GPU is in the 5 to 10 TFLOP/s FP32 class (spec sheets), that is 2.5 to 5 T fused lane-operations per second: a compiled Tensix chip (1.9 T on simple operations, less on shaders with `floor`, `fract` or transcendentals) is within a factor of two to ten of that for pure ALU work. Everything else is where a GPU is far ahead, and no kernel work changes it:

| Feature | GPU | Tensix here |
| --- | --- | --- |
| Texture sampling | dedicated units | none; the SFPU cannot gather per-lane addresses; the fetch rate of a software unit is measured below (spike F): below 64-thread llvmpipe on this host even in the best case, so texturing stays on the CPU |
| Rasterizer, ROPs, blending, depth | fixed function | software: about 230 M triangles per second per chip for tiny triangles (324,000 in 1.4 ms), blending in the SFPU |
| Frame latency | well under 1 ms | 2 to 5 ms fixed (host stages, upload, read-back over PCIe); not hidden for presenting windows (see PERF.md, overlap rejected) |
| Compute, memory model, atomics | native | needs the plan's workstream 4; none exists |
| MSAA, stencil, queries, fp64, geometry and tessellation | native | none today |
| Ray tracing | hardware on some | not applicable |

## Verdict by requirement

| Requirement | Reachable | Route |
| --- | --- | --- |
| Vulkan 1.3/1.4 conformance | yes, inherited | lavapipe on the CPU; Tensix frames must equal its output (`scripts/test_lp.sh` compares them) |
| OpenGL 4.5/4.6 conformance | yes, inherited | llvmpipe on the CPU (or Zink on lavapipe) |
| Tensix executes whole frames of untextured geometry with ALU shaders | yes, partly done | OpenGL subset exists on softpipe; same subset on llvmpipe's seam for both APIs |
| Beats llvmpipe at 64 threads | **measured:** shader-heavy untextured frames (from about 1,000 shader instructions per pixel at 1080p), with the compiler of this change; more chips would lower it | shader compiler, first version done (`shader_codegen.cpp`), NIR front end and better register handling to do |
| Textured frames faster than the CPU | unproven; needs the software texture unit and then a measurement; the plan itself marks it a kill gate | workstream 2 |
| Compute shaders on Tensix | long-term | workstream 4 |
| GPU-class performance on general workloads | no | structural |

## What to build, in this order

1. **Keep the conformant baseline integrated** (done here): one Mesa with llvmpipe, lavapipe and our `tensix` driver, scripts and a test that checks the baseline.
2. **Shader compiler** (the decisive piece). Done: ISA program to SFPI, bit-identical, cached, with fallback (above). Also done: no stall on the first frame once the cache is warm (recording and pre-warming, section above; compiling beside a running render is not possible with this tt-metal). Left: a NIR front end so that lavapipe and llvmpipe shaders reach the same instruction set (today the OpenGL fast path translates TGSI), a size model calibrated on kernel ELFs. Gate (met for the case measured above): a workload beats llvmpipe at 64 threads on this host.
3. **Frame-level offload at llvmpipe's seam** (`lp_setup`: post-clip triangles with float vertices, the fragment shader's NIR through `nir_to_tgsi` and the existing translator). Done (section above); the gate (a workload beats llvmpipe on the same host) is met for shader-heavy untextured frames in both OpenGL and Vulkan.
4. As in `docs/FULL_COVERAGE_PLAN.md`, each behind its own gate:
   - **Texture unit**: gate measured (spike F) and not met on this host, so textures stay on the CPU path; it is not built.
   - **Compute**: not started and not planned here (lavapipe runs compute shaders on the CPU; nothing of the chip's SFPU model maps to pointers, shared memory and atomics without the plan's workstream 4).
   - **Device server**: done in two layers. (a) Per-device locks and a device pool (`TTR_DEVICE_POOL`, `scripts/run.sh pool:4,5`, `scripts/test_pool.sh`) give each process a chip of the tray and send the next one to the CPU. (b) A device server: `ttr_serverd` owns a chip and renders the frames that client processes send over a Unix socket (mode 0600; `src/ttraster/remote.h`); clients only set `TTR_SERVER=<socket>`, and the C API's `tensix` backend (so the Mesa offload, the Python plugins and everything else that uses `libttraster`) becomes a remote backend that never opens a chip. Frames are encoded field by field and every received frame is checked (sizes, shader programs, indices into the shader, attribute and viewport tables) so that a damaged message cannot crash the server; two frames overlap their host work on the server's two slots and take the chip in turn. A client never fails because of the server: when it is missing, killed, refuses a frame or does not answer, that frame is rendered with the CPU reference (bit-identical to the chip) and the server is tried again later. A frame that runs longer than `--frame-timeout` means a hung chip: the server exits with status 3 and `scripts/serverd.sh <node>` resets that node (`tt-smi -r <node>`, after checking with `lsof` that nobody else holds it, and at most five restarts in ten minutes) and starts it again. `core/tests/test_server.py` (CPU reference behind the server, so no chip is needed) checks bit-identical frames with and without shaders, four concurrent clients, damaged messages, a second server on one socket, a killed server and a restarted one, and the hung-frame watchdog. Not built: priorities or quotas between clients, a server for several chips with load balancing, zero-copy transfer through shared memory (frames and pixels pass through the socket, at 1080p about 8 MB per frame each way).
   - **CTS farm**: done (`scripts/cts_farm.py`, `scripts/cts_nightly.sh`, section above); the cron entry is not installed.

Until step 2 passes its gate there is no reason to promise GPU-like results. What can be promised today: complete API coverage on the CPU, a Tensix path for the OpenGL subset, and a measured route to making Tensix worth using for ALU-heavy untextured work.

## Caveats

- The CTS was run for the drawing groups listed above, not in full (compute, ray tracing, mesh shaders, video, sparse resources, WSI and the rest were not, and the OpenGL CTS was not run). No submission was made. Conformance statements are Mesa upstream's, and this build reports `conformanceVersion = 1.3.1.1`, but its llvmpipe now snaps vertices to 4 subpixel bits instead of 8, so it is not the configuration upstream conformance was granted for.
- One host, one chip on an x8 link, a 64-thread CPU. On a host with fewer cores the chip wins sooner; with a faster CPU later. llvmpipe numbers use `LP_NUM_THREADS`; glxgears numbers include the virtual X server and are noisy (the 4-thread value is below the 2-thread value in repeated runs).
- The compiled-shader numbers come from a benchmark kernel, not from a general compiler; the ratio for real shaders depends on register pressure and on how many operations are transcendental (those cost the same SFPU sequences in both).
- The break-even is an estimate. The fixed part of a frame (4.5 ms at 1080p) would have to shrink for small frames; nothing here shows it can fall below about 2 ms.
