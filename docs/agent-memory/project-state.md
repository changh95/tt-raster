# Project state (as of 2026-11-19)

Plans: `docs/PLAN.md` (Phases 0-2, Tracks G / S / I, Phase P, 2026-11-19 requirements) and `docs/FULL_COVERAGE_PLAN.md` (strategy above it). Evidence `docs/FINDINGS.md`, numbers `docs/PERF.md`.

- **Phases 0-2 done:** Tensix renderer bit-identical to the CPU reference on one chip and across 1/2/4/8 chips (`scripts/test_device.sh`). Repo split: `core/`, `api/gl`, `api/vulkan`, `plugins/isaaclab`, `plugins/gaussian`.
- **Track G (OpenGL):** Mesa 26.3.0 softpipe patch + fast path (`api/gl`), GLSL fragment shaders through a TGSI → shader-ISA translator, SFPU interpreter and an optional shader compiler (`TTR_SHADER_COMPILE=1`, size-budgeted, falls back to the interpreter). glxgears 1080p 116-160 FPS; crossover with stock softpipe ~250k pixels.
- **GL 4.6 / Vulkan 1.4:** llvmpipe / lavapipe built with `scripts/build_mesa.sh --llvm`; Tensix offload hooks llvmpipe's setup (`api/gl/llvmpipe_tensix`, patch 0002), reports 4 subpixel bits. Vulkan CTS through the offload: drawing groups 168,980 cases, 36 expected failures (`scripts/cts_expected_failures.txt`), farm `scripts/cts_farm.py`. Device server `ttr_serverd` + `RemoteBackend`, device pool, shader pre-warm. Textures stay on the CPU (texture-unit gate measured).
- **Track I (Isaac Lab):** scene renderer, C API + Python, Newton bridge, async capture; vs Newton Warp: 99.6 % shape ids, depth 1.7e-4, PSNR 49 dB; ~19 ms/frame for 1,024 envs of 96x96 pipelined. Never run inside a live Isaac Lab (no GPU host then) — now possible on the RTX 5090 desktop.
- **Track S (3DGS):** `plugins/gaussian` done (EWA, SH ≤ 3, CPU oracle, splats through any backend, PLY); chip path PSNR 41-51 dB, 1.5-3.5x slower than 64 CPU threads. No trained .ply has been used yet.
- **Phase P:** not built — measured bottleneck is host / PCIe, not the device (`docs/PERF.md`); re-evaluate with x16 links.
- **Not built:** NIR front end, lazy depth, compute offload, bit-exact llvmpipe plane evaluation (the 4 CTS cases), textures in fragment shaders, derivatives, run-time loops; CTS nightly cron not installed.
