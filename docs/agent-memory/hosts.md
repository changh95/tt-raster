# Hosts

- **Galaxy (2026-11-10 … 11-12, no longer used):** confined to one 8-chip tray of a shared machine (mostly x1 links). `scripts/run.sh` node numbers, the device pool, `cts_farm.py` and `serverd.sh` defaults encode that tray: make them per-host settings first (PLAN.md 2026-11-19 section).
- **Host A (RTX 5090 + one p150a, x16):** 1-chip paths, GPU speed comparison, live Isaac Lab. **Host B (QuietBox2, planned 4 chips):** 4-chip paths.
- **Environment to rebuild:** tt-metal v0.81.1 (shallow clone of the tag, sibling of the repo; `TT_METAL_HOME`), Mesa 26.3.0 checkout + builds (`scripts/build_mesa.sh`, `--llvm` needs glslang ≥ 12.2 and LLVM 20), Vulkan CTS 1.4.7.1 built by hand (`ninja deqp-vk`), Python venvs for Newton / Warp (Track I validation) and Mesa tests, Isaac Lab and Newton sources as references.
