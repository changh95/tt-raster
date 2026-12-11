# PERF

One row per measurement: what was measured, configuration, result with units, commit.

| What | Configuration | Result | Commit |
| --- | --- | --- | --- |
| tt-metal v0.81.1 Release build, programming examples, no Python bindings | 64-core host, clang-20 | 5 min 54 s wall | n/a (tt-metal checkout) |
| Device open time, `create_unit_mesh` | 1 chip, process starts with an idle chip | 0.12 to 0.13 s (4 processes opening 4 chips at once: 0.117, 0.123, 0.130, 0.130 s) | tools/probe_device.cpp |
| Device open time, 8-chip mesh | `MeshDevice::create`, shape 2x4, nodes 0-7 | 0.28 s | tools/probe_device.cpp |
| `metal_example_add_2_integers_in_riscv` wall time | chip 0, cold JIT cache (0/7 hits) | 3.4 s | n/a (tt-metal example) |
| `metal_example_eltwise_sfpu` wall time | chip 0, warm JIT cache (6/11 hits) | 1.2 s | n/a (tt-metal example) |
| AI clock under test | `TT_VISIBLE_DEVICES=0..7` mesh open | 1337 MHz settled (requested 1350), 800 MHz idle | n/a |
| Math-thread wall-clock tick rate | `read_wall_clock()` against host time, two runs of different length (launch overhead cancels) | 1348.8 and 1349.1 MHz in two runs, so one tick is one AI clock cycle (1350 MHz) | core/spikes/b_scalars |
| First-run time of a new kernel variant | JIT compile plus run, cold cache, one compute+two data-movement kernels | about 0.6 s | core/spikes/b_scalars |

### Spike B: runtime scalars into the SFPU

Workload: one 32x32 FP32 tile in Dest, per triangle `if (a*dx + b*dy + c >= 0) acc += d` over the touched SFPU vectors, 64 triangles per batch, K = 64 batches (4096 triangle-tile updates), one chip, cycles read on the math thread after `tensix_sync()`. Every variant matches an exact int64 reference bit for bit, including triangles whose `a*dx` reaches 16.2 million (just under 2^24).

Cycles per triangle-tile update, all 32 vectors touched, loop bound known at compile time or runtime as noted:

| Variant | Scalars come from | Order | Triangles per SFPU call | Cycles per triangle | Extra over baseline |
| --- | --- | --- | --- | --- | --- |
| const (baseline) | baked into the code | triangle-major | 64 | 588.3 (unrolled, first run) / 721.3 (runtime vector count) | n/a |
| A | L1 floats read by the math thread, issued as runtime immediates | triangle-major | 64 | 628.3 / 758.3 | +40.0 / +37.0 |
| A | same | triangle-major | 8 | 630.6 | +2.3 versus 64 per call, about 18 cycles per SFPU call |
| B | coefficient tile (each scalar replicated over the lanes) unpacked into Dest | triangle-major | 8 | 607.1 / 737.1 | +18.8 / +15.8 |
| C | programmable SFPU constant registers for a, b, c; d as immediate | triangle-major | 64 | 647.3 / 777.3 | +59.0 / +56.0 |
| A | L1 immediates | vector-major | 64 | 2059.8 / 2061.8 | 3.5x slower |
| B | coefficient tile | vector-major | 8 | 701.1 / 717.4 | about the same as the baseline |

Vector-count sweep, runtime loop bound, cycles per triangle-tile update, with a least-squares fit `cycles = fixed + per_vector * vectors`:

| Variant | 1 vector | 2 | 4 | 8 | 16 | 32 | Fixed per triangle | Per vector |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| const | 31.3 | 61.3 | 105.3 | 193.3 | 369.3 | 721.3 | 14.8 | 22.1 |
| A | 67.3 | 98.3 | 142.3 | 230.3 | 406.3 | 758.3 | 51.5 | 22.1 |
| B | 47.1 | 77.1 | 121.1 | 209.1 | 385.1 | 737.1 | 30.7 | 22.1 |
| C | 86.3 | 117.3 | 161.3 | 249.3 | 425.3 | 777.3 | 70.5 | 22.1 |

Derived scalar-delivery cost per triangle (4 scalars): A about 37 cycles (9 per scalar), B about 16 (4 per scalar, including the amortized unpack of one coefficient tile per 8 triangles), C about 56 (about 16 per programmable-constant write). Per-vector cost of the update step: 22.1 cycles with a runtime vector count, 18.4 cycles when the loop over all 32 vectors is unrolled at compile time.

### SFPU multiply-add issue rate (V6)

`x = x*a + b` on one vector, 8 steps per loop iteration, cycles per multiply-add from the slope between 1000 and 3000 iterations (loop and start-up overhead cancel). One chip, `core/spikes/b_scalars/mad_bench`.

| Independent chains | Cycles per multiply-add | Reading |
| --- | --- | --- |
| 1 (fully dependent) | 2.00 | multiply-add latency is 2 cycles |
| 2 | 1.06 | latency mostly hidden |
| 4 | 1.03 | issue throughput is one multiply-add per cycle |
| 8 | does not compile | "too few lregs to hold live values": 8 chains plus `a` and `b` exceed the SFPU register file |

### NoC multicast (Spike D)

One chip, sender core multicasts a 4 KB buffer. Latency = multicast of data plus flag, until every receiver's ack has arrived at the sender (round trip, includes ack serialization). Injection bandwidth = 256 back-to-back 4 KB multicasts completed at the sender (`noc_async_write_barrier`), 4 KB x 256 / time. Delivered bandwidth = injection x destinations. AI clock 1.35 GHz. `core/spikes/d_multicast`.

| Rectangle (sender outside unless noted) | Receivers | Latency (cycles) | Latency (ns) | Injection (GB/s) | Delivered (GB/s) |
| --- | --- | --- | --- | --- | --- |
| single receiver | 1 | 306 | 227 | 64.0 | 64.0 |
| top row | 11 | 927 | 687 | 18.6 | 204 |
| left column | 9 | 697 | 516 | 25.5 | 230 |
| interior block 6x4 | 24 | 1172 | 868 | 14.6 | 350 |
| right edge column | 10 | 1364 | 1010 | 12.5 | 125 |
| bottom row | 12 | 1357 | 1005 | 12.5 | 150 |
| all rows below the sender | 108 | 2298 | 1702 | 12.5 | 1350 |
| sender at far corner | 99 | 2397 | 1776 | 10.9 | 1078 |
| sender mid-grid, rectangle outside | 96 | 2276 | 1686 | 11.7 | 1120 |
| full grid, sender inside (loopback) | 119 | 2429 | 1799 | 12.5 | 1499 |
| full grid, sender mid-grid (loopback) | 119 | 2606 | 1930 | 10.9 | 1310 |

Reading: the sender's injection rate falls from 64 GB/s (one receiver) to 11 to 12 GB/s once a rectangle has about ten or more receivers, so one sender core delivers about 1.3 to 1.5 TB/s of aggregate multicast traffic to a full 12x10 grid. Latency grows with the receiver count (about 19 cycles per receiver in this test, which includes the acks being serialized at the sender), from 0.2 us to 1.9 us.

### Host to chip bandwidth (Spike E)

256 MiB DRAM buffer, 64 KiB pages, median of 3 repetitions, buffers verified bit for bit. `core/spikes/e_tray`, nodes 0-7 as a 2x4 mesh (and single chips for comparison). Write = host to chip DRAM, read = chip DRAM to host.

| Device (mesh coordinate, node) | Link | Write GB/s | Read GB/s |
| --- | --- | --- | --- |
| node 0, unit mesh | x1 | 3.22 | 3.20 |
| node 5, unit mesh | x8 | 19.82 | 13.37 |
| `[0,0]` node 4 (in the 8-chip mesh) | x1 | 3.22 | 3.20 |
| `[0,1]` node 5 | x8 | 13.46 | 15.92 |
| `[0,2]` node 6 | x1 | 3.23 | 3.20 |
| `[0,3]` node 7 | x1 | 3.23 | 3.20 |
| `[1,0]` node 0 | x1 | 3.23 | 3.20 |
| `[1,1]` node 1 | x1 | 3.23 | 3.20 |
| `[1,2]` node 2 | x1 | 3.23 | 3.20 |
| `[1,3]` node 3 | x1 | 3.23 | 3.20 |
| all 8 at once, aggregate | n/a | 25.99 (one replicated write) | 11.34 (non-blocking per-shard reads) |

### Chip to chip (Spike E, `bench_unicast`)

Fabric `FABRIC_2D` over nodes 0-7 (mesh 2x4). One sender core to one receiver core, DRAM source, DRAM or L1 destination as the tool does it, 4 KiB pages, 10 timed iterations of a captured trace of 64 enqueues; median per transfer. Fabric chip id `m:c` is the row-major mesh index (chip 0 = node 4 at `[0,0]`, chip 4 = node 0 at `[1,0]`).

| Pair | What it is | Size | p50 time | p50 GB/s |
| --- | --- | --- | --- | --- |
| 0 to 1 | horizontal neighbour | 4 KiB | 3.5 us | 1.16 |
| 0 to 1 | horizontal neighbour | 64 KiB | 9.2 us | 7.11 |
| 0 to 1 | horizontal neighbour | 1 MiB | 103 us | 10.20 |
| 0 to 1 | horizontal neighbour | 4 MiB | 401 us | 10.45 |
| 0 to 1 | horizontal neighbour | 16 MiB | 1594 us | 10.53 |
| 1 to 2 | horizontal neighbour | 4 MiB | 401 us | 10.46 |
| 0 to 3 | three hops along a row | 4 MiB | 401 us | 10.46 |
| 0 to 4 | vertical neighbour | 4 MiB | 284 us | 14.77 |
| 0 to 7 | diagonal: one vertical plus three horizontal hops | 4 MiB | 284 us | 14.78 |

## CPU reference (Phase 1)

One thread of the host CPU, Release build, 1920 x 1088, FP32 tile-relative evaluation as in docs/FINDINGS.md. The reference evaluates every pixel of every (tile, triangle) pair in a bin except Full tiles, so time follows the pair count and is not a performance target; it exists to be correct. `ttr_render all` prints these.

| Scene | Pieces | Tile pairs | Setup | Binning | Render |
| --- | --- | --- | --- | --- | --- |
| one_triangle | 1 | 526 | 0.0 ms | 0.0 ms | 34 ms |
| fan | 96 | 3,532 | 0.0 ms | 0.2 ms | 108 ms |
| grid | 4,080 | 15,135 | 0.3 ms | 0.4 ms | 247 ms |
| interpenetrating | 27 | 2,335 | 0.0 ms | 0.1 ms | 72 ms |
| fullscreen | 2 | 2,111 | 0.0 ms | 0.1 ms | 84 ms |
| tiny_10k | 8,176 | 8,681 | 0.7 ms | 0.3 ms | 80 ms |
| random_10k | 8,912 | 80,668 | 1.0 ms | 2.0 ms | 1,203 ms |

Host-side setup plus binning for 10,000 triangles is about 3 ms, so it will not be the bottleneck of the first Tensix frame. (The binning column was measured with the first implementation; see "Binning" below for what it takes now.)

## Tensix rasterizer (Phase 2)

All on node 0 unless stated, 1920 x 1088, all 120 worker cores, AI clock 1.35 GHz. "Device" is the host-measured time of enqueue, run and finish of one frame with the JIT cache warm (it includes the launch, about 0.3 ms for one core and 0.75 ms for 120). Minimum of 15 runs.

### Device time, v1 against now (three output planes, so both read back depth and id)

| Scene | v1 (commit 5d4fb63) | Now | Colour plane only |
| --- | --- | --- | --- |
| one_triangle | 0.93 ms | 0.93 ms | 0.72 ms |
| fan | 1.95 ms | 1.23 ms | 1.01 ms |
| grid | 1.88 ms | 1.08 ms | 0.92 ms |
| interpenetrating | 1.39 ms | 0.91 ms | 0.97 ms |
| fullscreen | 1.00 ms | 0.87 ms | 0.83 ms |
| tiny_10k | 1.52 ms | 0.93 ms | 0.76 ms |
| random_10k | 6.59 ms | 3.07 ms | 2.93 ms |

The floor (every tile cleared, quantized and packed, no triangles drawn, `RASTER_EXP_SKIP_TRIANGLES`) is 0.88 ms for 120 cores x 17 tiles, so the one-triangle row is almost all floor.

### Experiments on `random_10k` (busiest core draws 827 of 80,668 records; v1 6.70 ms at the start)

| Step | Device ms | Result |
| --- | --- | --- |
| v1: runtime vector index in the loop | 6.70 | baseline |
| Constant instruction words (`dst_reg++`, counter-relative addressing) | 5.18 | -23% |
| Flat-colour path, per-vector class skip (reject) and no edge tests for full vectors | 3.16 | -39% more, -53% in total |
| One SFPU call per page of records instead of per record | 3.03 | no gain; not kept |

Ablations of the final kernel (colour plane only, same scene):

| Variant | Device ms |
| --- | --- |
| final | 2.95 |
| no triangles drawn (floor) | 0.88 |
| no colour writes | 1.82 |
| every non-rejected vector treated as partial (all edge tests) | 3.49 |
| every non-rejected vector treated as full (no edge tests) | 2.38 |

From these: about 135 cycles per fully covered vector, about 220 per partial one, 54% of the triangle time in colour writes, and 3 edge tests are worth 83 cycles per vector. Vectors per record on this scene: 7.4 partial and 10.7 full.

### Colour layout (Phase 2.4): FP32 planes against packed RGBA8 per pixel (colour plane only, ms)

| Scene | Planes (default) | Packed |
| --- | --- | --- |
| one_triangle | 0.60 | 0.83 |
| fan | 0.88 | 0.86 |
| grid | 0.77 | 0.69 |
| interpenetrating | 0.72 | 0.66 |
| fullscreen | 0.62 | 0.58 |
| tiny_10k | 0.63 | 0.55 |
| random_10k | 2.66 | 2.78 |

### Frame time breakdown, one chip (colour plane only, median of 10 warm frames, ms)

Host setup and binning (CPU, one thread) are in the Phase 1 table (at most 3 ms). The rest, from the 1-chip rows of `ttr_multichip` (persistent host buffers, record encoding on 64 threads):

| Scene | Record build | Upload | Device | Read-back (8.4 MB over one x1 PCIe link) |
| --- | --- | --- | --- | --- |
| one_triangle | 4.4 | 2.6 | 0.78 | 3.7 |
| fan | 4.5 | 2.6 | 0.71 | 3.8 |
| grid | 4.4 | 2.6 | 0.83 | 3.9 |
| interpenetrating | 4.4 | 2.6 | 0.76 | 3.5 |
| fullscreen | 4.5 | 2.6 | 0.93 | 4.1 |
| tiny_10k | 4.3 | 2.7 | 0.79 | 3.9 |
| random_10k | 4.9 | 4.9 | 2.47 | 4.0 |

The device is the smallest part of a frame; before persistent buffers the same read-back took 7 ms and the record build 8 to 12 ms.

### Multi-chip (Phase 2.6): frame time and identity

Nodes 0 to 7 of one tray, chips opened together as independent unit meshes, colour plane only, median of 10 frames. "Frame" is the wall time of the whole frame: host partition and encode, upload, device, read-back, merge. Every cell was checked: the merged image is bit-identical to the 1-chip image and equals the reference except on the depth-ambiguous pixels (17 on `random_10k`, which agree with the single chip anyway).

| Scene | 1 chip | 2 chips | 4 chips | 8 chips |
| --- | --- | --- | --- | --- |
| one_triangle | 12.2 ms | 8.0 ms | 6.6 ms | 6.3 ms |
| fan | 12.2 ms | 8.0 ms | 7.1 ms | 6.2 ms |
| grid | 12.5 ms | 8.0 ms | 6.3 ms | 6.2 ms |
| interpenetrating | 12.3 ms | 8.0 ms | 6.8 ms | 6.5 ms |
| fullscreen | 12.4 ms | 7.9 ms | 6.4 ms | 7.5 ms |
| tiny_10k | 12.3 ms | 8.0 ms | 6.3 ms | 6.1 ms |
| random_10k | 16.5 ms | 10.2 ms | 7.6 ms | 7.3 ms |

Slowest chip's phases on `random_10k` (build, upload, device, read-back, ms): 1 chip 4.9 / 4.9 / 2.5 / 4.0; 2 chips 3.9 / 2.5 / 1.6 / 2.1; 4 chips 3.8 / 1.3 / 1.1 / 1.1; 8 chips 3.6 / 1.6 / 1.1 / 1.2. Records per chip with 8 chips: 10,059 to 10,107 (balanced within 0.5%), tiles 240 to 278.

Reading: device and read-back shrink with the chip count (read-back runs on eight independent PCIe links), but record encoding and the fixed device launch put a floor of about 6 ms on a frame, so beyond two or three chips only heavy scenes gain. Before persistent buffers and a shared framebuffer the 8-chip frame took 34 ms (page-fault contention, see FINDINGS).

## Tiled-camera rendering for Isaac Lab (Track I)

`plugins/isaaclab/validation/bench_scene.py`, 1,024 environments of 96 x 96, 316 triangles per environment (pole capsule 4 x 16), poses change every frame, median of 9 frames after a warm-up, outputs written into preallocated host arrays. Chips: one x8 chip (node 5), one x1 chip (node 0) or all eight of the tray. Seven of the eight chips have x1 PCIe links, so which chip is used matters (see below).

| Outputs | Passes | 1 chip, x8: frame | 1 chip, x8: images/s | 1 chip, x1: frame | 8 chips: frame |
| --- | --- | --- | --- | --- | --- |
| depth | 1 | 32.8 ms | 31,200 | 63.3 ms | 32.8 ms |
| rgb + depth | 1 | 39.2 ms | 26,100 | 78.7 ms | 38.3 ms |
| depth, shape, rgb, normals | 2 | 77.4 ms | 13,200 | 165.7 ms | 75.7 ms |

Breakdown of the depth frame (ms), slowest chip where several: vertex stage 3.3, setup 4.6, binning 1.5, record encoding 2.5, upload 3.0 (x1 chip: 14.0), device kernels 1.4, read-back 8.1 (transfer 4.9, untiling 3.2; x1 chip: 27.6 with 24.2 transfer), frame construction 2.6, output assembly 2.7. With eight chips: upload 2.4, device 0.9, read-back 8.1 (transfer 6.9), so the transfer of an eighth of the data per chip takes as long as the whole frame's transfer on the x8 chip. CPU reference backend, same scene, depth: 827 ms for 1,024 environments (256: 219 ms). History of the 1-chip (x8) depth frame: 126 ms (serial setup 25 ms, assembly 27 ms), 57 ms after parallelizing the host stages, 36.5 ms after reusing the frame's triangle storage (frame construction 20.6 ms to 2.4 ms), 32.8 ms after reusing setup and bin storage (setup 6.1 to 4.6 ms, binning 1.6 to 1.5 ms) and writing into preallocated output arrays (assembly 5.2 to 2.7 ms). Quality against Newton Warp is in FINDINGS.md.

### Pipelined frames and the host thread pool

Two changes after the table above. (1) `parallel_for` now runs on one persistent worker pool (`core/src/ttraster/parallel.h`) instead of creating and joining up to 64 `std::thread`s in every stage; the stages shrank (frame construction 2.5 to 0.8 ms, setup 4.6 to 2.0 ms) and a synchronous depth frame went from about 33 to 25 to 29 ms on the x8 chip. (2) `ttr_submit` / `ttr_collect` (`Scene.submit` / `Scene.collect` in Python) keep two frames in flight: poses are snapshotted at submit, each frame has its own storage slot (triangles, bins, record buffer, read-back buffer, framebuffer), and the chips serialize only their device section (buffers, upload, run, transfer) with a mutex, so the host stages of one frame overlap the device section of the other. Output is bit-identical to synchronous frames (`plugins/isaaclab/validation/test_pipeline.py`, CPU and Tensix backends); the price is one frame of latency.

1,024 environments, 96 x 96, depth, steady state over 80 frames, three runs each (`plugins/isaaclab/validation/bench_scene.py --pipeline`; the host carried other users' load during these runs, load average 35, so expect +-15 %):

| Chips | Synchronous | Pipelined (2 in flight) | Images/s pipelined | Latency submit to collect |
| --- | --- | --- | --- | --- |
| 1 (x8 link, node 5) | 25 to 29 ms | 19.6 to 20.1 ms | about 51,000 | 34 to 35 ms |
| 8 | 31 to 36 ms | 19.6 to 21.3 ms | about 50,000 | 33 to 39 ms |
| 1 (x1 link, node 0) | 55.7 ms | 43.8 ms | 23,400 | 81 ms |

Other outputs, one run: rgb + depth 35.2 to 25.2 ms (x8 chip), four outputs 62.5 to 51.9 ms; the multi-pass frames gain less because every pass already keeps the chip busy.

Where the pipelined frame goes (`TTR_TRACE=1` prints a timeline of stage boundaries per slot): one frame is about 38 ms long, a new one starts every 18 to 20 ms. The device section (create buffers, upload, run, transfer) is 10 to 12 ms of it and is mutually exclusive, so a single chip cannot go below that; the rest is host work (vertex 3.5, construction 3, setup 2, binning 3 before the change described under "Binning", 1.3 after, encode 2, untile 2, assemble 2 ms) that now runs concurrently with the other frame. With eight chips the device sections of different chips run in parallel, but the frame still takes as long as with one x8 chip, because the transfer problem described above (eight chips do not read back eight times faster) and the host stages remain.

Binning (`bin_triangles`, `core/src/ttraster/tile.cpp`). The loop kept its counters in the caller's `TileBins` and pushed into vectors reachable through the same reference, so the compiler reloaded and stored them for every (tile, triangle) pair; with local counters the single-thread loop on `random_10k` at 1920 x 1088 takes 0.35 to 0.41 ms instead of 1.35 ms (host-only, back to back on the same machine). Tile rows are independent (a bin belongs to exactly one row), so above 2,048 triangles and 16,384 candidate pairs the rows are binned as one band per row on the worker pool, each band walking the triangles in API order; a compact array of (first row, last row) per triangle keeps a band from touching the 330-byte `SetupTriangle` of triangles outside its row. The result is identical to the sequential loop (`core/tests/test_reuse.cpp` compares it with a plain loop on 17,000- and 13,000-triangle frames). Two things cost time on the way: per-band counters in one array shared cache lines between threads (2.4 ms instead of 1.2 ms for 36,000 triangles), and `getenv` in the inner loop of an experiment. On the Track I frame (1,024 x 96 x 96 depth, 323,584 triangles, 94,632 records, x8 chip, loaded machine) binning went from 2.7 to 3.7 ms with the sequential loop to 1.2 to 1.4 ms, and the synchronous frame from 27.0 to 24.3 to 25.8 ms. The pipelined frame did not get faster (21.4 to 21.7 ms per frame in two runs): the device section and the other host stages decide it, and the host stages share one worker pool. The gain does not grow with triangle count the way the core count suggests: at 143,000 `random_10k` triangles the banded and sequential loops both take about 5 ms, probably because the bands re-read the same large triangle structures from other cores' caches.

Empty tiles are no longer sent to the chip (`MultiChipRenderer`): a tile with no record shows only the clear values, so the host writes those (only when the tile does not hold them already) instead of encoding, drawing and reading back a blank tile. About a third of the tiles of this scene are sky. Measured afterwards, same scene (one run each, host load average about 20): x1 chip, depth, transfer 24.2 to 15.8 ms, synchronous 55.7 to 42.6 ms, pipelined 43.8 to 30.5 ms; x8 chip 24.4 ms synchronous and 19.1 ms pipelined; eight chips 23.4 ms synchronous and 17.7 ms pipelined (58,000 images/s); rgb + depth on the x8 chip 27.6 and 22.8 ms. Pixels are unchanged: the device acceptance run (every scene on 1, 2, 4 and 8 chips against the CPU reference) and the Newton comparisons pass.

A process-wide CPU census explains why the first version of the pipeline gained little: a synchronous frame burned 443 ms of CPU time (12 cores busy on average, 65 ms of it system time) before the pool, mostly in creating and joining threads; with the pool the frame is shorter but uses more cores while it runs (750 ms of CPU, 23 cores), so the host stages are now CPU-bound when two frames overlap.

### Per-pixel lighting of `rgb` (`ttr_set_lighting`)

1,024 environments, 96 x 96, 356,352 triangles (coarse tessellation), node 5, median of 10 frames after 4 warm-up frames, synchronous `Scene.render`:

| Output | Lighting | Frame | Device section | Encode | Upload |
| --- | --- | --- | --- | --- | --- |
| rgb | per-vertex (default) | 29.1 ms | 3.9 ms | 4.1 ms | 3.7 ms |
| rgb | per-pixel (40-instruction shader) | 84.6 ms | 47.3 ms | 10.4 ms | 6.2 ms |
| depth + rgb | per-vertex | 33.9 ms | 4.0 ms | 4.1 ms | 3.7 ms |
| depth + rgb | per-pixel | 90.9 ms | 47.2 ms | 10.4 ms | 5.8 ms |

The shader runs for every covered vector of every triangle (about 40 instructions at 45 to 85 ns, "Interpreter cost" below), and these triangles are a few pixels each, so the cost scales with triangle count and not with pixels. The image gain is small (`docs/FINDINGS.md`: interior pixels 49.4 to 50.8 dB against Newton, whole image 38.05 to 38.13 dB), so the option is off by default.

### Isaac Lab renderer: asynchronous rendering (`async_rendering`)

`TtRasterRendererCfg.async_rendering` uses the pipeline above the way Isaac Lab's delayed captures do (`OVRTXRendererCfg.async_rendering`, `BaseRenderer.prepare_capture`): `render()` submits the frame of the current step, collects the frame of the previous step and publishes it into the camera's buffers, so the chip renders while the physics step and the policy run, at the price of one step of latency in the camera observations (the first capture and the first after a reset wait for a fresh image; the pose, calibration and frame indices of the delivered image come with it in `camera.data.info[output]["capture"]`). `plugins/isaaclab/validation/bench_isaaclab_shim.py` (stand-ins for Isaac Lab, a real Newton model of 1,024 environments with coarse shape tessellation: 356,352 triangles per frame, 96 x 96, `distance_to_camera`, node 5 = x8 chip, median of 30 steps, a sleep stands in for physics and policy):

| Other work per step | Synchronous step | `render()` blocks | Asynchronous step | `render()` blocks |
| --- | --- | --- | --- | --- |
| 0 ms | 41.4 ms | 41.4 ms | 20.4 ms | 20.4 ms |
| 20 ms | 67.0 ms | 46.9 ms | 31.3 ms | 11.2 ms |
| 40 ms | 87.4 ms | 47.3 ms | 47.2 ms | 7.1 ms |

Without other work the step is the pipelined frame time (two frames in flight between `submit` and `collect`); with other work it is the larger of the work and one frame's latency (31 ms here), plus what `render()` still does on the calling thread (pose update, collect, copying the image into the output buffer). The synchronous shim costs 41 ms where the C API alone takes 25 to 30 ms in `docs/PERF.md` above because the Newton bridge recomputes instance poses and the output buffers are copied once more. With the default tessellation of the same model (3.2 million triangles per frame) a synchronous frame takes 135 ms and an asynchronous step with 20 ms of work 90 ms (one run).

## OpenGL: glxgears through Mesa (Track G)

`scripts/run_gl.sh 5 [--backend off] glxgears -geometry WxH`, Xvfb, Mesa 26.3.0 softpipe on this host's CPU (single-threaded, the stock driver) against the same Mesa with the Tensix fast path on the x8 chip (node 5), three 5-second windows each, host load average about 6:

| Window | Stock softpipe | Tensix fast path | Ratio |
| --- | --- | --- | --- |
| 300 x 300 | 571 FPS | 333 FPS | 0.58 |
| 400 x 400 | 384 FPS | 303 FPS | 0.79 |
| 500 x 500 | 273 FPS | 265 FPS | 0.97 |
| 700 x 700 | 153 FPS | 239 FPS | 1.6 |
| 1024 x 1024 | 79 FPS | 217 FPS | 2.8 |
| 1920 x 1080 | 31 FPS | 160 FPS | 5.1 |

(Median of the 5-second windows of a 16-second run each; `TTR_GL_MIN_PIXELS=0` so that small windows use the chip too. Before the copy changes described below the Tensix column read 310 / 173 / 126 FPS at 300 x 300, 1024 x 1024 and 1920 x 1080.)

Per-frame breakdown of the fast path at 1920 x 1080 (`TTR_GL_DEBUG=1`): 3.9 ms in the rasterizer call (setup 0.2, binning 0.2, record encoding 0.3, upload 0.6, device 0.8, read-back 0.8 of which 0.4 is the transfer, and 0.4 for the copy into Mesa's colour surface); the remaining 2.4 ms of the 6.3 ms frame are Mesa (vertex processing in the draw module) and the swap into the X server. At 300 x 300 the rasterizer takes 2.0 ms for 750 records of which about 1.7 ms is chip latency, which is why small windows do not gain. What helped: writing the colour surface directly as words instead of through softpipe's float tile cache (6 to 10 ms per 1080p frame to 0.75 ms), deferring the depth write (2.7 ms at 1080p) until something reads the depth buffer, and then (frame 8.6 to 6.3 ms, 116 to 160 FPS) three changes to the copies: (1) the frame is ended without its depth plane, so the chip's depth read-back and the host copy of 8 MB disappear from every frame; if something does read the depth buffer later (a depth `glReadPixels`, a draw after a swap without a clear, a partial clear), `ttr_frame_depth` renders the frame again for its depth plane, and a draw that falls back to softpipe in the middle of a frame still asks for depth with the frame, so it renders once; a program that reads the depth buffer every frame would render every frame twice, so after the first re-render frames end with their depth plane until four frames in a row did not use it (a random-frame run that reads the depth buffer of all 16 frames rendered 1 depth plane afterwards); (2) the rasterizer writes straight into Mesa's colour surface with its row pitch, converting R/B order and alpha on the way (`ttr_frame_end_ex`), which removes the scratch RGBA image and a second 8 MB pass; (3) the row copies run on the host thread pool (1.1 ms single-threaded for colour and depth, 0.4 ms for colour alone). Blending and per-draw state cost more on the device: a record with its own depth/blend state takes the kernel's general path (about 11.5 us per record on the `state` scene against 3.5 us for default-state records on `random_10k`; the scenes differ, so this is an upper bound for the extra work). Not done: overlapping frames with Mesa's work. It was considered and rejected for the default: the window system copies the colour surface to the display inside `glXSwapBuffers`, so a rendering still in flight at the swap can only be shown one frame late, and a program that draws one last frame and then waits would never see it. Zero-copy read-back is done for the Mesa path in the sense that the only host copy left is the one into Mesa's surface.

## Fragment shaders (G.6)

### Compiled shaders (`TTR_SHADER_COMPILE=1`, `core/src/tensix/shader_codegen.cpp`)

The interpreter below costs 60 to 115 cycles per instruction. Generated SFPI code (registers and constant indices known at compile time, bit-identical results) is 2 to 3 times faster per frame on the benchmark shader in this first version and up to 40 times on a Mad chain in the timing experiment (`ttr_shader_bench --compiled`). Measured against llvmpipe in `docs/EVALUATION_GL_VULKAN.md`: 1920 x 1080, 131-instruction shader, 1 / 4 / 8 / 16 full-screen layers: interpreter 10.8 / 29.6 / 51.5 ms, compiled 7.2 / 14.0 / 17.8 / 26.0 ms, llvmpipe at 64 threads 2.9 / 7.4 / 19.1 / 34.4 ms. A new program set builds in about 9 s (0.9 s from the cache).

### Interpreter cost (`core/tools/ttr_shader_bench`, node 5, 1920 x 1088, one full-screen quad, 120 cores, median of 20 warm runs)

The program is a chain of K instructions of one kind on one register; the device time rises linearly with K. Time per instruction and per pixel vector (32 lanes) on the busiest core (18 triangle-tile records of 32 vectors: 17 tiles, one on the quad's diagonal with two records; 2132 records for 2040 tiles). **Correction (2026-11-11):** this section first divided by two records per tile, which is wrong, so every nanosecond figure here was 1.9 times too small; the device times in ms never were. The table below is corrected, and the "before the change" column too.

| instruction | K = 32 | K = 128 | K = 128 before the change below | device ms at K = 32 / 128 |
| --- | --- | --- | --- | --- |
| Mad (3 operands) | 82 ns | 84 ns | 74 ns | 2.84 / 7.53 |
| Mul (2) | 66 | 64 | 76 | 2.80 / 6.32 |
| Slt (2) | 62 | 57 | 71 | 2.85 / 5.90 |
| Rcp (1) | 53 | 50 | 77 | 2.63 / 5.31 |
| Ex2 (1) | 70 | 65 | 91 | 2.90 / 6.43 |
| Sin (1) | 46 | 71 | 101 | 2.47 / 6.88 |

The first version fetched all three operands of every instruction (an unused operand reads register 0). Every case of the interpreter now fetches only the operands it uses: a fetch is a runtime-indexed load that the RISC-V core assembles and issues, so an instruction with one source saves two of them. One-source instructions got 25 to 35 % faster, two-source ones 10 to 15 %, Mad (three sources) is unchanged within the noise of the machine (+-10 % between runs; the Mad row above is from a run that was 10 % slower than another one of the same build, 77 / 79 ns).

About 45 to 85 ns (60 to 115 cycles) for an instruction, depending on its operand count: fetching and decoding the instruction word and its three operands on the RISC-V core, and issuing the SFPU operations through runtime-indexed `dst_reg`, cost far more than the arithmetic (the whole `sin` is no more expensive than a `mad`). A 1080p frame with a 32-instruction shader over the whole screen costs 2.5 ms on the device, a 128-instruction one 6 to 7 ms. The 1.0 ms at K = 0 is the fixed cost of a frame (clear, packed colour, read-back path). Decoding is the place to optimize (pre-decoded operand fields, superinstructions such as Mad with constant operands, dot products as one instruction).

Where the 75 to 85 ns go (Mad chain, K = 128, same benchmark with timing-experiment defines; the ns of these experiments were corrected by the same factor 1.9): reading the instruction words and looping without issuing anything costs about 17 ns; dropping the result store saves only about 6 ns; a chain of independent Mads (no result is read back through Dest) costs the same, so it is issue cost, not Dest read-after-write latency; with register operands only (no constant, which needs two `sfploadi` with a runtime immediate) it is 53 to 64 ns. The disassembly shows why: every operand access is a `dst_reg[...]` with a runtime index, which the compiler turns into building the SFPU instruction word on the RISC-V core (load the template from the stack, add the index, store it to the instruction buffer), about 6 to 8 RISC-V instructions and a store per access, and a constant is two of those plus a load. An interpreter on this core is therefore bound by pushing instructions, not by the SFPU; only compiling the shader to SFPI source (compile-time registers and addresses, values kept in LREGs across instructions) would remove it, at the price of a JIT build per shader set (tens of seconds, cached).

Load balancing by program length did not help: with a cost model for shader records (per pixel vector `a + b * instructions`, tried with a from 0 to 1.2 us and b 0.04 and 0.08 us, partial tiles 12 and 20 vectors) the `shader` scene at 1920 x 1088 took 2.55 to 3.4 ms on the device against 2.53 ms with the plain per-record weights of `plan_balanced` (and 4.76 ms with equal tile counts, `--mode grid`); the model was reverted. `ttr_device --mode balanced --plan-stats` shows the spread (records per core 32 / 54 / 92 minimum / median / maximum).

### Scene `shader` and OpenGL

The `shader` scene (background from `gl_FragCoord`, perspective checkerboard, Phong sphere, discard stripes, translucent layer; 6,524 records at 1920 x 1088): device 4.6 ms minimum, 5.1 ms median, whole `render()` 12.7 ms; the busiest core draws 257 records at 18 us each (a fixed-function record is 3.5 us).

The default test scene of a few large triangles with the per-pixel Phong shader (GLSL fragment shader of 44 translated instructions, `gl_scene --fs phong`) at 1024 x 1024 through Mesa: stock softpipe 73 ms per frame, one chip 9.7 ms per frame (differences of two runs of different length, so start-up cancels): 4.6 ms in the rasterizer call (device 2.2 ms, read-back 0.7 ms, 763 records), 0.3 ms writing the result into softpipe's buffers, the rest is Mesa's vertex stage and the `glReadPixels` of the test program.

## Gaussian splatting (`plugins/gaussian`, `docs/GAUSSIANS.md`)

Demo scene (flat Gaussians on a floor, a sphere and a torus), 1280 x 720, node 5 (x8 link), median of 3 frames after a warm-up, compiled shader. "CPU" is the float reference renderer on 64 threads (binning plus rasterization; projection, 9 to 33 ms, is the same for both and left out). Device time in brackets.

| Gaussians | CPU float reference | one chip, shader triangles | eight chips | PSNR against the float reference |
| --- | --- | --- | --- | --- |
| 50,000 | 70 ms | 94 ms (52) | not run | 51.0 dB |
| 200,000 | 148 ms | 353 ms (200) | 242 ms (111) | 47.0 dB |
| 800,000 | 600 ms | 1,419 ms (821) | 985 ms (439) | 41.4 dB |

The chip takes about 14 microseconds of one core per (triangle, tile) record for the 20-instruction splat program plus blending (a fixed-function record: 3.5 microseconds), and one core runs a tile's whole list, so eight chips give 1.6 to 1.9 times one chip. The interpreter takes 849 ms against 471 ms compiled for 100,000 synthetic Gaussians.

## Phase P (NoC multicast distribution): measured bottleneck, and why it was not built

Phase P of `docs/PLAN.md` replaces the per-core DRAM record lists with multicast from a sender core, and says to choose what to build "by the measured bottleneck". Where frame time goes, from the tables above and the Gaussian measurements:

| Workload | Host: record build / encode | Upload | Device | Read-back | What the device time is |
| --- | --- | --- | --- | --- | --- |
| Test scenes, one chip (above) | 4.4 to 4.9 ms | 2.6 to 4.9 ms | 0.7 to 2.5 ms | 3.7 to 4.1 ms (x1 link) | 0.3 to 0.75 ms of it is the launch |
| Isaac Lab cameras, depth frame (above) | encode 2.5 ms (plus vertex stage 3.3, setup 4.6, binning 1.5 on the host) | 3.0 ms | 1.4 ms | 8.1 ms (x8 link) | per-tile records and the per-pixel depth test |
| OpenGL / Vulkan, 1080p (`docs/EVALUATION_GL_VULKAN.md`) | the fixed part of a frame is about 4.5 to 5 ms in all (encode, upload, launch, read-back) | | about 1 ms per full-screen layer of a 131-instruction compiled shader | | the per-instruction cost of the shader: about 13 ns per instruction and pixel vector |
| Gaussian splatting, 200,000 Gaussians, 1280 x 720 | 42 ms frame build, 61 ms encode | 21 ms | 200 ms | 0.7 ms | 14 microseconds of one core per record for the splat program and the blend |

In the geometry-bound cases the device is the smallest part of the frame (a floor of about 6 ms from encoding and the launch), and multicast changes only how records reach the cores inside the device column; it would not touch the host encoding, the upload or the read-back. In the shader-bound cases the device column is the arithmetic, which distribution does not change either. The one place where it could help is the host encoding and the upload for scenes whose triangles cover many tiles (Gaussians: 1.67 million records for 379,000 triangles, so a triangle-level stream would be about 4 times smaller, at the price of every core doing the bounding-box walk on its RISC-V core). Spike D showed that the mechanism works (one sender delivers about 1.3 to 1.5 TB/s to a 12 x 10 grid) but nothing measured here is limited by record distribution, so Phase P was not started; the next measurement that would change this is a scene whose host encoding exceeds its device time by a factor of several and whose triangles are large, and the Gaussian frames above are the closest (encoding 61 ms against a device time of 200 ms).

## Host A: RTX 5090 vs Blackhole p150a (R1, 2026-12-11)

Desktop host: 16-core / 32-thread x86_64 CPU, NVIDIA GeForce RTX 5090 (170 SMs, SM 12.0, CUDA 13.0, Vulkan 1.4.312), one Blackhole p150a (11 × 10 = 110 worker cores, firmware `19.15.0`, PCIe Gen5 x8 — x16-capable card in a bifurcated x8/x8 slot). Spike E (256 MiB host ↔ p150a DRAM): **9.33 GB/s write, 8.58 GB/s read**.

### Core 1080p test scenes (1920 × 1088, colour plane, median of warm frames)

Both sides run the exact same scenes, setup, binning and tile-relative FP32 rasterizer contract and pass pixel-for-pixel checks against the CPU reference and golden PNGs (`ttr_cuda_bench` on RTX 5090 with pinned host buffers vs `ttr_multichip --chips 1` on p150a; ms).

| Scene | RTX 5090: setup+bin / encode / upload / device / readback | RTX 5090 frame (total) | p150a: encode / upload / device / readback | p150a frame (excl. setup+bin) | Ratio (total / device) |
| --- | --- | --- | --- | --- | --- |
| `one_triangle` | 0.02 / 0.04 / 0.02 / 0.013 / 0.42 | 0.51 (0.52) ms | 0.04 / 0.51 / 0.46 / 0.37 | 1.45 ms | 2.8× / 35× |
| `fan` | 0.09 / 0.05 / 0.03 / 0.038 / 0.30 | 0.43 (0.52) ms | 0.13 / 1.24 / 0.49 / 1.03 | 3.26 ms | 6.4× / 13× |
| `grid` | 0.66 / 0.11 / 0.09 / 0.042 / 0.30 | 0.58 (1.25) ms | 0.38 / 1.07 / 0.81 / 2.20 | 4.62 ms | 4.2× / 19× |
| `interpenetrating` | 0.04 / 0.04 / 0.02 / 0.021 / 0.30 | 0.39 (0.43) ms | 0.07 / 0.80 / 0.49 / 1.05 | 2.83 ms | 6.7× / 23× |
| `fullscreen` | 0.03 / 0.05 / 0.02 / 0.027 / 0.30 | 0.43 (0.46) ms | 0.07 / 0.95 / 0.58 / 1.16 | 3.29 ms | 7.2× / 21× |
| `coplanar_lequal` | 0.02 / 0.03 / 0.01 / 0.014 / 0.30 | 0.37 (0.39) ms | 0.07 / 0.47 / 0.51 / 0.68 | 1.46 ms | 3.8× / 36× |
| `perspective` | 0.08 / 0.08 / 0.04 / 0.027 / 0.57 | 0.74 (0.84) ms | 0.08 / 0.47 / 0.79 / 1.34 | 2.93 ms | 3.6× / 29× |
| `state` | 0.08 / 0.05 / 0.04 / 0.047 / 0.30 | 0.45 (0.54) ms | 0.14 / 0.64 / 0.88 / 1.60 | 3.39 ms | 6.4× / 19× |
| `shader` | 0.20 / 0.08 / 0.07 / 0.331 / 0.30 | 0.80 (1.00) ms | 0.14 / 0.98 / 2.72 / 2.14 | 5.12 ms | 5.3× / 8.2× |
| `tiny_10k` | 0.55 / 0.10 / 0.05 / 0.026 / 0.30 | 0.50 (1.06) ms | 0.32 / 1.64 / 0.64 / 1.25 | 4.68 ms | 4.9× / 25× |
| `random_10k` | 0.85 / 0.36 / 0.40 / 0.124 / 0.30 | 1.19 (2.19) ms | 1.54 / 1.81 / 2.69 / 1.71 | 8.48 ms | 4.3× / 22× |

Notice the dramatic improvement of p150a on Host A compared to the earlier Galaxy 1-chip (x1) table (`1.45–8.48 ms` vs `12.2–16.5 ms`): faster host single-thread IPC cuts encoding (`0.04–1.54 ms` vs `4.3–4.9 ms`), and Gen5 x8 halves transfer times (`0.37–2.20 ms` vs `3.5–4.9 ms`). On RTX 5090, pinned 8.36 MB readback takes `0.30 ms` (~27.9 GB/s over Gen5 x8), making PCIe readback the largest single component of light CUDA frames.

### Vulkan (`api/vulkan/tests/vk_offscreen`, 1920 × 1080, including D2H readback to host)

Same geometry grids and 64-step `fract` ALU shader (`alu.frag`, ~131–134 instructions). `vk_offscreen` runs on NVIDIA's Vulkan driver (RTX 5090) and on system lavapipe (32 threads, LLVM 15.0.7); the identical geometry and ALU shader run on p150a through `libttraster` with `TTR_SHADER_COMPILE=1` (`api/vulkan/tests/bench_vk_ttr.py`; ALU images are bit-identical to lavapipe (`max 0`) and within 1 LSB of RTX 5090).

| Workload (1920 × 1080) | RTX 5090 (NVIDIA Vulkan) | lavapipe (32T CPU) | p150a (1 chip, compiled): frame (setup+bin / enc+up / device / rb+copy) | p150a vs 32T lavapipe |
| --- | --- | --- | --- | --- |
| 1,058 triangles | 0.36 ms | 2.48 ms | 5.34 ms (0.3 / 1.2 / 0.7 / 2.1) | 0.46× |
| 20,000 triangles | 0.58 ms | 6.65 ms | 7.98 ms (1.0 / 1.5 / 1.1 / 1.7) | 0.83× |
| 100,352 triangles | 0.99 ms | 19.10 ms | 18.33 ms (5.6 / 4.2 / 2.1 / 2.9) | 1.04× |
| 301,088 triangles | 1.79 ms | 46.02 ms | 43.66 ms (16.8 / 11.9 / 4.1 / 3.2) | 1.05× |
| 4 layers, 131-instr ALU | 0.42 ms | 10.51 ms | 8.12 ms (0.1 / 1.4 / 4.5 / 1.8) | 1.29× |
| 8 layers, 131-instr ALU | 0.50 ms | 16.62 ms | 13.79 ms (0.2 / 1.7 / 8.6 / 3.1) | 1.21× |
| 16 layers, 131-instr ALU | 0.79 ms | 31.43 ms | 22.11 ms (0.4 / 2.7 / 16.4 / 4.1) | 1.42× |
| 32 layers, 131-instr ALU | 0.86 ms | 61.89 ms | 39.64 ms (0.8 / 3.6 / 32.3 / 2.6) | 1.56× |

On this 32-thread desktop CPU, one p150a with compiled shaders beats lavapipe starting at **4 ALU layers** (vs ~8 layers against the 64-thread Galaxy host) and reaches **1.56× faster** at 32 layers; NVIDIA's hardware Vulkan pipeline on RTX 5090 remains 14–46× faster across all cases.

### Track I: batched cameras (1,024 environments of 96 × 96, cartpole scene)

Newton's Warp ray tracer on RTX 5090 CUDA (`plugins/isaaclab/validation/bench_newton_cuda.py`, Warp 1.19.0, Newton 1.8.0) vs `libttraster` on p150a (`plugins/isaaclab/validation/bench_scene.py`, 323,584 triangles, 94,690 records). For RTX 5090, both GPU-resident (policy on CUDA) and pinned D2H readback to host are shown.

| Outputs | RTX 5090 (Newton Warp CUDA): upload / refit+rt / pinned rb | RTX 5090 GPU-resident (with pinned rb) | p150a (`libttraster`): host / upload / device / readback+asm | p150a sync (pipelined) |
| --- | --- | --- | --- | --- |
| `depth` (37.7 MB) | 0.14 / 0.56 / 1.36 ms | 0.70 ms (2.06 ms) | 12.6 / 2.9 / 1.5 / 12.6 ms | 34.6 ms (37.3 ms) |
| `rgb + depth` (75.5 MB) | 0.14 / 0.60 / 3.22 ms | 0.74 ms (3.96 ms) | 12.0 / 5.4 / 2.0 / 19.5 ms | 44.7 ms (46.9 ms) |
| `depth, shape, rgb, normal` (226 MB) | 0.15 / 0.94 / 8.48 ms | 1.10 ms (9.57 ms) | 22.1 / 3.5 / 2.1 / 39.4 ms (2 passes) | 104.3 ms |

(Note: on 32 CPU threads, pipelining two `libttraster` frames in flight does not improve steady-state frame time because the host stages saturate the worker pool concurrently; on 64 threads it reduced depth from 27 to 19 ms. Pinned readback on RTX 5090 runs at ~27 GB/s; naive pageable `.numpy()` readback took 21.4 / 41.9 / 127.9 ms.)

### Track S: 3D Gaussian Splatting (1280 × 720, real trained `.ply` and demo scenes)

Full GPU forward pass (`plugins/gaussian/tools/ttr_gsplat_cuda.cu`, EWA + SH + 16 × 16 tile radix sort + shared-memory front-to-back blend + pinned D2H readback) vs `plugins/gaussian` float CPU reference (32 threads) and p150a (1 chip, compiled shader). The trained `.ply` scene is a real-world roadway tile with 228,089 Gaussians (SH degree 0, 227,796 visible splats).

| Scene (1280 × 720) | RTX 5090 CUDA: proj / sort / raster / rb → total | CPU float ref (32T): proj + bin + raster | p150a (compiled): proj + host / upload / device / rb → total | PSNR vs CPU ref (CUDA / p150a) |
| --- | --- | --- | --- | --- |
| Trained roadway `.ply` (228k, SH0) | 0.03 / 0.21 / 0.31 / 0.14 → **0.70 ms** (1,425 FPS) | 10.9 + 21.1 + 188.1 = **220.1 ms** | 10.0 + 111.0 / 24.4 / 52.7 / 0.7 → **214.2 ms** (204.2 excl. proj) | 88.5 dB / 56.4 dB |
| Demo 200k (SH1) | 0.03 / 0.29 / 0.43 / 0.13 → **0.89 ms** (1,127 FPS) | 8.0 + 42.8 + 105.7 = **156.5 ms** | 9.5 + 151.8 / 23.3 / 159.2 / 0.9 → **349.8 ms** (340.3 excl. proj) | 98.1 dB / 51.1 dB |
| Demo 800k (SH1) | 0.08 / 0.86 / 1.59 / 0.17 → **2.74 ms** (366 FPS) | 35.3 + 273.1 + 475.4 = **783.8 ms** | 40.7 + 750.1 / 107.4 / 631.2 / 0.9 → **1,554.5 ms** (1,513.8 excl. proj) | 95.2 dB / 41.4 dB |

On the 32-thread desktop host, p150a edges out the 32-thread CPU float reference on the real trained `.ply` scene (204.2 ms vs 209.2 ms excl. projection, 56.40 dB PSNR, max 5 levels), while RTX 5090 CUDA is ~300–550× faster (0.70–2.74 ms, 88–98 dB PSNR).

### Phase P (NoC multicast) re-evaluation on Host A

With Gen5 x8 (9.3 GB/s write, 8.6 GB/s read) and a fast desktop host, the earlier x1 PCIe bottleneck disappeared on 1080p frames (`random_10k` dropped from 16.5 ms to 8.48 ms, then 7.55 ms after the optimizations below). Even so, the Phase P decision is unchanged:
- **Core 1080p (`random_10k`)**: encode 1.54 ms, upload 1.81 ms, device 2.69 ms, readback 1.71 ms — roughly balanced across all four stages; multicast only alters intra-device distribution.
- **Track I (`1024 × 96 × 96` depth)**: device is only 1.5 ms out of 27.3 ms (host vertex/setup/encode/assemble and readback dominate).
- **Vulkan ALU (32 layers)**: device is 32.3 ms out of 40.3 ms, entirely SFPU arithmetic bound.
- **Track S (3DGS)**: dominated by host record construction + SFPU per-splat arithmetic; float Dest accumulation and device-side projection would help far more than multicast.

### Host A optimization pass 1 (2026-12-11): persistent buffers, cached workloads, pipelined NoC, zero-alloc scene

Four low-risk optimizations implemented and verified bit-identical across all 17 host tests, `ttr_device` crops/grid/strict, `ttr_shader_ops`, `test_python.sh` and `test_serverd.sh`:
1. Persistent `MeshBuffer`s (`in_buf_`, `out_buf_`) with `ShardDataTransfer` region writes/reads and cached all-cores `MeshWorkload`s (zero per-frame DRAM alloc, `CreateProgram`, `CreateKernel` or binary re-dispatch; idle cores exit immediately on `n_blocks == 0`).
2. Removed the intermediate `Finish(cq)` stalls between upload, workload launch and blocking read-back (`DeviceOptions::sync_stages` / `TTR_TIMING_BARRIERS=1` preserves per-stage timing when needed).
3. Pipelined DRAM reads (2-page batches on 4-page `cb_tri` in `reader.cpp`) and multi-plane DRAM writes (one barrier per tile block in `writer.cpp`).
4. Track I (`plugins/isaaclab/src/scene/scene.cpp`): stack-allocated polygon clipping + thread-local vertex scratch (zero per-triangle heap allocations), and skipped `kPlaneId` when `!(mask & kShape)` (halving depth-only read-back from 75.4 MB to 37.7 MB).

| Workload (Host A, 1 × p150a) | Before | After | Speedup |
| --- | --- | --- | --- |
| Core 1080p `one_triangle` (`ttr_multichip`) | 1.45 ms | **0.72 ms** | **2.01×** |
| Core 1080p `coplanar_lequal` | 1.46 ms | **0.78 ms** | **1.87×** |
| Core 1080p `grid` (4,080 tris) | 4.62 ms | **2.49 ms** | **1.86×** |
| Core 1080p `perspective` | 2.93 ms | **1.63 ms** | **1.80×** |
| Core 1080p `interpenetrating` | 2.83 ms | **1.58 ms** | **1.79×** |
| Core 1080p `tiny_10k` | 4.68 ms | **2.96 ms** | **1.58×** |
| Core 1080p `random_10k` | 8.48 ms | **7.55 ms** | **1.12×** |
| Direct `libttraster` 1080p 20k / 100k tris (`bench_vk_ttr.py`) | 7.98 / 18.33 ms | **5.16 / 14.99 ms** | **1.55× / 1.22×** |
| Mesa 26.3.0 `lavapipe` + p150a offload 1080p: 1k tris / 4 / 8 / 16 / 32 ALU layers | 8.86 / 14.02 / 20.02 / 30.44 / 52.31 ms | **7.24 / 12.54 / 17.71 / 29.61 / 51.74 ms** (vs Mesa 26.3.0 32T lavapipe alone: 2.43 / 8.60 / 15.94 / 30.96 / 60.74 ms) | up to **1.22×** |
| Track I 1,024 × 96 × 96 `depth` | 34.6 ms (29,608 img/s) | **27.3 ms** (37,555 img/s) | **1.27×** |
| Track I 1,024 × 96 × 96 `rgb + depth` | 44.7 ms (22,887 img/s) | **35.5 ms** (28,885 img/s) | **1.26×** |
| Track S trained roadway `.ply` (228k, 1280 × 720, excl. proj) | 204.2 ms | **196.3 ms** | **1.04×** |

### Dedicated FP32 Dest 3DGS kernel (`plugins/gaussian/src/tensix`, 2026-12-11)

Replaced the two-triangle + RGBA8 fragment-shader 3DGS path (`--backend tensix-tri`) with a dedicated front-to-back FP32 Dest SFPU kernel (`TensixGsRenderer`, default for `--backend tensix`): 64-byte splat records (64/page), 3-pass 11-bit LSD radix sort, parallel row-band tile binning with exact 32-bit per-vector AABB submasks, LPT greedy load balancing across chips × worker cores, FP32 R/G/B/T accumulation in Dest with sign-bit (`-T`) early termination (`next_T < 1e-4`), and background blend + opaque RGBA8 pack at tile finalize.

Host A, 1 × p150a (110 worker cores, Gen5 x8), 1280 × 720, median of warm frames (excluding projection, which is identical across all CPU/p150a backends):

| Scene (1280 × 720) | 32T CPU float ref (bin + raster) | p150a shader-triangle (`tensix-tri`) | p150a dedicated FP32 (`tensix`) | Speedup (vs old p150a / vs 32T CPU) | PSNR & max err (old → new) |
| --- | --- | --- | --- | --- | --- |
| Trained roadway `.ply` (228k, SH0) | 209.2 ms (21.1 + 188.1) | 196.3 ms | **12.4–13.7 ms** (73–80 FPS; dev 3.2 ms) | **14.3–15.8× / 15.3–16.9×** | 56.40 dB (5) → **104.10 dB (1)** |
| Demo 200k (SH1) | 148.5 ms (42.8 + 105.7) | 340.3 ms | **27.2–28.1 ms** (36–37 FPS; dev 12.0 ms) | **12.1–12.5× / 5.3–5.5×** | 51.09 dB (15) → **102.13 dB (1)** |
| Demo 800k (SH1) | 748.5 ms (273.1 + 475.4) | 1,513.8 ms | **115.5 ms** (dev 48.3 ms) | **13.1× / 6.5×** | 41.40 dB (28) → **99.76 dB (1)** |
| Synthetic 20k (SH3, `test_gaussian.py`) | — | 50.88 dB | **98.75 dB** | — | 50.88 dB → **98.75 dB** |

Breakdown with `TTR_TIMING_BARRIERS=1`: trained roadway `.ply` 13.9 ms (sort 2.0, bin 2.1, encode 1.3, upload 2.5, device 3.2, readback 0.4 ms); demo 200k 27.2 ms (sort 2.1, bin 4.5, encode 2.4, upload 4.8, device 12.0, readback 0.3 ms); demo 800k 115.5 ms (sort 7.2, bin 24.3, encode 13.7, upload 13.9, device 48.3, readback 0.5 ms). One p150a now outperforms the 32-thread desktop CPU by **5.5–16.9×** on 3DGS with near-exact FP32 accuracy (99–104 dB PSNR, max 1 LSB).

### Host A optimization pass 2 (2026-12-11): 120-core ETH dispatch, triangle-major SFPU rasterizer, shader compiler + `sh_floor_any`/`sh_frc_any`, `lp_tensix` & Track I host pipeline

All verified bit-identical across the full 1-chip acceptance suite (`scripts/test.sh` 17/17, `scripts/test_device.sh`, `scripts/test_python.sh`, `scripts/test_serverd.sh`, `scripts/test_pool.sh`, `ttr_shader_ops`, `ttr_shader_fuzz --compiled`, and Mesa 26.3.0 `vk_offscreen` pixel diff):
1. **120-core ETH dispatch (`multichip.cpp`, `gs_tensix.cpp`, `probe_device.cpp`):** `DispatchCoreType::ETH` moves fast dispatch onto idle Ethernet cores on standalone single-chip hosts (`GetNumAvailableDevices() == 1`, override via `TTR_DISPATCH_CORE=eth|worker`), unlocking all **12 × 10 = 120 worker cores** on p150a (+9.1% compute cores vs 11 × 10 = 110). (`experimental::PinnedMemory` was checked via `GetMemoryPinningParameters` and requires `IOMMU: enabled`, so it is unavailable on Host A.)
2. **Triangle-major channel-pass SFPU rasterizer (`ckernel_sfpu_raster.h`):** when `kSlotId` is not requested as an output plane (`!(RASTER_PLANE_MASK & 4)`), slot 7 holds the per-vector edge/depth pass flag and `math::clear_dst_reg_addr()` (`TTI_SETRWC`) resets `dst_reg` between edge, depth, and colour passes, keeping every plane's 3 scalars hoisted in SFPU LREGs across all touched vectors (eliminating per-vector runtime `SFPLOADI` reloads, plus constant-channel fast path and skipping unused `kSlotId`/colour clears).
3. **SFPU shader compiler + `sh_floor_any`/`sh_frc_any` (`shader_codegen.cpp`, `ckernel_sfpu_shader.h`):** replaced `sh_floor_any` with a 3-LREG `setsgn` + `8388608.0f` + `exexp` + `copysgn` implementation (0.00 ULP error across all `ttr_shader_ops` `Frc`/`Flr` tests) plus a dedicated `sh_frc_any`, eliminated redundant `= 0.0f` initializers for non-compare ops, hoisted multi-use shader constants into SFPU LREGs (and non-volatile `const float`s otherwise), freed the `z` LREG across `sh_dispatch`, and skipped dead `z`/`wv`/`kSlotId` work.
4. **Mesa `lp_tensix` (`api/gl/llvmpipe_tensix/lp_tensix.c`):** skip device depth read-back when no draw in the frame writes depth (filling clear depth directly if uninitialized), and disable perspective reciprocal when all vertices in a batch share equal `rhw` (orthographic/2D quads).
5. **Host setup, binning/encoding, thread pool & Track I (`setup.cpp`, `tile.cpp`, `tensix_renderer.cpp`, `parallel.cpp`, `scene.cpp`):** stack-allocated `clip_polygon_stack`, skipped wasted `fit_plane` calls on flat/shaded/perspective triangles, precomputed plane basis `inv_det`, O(1) bbox/edge `classify_vectors`, plane-mask-aware `encode_record`, chunked single-credit `parallel_for`, precomputed `R_ic` 3×3 matrices + cached `ray_scale` LUT + row `memcpy` + skipped unused normals/shading in `scene.cpp`.

| Workload (Host A, 1 × p150a) | Host A baseline | Pass 1 | Pass 2 (now) | Total speedup |
| --- | --- | --- | --- | --- |
| Core 1080p `one_triangle` (`ttr_multichip`) | 1.45 ms | 0.72 ms | **0.64–0.78 ms** | **1.9–2.3×** |
| Core 1080p `fan` | 3.26 ms | — | **1.22 ms** | **2.67×** |
| Core 1080p `interpenetrating` / `state` / `tiny_10k` | 2.83 / 3.39 / 4.68 ms | 1.58 / — / 2.96 ms | **1.51 / 1.69 / 2.66 ms** | **1.87× / 2.01× / 1.76×** |
| Core 1080p `random_10k` (frame / device) | 8.48 ms (dev 2.69 ms) | 7.55 ms | **5.84–6.03 ms (dev 1.60 ms)** | **1.45× frame / 1.68× dev** |
| Direct `libttraster` 1080p: 1k / 20k / 100k tris (`bench_vk_ttr.py`) | 5.34 / 7.98 / 18.33 ms | — / 5.16 / 14.99 ms | **2.87 / 5.40 / 13.89 ms** | **1.86× / 1.48× / 1.32×** |
| Direct `libttraster` 1080p ALU (compiled L2): 4 / 8 / 16 / 32 layers | 8.12 / 13.79 / 22.11 / 39.64 ms | — | **6.09 / 9.92 / 16.28 / 27.61 ms** (2.24× vs 32T lavapipe) | **1.33–1.44×** |
| Mesa 26.3.0 `lavapipe` + p150a 1080p ALU: 4 / 8 / 16 / 32 layers | 14.02 / 20.02 / 30.44 / 52.31 ms | 12.54 / 17.71 / 29.61 / 51.74 ms | **12.56 / 15.05 / 22.96 / 38.59–40.65 ms** (beats 32T Mesa 26.3.0 lavapipe from 8 layers, 1.5–1.57× at 32L) | **1.12–1.36×** |
| Track I 1,024 × 96 × 96 `depth` | 34.6 ms (29,608 img/s) | 27.3 ms (37,555 img/s) | **23.2–24.5 ms** (41,832–44,077 img/s) | **1.41–1.49×** |
| Track I 1,024 × 96 × 96 `rgb + depth` | 44.7 ms (22,887 img/s) | 35.5 ms (28,885 img/s) | **33.3 ms** (30,786 img/s) | **1.34×** |
| Track I 1,024 × 96 × 96 `depth, shape, rgb, normal` | 104.3 ms | — | **95.8 ms** | **1.09×** |
| Track S 3DGS trained roadway `.ply` (228k, 1280 × 720, excl. proj) | 204.2 ms (56.4 dB) | 196.3 ms | **12.4–13.7 ms** (104.10 dB; 15–17× vs 32T CPU) | **14.9–16.5×** |

### Host A optimization pass 3 (2026-12-12): In-L1 Visibility Buffer (TBDR), 2-vector lockstep shaders, `worker_l1_size` expansion & Spike F2 software texture unit

All renderer changes verified bit-identical across the full 1-chip acceptance suite (`scripts/test.sh` 17/17, `scripts/test_device.sh`, `scripts/test_python.sh`, `scripts/test_serverd.sh`, `scripts/test_pool.sh`, and Mesa 26.3.0 `vk_offscreen` pixel diff: `max_err=0, diff_bytes=0/921600`):
1. **In-L1 Visibility Buffer (Hybrid TBDR) (`raster_layout.h`, `ckernel_sfpu_shader.h`, `compute.cpp`, `tensix_renderer.cpp`):** for opaque shaded frames, leading non-blended, non-`Kill` records (up to `kVisMaxRecords = 1024` spanning `kVisMaxPages = 32` / 128 KiB L1 scratch in `c_2`, metadata in `c_3`) execute in two passes per tile: Pass 1 (`raster_vis_shader`) resolves only edges and depth, writing `-float(r + 1)` into `kSlotId` (Dest slot 7); after `ckernel::tensix_sync()`, TRISC1 scans `kSlotId` directly via Blackhole Dest MMIO (`0xFFBD8000`) to build exact per-record 32-bit surviving vector masks; Pass 2 shades only surviving records on only surviving vectors (with `depth_write = 0`), followed seamlessly by Pass 3 forward shading for any trailing transparent or discard records.
2. **2-vector lockstep compiled shaders (`shader_codegen.cpp`, `ckernel_sfpu_shader.h`):** compiles paired `sh_prog_i_x2` variants (64 pixels in lockstep using split Dest scratch `kPairRegStride = 31` + interleaved `sh_frc_any_x2`/`sh_floor_any_x2`) to hide 2-cycle SFPU latency and halve loop/immediate overhead on non-culled shaded work (such as alpha-blended layers or single-layer passes).
3. **`worker_l1_size` kernel config buffer expansion (`multichip.cpp`, `ttr_device.cpp`, `ttr_shader_fuzz.cpp`, `ttr_shader_ops.cpp`, `shader_codegen.h`):** passes `worker_l1_size = 1280 * 1024` when opening the mesh, expanding Blackhole's L1 kernel config buffer from ~69 KiB to ~217 KiB (3.1× shader text capacity; `CodegenOptions::max_code_bytes` raised from 36 KiB to 64 KiB).

| Workload (Host A, 1 × p150a, 120 cores) | Host A baseline | Pass 2 | Pass 3 (now) | Speedup vs baseline (vs 32T CPU) |
| --- | --- | --- | --- | --- |
| Direct `libttraster` 1080p ALU (compiled L2, 134 instr): 4 layers | 8.12 ms | 6.09 ms | **4.89–5.96 ms** (168–204 FPS) | **1.36–1.66×** (1.8–2.1× vs 32T lavapipe) |
| Direct `libttraster` 1080p ALU: 8 layers | 13.79 ms | 9.92 ms | **5.76–6.46 ms** (155–174 FPS) | **2.13–2.39×** (2.6–2.9× vs 32T lavapipe) |
| Direct `libttraster` 1080p ALU: 16 layers | 22.11 ms | 16.28 ms | **5.48–6.91 ms** (145–182 FPS) | **3.20–4.03×** (4.5–5.7× vs 32T lavapipe) |
| Direct `libttraster` 1080p ALU: 32 layers (dev kernel) | 39.64 ms (dev 32.3 ms) | 27.61 ms | **7.25–8.66 ms** (dev **1.8 ms**; 116–138 FPS) | **4.58–5.47× frame / 17.9× dev** (**7.1–8.5× vs 32T lavapipe** `61.89 ms`) |
| Direct `libttraster` 1080p ALU: 32 layers alpha-blended (no VisBuf, pure 2-vec lockstep) | 39.64 ms opaque (dev 32.3 ms) | — | **31.03 ms** (dev **23.4 ms** with blending ON) | **1.38× dev** even with blending enabled |
| Mesa 26.3.0 `lavapipe` + p150a 1080p ALU: 4 / 8 / 16 / 32 layers | 14.02 / 20.02 / 30.44 / 52.31 ms | 12.56 / 15.05 / 22.96 / 38.59 ms | **10.03 / 9.67 / 11.05 / 13.17 ms** (76–103 FPS) | **1.40–3.97×** (**4.61× vs 32T Mesa 26.3.0 lavapipe** `60.74 ms` at 32L) |
| Core 1080p `shader` scene (`ttr_multichip`) | 5.12 ms | 4.63 ms | **3.74 ms** (`0/0` mismatch) | **1.37×** |
| Track I 1,024 × 96 × 96 per-pixel lit `rgb` (40-instr PBR+sRGB shader, 323,584 tris) | 84.6 ms (dev 47.3 ms) | — | **38.4 ms** (dev **~4.5 ms**) | **2.20× frame / ~10× dev** |

### Spike F2: redesigned Blackhole software texture unit (`core/spikes/f_texel/spike_f2.cpp`)

Overturns the earlier Spike F texture kill-gate result by enabling the Baby RISC-V L0 data cache (`set_l1_data_cache<true>()`), using non-volatile texture pointers, pairing both data-movement cores (`BRISC` on NoC 0 + `NCRISC` on NoC 1), storing 2048 × 2048 RGBA8 (16 MiB) GDDR6 textures as 32 × 32 (4 KiB) macro-tiles micro-swizzled in 2 × 2 Morton blocks (16 B = 1 L0 line), caching 1.0 MiB/core in L1 (**120 MiB chip-wide**) with 2-cycle private local-RAM (`0xFFB0_0000`) tag directories and Morton LUTs, and emitting 16 B coalesced `{c00, c10, c01, c11}` gather stores (verified in RISC-V ELF disassembly). Measured on Host A (1 × p150a, 120 cores @ 1.35 GHz, 37°-rotated 1:1 affine UV Jacobian):

| Configuration (`spike_f2`) | Cores | Cycles / pixel | Per core (Mpix/s) | Chip total (Gpix/s) | Misses / core | vs Spike F |
| --- | --- | --- | --- | --- | --- | --- |
| L1 256 × 256 nearest (dual DM, L0 + Morton) | 120 | 12.01 | 112.4 | **13.49** | 0 | 1.50× |
| L1 256 × 256 bilinear `lerp8` (pure RISC-V, 0 SFPU) | 120 | 53.17 | 25.4 | **3.05** | 0 | 1.69× |
| L1 256 × 256 bilinear gather 16 B (for SFPU) | 120 | 30.56 | 44.2 | **5.30** | 0 | 2.52× |
| DRAM 2K nearest (1 core, 1 MiB L1 cache) | 1 | 16.53 | 81.7 | 0.08 | 1,086 | — |
| DRAM 2K bilinear gather 16 B (1 core, 1 MiB L1) | 1 | 28.13 | 48.0 | 0.05 | 1,088 | — |
| **DRAM 2K nearest (all cores, 120 MiB L1 cache)** | 120 | 16.59 | 81.4 | **9.77** | 1,028 | **18.4×** (99.6% scaling) |
| **DRAM 2K bilinear `lerp8` (all cores, 120 MiB L1)** | 120 | 55.80 | 24.2 | **2.90** | 1,053 | **5.5–24×** |
| **DRAM 2K bilinear gather 16 B (all cores, 120 MiB L1)** | 120 | 28.21 | 47.9 | **5.74** | 1,053 | **10.8–48×** (**1.91× vs 64T `llvmpipe`** `3.0 Gpix/s`) |

### End-to-End Software Texture Unit (Workstream 2, 2026-12-12)

Integrated the Spike F2 software texture engine end-to-end into `libttraster` (`kOpTex` / `TTR_OP_TEX`, `ttr_frame_texture` with zero-copy `TTR_TEX_BORROW` + parallel 32-thread content hash & GDDR6 VRAM caching), Blackhole Tensix kernels (`writer.cpp` NCRISC 512 KiB/core = 60 MiB chip-wide L1 software texture cache with L0 data cache + 32 × 32 / 2 × 2 Morton GDDR6 macro-tiles + 16 B coalesced gather; `ckernel_sfpu_shader.h` SFPU UV wrap/coord generation + lossless `no_swizzle=1` Dest MMIO bijection + TRISC1 L0-cached scatter + exact FP32 bilinear filtering; compatible with both interpreter, compiled shaders, and In-L1 Visibility Buffer TBDR), and Mesa 26.3.0 OpenGL + Vulkan (`sp_tensix_shader.c` TGSI `TEX`/`TXL`/`TXB`/`SAMPLE`, `lp_tensix.c` classic Gallium samplers + Vulkan `lavapipe` bindless `lp_image_descriptor`/`lp_sampler_descriptor` NIR lowering).

**Correctness (`ttr_tex_bench` + `vk_tex_test`):**
- `ttr_tex_bench` (14/14 PASS vs CPU reference, compiled & interpreted, non-PoT `173 × 99`, all wrap modes `Repeat`/`ClampToEdge`/`MirroredRepeat`, corner bit patterns `0x00000000`, `0x7FFFFFFF`, `0x80000000`, `0xFFFFFFFF`, dependent 2-texture read + VisBuf + alpha blend): **0 differing pixels** on Nearest, **max 1 LSB** on exact FP32 Bilinear.
- Real Vulkan 1.4 `vk_tex_test` (`VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` + `sampler2D`, `640 × 480`, `256 × 256` RGBA8 texture) vs Mesa 26.3.0 `lavapipe`: **0/921,600 differing bytes** on 4-layer Nearest (`repeat`/`clamp`/`mirror`) and **max 1 LSB (`0` bytes > 1)** across all 6 Linear (`repeat`/`clamp`/`mirror`, 1 & 4 layers) cases.

**1080p 2048 × 2048 (16 MiB GDDR6) Textured Throughput (Host A, 1 × p150a, 120 cores):**

| Workload (16 MiB 2048 × 2048 RGBA8 texture) | RTX 5090 (Vulkan) | 32T Mesa 26.3.0 `lavapipe` | p150a direct (`ttr_tex_bench`, 1920 × 1088) | p150a Vulkan (`vk_tex_test`, 1920 × 1080) |
| --- | --- | --- | --- | --- |
| Nearest opaque: 1 / 4 / 8 / 16 layers | — | — | **4.07 / 4.20 / 4.78 / 5.84 ms** (dev 1.44–2.37 ms; **14.13 Gpix/s** eff at 16L) | — |
| Nearest blended: 1 / 4 / 8 / 16 layers | — | — | **4.16 / 8.52 / 13.96 / 24.91 ms** (dev 1.42–21.52 ms; **1.55 Gpix/s** raw) | — |
| Linear opaque: 1 / 4 / 8 / 16 / 32 layers | 0.33 / 0.50 / 0.37 / 0.44 / 0.57 ms | 2.28 / 4.41 / 5.69 / 10.24 / 19.31 ms | **5.08–6.19 ms** (1–16L; dev 2.40–3.31 ms; **10.09 Gpix/s** eff at 16L) | **10.84 / 11.49 / 10.88 / 12.11 / 13.42 ms** (**1.44× faster than 32T lavapipe at 32L**) |
| Linear blended: 1 / 4 / 8 / 16 / 32 layers | 0.32 / 0.38 / 0.38 / 0.60 / 0.65 ms | 3.44 / 3.50 / 6.49 / 11.47 / 20.53 ms | **5.24 / 12.31 / 21.33 / 39.47 ms** (1–16L; dev 2.36–36.34 ms; **0.92 Gpix/s** raw) | **7.98 / 14.95 / 25.00 / 42.07 / 80.96 ms** |

### Native In-Process Blackhole Binary Shader JIT (`shader_jit.cpp`) & Direct Single-Pass Untile (`DirectOutput`, 2026-12-12)

1. **In-Process `ShaderProgram → RV32I + .ttinsn` Binary JIT (`core/src/tensix/shader_jit.cpp`, enabled by default unless `TTR_SHADER_JIT=0` or `TTR_SHADER_COMPILE=1`):** compiles fragment shaders directly on the host in **< 0.1 ms** (vs ~4–9 s for GCC LTO — **~50,000× faster compilation**, zero subprocesses, zero disk cache, zero first-frame stall!) into native 4-byte Blackhole `.ttinsn` (`rotl32(TT_OP, 2)`) instructions streamed into `cb_prog` (`c_1`, expanded to `kMaxTablePages = 32` / 128 KiB; `reader.cpp` invalidates `TRISC1`'s I-cache in 1 cycle via `cfg[185] = 0x4u`). Features full LREG register allocation, hardware constant registers (`L9 = 0`, `L10 = 1`, `L11 = -1`), compile-time immediate FP32 constant baking (`SFPLOADI`), automatic 2-cycle FPU→non-FPU RAW hazard tracking, native inline `SFPARECIP` + Newton `Rcp`, bit-hack + Newton `Rsq`/`Sqrt`, **2-vector lockstep (`x2`)** execution, and a single PC-relative `sh_jit_helper_dispatch` callback (zero dynamic relocations) for `Ex2`/`Lg2`/`Sin`/`Cos`/`Tex`.
2. **Single-Pass `DirectOutput` Untile (`backend.h`, `tensix_renderer.cpp`, `multichip.cpp`, `ttraster_capi.cpp`):** `ttr_frame_end_depth` and `ttr_frame_end_ex` untile, R/B-swizzle, alpha-mask, and depth-convert straight from device readback pages into Mesa's colour/depth surfaces in one worker-pool pass (`copy-out = 0.0 ms`, halving host readback memory bandwidth from 33.4 MB → 16.7 MB on 1080p colour+depth frames).

**`ttr_shader_bench` (1920 × 1088, K = 128 instructions/pixel, 120 cores @ 1.35 GHz):**

| Instruction | Interpreter (`TTR_SHADER_JIT=0`) | **Native Binary JIT (`< 0.1 ms` compile)** | Speedup |
| --- | --- | --- | --- |
| `Mul` (`op=3`) | 70.1 ns (5.17 ms) | **0.9 ns (0.068 ms = 1.2 cyc/32-px vec; ~3.9 TFLOPS)** | **77.9×** |
| `Mad` (`op=4`) | 90.7 ns (6.69 ms) | **1.8 ns (0.136 ms = 2.4 cyc/32-px vec)** | **50.4×** |
| `Slt` (`op=16`) | 68.8 ns (5.07 ms) | **7.5 ns (0.553 ms)** | **9.2×** |
| `Frc` (`op=7`) | 77.9 ns (5.75 ms) | **10.1 ns (0.746 ms; 19% faster than GCC LTO 12 ns)** | **7.7×** |
| `Rcp` (`op=9`) | 54.6 ns (4.02 ms) | **14.8 ns (1.095 ms; native `SFPARECIP` + 2 Newton)** | **3.7×** |
| Empty shader quad (`K=0`) | 0.665 ms | **0.330 ms** (2-vector lockstep) | **2.02×** |

**End-to-End Vulkan 1.4 (1920 × 1080, zero `TTR_SHADER_COMPILE`, zero first-frame stall):**

| Workload (Mesa 26.3.0 `lavapipe` + p150a) | Pass 3 / SW TMU (GCC LTO) | **Now (Binary JIT + DirectOutput)** | vs 32T Mesa 26.3.0 `lavapipe` |
| --- | --- | --- | --- |
| `vk_offscreen` ALU 4 / 8 / 16 / **32L** | 10.03 / 9.67 / 11.05 / 13.17 ms | **8.65 / 8.57 / 8.45 / 11.83 ms** (84.5–118.3 FPS; **`0` byte diff**) | **1.86× (8L) / 3.66× (16L) / 5.13× (32L)** (`60.74 ms`) |
| `vk_tex_test` 2K Linear opaque 1 / 4 / 8 / 16 / **32L** | 10.84 / 11.49 / 10.88 / 12.11 / 13.42 ms | **9.11 / 10.08 / 9.30 / 9.76 / 11.02 ms** (90.7–109.8 FPS) | **1.05× (16L) / 1.75× (32L)** (`19.31 ms`) |
| Direct `bench_vk_ttr.py` ALU 4 / 8 / 16 / **32L** | 4.89–5.96 / 5.76–6.46 / 5.48–6.91 / 7.25–8.66 ms | **5.24 / 6.24 / 6.49 / 7.66 ms** (zero GCC compile stall!) | **2.0–8.1×** |
| Core 1080p `shader` scene (`ttr_multichip`) | 3.74 ms (GCC LTO) | **4.34 ms** (`0/0` mismatch, zero GCC compile stall!) | — |

