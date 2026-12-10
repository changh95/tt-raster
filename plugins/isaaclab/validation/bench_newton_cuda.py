# SPDX-License-Identifier: Apache-2.0
"""Benchmark Newton's Warp ray tracer (SensorTiledCamera) on CUDA (or CPU) on the shared cartpole scene,
with the frame-time split (upload, BVH refit + raytrace on device, read-back to host).

    ~/experiments/venv-newton/bin/python plugins/isaaclab/validation/bench_newton_cuda.py --worlds 1024 --size 96 --reps 20
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import warp as wp

warnings.filterwarnings("ignore")
wp.config.quiet = True
import newton  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_spec as S  # noqa: E402
from newton_reference import build_model  # noqa: E402


def make_poses(W: int, rep: int) -> np.ndarray:
    q = np.zeros((W, 3, 7), dtype=np.float32)
    q[:, :, 6] = 1.0
    for w in range(W):
        x, theta = S.world_params(w + rep * 7)
        q[w, 0] = (*S.RAIL["center"], 0, 0, 0, 1)
        q[w, 1] = (x, 0.0, 1.0, 0, 0, 0, 1)
        q[w, 2] = (x, 0.0, 1.0, *S.quat_y(theta))
    return q.reshape(-1, 7)


def bench_outputs(model, state, sensor, cam, rays, all_poses, W: int, N: int, device: str, outputs: tuple[str, ...]):
    kw = {}
    if "rgb" in outputs:
        kw["color_image"] = sensor.utils.create_color_image_output(N, N)
    if "depth" in outputs:
        kw["depth_image"] = sensor.utils.create_depth_image_output(N, N)
    if "normal" in outputs:
        kw["normal_image"] = sensor.utils.create_normal_image_output(N, N)
    if "albedo" in outputs:
        kw["albedo_image"] = sensor.utils.create_albedo_image_output(N, N)
    if "shape" in outputs:
        kw["shape_index_image"] = sensor.utils.create_shape_index_image_output(N, N)

    pinned = {k: wp.empty_like(v, device="cpu", pinned=True) for k, v in kw.items()}

    # Warm-up (compiles kernels and allocates BVH).
    for rep in range(3):
        state.body_q.assign(all_poses[rep])
        model.bvh_refit_shapes(state)
        sensor.update(state, cam, rays, **kw)
        for k, v in kw.items():
            wp.copy(pinned[k], v)
    wp.synchronize()

    t_upload, t_refit, t_device, t_readback, t_readback_pageable = [], [], [], [], []
    for rep in range(3, len(all_poses)):
        p = all_poses[rep]
        wp.synchronize()
        t0 = time.perf_counter()
        state.body_q.assign(p)
        wp.synchronize()
        t1 = time.perf_counter()
        model.bvh_refit_shapes(state)
        wp.synchronize()
        t2 = time.perf_counter()
        sensor.update(state, cam, rays, **kw)
        wp.synchronize()
        t3 = time.perf_counter()
        for k, v in kw.items():
            wp.copy(pinned[k], v)
        wp.synchronize()
        t4 = time.perf_counter()
        host_imgs = {k: v.numpy() for k, v in kw.items()}
        t5 = time.perf_counter()
        t_upload.append((t1 - t0) * 1000.0)
        t_refit.append((t2 - t1) * 1000.0)
        t_device.append((t3 - t2) * 1000.0)
        t_readback.append((t4 - t3) * 1000.0)
        t_readback_pageable.append((t5 - t4) * 1000.0)

    # Also time back-to-back unsplit GPU execution (no extra syncs between refit and update) for accurate device wall.
    wp.synchronize()
    t_nosync = []
    for rep in range(3, len(all_poses)):
        state.body_q.assign(all_poses[rep])
        wp.synchronize()
        ts = time.perf_counter()
        model.bvh_refit_shapes(state)
        sensor.update(state, cam, rays, **kw)
        wp.synchronize()
        t_nosync.append((time.perf_counter() - ts) * 1000.0)

    # Sanity check output is non-trivial.
    if "depth_image" in host_imgs:
        d = host_imgs["depth_image"]
        assert float(d.max()) > 1.0 and (d > 0).mean() > 0.3, "depth output looks empty"
    if "color_image" in host_imgs:
        c = host_imgs["color_image"].view(np.uint8)
        assert float(c.std()) > 5.0, "color output looks flat"

    med = lambda xs: float(np.median(xs))
    name = "+".join(outputs)
    gpu_ms = med(t_upload) + med(t_nosync)
    rb_ms = gpu_ms + med(t_readback)
    print(
        f"{device}  worlds={W} {N}x{N}  outputs={name:<22s}  "
        f"upload {med(t_upload):5.2f}  bvh_refit {med(t_refit):5.2f}  raytrace {med(t_device):5.2f}  "
        f"(refit+rt {med(t_nosync):5.2f})  readback(pinned) {med(t_readback):5.2f} (pageable {med(t_readback_pageable):5.2f}) ms | "
        f"GPU-resident {gpu_ms:5.2f} ms ({W / gpu_ms * 1000:8.0f} img/s)  "
        f"with pinned rb {rb_ms:5.2f} ms ({W / rb_ms * 1000:8.0f} img/s)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()

    wp.init()
    dev = wp.get_device(args.device)
    print(f"Device: {dev} ({dev.name})")

    W, N = args.worlds, args.size
    model = build_model(W, args.device)
    state = model.state()
    sensor = newton.sensors.SensorTiledCamera(model)
    sensor.default_render_config.max_distance = S.CAMERA["far"]
    sensor.utils.create_default_light(enable_shadows=False)
    rays = sensor.utils.compute_camera_rays_pinhole(
        N, N, focal_length=S.CAMERA["focal_length"], horizontal_aperture=S.CAMERA["horizontal_aperture"],
        vertical_aperture=S.CAMERA["horizontal_aperture"],
    )
    cam = wp.array([[wp.transform(S.CAMERA["position"], S.CAMERA_QUAT)] * W], dtype=wp.transformf, device=args.device)
    all_poses = [make_poses(W, k) for k in range(args.reps + 3)]

    for outputs in (("depth",), ("rgb", "depth"), ("depth", "shape", "rgb", "normal")):
        bench_outputs(model, state, sensor, cam, rays, all_poses, W, N, args.device, outputs)


if __name__ == "__main__":
    main()
