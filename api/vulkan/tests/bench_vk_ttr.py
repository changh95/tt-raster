#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the exact api/vulkan/tests/vk_offscreen workloads (grid of depth-tested triangles,
and L full-screen layers of the 64-step fract ALU fragment shader) directly through libttraster.so.

    TTR_SHADER_COMPILE=1 scripts/run.sh 0 python3 api/vulkan/tests/bench_vk_ttr.py [--backend tensix] [--chips 1]
"""
import argparse
import ctypes as C
import os
import time

import numpy as np


class Vertex(C.Structure):
    _fields_ = [("x", C.c_float), ("y", C.c_float), ("z", C.c_float), ("rhw", C.c_float), ("color", C.c_float * 4)]


class State(C.Structure):
    _fields_ = [("depth_func", C.c_int), ("depth_write", C.c_int), ("blend", C.c_int)]


class ShaderDesc(C.Structure):
    _fields_ = [
        ("code", C.POINTER(C.c_uint32)), ("n_instr", C.c_uint32),
        ("consts", C.POINTER(C.c_float)), ("n_consts", C.c_uint32),
        ("num_inputs", C.c_uint32), ("num_regs", C.c_uint32),
        ("out_reg", C.c_uint32), ("fragcoord_reg", C.c_int32),
    ]


def build_alu_shader():
    # Exact translation of api/vulkan/tests/alu.frag: 64 steps of x = fract(x * 0.5 + uv.y * 0.3 + 0.123).
    OP_MOV, OP_MUL, OP_MAD, OP_FRC = 1, 3, 4, 7
    SRC_CONST = 1 << 12
    w0 = lambda op, dst, sat=0: op | (sat << 8) | (dst << 16)
    consts = [0.3, 0.123, 0.5, 1.0]
    code = [
        w0(OP_MAD, 3), 1, SRC_CONST | 0, SRC_CONST | 1,
        w0(OP_MOV, 2), 0, 0, 0,
    ]
    for _ in range(64):
        code += [w0(OP_MAD, 2), 2, SRC_CONST | 2, 3]
        code += [w0(OP_FRC, 2), 2, 0, 0]
    code += [
        w0(OP_MOV, 4), 2, 0, 0,
        w0(OP_MUL, 5), 2, SRC_CONST | 2, 0,
        w0(OP_MOV, 6), 1, 0, 0,
        w0(OP_MOV, 7), SRC_CONST | 3, 0, 0,
    ]
    code_arr = (C.c_uint32 * len(code))(*code)
    consts_arr = (C.c_float * len(consts))(*consts)
    desc = ShaderDesc(code_arr, len(code) // 4, consts_arr, len(consts), 2, 8, 4, -1)
    return desc, code_arr, consts_arr


def make_grid_verts(w: int, h: int, tris: int):
    cells = max(1, (tris + 1) // 2)
    g = 1
    while g * g < cells:
        g += 1
    ntri = 2 * g * g
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rhw", "<f4"), ("color", "<f4", 4)])
    arr = np.zeros(ntri * 3, dtype=dt)
    cx = np.arange(g, dtype=np.float32)
    cy = np.arange(g, dtype=np.float32)
    gx, gy = np.meshgrid(cx, cy)
    x0, x1 = gx / g * w, (gx + 1) / g * w
    y0, y1 = gy / g * h, (gy + 1) / g * h
    z = 0.2 + 0.6 * ((gx.astype(np.int32) * 7 + gy.astype(np.int32) * 13) % 16) / 16.0
    xs = np.stack([x0, x1, x1, x0, x1, x0], axis=-1).reshape(-1)
    ys = np.stack([y0, y0, y1, y0, y1, y1], axis=-1).reshape(-1)
    zs = np.repeat(z.reshape(-1), 6)
    arr["x"], arr["y"], arr["z"], arr["rhw"] = xs, ys, zs, 1.0
    arr["color"][:, 0] = xs / w
    arr["color"][:, 1] = ys / h
    arr["color"][:, 2] = zs
    arr["color"][:, 3] = 1.0
    return arr, ntri


def make_quads(w: int, h: int, layers: int):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rhw", "<f4"), ("color", "<f4", 4)])
    v = np.zeros(layers * 6, dtype=dt)
    uv = np.zeros((layers * 6, 2), dtype=np.float32)
    cxy = np.array([[0, 0], [w, 0], [w, h], [0, 0], [w, h], [0, h]], dtype=np.float32)
    cuv = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], dtype=np.float32)
    for l in range(layers):
        v["x"][6 * l : 6 * l + 6] = cxy[:, 0]
        v["y"][6 * l : 6 * l + 6] = cxy[:, 1]
        v["z"][6 * l : 6 * l + 6] = 0.5
        v["rhw"][6 * l : 6 * l + 6] = 1.0
        uv[6 * l : 6 * l + 6] = cuv
    return v, uv


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.environ.get("TTRASTER_LIB", os.path.join(root, "build", "core", "libttraster.so")))
    ap.add_argument("--backend", default="tensix")
    ap.add_argument("--chips", type=int, default=1)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--reps", type=int, default=6)
    args = ap.parse_args()

    lib = C.CDLL(args.lib)
    lib.ttr_last_error.restype = C.c_char_p
    lib.ttr_context_create.restype = C.c_void_p
    lib.ttr_context_create.argtypes = [C.c_char_p, C.c_uint32]
    lib.ttr_context_destroy.argtypes = [C.c_void_p]
    lib.ttr_context_report.restype = C.c_char_p
    lib.ttr_context_report.argtypes = [C.c_void_p]
    lib.ttr_frame_begin.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_float, C.c_int]
    lib.ttr_frame_triangles.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_int, C.c_int, C.c_void_p]
    lib.ttr_frame_shader.argtypes = [C.c_void_p, C.POINTER(ShaderDesc)]
    lib.ttr_frame_shader.restype = C.c_uint32
    lib.ttr_frame_triangles_shaded.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    lib.ttr_frame_end_ex.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_int]

    ctx = lib.ttr_context_create(args.backend.encode(), args.chips)
    assert ctx, lib.ttr_last_error().decode()
    sdesc, _keep1, _keep2 = build_alu_shader()
    cc = (C.c_float * 4)(0.1, 0.1, 0.1, 1.0)
    rgba = np.zeros((args.height, args.width, 4), dtype=np.uint8)
    st_off = State(2, 0, 0)

    for tris in (1000, 20000, 100000, 301088):
        v, ntri = make_grid_verts(args.width, args.height, tris)
        times = []
        for r in range(args.reps + 2):
            t0 = time.perf_counter()
            assert lib.ttr_frame_begin(ctx, args.width, args.height, cc, C.c_float(1.0), 0) == 0
            assert lib.ttr_frame_triangles(ctx, v.ctypes.data, ntri, 0, 0, None) == 0
            assert lib.ttr_frame_end_ex(ctx, rgba.ctypes.data, 0, 0, None, 0) == 0
            if r >= 2:
                times.append((time.perf_counter() - t0) * 1000.0)
        med = sorted(times)[len(times) // 2]
        print(f"{args.backend} ({args.chips}c) tris={ntri:<6d}: {med:6.2f} ms/frame ({1000.0 / med:6.1f} FPS) | {lib.ttr_context_report(ctx).decode()}")

    for layers in (4, 8, 16, 32):
        vq, uvq = make_quads(args.width, args.height, layers)
        times = []
        for r in range(args.reps + 1):
            t0 = time.perf_counter()
            assert lib.ttr_frame_begin(ctx, args.width, args.height, cc, C.c_float(1.0), 0) == 0
            sid = lib.ttr_frame_shader(ctx, C.byref(sdesc))
            assert sid > 0, lib.ttr_last_error().decode()
            assert lib.ttr_frame_triangles_shaded(ctx, vq.ctypes.data, layers * 2, sid, uvq.ctypes.data, 0, 0, C.byref(st_off)) == 0
            assert lib.ttr_frame_end_ex(ctx, rgba.ctypes.data, 0, 0, None, 0) == 0
            if r >= 1:
                times.append((time.perf_counter() - t0) * 1000.0)
        med = sorted(times)[len(times) // 2]
        print(f"{args.backend} ({args.chips}c) layers={layers:<2d} ({sdesc.n_instr} instr): {med:6.2f} ms/frame ({1000.0 / med:6.1f} FPS) | {lib.ttr_context_report(ctx).decode()}")

    lib.ttr_context_destroy(ctx)


if __name__ == "__main__":
    main()
