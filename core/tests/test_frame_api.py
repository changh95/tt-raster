# SPDX-License-Identifier: Apache-2.0
"""The frame-level Raster API of libttraster (ttr_context_*, ttr_frame_*): orientation, depth functions, culling,
shading modes, errors. Uses the CPU backend; the same calls run on a chip with backend "tensix".

    python core/tests/test_frame_api.py [--backend reference|tensix]      (numpy; TTRASTER_LIB or build/core/libttraster.so)
"""
import argparse
import ctypes as C
import os
import sys

import numpy as np



class ttraster:  # noqa: N801 - a tiny loader, so that this test needs nothing but the core's shared library
    _lib = None

    @classmethod
    def _l(cls):
        if cls._lib is None:
            here = os.path.dirname(os.path.abspath(__file__))
            path = os.environ.get("TTRASTER_LIB") or os.path.join(here, "..", "..", "build", "core", "libttraster.so")
            cls._lib = C.CDLL(path)
            cls._lib.ttr_last_error.restype = C.c_char_p
            cls._lib.ttr_context_create.restype = C.c_void_p
        return cls._lib


FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


class State(C.Structure):
    _fields_ = [("depth_func", C.c_int), ("depth_write", C.c_int), ("blend", C.c_int)]


class Vertex(C.Structure):
    _fields_ = [("x", C.c_float), ("y", C.c_float), ("z", C.c_float), ("rhw", C.c_float), ("color", C.c_float * 4)]


def vert(x, y, z=0.5, w=1.0, c=(1, 1, 1, 1)):
    return Vertex(x, y, z, 1.0 / w, (C.c_float * 4)(*c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="reference")
    ap.add_argument("--chips", type=int, default=1)
    args = ap.parse_args()
    lib = ttraster._l()
    lib.ttr_context_create.restype = C.c_void_p
    lib.ttr_context_create.argtypes = [C.c_char_p, C.c_uint32]
    lib.ttr_context_destroy.argtypes = [C.c_void_p]
    lib.ttr_frame_begin.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_float, C.c_int]
    lib.ttr_frame_triangles.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_int, C.c_int, C.c_void_p]
    lib.ttr_frame_end.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_void_p, C.c_int]
    LESS, LEQUAL, ALWAYS = 0, 1, 2
    LINEAR, FLAT, PERSP = 0, 1, 2
    W, H = 64, 48
    ctx = lib.ttr_context_create(args.backend.encode(), args.chips)
    check(bool(ctx), f"context created ({args.backend}, {args.chips} chip(s))")

    def frame(tris, shading=LINEAR, cull=0, depth_func=LESS, clear=(0, 0, 0, 1), clear_depth=1.0, flip=0, want_depth=True, state=None):
        """tris: list of 3-tuples of Vertex. Returns (rgba [H, W, 4] uint8, depth [H, W] float32 or None)."""
        cc = (C.c_float * 4)(*clear)
        assert lib.ttr_frame_begin(ctx, W, H, cc, clear_depth, depth_func) == 0
        arr = (Vertex * (3 * len(tris)))(*[v for t in tris for v in t])
        if tris:
            assert lib.ttr_frame_triangles(ctx, arr, len(tris), shading, cull, C.byref(state) if state else None) == 0, ttraster._l().ttr_last_error()
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        depth = np.zeros((H, W), dtype=np.float32) if want_depth else None
        assert lib.ttr_frame_end(ctx, rgba.ctypes.data, 0, depth.ctypes.data if want_depth else None, flip) == 0
        return rgba, depth

    red = (1.0, 0.0, 0.0, 1.0)
    # Clear only.
    img, z = frame([], clear=(0.2, 0.4, 0.6, 1.0), clear_depth=0.75)
    check(tuple(img[5, 5]) == (51, 102, 153, 255) and abs(z[5, 5] - 0.75) < 1e-6, "an empty frame is the clear colour and depth")
    # A flat rectangle (two triangles) x in [8, 40], y in [4, 20]: y goes down, rows are not flipped by default.
    quad = [(vert(8, 4, c=red), vert(40, 4, c=red), vert(40, 20, c=red)), (vert(8, 4, c=red), vert(40, 20, c=red), vert(8, 20, c=red))]
    img, z = frame(quad, depth_func=LESS)
    inside = img[4:20, 8:40]
    check(np.all(inside == np.array([255, 0, 0, 255])) and np.all(img[24:, :, :3] == 0), "rectangle fills pixels 8..39 x 4..19, y down")
    check(abs(float(z[10, 20]) - 0.5) < 1e-6 and z[30, 5] == 1.0, "depth plane holds z inside and the clear depth outside")
    flipped, _ = frame(quad, flip=1)
    check(np.array_equal(flipped, img[::-1]), "flip_y reverses the rows")
    # Depth functions: a nearer green triangle drawn first, then a farther red one over it.
    green = (0.0, 1.0, 0.0, 1.0)
    near = [(vert(8, 4, z=0.2, c=green), vert(40, 4, z=0.2, c=green), vert(40, 20, z=0.2, c=green))]
    far = [(vert(8, 4, z=0.8, c=red), vert(40, 4, z=0.8, c=red), vert(40, 20, z=0.8, c=red))]
    img, _ = frame(near + far, depth_func=LESS)
    check(tuple(img[8, 30]) == (0, 255, 0, 255), "LESS keeps the nearer triangle")
    img, _ = frame(near + far, depth_func=ALWAYS)
    check(tuple(img[8, 30]) == (255, 0, 0, 255), "ALWAYS (depth test off): the later triangle wins")
    same = [(vert(8, 4, z=0.5, c=green), vert(40, 4, z=0.5, c=green), vert(40, 20, z=0.5, c=green)),
            (vert(8, 4, z=0.5, c=red), vert(40, 4, z=0.5, c=red), vert(40, 20, z=0.5, c=red))]
    check(tuple(frame(same, depth_func=LESS)[0][8, 30]) == (0, 255, 0, 255), "LESS: an equal depth does not win")
    check(tuple(frame(same, depth_func=LEQUAL)[0][8, 30]) == (255, 0, 0, 255), "LEQUAL: the later triangle wins an equal depth")
    # Culling by the sign of the window-space area.
    tri = [(vert(8, 4, c=red), vert(40, 4, c=red), vert(40, 20, c=red))]   # positive area (y down)
    check(np.any(frame(tri, cull=0)[0][:, :, 0] > 0), "no culling draws the triangle")
    check(not np.any(frame(tri, cull=1)[0][:, :, 0] > 0), "culling positive area removes it")
    check(np.any(frame(tri, cull=2)[0][:, :, 0] > 0), "culling negative area keeps it")
    # Shading: flat takes the first vertex, linear interpolates, perspective differs when w varies.
    cols = [(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)]
    t = [(vert(4, 4, c=cols[0], w=1), vert(60, 8, c=cols[1], w=1), vert(30, 44, c=cols[2], w=8))]
    flat = frame(t, shading=FLAT)[0]
    check(tuple(flat[20, 30]) == (255, 0, 0, 255), "flat shading uses the colour of the first vertex")
    lin = frame(t, shading=LINEAR)[0].astype(int)
    persp = frame(t, shading=PERSP)[0].astype(int)
    check(int(np.abs(lin - persp).max()) > 20, "perspective shading differs from linear when w varies")
    eq = [(vert(4, 4, c=cols[0], w=2), vert(60, 8, c=cols[1], w=2), vert(30, 44, c=cols[2], w=2))]
    check(int(np.abs(frame(eq, shading=LINEAR)[0].astype(int) - frame(eq, shading=PERSP)[0].astype(int)).max()) <= 1,
          "with equal w the two agree")
    # Own state: depth writes off, blending, depth test off without depth writes (GL semantics).
    half_red = (1.0, 0.0, 0.0, 0.5)
    base = [(vert(8, 4, z=0.6, c=green), vert(40, 4, z=0.6, c=green), vert(40, 20, z=0.6, c=green))]
    over = [(vert(8, 4, z=0.3, c=half_red), vert(40, 4, z=0.3, c=half_red), vert(40, 20, z=0.3, c=half_red))]
    BLEND_ALPHA = 1

    def two_batches(state):
        """The green triangle with the default state, then the half-red one with `state`."""
        cc = (C.c_float * 4)(0, 0, 0, 1)
        assert lib.ttr_frame_begin(ctx, W, H, cc, 1.0, LESS) == 0
        for tris, st in ((base, None), (over, state)):
            arr = (Vertex * (3 * len(tris)))(*[v for t in tris for v in t])
            assert lib.ttr_frame_triangles(ctx, arr, len(tris), LINEAR, 0, C.byref(st) if st else None) == 0
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        depth = np.zeros((H, W), dtype=np.float32)
        assert lib.ttr_frame_end(ctx, rgba.ctypes.data, 0, depth.ctypes.data, 0) == 0
        return rgba, depth

    img, z = two_batches(State(LESS, 0, BLEND_ALPHA))
    check(abs(int(img[8, 30][0]) - 128) <= 1 and abs(int(img[8, 30][1]) - 128) <= 1, "alpha blending over the green triangle")
    check(abs(float(z[8, 30]) - 0.6) < 1e-6, "a blended batch with depth writes off leaves the depth alone")
    img, z = two_batches(State(ALWAYS, 0, 0))
    check(abs(int(img[8, 30][0]) - 255) <= 0 and int(img[8, 30][1]) == 0, "depth test off: the later triangle is drawn over")
    check(abs(float(z[8, 30]) - 0.6) < 1e-6, "depth test off does not write depth")
    # Output formats (ttr_frame_end_ex: row pitch, R/B swap, forced alpha, flip) and a depth plane read after the frame ended without it
    # (ttr_frame_depth renders the frame again).
    lib.ttr_frame_end_ex.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_int]
    lib.ttr_frame_depth.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
    SWAP_RB, OPAQUE = 1, 2
    scene = quad + near + [(vert(4, 4, z=0.4, c=cols[0], w=1), vert(60, 8, z=0.4, c=cols[1], w=1), vert(30, 44, z=0.4, c=(0.1, 0.2, 0.3, 0.5), w=2))]
    ref_img, ref_z = frame(scene, shading=PERSP, clear=(0.1, 0.2, 0.3, 0.5))

    def end_ex(flags, flip, with_depth, pitch_px=W + 16):
        cc = (C.c_float * 4)(0.1, 0.2, 0.3, 0.5)
        assert lib.ttr_frame_begin(ctx, W, H, cc, 1.0, LESS) == 0
        arr = (Vertex * (3 * len(scene)))(*[v for tri3 in scene for v in tri3])
        assert lib.ttr_frame_triangles(ctx, arr, len(scene), PERSP, 0, None) == 0
        buf = np.full((H, pitch_px, 4), 7, dtype=np.uint8)
        z = np.zeros((H, W), dtype=np.float32) if with_depth else None
        assert lib.ttr_frame_end_ex(ctx, buf.ctypes.data, pitch_px * 4, flags, z.ctypes.data if with_depth else None, flip) == 0
        return buf, z

    buf, z = end_ex(0, 0, True)
    check(np.array_equal(buf[:, :W], ref_img) and np.all(buf[:, W:] == 7) and np.array_equal(z, ref_z), "ttr_frame_end_ex with a row pitch: rows land at the pitch, the padding is untouched")
    buf, _ = end_ex(SWAP_RB, 0, False)
    check(np.array_equal(buf[:, :W], ref_img[..., [2, 1, 0, 3]]), "TTR_OUT_SWAP_RB swaps red and blue")
    buf, _ = end_ex(OPAQUE, 0, False)
    check(np.array_equal(buf[:, :W, :3], ref_img[..., :3]) and np.all(buf[:, :W, 3] == 255) and np.any(ref_img[..., 3] != 255), "TTR_OUT_OPAQUE forces alpha to 255")
    buf, _ = end_ex(SWAP_RB | OPAQUE, 1, False)
    expect = ref_img[::-1][..., [2, 1, 0, 3]].copy()
    expect[..., 3] = 255
    check(np.array_equal(buf[:, :W], expect), "both together, with flip_y")
    end_ex(0, 0, False)
    zz = np.zeros((H, W), dtype=np.float32)
    check(lib.ttr_frame_depth(ctx, zz.ctypes.data, 0) == 0 and np.array_equal(zz, ref_z), "ttr_frame_depth returns the depth of a frame that was ended without it")
    zf = np.zeros((H, W), dtype=np.float32)
    check(lib.ttr_frame_depth(ctx, zf.ctypes.data, 1) == 0 and np.array_equal(zf, ref_z[::-1]), "... again, flipped")
    lib.ttr_frame_begin(ctx, W, H, (C.c_float * 4)(0, 0, 0, 1), 1.0, LESS)
    check(lib.ttr_frame_depth(ctx, zz.ctypes.data, 0) != 0, "ttr_frame_depth during an open frame is refused")
    img_scratch = np.zeros((H, W, 4), dtype=np.uint8)
    lib.ttr_frame_end(ctx, img_scratch.ctypes.data, 0, None, 0)
    # ttr_frame_end_depth: the depth plane converted into a driver's depth surface (formats, stencil bits kept, row pitch, flip).
    lib.ttr_frame_end_depth.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_int]

    class DepthTarget(C.Structure):
        _fields_ = [("data", C.c_void_p), ("stride_bytes", C.c_uint32), ("format", C.c_int)]

    def end_depth(fmt, dtype, pitch_px, fill, flip=0):
        cc = (C.c_float * 4)(0.1, 0.2, 0.3, 0.5)
        assert lib.ttr_frame_begin(ctx, W, H, cc, 1.0, LESS) == 0
        arr = (Vertex * (3 * len(scene)))(*[v for tri3 in scene for v in tri3])
        assert lib.ttr_frame_triangles(ctx, arr, len(scene), PERSP, 0, None) == 0
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        surface = np.full((H, pitch_px), fill, dtype=dtype)
        tgt = DepthTarget(surface.ctypes.data, pitch_px * surface.itemsize, fmt)
        assert lib.ttr_frame_end_depth(ctx, rgba.ctypes.data, 0, 0, C.byref(tgt), flip) == 0
        return surface[:, :W], surface[:, W:]

    zref = ref_z.astype(np.float64)
    # F32: bit for bit; U32 / U16: rounded; the 24-bit formats in the low or the high bits with the stencil bits kept or cleared.
    z, pad = end_depth(0, np.float32, W + 8, 7.0)
    check(np.array_equal(z, ref_z) and np.all(pad == 7.0), "ttr_frame_end_depth F32: the depth plane as it is, padding untouched")
    z, _ = end_depth(1, np.uint32, W, 0)
    check(np.array_equal(z, np.floor(np.clip(zref, 0, 1) * 4294967295.0 + 0.5).astype(np.uint32)), "ttr_frame_end_depth U32")
    z, _ = end_depth(2, np.uint16, W, 0)
    check(np.array_equal(z, np.floor(np.clip(zref, 0, 1) * 65535.0 + 0.5).astype(np.uint16)), "ttr_frame_end_depth U16")
    z24 = np.floor(np.clip(zref, 0, 1) * 16777215.0 + 0.5).astype(np.uint32)
    z, _ = end_depth(3, np.uint32, W, 0xAB000000)
    check(np.array_equal(z & 0xFFFFFF, z24) and np.all((z >> 24) == 0xAB), "ttr_frame_end_depth U24_LOW keeps the stencil bits (24..31)")
    z, _ = end_depth(4, np.uint32, W, 0x000000CD)
    check(np.array_equal(z >> 8, z24) and np.all((z & 0xFF) == 0xCD), "ttr_frame_end_depth U24_HIGH keeps the stencil bits (0..7)")
    z, _ = end_depth(5, np.uint32, W, 0xFFFFFFFF)
    check(np.array_equal(z, z24), "ttr_frame_end_depth U24_LOW_X clears the high byte")
    z, _ = end_depth(6, np.uint32, W, 0xFFFFFFFF)
    check(np.array_equal(z, z24 << 8), "ttr_frame_end_depth U24_HIGH_X clears the low byte")
    z, _ = end_depth(0, np.float32, W, 0.0, flip=1)
    check(np.array_equal(z, ref_z[::-1]), "ttr_frame_end_depth with flip_y")
    # Fragment shaders: a program over two varyings, built by hand (core/include/ttraster/ttraster_isa.h).
    class ShaderDesc(C.Structure):
        _fields_ = [("code", C.c_void_p), ("n_instr", C.c_uint32), ("consts", C.c_void_p), ("n_consts", C.c_uint32),
                    ("num_inputs", C.c_uint32), ("num_regs", C.c_uint32), ("out_reg", C.c_uint32), ("fragcoord_reg", C.c_int32)]

    lib.ttr_frame_shader.argtypes = [C.c_void_p, C.POINTER(ShaderDesc)]
    lib.ttr_frame_shader.restype = C.c_uint32
    lib.ttr_frame_triangles_shaded.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    OP_MOV, OP_MUL, OP_ADD = 1, 3, 2
    CONST = 1 << 12

    def instr(op, dst, a=0, b=0, c=0):
        return [op | (dst << 16), a, b, c]

    def program(scale=0.5, n_inputs=2, junk=False):
        # r2 = u, r3 = v, r4 = u * scale, r5 = 1: colour (u, v, u * scale, 1)
        code = instr(OP_MOV, 2, 0) + instr(OP_MOV, 3, 1) + instr(OP_MUL, 4, 0, CONST | 0) + instr(OP_MOV, 5, CONST | 1)
        if junk:
            code = instr(OP_ADD, 4, 5, 0) + code   # reads r5, which is written only later
        consts = np.array([scale, 1.0], dtype=np.float32)
        code = np.array(code, dtype=np.uint32)
        d = ShaderDesc(code.ctypes.data, len(code) // 4, consts.ctypes.data, 2, n_inputs, 6, 2, -1)
        return d, code, consts

    def shaded_frame(desc_list, tris, shader_ids, attrs, persp=0, state=None, fixed_first=None, depth_inline=None, depth_after=None):
        cc = (C.c_float * 4)(0, 0, 0, 1)
        assert lib.ttr_frame_begin(ctx, W, H, cc, 1.0, LESS) == 0
        ids = []
        for d in desc_list:
            ids.append(lib.ttr_frame_shader(ctx, C.byref(d[0])))
        if fixed_first:
            arr = (Vertex * (3 * len(fixed_first)))(*[v for t in fixed_first for v in t])
            assert lib.ttr_frame_triangles(ctx, arr, len(fixed_first), LINEAR, 0, None) == 0
        arr = (Vertex * (3 * len(tris)))(*[v for t in tris for v in t])
        a = np.asarray(attrs, dtype=np.float32)
        assert lib.ttr_frame_triangles_shaded(ctx, arr, len(tris), ids[shader_ids], a.ctypes.data, persp, 0, C.byref(state) if state else None) == 0, lib.ttr_last_error()
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        assert lib.ttr_frame_end(ctx, rgba.ctypes.data, 0, depth_inline.ctypes.data if depth_inline is not None else None, 0) == 0
        if depth_after is not None:
            assert lib.ttr_frame_depth(ctx, depth_after.ctypes.data, 0) == 0, lib.ttr_last_error()
        return rgba, ids

    lib.ttr_last_error.restype = C.c_char_p
    d1 = program()
    rect_tris = [(vert(8, 4), vert(40, 4), vert(40, 20)), (vert(8, 4), vert(40, 20), vert(8, 20))]
    uv = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (1.0, 1.0), 3: (0.0, 1.0)}
    attrs = [*uv[0], *uv[1], *uv[2], *uv[0], *uv[2], *uv[3]]
    img, ids = shaded_frame([d1, program(0.5), program(0.25)], rect_tris, 0, attrs)
    check(ids[0] == 1 and ids[1] == 1 and ids[2] == 2, "identical programs of a frame share an id")
    px = img[12, 24].astype(int)   # u = (24.5 - 8) / 32, v = (12.5 - 4) / 16
    exp = np.array([(24.5 - 8) / 32, (12.5 - 4) / 16, 0.5 * (24.5 - 8) / 32, 1.0]) * 255
    z_in, z_after = np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=np.float32)
    shaded_frame([d1], rect_tris, 0, attrs, depth_inline=z_in)
    shaded_frame([d1], rect_tris, 0, attrs, depth_after=z_after)
    check(np.array_equal(z_in, z_after) and abs(float(z_in[12, 24]) - 0.5) < 1e-6 and z_in[30, 5] == 1.0,
          "the depth of a shaded frame read afterwards (ttr_frame_depth) equals the depth read with the frame")
    check(int(np.abs(px - exp).max()) <= 1, f"a shaded rectangle shows the shader's colour from the varyings ({tuple(px)} against {tuple(np.round(exp, 1))})")
    check(tuple(img[30, 30]) == (0, 0, 0, 255), "pixels outside the shaded rectangle keep the clear colour")
    # A nearer shaded triangle over a fixed-function one (API order, depth test).
    far = [(vert(0, 0, z=0.9, c=(0, 0, 1, 1)), vert(64, 0, z=0.9, c=(0, 0, 1, 1)), vert(64, 48, z=0.9, c=(0, 0, 1, 1)))]
    img, _ = shaded_frame([d1], rect_tris, 0, attrs, fixed_first=far)
    check(tuple(img[12, 24][:3]) != (0, 0, 255) and tuple(img[8, 60]) == (0, 0, 255, 255), "shaded and fixed-function triangles share a frame")
    # Perspective-correct varyings differ from linear ones when w varies.
    wtris = [(vert(8, 4, w=1), vert(60, 4, w=4), vert(8, 40, w=1))]
    wattr = [0, 0, 1, 0, 0, 1]
    lin, _ = shaded_frame([d1], wtris, 0, wattr, persp=0)
    per, _ = shaded_frame([d1], wtris, 0, wattr, persp=1)
    check(int(np.abs(lin.astype(int) - per.astype(int)).max()) > 20, "shader varyings are perspective-correct on request")
    # Refusals.
    bad = program(junk=True)
    check(lib.ttr_frame_begin(ctx, W, H, (C.c_float * 4)(0, 0, 0, 1), 1.0, LESS) == 0 and lib.ttr_frame_shader(ctx, C.byref(bad[0])) == 0
          and b"read before" in lib.ttr_last_error(), "a program reading an unwritten register is refused")
    ids = []
    for k in range(40):   # distinct constant tables of 1000 floats until the program table is full
        consts = np.full(1000, float(k), dtype=np.float32)
        consts[1] = 1.0
        code = np.array(instr(OP_MOV, 2, 0) + instr(OP_MOV, 3, 1) + instr(OP_MUL, 4, 0, CONST | 0) + instr(OP_MOV, 5, CONST | 1), dtype=np.uint32)
        d = ShaderDesc(code.ctypes.data, 4, consts.ctypes.data, 1000, 2, 6, 2, -1)
        ids.append(lib.ttr_frame_shader(ctx, C.byref(d)))
    check(0 < ids.index(0) < 40 and all(i == 0 for i in ids[ids.index(0):]), f"programs beyond the program table are refused ({ids.index(0)} fit)")
    scratch = np.zeros((H, W, 4), dtype=np.uint8)   # kept in a variable: the call must not receive the address of a temporary
    lib.ttr_frame_end(ctx, scratch.ctypes.data, 0, None, 0)   # close the frame
    # Errors and misuse.
    cc = (C.c_float * 4)(0, 0, 0, 1)
    check(lib.ttr_frame_begin(ctx, 4096, 16, cc, 1.0, LESS) != 0, "a target above 2048 pixels is refused")
    arr = (Vertex * 3)(*tri[0])
    check(lib.ttr_frame_triangles(ctx, arr, 1, LINEAR, 0, None) != 0, "triangles outside a frame are refused")
    lib.ttr_frame_begin(ctx, W, H, cc, 1.0, LESS)
    lib.ttr_frame_triangles(ctx, arr, 1, LINEAR, 1, None)
    check(lib.ttr_frame_triangles(ctx, arr, 1, LINEAR, 2, None) != 0, "mixed cull modes in one frame are refused")
    if args.backend == "tensix":
        # The device is taken: a second renderer (here and in another process) is refused with a message, not aborted or left waiting.
        second = lib.ttr_context_create(b"tensix", 1)
        check(not second and b"in use" in (lib.ttr_last_error() or b""), "a second Tensix context in the process is refused")
        probe = ("import ctypes as C,sys; l=C.CDLL(sys.argv[1]); l.ttr_last_error.restype=C.c_char_p; l.ttr_context_create.restype=C.c_void_p; "
                 "c=l.ttr_context_create(b'tensix',1); print('opened' if c else l.ttr_last_error().decode())")
        lib_path = os.environ.get("TTRASTER_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", "core", "libttraster.so")
        import subprocess
        try:
            r = subprocess.run([sys.executable, "-c", probe, lib_path], capture_output=True, text=True, timeout=60)
            check("in use" in r.stdout, f"another process is refused while the device is held ({r.stdout.strip()[:70]})")
        except subprocess.TimeoutExpired:
            check(False, "another process is refused while the device is held (it waited instead)")
    lib.ttr_context_destroy(ctx)
    print(f"   backend: {args.backend}")
    if FAILS:
        print(f"{len(FAILS)} check(s) failed")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
