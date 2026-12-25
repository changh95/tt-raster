/* SPDX-License-Identifier: Apache-2.0
 *
 * libttraster: the C interface of the renderer core. A caller (a graphics driver such as the Mesa and Vulkan drivers in api/,
 * or any program that has screen-space triangles) opens a context on a backend, describes a frame and gets pixels back; it
 * knows nothing about Tensix. Every function returns a negative value (or NULL) on failure; ttr_last_error() describes it.
 * Batched-camera scene rendering (Isaac Lab) is a plugin on top of this core: plugins/isaaclab/include/ttraster/ttraster_scene.h.
 */
#ifndef TTRASTER_H
#define TTRASTER_H

#include <stdint.h>
#include "ttraster_isa.h"

#ifdef __cplusplus
extern "C" {
#endif

const char* ttr_last_error(void);

/* ---- Raster API: a frame of screen-space triangles (for graphics drivers) -----------------------------------
 *
 * ttr_context owns a backend ("reference" or "tensix"). A frame is: begin (target size, clear values, depth
 * function), any number of ttr_frame_triangles() in API order, end (render everything at once and read back).
 * Window coordinates: x right, y down, pixel centres at +0.5, z in [0, 1], 1 = far. Targets are at most 2048
 * pixels wide and high. Colours are RGBA in [0, 1].
 * Everything the rasterizer does not support (blending, stencil, textures) must be filtered out by the caller.
 */
typedef struct ttr_context ttr_context;

typedef struct {
    float x, y, z, rhw;   /* window position, depth, 1/w (reserved for perspective-correct varyings) */
    float color[4];
} ttr_vertex;

enum {
    TTR_DEPTH_LESS = 0,
    TTR_DEPTH_LEQUAL = 1,
    TTR_DEPTH_ALWAYS = 2,   /* depth test off: later triangles win */
    TTR_DEPTH_GREATER = 3,  /* Reverse-Z */
    TTR_DEPTH_GEQUAL = 4,   /* Reverse-Z default (Godot 4 Vulkan) */
    TTR_DEPTH_EQUAL = 5,    /* Depth Pre-Pass + Equal shading pass */
    TTR_DEPTH_NOTEQUAL = 6,
    TTR_DEPTH_NEVER = 7
};
enum { TTR_CULL_NONE = 0, TTR_CULL_POSITIVE_AREA = 1, TTR_CULL_NEGATIVE_AREA = 2 }; /* sign of the window-space area */
/* Colour interpolation of a batch of triangles: linear in screen space, the colour of each triangle's first vertex,
 * or perspective-correct (colour * rhw and rhw are interpolated, then divided; every vertex needs rhw > 0). */
enum { TTR_SHADE_LINEAR = 0, TTR_SHADE_FLAT = 1, TTR_SHADE_PERSPECTIVE = 2 };

ttr_context* ttr_context_create(const char* backend, uint32_t n_chips);
void ttr_context_destroy(ttr_context* ctx);

int ttr_frame_begin(
    ttr_context* ctx, uint32_t width, uint32_t height, const float clear_color[4], float clear_depth, int depth_func);
/* Depth and blend state of a batch of triangles. Blending: the colour is clamped, blended with the colour in the
 * target and clamped again (see BlendMode in core/src/ttraster/frame.h): ALPHA = (SRC_ALPHA, ONE_MINUS_SRC_ALPHA),
 * ADD = (ONE, ONE), PREMULTIPLIED = (ONE, ONE_MINUS_SRC_ALPHA), MULTIPLY = (DST_COLOR, ZERO),
 * ALPHA_ADD = (SRC_ALPHA, ONE), the same factors for
 * RGB and alpha. depth_func TTR_DEPTH_ALWAYS = depth test off. Batches with different state can follow each
 * other in one frame; triangles are drawn in submission order. */
enum {
    TTR_BLEND_NONE = 0, TTR_BLEND_ALPHA = 1, TTR_BLEND_ADD = 2, TTR_BLEND_PREMULTIPLIED = 3, TTR_BLEND_MULTIPLY = 4,
    TTR_BLEND_ALPHA_ADD = 5 /* (SRC_ALPHA, ONE) */
};
typedef struct {
    int depth_func;   /* TTR_DEPTH_* */
    int depth_write;  /* nonzero: passing fragments write depth */
    int blend;        /* TTR_BLEND_* */
} ttr_state;

/* Full separate RGB & Alpha blend state (matches OpenGL 4.6 / Vulkan 1.4). Pass to ttr_frame_set_blend_ex();
 * pass NULL to revert to ttr_state::blend presets. */
enum {
    TTR_BF_ZERO = 0, TTR_BF_ONE = 1,
    TTR_BF_SRC_COLOR = 2, TTR_BF_INV_SRC_COLOR = 3,
    TTR_BF_DST_COLOR = 4, TTR_BF_INV_DST_COLOR = 5,
    TTR_BF_SRC_ALPHA = 6, TTR_BF_INV_SRC_ALPHA = 7,
    TTR_BF_DST_ALPHA = 8, TTR_BF_INV_DST_ALPHA = 9,
    TTR_BF_CONST_COLOR = 10, TTR_BF_INV_CONST_COLOR = 11,
    TTR_BF_CONST_ALPHA = 12, TTR_BF_INV_CONST_ALPHA = 13,
    TTR_BF_SRC_ALPHA_SATURATE = 14
};
enum {
    TTR_BOP_ADD = 0, TTR_BOP_SUBTRACT = 1, TTR_BOP_REVERSE_SUBTRACT = 2, TTR_BOP_MIN = 3, TTR_BOP_MAX = 4
};
typedef struct {
    int rgb_src, rgb_dst, rgb_op;
    int alpha_src, alpha_dst, alpha_op;
    float const_color[4];
} ttr_blend_desc;

enum { TTR_TARGET_RGBA8 = 0, TTR_TARGET_SRGB8 = 1, TTR_TARGET_RGBA16F = 2 };

/* Optional per-frame / per-draw state setters (reset to defaults on every ttr_frame_begin):
 *   ttr_frame_set_target_format: TTR_TARGET_RGBA8 (4 B/px), TTR_TARGET_SRGB8 (4 B/px, linear blending), TTR_TARGET_RGBA16F (8 B/px HDR)
 *   ttr_frame_set_scissor:       clip subsequent draws strictly to [x, x+w) x [y, y+h) (w==0||h==0 discards draws; full frame resets)
 *   ttr_frame_set_color_mask:    0x0 = depth-only pre-pass (no colour/id writes), 0xF = full RGBA writes
 *   ttr_frame_set_blend_ex:      custom separate RGB/Alpha blend (NULL = use ttr_state::blend) */
int ttr_frame_set_target_format(ttr_context* ctx, int format);
int ttr_frame_set_scissor(ttr_context* ctx, int32_t x, int32_t y, int32_t width, int32_t height);
int ttr_frame_set_color_mask(ttr_context* ctx, uint32_t mask);
int ttr_frame_set_blend_ex(ttr_context* ctx, const ttr_blend_desc* desc);

/* verts: 3 per triangle. shading: TTR_SHADE_*. cull: TTR_CULL_* (one mode per frame). state: NULL = the frame's
 * depth function, depth writes on, no blending. */
int ttr_frame_triangles(
    ttr_context* ctx, const ttr_vertex* verts, uint32_t n_triangles, int shading, int cull, const ttr_state* state);
/* ---- Fragment shaders ------------------------------------------------------------------------------------------
 *
 * A fragment shader is a straight-line program (instruction set: ttraster_isa.h) with its constant table (uniforms and
 * literals). ttr_frame_shader() adds one to the open frame and returns its id (identical programs of one frame share an id; ids
 * restart at 1 with every ttr_frame_begin); 0 means refused (invalid program, or the frame's programs no longer fit the device's
 * program table), with ttr_last_error() saying why. Triangles with a shader take their colour from it: the varyings (num_inputs
 * floats per vertex, vertex-major per triangle: the n floats of vertex 0, then vertex 1, then vertex 2) are interpolated linearly
 * or, with `perspective` (every vertex needs rhw > 0), perspective-correctly, and the shader's colour goes through the same depth
 * and blend state as a fixed-function colour. A frame with shader triangles has an RGBA8 target: colour is quantized with every
 * write and blending reads the quantized colour (docs/FINDINGS.md). */
typedef struct {
    const uint32_t* code;   /* n_instr instructions of TTR_INSTR_WORDS words */
    uint32_t n_instr;
    const float* consts;
    uint32_t n_consts;
    uint32_t num_inputs;    /* varying components, in registers 0 .. num_inputs - 1 */
    uint32_t num_regs;      /* registers used (at least num_inputs, at most TTR_MAX_REGS) */
    uint32_t out_reg;       /* the colour R, G, B, A is in out_reg .. out_reg + 3 */
    int32_t fragcoord_reg;  /* >= 0: x, y (window pixel coordinates of the pixel centre), z and 1/w of the pixel in 4 registers from here */
} ttr_shader_desc;

uint32_t ttr_frame_shader(ttr_context* ctx, const ttr_shader_desc* desc);
/* 2D RGBA8 UNORM textures referenced by TTR_OP_TEX (sampler index 0..TTR_MAX_TEXTURES-1).
 * `cache_key` (optional, 0 = hash pixels) lets the device keep unchanged textures resident in GDDR6 across frames.
 * Returns the 0-based sampler index, or UINT32_MAX on error. */
enum { TTR_WRAP_REPEAT = 0, TTR_WRAP_CLAMP = 1, TTR_WRAP_MIRROR = 2 };
enum { TTR_FILTER_NEAREST = 0, TTR_FILTER_LINEAR = 1 };
enum { TTR_MIP_NONE = 0, TTR_MIP_NEAREST = 1, TTR_MIP_LINEAR = 2 };
enum {
    TTR_TEX_BORROW = 1,         /* caller guarantees `rgba` (tightly packed, 4-byte aligned) stays valid until ttr_frame_end */
    TTR_TEX_SRGB = 2,           /* decode RGB channels from sRGB to linear before filtering (alpha stays linear) */
    TTR_TEX_ARRAY = 4,          /* mip levels hold equal-size 2D array layers (0..n_levels-1) selected by TXL lod */
    TTR_TEX_SHADOW = 8,         /* low 16 bits of each texel hold 16-bit UNORM depth for TTR_FLAG_TEX_SHADOW compare */
    TTR_TEX_COMPARE_SHIFT = 4   /* bits 4..6: TTR_DEPTH_* compare func for TTR_TEX_SHADOW */
};
typedef struct {
    uint32_t width, height;
    uint32_t stride_bytes;   /* 0 = width * 4 */
    uint32_t wrap_s, wrap_t; /* TTR_WRAP_* */
    uint32_t filter;         /* TTR_FILTER_* */
    const uint8_t* rgba;     /* R, G, B, A bytes in memory order, row-major top-to-bottom */
    uint64_t cache_key;      /* optional persistent key (0 to compute from pixels) */
    uint32_t flags;          /* bitmask of TTR_TEX_* */
} ttr_texture_desc;
typedef struct {
    uint32_t mip_filter;                 /* TTR_MIP_* */
    float min_lod, max_lod, lod_bias;
    uint32_t n_levels;                   /* total mip levels including level 0 (1..TTR_MAX_MIP_LEVELS) */
    const uint8_t* const* level_rgba;    /* array of n_levels pointers (level 0..n_levels-1) */
    const uint32_t* level_strides;       /* optional array of n_levels row strides in bytes (NULL = tight) */
} ttr_texture_mips_desc;
uint32_t ttr_frame_texture(ttr_context* ctx, const ttr_texture_desc* desc);
uint32_t ttr_frame_texture_mips(ttr_context* ctx, const ttr_texture_desc* desc, const ttr_texture_mips_desc* mips);
/* verts: 3 per triangle (position, depth and rhw; the colour is not used). attrs: n_triangles * 3 * num_inputs floats.
 * cull and state as in ttr_frame_triangles. */
int ttr_frame_triangles_shaded(
    ttr_context* ctx, const ttr_vertex* verts, uint32_t n_triangles, uint32_t shader, const float* attrs, int perspective,
    int cull, const ttr_state* state);

/* Render the frame. rgba: width x height x 4 bytes (row pitch `stride_bytes`, 0 = width * 4); depth: width x height
 * floats or NULL. flip_y != 0 writes the bottom row of the render target first (OpenGL window orientation). */
int ttr_frame_end(ttr_context* ctx, uint8_t* rgba, uint32_t stride_bytes, float* depth, int flip_y);
/* ttr_frame_end() with a destination format for the colour: `color_flags` is a combination of TTR_OUT_* (0 = RGBA bytes, as
 * above). The rows are converted while they are copied, on the host thread pool, so a caller whose surface has another
 * layout (a BGRA window) needs no second pass. depth may be NULL, and then the depth plane is not read back at all. */
enum {
    TTR_OUT_SWAP_RB = 1,       /* the word is B, G, R, A in memory order */
    TTR_OUT_OPAQUE = 2,        /* alpha forced to 255 (or 1.0h / 3) */
    TTR_OUT_RGB10A2 = 4,       /* quantize TTR_TARGET_RGBA16F output to 4 B/px R10G10B10A2_UNORM */
    TTR_OUT_R11G11B10F = 8,    /* pack TTR_TARGET_RGBA16F output to 4 B/px R11G11B10_FLOAT */
    TTR_OUT_VISBUF_OK = 16,      /* RGBA16F alpha is non-negative: enable In-L1 Visibility Buffer (TBDR Early-Z) */
    TTR_OUT_PRELOAD_DEPTH = 32,   /* initialize tile depth from existing depth target (Vulkan LOAD_OP_LOAD) */
    TTR_OUT_DEPTH_READONLY = 64,  /* depth target is read-only preload input: skip depth output plane & PCIe readback */
    TTR_OUT_SKIP_EMPTY_FILL = 128 /* colour/depth targets already hold clear values: skip empty-tile host clear */
};
int ttr_frame_end_ex(ttr_context* ctx, uint8_t* rgba, uint32_t stride_bytes, uint32_t color_flags, float* depth, int flip_y);
/* The same, with the depth plane written straight into a depth surface of a graphics driver, converted on the way (on the host thread
 * pool, like the colour). `bits_kept` formats keep the stencil bits of the words they write into: the surface is read and written. */
enum {
    TTR_DEPTH_F32 = 0,        /* 32-bit float */
    TTR_DEPTH_U32 = 1,        /* 32-bit unorm */
    TTR_DEPTH_U16 = 2,        /* 16-bit unorm */
    TTR_DEPTH_U24_LOW = 3,    /* 24-bit unorm in bits 0..23 of a 32-bit word, bits 24..31 (stencil) kept */
    TTR_DEPTH_U24_HIGH = 4,   /* 24-bit unorm in bits 8..31, bits 0..7 (stencil) kept */
    TTR_DEPTH_U24_LOW_X = 5,  /* in bits 0..23, bits 24..31 zero */
    TTR_DEPTH_U24_HIGH_X = 6, /* in bits 8..31, bits 0..7 zero */
    TTR_DEPTH_F32_S8X24 = 7   /* 8 B/px: 32-bit float in bytes 0..3, bytes 4..7 (stencil) kept */
};
typedef struct {
    uint8_t* data;
    uint32_t stride_bytes;
    int format; /* TTR_DEPTH_* */
} ttr_depth_target;
int ttr_frame_end_depth(
    ttr_context* ctx, uint8_t* rgba, uint32_t stride_bytes, uint32_t color_flags, const ttr_depth_target* depth, int flip_y);
/* The depth plane of the frame ended last (renders the frame again; the triangles stay in the context until the next
 * ttr_frame_begin). For a caller that ended the frame without depth and now needs it after all. 0 on success. */
int ttr_frame_depth(ttr_context* ctx, float* depth, int flip_y);
/* Phase timings of the last frame as text; valid until the next call. */
const char* ttr_context_report(ttr_context* ctx);

#ifdef __cplusplus
}
#endif
#endif
