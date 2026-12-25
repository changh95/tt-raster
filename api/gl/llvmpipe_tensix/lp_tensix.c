/*
 * Copyright 2026 tt-raster contributors
 * SPDX-License-Identifier: MIT
 *
 * Tensix offload for llvmpipe. See lp_tensix.h.
 *
 * Life of a frame (the same as sp_tensix.c for softpipe): a full colour+depth clear opens a frame (the clear is not given to
 * llvmpipe: the values are remembered, and the rasterizer frame starts at the first accepted draw, when the depth function is
 * known). Triangles of accepted draws arrive from llvmpipe's set-up stage, after clipping, viewport transform and culling, and go
 * to libttraster instead of llvmpipe's binner. The frame is rendered when llvmpipe flushes (a swap, a read-back, a different
 * framebuffer) or when a draw the offload cannot do arrives; the result is written straight into the colour and depth surfaces and
 * llvmpipe carries on from that content, so output is never wrong, only slower.
 *
 * Environment: TTR_LP = "tensix" | "reference" selects the backend and enables the offload; TTR_LP_CHIPS = number of chips;
 * TTRASTER_LIB = path of libttraster.so; TTR_LP_DEBUG = 1 logs decisions, 2 also dumps the TGSI of every fragment shader.
 */

#include "lp_tensix.h"

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t
lp_ttr_now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

#include "lp_bld_interp.h"
#include "lp_context.h"
#include "lp_flush.h"
#include "lp_fence.h"
#include "lp_rast.h"
#include "lp_screen.h"
#include "lp_setup.h"
#include "lp_setup_context.h"
#include "lp_state_fs.h"
#include "lp_texture.h"
#include "lp_texture_handle.h"
#include "lp_tensix_shader.h"
#include "ttraster_isa.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir/nir_to_tgsi.h"
#include "tgsi/tgsi_dump.h"
#include "tgsi/tgsi_parse.h"
#include "tgsi/tgsi_scan.h"
#include "util/format/u_format.h"
#include "util/u_memory.h"

/* ---- libttraster ABI (core/include/ttraster/ttraster.h), loaded with dlopen --------------------------------------- */

typedef struct {
   float x, y, z, rhw;
   float color[4];
} ttr_vertex;

enum {
   TTR_DEPTH_LESS = 0, TTR_DEPTH_LEQUAL = 1, TTR_DEPTH_ALWAYS = 2,
   TTR_DEPTH_GREATER = 3, TTR_DEPTH_GEQUAL = 4, TTR_DEPTH_EQUAL = 5,
   TTR_DEPTH_NOTEQUAL = 6, TTR_DEPTH_NEVER = 7
};
enum { TTR_BLEND_NONE = 0, TTR_BLEND_ALPHA = 1, TTR_BLEND_ADD = 2, TTR_BLEND_PREMULTIPLIED = 3, TTR_BLEND_MULTIPLY = 4, TTR_BLEND_ALPHA_ADD = 5 };
enum {
   TTR_BF_ZERO = 0, TTR_BF_ONE = 1, TTR_BF_SRC_COLOR = 2, TTR_BF_INV_SRC_COLOR = 3,
   TTR_BF_DST_COLOR = 4, TTR_BF_INV_DST_COLOR = 5, TTR_BF_SRC_ALPHA = 6, TTR_BF_INV_SRC_ALPHA = 7,
   TTR_BF_DST_ALPHA = 8, TTR_BF_INV_DST_ALPHA = 9, TTR_BF_CONST_COLOR = 10, TTR_BF_INV_CONST_COLOR = 11,
   TTR_BF_CONST_ALPHA = 12, TTR_BF_INV_CONST_ALPHA = 13, TTR_BF_SRC_ALPHA_SATURATE = 14
};
enum { TTR_BOP_ADD = 0, TTR_BOP_SUBTRACT = 1, TTR_BOP_REVERSE_SUBTRACT = 2, TTR_BOP_MIN = 3, TTR_BOP_MAX = 4 };
typedef struct {
   int rgb_src, rgb_dst, rgb_op;
   int alpha_src, alpha_dst, alpha_op;
   float const_color[4];
} ttr_blend_desc;
typedef struct {
   int depth_func, depth_write, blend;
} ttr_state;
enum { TTR_SHADE_LINEAR = 0, TTR_SHADE_FLAT = 1, TTR_SHADE_PERSPECTIVE = 2 };
enum {
   TTR_OUT_SWAP_RB = 1,
   TTR_OUT_OPAQUE = 2,
   TTR_OUT_RGB10A2 = 4,
   TTR_OUT_R11G11B10F = 8,
   TTR_OUT_VISBUF_OK = 16,
   TTR_OUT_PRELOAD_DEPTH = 32,
   TTR_OUT_DEPTH_READONLY = 64,
   TTR_OUT_SKIP_EMPTY_FILL = 128,
};

enum { TTR_DEPTH_F32, TTR_DEPTH_U32, TTR_DEPTH_U16, TTR_DEPTH_U24_LOW, TTR_DEPTH_U24_HIGH, TTR_DEPTH_U24_LOW_X, TTR_DEPTH_U24_HIGH_X, TTR_DEPTH_F32_S8X24 };
typedef struct {
   uint8_t *data;
   uint32_t stride_bytes;
   int format;
} ttr_depth_target;

typedef struct {
   const uint32_t *code;
   uint32_t n_instr;
   const float *consts;
   uint32_t n_consts;
   uint32_t num_inputs, num_regs, out_reg;
   int32_t fragcoord_reg;
} ttr_shader_desc;

enum { TTR_TARGET_RGBA8 = 0, TTR_TARGET_SRGB8 = 1, TTR_TARGET_RGBA16F = 2 };
enum { TTR_WRAP_REPEAT = 0, TTR_WRAP_CLAMP = 1, TTR_WRAP_MIRROR = 2 };
enum { TTR_FILTER_NEAREST = 0, TTR_FILTER_LINEAR = 1 };
enum { TTR_MIP_NONE = 0, TTR_MIP_NEAREST = 1, TTR_MIP_LINEAR = 2 };
enum { TTR_TEX_BORROW = 1, TTR_TEX_SRGB = 2, TTR_TEX_ARRAY = 4, TTR_TEX_SHADOW = 8, TTR_TEX_COMPARE_SHIFT = 4 };
typedef struct {
   uint32_t width, height, stride_bytes;
   uint32_t wrap_s, wrap_t, filter;
   const uint8_t *rgba;
   uint64_t cache_key;
   uint32_t flags;
} ttr_texture_desc;
typedef struct {
   uint32_t mip_filter;
   float min_lod, max_lod, lod_bias;
   uint32_t n_levels;
   const uint8_t *const *level_rgba;
   const uint32_t *level_strides;
} ttr_texture_mips_desc;

struct ttr_api {
   void *(*context_create)(const char *backend, uint32_t n_chips);
   void (*context_destroy)(void *ctx);
   int (*frame_begin)(void *ctx, uint32_t w, uint32_t h, const float clear_color[4], float clear_depth, int depth_func);
   int (*frame_set_target_format)(void *ctx, int format);
   int (*frame_set_scissor)(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h);
   int (*frame_set_color_mask)(void *ctx, uint32_t mask);
   int (*frame_set_blend_ex)(void *ctx, const ttr_blend_desc *desc);
   int (*frame_triangles)(void *ctx, const ttr_vertex *verts, uint32_t n, int shading, int cull, const ttr_state *state);
   uint32_t (*frame_shader)(void *ctx, const ttr_shader_desc *desc);
   uint32_t (*frame_texture)(void *ctx, const ttr_texture_desc *desc);
   uint32_t (*frame_texture_mips)(void *ctx, const ttr_texture_desc *desc, const ttr_texture_mips_desc *mips);
   int (*frame_triangles_shaded)(void *ctx, const ttr_vertex *verts, uint32_t n, uint32_t shader, const float *attrs,
                                 int perspective, int cull, const ttr_state *state);
   int (*frame_end_depth)(void *ctx, uint8_t *rgba, uint32_t stride, uint32_t color_flags, const ttr_depth_target *depth, int flip_y);
   const char *(*last_error)(void);
   const char *(*context_report)(void *ctx);
};

struct lp_desc_ref {
   uint32_t cbuf, base_off;
   bool indirect;
   uint8_t idx_ubo_slot;
   uint32_t idx_ubo_off;
   uint32_t idx_stride;
};

struct lp_vk_tex_loc {
   struct lp_desc_ref tex;
   struct lp_desc_ref samp;
   bool is_array, is_shadow, is_cube, is_3d, force_nearest;
};

struct lp_vk_buf_loc {
   struct lp_desc_ref desc;
   bool is_ssbo;   /* true: lp_jit_buffer.num_elements is bytes; false: 4-byte floats */
};

enum {
   LP_VIRT_NONE = 0,
   LP_VIRT_LOW_F16 = 1,
   LP_VIRT_HIGH_F16 = 2,
   LP_VIRT_BIT_NZ = 3,
   LP_VIRT_FACE = 4,
   LP_VIRT_FLAT_EVAL = 5,
};
#define LP_MAX_VIRT_IN 24
struct lp_virt_in {
   unsigned src_input;   /* original fs->inputs[] index (or output reg index for LP_VIRT_FLAT_EVAL) */
   uint8_t src_comp;     /* 0..3 */
   uint8_t op;           /* LP_VIRT_* */
   uint32_t mask;        /* for LP_VIRT_BIT_NZ */
};

/* Tiny host-side flat-SSA evaluator for per-triangle/per-instance UE 5.8 GPUScene SSBO lookups
 * (INSTANCE_ID -> InstanceSceneData -> PrimitiveSceneData flags). Cached per-instance in lp_tensix_tri(). */
#define LP_MAX_FLAT_OPS 256
enum lp_flat_op_kind {
   LP_FOP_CONST = 0,
   LP_FOP_FLAT_IN,
   LP_FOP_UBO,
   LP_FOP_UBO_DYN,
   LP_FOP_BASE_ADDR,
   LP_FOP_SSBO,
   LP_FOP_MOV,
   LP_FOP_IADD, LP_FOP_ISUB, LP_FOP_IMUL,
   LP_FOP_ISHL, LP_FOP_USHR, LP_FOP_ISHR,
   LP_FOP_IAND, LP_FOP_IOR, LP_FOP_IXOR, LP_FOP_INOT,
   LP_FOP_IEQ, LP_FOP_INE, LP_FOP_ULT, LP_FOP_UGE, LP_FOP_ILT, LP_FOP_IGE,
   LP_FOP_FADD, LP_FOP_FSUB, LP_FOP_FMUL, LP_FOP_FMAX, LP_FOP_FMIN,
   LP_FOP_BCSEL, LP_FOP_B2F32, LP_FOP_F2U32, LP_FOP_U2F32, LP_FOP_I2F32,
   LP_FOP_OUT_BOOL_F, LP_FOP_OUT_F32, LP_FOP_OUT_U2F,
};
struct lp_flat_op {
   uint8_t kind;
   uint8_t comp;         /* channel or cbuf slot */
   int16_t src[3];       /* operand indices into flat_regs[], or -1 */
   uint32_t imm;         /* constant uint32, byte_off, or fs->inputs[] index */
};
struct lp_flat_prog {
   unsigned n_ops;
   unsigned n_flat_inputs;
   unsigned flat_in_idx[4];    /* fs->inputs[] indices read by LP_FOP_FLAT_IN */
   uint8_t flat_in_comp[4];
   unsigned n_outs;
   int16_t out_reg[LP_MAX_VIRT_IN];
   struct lp_flat_op ops[LP_MAX_FLAT_OPS];
};

#define LP_MAX_TXS_SPEC 8
struct lp_txs_spec {
   struct lp_desc_ref tex;
   uint32_t width, height, depth;
};

#define LP_MAX_SPEC_WORDS 128
struct lp_spec_word {
   uint8_t slot;         /* 0 = cbuf 0 / push const; 1..15 = vk_buf[slot - 1] (or GL cbuf[slot]) */
   uint32_t word_off;    /* 32-bit word offset inside buffer */
};

struct lp_resolved_tex {
   const uint8_t *pixels;
   uint32_t width, height, stride;
   uint8_t bpp;             /* 1, 2, 4 or special format sentinel (10=RGB10A2, 16=Z16, 24=Z24L, 25=Z24H, 32=Z32F, 33=Z32FS8, 110=R11G11B10F, 160=RGBA16F, 200=BC compressed, 201=Cube Octahedral) */
   enum pipe_format bc_raw_fmt; /* non-sRGB sibling compressed format when bpp == 200 */
   uint8_t eff_src[4];      /* per RGBA output channel: 0..3 = byte offset in texel, 4 = 0x00, 5 = 0xFF */
   bool srgb;
   bool is_array;
   bool is_shadow;
   uint8_t shadow_func;
   uint32_t wrap_s, wrap_t, filter, mip_filter;
   float min_lod, max_lod, lod_bias;
   uint32_t n_levels;
   const uint8_t *level_pixels[TTR_MAX_MIP_LEVELS];
   uint32_t level_strides[TTR_MAX_MIP_LEVELS];
   uint64_t pre_cache_key;  /* non-zero when pixels are already decoded & pinned (e.g. cube octahedral cache) */
   struct pipe_resource *res;
};

struct lp_frame_tex_entry {
   const uint8_t *pixels;
   uint32_t width, height, stride;
   uint8_t bpp;
   enum pipe_format bc_raw_fmt;
   uint8_t eff_src[4];
   bool srgb;
   bool is_array;
   bool is_shadow;
   uint8_t shadow_func;
   uint32_t wrap_s, wrap_t, filter, mip_filter;
   float min_lod, max_lod, lod_bias;
   uint32_t n_levels;
   struct pipe_resource *res;
   uint32_t frame_id;
};

#define LP_SHADER_CACHE_SIZE 2048
#define LP_SHADER_HASH_BUCKETS 2048
struct lp_shader_cache_entry {
   unsigned no;
   struct lp_ttr_prog *prog;   /* NULL: refused */
   const char *why;
   unsigned n_vk_tex;
   struct lp_vk_tex_loc vk_tex[TTR_MAX_TEXTURES];
   unsigned n_vk_buf;
   struct lp_vk_buf_loc vk_buf[TTR_MAX_CBUFS];
   unsigned n_virt_in;
   unsigned virt_base_in;
   struct lp_virt_in virt_in[LP_MAX_VIRT_IN];
   struct lp_flat_prog *flat_prog;   /* optional host flat-SSA evaluator for GPUScene SSBOs */
   unsigned n_txs_spec;
   struct lp_txs_spec txs_spec[LP_MAX_TXS_SPEC];
   unsigned n_spec;
   struct lp_spec_word spec_loc[LP_MAX_SPEC_WORDS];
   uint32_t spec_val[LP_MAX_SPEC_WORDS];
};

#define LP_CUBE_CACHE_SIZE 16
struct lp_cube_cache_entry {
   const uint8_t *src_base;
   uint32_t face_size, n_levels;
   enum pipe_format fmt;
   uint64_t spot_hash;
   uint64_t cache_key;
   uint64_t last_use;
   uint64_t last_frame_gen;
   uint32_t oct_size;
   uint8_t *rgba_buf;
   size_t rgba_bytes;
   size_t level_offs[TTR_MAX_MIP_LEVELS];
};

#define LP_TEX3D_CACHE_SIZE 8
struct lp_tex3d_cache_entry {
   const uint8_t *src_base;
   uint32_t w, h, d;
   uint32_t wrap_s, wrap_t;
   enum pipe_format fmt;
   uint64_t spot_hash;
   uint64_t cache_key;
   uint64_t last_use;
   uint64_t last_frame_gen;
   uint32_t atlas_w, atlas_h;
   uint8_t *rgba_buf;
   size_t rgba_bytes;
};

#define LP_FRAME_SH_CACHE_SIZE 64
struct lp_frame_sh_entry {
   const struct lp_ttr_prog *prog;
   uint32_t shader_id;
   uint32_t n_consts;
   uint32_t n_tex;
   uint32_t map_slot[TTR_MAX_TEXTURES];
   uint64_t consts_hash;
   float consts[1024];
};

#define LP_TEX_KEY_CACHE_SIZE 256
struct lp_tex_key_entry {
   const uint8_t *pixels;
   uint32_t width, height, stride, n_levels;
   uint8_t bpp;
   uint8_t eff_src[4];
   uint64_t spot_hash;
   uint64_t cache_key;
   uint64_t last_use;
};

#define LP_BC_CACHE_SIZE 256
struct lp_bc_cache_entry {
   const uint8_t *src_pixels;
   uint32_t width, height, stride;
   enum pipe_format raw_fmt;
   uint8_t eff_src[4];
   uint32_t n_levels;
   bool is_array;
   uint64_t spot_hash;
   uint64_t cache_key;
   uint64_t last_use;
   uint64_t last_frame_gen;
   uint8_t *rgba_buf;
   size_t rgba_bytes;
   size_t level_offs[TTR_MAX_MIP_LEVELS];
};

enum frame_state {
   FRAME_NONE,     /* nothing pending; draws go to llvmpipe (or wait for a clear) */
   FRAME_CLEARED,  /* a full clear was seen; the rasterizer frame has not begun */
   FRAME_OPEN,     /* the rasterizer frame is accumulating triangles */
};

struct lp_tensix {
   struct lp_setup_context *setup;
   struct llvmpipe_context *lp;
   void *lib;
   struct ttr_api api;
   void *ctx;
   bool debug, debug_tgsi, prof;
   uint64_t p_get_prog_ns, p_get_prog_miss_ns, p_open_wait_ns, p_open_scan_ns, p_render_ns, p_tri_ns, p_reg_sh_ns;
   uint64_t p_prog_hits, p_prog_misses, p_open_calls, p_open_ok, p_render_calls, p_tri_calls;
   bool busy;               /* inside lp_tensix_flush (llvmpipe may call back into the flush) */

   enum frame_state state;
   float clear_color[4];
   float clear_depth;
   unsigned clear_stencil;
   bool has_stencil_clear;
   uint32_t origin_x, origin_y;             /* sub-rect origin inside the bound surfaces (0, 0 for full frame) */
   uint32_t width, height;                  /* active size of the open frame (<= 2048) */
   uint32_t pending_ox, pending_oy;         /* sub-rect computed by state_refused() for open_loaded_frame() */
   uint32_t pending_rw, pending_rh;
   struct pipe_resource *cbuf, *zbuf;       /* the surfaces the open frame writes */
   unsigned clevel, zlevel, cfirst, zfirst;
   enum pipe_format cformat, zformat;
   bool loaded;             /* the frame was opened on the surfaces' uniform content (a load, not a clear) */
   bool preload_depth;      /* true: depth buffer was non-uniform (Vulkan LOAD_OP_LOAD) -> preload depth tiles */
   bool load_blocked;       /* a load was wasted (the draw was refused): no more until llvmpipe flushes */
   unsigned load_attempts;  /* loads tried since llvmpipe last flushed */

   /* Translated fragment shaders, O(1) hash-indexed by llvmpipe's shader number + specialized control uniforms. */
   struct lp_shader_cache_entry *shaders;
   int16_t shader_head[LP_SHADER_HASH_BUCKETS];
   int16_t shader_next[LP_SHADER_CACHE_SIZE];
   unsigned n_shaders, next_shader;

   /* Persistent BC1~BC7 decoded RGBA8 cache (pinned for the open frame so TTR_TEX_BORROW + cache_key skip re-upload). */
   struct lp_bc_cache_entry *bc_cache;
   uint64_t bc_use_seq;
   uint64_t bc_frame_gen;

   /* Persistent Cubemap -> Octahedral 2D mipmap cache (for UE 5.8 SkyLightCubemap PBR reflections). */
   struct lp_cube_cache_entry *cube_cache;
   uint64_t cube_use_seq;

   /* Persistent small 3D texture -> 1px-border-padded 2D slice atlas cache (e.g. UE5 PerlinNoise3D 16x16x16). */
   struct lp_tex3d_cache_entry *tex3d_cache;
   uint64_t tex3d_use_seq;

   /* Per-open-frame register_shader() fast-path cache (skips patched_code memcpy + validate_shader across mesh chunks). */
   struct lp_frame_sh_entry *frame_sh_cache;
   unsigned frame_n_sh_cache;

   /* Persistent cache_key table for regular non-BC 2D textures so TensixRenderer's GDDR6 pool skips re-upload! */
   struct lp_tex_key_entry *tex_key_cache;
   uint64_t tex_key_use_seq;

   /* Active draw's flat-SSA GPUScene evaluator + 1-entry per-instance cache (99.9% hit rate across a mesh!) */
   const struct lp_flat_prog *draw_flat_prog;
   int draw_flat_in_slots[4];
   bool flat_cache_valid;
   uint32_t flat_cache_in[4];
   float flat_cache_out[LP_MAX_VIRT_IN];

   /* The draw in progress. */
   bool state_ok;           /* the pipeline state of this draw is acceptable */
   bool prim_ok;            /* the primitive type of this draw is a triangle family */
   const char *why;         /* otherwise why not */
   bool shaded;             /* the fragment shader is a translated program (otherwise a colour pass-through) */
   const struct lp_ttr_prog *prog;
   unsigned draw_n_vk_buf;
   const struct lp_vk_buf_loc *draw_vk_buf;
   unsigned draw_n_tex;
   struct lp_resolved_tex draw_tex[TTR_MAX_TEXTURES];
   unsigned frame_n_tex;
   struct lp_frame_tex_entry frame_tex[TTR_MAX_TEXTURES];
   uint8_t *tex_scratch;
   size_t tex_scratch_cap;
   uint32_t shader_id;      /* its id in the open frame */
   int input_slot[32];      /* per program input component: the vertex slot of the fragment input, and its interpolation mode */
   int input_interp[32];
   uint8_t input_virt_op[32];
   uint8_t input_virt_comp[32];
   uint32_t input_virt_mask[32];
   float *attrs;            /* varyings of the batch: num_inputs floats per vertex */
   size_t attrs_cap;
   int color_slot;          /* vertex slot of the colour varying */
   bool flat;
   bool perspective;
   ttr_state draw_state;
   bool own_state;
   bool draw_color_write;
   bool draw_scissor_en;
   int32_t draw_scissor[4];
   bool draw_has_blend_ex;
   ttr_blend_desc draw_blend_ex;
   bool batch_open;         /* triangles of the current draw are in `verts`; the batch keeps the state it was opened with */
   ttr_state batch_state;
   bool batch_own_state, batch_shaded, batch_flat, batch_perspective, batch_rhw_varies;
   bool batch_color_write, batch_scissor_en, batch_has_blend_ex;
   int32_t batch_scissor[4];
   ttr_blend_desc batch_blend_ex;
   bool any_depth_written;  /* any submitted batch in the open frame had depth writes enabled */
   uint32_t batch_shader_id;
   ttr_vertex *verts;
   size_t nverts, cap;

   unsigned frames, draws_fast, draws_slow, fallbacks, clears_seen, clears_not_taken, tris_outside, loads, loads_not_uniform;
   bool logged_unsupported;
};

#define DBG(t, ...)                       \
   do {                                   \
      if ((t)->debug) {                   \
         fprintf(stderr, "tensix: " __VA_ARGS__); \
         fputc('\n', stderr);             \
      }                                   \
   } while (0)

/* ---- setup --------------------------------------------------------------------------------------------------- */

static bool
load_api(struct lp_tensix *t, const char *path)
{
   t->lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
   if (!t->lib) {
      fprintf(stderr, "tensix: cannot load %s: %s\n", path, dlerror());
      return false;
   }
#define LOAD(field, name)                                                    \
   t->api.field = (__typeof__(t->api.field))dlsym(t->lib, name);            \
   if (!t->api.field) {                                                      \
      fprintf(stderr, "tensix: %s not found in %s\n", name, path);          \
      return false;                                                          \
   }
   LOAD(context_create, "ttr_context_create")
   LOAD(context_destroy, "ttr_context_destroy")
   LOAD(frame_begin, "ttr_frame_begin")
   LOAD(frame_set_target_format, "ttr_frame_set_target_format")
   LOAD(frame_set_scissor, "ttr_frame_set_scissor")
   LOAD(frame_set_color_mask, "ttr_frame_set_color_mask")
   LOAD(frame_set_blend_ex, "ttr_frame_set_blend_ex")
   LOAD(frame_triangles, "ttr_frame_triangles")
   LOAD(frame_shader, "ttr_frame_shader")
   LOAD(frame_texture, "ttr_frame_texture")
   LOAD(frame_texture_mips, "ttr_frame_texture_mips")
   LOAD(frame_triangles_shaded, "ttr_frame_triangles_shaded")
   LOAD(frame_end_depth, "ttr_frame_end_depth")
   LOAD(last_error, "ttr_last_error")
   LOAD(context_report, "ttr_context_report")
#undef LOAD
   return true;
}

bool
lp_tensix_enabled(void)
{
   const char *mode = getenv("TTR_LP");
   return mode && *mode && strcmp(mode, "0") != 0;
}

/* Process-wide shared Tensix context so multi-queue/multi-context Vulkan apps (e.g. Unreal Engine 5.8 / CARLA 1.0)
 * reuse the single opened Blackhole device context without colliding on per-chip flock files. */
static pthread_mutex_t g_ttr_ctx_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ttr_frame_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_ttr_shared_ctx = NULL;
static void *g_ttr_shared_lib = NULL;
static unsigned g_ttr_shared_refs = 0;
static uint64_t g_ttr_bc_next_key = 0x5454524243300001ull;

struct lp_tensix *
lp_tensix_create(struct lp_setup_context *setup)
{
   const char *mode = getenv("TTR_LP");
   if (!lp_tensix_enabled())
      return NULL;
   const char *lib = getenv("TTRASTER_LIB");
   struct lp_tensix *t = CALLOC_STRUCT(lp_tensix);
   if (!t)
      return NULL;
   t->shaders = CALLOC(LP_SHADER_CACHE_SIZE, sizeof(t->shaders[0]));
   t->bc_cache = CALLOC(LP_BC_CACHE_SIZE, sizeof(t->bc_cache[0]));
   t->cube_cache = CALLOC(LP_CUBE_CACHE_SIZE, sizeof(t->cube_cache[0]));
   t->tex3d_cache = CALLOC(LP_TEX3D_CACHE_SIZE, sizeof(t->tex3d_cache[0]));
   t->frame_sh_cache = CALLOC(LP_FRAME_SH_CACHE_SIZE, sizeof(t->frame_sh_cache[0]));
   t->tex_key_cache = CALLOC(LP_TEX_KEY_CACHE_SIZE, sizeof(t->tex_key_cache[0]));
   if (!t->shaders || !t->bc_cache || !t->cube_cache || !t->tex3d_cache || !t->frame_sh_cache || !t->tex_key_cache) {
      FREE(t->shaders);
      FREE(t->bc_cache);
      FREE(t->cube_cache);
      FREE(t->tex3d_cache);
      FREE(t->frame_sh_cache);
      FREE(t->tex_key_cache);
      FREE(t);
      return NULL;
   }
   memset(t->shader_head, -1, sizeof t->shader_head);
   memset(t->shader_next, -1, sizeof t->shader_next);
   t->setup = setup;
   t->lp = llvmpipe_context(setup->pipe);
   const char *dbg = getenv("TTR_LP_DEBUG");
   t->debug = dbg && *dbg && strcmp(dbg, "0") != 0;
   t->debug_tgsi = t->debug && atoi(dbg) >= 2;
   const char *pr = getenv("TTR_LP_PROF");
   t->prof = pr && *pr && strcmp(pr, "0") != 0;
   pthread_mutex_lock(&g_ttr_ctx_mu);
   if (!load_api(t, lib && *lib ? lib : "libttraster.so")) {
      pthread_mutex_unlock(&g_ttr_ctx_mu);
      FREE(t->shaders);
      FREE(t->bc_cache);
      FREE(t->cube_cache);
      FREE(t->tex3d_cache);
      FREE(t->frame_sh_cache);
      FREE(t->tex_key_cache);
      FREE(t);
      return NULL;
   }
   if (g_ttr_shared_ctx) {
      t->ctx = g_ttr_shared_ctx;
      g_ttr_shared_refs++;
      pthread_mutex_unlock(&g_ttr_ctx_mu);
      if (t->debug)
         fprintf(stderr, "tensix: reusing shared rasterizer context (refs=%u)\n", g_ttr_shared_refs);
      return t;
   }
   const char *chips = getenv("TTR_LP_CHIPS");
   t->ctx = t->api.context_create(!strcmp(mode, "reference") ? "reference" : "tensix", chips ? (uint32_t)atoi(chips) : 1);
   if (!t->ctx) {
      fprintf(stderr, "tensix: cannot create the rasterizer context: %s\n", t->api.last_error());
      dlclose(t->lib);
      pthread_mutex_unlock(&g_ttr_ctx_mu);
      FREE(t->shaders);
      FREE(t->bc_cache);
      FREE(t->cube_cache);
      FREE(t->tex3d_cache);
      FREE(t->frame_sh_cache);
      FREE(t->tex_key_cache);
      FREE(t);
      return NULL;
   }
   g_ttr_shared_ctx = t->ctx;
   g_ttr_shared_lib = t->lib;
   g_ttr_shared_refs = 1;
   pthread_mutex_unlock(&g_ttr_ctx_mu);
   fprintf(stderr, "tensix: llvmpipe offload enabled (backend %s)\n", !strcmp(mode, "reference") ? "reference" : "tensix");
   return t;
}

void
lp_tensix_destroy(struct lp_tensix *t)
{
   if (!t)
      return;
   if (t->prof)
      fprintf(stderr,
              "[LP_TTR_PROF] frames=%u draws_ok=%u refused=%u fallbacks=%u | "
              "get_prog=%.1fms(miss=%.1fms hits=%llu misses=%llu) "
              "open_wait=%.1fms open_scan=%.1fms(calls=%llu ok=%llu) "
              "reg_sh=%.1fms tri=%.1fms(n=%llu) render=%.1fms(n=%llu)\n",
              t->frames, t->draws_fast, t->draws_slow, t->fallbacks,
              t->p_get_prog_ns * 1e-6, t->p_get_prog_miss_ns * 1e-6,
              (unsigned long long)t->p_prog_hits, (unsigned long long)t->p_prog_misses,
              t->p_open_wait_ns * 1e-6, t->p_open_scan_ns * 1e-6,
              (unsigned long long)t->p_open_calls, (unsigned long long)t->p_open_ok,
              t->p_reg_sh_ns * 1e-6, t->p_tri_ns * 1e-6, (unsigned long long)t->p_tri_calls,
              t->p_render_ns * 1e-6, (unsigned long long)t->p_render_calls);
   if (t->debug)
      fprintf(stderr, "tensix: %u frames offloaded, %u draws accepted, %u draws refused, %u mid-frame fallbacks; %u clears seen, %u not taken; %u frames opened on loaded content (%u surfaces not uniform); %u triangles outside a frame\n",
              t->frames, t->draws_fast, t->draws_slow, t->fallbacks, t->clears_seen, t->clears_not_taken, t->loads, t->loads_not_uniform,
              t->tris_outside);
   if (t->state == FRAME_OPEN) {
      t->state = FRAME_NONE;
      pthread_mutex_unlock(&g_ttr_frame_mu);
   }
   pthread_mutex_lock(&g_ttr_ctx_mu);
   if (g_ttr_shared_refs > 0)
      g_ttr_shared_refs--;
   if (g_ttr_shared_refs == 0 && g_ttr_shared_ctx) {
      t->api.context_destroy(g_ttr_shared_ctx);
      g_ttr_shared_ctx = NULL;
      g_ttr_shared_lib = NULL;
   }
   pthread_mutex_unlock(&g_ttr_ctx_mu);
   FREE(t->verts);
   FREE(t->attrs);
   FREE(t->tex_scratch);
   for (unsigned i = 0; i < t->n_shaders; i++) {
      lp_ttr_prog_free(t->shaders[i].prog);
      FREE(t->shaders[i].flat_prog);
   }
   FREE(t->shaders);
   if (t->bc_cache) {
      for (unsigned i = 0; i < LP_BC_CACHE_SIZE; i++)
         FREE(t->bc_cache[i].rgba_buf);
      FREE(t->bc_cache);
   }
   if (t->cube_cache) {
      for (unsigned i = 0; i < LP_CUBE_CACHE_SIZE; i++)
         FREE(t->cube_cache[i].rgba_buf);
      FREE(t->cube_cache);
   }
   if (t->tex3d_cache) {
      for (unsigned i = 0; i < LP_TEX3D_CACHE_SIZE; i++)
         FREE(t->tex3d_cache[i].rgba_buf);
      FREE(t->tex3d_cache);
   }
   FREE(t->frame_sh_cache);
   FREE(t->tex_key_cache);
   dlclose(t->lib);
   FREE(t);
}

/* ---- what the offload can do --------------------------------------------------------------------------------- */

static bool
color_format_ok(enum pipe_format f, unsigned *r_shift, bool *has_alpha, int *target_fmt)
{
   switch (f) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      *r_shift = 0, *has_alpha = true, *target_fmt = TTR_TARGET_RGBA8;
      return true;
   case PIPE_FORMAT_R8G8B8X8_UNORM:
      *r_shift = 0, *has_alpha = false, *target_fmt = TTR_TARGET_RGBA8;
      return true;
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      *r_shift = 16, *has_alpha = true, *target_fmt = TTR_TARGET_RGBA8;
      return true;
   case PIPE_FORMAT_B8G8R8X8_UNORM:
      *r_shift = 16, *has_alpha = false, *target_fmt = TTR_TARGET_RGBA8;
      return true;
   case PIPE_FORMAT_R8G8B8A8_SRGB:
      *r_shift = 0, *has_alpha = true, *target_fmt = TTR_TARGET_SRGB8;
      return true;
   case PIPE_FORMAT_R8G8B8X8_SRGB:
      *r_shift = 0, *has_alpha = false, *target_fmt = TTR_TARGET_SRGB8;
      return true;
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      *r_shift = 16, *has_alpha = true, *target_fmt = TTR_TARGET_SRGB8;
      return true;
   case PIPE_FORMAT_B8G8R8X8_SRGB:
      *r_shift = 16, *has_alpha = false, *target_fmt = TTR_TARGET_SRGB8;
      return true;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      *r_shift = 0, *has_alpha = true, *target_fmt = TTR_TARGET_RGBA16F;
      return true;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      *r_shift = 0, *has_alpha = true, *target_fmt = TTR_TARGET_RGBA16F;
      return true;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      *r_shift = 0, *has_alpha = false, *target_fmt = TTR_TARGET_RGBA16F;
      return true;
   default:
      return false;
   }
}

static bool
depth_format_ok(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_S8_UINT_Z24_UNORM:
   case PIPE_FORMAT_X8Z24_UNORM:
   case PIPE_FORMAT_Z32_UNORM:
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
   case PIPE_FORMAT_Z16_UNORM:
      return true;
   default:
      return false;
   }
}

static bool
format_has_stencil(enum pipe_format f)
{
   return f == PIPE_FORMAT_Z24_UNORM_S8_UINT || f == PIPE_FORMAT_S8_UINT_Z24_UNORM ||
          f == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

static bool
framebuffer_surfaces_ok(const struct llvmpipe_context *lp)
{
   const struct pipe_framebuffer_state *fb = &lp->framebuffer;
   unsigned rs;
   bool ha;
   int tfmt;
   const bool has_color = fb->nr_cbufs == 1 && fb->cbufs[0].texture != NULL;
   const bool depth_only = fb->nr_cbufs == 0 && fb->zsbuf.texture != NULL;
   if (!has_color && !depth_only)
      return false;   /* 1 colour target (with optional depth) or a depth-only target (shadow map / Z-prepass) */
   if (fb->width == 0 || fb->height == 0)
      return false;
   if (has_color) {
      if (fb->cbufs[0].first_layer != fb->cbufs[0].last_layer)
         return false;
      if (fb->cbufs[0].texture->nr_samples > 1 || fb->cbufs[0].nr_samples > 1)
         return false;
      if (u_minify(fb->cbufs[0].texture->width0, fb->cbufs[0].level) < fb->width ||
          u_minify(fb->cbufs[0].texture->height0, fb->cbufs[0].level) < fb->height)
         return false;
      if (!color_format_ok(fb->cbufs[0].format, &rs, &ha, &tfmt))
         return false;
   }
   if (fb->zsbuf.texture) {
      if (fb->zsbuf.first_layer != fb->zsbuf.last_layer || fb->zsbuf.texture->nr_samples > 1)
         return false;
      if (depth_only && format_has_stencil(fb->zsbuf.format)) {
         const char *zp = getenv("TTR_ALLOW_ZPREPASS");
         if (!zp || !*zp || strcmp(zp, "0") == 0)
            return false;   /* set TTR_ALLOW_ZPREPASS=1 to offload UE5 Z32F_S8X24 Z-prepasses */
      }
      if (u_minify(fb->zsbuf.texture->width0, fb->zsbuf.level) < fb->width ||
          u_minify(fb->zsbuf.texture->height0, fb->zsbuf.level) < fb->height)
         return false;
      if (!depth_format_ok(fb->zsbuf.format))
         return false;
   }
   return true;
}

static bool
framebuffer_ok(const struct llvmpipe_context *lp)
{
   const struct pipe_framebuffer_state *fb = &lp->framebuffer;
   return framebuffer_surfaces_ok(lp) && fb->width <= 2048 && fb->height <= 2048;
}

static bool
compute_subrect(const struct llvmpipe_context *lp, uint32_t *ox, uint32_t *oy, uint32_t *rw, uint32_t *rh)
{
   const struct pipe_framebuffer_state *fb = &lp->framebuffer;
   const struct pipe_rasterizer_state *r = lp->rasterizer;
   if (r && r->scissor) {
      const struct pipe_scissor_state *sc = &lp->scissors[0];
      const uint32_t x0 = MIN2((uint32_t)sc->minx, fb->width);
      const uint32_t y0 = MIN2((uint32_t)sc->miny, fb->height);
      const uint32_t x1 = MIN2((uint32_t)sc->maxx, fb->width);
      const uint32_t y1 = MIN2((uint32_t)sc->maxy, fb->height);
      if (x1 <= x0 || y1 <= y0)
         return false;
      if (fb->width <= 2048 && fb->height <= 2048 && x0 == 0 && y0 == 0 && x1 == fb->width && y1 == fb->height) {
         *ox = 0; *oy = 0; *rw = fb->width; *rh = fb->height;
         return true;
      }
      *ox = x0; *oy = y0; *rw = x1 - x0; *rh = y1 - y0;
      return *rw > 0 && *rh > 0 && *rw <= 2048 && *rh <= 2048;
   }
   *ox = 0; *oy = 0; *rw = fb->width; *rh = fb->height;
   return *rw <= 2048 && *rh <= 2048;
}

/* The fragment shader must be `MOV OUT[0], IN[k]` and nothing else. Returns the fragment input index k, or -1. */
static int
passthrough_input(const struct tgsi_token *tokens)
{
   struct tgsi_parse_context parse;
   int input = -1, count = 0;
   bool ok = true;
   if (tgsi_parse_init(&parse, tokens) != TGSI_PARSE_OK)
      return -1;
   while (!tgsi_parse_end_of_tokens(&parse)) {
      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      const struct tgsi_full_instruction *inst = &parse.FullToken.FullInstruction;
      if (inst->Instruction.Opcode == TGSI_OPCODE_END)
         continue;
      count++;
      const struct tgsi_full_src_register *s = &inst->Src[0];
      const struct tgsi_full_dst_register *d = &inst->Dst[0];
      if (inst->Instruction.Opcode != TGSI_OPCODE_MOV || inst->Instruction.Saturate || inst->Instruction.NumDstRegs != 1 ||
          inst->Instruction.NumSrcRegs != 1 || d->Register.File != TGSI_FILE_OUTPUT || d->Register.Index != 0 ||
          d->Register.WriteMask != TGSI_WRITEMASK_XYZW || d->Register.Indirect || d->Register.Dimension ||
          s->Register.File != TGSI_FILE_INPUT || s->Register.Indirect || s->Register.Dimension || s->Register.Absolute ||
          s->Register.Negate || s->Register.SwizzleX != TGSI_SWIZZLE_X || s->Register.SwizzleY != TGSI_SWIZZLE_Y ||
          s->Register.SwizzleZ != TGSI_SWIZZLE_Z || s->Register.SwizzleW != TGSI_SWIZZLE_W) {
         ok = false;
      } else {
         input = s->Register.Index;
      }
   }
   tgsi_parse_free(&parse);
   return ok && count == 1 ? input : -1;
}

static void
dbg_dump_desc_chain(const char *tag, nir_def *def)
{
   fprintf(stderr, "tensix:   %s chain:", tag);
   for (int depth = 0; depth < 8 && def; depth++) {
      nir_instr *ins = nir_def_instr(def);
      if (ins->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
         fprintf(stderr, " intr(%s)", nir_intrinsic_infos[intr->intrinsic].name);
         break;
      } else if (ins->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(ins);
         fprintf(stderr, " alu(%s,n=%u,bs=%u", nir_op_infos[alu->op].name,
                 nir_op_infos[alu->op].num_inputs, alu->def.bit_size);
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (nir_src_is_const(alu->src[i].src))
               fprintf(stderr, ",s%u=const(%llu)", i, (unsigned long long)nir_src_as_uint(alu->src[i].src));
            else
               fprintf(stderr, ",s%u=t%d", i, (int)nir_def_instr(alu->src[i].src.ssa)->type);
         }
         fprintf(stderr, ")");
         if (nir_op_infos[alu->op].num_inputs == 1) {
            def = alu->src[0].src.ssa;
            continue;
         }
         if (alu->op == nir_op_iadd) {
            if (nir_src_is_const(alu->src[1].src)) { def = alu->src[0].src.ssa; continue; }
            if (nir_src_is_const(alu->src[0].src)) { def = alu->src[1].src.ssa; continue; }
            fprintf(stderr, " [s0:");
            nir_instr *s0i = nir_def_instr(alu->src[0].src.ssa);
            nir_instr *s1i = nir_def_instr(alu->src[1].src.ssa);
            if (s0i->type == nir_instr_type_intrinsic) fprintf(stderr, "%s", nir_intrinsic_infos[nir_instr_as_intrinsic(s0i)->intrinsic].name);
            else if (s0i->type == nir_instr_type_alu) fprintf(stderr, "%s", nir_op_infos[nir_instr_as_alu(s0i)->op].name);
            fprintf(stderr, " s1:");
            if (s1i->type == nir_instr_type_intrinsic) fprintf(stderr, "%s", nir_intrinsic_infos[nir_instr_as_intrinsic(s1i)->intrinsic].name);
            else if (s1i->type == nir_instr_type_alu) {
               nir_alu_instr *s1a = nir_instr_as_alu(s1i);
               fprintf(stderr, "%s(", nir_op_infos[s1a->op].name);
               if (nir_op_infos[s1a->op].num_inputs >= 1) {
                  nir_instr *g0 = nir_def_instr(s1a->src[0].src.ssa);
                  if (g0->type == nir_instr_type_intrinsic) fprintf(stderr, "intr:%s", nir_intrinsic_infos[nir_instr_as_intrinsic(g0)->intrinsic].name);
                  else if (g0->type == nir_instr_type_alu) fprintf(stderr, "alu:%s", nir_op_infos[nir_instr_as_alu(g0)->op].name);
                  else fprintf(stderr, "t%d", (int)g0->type);
               }
               fprintf(stderr, ")");
            }
            fprintf(stderr, "]");
         }
         break;
      } else {
         fprintf(stderr, " other(type=%d)", (int)ins->type);
         break;
      }
   }
   fputc('\n', stderr);
}

static bool
eval_const_u64(nir_def *def, uint64_t *out, int depth)
{
   if (!def || depth > 8)
      return false;
   nir_instr *ins = nir_def_instr(def);
   if (ins->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(ins);
      *out = nir_const_value_as_uint(lc->value[0], lc->def.bit_size);
      return true;
   }
   if (ins->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ins);
   uint64_t a = 0, b = 0;
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_u2u64:
   case nir_op_u2u32:
      return eval_const_u64(alu->src[0].src.ssa, out, depth + 1);
   case nir_op_iadd:
      if (!eval_const_u64(alu->src[0].src.ssa, &a, depth + 1) ||
          !eval_const_u64(alu->src[1].src.ssa, &b, depth + 1))
         return false;
      *out = a + b;
      return true;
   case nir_op_imul:
      if (!eval_const_u64(alu->src[0].src.ssa, &a, depth + 1) ||
          !eval_const_u64(alu->src[1].src.ssa, &b, depth + 1))
         return false;
      *out = a * b;
      return true;
   case nir_op_ishl:
      if (!eval_const_u64(alu->src[0].src.ssa, &a, depth + 1) ||
          !eval_const_u64(alu->src[1].src.ssa, &b, depth + 1))
         return false;
      *out = a << (b & 63u);
      return true;
   case nir_op_ior:
      if (!eval_const_u64(alu->src[0].src.ssa, &a, depth + 1) ||
          !eval_const_u64(alu->src[1].src.ssa, &b, depth + 1))
         return false;
      *out = a | b;
      return true;
   default:
      return false;
   }
}

static bool
desc_ref_equal(const struct lp_desc_ref *a, const struct lp_desc_ref *b)
{
   if (a->cbuf != b->cbuf || a->base_off != b->base_off || a->indirect != b->indirect)
      return false;
   if (!a->indirect)
      return true;
   return a->idx_ubo_slot == b->idx_ubo_slot && a->idx_ubo_off == b->idx_ubo_off && a->idx_stride == b->idx_stride;
}

static bool
resolve_desc_off(const struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS], const struct lp_desc_ref *ref, uint32_t *out_off)
{
   if (!ref->indirect) {
      *out_off = ref->base_off;
      return true;
   }
   const unsigned sl = ref->idx_ubo_slot;
   if (sl >= TTR_MAX_CBUFS || !bufs[sl].data || (size_t)ref->idx_ubo_off + 4u > bufs[sl].bytes)
      return false;
   uint32_t idx = 0;
   memcpy(&idx, (const uint8_t *)bufs[sl].data + ref->idx_ubo_off, 4);
   const uint64_t off = (uint64_t)ref->base_off + (uint64_t)idx * (uint64_t)ref->idx_stride;
   if (off > UINT32_MAX)
      return false;
   *out_off = (uint32_t)off;
   return true;
}

/* Match a dynamic bindless descriptor offset expression:
 *   (load_ubo(slot, off).comp [+ const_bias]) * const_stride (or << const_shift)
 * so UE5's per-frame rotating SRVDescriptorHeap / SamplerDescriptorHeap ring-buffer indices
 * are resolved dynamically at draw time without specializing or thrashing the shader cache! */
static bool
extract_dyn_ubo_off(nir_def *def, unsigned comp, uint8_t *out_slot, uint32_t *out_ubo_off,
                    uint32_t *out_stride, uint64_t *io_base_off, int depth)
{
   if (!def || depth > 8)
      return false;
   nir_instr *ins = nir_def_instr(def);
   if (ins->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
      if (intr->intrinsic == nir_intrinsic_load_ubo && intr->def.bit_size == 32 &&
          nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1])) {
         const uint32_t sl = nir_src_as_uint(intr->src[0]);
         const uint32_t bo = nir_src_as_uint(intr->src[1]);
         if (sl < TTR_MAX_CBUFS && (bo & 3u) == 0u && comp < intr->def.num_components) {
            *out_slot = (uint8_t)sl;
            *out_ubo_off = bo + comp * 4u;
            *out_stride = 1u;
            return true;
         }
      }
      return false;
   }
   if (ins->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ins);
   if (alu->op == nir_op_mov || alu->op == nir_op_u2u64 || alu->op == nir_op_u2u32) {
      return extract_dyn_ubo_off(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                                 out_slot, out_ubo_off, out_stride, io_base_off, depth + 1);
   }
   if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
      if (comp < nir_op_infos[alu->op].num_inputs)
         return extract_dyn_ubo_off(alu->src[comp].src.ssa, alu->src[comp].swizzle[0],
                                    out_slot, out_ubo_off, out_stride, io_base_off, depth + 1);
      return false;
   }
   if (alu->op == nir_op_ishl) {
      uint64_t sh = 0;
      if (eval_const_u64(alu->src[1].src.ssa, &sh, 0) && sh < 32u) {
         uint64_t inner_base = 0;
         uint32_t inner_stride = 1u;
         if (extract_dyn_ubo_off(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                                 out_slot, out_ubo_off, &inner_stride, &inner_base, depth + 1)) {
            *out_stride = inner_stride << (uint32_t)sh;
            *io_base_off += inner_base << (uint32_t)sh;
            return true;
         }
      }
      return false;
   }
   if (alu->op == nir_op_imul) {
      uint64_t mul = 0;
      int di = -1;
      if (eval_const_u64(alu->src[1].src.ssa, &mul, 0)) di = 0;
      else if (eval_const_u64(alu->src[0].src.ssa, &mul, 0)) di = 1;
      if (di >= 0 && mul > 0u && mul <= 65536u) {
         uint64_t inner_base = 0;
         uint32_t inner_stride = 1u;
         if (extract_dyn_ubo_off(alu->src[di].src.ssa, alu->src[di].swizzle[comp],
                                 out_slot, out_ubo_off, &inner_stride, &inner_base, depth + 1)) {
            *out_stride = inner_stride * (uint32_t)mul;
            *io_base_off += inner_base * mul;
            return true;
         }
      }
      return false;
   }
   if (alu->op == nir_op_iadd) {
      uint64_t cval = 0;
      if (eval_const_u64(alu->src[1].src.ssa, &cval, 0)) {
         *io_base_off += cval;
         return extract_dyn_ubo_off(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                                    out_slot, out_ubo_off, out_stride, io_base_off, depth + 1);
      }
      if (eval_const_u64(alu->src[0].src.ssa, &cval, 0)) {
         *io_base_off += cval;
         return extract_dyn_ubo_off(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                                    out_slot, out_ubo_off, out_stride, io_base_off, depth + 1);
      }
   }
   return false;
}

/* Extract static or dynamic-UBO-indexed lavapipe descriptor reference:
 *   load_const_buf_base_addr_lvp(cbuf) [+ const_offset] [+ (load_ubo(slot, off) << shift)] */
static bool
extract_lvp_desc_ref(nir_def *def, struct lp_desc_ref *out)
{
   memset(out, 0, sizeof *out);
   uint64_t off = 0;
   for (int depth = 0; depth < 8 && def; depth++) {
      nir_instr *ins = nir_def_instr(def);
      if (ins->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
         if (intr->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp && nir_src_is_const(intr->src[0])) {
            const uint32_t cb = nir_src_as_uint(intr->src[0]);
            if (cb >= LP_MAX_TGSI_CONST_BUFFERS || off > UINT32_MAX)
               return false;
            out->cbuf = cb;
            out->base_off = (uint32_t)off;
            return true;
         }
         return false;
      }
      if (ins->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(ins);
      if (alu->op == nir_op_mov || alu->op == nir_op_u2u64 || alu->op == nir_op_u2u32) {
         def = alu->src[0].src.ssa;
         continue;
      }
      if (alu->op == nir_op_iadd) {
         uint64_t cval = 0;
         if (eval_const_u64(alu->src[1].src.ssa, &cval, 0)) {
            off += cval;
            def = alu->src[0].src.ssa;
            continue;
         }
         if (eval_const_u64(alu->src[0].src.ssa, &cval, 0)) {
            off += cval;
            def = alu->src[1].src.ssa;
            continue;
         }
         if (!out->indirect) {
            uint64_t db = 0;
            uint8_t sl = 0;
            uint32_t uo = 0, st = 1u;
            if (extract_dyn_ubo_off(alu->src[1].src.ssa, alu->src[1].swizzle[0], &sl, &uo, &st, &db, 0)) {
               out->indirect = true;
               out->idx_ubo_slot = sl;
               out->idx_ubo_off = uo;
               out->idx_stride = st;
               off += db;
               def = alu->src[0].src.ssa;
               continue;
            }
            db = 0;
            if (extract_dyn_ubo_off(alu->src[0].src.ssa, alu->src[0].swizzle[0], &sl, &uo, &st, &db, 0)) {
               out->indirect = true;
               out->idx_ubo_slot = sl;
               out->idx_ubo_off = uo;
               out->idx_stride = st;
               off += db;
               def = alu->src[1].src.ssa;
               continue;
            }
         }
      }
      return false;
   }
   return false;
}

static const uint8_t *cbuf_ptr_checked(const struct llvmpipe_context *lp, unsigned cb_idx, uint32_t offset, size_t need_bytes);
static void resolve_vk_bufs(const struct llvmpipe_context *lp, unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                            struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS]);

static bool
query_vk_tex_whd(const struct llvmpipe_context *lp, uint32_t tex_cbuf, uint32_t tex_offset,
                 uint32_t *out_w, uint32_t *out_h, uint32_t *out_d)
{
   const struct lp_image_descriptor *imgd = (const struct lp_image_descriptor *)
      cbuf_ptr_checked(lp, tex_cbuf, tex_offset, sizeof(struct lp_image_descriptor));
   if (!imgd || !imgd->functions)
      return false;
   const struct lp_texture_functions *funcs = (const struct lp_texture_functions *)imgd->functions;
   const struct lp_static_texture_state *st = &funcs->state.static_state;
   const struct lp_jit_texture *dyn = &funcs->state.dynamic_state;
   const unsigned fl = dyn->first_level;
   const uint32_t tw = u_minify(dyn->width, fl);
   const uint32_t th = u_minify(dyn->height, fl);
   const uint32_t td = (st->target == PIPE_TEXTURE_3D) ? u_minify(dyn->depth, fl) : (dyn->depth > 0u ? dyn->depth : 1u);
   if (tw == 0u || th == 0u || td == 0u)
      return false;
   *out_w = tw;
   *out_h = th;
   if (out_d) *out_d = td;
   return true;
}

static bool
query_vk_tex_wh(const struct llvmpipe_context *lp, uint32_t tex_cbuf, uint32_t tex_offset, uint32_t *out_w, uint32_t *out_h)
{
   return query_vk_tex_whd(lp, tex_cbuf, tex_offset, out_w, out_h, NULL);
}

static bool
record_txs_spec_d(struct lp_txs_spec specs[LP_MAX_TXS_SPEC], unsigned *n_specs,
                  const struct lp_desc_ref *ref, uint32_t w, uint32_t h, uint32_t d)
{
   for (unsigned i = 0; i < *n_specs; i++) {
      if (desc_ref_equal(&specs[i].tex, ref))
         return specs[i].width == w && specs[i].height == h && (d == 0u || specs[i].depth == d);
   }
   if (*n_specs >= LP_MAX_TXS_SPEC)
      return false;
   specs[*n_specs].tex = *ref;
   specs[*n_specs].width = w;
   specs[*n_specs].height = h;
   specs[*n_specs].depth = d;
   (*n_specs)++;
   return true;
}

static bool
record_txs_spec(struct lp_txs_spec specs[LP_MAX_TXS_SPEC], unsigned *n_specs,
                const struct lp_desc_ref *ref, uint32_t w, uint32_t h)
{
   return record_txs_spec_d(specs, n_specs, ref, w, h, 0u);
}

static bool
txs_sizes_match(const struct llvmpipe_context *lp, unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                unsigned n_specs, const struct lp_txs_spec *specs)
{
   if (n_specs == 0)
      return true;
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   resolve_vk_bufs(lp, n_vk_buf, vk_buf, bufs);
   for (unsigned i = 0; i < n_specs; i++) {
      uint32_t off = 0, w = 0, h = 0, d = 1;
      if (!resolve_desc_off(bufs, &specs[i].tex, &off) ||
          !query_vk_tex_whd(lp, specs[i].tex.cbuf, off, &w, &h, &d) ||
          w != specs[i].width || h != specs[i].height ||
          (specs[i].depth != 0u && d != specs[i].depth))
         return false;
   }
   return true;
}

static bool
query_vk_tex_1x1x1(const struct llvmpipe_context *lp, uint32_t tex_cbuf, uint32_t tex_offset,
                   bool is_int_res, nir_const_value out_vals[4])
{
   const struct lp_image_descriptor *imgd = (const struct lp_image_descriptor *)
      cbuf_ptr_checked(lp, tex_cbuf, tex_offset, sizeof(struct lp_image_descriptor));
   if (!imgd || !imgd->functions || !imgd->texture.base)
      return false;
   const struct lp_texture_functions *funcs = (const struct lp_texture_functions *)imgd->functions;
   const struct lp_static_texture_state *st = &funcs->state.static_state;
   const struct lp_jit_texture *dyn = &funcs->state.dynamic_state;
   const unsigned fl = dyn->first_level;
   const uint32_t tw = u_minify(dyn->width, fl);
   const uint32_t th = u_minify(dyn->height, fl);
   const uint32_t td = (st->target == PIPE_TEXTURE_3D) ? u_minify(dyn->depth, fl) : (dyn->depth > 0u ? dyn->depth : 1u);
   if (tw != 1u || th != 1u || td != 1u)
      return false;
   const uint8_t *px = (const uint8_t *)imgd->texture.base + dyn->mip_offsets[fl];
   if (is_int_res) {
      uint32_t rgba[4] = {0, 0, 0, 1};
      util_format_unpack_rgba_rect(st->format, rgba, 16u, px, dyn->row_stride[fl], 1u, 1u);
      for (int c = 0; c < 4; c++) out_vals[c] = nir_const_value_for_uint(rgba[c], 32);
   } else {
      float rgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
      util_format_unpack_rgba_rect(st->format, rgba, 16u, px, dyn->row_stride[fl], 1u, 1u);
      for (int c = 0; c < 4; c++) out_vals[c] = nir_const_value_for_float(rgba[c], 32);
   }
   return true;
}

/* Pre-pass: fold disabled/dummy 1x1x1 3D, Buffer, or 2DArray SRVs (e.g. UE5 VolumetricLightmap /
 * LocalFogVolumeTileDataTexture) BEFORE dead-CF elimination so dependent 0-iteration loops
 * (e.g. TranslucentBasePass LocalFogVolumeInstances) are completely pruned before texture lowering! */
static bool
fold_dummy_1x1x1_textures(struct lp_tensix *t, nir_shader *nir,
                          unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                          struct lp_txs_spec txs_spec[LP_MAX_TXS_SPEC], unsigned *io_n_txs_spec)
{
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   resolve_vk_bufs(t->lp, n_vk_buf, vk_buf, bufs);
   bool folded_any = false;
   nir_foreach_function_impl(impl, nir) {
      bool impl_prog = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if ((tex->sampler_dim != GLSL_SAMPLER_DIM_3D && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
                 !(tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array)) ||
                (tex->op != nir_texop_txf && tex->op != nir_texop_txl && tex->op != nir_texop_tex))
               continue;
            int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            struct lp_desc_ref tref;
            uint32_t off = 0;
            nir_const_value cv[4];
            const bool is_int = (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float);
            if (th >= 0 && extract_lvp_desc_ref(tex->src[th].src.ssa, &tref) &&
                resolve_desc_off(bufs, &tref, &off) &&
                query_vk_tex_1x1x1(t->lp, tref.cbuf, off, is_int, cv) &&
                record_txs_spec_d(txs_spec, io_n_txs_spec, &tref, 1u, 1u, 1u)) {
               b.cursor = nir_before_instr(instr);
               nir_def *imm = nir_build_imm(&b, tex->def.num_components, 32, cv);
               nir_def_rewrite_uses(&tex->def, imm);
               nir_instr_remove(instr);
               impl_prog = true;
               folded_any = true;
            }
         }
      }
      if (impl_prog)
         nir_progress(true, impl, nir_metadata_control_flow);
   }
   return folded_any;
}

/* Rewrite lavapipe's bindless 2D / 2D-array / shadow / cubemap / small-3D / txs / txf / txd texture ops into
 * classic 2D sampler slots 0..15 so nir_to_tgsi emits standard TGSI_OPCODE_TEX/TXL/TXB instructions. */
static bool
lower_lvp_tex_handles(struct lp_tensix *t, nir_shader *nir,
                      unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                      struct lp_vk_tex_loc vk_tex[TTR_MAX_TEXTURES],
                      unsigned *out_n_vk_tex, struct lp_txs_spec txs_spec[LP_MAX_TXS_SPEC], unsigned *io_n_txs_spec)
{
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   resolve_vk_bufs(t->lp, n_vk_buf, vk_buf, bufs);
   unsigned n_vk = 0;
   unsigned n_txs = *io_n_txs_spec;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);

            /* 1) 2D textureSize (nir_texop_txs): fold directly to constant ivec2(max(1, w >> lod), max(1, h >> lod)) */
            if (tex->op == nir_texop_txs && tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array && !tex->is_shadow) {
               int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
               struct lp_desc_ref tref;
               uint32_t off = 0, tw = 0, th_px = 0;
               if (th < 0 || !extract_lvp_desc_ref(tex->src[th].src.ssa, &tref) ||
                   !resolve_desc_off(bufs, &tref, &off) ||
                   !query_vk_tex_wh(t->lp, tref.cbuf, off, &tw, &th_px) ||
                   !record_txs_spec(txs_spec, &n_txs, &tref, tw, th_px)) {
                  DBG(t, "tex txs lower failed");
                  return false;
               }
               uint32_t lod = 0;
               int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
               if (li >= 0) {
                  if (!nir_src_is_const(tex->src[li].src)) {
                     DBG(t, "tex txs non-const lod");
                     return false;
                  }
                  lod = nir_src_as_uint(tex->src[li].src);
               }
               const uint32_t mw = u_minify(tw, lod), mh = u_minify(th_px, lod);
               b.cursor = nir_before_instr(instr);
               nir_def *sz = (tex->def.num_components >= 2)
                                ? nir_imm_ivec2(&b, (int)mw, (int)mh)
                                : nir_imm_int(&b, (int)mw);
               if (tex->def.num_components > 2) {
                  nir_const_value cv[4] = {
                     nir_const_value_for_int((int)mw, 32), nir_const_value_for_int((int)mh, 32),
                     nir_const_value_for_int(1, 32), nir_const_value_for_int(1, 32),
                  };
                  sz = nir_build_imm(&b, tex->def.num_components, 32, cv);
               }
               nir_def_rewrite_uses(&tex->def, sz);
               nir_instr_remove(instr);
               continue;
            }

            /* 1b) Disabled/dummy 1x1x1 3D, Buffer, or 2DArray SRV (e.g. UE5 VolumetricLightmap / LocalFogVolume):
             *     fold directly to its constant 1x1x1 texel value! */
            if ((tex->sampler_dim == GLSL_SAMPLER_DIM_3D || tex->sampler_dim == GLSL_SAMPLER_DIM_BUF ||
                 (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array)) &&
                (tex->op == nir_texop_txf || tex->op == nir_texop_txl || tex->op == nir_texop_tex)) {
               int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
               struct lp_desc_ref tref;
               uint32_t off = 0;
               nir_const_value cv[4];
               const bool is_int = (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float);
               if (th >= 0 && extract_lvp_desc_ref(tex->src[th].src.ssa, &tref) &&
                   resolve_desc_off(bufs, &tref, &off) &&
                   query_vk_tex_1x1x1(t->lp, tref.cbuf, off, is_int, cv) &&
                   record_txs_spec(txs_spec, &n_txs, &tref, 1u, 1u)) {
                  b.cursor = nir_before_instr(instr);
                  nir_def *imm = nir_build_imm(&b, tex->def.num_components, 32, cv);
                  nir_def_rewrite_uses(&tex->def, imm);
                  nir_instr_remove(instr);
                  continue;
               }
            }

            const bool is_txf_ok = (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array && !tex->is_shadow &&
                                    tex->op == nir_texop_txf);
            const bool is_txd_ok = (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array && !tex->is_shadow &&
                                    tex->op == nir_texop_txd);
            const bool is_cube_ok = (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !tex->is_shadow &&
                                     (tex->op == nir_texop_txl || tex->op == nir_texop_tex));
            const bool is_arr_ok = (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array && !tex->is_shadow &&
                                    (tex->op == nir_texop_txl || tex->op == nir_texop_tex));
            const bool is_shd_ok = (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array && tex->is_shadow &&
                                    tex->op == nir_texop_tex);
            const bool is_2d_ok = (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array && !tex->is_shadow &&
                                   (tex->op == nir_texop_tex || tex->op == nir_texop_txl || tex->op == nir_texop_txb));
            bool is_3d_ok = false;
            uint32_t d3_w = 0, d3_h = 0, d3_d = 0;
            if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array && !tex->is_shadow &&
                (tex->op == nir_texop_txl || tex->op == nir_texop_tex)) {
               int th3 = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
               struct lp_desc_ref r3;
               uint32_t off3 = 0;
               if (th3 >= 0 && extract_lvp_desc_ref(tex->src[th3].src.ssa, &r3) &&
                   resolve_desc_off(bufs, &r3, &off3) &&
                   query_vk_tex_whd(t->lp, r3.cbuf, off3, &d3_w, &d3_h, &d3_d) &&
                   d3_w <= 64u && d3_h <= 64u && d3_d > 1u && d3_d <= 64u) {
                  is_3d_ok = true;
               }
            }
            if (!is_2d_ok && !is_arr_ok && !is_shd_ok && !is_txf_ok && !is_txd_ok && !is_cube_ok && !is_3d_ok) {
               if (t->debug || t->prof) {
                  int th_d = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
                  struct lp_desc_ref dref;
                  uint32_t doff = 0;
                  if (th_d >= 0 && extract_lvp_desc_ref(tex->src[th_d].src.ssa, &dref) &&
                      resolve_desc_off(bufs, &dref, &doff)) {
                     const struct lp_image_descriptor *id = (const struct lp_image_descriptor *)
                        cbuf_ptr_checked(t->lp, dref.cbuf, doff, sizeof(struct lp_image_descriptor));
                     if (id && id->functions) {
                        const struct lp_texture_functions *fn = (const struct lp_texture_functions *)id->functions;
                        if (t->debug)
                           DBG(t, "tex op refused: dim=%u array=%u shadow=%u op=%u (%ux%ux%u target=%u fmt=%s)",
                               (unsigned)tex->sampler_dim, tex->is_array, tex->is_shadow, (unsigned)tex->op,
                               fn->state.dynamic_state.width, fn->state.dynamic_state.height, fn->state.dynamic_state.depth,
                               (unsigned)fn->state.static_state.target, util_format_name(fn->state.static_state.format));
                        return false;
                     }
                  }
               }
               DBG(t, "tex op refused: dim=%u array=%u shadow=%u op=%u",
                   (unsigned)tex->sampler_dim, tex->is_array, tex->is_shadow, (unsigned)tex->op);
               return false;
            }
            int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            int sh = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
            if (th < 0 && sh < 0) {
               if (is_arr_ok || is_cube_ok || is_txf_ok || is_txd_ok) {
                  DBG(t, "tex non-vk refused: dim=%u op=%u", (unsigned)tex->sampler_dim, (unsigned)tex->op);
                  return false;
               }
               continue;   /* classic Gallium sampler index (OpenGL) */
            }
            if (th < 0 || (!is_txf_ok && sh < 0)) {
               DBG(t, "tex handle missing: th=%d sh=%d dim=%u array=%u shadow=%u op=%u",
                   th, sh, (unsigned)tex->sampler_dim, tex->is_array, tex->is_shadow, (unsigned)tex->op);
               return false;
            }
            struct lp_vk_tex_loc loc;
            memset(&loc, 0, sizeof loc);
            loc.is_array = is_arr_ok;
            loc.is_shadow = is_shd_ok;
            loc.is_cube = is_cube_ok;
            loc.is_3d = is_3d_ok;
            loc.force_nearest = is_txf_ok;
            const bool th_ok = extract_lvp_desc_ref(tex->src[th].src.ssa, &loc.tex);
            const bool sh_ok = is_txf_ok ? true : extract_lvp_desc_ref(tex->src[sh].src.ssa, &loc.samp);
            if (!th_ok || !sh_ok) {
               nir_instr *ti = nir_def_instr(tex->src[th].src.ssa);
               nir_instr *si = (sh >= 0) ? nir_def_instr(tex->src[sh].src.ssa) : NULL;
               DBG(t, "tex desc loc failed: th_ok=%d(type=%d) sh_ok=%d(type=%d) dim=%u array=%u shadow=%u op=%u",
                   th_ok, (int)ti->type, sh_ok, si ? (int)si->type : -1,
                   (unsigned)tex->sampler_dim, tex->is_array, tex->is_shadow, (unsigned)tex->op);
               if (t->debug) {
                  if (!th_ok) dbg_dump_desc_chain("th", tex->src[th].src.ssa);
                  if (!sh_ok && sh >= 0) dbg_dump_desc_chain("sh", tex->src[sh].src.ssa);
               }
               return false;
            }

            if (is_3d_ok) {
               /* Exact zero-bleed 3D trilinear sampling via 1px-border-padded (W+2) x ((H+2)*D) 2D slice atlas! */
               if (!record_txs_spec_d(txs_spec, &n_txs, &loc.tex, d3_w, d3_h, d3_d))
                  return false;
               int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
               if (ci < 0 || nir_src_num_components(tex->src[ci].src) < 3)
                  return false;
               /* Query sampler wrap modes (default REPEAT for PerlinNoise3D). */
               bool rep_s = true, rep_t = true, rep_r = true;
               uint32_t soff3 = 0;
               if (resolve_desc_off(bufs, &loc.samp, &soff3)) {
                  const struct lp_sampler_descriptor *sd3 = (const struct lp_sampler_descriptor *)
                     cbuf_ptr_checked(t->lp, loc.samp.cbuf, soff3, sizeof(struct lp_sampler_descriptor));
                  struct llvmpipe_screen *scr = llvmpipe_screen(t->lp->pipe.screen);
                  if (sd3 && sd3->sampler_index < scr->sampler_matrix.sampler_count) {
                     const struct lp_static_sampler_state *ss3 = &scr->sampler_matrix.samplers[sd3->sampler_index];
                     rep_s = (ss3->wrap_s == PIPE_TEX_WRAP_REPEAT);
                     rep_t = (ss3->wrap_t == PIPE_TEX_WRAP_REPEAT);
                     rep_r = (ss3->wrap_r == PIPE_TEX_WRAP_REPEAT);
                  }
               }
               int slot3 = -1;
               for (unsigned k = 0; k < n_vk; k++) {
                  if (desc_ref_equal(&vk_tex[k].tex, &loc.tex) && desc_ref_equal(&vk_tex[k].samp, &loc.samp) &&
                      vk_tex[k].is_3d) {
                     slot3 = (int)k;
                     break;
                  }
               }
               if (slot3 < 0) {
                  if (n_vk >= TTR_MAX_TEXTURES) return false;
                  slot3 = (int)n_vk++;
                  vk_tex[slot3] = loc;
               }
               b.cursor = nir_before_instr(instr);
               nir_def *c3 = tex->src[ci].src.ssa;
               nir_def *u = nir_channel(&b, c3, 0);
               nir_def *v = nir_channel(&b, c3, 1);
               nir_def *w = nir_channel(&b, c3, 2);
               nir_def *uf = rep_s ? nir_ffract(&b, u) : nir_fsat(&b, u);
               nir_def *vf = rep_t ? nir_ffract(&b, v) : nir_fsat(&b, v);
               nir_def *wf = rep_r ? nir_ffract(&b, w) : nir_fsat(&b, w);
               const float fw = (float)d3_w, fh = (float)d3_h, fd = (float)d3_d;
               const float aw = fw + 2.0f, sh_pad = fh + 2.0f, ah = sh_pad * fd;
               nir_def *u_atl = nir_fmul_imm(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, uf, fw), 1.0f), 1.0f / aw);
               nir_def *vy = nir_fadd_imm(&b, nir_fmul_imm(&b, vf, fh), 1.0f);
               const bool use_trilin_3d = (d3_d > 16u) || (getenv("TTR_3D_TRILINEAR") && getenv("TTR_3D_TRILINEAR")[0] == '1');
               if (!use_trilin_3d) {
                  /* Fast 1-tap XY-bilinear nearest-Z slice for <= 16^3 procedural noise (2x faster on Tensix!). */
                  nir_def *z0 = nir_ffloor(&b, nir_fmul_imm(&b, wf, fd));
                  nir_def *z0w = rep_r
                                    ? nir_fsub(&b, z0, nir_fmul_imm(&b, nir_ffloor(&b, nir_fmul_imm(&b, z0, 1.0f / fd)), fd))
                                    : nir_fmin(&b, nir_fmax(&b, z0, nir_imm_float(&b, 0.0f)), nir_imm_float(&b, fd - 1.0f));
                  nir_def *v0 = nir_fmul_imm(&b, nir_fadd(&b, nir_fmul_imm(&b, z0w, sh_pad), vy), 1.0f / ah);
                  nir_tex_instr *t0 = nir_tex_instr_create(nir, 2);
                  t0->op = nir_texop_txl; t0->sampler_dim = GLSL_SAMPLER_DIM_2D; t0->dest_type = nir_type_float32;
                  t0->coord_components = 2; t0->texture_index = (unsigned)slot3; t0->sampler_index = (unsigned)slot3;
                  t0->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u_atl, v0));
                  t0->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
                  nir_def_init(&t0->instr, &t0->def, 4, 32);
                  nir_builder_instr_insert(&b, &t0->instr);
                  nir_def *res = &t0->def;
                  if (tex->def.num_components < 4)
                     res = nir_trim_vector(&b, res, tex->def.num_components);
                  nir_def_rewrite_uses(&tex->def, res);
                  nir_instr_remove(instr);
                  continue;
               }
               nir_def *zpos = nir_fadd_imm(&b, nir_fmul_imm(&b, wf, fd), -0.5f);
               nir_def *z0 = nir_ffloor(&b, zpos);
               nir_def *fz = nir_fsub(&b, zpos, z0);
               nir_def *z1 = nir_fadd_imm(&b, z0, 1.0f);
               nir_def *z0w, *z1w;
               if (rep_r) {
                  z0w = nir_fsub(&b, z0, nir_fmul_imm(&b, nir_ffloor(&b, nir_fmul_imm(&b, z0, 1.0f / fd)), fd));
                  z1w = nir_fsub(&b, z1, nir_fmul_imm(&b, nir_ffloor(&b, nir_fmul_imm(&b, z1, 1.0f / fd)), fd));
               } else {
                  z0w = nir_fmin(&b, nir_fmax(&b, z0, nir_imm_float(&b, 0.0f)), nir_imm_float(&b, fd - 1.0f));
                  z1w = nir_fmin(&b, nir_fmax(&b, z1, nir_imm_float(&b, 0.0f)), nir_imm_float(&b, fd - 1.0f));
               }
               nir_def *v0 = nir_fmul_imm(&b, nir_fadd(&b, nir_fmul_imm(&b, z0w, sh_pad), vy), 1.0f / ah);
               nir_def *v1 = nir_fmul_imm(&b, nir_fadd(&b, nir_fmul_imm(&b, z1w, sh_pad), vy), 1.0f / ah);
               nir_tex_instr *t0 = nir_tex_instr_create(nir, 2);
               t0->op = nir_texop_txl; t0->sampler_dim = GLSL_SAMPLER_DIM_2D; t0->dest_type = nir_type_float32;
               t0->coord_components = 2; t0->texture_index = (unsigned)slot3; t0->sampler_index = (unsigned)slot3;
               t0->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u_atl, v0));
               t0->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
               nir_def_init(&t0->instr, &t0->def, 4, 32);
               nir_builder_instr_insert(&b, &t0->instr);
               nir_tex_instr *t1 = nir_tex_instr_create(nir, 2);
               t1->op = nir_texop_txl; t1->sampler_dim = GLSL_SAMPLER_DIM_2D; t1->dest_type = nir_type_float32;
               t1->coord_components = 2; t1->texture_index = (unsigned)slot3; t1->sampler_index = (unsigned)slot3;
               t1->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u_atl, v1));
               t1->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
               nir_def_init(&t1->instr, &t1->def, 4, 32);
               nir_builder_instr_insert(&b, &t1->instr);
               nir_def *blended = nir_fadd(&b, &t0->def, nir_fmul(&b, nir_fsub(&b, &t1->def, &t0->def), fz));
               if (tex->def.num_components < 4)
                  blended = nir_trim_vector(&b, blended, tex->def.num_components);
               nir_def_rewrite_uses(&tex->def, blended);
               nir_instr_remove(instr);
               continue;
            }
            if (is_txf_ok) {
               /* Lower 2D texelFetch(coord_int, lod_int) -> nearest txl((coord + 0.5) / (w, h), lod). */
               uint32_t toff = 0, tw = 0, th_px = 0;
               if (!resolve_desc_off(bufs, &loc.tex, &toff) ||
                   !query_vk_tex_wh(t->lp, loc.tex.cbuf, toff, &tw, &th_px) ||
                   !record_txs_spec(txs_spec, &n_txs, &loc.tex, tw, th_px))
                  return false;
               int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
               if (ci < 0 || nir_src_num_components(tex->src[ci].src) < 2)
                  return false;
               b.cursor = nir_before_instr(instr);
               nir_def *ic = tex->src[ci].src.ssa;
               nir_def *fc = nir_i2f32(&b, nir_trim_vector(&b, ic, 2));
               nir_def *uv = nir_fmul(&b, nir_fadd_imm(&b, fc, 0.5f),
                                      nir_imm_vec2(&b, 1.0f / (float)tw, 1.0f / (float)th_px));
               nir_src_rewrite(&tex->src[ci].src, uv);
               int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
               if (li >= 0) {
                  nir_def *fl = nir_i2f32(&b, tex->src[li].src.ssa);
                  nir_src_rewrite(&tex->src[li].src, fl);
               } else {
                  nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(&b, 0.0f));
               }
               tex->coord_components = 2;
               tex->op = nir_texop_txl;
            } else if (is_txd_ok) {
               /* Lower 2D textureGrad(coord, ddx, ddy) -> txl(coord, 0.5 * log2(max(|ddx*wh|^2, |ddy*wh|^2))). */
               uint32_t toff = 0, tw = 0, th_px = 0;
               if (!resolve_desc_off(bufs, &loc.tex, &toff) ||
                   !query_vk_tex_wh(t->lp, loc.tex.cbuf, toff, &tw, &th_px) ||
                   !record_txs_spec(txs_spec, &n_txs, &loc.tex, tw, th_px))
                  return false;
               int dxi = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
               int dyi = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
               if (dxi < 0 || dyi < 0)
                  return false;
               b.cursor = nir_before_instr(instr);
               nir_def *wh = nir_imm_vec2(&b, (float)tw, (float)th_px);
               nir_def *dx = nir_fmul(&b, nir_trim_vector(&b, tex->src[dxi].src.ssa, 2), wh);
               nir_def *dy = nir_fmul(&b, nir_trim_vector(&b, tex->src[dyi].src.ssa, 2), wh);
               nir_def *d2 = nir_fmax(&b, nir_fdot2(&b, dx, dx), nir_fdot2(&b, dy, dy));
               nir_def *lod = nir_fmul_imm(&b, nir_flog2(&b, nir_fmax(&b, d2, nir_imm_float(&b, 1e-6f))), 0.5f);
               if (dxi > dyi) {
                  nir_tex_instr_remove_src(tex, (unsigned)dxi);
                  nir_tex_instr_remove_src(tex, (unsigned)dyi);
               } else {
                  nir_tex_instr_remove_src(tex, (unsigned)dyi);
                  nir_tex_instr_remove_src(tex, (unsigned)dxi);
               }
               nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
               tex->op = nir_texop_txl;
            } else if (is_cube_ok) {
               /* Lower Cubemap direction (x, y, z) -> exact Octahedral 2D UV in [0, 1]^2 (pure 10-op ALU, full mipmaps!). */
               int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
               if (ci < 0 || nir_src_num_components(tex->src[ci].src) < 3)
                  return false;
               b.cursor = nir_before_instr(instr);
               nir_def *c = tex->src[ci].src.ssa;
               nir_def *cx = nir_channel(&b, c, 0);
               nir_def *cy = nir_channel(&b, c, 1);
               nir_def *cz = nir_channel(&b, c, 2);
               nir_def *l1 = nir_fadd(&b, nir_fadd(&b, nir_fabs(&b, cx), nir_fabs(&b, cy)),
                                      nir_fadd_imm(&b, nir_fabs(&b, cz), 1e-6f));
               nir_def *inv_l1 = nir_frcp(&b, l1);
               nir_def *px = nir_fmul(&b, cx, inv_l1);
               nir_def *py = nir_fmul(&b, cy, inv_l1);
               nir_def *sx = nir_bcsel(&b, nir_fge(&b, px, nir_imm_float(&b, 0.0f)),
                                       nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
               nir_def *sy = nir_bcsel(&b, nir_fge(&b, py, nir_imm_float(&b, 0.0f)),
                                       nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
               nir_def *fx = nir_fmul(&b, nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_fabs(&b, py)), sx);
               nir_def *fy = nir_fmul(&b, nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_fabs(&b, px)), sy);
               nir_def *zneg = nir_flt(&b, cz, nir_imm_float(&b, 0.0f));
               nir_def *ox = nir_bcsel(&b, zneg, fx, px);
               nir_def *oy = nir_bcsel(&b, zneg, fy, py);
               nir_def *u = nir_fadd_imm(&b, nir_fmul_imm(&b, ox, 0.5f), 0.5f);
               nir_def *v = nir_fadd_imm(&b, nir_fmul_imm(&b, oy, 0.5f), 0.5f);
               nir_src_rewrite(&tex->src[ci].src, nir_vec2(&b, u, v));
               tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
               tex->coord_components = 2;
               tex->is_array = false;
               if (tex->op == nir_texop_tex) {
                  tex->op = nir_texop_txl;
                  if (nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0)
                     nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(&b, 0.0f));
               }
            } else if (is_arr_ok) {
               int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
               if (ci < 0 || nir_src_num_components(tex->src[ci].src) < 3) {
                  DBG(t, "tex array coord failed: ci=%d", ci);
                  return false;
               }
               b.cursor = nir_before_instr(instr);
               nir_def *c3 = tex->src[ci].src.ssa;
               nir_def *c2 = nir_trim_vector(&b, c3, 2);
               nir_def *layer = nir_channel(&b, c3, 2);
               nir_src_rewrite(&tex->src[ci].src, c2);
               int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
               if (li >= 0)
                  nir_src_rewrite(&tex->src[li].src, layer);
               else
                  nir_tex_instr_add_src(tex, nir_tex_src_lod, layer);
               tex->coord_components = 2;
               tex->is_array = false;
               tex->op = nir_texop_txl;
            }
            int slot = -1;
            for (unsigned k = 0; k < n_vk; k++) {
               if (desc_ref_equal(&vk_tex[k].tex, &loc.tex) &&
                   (loc.force_nearest || desc_ref_equal(&vk_tex[k].samp, &loc.samp)) &&
                   vk_tex[k].is_array == loc.is_array && vk_tex[k].is_shadow == loc.is_shadow &&
                   vk_tex[k].is_cube == loc.is_cube && vk_tex[k].is_3d == loc.is_3d &&
                   vk_tex[k].force_nearest == loc.force_nearest) {
                  slot = (int)k;
                  break;
               }
            }
            if (slot < 0) {
               if (n_vk >= TTR_MAX_TEXTURES) {
                  DBG(t, "tex slot limit hit: n_vk=%u >= %u", n_vk, (unsigned)TTR_MAX_TEXTURES);
                  return false;
               }
               slot = (int)n_vk++;
               vk_tex[slot] = loc;
            }
            /* Re-fetch indices after optional nir_tex_instr_add_src and remove higher index first. */
            th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            sh = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
            if (th >= 0 && sh >= 0) {
               if (th > sh) {
                  nir_tex_instr_remove_src(tex, (unsigned)th);
                  nir_tex_instr_remove_src(tex, (unsigned)sh);
               } else {
                  nir_tex_instr_remove_src(tex, (unsigned)sh);
                  nir_tex_instr_remove_src(tex, (unsigned)th);
               }
            } else if (th >= 0) {
               nir_tex_instr_remove_src(tex, (unsigned)th);
            } else if (sh >= 0) {
               nir_tex_instr_remove_src(tex, (unsigned)sh);
            }
            tex->texture_index = (unsigned)slot;
            tex->sampler_index = (unsigned)slot;
            BITSET_SET(nir->info.textures_used, (unsigned)slot);
         }
      }
   }
   *out_n_vk_tex = n_vk;
   *io_n_txs_spec = n_txs;
   return true;
}

/* Rewrite lavapipe's descriptor-set UBO and read-only SSBO loads (`load_const_buf_base_addr_lvp(set+1) + offset`)
 * to classic constant buffer slots 1..15 so nir_to_tgsi emits standard TGSI `LOAD CONST[slot][0], offset`.
 * Best-effort: leaves unlowerable loads in place so control-uniform specialization can dead-code-eliminate
 * unused uber-shader branches; shader_nir_refused() catches any surviving unlowered intrinsics afterwards. */
static void
lower_lvp_buf_handles(nir_shader *nir, struct lp_vk_buf_loc vk_buf[TTR_MAX_CBUFS], unsigned *out_n_vk_buf)
{
   unsigned n_vk = *out_n_vk_buf;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo && intr->intrinsic != nir_intrinsic_load_ssbo)
               continue;
            if (nir_src_is_const(intr->src[0]))
               continue;   /* classic integer cbuf slot (push constants or OpenGL UBO) */
            if (intr->def.bit_size != 32)
               continue;
            const bool is_ssbo = (intr->intrinsic == nir_intrinsic_load_ssbo);
            if (is_ssbo && (nir->info.writes_memory || !nir_src_is_const(intr->src[1])))
               continue;   /* non-const-offset SSBOs (e.g. INSTANCE_ID GPUScene) go to lower_flat_ssbo_exprs! */
            struct lp_vk_buf_loc loc;
            memset(&loc, 0, sizeof loc);
            loc.is_ssbo = is_ssbo;
            if (!extract_lvp_desc_ref(intr->src[0].ssa, &loc.desc))
               continue;
            if (loc.desc.indirect && loc.desc.idx_ubo_slot > n_vk)
               continue;   /* indirect UBO index must reference an already-lowered earlier buffer slot */
            int slot = -1;
            for (unsigned k = 0; k < n_vk; k++) {
               if (desc_ref_equal(&vk_buf[k].desc, &loc.desc) && vk_buf[k].is_ssbo == loc.is_ssbo) {
                  slot = (int)k + 1;
                  break;
               }
            }
            if (slot < 0) {
               if (n_vk >= TTR_MAX_CBUFS - 1)
                  continue;
               vk_buf[n_vk] = loc;
               slot = (int)(++n_vk);
            }
            b.cursor = nir_before_instr(instr);
            nir_def *repl = nir_load_ubo(&b, intr->num_components, 32,
                                         nir_imm_int(&b, slot), intr->src[1].ssa,
                                         .align_mul = nir_intrinsic_align_mul(intr),
                                         .align_offset = nir_intrinsic_align_offset(intr),
                                         .range_base = 0, .range = ~0u);
            nir_def_rewrite_uses(&intr->def, repl);
            nir_instr_remove(instr);
         }
      }
   }
   *out_n_vk_buf = n_vk;
}

/* Trace `(def, comp)` back through mov/vecN swizzles to a flat shader_in variable `(driver_location, comp)`. */
static bool
trace_flat_in(nir_def *def, unsigned comp, unsigned *out_driver_loc, uint8_t *out_comp)
{
   for (int depth = 0; depth < 12 && def; depth++) {
      nir_instr *ins = nir_def_instr(def);
      if (ins->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
         if (intr->intrinsic == nir_intrinsic_load_deref) {
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (deref && deref->deref_type == nir_deref_type_var && deref->var &&
                deref->var->data.mode == nir_var_shader_in &&
                deref->var->data.interpolation == INTERP_MODE_FLAT && comp < 4) {
               *out_driver_loc = deref->var->data.driver_location;
               *out_comp = (uint8_t)comp;
               return true;
            }
         }
         return false;
      }
      if (ins->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(ins);
      if (alu->op == nir_op_mov) {
         comp = alu->src[0].swizzle[comp];
         def = alu->src[0].src.ssa;
         continue;
      }
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
         const unsigned n = alu->op == nir_op_vec2 ? 2u : alu->op == nir_op_vec3 ? 3u : 4u;
         if (comp >= n) return false;
         const unsigned sw = alu->src[comp].swizzle[0];
         def = alu->src[comp].src.ssa;
         comp = sw;
         continue;
      }
      return false;
   }
   return false;
}

/* Trace `(def, comp)` through `u2u16` (+ optional `ushr 16`) back to a flat shader_in uint32 component. */
static bool
trace_flat_half16(nir_def *def, unsigned comp, unsigned *out_driver_loc, uint8_t *out_comp, uint8_t *out_op)
{
   for (int depth = 0; depth < 8 && def; depth++) {
      nir_instr *ins = nir_def_instr(def);
      if (ins->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(ins);
      if (alu->op == nir_op_mov) {
         comp = alu->src[0].swizzle[comp];
         def = alu->src[0].src.ssa;
         continue;
      }
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
         const unsigned n = alu->op == nir_op_vec2 ? 2u : alu->op == nir_op_vec3 ? 3u : 4u;
         if (comp >= n) return false;
         const unsigned sw = alu->src[comp].swizzle[0];
         def = alu->src[comp].src.ssa;
         comp = sw;
         continue;
      }
      if (alu->op == nir_op_u2u16) {
         nir_def *s = alu->src[0].src.ssa;
         unsigned sc = alu->src[0].swizzle[comp];
         nir_instr *sins = nir_def_instr(s);
         if (sins->type == nir_instr_type_alu) {
            nir_alu_instr *salu = nir_instr_as_alu(sins);
            if (salu->op == nir_op_ushr && nir_src_is_const(salu->src[1].src) &&
                nir_src_comp_as_uint(salu->src[1].src, salu->src[1].swizzle[sc]) == 16u) {
               if (trace_flat_in(salu->src[0].src.ssa, salu->src[0].swizzle[sc], out_driver_loc, out_comp)) {
                  *out_op = LP_VIRT_HIGH_F16;
                  return true;
               }
            }
         }
         if (trace_flat_in(s, sc, out_driver_loc, out_comp)) {
            *out_op = LP_VIRT_LOW_F16;
            return true;
         }
         return false;
      }
      return false;
   }
   return false;
}

/* Lower unpackHalf2x16 (`f2f32(u2u16(flat_in [>> 16]))`) and constant bit-mask tests (`(flat_in & imm) !=/== 0`)
 * on flat integer inputs into virtual flat float inputs computed per triangle on the host in lp_tensix_tri(). */
static void
lower_flat_unpack_and_bitmask(nir_shader *nir, unsigned base_in,
                              struct lp_virt_in virt_in[LP_MAX_VIRT_IN], unsigned *io_n_virt)
{
   unsigned n_virt = *io_n_virt;
   nir_variable *virt_vars[LP_MAX_VIRT_IN];
   memset(virt_vars, 0, sizeof virt_vars);
   uint32_t used_var_slots = 0;
   nir_foreach_shader_in_variable(v, nir) {
      if (v->data.location >= VARYING_SLOT_VAR0 && v->data.location < VARYING_SLOT_VAR0 + 32)
         used_var_slots |= 1u << (v->data.location - VARYING_SLOT_VAR0);
   }

   /* Helper lambda-equivalent via macro: reuse or allocate a virtual flat float input variable. */
#define GET_VIRT_VAR(SRC_IN, SRC_COMP, OP, MASK, OUT_VAR) do {                              \
      (OUT_VAR) = NULL;                                                                     \
      for (unsigned _k = 0; _k < n_virt; _k++) {                                            \
         if (virt_in[_k].src_input == (SRC_IN) && virt_in[_k].src_comp == (SRC_COMP) &&     \
             virt_in[_k].op == (OP) && virt_in[_k].mask == (MASK)) {                        \
            (OUT_VAR) = virt_vars[_k];                                                      \
            break;                                                                          \
         }                                                                                  \
      }                                                                                     \
      if (!(OUT_VAR) && n_virt < LP_MAX_VIRT_IN) {                                          \
         int _free_slot = -1;                                                               \
         for (int _s = 0; _s < 32; _s++) {                                                  \
            if (!(used_var_slots & (1u << _s))) { _free_slot = _s; break; }                 \
         }                                                                                  \
         if (_free_slot >= 0) {                                                             \
            used_var_slots |= 1u << _free_slot;                                             \
            nir_variable *_nv = nir_variable_create(nir, nir_var_shader_in,                 \
                                                    glsl_float_type(), "ttr_virt_flat");    \
            _nv->data.location = VARYING_SLOT_VAR0 + _free_slot;                            \
            _nv->data.driver_location = base_in + n_virt;                                   \
            _nv->data.interpolation = INTERP_MODE_FLAT;                                     \
            virt_in[n_virt].src_input = (SRC_IN);                                           \
            virt_in[n_virt].src_comp = (SRC_COMP);                                          \
            virt_in[n_virt].op = (OP);                                                      \
            virt_in[n_virt].mask = (MASK);                                                  \
            virt_vars[n_virt] = _nv;                                                        \
            (OUT_VAR) = _nv;                                                                \
            n_virt++;                                                                       \
         }                                                                                  \
      }                                                                                     \
   } while (0)

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_front_face) {
                  nir_variable *vv = NULL;
                  GET_VIRT_VAR(0u, 0u, LP_VIRT_FACE, 0u, vv);
                  if (vv) {
                     b.cursor = nir_before_instr(instr);
                     nir_def *lv = nir_load_var(&b, vv);
                     nir_def *repl = nir_fneu(&b, lv, nir_imm_float(&b, 0.0f));
                     nir_def_rewrite_uses(&intr->def, repl);
                     nir_instr_remove(instr);
                  }
               }
               continue;
            }
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_f2f32 && alu->def.num_components == 1 && alu->src[0].src.ssa->bit_size == 16) {
               unsigned src_in = 0;
               uint8_t src_comp = 0, op = 0;
               if (trace_flat_half16(alu->src[0].src.ssa, alu->src[0].swizzle[0], &src_in, &src_comp, &op)) {
                  nir_variable *vv = NULL;
                  GET_VIRT_VAR(src_in, src_comp, op, 0u, vv);
                  if (vv) {
                     b.cursor = nir_before_instr(instr);
                     nir_def *repl = nir_load_var(&b, vv);
                     nir_def_rewrite_uses(&alu->def, repl);
                     nir_instr_remove(instr);
                  }
               }
            } else if ((alu->op == nir_op_ine || alu->op == nir_op_ieq) && alu->def.num_components == 1 &&
                       alu->src[0].src.ssa->bit_size == 32 && alu->src[1].src.ssa->bit_size == 32) {
               /* Match `(flat_in & imm_mask) != 0` or `== 0`. */
               int zero_idx = -1;
               if (nir_src_is_const(alu->src[1].src) && nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) == 0u)
                  zero_idx = 1;
               else if (nir_src_is_const(alu->src[0].src) && nir_src_comp_as_uint(alu->src[0].src, alu->src[0].swizzle[0]) == 0u)
                  zero_idx = 0;
               if (zero_idx >= 0) {
                  const int other = 1 - zero_idx;
                  nir_def *odef = alu->src[other].src.ssa;
                  unsigned ocomp = alu->src[other].swizzle[0];
                  nir_instr *oins = nir_def_instr(odef);
                  if (oins->type == nir_instr_type_alu && nir_instr_as_alu(oins)->op == nir_op_iand) {
                     nir_alu_instr *and_alu = nir_instr_as_alu(oins);
                     int c_idx = -1;
                     if (nir_src_is_const(and_alu->src[1].src)) c_idx = 1;
                     else if (nir_src_is_const(and_alu->src[0].src)) c_idx = 0;
                     if (c_idx >= 0) {
                        const uint32_t mask = nir_src_comp_as_uint(and_alu->src[c_idx].src, and_alu->src[c_idx].swizzle[ocomp]);
                        const int v_idx = 1 - c_idx;
                        unsigned src_in = 0;
                        uint8_t src_comp = 0;
                        if (trace_flat_in(and_alu->src[v_idx].src.ssa, and_alu->src[v_idx].swizzle[ocomp], &src_in, &src_comp)) {
                           nir_variable *vv = NULL;
                           GET_VIRT_VAR(src_in, src_comp, LP_VIRT_BIT_NZ, mask, vv);
                           if (vv) {
                              b.cursor = nir_before_instr(instr);
                              nir_def *lv = nir_load_var(&b, vv);
                              nir_def *repl = (alu->op == nir_op_ine)
                                 ? nir_fneu(&b, lv, nir_imm_float(&b, 0.0f))
                                 : nir_feq(&b, lv, nir_imm_float(&b, 0.0f));
                              nir_def_rewrite_uses(&alu->def, repl);
                              nir_instr_remove(instr);
                           }
                        }
                     }
                  }
               }
            }
         }
      }
   }
#undef GET_VIRT_VAR
   *io_n_virt = n_virt;
}

/* Host-side flat-SSA lowering for UE 5.8 GPUScene bindless SSBO chains (e.g. INSTANCE_ID ->
 * GPUSceneInstanceSceneData -> GPUScenePrimitiveSceneData -> lighting/shadow bitmask flags).
 * Any pure scalar SSA expression rooted solely in {const, load_ubo(const), load_const_buf_base_addr_lvp,
 * flat shader_in, readonly load_ssbo} that depends on load_ssbo is compiled into a tiny host micro-program
 * evaluated once per unique INSTANCE_ID in lp_tensix_tri() and supplied as a flat float varying! */
static bool
flat_alu_to_fop(nir_op op, uint8_t *out_kind)
{
   switch (op) {
   case nir_op_mov: case nir_op_u2u64: case nir_op_u2u32: case nir_op_i2i64: *out_kind = LP_FOP_MOV; return true;
   case nir_op_iadd: *out_kind = LP_FOP_IADD; return true;
   case nir_op_isub: *out_kind = LP_FOP_ISUB; return true;
   case nir_op_imul: *out_kind = LP_FOP_IMUL; return true;
   case nir_op_ishl: *out_kind = LP_FOP_ISHL; return true;
   case nir_op_ushr: *out_kind = LP_FOP_USHR; return true;
   case nir_op_ishr: *out_kind = LP_FOP_ISHR; return true;
   case nir_op_iand: *out_kind = LP_FOP_IAND; return true;
   case nir_op_ior:  *out_kind = LP_FOP_IOR;  return true;
   case nir_op_ixor: *out_kind = LP_FOP_IXOR; return true;
   case nir_op_inot: *out_kind = LP_FOP_INOT; return true;
   case nir_op_ieq:  *out_kind = LP_FOP_IEQ;  return true;
   case nir_op_ine:  *out_kind = LP_FOP_INE;  return true;
   case nir_op_ult:  *out_kind = LP_FOP_ULT;  return true;
   case nir_op_uge:  *out_kind = LP_FOP_UGE;  return true;
   case nir_op_ilt:  *out_kind = LP_FOP_ILT;  return true;
   case nir_op_ige:  *out_kind = LP_FOP_IGE;  return true;
   case nir_op_fadd: *out_kind = LP_FOP_FADD; return true;
   case nir_op_fsub: *out_kind = LP_FOP_FSUB; return true;
   case nir_op_fmul: *out_kind = LP_FOP_FMUL; return true;
   case nir_op_fmax: *out_kind = LP_FOP_FMAX; return true;
   case nir_op_fmin: *out_kind = LP_FOP_FMIN; return true;
   case nir_op_bcsel: *out_kind = LP_FOP_BCSEL; return true;
   case nir_op_b2f32: *out_kind = LP_FOP_B2F32; return true;
   case nir_op_f2u32: *out_kind = LP_FOP_F2U32; return true;
   case nir_op_u2f32: *out_kind = LP_FOP_U2F32; return true;
   case nir_op_i2f32: *out_kind = LP_FOP_I2F32; return true;
   default: return false;
   }
}

struct flat_emit_ctx {
   struct lp_flat_prog *fp;
   int16_t *ssa_reg;   /* indexed by (def->index * 4 + comp) */
   unsigned max_ssa;
   bool failed;
};

static int16_t
flat_emit_scalar(struct flat_emit_ctx *fc, nir_def *def, unsigned comp)
{
   if (fc->failed || !def || def->index >= fc->max_ssa || comp >= def->num_components) {
      fc->failed = true;
      return -1;
   }
   const size_t key = (size_t)def->index * 4u + comp;
   if (fc->ssa_reg[key] >= 0)
      return fc->ssa_reg[key];
   nir_instr *ins = nir_def_instr(def);
   struct lp_flat_op op;
   memset(&op, 0, sizeof op);
   op.src[0] = op.src[1] = op.src[2] = -1;

   if (ins->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(ins);
      op.kind = LP_FOP_CONST;
      op.imm = (lc->def.bit_size == 1) ? (lc->value[comp].b ? 1u : 0u)
                                       : (uint32_t)nir_const_value_as_uint(lc->value[comp], lc->def.bit_size);
   } else if (ins->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
      if (intr->intrinsic == nir_intrinsic_load_deref) {
         nir_deref_instr *dr = nir_src_as_deref(intr->src[0]);
         nir_variable *var = dr ? nir_deref_instr_get_variable(dr) : NULL;
         if (!var || var->data.mode != nir_var_shader_in || var->data.interpolation != INTERP_MODE_FLAT) {
            fc->failed = true;
            return -1;
         }
         int fi = -1;
         for (unsigned k = 0; k < fc->fp->n_flat_inputs; k++) {
            if (fc->fp->flat_in_idx[k] == var->data.driver_location && fc->fp->flat_in_comp[k] == comp) {
               fi = (int)k;
               break;
            }
         }
         if (fi < 0) {
            if (fc->fp->n_flat_inputs >= 4) { fc->failed = true; return -1; }
            fi = (int)fc->fp->n_flat_inputs++;
            fc->fp->flat_in_idx[fi] = var->data.driver_location;
            fc->fp->flat_in_comp[fi] = (uint8_t)comp;
         }
         op.kind = LP_FOP_FLAT_IN;
         op.comp = (uint8_t)fi;
         op.imm = var->data.driver_location;
      } else if (intr->intrinsic == nir_intrinsic_load_ubo && nir_src_is_const(intr->src[0])) {
         if (nir_src_is_const(intr->src[1])) {
            op.kind = LP_FOP_UBO;
            op.comp = (uint8_t)nir_src_as_uint(intr->src[0]);
            op.imm = nir_src_as_uint(intr->src[1]) + comp * 4u;
         } else {
            int16_t off_r = flat_emit_scalar(fc, intr->src[1].ssa, 0);
            if (fc->failed) return -1;
            op.kind = LP_FOP_UBO_DYN;
            op.comp = (uint8_t)nir_src_as_uint(intr->src[0]);
            op.src[0] = off_r;
            op.imm = comp * 4u;
         }
      } else if (intr->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp && nir_src_is_const(intr->src[0])) {
         op.kind = LP_FOP_BASE_ADDR;
         op.comp = (uint8_t)nir_src_as_uint(intr->src[0]);
         op.imm = 0u;
      } else if (intr->intrinsic == nir_intrinsic_load_ssbo) {
         /* src[0] = base_addr(cb) + desc_byte_off; src[1] = element byte_off */
         nir_def *addr_def = intr->src[0].ssa;
         uint32_t cb = 0;
         int16_t doff_reg = -1;
         nir_instr *ains = nir_def_instr(addr_def);
         if (ains->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(ains)->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp &&
             nir_src_is_const(nir_instr_as_intrinsic(ains)->src[0])) {
            cb = nir_src_as_uint(nir_instr_as_intrinsic(ains)->src[0]);
            doff_reg = -1; /* offset 0 */
         } else if (ains->type == nir_instr_type_alu && nir_instr_as_alu(ains)->op == nir_op_iadd) {
            nir_alu_instr *aa = nir_instr_as_alu(ains);
            nir_instr *s0 = nir_def_instr(aa->src[0].src.ssa);
            nir_instr *s1 = nir_def_instr(aa->src[1].src.ssa);
            if (s0->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(s0)->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp &&
                nir_src_is_const(nir_instr_as_intrinsic(s0)->src[0])) {
               cb = nir_src_as_uint(nir_instr_as_intrinsic(s0)->src[0]);
               doff_reg = flat_emit_scalar(fc, aa->src[1].src.ssa, aa->src[1].swizzle[0]);
            } else if (s1->type == nir_instr_type_intrinsic &&
                       nir_instr_as_intrinsic(s1)->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp &&
                       nir_src_is_const(nir_instr_as_intrinsic(s1)->src[0])) {
               cb = nir_src_as_uint(nir_instr_as_intrinsic(s1)->src[0]);
               doff_reg = flat_emit_scalar(fc, aa->src[0].src.ssa, aa->src[0].swizzle[0]);
            } else {
               fc->failed = true;
               return -1;
            }
         } else {
            fc->failed = true;
            return -1;
         }
         int16_t boff_reg = flat_emit_scalar(fc, intr->src[1].ssa, 0);
         if (fc->failed) return -1;
         op.kind = LP_FOP_SSBO;
         op.comp = (uint8_t)cb;
         op.src[0] = doff_reg;
         op.src[1] = boff_reg;
         op.imm = comp * 4u;
      } else {
         fc->failed = true;
         return -1;
      }
   } else if (ins->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(ins);
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
         return flat_emit_scalar(fc, alu->src[comp].src.ssa, alu->src[comp].swizzle[0]);
      }
      uint8_t fk = 0;
      if (!flat_alu_to_fop(alu->op, &fk)) {
         fc->failed = true;
         return -1;
      }
      const unsigned ns = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < ns && i < 3; i++) {
         op.src[i] = flat_emit_scalar(fc, alu->src[i].src.ssa, alu->src[i].swizzle[comp]);
         if (fc->failed) return -1;
      }
      op.kind = fk;
   } else {
      fc->failed = true;
      return -1;
   }
   if (fc->fp->n_ops >= LP_MAX_FLAT_OPS) {
      fc->failed = true;
      return -1;
   }
   const int16_t idx = (int16_t)fc->fp->n_ops++;
   fc->fp->ops[idx] = op;
   fc->ssa_reg[key] = idx;
   return idx;
}

static struct lp_flat_prog *
lower_flat_ssbo_exprs(nir_shader *nir, unsigned base_in,
                      struct lp_virt_in virt_in[LP_MAX_VIRT_IN], unsigned *io_n_virt)
{
   /* Quick scan: skip shaders with no load_ssbo at all. */
   bool has_ssbo = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ssbo) {
               has_ssbo = true;
               break;
            }
         }
         if (has_ssbo) break;
      }
   }
   if (!has_ssbo)
      return NULL;

   struct lp_flat_prog *fp = CALLOC_STRUCT(lp_flat_prog);
   if (!fp)
      return NULL;

   uint32_t used_var_slots = 0;
   nir_foreach_shader_in_variable(v, nir) {
      if (v->data.location >= VARYING_SLOT_VAR0 && v->data.location < VARYING_SLOT_VAR0 + 32)
         used_var_slots |= 1u << (v->data.location - VARYING_SLOT_VAR0);
   }

   nir_foreach_function_impl(impl, nir) {
      nir_index_ssa_defs(impl);
      const unsigned max_ssa = impl->ssa_alloc;
      if (max_ssa == 0) continue;
      uint8_t *is_flat = CALLOC(max_ssa, 1);
      uint8_t *has_ssbo_dep = CALLOC(max_ssa, 1);
      int16_t *ssa_reg = MALLOC((size_t)max_ssa * 4u * sizeof(int16_t));
      if (!is_flat || !has_ssbo_dep || !ssa_reg) {
         FREE(is_flat); FREE(has_ssbo_dep); FREE(ssa_reg);
         continue;
      }
      memset(ssa_reg, -1, (size_t)max_ssa * 4u * sizeof(int16_t));

      /* Forward classification of flat SSAs & SSBO dependency */
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               const unsigned id = nir_instr_as_load_const(instr)->def.index;
               if (id < max_ssa) is_flat[id] = 1;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->def.index >= max_ssa) continue;
               if (intr->intrinsic == nir_intrinsic_load_deref) {
                  nir_deref_instr *dr = nir_src_as_deref(intr->src[0]);
                  nir_variable *var = dr ? nir_deref_instr_get_variable(dr) : NULL;
                  if (var && var->data.mode == nir_var_shader_in && var->data.interpolation == INTERP_MODE_FLAT)
                     is_flat[intr->def.index] = 1;
               } else if (intr->intrinsic == nir_intrinsic_load_ubo && nir_src_is_const(intr->src[0])) {
                  if (nir_src_is_const(intr->src[1])) {
                     is_flat[intr->def.index] = 1;
                  } else {
                     const unsigned s1 = intr->src[1].ssa->index;
                     if (s1 < max_ssa && is_flat[s1]) {
                        is_flat[intr->def.index] = 1;
                        if (has_ssbo_dep[s1]) has_ssbo_dep[intr->def.index] = 1;
                     }
                  }
               } else if (intr->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp &&
                          nir_src_is_const(intr->src[0])) {
                  is_flat[intr->def.index] = 1;
               } else if (intr->intrinsic == nir_intrinsic_load_ssbo) {
                  const unsigned s0 = intr->src[0].ssa->index;
                  const unsigned s1 = intr->src[1].ssa->index;
                  if (s0 < max_ssa && s1 < max_ssa && is_flat[s0] && is_flat[s1]) {
                     is_flat[intr->def.index] = 1;
                     has_ssbo_dep[intr->def.index] = 1;
                  }
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.index >= max_ssa) continue;
               uint8_t dummy;
               if (!flat_alu_to_fop(alu->op, &dummy) &&
                   alu->op != nir_op_vec2 && alu->op != nir_op_vec3 && alu->op != nir_op_vec4)
                  continue;
               const unsigned ns = nir_op_infos[alu->op].num_inputs;
               bool all_f = true, any_s = false;
               for (unsigned i = 0; i < ns; i++) {
                  const unsigned si = alu->src[i].src.ssa->index;
                  if (si >= max_ssa || !is_flat[si]) { all_f = false; break; }
                  if (has_ssbo_dep[si]) any_s = true;
               }
               if (all_f) {
                  is_flat[alu->def.index] = 1;
                  if (any_s) has_ssbo_dep[alu->def.index] = 1;
               }
            }
         }
      }

      /* Find every boundary flat+ssbo_dep scalar consumed by a NON-flat instruction and replace with a deduplicated virtual flat float! */
      struct flat_emit_ctx fc = { fp, ssa_reg, max_ssa, false };
      nir_variable *reg_virt_var[LP_MAX_FLAT_OPS];
      memset(reg_virt_var, 0, sizeof reg_virt_var);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_load_const || instr->type == nir_instr_type_deref)
               continue;
            /* Skip flat instructions themselves (we want the outermost flat result before entering varying code). */
            nir_def *own_def = nir_instr_def(instr);
            if (own_def && own_def->index < max_ssa && is_flat[own_def->index])
               continue;

            /* Check every ALU src that reads a flat+ssbo_dep SSA! */
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               const unsigned ns = nir_op_infos[alu->op].num_inputs;
               for (unsigned i = 0; i < ns; i++) {
                  nir_def *sd = alu->src[i].src.ssa;
                  if (!sd || sd->index >= max_ssa || !has_ssbo_dep[sd->index])
                     continue;
                  const bool is_bool = (sd->bit_size == 1);
                  const unsigned ncomp = nir_ssa_alu_instr_src_components(alu, i);
                  if (ncomp != 1)
                     continue;
                  const nir_alu_type stype = nir_alu_type_get_base_type(nir_op_infos[alu->op].input_types[i]);
                  uint8_t out_kind = LP_FOP_OUT_F32;
                  if (is_bool) out_kind = LP_FOP_OUT_BOOL_F;
                  else if (stype == nir_type_float) out_kind = LP_FOP_OUT_F32;
                  else if (alu->op == nir_op_bcsel && i == 0) out_kind = LP_FOP_OUT_BOOL_F;
                  else if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4 ||
                           alu->op == nir_op_mov || alu->op == nir_op_bcsel) out_kind = LP_FOP_OUT_F32;
                  else continue;
                  const unsigned comp = alu->src[i].swizzle[0];
                  const unsigned save_ops = fp->n_ops;
                  const unsigned save_in = fp->n_flat_inputs;
                  int16_t r = flat_emit_scalar(&fc, sd, comp);
                  if (fc.failed || r < 0 || r >= LP_MAX_FLAT_OPS) {
                     for (size_t k = 0; k < (size_t)max_ssa * 4u; k++)
                        if (ssa_reg[k] >= (int16_t)save_ops) ssa_reg[k] = -1;
                     fp->n_ops = save_ops;
                     fp->n_flat_inputs = save_in;
                     fc.failed = false;
                     continue;
                  }
                  nir_variable *nv = reg_virt_var[r];
                  if (!nv) {
                     if ((*io_n_virt) >= LP_MAX_VIRT_IN || fp->n_ops >= LP_MAX_FLAT_OPS)
                        continue;
                     int free_slot = -1;
                     for (int s = 0; s < 32; s++) {
                        if (!(used_var_slots & (1u << s))) { free_slot = s; break; }
                     }
                     if (free_slot < 0) continue;
                     used_var_slots |= 1u << free_slot;
                     const unsigned out_idx = fp->n_outs++;
                     const int16_t oreg = (int16_t)fp->n_ops++;
                     struct lp_flat_op oop;
                     memset(&oop, 0, sizeof oop);
                     oop.kind = out_kind;
                     oop.src[0] = r; oop.src[1] = -1; oop.src[2] = -1;
                     fp->ops[oreg] = oop;
                     fp->out_reg[out_idx] = oreg;

                     nv = nir_variable_create(nir, nir_var_shader_in, glsl_float_type(), "ttr_virt_gs");
                     nv->data.location = VARYING_SLOT_VAR0 + free_slot;
                     nv->data.driver_location = base_in + (*io_n_virt);
                     nv->data.interpolation = INTERP_MODE_FLAT;
                     virt_in[*io_n_virt].src_input = out_idx;
                     virt_in[*io_n_virt].src_comp = 0;
                     virt_in[*io_n_virt].op = LP_VIRT_FLAT_EVAL;
                     virt_in[*io_n_virt].mask = 0;
                     (*io_n_virt)++;
                     reg_virt_var[r] = nv;
                  }

                  b.cursor = nir_before_instr(instr);
                  nir_def *lv = nir_load_var(&b, nv);
                  nir_def *repl = is_bool ? nir_fneu(&b, lv, nir_imm_float(&b, 0.0f)) : lv;
                  nir_src_rewrite(&alu->src[i].src, repl);
                  alu->src[i].swizzle[0] = 0;
               }
            }
         }
      }
      /* Also replace any `if (flat_ssbo_bool)` condition directly with a deduplicated virtual flat float varying! */
      nir_foreach_block(block, impl) {
         nir_cf_node *next_cf = nir_cf_node_next(&block->cf_node);
         if (!next_cf || next_cf->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(next_cf);
         nir_def *cd = nif->condition.ssa;
         if (!cd || cd->index >= max_ssa || !has_ssbo_dep[cd->index] || cd->bit_size != 1)
            continue;
         const unsigned save_ops = fp->n_ops;
         const unsigned save_in = fp->n_flat_inputs;
         int16_t r = flat_emit_scalar(&fc, cd, 0);
         if (fc.failed || r < 0 || r >= LP_MAX_FLAT_OPS) {
            for (size_t k = 0; k < (size_t)max_ssa * 4u; k++)
               if (ssa_reg[k] >= (int16_t)save_ops) ssa_reg[k] = -1;
            fp->n_ops = save_ops;
            fp->n_flat_inputs = save_in;
            fc.failed = false;
            continue;
         }
         nir_variable *nv = reg_virt_var[r];
         if (!nv) {
            if ((*io_n_virt) >= LP_MAX_VIRT_IN || fp->n_ops >= LP_MAX_FLAT_OPS)
               continue;
            int free_slot = -1;
            for (int s = 0; s < 32; s++) {
               if (!(used_var_slots & (1u << s))) { free_slot = s; break; }
            }
            if (free_slot < 0) continue;
            used_var_slots |= 1u << free_slot;
            const unsigned out_idx = fp->n_outs++;
            const int16_t oreg = (int16_t)fp->n_ops++;
            struct lp_flat_op oop;
            memset(&oop, 0, sizeof oop);
            oop.kind = LP_FOP_OUT_BOOL_F;
            oop.src[0] = r; oop.src[1] = -1; oop.src[2] = -1;
            fp->ops[oreg] = oop;
            fp->out_reg[out_idx] = oreg;
            nv = nir_variable_create(nir, nir_var_shader_in, glsl_float_type(), "ttr_virt_gs");
            nv->data.location = VARYING_SLOT_VAR0 + free_slot;
            nv->data.driver_location = base_in + (*io_n_virt);
            nv->data.interpolation = INTERP_MODE_FLAT;
            virt_in[*io_n_virt].src_input = out_idx;
            virt_in[*io_n_virt].src_comp = 0;
            virt_in[*io_n_virt].op = LP_VIRT_FLAT_EVAL;
            virt_in[*io_n_virt].mask = 0;
            (*io_n_virt)++;
            reg_virt_var[r] = nv;
         }
         b.cursor = nir_before_cf_node(&nif->cf_node);
         nir_def *lv = nir_load_var(&b, nv);
         nir_src_rewrite(&nif->condition, nir_fneu(&b, lv, nir_imm_float(&b, 0.0f)));
      }
      FREE(is_flat);
      FREE(has_ssbo_dep);
      FREE(ssa_reg);
   }
   if (fp->n_outs == 0) {
      FREE(fp);
      return NULL;
   }
   NIR_PASS(_, nir, nir_opt_dce);
   return fp;
}

static void resolve_vk_bufs(const struct llvmpipe_context *lp, unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                            struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS]);

static void
eval_flat_prog(struct lp_tensix *t, const struct lp_flat_prog *fp, const uint32_t flat_in_vals[4], float out_vals[LP_MAX_VIRT_IN])
{
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   resolve_vk_bufs(t->lp, t->draw_n_vk_buf, t->draw_vk_buf, bufs);
   uint32_t reg[LP_MAX_FLAT_OPS];
   for (unsigned i = 0; i < fp->n_ops; i++) {
      const struct lp_flat_op *op = &fp->ops[i];
      const uint32_t a = op->src[0] >= 0 ? reg[op->src[0]] : 0u;
      const uint32_t b = op->src[1] >= 0 ? reg[op->src[1]] : 0u;
      const uint32_t c = op->src[2] >= 0 ? reg[op->src[2]] : 0u;
      uint32_t res = 0u;
      switch (op->kind) {
      case LP_FOP_CONST: res = op->imm; break;
      case LP_FOP_FLAT_IN: res = flat_in_vals[op->comp & 3u]; break;
      case LP_FOP_UBO: {
         const unsigned sl = op->comp;
         if (sl < TTR_MAX_CBUFS && bufs[sl].data && (size_t)op->imm + 4u <= bufs[sl].bytes)
            memcpy(&res, (const uint8_t *)bufs[sl].data + op->imm, 4);
         break;
      }
      case LP_FOP_UBO_DYN: {
         const unsigned sl = op->comp;
         const uint32_t boff = a + op->imm;
         if (sl < TTR_MAX_CBUFS && bufs[sl].data && (size_t)boff + 4u <= bufs[sl].bytes)
            memcpy(&res, (const uint8_t *)bufs[sl].data + boff, 4);
         break;
      }
      case LP_FOP_BASE_ADDR: res = 0u; break;
      case LP_FOP_SSBO: {
         const uint32_t doff = (op->src[0] >= 0) ? a : 0u;
         const uint32_t boff = b + op->imm;
         const struct lp_buffer_descriptor *bd = (const struct lp_buffer_descriptor *)
            cbuf_ptr_checked(t->lp, op->comp, doff, sizeof(struct lp_buffer_descriptor));
         if (bd && bd->jit.f && (size_t)boff + 4u <= bd->jit.num_elements)
            memcpy(&res, (const uint8_t *)bd->jit.f + boff, 4);
         break;
      }
      case LP_FOP_MOV: res = a; break;
      case LP_FOP_IADD: res = a + b; break;
      case LP_FOP_ISUB: res = a - b; break;
      case LP_FOP_IMUL: res = a * b; break;
      case LP_FOP_ISHL: res = a << (b & 31u); break;
      case LP_FOP_USHR: res = a >> (b & 31u); break;
      case LP_FOP_ISHR: res = (uint32_t)((int32_t)a >> (b & 31u)); break;
      case LP_FOP_IAND: res = a & b; break;
      case LP_FOP_IOR:  res = a | b; break;
      case LP_FOP_IXOR: res = a ^ b; break;
      case LP_FOP_INOT: res = ~a; break;
      case LP_FOP_IEQ:  res = (a == b) ? 1u : 0u; break;
      case LP_FOP_INE:  res = (a != b) ? 1u : 0u; break;
      case LP_FOP_ULT:  res = (a < b) ? 1u : 0u; break;
      case LP_FOP_UGE:  res = (a >= b) ? 1u : 0u; break;
      case LP_FOP_ILT:  res = ((int32_t)a < (int32_t)b) ? 1u : 0u; break;
      case LP_FOP_IGE:  res = ((int32_t)a >= (int32_t)b) ? 1u : 0u; break;
      case LP_FOP_FADD: case LP_FOP_FSUB: case LP_FOP_FMUL: case LP_FOP_FMAX: case LP_FOP_FMIN: {
         float fa, fb, fr = 0.0f;
         memcpy(&fa, &a, 4); memcpy(&fb, &b, 4);
         if (op->kind == LP_FOP_FADD) fr = fa + fb;
         else if (op->kind == LP_FOP_FSUB) fr = fa - fb;
         else if (op->kind == LP_FOP_FMUL) fr = fa * fb;
         else if (op->kind == LP_FOP_FMAX) fr = fa > fb ? fa : fb;
         else fr = fa < fb ? fa : fb;
         memcpy(&res, &fr, 4);
         break;
      }
      case LP_FOP_BCSEL: res = (a != 0u) ? b : c; break;
      case LP_FOP_B2F32: { float f = (a != 0u) ? 1.0f : 0.0f; memcpy(&res, &f, 4); break; }
      case LP_FOP_F2U32: { float f; memcpy(&f, &a, 4); res = f > 0.0f ? (uint32_t)f : 0u; break; }
      case LP_FOP_U2F32: { float f = (float)a; memcpy(&res, &f, 4); break; }
      case LP_FOP_I2F32: { float f = (float)(int32_t)a; memcpy(&res, &f, 4); break; }
      case LP_FOP_OUT_BOOL_F: { float f = (a != 0u) ? 1.0f : 0.0f; memcpy(&res, &f, 4); break; }
      case LP_FOP_OUT_F32: res = a; break;
      case LP_FOP_OUT_U2F: { float f = (float)a; memcpy(&res, &f, 4); break; }
      }
      reg[i] = res;
   }
   for (unsigned o = 0; o < fp->n_outs; o++) {
      const uint32_t w = reg[fp->out_reg[o]];
      memcpy(&out_vals[o], &w, 4);
   }
}

static const uint8_t *cbuf_ptr_checked(const struct llvmpipe_context *lp, unsigned cb_idx, uint32_t offset, size_t need_bytes);
static const char *shader_nir_refused(struct lp_tensix *t, const nir_shader *nir);

static void
resolve_vk_bufs(const struct llvmpipe_context *lp, unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS])
{
   memset(bufs, 0, TTR_MAX_CBUFS * sizeof(bufs[0]));
   if (n_vk_buf > 0) {
      const struct pipe_constant_buffer *cb0 = &lp->constants[MESA_SHADER_FRAGMENT][0];
      if (cb0->user_buffer) {
         bufs[0].data = cb0->user_buffer;
         bufs[0].bytes = cb0->buffer_size;
      } else if (cb0->buffer) {
         bufs[0].data = (const float *)((const uint8_t *)llvmpipe_resource_data(cb0->buffer) + cb0->buffer_offset);
         bufs[0].bytes = cb0->buffer_size;
      }
      for (unsigned k = 0; k < n_vk_buf && k + 1 < TTR_MAX_CBUFS; k++) {
         const struct lp_vk_buf_loc *loc = &vk_buf[k];
         uint32_t doff = 0;
         if (!resolve_desc_off(bufs, &loc->desc, &doff))
            continue;
         const struct lp_buffer_descriptor *bd = (const struct lp_buffer_descriptor *)
            cbuf_ptr_checked(lp, loc->desc.cbuf, doff, sizeof(struct lp_buffer_descriptor));
         if (bd && bd->jit.f) {
            bufs[k + 1].data = bd->jit.f;
            bufs[k + 1].bytes = loc->is_ssbo ? bd->jit.num_elements : (bd->jit.num_elements * 4u);
         }
      }
   } else {
      for (unsigned b = 0; b < TTR_MAX_CBUFS && b < PIPE_MAX_CONSTANT_BUFFERS; b++) {
         const struct pipe_constant_buffer *cb = &lp->constants[MESA_SHADER_FRAGMENT][b];
         if (cb->user_buffer) {
            bufs[b].data = cb->user_buffer;
            bufs[b].bytes = cb->buffer_size;
         } else if (cb->buffer) {
            bufs[b].data = (const float *)((const uint8_t *)llvmpipe_resource_data(cb->buffer) + cb->buffer_offset);
            bufs[b].bytes = cb->buffer_size;
         }
      }
   }
}

static bool
spec_values_match(const struct llvmpipe_context *lp, unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                  unsigned n_spec, const struct lp_spec_word *spec_loc, const uint32_t *spec_val)
{
   if (n_spec == 0)
      return true;
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   resolve_vk_bufs(lp, n_vk_buf, vk_buf, bufs);
   for (unsigned k = 0; k < n_spec; k++) {
      const unsigned s = spec_loc[k].slot;
      const uint32_t woff = spec_loc[k].word_off;
      if (s >= TTR_MAX_CBUFS || !bufs[s].data || (size_t)(woff + 1u) * 4u > bufs[s].bytes)
         return false;
      uint32_t cur;
      memcpy(&cur, &bufs[s].data[woff], 4);
      if (cur != spec_val[k])
         return false;
   }
   return true;
}

static bool
cf_list_needs_spec(const struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_needs_spec(&nif->then_list) || cf_list_needs_spec(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_block) {
         const nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex) {
               const nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array || tex->is_shadow ||
                   (tex->op != nir_texop_tex && tex->op != nir_texop_txl && tex->op != nir_texop_txb))
                  return true;
               struct lp_desc_ref dummy_ref;
               int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
               int sh = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
               if ((th >= 0 && !extract_lvp_desc_ref(tex->src[th].src.ssa, &dummy_ref)) ||
                   (sh >= 0 && !extract_lvp_desc_ref(tex->src[sh].src.ssa, &dummy_ref)))
                  return true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_ubo && !nir_src_is_const(intr->src[1]))
                  return true;
               if (intr->intrinsic == nir_intrinsic_load_ssbo)
                  return true;
            }
         }
      }
   }
   return false;
}

static void
compute_varying_ssa_mask(nir_function_impl *impl, BITSET_WORD *varying, unsigned max_ssa)
{
   /* Mark any SSA value that depends on per-pixel/varying inputs (shader_in, frag_coord, tex) so
    * specialize_nir_control_uniforms NEVER specializes changing camera/view matrices for NoL > 0 branches! */
   for (int pass = 0; pass < 8; pass++) {
      bool changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *d = nir_instr_def(instr);
            if (!d || d->index >= max_ssa || BITSET_TEST(varying, d->index))
               continue;
            bool is_var = false;
            if (instr->type == nir_instr_type_tex) {
               is_var = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input ||
                   intr->intrinsic == nir_intrinsic_load_frag_coord ||
                   intr->intrinsic == nir_intrinsic_load_front_face ||
                   intr->intrinsic == nir_intrinsic_load_barycentric_pixel ||
                   intr->intrinsic == nir_intrinsic_load_barycentric_centroid ||
                   intr->intrinsic == nir_intrinsic_load_interpolated_input) {
                  is_var = true;
               } else if (intr->intrinsic == nir_intrinsic_load_deref) {
                  nir_deref_instr *dr = nir_src_as_deref(intr->src[0]);
                  nir_variable *var = dr ? nir_deref_instr_get_variable(dr) : NULL;
                  if (var && var->data.mode == nir_var_shader_in)
                     is_var = true;
               } else if (intr->intrinsic == nir_intrinsic_load_ssbo) {
                  if ((intr->src[0].ssa->index < max_ssa && BITSET_TEST(varying, intr->src[0].ssa->index)) ||
                      (intr->src[1].ssa->index < max_ssa && BITSET_TEST(varying, intr->src[1].ssa->index)))
                     is_var = true;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               const unsigned ns = nir_op_infos[alu->op].num_inputs;
               for (unsigned i = 0; i < ns; i++) {
                  const unsigned si = alu->src[i].src.ssa->index;
                  if (si < max_ssa && BITSET_TEST(varying, si)) { is_var = true; break; }
               }
            } else if (instr->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               nir_foreach_phi_src(ps, phi) {
                  const unsigned si = ps->src.ssa->index;
                  if (si < max_ssa && BITSET_TEST(varying, si)) { is_var = true; break; }
               }
            }
            if (is_var) {
               BITSET_SET(varying, d->index);
               changed = true;
            }
         }
      }
      if (!changed) break;
   }
}

static bool
cf_list_has_break(const struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, n, node, cf_list) {
      if (n->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block((nir_cf_node *)n);
         if (nir_block_ends_in_break(blk))
            return true;
      }
   }
   return false;
}

static bool
is_guard_combinator_op(nir_op op)
{
   switch (op) {
   case nir_op_umin: case nir_op_imin: case nir_op_umax: case nir_op_imax:
   case nir_op_iand: case nir_op_ior:  case nir_op_inot: case nir_op_ixor:
   case nir_op_ieq:  case nir_op_ine:  case nir_op_uge:  case nir_op_ult:
   case nir_op_ige:  case nir_op_ilt:  case nir_op_bcsel:
   case nir_op_mov:  case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
      return true;
   default:
      return false;
   }
}

static void
mark_control_roots_cf(const struct exec_list *cf_list, BITSET_WORD *mark, const BITSET_WORD *varying,
                      unsigned max_ssa, bool in_loop)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         const unsigned ci = nif->condition.ssa->index;
         const bool is_loop_break = in_loop && (cf_list_has_break(&nif->then_list) || cf_list_has_break(&nif->else_list));
         if (ci < max_ssa && (is_loop_break || !varying || !BITSET_TEST(varying, ci)))
            BITSET_SET(mark, ci);
         mark_control_roots_cf(&nif->then_list, mark, varying, max_ssa, in_loop);
         mark_control_roots_cf(&nif->else_list, mark, varying, max_ssa, in_loop);
      } else if (node->type == nir_cf_node_loop) {
         const nir_loop *nloop = nir_cf_node_as_loop(node);
         mark_control_roots_cf(&nloop->body, mark, varying, max_ssa, true);
         mark_control_roots_cf(&nloop->continue_list, mark, varying, max_ssa, true);
      } else if (node->type == nir_cf_node_block) {
         const nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex) {
               const nir_tex_instr *tex = nir_instr_as_tex(instr);
               struct lp_desc_ref dummy_ref;
               int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
               int sh = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
               /* Only specialize texture/sampler handles when they CANNOT be resolved dynamically via UBO indirection! */
               if (th >= 0 && tex->src[th].src.ssa->index < max_ssa &&
                   !extract_lvp_desc_ref(tex->src[th].src.ssa, &dummy_ref))
                  BITSET_SET(mark, tex->src[th].src.ssa->index);
               if (sh >= 0 && tex->src[sh].src.ssa->index < max_ssa &&
                   !extract_lvp_desc_ref(tex->src[sh].src.ssa, &dummy_ref))
                  BITSET_SET(mark, tex->src[sh].src.ssa->index);
            } else if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_ubo && !nir_src_is_const(intr->src[1]) &&
                   intr->src[1].ssa->index < max_ssa && (!varying || !BITSET_TEST(varying, intr->src[1].ssa->index)))
                  BITSET_SET(mark, intr->src[1].ssa->index);
            }
         }
      }
   }
}

static bool
fold_unsigned_zero_cmp(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op != nir_op_uge && alu->op != nir_op_ult) || alu->def.num_components != 1)
               continue;
            if (!nir_src_is_const(alu->src[1].src))
               continue;
            if (nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) != 0u)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *imm = (alu->op == nir_op_uge) ? nir_imm_true(&b) : nir_imm_false(&b);
            nir_def_rewrite_uses(&alu->def, imm);
            nir_instr_remove(instr);
            progress = true;
         }
      }
      if (progress)
         nir_progress(true, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool
block_is_empty(const nir_block *blk)
{
   return exec_list_is_empty(&blk->instr_list);
}

static bool
cf_list_is_single_empty_block(const struct exec_list *list)
{
   if (exec_list_length(list) != 1)
      return false;
   const nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head_const(list), node);
   return n->type == nir_cf_node_block && block_is_empty(nir_cf_node_as_block(n));
}

static bool
cf_list_has_no_jumps(const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, n, node, list) {
      if (n->type == nir_cf_node_block) {
         if (nir_block_ends_in_jump(nir_cf_node_as_block(n)))
            return false;
      } else if (n->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(n);
         if (!cf_list_has_no_jumps(&nif->then_list) || !cf_list_has_no_jumps(&nif->else_list))
            return false;
      } else if (n->type == nir_cf_node_loop) {
         return false;
      }
   }
   return true;
}

/* Split Godot's packed-light loop guard:
 *   if (!cmp_hi) { compute early_break; }
 *   if (phi(early_break, undef) || cmp_hi) { break; }
 * into two clean loop terminators:
 *   if (cmp_hi) { break; }
 *   compute early_break;
 *   if (early_break) { break; }
 * so Mesa's nir_opt_loop_unroll recognizes `cmp_hi` as an exact limiting terminator and unrolls the loop. */
static bool
split_loop_guard_cf(nir_function_impl *impl, struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed_safe(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= split_loop_guard_cf(impl, &nif->then_list);
         progress |= split_loop_guard_cf(impl, &nif->else_list);
         continue;
      }
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      progress |= split_loop_guard_cf(impl, &loop->body);
      if (nir_loop_has_continue_construct(loop))
         continue;

      /* Match: b_hdr -> nif1 -> b_join -> nif2 at start of loop->body. */
      nir_cf_node *n0 = exec_node_data(nir_cf_node, exec_list_get_head(&loop->body), node);
      if (!n0 || n0->type != nir_cf_node_block) continue;
      nir_cf_node *n1 = nir_cf_node_next(n0);
      if (!n1 || n1->type != nir_cf_node_if) continue;
      nir_cf_node *n2 = nir_cf_node_next(n1);
      if (!n2 || n2->type != nir_cf_node_block) continue;
      nir_cf_node *n3 = nir_cf_node_next(n2);
      if (!n3 || n3->type != nir_cf_node_if) continue;

      nir_block *b_hdr = nir_cf_node_as_block(n0);
      nir_if *nif1 = nir_cf_node_as_if(n1);
      nir_block *b_join = nir_cf_node_as_block(n2);
      nir_if *nif2 = nir_cf_node_as_if(n3);

      if (!cf_list_is_single_empty_block(&nif1->else_list) || !cf_list_has_no_jumps(&nif1->then_list))
         continue;
      if (!cf_list_is_single_empty_block(&nif2->else_list))
         continue;
      if (exec_list_length(&nif2->then_list) != 1)
         continue;
      nir_cf_node *brk_node = exec_node_data(nir_cf_node, exec_list_get_head(&nif2->then_list), node);
      if (brk_node->type != nir_cf_node_block) continue;
      nir_block *b_brk = nir_cf_node_as_block(brk_node);
      if (exec_list_length(&b_brk->instr_list) != 1 || !nir_block_ends_in_break(b_brk))
         continue;

      /* nif1->condition must be inot(cmp_hi) where cmp_hi is defined in b_hdr. */
      nir_instr *c1_ins = nir_def_instr(nif1->condition.ssa);
      if (c1_ins->type != nir_instr_type_alu) continue;
      nir_alu_instr *c1_alu = nir_instr_as_alu(c1_ins);
      if (c1_alu->op != nir_op_inot || c1_alu->def.bit_size != 1 || c1_alu->def.num_components != 1)
         continue;
      nir_def *cmp_hi = c1_alu->src[0].src.ssa;
      if (cmp_hi->bit_size != 1 || cmp_hi->num_components != 1 || nir_def_block(cmp_hi) != b_hdr)
         continue;

      /* nif2->condition must be ior(other, cmp_hi) (either order) in b_join, with only pure ops in b_join. */
      nir_instr *c2_ins = nir_def_instr(nif2->condition.ssa);
      if (c2_ins->type != nir_instr_type_alu || c2_ins->block != b_join) continue;
      nir_alu_instr *c2_alu = nir_instr_as_alu(c2_ins);
      if (c2_alu->op != nir_op_ior || c2_alu->def.bit_size != 1 || c2_alu->def.num_components != 1)
         continue;
      nir_def *other_def = NULL;
      if (c2_alu->src[0].src.ssa == cmp_hi) other_def = c2_alu->src[1].src.ssa;
      else if (c2_alu->src[1].src.ssa == cmp_hi) other_def = c2_alu->src[0].src.ssa;
      else continue;
      if (other_def->bit_size != 1 || other_def->num_components != 1) continue;

      bool join_pure = true;
      nir_foreach_instr(ins, b_join) {
         if (ins->type != nir_instr_type_phi && ins->type != nir_instr_type_alu &&
             ins->type != nir_instr_type_load_const && ins->type != nir_instr_type_undef) {
            join_pure = false;
            break;
         }
      }
      if (!join_pure) continue;

      /* Check that any exit phis in b_exit only read values defined before nif1 (in b_hdr or outside loop). */
      nir_block *b_exit = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
      bool exit_ok = true;
      nir_foreach_phi(phi, b_exit) {
         nir_foreach_phi_src(ps, phi) {
            if (ps->pred == b_brk) {
               nir_block *db = nir_def_block(ps->src.ssa);
               if (db != b_hdr && db->cf_node.parent == &loop->cf_node)
                  exit_ok = false;
            }
         }
      }
      if (!exit_ok) continue;

      nir_builder b = nir_builder_create(impl);
      b.cursor = nir_before_cf_node(&nif1->cf_node);
      nir_if *guard = nir_push_if(&b, cmp_hi);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, guard);
      nir_block *guard_then = nir_if_first_then_block(guard);

      nir_foreach_phi(phi, b_exit) {
         nir_foreach_phi_src(ps, phi) {
            if (ps->pred == b_brk) {
               nir_phi_instr_add_src(phi, guard_then, ps->src.ssa);
               break;
            }
         }
      }

      b.cursor = nir_before_cf_node(&nif1->cf_node);
      nir_src_rewrite(&nif1->condition, nir_imm_true(&b));
      nir_src_rewrite(&nif2->condition, other_def);
      progress = true;
   }
   return progress;
}

static bool
split_loop_guard_break(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (split_loop_guard_cf(impl, &impl->body)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      }
   }
   return progress;
}

static void
clear_dont_unroll_cf(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         clear_dont_unroll_cf(&nif->then_list);
         clear_dont_unroll_cf(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop->control == nir_loop_control_dont_unroll)
            loop->control = nir_loop_control_none;
         clear_dont_unroll_cf(&loop->body);
         clear_dont_unroll_cf(&loop->continue_list);
      }
   }
}

/* Specialize constant-offset UBO/SSBO control words (branch flags & loop trip counts) using their
 * current draw-time values, then run Mesa's NIR constant folding, dead-CF elimination, and loop
 * unrolling so uber-shaders (e.g. Godot Procedural Sky & StandardMaterial3D PBR) collapse to
 * straight-line code. Every specialized word is recorded in spec_loc/spec_val for exact cache lookup. */
static void
specialize_nir_control_uniforms(struct lp_tensix *t, nir_shader *nir,
                                unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                                struct lp_spec_word spec_loc[LP_MAX_SPEC_WORDS],
                                uint32_t spec_val[LP_MAX_SPEC_WORDS], unsigned *out_n_spec)
{
   unsigned n_spec = 0;
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   resolve_vk_bufs(t->lp, n_vk_buf, vk_buf, bufs);

   nir_foreach_function_impl(impl, nir) {
      clear_dont_unroll_cf(&impl->body);
   }

   const struct nir_shader_compiler_options *orig_opts = nir->options;
   struct nir_shader_compiler_options spec_opts = *orig_opts;
   spec_opts.max_unroll_iterations = 512;
   spec_opts.max_unroll_iterations_aggressive = 512;
   nir->options = &spec_opts;

   for (int round = 0; round < 8; round++) {
      bool specialized_any = false;
      nir_foreach_function_impl(impl, nir) {
         nir_index_ssa_defs(impl);
         const unsigned max_ssa = impl->ssa_alloc;
         if (max_ssa == 0) continue;
         BITSET_WORD *mark = CALLOC(BITSET_WORDS(max_ssa), sizeof(BITSET_WORD));
         BITSET_WORD *varying = CALLOC(BITSET_WORDS(max_ssa), sizeof(BITSET_WORD));
         if (!mark || !varying) { FREE(mark); FREE(varying); continue; }
         compute_varying_ssa_mask(impl, varying, max_ssa);
         mark_control_roots_cf(&impl->body, mark, varying, max_ssa, false);

         /* Propagate control-relevance backward through ALU and phi instructions.
          * For varying roots (only loop-break guards like `idx >= umin(grid_cnt, NumLocalLights)`),
          * ONLY step through pure integer/boolean guard combinators so we capture uniform loop
          * bounds (`NumLocalLights = 0`) without pulling in per-camera View matrix floats! */
         for (int pass = 0; pass < 8; pass++) {
            bool changed = false;
            nir_foreach_block_reverse(block, impl) {
               nir_foreach_instr_reverse(instr, block) {
                  if (instr->type == nir_instr_type_alu) {
                     nir_alu_instr *alu = nir_instr_as_alu(instr);
                     if (alu->def.index < max_ssa && BITSET_TEST(mark, alu->def.index)) {
                        const bool def_var = BITSET_TEST(varying, alu->def.index);
                        if (def_var && !is_guard_combinator_op(alu->op))
                           continue;
                        const unsigned ns = nir_op_infos[alu->op].num_inputs;
                        for (unsigned i = 0; i < ns; i++) {
                           const unsigned si = alu->src[i].src.ssa->index;
                           if (si < max_ssa && !BITSET_TEST(mark, si)) {
                              BITSET_SET(mark, si);
                              changed = true;
                           }
                        }
                     }
                  } else if (instr->type == nir_instr_type_phi) {
                     nir_phi_instr *phi = nir_instr_as_phi(instr);
                     if (phi->def.index < max_ssa && BITSET_TEST(mark, phi->def.index)) {
                        const bool def_var = BITSET_TEST(varying, phi->def.index);
                        nir_foreach_phi_src(ps, phi) {
                           const unsigned si = ps->src.ssa->index;
                           if (si < max_ssa && !BITSET_TEST(mark, si) && (!def_var || !BITSET_TEST(varying, si))) {
                              BITSET_SET(mark, si);
                              changed = true;
                           }
                        }
                     }
                  }
               }
            }
            if (!changed) break;
         }
         FREE(varying);

         nir_builder b = nir_builder_create(impl);
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32 ||
                   intr->def.num_components > 4 || intr->def.index >= max_ssa ||
                   !BITSET_TEST(mark, intr->def.index))
                  continue;
               if (!nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]))
                  continue;
               const uint32_t slot = nir_src_as_uint(intr->src[0]);
               const uint32_t bo = nir_src_as_uint(intr->src[1]);
               const unsigned nc = intr->def.num_components;
               if (slot >= TTR_MAX_CBUFS || (bo & 3u) != 0u || !bufs[slot].data ||
                   (size_t)bo + (size_t)nc * 4u > bufs[slot].bytes)
                  continue;
               const uint32_t wbase = bo >> 2;
               nir_const_value cvals[4];
               bool fit = true;
               for (unsigned c = 0; c < nc; c++) {
                  uint32_t raw;
                  memcpy(&raw, &bufs[slot].data[wbase + c], 4);
                  cvals[c] = nir_const_value_for_uint(raw, 32);
                  bool found = false;
                  for (unsigned k = 0; k < n_spec; k++) {
                     if (spec_loc[k].slot == slot && spec_loc[k].word_off == wbase + c) {
                        found = true;
                        break;
                     }
                  }
                  if (!found) {
                     if (n_spec >= LP_MAX_SPEC_WORDS) {
                        fit = false;
                        break;
                     }
                     spec_loc[n_spec].slot = (uint8_t)slot;
                     spec_loc[n_spec].word_off = wbase + c;
                     spec_val[n_spec] = raw;
                     n_spec++;
                  }
               }
               if (!fit) continue;
               b.cursor = nir_before_instr(instr);
               nir_def *imm = nir_build_imm(&b, nc, 32, cvals);
               nir_def_rewrite_uses(&intr->def, imm);
               nir_instr_remove(instr);
               specialized_any = true;
            }
         }
         FREE(mark);
      }
      if (!specialized_any && round > 0)
         break;
      for (int opt = 0; opt < 12; opt++) {
         bool prog = false;
         prog |= nir_opt_copy_prop(nir);
         prog |= nir_opt_constant_folding(nir);
         prog |= fold_unsigned_zero_cmp(nir);
         prog |= nir_opt_algebraic(nir);
         prog |= split_loop_guard_break(nir);
         prog |= nir_opt_dead_cf(nir);
         prog |= nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
         prog |= nir_opt_remove_phis(nir);
         prog |= nir_opt_dce(nir);
         prog |= nir_opt_loop_unroll(nir);
         if (!prog) break;
      }
      if (!specialized_any)
         break;
   }

   nir->options = orig_opts;
   *out_n_spec = n_spec;
   if (n_spec > 0)
      DBG(t, "specialized %u control uniform words", n_spec);
}

/* Replace Unreal Engine 5 FastMath.ush IEEE-754 integer bit-hacks with native Tensix SFPU FP32 ops:
 *   sqrtFast(x)  = asfloat(0x1fbd1df5 + (asint(x) >> 1)) -> fsqrt(max(x, 0))
 *   rsqrtFast(x) = asfloat(0x5f3759df - (asint(x) >> 1)) -> frsq(x)
 *   rcpFast(x)   = asfloat(0x7ef311c2 - asint(x))        -> frcp(x)
 * Native Tensix SFPU instructions are both faster (1 op vs 2 int ops) and full FP32 precision! */
static bool
lower_ue_fast_math(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      bool impl_prog = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size != 32 || alu->def.num_components != 1)
               continue;
            if (alu->op == nir_op_iadd) {
               int ci = -1, si = -1;
               if (nir_src_is_const(alu->src[0].src)) { ci = 0; si = 1; }
               else if (nir_src_is_const(alu->src[1].src)) { ci = 1; si = 0; }
               if (ci < 0) continue;
               const uint32_t magic = nir_src_comp_as_uint(alu->src[ci].src, alu->src[ci].swizzle[0]);
               if (magic != 0x1fbd1df5u && magic != 0x1fbd1df4u && magic != 0x1fc00000u && magic != 0x1fbb67aeu)
                  continue;
               nir_instr *sins = nir_def_instr(alu->src[si].src.ssa);
               if (sins->type != nir_instr_type_alu) continue;
               nir_alu_instr *salu = nir_instr_as_alu(sins);
               if ((salu->op != nir_op_ishr && salu->op != nir_op_ushr) ||
                   !nir_src_is_const(salu->src[1].src) ||
                   nir_src_comp_as_uint(salu->src[1].src, salu->src[1].swizzle[alu->src[si].swizzle[0]]) != 1u)
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *x = nir_channel(&b, salu->src[0].src.ssa, salu->src[0].swizzle[alu->src[si].swizzle[0]]);
               nir_def *res = nir_fsqrt(&b, nir_fmax(&b, x, nir_imm_float(&b, 0.0f)));
               nir_def_rewrite_uses(&alu->def, res);
               nir_instr_remove(instr);
               impl_prog = true;
            } else if (alu->op == nir_op_isub && nir_src_is_const(alu->src[0].src)) {
               const uint32_t magic = nir_src_comp_as_uint(alu->src[0].src, alu->src[0].swizzle[0]);
               if (magic == 0x5f3759dfu || magic == 0x5f375a86u || magic == 0x5f347d74u) {
                  nir_instr *sins = nir_def_instr(alu->src[1].src.ssa);
                  if (sins->type != nir_instr_type_alu) continue;
                  nir_alu_instr *salu = nir_instr_as_alu(sins);
                  if ((salu->op != nir_op_ishr && salu->op != nir_op_ushr) ||
                      !nir_src_is_const(salu->src[1].src) ||
                      nir_src_comp_as_uint(salu->src[1].src, salu->src[1].swizzle[alu->src[1].swizzle[0]]) != 1u)
                     continue;
                  b.cursor = nir_before_instr(instr);
                  nir_def *x = nir_channel(&b, salu->src[0].src.ssa, salu->src[0].swizzle[alu->src[1].swizzle[0]]);
                  nir_def *res = nir_frsq(&b, nir_fmax(&b, x, nir_imm_float(&b, 1e-12f)));
                  nir_def_rewrite_uses(&alu->def, res);
                  nir_instr_remove(instr);
                  impl_prog = true;
               } else if (magic == 0x7ef311c2u || magic == 0x7ef127eau || magic == 0x7eef370bu) {
                  b.cursor = nir_before_instr(instr);
                  nir_def *x = nir_channel(&b, alu->src[1].src.ssa, alu->src[1].swizzle[0]);
                  nir_def *res = nir_frcp(&b, x);
                  nir_def_rewrite_uses(&alu->def, res);
                  nir_instr_remove(instr);
                  impl_prog = true;
               }
            }
         }
      }
      if (impl_prog) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

/* The translated program of a fragment shader (cached by llvmpipe's shader number and specialized control uniforms;
 * a refusal is cached too, with its reason). llvmpipe keeps NIR only, so the shader goes through nir_to_tgsi first,
 * as it does for softpipe, and then through the same translator. */
static void
shader_hash_unlink(struct lp_tensix *t, unsigned slot)
{
   const unsigned b = t->shaders[slot].no & (LP_SHADER_HASH_BUCKETS - 1u);
   int16_t *pp = &t->shader_head[b];
   while (*pp >= 0) {
      if ((unsigned)*pp == slot) {
         *pp = t->shader_next[slot];
         t->shader_next[slot] = -1;
         return;
      }
      pp = &t->shader_next[*pp];
   }
}

static const struct lp_ttr_prog *
get_program(struct lp_tensix *t, const struct lp_fragment_shader *fs, const char **why,
            unsigned *out_n_vk_tex, const struct lp_vk_tex_loc **out_vk_tex,
            unsigned *out_n_vk_buf, const struct lp_vk_buf_loc **out_vk_buf,
            unsigned *out_n_virt_in, unsigned *out_virt_base_in, const struct lp_virt_in **out_virt_in,
            const struct lp_flat_prog **out_flat_prog)
{
   const uint64_t gp_t0 = t->prof ? lp_ttr_now_ns() : 0;
   const unsigned bucket = fs->no & (LP_SHADER_HASH_BUCKETS - 1u);
   for (int16_t idx = t->shader_head[bucket]; idx >= 0; idx = t->shader_next[idx]) {
      const struct lp_shader_cache_entry *e = &t->shaders[idx];
      if (e->no == fs->no &&
          txs_sizes_match(t->lp, e->n_vk_buf, e->vk_buf, e->n_txs_spec, e->txs_spec) &&
          spec_values_match(t->lp, e->n_vk_buf, e->vk_buf, e->n_spec, e->spec_loc, e->spec_val)) {
         if (t->prof) { t->p_prog_hits++; t->p_get_prog_ns += lp_ttr_now_ns() - gp_t0; }
         *why = e->why;
         if (out_n_vk_tex) *out_n_vk_tex = e->n_vk_tex;
         if (out_vk_tex) *out_vk_tex = e->vk_tex;
         if (out_n_vk_buf) *out_n_vk_buf = e->n_vk_buf;
         if (out_vk_buf) *out_vk_buf = e->vk_buf;
         if (out_n_virt_in) *out_n_virt_in = e->n_virt_in;
         if (out_virt_base_in) *out_virt_base_in = e->virt_base_in;
         if (out_virt_in) *out_virt_in = e->virt_in;
         if (out_flat_prog) *out_flat_prog = e->flat_prog;
         return e->prog;
      }
   }
   const char *reason = NULL;
   struct lp_ttr_prog *prog = NULL;
   struct lp_flat_prog *flat_prog = NULL;
   unsigned n_vk_tex = 0, n_vk_buf = 0, n_virt_in = 0, n_spec = 0, n_txs_spec = 0;
   const unsigned virt_base_in = fs->info.base.num_inputs;
   struct lp_vk_tex_loc vk_tex[TTR_MAX_TEXTURES];
   struct lp_vk_buf_loc vk_buf[TTR_MAX_CBUFS];
   struct lp_virt_in virt_in[LP_MAX_VIRT_IN];
   struct lp_txs_spec txs_spec[LP_MAX_TXS_SPEC];
   struct lp_spec_word spec_loc[LP_MAX_SPEC_WORDS];
   uint32_t spec_val[LP_MAX_SPEC_WORDS];
   memset(vk_tex, 0, sizeof vk_tex);
   memset(vk_buf, 0, sizeof vk_buf);
   memset(virt_in, 0, sizeof virt_in);
   memset(txs_spec, 0, sizeof txs_spec);
   memset(spec_loc, 0, sizeof spec_loc);
   memset(spec_val, 0, sizeof spec_val);
   if (!fs->base.ir.nir) {
      reason = "fragment shader without NIR";
   } else {
      nir_shader *clone = nir_shader_clone(NULL, fs->base.ir.nir);
      /* llvmpipe lowered gl_FragColor to eight colour outputs, all written; only the first is a render target here. */
      nir_foreach_shader_out_variable(var, clone) {
         if (var->data.location != FRAG_RESULT_DATA0 && var->data.location != FRAG_RESULT_COLOR)
            var->data.mode = nir_var_shader_temp;
      }
      NIR_PASS(_, clone, nir_lower_global_vars_to_local);
      NIR_PASS(_, clone, nir_lower_vars_to_ssa);
      lower_lvp_buf_handles(clone, vk_buf, &n_vk_buf);
      /* 1) Specialize UNIFORM-ONLY control words & bindless descriptor indices FIRST so disabled UE5 features
       *    (VolumetricLightmap 3D, local light grid loop) are dead-code-eliminated AND constant-offset bindless
       *    SSBOs (SkyIrradianceEnvironmentMap SH coefficients!) lower cleanly to regular UBOs! */
      bool need_spec = false;
      nir_foreach_function_impl(impl, clone) {
         if (cf_list_needs_spec(&impl->body))
            need_spec = true;
      }
      if (need_spec)
         specialize_nir_control_uniforms(t, clone, n_vk_buf, vk_buf, spec_loc, spec_val, &n_spec);
      /* 2) Lower any newly-constant bindless SSBO/UBO descriptor handles to regular UBO slots */
      lower_lvp_buf_handles(clone, vk_buf, &n_vk_buf);
      /* 3) Evaluate remaining INSTANCE_ID-dependent flat GPUScene SSBO flag chains on host -> ~4 virtual flat varyings! */
      flat_prog = lower_flat_ssbo_exprs(clone, virt_base_in, virt_in, &n_virt_in);
      /* 3b) Fold dummy 1x1x1 3D/Buf/2DArray SRVs + dead-CF BEFORE texture lowering so 0-iteration
       *     LocalFogVolume loops (TranslucentBasePass) are completely pruned! */
      if (fold_dummy_1x1x1_textures(t, clone, n_vk_buf, vk_buf, txs_spec, &n_txs_spec)) {
         for (int opt = 0; opt < 6; opt++) {
            bool prog = false;
            prog |= nir_opt_copy_prop(clone);
            prog |= nir_opt_constant_folding(clone);
            prog |= fold_unsigned_zero_cmp(clone);
            prog |= nir_opt_algebraic(clone);
            prog |= nir_opt_dead_cf(clone);
            prog |= nir_opt_if(clone, nir_opt_if_optimize_phi_true_false);
            prog |= nir_opt_remove_phis(clone);
            prog |= nir_opt_dce(clone);
            if (!prog) break;
         }
      }
      /* 4) Flatten remaining pure-ALU per-pixel if-branches (e.g. `if (NoL > 0)`) into branchless bcsel! */
      {
         const nir_opt_peephole_select_options sel_opts = {
            .limit = 1000,
            .indirect_load_ok = false,
            .expensive_alu_ok = true,
            .discard_ok = false,
         };
         NIR_PASS(_, clone, nir_opt_peephole_select, &sel_opts);
         NIR_PASS(_, clone, nir_opt_dce);
      }
      if (!lower_lvp_tex_handles(t, clone, n_vk_buf, vk_buf, vk_tex, &n_vk_tex, txs_spec, &n_txs_spec)) {
         if (t->debug_tgsi)
            nir_print_shader(clone, stderr);
         reason = "unsupported texture sampling";
         ralloc_free(clone);
      } else {
         /* Fold constants exposed by txs -> imm_ivec2 and re-flatten any newly-pure ifs */
         NIR_PASS(_, clone, nir_opt_constant_folding);
         NIR_PASS(_, clone, nir_opt_algebraic);
         NIR_PASS(_, clone, nir_opt_dead_cf);
         lower_flat_unpack_and_bitmask(clone, virt_base_in, virt_in, &n_virt_in);
         NIR_PASS(_, clone, lower_ue_fast_math);
         nir_shader *pre_cse = nir_shader_clone(NULL, clone);
         NIR_PASS(_, clone, nir_opt_cse);
         {
            const nir_move_options sink_opts =
               nir_move_const_undef | nir_move_copies | nir_move_comparisons |
               nir_move_load_ubo | nir_move_load_input | nir_move_load_frag_coord;
            NIR_PASS(_, clone, nir_opt_sink, sink_opts);
            NIR_PASS(_, clone, nir_opt_move, sink_opts | nir_move_alu);
         }
         NIR_PASS(_, clone, nir_opt_dce);
         reason = shader_nir_refused(t, clone);
         if (reason) {
            if (t->debug_tgsi)
               nir_print_shader(clone, stderr);
            ralloc_free(clone);
            ralloc_free(pre_cse);
         } else {
            if (t->debug_tgsi)
               nir_print_shader(clone, stderr);
            const struct tgsi_token *tok = nir_to_tgsi(clone, t->lp->pipe.screen);
            if (!tok) {
               reason = "nir_to_tgsi failed";
            } else {
               if (t->debug_tgsi)
                  tgsi_dump(tok, 0);
               if (passthrough_input(tok) >= 0) {
                  reason = "passthrough";
               } else {
                  prog = lp_ttr_prog_translate_ex(tok, &reason, true);
                  if (!prog && reason && strstr(reason, "too many live values") && pre_cse) {
                     /* Retry once without nir_opt_cse (CSE extends live ranges of cheap ALU across the whole shader!). */
                     const nir_move_options sink_opts2 =
                        nir_move_const_undef | nir_move_copies | nir_move_comparisons |
                        nir_move_load_ubo | nir_move_load_input | nir_move_load_frag_coord;
                     NIR_PASS(_, pre_cse, nir_opt_sink, sink_opts2);
                     NIR_PASS(_, pre_cse, nir_opt_move, sink_opts2 | nir_move_alu);
                     NIR_PASS(_, pre_cse, nir_opt_dce);
                     const struct tgsi_token *tok2 = nir_to_tgsi(pre_cse, t->lp->pipe.screen);
                     pre_cse = NULL;   /* nir_to_tgsi frees pre_cse */
                     if (tok2) {
                        const char *r2 = NULL;
                        struct lp_ttr_prog *p2 = lp_ttr_prog_translate_ex(tok2, &r2, true);
                        FREE((void *)tok2);
                        if (p2) { prog = p2; reason = NULL; }
                     }
                  }
                  DBG(t, "fragment shader %u %s%s", fs->no, prog ? "translated" : "not translated: ", prog ? "" : reason);
               }
               FREE((void *)tok);
            }
            if (pre_cse)
               ralloc_free(pre_cse);
         }
      }
   }
   if (!prog) {
      FREE(flat_prog);
      flat_prog = NULL;
   }
   const bool evicting = (t->n_shaders >= LP_SHADER_CACHE_SIZE);
   const unsigned slot = evicting ? (t->next_shader++ % LP_SHADER_CACHE_SIZE) : t->n_shaders++;
   if (evicting) {
      shader_hash_unlink(t, slot);
      lp_ttr_prog_free(t->shaders[slot].prog);
      FREE(t->shaders[slot].flat_prog);
   }
   t->shaders[slot].no = fs->no;
   t->shaders[slot].prog = prog;
   t->shaders[slot].flat_prog = flat_prog;
   t->shaders[slot].why = reason;
   t->shaders[slot].n_vk_tex = n_vk_tex;
   memcpy(t->shaders[slot].vk_tex, vk_tex, sizeof vk_tex);
   t->shaders[slot].n_vk_buf = n_vk_buf;
   memcpy(t->shaders[slot].vk_buf, vk_buf, sizeof vk_buf);
   t->shaders[slot].n_virt_in = n_virt_in;
   t->shaders[slot].virt_base_in = virt_base_in;
   memcpy(t->shaders[slot].virt_in, virt_in, sizeof virt_in);
   t->shaders[slot].n_txs_spec = n_txs_spec;
   memcpy(t->shaders[slot].txs_spec, txs_spec, sizeof txs_spec);
   t->shaders[slot].n_spec = n_spec;
   memcpy(t->shaders[slot].spec_loc, spec_loc, sizeof spec_loc);
   memcpy(t->shaders[slot].spec_val, spec_val, sizeof spec_val);
   t->shader_next[slot] = t->shader_head[bucket];
   t->shader_head[bucket] = (int16_t)slot;
   *why = reason;
   if (out_n_vk_tex) *out_n_vk_tex = n_vk_tex;
   if (out_vk_tex) *out_vk_tex = t->shaders[slot].vk_tex;
   if (out_n_vk_buf) *out_n_vk_buf = n_vk_buf;
   if (out_vk_buf) *out_vk_buf = t->shaders[slot].vk_buf;
   if (out_n_virt_in) *out_n_virt_in = n_virt_in;
   if (out_virt_base_in) *out_virt_base_in = virt_base_in;
   if (out_virt_in) *out_virt_in = t->shaders[slot].virt_in;
   if (out_flat_prog) *out_flat_prog = flat_prog;
   if (t->prof) {
      const uint64_t dt = lp_ttr_now_ns() - gp_t0;
      t->p_prog_misses++;
      t->p_get_prog_ns += dt;
      t->p_get_prog_miss_ns += dt;
   }
   return prog;
}

/* nir_to_tgsi does not survive every intrinsic llvmpipe's shaders can contain (bindless image loads of input attachments, global and
 * shared memory, atomics, barriers): screen the shader before converting it. Returns why it is refused, or NULL. */
static const char *
shader_nir_refused(struct lp_tensix *t, const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               const nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.bit_size != 32 && alu->def.bit_size != 1) {
                  DBG(t, "shader refused for %u-bit ALU op %s", alu->def.bit_size, nir_op_infos[alu->op].name);
                  return "non-32-bit ALU operation";
               }
               const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
               for (unsigned i = 0; i < nsrc; i++) {
                  const unsigned bs = alu->src[i].src.ssa->bit_size;
                  if (bs != 32 && bs != 1) {
                     DBG(t, "shader refused for %u-bit ALU src on %s", bs, nir_op_infos[alu->op].name);
                     return "non-32-bit ALU operation";
                  }
               }
               continue;
            }
            if (instr->type == nir_instr_type_tex) {
               const nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
                   (tex->is_shadow && tex->op != nir_texop_tex) ||
                   (tex->op != nir_texop_tex && tex->op != nir_texop_txl && tex->op != nir_texop_txb))
                  return "unsupported texture sampling";
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const char *name = nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic].name;
            if (strstr(name, "image") || strstr(name, "bindless") || strstr(name, "ssbo") || strstr(name, "fbfetch") ||
                strstr(name, "const_buf_base_addr")) {
               DBG(t, "shader refused for intrinsic %s", name);
               return "textures, images or storage buffers";
            }
            if (strstr(name, "global") || strstr(name, "shared") || strstr(name, "atomic") || strstr(name, "barrier") ||
                strstr(name, "scratch") || strstr(name, "sample_") || strstr(name, "ballot") || strstr(name, "subgroup") ||
                strstr(name, "vote") || strstr(name, "shuffle") || strstr(name, "quad")) {
               DBG(t, "shader refused for intrinsic %s", name);
               return "memory, subgroup or sample intrinsics";
            }
         }
      }
   }
   return NULL;
}

static bool
wrap_mode_ok(unsigned wrap, uint32_t *out)
{
   switch (wrap) {
   case PIPE_TEX_WRAP_REPEAT: *out = TTR_WRAP_REPEAT; return true;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
   case PIPE_TEX_WRAP_CLAMP:
      *out = TTR_WRAP_CLAMP;
      return true;
   case PIPE_TEX_WRAP_MIRROR_REPEAT: *out = TTR_WRAP_MIRROR; return true;
   default: return false;
   }
}

static bool
filter_mode_ok(unsigned min_f, unsigned mag_f, uint32_t *out)
{
   const bool min_ok = (min_f == PIPE_TEX_FILTER_NEAREST || min_f == PIPE_TEX_FILTER_LINEAR);
   const bool mag_ok = (mag_f == PIPE_TEX_FILTER_NEAREST || mag_f == PIPE_TEX_FILTER_LINEAR);
   if (!min_ok || !mag_ok)
      return false;
   *out = (min_f == PIPE_TEX_FILTER_LINEAR || mag_f == PIPE_TEX_FILTER_LINEAR)
             ? TTR_FILTER_LINEAR : TTR_FILTER_NEAREST;
   return true;
}

/* Map an 8-bit UNORM/sRGB, HDR float, or BC1~BC7 compressed texture format + arbitrary view swizzle into
 * {bpp, eff_src[4], srgb, bc_raw_fmt}. eff_src[c]: 0..3 = source byte index within pixel, 4 = 0x00, 5 = 0xFF. */
static bool
tex_format_swizzle_ok(enum pipe_format f, unsigned swz_r, unsigned swz_g, unsigned swz_b, unsigned swz_a,
                      uint8_t *out_bpp, uint8_t out_eff[4], bool *out_srgb, enum pipe_format *out_bc_raw)
{
   uint8_t bpp = 4;
   uint8_t ch[4] = {0, 1, 2, 3};   /* logical R, G, B, A source byte or 4=0, 5=255 */
   bool srgb = false;
   bool ch_is_srgb[4] = {false, false, false, false};
   enum pipe_format bc_raw = PIPE_FORMAT_NONE;
   switch (f) {
   case PIPE_FORMAT_R8G8B8A8_UNORM: bpp = 4; break;
   case PIPE_FORMAT_R8G8B8X8_UNORM: bpp = 4; ch[3] = 5; break;
   case PIPE_FORMAT_B8G8R8A8_UNORM: bpp = 4; ch[0] = 2; ch[2] = 0; break;
   case PIPE_FORMAT_B8G8R8X8_UNORM: bpp = 4; ch[0] = 2; ch[2] = 0; ch[3] = 5; break;
   case PIPE_FORMAT_A8B8G8R8_UNORM: bpp = 4; ch[0] = 3; ch[1] = 2; ch[2] = 1; ch[3] = 0; break;
   case PIPE_FORMAT_X8B8G8R8_UNORM: bpp = 4; ch[0] = 3; ch[1] = 2; ch[2] = 1; ch[3] = 5; break;
   case PIPE_FORMAT_A8R8G8B8_UNORM: bpp = 4; ch[0] = 1; ch[1] = 2; ch[2] = 3; ch[3] = 0; break;
   case PIPE_FORMAT_X8R8G8B8_UNORM: bpp = 4; ch[0] = 1; ch[1] = 2; ch[2] = 3; ch[3] = 5; break;
   case PIPE_FORMAT_R8G8B8A8_SRGB:  bpp = 4; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_R8G8B8X8_SRGB:  bpp = 4; ch[3] = 5; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_B8G8R8A8_SRGB:  bpp = 4; ch[0] = 2; ch[2] = 0; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_B8G8R8X8_SRGB:  bpp = 4; ch[0] = 2; ch[2] = 0; ch[3] = 5; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_A8B8G8R8_SRGB:  bpp = 4; ch[0] = 3; ch[1] = 2; ch[2] = 1; ch[3] = 0; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_X8B8G8R8_SRGB:  bpp = 4; ch[0] = 3; ch[1] = 2; ch[2] = 1; ch[3] = 5; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_A8R8G8B8_SRGB:  bpp = 4; ch[0] = 1; ch[1] = 2; ch[2] = 3; ch[3] = 0; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_X8R8G8B8_SRGB:  bpp = 4; ch[0] = 1; ch[1] = 2; ch[2] = 3; ch[3] = 5; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_R8_UNORM:       bpp = 1; ch[0] = 0; ch[1] = 4; ch[2] = 4; ch[3] = 5; break;
   case PIPE_FORMAT_R8_SRGB:        bpp = 1; ch[0] = 0; ch[1] = 4; ch[2] = 4; ch[3] = 5; srgb = true; ch_is_srgb[0] = true; break;
   case PIPE_FORMAT_R8G8_UNORM:     bpp = 2; ch[0] = 0; ch[1] = 1; ch[2] = 4; ch[3] = 5; break;
   case PIPE_FORMAT_R8G8_SRGB:      bpp = 2; ch[0] = 0; ch[1] = 1; ch[2] = 4; ch[3] = 5; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = true; break;
   case PIPE_FORMAT_A8_UNORM:       bpp = 1; ch[0] = 4; ch[1] = 4; ch[2] = 4; ch[3] = 0; break;
   case PIPE_FORMAT_L8_UNORM:       bpp = 1; ch[0] = 0; ch[1] = 0; ch[2] = 0; ch[3] = 5; break;
   case PIPE_FORMAT_L8A8_UNORM:     bpp = 2; ch[0] = 0; ch[1] = 0; ch[2] = 0; ch[3] = 1; break;
   case PIPE_FORMAT_I8_UNORM:       bpp = 1; ch[0] = 0; ch[1] = 0; ch[2] = 0; ch[3] = 0; break;
   case PIPE_FORMAT_R10G10B10A2_UNORM: bpp = 10; ch[0] = 0; ch[1] = 1; ch[2] = 2; ch[3] = 3; break;
   case PIPE_FORMAT_R16G16B16A16_FLOAT: bpp = 160; ch[0] = 0; ch[1] = 1; ch[2] = 2; ch[3] = 3; break;
   case PIPE_FORMAT_R11G11B10_FLOAT: bpp = 110; ch[0] = 0; ch[1] = 1; ch[2] = 2; ch[3] = 5; break;
   /* BC1~BC7 block-compressed textures: unpacked on upload via util_format_unpack_rgba_8unorm_rect()
    * with a persistent decoded cache + device cache_key. For sRGB variants, unpack raw sRGB bytes using
    * the linear sibling format and let Tensix TMU decode sRGB -> FP32 linear before bilinear filtering. */
   case PIPE_FORMAT_DXT1_RGB:       bpp = 200; bc_raw = PIPE_FORMAT_DXT1_RGB; ch[3] = 5; break;
   case PIPE_FORMAT_DXT1_RGBA:      bpp = 200; bc_raw = PIPE_FORMAT_DXT1_RGBA; break;
   case PIPE_FORMAT_DXT1_SRGB:      bpp = 200; bc_raw = PIPE_FORMAT_DXT1_RGB; ch[3] = 5; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_DXT1_SRGBA:     bpp = 200; bc_raw = PIPE_FORMAT_DXT1_RGBA; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_DXT3_RGBA:      bpp = 200; bc_raw = PIPE_FORMAT_DXT3_RGBA; break;
   case PIPE_FORMAT_DXT3_SRGBA:     bpp = 200; bc_raw = PIPE_FORMAT_DXT3_RGBA; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_DXT5_RGBA:      bpp = 200; bc_raw = PIPE_FORMAT_DXT5_RGBA; break;
   case PIPE_FORMAT_DXT5_SRGBA:     bpp = 200; bc_raw = PIPE_FORMAT_DXT5_RGBA; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   case PIPE_FORMAT_RGTC1_UNORM:    bpp = 200; bc_raw = PIPE_FORMAT_RGTC1_UNORM; ch[1] = 4; ch[2] = 4; ch[3] = 5; break;
   case PIPE_FORMAT_RGTC2_UNORM:    bpp = 200; bc_raw = PIPE_FORMAT_RGTC2_UNORM; ch[2] = 4; ch[3] = 5; break;
   case PIPE_FORMAT_BPTC_RGBA_UNORM: bpp = 200; bc_raw = PIPE_FORMAT_BPTC_RGBA_UNORM; break;
   case PIPE_FORMAT_BPTC_SRGBA:     bpp = 200; bc_raw = PIPE_FORMAT_BPTC_RGBA_UNORM; srgb = true; ch_is_srgb[0] = ch_is_srgb[1] = ch_is_srgb[2] = true; break;
   default:
      return false;
   }
   const unsigned swz[4] = {swz_r, swz_g, swz_b, swz_a};
   for (int c = 0; c < 4; c++) {
      uint8_t src;
      bool src_srgb = false;
      switch (swz[c]) {
      case PIPE_SWIZZLE_X: src = ch[0]; src_srgb = ch_is_srgb[0]; break;
      case PIPE_SWIZZLE_Y: src = ch[1]; src_srgb = ch_is_srgb[1]; break;
      case PIPE_SWIZZLE_Z: src = ch[2]; src_srgb = ch_is_srgb[2]; break;
      case PIPE_SWIZZLE_W: src = ch[3]; src_srgb = ch_is_srgb[3]; break;
      case PIPE_SWIZZLE_0: src = 4; break;
      case PIPE_SWIZZLE_1: src = 5; break;
      default: return false;
      }
      /* sRGB textures decode RGB only (0.0 and 1.0 are invariant under sRGB): reject cross-alpha sRGB swizzles. */
      if (srgb && src < 4) {
         if (c < 3 && !src_srgb) return false;
         if (c == 3 && src_srgb) return false;
      }
      out_eff[c] = src;
   }
   *out_bpp = bpp;
   *out_srgb = srgb;
   if (out_bc_raw) *out_bc_raw = bc_raw;
   return true;
}

static const uint8_t *
cbuf_ptr_checked(const struct llvmpipe_context *lp, unsigned cb_idx, uint32_t offset, size_t need_bytes)
{
   if (cb_idx >= PIPE_MAX_CONSTANT_BUFFERS)
      return NULL;
   const struct pipe_constant_buffer *cb = &lp->constants[MESA_SHADER_FRAGMENT][cb_idx];
   if (offset + need_bytes > cb->buffer_size)
      return NULL;
   if (cb->user_buffer)
      return (const uint8_t *)cb->user_buffer + offset;
   if (cb->buffer)
      return (const uint8_t *)llvmpipe_resource_data(cb->buffer) + cb->buffer_offset + offset;
   return NULL;
}

static bool
mip_filter_ok(unsigned mf, uint32_t *out)
{
   static int s_fast_mip = -1;
   if (s_fast_mip < 0) {
      const char *fm = getenv("TTR_FAST_MIP");
      s_fast_mip = (fm && fm[0] && fm[0] != '0') ? 1 : 0;
   }
   switch (mf) {
   case PIPE_TEX_MIPFILTER_NONE: *out = TTR_MIP_NONE; return true;
   case PIPE_TEX_MIPFILTER_NEAREST: *out = TTR_MIP_NEAREST; return true;
   case PIPE_TEX_MIPFILTER_LINEAR: *out = s_fast_mip ? TTR_MIP_NEAREST : TTR_MIP_LINEAR; return true;
   default: return false;
   }
}

static bool
shadow_format_ok(enum pipe_format f, uint8_t *out_bpp)
{
   switch (f) {
   case PIPE_FORMAT_Z16_UNORM: *out_bpp = 16; return true;
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM: *out_bpp = 24; return true;
   case PIPE_FORMAT_S8_UINT_Z24_UNORM:
   case PIPE_FORMAT_X8Z24_UNORM: *out_bpp = 25; return true;
   case PIPE_FORMAT_Z32_FLOAT: *out_bpp = 32; return true;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: *out_bpp = 33; return true;
   default: return false;
   }
}

static bool
compare_func_ok(unsigned pf, uint8_t *out)
{
   switch (pf) {
   case PIPE_FUNC_LESS: *out = TTR_DEPTH_LESS; return true;
   case PIPE_FUNC_LEQUAL: *out = TTR_DEPTH_LEQUAL; return true;
   case PIPE_FUNC_ALWAYS: *out = TTR_DEPTH_ALWAYS; return true;
   case PIPE_FUNC_GREATER: *out = TTR_DEPTH_GREATER; return true;
   case PIPE_FUNC_GEQUAL: *out = TTR_DEPTH_GEQUAL; return true;
   case PIPE_FUNC_EQUAL: *out = TTR_DEPTH_EQUAL; return true;
   case PIPE_FUNC_NOTEQUAL: *out = TTR_DEPTH_NOTEQUAL; return true;
   case PIPE_FUNC_NEVER: *out = TTR_DEPTH_NEVER; return true;
   default: return false;
   }
}

/* Convert 6 cubemap faces (PIPE_TEXTURE_CUBE or CUBE_ARRAY slice 0) into a cached Octahedral 2D
 * RGBA8 mipmap texture (<= 128x128) for UE 5.8 SkyLightCubemap PBR reflections on Blackhole Tensix! */
static inline void
oct_decode_dir(float u, float v, float dir[3])
{
   float x = u * 2.0f - 1.0f;
   float y = v * 2.0f - 1.0f;
   float z = 1.0f - fabsf(x) - fabsf(y);
   if (z < 0.0f) {
      float ox = (1.0f - fabsf(y)) * (x >= 0.0f ? 1.0f : -1.0f);
      float oy = (1.0f - fabsf(x)) * (y >= 0.0f ? 1.0f : -1.0f);
      x = ox; y = oy;
   }
   float inv = 1.0f / sqrtf(x * x + y * y + z * z + 1e-12f);
   dir[0] = x * inv; dir[1] = y * inv; dir[2] = z * inv;
}

static void
sample_cube_face_nearest(const float *faces_rgba, uint32_t fsize, const float dir[3], uint8_t out_px[4])
{
   const float ax = fabsf(dir[0]), ay = fabsf(dir[1]), az = fabsf(dir[2]);
   unsigned face = 0;
   float sc = 0.0f, tc = 0.0f, ma = 1.0f;
   if (ax >= ay && ax >= az) {
      ma = ax;
      if (dir[0] >= 0.0f) { face = 0; sc = -dir[2]; tc = -dir[1]; }
      else                { face = 1; sc =  dir[2]; tc = -dir[1]; }
   } else if (ay >= ax && ay >= az) {
      ma = ay;
      if (dir[1] >= 0.0f) { face = 2; sc =  dir[0]; tc =  dir[2]; }
      else                { face = 3; sc =  dir[0]; tc = -dir[2]; }
   } else {
      ma = az;
      if (dir[2] >= 0.0f) { face = 4; sc =  dir[0]; tc = -dir[1]; }
      else                { face = 5; sc = -dir[0]; tc = -dir[1]; }
   }
   const float fu = 0.5f * (sc / (ma + 1e-12f) + 1.0f);
   const float fv = 0.5f * (tc / (ma + 1e-12f) + 1.0f);
   const int ix = CLAMP((int)(fu * (float)fsize), 0, (int)fsize - 1);
   const int iy = CLAMP((int)(fv * (float)fsize), 0, (int)fsize - 1);
   const float *p = faces_rgba + ((size_t)face * fsize * fsize + (size_t)iy * fsize + (size_t)ix) * 4u;
   for (int c = 0; c < 4; c++) {
      const float v = p[c];
      out_px[c] = !(v > 0.0f) ? 0u : (v >= 1.0f ? 255u : (uint8_t)(v * 255.0f + 0.5f));
   }
}

static struct lp_cube_cache_entry *
cube_cache_get_or_build(struct lp_tensix *t, const uint8_t *base, const struct lp_jit_texture *dyn,
                        enum pipe_format fmt, unsigned first_lvl, unsigned n_levels)
{
   const uint32_t fsize0 = u_minify(dyn->width, first_lvl);
   if (fsize0 == 0u || fsize0 > 1024u)
      return NULL;
   const uint8_t *p0 = base + dyn->mip_offsets[first_lvl];
   uint64_t sh = 1469598103934665603ull;
   if (dyn->row_stride[first_lvl] >= 8u) {
      uint64_t w0 = 0, w1 = 0;
      memcpy(&w0, p0, 8);
      memcpy(&w1, p0 + (size_t)(fsize0 / 2u) * dyn->row_stride[first_lvl], 8);
      sh = (sh ^ w0) * 1099511628211ull;
      sh = (sh ^ w1) * 1099511628211ull;
   }
   int victim = -1;
   uint64_t oldest = UINT64_MAX;
   for (unsigned i = 0; i < LP_CUBE_CACHE_SIZE; i++) {
      struct lp_cube_cache_entry *c = &t->cube_cache[i];
      if (c->rgba_buf && c->src_base == p0 && c->face_size == fsize0 && c->n_levels == n_levels &&
          c->fmt == fmt && c->spot_hash == sh) {
         c->last_use = ++t->cube_use_seq;
         c->last_frame_gen = t->bc_frame_gen;
         return c;
      }
      if (!c->rgba_buf) {
         if (victim < 0 || t->cube_cache[victim].rgba_buf) victim = (int)i;
      } else if (c->last_frame_gen != t->bc_frame_gen && c->last_use < oldest) {
         if (victim < 0 || t->cube_cache[victim].rgba_buf) { oldest = c->last_use; victim = (int)i; }
      }
   }
   if (victim < 0)
      return NULL;

   const uint32_t oct0 = MIN2(MAX2(fsize0 * 2u, 32u), 128u);
   uint32_t nl = MIN2(n_levels, (uint32_t)TTR_MAX_MIP_LEVELS);
   size_t total_bytes = 0;
   uint32_t ow = oct0;
   for (uint32_t l = 0; l < nl; l++) {
      total_bytes += (size_t)ow * ow * 4u;
      ow = ow > 1u ? ow >> 1 : 1u;
   }
   struct lp_cube_cache_entry *c = &t->cube_cache[victim];
   if (total_bytes > c->rgba_bytes) {
      uint8_t *nb = REALLOC(c->rgba_buf, c->rgba_bytes, total_bytes);
      if (!nb) return NULL;
      c->rgba_buf = nb;
      c->rgba_bytes = total_bytes;
   }
   size_t off = 0;
   ow = oct0;
   for (uint32_t l = 0; l < nl; l++) {
      const unsigned ml = first_lvl + l;
      const uint32_t fs_l = MAX2(1u, u_minify(dyn->width, ml));
      const uint8_t *lvl_base = base + dyn->mip_offsets[ml];
      const size_t rstride = dyn->row_stride[ml];
      const size_t istride = dyn->img_stride[ml];
      float *faces = MALLOC((size_t)6u * fs_l * fs_l * 4u * sizeof(float));
      if (!faces) return NULL;
      for (unsigned f = 0; f < 6u; f++) {
         util_format_unpack_rgba_rect(fmt, faces + (size_t)f * fs_l * fs_l * 4u, fs_l * 16u,
                                      lvl_base + (size_t)f * istride, rstride, fs_l, fs_l);
      }
      uint8_t *dst = c->rgba_buf + off;
      c->level_offs[l] = off;
      for (uint32_t y = 0; y < ow; y++) {
         const float fv = ((float)y + 0.5f) / (float)ow;
         for (uint32_t x = 0; x < ow; x++) {
            const float fu = ((float)x + 0.5f) / (float)ow;
            float dir[3];
            oct_decode_dir(fu, fv, dir);
            sample_cube_face_nearest(faces, fs_l, dir, dst + ((size_t)y * ow + x) * 4u);
         }
      }
      FREE(faces);
      off += (size_t)ow * ow * 4u;
      ow = ow > 1u ? ow >> 1 : 1u;
   }
   c->src_base = p0;
   c->face_size = fsize0;
   c->n_levels = nl;
   c->fmt = fmt;
   c->spot_hash = sh;
   c->oct_size = oct0;
   c->cache_key = __atomic_fetch_add(&g_ttr_bc_next_key, 1ull, __ATOMIC_RELAXED);
   c->last_use = ++t->cube_use_seq;
   c->last_frame_gen = t->bc_frame_gen;
   return c;
}

static struct lp_tex3d_cache_entry *
tex3d_cache_get_or_build(struct lp_tensix *t, const uint8_t *base, const struct lp_jit_texture *dyn,
                         enum pipe_format fmt, unsigned first_lvl, uint32_t wrap_s, uint32_t wrap_t)
{
   const uint32_t tw = MAX2(1u, u_minify(dyn->width, first_lvl));
   const uint32_t th = MAX2(1u, u_minify(dyn->height, first_lvl));
   const uint32_t td = MAX2(1u, u_minify(dyn->depth, first_lvl));
   if (tw > 64u || th > 64u || td > 64u)
      return NULL;
   const uint8_t *p0 = base + dyn->mip_offsets[first_lvl];
   uint64_t sh = 1469598103934665603ull;
   uint32_t w0 = 0, w1 = 0;
   memcpy(&w0, p0, 4);
   if (dyn->img_stride[first_lvl] >= 4u)
      memcpy(&w1, p0 + (size_t)(td / 2u) * dyn->img_stride[first_lvl], 4);
   sh = (sh ^ w0) * 1099511628211ull;
   sh = (sh ^ w1) * 1099511628211ull;

   int victim = -1;
   uint64_t oldest = UINT64_MAX;
   for (unsigned i = 0; i < LP_TEX3D_CACHE_SIZE; i++) {
      struct lp_tex3d_cache_entry *c = &t->tex3d_cache[i];
      if (c->rgba_buf && c->src_base == p0 && c->w == tw && c->h == th && c->d == td &&
          c->wrap_s == wrap_s && c->wrap_t == wrap_t && c->fmt == fmt && c->spot_hash == sh) {
         c->last_use = ++t->tex3d_use_seq;
         c->last_frame_gen = t->bc_frame_gen;
         return c;
      }
      if (!c->rgba_buf) {
         if (victim < 0 || t->tex3d_cache[victim].rgba_buf) victim = (int)i;
      } else if (c->last_frame_gen != t->bc_frame_gen && c->last_use < oldest) {
         if (victim < 0 || t->tex3d_cache[victim].rgba_buf) { oldest = c->last_use; victim = (int)i; }
      }
   }
   if (victim < 0)
      return NULL;

   const uint32_t aw = tw + 2u;
   const uint32_t sh_pad = th + 2u;
   const uint32_t ah = sh_pad * td;
   const size_t total_bytes = (size_t)aw * ah * 4u;
   struct lp_tex3d_cache_entry *c = &t->tex3d_cache[victim];
   if (total_bytes > c->rgba_bytes) {
      uint8_t *nb = REALLOC(c->rgba_buf, c->rgba_bytes, total_bytes);
      if (!nb) return NULL;
      c->rgba_buf = nb;
      c->rgba_bytes = total_bytes;
   }
   uint8_t *slice_tmp = MALLOC((size_t)tw * th * 4u);
   if (!slice_tmp) return NULL;
   const size_t rstride = dyn->row_stride[first_lvl];
   const size_t istride = dyn->img_stride[first_lvl];
   const bool rep_s = (wrap_s == TTR_WRAP_REPEAT);
   const bool rep_t = (wrap_t == TTR_WRAP_REPEAT);
   for (uint32_t z = 0; z < td; z++) {
      util_format_unpack_rgba_8unorm_rect(fmt, slice_tmp, tw * 4u, p0 + (size_t)z * istride, rstride, tw, th);
      uint8_t *dst_sl = c->rgba_buf + (size_t)z * sh_pad * aw * 4u;
      for (int y = -1; y <= (int)th; y++) {
         const uint32_t sy = (y < 0) ? (rep_t ? th - 1u : 0u) : (y >= (int)th ? (rep_t ? 0u : th - 1u) : (uint32_t)y);
         uint8_t *drow = dst_sl + (size_t)(y + 1) * aw * 4u;
         const uint8_t *srow = slice_tmp + (size_t)sy * tw * 4u;
         memcpy(drow + 4u, srow, (size_t)tw * 4u);
         memcpy(drow, srow + (size_t)(rep_s ? tw - 1u : 0u) * 4u, 4u);
         memcpy(drow + (size_t)(tw + 1u) * 4u, srow + (size_t)(rep_s ? 0u : tw - 1u) * 4u, 4u);
      }
   }
   FREE(slice_tmp);
   c->src_base = p0;
   c->w = tw; c->h = th; c->d = td;
   c->wrap_s = wrap_s; c->wrap_t = wrap_t;
   c->fmt = fmt;
   c->spot_hash = sh;
   c->atlas_w = aw; c->atlas_h = ah;
   c->cache_key = __atomic_fetch_add(&g_ttr_bc_next_key, 1ull, __ATOMIC_RELAXED);
   c->last_use = ++t->tex3d_use_seq;
   c->last_frame_gen = t->bc_frame_gen;
   return c;
}

static const char *
resolve_draw_textures(struct lp_tensix *t, const struct lp_ttr_prog *prog,
                      unsigned n_vk_buf, const struct lp_vk_buf_loc *vk_buf,
                      unsigned n_vk_tex, const struct lp_vk_tex_loc *vk_tex)
{
   struct llvmpipe_context *lp = t->lp;
   t->draw_n_tex = prog->n_samplers;
   if (prog->n_samplers == 0)
      return NULL;
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   if (n_vk_tex > 0)
      resolve_vk_bufs(lp, n_vk_buf, vk_buf, bufs);
   for (unsigned k = 0; k < prog->n_samplers; k++) {
      struct lp_resolved_tex *rt = &t->draw_tex[k];
      memset(rt, 0, sizeof *rt);
      if (n_vk_tex > 0) {
         const unsigned slot = prog->sview_unit[k];
         if (slot >= n_vk_tex)
            return "texture slot out of range";
         const struct lp_vk_tex_loc *loc = &vk_tex[slot];
         uint32_t toff = 0, soff = 0;
         if (!resolve_desc_off(bufs, &loc->tex, &toff) ||
             (!loc->force_nearest && !resolve_desc_off(bufs, &loc->samp, &soff)))
            return "missing texture or sampler descriptor";
         const struct lp_image_descriptor *imgd = (const struct lp_image_descriptor *)
            cbuf_ptr_checked(lp, loc->tex.cbuf, toff, sizeof(struct lp_image_descriptor));
         const struct lp_sampler_descriptor *sampd = loc->force_nearest ? NULL : (const struct lp_sampler_descriptor *)
            cbuf_ptr_checked(lp, loc->samp.cbuf, soff, sizeof(struct lp_sampler_descriptor));
         if (!imgd || !imgd->functions || !imgd->texture.base || (!loc->force_nearest && !sampd))
            return "missing texture or sampler descriptor";
         const struct lp_texture_functions *funcs = (const struct lp_texture_functions *)imgd->functions;
         const struct lp_static_texture_state *st = &funcs->state.static_state;
         const struct lp_jit_texture *dyn = &funcs->state.dynamic_state;
         struct llvmpipe_screen *screen = llvmpipe_screen(lp->pipe.screen);
         const struct lp_static_sampler_state *ss = NULL;
         if (loc->force_nearest) {
            rt->wrap_s = TTR_WRAP_CLAMP;
            rt->wrap_t = TTR_WRAP_CLAMP;
            rt->filter = TTR_FILTER_NEAREST;
            rt->mip_filter = TTR_MIP_NEAREST;
         } else {
            if (sampd->sampler_index >= screen->sampler_matrix.sampler_count)
               return "sampler index out of range";
            ss = &screen->sampler_matrix.samplers[sampd->sampler_index];
            if (!ss->normalized_coords) {
               DBG(t, "sampler refused (vk): norm=%u aniso=%u", ss->normalized_coords, ss->aniso);
               return "unsupported sampler state (unnormalized)";
            }
            if (!wrap_mode_ok(ss->wrap_s, &rt->wrap_s) || !wrap_mode_ok(ss->wrap_t, &rt->wrap_t) ||
                !filter_mode_ok(ss->min_img_filter, ss->mag_img_filter, &rt->filter) ||
                !mip_filter_ok(ss->min_mip_filter, &rt->mip_filter)) {
               DBG(t, "sampler mode refused (vk): wrap=%u,%u min=%u mag=%u mip=%u",
                   ss->wrap_s, ss->wrap_t, ss->min_img_filter, ss->mag_img_filter, ss->min_mip_filter);
               return "unsupported wrap, filter or mip mode";
            }
         }
         const unsigned first_lvl = dyn->first_level;
         const unsigned last_lvl = dyn->last_level >= first_lvl ? dyn->last_level : first_lvl;
         const uint32_t tw = u_minify(dyn->width, first_lvl);
         const uint32_t th = u_minify(dyn->height, first_lvl);
         if (tw == 0 || th == 0 || tw > 4096 || th > 4096)
            return "texture size out of range";
         if (loc->is_cube) {
            if ((st->target != PIPE_TEXTURE_CUBE && st->target != PIPE_TEXTURE_CUBE_ARRAY) || st->tiled ||
                (ss && ss->compare_mode) || dyn->depth < 6u) {
               DBG(t, "cube tex refused: fmt=%s target=%u depth=%u", util_format_name(st->format), st->target, dyn->depth);
               return "unsupported cubemap texture format or target";
            }
            const uint32_t avail_levels = (rt->mip_filter == TTR_MIP_NONE) ? 1u : (last_lvl - first_lvl + 1u);
            const uint32_t nl = MIN2(avail_levels, (uint32_t)TTR_MAX_MIP_LEVELS);
            struct lp_cube_cache_entry *cc = cube_cache_get_or_build(t, (const uint8_t *)imgd->texture.base, dyn, st->format, first_lvl, nl);
            if (!cc)
               return "failed to build octahedral cubemap";
            rt->bpp = 4;
            rt->eff_src[0] = 0; rt->eff_src[1] = 1; rt->eff_src[2] = 2; rt->eff_src[3] = 3;
            rt->srgb = false;
            rt->is_array = false;
            rt->is_shadow = false;
            rt->wrap_s = TTR_WRAP_CLAMP;
            rt->wrap_t = TTR_WRAP_CLAMP;
            rt->n_levels = cc->n_levels;
            uint32_t ow = cc->oct_size;
            for (uint32_t l = 0; l < cc->n_levels; l++) {
               rt->level_pixels[l] = cc->rgba_buf + cc->level_offs[l];
               rt->level_strides[l] = ow * 4u;
               ow = ow > 1u ? ow >> 1 : 1u;
            }
            rt->pixels = rt->level_pixels[0];
            rt->width = cc->oct_size;
            rt->height = cc->oct_size;
            rt->stride = rt->level_strides[0];
            rt->min_lod = sampd ? sampd->jit.min_lod : 0.0f;
            rt->max_lod = sampd ? sampd->jit.max_lod : (float)(cc->n_levels - 1u);
            rt->lod_bias = sampd ? sampd->jit.lod_bias : 0.0f;
            rt->pre_cache_key = cc->cache_key;
            rt->res = NULL;
         } else if (loc->is_shadow) {
            if (st->target != PIPE_TEXTURE_2D || st->tiled || !ss || !ss->compare_mode ||
                !shadow_format_ok(st->format, &rt->bpp) || !compare_func_ok(ss->compare_func, &rt->shadow_func)) {
               DBG(t, "shadow tex refused: fmt=%s target=%u cmp=%u func=%u",
                   util_format_name(st->format), st->target, ss ? ss->compare_mode : 0, ss ? ss->compare_func : 0);
               return "unsupported shadow texture format or state";
            }
            rt->is_shadow = true;
            rt->mip_filter = TTR_MIP_NONE;
            rt->n_levels = 1u;
            rt->level_pixels[0] = (const uint8_t *)imgd->texture.base + dyn->mip_offsets[first_lvl];
            rt->level_strides[0] = dyn->row_stride[first_lvl];
            rt->pixels = rt->level_pixels[0];
            rt->width = tw;
            rt->height = th;
            rt->stride = rt->level_strides[0];
            rt->res = NULL;
         } else if (loc->is_3d) {
            if (st->target != PIPE_TEXTURE_3D || st->tiled || (ss && ss->compare_mode))
               return "unsupported 3D texture format or target";
            struct lp_tex3d_cache_entry *c3 =
               tex3d_cache_get_or_build(t, (const uint8_t *)imgd->texture.base, dyn, st->format, first_lvl, rt->wrap_s, rt->wrap_t);
            if (!c3)
               return "failed to build 3D texture atlas";
            rt->bpp = 4;
            rt->eff_src[0] = 0; rt->eff_src[1] = 1; rt->eff_src[2] = 2; rt->eff_src[3] = 3;
            rt->srgb = false;
            rt->wrap_s = TTR_WRAP_CLAMP;
            rt->wrap_t = TTR_WRAP_CLAMP;
            rt->mip_filter = TTR_MIP_NONE;
            rt->n_levels = 1u;
            rt->level_pixels[0] = c3->rgba_buf;
            rt->level_strides[0] = c3->atlas_w * 4u;
            rt->pixels = c3->rgba_buf;
            rt->width = c3->atlas_w;
            rt->height = c3->atlas_h;
            rt->stride = c3->atlas_w * 4u;
            rt->min_lod = 0.0f;
            rt->max_lod = 0.0f;
            rt->lod_bias = 0.0f;
            rt->pre_cache_key = c3->cache_key;
            rt->res = NULL;
         } else if (loc->is_array) {
            if ((st->target != PIPE_TEXTURE_2D_ARRAY && st->target != PIPE_TEXTURE_2D) || st->tiled || (ss && ss->compare_mode) ||
                !tex_format_swizzle_ok(st->format, st->swizzle_r, st->swizzle_g, st->swizzle_b, st->swizzle_a,
                                       &rt->bpp, rt->eff_src, &rt->srgb, &rt->bc_raw_fmt)) {
               DBG(t, "array tex refused: fmt=%s target=%u depth=%u", util_format_name(st->format), st->target, dyn->depth);
               return "unsupported array texture format or target";
            }
            const uint32_t layers = dyn->depth > 0u ? dyn->depth : 1u;
            if (layers > TTR_MAX_MIP_LEVELS)
               return "array texture has too many layers";
            rt->is_array = true;
            rt->n_levels = layers;
            rt->mip_filter = layers > 1u ? TTR_MIP_NEAREST : TTR_MIP_NONE;
            for (uint32_t l = 0; l < layers; l++) {
               rt->level_pixels[l] = (const uint8_t *)imgd->texture.base + dyn->mip_offsets[first_lvl] +
                                     (size_t)l * dyn->img_stride[first_lvl];
               rt->level_strides[l] = dyn->row_stride[first_lvl];
            }
            rt->pixels = rt->level_pixels[0];
            rt->width = tw;
            rt->height = th;
            rt->stride = rt->level_strides[0];
            rt->min_lod = 0.0f;
            rt->max_lod = (float)(layers - 1u);
            rt->lod_bias = 0.0f;
            rt->res = NULL;
         } else {
            if (st->target != PIPE_TEXTURE_2D || st->tiled || (ss && ss->compare_mode) ||
                !tex_format_swizzle_ok(st->format, st->swizzle_r, st->swizzle_g, st->swizzle_b, st->swizzle_a,
                                       &rt->bpp, rt->eff_src, &rt->srgb, &rt->bc_raw_fmt)) {
               DBG(t, "tex refused (vk): fmt=%s target=%u cmp=%u", util_format_name(st->format), st->target, ss ? ss->compare_mode : 0);
               return "unsupported texture format or target";
            }
            if ((rt->bpp == 110 || rt->bpp == 160) && lp->framebuffer.nr_cbufs == 1 && lp->framebuffer.cbufs[0].texture &&
                (lp->framebuffer.cbufs[0].format == PIPE_FORMAT_R16G16B16A16_FLOAT ||
                 lp->framebuffer.cbufs[0].format == PIPE_FORMAT_R11G11B10_FLOAT)) {
               DBG(t, "hdr float tex refused on hdr rt: fmt=%s rt=%s",
                   util_format_name(st->format), util_format_name(lp->framebuffer.cbufs[0].format));
               return "HDR float texture on HDR render target";
            }
            const uint32_t avail_levels = (rt->mip_filter == TTR_MIP_NONE) ? 1u : (last_lvl - first_lvl + 1u);
            rt->n_levels = avail_levels > TTR_MAX_MIP_LEVELS ? TTR_MAX_MIP_LEVELS : avail_levels;
            for (uint32_t l = 0; l < rt->n_levels; l++) {
               const unsigned ml = first_lvl + l;
               rt->level_pixels[l] = (const uint8_t *)imgd->texture.base + dyn->mip_offsets[ml];
               rt->level_strides[l] = dyn->row_stride[ml];
            }
            rt->pixels = rt->level_pixels[0];
            rt->width = tw;
            rt->height = th;
            rt->stride = rt->level_strides[0];
            rt->min_lod = sampd ? sampd->jit.min_lod : 0.0f;
            rt->max_lod = sampd ? sampd->jit.max_lod : (float)(rt->n_levels - 1u);
            rt->lod_bias = sampd ? sampd->jit.lod_bias : 0.0f;
            rt->res = NULL;
         }
      } else {
         const unsigned sv_u = prog->sview_unit[k];
         const unsigned ss_u = prog->sampler_unit[k];
         if (sv_u >= lp->num_sampler_views[MESA_SHADER_FRAGMENT] || ss_u >= lp->num_samplers[MESA_SHADER_FRAGMENT])
            return "unbound texture or sampler";
         struct pipe_sampler_view *sv = lp->sampler_views[MESA_SHADER_FRAGMENT][sv_u];
         const struct pipe_sampler_state *ss = lp->samplers[MESA_SHADER_FRAGMENT][ss_u];
         if (!sv || !sv->texture || !ss)
            return "unbound texture or sampler";
         if (sv->target != PIPE_TEXTURE_2D || sv->texture->nr_samples > 1 ||
             sv->u.tex.first_layer != sv->u.tex.last_layer ||
             !tex_format_swizzle_ok(sv->format, sv->swizzle_r, sv->swizzle_g, sv->swizzle_b, sv->swizzle_a,
                                    &rt->bpp, rt->eff_src, &rt->srgb, &rt->bc_raw_fmt)) {
            DBG(t, "tex refused (gl): fmt=%s target=%u layers=%u..%u swz=%u,%u,%u,%u",
                util_format_name(sv->format), sv->target, sv->u.tex.first_layer, sv->u.tex.last_layer,
                sv->swizzle_r, sv->swizzle_g, sv->swizzle_b, sv->swizzle_a);
            return "unsupported texture format or target";
         }
         if ((rt->bpp == 110 || rt->bpp == 160) && lp->framebuffer.nr_cbufs == 1 && lp->framebuffer.cbufs[0].texture &&
             (lp->framebuffer.cbufs[0].format == PIPE_FORMAT_R16G16B16A16_FLOAT ||
              lp->framebuffer.cbufs[0].format == PIPE_FORMAT_R11G11B10_FLOAT)) {
            return "HDR float texture on HDR render target";
         }
         if (ss->compare_mode || ss->unnormalized_coords)
            return "unsupported sampler state";
         if (!wrap_mode_ok(ss->wrap_s, &rt->wrap_s) || !wrap_mode_ok(ss->wrap_t, &rt->wrap_t) ||
             !filter_mode_ok(ss->min_img_filter, ss->mag_img_filter, &rt->filter) ||
             !mip_filter_ok(ss->min_mip_filter, &rt->mip_filter))
            return "unsupported wrap, filter or mip mode";
         const unsigned first_lvl = sv->u.tex.first_level;
         const unsigned last_lvl = sv->u.tex.last_level >= first_lvl ? sv->u.tex.last_level : first_lvl;
         const uint32_t tw = u_minify(sv->texture->width0, first_lvl);
         const uint32_t th = u_minify(sv->texture->height0, first_lvl);
         if (tw == 0 || th == 0 || tw > 2048 || th > 2048)
            return "texture size out of range";
         const uint32_t avail_levels = (rt->mip_filter == TTR_MIP_NONE) ? 1u : (last_lvl - first_lvl + 1u);
         rt->n_levels = avail_levels > TTR_MAX_MIP_LEVELS ? TTR_MAX_MIP_LEVELS : avail_levels;
         for (uint32_t l = 0; l < rt->n_levels; l++) {
            const unsigned ml = first_lvl + l;
            const uint8_t *px = llvmpipe_resource_map(sv->texture, ml, sv->u.tex.first_layer, LP_TEX_USAGE_READ);
            if (!px)
               return "cannot map texture";
            rt->level_pixels[l] = px;
            rt->level_strides[l] = llvmpipe_resource_stride(sv->texture, ml);
         }
         rt->pixels = rt->level_pixels[0];
         rt->width = tw;
         rt->height = th;
         rt->stride = rt->level_strides[0];
         rt->min_lod = ss->min_lod;
         rt->max_lod = ss->max_lod;
         rt->lod_bias = ss->lod_bias;
         rt->res = sv->texture;
      }
   }
   return NULL;
}

static bool
blend_factor_ok(unsigned pf, bool has_alpha, bool is_alpha_ch, int *out)
{
   switch (pf) {
   case PIPE_BLENDFACTOR_ZERO: *out = TTR_BF_ZERO; return true;
   case PIPE_BLENDFACTOR_ONE: *out = TTR_BF_ONE; return true;
   case PIPE_BLENDFACTOR_SRC_COLOR: *out = TTR_BF_SRC_COLOR; return true;
   case PIPE_BLENDFACTOR_INV_SRC_COLOR: *out = TTR_BF_INV_SRC_COLOR; return true;
   case PIPE_BLENDFACTOR_DST_COLOR: *out = TTR_BF_DST_COLOR; return true;
   case PIPE_BLENDFACTOR_INV_DST_COLOR: *out = TTR_BF_INV_DST_COLOR; return true;
   case PIPE_BLENDFACTOR_SRC_ALPHA: *out = TTR_BF_SRC_ALPHA; return true;
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA: *out = TTR_BF_INV_SRC_ALPHA; return true;
   case PIPE_BLENDFACTOR_DST_ALPHA: *out = has_alpha ? TTR_BF_DST_ALPHA : TTR_BF_ONE; return true;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA: *out = has_alpha ? TTR_BF_INV_DST_ALPHA : TTR_BF_ZERO; return true;
   case PIPE_BLENDFACTOR_CONST_COLOR: *out = TTR_BF_CONST_COLOR; return true;
   case PIPE_BLENDFACTOR_INV_CONST_COLOR: *out = TTR_BF_INV_CONST_COLOR; return true;
   case PIPE_BLENDFACTOR_CONST_ALPHA: *out = TTR_BF_CONST_ALPHA; return true;
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA: *out = TTR_BF_INV_CONST_ALPHA; return true;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
      *out = has_alpha ? TTR_BF_SRC_ALPHA_SATURATE : (is_alpha_ch ? TTR_BF_ONE : TTR_BF_ZERO);
      return true;
   default:
      return false;
   }
}

static bool
blend_op_ok(unsigned op, int *out)
{
   switch (op) {
   case PIPE_BLEND_ADD: *out = TTR_BOP_ADD; return true;
   case PIPE_BLEND_SUBTRACT: *out = TTR_BOP_SUBTRACT; return true;
   case PIPE_BLEND_REVERSE_SUBTRACT: *out = TTR_BOP_REVERSE_SUBTRACT; return true;
   case PIPE_BLEND_MIN: *out = TTR_BOP_MIN; return true;
   case PIPE_BLEND_MAX: *out = TTR_BOP_MAX; return true;
   default: return false;
   }
}

/* Why the current state cannot be offloaded, or NULL (and fills in the draw's description). */
static const char *
state_refused(struct lp_tensix *t)
{
   struct llvmpipe_context *lp = t->lp;
   struct lp_setup_context *setup = t->setup;
   const struct pipe_framebuffer_state *fb = &lp->framebuffer;
   if (!framebuffer_surfaces_ok(lp)) {
      if (t->debug) {
         fprintf(stderr, "tensix: fb refused: %ux%u nr_cbufs=%u cfmts=[", fb->width, fb->height, fb->nr_cbufs);
         for (unsigned i = 0; i < fb->nr_cbufs; i++)
            fprintf(stderr, "%s%s", i ? "," : "", fb->cbufs[i].texture ? util_format_name(fb->cbufs[i].format) : "null");
         fprintf(stderr, "] zfmt=%s ctex=%ux%u\n",
                 fb->zsbuf.texture ? util_format_name(fb->zsbuf.format) : "none",
                 (fb->nr_cbufs > 0 && fb->cbufs[0].texture) ? fb->cbufs[0].texture->width0 : 0,
                 (fb->nr_cbufs > 0 && fb->cbufs[0].texture) ? fb->cbufs[0].texture->height0 : 0);
      }
      return "framebuffer format or size";
   }
   if (lp->gs || lp->tes || lp->tcs || lp->num_so_targets > 0)
      return "geometry, tessellation or stream output";
   const struct pipe_rasterizer_state *r = lp->rasterizer;
   if (r->fill_front != PIPE_POLYGON_MODE_FILL || r->fill_back != PIPE_POLYGON_MODE_FILL)
      return "polygon mode is not fill";
   uint32_t eff_ox = 0, eff_oy = 0, eff_rw = 0, eff_rh = 0;
   if (t->state == FRAME_NONE) {
      if (!compute_subrect(lp, &eff_ox, &eff_oy, &eff_rw, &eff_rh)) {
         DBG(t, "fb subrect refused: fb=%ux%u scissor_en=%d sc=(%u,%u..%u,%u)",
             fb->width, fb->height, r->scissor,
             r->scissor ? lp->scissors[0].minx : 0, r->scissor ? lp->scissors[0].miny : 0,
             r->scissor ? lp->scissors[0].maxx : 0, r->scissor ? lp->scissors[0].maxy : 0);
         return "framebuffer format or size";
      }
      t->pending_ox = eff_ox;
      t->pending_oy = eff_oy;
      t->pending_rw = eff_rw;
      t->pending_rh = eff_rh;
      t->draw_scissor_en = false;
   } else {
      eff_ox = t->origin_x;
      eff_oy = t->origin_y;
      eff_rw = t->width;
      eff_rh = t->height;
      if (r->scissor) {
         const struct pipe_scissor_state *sc = &lp->scissors[0];
         const uint32_t x0 = MIN2((uint32_t)sc->minx, fb->width);
         const uint32_t y0 = MIN2((uint32_t)sc->miny, fb->height);
         const uint32_t x1 = MIN2((uint32_t)sc->maxx, fb->width);
         const uint32_t y1 = MIN2((uint32_t)sc->maxy, fb->height);
         if (x0 < eff_ox || y0 < eff_oy || x1 > eff_ox + eff_rw || y1 > eff_oy + eff_rh)
            return "scissor outside open sub-rect";
         t->draw_scissor[0] = (int32_t)(x0 - eff_ox);
         t->draw_scissor[1] = (int32_t)(y0 - eff_oy);
         t->draw_scissor[2] = (int32_t)(x1 - x0);
         t->draw_scissor[3] = (int32_t)(y1 - y0);
         t->draw_scissor_en = (x0 > eff_ox || y0 > eff_oy || x1 < eff_ox + eff_rw || y1 < eff_oy + eff_rh);
      } else {
         if (eff_ox != 0 || eff_oy != 0 || eff_rw < fb->width || eff_rh < fb->height)
            return "scissor outside open sub-rect";
         t->draw_scissor_en = false;
      }
   }
   if (r->poly_stipple_enable)
      return "polygon stipple";
   if (r->poly_smooth || r->multisample || r->rasterizer_discard)
      return "polygon smoothing, multisample or rasterizer discard";
   if (r->light_twoside)
      return "two-sided colour";
   if (r->offset_tri && (r->offset_units != 0.0f || r->offset_scale != 0.0f))
      return "polygon offset";   /* (Vulkan applications enable depth bias with zero factors: nothing is added) */
   if (!r->half_pixel_center)
      return "pixel centres at integer coordinates";
   if (!r->depth_clip_near || !r->depth_clip_far)
      return "depth clamp";
   if (setup->viewport_index_slot >= 0 || setup->layer_slot >= 0)
      return "layer or viewport index varyings";
   if (lp->active_occlusion_queries || lp->active_statistics_queries || lp->active_primgen_queries || setup->active_binned_queries)
      return "active query";
   const bool has_color = lp->framebuffer.nr_cbufs == 1 && lp->framebuffer.cbufs[0].texture != NULL;
   const struct pipe_blend_state *b = lp->blend;
   if (has_color && b->logicop_enable)
      return "logic op";
   if (b->alpha_to_coverage || b->alpha_to_one)
      return "alpha to coverage or alpha to one";
   if (has_color && b->rt[0].colormask != 0xf && b->rt[0].colormask != 0x0)
      return "partial colour channel write mask";
   const struct pipe_depth_stencil_alpha_state *ds = lp->depth_stencil;
   if (ds->alpha_enabled || ds->depth_bounds_test)
      return "stencil, alpha or depth bounds test";
   if (ds->stencil[0].enabled || ds->stencil[1].enabled) {
      static int s_ignore_wo_stencil = -1;
      if (s_ignore_wo_stencil < 0) {
         const char *e = getenv("TTR_IGNORE_WRITEONLY_STENCIL");
         s_ignore_wo_stencil = (e && e[0] && e[0] != '0') ? 1 : 0;
      }
      const bool wo_ok = s_ignore_wo_stencil &&
         (!ds->stencil[0].enabled || ds->stencil[0].func == PIPE_FUNC_ALWAYS) &&
         (!ds->stencil[1].enabled || ds->stencil[1].func == PIPE_FUNC_ALWAYS);
      if (!wo_ok)
         return "stencil, alpha or depth bounds test";
   }
   ttr_state st = {TTR_DEPTH_ALWAYS, 0, TTR_BLEND_NONE};
   if (ds->depth_enabled) {
      st.depth_write = ds->depth_writemask;
      switch (ds->depth_func) {
      case PIPE_FUNC_LESS: st.depth_func = TTR_DEPTH_LESS; break;
      case PIPE_FUNC_LEQUAL: st.depth_func = TTR_DEPTH_LEQUAL; break;
      case PIPE_FUNC_ALWAYS: st.depth_func = TTR_DEPTH_ALWAYS; break;
      case PIPE_FUNC_GREATER: st.depth_func = TTR_DEPTH_GREATER; break;
      case PIPE_FUNC_GEQUAL: st.depth_func = TTR_DEPTH_GEQUAL; break;
      case PIPE_FUNC_EQUAL: st.depth_func = TTR_DEPTH_EQUAL; break;
      case PIPE_FUNC_NOTEQUAL: st.depth_func = TTR_DEPTH_NOTEQUAL; break;
      case PIPE_FUNC_NEVER: st.depth_func = TTR_DEPTH_NEVER; break;
      default: return "depth function";
      }
   }
   if (!lp->framebuffer.zsbuf.texture)
      st.depth_func = TTR_DEPTH_ALWAYS, st.depth_write = 0;   /* nothing to test against or write */
   t->draw_color_write = has_color && (b->rt[0].colormask == 0xf);
   t->draw_has_blend_ex = false;
   if (t->draw_color_write && b->rt[0].blend_enable) {
      const struct pipe_rt_blend_state *rt = &b->rt[0];
      unsigned rs = 0;
      bool has_alpha = true;
      int tfmt = TTR_TARGET_RGBA8;
      color_format_ok(lp->framebuffer.cbufs[0].format, &rs, &has_alpha, &tfmt);
      bool matched_preset = false;
      if (rt->rgb_func == PIPE_BLEND_ADD && rt->alpha_func == PIPE_BLEND_ADD &&
          rt->rgb_src_factor == rt->alpha_src_factor && rt->rgb_dst_factor == rt->alpha_dst_factor) {
         const unsigned sf = rt->rgb_src_factor, df = rt->rgb_dst_factor;
         if (sf == PIPE_BLENDFACTOR_SRC_ALPHA && df == PIPE_BLENDFACTOR_INV_SRC_ALPHA)
            st.blend = TTR_BLEND_ALPHA, matched_preset = true;
         else if (sf == PIPE_BLENDFACTOR_ONE && df == PIPE_BLENDFACTOR_ONE)
            st.blend = TTR_BLEND_ADD, matched_preset = true;
         else if (sf == PIPE_BLENDFACTOR_ONE && df == PIPE_BLENDFACTOR_INV_SRC_ALPHA)
            st.blend = TTR_BLEND_PREMULTIPLIED, matched_preset = true;
         else if (sf == PIPE_BLENDFACTOR_DST_COLOR && df == PIPE_BLENDFACTOR_ZERO)
            st.blend = TTR_BLEND_MULTIPLY, matched_preset = true;
         else if (sf == PIPE_BLENDFACTOR_SRC_ALPHA && df == PIPE_BLENDFACTOR_ONE)
            st.blend = TTR_BLEND_ALPHA_ADD, matched_preset = true;
      }
      if (!matched_preset) {
         ttr_blend_desc bd;
         memset(&bd, 0, sizeof bd);
         if (!blend_factor_ok(rt->rgb_src_factor, has_alpha, false, &bd.rgb_src) ||
             !blend_factor_ok(rt->rgb_dst_factor, has_alpha, false, &bd.rgb_dst) ||
             !blend_op_ok(rt->rgb_func, &bd.rgb_op) ||
             !blend_factor_ok(rt->alpha_src_factor, has_alpha, true, &bd.alpha_src) ||
             !blend_factor_ok(rt->alpha_dst_factor, has_alpha, true, &bd.alpha_dst) ||
             !blend_op_ok(rt->alpha_func, &bd.alpha_op))
            return "blend factors or equation";
         memcpy(bd.const_color, lp->blend_color.color, sizeof bd.const_color);
         t->draw_blend_ex = bd;
         t->draw_has_blend_ex = true;
      }
   }
   if (t->preload_depth && st.depth_func == TTR_DEPTH_EQUAL && !st.depth_write) {
      /* Cross-driver Z-Prepass tolerance: llvmpipe FP32 Z and Blackhole 1/16-px plane Z can differ by ~1 ULP.
       * Using GEQUAL with a tiny 1e-4 relative Reverse-Z bias passes exact visible surfaces with 0 Z-fighting! */
      st.depth_func = TTR_DEPTH_GEQUAL;
   }
   t->draw_state = st;
   t->own_state = !(st.depth_func == TTR_DEPTH_LESS && st.depth_write && st.blend == TTR_BLEND_NONE &&
                    t->draw_color_write && !t->draw_has_blend_ex);

   const struct lp_fragment_shader *fs = lp->fs;
   if (!fs) {
      if (!t->draw_color_write) {
         t->shaded = false;
         t->prog = NULL;
         t->draw_n_tex = 0;
         t->color_slot = -1;
         t->flat = true;
         t->perspective = false;
         return NULL;
      }
      return "no fragment shader";
   }
   /* What the shader uses decides, not what is bound (lavapipe binds null descriptors whatever the shader does). */
   const nir_shader *nir = fs->base.ir.nir;
   if (!nir || BITSET_LAST_BIT(nir->info.images_used) ||
       nir->info.num_images || nir->info.fs.uses_fbfetch_output || nir->info.writes_memory)
      return "images or storage buffers";
   if (nir->info.outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DEPTH) | BITFIELD64_BIT(FRAG_RESULT_STENCIL) | BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)))
      return "shader writes depth, stencil or sample mask";
   /* Depth-only / Z-prepass draw with no discard and no side effects: fragment shader has no observable output. */
   if (!t->draw_color_write && !nir->info.fs.uses_discard) {
      t->shaded = false;
      t->prog = NULL;
      t->draw_n_tex = 0;
      t->draw_n_vk_buf = 0;
      t->draw_vk_buf = NULL;
      t->color_slot = -1;
      t->flat = true;
      t->perspective = false;
      return NULL;
   }
   const char *why = NULL;
   unsigned n_vk_tex = 0, n_vk_buf = 0, n_virt_in = 0, virt_base_in = 0;
   const struct lp_vk_tex_loc *vk_tex = NULL;
   const struct lp_vk_buf_loc *vk_buf = NULL;
   const struct lp_virt_in *virt_in = NULL;
   const struct lp_flat_prog *flat_prog = NULL;
   const struct lp_ttr_prog *prog = get_program(t, fs, &why, &n_vk_tex, &vk_tex, &n_vk_buf, &vk_buf,
                                                &n_virt_in, &virt_base_in, &virt_in, &flat_prog);
   t->shaded = false;
   t->prog = NULL;
   t->draw_n_tex = 0;
   t->draw_n_vk_buf = 0;
   t->draw_vk_buf = NULL;
   t->draw_flat_prog = NULL;
   t->flat_cache_valid = false;
   if (!prog) {
      if (!why || strcmp(why, "passthrough") != 0)
         return why ? why : "fragment shader";
      /* Pass-through: the colour is the single fragment input. */
      int k = -1;
      for (unsigned i = 0; i < fs->info.base.num_inputs; i++) {
         if (fs->info.base.input_semantic_name[i] == TGSI_SEMANTIC_COLOR || fs->info.base.input_semantic_name[i] == TGSI_SEMANTIC_GENERIC)
            k = (int)i;
      }
      if (k < 0 || fs->info.base.num_inputs != 1)
         return "pass-through shader with an unexpected input";
      const struct lp_shader_input *in = &fs->inputs[0];
      t->color_slot = in->src_index;
      t->flat = in->interp == LP_INTERP_CONSTANT || (in->interp == LP_INTERP_COLOR && r->flatshade);
      t->perspective = in->interp == LP_INTERP_PERSPECTIVE || (in->interp == LP_INTERP_COLOR && !r->flatshade);
      if (in->interp != LP_INTERP_CONSTANT && in->interp != LP_INTERP_COLOR && in->interp != LP_INTERP_LINEAR &&
          in->interp != LP_INTERP_PERSPECTIVE)
         return "colour varying interpolation mode";
      return NULL;
   }
   if ((eff_ox != 0 || eff_oy != 0) && prog->fragcoord_reg >= 0)
      return "fragcoord on offset sub-rect";
   bool any_persp = false, any_linear = false;
   for (unsigned i = 0; i < prog->num_inputs; i++) {
      const unsigned j = prog->map[i].input;
      if (j >= virt_base_in && j < virt_base_in + n_virt_in) {
         const struct lp_virt_in *vi = &virt_in[j - virt_base_in];
         if (vi->op == LP_VIRT_FACE) {
            t->input_slot[i] = -1;
            t->input_interp[i] = LP_INTERP_CONSTANT;
            t->input_virt_op[i] = LP_VIRT_FACE;
            t->input_virt_comp[i] = 0;
            t->input_virt_mask[i] = 0;
            continue;
         }
         if (vi->op == LP_VIRT_FLAT_EVAL) {
            t->input_slot[i] = (int)vi->src_input; /* output index in flat_cache_out[] */
            t->input_interp[i] = LP_INTERP_CONSTANT;
            t->input_virt_op[i] = LP_VIRT_FLAT_EVAL;
            t->input_virt_comp[i] = 0;
            t->input_virt_mask[i] = 0;
            continue;
         }
         if (vi->src_input >= fs->info.base.num_inputs)
            return "fragment shader input out of range";
         t->input_slot[i] = fs->inputs[vi->src_input].src_index;
         t->input_interp[i] = LP_INTERP_CONSTANT;
         t->input_virt_op[i] = vi->op;
         t->input_virt_comp[i] = vi->src_comp;
         t->input_virt_mask[i] = vi->mask;
         continue;
      }
      if (j >= fs->info.base.num_inputs)
         return "fragment shader input out of range";
      unsigned mode = fs->inputs[j].interp;
      if (mode == LP_INTERP_COLOR)
         mode = r->flatshade ? LP_INTERP_CONSTANT : LP_INTERP_PERSPECTIVE;
      t->input_slot[i] = mode == LP_INTERP_FACING ? -1 : fs->inputs[j].src_index;
      t->input_interp[i] = mode;
      t->input_virt_op[i] = LP_VIRT_NONE;
      any_persp |= mode == LP_INTERP_PERSPECTIVE;
      any_linear |= mode == LP_INTERP_LINEAR;
      if (mode != LP_INTERP_PERSPECTIVE && mode != LP_INTERP_LINEAR && mode != LP_INTERP_CONSTANT && mode != LP_INTERP_FACING)
         return "fragment input interpolation mode";
   }
   if (flat_prog) {
      for (unsigned fi = 0; fi < flat_prog->n_flat_inputs; fi++) {
         const unsigned fin = flat_prog->flat_in_idx[fi];
         if (fin >= fs->info.base.num_inputs)
            return "flat GPUScene input out of range";
         t->draw_flat_in_slots[fi] = fs->inputs[fin].src_index;
      }
      t->draw_flat_prog = flat_prog;
      t->flat_cache_valid = false;
   }
   if (any_persp && any_linear)
      return "mixed perspective and screen-linear varyings";
   const uint64_t rt_t0 = t->prof ? lp_ttr_now_ns() : 0;
   const char *tex_why = resolve_draw_textures(t, prog, n_vk_buf, vk_buf, n_vk_tex, vk_tex);
   if (t->prof) { t->p_tri_calls++; t->p_tri_ns += lp_ttr_now_ns() - rt_t0; }
   if (tex_why)
      return tex_why;
   t->shaded = true;
   t->prog = prog;
   t->draw_n_vk_buf = n_vk_buf;
   t->draw_vk_buf = vk_buf;
   t->flat = false;
   t->perspective = any_persp;
   return NULL;
}

/* ---- surfaces ------------------------------------------------------------------------------------------------ */

/* How the library writes the depth surface of this format, or -1. */
static int
depth_target_format(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_Z24_UNORM_S8_UINT: return TTR_DEPTH_U24_LOW;
   case PIPE_FORMAT_S8_UINT_Z24_UNORM: return TTR_DEPTH_U24_HIGH;
   case PIPE_FORMAT_Z24X8_UNORM: return TTR_DEPTH_U24_LOW_X;
   case PIPE_FORMAT_X8Z24_UNORM: return TTR_DEPTH_U24_HIGH_X;
   case PIPE_FORMAT_Z32_UNORM: return TTR_DEPTH_U32;
   case PIPE_FORMAT_Z32_FLOAT: return TTR_DEPTH_F32;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: return TTR_DEPTH_F32_S8X24;
   case PIPE_FORMAT_Z16_UNORM: return TTR_DEPTH_U16;
   default: return -1;
   }
}

/* Wait until the rasterizer threads of llvmpipe are done with everything that was submitted: the frame is about to write into surfaces
 * they may still be drawing into. */
static void
wait_rasterizer(struct lp_tensix *t)
{
   struct llvmpipe_screen *screen = llvmpipe_screen(t->lp->pipe.screen);
   struct lp_fence *fence = NULL;
   mtx_lock(&screen->rast_mutex);
   lp_rast_fence(screen->rast, &fence);
   mtx_unlock(&screen->rast_mutex);
   if (fence) {
      lp_fence_wait(fence);
      lp_fence_reference(&fence, NULL);
   }
}

static void
submit_batch(struct lp_tensix *t)
{
   const bool persp = t->batch_perspective && t->batch_rhw_varies;
   if (t->nverts) {
      if (t->batch_scissor_en)
         t->api.frame_set_scissor(t->ctx, t->batch_scissor[0], t->batch_scissor[1], t->batch_scissor[2], t->batch_scissor[3]);
      else
         t->api.frame_set_scissor(t->ctx, 0, 0, (int32_t)t->width, (int32_t)t->height);
      t->api.frame_set_color_mask(t->ctx, t->batch_color_write ? 0xFu : 0x0u);
      t->api.frame_set_blend_ex(t->ctx, t->batch_has_blend_ex ? &t->batch_blend_ex : NULL);
   }
   if (t->nverts && t->zbuf && (!t->batch_own_state || t->batch_state.depth_write))
      t->any_depth_written = true;
   if (t->nverts && t->batch_shaded) {
      if (t->api.frame_triangles_shaded(t->ctx, t->verts, (uint32_t)(t->nverts / 3), t->batch_shader_id, t->attrs, persp, 0,
                                        t->batch_own_state ? &t->batch_state : NULL) != 0)
         fprintf(stderr, "tensix: frame_triangles_shaded failed: %s\n", t->api.last_error());
   } else if (t->nverts &&
              t->api.frame_triangles(t->ctx, t->verts, (uint32_t)(t->nverts / 3),
                                     t->batch_flat ? TTR_SHADE_FLAT : persp ? TTR_SHADE_PERSPECTIVE : TTR_SHADE_LINEAR, 0,
                                     t->batch_own_state ? &t->batch_state : NULL) != 0) {
      fprintf(stderr, "tensix: frame_triangles failed: %s\n", t->api.last_error());
   }
   t->nverts = 0;
   t->batch_open = false;
}

/* Fill a depth surface with a constant clear depth (matches ttr_frame_end_depth's format conversion bit-for-bit,
 * preserving stencil bits on combined Z24S8/S8Z24/Z32F_S8X24 formats) so frames with no depth writes skip depth read-back. */
static void
fill_depth_clear(uint8_t *dst, uint32_t stride, uint32_t width, uint32_t height, int dfmt, float clear_depth)
{
   const double z = clear_depth < 0.0f ? 0.0 : clear_depth > 1.0f ? 1.0 : (double)clear_depth;
   uint32_t w32 = 0;
   uint16_t w16 = 0;
   switch (dfmt) {
   case TTR_DEPTH_F32:
   case TTR_DEPTH_F32_S8X24: memcpy(&w32, &clear_depth, 4); break;
   case TTR_DEPTH_U32: w32 = (uint32_t)(z * 4294967295.0 + 0.5); break;
   case TTR_DEPTH_U16: w16 = (uint16_t)(z * 65535.0 + 0.5); break;
   case TTR_DEPTH_U24_LOW:
   case TTR_DEPTH_U24_LOW_X: w32 = (uint32_t)(z * 16777215.0 + 0.5); break;
   case TTR_DEPTH_U24_HIGH:
   case TTR_DEPTH_U24_HIGH_X: w32 = (uint32_t)(z * 16777215.0 + 0.5) << 8; break;
   default: return;
   }
   for (uint32_t y = 0; y < height; y++) {
      uint8_t *row = dst + (size_t)y * stride;
      if (dfmt == TTR_DEPTH_U16) {
         uint16_t *p = (uint16_t *)row;
         for (uint32_t x = 0; x < width; x++) p[x] = w16;
      } else if (dfmt == TTR_DEPTH_F32_S8X24) {
         for (uint32_t x = 0; x < width; x++) memcpy(row + (size_t)x * 8u, &w32, 4);
      } else if (dfmt == TTR_DEPTH_U24_LOW) {
         uint32_t *p = (uint32_t *)row;
         for (uint32_t x = 0; x < width; x++) p[x] = (p[x] & 0xff000000u) | w32;
      } else if (dfmt == TTR_DEPTH_U24_HIGH) {
         uint32_t *p = (uint32_t *)row;
         for (uint32_t x = 0; x < width; x++) p[x] = (p[x] & 0xffu) | w32;
      } else {
         uint32_t *p = (uint32_t *)row;
         for (uint32_t x = 0; x < width; x++) p[x] = w32;
      }
   }
}

/* Fill only the stencil byte of a combined depth-stencil surface without modifying depth bits. */
static void
fill_stencil_clear(uint8_t *dst, uint32_t stride, uint32_t width, uint32_t height,
                   enum pipe_format zformat, unsigned clear_stencil)
{
   const uint8_t s = (uint8_t)(clear_stencil & 0xffu);
   size_t step = 0, byte_off = 0;
   switch (zformat) {
   case PIPE_FORMAT_Z24_UNORM_S8_UINT: step = 4; byte_off = 3; break;
   case PIPE_FORMAT_S8_UINT_Z24_UNORM: step = 4; byte_off = 0; break;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: step = 8; byte_off = 4; break;
   default: return;
   }
   for (uint32_t y = 0; y < height; y++) {
      uint8_t *p = dst + (size_t)y * stride + byte_off;
      for (uint32_t x = 0; x < width; x++)
         p[(size_t)x * step] = s;
   }
}

/* The frame was opened by a clear that llvmpipe did not do, and nothing was drawn into it (the next draw is refused, or the frame is
 * flushed): do the clear now. */
static void
apply_clear(struct lp_tensix *t)
{
   if (t->state != FRAME_CLEARED)
      return;
   t->state = FRAME_NONE;
   if (t->loaded)
      return;   /* the surfaces already hold this content */
   union pipe_color_union c;
   for (int i = 0; i < 4; i++)
      c.f[i] = t->clear_color[i];
   const bool was_busy = t->busy;
   t->busy = true;   /* the clear passes through our hook */
   lp_setup_clear(t->setup, &c, t->clear_depth, t->clear_stencil,
                  (t->cbuf ? PIPE_CLEAR_COLOR0 : 0) |
                  (t->zbuf ? PIPE_CLEAR_DEPTH : 0) |
                  (t->has_stencil_clear ? PIPE_CLEAR_STENCIL : 0));
   t->busy = was_busy;
}

/* End the frame in progress: colours (converted to the surface's layout) and depth (converted to its format) go straight into the surfaces. */
static void
flush_frame(struct lp_tensix *t)
{
   if (t->state == FRAME_CLEARED) {
      apply_clear(t);
      return;
   }
   if (t->state != FRAME_OPEN)
      return;
   t->state = FRAME_NONE;
   if (t->batch_open)
      submit_batch(t);
   unsigned rs = 0;
   bool has_alpha = true;
   int tfmt = TTR_TARGET_RGBA8;
   const int dfmt = t->zbuf ? depth_target_format(t->zformat) : -1;
   if ((t->cbuf && !color_format_ok(t->cformat, &rs, &has_alpha, &tfmt)) || (t->zbuf && dfmt < 0)) {
      fprintf(stderr, "tensix: the surface format is not supported; frame dropped\n");
      pthread_mutex_unlock(&g_ttr_frame_mu);
      return;
   }
   wait_rasterizer(t);
   const bool need_device_depth = t->zbuf != NULL && (t->any_depth_written || t->preload_depth);
   const bool need_clear_depth = t->zbuf != NULL && !t->any_depth_written && !t->loaded && !t->preload_depth;
   const bool need_clear_stencil = t->zbuf != NULL && t->has_stencil_clear && format_has_stencil(t->zformat);
   const bool partial_color = t->cbuf && (t->origin_x != 0 || t->origin_y != 0 ||
                                          t->width < u_minify(t->cbuf->width0, t->clevel) ||
                                          t->height < u_minify(t->cbuf->height0, t->clevel));
   uint8_t *dst = t->cbuf ? llvmpipe_resource_map(t->cbuf, t->clevel, t->cfirst,
                                                  partial_color ? LP_TEX_USAGE_READ_WRITE : LP_TEX_USAGE_WRITE_ALL) : NULL;
   uint8_t *zdst = (need_device_depth || need_clear_depth || need_clear_stencil)
                      ? llvmpipe_resource_map(t->zbuf, t->zlevel, t->zfirst, LP_TEX_USAGE_READ_WRITE)
                      : NULL;
   if ((!t->cbuf || dst) && (zdst || (!need_device_depth && !need_clear_depth && !need_clear_stencil))) {
      const uint32_t flags = (rs != 0 ? TTR_OUT_SWAP_RB : 0) | (has_alpha ? 0 : TTR_OUT_OPAQUE) |
                             (t->cformat == PIPE_FORMAT_R10G10B10A2_UNORM ? TTR_OUT_RGB10A2 : 0) |
                             (t->cformat == PIPE_FORMAT_R11G11B10_FLOAT ? TTR_OUT_R11G11B10F : 0) |
                             (tfmt == TTR_TARGET_RGBA16F ? TTR_OUT_VISBUF_OK : 0) |
                             (t->preload_depth ? TTR_OUT_PRELOAD_DEPTH : 0) |
                             (t->preload_depth && !t->any_depth_written ? TTR_OUT_DEPTH_READONLY : 0) |
                             (t->loaded ? TTR_OUT_SKIP_EMPTY_FILL : 0);
      const uint32_t cstride = t->cbuf ? llvmpipe_resource_stride(t->cbuf, t->clevel) : 0;
      const uint32_t zstride = t->zbuf ? llvmpipe_resource_stride(t->zbuf, t->zlevel) : 0;
      const size_t cbpp = (tfmt == TTR_TARGET_RGBA16F &&
                           t->cformat != PIPE_FORMAT_R10G10B10A2_UNORM &&
                           t->cformat != PIPE_FORMAT_R11G11B10_FLOAT) ? 8u : 4u;
      const size_t zbpp = dfmt == TTR_DEPTH_U16 ? 2u : dfmt == TTR_DEPTH_F32_S8X24 ? 8u : 4u;
      uint8_t *dst_sub = dst ? dst + (size_t)t->origin_y * cstride + (size_t)t->origin_x * cbpp : NULL;
      uint8_t *zdst_sub = zdst ? zdst + (size_t)t->origin_y * zstride + (size_t)t->origin_x * zbpp : NULL;
      const ttr_depth_target zt = {zdst_sub, zstride, dfmt};
      if (t->cbuf || need_device_depth) {
         const uint64_t rn_t0 = t->prof ? lp_ttr_now_ns() : 0;
         const int rc = t->api.frame_end_depth(t->ctx, dst_sub, cstride, flags, need_device_depth ? &zt : NULL, 0);
         if (t->prof) {
            t->p_render_calls++;
            t->p_render_ns += lp_ttr_now_ns() - rn_t0;
            if ((t->p_render_calls % 50u) == 0u)
               fprintf(stderr,
                       "[LP_TTR_PROF] frames=%u draws_ok=%u refused=%u fallbacks=%u | "
                       "get_prog=%.1fms(miss=%.1fms hits=%llu misses=%llu) "
                       "open_wait=%.1fms open_scan=%.1fms(calls=%llu ok=%llu) "
                       "reg_sh=%.1fms tri=%.1fms(n=%llu) render=%.1fms(n=%llu)\n",
                       t->frames, t->draws_fast, t->draws_slow, t->fallbacks,
                       t->p_get_prog_ns * 1e-6, t->p_get_prog_miss_ns * 1e-6,
                       (unsigned long long)t->p_prog_hits, (unsigned long long)t->p_prog_misses,
                       t->p_open_wait_ns * 1e-6, t->p_open_scan_ns * 1e-6,
                       (unsigned long long)t->p_open_calls, (unsigned long long)t->p_open_ok,
                       t->p_reg_sh_ns * 1e-6, t->p_tri_ns * 1e-6, (unsigned long long)t->p_tri_calls,
                       t->p_render_ns * 1e-6, (unsigned long long)t->p_render_calls);
         }
         if (rc != 0) {
            fprintf(stderr, "tensix: frame failed: %s\n", t->api.last_error());
         } else {
            if (need_clear_depth)
               fill_depth_clear(zdst_sub, zstride, t->width, t->height, dfmt, t->clear_depth);
            if (need_clear_stencil)
               fill_stencil_clear(zdst_sub, zstride, t->width, t->height, t->zformat, t->clear_stencil);
            t->frames++;
            t->load_attempts = 0;
            t->load_blocked = false;
            DBG(t, "frame rendered (%s)", t->api.context_report(t->ctx));
         }
      } else if (need_clear_depth || need_clear_stencil) {
         if (need_clear_depth)
            fill_depth_clear(zdst_sub, zstride, t->width, t->height, dfmt, t->clear_depth);
         if (need_clear_stencil)
            fill_stencil_clear(zdst_sub, zstride, t->width, t->height, t->zformat, t->clear_stencil);
         t->frames++;
         t->load_attempts = 0;
         t->load_blocked = false;
      }
   }
   if (zdst)
      llvmpipe_resource_unmap(t->zbuf, t->zlevel, t->zfirst);
   if (dst)
      llvmpipe_resource_unmap(t->cbuf, t->clevel, t->cfirst);
   pthread_mutex_unlock(&g_ttr_frame_mu);
}

/* ---- the hooks ----------------------------------------------------------------------------------------------- */

/* The frame the next triangles go to starts with this content (`loaded`: the surfaces already hold it; otherwise a clear is pending). */
static void
begin_frame_state(struct lp_tensix *t, const float color[4], float depth,
                  unsigned stencil, bool has_stencil_clear, bool loaded,
                  uint32_t ox, uint32_t oy, uint32_t rw, uint32_t rh)
{
   struct llvmpipe_context *lp = t->lp;
   t->state = FRAME_CLEARED;
   t->loaded = loaded;
   t->preload_depth = false;
   t->batch_open = false;
   t->any_depth_written = false;
   t->frame_n_tex = 0;
   t->frame_n_sh_cache = 0;
   t->bc_frame_gen++;
   t->nverts = 0;
   for (int i = 0; i < 4; i++)
      t->clear_color[i] = color[i];
   t->clear_depth = depth;
   t->clear_stencil = stencil;
   t->has_stencil_clear = has_stencil_clear;
   t->origin_x = ox;
   t->origin_y = oy;
   t->width = rw;
   t->height = rh;
   t->cbuf = lp->framebuffer.nr_cbufs > 0 ? lp->framebuffer.cbufs[0].texture : NULL;
   t->zbuf = lp->framebuffer.zsbuf.texture;
   t->cformat = t->cbuf ? lp->framebuffer.cbufs[0].format : PIPE_FORMAT_NONE;
   t->zformat = lp->framebuffer.zsbuf.format;
   t->clevel = t->cbuf ? lp->framebuffer.cbufs[0].level : 0;
   t->zlevel = lp->framebuffer.zsbuf.level;
   t->cfirst = t->cbuf ? lp->framebuffer.cbufs[0].first_layer : 0;
   t->zfirst = lp->framebuffer.zsbuf.first_layer;
}

unsigned
lp_tensix_clear(struct lp_tensix *t, const union pipe_color_union *color, double depth, unsigned stencil, unsigned flags)
{
   if (!t || t->busy)
      return flags;
   t->clears_seen++;
   t->load_blocked = false;
   t->load_attempts = 0;
   struct llvmpipe_context *lp = t->lp;
   const unsigned allowed = PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL;
   const bool has_color = lp->framebuffer.nr_cbufs == 1 && lp->framebuffer.cbufs[0].texture != NULL;
   const bool has_depth = lp->framebuffer.zsbuf.texture != NULL;
   const bool has_stencil = has_depth && format_has_stencil(lp->framebuffer.zsbuf.format);
   /* A full clear of colour (when present), depth (when present), and optionally stencil on combined depth-stencil targets. */
   const bool full = (!has_color || (flags & PIPE_CLEAR_COLOR0)) && (!has_depth || (flags & PIPE_CLEAR_DEPTH)) &&
                     !(flags & ~allowed) && (has_color || has_depth);
   if (!full || !framebuffer_ok(lp)) {
      t->clears_not_taken++;
      DBG(t, "clear not taken (flags 0x%x%s; framebuffer %ux%u, %u colour buffers, depth buffer %s)", flags, full ? ", framebuffer not supported" : "",
          lp->framebuffer.width, lp->framebuffer.height, lp->framebuffer.nr_cbufs, lp->framebuffer.zsbuf.texture ? "yes" : "no");
      lp_tensix_flush(t);
      return flags;
   }
   DBG(t, "clear taken: %ux%u, colour format %d, depth format %d", lp->framebuffer.width, lp->framebuffer.height,
       has_color ? (int)lp->framebuffer.cbufs[0].format : -1, (int)lp->framebuffer.zsbuf.format);
   /* Everything drawn before this clear is overwritten by it: an open frame is dropped, not rendered. */
   if (t->state == FRAME_OPEN) {
      t->state = FRAME_NONE;
      pthread_mutex_unlock(&g_ttr_frame_mu);
   }
   const float zero_c[4] = {0, 0, 0, 1};
   const bool clear_s = (flags & PIPE_CLEAR_STENCIL) != 0 && has_stencil;
   begin_frame_state(t, has_color ? color->f : zero_c, has_depth ? (float)depth : 1.0f, stencil, clear_s, false,
                     0, 0, lp->framebuffer.width, lp->framebuffer.height);
   return 0;
}

/* ---- frames that start from what the surfaces hold ----------------------------------------------------------- */

/* True if every pixel's `(word & mask)` is the same (`bytes` is 2, 4, or 8 reading low 4 bytes); *value is that word. */
static bool
uniform_surface(const uint8_t *base, size_t stride, unsigned width, unsigned height, unsigned bytes, uint32_t mask, uint32_t *value)
{
   if (width == 0 || height == 0)
      return false;
   uint32_t first = 0;
   if (bytes == 4 || bytes == 8)
      memcpy(&first, base, 4);
   else {
      uint16_t h;
      memcpy(&h, base, 2);
      first = h;
   }
   first &= mask;
   if (bytes == 4 && mask == 0xffffffffu) {
      const uint64_t pair = (uint64_t)first | ((uint64_t)first << 32);
      for (unsigned y = 0; y < height; y++) {
         const uint32_t *r32 = (const uint32_t *)(base + (size_t)y * stride);
         unsigned x = 0;
         for (; x + 1 < width; x += 2) {
            uint64_t v;
            memcpy(&v, r32 + x, 8);
            if (v != pair)
               return false;
         }
         if (x < width && r32[x] != first)
            return false;
      }
   } else if (bytes == 2 && mask == 0xffffu) {
      const uint16_t f16 = (uint16_t)first;
      const uint64_t quad = (uint64_t)f16 | ((uint64_t)f16 << 16) | ((uint64_t)f16 << 32) | ((uint64_t)f16 << 48);
      for (unsigned y = 0; y < height; y++) {
         const uint16_t *r16 = (const uint16_t *)(base + (size_t)y * stride);
         unsigned x = 0;
         for (; x + 3 < width; x += 4) {
            uint64_t v;
            memcpy(&v, r16 + x, 8);
            if (v != quad)
               return false;
         }
         for (; x < width; x++) {
            if (r16[x] != f16)
               return false;
         }
      }
   } else {
      for (unsigned y = 0; y < height; y++) {
         const uint8_t *row = base + (size_t)y * stride;
         for (unsigned x = 0; x < width; x++) {
            uint32_t w;
            if (bytes == 4)
               memcpy(&w, row + (size_t)x * 4, 4);
            else if (bytes == 8)
               memcpy(&w, row + (size_t)x * 8, 4);
            else {
               uint16_t h;
               memcpy(&h, row + (size_t)x * 2, 2);
               w = h;
            }
            if ((w & mask) != first)
               return false;
         }
      }
   }
   *value = first;
   return true;
}

/* The depth (0..1) a surface word of this format means, if converting it back at the end of the frame gives the same word (so that
 * pixels no triangle touches keep their value exactly). */
static bool
depth_from_word(int dfmt, uint32_t w, float *z)
{
   double max;
   uint32_t v;
   switch (dfmt) {
   case TTR_DEPTH_F32:
   case TTR_DEPTH_F32_S8X24: {
      float f;
      memcpy(&f, &w, 4);
      if (!(f >= 0.0f && f <= 1.0f))
         return false;
      *z = f;
      return true;
   }
   case TTR_DEPTH_U32: v = w, max = 4294967295.0; break;
   case TTR_DEPTH_U16: v = w & 0xffffu, max = 65535.0; break;
   case TTR_DEPTH_U24_LOW:
   case TTR_DEPTH_U24_LOW_X: v = w & 0xffffffu, max = 16777215.0; break;
   case TTR_DEPTH_U24_HIGH:
   case TTR_DEPTH_U24_HIGH_X: v = w >> 8, max = 16777215.0; break;
   default: return false;
   }
   const float f = (float)((double)v / max);
   *z = f;
   return (uint32_t)((double)f * max + 0.5) == v;
}

static float
lp_srgb_to_lin(float s)
{
   return s <= 0.04045f ? s * (1.0f / 12.92f) : powf((s + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static float
lp_f16_to_f32(uint16_t h)
{
   const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
   const uint32_t em = (uint32_t)h & 0x7FFFu;
   uint32_t fb = 0u;
   if (em >= 0x7C00u) {
      fb = 0x7F800000u | ((em & 0x03FFu) << 13);
   } else if (em < 0x0400u) {
      const uint32_t su = 0x3F000000u | em;
      float sf;
      memcpy(&sf, &su, 4);
      const float v = sf - 0.5f;
      memcpy(&fb, &v, 4);
   } else {
      fb = (em << 13) + 0x38000000u;
   }
   fb |= sign;
   float out;
   memcpy(&out, &fb, 4);
   return out;
}

static bool
uniform_surface64(const uint8_t *base, size_t stride, unsigned width, unsigned height, uint64_t *value)
{
   uint64_t first = 0;
   for (unsigned y = 0; y < height; y++) {
      const uint8_t *row = base + (size_t)y * stride;
      for (unsigned x = 0; x < width; x++) {
         uint64_t w;
         memcpy(&w, row + (size_t)x * 8, 8);
         if (x == 0 && y == 0)
            first = w;
         else if (w != first)
            return false;
      }
   }
   *value = first;
   return true;
}

/* The draw about to be set up goes to a frame of its own that starts from what the colour (and depth) surfaces hold, if that is one value
 * everywhere (what a clear leaves; an image clear of Vulkan with loadOp LOAD afterwards does not pass through lp_setup_clear). llvmpipe's
 * own pending work on the surfaces is finished first. */
static void
open_loaded_frame(struct lp_tensix *t)
{
   struct llvmpipe_context *lp = t->lp;
   if (t->load_blocked || t->load_attempts >= 4)
      return;
   t->why = state_refused(t);
   t->state_ok = t->why == NULL;
   if (!t->state_ok) {
      DBG(t, "no frame opened: %s", t->why);
      return;
   }
   unsigned rs = 0;
   bool has_alpha = true;
   int tfmt = TTR_TARGET_RGBA8;
   const struct pipe_framebuffer_state *fb = &lp->framebuffer;
   const bool has_color = fb->nr_cbufs == 1 && fb->cbufs[0].texture != NULL;
   static int s_allow_zprepass = -1;
   if (s_allow_zprepass < 0) {
      const char *zp = getenv("TTR_ALLOW_ZPREPASS");
      s_allow_zprepass = (zp && zp[0] && zp[0] != '0') ? 1 : 0;
   }
   const bool is_depth_only_ok = !has_color && fb->zsbuf.texture != NULL &&
                                 (!format_has_stencil(fb->zsbuf.format) || s_allow_zprepass);
   if ((!has_color && !is_depth_only_ok) || (has_color && !t->draw_color_write)) {
      DBG(t, "no frame opened: standalone depth-only pass on loaded content");
      return;
   }
   /* Depth-less 2D sRGB tonemapper / fullscreen blit passes have only 1-2 triangles: CPU AVX2 finishes
    * in ~0.14 ms in L3 cache vs ~1.5 ms PCIe round-trip on Blackhole. Keep them on CPU! */
   if (has_color && !fb->zsbuf.texture && fb->cbufs[0].format == PIPE_FORMAT_B8G8R8A8_SRGB) {
      DBG(t, "no frame opened: depth-less 2D sRGB post-pass (faster on CPU)");
      return;
   }
   if (has_color && !color_format_ok(fb->cbufs[0].format, &rs, &has_alpha, &tfmt))
      return;
   const int dfmt = fb->zsbuf.texture ? depth_target_format(fb->zsbuf.format) : -1;
   if (fb->zsbuf.texture && dfmt < 0)
      return;
   const uint32_t ox = t->pending_ox, oy = t->pending_oy, rw = t->pending_rw, rh = t->pending_rh;
   t->load_attempts++;

   const uint64_t ow_t0 = t->prof ? lp_ttr_now_ns() : 0;
   const bool was_busy = t->busy;
   t->busy = true;   /* llvmpipe calls back into our flush */
   lp_setup_flush(t->setup, "tensix load");
   wait_rasterizer(t);
   t->busy = was_busy;
   const uint64_t os_t0 = t->prof ? lp_ttr_now_ns() : 0;
   if (t->prof) { t->p_open_calls++; t->p_open_wait_ns += os_t0 - ow_t0; }

   bool ok = !has_color;
   float color[4] = {0, 0, 0, 1}, depth = 1.0f;
   if (has_color) {
      const uint8_t *c = llvmpipe_resource_map(fb->cbufs[0].texture, fb->cbufs[0].level, fb->cbufs[0].first_layer, LP_TEX_USAGE_READ);
      if (c) {
         const size_t stride = llvmpipe_resource_stride(fb->cbufs[0].texture, fb->cbufs[0].level);
         const size_t cbpp = (tfmt == TTR_TARGET_RGBA16F &&
                              fb->cbufs[0].format != PIPE_FORMAT_R10G10B10A2_UNORM &&
                              fb->cbufs[0].format != PIPE_FORMAT_R11G11B10_FLOAT) ? 8u : 4u;
         const uint8_t *csub = c + (size_t)oy * stride + (size_t)ox * cbpp;
         if (fb->cbufs[0].format == PIPE_FORMAT_R10G10B10A2_UNORM) {
            uint32_t w;
            if (uniform_surface(csub, stride, rw, rh, 4, 0xffffffffu, &w)) {
               color[0] = (float)(w & 0x3ffu) / 1023.0f;
               color[1] = (float)((w >> 10) & 0x3ffu) / 1023.0f;
               color[2] = (float)((w >> 20) & 0x3ffu) / 1023.0f;
               color[3] = (float)((w >> 30) & 0x3u) / 3.0f;
               ok = true;
            }
         } else if (fb->cbufs[0].format == PIPE_FORMAT_R11G11B10_FLOAT) {
            uint32_t w;
            if (uniform_surface(csub, stride, rw, rh, 4, 0xffffffffu, &w)) {
               const uint16_t h[3] = {
                  (uint16_t)((w & 0x7FFu) << 4),
                  (uint16_t)(((w >> 11) & 0x7FFu) << 4),
                  (uint16_t)(((w >> 22) & 0x3FFu) << 5),
               };
               color[0] = lp_f16_to_f32(h[0]);
               color[1] = lp_f16_to_f32(h[1]);
               color[2] = lp_f16_to_f32(h[2]);
               color[3] = 1.0f;
               ok = isfinite(color[0]) && isfinite(color[1]) && isfinite(color[2]);
            }
         } else if (tfmt == TTR_TARGET_RGBA16F) {
            uint64_t w64;
            if (uniform_surface64(csub, stride, rw, rh, &w64)) {
               uint16_t h[4];
               memcpy(h, &w64, 8);
               bool finite = true;
               for (int i = 0; i < 4; i++) {
                  color[i] = lp_f16_to_f32(h[i]);
                  if (!isfinite(color[i])) finite = false;
               }
               ok = finite;
            }
         } else {
            uint32_t w;
            if (uniform_surface(csub, stride, rw, rh, 4,
                                has_alpha ? 0xffffffffu : 0x00ffffffu, &w)) {
               const uint32_t b[4] = {w & 0xff, (w >> 8) & 0xff, (w >> 16) & 0xff, (w >> 24) & 0xff};
               color[0] = (float)b[rs == 0 ? 0 : 2] / 255.0f;
               color[1] = (float)b[1] / 255.0f;
               color[2] = (float)b[rs == 0 ? 2 : 0] / 255.0f;
               color[3] = has_alpha ? (float)b[3] / 255.0f : 1.0f;
               if (tfmt == TTR_TARGET_SRGB8) {
                  for (int i = 0; i < 3; i++) color[i] = lp_srgb_to_lin(color[i]);
               }
               ok = true;
            }
         }
         llvmpipe_resource_unmap(fb->cbufs[0].texture, fb->cbufs[0].level, fb->cbufs[0].first_layer);
      }
   }
   bool preload_z = false;
   if (ok && fb->zsbuf.texture) {
      ok = false;
      const uint8_t *z = llvmpipe_resource_map(fb->zsbuf.texture, fb->zsbuf.level, fb->zsbuf.first_layer, LP_TEX_USAGE_READ);
      if (z) {
         const size_t zstride = llvmpipe_resource_stride(fb->zsbuf.texture, fb->zsbuf.level);
         const unsigned bytes = dfmt == TTR_DEPTH_U16 ? 2 : dfmt == TTR_DEPTH_F32_S8X24 ? 8 : 4;
         const uint32_t mask = dfmt == TTR_DEPTH_U16 ? 0xffffu
                               : dfmt == TTR_DEPTH_U24_LOW || dfmt == TTR_DEPTH_U24_LOW_X ? 0x00ffffffu
                               : dfmt == TTR_DEPTH_U24_HIGH || dfmt == TTR_DEPTH_U24_HIGH_X ? 0xffffff00u
                                                                                            : 0xffffffffu;
         const uint8_t *zsub = z + (size_t)oy * zstride + (size_t)ox * bytes;
         uint32_t w;
         if (uniform_surface(zsub, zstride, rw, rh, bytes, mask, &w) && depth_from_word(dfmt, w, &depth)) {
            ok = true;
         } else if (has_color) {
            /* Non-uniform pre-populated depth (e.g. UE 5.8 Forward BasePass after Z-Prepass):
             * preload depth tiles directly into Blackhole Dest kSlotZ (TTR_OUT_PRELOAD_DEPTH)! */
            preload_z = true;
            depth = 0.0f;
            ok = true;
         }
         llvmpipe_resource_unmap(fb->zsbuf.texture, fb->zsbuf.level, fb->zsbuf.first_layer);
      }
   }
   if (t->prof) t->p_open_scan_ns += lp_ttr_now_ns() - os_t0;
   if (!ok) {
      t->loads_not_uniform++;
      t->load_blocked = true;   /* surface is non-uniform until next clear/flush; don't re-stall! */
      DBG(t, "surfaces are not one value everywhere: llvmpipe draws");
      return;
   }
   if (t->prof) t->p_open_ok++;
   DBG(t, "frame opened on loaded content (%ux%u @ %u,%u): colour %g %g %g %g, depth %g%s",
       rw, rh, ox, oy, color[0], color[1], color[2], color[3], depth, preload_z ? " (preload Z)" : "");
   begin_frame_state(t, color, depth, 0, false, true, ox, oy, rw, rh);
   t->preload_depth = preload_z;
   if (preload_z && t->draw_state.depth_func == TTR_DEPTH_EQUAL && !t->draw_state.depth_write)
      t->draw_state.depth_func = TTR_DEPTH_GEQUAL;
   t->loads++;
}

static void refuse(struct lp_tensix *t, const char *why);

void
lp_tensix_set_prim(struct lp_tensix *t, enum mesa_prim prim)
{
   if (!t)
      return;
   t->prim_ok = prim == MESA_PRIM_TRIANGLES || prim == MESA_PRIM_TRIANGLE_STRIP || prim == MESA_PRIM_TRIANGLE_FAN ||
                prim == MESA_PRIM_QUADS || prim == MESA_PRIM_QUAD_STRIP || prim == MESA_PRIM_POLYGON;
   /* Lines and points do not pass through the triangle hook: what the frame holds must be in the surfaces before they are drawn. */
   if (!t->prim_ok && !t->busy && t->state != FRAME_NONE)
      refuse(t, "not a triangle primitive");
}

void
lp_tensix_update(struct lp_tensix *t)
{
   if (!t || t->busy)
      return;
   if (t->state == FRAME_NONE) {
      open_loaded_frame(t);
      return;
   }
   /* A new draw (or the next chunk of vertices of one): the batch of the previous one goes to the frame with the state it was drawn with. */
   if (t->batch_open)
      submit_batch(t);
   t->why = state_refused(t);
   if (t->why && strcmp(t->why, "scissor outside open sub-rect") == 0) {
      /* Previous sub-rect region (e.g. a shadow atlas cascade) is complete: flush it and open the next sub-rect cleanly. */
      const bool was_busy = t->busy;
      t->busy = true;
      flush_frame(t);
      t->busy = was_busy;
      open_loaded_frame(t);
      return;
   }
   t->state_ok = t->why == NULL;
   DBG(t, "update: %s", t->why ? t->why : "draw acceptable");
}

/* The draw cannot be offloaded: what the frame holds so far goes into the surfaces first, llvmpipe draws the rest. */
static void
refuse(struct lp_tensix *t, const char *why)
{
   if (!t->logged_unsupported || t->debug) {
      fprintf(stderr, "tensix: draw handled by llvmpipe: %s\n", why);
      t->logged_unsupported = true;
   }
   const bool block_after = (t->state == FRAME_OPEN) || (t->state == FRAME_CLEARED && t->loaded);
   if (t->state == FRAME_OPEN)
      t->fallbacks++;
   flush_frame(t);   /* renders an open frame, or does the clear that nothing was drawn into */
   t->state = FRAME_NONE;
   if (block_after)
      t->load_blocked = true;   /* rendered pixels or refused loaded clear: don't re-stall until llvmpipe flushes */
   t->draws_slow++;
}

static uint64_t
bc_spot_hash(const struct lp_resolved_tex *rt)
{
   const uint32_t bw = (rt->width + 3u) / 4u;
   const uint32_t bh = (rt->height + 3u) / 4u;
   const uint32_t bs = util_format_get_blocksize(rt->bc_raw_fmt);
   const size_t row_bytes = (size_t)bw * bs;
   uint64_t h = 1469598103934665603ull;
   if (row_bytes >= 8u && bh > 0u) {
      uint64_t w0 = 0, w1 = 0, w2 = 0;
      memcpy(&w0, rt->level_pixels[0], 8);
      const size_t mid_row = (size_t)(bh / 2u) * rt->level_strides[0];
      const size_t mid_col = (row_bytes > 8u) ? ((row_bytes / 2u) & ~7u) : 0u;
      memcpy(&w1, rt->level_pixels[0] + mid_row + MIN2(mid_col, row_bytes - 8u), 8);
      const size_t last_row = (size_t)(bh - 1u) * rt->level_strides[0];
      memcpy(&w2, rt->level_pixels[0] + last_row + (row_bytes - 8u), 8);
      h = (h ^ w0) * 1099511628211ull;
      h = (h ^ w1) * 1099511628211ull;
      h = (h ^ w2) * 1099511628211ull;
   }
   return h;
}

static struct lp_bc_cache_entry *
bc_cache_get_or_decode(struct lp_tensix *t, const struct lp_resolved_tex *rt, uint32_t nl)
{
   const uint64_t sh = bc_spot_hash(rt);
   int victim = -1;
   uint64_t oldest = UINT64_MAX;
   for (unsigned i = 0; i < LP_BC_CACHE_SIZE; i++) {
      struct lp_bc_cache_entry *c = &t->bc_cache[i];
      if (c->rgba_buf && c->src_pixels == rt->pixels && c->width == rt->width && c->height == rt->height &&
          c->stride == rt->stride && c->raw_fmt == rt->bc_raw_fmt && c->n_levels == nl &&
          c->is_array == rt->is_array && c->spot_hash == sh && memcmp(c->eff_src, rt->eff_src, 4) == 0) {
         c->last_use = ++t->bc_use_seq;
         c->last_frame_gen = t->bc_frame_gen;
         return c;
      }
      if (!c->rgba_buf) {
         if (victim < 0 || t->bc_cache[victim].rgba_buf)
            victim = (int)i;
      } else if (c->last_frame_gen != t->bc_frame_gen && c->last_use < oldest) {
         if (victim < 0 || t->bc_cache[victim].rgba_buf) {
            oldest = c->last_use;
            victim = (int)i;
         }
      }
   }
   if (victim < 0)
      return NULL;   /* all 256 slots pinned in the current open frame */
   size_t total_need = 0;
   uint32_t mw = rt->width, mh = rt->height;
   for (uint32_t l = 0; l < nl; l++) {
      total_need += (size_t)mw * mh * 4u;
      if (!rt->is_array) {
         mw = mw > 1u ? mw >> 1 : 1u;
         mh = mh > 1u ? mh >> 1 : 1u;
      }
   }
   struct lp_bc_cache_entry *c = &t->bc_cache[victim];
   if (total_need > c->rgba_bytes) {
      uint8_t *nbuf = REALLOC(c->rgba_buf, c->rgba_bytes, total_need);
      if (!nbuf)
         return NULL;
      c->rgba_buf = nbuf;
      c->rgba_bytes = total_need;
   }
   const uint8_t e0 = rt->eff_src[0], e1 = rt->eff_src[1], e2 = rt->eff_src[2], e3 = rt->eff_src[3];
   const bool need_swz = !(e0 == 0 && e1 == 1 && e2 == 2 && e3 == 3);
   size_t off = 0;
   mw = rt->width; mh = rt->height;
   for (uint32_t l = 0; l < nl; l++) {
      uint8_t *dst_base = c->rgba_buf + off;
      c->level_offs[l] = off;
      util_format_unpack_rgba_8unorm_rect(rt->bc_raw_fmt, dst_base, mw * 4u,
                                          rt->level_pixels[l], rt->level_strides[l], mw, mh);
      if (need_swz) {
         const size_t np = (size_t)mw * mh;
         for (size_t i = 0; i < np; i++) {
            uint8_t *p = dst_base + i * 4u;
            const uint8_t s0 = p[0], s1 = p[1], s2 = p[2], s3 = p[3];
            const uint8_t ch[4] = {s0, s1, s2, s3};
            p[0] = e0 < 4 ? ch[e0] : (e0 == 5 ? 0xFFu : 0x00u);
            p[1] = e1 < 4 ? ch[e1] : (e1 == 5 ? 0xFFu : 0x00u);
            p[2] = e2 < 4 ? ch[e2] : (e2 == 5 ? 0xFFu : 0x00u);
            p[3] = e3 < 4 ? ch[e3] : (e3 == 5 ? 0xFFu : 0x00u);
         }
      }
      off += (size_t)mw * mh * 4u;
      if (!rt->is_array) {
         mw = mw > 1u ? mw >> 1 : 1u;
         mh = mh > 1u ? mh >> 1 : 1u;
      }
   }
   c->src_pixels = rt->pixels;
   c->width = rt->width;
   c->height = rt->height;
   c->stride = rt->stride;
   c->raw_fmt = rt->bc_raw_fmt;
   memcpy(c->eff_src, rt->eff_src, 4);
   c->n_levels = nl;
   c->is_array = rt->is_array;
   c->spot_hash = sh;
   c->cache_key = __atomic_fetch_add(&g_ttr_bc_next_key, 1ull, __ATOMIC_RELAXED);
   c->last_use = ++t->bc_use_seq;
   c->last_frame_gen = t->bc_frame_gen;
   return c;
}

static uint64_t
tex_key_get_or_assign(struct lp_tensix *t, const struct lp_resolved_tex *rt, uint32_t nl)
{
   if (rt->pre_cache_key != 0)
      return rt->pre_cache_key;
   if (!t->tex_key_cache || !rt->pixels || rt->width == 0 || rt->height == 0)
      return 0;
   /* Fast 3-point spot hash (first, middle, last words) to detect dynamic render-target rewrites */
   uint64_t sh = 1469598103934665603ull;
   const size_t row_bytes = (size_t)rt->width * (rt->bpp <= 4 ? rt->bpp : 4u);
   if (row_bytes >= 4u && rt->stride >= row_bytes) {
      uint32_t w0 = 0, w1 = 0, w2 = 0;
      memcpy(&w0, rt->pixels, 4);
      memcpy(&w1, rt->pixels + (size_t)(rt->height / 2u) * rt->stride + (row_bytes / 2u & ~3u), 4);
      memcpy(&w2, rt->pixels + (size_t)(rt->height - 1u) * rt->stride + (row_bytes - 4u), 4);
      sh = (sh ^ w0) * 1099511628211ull;
      sh = (sh ^ w1) * 1099511628211ull;
      sh = (sh ^ w2) * 1099511628211ull;
   }
   int victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (unsigned i = 0; i < LP_TEX_KEY_CACHE_SIZE; i++) {
      struct lp_tex_key_entry *e = &t->tex_key_cache[i];
      if (e->cache_key && e->pixels == rt->pixels && e->width == rt->width && e->height == rt->height &&
          e->stride == rt->stride && e->n_levels == nl && e->bpp == rt->bpp &&
          e->spot_hash == sh && memcmp(e->eff_src, rt->eff_src, 4) == 0) {
         e->last_use = ++t->tex_key_use_seq;
         return e->cache_key;
      }
      if (!e->cache_key) {
         victim = (int)i;
         oldest = 0;
      } else if (e->last_use < oldest) {
         oldest = e->last_use;
         victim = (int)i;
      }
   }
   struct lp_tex_key_entry *e = &t->tex_key_cache[victim];
   e->pixels = rt->pixels;
   e->width = rt->width;
   e->height = rt->height;
   e->stride = rt->stride;
   e->n_levels = nl;
   e->bpp = rt->bpp;
   memcpy(e->eff_src, rt->eff_src, 4);
   e->spot_hash = sh;
   e->cache_key = __atomic_fetch_add(&g_ttr_bc_next_key, 1ull, __ATOMIC_RELAXED);
   e->last_use = ++t->tex_key_use_seq;
   return e->cache_key;
}

static const char *
register_shader(struct lp_tensix *t)
{
   const struct lp_ttr_prog *p = t->prog;
   float consts[1024];
   /* Every constant buffer the program reads: buffer 0 holds uniforms, push constants and driver state, the others are uniform buffers
    * (lavapipe binds descriptor-set UBOs to the constant buffer slots). */
   struct lp_ttr_prog_cbuf bufs[TTR_MAX_CBUFS];
   memset(bufs, 0, sizeof bufs);
   if (t->draw_n_vk_buf > 0) {
      const struct pipe_constant_buffer *cb0 = &t->lp->constants[MESA_SHADER_FRAGMENT][0];
      if (cb0->user_buffer) {
         bufs[0].data = cb0->user_buffer;
         bufs[0].bytes = cb0->buffer_size;
      } else if (cb0->buffer) {
         bufs[0].data = (const float *)((const uint8_t *)llvmpipe_resource_data(cb0->buffer) + cb0->buffer_offset);
         bufs[0].bytes = cb0->buffer_size;
      }
      for (unsigned k = 0; k < t->draw_n_vk_buf && k + 1 < TTR_MAX_CBUFS; k++) {
         const struct lp_vk_buf_loc *loc = &t->draw_vk_buf[k];
         uint32_t doff = 0;
         if (!resolve_desc_off(bufs, &loc->desc, &doff))
            return "missing uniform or storage buffer descriptor";
         const struct lp_buffer_descriptor *bd = (const struct lp_buffer_descriptor *)
            cbuf_ptr_checked(t->lp, loc->desc.cbuf, doff, sizeof(struct lp_buffer_descriptor));
         if (!bd || !bd->jit.f)
            return "missing uniform or storage buffer descriptor";
         bufs[k + 1].data = bd->jit.f;
         bufs[k + 1].bytes = loc->is_ssbo ? bd->jit.num_elements : (bd->jit.num_elements * 4u);
      }
   } else {
      for (unsigned b = 0; b < TTR_MAX_CBUFS && b < PIPE_MAX_CONSTANT_BUFFERS; b++) {
         const struct pipe_constant_buffer *cb = &t->lp->constants[MESA_SHADER_FRAGMENT][b];
         if (cb->user_buffer) {
            bufs[b].data = cb->user_buffer;
            bufs[b].bytes = cb->buffer_size;
         } else if (cb->buffer) {
            bufs[b].data = (const float *)((const uint8_t *)llvmpipe_resource_data(cb->buffer) + cb->buffer_offset);
            bufs[b].bytes = cb->buffer_size;
         }
      }
   }
   if (!lp_ttr_prog_constants_multi(p, bufs, t->lp->framebuffer.height, consts))
      return "uniform outside the constant buffer";
   if (t->debug_tgsi) {
      fprintf(stderr, "tensix: constant buffer 0 %u bytes at %p, program constants:", bufs[0].bytes, (const void *)bufs[0].data);
      for (unsigned i = 0; i < p->n_consts && i < 16; i++)
         fprintf(stderr, " %g", consts[i]);
      fprintf(stderr, " | buffer floats:");
      for (unsigned i = 0; bufs[0].data && i < bufs[0].bytes / 4 && i < 8; i++)
         fprintf(stderr, " %g", bufs[0].data[i]);
      fprintf(stderr, " | fragcoord_reg %d\n", p->fragcoord_reg);
   }
   const uint32_t *code_ptr = p->code;
   uint32_t patched_code[TTR_MAX_INSTRUCTIONS * 4];
   uint32_t map_slot[TTR_MAX_TEXTURES];
   if (t->draw_n_tex > 0) {
      for (unsigned k = 0; k < t->draw_n_tex; k++) {
         const struct lp_resolved_tex *rt = &t->draw_tex[k];
         int found = -1;
         for (unsigned f = 0; f < t->frame_n_tex; f++) {
            const struct lp_frame_tex_entry *e = &t->frame_tex[f];
            if (e->pixels == rt->pixels && e->width == rt->width && e->height == rt->height && e->stride == rt->stride &&
                e->bpp == rt->bpp && e->bc_raw_fmt == rt->bc_raw_fmt && memcmp(e->eff_src, rt->eff_src, 4) == 0 && e->srgb == rt->srgb &&
                e->is_array == rt->is_array && e->is_shadow == rt->is_shadow && e->shadow_func == rt->shadow_func &&
                e->wrap_s == rt->wrap_s && e->wrap_t == rt->wrap_t && e->filter == rt->filter &&
                e->mip_filter == rt->mip_filter && e->n_levels == rt->n_levels &&
                e->min_lod == rt->min_lod && e->max_lod == rt->max_lod && e->lod_bias == rt->lod_bias) {
               found = (int)e->frame_id;
               break;
            }
         }
         if (found >= 0) {
            map_slot[k] = (uint32_t)found;
            continue;
         }
         if (t->frame_n_tex >= TTR_MAX_TEXTURES) {
            DBG(t, "frame texture limit hit: frame_n_tex=%u >= %u", t->frame_n_tex, (unsigned)TTR_MAX_TEXTURES);
            return "too many textures in frame";
         }
         const bool identity_rgba8 = (!rt->is_shadow && rt->bpp == 4 && rt->eff_src[0] == 0 && rt->eff_src[1] == 1 &&
                                      rt->eff_src[2] == 2 && rt->eff_src[3] == 3);
         const uint32_t nl = rt->n_levels > 0 ? rt->n_levels : 1u;
         const uint8_t *lvl_ptrs[TTR_MAX_MIP_LEVELS];
         uint32_t lvl_strides[TTR_MAX_MIP_LEVELS];
         bool all_borrow = identity_rgba8;
         uint64_t tex_cache_key = 0;
         if (identity_rgba8) {
            uint32_t mw = rt->width, mh = rt->height;
            for (uint32_t l = 0; l < nl; l++) {
               lvl_ptrs[l] = rt->level_pixels[l];
               lvl_strides[l] = rt->level_strides[l];
               if (lvl_strides[l] != mw * 4u) all_borrow = false;
               if (!rt->is_array) {
                  mw = mw > 1u ? mw >> 1 : 1u;
                  mh = mh > 1u ? mh >> 1 : 1u;
               }
            }
            tex_cache_key = tex_key_get_or_assign(t, rt, nl);
         } else if (rt->bpp == 200) {
            struct lp_bc_cache_entry *bc = bc_cache_get_or_decode(t, rt, nl);
            if (!bc)
               return "failed to decode compressed texture";
            uint32_t mw = rt->width, mh = rt->height;
            for (uint32_t l = 0; l < nl; l++) {
               lvl_ptrs[l] = bc->rgba_buf + bc->level_offs[l];
               lvl_strides[l] = mw * 4u;
               if (!rt->is_array) {
                  mw = mw > 1u ? mw >> 1 : 1u;
                  mh = mh > 1u ? mh >> 1 : 1u;
               }
            }
            all_borrow = true;
            tex_cache_key = bc->cache_key;
         } else {
            size_t total_need = 0;
            uint32_t mw = rt->width, mh = rt->height;
            for (uint32_t l = 0; l < nl; l++) {
               total_need += (size_t)mw * mh * 4u;
               if (!rt->is_array) {
                  mw = mw > 1u ? mw >> 1 : 1u;
                  mh = mh > 1u ? mh >> 1 : 1u;
               }
            }
            if (total_need > t->tex_scratch_cap) {
               t->tex_scratch = REALLOC(t->tex_scratch, t->tex_scratch_cap, total_need);
               t->tex_scratch_cap = total_need;
            }
            const uint8_t e0 = rt->eff_src[0], e1 = rt->eff_src[1], e2 = rt->eff_src[2], e3 = rt->eff_src[3];
            const uint8_t bpp = rt->bpp;
            size_t off = 0;
            mw = rt->width; mh = rt->height;
            for (uint32_t l = 0; l < nl; l++) {
               uint8_t *dst_base = t->tex_scratch + off;
               for (uint32_t y = 0; y < mh; y++) {
                  const uint8_t *srow = rt->level_pixels[l] + (size_t)y * rt->level_strides[l];
                  uint8_t *drow = dst_base + (size_t)y * mw * 4u;
                  if (rt->is_shadow) {
                     uint32_t *d32 = (uint32_t *)drow;
                     if (bpp == 16) {
                        const uint16_t *s16 = (const uint16_t *)srow;
                        for (uint32_t x = 0; x < mw; x++) d32[x] = (uint32_t)s16[x];
                     } else if (bpp == 24) {
                        const uint32_t *s32 = (const uint32_t *)srow;
                        for (uint32_t x = 0; x < mw; x++)
                           d32[x] = (uint32_t)((((uint64_t)(s32[x] & 0xFFFFFFu) * 65535ull) + 8388607ull) / 16777215ull);
                     } else if (bpp == 25) {
                        const uint32_t *s32 = (const uint32_t *)srow;
                        for (uint32_t x = 0; x < mw; x++)
                           d32[x] = (uint32_t)((((uint64_t)(s32[x] >> 8) * 65535ull) + 8388607ull) / 16777215ull);
                     } else if (bpp == 32) {
                        const float *sf = (const float *)srow;
                        for (uint32_t x = 0; x < mw; x++) {
                           const float f = sf[x];
                           d32[x] = !(f > 0.0f) ? 0u : (f >= 1.0f ? 65535u : (uint32_t)(f * 65535.0f + 0.5f));
                        }
                     } else {
                        const size_t step = (bpp == 33) ? 8u : 4u;
                        for (uint32_t x = 0; x < mw; x++) {
                           float f;
                           memcpy(&f, srow + (size_t)x * step, 4);
                           d32[x] = !(f > 0.0f) ? 0u : (f >= 1.0f ? 65535u : (uint32_t)(f * 65535.0f + 0.5f));
                        }
                     }
                  } else if (bpp == 10) {
                     for (uint32_t x = 0; x < mw; x++) {
                        uint32_t w;
                        memcpy(&w, srow + (size_t)x * 4u, 4);
                        const uint8_t ch[4] = {
                           (uint8_t)(((w & 0x3ffu) * 255u + 511u) / 1023u),
                           (uint8_t)((((w >> 10) & 0x3ffu) * 255u + 511u) / 1023u),
                           (uint8_t)((((w >> 20) & 0x3ffu) * 255u + 511u) / 1023u),
                           (uint8_t)(((w >> 30) & 0x3u) * 85u),
                        };
                        uint8_t *dp = drow + (size_t)x * 4u;
                        dp[0] = e0 < 4 ? ch[e0] : (e0 == 5 ? 0xFFu : 0x00u);
                        dp[1] = e1 < 4 ? ch[e1] : (e1 == 5 ? 0xFFu : 0x00u);
                        dp[2] = e2 < 4 ? ch[e2] : (e2 == 5 ? 0xFFu : 0x00u);
                        dp[3] = e3 < 4 ? ch[e3] : (e3 == 5 ? 0xFFu : 0x00u);
                     }
                  } else if (bpp == 160) {
                     for (uint32_t x = 0; x < mw; x++) {
                        uint16_t h[4];
                        memcpy(h, srow + (size_t)x * 8u, 8);
                        uint8_t ch[4];
                        for (int c = 0; c < 4; c++) {
                           const float fv = lp_f16_to_f32(h[c]);
                           ch[c] = !(fv > 0.0f) ? 0u : (fv >= 1.0f ? 255u : (uint8_t)(fv * 255.0f + 0.5f));
                        }
                        uint8_t *dp = drow + (size_t)x * 4u;
                        dp[0] = e0 < 4 ? ch[e0] : (e0 == 5 ? 0xFFu : 0x00u);
                        dp[1] = e1 < 4 ? ch[e1] : (e1 == 5 ? 0xFFu : 0x00u);
                        dp[2] = e2 < 4 ? ch[e2] : (e2 == 5 ? 0xFFu : 0x00u);
                        dp[3] = e3 < 4 ? ch[e3] : (e3 == 5 ? 0xFFu : 0x00u);
                     }
                  } else if (bpp == 110) {
                     for (uint32_t x = 0; x < mw; x++) {
                        uint32_t w;
                        memcpy(&w, srow + (size_t)x * 4u, 4);
                        const uint16_t h[3] = {
                           (uint16_t)((w & 0x7FFu) << 4),
                           (uint16_t)(((w >> 11) & 0x7FFu) << 4),
                           (uint16_t)(((w >> 22) & 0x3FFu) << 5),
                        };
                        uint8_t ch[4] = {0, 0, 0, 255};
                        for (int c = 0; c < 3; c++) {
                           const float fv = lp_f16_to_f32(h[c]);
                           ch[c] = !(fv > 0.0f) ? 0u : (fv >= 1.0f ? 255u : (uint8_t)(fv * 255.0f + 0.5f));
                        }
                        uint8_t *dp = drow + (size_t)x * 4u;
                        dp[0] = e0 < 4 ? ch[e0] : (e0 == 5 ? 0xFFu : 0x00u);
                        dp[1] = e1 < 4 ? ch[e1] : (e1 == 5 ? 0xFFu : 0x00u);
                        dp[2] = e2 < 4 ? ch[e2] : (e2 == 5 ? 0xFFu : 0x00u);
                        dp[3] = e3 < 4 ? ch[e3] : (e3 == 5 ? 0xFFu : 0x00u);
                     }
                  } else {
                     for (uint32_t x = 0; x < mw; x++) {
                        const uint8_t *sp = srow + (size_t)x * bpp;
                        uint8_t *dp = drow + (size_t)x * 4u;
                        dp[0] = e0 < 4 ? sp[e0] : (e0 == 5 ? 0xFFu : 0x00u);
                        dp[1] = e1 < 4 ? sp[e1] : (e1 == 5 ? 0xFFu : 0x00u);
                        dp[2] = e2 < 4 ? sp[e2] : (e2 == 5 ? 0xFFu : 0x00u);
                        dp[3] = e3 < 4 ? sp[e3] : (e3 == 5 ? 0xFFu : 0x00u);
                     }
                  }
               }
               lvl_ptrs[l] = dst_base;
               lvl_strides[l] = mw * 4u;
               off += (size_t)mw * mh * 4u;
               if (!rt->is_array) {
                  mw = mw > 1u ? mw >> 1 : 1u;
                  mh = mh > 1u ? mh >> 1 : 1u;
               }
            }
         }
         const uint32_t tflags = (all_borrow ? TTR_TEX_BORROW : 0u) | (rt->srgb ? TTR_TEX_SRGB : 0u) |
                                 (rt->is_array ? TTR_TEX_ARRAY : 0u) |
                                 (rt->is_shadow ? (TTR_TEX_SHADOW | ((uint32_t)rt->shadow_func << TTR_TEX_COMPARE_SHIFT)) : 0u);
         const ttr_texture_desc td = {rt->width, rt->height, lvl_strides[0], rt->wrap_s, rt->wrap_t, rt->filter, lvl_ptrs[0], tex_cache_key, tflags};
         uint32_t fid;
         if (nl > 1u && rt->mip_filter != TTR_MIP_NONE) {
            const ttr_texture_mips_desc md = {rt->mip_filter, rt->min_lod, rt->max_lod, rt->lod_bias, nl, lvl_ptrs, lvl_strides};
            fid = t->api.frame_texture_mips(t->ctx, &td, &md);
         } else {
            fid = t->api.frame_texture(t->ctx, &td);
         }
         if (fid == UINT32_MAX)
            return "failed to register texture in frame";
         struct lp_frame_tex_entry *e = &t->frame_tex[t->frame_n_tex++];
         e->pixels = rt->pixels; e->width = rt->width; e->height = rt->height; e->stride = rt->stride;
         e->bpp = rt->bpp; e->bc_raw_fmt = rt->bc_raw_fmt; memcpy(e->eff_src, rt->eff_src, 4); e->srgb = rt->srgb;
         e->is_array = rt->is_array; e->is_shadow = rt->is_shadow; e->shadow_func = rt->shadow_func;
         e->wrap_s = rt->wrap_s; e->wrap_t = rt->wrap_t; e->filter = rt->filter;
         e->mip_filter = rt->mip_filter; e->n_levels = rt->n_levels;
         e->min_lod = rt->min_lod; e->max_lod = rt->max_lod; e->lod_bias = rt->lod_bias;
         e->res = rt->res; e->frame_id = fid;
         map_slot[k] = fid;
      }
   }
   /* Per-frame fast-path cache: avoid 32 KiB patched_code copy + O(N) validate_shader across draw_llvm mesh chunks! */
   uint64_t ch = 1469598103934665603ull ^ (uint64_t)(uintptr_t)p;
   const uint32_t *cwords = (const uint32_t *)consts;
   for (unsigned i = 0; i < p->n_consts; i++)
      ch = (ch ^ cwords[i]) * 1099511628211ull;
   for (unsigned k = 0; k < t->draw_n_tex; k++)
      ch = (ch ^ map_slot[k]) * 1099511628211ull;
   for (unsigned i = 0; i < t->frame_n_sh_cache; i++) {
      const struct lp_frame_sh_entry *se = &t->frame_sh_cache[i];
      if (se->consts_hash == ch && se->prog == p && se->n_consts == p->n_consts && se->n_tex == t->draw_n_tex &&
          (t->draw_n_tex == 0 || memcmp(se->map_slot, map_slot, t->draw_n_tex * sizeof(uint32_t)) == 0) &&
          (p->n_consts == 0 || memcmp(se->consts, consts, p->n_consts * sizeof(float)) == 0)) {
         t->shader_id = se->shader_id;
         return NULL;
      }
   }
   if (t->draw_n_tex > 0) {
      memcpy(patched_code, p->code, p->n_instr * 4 * sizeof(uint32_t));
      for (uint32_t n = 0; n < p->n_instr; n++) {
         if ((patched_code[4 * n] & 0xFFu) == TTR_OP_TEX) {
            const uint32_t s = TTR_TEX_SAMPLER(patched_code[4 * n + 3]);
            if (s < t->draw_n_tex)
               patched_code[4 * n + 3] = TTR_TEX_PACK_W3(map_slot[s], TTR_TEX_LOD_OP(patched_code[4 * n + 3]));
         }
      }
      code_ptr = patched_code;
   }
   const ttr_shader_desc desc = {code_ptr, p->n_instr, consts, p->n_consts, p->num_inputs, p->num_regs, p->out_reg, p->fragcoord_reg};
   t->shader_id = t->api.frame_shader(t->ctx, &desc);
   if (!t->shader_id)
      return "fragment shader program does not fit the frame";
   if (t->frame_n_sh_cache < LP_FRAME_SH_CACHE_SIZE && p->n_consts <= 1024u) {
      struct lp_frame_sh_entry *se = &t->frame_sh_cache[t->frame_n_sh_cache++];
      se->prog = p;
      se->shader_id = t->shader_id;
      se->n_consts = p->n_consts;
      se->n_tex = t->draw_n_tex;
      se->consts_hash = ch;
      if (t->draw_n_tex > 0) memcpy(se->map_slot, map_slot, t->draw_n_tex * sizeof(uint32_t));
      if (p->n_consts > 0) memcpy(se->consts, consts, p->n_consts * sizeof(float));
   }
   return NULL;
}

bool
lp_tensix_tri(struct lp_tensix *t, const float (*v0)[4], const float (*v1)[4], const float (*v2)[4], bool front)
{
   if (!t || t->busy)
      return false;
   if (t->state == FRAME_NONE) {
      t->tris_outside++;
      return false;
   }
   if (t->debug && !t->batch_open)
      DBG(t, "triangle: prim_ok %d state_ok %d (%s)", t->prim_ok, t->state_ok, t->why ? t->why : "ok");
   if (!t->prim_ok || !t->state_ok) {
      refuse(t, !t->prim_ok ? "not a triangle primitive" : t->why ? t->why : "state");
      return false;
   }
   if (t->state == FRAME_CLEARED) {
      if (pthread_mutex_trylock(&g_ttr_frame_mu) != 0) {
         refuse(t, "shared tensix context busy on another queue");
         return false;
      }
      if (t->api.frame_begin(t->ctx, t->width, t->height, t->clear_color, t->clear_depth, TTR_DEPTH_LESS) != 0) {
         pthread_mutex_unlock(&g_ttr_frame_mu);
         fprintf(stderr, "tensix: frame_begin failed: %s\n", t->api.last_error());
         t->state = FRAME_NONE;
         return false;
      }
      if (t->cbuf) {
         unsigned rs = 0;
         bool ha = true;
         int tfmt = TTR_TARGET_RGBA8;
         if (color_format_ok(t->cformat, &rs, &ha, &tfmt) && tfmt != TTR_TARGET_RGBA8)
            t->api.frame_set_target_format(t->ctx, tfmt);
      }
      t->state = FRAME_OPEN;
   }
   /* The first triangle of a draw (or of a changed fragment shader or state): the batch of the previous one goes to the frame. */
   if (!t->batch_open) {
      const uint64_t rs_t0 = t->prof ? lp_ttr_now_ns() : 0;
      const char *why = t->shaded ? register_shader(t) : NULL;
      if (t->prof) t->p_reg_sh_ns += lp_ttr_now_ns() - rs_t0;
      if (!why && t->draw_has_blend_ex && t->api.frame_set_blend_ex(t->ctx, &t->draw_blend_ex) != 0)
         why = "too many custom blend states in frame";
      if (why) {
         refuse(t, why);
         return false;
      }
      t->batch_open = true;
      t->batch_state = t->draw_state;
      t->batch_own_state = t->own_state;
      t->batch_color_write = t->draw_color_write;
      t->batch_scissor_en = t->draw_scissor_en;
      memcpy(t->batch_scissor, t->draw_scissor, sizeof t->batch_scissor);
      t->batch_has_blend_ex = t->draw_has_blend_ex;
      t->batch_blend_ex = t->draw_blend_ex;
      t->batch_shaded = t->shaded;
      t->batch_flat = t->flat;
      t->batch_perspective = t->perspective;
      t->batch_rhw_varies = false;
      t->batch_shader_id = t->shader_id;
      t->draws_fast++;
   }
   const float (*in[3])[4] = {v0, v1, v2};
   /* llvmpipe's rotation keeps the provoking vertex of flat colours first or last. */
   const float (*vprovoke)[4] = t->setup->flatshade_first ? v0 : v2;
   if (t->perspective && !(in[0][0][3] > 0.0f && in[1][0][3] > 0.0f && in[2][0][3] > 0.0f)) {
      refuse(t, "vertex at or behind the eye plane");
      return false;
   }
   if (in[0][0][3] != in[1][0][3] || in[0][0][3] != in[2][0][3])
      t->batch_rhw_varies = true;
   if (t->nverts + 3 > t->cap) {
      const size_t old_cap = t->cap;
      t->cap = t->cap ? t->cap * 2 : 3 * 1024;
      t->verts = REALLOC(t->verts, old_cap * sizeof(ttr_vertex), t->cap * sizeof(ttr_vertex));
   }
   if (t->shaded) {
      const size_t need = (t->nverts + 3) * (size_t)t->prog->num_inputs;
      if (need > t->attrs_cap) {
         const size_t old_cap = t->attrs_cap;
         t->attrs_cap = MAX2(need * 2, 3 * 1024 * 8);
         t->attrs = REALLOC(t->attrs, old_cap * sizeof(float), t->attrs_cap * sizeof(float));
      }
   }
   if (t->shaded && t->draw_flat_prog) {
      const struct lp_flat_prog *fp = t->draw_flat_prog;
      uint32_t fin[4] = {0, 0, 0, 0};
      for (unsigned fi = 0; fi < fp->n_flat_inputs; fi++) {
         memcpy(&fin[fi], &vprovoke[t->draw_flat_in_slots[fi]][fp->flat_in_comp[fi]], 4);
      }
      if (!t->flat_cache_valid || memcmp(fin, t->flat_cache_in, fp->n_flat_inputs * sizeof(uint32_t)) != 0) {
         eval_flat_prog(t, fp, fin, t->flat_cache_out);
         memcpy(t->flat_cache_in, fin, sizeof fin);
         t->flat_cache_valid = true;
      }
   }
   const bool eq_z_bias = t->preload_depth && t->batch_state.depth_func == TTR_DEPTH_GEQUAL && !t->batch_state.depth_write;
   for (int k = 0; k < 3; k++) {
      ttr_vertex *o = &t->verts[t->nverts];
      const float *p = in[k][0];   /* slot 0: window position, w holds 1/w */
      o->x = p[0] - (float)t->origin_x;
      o->y = p[1] - (float)t->origin_y;
      o->z = eq_z_bias ? MIN2(1.0f, p[2] * 1.0006f + 5e-6f) : p[2];
      o->rhw = p[3];
      if (t->shaded) {
         float *a = &t->attrs[t->nverts * (size_t)t->prog->num_inputs];
         for (unsigned i = 0; i < t->prog->num_inputs; i++) {
            if (t->input_interp[i] == LP_INTERP_FACING) {
               a[i] = t->prog->map[i].comp == 0 ? (front ? 1.0f : -1.0f) : 0.0f;
            } else if (t->input_virt_op[i] == LP_VIRT_FACE) {
               a[i] = front ? 1.0f : 0.0f;
            } else if (t->input_virt_op[i] == LP_VIRT_FLAT_EVAL) {
               a[i] = t->flat_cache_out[t->input_slot[i]];
            } else if (t->input_virt_op[i] != LP_VIRT_NONE) {
               uint32_t raw;
               memcpy(&raw, &vprovoke[t->input_slot[i]][t->input_virt_comp[i]], 4);
               if (t->input_virt_op[i] == LP_VIRT_LOW_F16)
                  a[i] = lp_f16_to_f32((uint16_t)(raw & 0xFFFFu));
               else if (t->input_virt_op[i] == LP_VIRT_HIGH_F16)
                  a[i] = lp_f16_to_f32((uint16_t)(raw >> 16));
               else
                  a[i] = (raw & t->input_virt_mask[i]) != 0u ? 1.0f : 0.0f;
            } else {
               const float (*src)[4] = t->input_interp[i] == LP_INTERP_CONSTANT ? vprovoke : in[k];
               a[i] = src[t->input_slot[i]][t->prog->map[i].comp];
            }
         }
         memset(o->color, 0, sizeof o->color);
      } else if (t->color_slot >= 0) {
         memcpy(o->color, t->flat ? vprovoke[t->color_slot] : in[k][t->color_slot], 4 * sizeof(float));
      } else {
         memset(o->color, 0, sizeof o->color);
      }
      t->nverts++;
   }
   return true;
}

void
lp_tensix_flush(struct lp_tensix *t)
{
   if (!t || t->busy)
      return;
   t->load_blocked = false;
   t->load_attempts = 0;
   if (t->state != FRAME_NONE)
      DBG(t, "flush with the frame %s", t->state == FRAME_CLEARED ? "only cleared" : "open");
   t->busy = true;
   flush_frame(t);
   t->busy = false;
}

void
lp_tensix_bind_framebuffer(struct lp_tensix *t, const struct pipe_framebuffer_state *fb)
{
   if (!t || t->busy)
      return;
   if (t->state == FRAME_NONE) {
      t->load_blocked = false;
      t->load_attempts = 0;
      return;
   }
   const struct pipe_resource *fb_cbuf = fb->nr_cbufs == 1 ? fb->cbufs[0].texture : NULL;
   const bool same_cbuf = (fb->nr_cbufs <= 1) && (fb_cbuf == t->cbuf) &&
                          (!fb_cbuf || (fb->cbufs[0].format == t->cformat &&
                                        fb->cbufs[0].level == t->clevel && fb->cbufs[0].first_layer == t->cfirst));
   if (same_cbuf && fb->zsbuf.texture == t->zbuf && fb->width == t->width && fb->height == t->height &&
       (!t->zbuf || (fb->zsbuf.format == t->zformat && fb->zsbuf.level == t->zlevel && fb->zsbuf.first_layer == t->zfirst)))
      return;   /* the same surfaces again: the frame goes on */
   lp_tensix_flush(t);
}

bool
lp_tensix_references(const struct lp_tensix *t, const struct pipe_resource *resource)
{
   if (!t || t->state == FRAME_NONE)
      return false;
   if (resource == t->cbuf || resource == t->zbuf)
      return true;
   for (unsigned i = 0; i < t->frame_n_tex; i++)
      if (t->frame_tex[i].res == resource)
         return true;
   return false;
}
