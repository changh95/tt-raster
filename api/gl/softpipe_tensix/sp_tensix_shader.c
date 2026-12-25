/*
 * Copyright 2026 tt-raster contributors
 * SPDX-License-Identifier: MIT
 *
 * TGSI fragment shader to libttraster shader program. See sp_tensix_shader.h.
 *
 * Pipeline: (1) parse the TGSI and expand every instruction per component into virtual-register instructions (a vreg is
 * one float per pixel); inputs, gl_FragCoord, outputs, temporaries and scratch values each have a range of vreg numbers.
 * Control flow is if-converted with lane masks. (2) Allocate the vregs to at most 57 physical registers by a linear scan
 * (the code is straight-line, so a register is live from its first definition to its last use); the four colour outputs
 * get the four registers above everything else. (3) Emit the instruction words: operands are registers or entries of
 * the constant table (TGSI immediates and the uniform floats the program reads).
 */

#include "sp_tensix_shader.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_shader_tokens.h"
#include "tgsi/tgsi_info.h"
#include "tgsi/tgsi_parse.h"
#include "util/u_memory.h"

#include "ttraster_isa.h"

#define MAX_IN_DECL 32
#define MAX_TEMPS 128
#define MAX_TIMM 128
#define MAX_PHYS TTR_MAX_REGS /* all 61 physical registers; V_TEX and V_OUT are allocated within this pool */
#define MAX_IMM_SLOTS 640    /* of TTR_MAX_CONSTS: the rest is for uniforms */
#define MAX_VI 4096

/* vreg numbering */
enum { V_IN = 0, V_FC = 32, V_OUT = 36, V_TEX = 40, V_TEMP = 44 };
#define V_SCRATCH (V_TEMP + 4 * MAX_TEMPS)
#define MAX_VREGS (V_SCRATCH + 4096)

enum { K_NONE = 0, K_REG, K_IMM, K_UNI, K_RAW };

/* A uniform slot holding the framebuffer height (minus half a pixel for an integer pixel centre), filled per draw. */
#define HEIGHT_MARK 0xFFFFFFFFu
#define UNI_UINT_BIT 0x80000000u   /* bit 31 of uniform_index[k]: convert raw uint32 uniform word to float */

struct opnd {
   uint8_t kind, neg, abs;
   int32_t id; /* vreg, immediate index or uniform index */
};

struct vi {
   uint8_t op, flags;
   int32_t dst; /* vreg or -1 */
   struct opnd s[3];
   struct opnd s3;  /* optional 4th operand (TXL/TXB lod/bias on TTR_OP_TEX) */
};

struct ifctx {
   int mask, cond, parent;
   int if_mask;   /* on the ELSE side: the mask of the IF side, whose comparison results join the ELSE side's (store_lane); else -1 */
   int if_id;     /* index into x->if_live_after / x->if_live_else, or -1 */
   bool in_else;
};

#define TEMP_LIVE_WORDS ((4 * MAX_TEMPS + 63) / 64)

struct xl {
   struct vi *v;
   unsigned n;
   uint32_t imm[MAX_IMM_SLOTS];
   unsigned n_imm;
   uint32_t uni[TTR_MAX_CONSTS];
   uint32_t uni_slot_mask[TTR_MAX_CONSTS];
   uint8_t uni_slot_shift[TTR_MAX_CONSTS];
   unsigned n_uni;
   uint8_t *defined;
   /* A vreg that holds a comparison result (1.0 or 0.0): written by a compare, AND/OR/XOR/NOT of such, or a move of one. A write
    * under a lane mask only makes the register a comparison result for the lanes of that mask, so reads inside the region (the
    * mask is on the stack) see one, reads after the ENDIF do not unless the value it overwrote was one too (bool_scope: the mask
    * the property is limited to, -1 for all lanes). */
   uint8_t *is_bool;
   int32_t *bool_scope;
   int32_t *uni_src;        /* uniform key if vreg was loaded directly from a constant buffer (for uint uniform bit/cmp ops), else -1 */
   int32_t *uni_scope;      /* enclosing IF mask where uni_src holds (-1 = all lanes) */
   uint32_t *vreg_uni_mask; /* bitmask applied after shift for uint uniform vreg */
   uint8_t *vreg_uni_shift; /* right-shift count (0..31) for uint uniform vreg */
   int32_t *sign_flag;      /* scratch bool vreg (1 if orig<0 else 0) when vreg holds `x & 0x80000000` sign bit, else -1 */
   int next_scratch;
   int in_slot[MAX_IN_DECL][4];
   unsigned n_in;
   struct ttr_prog_input map[32];
   int semantic[MAX_IN_DECL];
   int position_input;
   bool fc_used;
   uint32_t timm[MAX_TIMM][4];
   unsigned n_timm;
   struct ifctx stack[16];
   int depth;
   bool has_liveness;
   int cur_if_id;
   uint64_t (*if_live_after)[TEMP_LIVE_WORDS];
   uint64_t (*if_live_else)[TEMP_LIVE_WORDS];
   bool out_written[4];
   bool uses_kill;
   bool origin_lower_left, pixel_center_integer;   /* gl_FragCoord conventions of the shader (TGSI properties) */
   int fcx, fcy;                                    /* vregs of the converted fragment coordinate, -1 until needed */
   uint32_t n_samplers;
   uint8_t sview_unit[TTR_MAX_TEXTURES];
   uint8_t sampler_unit[TTR_MAX_TEXTURES];
   uint8_t sview_target[32];
   const char *why;
};

static bool
fail(struct xl *x, const char *why)
{
   if (!x->why)
      x->why = why;
   return false;
}

static struct opnd
none(void)
{
   struct opnd o = {K_NONE, 0, 0, 0};
   return o;
}

static struct opnd
reg(int id)
{
   struct opnd o = {K_REG, 0, 0, id};
   return o;
}

static struct opnd
raw_u32(int id)
{
   struct opnd o = {K_RAW, 0, 0, id};
   return o;
}

static struct opnd
imm_bits(struct xl *x, uint32_t bits)
{
   struct opnd o = {K_IMM, 0, 0, 0};
   for (unsigned i = 0; i < x->n_imm; i++) {
      if (x->imm[i] == bits) {
         o.id = i;
         return o;
      }
   }
   if (x->n_imm >= MAX_IMM_SLOTS) {
      fail(x, "too many immediates");
      return o;
   }
   x->imm[x->n_imm] = bits;
   o.id = x->n_imm++;
   return o;
}

static struct opnd
imm_f(struct xl *x, float f)
{
   uint32_t bits;
   memcpy(&bits, &f, 4);
   return imm_bits(x, bits);
}

static struct opnd
uni_op_ex(struct xl *x, uint32_t float_index, uint8_t shift, uint32_t mask)
{
   struct opnd o = {K_UNI, 0, 0, 0};
   for (unsigned i = 0; i < x->n_uni; i++) {
      if (x->uni[i] == float_index && x->uni_slot_shift[i] == shift && x->uni_slot_mask[i] == mask) {
         o.id = i;
         return o;
      }
   }
   if (x->n_uni >= TTR_MAX_CONSTS) {
      fail(x, "too many uniforms");
      return o;
   }
   x->uni[x->n_uni] = float_index;
   x->uni_slot_shift[x->n_uni] = shift;
   x->uni_slot_mask[x->n_uni] = mask;
   o.id = x->n_uni++;
   return o;
}

static struct opnd
uni_op(struct xl *x, uint32_t float_index)
{
   return uni_op_ex(x, float_index, 0u, 0xFFFFFFFFu);
}

static int
new_scratch(struct xl *x)
{
   if (x->next_scratch >= MAX_VREGS) {
      fail(x, "shader too large");
      return V_SCRATCH;
   }
   return x->next_scratch++;
}

static void
emit_ex(struct xl *x, uint8_t op, int dst, struct opnd a, struct opnd b, struct opnd c, struct opnd d, uint8_t flags)
{
   if (x->n >= MAX_VI) {
      fail(x, "shader too long");
      return;
   }
   struct vi *i = &x->v[x->n++];
   i->op = op;
   i->flags = flags;
   i->dst = dst;
   i->s[0] = a;
   i->s[1] = b;
   i->s[2] = c;
   i->s3 = d;
   if (dst >= 0) {
      x->defined[dst] = 1;
      x->is_bool[dst] = 0;   /* the instruction translators that produce a comparison result say so afterwards */
      x->bool_scope[dst] = -1;
      x->uni_src[dst] = -1;
      x->uni_scope[dst] = -1;
      x->vreg_uni_mask[dst] = 0xFFFFFFFFu;
      x->vreg_uni_shift[dst] = 0u;
      x->sign_flag[dst] = -1;
   }
}

static void
emit(struct xl *x, uint8_t op, int dst, struct opnd a, struct opnd b, struct opnd c, bool sat)
{
   emit_ex(x, op, dst, a, b, c, none(), sat ? (uint8_t)TTR_FLAG_SAT : 0u);
}

/* A register that was never written reads as 0 (TGSI leaves it undefined; the device must not read stale rows). */
static void
ensure_defined(struct xl *x, int id)
{
   if (!x->defined[id])
      emit(x, TTR_OP_MOV, id, imm_f(x, 0.0f), none(), none(), false);
}

static int
cur_mask(const struct xl *x)
{
   return x->depth ? x->stack[x->depth - 1].mask : -1;
}

/* Does register `v` hold a comparison result in the lanes that are active here? */
static bool
bool_now(const struct xl *x, int v)
{
   if (!x->is_bool[v])
      return false;
   if (x->bool_scope[v] < 0)
      return true;
   for (int i = 0; i < x->depth; i++)
      if (x->stack[i].mask == x->bool_scope[v])
         return true;
   return false;
}

static int32_t
uni_src_now(const struct xl *x, int v)
{
   if (x->uni_src[v] < 0)
      return -1;
   if (x->uni_scope[v] < 0)
      return x->uni_src[v];
   for (int i = 0; i < x->depth; i++)
      if (x->stack[i].mask == x->uni_scope[v])
         return x->uni_src[v];
   return -1;
}

/* The fragment coordinate as softpipe gives it to TGSI (sp_setup.c, setup_fragcoord_coeff): x + 0.5 or x for an integer pixel
 * centre, y counted from the bottom (framebuffer height - y) for a lower-left origin. The rasterizer's own coordinate is the
 * pixel centre from the top. */
static int
fc_reg(struct xl *x, unsigned c)
{
   if (c == 0 && x->pixel_center_integer) {
      if (x->fcx < 0) {
         x->fcx = new_scratch(x);
         emit(x, TTR_OP_ADD, x->fcx, reg(V_FC), imm_f(x, -0.5f), none(), false);
      }
      return x->fcx;
   }
   if (c == 1 && (x->origin_lower_left || x->pixel_center_integer)) {
      if (x->fcy < 0) {
         x->fcy = new_scratch(x);
         if (x->origin_lower_left)
            emit(x, TTR_OP_MAD, x->fcy, reg(V_FC + 1), imm_f(x, -1.0f), uni_op(x, HEIGHT_MARK), false);
         else
            emit(x, TTR_OP_ADD, x->fcy, reg(V_FC + 1), imm_f(x, -0.5f), none(), false);
      }
      return x->fcy;
   }
   return V_FC + c;
}

/* ---- Operands and destinations ----------------------------------------------------------------------------------- */

static bool
get_src(struct xl *x, const struct tgsi_full_src_register *s, unsigned lane, struct opnd *o)
{
   const unsigned swz[4] = {s->Register.SwizzleX, s->Register.SwizzleY, s->Register.SwizzleZ, s->Register.SwizzleW};
   const unsigned c = swz[lane];
   if (s->Register.Indirect)
      return fail(x, "indirect addressing");
   switch (s->Register.File) {
   case TGSI_FILE_INPUT: {
      const int j = s->Register.Index;
      if (j < 0 || j >= MAX_IN_DECL)
         return fail(x, "fragment input index");
      const int sem = x->semantic[j];
      if (sem == TGSI_SEMANTIC_POSITION) {
         x->position_input = j;
         x->fc_used = true;
         *o = reg(fc_reg(x, c));
      } else if (sem == TGSI_SEMANTIC_GENERIC || sem == TGSI_SEMANTIC_COLOR || sem == TGSI_SEMANTIC_TEXCOORD ||
                 sem == TGSI_SEMANTIC_FOG) {
         int slot = x->in_slot[j][c];
         if (slot < 0) {
            if (x->n_in >= TTR_MAX_INPUTS)
               return fail(x, "too many varying components");
            slot = x->n_in++;
            x->in_slot[j][c] = slot;
            x->map[slot].input = j;
            x->map[slot].comp = c;
            x->defined[V_IN + slot] = 1;
         }
         *o = reg(V_IN + slot);
      } else {
         return fail(x, "unsupported fragment shader input (front face, primitive id, ...)");
      }
      break;
   }
   case TGSI_FILE_TEMPORARY: {
      if (s->Register.Index < 0 || s->Register.Index >= MAX_TEMPS)
         return fail(x, "too many temporaries");
      *o = reg(V_TEMP + 4 * s->Register.Index + c);
      ensure_defined(x, o->id);
      break;
   }
   case TGSI_FILE_OUTPUT:
      if (s->Register.Index != 0)
         return fail(x, "reading an output other than colour 0");
      *o = reg(V_OUT + c);
      ensure_defined(x, o->id);
      break;
   case TGSI_FILE_IMMEDIATE:
      if (s->Register.Index < 0 || (unsigned)s->Register.Index >= x->n_timm)
         return fail(x, "immediate index");
      {
         /* "True" of an integer mask is all ones, which as a float is a NaN: comparison results are 1.0 in this instruction set
          * (see f_and), so the constant is 1.0 here. NIR writes it for the taken side of a short-circuit || or &&. */
         const uint32_t bits = x->timm[s->Register.Index][c];
         *o = imm_bits(x, bits == 0xffffffffu ? 0x3f800000u : bits);
      }
      break;
   case TGSI_FILE_CONSTANT: {
      if (s->Register.Dimension && (s->Dimension.Index < 0 || s->Dimension.Index >= TTR_MAX_CBUFS || s->Dimension.Indirect))
         return fail(x, "uniform buffer object with a run-time index");
      if (s->Register.Index < 0 || s->Register.Indirect || (uint32_t)s->Register.Index >= (1u << 22))
         return fail(x, "constant index");
      const uint32_t buf = s->Register.Dimension ? (uint32_t)s->Dimension.Index : 0;
      *o = uni_op(x, (buf << 24) | ((uint32_t)s->Register.Index * 4 + c));
      break;
   }
   default:
      return fail(x, "unsupported source register file");
   }
   o->neg = s->Register.Negate;
   o->abs = s->Register.Absolute;
   return !x->why;
}

static bool
get_dst(struct xl *x, const struct tgsi_full_dst_register *d, int ids[4])
{
   if (d->Register.Indirect || d->Register.Dimension)
      return fail(x, "indirect destination");
   for (int c = 0; c < 4; c++) {
      if (!(d->Register.WriteMask & (1u << c)))
         continue;
      if (d->Register.File == TGSI_FILE_TEMPORARY) {
         if (d->Register.Index < 0 || d->Register.Index >= MAX_TEMPS)
            return fail(x, "too many temporaries");
         ids[c] = V_TEMP + 4 * d->Register.Index + c;
      } else if (d->Register.File == TGSI_FILE_OUTPUT) {
         if (d->Register.Index != 0)
            return fail(x, "output other than colour 0");
         ids[c] = V_OUT + c;
         x->out_written[c] = true;
      } else {
         return fail(x, "unsupported destination register file");
      }
   }
   return true;
}

static bool
same_opnd(const struct opnd *a, const struct opnd *b)
{
   return a->kind == b->kind && a->id == b->id && a->neg == b->neg && a->abs == b->abs;
}

/* ---- Per-lane expansions ----------------------------------------------------------------------------------------- */

typedef bool (*lane_fn)(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat);

#define SRC(si, lane, var)                                          \
   struct opnd var;                                                 \
   if (!get_src(x, &inst->Src[si], lane, &var))                     \
      return false;

#define LANE_OP1(NAME, OP)                                                                                        \
   static bool NAME(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)    \
   {                                                                                                              \
      SRC(0, lane, a)                                                                                             \
      emit(x, OP, dst, a, none(), none(), sat);                                                                   \
      return true;                                                                                                \
   }
#define LANE_OP2(NAME, OP)                                                                                        \
   static bool NAME(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)    \
   {                                                                                                              \
      SRC(0, lane, a)                                                                                             \
      SRC(1, lane, b)                                                                                             \
      emit(x, OP, dst, a, b, none(), sat);                                                                        \
      return true;                                                                                                \
   }
#define LANE_OP2_SWAPPED(NAME, OP)                                                                                \
   static bool NAME(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)    \
   {                                                                                                              \
      SRC(0, lane, a)                                                                                             \
      SRC(1, lane, b)                                                                                             \
      emit(x, OP, dst, b, a, none(), sat);                                                                        \
      return true;                                                                                                \
   }
/* Comparisons: 1.0 or 0.0, which is also what the integer masks of FSLT & co. are in this instruction set (see f_and). */
#define LANE_CMP(NAME, OP, SWAP)                                                                                  \
   static bool NAME(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)    \
   {                                                                                                              \
      SRC(0, lane, a)                                                                                             \
      SRC(1, lane, b)                                                                                             \
      emit(x, OP, dst, SWAP ? b : a, SWAP ? a : b, none(), sat);                                                  \
      x->is_bool[dst] = !sat;                                                                                     \
      return true;                                                                                                \
   }
#define LANE_OP3(NAME, OP)                                                                                        \
   static bool NAME(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)    \
   {                                                                                                              \
      SRC(0, lane, a)                                                                                             \
      SRC(1, lane, b)                                                                                             \
      SRC(2, lane, c)                                                                                             \
      emit(x, OP, dst, a, b, c, sat);                                                                             \
      return true;                                                                                                \
   }

/* LOAD from constant buffer 0 with an immediate byte offset: what NIR's load_ubo becomes in nir_to_tgsi for screens (llvmpipe) that
 * lower uniforms to a buffer. Component `lane` of the result is the float at (offset / 4 + lane) of the buffer, that is a uniform. */
static bool
f_load(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   const struct tgsi_full_src_register *b = &inst->Src[0], *o = &inst->Src[1];
   if (b->Register.File != TGSI_FILE_CONSTANT || b->Register.Indirect || b->Register.Index != 0 ||
       (b->Register.Dimension && (b->Dimension.Index < 0 || b->Dimension.Index >= TTR_MAX_CBUFS || b->Dimension.Indirect)))
      return fail(x, "buffer load other than from a constant buffer");
   const uint32_t buf = b->Register.Dimension ? (uint32_t)b->Dimension.Index : 0;
   if (o->Register.File != TGSI_FILE_IMMEDIATE || o->Register.Indirect || o->Register.Index < 0 || (unsigned)o->Register.Index >= x->n_timm)
      return fail(x, "constant load with a run-time offset");
   const unsigned swz4[4] = {o->Register.SwizzleX, o->Register.SwizzleY, o->Register.SwizzleZ, o->Register.SwizzleW};
   const uint32_t bytes = x->timm[o->Register.Index][swz4[lane]];
   if (bytes % 4 || bytes / 4 + lane >= (1u << 24))
      return fail(x, "unaligned constant load");
   const uint32_t ukey = (buf << 24) | (bytes / 4 + lane);
   emit(x, TTR_OP_MOV, dst, uni_op(x, ukey), none(), none(), sat);
   if (!sat) {
      x->uni_src[dst] = (int32_t)ukey;
      x->uni_scope[dst] = -1;
      x->vreg_uni_mask[dst] = 0xFFFFFFFFu;
      x->vreg_uni_shift[dst] = 0u;
   }
   return true;
}

/* A move keeps the comparison-result and uniform-source properties of its source. */
static bool
f_mov(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   int32_t us = -1;
   uint32_t um = 0xFFFFFFFFu;
   uint8_t ush = 0u;
   if (!a.neg && !a.abs && !sat) {
      if (a.kind == K_REG) {
         us = uni_src_now(x, a.id);
         if (us >= 0) {
            um = x->vreg_uni_mask[a.id];
            ush = x->vreg_uni_shift[a.id];
         }
      } else if (a.kind == K_UNI && x->uni[a.id] != HEIGHT_MARK) {
         us = (int32_t)(x->uni[a.id] & ~UNI_UINT_BIT);
         um = x->uni_slot_mask[a.id];
         ush = x->uni_slot_shift[a.id];
      }
   }
   emit(x, TTR_OP_MOV, dst, a, none(), none(), sat);
   if (!a.neg && !a.abs && !sat &&
       ((a.kind == K_REG && bool_now(x, a.id)) || (a.kind == K_IMM && (x->imm[a.id] == 0u || x->imm[a.id] == 0x3f800000u))))
      x->is_bool[dst] = 1;
   x->uni_src[dst] = us;
   x->uni_scope[dst] = -1;
   x->vreg_uni_mask[dst] = um;
   x->vreg_uni_shift[dst] = ush;
   return true;
}

/* Convert an unsigned-integer compare operand (a uint32 uniform or small immediate < 2^24, or a bool result) to exact float. */
static bool
uint_cmp_operand(struct xl *x, struct opnd *o)
{
   if (o->neg || o->abs)
      return false;
   if (o->kind == K_REG) {
      const int32_t us = uni_src_now(x, o->id);
      if (us >= 0) {
         *o = uni_op_ex(x, (uint32_t)us | UNI_UINT_BIT, x->vreg_uni_shift[o->id], x->vreg_uni_mask[o->id]);
         return true;
      }
      return bool_now(x, o->id);
   }
   if (o->kind == K_UNI && x->uni[o->id] != HEIGHT_MARK) {
      *o = uni_op_ex(x, x->uni[o->id] | UNI_UINT_BIT, x->uni_slot_shift[o->id], x->uni_slot_mask[o->id]);
      return true;
   }
   if (o->kind == K_IMM) {
      const uint32_t u = x->imm[o->id];
      if (u < 16777216u) {
         *o = imm_f(x, (float)u);
         return true;
      }
   }
   return false;
}

#define LANE_UCMP(name, op, swap)                                                                           \
   static bool name(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat) \
   {                                                                                                        \
      SRC(0, lane, a)                                                                                       \
      SRC(1, lane, b)                                                                                       \
      if ((op == TTR_OP_SEQ || op == TTR_OP_SNE) && !sat) {                                                 \
         /* Recognize `USEQ/USNE x, 0x7f800000` (+Inf check emitted by GLSL modf lowering). */              \
         if (b.kind == K_IMM && !b.neg && !b.abs && x->imm[b.id] == 0x7f800000u) {                          \
            emit(x, op == TTR_OP_SEQ ? TTR_OP_SLT : TTR_OP_SGE, dst, imm_bits(x, 0x7f7fffffu), a, none(), false); \
            x->is_bool[dst] = 1;                                                                            \
            return true;                                                                                    \
         }                                                                                                  \
         if (a.kind == K_IMM && !a.neg && !a.abs && x->imm[a.id] == 0x7f800000u) {                          \
            emit(x, op == TTR_OP_SEQ ? TTR_OP_SLT : TTR_OP_SGE, dst, imm_bits(x, 0x7f7fffffu), b, none(), false); \
            x->is_bool[dst] = 1;                                                                            \
            return true;                                                                                    \
         }                                                                                                  \
      }                                                                                                     \
      if (!uint_cmp_operand(x, &a) || !uint_cmp_operand(x, &b))                                             \
         return fail(x, "integer comparison on non-uniform operand");                                       \
      emit(x, op, dst, swap ? b : a, swap ? a : b, none(), sat);                                            \
      x->is_bool[dst] = 1;                                                                                  \
      return true;                                                                                          \
   }
LANE_UCMP(f_useq, TTR_OP_SEQ, false)
LANE_UCMP(f_usne, TTR_OP_SNE, false)
LANE_UCMP(f_usge, TTR_OP_SGE, false)
LANE_UCMP(f_uslt, TTR_OP_SLT, false)
LANE_OP1(f_frc, TTR_OP_FRC)
LANE_OP1(f_flr, TTR_OP_FLR)
LANE_OP1(f_ddx, TTR_OP_DDX)
LANE_OP1(f_ddy, TTR_OP_DDY)
LANE_OP2(f_add, TTR_OP_ADD)
LANE_OP2(f_mul, TTR_OP_MUL)
LANE_OP2(f_min, TTR_OP_MIN)
LANE_OP2(f_max, TTR_OP_MAX)
LANE_CMP(f_slt, TTR_OP_SLT, false)
LANE_CMP(f_sge, TTR_OP_SGE, false)
LANE_CMP(f_seq, TTR_OP_SEQ, false)
LANE_CMP(f_sne, TTR_OP_SNE, false)
LANE_CMP(f_sgt, TTR_OP_SLT, true) /* a > b is b < a */
LANE_CMP(f_sle, TTR_OP_SGE, true) /* a <= b is b >= a */
LANE_OP3(f_mad, TTR_OP_MAD)
LANE_OP3(f_cmp, TTR_OP_CMP)
LANE_OP3(f_ucmp, TTR_OP_SEL)

static bool
f_ceil(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   struct opnd na = a;
   na.neg = !na.neg;
   const int t = new_scratch(x);
   emit(x, TTR_OP_FLR, t, na, none(), none(), false); /* floor(-a) */
   struct opnd r = reg(t);
   r.neg = 1;
   emit(x, TTR_OP_MOV, dst, r, none(), none(), sat); /* ceil(a) = -floor(-a) */
   return true;
}

static bool
f_trunc(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   struct opnd aa = a;
   aa.abs = 1;
   aa.neg = 0;
   const int t = new_scratch(x);
   emit(x, TTR_OP_FLR, t, aa, none(), none(), false); /* floor(|a|) */
   struct opnd pos = reg(t), negt = reg(t);
   negt.neg = 1;
   emit(x, TTR_OP_CMP, dst, a, negt, pos, sat); /* a < 0 ? -floor(|a|) : floor(|a|) */
   return true;
}

static bool
f_ssg(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   const int p = new_scratch(x), n = new_scratch(x);
   emit(x, TTR_OP_SLT, p, imm_f(x, 0.0f), a, none(), false); /* a > 0 */
   emit(x, TTR_OP_SLT, n, a, imm_f(x, 0.0f), none(), false); /* a < 0 */
   struct opnd rn = reg(n);
   rn.neg = 1;
   emit(x, TTR_OP_ADD, dst, reg(p), rn, none(), sat);
   return true;
}

static bool
f_lrp(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   SRC(1, lane, b)
   SRC(2, lane, c)
   struct opnd nc = c;
   nc.neg = !nc.neg;
   const int t = new_scratch(x);
   emit(x, TTR_OP_ADD, t, b, nc, none(), false);   /* b - c */
   emit(x, TTR_OP_MAD, dst, a, reg(t), c, sat);    /* a * (b - c) + c */
   return true;
}

static bool
f_div(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   SRC(1, lane, b)
   const int t = new_scratch(x);
   emit(x, TTR_OP_RCP, t, b, none(), none(), false);
   emit(x, TTR_OP_MUL, dst, a, reg(t), none(), sat);
   return true;
}

/* A comparison result as an operand of a bitwise instruction: a register that holds one, or the constants of "true" (all
 * ones) and "false" (zero), which become 1.0 and 0.0. Anything else is an integer the instruction set cannot represent. */
static bool
bool_operand(struct xl *x, struct opnd *o)
{
   if (o->neg || o->abs)
      return false;
   if (o->kind == K_REG)
      return bool_now(x, o->id);
   /* The constants of "false" (0) and "true" (all ones, read as 1.0, see get_src). */
   return o->kind == K_IMM && (x->imm[o->id] == 0u || x->imm[o->id] == 0x3f800000u);
}

/* AND: either the boolean to float conversion (a comparison result AND the bits of 1.0f, which in this instruction set is a move,
 * since comparisons produce 1.0 or 0.0), or the conjunction of two comparison results (a product). */
static bool
extract_uni_src(const struct xl *x, struct opnd o, int32_t *out_key, uint8_t *out_shift, uint32_t *out_mask)
{
   if (o.neg || o.abs)
      return false;
   if (o.kind == K_REG) {
      const int32_t us = uni_src_now(x, o.id);
      if (us < 0)
         return false;
      *out_key = us;
      *out_shift = x->vreg_uni_shift[o.id];
      *out_mask = x->vreg_uni_mask[o.id];
      return true;
   }
   if (o.kind == K_UNI && x->uni[o.id] != HEIGHT_MARK) {
      *out_key = (int32_t)(x->uni[o.id] & ~UNI_UINT_BIT);
      *out_shift = x->uni_slot_shift[o.id];
      *out_mask = x->uni_slot_mask[o.id];
      return true;
   }
   return false;
}

static bool
f_u2f(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   int32_t ukey = -1;
   uint8_t ush = 0;
   uint32_t um = 0xFFFFFFFFu;
   if (extract_uni_src(x, a, &ukey, &ush, &um)) {
      emit(x, TTR_OP_MOV, dst, uni_op_ex(x, (uint32_t)ukey | UNI_UINT_BIT, ush, um), none(), none(), sat);
      return true;
   }
   if (bool_operand(x, &a)) {
      emit(x, TTR_OP_MOV, dst, a, none(), none(), sat);
      return true;
   }
   if (a.kind == K_IMM && !a.neg && !a.abs) {
      emit(x, TTR_OP_MOV, dst, imm_f(x, (float)x->imm[a.id]), none(), none(), sat);
      return true;
   }
   return fail(x, "integer or bitwise operation");
}

static bool
f_and(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   SRC(1, lane, b)
   const bool a_one = a.kind == K_IMM && x->imm[a.id] == 0x3f800000u;
   const bool b_one = b.kind == K_IMM && x->imm[b.id] == 0x3f800000u;
   if (a_one || b_one) {
      emit(x, TTR_OP_MOV, dst, b_one ? a : b, none(), none(), sat);
      return true;
   }
   if (!sat && bool_operand(x, &a) && bool_operand(x, &b)) {
      emit(x, TTR_OP_MUL, dst, a, b, none(), false);
      x->is_bool[dst] = 1;
      return true;
   }
   /* Bitmask of a uint32 uniform by a constant immediate (e.g. push-constant flag extraction `(flags & 3)`). */
   if (!sat) {
      int32_t ukey = -1;
      uint8_t ush = 0;
      uint32_t um = 0xFFFFFFFFu;
      if (b.kind == K_IMM && !b.neg && !b.abs && extract_uni_src(x, a, &ukey, &ush, &um)) {
         const uint32_t nm = um & x->imm[b.id];
         emit(x, TTR_OP_MOV, dst, uni_op_ex(x, (uint32_t)ukey | UNI_UINT_BIT, ush, nm), none(), none(), false);
         x->uni_src[dst] = ukey;
         x->uni_scope[dst] = -1;
         x->vreg_uni_shift[dst] = ush;
         x->vreg_uni_mask[dst] = nm;
         return true;
      }
      if (a.kind == K_IMM && !a.neg && !a.abs && extract_uni_src(x, b, &ukey, &ush, &um)) {
         const uint32_t nm = um & x->imm[a.id];
         emit(x, TTR_OP_MOV, dst, uni_op_ex(x, (uint32_t)ukey | UNI_UINT_BIT, ush, nm), none(), none(), false);
         x->uni_src[dst] = ukey;
         x->uni_scope[dst] = -1;
         x->vreg_uni_shift[dst] = ush;
         x->vreg_uni_mask[dst] = nm;
         return true;
      }
      /* IEEE-754 sign-bit extraction `(x & 0x80000000)` emitted by GLSL modf / copysign lowering. */
      if (b.kind == K_IMM && !b.neg && !b.abs && x->imm[b.id] == 0x80000000u) {
         const int sf = new_scratch(x);
         emit(x, TTR_OP_SLT, sf, a, imm_f(x, 0.0f), none(), false);
         emit(x, TTR_OP_MOV, dst, imm_f(x, 0.0f), none(), none(), false);
         x->sign_flag[dst] = sf;
         return true;
      }
      if (a.kind == K_IMM && !a.neg && !a.abs && x->imm[a.id] == 0x80000000u) {
         const int sf = new_scratch(x);
         emit(x, TTR_OP_SLT, sf, b, imm_f(x, 0.0f), none(), false);
         emit(x, TTR_OP_MOV, dst, imm_f(x, 0.0f), none(), none(), false);
         x->sign_flag[dst] = sf;
         return true;
      }
   }
   return fail(x, "integer or bitwise operation");
}

static bool
f_ushr(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   SRC(1, lane, b)
   int32_t ukey = -1;
   uint8_t ush = 0;
   uint32_t um = 0xFFFFFFFFu;
   if (!sat && b.kind == K_IMM && !b.neg && !b.abs && x->imm[b.id] < 32u &&
       extract_uni_src(x, a, &ukey, &ush, &um) && (unsigned)ush + x->imm[b.id] < 32u) {
      const uint8_t nsh = (uint8_t)(ush + x->imm[b.id]);
      const uint32_t nm = um >> x->imm[b.id];
      emit(x, TTR_OP_MOV, dst, uni_op_ex(x, (uint32_t)ukey | UNI_UINT_BIT, nsh, nm), none(), none(), false);
      x->uni_src[dst] = ukey;
      x->uni_scope[dst] = -1;
      x->vreg_uni_shift[dst] = nsh;
      x->vreg_uni_mask[dst] = nm;
      return true;
   }
   return fail(x, "integer or bitwise operation");
}

static bool
f_or(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   SRC(1, lane, b)
   if (!sat && a.kind == K_REG && !a.neg && !a.abs && x->sign_flag[a.id] >= 0) {
      struct opnd bn = b;
      bn.abs = 1;
      bn.neg = 1;
      emit(x, TTR_OP_SEL, dst, reg(x->sign_flag[a.id]), bn, b, false);
      return true;
   }
   if (!sat && b.kind == K_REG && !b.neg && !b.abs && x->sign_flag[b.id] >= 0) {
      struct opnd an = a;
      an.abs = 1;
      an.neg = 1;
      emit(x, TTR_OP_SEL, dst, reg(x->sign_flag[b.id]), an, a, false);
      return true;
   }
   if (sat || !bool_operand(x, &a) || !bool_operand(x, &b))
      return fail(x, "integer or bitwise operation");
   emit(x, TTR_OP_MAX, dst, a, b, none(), false);
   x->is_bool[dst] = 1;
   return true;
}

static bool
f_xor(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   SRC(1, lane, b)
   if (sat || !bool_operand(x, &a) || !bool_operand(x, &b))
      return fail(x, "integer or bitwise operation");
   emit(x, TTR_OP_SNE, dst, a, b, none(), false);
   x->is_bool[dst] = 1;
   return true;
}

static bool
f_not(struct xl *x, const struct tgsi_full_instruction *inst, unsigned lane, int dst, bool sat)
{
   SRC(0, lane, a)
   if (sat || !bool_operand(x, &a))
      return fail(x, "integer or bitwise operation");
   emit(x, TTR_OP_SEQ, dst, a, imm_f(x, 0.0f), none(), false);   /* NOT: true where the comparison result is 0 */
   x->is_bool[dst] = 1;
   return true;
}

static bool
has_hazard(struct xl *x, const struct tgsi_full_instruction *inst, unsigned mask, const int ids[4])
{
   int written[4], nw = 0;
   for (unsigned lane = 0; lane < 4; lane++) {
      if (!(mask & (1u << lane)))
         continue;
      for (unsigned si = 0; si < inst->Instruction.NumSrcRegs; si++) {
         struct opnd o;
         if (!get_src(x, &inst->Src[si], lane, &o))
            return true;
         if (o.kind != K_REG)
            continue;
         for (int k = 0; k < nw; k++)
            if (written[k] == o.id)
               return true;
      }
      written[nw++] = ids[lane];
   }
   return false;
}

static bool
temp_must_preserve_old(const struct xl *x, int dst)
{
   if (!x->has_liveness || dst < V_TEMP || dst >= V_TEMP + 4 * MAX_TEMPS)
      return true;
   const unsigned bit = (unsigned)(dst - V_TEMP);
   const unsigned w = bit >> 6;
   const uint64_t bm = 1ull << (bit & 63u);
   for (int j = 0; j < x->depth; j++) {
      const int id = x->stack[j].if_id;
      if (id < 0)
         return true;
      if (x->if_live_after[id][w] & bm)
         return true;
      if (!x->stack[j].in_else && (x->if_live_else[id][w] & bm))
         return true;
   }
   return false;
}

static void
store_lane(struct xl *x, int dst, int value)
{
   const int m = cur_mask(x);
   const bool value_bool = x->is_bool[value];
   const int32_t value_uni = uni_src_now(x, value);
   const uint32_t value_um = x->vreg_uni_mask[value];
   const uint8_t value_ush = x->vreg_uni_shift[value];
   const int32_t value_sf = x->sign_flag[value];
   if (m >= 0 && temp_must_preserve_old(x, dst)) {
      const bool old_bool = !x->defined[dst] || bool_now(x, dst);   /* an unwritten register reads as 0 */
      int scope = x->defined[dst] && x->is_bool[dst] ? x->bool_scope[dst] : -1;
      if (!old_bool) {
         scope = m;
         /* Both sides of one IF/ELSE wrote a comparison result: it is one wherever the whole construct is active. */
         const struct ifctx *c = &x->stack[x->depth - 1];
         if (x->is_bool[dst] && c->if_mask >= 0 && x->bool_scope[dst] == c->if_mask)
            scope = c->parent;
      }
      ensure_defined(x, dst);
      emit(x, TTR_OP_SEL, dst, reg(m), reg(value), reg(dst), false);
      if (value_bool) {
         x->is_bool[dst] = 1;
         x->bool_scope[dst] = scope;
      }
      if (value_uni >= 0) {
         x->uni_src[dst] = value_uni;
         x->uni_scope[dst] = m;
         x->vreg_uni_mask[dst] = value_um;
         x->vreg_uni_shift[dst] = value_ush;
      }
      if (value_sf >= 0)
         x->sign_flag[dst] = value_sf;
   } else if (m >= 0) {
      /* Inactive lanes can never read the previous value of this TEMP (proven dead in every enclosing
       * ELSE/post-ENDIF path), so write directly without SEL to avoid extending dead lifetimes. */
      emit(x, TTR_OP_MOV, dst, reg(value), none(), none(), false);
      x->is_bool[dst] = value_bool;
      x->bool_scope[dst] = value_bool ? m : -1;
      x->uni_src[dst] = value_uni;
      x->uni_scope[dst] = value_uni >= 0 ? m : -1;
      x->vreg_uni_mask[dst] = value_um;
      x->vreg_uni_shift[dst] = value_ush;
      x->sign_flag[dst] = value_sf;
   } else {
      emit(x, TTR_OP_MOV, dst, reg(value), none(), none(), false);
      x->is_bool[dst] = value_bool;
      x->uni_src[dst] = value_uni;
      x->uni_scope[dst] = -1;
      x->vreg_uni_mask[dst] = value_um;
      x->vreg_uni_shift[dst] = value_ush;
      x->sign_flag[dst] = value_sf;
   }
}

static bool
tr_lanes(struct xl *x, const struct tgsi_full_instruction *inst, lane_fn fn)
{
   const struct tgsi_full_dst_register *d = &inst->Dst[0];
   const unsigned mask = d->Register.WriteMask;
   int ids[4] = {-1, -1, -1, -1};
   if (!get_dst(x, d, ids))
      return false;
   const bool sat = inst->Instruction.Saturate;
   bool direct = cur_mask(x) < 0;
   if (direct && __builtin_popcount(mask) > 1)
      direct = !has_hazard(x, inst, mask, ids);
   if (x->why)
      return false;
   int tgt[4] = {-1, -1, -1, -1};
   for (unsigned lane = 0; lane < 4; lane++) {
      if (!(mask & (1u << lane)))
         continue;
      tgt[lane] = direct ? ids[lane] : new_scratch(x);
      if (!fn(x, inst, lane, tgt[lane], sat))
         return false;
   }
   if (!direct) {
      for (unsigned lane = 0; lane < 4; lane++)
         if (mask & (1u << lane))
            store_lane(x, ids[lane], tgt[lane]);
   }
   return !x->why;
}

/* ---- Scalar instructions: one result written to every enabled component ------------------------------------------- */

typedef bool (*scalar_fn)(struct xl *x, const struct tgsi_full_instruction *inst, int target, bool sat);

#define SCALAR_OP1(NAME, OP)                                                                       \
   static bool NAME(struct xl *x, const struct tgsi_full_instruction *inst, int target, bool sat) \
   {                                                                                               \
      SRC(0, 0, a)                                                                                 \
      emit(x, OP, target, a, none(), none(), sat);                                                 \
      return true;                                                                                 \
   }
SCALAR_OP1(s_rcp, TTR_OP_RCP)
SCALAR_OP1(s_rsq, TTR_OP_RSQ)
SCALAR_OP1(s_sqrt, TTR_OP_SQRT)
SCALAR_OP1(s_ex2, TTR_OP_EX2)
SCALAR_OP1(s_lg2, TTR_OP_LG2)
SCALAR_OP1(s_sin, TTR_OP_SIN)
SCALAR_OP1(s_cos, TTR_OP_COS)

static bool
s_pow(struct xl *x, const struct tgsi_full_instruction *inst, int target, bool sat)
{
   SRC(0, 0, a)
   SRC(1, 0, b)
   const int l = new_scratch(x), m = new_scratch(x);
   emit(x, TTR_OP_LG2, l, a, none(), none(), false);
   emit(x, TTR_OP_MUL, m, reg(l), b, none(), false);
   emit(x, TTR_OP_EX2, target, reg(m), none(), none(), sat);
   return true;
}

static bool
dot_n(struct xl *x, const struct tgsi_full_instruction *inst, int target, bool sat, unsigned n)
{
   const int acc = new_scratch(x);
   for (unsigned i = 0; i < n; i++) {
      SRC(0, i, a)
      SRC(1, i, b)
      if (i == 0)
         emit(x, n == 1 ? TTR_OP_MUL : TTR_OP_MUL, n == 1 ? target : acc, a, b, none(), n == 1 ? sat : false);
      else if (i + 1 == n)
         emit(x, TTR_OP_MAD, target, a, b, reg(acc), sat);
      else
         emit(x, TTR_OP_MAD, acc, a, b, reg(acc), false);
   }
   return true;
}
static bool s_dp2(struct xl *x, const struct tgsi_full_instruction *inst, int target, bool sat) { return dot_n(x, inst, target, sat, 2); }
static bool s_dp3(struct xl *x, const struct tgsi_full_instruction *inst, int target, bool sat) { return dot_n(x, inst, target, sat, 3); }
static bool s_dp4(struct xl *x, const struct tgsi_full_instruction *inst, int target, bool sat) { return dot_n(x, inst, target, sat, 4); }

static bool
tr_scalar(struct xl *x, const struct tgsi_full_instruction *inst, scalar_fn fn)
{
   const struct tgsi_full_dst_register *d = &inst->Dst[0];
   const unsigned mask = d->Register.WriteMask;
   int ids[4] = {-1, -1, -1, -1};
   if (!get_dst(x, d, ids))
      return false;
   const bool sat = inst->Instruction.Saturate;
   const int m = cur_mask(x);
   int first = -1, count = 0;
   for (int lane = 0; lane < 4; lane++) {
      if (mask & (1u << lane)) {
         if (first < 0)
            first = lane;
         count++;
      }
   }
   if (first < 0)
      return true;
   if (m < 0 && count == 1)
      return fn(x, inst, ids[first], sat) && !x->why;
   const int v = new_scratch(x);
   if (!fn(x, inst, v, sat))
      return false;
   for (int lane = 0; lane < 4; lane++)
      if (mask & (1u << lane))
         store_lane(x, ids[lane], v);
   return !x->why;
}

/* ---- Control flow and kills --------------------------------------------------------------------------------------- */

static bool
tr_if(struct xl *x, const struct tgsi_full_instruction *inst)
{
   if (x->depth >= 16)
      return fail(x, "conditionals nested too deeply");
   SRC(0, 0, c)
   const int m = new_scratch(x);
   emit(x, TTR_OP_SNE, m, c, imm_f(x, 0.0f), none(), false);
   const int parent = cur_mask(x);
   int mk = m;
   if (parent >= 0) {
      mk = new_scratch(x);
      emit(x, TTR_OP_MUL, mk, reg(parent), reg(m), none(), false);
   }
   x->stack[x->depth].mask = mk;
   x->stack[x->depth].cond = m;
   x->stack[x->depth].parent = parent;
   x->stack[x->depth].if_mask = -1;
   x->stack[x->depth].if_id = x->cur_if_id;
   x->stack[x->depth].in_else = false;
   x->depth++;
   return true;
}

static bool
tr_else(struct xl *x)
{
   if (!x->depth)
      return fail(x, "ELSE without IF");
   struct ifctx *c = &x->stack[x->depth - 1];
   const int inv = new_scratch(x);
   emit(x, TTR_OP_SEQ, inv, reg(c->cond), imm_f(x, 0.0f), none(), false);
   int mk = inv;
   if (c->parent >= 0) {
      mk = new_scratch(x);
      emit(x, TTR_OP_MUL, mk, reg(c->parent), reg(inv), none(), false);
   }
   c->if_mask = c->mask;
   c->mask = mk;
   c->in_else = true;
   return true;
}

static void
kill_value(struct xl *x, struct opnd v)
{
   const int m = cur_mask(x);
   x->uses_kill = true;
   if (m >= 0) {
      const int t = new_scratch(x);
      emit(x, TTR_OP_SEL, t, reg(m), v, imm_f(x, 1.0f), false);   /* lanes outside the branch never kill */
      emit(x, TTR_OP_KILL, -1, reg(t), none(), none(), false);
   } else {
      emit(x, TTR_OP_KILL, -1, v, none(), none(), false);
   }
}

static bool
tr_kill_if(struct xl *x, const struct tgsi_full_instruction *inst)
{
   struct opnd prev[4];
   for (unsigned lane = 0; lane < 4; lane++) {
      SRC(0, lane, a)
      bool dup = false;
      for (unsigned k = 0; k < lane; k++)
         dup |= same_opnd(&prev[k], &a);
      prev[lane] = a;
      if (!dup)
         kill_value(x, a);
   }
   return !x->why;
}

/* ---- Instructions ------------------------------------------------------------------------------------------------- */

static bool
translate_inst(struct xl *x, const struct tgsi_full_instruction *inst)
{
   switch (inst->Instruction.Opcode) {
   case TGSI_OPCODE_MOV: return tr_lanes(x, inst, f_mov);
   case TGSI_OPCODE_LOAD: return tr_lanes(x, inst, f_load);
   case TGSI_OPCODE_ADD: return tr_lanes(x, inst, f_add);
   case TGSI_OPCODE_MUL: return tr_lanes(x, inst, f_mul);
   case TGSI_OPCODE_MAD:
   case TGSI_OPCODE_FMA: return tr_lanes(x, inst, f_mad);
   case TGSI_OPCODE_MIN: return tr_lanes(x, inst, f_min);
   case TGSI_OPCODE_MAX: return tr_lanes(x, inst, f_max);
   case TGSI_OPCODE_SLT:
   case TGSI_OPCODE_FSLT: return tr_lanes(x, inst, f_slt);
   case TGSI_OPCODE_SGE:
   case TGSI_OPCODE_FSGE: return tr_lanes(x, inst, f_sge);
   case TGSI_OPCODE_SEQ:
   case TGSI_OPCODE_FSEQ: return tr_lanes(x, inst, f_seq);
   case TGSI_OPCODE_SNE:
   case TGSI_OPCODE_FSNE: return tr_lanes(x, inst, f_sne);
   case TGSI_OPCODE_USEQ: return tr_lanes(x, inst, f_useq);
   case TGSI_OPCODE_USNE: return tr_lanes(x, inst, f_usne);
   case TGSI_OPCODE_USGE: return tr_lanes(x, inst, f_usge);
   case TGSI_OPCODE_USLT: return tr_lanes(x, inst, f_uslt);
   case TGSI_OPCODE_SGT: return tr_lanes(x, inst, f_sgt);
   case TGSI_OPCODE_SLE: return tr_lanes(x, inst, f_sle);
   case TGSI_OPCODE_CMP: return tr_lanes(x, inst, f_cmp);
   case TGSI_OPCODE_UCMP: return tr_lanes(x, inst, f_ucmp);
   case TGSI_OPCODE_FRC: return tr_lanes(x, inst, f_frc);
   case TGSI_OPCODE_FLR: return tr_lanes(x, inst, f_flr);
   case TGSI_OPCODE_CEIL: return tr_lanes(x, inst, f_ceil);
   case TGSI_OPCODE_TRUNC: return tr_lanes(x, inst, f_trunc);
   case TGSI_OPCODE_SSG: return tr_lanes(x, inst, f_ssg);
   case TGSI_OPCODE_LRP: return tr_lanes(x, inst, f_lrp);
   case TGSI_OPCODE_DIV: return tr_lanes(x, inst, f_div);
   case TGSI_OPCODE_U2F:
   case TGSI_OPCODE_I2F: return tr_lanes(x, inst, f_u2f);
   case TGSI_OPCODE_AND: return tr_lanes(x, inst, f_and);
   case TGSI_OPCODE_USHR: return tr_lanes(x, inst, f_ushr);
   case TGSI_OPCODE_OR: return tr_lanes(x, inst, f_or);
   case TGSI_OPCODE_XOR: return tr_lanes(x, inst, f_xor);
   case TGSI_OPCODE_NOT: return tr_lanes(x, inst, f_not);
   case TGSI_OPCODE_RCP: return tr_scalar(x, inst, s_rcp);
   case TGSI_OPCODE_RSQ: return tr_scalar(x, inst, s_rsq);
   case TGSI_OPCODE_SQRT: return tr_scalar(x, inst, s_sqrt);
   case TGSI_OPCODE_EX2: return tr_scalar(x, inst, s_ex2);
   case TGSI_OPCODE_LG2: return tr_scalar(x, inst, s_lg2);
   case TGSI_OPCODE_SIN: return tr_scalar(x, inst, s_sin);
   case TGSI_OPCODE_COS: return tr_scalar(x, inst, s_cos);
   case TGSI_OPCODE_POW: return tr_scalar(x, inst, s_pow);
   case TGSI_OPCODE_DP2: return tr_scalar(x, inst, s_dp2);
   case TGSI_OPCODE_DP3: return tr_scalar(x, inst, s_dp3);
   case TGSI_OPCODE_DP4: return tr_scalar(x, inst, s_dp4);
   case TGSI_OPCODE_IF:
   case TGSI_OPCODE_UIF: return tr_if(x, inst);
   case TGSI_OPCODE_ELSE: return tr_else(x);
   case TGSI_OPCODE_ENDIF:
      if (!x->depth)
         return fail(x, "ENDIF without IF");
      x->depth--;
      return true;
   case TGSI_OPCODE_KILL_IF: return tr_kill_if(x, inst);
   case TGSI_OPCODE_KILL:
   case TGSI_OPCODE_DEMOTE:   /* discard as llvmpipe's NIR writes it: the pixel stays a helper only for derivatives, which the rasterizer has none of */
      kill_value(x, imm_f(x, -1.0f));
      return !x->why;
   case TGSI_OPCODE_NOP:
   case TGSI_OPCODE_END: return true;
   case TGSI_OPCODE_BGNLOOP:
   case TGSI_OPCODE_ENDLOOP:
   case TGSI_OPCODE_BRK:
   case TGSI_OPCODE_CONT: return fail(x, "loop that was not unrolled");
   case TGSI_OPCODE_CAL:
   case TGSI_OPCODE_RET:
   case TGSI_OPCODE_BGNSUB:
   case TGSI_OPCODE_ENDSUB: return fail(x, "subroutine");
   case TGSI_OPCODE_TEX:
   case TGSI_OPCODE_TXB:
   case TGSI_OPCODE_TXL:
   case TGSI_OPCODE_SAMPLE:
   case TGSI_OPCODE_SAMPLE_B:
   case TGSI_OPCODE_SAMPLE_L:
   case TGSI_OPCODE_SAMPLE_C: {
      const bool is_sample = inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE ||
                             inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE_B ||
                             inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE_L ||
                             inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE_C;
      const bool is_shadow = inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE_C ||
                             (!is_sample && inst->Texture.Texture == TGSI_TEXTURE_SHADOW2D);
      if (inst->Texture.NumOffsets != 0)
         return fail(x, "texture offset");
      unsigned sv_idx = 0, samp_idx = 0;
      const struct tgsi_full_src_register *swz_src = NULL;
      if (is_sample) {
         if (inst->Instruction.NumSrcRegs < 3 ||
             inst->Src[1].Register.File != TGSI_FILE_SAMPLER_VIEW || inst->Src[1].Register.Indirect ||
             inst->Src[2].Register.File != TGSI_FILE_SAMPLER || inst->Src[2].Register.Indirect)
            return fail(x, "unsupported SAMPLE operands");
         sv_idx = (unsigned)inst->Src[1].Register.Index;
         samp_idx = (unsigned)inst->Src[2].Register.Index;
         if (sv_idx >= 32 || (x->sview_target[sv_idx] != TGSI_TEXTURE_2D && x->sview_target[sv_idx] != TGSI_TEXTURE_SHADOW2D))
            return fail(x, "non-2D texture sampling");
         swz_src = &inst->Src[1];
      } else {
         if (inst->Texture.Texture != TGSI_TEXTURE_2D && inst->Texture.Texture != TGSI_TEXTURE_SHADOW2D)
            return fail(x, "non-2D texture sampling");
         if (inst->Instruction.NumSrcRegs < 2 ||
             inst->Src[1].Register.File != TGSI_FILE_SAMPLER || inst->Src[1].Register.Indirect)
            return fail(x, "unsupported TEX sampler operand");
         sv_idx = samp_idx = (unsigned)inst->Src[1].Register.Index;
         swz_src = &inst->Src[1];
      }
      int slot = -1;
      for (unsigned k = 0; k < x->n_samplers; k++) {
         if (x->sview_unit[k] == sv_idx && x->sampler_unit[k] == samp_idx) {
            slot = (int)k;
            break;
         }
      }
      if (slot < 0) {
         if (x->n_samplers >= TTR_MAX_TEXTURES)
            return fail(x, "too many textures in shader");
         slot = (int)x->n_samplers++;
         x->sview_unit[slot] = (uint8_t)sv_idx;
         x->sampler_unit[slot] = (uint8_t)samp_idx;
      }
      const struct tgsi_full_dst_register *d = &inst->Dst[0];
      const unsigned mask = d->Register.WriteMask;
      int ids[4] = {-1, -1, -1, -1};
      if (!get_dst(x, d, ids))
         return false;
      SRC(0, 0, u)
      SRC(0, 1, v)
      uint8_t tflags = inst->Instruction.Saturate ? (uint8_t)TTR_FLAG_SAT : 0u;
      struct opnd lod_op = none();
      if (is_shadow) {
         if (inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE_C) {
            if (inst->Instruction.NumSrcRegs < 4)
               return fail(x, "SAMPLE_C missing comparator operand");
            SRC(3, 0, cmp_val)
            lod_op = cmp_val;
         } else {
            if (inst->Instruction.Opcode != TGSI_OPCODE_TEX)
               return fail(x, "unsupported shadow texture op");
            SRC(0, 2, cmp_val)
            lod_op = cmp_val;
         }
         tflags |= (uint8_t)TTR_FLAG_TEX_SHADOW;
      } else if (inst->Instruction.Opcode == TGSI_OPCODE_TXL) {
         tflags |= (uint8_t)TTR_FLAG_TEX_LOD;
         SRC(0, 3, lod_val)
         lod_op = lod_val;
      } else if (inst->Instruction.Opcode == TGSI_OPCODE_TXB) {
         tflags |= (uint8_t)TTR_FLAG_TEX_BIAS;
         SRC(0, 3, bias_val)
         lod_op = bias_val;
      } else if (inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE_L) {
         if (inst->Instruction.NumSrcRegs < 4)
            return fail(x, "SAMPLE_L missing lod operand");
         tflags |= (uint8_t)TTR_FLAG_TEX_LOD;
         SRC(3, 0, lod_val)
         lod_op = lod_val;
      } else if (inst->Instruction.Opcode == TGSI_OPCODE_SAMPLE_B) {
         if (inst->Instruction.NumSrcRegs < 4)
            return fail(x, "SAMPLE_B missing bias operand");
         tflags |= (uint8_t)TTR_FLAG_TEX_BIAS;
         SRC(3, 0, bias_val)
         lod_op = bias_val;
      }
      emit_ex(x, TTR_OP_TEX, V_TEX, u, v, raw_u32(slot), lod_op, tflags);
      for (int c = 0; c < 4; c++) {
         x->defined[V_TEX + c] = 1;
         x->is_bool[V_TEX + c] = 0;
         x->bool_scope[V_TEX + c] = -1;
      }
      const unsigned swz[4] = {swz_src->Register.SwizzleX, swz_src->Register.SwizzleY,
                               swz_src->Register.SwizzleZ, swz_src->Register.SwizzleW};
      for (unsigned lane = 0; lane < 4; lane++) {
         if (!(mask & (1u << lane)))
            continue;
         store_lane(x, ids[lane], V_TEX + (int)(swz[lane] & 3u));
      }
      return !x->why;
   }
   case TGSI_OPCODE_TXP:
   case TGSI_OPCODE_TXD:
   case TGSI_OPCODE_TXF:
   case TGSI_OPCODE_TXQ:
   case TGSI_OPCODE_SAMPLE_D: return fail(x, "texture sampling");
   case TGSI_OPCODE_DDX:
   case TGSI_OPCODE_DDX_FINE: return tr_lanes(x, inst, f_ddx);
   case TGSI_OPCODE_DDY:
   case TGSI_OPCODE_DDY_FINE: return tr_lanes(x, inst, f_ddy);
   default: {
      static __thread char msg[64];
      snprintf(msg, sizeof msg, "TGSI opcode %s without a translation", tgsi_get_opcode_name(inst->Instruction.Opcode));
      return fail(x, msg);
   }
   }
}

/* ---- Register allocation and emission ------------------------------------------------------------------------------ */

static bool
is_out(int id)
{
   return id >= V_OUT && id < V_OUT + 4;
}

static bool
is_tex(int id)
{
   return id >= V_TEX && id < V_TEX + 4;
}

static struct opnd
compose_opnd(struct opnd inner, struct opnd outer)
{
   /* Hardware evaluates abs before neg: |-(|x|)| = |x|, -(|x|) = -|x|, -(-x) = x. */
   if (outer.abs) {
      inner.abs = 1;
      inner.neg = outer.neg;
   } else {
      inner.neg ^= outer.neg;
   }
   return inner;
}

static int
compute_sched_pressure(const struct vi *v, unsigned N, unsigned next_ssa, unsigned n_in, bool fc_used,
                       int *first_def, int *last_use)
{
   for (unsigned r = 0; r < next_ssa; r++) {
      first_def[r] = INT_MAX;
      last_use[r] = -1;
   }
   for (unsigned k = 0; k < n_in; k++) first_def[V_IN + k] = -1;
   if (fc_used)
      for (int c = 0; c < 4; c++) first_def[V_FC + c] = -1;
   int first_out_n = (int)N;
   for (unsigned n = 0; n < N; n++) {
      const struct vi *i = &v[n];
      const struct opnd ops[4] = {i->s[0], i->s[1], i->s[2], i->s3};
      for (int k = 0; k < 4; k++) {
         if (ops[k].kind == K_REG) {
            const int id = ops[k].id;
            if (is_out(id) && (int)n < first_out_n) first_out_n = (int)n;
            if ((unsigned)id < next_ssa && last_use[id] < (int)n) last_use[id] = (int)n;
         }
      }
      if (i->op == TTR_OP_TEX) {
         for (int c = 0; c < 4; c++) {
            const unsigned id = (unsigned)(i->dst + c);
            if (id < next_ssa) {
               if (first_def[id] == INT_MAX) first_def[id] = (int)n;
               if (last_use[id] < (int)n) last_use[id] = (int)n;
            }
         }
      } else if (i->dst >= 0) {
         if (is_out(i->dst) && (int)n < first_out_n) first_out_n = (int)n;
         if ((unsigned)i->dst < next_ssa) {
            if (first_def[i->dst] == INT_MAX) first_def[i->dst] = (int)n;
            if (last_use[i->dst] < (int)n) last_use[i->dst] = (int)n;
         }
      }
   }
   /* O(N) sweep using delta events: exact peak simultaneous live registers (including V_OUT once opened). */
   int *ev = CALLOC(N + 2u, sizeof(int));
   if (!ev) return INT_MAX;
   int cur = 0;
   for (unsigned r = 0; r < next_ssa; r++) {
      if (is_out((int)r) || first_def[r] == INT_MAX || last_use[r] < 0)
         continue;
      if (first_def[r] < 0) {
         cur++;
         if (last_use[r] < (int)N) ev[last_use[r]]--;
      } else if (first_def[r] < last_use[r]) {
         ev[first_def[r]]++;
         if (last_use[r] < (int)N) ev[last_use[r]]--;
      }
   }
   int peak = cur;
   for (unsigned n = 0; n < N; n++) {
      cur += ev[n];
      const int eff = cur + ((int)n >= first_out_n ? 4 : 0);
      if (eff > peak) peak = eff;
   }
   FREE(ev);
   return peak;
}

static void
su_dfs_emit(int u, const struct vi *orig, const int (*preds)[5], const uint8_t *n_preds,
            const int *su, uint8_t *vis, struct vi *out, unsigned *io_step, bool heavy_first)
{
   if (vis[u]) return;
   vis[u] = 1;
   int pl[5];
   const unsigned np = n_preds[u];
   for (unsigned j = 0; j < np; j++) pl[j] = preds[u][j];
   for (unsigned a = 0; a < np; a++) {
      for (unsigned b = a + 1u; b < np; b++) {
         const bool swap = heavy_first ? (su[pl[b]] > su[pl[a]]) : (su[pl[b]] < su[pl[a]]);
         if (swap) { int tmp = pl[a]; pl[a] = pl[b]; pl[b] = tmp; }
      }
   }
   for (unsigned j = 0; j < np; j++)
      su_dfs_emit(pl[j], orig, preds, n_preds, su, vis, out, io_step, heavy_first);
   out[(*io_step)++] = orig[u];
}

static struct ttr_prog *
finish(struct xl *x, const char **why)
{
   /* Colour components the shader never wrote are 0. */
   for (int c = 0; c < 4; c++) {
      if (!x->out_written[c] && !x->defined[V_OUT + c])
         emit(x, TTR_OP_MOV, V_OUT + c, imm_f(x, 0.0f), none(), none(), false);
   }
   if (x->why) {
      *why = x->why;
      return NULL;
   }
   if (x->n == 0) {
      *why = "program length";
      return NULL;
   }

   /* Straight-line SSA renaming + copy/constant/modifier propagation + dead-code elimination:
    * splits reused TGSI TEMP and TEX lifetimes into disjoint SSA intervals and folds MOV/NEG/ABS
    * constants and registers directly into consumers so complex PBR shaders fit in 61 registers. */
   const unsigned max_ssa = MAX_VREGS + 4u * x->n + 8u;
   int *cur_ssa = MALLOC(MAX_VREGS * sizeof(int));
   struct opnd *copy_of = MALLOC(max_ssa * sizeof(struct opnd));
   uint8_t *live = CALLOC(max_ssa, 1);
   if (!cur_ssa || !copy_of || !live) {
      FREE(cur_ssa);
      FREE(copy_of);
      FREE(live);
      *why = "out of memory";
      return NULL;
   }
   for (int r = 0; r < MAX_VREGS; r++) cur_ssa[r] = r;
   for (unsigned r = 0; r < max_ssa; r++) copy_of[r] = none();
   unsigned next_ssa = MAX_VREGS;
   for (unsigned n = 0; n < x->n; n++) {
      struct vi *i = &x->v[n];
      for (int s = 0; s < 3; s++) {
         if (i->s[s].kind == K_REG)
            i->s[s].id = cur_ssa[i->s[s].id];
      }
      if (i->s3.kind == K_REG)
         i->s3.id = cur_ssa[i->s3.id];
      /* Follow copy/constant/modifier chains for each source operand. */
      for (int s = 0; s < 3; s++) {
         if (i->s[s].kind == K_REG && copy_of[i->s[s].id].kind != K_NONE)
            i->s[s] = compose_opnd(copy_of[i->s[s].id], i->s[s]);
      }
      if (i->s3.kind == K_REG && copy_of[i->s3.id].kind != K_NONE)
         i->s3 = compose_opnd(copy_of[i->s3.id], i->s3);
      if (i->op == TTR_OP_TEX) {
         const int tbase = (int)next_ssa;
         next_ssa += 4u;
         i->dst = tbase;
         for (int c = 0; c < 4; c++)
            cur_ssa[V_TEX + c] = tbase + c;
      } else if (i->dst >= 0 && !is_out(i->dst) && !is_tex(i->dst)) {
         const int old_d = i->dst;
         const int nid = (int)(next_ssa++);
         i->dst = nid;
         cur_ssa[old_d] = nid;
         if (i->op == TTR_OP_MOV && i->flags == 0u &&
             (i->s[0].kind == K_IMM || i->s[0].kind == K_UNI ||
              (i->s[0].kind == K_REG && !is_out(i->s[0].id)))) {
            copy_of[nid] = i->s[0];
         }
      }
   }
   /* Backward DCE: keep KILL, writes to V_OUT, and any instruction producing a live SSA vreg. */
   for (int n = (int)x->n - 1; n >= 0; n--) {
      const struct vi *i = &x->v[n];
      bool keep;
      if (i->op == TTR_OP_TEX) {
         keep = live[i->dst + 0] || live[i->dst + 1] || live[i->dst + 2] || live[i->dst + 3];
      } else {
         keep = (i->op == TTR_OP_KILL) || (i->dst >= 0 && (is_out(i->dst) || live[i->dst]));
      }
      if (!keep) {
         x->v[n].op = TTR_OP_NOP;
         continue;
      }
      for (int s = 0; s < 3; s++)
         if (i->s[s].kind == K_REG) live[i->s[s].id] = 1;
      if (i->s3.kind == K_REG) live[i->s3.id] = 1;
   }
   unsigned wn = 0;
   for (unsigned n = 0; n < x->n; n++) {
      if (x->v[n].op != TTR_OP_NOP)
         x->v[wn++] = x->v[n];
   }
   x->n = wn;
   FREE(cur_ssa);
   FREE(copy_of);
   FREE(live);

   /* Single-use MUL + ADD -> MAD fusion on straight-line SSA: cuts instruction count ~25-35%
    * (rescuing complex UE5 PBR shaders over TTR_MAX_INSTRUCTIONS and boosting SFPU throughput). */
   {
      int *def_of = MALLOC(next_ssa * sizeof(int));
      unsigned *use_cnt = CALLOC(next_ssa, sizeof(unsigned));
      if (def_of && use_cnt) {
         for (unsigned r = 0; r < next_ssa; r++) def_of[r] = -1;
         for (unsigned n = 0; n < x->n; n++) {
            const struct vi *i = &x->v[n];
            for (int s = 0; s < 3; s++)
               if (i->s[s].kind == K_REG && (unsigned)i->s[s].id < next_ssa)
                  use_cnt[i->s[s].id]++;
            if (i->s3.kind == K_REG && (unsigned)i->s3.id < next_ssa)
               use_cnt[i->s3.id]++;
            if (i->op != TTR_OP_TEX && i->dst >= 0 && !is_out(i->dst) && (unsigned)i->dst < next_ssa)
               def_of[i->dst] = (int)n;
         }
         bool fused_any = false;
         for (unsigned n = 0; n < x->n; n++) {
            struct vi *i = &x->v[n];
            if (i->op != TTR_OP_ADD)
               continue;
            for (int k = 0; k < 2; k++) {
               const struct opnd t_op = i->s[k];
               const struct opnd other = i->s[1 - k];
               if (t_op.kind != K_REG || t_op.abs || is_out(t_op.id) || (unsigned)t_op.id >= next_ssa)
                  continue;
               if (other.kind == K_REG && other.id == t_op.id)
                  continue;
               const int m = def_of[t_op.id];
               if (m < 0 || use_cnt[t_op.id] != 1u)
                  continue;
               const struct vi *mi = &x->v[m];
               if (mi->op != TTR_OP_MUL || mi->flags != 0u)
                  continue;
               struct opnd ma = mi->s[0];
               struct opnd mb = mi->s[1];
               if (t_op.neg)
                  ma.neg ^= 1u;
               i->op = TTR_OP_MAD;
               i->s[0] = ma;
               i->s[1] = mb;
               i->s[2] = other;
               x->v[m].op = TTR_OP_NOP;
               use_cnt[t_op.id] = 0u;
               fused_any = true;
               break;
            }
         }
         if (fused_any) {
            unsigned fn = 0;
            for (unsigned n = 0; n < x->n; n++)
               if (x->v[n].op != TTR_OP_NOP)
                  x->v[fn++] = x->v[n];
            x->n = fn;
         }
      }
      FREE(def_of);
      FREE(use_cnt);
   }

   if (x->n == 0 || x->n > TTR_MAX_INSTRUCTIONS) {
      *why = "program length";
      return NULL;
   }
   if (x->n_imm + x->n_uni > TTR_MAX_CONSTS) {
      *why = "too many constants";
      return NULL;
   }

   /* Multi-strategy min-register-pressure SSA DAG scheduler:
    * Evaluates (0) original order, (1) Sethi-Ullman Post-Order DFS (heaviest subtree first, V_OUT deferred),
    * (2) Sethi-Ullman Post-Order DFS (lightest first), and (3) Strict-Active-DFS forward min-pressure
    * (never jumps to unrelated cold leaves while an active subtree is open), and keeps the schedule with
    * the LOWEST exact peak live register pressure! Guaranteed <= original pressure on every shader. */
   if (x->n > 8u) {
      const unsigned N = x->n;
      int *def_of = MALLOC(next_ssa * sizeof(int));
      int *uses_init = CALLOC(next_ssa, sizeof(int));
      int *uses_left = MALLOC(next_ssa * sizeof(int));
      int *def_step = MALLOC(next_ssa * sizeof(int));
      int *tmp_fd = MALLOC(next_ssa * sizeof(int));
      int *tmp_lu = MALLOC(next_ssa * sizeof(int));
      int (*preds)[5] = MALLOC(N * sizeof(*preds));
      uint8_t *n_preds = CALLOC(N, sizeof(uint8_t));
      int (*usrc)[4] = MALLOC(N * sizeof(*usrc));
      uint8_t *n_usrc = CALLOC(N, sizeof(uint8_t));
      int *in_deg = CALLOC(N, sizeof(int));
      int *out_deg = CALLOC(N, sizeof(int));
      int *out_off = MALLOC((N + 1u) * sizeof(int));
      int *su = MALLOC(N * sizeof(int));
      uint8_t *vis = MALLOC(N * sizeof(uint8_t));
      int *ready = MALLOC(N * sizeof(int));
      struct vi *cand = MALLOC(N * sizeof(struct vi));
      struct vi *best_sched = MALLOC(N * sizeof(struct vi));
      if (def_of && uses_init && uses_left && def_step && tmp_fd && tmp_lu &&
          preds && n_preds && usrc && n_usrc && in_deg && out_deg && out_off &&
          su && vis && ready && cand && best_sched) {
         memcpy(best_sched, x->v, N * sizeof(struct vi));
         int best_peak = compute_sched_pressure(x->v, N, next_ssa, x->n_in, x->fc_used, tmp_fd, tmp_lu);

         for (unsigned r = 0; r < next_ssa; r++) def_of[r] = -1;
         int last_out_acc[4] = {-1, -1, -1, -1};
         int last_kill = -1;
         unsigned total_edges = 0u;
         for (unsigned n = 0; n < N; n++) {
            const struct vi *i = &x->v[n];
            int pl[5];
            unsigned np = 0u;
            int ul[4];
            unsigned nu = 0u;
            const struct opnd ops[4] = {i->s[0], i->s[1], i->s[2], i->s3};
            for (int k = 0; k < 4; k++) {
               if (ops[k].kind != K_REG)
                  continue;
               const int r = ops[k].id;
               int pr = -1;
               if (is_out(r)) {
                  pr = last_out_acc[r - V_OUT];
                  last_out_acc[r - V_OUT] = (int)n;
               } else if ((unsigned)r < next_ssa) {
                  pr = def_of[r];
                  bool dup_u = false;
                  for (unsigned j = 0; j < nu; j++)
                     if (ul[j] == r) { dup_u = true; break; }
                  if (!dup_u) {
                     ul[nu++] = r;
                     uses_init[r]++;
                  }
               }
               if (pr >= 0 && pr < (int)n) {
                  bool dup_p = false;
                  for (unsigned j = 0; j < np; j++)
                     if (pl[j] == pr) { dup_p = true; break; }
                  if (!dup_p && np < 5u)
                     pl[np++] = pr;
               }
            }
            if (i->dst >= 0 && is_out(i->dst)) {
               const int c = i->dst - V_OUT;
               const int pr = last_out_acc[c];
               if (pr >= 0 && pr < (int)n) {
                  bool dup_p = false;
                  for (unsigned j = 0; j < np; j++)
                     if (pl[j] == pr) { dup_p = true; break; }
                  if (!dup_p && np < 5u)
                     pl[np++] = pr;
               }
               last_out_acc[c] = (int)n;
            }
            if (i->op == TTR_OP_KILL) {
               if (last_kill >= 0 && last_kill < (int)n) {
                  bool dup_p = false;
                  for (unsigned j = 0; j < np; j++)
                     if (pl[j] == last_kill) { dup_p = true; break; }
                  if (!dup_p && np < 5u)
                     pl[np++] = last_kill;
               }
               last_kill = (int)n;
            }
            n_preds[n] = (uint8_t)np;
            in_deg[n] = (int)np;
            for (unsigned j = 0; j < np; j++) {
               preds[n][j] = pl[j];
               out_deg[pl[j]]++;
            }
            total_edges += np;
            n_usrc[n] = (uint8_t)nu;
            for (unsigned j = 0; j < nu; j++)
               usrc[n][j] = ul[j];
            if (i->op == TTR_OP_TEX) {
               for (int c = 0; c < 4; c++)
                  if ((unsigned)(i->dst + c) < next_ssa)
                     def_of[i->dst + c] = (int)n;
            } else if (i->dst >= 0 && !is_out(i->dst) && (unsigned)i->dst < next_ssa) {
               def_of[i->dst] = (int)n;
            }
            /* Bottom-up Sethi-Ullman register demand su[n]. */
            int svals[5];
            for (unsigned j = 0; j < np; j++) svals[j] = su[pl[j]];
            for (unsigned a = 0; a < np; a++)
               for (unsigned b = a + 1u; b < np; b++)
                  if (svals[b] > svals[a]) { int t = svals[a]; svals[a] = svals[b]; svals[b] = t; }
            int sval = 1;
            for (unsigned j = 0; j < np; j++)
               if (svals[j] + (int)j > sval) sval = svals[j] + (int)j;
            if (i->op == TTR_OP_TEX && sval < 4) sval = 4;
            su[n] = sval;
         }

         /* Candidate 1 & 2: Sethi-Ullman Post-Order DFS (heavy-first & light-first), deferring V_OUT writes to the end. */
         for (int mode = 0; mode < 2; mode++) {
            const bool heavy_first = (mode == 0);
            memset(vis, 0, N);
            unsigned step = 0u;
            /* Emit non-V_OUT roots (e.g. KILL) first. */
            for (unsigned n = 0; n < N; n++) {
               if (out_deg[n] == 0 && !(x->v[n].dst >= 0 && is_out(x->v[n].dst)))
                  su_dfs_emit((int)n, x->v, (const int (*)[5])preds, n_preds, su, vis, cand, &step, heavy_first);
            }
            /* Emit all predecessors of V_OUT writes in sorted su order BEFORE emitting the V_OUT writes themselves! */
            int out_roots[16];
            unsigned n_or = 0u;
            for (unsigned n = 0; n < N; n++) {
               if (x->v[n].dst >= 0 && is_out(x->v[n].dst)) {
                  if (n_or < 16u) out_roots[n_or++] = (int)n;
                  /* Sort predecessors of this V_OUT write by su */
                  int pl[5];
                  const unsigned np = n_preds[n];
                  for (unsigned j = 0; j < np; j++) pl[j] = preds[n][j];
                  for (unsigned a = 0; a < np; a++)
                     for (unsigned b = a + 1u; b < np; b++) {
                        const bool sw = heavy_first ? (su[pl[b]] > su[pl[a]]) : (su[pl[b]] < su[pl[a]]);
                        if (sw) { int tmp = pl[a]; pl[a] = pl[b]; pl[b] = tmp; }
                     }
                  for (unsigned j = 0; j < np; j++) {
                     const int p = pl[j];
                     if (!(x->v[p].dst >= 0 && is_out(x->v[p].dst)))
                        su_dfs_emit(p, x->v, (const int (*)[5])preds, n_preds, su, vis, cand, &step, heavy_first);
                  }
               }
            }
            for (unsigned k = 0; k < n_or; k++)
               su_dfs_emit(out_roots[k], x->v, (const int (*)[5])preds, n_preds, su, vis, cand, &step, heavy_first);
            for (unsigned n = 0; n < N; n++)
               if (!vis[n])
                  su_dfs_emit((int)n, x->v, (const int (*)[5])preds, n_preds, su, vis, cand, &step, heavy_first);
            if (step == N) {
               const int pk = compute_sched_pressure(cand, N, next_ssa, x->n_in, x->fc_used, tmp_fd, tmp_lu);
               if (pk < best_peak) {
                  best_peak = pk;
                  memcpy(best_sched, cand, N * sizeof(struct vi));
               }
            }
         }

         /* Candidate 3: Strict-Active-DFS Forward Min-Pressure Scheduler (drains delta < 0 first, then stays
          * inside already-active non-input subtrees LIFO without jumping to unrelated cold leaves). */
         int *out_adj = total_edges > 0u ? MALLOC(total_edges * sizeof(int)) : NULL;
         int *out_cur = MALLOC(N * sizeof(int));
         if ((total_edges == 0u || out_adj) && out_cur) {
            out_off[0] = 0;
            for (unsigned n = 0; n < N; n++) {
               out_cur[n] = out_off[n];
               out_off[n + 1u] = out_off[n] + out_deg[n];
            }
            for (unsigned n = 0; n < N; n++)
               for (unsigned j = 0; j < n_preds[n]; j++)
                  out_adj[out_cur[preds[n][j]]++] = (int)n;
            memcpy(uses_left, uses_init, next_ssa * sizeof(int));
            for (unsigned r = 0; r < next_ssa; r++) def_step[r] = -1;
            unsigned n_ready = 0u;
            for (unsigned n = 0; n < N; n++)
               if (in_deg[n] == 0)
                  ready[n_ready++] = (int)n;

            unsigned step = 0u;
            while (n_ready > 0u && step < N) {
               unsigned best_ri = 0u;
               int best_tier = INT_MAX, best_delta = INT_MAX, best_neg_def = INT_MAX, best_su = INT_MAX, best_u = INT_MAX;
               for (unsigned ri = 0u; ri < n_ready; ri++) {
                  const int u = ready[ri];
                  const struct vi *iu = &x->v[u];
                  const bool is_kill = (iu->op == TTR_OP_KILL);
                  const bool is_out_w = (iu->dst >= 0 && is_out(iu->dst));
                  int freed = 0, max_def = -2;
                  const unsigned nu = n_usrc[u];
                  for (unsigned j = 0; j < nu; j++) {
                     const int r = usrc[u][j];
                     if (uses_left[r] == 1) freed++;
                     if (def_step[r] > max_def) max_def = def_step[r];
                  }
                  int created = 0;
                  if (!is_kill && !is_out_w) {
                     if (iu->op == TTR_OP_TEX) {
                        for (int c = 0; c < 4; c++)
                           if ((unsigned)(iu->dst + c) < next_ssa && uses_left[iu->dst + c] > 0)
                              created++;
                        if (created < 1) created = 1;
                     } else {
                        created = 1;
                     }
                  }
                  const int delta = created - freed;
                  /* Tiers:
                   *  0: KILL
                   *  1: strictly shrinks live regs (delta < 0)
                   *  2: advances an active non-input subtree without growing live regs (max_def >= 0 && delta == 0)
                   *  3: advances an active non-input subtree (max_def >= 0 && delta > 0) — strict LIFO DFS!
                   *  4: starts a new cold leaf (max_def < 0) — only when no active subtree op is ready!
                   *  5: V_OUT writes (always deferred to the very end) */
                  int tier;
                  if (is_kill) tier = 0;
                  else if (is_out_w) tier = 5;
                  else if (delta < 0) tier = 1;
                  else if (max_def >= 0 && delta == 0) tier = 2;
                  else if (max_def >= 0) tier = 3;
                  else tier = 4;
                  const int neg_def = -max_def;
                  const int neg_su = -su[u];
                  bool better = false;
                  if (tier != best_tier) better = (tier < best_tier);
                  else if (tier <= 2 && delta != best_delta) better = (delta < best_delta);
                  else if (neg_def != best_neg_def) better = (neg_def < best_neg_def);
                  else if (neg_su != best_su) better = (neg_su < best_su);
                  else better = (u < best_u);
                  if (better) {
                     best_ri = ri;
                     best_tier = tier;
                     best_delta = delta;
                     best_neg_def = neg_def;
                     best_su = neg_su;
                     best_u = u;
                  }
               }
               const int u = ready[best_ri];
               ready[best_ri] = ready[--n_ready];
               cand[step] = x->v[u];
               const unsigned nu = n_usrc[u];
               for (unsigned j = 0; j < nu; j++)
                  uses_left[usrc[u][j]]--;
               if (x->v[u].op == TTR_OP_TEX) {
                  for (int c = 0; c < 4; c++)
                     if ((unsigned)(x->v[u].dst + c) < next_ssa)
                        def_step[x->v[u].dst + c] = (int)step;
               } else if (x->v[u].dst >= 0 && !is_out(x->v[u].dst) && (unsigned)x->v[u].dst < next_ssa) {
                  def_step[x->v[u].dst] = (int)step;
               }
               for (int e = out_off[u]; e < out_off[u + 1]; e++) {
                  const int succ = out_adj[e];
                  if (--in_deg[succ] == 0)
                     ready[n_ready++] = succ;
               }
               step++;
            }
            if (step == N) {
               const int pk = compute_sched_pressure(cand, N, next_ssa, x->n_in, x->fc_used, tmp_fd, tmp_lu);
               if (pk < best_peak) {
                  best_peak = pk;
                  memcpy(best_sched, cand, N * sizeof(struct vi));
               }
            }
         }
         FREE(out_adj);
         FREE(out_cur);
         memcpy(x->v, best_sched, N * sizeof(struct vi));
      }
      FREE(def_of);
      FREE(uses_init);
      FREE(uses_left);
      FREE(def_step);
      FREE(tmp_fd);
      FREE(tmp_lu);
      FREE(preds);
      FREE(n_preds);
      FREE(usrc);
      FREE(n_usrc);
      FREE(in_deg);
      FREE(out_deg);
      FREE(out_off);
      FREE(su);
      FREE(vis);
      FREE(ready);
      FREE(cand);
      FREE(best_sched);
   }

   /* Live ranges over SSA vregs [0 .. next_ssa) with headroom for up to 32 rematerialized vregs. */
   const unsigned ssa_cap = next_ssa + 160u;
   int *last_use = MALLOC(ssa_cap * sizeof(int)), *first_def = MALLOC(ssa_cap * sizeof(int));
   int *phys = MALLOC(ssa_cap * sizeof(int));
   if (!last_use || !first_def || !phys) {
      FREE(last_use);
      FREE(first_def);
      FREE(phys);
      *why = "out of memory";
      return NULL;
   }

   /* Peak-crossing ALU rematerialization (1-op, 2-op, or 2-parent 3-op tree):
    * tracks exact hardware demand at every instruction (including 4-reg contiguous demand at TTR_OP_TEX
    * even when some TEX channels are dead) and sinks/clones cheap ALU ops across peak_at until demand <= 56. */
   for (int remat_round = 0; remat_round < 48 && x->n + 1u <= TTR_MAX_INSTRUCTIONS && next_ssa < ssa_cap; remat_round++) {
      for (unsigned i = 0; i < next_ssa; i++) { first_def[i] = INT_MAX; last_use[i] = -1; }
      for (unsigned k = 0; k < x->n_in; k++) first_def[V_IN + k] = -1;
      if (x->fc_used) for (int c = 0; c < 4; c++) first_def[V_FC + c] = -1;
      for (unsigned n = 0; n < x->n; n++) {
         const struct vi *i = &x->v[n];
         const struct opnd ops[4] = {i->s[0], i->s[1], i->s[2], i->s3};
         for (int k = 0; k < 4; k++)
            if (ops[k].kind == K_REG && (unsigned)ops[k].id < next_ssa && last_use[ops[k].id] < (int)n)
               last_use[ops[k].id] = (int)n;
         if (i->op == TTR_OP_TEX) {
            for (int c = 0; c < 4; c++) {
               const unsigned id = (unsigned)(i->dst + c);
               if (id < next_ssa) {
                  if (first_def[id] == INT_MAX) first_def[id] = (int)n;
                  if (last_use[id] < (int)n) last_use[id] = (int)n;
               }
            }
         } else if (i->dst >= 0 && (unsigned)i->dst < next_ssa) {
            if (first_def[i->dst] == INT_MAX) first_def[i->dst] = (int)n;
            if (last_use[i->dst] < (int)n) last_use[i->dst] = (int)n;
         }
      }
      /* O(N) delta-event sweep for exact strictly-crossing live regs (first_def < n < last_use)
       * plus instruction destination width (4 for TTR_OP_TEX, 1 for scalar). */
      int *ev = CALLOC(x->n + 2u, sizeof(int));
      int peak_demand = 0, peak_at = 0;
      if (ev) {
         int cur = 0;
         for (unsigned r = 0; r < next_ssa; r++) {
            if (is_out((int)r) || first_def[r] == INT_MAX || last_use[r] <= 0) continue;
            if (first_def[r] < 0) {
               cur++;
               if (last_use[r] < (int)x->n) ev[last_use[r]]--;
            } else if (first_def[r] + 1 < last_use[r]) {
               ev[first_def[r] + 1]++;
               if (last_use[r] < (int)x->n) ev[last_use[r]]--;
            }
         }
         for (unsigned n = 0; n < x->n; n++) {
            cur += ev[n];
            const struct vi *ni = &x->v[n];
            const int dst_w = (ni->op == TTR_OP_TEX) ? 4 : ((ni->dst >= 0 && !is_out(ni->dst)) ? 1 : 0);
            const int dem = cur + dst_w;
            if (dem > peak_demand) { peak_demand = dem; peak_at = (int)n; }
         }
         FREE(ev);
      }
      if (peak_demand <= 56)
         break;
      /* Pick the longest-spanning cheap ALU vreg crossing peak_at (1-op, 2-op chain, or 2-parent 3-op tree)
       * whose leaf sources are already live past peak_at, strictly reducing peak_demand by 1! */
      int best_v = -1, best_score = -1, best_post = -1, best_p1 = -1, best_p2 = -1;
      for (unsigned v = MAX_VREGS; v < next_ssa; v++) {
         const int m = first_def[v];
         if (m < 0 || m >= peak_at || last_use[v] <= peak_at)
            continue;
         const struct vi *mi = &x->v[m];
         if (mi->op == TTR_OP_TEX || mi->op == TTR_OP_KILL || mi->op == TTR_OP_DDX || mi->op == TTR_OP_DDY ||
             mi->dst != (int)v || is_out(mi->dst))
            continue;
         int first_post = -1;
         for (unsigned n = (unsigned)peak_at + 1u; n < x->n; n++) {
            const struct vi *ni = &x->v[n];
            if ((ni->s[0].kind == K_REG && ni->s[0].id == (int)v) ||
                (ni->s[1].kind == K_REG && ni->s[1].id == (int)v) ||
                (ni->s[2].kind == K_REG && ni->s[2].id == (int)v) ||
                (ni->s3.kind == K_REG && ni->s3.id == (int)v)) {
               first_post = (int)n;
               break;
            }
         }
         if (first_post < 0) continue;
         bool srcs_ok = true;
         int need_p1 = -1, need_p2 = -1;
         const struct opnd mops[4] = {mi->s[0], mi->s[1], mi->s[2], mi->s3};
         for (int k = 0; k < 4; k++) {
            if (mops[k].kind != K_REG) continue;
            const int sr = mops[k].id;
            if (is_out(sr) || (unsigned)sr >= next_ssa || first_def[sr] > m) {
               srcs_ok = false; break;
            }
            if (last_use[sr] > peak_at)
               continue;   /* already live across peak_at! */
            if (sr == need_p1 || sr == need_p2)
               continue;
            const int extra_ops = (need_p1 < 0) ? 2 : 3;
            if (need_p2 >= 0 || sr < MAX_VREGS || x->n + (unsigned)extra_ops > TTR_MAX_INSTRUCTIONS ||
                next_ssa + (unsigned)extra_ops > ssa_cap) {
               srcs_ok = false; break;
            }
            const int pm = first_def[sr];
            if (pm < 0) { srcs_ok = false; break; }
            const struct vi *pmi = &x->v[pm];
            if (pmi->op == TTR_OP_TEX || pmi->op == TTR_OP_KILL || pmi->op == TTR_OP_DDX || pmi->op == TTR_OP_DDY ||
                pmi->dst != sr || is_out(pmi->dst)) {
               srcs_ok = false; break;
            }
            const struct opnd pops[4] = {pmi->s[0], pmi->s[1], pmi->s[2], pmi->s3};
            for (int pk = 0; pk < 4; pk++) {
               if (pops[pk].kind != K_REG) continue;
               const int psr = pops[pk].id;
               if (is_out(psr) || (unsigned)psr >= next_ssa || first_def[psr] > pm || last_use[psr] <= peak_at) {
                  srcs_ok = false; break;
               }
            }
            if (!srcs_ok) break;
            if (need_p1 < 0) need_p1 = sr;
            else need_p2 = sr;
         }
         if (!srcs_ok) continue;
         /* Prefer 1-op > 2-op > 3-op remat; break ties by longest span. */
         const int tier = (need_p1 < 0) ? 20000 : ((need_p2 < 0) ? 10000 : 0);
         const int score = (first_post - m) + tier;
         if (score > best_score) {
            best_score = score;
            best_v = (int)v;
            best_post = first_post;
            best_p1 = need_p1;
            best_p2 = need_p2;
         }
      }
      if (best_v < 0)
         break;
      bool used_before = false;
      for (int n = first_def[best_v] + 1; n <= peak_at; n++) {
         const struct vi *ni = &x->v[n];
         if ((ni->s[0].kind == K_REG && ni->s[0].id == best_v) ||
             (ni->s[1].kind == K_REG && ni->s[1].id == best_v) ||
             (ni->s[2].kind == K_REG && ni->s[2].id == best_v) ||
             (ni->s3.kind == K_REG && ni->s3.id == best_v)) {
            used_before = true;
            break;
         }
      }
      struct vi clone_op = x->v[first_def[best_v]];
      if (!used_before && best_p1 < 0) {
         /* Pure 1-op sink: move instruction to right before best_post (0 extra instructions!). */
         const int m = first_def[best_v];
         memmove(&x->v[m], &x->v[m + 1], (size_t)(best_post - m - 1) * sizeof(struct vi));
         x->v[best_post - 1] = clone_op;
      } else if (best_p1 < 0) {
         /* 1-op clone into fresh SSA vreg right before best_post. */
         const int nid = (int)(next_ssa++);
         clone_op.dst = nid;
         memmove(&x->v[best_post + 1], &x->v[best_post], (size_t)(x->n - (unsigned)best_post) * sizeof(struct vi));
         x->v[best_post] = clone_op;
         x->n++;
         for (unsigned n = (unsigned)best_post + 1u; n < x->n; n++) {
            struct vi *ni = &x->v[n];
            for (int s = 0; s < 3; s++)
               if (ni->s[s].kind == K_REG && ni->s[s].id == best_v) ni->s[s].id = nid;
            if (ni->s3.kind == K_REG && ni->s3.id == best_v) ni->s3.id = nid;
         }
      } else if (best_p2 < 0) {
         /* 2-op chain clone: clone parent p1 -> pid, then clone best_v(pid) -> nid right before best_post! */
         struct vi p1_op = x->v[first_def[best_p1]];
         const int pid = (int)(next_ssa++);
         const int nid = (int)(next_ssa++);
         p1_op.dst = pid;
         clone_op.dst = nid;
         for (int s = 0; s < 3; s++)
            if (clone_op.s[s].kind == K_REG && clone_op.s[s].id == best_p1) clone_op.s[s].id = pid;
         if (clone_op.s3.kind == K_REG && clone_op.s3.id == best_p1) clone_op.s3.id = pid;
         memmove(&x->v[best_post + 2], &x->v[best_post], (size_t)(x->n - (unsigned)best_post) * sizeof(struct vi));
         x->v[best_post] = p1_op;
         x->v[best_post + 1] = clone_op;
         x->n += 2u;
         for (unsigned n = (unsigned)best_post + 2u; n < x->n; n++) {
            struct vi *ni = &x->v[n];
            for (int s = 0; s < 3; s++)
               if (ni->s[s].kind == K_REG && ni->s[s].id == best_v) ni->s[s].id = nid;
            if (ni->s3.kind == K_REG && ni->s3.id == best_v) ni->s3.id = nid;
         }
      } else {
         /* 2-parent 3-op tree clone: clone p1 -> pid1, p2 -> pid2, then best_v(pid1, pid2) -> nid! */
         struct vi p1_op = x->v[first_def[best_p1]];
         struct vi p2_op = x->v[first_def[best_p2]];
         const int pid1 = (int)(next_ssa++);
         const int pid2 = (int)(next_ssa++);
         const int nid = (int)(next_ssa++);
         p1_op.dst = pid1;
         p2_op.dst = pid2;
         clone_op.dst = nid;
         for (int s = 0; s < 3; s++) {
            if (clone_op.s[s].kind == K_REG && clone_op.s[s].id == best_p1) clone_op.s[s].id = pid1;
            else if (clone_op.s[s].kind == K_REG && clone_op.s[s].id == best_p2) clone_op.s[s].id = pid2;
         }
         if (clone_op.s3.kind == K_REG && clone_op.s3.id == best_p1) clone_op.s3.id = pid1;
         else if (clone_op.s3.kind == K_REG && clone_op.s3.id == best_p2) clone_op.s3.id = pid2;
         memmove(&x->v[best_post + 3], &x->v[best_post], (size_t)(x->n - (unsigned)best_post) * sizeof(struct vi));
         x->v[best_post] = p1_op;
         x->v[best_post + 1] = p2_op;
         x->v[best_post + 2] = clone_op;
         x->n += 3u;
         for (unsigned n = (unsigned)best_post + 3u; n < x->n; n++) {
            struct vi *ni = &x->v[n];
            for (int s = 0; s < 3; s++)
               if (ni->s[s].kind == K_REG && ni->s[s].id == best_v) ni->s[s].id = nid;
            if (ni->s3.kind == K_REG && ni->s3.id == best_v) ni->s3.id = nid;
         }
      }
   }

   for (unsigned i = 0; i < next_ssa; i++) {
      last_use[i] = -1;
      first_def[i] = INT_MAX;
      phys[i] = -1;
   }
   for (unsigned k = 0; k < x->n_in; k++)
      first_def[V_IN + k] = -1;
   if (x->fc_used)
      for (int c = 0; c < 4; c++)
         first_def[V_FC + c] = -1;
   int first_out_n = (int)x->n;
   for (unsigned n = 0; n < x->n; n++) {
      const struct vi *i = &x->v[n];
      for (int s = 0; s < 3; s++) {
         if (i->s[s].kind == K_REG) {
            const int id = i->s[s].id;
            if (is_out(id) && (int)n < first_out_n)
               first_out_n = (int)n;
            if (last_use[id] < (int)n)
               last_use[id] = n;
         }
      }
      if (i->s3.kind == K_REG) {
         const int id = i->s3.id;
         if (is_out(id) && (int)n < first_out_n)
            first_out_n = (int)n;
         if (last_use[id] < (int)n)
            last_use[id] = n;
      }
      if (i->op == TTR_OP_TEX) {
         for (int c = 0; c < 4; c++) {
            if (first_def[i->dst + c] == INT_MAX)
               first_def[i->dst + c] = n;
            if (last_use[i->dst + c] < (int)n)
               last_use[i->dst + c] = n;
         }
      } else if (i->dst >= 0) {
         if (is_out(i->dst) && (int)n < first_out_n)
            first_out_n = (int)n;
         if (first_def[i->dst] == INT_MAX)
            first_def[i->dst] = n;
         if (last_use[i->dst] < (int)n)
            last_use[i->dst] = n;
      }
   }

   /* Linear scan over all TTR_MAX_REGS (61) physical registers with on-demand MOV compaction.
    * Encodes instructions directly during the scan so whenever a 4-contiguous block for TTR_OP_TEX
    * or V_OUT is blocked by fragmentation (free_cnt >= 4, non-contiguous), up to 3 busy regs in the
    * least-occupied 4-reg window are cleanly relocated via TTR_OP_MOV without clobbering any source
    * read by the current instruction!
    * Attempts: 0 = quad-packing + lazy V_OUT + MOV compaction,
    *           1 = dead-input-hole-fill + top-down scalars + bottom-up TEX/V_OUT + MOV compaction,
    *           2 = upfront V_OUT at top + MOV compaction. */
   int top = 0;
   int out_reg = -1;
   bool alloc_ok = false;
   unsigned out_n = 0;
   uint32_t *out_code = MALLOC(TTR_MAX_INSTRUCTIONS * 4u * sizeof(uint32_t));
   if (!out_code) {
      *why = "out of memory";
      goto bad;
   }
   if (x->n_in + (x->fc_used ? 4 : 0) > MAX_PHYS) {
      *why = "too many varying components";
      FREE(out_code);
      goto bad;
   }
   for (int attempt = 0; attempt < 3 && !alloc_ok; attempt++) {
      int holder_end[MAX_PHYS];
      int holder_ssa[MAX_PHYS];
      bool busy[MAX_PHYS];
      memset(busy, 0, sizeof busy);
      for (int q = 0; q < MAX_PHYS; q++) { holder_end[q] = -1; holder_ssa[q] = -1; }
      for (unsigned i = 0; i < next_ssa; i++) phys[i] = -1;
      for (unsigned k = 0; k < x->n_in; k++) {
         phys[V_IN + k] = k;
         busy[k] = true;
         holder_ssa[k] = (int)(V_IN + k);
         holder_end[k] = last_use[V_IN + k];
      }
      if (x->fc_used) {
         for (int c = 0; c < 4; c++) {
            const int p = x->n_in + c;
            phys[V_FC + c] = p;
            busy[p] = true;
            holder_ssa[p] = V_FC + c;
            holder_end[p] = last_use[V_FC + c];
         }
      }
      top = x->n_in + (x->fc_used ? 4 : 0);
      out_reg = -1;
      out_n = 0;
      if (attempt == 2) {
         if (top + 4 > MAX_PHYS)
            break;
         out_reg = MAX_PHYS - 4;
         for (int c = 0; c < 4; c++) {
            phys[V_OUT + c] = out_reg + c;
            busy[out_reg + c] = true;
            holder_ssa[out_reg + c] = V_OUT + c;
            holder_end[out_reg + c] = INT_MAX;
         }
         if (out_reg + 4 > top) top = out_reg + 4;
      }
      bool ok = true;
      for (unsigned n = 0; n < x->n; n++) {
         const struct vi *i = &x->v[n];
         /* Record physical slots read by instruction n BEFORE freeing dead regs so pre-n MOVs never clobber them. */
         bool read_by_n[MAX_PHYS];
         memset(read_by_n, 0, sizeof read_by_n);
         for (int s = 0; s < 3; s++)
            if (i->s[s].kind == K_REG && phys[i->s[s].id] >= 0)
               read_by_n[phys[i->s[s].id]] = true;
         if (i->s3.kind == K_REG && phys[i->s3.id] >= 0)
            read_by_n[phys[i->s3.id]] = true;

         for (int p = 0; p < MAX_PHYS; p++) {
            if (busy[p] && holder_end[p] <= (int)n) {
               busy[p] = false;
               holder_ssa[p] = -1;
            }
         }
         if ((int)n == first_out_n && out_reg < 0) {
            int p = 0;
            while (p + 4 <= MAX_PHYS && (busy[p] || busy[p + 1] || busy[p + 2] || busy[p + 3]))
               p++;
            if (p + 4 > MAX_PHYS) {
               /* On-demand MOV compaction to vacate the least-busy 4-reg window for V_OUT. */
               int best_w = -1, best_k = 5;
               for (int w = 0; w + 4 <= MAX_PHYS; w++) {
                  int k = 0;
                  for (int c = 0; c < 4; c++) if (busy[w + c]) k++;
                  if (k >= best_k) continue;
                  int avail = 0;
                  for (int q = 0; q < MAX_PHYS; q++)
                     if ((q < w || q >= w + 4) && !busy[q] && !read_by_n[q]) avail++;
                  if (avail >= k) { best_w = w; best_k = k; }
               }
               if (best_w < 0 || out_n + (unsigned)best_k + 1u > TTR_MAX_INSTRUCTIONS) {
                  ok = false;
                  break;
               }
               for (int c = 0; c < 4; c++) {
                  if (!busy[best_w + c]) continue;
                  int q = -1;
                  for (int cand = MAX_PHYS - 1; cand >= 0; cand--) {
                     if ((cand < best_w || cand >= best_w + 4) && !busy[cand] && !read_by_n[cand]) {
                        q = cand;
                        break;
                     }
                  }
                  if (q < 0) { ok = false; break; }
                  uint32_t *mw = &out_code[4u * (out_n++)];
                  mw[0] = TTR_OP_MOV | ((uint32_t)q << 16);
                  mw[1] = (uint32_t)(best_w + c);
                  mw[2] = 0u;
                  mw[3] = 0u;
                  const int ssa = holder_ssa[best_w + c];
                  phys[ssa] = q;
                  busy[q] = true;
                  holder_ssa[q] = ssa;
                  holder_end[q] = holder_end[best_w + c];
                  busy[best_w + c] = false;
                  holder_ssa[best_w + c] = -1;
                  if (q + 1 > top) top = q + 1;
               }
               if (!ok) break;
               p = best_w;
            }
            out_reg = p;
            for (int c = 0; c < 4; c++) {
               phys[V_OUT + c] = p + c;
               busy[p + c] = true;
               holder_ssa[p + c] = V_OUT + c;
               holder_end[p + c] = INT_MAX;
            }
            if (p + 4 > top) top = p + 4;
         }
         if (i->op == TTR_OP_TEX) {
            int p = 0;
            while (p + 4 <= MAX_PHYS && (busy[p] || busy[p + 1] || busy[p + 2] || busy[p + 3]))
               p++;
            if (p + 4 > MAX_PHYS) {
               /* On-demand MOV compaction: vacate the least-busy 4-reg window (never evicting V_OUT). */
               int best_w = -1, best_k = 5;
               for (int w = 0; w + 4 <= MAX_PHYS; w++) {
                  int k = 0;
                  bool has_out = false;
                  for (int c = 0; c < 4; c++) {
                     if (busy[w + c]) {
                        if (holder_ssa[w + c] < 0 || is_out(holder_ssa[w + c])) { has_out = true; break; }
                        k++;
                     }
                  }
                  if (has_out || k >= best_k) continue;
                  int avail = 0;
                  for (int q = 0; q < MAX_PHYS; q++)
                     if ((q < w || q >= w + 4) && !busy[q] && !read_by_n[q]) avail++;
                  if (avail >= k) { best_w = w; best_k = k; }
               }
               if (best_w < 0 || out_n + (unsigned)best_k + 1u > TTR_MAX_INSTRUCTIONS) {
                  ok = false;
                  break;
               }
               for (int c = 0; c < 4; c++) {
                  if (!busy[best_w + c]) continue;
                  int q = -1;
                  for (int cand = MAX_PHYS - 1; cand >= 0; cand--) {
                     if ((cand < best_w || cand >= best_w + 4) && !busy[cand] && !read_by_n[cand]) {
                        q = cand;
                        break;
                     }
                  }
                  if (q < 0) { ok = false; break; }
                  uint32_t *mw = &out_code[4u * (out_n++)];
                  mw[0] = TTR_OP_MOV | ((uint32_t)q << 16);
                  mw[1] = (uint32_t)(best_w + c);
                  mw[2] = 0u;
                  mw[3] = 0u;
                  const int ssa = holder_ssa[best_w + c];
                  phys[ssa] = q;
                  busy[q] = true;
                  holder_ssa[q] = ssa;
                  holder_end[q] = holder_end[best_w + c];
                  busy[best_w + c] = false;
                  holder_ssa[best_w + c] = -1;
                  if (q + 1 > top) top = q + 1;
               }
               if (!ok) break;
               p = best_w;
            }
            for (int c = 0; c < 4; c++) {
               phys[i->dst + c] = p + c;
               busy[p + c] = true;
               holder_ssa[p + c] = i->dst + c;
               holder_end[p + c] = last_use[i->dst + c];
            }
            if (p + 4 > top) top = p + 4;
         } else if (i->dst >= 0 && !is_out(i->dst) && phys[i->dst] < 0) {
            int p = -1;
            if (attempt == 1) {
               /* First fill dead input holes [0..in_end) so they never fragment the scratch pool,
                * then grow scalars top-down from MAX_PHYS-1 while TEX/V_OUT grow bottom-up! */
               const int in_end = (int)(x->n_in + (x->fc_used ? 4u : 0u));
               for (int q = 0; q < in_end && q < MAX_PHYS; q++) {
                  if (!busy[q]) { p = q; break; }
               }
               if (p < 0) {
                  for (int q = MAX_PHYS - 1; q >= in_end; q--) {
                     if (!busy[q]) { p = q; break; }
                  }
               }
            } else {
               /* Anti-fragmentation: pack scalar regs into already-partially-busy 4-reg quads first. */
               for (int q = 0; q < MAX_PHYS; q++) {
                  if (busy[q]) continue;
                  const int qb = q & ~3;
                  const int qe = (qb + 4 <= MAX_PHYS) ? (qb + 4) : MAX_PHYS;
                  bool quad_busy = false;
                  for (int k = qb; k < qe; k++)
                     if (busy[k]) { quad_busy = true; break; }
                  if (quad_busy) { p = q; break; }
               }
               if (p < 0) {
                  p = 0;
                  while (p < MAX_PHYS && busy[p])
                     p++;
               }
            }
            if (p < 0 || p >= MAX_PHYS) {
               ok = false;
               break;
            }
            phys[i->dst] = p;
            busy[p] = true;
            holder_ssa[p] = i->dst;
            holder_end[p] = last_use[i->dst];
            if (p + 1 > top) top = p + 1;
         }
         /* Emit instruction n immediately with current phys[] (after any pre-n relocation MOVs). */
         if (out_n >= TTR_MAX_INSTRUCTIONS) {
            ok = false;
            break;
         }
         uint32_t *w = &out_code[4u * (out_n++)];
         w[0] = i->op | ((uint32_t)i->flags << 8) | ((i->dst >= 0 ? (uint32_t)phys[i->dst] : 0u) << 16);
         for (int s = 0; s < 3; s++) {
            const struct opnd *o = &i->s[s];
            uint32_t v = 0;
            if (o->kind == K_RAW) {
               w[1 + s] = (uint32_t)o->id;
               continue;
            }
            if (o->kind == K_REG)
               v = (uint32_t)phys[o->id];
            else if (o->kind == K_IMM)
               v = TTR_SRC_CONST | (uint32_t)o->id;
            else if (o->kind == K_UNI)
               v = TTR_SRC_CONST | (uint32_t)(x->n_imm + o->id);
            if (o->kind != K_NONE) {
               if (o->abs) v |= TTR_SRC_ABS;
               if (o->neg) v |= TTR_SRC_NEG;
            }
            w[1 + s] = v;
         }
         if (i->op == TTR_OP_TEX) {
            uint32_t v = 0;
            if (i->s3.kind != K_NONE) {
               const struct opnd *o = &i->s3;
               if (o->kind == K_REG)
                  v = (uint32_t)phys[o->id];
               else if (o->kind == K_IMM)
                  v = TTR_SRC_CONST | (uint32_t)o->id;
               else if (o->kind == K_UNI)
                  v = TTR_SRC_CONST | (uint32_t)(x->n_imm + o->id);
               if (o->abs) v |= TTR_SRC_ABS;
               if (o->neg) v |= TTR_SRC_NEG;
            }
            w[3] = TTR_TEX_PACK_W3(w[3], v);
         }
      }
      if (ok && out_reg >= 0)
         alloc_ok = true;
   }
   if (!alloc_ok) {
      FREE(out_code);
      int peak_live = 0, peak_at = 0;
      for (unsigned n = 0; n < x->n; n++) {
         int cur_live = 0;
         for (unsigned r = 0; r < next_ssa; r++) {
            if (!is_out((int)r) && first_def[r] <= (int)n && (int)n < last_use[r])
               cur_live++;
         }
         if (cur_live > peak_live) { peak_live = cur_live; peak_at = (int)n; }
      }
      static __thread char reg_msg[96];
      snprintf(reg_msg, sizeof reg_msg, "too many live values for 61 registers (peak=%d at %d/%u, first_out=%d)",
               peak_live, peak_at, x->n, first_out_n);
      *why = reg_msg;
      goto bad;
   }

   /* Emit. */
   struct ttr_prog *p = CALLOC_STRUCT(ttr_prog);
   if (!p) {
      FREE(out_code);
      *why = "out of memory";
      goto bad;
   }
   p->code = MALLOC(out_n * 4u * sizeof(uint32_t));
   p->n_instr = out_n;
   p->n_imm = x->n_imm;
   p->n_consts = x->n_imm + x->n_uni;
   p->consts = MALLOC(MAX2(p->n_consts, 1u) * sizeof(float));
   p->uniform_index = MALLOC(MAX2(x->n_uni, 1u) * sizeof(uint32_t));
   p->uniform_mask = MALLOC(MAX2(x->n_uni, 1u) * sizeof(uint32_t));
   p->uniform_shift = MALLOC(MAX2(x->n_uni, 1u) * sizeof(uint8_t));
   if (!p->code || !p->consts || !p->uniform_index || !p->uniform_mask || !p->uniform_shift) {
      FREE(out_code);
      ttr_prog_free(p);
      *why = "out of memory";
      goto bad;
   }
   memcpy(p->code, out_code, out_n * 4u * sizeof(uint32_t));
   FREE(out_code);
   for (unsigned k = 0; k < x->n_imm; k++)
      memcpy(&p->consts[k], &x->imm[k], 4);
   for (unsigned k = 0; k < x->n_uni; k++) {
      p->consts[x->n_imm + k] = 0.0f;
      p->uniform_index[k] = x->uni[k];
      p->uniform_mask[k] = x->uni_slot_mask[k];
      p->uniform_shift[k] = x->uni_slot_shift[k];
   }
   p->num_inputs = x->n_in;
   memcpy(p->map, x->map, sizeof(struct ttr_prog_input) * x->n_in);
   p->num_regs = top;
   p->out_reg = out_reg;
   p->fragcoord_reg = x->fc_used ? (int32_t)x->n_in : -1;
   p->position_input = x->fc_used ? x->position_input : -1;
   p->height_offset = x->pixel_center_integer ? 0.5f : 0.0f;
   p->uses_kill = x->uses_kill;
   p->n_samplers = x->n_samplers;
   for (unsigned k = 0; k < x->n_samplers; k++) {
      p->sview_unit[k] = x->sview_unit[k];
      p->sampler_unit[k] = x->sampler_unit[k];
   }
   FREE(last_use);
   FREE(first_def);
   FREE(phys);
   return p;
bad:
   FREE(last_use);
   FREE(first_def);
   FREE(phys);
   return NULL;
}

struct ttr_prog *
ttr_prog_translate(const struct tgsi_token *tokens, const char **why)
{
   return ttr_prog_translate_ex(tokens, why, false);
}

struct ttr_prog *
ttr_prog_translate_ex(const struct tgsi_token *tokens, const char **why, bool origin_in_shader)
{
   static const char *oom = "out of memory";
   struct xl *x = CALLOC_STRUCT(xl);
   if (!x) {
      *why = oom;
      return NULL;
   }
   x->v = MALLOC(MAX_VI * sizeof(struct vi));
   x->defined = CALLOC(MAX_VREGS, 1);
   x->is_bool = CALLOC(MAX_VREGS, 1);
   x->bool_scope = CALLOC(MAX_VREGS, sizeof(int32_t));
   x->uni_src = MALLOC(MAX_VREGS * sizeof(int32_t));
   x->uni_scope = MALLOC(MAX_VREGS * sizeof(int32_t));
   x->vreg_uni_mask = MALLOC(MAX_VREGS * sizeof(uint32_t));
   x->vreg_uni_shift = MALLOC(MAX_VREGS * sizeof(uint8_t));
   x->sign_flag = MALLOC(MAX_VREGS * sizeof(int32_t));
   if (!x->v || !x->defined || !x->is_bool || !x->bool_scope || !x->uni_src || !x->uni_scope ||
       !x->vreg_uni_mask || !x->vreg_uni_shift || !x->sign_flag) {
      FREE(x->v);
      FREE(x->defined);
      FREE(x->is_bool);
      FREE(x->bool_scope);
      FREE(x->uni_src);
      FREE(x->uni_scope);
      FREE(x->vreg_uni_mask);
      FREE(x->vreg_uni_shift);
      FREE(x->sign_flag);
      FREE(x);
      *why = oom;
      return NULL;
   }
   for (int j = 0; j < MAX_VREGS; j++) {
      x->uni_src[j] = -1;
      x->uni_scope[j] = -1;
      x->vreg_uni_mask[j] = 0xFFFFFFFFu;
      x->vreg_uni_shift[j] = 0u;
      x->sign_flag[j] = -1;
   }
   x->next_scratch = V_SCRATCH;
   x->position_input = -1;
   x->fcx = x->fcy = -1;
   for (int j = 0; j < MAX_IN_DECL; j++) {
      x->semantic[j] = -1;
      for (int c = 0; c < 4; c++)
         x->in_slot[j][c] = -1;
   }

   struct ttr_prog *result = NULL;
   struct tgsi_full_instruction *tgsi_insts = NULL;
   unsigned n_tgsi = 0, cap_tgsi = 0;
   int *if_idx = NULL;
   struct tgsi_parse_context parse;
   if (tgsi_parse_init(&parse, tokens) != TGSI_PARSE_OK) {
      *why = "cannot parse TGSI";
      goto out;
   }
   while (!tgsi_parse_end_of_tokens(&parse) && !x->why) {
      tgsi_parse_token(&parse);
      switch (parse.FullToken.Token.Type) {
      case TGSI_TOKEN_TYPE_DECLARATION: {
         const struct tgsi_full_declaration *d = &parse.FullToken.FullDeclaration;
         switch (d->Declaration.File) {
         case TGSI_FILE_INPUT:
            for (unsigned j = d->Range.First; j <= d->Range.Last && j < MAX_IN_DECL; j++)
               x->semantic[j] = d->Declaration.Semantic ? (int)d->Semantic.Name : TGSI_SEMANTIC_GENERIC;
            if (d->Range.Last >= MAX_IN_DECL)
               fail(x, "too many fragment inputs");
            break;
         case TGSI_FILE_OUTPUT:
            if (d->Range.Last > 0 || (d->Declaration.Semantic && d->Semantic.Name != TGSI_SEMANTIC_COLOR))
               fail(x, "outputs other than colour 0");
            break;
         case TGSI_FILE_TEMPORARY:
            if (d->Range.Last >= MAX_TEMPS)
               fail(x, "too many temporaries");
            break;
         case TGSI_FILE_CONSTANT:
         case TGSI_FILE_IMMEDIATE:
         case TGSI_FILE_SAMPLER:
         case TGSI_FILE_BUFFER:
            break;
         case TGSI_FILE_SAMPLER_VIEW:
            for (unsigned j = d->Range.First; j <= d->Range.Last && j < 32; j++)
               x->sview_target[j] = (uint8_t)d->SamplerView.Resource;
            break;
         default:
            fail(x, "unsupported register file (address registers, system values, buffers)");
         }
         break;
      }
      case TGSI_TOKEN_TYPE_IMMEDIATE: {
         const struct tgsi_full_immediate *im = &parse.FullToken.FullImmediate;
         if (x->n_timm >= MAX_TIMM) {
            fail(x, "too many immediates");
            break;
         }
         if (im->Immediate.DataType != TGSI_IMM_FLOAT32 && im->Immediate.DataType != TGSI_IMM_UINT32 &&
             im->Immediate.DataType != TGSI_IMM_INT32) {
            fail(x, "64-bit immediate");
            break;
         }
         for (int c = 0; c < 4; c++)
            x->timm[x->n_timm][c] = im->u[c].Uint;
         x->n_timm++;
         break;
      }
      case TGSI_TOKEN_TYPE_PROPERTY: {
         const struct tgsi_full_property *pr = &parse.FullToken.FullProperty;
         if (pr->Property.PropertyName == TGSI_PROPERTY_FS_COORD_ORIGIN)
            x->origin_lower_left = !origin_in_shader && pr->u[0].Data == TGSI_FS_COORD_ORIGIN_LOWER_LEFT;
         else if (pr->Property.PropertyName == TGSI_PROPERTY_FS_COORD_PIXEL_CENTER)
            x->pixel_center_integer = pr->u[0].Data == TGSI_FS_COORD_PIXEL_CENTER_INTEGER;
         break;
      }
      case TGSI_TOKEN_TYPE_INSTRUCTION:
         if (n_tgsi == cap_tgsi) {
            const unsigned ncap = cap_tgsi ? cap_tgsi * 2u : 128u;
            struct tgsi_full_instruction *ni = REALLOC(tgsi_insts, cap_tgsi * sizeof(*ni), ncap * sizeof(*ni));
            if (!ni) { fail(x, oom); break; }
            tgsi_insts = ni;
            cap_tgsi = ncap;
         }
         tgsi_insts[n_tgsi++] = parse.FullToken.FullInstruction;
         break;
      default:
         break;
      }
   }
   tgsi_parse_free(&parse);

   /* Structured-CFG backward liveness analysis over TEMP[0..MAX_TEMPS).xyzw:
    * records live-after-ENDIF and live-in-ELSE bitsets for each IF/UIF so block-local TEMP writes
    * inside branches don't emit SEL against dead outer values (saving 10-15 registers on PBR shaders). */
   if (!x->why && n_tgsi > 0) {
      unsigned n_ifs = 0;
      bool structured = true;
      for (unsigned pc = 0; pc < n_tgsi; pc++) {
         const unsigned op = tgsi_insts[pc].Instruction.Opcode;
         if (op == TGSI_OPCODE_IF || op == TGSI_OPCODE_UIF) n_ifs++;
         else if (op == TGSI_OPCODE_BGNLOOP || op == TGSI_OPCODE_ENDLOOP ||
                  op == TGSI_OPCODE_BRK || op == TGSI_OPCODE_CONT ||
                  op == TGSI_OPCODE_CAL || op == TGSI_OPCODE_RET)
            structured = false;
      }
      if (structured && n_ifs > 0) {
         if_idx = MALLOC(n_tgsi * sizeof(int));
         x->if_live_after = CALLOC(n_ifs, sizeof(*x->if_live_after));
         x->if_live_else = CALLOC(n_ifs, sizeof(*x->if_live_else));
         if (if_idx && x->if_live_after && x->if_live_else) {
            for (unsigned pc = 0; pc < n_tgsi; pc++) if_idx[pc] = -1;
            uint64_t cur_live[TEMP_LIVE_WORDS];
            memset(cur_live, 0, sizeof cur_live);
            struct { uint64_t after[TEMP_LIVE_WORDS]; uint64_t else_in[TEMP_LIVE_WORDS]; bool has_else; } bst[16];
            int bd = 0;
            unsigned next_if = 0;
            bool ok = true;
            for (int pc = (int)n_tgsi - 1; pc >= 0; pc--) {
               const struct tgsi_full_instruction *in = &tgsi_insts[pc];
               const unsigned op = in->Instruction.Opcode;
               if (op == TGSI_OPCODE_ENDIF) {
                  if (bd >= 16) { ok = false; break; }
                  memcpy(bst[bd].after, cur_live, sizeof cur_live);
                  memset(bst[bd].else_in, 0, sizeof cur_live);
                  bst[bd].has_else = false;
                  bd++;
               } else if (op == TGSI_OPCODE_ELSE) {
                  if (bd <= 0) { ok = false; break; }
                  memcpy(bst[bd - 1].else_in, cur_live, sizeof cur_live);
                  bst[bd - 1].has_else = true;
                  memcpy(cur_live, bst[bd - 1].after, sizeof cur_live);
               } else if (op == TGSI_OPCODE_IF || op == TGSI_OPCODE_UIF) {
                  if (bd <= 0 || next_if >= n_ifs) { ok = false; break; }
                  bd--;
                  const unsigned id = next_if++;
                  if_idx[pc] = (int)id;
                  memcpy(x->if_live_after[id], bst[bd].after, sizeof cur_live);
                  if (bst[bd].has_else) {
                     memcpy(x->if_live_else[id], bst[bd].else_in, sizeof cur_live);
                     for (int w = 0; w < TEMP_LIVE_WORDS; w++)
                        cur_live[w] |= bst[bd].else_in[w];
                  } else {
                     memset(x->if_live_else[id], 0, sizeof cur_live);
                     for (int w = 0; w < TEMP_LIVE_WORDS; w++)
                        cur_live[w] |= bst[bd].after[w];
                  }
                  const struct tgsi_full_src_register *s = &in->Src[0];
                  if (s->Register.File == TGSI_FILE_TEMPORARY && !s->Register.Indirect &&
                      s->Register.Index >= 0 && s->Register.Index < MAX_TEMPS) {
                     const unsigned bit = (unsigned)(4 * s->Register.Index + s->Register.SwizzleX);
                     cur_live[bit >> 6] |= 1ull << (bit & 63u);
                  }
               } else {
                  if (in->Instruction.NumDstRegs > 0) {
                     const struct tgsi_full_dst_register *d = &in->Dst[0];
                     if (d->Register.File == TGSI_FILE_TEMPORARY && !d->Register.Indirect &&
                         d->Register.Index >= 0 && d->Register.Index < MAX_TEMPS) {
                        for (int c = 0; c < 4; c++) {
                           if (d->Register.WriteMask & (1u << c)) {
                              const unsigned bit = (unsigned)(4 * d->Register.Index + c);
                              cur_live[bit >> 6] &= ~(1ull << (bit & 63u));
                           }
                        }
                     }
                  }
                  for (unsigned si = 0; si < in->Instruction.NumSrcRegs; si++) {
                     const struct tgsi_full_src_register *s = &in->Src[si];
                     if (s->Register.File == TGSI_FILE_TEMPORARY && !s->Register.Indirect &&
                         s->Register.Index >= 0 && s->Register.Index < MAX_TEMPS) {
                        const unsigned swz[4] = {s->Register.SwizzleX, s->Register.SwizzleY,
                                                 s->Register.SwizzleZ, s->Register.SwizzleW};
                        for (int c = 0; c < 4; c++) {
                           const unsigned bit = (unsigned)(4 * s->Register.Index + (swz[c] & 3u));
                           cur_live[bit >> 6] |= 1ull << (bit & 63u);
                        }
                     }
                  }
               }
            }
            if (ok && bd == 0)
               x->has_liveness = true;
         }
      }
   }

   for (unsigned pc = 0; pc < n_tgsi && !x->why; pc++) {
      x->cur_if_id = if_idx ? if_idx[pc] : -1;
      translate_inst(x, &tgsi_insts[pc]);
   }

   if (!x->why && x->depth)
      fail(x, "IF without ENDIF");
   result = finish(x, why);
out:
   FREE(tgsi_insts);
   FREE(if_idx);
   FREE(x->if_live_after);
   FREE(x->if_live_else);
   FREE(x->v);
   FREE(x->defined);
   FREE(x->is_bool);
   FREE(x->bool_scope);
   FREE(x->uni_src);
   FREE(x->uni_scope);
   FREE(x->vreg_uni_mask);
   FREE(x->vreg_uni_shift);
   FREE(x->sign_flag);
   FREE(x);
   return result;
}

void
ttr_prog_free(struct ttr_prog *p)
{
   if (!p)
      return;
   FREE(p->code);
   FREE(p->consts);
   FREE(p->uniform_index);
   FREE(p->uniform_mask);
   FREE(p->uniform_shift);
   FREE(p);
}

bool
ttr_prog_constants_multi(const struct ttr_prog *p, const struct ttr_prog_cbuf *bufs, unsigned fb_height, float *out)
{
   memcpy(out, p->consts, p->n_imm * sizeof(float));
   for (unsigned k = 0; k < p->n_consts - p->n_imm; k++) {
      const uint32_t key = p->uniform_index[k];
      if (key == HEIGHT_MARK) {
         out[p->n_imm + k] = (float)fb_height - p->height_offset;
         continue;
      }
      const bool as_uint = (key & UNI_UINT_BIT) != 0u;
      const struct ttr_prog_cbuf *cb = &bufs[(key >> 24) & 0x7fu];
      const uint32_t idx = key & 0xffffffu;
      if (!cb->data || (size_t)(idx + 1) * sizeof(float) > cb->bytes)
         return false;
      if (as_uint) {
         uint32_t raw;
         memcpy(&raw, &cb->data[idx], 4);
         raw = (raw >> p->uniform_shift[k]) & p->uniform_mask[k];
         out[p->n_imm + k] = (float)raw;
      } else {
         out[p->n_imm + k] = cb->data[idx];
      }
   }
   return true;
}

bool
ttr_prog_constants(const struct ttr_prog *p, const float *cbuf, unsigned cbuf_bytes, unsigned fb_height, float *out)
{
   struct ttr_prog_cbuf bufs[TTR_MAX_CBUFS] = {{0}};
   bufs[0].data = cbuf;
   bufs[0].bytes = cbuf_bytes;
   return ttr_prog_constants_multi(p, bufs, fb_height, out);
}
