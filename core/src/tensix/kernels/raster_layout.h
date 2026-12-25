// SPDX-License-Identifier: Apache-2.0
//
// Data layout shared by the host renderer and the Tensix kernels (docs/FINDINGS.md, "Phase 2").
// No tt-metal includes: this header is compiled by the host and by the device JIT.
//
// Work for one core is a sequence of tile blocks in DRAM. A block is a whole number of pages;
// a page is kRecordsPerPage records of kRecordBytes. Record slot 0 of a block's first page is the
// block header, the triangle records follow, the last page is zero padded.
//
//   header:  word 0 = number of triangle records in the block
//            word 1 = tile x, word 2 = tile y (informational)
//   record:  32 words (128 B, a multiple of the 64 B DRAM read alignment, V9), see below.
//            Words 26 and 27 hold a 2-bit class per SFPU vector (core/src/ttraster/tile.h, classify_vectors).
//
// Output: for every block the core produces kOutPlanes tiles (4 KB each, FP32 tile layout, faces
// in the order TL, TR, BL, BR, each 16x16 row-major): packed RGBA8, depth, triangle id.

#pragma once

#include <cstdint>

namespace ttr::layout {

constexpr uint32_t kRecordWords = 32;
constexpr uint32_t kRecordBytes = kRecordWords * 4;
constexpr uint32_t kRecordsPerPage = 32;
constexpr uint32_t kPageBytes = kRecordBytes * kRecordsPerPage;  // 4 KiB: one FP32 tile, so CB page == tile

// Record word offsets (all IEEE floats except where noted).
constexpr uint32_t kEdge = 0;       // 3 edges x (a, b, c)         words 0..8
constexpr uint32_t kDepth = 9;      // zc, zgx, zgy                words 9..11
constexpr uint32_t kColor = 12;     // 4 channels x (c, gx, gy)    words 12..23, order R, G, B, A
constexpr uint32_t kId = 24;        // 1 + source triangle index, as a float (exact below 2^24)
constexpr uint32_t kFlags = 25;     // uint32 bit flags
constexpr uint32_t kFlagFlat = 1u;  // colour gradients are zero (flat shaded)
constexpr uint32_t kFlagFull = 2u;  // every pixel of the tile is inside (informational: the classes say it too)
constexpr uint32_t kFlagStateful = 8u;    // the triangle has its own depth/blend state: bits below
constexpr uint32_t kDepthFuncShift = 4;   // 3 bits (bits 4..6): 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 GREATER, 4 GEQUAL, 5 EQUAL, 6 NOTEQUAL, 7 NEVER
constexpr uint32_t kFlagDepthWrite = 1u << 7;
constexpr uint32_t kBlendShift = 8;       // 5 bits (bits 8..12): 0..5 BlendMode presets, 6..21 custom BlendDesc index (mode - 6)
constexpr uint32_t kFlagNoColorWrite = 1u << 13;  // depth-only pre-pass: skip colour and id writes
constexpr uint32_t kFlagPersp = 4u;  // colour planes hold colour * rhw; the plane in kWPlane is rhw (colour = plane / rhw)
constexpr uint32_t kWPlane = 29;    // rhw plane (c, gx, gy), words 29..31, perspective triangles only
constexpr uint32_t kFlatPacked = 28;  // flat colour as packed RGBA8 (host-computed), for the packed-colour variant
constexpr uint32_t kVecClass = 26;  // 2 words, 2 bits per SFPU vector: 0 reject (skip), 1 partial (edge tests), 2 full

// Fragment shaders (frames with shader triangles only; docs/FINDINGS.md, "Fragment shaders"). Every record of such a frame
// carries its depth and blend state in the stateful bits. A shader record has kFlagShader and
//   * words 12..23: the planes (c, gx, gy) of varying components 0..3 (where fixed-function records have their colour),
//   * word 28: the program index (kProgramId), words 29..31: the rhw plane (c, gx, gy),
//   * kExtSlots(flags) extension slots after it (32 words each, 3 words per further varying component, component 4 first),
//     so a record takes 1 + ext slots in the page; a record never straddles a page.
// Fixed-function records of such a frame have no kFlagShader: their four colour planes are the inputs of a built-in
// program that returns them. The first unused slot of a page that the next record does not fit in holds kPageEnd in its
// flags word.
constexpr uint32_t kFlagShader = 1u << 14;
constexpr uint32_t kExtShift = 15;           // 2 bits (bits 15..16): extension slots (0..3)
constexpr uint32_t kBlendDescWords = 6;      // words per custom BlendDesc entry inside cb_prog: w0=rgb, w1=alpha, w2..5=const_rgba
constexpr uint32_t kProgramId = 28;
constexpr uint32_t kPageEnd = 0xFFFFFFFFu;
constexpr uint32_t kInputsInRecord = 4;
constexpr uint32_t ext_slots(uint32_t n_inputs) {
    return n_inputs > kInputsInRecord ? (3 * (n_inputs - kInputsInRecord) + kRecordWords - 1) / kRecordWords : 0;
}
// Program table (read once into L1): word 0 = number of programs, then 8-word directory entries from word 1:
//   code offset (words from the table start), instruction count, constants offset, inputs, fragcoord register + 1 (0: none),
//   output register, uses kill, jit_offsets (lo16 = x1 native JIT word offset, hi16 = x2 lockstep JIT word offset; 0 = none).
// Code, constants, and optional native Blackhole JIT machine code follow the directory.
constexpr uint32_t kMaxTablePages = 96;   // 384 KiB of programs, constants, and native JIT code per frame (16B-aligned JIT offsets in 16-bit slots)
constexpr uint32_t kTabDirectory = 1;
constexpr uint32_t kTabEntryWords = 8;

// Header word offsets (inside record slot 0 of the block's first page).
// Blend of one channel (src s, src alpha sa, dst d), the same chain on host and device:
//   A = sa * ka_sa + ka_c;  B = s * kb_s + (sa * kb_sa + kb_c);  r = clamp01(s * A + d * B)
// Rows by BlendMode (None unused): Alpha (sa, 1 - sa), Add (1, 1), Premultiplied (1, 1 - sa), Multiply (0, s), AlphaAdd (sa, 1).
// Columns: ka_c, ka_sa, kb_c, kb_sa, kb_s.
constexpr float kBlendCoef[6][5] = {
    {0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 1.0f, 1.0f, -1.0f, 0.0f},
    {1.0f, 0.0f, 1.0f, 0.0f, 0.0f},
    {1.0f, 0.0f, 1.0f, -1.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, 0.0f, 1.0f},
    {0.0f, 1.0f, 1.0f, 0.0f, 0.0f},
};

constexpr uint32_t kHdrRecords = 0;
constexpr uint32_t kHdrTileX = 1;
constexpr uint32_t kHdrTileY = 2;
constexpr uint32_t kHdrPages = 3;   // pages of the block (in shader frames the pages are not derived from the record count)
constexpr uint32_t kHdrCx = 4;      // shader frames: centre of the tile in window pixels, as float bits (tx * 32 + 16)
constexpr uint32_t kHdrCy = 5;
constexpr uint32_t kHdrVisCount = 6;   // shader frames: leading opaque non-blend non-kill records for chunked 2-pass L1 visibility buffer (0: off)
constexpr uint32_t kHdrVisPages = 7;   // total pages spanned by those kHdrVisCount records (streamed in <= kVisMaxPages chunks)
constexpr uint32_t kHdrFaceMask = 8;   // 16-bit active 16x4 strip mask (4 strips/face x 4 faces TL,TR,BL,BR; 0 = all 0xFFFF)
constexpr uint32_t kVisMaxPages = 64;  // 256 KiB L1 scratch per chunk for tile records in visibility-buffer pass
constexpr uint32_t kVisMaxRecords = 2048;

// Software Texture Unit (Workstream 2, RASTER_TEXTURES):
//   tex_buf_ page 0: 16 TexDesc entries (8 words each = 128 words, rest padded to 4 KiB).
//   tex_buf_ pages 1..: 32x32 (4 KiB) RGBA8 macro-tiles micro-swizzled in 2x2 Morton blocks (swiz32).
//   cb_tex_cache (c_4): kTexCacheSlots x 4 KiB L1 direct-mapped texture cache per core (512 KiB = 60 MiB chip-wide).
//   cb_tex_mbx   (c_5): 1 page (4 KiB) L1 mailbox between TRISC1 (compute) and NCRISC (writer).
//     words   0..3:   cmd (0 idle/done, 1 tex_req, 2 tile_done), sampler, filter, pad
//     words   4..35:  coords[32] = packed (iy0 << 16) | ix0 (bilinear: +1 biased so 0 means -1)
//     words  36..163: taps[128]  = nearest: taps[0..31]; bilinear: c00[0..31], c10[0..31], c01[0..31], c11[0..31]
//     words 256..383: TexDesc[16] copied from tex_buf_ page 0 at startup (readable by both NCRISC and TRISC1).
constexpr uint32_t kTexMaxSamplers = 24;
constexpr uint32_t kTexMaxMips = 12;
constexpr uint32_t kTexDescWords = 8;
constexpr uint32_t kTexCacheSlots = 128;  // 128 * 4 KiB = 512 KiB/core = 60 MiB chip-wide L1 software texture cache
// Page 0 of tex_buf_ (1024 uint32 words = 4 KiB):
//   0..191:   TexDesc[24] (8 words each)
//   192..263: TexLodParams[24] (3 float words each: lod_bias, min_lod, max_lod)
//   264..839: MipTable[24][12] (2 words each: base_page, width | (height << 12) | (tiles_x << 24))
constexpr uint32_t kTexPageLodParams = 192;
constexpr uint32_t kTexPageMips = 264;
// Mailbox cb_tex_mbx (2 pages = 2048 uint32 words = 8 KiB):
//   0..3:     cmd, sampler, filter, mip_level
//   4..35:    coords[32]
//   36..163:  taps[128]
//   164..227: uv scratch (uw[32], vw[32])
//   228:      active_mask
//   256..447: TexDesc[24]
//   448..519: TexLodParams[24]
//   520..1095: MipTable[24][12]
//   1152..1343: mipmap scratch (c0[4*32], frac_lod[32], tmp[32])
constexpr uint32_t kTexMbxCmd = 0;
constexpr uint32_t kTexMbxSampler = 1;
constexpr uint32_t kTexMbxFilter = 2;
constexpr uint32_t kTexMbxMip = 3;
constexpr uint32_t kTexMbxCoords = 4;
constexpr uint32_t kTexMbxTaps = 36;
constexpr uint32_t kTexMbxUvScratch = 164;
constexpr uint32_t kTexMbxActiveMask = 228;
constexpr uint32_t kTexMbxDescs = 256;
constexpr uint32_t kTexMbxLodParams = 448;
constexpr uint32_t kTexMbxMips = 520;
constexpr uint32_t kTexMbxMipScratch = 1152;

// TexDesc word offsets (8 uint32 words per sampler):
constexpr uint32_t kTdBasePage = 0;
constexpr uint32_t kTdWidth = 1;
constexpr uint32_t kTdHeight = 2;
constexpr uint32_t kTdTilesX = 3;
constexpr uint32_t kTdWrapS = 4;
constexpr uint32_t kTdWrapT = 5;
constexpr uint32_t kTdFilter = 6;  // bits 0..1: filter, bits 2..3: mip_filter, bits 4..7: max_mip (0..11)
constexpr uint32_t kTdFlags = 7;   // bit 0: width is PoT, bit 1: height is PoT, bit 2: sRGB

// 2x2 Morton micro-block index inside a 32x32 (4 KiB) texture macro-tile.
constexpr uint32_t tex_swiz32(uint32_t lx, uint32_t ly) {
    return ((ly & 30u) << 5) | ((lx & 30u) << 1) | ((ly & 1u) << 1) | (lx & 1u);
}

// Lossless 32-bit bijection between SFPU INT32 (vUInt) and Blackhole unswizzled Dest (no_swizzle=1):
// pre-applied to GDDR6 texels on upload so neither NCRISC nor TRISC1 pays per-texel bit swizzling.
constexpr uint32_t tex_to_dest_raw(uint32_t w) {
    return (w & 0x8000FFFFu) | ((w & 0x7F800000u) >> 7) | ((w & 0x007F0000u) << 8);
}
constexpr uint32_t tex_from_dest_raw(uint32_t d) {
    return (d & 0x8000FFFFu) | ((d & 0x00FF0000u) << 7) | ((d & 0x7F000000u) >> 8);
}

// Output planes per tile block.
constexpr uint32_t kPlaneColor = 0;
constexpr uint32_t kPlaneDepth = 1;
constexpr uint32_t kPlaneId = 2;
constexpr uint32_t kOutPlanes = 3;

constexpr uint32_t kTileWords = 1024;
constexpr uint32_t kTileBytes = kTileWords * 4;

// Pages in a block holding n records (header takes one record slot).
constexpr uint32_t pages_for_records(uint32_t n) { return (n + 1 + kRecordsPerPage - 1) / kRecordsPerPage; }

}  // namespace ttr::layout
