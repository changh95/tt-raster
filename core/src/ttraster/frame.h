// SPDX-License-Identifier: Apache-2.0
//
// Frame format (docs/PLAN.md, Phase 1.1): what a renderer is asked to draw.
// Everything here is host-side and independent of tt-metal.

#pragma once

#include <cstdint>
#include <vector>

#include "ttraster/shader.h"

namespace ttr {

inline constexpr int32_t kTileSize = 32;
inline constexpr int32_t kSubpixelBits = 4;
inline constexpr int32_t kSubpixelScale = 1 << kSubpixelBits;  // 1/16 pixel grid
// Largest render target edge. With 4 subpixel bits an edge function coefficient is then at most
// 2^15 and the tile-relative products stay exact in FP32 (see docs/FINDINGS.md, "Edge exactness").
inline constexpr int32_t kMaxTargetSize = 2048;
// Input vertices beyond this many pixels from the origin are rejected before snapping.
inline constexpr float kMaxInputCoord = 1048576.0f;  // 2^20
// Frames that may be in flight at once (pipelined rendering). Backends keep this many independent sets of
// per-frame storage, selected by a slot index.
inline constexpr int kRenderSlots = 2;

struct Vertex {
    float x, y;       // window position in pixels, x right, y down
    float z;          // depth in [0, 1]
    float rhw;        // 1/w, carried for the perspective-correct path (Track G); unused in v1
    float color[4];   // RGBA in [0, 1]
};

// Depth comparison functions (0..2 preserve v1 values; 3..7 add Reverse-Z, Equal, NotEqual, Never).
enum class DepthFunc : uint8_t {
    Less = 0,
    LessEqual = 1,
    Always = 2,
    Greater = 3,
    GreaterEqual = 4,
    Equal = 5,
    NotEqual = 6,
    Never = 7,
};

// Full OpenGL/Vulkan separate RGB & Alpha blend descriptors (used when Triangle::blend_ex != 0).
enum class BlendFactor : uint8_t {
    Zero = 0,
    One = 1,
    SrcColor = 2,
    InvSrcColor = 3,
    DstColor = 4,
    InvDstColor = 5,
    SrcAlpha = 6,
    InvSrcAlpha = 7,
    DstAlpha = 8,
    InvDstAlpha = 9,
    ConstColor = 10,
    InvConstColor = 11,
    ConstAlpha = 12,
    InvConstAlpha = 13,
    SrcAlphaSaturate = 14,
};

enum class BlendOp : uint8_t {
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
};

struct BlendDesc {
    BlendFactor rgb_src = BlendFactor::One;
    BlendFactor rgb_dst = BlendFactor::Zero;
    BlendOp rgb_op = BlendOp::Add;
    BlendFactor alpha_src = BlendFactor::One;
    BlendFactor alpha_dst = BlendFactor::Zero;
    BlendOp alpha_op = BlendOp::Add;
    float const_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};

inline constexpr uint32_t kMaxBlends = 16;

// Render target storage format (Rgba8 linear UNORM, Srgb8 linear-blended sRGB, Rgba16F HDR float16).
enum class TargetFormat : uint8_t { Rgba8 = 0, Srgb8 = 1, Rgba16F = 2 };

// Blending of the fragment colour (clamped to [0, 1]) with the colour already in the target, result clamped to
// [0, 1]; the same factor pair is used for RGB and alpha. With s the fragment, d the target, sa the fragment alpha:
//   Alpha          s * sa + d * (1 - sa)        (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
//   Add            s + d                        (GL_ONE, GL_ONE)
//   Premultiplied  s + d * (1 - sa)             (GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
//   Multiply       s * d                        (GL_DST_COLOR, GL_ZERO)
//   AlphaAdd       s * sa + d                   (GL_SRC_ALPHA, GL_ONE)
// evaluated as fma(s, a, d * b) with (a, b) = (sa, 1 - sa), (1, 1), (1, 1 - sa), (0, s), (sa, 1) respectively.
enum class BlendMode : uint8_t { None, Alpha, Add, Premultiplied, Multiply, AlphaAdd };

// A rectangle of the render target that some triangles are confined to (one camera of a tiled
// camera atlas). Triangles are clipped to it, so nothing bleeds into a neighbour. The rectangle
// must not extend past the padded target and is at most kMaxTargetSize pixels wide and high.
struct Viewport {
    int32_t x = 0, y = 0, width = 0, height = 0;
};

struct Triangle {
    Vertex v[3];
    uint32_t viewport = 0;  // index into Frame::viewports (ignored when that list is empty)
    // Flat shading takes the colour of v[0], the provoking vertex. Smooth shading interpolates
    // linearly in screen space, or perspective-correctly when `perspective` is set: the colour is then
    // (sum of lambda_i * c_i * rhw_i) / (sum of lambda_i * rhw_i) with screen-space weights lambda, and every
    // vertex needs a finite rhw > 0 (triangles with other values are dropped as non-finite).
    bool flat = false;
    bool perspective = false;
    // Per-triangle state. Unless `own_state` is set the triangle uses the frame's depth function, writes depth and does
    // not blend. Triangles with their own state can follow each other in one frame (depth test on and off, blended
    // layers, depth writes off); they are drawn in API order like every other triangle.
    bool own_state = false;
    DepthFunc depth_func = DepthFunc::Less;
    bool depth_write = true;
    bool color_write = true;        // false: depth-only pre-pass (writes depth only, skips colour and id)
    BlendMode blend = BlendMode::None;
    uint8_t blend_ex = 0;           // 0: use `blend` preset; 1..16: Frame::blends[blend_ex - 1] (separate RGB/Alpha blend)
    // Fragment shader: Frame::shaders[shader - 1] computes the fragment colour (0: fixed function, the vertex colours).
    // The program's varyings of the three vertices are Frame::attrs[attr_offset ...], vertex-major: num_inputs floats
    // of vertex 0, then of vertex 1, then of vertex 2 (a multiple of 3 floats per triangle, so the block can be
    // addressed in thirds). They are interpolated like the colour, perspective-correctly when `perspective` is set;
    // `flat` is ignored (give all vertices the same value for a flat varying). The vertex colours are not used.
    // The shader's colour goes through the same blend and depth state as a fixed-function colour.
    uint16_t shader = 0;
    uint32_t attr_offset = 0;
};

// Face culling by the sign of signed_area2 = (x1-x0)*(y2-y0) - (y1-y0)*(x2-x0) in window
// coordinates (y down). A cull mode names the sign that is removed.
enum class CullMode : uint8_t { None, Positive, Negative };

struct Frame {
    uint32_t width = 0;   // viewport in pixels
    uint32_t height = 0;
    float clear_color[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    float clear_depth = 1.0f;
    DepthFunc depth_func = DepthFunc::Less;
    CullMode cull = CullMode::None;
    std::vector<Triangle> triangles;  // API order: later triangles win depth ties under LessEqual
    // Empty: the whole padded target is one viewport (at most kMaxTargetSize wide and high, the
    // original single-image mode). Otherwise every triangle is confined to its viewport and the
    // target may be larger than kMaxTargetSize.
    std::vector<Viewport> viewports;
    // Fragment shader programs and the varyings of the triangles that use them (Triangle::shader). A frame with any
    // shader triangle has an RGBA8 target: every colour write is quantized to 8 bits and blending reads the quantized
    // colour back, as on a GPU; frames without shaders keep unquantized float colour while drawing.
    std::vector<ShaderProgram> shaders;
    std::vector<float> attrs;
    std::vector<Texture2D> textures;   // 2D RGBA8 textures referenced by kOpTex (up to kMaxTextures)
    std::vector<BlendDesc> blends;     // custom separate RGB/Alpha blend descriptors (up to kMaxBlends)
    TargetFormat target_format = TargetFormat::Rgba8;

    // The render target is the viewport padded up to whole tiles. Pixels in the padding are
    // rasterized like any other and are cropped away on read-back.
    uint32_t padded_width() const { return (width + kTileSize - 1) / kTileSize * kTileSize; }
    uint32_t padded_height() const { return (height + kTileSize - 1) / kTileSize * kTileSize; }
    uint32_t tiles_x() const { return padded_width() / kTileSize; }
    uint32_t tiles_y() const { return padded_height() / kTileSize; }
};

// Colour packing used for the framebuffer and for the device's Dest colour tile:
// R in bits 0..7, G 8..15, B 16..23, A 24..31. A channel value v maps to
// clamp(floor(v * 255 + 0.5), 0, 255); NaN maps to 0.
uint8_t quantize_unorm8(float v);
uint32_t pack_rgba8(const float rgba[4]);

// Exact IEC 61966-2-1 sRGB <-> linear and IEEE 754 binary16 (FP16) conversion helpers.
float srgb_to_linear(float s);
float linear_to_srgb(float x);
uint32_t pack_srgb8(const float rgba[4]);
uint16_t float_to_f16(float x);
float f16_to_float(uint16_t h);
uint32_t pack_f16_pair(float lo, float hi);

inline uint32_t f16_to_uf11(uint16_t h) {
    if (h & 0x8000u) return ((h & 0x7FFFu) > 0x7C00u) ? 0x7FFu : 0u;
    if (h >= 0x7C00u) return (h == 0x7C00u) ? 0x7C0u : (0x7E0u | ((h & 0x03FFu) >> 4));
    const uint32_t r = (static_cast<uint32_t>(h) + 7u + ((h >> 4) & 1u)) >> 4;
    return r > 0x7BFu ? 0x7BFu : r;
}

inline uint32_t f16_to_uf10(uint16_t h) {
    if (h & 0x8000u) return ((h & 0x7FFFu) > 0x7C00u) ? 0x3FFu : 0u;
    if (h >= 0x7C00u) return (h == 0x7C00u) ? 0x3E0u : (0x3F0u | ((h & 0x03FFu) >> 5));
    const uint32_t b = (static_cast<uint32_t>(h) + 15u + ((h >> 5) & 1u)) >> 5;
    return b > 0x3DFu ? 0x3DFu : b;
}

inline uint32_t pack_r11g11b10f_from_f16(uint32_t rg, uint32_t ba) {
    return f16_to_uf11(static_cast<uint16_t>(rg & 0xFFFFu)) |
           (f16_to_uf11(static_cast<uint16_t>(rg >> 16)) << 11) |
           (f16_to_uf10(static_cast<uint16_t>(ba & 0xFFFFu)) << 22);
}

}  // namespace ttr
