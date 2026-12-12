// SPDX-License-Identifier: Apache-2.0

#include "ttraster/frame.h"

#include <cmath>
#include <cstring>

namespace ttr {

uint8_t quantize_unorm8(float v) {
    if (!(v > 0.0f)) {  // also catches NaN
        return 0;
    }
    if (v >= 1.0f) {
        return 255;
    }
    return static_cast<uint8_t>(std::floor(std::fmaf(v, 255.0f, 0.5f)));
}

uint32_t pack_rgba8(const float rgba[4]) {
    return static_cast<uint32_t>(quantize_unorm8(rgba[0])) | (static_cast<uint32_t>(quantize_unorm8(rgba[1])) << 8) |
           (static_cast<uint32_t>(quantize_unorm8(rgba[2])) << 16) |
           (static_cast<uint32_t>(quantize_unorm8(rgba[3])) << 24);
}

float srgb_to_linear(float s) {
    if (!(s > 0.0f)) return 0.0f;
    if (s >= 1.0f) return 1.0f;
    if (s <= 0.04045f) return s * (1.0f / 12.92f);
    return std::pow((s + 0.055f) * (1.0f / 1.055f), 2.4f);
}

float linear_to_srgb(float x) {
    if (!(x > 0.0f)) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    if (x <= 0.0031308f) return x * 12.92f;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

uint32_t pack_srgb8(const float rgba[4]) {
    const float enc[4] = {linear_to_srgb(rgba[0]), linear_to_srgb(rgba[1]), linear_to_srgb(rgba[2]), rgba[3]};
    return pack_rgba8(enc);
}

uint16_t float_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t au = u & 0x7FFFFFFFu;
    uint32_t h = 0u;
    if (au >= 0x47800000u) {
        h = (au > 0x7F800000u) ? 0x7E00u : 0x7C00u;
    } else if (au < 0x38800000u) {
        float af;
        std::memcpy(&af, &au, 4);
        const float sub = af + 0.5f;
        uint32_t su;
        std::memcpy(&su, &sub, 4);
        h = su - 0x3F000000u;
    } else {
        const uint32_t rb = 0x0FFFu + ((au >> 13) & 1u);
        h = ((au + rb) - 0x38000000u) >> 13;
    }
    return static_cast<uint16_t>(sign | h);
}

float f16_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t em = static_cast<uint32_t>(h) & 0x7FFFu;
    uint32_t fb = 0u;
    if (em >= 0x7C00u) {
        fb = 0x7F800000u | ((em & 0x03FFu) << 13);
    } else if (em < 0x0400u) {
        const uint32_t su = 0x3F000000u | em;
        float sf;
        std::memcpy(&sf, &su, 4);
        const float v = sf - 0.5f;
        std::memcpy(&fb, &v, 4);
    } else {
        fb = (em << 13) + 0x38000000u;
    }
    fb |= sign;
    float out;
    std::memcpy(&out, &fb, 4);
    return out;
}

uint32_t pack_f16_pair(float lo, float hi) {
    return static_cast<uint32_t>(float_to_f16(lo)) | (static_cast<uint32_t>(float_to_f16(hi)) << 16);
}

}  // namespace ttr
