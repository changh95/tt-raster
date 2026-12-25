// SPDX-License-Identifier: Apache-2.0

#include "tensix/shader_jit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "tensix/kernels/raster_layout.h"

namespace ttr {

using namespace shader;

namespace {

// Blackhole SFPU hardware constant registers and scratch register layout.
constexpr uint32_t kLregCount = 8;
constexpr uint32_t kLConst0 = 9;
constexpr uint32_t kLConst1 = 10;
constexpr uint32_t kLConstNeg1 = 11;
constexpr uint32_t kRegBase = 64;   // Dest slot 2 (kSlotG * 32)
constexpr uint32_t kKillReg = kMaxRegs;
constexpr uint32_t kTmpA = kKillReg + 1;
constexpr uint32_t kTmpB = kKillReg + 2;
constexpr uint32_t kTmpC = kKillReg + 3;
constexpr uint32_t kPairStride = 31;

// Native Blackhole .ttinsn encoding: rotate-left-by-2 of TT_OP(opcode, args).
inline uint32_t ttinsn(uint8_t op, uint32_t args) {
    const uint32_t w = (static_cast<uint32_t>(op) << 24) | (args & 0x00FFFFFFu);
    return (w << 2) | (w >> 30);
}

// RV32I encodings (used only for `ret` and optional helper calls).
constexpr uint32_t kRvRet = 0x00008067u;  // jalr x0, ra, 0
inline uint32_t rv_addi(uint32_t rd, uint32_t rs1, int32_t imm12) {
    return ((static_cast<uint32_t>(imm12) & 0xFFFu) << 20) | (rs1 << 15) | (rd << 7) | 0x13u;
}
inline uint32_t rv_lw(uint32_t rd, uint32_t rs1, int32_t imm12) {
    return ((static_cast<uint32_t>(imm12) & 0xFFFu) << 20) | (rs1 << 15) | (2u << 12) | (rd << 7) | 0x03u;
}
inline uint32_t rv_sw(uint32_t rs2, uint32_t rs1, int32_t imm12) {
    const uint32_t u = static_cast<uint32_t>(imm12) & 0xFFFu;
    return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (2u << 12) | ((u & 0x1Fu) << 7) | 0x23u;
}
inline uint32_t rv_jalr(uint32_t rd, uint32_t rs1) {
    return (rs1 << 15) | (rd << 7) | 0x67u;
}

inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline bool is_helper_op(uint32_t op) {
    switch (op) {
        case kOpEx2: case kOpLg2: case kOpSin: case kOpCos: case kOpTex: case kOpDdx: case kOpDdy: return true;
        default: return false;
    }
}

inline uint32_t rv_lui(uint32_t rd, uint32_t upper20) {
    return (upper20 << 12) | (rd << 7) | 0x37u;
}
inline void rv_emit_u32(std::vector<uint32_t>& code, uint32_t rd, uint32_t val) {
    if (val < 2048u) {
        code.push_back(rv_addi(rd, 0, static_cast<int32_t>(val)));
    } else {
        const uint32_t lo = val & 0xFFFu;
        const uint32_t hi = (val >> 12) + ((lo >= 2048u) ? 1u : 0u);
        code.push_back(rv_lui(rd, hi & 0xFFFFFu));
        if (lo != 0u) code.push_back(rv_addi(rd, rd, static_cast<int32_t>(lo)));
    }
}

// Helper op IDs matching `sh_jit_helper_dispatch` in ckernel_sfpu_shader.h.
inline uint32_t helper_id(uint32_t op) {
    switch (op) {
        case kOpRcp:  return 0u;
        case kOpRsq:  return 1u;
        case kOpSqrt: return 2u;
        case kOpEx2:  return 3u;
        case kOpLg2:  return 4u;
        case kOpSin:  return 5u;
        case kOpCos:  return 6u;
        case kOpTex:  return 7u;
        case kOpDdx:  return 8u;
        case kOpDdy:  return 9u;
        default: return 0xFFu;
    }
}

// Blackhole SFPU instruction emitter with automatic 2-cycle FPU->non-FPU RAW hazard tracking.
struct Emitter {
    std::vector<uint32_t> code;
    int last_2cyc_dst = -1;

    void emit_raw(uint32_t w) {
        code.push_back(w);
        last_2cyc_dst = -1;
    }

    void wait_lreg(uint32_t r) {
        if (last_2cyc_dst >= 0 && static_cast<uint32_t>(last_2cyc_dst) == r) {
            sfpnop();
        }
    }

    void sfpnop() {
        code.push_back(ttinsn(0x8Fu, 0u));
        last_2cyc_dst = -1;
    }

    // Dest row index for shader register offset `reg_off` relative to kRegBase (64).
    static uint32_t drow(uint32_t reg_off) { return 2u * (kRegBase + reg_off); }

    void sfpload(uint32_t lreg, uint32_t reg_off) {
        code.push_back(ttinsn(0x70u, (lreg << 20) | (0u << 16) | (7u << 13) | (drow(reg_off) & 0x1FFFu)));
        last_2cyc_dst = -1;
    }

    void sfpstore(uint32_t lreg, uint32_t reg_off) {
        // Blackhole hardware stalls SFPSTORE automatically on FPU RAW hazards.
        code.push_back(ttinsn(0x72u, (lreg << 20) | (0u << 16) | (7u << 13) | (drow(reg_off) & 0x1FFFu)));
        last_2cyc_dst = -1;
    }

    void sfploadi(uint32_t lreg, uint32_t mod0, uint32_t imm16) {
        code.push_back(ttinsn(0x71u, (lreg << 20) | (mod0 << 16) | (imm16 & 0xFFFFu)));
        last_2cyc_dst = -1;
    }

    void load_f32(uint32_t lreg, uint32_t bits) {
        if (bits == 0x00000000u) {
            sfpmov(kLConst0, lreg, 0);
        } else if (bits == 0x3F800000u) {
            sfpmov(kLConst1, lreg, 0);
        } else if (bits == 0xBF800000u) {
            sfpmov(kLConstNeg1, lreg, 0);
        } else if ((bits & 0xFFFFu) == 0u) {
            sfploadi(lreg, 0u /*FLOATB*/, bits >> 16);
        } else {
            sfploadi(lreg, 2u /*USHORT*/, bits & 0xFFFFu);
            sfploadi(lreg, 8u /*UPPER*/, bits >> 16);
        }
    }

    // 2-cycle FPU instructions (hardware stalls FPU->FPU and FPU->SFPSTORE; non-FPU readers call wait_lreg).
    void sfpmad(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t mod1 = 0u) {
        code.push_back(ttinsn(0x84u, (a << 16) | (b << 12) | (c << 8) | (d << 4) | mod1));
        last_2cyc_dst = static_cast<int>(d);
    }

    void sfpadd(uint32_t b, uint32_t c, uint32_t d, uint32_t mod1 = 0u) {
        // mod1=0: d = b + c; mod1=1: d = c - b
        code.push_back(ttinsn(0x85u, (kLConst1 << 16) | (b << 12) | (c << 8) | (d << 4) | mod1));
        last_2cyc_dst = static_cast<int>(d);
    }

    void sfpmul(uint32_t a, uint32_t b, uint32_t d, uint32_t mod1 = 0u) {
        code.push_back(ttinsn(0x86u, (a << 16) | (b << 12) | (kLConst0 << 8) | (d << 4) | mod1));
        last_2cyc_dst = static_cast<int>(d);
    }

    void sfpaddi(uint32_t bf16_imm16, uint32_t d) {
        code.push_back(ttinsn(0x75u, ((bf16_imm16 & 0xFFFFu) << 8) | (d << 4) | 0u));
        last_2cyc_dst = static_cast<int>(d);
    }

    // 1-cycle non-FPU SFPU instructions (must wait_lreg on any source read from a 2-cycle FPU op).
    void sfpmov(uint32_t src, uint32_t dst, uint32_t mod1 = 0u) {
        wait_lreg(src);
        code.push_back(ttinsn(0x7Cu, (src << 8) | (dst << 4) | mod1));
        last_2cyc_dst = -1;
    }

    void sfpabs(uint32_t src, uint32_t dst) {
        wait_lreg(src);
        code.push_back(ttinsn(0x7Du, (src << 8) | (dst << 4) | 1u /*FLOAT*/));
        last_2cyc_dst = -1;
    }

    void sfpsetsgn_imm0(uint32_t src, uint32_t dst) {
        wait_lreg(src);
        code.push_back(ttinsn(0x89u, (0u << 12) | (src << 8) | (dst << 4) | 1u));
        last_2cyc_dst = -1;
    }

    void sfpsetsgn_cpy(uint32_t mag_src, uint32_t dst_with_sign) {
        wait_lreg(mag_src);
        wait_lreg(dst_with_sign);
        code.push_back(ttinsn(0x89u, (0u << 12) | (mag_src << 8) | (dst_with_sign << 4) | 0u));
        last_2cyc_dst = -1;
    }

    void sfpexexp(uint32_t src, uint32_t dst) {
        wait_lreg(src);
        code.push_back(ttinsn(0x77u, (src << 8) | (dst << 4) | 0u /*DEBIAS*/));
        last_2cyc_dst = -1;
    }

    void sfpiadd_imm_cc_lt0(uint32_t dst, int32_t imm12) {
        wait_lreg(dst);
        code.push_back(ttinsn(0x79u, ((static_cast<uint32_t>(imm12) & 0xFFFu) << 12) | (dst << 8) | (dst << 4) | 1u));
        last_2cyc_dst = -1;
    }

    void sfpiadd_sub_nocc(uint32_t src_c, uint32_t dst) {
        // dst = src_c - dst (raw 32-bit int subtraction, no CC update: mod1 = 2 | 4 = 6)
        wait_lreg(src_c);
        wait_lreg(dst);
        code.push_back(ttinsn(0x79u, (0u << 12) | (src_c << 8) | (dst << 4) | 6u));
        last_2cyc_dst = -1;
    }

    void sfpshft_imm(uint32_t src_c, int32_t imm12, uint32_t dst) {
        // Logical shift of src_c by signed imm12 (negative = right shift) -> dst (mod1 = 5: SRC_LREGC | IMM).
        wait_lreg(src_c);
        code.push_back(ttinsn(0x7Au, ((static_cast<uint32_t>(imm12) & 0xFFFu) << 12) | (src_c << 8) | (dst << 4) | 5u));
        last_2cyc_dst = -1;
    }

    void sfparecip(uint32_t src_c, uint32_t dst) {
        // Blackhole 1-cycle FP32 reciprocal approximation (mod1 = 0: SFPARECIP_MOD1_RECIP).
        wait_lreg(src_c);
        code.push_back(ttinsn(0x99u, (src_c << 8) | (dst << 4) | 0u));
        last_2cyc_dst = static_cast<int>(dst);
    }

    void sfpsetcc(uint32_t src, uint32_t mod1) {
        wait_lreg(src);
        code.push_back(ttinsn(0x7Bu, (src << 8) | mod1));
        last_2cyc_dst = -1;
    }

    void sfpgt(uint32_t rhs_c, uint32_t lhs_dst) {
        // Sets CC to (lhs_dst > rhs_c) in FP32.
        wait_lreg(rhs_c);
        wait_lreg(lhs_dst);
        code.push_back(ttinsn(0x97u, (rhs_c << 8) | (lhs_dst << 4) | 1u));
        last_2cyc_dst = -1;
    }

    void sfple(uint32_t rhs_c, uint32_t lhs_dst) {
        // Sets CC to (lhs_dst <= rhs_c) in FP32.
        wait_lreg(rhs_c);
        wait_lreg(lhs_dst);
        code.push_back(ttinsn(0x96u, (rhs_c << 8) | (lhs_dst << 4) | 1u));
        last_2cyc_dst = -1;
    }

    void sfppushc() { code.push_back(ttinsn(0x87u, 0u)); last_2cyc_dst = -1; }
    void sfppopc()  { code.push_back(ttinsn(0x88u, 0u)); last_2cyc_dst = -1; }
    void sfpcompc() { code.push_back(ttinsn(0x8Bu, 0u)); last_2cyc_dst = -1; }
    void sfpencc_reset() { code.push_back(ttinsn(0x8Au, (3u << 12) | 10u)); last_2cyc_dst = -1; }

    void emit_sat(uint32_t d) {
        // clamp d to [0, 1], NaN -> 0 (matches apply_sat)
        sfpgt(kLConst0, d);       // CC = (d > 0.0f); false for <= 0 and NaN
        sfpcompc();
        sfpmov(kLConst0, d, 0);
        sfpencc_reset();
        sfpgt(kLConst1, d);       // CC = (d > 1.0f)
        sfpmov(kLConst1, d, 0);
        sfpencc_reset();
    }
};

// Scratch LREGs needed by a single-vector JIT op (besides live values across it).
uint32_t scratch_needed_x1(uint32_t op) {
    switch (op) {
        case kOpMov: return 2;
        case kOpAdd: case kOpMul: return 3;
        case kOpMad: return 4;
        case kOpMin: case kOpMax: return 3;
        case kOpFrc: case kOpFlr: return 4;   // d, a, t, e
        case kOpRcp: return 4;                // d, a, na, e
        case kOpRsq: case kOpSqrt: return 6;  // d, a, ax, hx, t, c15
        case kOpSlt: case kOpSge: case kOpSeq: case kOpSne: return 5;  // d, a, b, ta, tb
        case kOpCmp: case kOpSel: return 5;   // d, a, b, c, ta
        case kOpKill: return 1;
        default: return kLregCount;           // helper ops flush live LREGs
    }
}

uint32_t const_bits_with_mods(const ShaderProgram& p, uint32_t word) {
    const uint32_t ci = word & kSrcIndexMask;
    float v = ci < p.consts.size() ? p.consts[ci] : 0.0f;
    if (word & kSrcAbs) v = std::fabs(v);
    if (word & kSrcNeg) v = -v;
    return f32_bits(v);
}

bool is_hw_const_bits(uint32_t bits) {
    return bits == 0x00000000u || bits == 0x3F800000u || bits == 0xBF800000u;
}

uint32_t hw_const_lreg(uint32_t bits) {
    if (bits == 0x00000000u) return kLConst0;
    if (bits == 0x3F800000u) return kLConst1;
    return kLConstNeg1;
}

// Allocate a free LREG in [0..7] given an occupied bitmask.
int alloc_lreg(uint32_t& used_mask) {
    for (uint32_t r = 0; r < kLregCount; r++) {
        if ((used_mask & (1u << r)) == 0u) {
            used_mask |= (1u << r);
            return static_cast<int>(r);
        }
    }
    return -1;
}

// Emit single-vector (32-pixel) native Blackhole JIT code.
std::vector<uint32_t> compile_x1(const ShaderProgram& p) {
    const size_t n_instr = p.code.size();
    const size_t n_consts = p.consts.size();
    bool has_helpers = false;
    for (const ShaderInstr& in : p.code) {
        if (is_helper_op(instr_op(in.w[0]))) has_helpers = true;
    }

    // ---- 1. Reaching definitions & live ranges --------------------------------------------------
    std::vector<std::array<int32_t, 3>> reaching(n_instr, {-1, -1, -1});
    std::vector<int32_t> last_use(n_instr, -1), def_of(p.num_regs, -1);
    std::vector<bool> live_out(n_instr, false);
    std::vector<int32_t> c_first(n_consts, -1), c_last(n_consts, -1);
    std::vector<uint32_t> c_uses(n_consts, 0);

    for (size_t n = 0; n < n_instr; n++) {
        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        for (uint32_t k = 0; k < op_sources(op); k++) {
            if (in[1 + k] & kSrcConst) {
                const uint32_t ci = in[1 + k] & kSrcIndexMask;
                const bool has_mod = (in[1 + k] & (kSrcAbs | kSrcNeg)) != 0;
                if (ci < n_consts && !has_mod && !is_hw_const_bits(f32_bits(p.consts[ci]))) {
                    if (c_first[ci] < 0) c_first[ci] = static_cast<int32_t>(n);
                    c_last[ci] = static_cast<int32_t>(n);
                    c_uses[ci]++;
                }
                continue;
            }
            const uint32_t r = in[1 + k] & kSrcIndexMask;
            reaching[n][k] = r < def_of.size() ? def_of[r] : -1;
            if (reaching[n][k] >= 0) last_use[static_cast<size_t>(reaching[n][k])] = static_cast<int32_t>(n);
        }
        if (op == kOpTex) {
            const uint32_t fl = instr_flags(in[0]);
            if (fl & (kFlagTexLod | kFlagTexBias | kFlagTexShadow)) {
                const uint32_t lw = tex_lod_operand(in[3]);
                if (lw & kSrcConst) {
                    const uint32_t ci = lw & kSrcIndexMask;
                    if (ci < n_consts) {
                        if (c_first[ci] < 0) c_first[ci] = static_cast<int32_t>(n);
                        c_last[ci] = static_cast<int32_t>(n);
                        c_uses[ci]++;
                    }
                } else {
                    const uint32_t r = lw & kSrcIndexMask;
                    reaching[n][2] = r < def_of.size() ? def_of[r] : -1;
                    if (reaching[n][2] >= 0) last_use[static_cast<size_t>(reaching[n][2])] = static_cast<int32_t>(n);
                }
            }
            for (uint32_t c = 0; c < 4 && instr_dst(in[0]) + c < def_of.size(); c++) {
                def_of[instr_dst(in[0]) + c] = -1;
            }
        } else if (op_writes(op) && instr_dst(in[0]) < def_of.size()) {
            def_of[instr_dst(in[0])] = static_cast<int32_t>(n);
        }
    }
    for (uint32_t c = 0; c < 4; c++) {
        if (p.out_reg + c < def_of.size() && def_of[p.out_reg + c] >= 0) {
            live_out[static_cast<size_t>(def_of[p.out_reg + c])] = true;
        }
    }

    // ---- 2. LREG allocation across instructions (never spans a helper call) ---------------------
    std::vector<int> val_lreg(n_instr, -1);     // LREG holding result of instruction n (-1: Dest)
    std::vector<int> const_lreg(n_consts, -1);  // LREG holding hoisted constant ci (-1: inline load)
    std::vector<uint32_t> occ(n_instr, 0u);     // bitmask of pinned LREGs at instruction n
    std::vector<int32_t> max_live(n_instr, 0);
    for (size_t n = 0; n < n_instr; n++) {
        const uint32_t op = instr_op(p.code[n].w[0]);
        max_live[n] = is_helper_op(op) ? 0 : static_cast<int32_t>(kLregCount - scratch_needed_x1(op));
    }

    auto try_pin = [&](int32_t lo, int32_t hi) -> int {
        uint32_t union_mask = 0u;
        for (int32_t n = lo; n <= hi; n++) {
            const uint32_t used_cnt = static_cast<uint32_t>(__builtin_popcount(occ[static_cast<size_t>(n)]));
            if (static_cast<int32_t>(used_cnt) + 1 > max_live[static_cast<size_t>(n)]) return -1;
            union_mask |= occ[static_cast<size_t>(n)];
        }
        int reg = -1;
        for (uint32_t r = 0; r < kLregCount; r++) {
            if ((union_mask & (1u << r)) == 0u) {
                reg = static_cast<int>(r);
                break;
            }
        }
        if (reg < 0) return -1;
        for (int32_t n = lo; n <= hi; n++) occ[static_cast<size_t>(n)] |= (1u << reg);
        return reg;
    };

    // Pin short-lived SSA values first (same heuristic as shader_codegen.cpp).
    std::vector<size_t> order;
    for (size_t n = 0; n < n_instr; n++) {
        const uint32_t op = instr_op(p.code[n].w[0]);
        if (!is_helper_op(op) && op_writes(op) && last_use[n] > static_cast<int32_t>(n)) {
            order.push_back(n);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return (last_use[a] - static_cast<int32_t>(a)) < (last_use[b] - static_cast<int32_t>(b));
    });
    for (size_t d : order) {
        // Must fit across [d+1 .. last_use[d]-1], and not collide with pinned regs at d or last_use[d].
        const int reg = try_pin(static_cast<int32_t>(d) + 1, last_use[d] - 1);
        if (reg >= 0) {
            // Ensure reg is not already pinned at d or last_use[d]
            if (((occ[d] | occ[static_cast<size_t>(last_use[d])]) & (1u << reg)) == 0u) {
                val_lreg[d] = reg;
                occ[d] |= (1u << reg);
                occ[static_cast<size_t>(last_use[d])] |= (1u << reg);
            } else {
                // Roll back
                for (int32_t n = static_cast<int32_t>(d) + 1; n <= last_use[d] - 1; n++) {
                    occ[static_cast<size_t>(n)] &= ~(1u << reg);
                }
            }
        }
    }

    // Hoist heavily-used non-hardware constants into remaining free LREGs.
    std::vector<size_t> c_order;
    for (size_t ci = 0; ci < n_consts; ci++) {
        if (c_uses[ci] >= 2 && c_first[ci] < c_last[ci]) c_order.push_back(ci);
    }
    std::stable_sort(c_order.begin(), c_order.end(), [&](size_t a, size_t b) { return c_uses[a] > c_uses[b]; });
    for (size_t ci : c_order) {
        const int reg = try_pin(c_first[ci], c_last[ci]);
        if (reg >= 0) const_lreg[ci] = reg;
    }

    // ---- 3. Emit native Blackhole code ----------------------------------------------------------
    Emitter em;
    if (has_helpers) {
        em.emit_raw(rv_addi(2, 2, -16));   // addi sp, sp, -16
        em.emit_raw(rv_sw(1, 2, 12));      // sw ra, 12(sp)
        em.emit_raw(rv_sw(8, 2, 8));       // sw s0, 8(sp)
        em.emit_raw(rv_sw(9, 2, 4));       // sw s1, 4(sp)
        em.emit_raw(rv_addi(8, 10, 0));    // mv s0, a0 (const ShTri*)
        em.emit_raw(rv_addi(9, 11, 0));    // mv s1, a1 (const ShJitHelpers*)
    }

    for (size_t n = 0; n < n_instr; n++) {
        // Load hoisted constants entering live span at instruction n.
        for (size_t ci = 0; ci < n_consts; ci++) {
            if (const_lreg[ci] >= 0 && c_first[ci] == static_cast<int32_t>(n)) {
                em.load_f32(static_cast<uint32_t>(const_lreg[ci]), f32_bits(p.consts[ci]));
            }
        }

        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        const bool sat = (instr_flags(in[0]) & kFlagSat) != 0u;
        const uint32_t dst_reg = instr_dst(in[0]);
        uint32_t used = occ[n];

        bool oom_lreg = false;
        auto req_lreg = [&]() -> uint32_t {
            const int r = alloc_lreg(used);
            if (r < 0) {
                oom_lreg = true;
                return 0u;
            }
            return static_cast<uint32_t>(r);
        };

        auto load_src = [&](uint32_t k, bool must_be_writable = false) -> uint32_t {
            const uint32_t w = in[1 + k];
            const bool has_abs = (w & kSrcAbs) != 0u;
            const bool has_neg = (w & kSrcNeg) != 0u;
            if (w & kSrcConst) {
                const uint32_t ci = w & kSrcIndexMask;
                if (!has_abs && !has_neg && ci < n_consts && const_lreg[ci] >= 0) {
                    const uint32_t hr = static_cast<uint32_t>(const_lreg[ci]);
                    if (!must_be_writable) return hr;
                    const uint32_t tmp = req_lreg();
                    em.sfpmov(hr, tmp, 0);
                    return tmp;
                }
                const uint32_t bits = const_bits_with_mods(p, w);
                if (!must_be_writable && is_hw_const_bits(bits)) return hw_const_lreg(bits);
                const uint32_t tmp = req_lreg();
                em.load_f32(tmp, bits);
                return tmp;
            }
            const int32_t from = reaching[n][k];
            const bool cached = (from >= 0 && val_lreg[static_cast<size_t>(from)] >= 0);
            if (cached && !has_abs && !has_neg && !must_be_writable) {
                return static_cast<uint32_t>(val_lreg[static_cast<size_t>(from)]);
            }
            const uint32_t t = req_lreg();
            if (cached) {
                const uint32_t src = static_cast<uint32_t>(val_lreg[static_cast<size_t>(from)]);
                if (has_abs) {
                    em.sfpabs(src, t);
                    if (has_neg) em.sfpmov(t, t, 1u);
                } else if (has_neg) {
                    em.sfpmov(src, t, 1u);
                } else {
                    em.sfpmov(src, t, 0u);
                }
            } else {
                em.sfpload(t, w & kSrcIndexMask);
                if (has_abs) em.sfpabs(t, t);
                if (has_neg) em.sfpmov(t, t, 1u);
            }
            return t;
        };

        if (is_helper_op(op)) {
            if (op == kOpTex) {
                const uint32_t fl = instr_flags(in[0]);
                const uint32_t tex_mode = (fl & kFlagTexShadow) ? 3u : (fl & kFlagTexLod) ? 1u : (fl & kFlagTexBias) ? 2u : 0u;
                const uint32_t u = load_src(0);
                em.sfpstore(u, kTmpA);
                const uint32_t v = load_src(1);
                em.sfpstore(v, kTmpB);
                if (tex_mode != 0u) {
                    const uint32_t lw = tex_lod_operand(in[3]);
                    const uint32_t t = req_lreg();
                    const bool has_abs = (lw & kSrcAbs) != 0;
                    const bool has_neg = (lw & kSrcNeg) != 0;
                    if (lw & kSrcConst) {
                        const uint32_t ci = lw & kSrcIndexMask;
                        if (ci < n_consts && const_lreg[ci] >= 0) {
                            const uint32_t src = static_cast<uint32_t>(const_lreg[ci]);
                            if (has_abs) { em.sfpabs(src, t); if (has_neg) em.sfpmov(t, t, 1u); }
                            else if (has_neg) em.sfpmov(src, t, 1u);
                            else em.sfpmov(src, t, 0u);
                        } else {
                            em.load_f32(t, const_bits_with_mods(p, lw));
                        }
                    } else if (reaching[n][2] >= 0 && val_lreg[static_cast<size_t>(reaching[n][2])] >= 0) {
                        const uint32_t src = static_cast<uint32_t>(val_lreg[static_cast<size_t>(reaching[n][2])]);
                        if (has_abs) { em.sfpabs(src, t); if (has_neg) em.sfpmov(t, t, 1u); }
                        else if (has_neg) em.sfpmov(src, t, 1u);
                        else em.sfpmov(src, t, 0u);
                    } else {
                        em.sfpload(t, lw & kSrcIndexMask);
                        if (has_abs) em.sfpabs(t, t);
                        if (has_neg) em.sfpmov(t, t, 1u);
                    }
                    em.sfpstore(t, kTmpC);
                }
                const uint32_t samp = tex_sampler_id(in[3]);
                const uint32_t op_arg = 7u | (samp << 8) | (tex_mode << 16) | (sat ? (1u << 20) : 0u);
                em.emit_raw(rv_addi(10, 8, 0));                                   // mv a0, s0 (const ShTri*)
                rv_emit_u32(em.code, 11, op_arg);                                 // li a1, op_arg
                em.emit_raw(rv_addi(12, 0, static_cast<int32_t>(dst_reg)));       // li a2, dst_reg
                em.emit_raw(rv_addi(13, 0, 0));                                   // li a3, 0
                em.emit_raw(rv_jalr(1, 9));                                       // jalr ra, s1
            } else {
                const uint32_t a = load_src(0);
                em.sfpstore(a, kTmpA);
                em.emit_raw(rv_addi(10, 8, 0));                                   // mv a0, s0
                em.emit_raw(rv_addi(11, 0, static_cast<int32_t>(helper_id(op)))); // li a1, helper_id
                em.emit_raw(rv_addi(12, 0, static_cast<int32_t>(kRegBase + dst_reg))); // li a2, dst_row
                em.emit_raw(rv_addi(13, 0, static_cast<int32_t>(kRegBase + kTmpA)));   // li a3, src_row
                em.emit_raw(rv_jalr(1, 9));                                       // jalr ra, s1
                if (sat) {
                    em.sfpload(0, dst_reg);
                    em.emit_sat(0);
                    em.sfpstore(0, dst_reg);
                }
            }
            if (oom_lreg) return {};
            continue;
        }

        if (op == kOpKill) {
            const uint32_t a = load_src(0, true);
            em.sfpadd(a, kLConst0, a, 0);
            em.sfpsetcc(a, 0u /*LT0*/);
            em.sfpstore(kLConstNeg1, kKillReg);
            em.sfpencc_reset();
            continue;
        }

        // Destination LREG: pinned val_lreg[n] if allocated, else a fresh scratch LREG.
        const uint32_t d = (val_lreg[n] >= 0) ? static_cast<uint32_t>(val_lreg[n]) : req_lreg();
        switch (op) {
            case kOpMov: {
                const uint32_t a = load_src(0);
                if (a != d) em.sfpmov(a, d, 0);
                break;
            }
            case kOpAdd: {
                const uint32_t a = load_src(0);
                const uint32_t b = load_src(1);
                em.sfpadd(a, b, d, 0);
                break;
            }
            case kOpMul: {
                const uint32_t a = load_src(0);
                const uint32_t b = load_src(1);
                em.sfpmul(a, b, d, 0);
                break;
            }
            case kOpMad: {
                const uint32_t a = load_src(0);
                const uint32_t b = load_src(1);
                const uint32_t c = load_src(2);
                em.sfpmad(a, b, c, d, 0);
                break;
            }
            case kOpMin: {
                const uint32_t a = load_src(0);
                const uint32_t b = load_src(1);
                if (a != d) em.sfpmov(a, d, 0);
                em.sfpgt(b, d);           // d (== a, writable L0..L7) > b  <=>  b < a
                em.sfpmov(b, d, 0);
                em.sfpencc_reset();
                break;
            }
            case kOpMax: {
                const uint32_t a = load_src(0);
                const uint32_t b = load_src(1, true);   // must be L0..L7 for sfpgt lreg_dest
                if (a != d) em.sfpmov(a, d, 0);
                em.sfpgt(a, b);           // b > a
                em.sfpmov(b, d, 0);
                em.sfpencc_reset();
                break;
            }
            case kOpFrc:
            case kOpFlr: {
                const uint32_t a = load_src(0);
                const uint32_t t = req_lreg();
                const uint32_t e = req_lreg();
                em.sfpadd(a, kLConst0, d, 0);        // d = a + 0.0f
                em.sfpsetsgn_imm0(d, t);             // t = |d| (auto-waits for d)
                em.sfpaddi(0x4B00u, t);              // t += 2^23
                em.sfpaddi(0xCB00u, t);              // t -= 2^23
                em.sfpexexp(d, e);                   // e = unbiased exp(d)
                em.sfpiadd_imm_cc_lt0(e, -23);       // CC = (e < 23)
                em.sfpmov(d, e, 0);
                em.sfpsetsgn_cpy(t, e);              // e = copysgn(t, d)
                em.sfppushc();
                em.sfpgt(d, e);                      // CC &= (e > d)
                em.sfpadd(e, kLConstNeg1, e, 0);     // e -= 1.0f
                em.sfppopc();
                if (op == kOpFrc) {
                    em.sfpadd(e, d, d, 1);           // d = d - e
                    em.sfpcompc();
                    em.sfpmov(kLConst0, d, 0);       // else 0.0f
                } else {
                    em.sfpmov(e, d, 0);              // d = e (else unchanged)
                }
                em.sfpencc_reset();
                break;
            }
            case kOpRcp: {
                const uint32_t a = load_src(0);
                const uint32_t na = req_lreg();
                const uint32_t e = req_lreg();
                em.sfpabs(a, na);
                em.sfparecip(na, d);
                em.sfpmov(na, na, 1u);                // na = -|a| (also covers sfparecip latency)
                em.sfpmad(na, d, kLConst1, e, 0);     // e = 1 - |a| * d
                em.sfpmad(d, e, d, d, 0);             // d = d + d * e (Newton 1)
                em.sfpmad(na, d, kLConst1, e, 0);
                em.sfpmad(d, e, d, d, 0);             // d = d + d * e (Newton 2)
                em.sfpmov(a, e, 0);
                em.sfpsetsgn_cpy(d, e);               // e = copysgn(d, a)
                em.sfpmov(e, d, 0);
                em.sfpsetcc(na, 6u /*EQ0*/);          // if |a| == 0 -> +inf
                em.sfploadi(d, 0u /*FLOATB*/, 0x7F80u);
                em.sfpencc_reset();
                break;
            }
            case kOpRsq:
            case kOpSqrt: {
                const uint32_t a = load_src(0);
                const uint32_t ax = req_lreg();
                const uint32_t hx = req_lreg();
                const uint32_t t = req_lreg();
                const uint32_t c15 = req_lreg();
                em.sfpabs(a, ax);
                em.sfpshft_imm(ax, -1, t);            // t = bits(|a|) >> 1
                em.load_f32(d, 0x5f3759dfu);
                em.sfpiadd_sub_nocc(d, t);            // t = 0x5f3759df - (i >> 1)
                em.sfpmov(t, d, 0);                   // d = y0
                em.sfploadi(hx, 0u /*FLOATB*/, 0xBF00u);  // -0.5f
                em.sfploadi(c15, 0u /*FLOATB*/, 0x3FC0u); //  1.5f
                em.sfpmul(ax, hx, hx, 0);             // hx = -0.5f * |a|
                for (int step = 0; step < 3; step++) {
                    em.sfpmul(d, d, t, 0);            // t = y * y
                    em.sfpmad(hx, t, c15, t, 0);      // t = 1.5 - 0.5*|a|*y^2
                    em.sfpmul(d, t, d, 0);            // y = y * t
                }
                if (op == kOpSqrt) {
                    em.sfpmul(ax, d, d, 0);           // d = |a| * rsq(|a|)
                    em.sfpsetcc(ax, 6u /*EQ0*/);
                    em.sfpmov(kLConst0, d, 0);
                    em.sfpencc_reset();
                }
                break;
            }
            case kOpSlt:
            case kOpSge:
            case kOpSeq:
            case kOpSne: {
                const uint32_t a = load_src(0);
                const uint32_t b = load_src(1);
                const uint32_t ta = req_lreg();
                const uint32_t tb = req_lreg();
                em.sfpadd(a, kLConst0, ta, 0);
                em.sfpadd(b, kLConst0, tb, 0);
                em.sfpmov(kLConst0, d, 0);           // fills tb delay slot
                if (op == kOpSlt) {
                    em.sfpgt(ta, tb);                // tb > ta <=> a < b
                } else if (op == kOpSge) {
                    em.sfple(ta, tb);                // tb <= ta <=> a >= b
                } else {
                    em.sfpiadd_sub_nocc(ta, tb);     // tb = ta - tb (exact bits)
                    em.sfpsetcc(tb, op == kOpSeq ? 6u /*EQ0*/ : 2u /*NE0*/);
                }
                em.sfpmov(kLConst1, d, 0);
                em.sfpencc_reset();
                break;
            }
            case kOpCmp:
            case kOpSel: {
                const uint32_t a = load_src(0);
                const uint32_t b = load_src(1);
                const uint32_t c = load_src(2);
                const uint32_t ta = req_lreg();
                em.sfpadd(a, kLConst0, ta, 0);
                if (c != d) em.sfpmov(c, d, 0);      // fills ta delay slot
                em.sfpsetcc(ta, op == kOpCmp ? 0u /*LT0*/ : 2u /*NE0*/);
                em.sfpmov(b, d, 0);
                em.sfpencc_reset();
                break;
            }
            default:
                return {};
        }

        if (oom_lreg) return {};
        if (sat) em.emit_sat(d);
        if (val_lreg[n] < 0 || live_out[n]) {
            em.sfpstore(d, dst_reg);
        }
    }

    if (has_helpers) {
        em.emit_raw(rv_lw(1, 2, 12));      // lw ra, 12(sp)
        em.emit_raw(rv_lw(8, 2, 8));       // lw s0, 8(sp)
        em.emit_raw(rv_lw(9, 2, 4));       // lw s1, 4(sp)
        em.emit_raw(rv_addi(2, 2, 16));    // addi sp, sp, 16
    }
    em.emit_raw(kRvRet);
    return em.code;
}

// Emit 2-vector lockstep (64-pixel) native Blackhole JIT code for pure ALU shaders
// (num_regs <= 30, !uses_kill, !uses_textures, no helper calls).
// Interleaves Add/Mul/Mad/Frc/Flr across vectors 0 and 1 so 2-cycle FPU latencies vanish completely
// and hoisted constants are shared by both vectors.
std::vector<uint32_t> compile_x2(const ShaderProgram& p) {
    if (p.num_regs > 30 || p.uses_kill() || p.uses_textures()) return {};
    for (const ShaderInstr& in : p.code) {
        const uint32_t op = instr_op(in.w[0]);
        if (is_helper_op(op) || op == kOpRcp || op == kOpRsq || op == kOpSqrt) return {};
    }

    const size_t n_instr = p.code.size();
    const size_t n_consts = p.consts.size();
    std::vector<std::array<int32_t, 3>> reaching(n_instr, {-1, -1, -1});
    std::vector<int32_t> last_use(n_instr, -1), def_of(p.num_regs, -1);
    std::vector<bool> live_out(n_instr, false);
    std::vector<int32_t> c_first(n_consts, -1), c_last(n_consts, -1);
    std::vector<uint32_t> c_uses(n_consts, 0);

    for (size_t n = 0; n < n_instr; n++) {
        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        for (uint32_t k = 0; k < op_sources(op); k++) {
            if (in[1 + k] & kSrcConst) {
                const uint32_t ci = in[1 + k] & kSrcIndexMask;
                const bool has_mod = (in[1 + k] & (kSrcAbs | kSrcNeg)) != 0;
                if (ci < n_consts && !has_mod && !is_hw_const_bits(f32_bits(p.consts[ci]))) {
                    if (c_first[ci] < 0) c_first[ci] = static_cast<int32_t>(n);
                    c_last[ci] = static_cast<int32_t>(n);
                    c_uses[ci]++;
                }
                continue;
            }
            const uint32_t r = in[1 + k] & kSrcIndexMask;
            reaching[n][k] = r < def_of.size() ? def_of[r] : -1;
            if (reaching[n][k] >= 0) last_use[static_cast<size_t>(reaching[n][k])] = static_cast<int32_t>(n);
        }
        if (op_writes(op) && instr_dst(in[0]) < def_of.size()) def_of[instr_dst(in[0])] = static_cast<int32_t>(n);
    }
    for (uint32_t c = 0; c < 4; c++) {
        if (p.out_reg + c < def_of.size() && def_of[p.out_reg + c] >= 0) live_out[static_cast<size_t>(def_of[p.out_reg + c])] = true;
    }

    auto is_x2_op = [](uint32_t op) {
        return op == kOpMov || op == kOpAdd || op == kOpMul || op == kOpMad || op == kOpFrc || op == kOpFlr;
    };
    auto scratch_x2 = [](uint32_t op) -> uint32_t {
        switch (op) {
            case kOpMov: return 2;
            case kOpAdd: case kOpMul: return 4;
            case kOpMad: return 5;       // a0,a1,b0/c0... (shared const saves 1)
            case kOpFrc: case kOpFlr: return 5;  // d0, d1, t0, t1, e
            default: return scratch_needed_x1(op);
        }
    };

    // Pin paired SSA values (2 LREGs per value: v0, v1) and shared constants (1 LREG!).
    std::vector<std::array<int, 2>> val_lreg(n_instr, {-1, -1});
    std::vector<int> const_lreg(n_consts, -1);
    std::vector<uint32_t> occ(n_instr, 0u);
    std::vector<int32_t> max_live(n_instr, 0);
    for (size_t n = 0; n < n_instr; n++) {
        max_live[n] = static_cast<int32_t>(kLregCount - scratch_x2(instr_op(p.code[n].w[0])));
    }

    // Hoist shared constants first (huge win in x2: 1 LREG feeds BOTH vectors!).
    std::vector<size_t> c_order;
    for (size_t ci = 0; ci < n_consts; ci++) {
        if (c_uses[ci] >= 2 && c_first[ci] < c_last[ci]) c_order.push_back(ci);
    }
    std::stable_sort(c_order.begin(), c_order.end(), [&](size_t a, size_t b) { return c_uses[a] > c_uses[b]; });
    for (size_t ci : c_order) {
        uint32_t um = 0u;
        bool fits = true;
        for (int32_t n = c_first[ci]; n <= c_last[ci]; n++) {
            if (static_cast<int32_t>(__builtin_popcount(occ[static_cast<size_t>(n)])) + 1 > max_live[static_cast<size_t>(n)]) {
                fits = false;
                break;
            }
            um |= occ[static_cast<size_t>(n)];
        }
        if (!fits) continue;
        for (uint32_t r = 0; r < kLregCount; r++) {
            if ((um & (1u << r)) == 0u) {
                const_lreg[ci] = static_cast<int>(r);
                for (int32_t n = c_first[ci]; n <= c_last[ci]; n++) occ[static_cast<size_t>(n)] |= (1u << r);
                break;
            }
        }
    }

    // Pin short-lived paired SSA values (needs 2 LREGs across [d .. last_use[d]]).
    std::vector<size_t> order;
    for (size_t n = 0; n < n_instr; n++) {
        if (op_writes(instr_op(p.code[n].w[0])) && last_use[n] > static_cast<int32_t>(n)) order.push_back(n);
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return (last_use[a] - static_cast<int32_t>(a)) < (last_use[b] - static_cast<int32_t>(b));
    });
    for (size_t d : order) {
        uint32_t um = occ[d] | occ[static_cast<size_t>(last_use[d])];
        bool fits = true;
        for (int32_t n = static_cast<int32_t>(d) + 1; n < last_use[d]; n++) {
            if (static_cast<int32_t>(__builtin_popcount(occ[static_cast<size_t>(n)])) + 2 > max_live[static_cast<size_t>(n)]) {
                fits = false;
                break;
            }
            um |= occ[static_cast<size_t>(n)];
        }
        if (!fits) continue;
        int r0 = -1, r1 = -1;
        for (uint32_t r = 0; r < kLregCount; r++) {
            if ((um & (1u << r)) == 0u) {
                if (r0 < 0) r0 = static_cast<int>(r);
                else { r1 = static_cast<int>(r); break; }
            }
        }
        if (r0 >= 0 && r1 >= 0) {
            val_lreg[d] = {r0, r1};
            const uint32_t bm = (1u << r0) | (1u << r1);
            for (int32_t n = static_cast<int32_t>(d); n <= last_use[d]; n++) occ[static_cast<size_t>(n)] |= bm;
        }
    }

    Emitter em;
    for (size_t n = 0; n < n_instr; n++) {
        for (size_t ci = 0; ci < n_consts; ci++) {
            if (const_lreg[ci] >= 0 && c_first[ci] == static_cast<int32_t>(n)) {
                em.load_f32(static_cast<uint32_t>(const_lreg[ci]), f32_bits(p.consts[ci]));
            }
        }
        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        const bool sat = (instr_flags(in[0]) & kFlagSat) != 0u;
        const uint32_t dst_reg = instr_dst(in[0]);
        uint32_t used = occ[n];

        auto load_vec_src = [&](uint32_t k, uint32_t vec, uint32_t& mask) -> int {
            const uint32_t w = in[1 + k];
            const bool has_abs = (w & kSrcAbs) != 0u;
            const bool has_neg = (w & kSrcNeg) != 0u;
            if (w & kSrcConst) {
                const uint32_t ci = w & kSrcIndexMask;
                if (!has_abs && !has_neg && ci < n_consts && const_lreg[ci] >= 0) return const_lreg[ci];
                const uint32_t bits = const_bits_with_mods(p, w);
                if (is_hw_const_bits(bits)) return static_cast<int>(hw_const_lreg(bits));
                const int tmp = alloc_lreg(mask);
                if (tmp < 0) return -1;
                em.load_f32(static_cast<uint32_t>(tmp), bits);
                return tmp;
            }
            const int32_t from = reaching[n][k];
            const bool cached = (from >= 0 && val_lreg[static_cast<size_t>(from)][vec] >= 0);
            if (cached && !has_abs && !has_neg) return val_lreg[static_cast<size_t>(from)][vec];
            const int tmp = alloc_lreg(mask);
            if (tmp < 0) return -1;
            const uint32_t t = static_cast<uint32_t>(tmp);
            if (cached) {
                const uint32_t src = static_cast<uint32_t>(val_lreg[static_cast<size_t>(from)][vec]);
                if (has_abs) { em.sfpabs(src, t); if (has_neg) em.sfpmov(t, t, 1u); }
                else if (has_neg) em.sfpmov(src, t, 1u);
                else em.sfpmov(src, t, 0u);
            } else {
                em.sfpload(t, vec * kPairStride + (w & kSrcIndexMask));
                if (has_abs) em.sfpabs(t, t);
                if (has_neg) em.sfpmov(t, t, 1u);
            }
            return tmp;
        };

        const int d0_i = (val_lreg[n][0] >= 0) ? val_lreg[n][0] : alloc_lreg(used);
        const int d1_i = (val_lreg[n][1] >= 0) ? val_lreg[n][1] : alloc_lreg(used);
        if (d0_i < 0 || d1_i < 0) return {};
        const uint32_t d0 = static_cast<uint32_t>(d0_i), d1 = static_cast<uint32_t>(d1_i);

        bool did_interleaved = false;
        const size_t saved_len = em.code.size();
        const int saved_2cyc = em.last_2cyc_dst;
        if (is_x2_op(op)) {
            uint32_t m_try = used;
            if (op == kOpMov) {
                const int a0 = load_vec_src(0, 0, m_try);
                const int a1 = (in[1] & kSrcConst) ? a0 : load_vec_src(0, 1, m_try);
                if (a0 >= 0 && a1 >= 0) {
                    if (static_cast<uint32_t>(a0) != d0) em.sfpmov(static_cast<uint32_t>(a0), d0, 0);
                    if (static_cast<uint32_t>(a1) != d1) em.sfpmov(static_cast<uint32_t>(a1), d1, 0);
                    did_interleaved = true;
                }
            } else if (op == kOpAdd || op == kOpMul) {
                const int a0 = load_vec_src(0, 0, m_try);
                const int a1 = (in[1] & kSrcConst) ? a0 : load_vec_src(0, 1, m_try);
                const int b0 = load_vec_src(1, 0, m_try);
                const int b1 = (in[2] & kSrcConst) ? b0 : load_vec_src(1, 1, m_try);
                if (a0 >= 0 && a1 >= 0 && b0 >= 0 && b1 >= 0) {
                    if (op == kOpAdd) {
                        em.sfpadd(static_cast<uint32_t>(a0), static_cast<uint32_t>(b0), d0, 0);
                        em.sfpadd(static_cast<uint32_t>(a1), static_cast<uint32_t>(b1), d1, 0);
                    } else {
                        em.sfpmul(static_cast<uint32_t>(a0), static_cast<uint32_t>(b0), d0, 0);
                        em.sfpmul(static_cast<uint32_t>(a1), static_cast<uint32_t>(b1), d1, 0);
                    }
                    did_interleaved = true;
                }
            } else if (op == kOpMad) {
                const int a0 = load_vec_src(0, 0, m_try);
                const int a1 = (in[1] & kSrcConst) ? a0 : load_vec_src(0, 1, m_try);
                const int b0 = load_vec_src(1, 0, m_try);
                const int b1 = (in[2] & kSrcConst) ? b0 : load_vec_src(1, 1, m_try);
                const int c0 = load_vec_src(2, 0, m_try);
                const int c1 = (in[3] & kSrcConst) ? c0 : load_vec_src(2, 1, m_try);
                if (a0 >= 0 && a1 >= 0 && b0 >= 0 && b1 >= 0 && c0 >= 0 && c1 >= 0) {
                    em.sfpmad(static_cast<uint32_t>(a0), static_cast<uint32_t>(b0), static_cast<uint32_t>(c0), d0, 0);
                    em.sfpmad(static_cast<uint32_t>(a1), static_cast<uint32_t>(b1), static_cast<uint32_t>(c1), d1, 0);
                    did_interleaved = true;
                }
            } else if (op == kOpFrc || op == kOpFlr) {
                // Allocate t0, t1, e (3 temp LREGs alongside d0, d1).
                const int t0_i = alloc_lreg(m_try);
                const int t1_i = alloc_lreg(m_try);
                const int e_i = alloc_lreg(m_try);
                if (t0_i >= 0 && t1_i >= 0 && e_i >= 0) {
                    // Load a0 into d0, a1 into d1 (uses zero extra LREGs!).
                    auto load_into = [&](uint32_t vec, uint32_t dst_l) {
                        const uint32_t w = in[1];
                        const bool has_abs = (w & kSrcAbs) != 0u, has_neg = (w & kSrcNeg) != 0u;
                        if (w & kSrcConst) {
                            em.load_f32(dst_l, const_bits_with_mods(p, w));
                            return;
                        }
                        const int32_t from = reaching[n][0];
                        if (from >= 0 && val_lreg[static_cast<size_t>(from)][vec] >= 0) {
                            const uint32_t sr = static_cast<uint32_t>(val_lreg[static_cast<size_t>(from)][vec]);
                            if (has_abs) { em.sfpabs(sr, dst_l); if (has_neg) em.sfpmov(dst_l, dst_l, 1u); }
                            else if (has_neg) em.sfpmov(sr, dst_l, 1u);
                            else if (sr != dst_l) em.sfpmov(sr, dst_l, 0u);
                        } else {
                            em.sfpload(dst_l, vec * kPairStride + (w & kSrcIndexMask));
                            if (has_abs) em.sfpabs(dst_l, dst_l);
                            if (has_neg) em.sfpmov(dst_l, dst_l, 1u);
                        }
                    };
                    load_into(0, d0);
                    load_into(1, d1);
                    const uint32_t t0 = static_cast<uint32_t>(t0_i);
                    const uint32_t t1 = static_cast<uint32_t>(t1_i);
                    const uint32_t e = static_cast<uint32_t>(e_i);
                    // Interleaved +0, setsgn, +2^23, -2^23: zero pipeline stalls!
                    em.sfpadd(d0, kLConst0, d0, 0);
                    em.sfpadd(d1, kLConst0, d1, 0);
                    em.sfpsetsgn_imm0(d0, t0);
                    em.sfpsetsgn_imm0(d1, t1);
                    em.sfpaddi(0x4B00u, t0);
                    em.sfpaddi(0x4B00u, t1);
                    em.sfpaddi(0xCB00u, t0);
                    em.sfpaddi(0xCB00u, t1);
                    auto finish_one = [&](uint32_t dv, uint32_t tv) {
                        em.sfpexexp(dv, e);
                        em.sfpiadd_imm_cc_lt0(e, -23);
                        em.sfpmov(dv, e, 0);
                        em.sfpsetsgn_cpy(tv, e);
                        em.sfppushc();
                        em.sfpgt(dv, e);
                        em.sfpadd(e, kLConstNeg1, e, 0);
                        em.sfppopc();
                        if (op == kOpFrc) {
                            em.sfpadd(e, dv, dv, 1);
                            em.sfpcompc();
                            em.sfpmov(kLConst0, dv, 0);
                        } else {
                            em.sfpmov(e, dv, 0);
                        }
                        em.sfpencc_reset();
                    };
                    finish_one(d0, t0);
                    finish_one(d1, t1);
                    did_interleaved = true;
                }
            }
        }

        if (!did_interleaved) {
            em.code.resize(saved_len);
            em.last_2cyc_dst = saved_2cyc;
            // Sequential fallback per vector for Min/Max/Slt/Sge/Seq/Sne/Cmp/Sel or tight Mad.
            for (uint32_t vec = 0; vec < 2; vec++) {
                uint32_t m = used;
                const uint32_t dv = vec == 0 ? d0 : d1;
                auto lsrc = [&](uint32_t k) -> int { return load_vec_src(k, vec, m); };
                if (op == kOpMov) {
                    const int a = lsrc(0);
                    if (a < 0) return {};
                    if (static_cast<uint32_t>(a) != dv) em.sfpmov(static_cast<uint32_t>(a), dv, 0);
                } else if (op == kOpAdd || op == kOpMul) {
                    const int a = lsrc(0), b = lsrc(1);
                    if (a < 0 || b < 0) return {};
                    if (op == kOpAdd) em.sfpadd(static_cast<uint32_t>(a), static_cast<uint32_t>(b), dv, 0);
                    else em.sfpmul(static_cast<uint32_t>(a), static_cast<uint32_t>(b), dv, 0);
                } else if (op == kOpMad) {
                    const int a = lsrc(0), b = lsrc(1), c = lsrc(2);
                    if (a < 0 || b < 0 || c < 0) return {};
                    em.sfpmad(static_cast<uint32_t>(a), static_cast<uint32_t>(b), static_cast<uint32_t>(c), dv, 0);
                } else if (op == kOpMin || op == kOpMax) {
                    const int a = lsrc(0), b = lsrc(1);
                    if (a < 0 || b < 0) return {};
                    if (static_cast<uint32_t>(a) != dv) em.sfpmov(static_cast<uint32_t>(a), dv, 0);
                    if (op == kOpMin) {
                        em.sfpgt(static_cast<uint32_t>(b), dv);
                        em.sfpmov(static_cast<uint32_t>(b), dv, 0);
                    } else {
                        uint32_t bw = static_cast<uint32_t>(b);
                        if (bw >= kLregCount) {
                            const int bt = alloc_lreg(m);
                            if (bt < 0) return {};
                            em.sfpmov(bw, static_cast<uint32_t>(bt), 0);
                            bw = static_cast<uint32_t>(bt);
                        }
                        em.sfpgt(dv, bw);
                        em.sfpmov(bw, dv, 0);
                    }
                    em.sfpencc_reset();
                } else if (op == kOpSlt || op == kOpSge || op == kOpSeq || op == kOpSne) {
                    const int a = lsrc(0), b = lsrc(1), ta = alloc_lreg(m), tb = alloc_lreg(m);
                    if (a < 0 || b < 0 || ta < 0 || tb < 0) return {};
                    em.sfpadd(static_cast<uint32_t>(a), kLConst0, static_cast<uint32_t>(ta), 0);
                    em.sfpadd(static_cast<uint32_t>(b), kLConst0, static_cast<uint32_t>(tb), 0);
                    em.sfpmov(kLConst0, dv, 0);
                    if (op == kOpSlt) em.sfpgt(static_cast<uint32_t>(ta), static_cast<uint32_t>(tb));
                    else if (op == kOpSge) em.sfple(static_cast<uint32_t>(ta), static_cast<uint32_t>(tb));
                    else {
                        em.sfpiadd_sub_nocc(static_cast<uint32_t>(ta), static_cast<uint32_t>(tb));
                        em.sfpsetcc(static_cast<uint32_t>(tb), op == kOpSeq ? 6u : 2u);
                    }
                    em.sfpmov(kLConst1, dv, 0);
                    em.sfpencc_reset();
                } else if (op == kOpCmp || op == kOpSel) {
                    const int a = lsrc(0), b = lsrc(1), c = lsrc(2), ta = alloc_lreg(m);
                    if (a < 0 || b < 0 || c < 0 || ta < 0) return {};
                    em.sfpadd(static_cast<uint32_t>(a), kLConst0, static_cast<uint32_t>(ta), 0);
                    if (static_cast<uint32_t>(c) != dv) em.sfpmov(static_cast<uint32_t>(c), dv, 0);
                    em.sfpsetcc(static_cast<uint32_t>(ta), op == kOpCmp ? 0u : 2u);
                    em.sfpmov(static_cast<uint32_t>(b), dv, 0);
                    em.sfpencc_reset();
                } else {
                    return {};
                }
            }
        }

        if (sat) {
            em.emit_sat(d0);
            em.emit_sat(d1);
        }
        if (val_lreg[n][0] < 0 || live_out[n]) {
            em.sfpstore(d0, dst_reg);
            em.sfpstore(d1, kPairStride + dst_reg);
        }
    }

    em.emit_raw(kRvRet);
    return em.code;
}

}  // namespace

std::vector<uint32_t> jit_compile_shader(const ShaderProgram& p, bool pair_x2) {
    if (p.code.empty()) return {};
    return pair_x2 ? compile_x2(p) : compile_x1(p);
}

}  // namespace ttr
