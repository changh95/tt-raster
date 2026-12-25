// SPDX-License-Identifier: Apache-2.0

#include "tensix/shader_codegen.h"

#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstdio>

namespace ttr {

using namespace shader;

namespace {

struct Writer {
    std::string out;
    void line(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(buf, sizeof buf, fmt, ap);
        va_end(ap);
        out += buf;
        out += '\n';
    }
};

// `sfpi::vFloat <name> = operand;` with the modifiers (absolute value first, then negate). `local` is the name of the local variable
// that holds the register's value (or hoisted constant), or empty: then it is read from its Dest row or cached scalar constant.
void operand(Writer& w, const char* name, uint32_t word, const std::string& local, const std::string& const_local, uint32_t reg_off = 0) {
    const uint32_t idx = word & kSrcIndexMask;
    const bool has_mod = (word & (kSrcAbs | kSrcNeg)) != 0;
    if (word & kSrcConst) {
        if (!const_local.empty()) {
            if (!has_mod) {
                w.line("        const sfpi::vFloat& %s = %s;", name, const_local.c_str());
                return;
            }
            w.line("        sfpi::vFloat %s = %s;", name, const_local.c_str());
        } else {
            w.line("        sfpi::vFloat %s = cf%u;", name, idx);
        }
    } else if (!local.empty()) {
        if (!has_mod) {
            w.line("        const sfpi::vFloat& %s = %s;", name, local.c_str());
            return;
        }
        w.line("        sfpi::vFloat %s = %s;", name, local.c_str());
    } else {
        w.line("        sfpi::vFloat %s = sfpi::dst_reg[kRegBase + %u];", name, reg_off + idx);
    }
    if (word & kSrcAbs) w.line("        %s = sfpi::abs(%s);", name, name);
    if (word & kSrcNeg) w.line("        %s = -%s;", name, name);
}

// Local registers (LREGs) an instruction needs while it runs, besides the values live across it: its operands, its result and the
// temporaries of the helper it expands to (peak live values in ckernel_sfpu_shader.h, with one spare). The SFPU has 8 and the compiler
// cannot spill a vector ("too few lregs to hold live values"), so the allocator below keeps a value in a local variable across
// instructions only while all of these fit. The numbers are estimates; a kernel that still fails to build is retried with
// level 1 (no values kept across instructions) and then with the interpreter.
uint32_t temporaries(uint32_t op) {
    switch (op) {
        case kOpMin: case kOpMax: case kOpCmp: case kOpSel: case kOpKill: return 2;   // a predicated block copies values
        case kOpSlt: case kOpSge: case kOpSeq: case kOpSne: return 3;
        case kOpFrc: case kOpFlr: return 3;
        case kOpRcp: case kOpRsq: case kOpSin: case kOpCos: return 4;
        case kOpSqrt: case kOpEx2: return 5;
        case kOpLg2: return 6;
        case kOpTex: case kOpDdx: case kOpDdy: return 7;   // flushes all live LREGs to Dest across helper
        default: return 0;
    }
}

bool needs_zero_init(uint32_t op) {
    return op == kOpSlt || op == kOpSge || op == kOpSeq || op == kOpSne;
}

constexpr uint32_t kLocalRegisters = 7;   // of the 8, one is kept free for the compiler

// The instruction's computation on a, b, c into d: the interpreter's case bodies (ckernel_sfpu_shader.h, sh_run).
const char* body(uint32_t op) {
    switch (op) {
        case kOpMov: return "d = a;";
        case kOpAdd: return "d = a + b;";
        case kOpMul: return "d = a * b;";
        case kOpMad: return "d = a * b + c;";
        case kOpMin: return "d = a; v_if (b < a) { d = b; } v_endif;";
        case kOpMax: return "d = a; v_if (b > a) { d = b; } v_endif;";
        case kOpFrc: return "d = sh_frc_any(a);";
        case kOpFlr: return "d = sh_floor_any(a);";
        case kOpRcp: return "d = sh_rcp(a);";
        case kOpRsq: return "d = sh_rsq(sfpi::abs(a));";
        case kOpSqrt: return "sfpi::vFloat x = sfpi::abs(a); d = x * sh_rsq(x); v_if (x == 0.0f) { d = 0.0f; } v_endif;";
        case kOpEx2: return "d = sh_ex2(a);";
        case kOpLg2: return "d = sh_lg2(a);";
        case kOpSin: return "d = sh_sin_folded(sh_reduce(a));";
        case kOpCos: return "d = sh_sin_folded(sh_reduce(a) + 1.57079633f);";
        // Compares normalize -0 first (add +0), see the interpreter.
        case kOpSlt: return "sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x < y) { d = 1.0f; } v_endif;";
        case kOpSge: return "sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x >= y) { d = 1.0f; } v_endif;";
        case kOpSeq: return "sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x == y) { d = 1.0f; } v_endif;";
        case kOpSne: return "sfpi::vFloat x = a + 0.0f, y = b + 0.0f; v_if (x != y) { d = 1.0f; } v_endif;";
        case kOpCmp: return "sfpi::vFloat x = a + 0.0f; d = c; v_if (x < 0.0f) { d = b; } v_endif;";
        case kOpSel: return "sfpi::vFloat x = a + 0.0f; d = c; v_if (x != 0.0f) { d = b; } v_endif;";
        case kOpKill: return "sfpi::vFloat x = a + 0.0f; v_if (x < 0.0f) { sfpi::dst_reg[kRegBase + kKillReg] = -1.0f; } v_endif;";
        default: return "";
    }
}

void program(Writer& w, const ShaderProgram& p, uint32_t index, uint32_t level) {
    const size_t n_instr = p.code.size();
    w.line("// Program %u: %zu instructions, %u registers, level %u.", index, n_instr, p.num_regs, level);
    w.line("__attribute__((always_inline)) inline void sh_prog_%u(const ShTri& s) {", index);
    w.line("    using namespace ttr::shader;");

    // ---- Which values stay in local variables (level 2) ----------------------------------------------------------------
    // reaching[n][k]: the instruction whose result source k of instruction n reads (-1: an input or an unwritten register).
    // last_use[d]: the last instruction that reads the result of d. live_out[d]: d is the final value of an output register.
    std::vector<std::array<int32_t, 3>> reaching(n_instr, {-1, -1, -1});
    std::vector<int32_t> last_use(n_instr, -1), def_of(p.num_regs, -1);
    std::vector<bool> live_out(n_instr, false);
    // A product that is added to something in a later instruction must not stay in a local variable: the kernels are built with
    // -ffast-math, which lets the compiler fuse `x * y` and the following `+ z` into one multiply-add with a single rounding. The CPU
    // reference rounds the product first (that is what the instruction means), and the interpreter cannot fuse because the product goes
    // through Dest in between. Through Dest it stays here too.
    std::vector<bool> fusible(n_instr, false);
    // Track constant usage (first use, last use, count) so frequently reused constants can stay in SFPU LREGs
    // (avoiding repeated runtime SFPLOADI builds on RISC-V) and all constants are read non-volatile once.
    const size_t n_consts = p.consts.size();
    std::vector<int32_t> c_first(n_consts, -1), c_last(n_consts, -1);
    std::vector<uint32_t> c_uses(n_consts, 0);
    for (size_t n = 0; n < n_instr; n++) {
        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        for (uint32_t k = 0; k < op_sources(op); k++) {
            if (in[1 + k] & kSrcConst) {
                const uint32_t ci = in[1 + k] & kSrcIndexMask;
                if (ci < n_consts) {
                    if (c_first[ci] < 0) c_first[ci] = static_cast<int32_t>(n);
                    c_last[ci] = static_cast<int32_t>(n);
                    c_uses[ci]++;
                }
                continue;
            }
            const uint32_t r = in[1 + k] & kSrcIndexMask;
            reaching[n][k] = r < def_of.size() ? def_of[r] : -1;
            if (reaching[n][k] >= 0) last_use[static_cast<size_t>(reaching[n][k])] = static_cast<int32_t>(n);
            if (reaching[n][k] >= 0 && (op == kOpAdd || (op == kOpMad && k == 2))) fusible[static_cast<size_t>(reaching[n][k])] = true;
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
        if (p.out_reg + c < def_of.size() && def_of[p.out_reg + c] >= 0) live_out[static_cast<size_t>(def_of[p.out_reg + c])] = true;
    }
    std::vector<bool> local(n_instr, false);
    std::vector<bool> const_local(n_consts, false);
    if (level >= 2) {
        // Registers free for values that are live across instruction n: what is left after its own needs.
        std::vector<int32_t> room(n_instr), across(n_instr, 0);
        for (size_t n = 0; n < n_instr; n++) {
            const uint32_t op = instr_op(p.code[n].w[0]);
            const uint32_t need = op_sources(op) + temporaries(op) + (op_writes(op) ? 1 : 0);
            room[n] = static_cast<int32_t>(kLocalRegisters) - static_cast<int32_t>(need);
        }
        std::vector<size_t> order;
        for (size_t n = 0; n < n_instr; n++) {
            const uint32_t op = instr_op(p.code[n].w[0]);
            if (op != kOpTex && op_writes(op) && last_use[n] > static_cast<int32_t>(n) && !(op == kOpMul && fusible[n])) order.push_back(n);
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return last_use[x] - static_cast<int32_t>(x) < last_use[y] - static_cast<int32_t>(y); });
        for (size_t d : order) {
            bool fits = true;
            for (int32_t n = static_cast<int32_t>(d) + 1; n < last_use[d] && fits; n++) fits = across[n] + 1 <= room[n];
            if (!fits) continue;
            local[d] = true;
            for (int32_t n = static_cast<int32_t>(d) + 1; n < last_use[d]; n++) across[n]++;
        }
        // Hoist frequently used constants into SFPU LREGs when spare registers remain across their live span.
        std::vector<size_t> c_order;
        for (size_t ci = 0; ci < n_consts; ci++) {
            if (c_uses[ci] >= 2 && c_first[ci] < c_last[ci]) c_order.push_back(ci);
        }
        std::stable_sort(c_order.begin(), c_order.end(), [&](size_t a, size_t b) { return c_uses[a] > c_uses[b]; });
        for (size_t ci : c_order) {
            bool fits = true;
            for (int32_t n = c_first[ci]; n <= c_last[ci] && fits; n++) fits = across[n] + 1 <= room[n];
            if (!fits) continue;
            const_local[ci] = true;
            for (int32_t n = c_first[ci]; n <= c_last[ci]; n++) across[n]++;
        }
    }

    // ---- Emit ---------------------------------------------------------------------------------------------------------
    for (size_t ci = 0; ci < n_consts; ci++) {
        if (c_uses[ci] > 0 && !const_local[ci]) {
            w.line("    const float cf%zu = s.consts[%zu];", ci, ci);
        }
    }
    for (size_t n = 0; n < n_instr; n++) {
        for (size_t ci = 0; ci < n_consts; ci++) {
            if (const_local[ci] && c_first[ci] == static_cast<int32_t>(n)) {
                w.line("    sfpi::vFloat kc%zu = s.consts[%zu];", ci, ci);
            }
        }
        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        const uint32_t sources = op_sources(op);
        w.line("    // %zu", n);
        if (op == kOpDdx || op == kOpDdy) {
            w.line("    {");
            const int32_t from = reaching[n][0];
            const uint32_t ci = in[1] & kSrcIndexMask;
            const std::string cloc = (in[1] & kSrcConst) && ci < n_consts && const_local[ci] ? "kc" + std::to_string(ci) : std::string();
            operand(w, "a", in[1], from >= 0 && local[static_cast<size_t>(from)] ? "d" + std::to_string(from) : std::string(), cloc);
            w.line("        sfpi::dst_reg[kRegBase + kTmpC] = a;");
            w.line("        sh_deriv_vec(kRegBase + %uu, kRegBase + kTmpC, s.vec_idx, %uu);",
                   instr_dst(in[0]), op == kOpDdy ? 1u : 0u);
            if (instr_flags(in[0]) & kFlagSat) {
                w.line("        sfpi::dst_reg[kRegBase + %uu] = sh_sat(sfpi::dst_reg[kRegBase + %uu]);", instr_dst(in[0]), instr_dst(in[0]));
            }
            w.line("    }");
            continue;
        }
        if (op == kOpTex) {
            const uint32_t fl = instr_flags(in[0]);
            const uint32_t tex_mode = (fl & kFlagTexShadow) ? 3u : (fl & kFlagTexLod) ? 1u : (fl & kFlagTexBias) ? 2u : 0u;
            w.line("    {");
            const char* names[2] = {"a", "b"};
            for (uint32_t k = 0; k < 2; k++) {
                const int32_t from = reaching[n][k];
                const uint32_t ci = in[1 + k] & kSrcIndexMask;
                const std::string cloc = (in[1 + k] & kSrcConst) && ci < n_consts && const_local[ci] ? "kc" + std::to_string(ci) : std::string();
                operand(w, names[k], in[1 + k], from >= 0 && local[static_cast<size_t>(from)] ? "d" + std::to_string(from) : std::string(), cloc);
            }
            if (tex_mode != 0u) {
                const uint32_t lw = tex_lod_operand(in[3]);
                const int32_t from = reaching[n][2];
                const uint32_t ci = lw & kSrcIndexMask;
                const std::string cloc = (lw & kSrcConst) && ci < n_consts && const_local[ci] ? "kc" + std::to_string(ci) : std::string();
                operand(w, "l", lw, from >= 0 && local[static_cast<size_t>(from)] ? "d" + std::to_string(from) : std::string(), cloc);
                w.line("        sfpi::dst_reg[kRegBase + kTmpC] = l;");
            }
            w.line("        sh_tex2d(s, %uu, a, b, %uu, %s, %uu);", instr_dst(in[0]), tex_sampler_id(in[3]),
                   (fl & kFlagSat) ? "true" : "false", tex_mode);
            w.line("    }");
            continue;
        }
        const std::string dname = "d" + std::to_string(n);
        if (op_writes(op)) {
            if (needs_zero_init(op)) w.line("    sfpi::vFloat %s = 0.0f;", dname.c_str());
            else w.line("    sfpi::vFloat %s;", dname.c_str());
        }
        w.line("    {");
        if (op_writes(op)) w.line("        sfpi::vFloat& d = %s;", dname.c_str());
        const char* names[3] = {"a", "b", "c"};
        for (uint32_t k = 0; k < sources; k++) {
            const int32_t from = reaching[n][k];
            const uint32_t ci = in[1 + k] & kSrcIndexMask;
            const std::string cloc = (in[1 + k] & kSrcConst) && ci < n_consts && const_local[ci] ? "kc" + std::to_string(ci) : std::string();
            // A result that stayed local is read from its variable, anything else from Dest. An instruction that reads the same
            // register as two operands is fine: the variable is copied.
            operand(w, names[k], in[1 + k], from >= 0 && local[static_cast<size_t>(from)] ? "d" + std::to_string(from) : std::string(), cloc);
        }
        w.line("        %s", body(op));
        if (op_writes(op) && (instr_flags(in[0]) & kFlagSat)) w.line("        d = sh_sat(d);");
        w.line("    }");
        // Results that are read from Dest later, and the output registers, are stored; a value that only local readers use is not.
        if (op_writes(op) && (!local[n] || live_out[n])) w.line("    sfpi::dst_reg[kRegBase + %u] = %s;", instr_dst(in[0]), dname.c_str());
    }
    w.line("}");
    w.line("");
}

bool interleaved_x2_op(uint32_t op) {
    return op == kOpMov || op == kOpAdd || op == kOpMul || op == kOpMad || op == kOpFrc || op == kOpFlr;
}

uint32_t need_x2(uint32_t op) {
    switch (op) {
        case kOpMov: return 3;
        case kOpAdd: case kOpMul: return 4;
        case kOpMad: return 5;
        case kOpFrc: case kOpFlr: return 6;  // x0, x1, t0, t1, m/e0 -> leaves 1 LREG for a shared constant
        default: return op_sources(op) + temporaries(op) + (op_writes(op) ? 1 : 0);  // sequential v0 then v1
    }
}

// Emit a 2-vector lockstep variant (64 pixels) for shaders with num_regs <= 30 and no Kill:
// interleaves Add/Mul/Mad/Frc/Flr across vectors 0 and 1 to hide 2-cycle SFPU latency and shares
// hoisted constants across both vectors. Dest slots for vector 1 are offset by kPairRegStride (31).
void program_x2(Writer& w, const ShaderProgram& p, uint32_t index) {
    const size_t n_instr = p.code.size();
    const size_t n_consts = p.consts.size();
    w.line("// Program %u (2-vector lockstep): %zu instructions, %u registers.", index, n_instr, p.num_regs);
    w.line("__attribute__((always_inline)) inline void sh_prog_%u_x2(const ShTri& s) {", index);
    w.line("    using namespace ttr::shader;");

    std::vector<std::array<int32_t, 3>> reaching(n_instr, {-1, -1, -1});
    std::vector<int32_t> last_use(n_instr, -1), def_of(p.num_regs, -1);
    std::vector<bool> live_out(n_instr, false), fusible(n_instr, false);
    std::vector<int32_t> c_first(n_consts, -1), c_last(n_consts, -1);
    std::vector<uint32_t> c_uses(n_consts, 0);

    for (size_t n = 0; n < n_instr; n++) {
        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        for (uint32_t k = 0; k < op_sources(op); k++) {
            if (in[1 + k] & kSrcConst) {
                const uint32_t ci = in[1 + k] & kSrcIndexMask;
                if (ci < n_consts) {
                    if (c_first[ci] < 0) c_first[ci] = static_cast<int32_t>(n);
                    c_last[ci] = static_cast<int32_t>(n);
                    c_uses[ci]++;
                }
                continue;
            }
            const uint32_t r = in[1 + k] & kSrcIndexMask;
            reaching[n][k] = r < def_of.size() ? def_of[r] : -1;
            if (reaching[n][k] >= 0) last_use[static_cast<size_t>(reaching[n][k])] = static_cast<int32_t>(n);
            if (reaching[n][k] >= 0 && (op == kOpAdd || (op == kOpMad && k == 2))) fusible[static_cast<size_t>(reaching[n][k])] = true;
        }
        if (op_writes(op) && instr_dst(in[0]) < def_of.size()) def_of[instr_dst(in[0])] = static_cast<int32_t>(n);
    }
    for (uint32_t c = 0; c < 4; c++) {
        if (p.out_reg + c < def_of.size() && def_of[p.out_reg + c] >= 0) live_out[static_cast<size_t>(def_of[p.out_reg + c])] = true;
    }

    // Reserve LREGs: hoist shared constants first (1 LREG serves 64 pixels!), then allocate 2-LREG local pairs.
    std::vector<int32_t> room(n_instr), across(n_instr, 0);
    for (size_t n = 0; n < n_instr; n++) {
        room[n] = static_cast<int32_t>(kLocalRegisters) - static_cast<int32_t>(need_x2(instr_op(p.code[n].w[0])));
    }
    std::vector<bool> const_local(n_consts, false), local(n_instr, false);
    std::vector<size_t> c_order;
    for (size_t ci = 0; ci < n_consts; ci++) {
        if (c_uses[ci] >= 2 && c_first[ci] < c_last[ci]) c_order.push_back(ci);
    }
    std::stable_sort(c_order.begin(), c_order.end(), [&](size_t a, size_t b) { return c_uses[a] > c_uses[b]; });
    for (size_t ci : c_order) {
        bool fits = true;
        for (int32_t n = c_first[ci]; n <= c_last[ci] && fits; n++) fits = across[n] + 1 <= room[n];
        if (!fits) continue;
        const_local[ci] = true;
        for (int32_t n = c_first[ci]; n <= c_last[ci]; n++) across[n]++;
    }
    std::vector<size_t> order;
    for (size_t n = 0; n < n_instr; n++) {
        const uint32_t op = instr_op(p.code[n].w[0]);
        if (op_writes(op) && last_use[n] > static_cast<int32_t>(n) && !(op == kOpMul && fusible[n])) order.push_back(n);
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
        return last_use[x] - static_cast<int32_t>(x) < last_use[y] - static_cast<int32_t>(y);
    });
    for (size_t d : order) {
        bool fits = true;
        for (int32_t n = static_cast<int32_t>(d) + 1; n < last_use[d] && fits; n++) fits = across[n] + 2 <= room[n];
        if (!fits) continue;
        local[d] = true;
        for (int32_t n = static_cast<int32_t>(d) + 1; n < last_use[d]; n++) across[n] += 2;
    }

    for (size_t ci = 0; ci < n_consts; ci++) {
        if (c_uses[ci] > 0 && !const_local[ci]) w.line("    const float cf%zu = s.consts[%zu];", ci, ci);
    }
    constexpr uint32_t kStride = 31;  // must match kPairRegStride in ckernel_sfpu_shader.h
    for (size_t n = 0; n < n_instr; n++) {
        for (size_t ci = 0; ci < n_consts; ci++) {
            if (const_local[ci] && c_first[ci] == static_cast<int32_t>(n)) {
                w.line("    sfpi::vFloat kc%zu = s.consts[%zu];", ci, ci);
            }
        }
        const uint32_t* in = p.code[n].w;
        const uint32_t op = instr_op(in[0]);
        const uint32_t sources = op_sources(op);
        const bool sat = (instr_flags(in[0]) & kFlagSat) != 0;
        const std::string d0 = "d" + std::to_string(n) + "_0";
        const std::string d1 = "d" + std::to_string(n) + "_1";
        w.line("    // %zu", n);
        if (op_writes(op)) {
            if (needs_zero_init(op)) {
                w.line("    sfpi::vFloat %s = 0.0f;", d0.c_str());
                w.line("    sfpi::vFloat %s = 0.0f;", d1.c_str());
            } else {
                w.line("    sfpi::vFloat %s;", d0.c_str());
                w.line("    sfpi::vFloat %s;", d1.c_str());
            }
        }
        auto emit_src = [&](const char* nm, uint32_t k, uint32_t vec) {
            const int32_t from = reaching[n][k];
            const uint32_t ci = in[1 + k] & kSrcIndexMask;
            const std::string cloc = (in[1 + k] & kSrcConst) && ci < n_consts && const_local[ci] ? "kc" + std::to_string(ci) : std::string();
            const std::string loc = from >= 0 && local[static_cast<size_t>(from)]
                                        ? ("d" + std::to_string(from) + (vec == 0 ? "_0" : "_1"))
                                        : std::string();
            operand(w, nm, in[1 + k], loc, cloc, vec == 0 ? 0u : kStride);
        };
        if (interleaved_x2_op(op)) {
            w.line("    {");
            const char* n0[3] = {"a0", "b0", "c0"};
            const char* n1[3] = {"a1", "b1", "c1"};
            for (uint32_t k = 0; k < sources; k++) {
                emit_src(n0[k], k, 0);
                emit_src(n1[k], k, 1);
            }
            switch (op) {
                case kOpMov: w.line("        %s = a0; %s = a1;", d0.c_str(), d1.c_str()); break;
                case kOpAdd: w.line("        %s = a0 + b0; %s = a1 + b1;", d0.c_str(), d1.c_str()); break;
                case kOpMul: w.line("        %s = a0 * b0; %s = a1 * b1;", d0.c_str(), d1.c_str()); break;
                case kOpMad: w.line("        %s = a0 * b0 + c0; %s = a1 * b1 + c1;", d0.c_str(), d1.c_str()); break;
                case kOpFrc: w.line("        sh_frc_any_x2(a0, a1, %s, %s);", d0.c_str(), d1.c_str()); break;
                case kOpFlr: w.line("        sh_floor_any_x2(a0, a1, %s, %s);", d0.c_str(), d1.c_str()); break;
                default: break;
            }
            if (sat) {
                w.line("        %s = sh_sat(%s); %s = sh_sat(%s);", d0.c_str(), d0.c_str(), d1.c_str(), d1.c_str());
            }
            w.line("    }");
        } else {
            const char* names[3] = {"a", "b", "c"};
            for (uint32_t vec = 0; vec < 2; vec++) {
                w.line("    {");
                if (op_writes(op)) w.line("        sfpi::vFloat& d = %s;", vec == 0 ? d0.c_str() : d1.c_str());
                for (uint32_t k = 0; k < sources; k++) emit_src(names[k], k, vec);
                w.line("        %s", body(op));
                if (op_writes(op) && sat) w.line("        d = sh_sat(d);");
                w.line("    }");
            }
        }
        if (op_writes(op) && (!local[n] || live_out[n])) {
            w.line("    sfpi::dst_reg[kRegBase + %u] = %s;", instr_dst(in[0]), d0.c_str());
            w.line("    sfpi::dst_reg[kRegBase + %u] = %s;", kStride + instr_dst(in[0]), d1.c_str());
        }
    }
    w.line("}");
    w.line("");
}

}  // namespace

uint32_t estimate_compiled_bytes(const ShaderProgram& p) {
    uint32_t bytes = 64;
    for (const ShaderInstr& in : p.code) {
        const uint32_t op = instr_op(in.w[0]);
        uint32_t b = 48;
        switch (op) {
            case kOpMin: case kOpMax: case kOpKill: b = 80; break;
            case kOpFrc: case kOpFlr: b = 180; break;
            case kOpRcp: b = 200; break;
            case kOpRsq: b = 140; break;
            case kOpSqrt: b = 180; break;
            case kOpEx2: b = 400; break;
            case kOpLg2: b = 450; break;
            case kOpSin: case kOpCos: b = 500; break;
            case kOpTex: b = 900; break;
            default: break;
        }
        if (instr_flags(in.w[0]) & kFlagSat) b += 60;
        bytes += b;
    }
    return bytes;
}

std::string generate_shader_header(const std::vector<ShaderProgram>& programs, const CodegenOptions& options, uint32_t* compiled) {
    Writer w;
    w.line("// Generated by ttr::generate_shader_header (core/src/tensix/shader_codegen.cpp). Included inside namespace ckernel::sfpu.");
    std::vector<uint32_t> chosen;
    std::vector<uint32_t> chosen_x2;
    uint32_t bytes = 0;
    for (uint32_t i = 0; i < programs.size() && chosen.size() < options.max_programs; i++) {
        if (programs[i].code.size() < options.min_instructions) continue;
        const uint32_t est = estimate_compiled_bytes(programs[i]);
        if (bytes + est > options.max_code_bytes) continue;   // does not fit: the interpreter runs it
        bytes += est;
        chosen.push_back(i);
    }
    // Emit 2-vector lockstep variants when code budget permits (level >= 2, num_regs <= 30, no Kill).
    // Cap x2 emission at 4 programs / 160 KiB so giant stress-test sets do not stall GCC LTO.
    if (options.level >= 2) {
        const uint32_t x2_cap = std::min<uint32_t>(options.max_code_bytes, 160000u);
        for (uint32_t i : chosen) {
            if (chosen_x2.size() >= 4) break;
            const ShaderProgram& p = programs[i];
            if (p.num_regs > 30 || p.uses_kill() || p.uses_textures()) continue;
            const uint32_t est_x2 = estimate_compiled_bytes(p) * 2u;
            if (bytes + est_x2 > x2_cap) continue;
            bytes += est_x2;
            chosen_x2.push_back(i);
        }
    }
    for (uint32_t i : chosen) program(w, programs[i], i, options.level);
    for (uint32_t i : chosen_x2) program_x2(w, programs[i], i);
    w.line("__attribute__((always_inline)) inline void sh_dispatch(const ShTri& s) {");
    w.line("    switch (s.prog) {");
    for (uint32_t i : chosen) w.line("        case %u: sh_prog_%u(s); break;", i, i);
    w.line("        default: sh_run(s); break;");
    w.line("    }");
    w.line("}");
    w.line("__attribute__((always_inline)) inline bool sh_has_pair(uint32_t prog) {");
    if (chosen_x2.empty()) {
        w.line("    (void)prog; return false;");
    } else {
        w.line("    switch (prog) {");
        for (uint32_t i : chosen_x2) w.line("        case %u: return true;", i);
        w.line("        default: return false;");
        w.line("    }");
    }
    w.line("}");
    w.line("__attribute__((always_inline)) inline void sh_dispatch_x2(const ShTri& s) {");
    if (chosen_x2.empty()) {
        w.line("    (void)s;");
    } else {
        w.line("    switch (s.prog) {");
        for (uint32_t i : chosen_x2) w.line("        case %u: sh_prog_%u_x2(s); break;", i, i);
        w.line("        default: break;");
        w.line("    }");
    }
    w.line("}");
    if (compiled) *compiled = static_cast<uint32_t>(chosen.size());
    return w.out;
}

}  // namespace ttr
