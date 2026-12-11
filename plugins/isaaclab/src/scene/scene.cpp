// SPDX-License-Identifier: Apache-2.0

#include "scene/scene.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "ttraster/parallel.h"
#include "ttraster/shader.h"
#include "ttraster/trace.h"

namespace ttr::scene {

using Clock = std::chrono::steady_clock;
namespace {

// Run fn(i) for i in [0, n) on up to `threads` threads (0 = all hardware threads) of the shared pool.
template <typename Fn>
void parallel_for(uint32_t n, size_t threads, Fn fn) {
    ::ttr::parallel_for(n, threads, [&](size_t i) { fn(static_cast<uint32_t>(i)); });
}

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
    double x = 0, y = 0, z = 0;
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 normalize(V3 a) {
    const double l = std::sqrt(dot(a, a));
    return l > 0 ? a * (1.0 / l) : V3{0, 0, 1};
}

void conjugate(const double q[4], double out[4]) {
    out[0] = -q[0]; out[1] = -q[1]; out[2] = -q[2]; out[3] = q[3];
}

void quat_to_mat3(const double q[4], double R[3][3]) {
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double xw = x * w, yw = y * w, zw = z * w;
    R[0][0] = 1.0 - 2.0 * (yy + zz); R[0][1] = 2.0 * (xy - zw);       R[0][2] = 2.0 * (xz + yw);
    R[1][0] = 2.0 * (xy + zw);       R[1][1] = 1.0 - 2.0 * (xx + zz); R[1][2] = 2.0 * (yz - xw);
    R[2][0] = 2.0 * (xz - yw);       R[2][1] = 2.0 * (yz + xw);       R[2][2] = 1.0 - 2.0 * (xx + yy);
}

inline V3 mat3_mul(const double R[3][3], V3 v) {
    return {R[0][0] * v.x + R[0][1] * v.y + R[0][2] * v.z,
            R[1][0] * v.x + R[1][1] * v.y + R[1][2] * v.z,
            R[2][0] * v.x + R[2][1] * v.y + R[2][2] * v.z};
}

void mat3_mul_mat3(const double A[3][3], const double B[3][3], double C[3][3]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
        }
    }
}

void push_vertex(Mesh& m, V3 p, V3 n) {
    m.position.insert(m.position.end(), {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)});
    m.normal.insert(m.normal.end(), {static_cast<float>(n.x), static_cast<float>(n.y), static_cast<float>(n.z)});
}

// A latitude-longitude surface: `rings` + 1 rows of `segments` + 1 vertices, outward counter-clockwise.
// pos(theta, phi) and normal come from the callbacks.
template <typename PosFn, typename NrmFn>
Mesh make_lat_long(int rings, int segments, PosFn pos, NrmFn nrm) {
    Mesh m;
    for (int r = 0; r <= rings; r++) {
        for (int s = 0; s <= segments; s++) {
            const double theta = static_cast<double>(r) / rings;      // 0 at +z pole, 1 at -z pole
            const double phi = 2.0 * kPi * static_cast<double>(s) / segments;
            push_vertex(m, pos(theta, phi), nrm(theta, phi));
        }
    }
    for (int r = 0; r < rings; r++) {
        for (int s = 0; s < segments; s++) {
            const uint32_t a = static_cast<uint32_t>(r * (segments + 1) + s), b = a + 1;
            const uint32_t c = a + static_cast<uint32_t>(segments + 1), d = c + 1;
            // Rows run from +z to -z and phi increases counter-clockwise seen from +z, so (a, c, b) faces outward.
            m.index.insert(m.index.end(), {a, c, b, b, c, d});
        }
    }
    return m;
}

}  // namespace

float srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
float linear_to_srgb(float l) {
    l = std::min(1.0f, std::max(0.0f, l));
    return l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
}

namespace {

// The per-pixel version of the vertex lighting below: inputs n (3, interpolated world normal) and the linear albedo (3);
// colour = sRGB(albedo * (ambient(n.z) + max(0, n.L))), with the sRGB curve as a select between its linear segment and
// 1.055 * l^(1/2.4) - 0.055. Constants: the light direction (towards the light).
ShaderProgram make_lit_shader(const double L[3]) {
    using shader::kOpAdd; using shader::kOpEx2; using shader::kOpLg2; using shader::kOpMad; using shader::kOpMax;
    using shader::kOpMov; using shader::kOpMul; using shader::kOpRsq; using shader::kOpSel; using shader::kOpSge;
    ShaderBuilder b(6);
    auto K = [&](double v) { return b.constant(static_cast<float>(v)); };
    const auto n0 = b.in(0), n1 = b.in(1), n2 = b.in(2);
    uint32_t len2 = b.emit(kOpMul, n0, n0);
    b.emit_to(kOpMad, len2, n1, n1, b.reg(len2));
    b.emit_to(kOpMad, len2, n2, n2, b.reg(len2));
    const uint32_t inv = b.emit(kOpRsq, b.reg(len2));
    uint32_t ndl = b.emit(kOpMul, n0, K(L[0]));
    b.emit_to(kOpMad, ndl, n1, K(L[1]), b.reg(ndl));
    b.emit_to(kOpMad, ndl, n2, K(L[2]), b.reg(ndl));
    b.emit_to(kOpMul, ndl, b.reg(ndl), b.reg(inv));
    b.emit_to(kOpMax, ndl, b.reg(ndl), K(0.0));
    const uint32_t h = b.emit(kOpMul, n2, b.reg(inv));                       // nz of the unit normal
    b.emit_to(kOpMad, h, b.reg(h), K(0.5), K(0.5));                           // hemisphere weight
    uint32_t amb_rg = b.emit(kOpMad, b.reg(h), K(0.15), K(0.05));           // (0.4 h + 0.1 (1 - h)) * 0.5
    uint32_t amb_b = b.emit(kOpMad, b.reg(h), K(0.165), K(0.06));           // (0.45 h + 0.12 (1 - h)) * 0.5
    b.emit_to(kOpAdd, amb_rg, b.reg(amb_rg), b.reg(ndl));
    b.emit_to(kOpAdd, amb_b, b.reg(amb_b), b.reg(ndl));
    const uint32_t out = b.alloc4();
    for (uint32_t c = 0; c < 3; c++) {
        const uint32_t lin = b.emit(kOpMul, b.in(3 + c), b.reg(c == 2 ? amb_b : amb_rg), {0}, true);   // clamped to [0, 1]
        uint32_t pw = b.emit(kOpMax, b.reg(lin), K(1e-6));                    // keeps log2 finite; the linear branch wins below
        b.emit_to(kOpLg2, pw, b.reg(pw));
        b.emit_to(kOpMul, pw, b.reg(pw), K(1.0 / 2.4));
        b.emit_to(kOpEx2, pw, b.reg(pw));
        b.emit_to(kOpMad, pw, b.reg(pw), K(1.055), K(-0.055));
        const uint32_t lo = b.emit(kOpMul, b.reg(lin), K(12.92));
        const uint32_t use_lo = b.emit(kOpSge, K(0.0031308), b.reg(lin));
        b.emit_to(kOpSel, out + c, b.reg(use_lo), b.reg(lo), b.reg(pw));
    }
    b.emit_to(kOpMov, out + 3, K(1.0));
    return b.finish(out);
}

}  // namespace

Mesh make_box(float hx, float hy, float hz) {
    Mesh m;
    // Six faces, four vertices each, with the face normal.
    struct Face { V3 n, u, v; };  // u x v = n
    const Face faces[6] = {
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
        {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},
        {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, -1}, {0, 1, 0}, {1, 0, 0}}};
    const V3 h{hx, hy, hz};
    for (const Face& f : faces) {
        const uint32_t base = static_cast<uint32_t>(m.position.size() / 3);
        const double su[4] = {-1, 1, 1, -1}, sv[4] = {-1, -1, 1, 1};
        for (int i = 0; i < 4; i++) {
            const V3 p{f.n.x * h.x + f.u.x * su[i] * h.x + f.v.x * sv[i] * h.x,
                       f.n.y * h.y + f.u.y * su[i] * h.y + f.v.y * sv[i] * h.y,
                       f.n.z * h.z + f.u.z * su[i] * h.z + f.v.z * sv[i] * h.z};
            push_vertex(m, p, f.n);
        }
        m.index.insert(m.index.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    return m;
}

Mesh make_sphere(float radius, int rings, int segments) {
    auto dir = [](double theta, double phi) {
        const double a = theta * kPi;
        return V3{std::sin(a) * std::cos(phi), std::sin(a) * std::sin(phi), std::cos(a)};
    };
    return make_lat_long(
        rings, segments, [&](double t, double p) { return dir(t, p) * radius; }, [&](double t, double p) { return dir(t, p); });
}

Mesh make_capsule(float radius, float half_height, int rings, int segments) {
    // `rings` rows per hemisphere; the cylinder is the seam between the two halves.
    const int total = 2 * rings;
    auto pos = [&](double t, double p) {
        const double a = t * kPi;  // 0 .. pi over the whole capsule, remapped per hemisphere below
        const bool top = t < 0.5;
        const double ha = top ? t * 2.0 * kPi / 2.0 : (t - 0.5) * 2.0 * kPi / 2.0 + kPi / 2.0;
        (void)a;
        const V3 d{std::sin(ha) * std::cos(p), std::sin(ha) * std::sin(p), std::cos(ha)};
        return d * radius + V3{0, 0, top ? half_height : -half_height};
    };
    auto nrm = [&](double t, double p) {
        const bool top = t < 0.5;
        const double ha = top ? t * kPi : (t - 0.5) * kPi + kPi / 2.0;
        return V3{std::sin(ha) * std::cos(p), std::sin(ha) * std::sin(p), std::cos(ha)};
    };
    return make_lat_long(total + 1, segments, pos, nrm);
}

Mesh make_ground(float e) {
    Mesh m;
    const V3 n{0, 0, 1};
    push_vertex(m, {-e, -e, 0}, n);
    push_vertex(m, {e, -e, 0}, n);
    push_vertex(m, {e, e, 0}, n);
    push_vertex(m, {-e, e, 0}, n);
    m.index = {0, 1, 2, 0, 2, 3};
    return m;
}

uint32_t Scene::add_mesh(Mesh m) {
    meshes_.push_back(std::move(m));
    return static_cast<uint32_t>(meshes_.size() - 1);
}

uint32_t Scene::add_instance(const Instance& i) {
    if (i.mesh >= meshes_.size() || i.world >= worlds_) {
        throw std::invalid_argument("instance refers to an unknown mesh or world");
    }
    instances_.push_back(i);
    return static_cast<uint32_t>(instances_.size() - 1);
}

void Scene::set_pose(uint32_t instance, const float position[3], const float rotation[4]) {
    Instance& i = instances_.at(instance);
    std::memcpy(i.position, position, sizeof i.position);
    std::memcpy(i.rotation, rotation, sizeof i.rotation);
}

namespace {

// A vertex in camera space with its payloads, for clipping.
struct CV {
    V3 pc;           // camera space position (the camera looks down -z)
    float lit[3];    // shaded colour (sRGB)
    float n[3];      // world normal
};

CV lerp(const CV& a, const CV& b, double t) {
    CV r;
    r.pc = a.pc + (b.pc - a.pc) * t;
    for (int i = 0; i < 3; i++) {
        r.lit[i] = static_cast<float>(a.lit[i] + (b.lit[i] - a.lit[i]) * t);
        r.n[i] = static_cast<float>(a.n[i] + (b.n[i] - a.n[i]) * t);
    }
    return r;
}

// Clip a convex polygon (at most 8 vertices; a triangle clipped against 2 planes has at most 5) against
// near <= -z <= far without heap allocations. Intersections order end points so shared edges cut identically.
int clip_depth(CV poly[8], int n_in, double near_d, double far_d) {
    CV tmp[8];
    int n = n_in;
    for (int pass = 0; pass < 2 && n > 0; pass++) {
        const double bound = pass == 0 ? near_d : far_d;
        auto depth = [](const CV& v) { return -v.pc.z; };
        auto inside = [&](const CV& v) { return pass == 0 ? depth(v) >= bound : depth(v) <= bound; };
        int m = 0;
        for (int i = 0; i < n; i++) {
            const CV &a = poly[i], &b = poly[(i + 1) % n];
            const bool ia = inside(a), ib = inside(b);
            auto cut = [&]() {
                const bool swap = std::tie(a.pc.x, a.pc.y, a.pc.z) > std::tie(b.pc.x, b.pc.y, b.pc.z);
                const CV &p = swap ? b : a, &q = swap ? a : b;
                const double t = (bound - depth(p)) / (depth(q) - depth(p));
                return lerp(p, q, t);
            };
            if (ia && ib) tmp[m++] = b;
            else if (ia && !ib) tmp[m++] = cut();
            else if (!ia && ib) { tmp[m++] = cut(); tmp[m++] = b; }
        }
        for (int i = 0; i < m; i++) poly[i] = tmp[i];
        n = m;
    }
    return n;
}

}  // namespace

void Scene::render(
    const Camera& cam, const std::vector<Pose>& poses, const Light& light, const Images& out, Backend& backend,
    RenderStats* stats, size_t threads) const {
    render_impl(instances_, cam, poses, light, out, backend, 0, stats, threads);
}

void Scene::render_snapshot(
    const Snapshot& snapshot, const Camera& cam, const std::vector<Pose>& poses, const Light& light, const Images& out,
    Backend& backend, int slot, RenderStats* stats, size_t threads) const {
    render_impl(snapshot.instances, cam, poses, light, out, backend, slot, stats, threads);
}

void Scene::render_impl(
    const std::vector<Instance>& instances, const Camera& cam, const std::vector<Pose>& poses, const Light& light,
    const Images& out, Backend& backend, int slot, RenderStats* stats, size_t threads) const {
    if (slot < 0 || slot >= kRenderSlots) {
        throw std::invalid_argument("render slot out of range");
    }
    RenderSlot& rs = slots_[slot];
    trace("frame start", slot);
    if (poses.size() != worlds_) {
        throw std::invalid_argument("one camera pose per world is required");
    }
    const uint32_t mask = out.mask();
    RenderStats local;
    const auto t0 = Clock::now();

    // ---- Atlas layout: one slot of whole tiles per world -----------------------------------------
    const uint32_t slot_w = (cam.width + kTileSize - 1) / kTileSize * kTileSize;
    const uint32_t slot_h = (cam.height + kTileSize - 1) / kTileSize * kTileSize;
    const uint32_t cols = std::max<uint32_t>(1, std::min<uint32_t>(worlds_, 4096 / slot_w));
    const uint32_t rows = (worlds_ + cols - 1) / cols;
    Frame base;
    base.width = cols * slot_w;
    base.height = rows * slot_h;
    base.clear_color[0] = base.clear_color[1] = base.clear_color[2] = 0.0f;
    base.clear_color[3] = 1.0f;
    for (uint32_t w = 0; w < worlds_; w++) {
        base.viewports.push_back(
            {static_cast<int32_t>((w % cols) * slot_w), static_cast<int32_t>((w / cols) * slot_h),
             static_cast<int32_t>(cam.width), static_cast<int32_t>(cam.height)});
    }

    // ---- Vertex stage, per world in parallel -----------------------------------------------------
    auto& by_world = rs.by_world;
    by_world.resize(worlds_);
    for (auto& bw : by_world) bw.clear();
    for (uint32_t i = 0; i < instances.size(); i++) {
        by_world[instances[i].world].push_back(i);
    }
    const double near_d = cam.near_clip, far_d = cam.far_clip;
    const double fx = cam.focal_length / cam.horizontal_aperture * cam.width;   // pixels per unit of x / depth
    const double fy = cam.focal_length / cam.vertical_aperture * cam.height;
    const double inv_far_minus_near = 1.0 / (far_d - near_d);
    const V3 L = normalize(V3{-light.direction[0], -light.direction[1], -light.direction[2]});
    const bool need_normals = (mask & (kRgb | kNormal)) != 0;
    const bool need_lit = (mask & kRgb) != 0 && !light.per_pixel;
    const bool need_albedo = (mask & kAlbedo) != 0;
    const bool need_rhw = (mask & kRgb) != 0 && light.per_pixel;
    const bool want_shape = (mask & kShape) != 0;

    std::vector<std::vector<detail::ScreenTri>>& per_world = rs.per_world;   // kept between frames (storage reuse)
    per_world.resize(worlds_);
    auto do_world = [&](uint32_t w) {
        const Pose& pose = poses[w];
        const double cq[4] = {pose.rotation[0], pose.rotation[1], pose.rotation[2], pose.rotation[3]};
        double cqi[4];
        conjugate(cq, cqi);
        double Rc[3][3];
        quat_to_mat3(cqi, Rc);
        const V3 cpos{pose.position[0], pose.position[1], pose.position[2]};
        const Viewport& vp = base.viewports[w];
        const double vcx = vp.x + vp.width * 0.5;
        const double vcy = vp.y + vp.height * 0.5;
        std::vector<detail::ScreenTri>& tris = per_world[w];
        tris.clear();
        for (uint32_t ii : by_world[w]) {
            const Instance& inst = instances[ii];
            const Mesh& mesh = meshes_[inst.mesh];
            const double iq[4] = {inst.rotation[0], inst.rotation[1], inst.rotation[2], inst.rotation[3]};
            double Ri[3][3], Ric[3][3];
            quat_to_mat3(iq, Ri);
            mat3_mul_mat3(Rc, Ri, Ric);
            const V3 ipos{inst.position[0], inst.position[1], inst.position[2]};
            const V3 tic = mat3_mul(Rc, ipos - cpos);
            float alb_lin[3] = {0, 0, 0};
            if (need_lit || need_rhw) {
                for (int c = 0; c < 3; c++) alb_lin[c] = srgb_to_linear(inst.albedo[c]);
            }

            const size_t nv = mesh.position.size() / 3;
            thread_local std::vector<CV> cv;
            cv.resize(nv);
            for (size_t v = 0; v < nv; v++) {
                const V3 p{mesh.position[3 * v], mesh.position[3 * v + 1], mesh.position[3 * v + 2]};
                cv[v].pc = mat3_mul(Ric, p) + tic;
                if (!need_normals) continue;
                const V3 nw = normalize(mat3_mul(Ri, V3{mesh.normal[3 * v], mesh.normal[3 * v + 1], mesh.normal[3 * v + 2]}));
                cv[v].n[0] = static_cast<float>(nw.x); cv[v].n[1] = static_cast<float>(nw.y); cv[v].n[2] = static_cast<float>(nw.z);
                if (!need_lit) continue;
                // Per-vertex shading (reference: Newton Warp): albedo * (ambient + n.L), linear, then sRGB.
                const double h = 0.5 * (nw.z + 1.0);
                const double amb[3] = {(0.4 * h + 0.1 * (1 - h)) * 0.5, (0.4 * h + 0.1 * (1 - h)) * 0.5, (0.45 * h + 0.12 * (1 - h)) * 0.5};
                const double ndl = std::max(0.0, dot(nw, L));
                for (int c = 0; c < 3; c++) cv[v].lit[c] = linear_to_srgb(static_cast<float>(alb_lin[c] * (amb[c] + ndl)));
            }
            for (size_t t = 0; t + 2 < mesh.index.size(); t += 3) {
                const CV& v0 = cv[mesh.index[t]];
                const CV& v1 = cv[mesh.index[t + 1]];
                const CV& v2 = cv[mesh.index[t + 2]];
                const double d0 = -v0.pc.z, d1 = -v1.pc.z, d2 = -v2.pc.z;
                if (d0 >= near_d && d0 <= far_d && d1 >= near_d && d1 <= far_d && d2 >= near_d && d2 <= far_d) {
                    const CV* vs[3] = {&v0, &v1, &v2};
                    const double ds[3] = {d0, d1, d2};
                    tris.emplace_back();
                    detail::ScreenTri& st = tris.back();
                    for (int c = 0; c < 3; c++) {
                        const double inv_d = 1.0 / ds[c];
                        st.x[c] = static_cast<float>(vcx + vs[c]->pc.x * inv_d * fx);
                        st.y[c] = static_cast<float>(vcy - vs[c]->pc.y * inv_d * fy);
                        st.z[c] = static_cast<float>(far_d * (ds[c] - near_d) * inv_d * inv_far_minus_near);
                        if (need_rhw) st.rhw[c] = static_cast<float>(inv_d);
                        if (need_lit) {
                            for (int a = 0; a < 3; a++) st.lit[c][a] = vs[c]->lit[a];
                        }
                        if (need_normals && !need_lit) {
                            for (int a = 0; a < 3; a++) st.normal[c][a] = vs[c]->n[a];
                        } else if ((mask & kNormal) != 0) {
                            for (int a = 0; a < 3; a++) st.normal[c][a] = vs[c]->n[a];
                        }
                    }
                    if (need_albedo) for (int a = 0; a < 3; a++) st.albedo[a] = inst.albedo[a];
                    if (need_rhw) for (int a = 0; a < 3; a++) st.albedo_lin[a] = alb_lin[a];
                    if (want_shape) st.shape = inst.shape_id;
                    continue;
                }
                CV poly[8];
                poly[0] = v0;
                poly[1] = v1;
                poly[2] = v2;
                const int np = clip_depth(poly, 3, near_d, far_d);
                if (np < 3) continue;
                // Project, then fan.
                struct P { float x, y, z, rhw; const CV* v; };
                P pr[8];
                for (int k = 0; k < np; k++) {
                    const double d = -poly[k].pc.z;
                    const double inv_d = 1.0 / d;
                    pr[k].x = static_cast<float>(vcx + poly[k].pc.x * inv_d * fx);
                    pr[k].y = static_cast<float>(vcy - poly[k].pc.y * inv_d * fy);
                    pr[k].z = static_cast<float>(far_d * (d - near_d) * inv_d * inv_far_minus_near);
                    pr[k].rhw = static_cast<float>(inv_d);
                    pr[k].v = &poly[k];
                }
                for (int k = 1; k + 1 < np; k++) {
                    const P* tri[3] = {&pr[0], &pr[k], &pr[k + 1]};
                    tris.emplace_back();
                    detail::ScreenTri& st = tris.back();
                    for (int c = 0; c < 3; c++) {
                        st.x[c] = tri[c]->x; st.y[c] = tri[c]->y; st.z[c] = tri[c]->z;
                        if (need_rhw) st.rhw[c] = tri[c]->rhw;
                        if (need_lit) {
                            for (int a = 0; a < 3; a++) st.lit[c][a] = tri[c]->v->lit[a];
                        }
                        if (need_normals) {
                            for (int a = 0; a < 3; a++) st.normal[c][a] = tri[c]->v->n[a];
                        }
                    }
                    if (need_albedo) for (int a = 0; a < 3; a++) st.albedo[a] = inst.albedo[a];
                    if (need_rhw) for (int a = 0; a < 3; a++) st.albedo_lin[a] = alb_lin[a];
                    if (want_shape) st.shape = inst.shape_id;
                }
            }
        }
    };
    parallel_for(worlds_, threads, do_world);
    local.vertex_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    trace("vertex stage done", slot);

    // ---- Passes ------------------------------------------------------------------------------------
    // Every pass draws the same triangles with a different colour payload; depth and triangle id come
    // with each. Pass 1 is the first one requested.
    enum Payload { kPDepthOnly, kPAlbedo, kPLit, kPNormal };
    std::vector<uint32_t>& shape_of = rs.shape_cache;   // per triangle of the frame: shape id (same for all passes)
    // Triangles of the frame in world order; shape ids per triangle are only needed when kShape is requested.
    std::vector<size_t> first_tri(worlds_ + 1, 0);
    for (uint32_t w = 0; w < worlds_; w++) first_tri[w + 1] = first_tri[w] + per_world[w].size();
    if (want_shape) {
        shape_of.resize(first_tri[worlds_]);
        parallel_for(worlds_, threads, [&](uint32_t w) {
            const size_t base_i = first_tri[w];
            const auto& pw = per_world[w];
            for (size_t k = 0; k < pw.size(); k++) shape_of[base_i + k] = pw[k].shape;
        });
    }
    auto build = [&](Payload payload) -> Frame& {
        Frame& f = rs.work_frame;
        f.width = base.width;
        f.height = base.height;
        std::memcpy(f.clear_color, base.clear_color, sizeof f.clear_color);
        if (payload == kPLit) {
            for (int c = 0; c < 4; c++) f.clear_color[c] = static_cast<float>((cam.background >> (8 * c)) & 0xFFu) / 255.0f;
        } else if (payload == kPAlbedo) {
            f.clear_color[0] = f.clear_color[1] = f.clear_color[2] = f.clear_color[3] = 0.0f;
        }
        f.clear_depth = base.clear_depth;
        f.depth_func = base.depth_func;
        f.cull = base.cull;
        f.viewports = base.viewports;
        f.triangles.resize(first_tri[worlds_]);
        // The frame is reused between passes and frames: shader state from an earlier pass must not leak into this one.
        f.shaders.clear();
        f.attrs.clear();
        const bool shaded = payload == kPLit && light.per_pixel;
        constexpr size_t kAttrsPerTriangle = 18;   // normal (3) and linear albedo (3) at each of the three vertices
        if (shaded) {
            const double Lv[3] = {L.x, L.y, L.z};
            f.shaders.push_back(make_lit_shader(Lv));
            f.attrs.resize(first_tri[worlds_] * kAttrsPerTriangle);
        }
        parallel_for(worlds_, threads, [&](uint32_t w) {
            size_t o = first_tri[w];
            for (const detail::ScreenTri& st : per_world[w]) {
                Triangle& t = f.triangles[o];
                t.viewport = w;
                t.flat = payload == kPAlbedo || payload == kPDepthOnly;
                t.perspective = shaded;
                t.shader = shaded ? 1 : 0;
                t.attr_offset = shaded ? static_cast<uint32_t>(o * kAttrsPerTriangle) : 0;
                t.own_state = false;
                for (int c = 0; c < 3; c++) {
                    Vertex& v = t.v[c];
                    v.x = st.x[c]; v.y = st.y[c]; v.z = st.z[c];
                    if (shaded) v.rhw = st.rhw[c];
                }
                if (payload == kPAlbedo) {
                    for (int a = 0; a < 3; a++) t.v[0].color[a] = st.albedo[a];
                    t.v[0].color[3] = 1.0f;
                } else if (payload == kPLit && !shaded) {
                    for (int c = 0; c < 3; c++) {
                        for (int a = 0; a < 3; a++) t.v[c].color[a] = st.lit[c][a];
                        t.v[c].color[3] = 1.0f;
                    }
                } else if (payload == kPNormal) {
                    for (int c = 0; c < 3; c++) {
                        for (int a = 0; a < 3; a++) t.v[c].color[a] = st.normal[c][a];
                        t.v[c].color[3] = 1.0f;
                    }
                } else if (shaded) {
                    for (int c = 0; c < 3; c++) {
                        float* at = &f.attrs[o * kAttrsPerTriangle + 6 * static_cast<size_t>(c)];
                        for (int a = 0; a < 3; a++) { at[a] = st.normal[c][a]; at[3 + a] = st.albedo_lin[a]; }
                    }
                }
                o++;
            }
        });
        return f;
    };

    auto timed_build = [&](Payload payload) -> Frame& {
        const auto b0 = Clock::now();
        Frame& f = build(payload);
        local.build_ms += std::chrono::duration<double, std::milli>(Clock::now() - b0).count();
        return f;
    };
    auto timed_render = [&](const Frame& f, uint32_t planes) -> const Framebuffer& {
        const auto r0 = Clock::now();
        trace("backend render start", slot);
        const Framebuffer& fb = backend.render(f, planes, slot);
        trace("backend render end", slot);
        local.raster_ms += std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        local.passes++;
        local.triangles = f.triangles.size();
        return fb;
    };

    const double inv_fx = 1.0 / fx, inv_fy = 1.0 / fy;
    const size_t img = static_cast<size_t>(cam.width) * cam.height;
    if (out.depth && (rs.ray_w != cam.width || rs.ray_h != cam.height || rs.ray_fx != fx || rs.ray_fy != fy)) {
        rs.ray_scale.resize(img);
        for (uint32_t y = 0; y < cam.height; y++) {
            const double yn = (cam.height * 0.5 - y - 0.5) * inv_fy;
            const double yn2 = 1.0 + yn * yn;
            for (uint32_t x = 0; x < cam.width; x++) {
                const double xn = (x + 0.5 - cam.width * 0.5) * inv_fx;
                rs.ray_scale[static_cast<size_t>(y) * cam.width + x] = static_cast<float>(std::sqrt(yn2 + xn * xn));
            }
        }
        rs.ray_w = cam.width; rs.ray_h = cam.height; rs.ray_fx = fx; rs.ray_fy = fy;
    }
    bool have_geometry = false;
    auto slot_index = [&](const Framebuffer& fb, uint32_t w, uint32_t x, uint32_t y) {
        const Viewport& vp = base.viewports[w];
        return fb.index(static_cast<uint32_t>(vp.x) + x, static_cast<uint32_t>(vp.y) + y);
    };
    auto geometry_from = [&](const Framebuffer& fb) {
        if (have_geometry || !(mask & (kDepth | kForwardDepth | kShape))) return;
        have_geometry = true;
        const bool has_id = !fb.id.empty();
        const float fn = static_cast<float>(far_d * near_d);
        const float f_far = static_cast<float>(far_d);
        const float f_diff = static_cast<float>(far_d - near_d);
        const float* ray = rs.ray_scale.data();
        const uint32_t W = cam.width, H = cam.height;
        const auto a0 = Clock::now();
        parallel_for(worlds_, threads, [&](uint32_t w) {
            const Viewport& vp = base.viewports[w];
            const size_t o_world = static_cast<size_t>(w) * img;
            if (!has_id && out.depth && !out.forward_depth && !out.shape) {
                for (uint32_t y = 0; y < H; y++) {
                    const float* d_in = &fb.depth[fb.index(static_cast<uint32_t>(vp.x), static_cast<uint32_t>(vp.y) + y)];
                    const float* r_in = ray + static_cast<size_t>(y) * W;
                    float* d_out = out.depth + o_world + static_cast<size_t>(y) * W;
                    for (uint32_t x = 0; x < W; x++) {
                        const float z = d_in[x];
                        d_out[x] = z < 1.0f ? (fn / (f_far - z * f_diff)) * r_in[x] : 0.0f;
                    }
                }
                return;
            }
            for (uint32_t y = 0; y < H; y++) {
                const size_t row_fb = fb.index(static_cast<uint32_t>(vp.x), static_cast<uint32_t>(vp.y) + y);
                const float* d_in = &fb.depth[row_fb];
                const uint32_t* id_in = has_id ? &fb.id[row_fb] : nullptr;
                const float* r_in = out.depth ? (ray + static_cast<size_t>(y) * W) : nullptr;
                const size_t row_o = o_world + static_cast<size_t>(y) * W;
                for (uint32_t x = 0; x < W; x++) {
                    const uint32_t id = has_id ? id_in[x] : 0u;
                    const float z = d_in[x];
                    const bool hit = has_id ? (id != 0) : (z < 1.0f);
                    if (!hit) {
                        if (out.depth) out.depth[row_o + x] = 0.0f;
                        if (out.forward_depth) out.forward_depth[row_o + x] = 0.0f;
                        if (out.shape) out.shape[row_o + x] = 0xFFFFFFFFu;
                        continue;
                    }
                    const float d = fn / (f_far - z * f_diff);   // distance along the axis
                    if (out.forward_depth) out.forward_depth[row_o + x] = d;
                    if (out.depth) out.depth[row_o + x] = d * r_in[x];
                    if (out.shape) out.shape[row_o + x] = shape_of[id - 1];
                }
            }
        });
        local.assemble_ms += std::chrono::duration<double, std::milli>(Clock::now() - a0).count();
    };
    auto colour_from = [&](const Framebuffer& fb, uint8_t* dst) {
        const uint32_t W = cam.width, H = cam.height;
        const auto a0 = Clock::now();
        parallel_for(worlds_, threads, [&](uint32_t w) {
            const Viewport& vp = base.viewports[w];
            const size_t o_world = static_cast<size_t>(w) * img;
            for (uint32_t y = 0; y < H; y++) {
                const uint32_t* src = &fb.color[fb.index(static_cast<uint32_t>(vp.x), static_cast<uint32_t>(vp.y) + y)];
                std::memcpy(dst + (o_world + static_cast<size_t>(y) * W) * 4, src, static_cast<size_t>(W) * 4);
            }
        });
        local.assemble_ms += std::chrono::duration<double, std::milli>(Clock::now() - a0).count();
    };

    const bool want_geometry = (mask & (kDepth | kForwardDepth | kShape)) != 0;
    const uint32_t geom_planes = kPlaneDepth | (want_shape ? kPlaneId : 0u);
    if (mask & kAlbedo) {
        const Frame& f = timed_build(kPAlbedo);
        const Framebuffer& fb = timed_render(f, kPlaneColor | (want_geometry && !have_geometry ? geom_planes : 0u));
        colour_from(fb, out.albedo);
        geometry_from(fb);
    }
    if (mask & kRgb) {
        const Frame& f = timed_build(kPLit);
        const Framebuffer& fb = timed_render(f, kPlaneColor | (want_geometry && !have_geometry ? geom_planes : 0u));
        colour_from(fb, out.rgb);
        geometry_from(fb);
    }
    if (mask & kNormal) {
        const Frame& f = timed_build(kPNormal);
        // Normals need the unquantized channels and the id (to know where something was hit); depth only
        // if no earlier pass supplied it.
        const Framebuffer& fb = timed_render(f, kPlaneColor | kPlaneFloat | kPlaneId | (want_geometry && !have_geometry ? kPlaneDepth : 0u));
        const auto a0 = Clock::now();
        parallel_for(worlds_, threads, [&](uint32_t w) {
            for (uint32_t y = 0; y < cam.height; y++)
                for (uint32_t x = 0; x < cam.width; x++) {
                    const size_t i = slot_index(fb, w, x, y), o = (w * img + static_cast<size_t>(y) * cam.width + x) * 3;
                    if (fb.id[i] == 0) { out.normal[o] = out.normal[o + 1] = out.normal[o + 2] = 0.0f; continue; }
                    const V3 n = normalize(V3{fb.plane[0][i], fb.plane[1][i], fb.plane[2][i]});
                    out.normal[o] = static_cast<float>(n.x); out.normal[o + 1] = static_cast<float>(n.y); out.normal[o + 2] = static_cast<float>(n.z);
                }
        });
        local.assemble_ms += std::chrono::duration<double, std::milli>(Clock::now() - a0).count();
        geometry_from(fb);
    }
    if (!have_geometry && (mask & (kDepth | kForwardDepth | kShape))) {
        const Frame& f = timed_build(kPDepthOnly);
        geometry_from(timed_render(f, geom_planes));
    }
    local.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    trace("frame end", slot);
    local.backend_report = backend.report(slot);
    if (stats) *stats = local;
}

}  // namespace ttr::scene
