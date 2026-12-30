#include "test_framework.hpp"

#include "cc/rng.hpp"
#include "cc/types.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace {

void test_rng_determinism_and_divergence() {
    cc::Rng a(123456789ULL);
    cc::Rng b(123456789ULL);
    cc::Rng c(987654321ULL);

    bool any_diff = false;
    for (int i = 0; i < 1000; ++i) {
        const uint64_t va = a.next_u64();
        const uint64_t vb = b.next_u64();
        const uint64_t vc = c.next_u64();
        CC_CHECK_EQ(va, vb);
        if (va != vc) {
            any_diff = true;
        }
    }
    CC_CHECK(any_diff);

    // Zero-state defensive initialization must never stay stuck at zero.
    cc::Rng zero_state(cc::Rng::State{0, 0, 0, 0});
    CC_CHECK(zero_state.next_u64() != 0ULL || zero_state.next_u64() != 0ULL);
}

void test_derive_seed() {
    const uint64_t s1 = cc::derive_seed(42, 100, 7);
    const uint64_t s2 = cc::derive_seed(42, 100, 7);
    const uint64_t s3 = cc::derive_seed(42, 100, 8);
    const uint64_t s4 = cc::derive_seed(42, 101, 7);
    const uint64_t s5 = cc::derive_seed(43, 100, 7);

    CC_CHECK_EQ(s1, s2);
    CC_CHECK(s1 != s3);
    CC_CHECK(s1 != s4);
    CC_CHECK(s1 != s5);
    CC_CHECK(s3 != s4);
}

void test_float_and_int_ranges() {
    cc::Rng rng(777ULL);

    constexpr int kSamples = 50000;
    double sum_f32 = 0.0;
    double sum_f64 = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        const float f32 = rng.next_f32();
        const double f64 = rng.next_f64();
        CC_CHECK(f32 >= 0.0f && f32 < 1.0f);
        CC_CHECK(f64 >= 0.0 && f64 < 1.0);
        sum_f32 += f32;
        sum_f64 += f64;

        const float u = rng.uniform_f32(-5.0f, 12.5f);
        CC_CHECK(u >= -5.0f && u < 12.5f);
    }

    CC_CHECK_NEAR(sum_f32 / kSamples, 0.5, 0.01);
    CC_CHECK_NEAR(sum_f64 / kSamples, 0.5, 0.01);

    // Edge cases for uniform_f32 and chance.
    CC_CHECK_EQ(rng.uniform_f32(5.0f, 5.0f), 5.0f);
    CC_CHECK_EQ(rng.uniform_f32(10.0f, 2.0f), 10.0f);
    CC_CHECK(!rng.chance(0.0f));
    CC_CHECK(!rng.chance(-1.0f));
    CC_CHECK(rng.chance(1.0f));
    CC_CHECK(rng.chance(2.0f));

    // range_u32 edge cases and bucket uniformity.
    CC_CHECK_EQ(rng.range_u32(0), 0U);
    CC_CHECK_EQ(rng.range_u32(1), 0U);

    constexpr uint32_t kBuckets = 7;
    std::array<uint32_t, kBuckets> hist{};
    constexpr uint32_t kIntSamples = 70000;
    for (uint32_t i = 0; i < kIntSamples; ++i) {
        const uint32_t v = rng.range_u32(kBuckets);
        CC_CHECK(v < kBuckets);
        ++hist[v];
    }
    for (uint32_t b = 0; b < kBuckets; ++b) {
        CC_CHECK_NEAR(static_cast<double>(hist[b]), 10000.0, 500.0);
    }
}

void test_normal_distribution() {
    cc::Rng rng(9999ULL);
    constexpr int kSamples = 40000;
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        const float z = rng.normal_f32();
        CC_CHECK(std::isfinite(z));
        sum += z;
        sum_sq += static_cast<double>(z) * static_cast<double>(z);
    }
    const double mean = sum / kSamples;
    const double var = (sum_sq / kSamples) - mean * mean;
    CC_CHECK_NEAR(mean, 0.0, 0.03);
    CC_CHECK_NEAR(var, 1.0, 0.05);
}

void test_topology_math_helpers() {
    // Wrap edge cases: tiny negative float that would round to extent if unguarded.
    const float tiny_neg = -1e-9f;
    const float w = cc::wrap_coord(tiny_neg, 2048.0f);
    CC_CHECK(w >= 0.0f && w < 2048.0f);

    CC_CHECK_NEAR(cc::wrap_coord(-10.0f, 100.0f), 90.0f, 1e-5);
    CC_CHECK_NEAR(cc::wrap_coord(250.0f, 100.0f), 50.0f, 1e-5);
    CC_CHECK_NEAR(cc::wrap_coord(100.0f, 100.0f), 0.0f, 1e-5);
    CC_CHECK_EQ(cc::wrap_coord(std::numeric_limits<float>::quiet_NaN(), 100.0f), 0.0f);

    // Clamp stays strictly below extent.
    const float c_hi = cc::clamp_coord(150.0f, 100.0f);
    CC_CHECK(c_hi < 100.0f && c_hi > 99.999f);
    CC_CHECK_EQ(cc::clamp_coord(-5.0f, 100.0f), 0.0f);

    // Shortest delta across toroidal seam.
    CC_CHECK_NEAR(cc::shortest_delta(98.0f, 3.0f, 100.0f, cc::Topology::Toroidal), 5.0f, 1e-5);
    CC_CHECK_NEAR(cc::shortest_delta(3.0f, 98.0f, 100.0f, cc::Topology::Toroidal), -5.0f, 1e-5);
    CC_CHECK_NEAR(cc::shortest_delta(98.0f, 3.0f, 100.0f, cc::Topology::Bounded), -95.0f, 1e-5);

    // Angle wrap into [-pi, pi).
    const float a1 = cc::wrap_angle(3.5f * cc::kPi);
    CC_CHECK(a1 >= -cc::kPi && a1 < cc::kPi);
    CC_CHECK_NEAR(a1, -0.5f * cc::kPi, 1e-5);

    // Negative zero canonicalization in StateHasher (f32 and f64) + NaN canonicalization.
    cc::StateHasher h1, h2;
    h1.mix_f32(0.0f);
    h2.mix_f32(-0.0f);
    CC_CHECK_EQ(h1.finish(), h2.finish());

    cc::StateHasher d1, d2;
    d1.mix_f64(0.0);
    d2.mix_f64(-0.0);
    CC_CHECK_EQ(d1.finish(), d2.finish());

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double snan_payload = std::bit_cast<double>(0x7FF0000000001234ULL);
    const double neg_nan = std::bit_cast<double>(0xFFF800000000ABCDULL);
    cc::StateHasher dn1, dn2, dn3;
    dn1.mix_f64(qnan);
    dn2.mix_f64(snan_payload);
    dn3.mix_f64(neg_nan);
    CC_CHECK_EQ(dn1.finish(), dn2.finish());
    CC_CHECK_EQ(dn1.finish(), dn3.finish());

    cc::StateHasher dv1, dv2;
    dv1.mix_f64(1.0);
    dv2.mix_f64(1.0 + 1e-12);
    CC_CHECK(dv1.finish() != dv2.finish());
}

void test_vec_mat_quat_and_grid_helpers() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // Vec2 arithmetic and length.
    cc::Vec2 u{3.0f, -4.0f};
    const cc::Vec2 v{1.0f, 2.0f};
    const cc::Vec2 sum = u + v;
    const cc::Vec2 diff = u - v;
    const cc::Vec2 scaled = v * 2.5f;
    CC_CHECK_NEAR(sum.x, 4.0f, 1e-6f);
    CC_CHECK_NEAR(sum.y, -2.0f, 1e-6f);
    CC_CHECK_NEAR(diff.x, 2.0f, 1e-6f);
    CC_CHECK_NEAR(diff.y, -6.0f, 1e-6f);
    CC_CHECK_NEAR(scaled.x, 2.5f, 1e-6f);
    CC_CHECK_NEAR(scaled.y, 5.0f, 1e-6f);
    CC_CHECK_NEAR(u.length_sq(), 25.0f, 1e-6f);
    CC_CHECK_NEAR(u.length(), 5.0f, 1e-6f);
    CC_CHECK_NEAR((cc::Vec2{0.0f, 0.0f}).length(), 0.0f, 1e-6f);
    u += v;
    CC_CHECK_NEAR(u.x, 4.0f, 1e-6f);
    CC_CHECK_NEAR(u.y, -2.0f, 1e-6f);
    u -= cc::Vec2{1.0f, 1.0f};
    CC_CHECK_NEAR(u.x, 3.0f, 1e-6f);
    CC_CHECK_NEAR(u.y, -3.0f, 1e-6f);
    u *= -2.0f;
    CC_CHECK_NEAR(u.x, -6.0f, 1e-6f);
    CC_CHECK_NEAR(u.y, 6.0f, 1e-6f);

    // Vec3 unary -, /, *=, /=, and scalar-left s * v.
    cc::Vec3 p{2.0f, -4.0f, 6.0f};
    const cc::Vec3 neg_p = -p;
    CC_CHECK_NEAR(neg_p.x, -2.0f, 1e-6f);
    CC_CHECK_NEAR(neg_p.y, 4.0f, 1e-6f);
    CC_CHECK_NEAR(neg_p.z, -6.0f, 1e-6f);
    const cc::Vec3 div_p = p / 2.0f;
    CC_CHECK_NEAR(div_p.x, 1.0f, 1e-6f);
    CC_CHECK_NEAR(div_p.y, -2.0f, 1e-6f);
    CC_CHECK_NEAR(div_p.z, 3.0f, 1e-6f);
    const cc::Vec3 s_left = 1.5f * p;
    CC_CHECK_NEAR(s_left.x, 3.0f, 1e-6f);
    CC_CHECK_NEAR(s_left.y, -6.0f, 1e-6f);
    CC_CHECK_NEAR(s_left.z, 9.0f, 1e-6f);
    p *= 0.5f;
    CC_CHECK_NEAR(p.x, 1.0f, 1e-6f);
    CC_CHECK_NEAR(p.y, -2.0f, 1e-6f);
    CC_CHECK_NEAR(p.z, 3.0f, 1e-6f);
    p /= 0.25f;
    CC_CHECK_NEAR(p.x, 4.0f, 1e-6f);
    CC_CHECK_NEAR(p.y, -8.0f, 1e-6f);
    CC_CHECK_NEAR(p.z, 12.0f, 1e-6f);

    // Quat::from_axis_angle edge cases & exact rotations.
    const cc::Quat q_zero_ax = cc::Quat::from_axis_angle({0.0f, 0.0f, 0.0f}, 1.0f);
    CC_CHECK_EQ(q_zero_ax.w, 1.0f);
    CC_CHECK_EQ(q_zero_ax.x, 0.0f);
    CC_CHECK_EQ(q_zero_ax.y, 0.0f);
    CC_CHECK_EQ(q_zero_ax.z, 0.0f);

    const cc::Quat q_tiny_ax = cc::Quat::from_axis_angle({1e-10f, 0.0f, 0.0f}, 1.2f);
    CC_CHECK_EQ(q_tiny_ax.w, 1.0f);

    const cc::Quat q_nan_ang = cc::Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, nan);
    CC_CHECK_EQ(q_nan_ang.w, 1.0f);

    const cc::Quat q_inf_ang = cc::Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, inf);
    CC_CHECK_EQ(q_inf_ang.w, 1.0f);

    // Non-unit axis (0, 0, 5) rotated by +pi/2 maps +X to +Y.
    const cc::Quat q_z90 = cc::Quat::from_axis_angle({0.0f, 0.0f, 5.0f}, 0.5f * cc::kPi);
    const cc::Vec3 rx = q_z90.rotate_vec({1.0f, 0.0f, 0.0f});
    CC_CHECK_NEAR(rx.x, 0.0f, 1e-5f);
    CC_CHECK_NEAR(rx.y, 1.0f, 1e-5f);
    CC_CHECK_NEAR(rx.z, 0.0f, 1e-5f);

    // Rotation around arbitrary non-unit axis (1, 1, 1) by 2*pi/3 cyclically permutes X->Y->Z->X.
    const cc::Quat q_diag = cc::Quat::from_axis_angle({2.0f, 2.0f, 2.0f}, 2.0f * cc::kPi / 3.0f);
    const cc::Vec3 perm_x = q_diag.rotate_vec({1.0f, 0.0f, 0.0f});
    CC_CHECK_NEAR(perm_x.x, 0.0f, 1e-5f);
    CC_CHECK_NEAR(perm_x.y, 1.0f, 1e-5f);
    CC_CHECK_NEAR(perm_x.z, 0.0f, 1e-5f);
    // Negative hemisphere angle > pi canonicalizes to w >= 0.
    const cc::Quat q_big = cc::Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, 1.5f * cc::kPi);
    CC_CHECK(q_big.w >= 0.0f);
    const cc::Vec3 rb = q_big.rotate_vec({1.0f, 0.0f, 0.0f});
    CC_CHECK_NEAR(rb.x, 0.0f, 1e-5f);
    CC_CHECK_NEAR(rb.z, 1.0f, 1e-5f); // +3pi/2 around +Y = -pi/2 around +Y maps +X to +Z

    // Mat3::operator* and Mat3::right() parity with Quat.
    const cc::Quat qa = cc::Quat::from_euler_yxz(0.6f, -0.25f, 0.35f);
    const cc::Quat qb = cc::Quat::from_euler_yxz(-0.9f, 0.4f, -0.2f);
    const cc::Mat3 ma = cc::Mat3::from_quat(qa);
    const cc::Mat3 mb = cc::Mat3::from_quat(qb);
    const cc::Mat3 mab = ma * mb;
    const cc::Quat qab = (qa * qb).normalized();
    const cc::Vec3 probe{1.2f, -0.7f, 0.5f};
    const cc::Vec3 m_probe = mab.rotate_vec(probe);
    const cc::Vec3 q_probe = qab.rotate_vec(probe);
    CC_CHECK_NEAR(m_probe.x, q_probe.x, 1e-5f);
    CC_CHECK_NEAR(m_probe.y, q_probe.y, 1e-5f);
    CC_CHECK_NEAR(m_probe.z, q_probe.z, 1e-5f);

    const cc::Mat3 m_ident = ma * ma.transpose();
    CC_CHECK_NEAR(m_ident.cx.x, 1.0f, 1e-5f);
    CC_CHECK_NEAR(m_ident.cy.y, 1.0f, 1e-5f);
    CC_CHECK_NEAR(m_ident.cz.z, 1.0f, 1e-5f);
    CC_CHECK_NEAR(m_ident.cx.y, 0.0f, 1e-5f);

    CC_CHECK_NEAR(ma.right().x, qa.right().x, 1e-5f);
    CC_CHECK_NEAR(ma.right().y, qa.right().y, 1e-5f);
    CC_CHECK_NEAR(ma.right().z, qa.right().z, 1e-5f);

    // wrap_grid_index & clamp_grid_index edge cases.
    CC_CHECK_EQ(cc::wrap_grid_index(3, 0), 0);
    CC_CHECK_EQ(cc::wrap_grid_index(-3, -4), 0);
    CC_CHECK_EQ(cc::wrap_grid_index(-1, 8), 7);
    CC_CHECK_EQ(cc::wrap_grid_index(-8, 8), 0);
    CC_CHECK_EQ(cc::wrap_grid_index(-9, 8), 7);
    CC_CHECK_EQ(cc::wrap_grid_index(19, 8), 3);

    CC_CHECK_EQ(cc::clamp_grid_index(3, 0), 0);
    CC_CHECK_EQ(cc::clamp_grid_index(3, -5), 0);
    CC_CHECK_EQ(cc::clamp_grid_index(-10, 8), 0);
    CC_CHECK_EQ(cc::clamp_grid_index(8, 8), 7);
    CC_CHECK_EQ(cc::clamp_grid_index(5, 8), 5);

    // apply_topology_coord edge cases: extent <= 0, Inf, NaN, and normal wrap vs clamp.
    for (cc::Topology topo : {cc::Topology::Toroidal, cc::Topology::Bounded}) {
        CC_CHECK_EQ(cc::apply_topology_coord(10.0f, 0.0f, topo), 0.0f);
        CC_CHECK_EQ(cc::apply_topology_coord(10.0f, -5.0f, topo), 0.0f);
        CC_CHECK_EQ(cc::apply_topology_coord(nan, 100.0f, topo), 0.0f);
        CC_CHECK_EQ(cc::apply_topology_coord(inf, 100.0f, topo), 0.0f);
        CC_CHECK_EQ(cc::apply_topology_coord(-inf, 100.0f, topo), 0.0f);
    }
    CC_CHECK_NEAR(cc::apply_topology_coord(-10.0f, 100.0f, cc::Topology::Toroidal), 90.0f, 1e-5f);
    CC_CHECK_EQ(cc::apply_topology_coord(-10.0f, 100.0f, cc::Topology::Bounded), 0.0f);
    const float b_hi = cc::apply_topology_coord(150.0f, 100.0f, cc::Topology::Bounded);
    CC_CHECK(b_hi < 100.0f && b_hi > 99.999f);
}

} // namespace

int main() {
    CC_RUN_TEST(test_rng_determinism_and_divergence);
    CC_RUN_TEST(test_derive_seed);
    CC_RUN_TEST(test_float_and_int_ranges);
    CC_RUN_TEST(test_normal_distribution);
    CC_RUN_TEST(test_topology_math_helpers);
    CC_RUN_TEST(test_vec_mat_quat_and_grid_helpers);
    return cc_test::summary("test_rng");
}
