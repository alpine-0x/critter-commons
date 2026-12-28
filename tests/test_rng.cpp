#include "test_framework.hpp"

#include "cc/rng.hpp"
#include "cc/types.hpp"

#include <array>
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

    // Negative zero canonicalization in StateHasher.
    cc::StateHasher h1, h2;
    h1.mix_f32(0.0f);
    h2.mix_f32(-0.0f);
    CC_CHECK_EQ(h1.finish(), h2.finish());
}

} // namespace

int main() {
    CC_RUN_TEST(test_rng_determinism_and_divergence);
    CC_RUN_TEST(test_derive_seed);
    CC_RUN_TEST(test_float_and_int_ranges);
    CC_RUN_TEST(test_normal_distribution);
    CC_RUN_TEST(test_topology_math_helpers);
    return cc_test::summary("test_rng");
}
