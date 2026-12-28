#pragma once

#include "cc/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace cc {

// SplitMix64 mixing function (Steele et al., 2014) for seed expansion and deterministic sub-streams.
[[nodiscard]] constexpr uint64_t splitmix64_mix(uint64_t z) noexcept {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

[[nodiscard]] constexpr uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministically derives an independent 64-bit seed from up to 3 keys (e.g., world_seed, tick, entity_id).
[[nodiscard]] constexpr uint64_t derive_seed(uint64_t a, uint64_t b, uint64_t c = 0) noexcept {
    uint64_t h = splitmix64_mix(a ^ 0xA0761D6478BD642FULL);
    h = splitmix64_mix(h ^ (b + 0xE7037ED1A0B428DBULL));
    h = splitmix64_mix(h ^ (c + 0x8EBC6AF09C88C6E3ULL));
    return h;
}

// Fast, high-quality deterministic Xoshiro256++ PRNG (Blackman & Vigna).
class Rng {
public:
    using State = std::array<uint64_t, 4>;

    explicit constexpr Rng(uint64_t seed = 0x123456789ABCDEF0ULL) noexcept {
        reseed(seed);
    }

    explicit constexpr Rng(State state) noexcept : s_(state) {
        if ((s_[0] | s_[1] | s_[2] | s_[3]) == 0ULL) {
            reseed(0x9E3779B97F4A7C15ULL);
        }
    }

    constexpr void reseed(uint64_t seed) noexcept {
        uint64_t sm = seed;
        s_[0] = splitmix64_next(sm);
        s_[1] = splitmix64_next(sm);
        s_[2] = splitmix64_next(sm);
        s_[3] = splitmix64_next(sm);
        // Xoshiro256++ requires non-all-zero state (splitmix64 cannot produce 4 consecutive zeros,
        // but guard defensively anyway).
        if ((s_[0] | s_[1] | s_[2] | s_[3]) == 0ULL) {
            s_[0] = 0x9E3779B97F4A7C15ULL;
        }
    }

    [[nodiscard]] constexpr uint64_t next_u64() noexcept {
        const uint64_t result = std::rotl(s_[0] + s_[3], 23) + s_[0];
        const uint64_t t = s_[1] << 17;

        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];

        s_[2] ^= t;
        s_[3] = std::rotl(s_[3], 45);
        return result;
    }

    [[nodiscard]] constexpr uint32_t next_u32() noexcept {
        return static_cast<uint32_t>(next_u64() >> 32);
    }

    // Uniform float in [0.0f, 1.0f) using top 24 bits (exact dyadic rationals).
    [[nodiscard]] constexpr float next_f32() noexcept {
        constexpr float kInv24 = 1.0f / 16777216.0f; // 2^-24
        return static_cast<float>(next_u64() >> 40) * kInv24;
    }

    // Uniform double in [0.0, 1.0) using top 53 bits.
    [[nodiscard]] constexpr double next_f64() noexcept {
        constexpr double kInv53 = 1.0 / 9007199254740992.0; // 2^-53
        return static_cast<double>(next_u64() >> 11) * kInv53;
    }

    // Uniform float in [lo, hi). If lo >= hi, returns lo.
    [[nodiscard]] constexpr float uniform_f32(float lo, float hi) noexcept {
        if (lo >= hi) {
            return lo;
        }
        const float v = lo + (hi - lo) * next_f32();
        return v < hi ? v : lo;
    }

    // Unbiased uniform integer in [0, bound). Returns 0 if bound <= 1.
    [[nodiscard]] constexpr uint32_t range_u32(uint32_t bound) noexcept {
        if (bound <= 1U) {
            return 0U;
        }
        // Lemire's unbiased nearly-divisionless algorithm.
        uint64_t x = next_u32();
        uint64_t m = x * static_cast<uint64_t>(bound);
        uint32_t l = static_cast<uint32_t>(m);
        if (l < bound) {
            const uint32_t t = (0U - bound) % bound;
            while (l < t) {
                x = next_u32();
                m = x * static_cast<uint64_t>(bound);
                l = static_cast<uint32_t>(m);
            }
        }
        return static_cast<uint32_t>(m >> 32);
    }

    // Standard normal N(0, 1) via Box-Muller transform.
    [[nodiscard]] float normal_f32() noexcept {
        // u1 strictly in (0, 1] so log(u1) is finite.
        const double u1 = 1.0 - next_f64();
        const double u2 = next_f64();
        const double r = std::sqrt(std::max(0.0, -2.0 * std::log(u1)));
        const double theta = static_cast<double>(kTwoPi) * u2;
        return static_cast<float>(r * std::cos(theta));
    }

    [[nodiscard]] constexpr bool chance(float probability) noexcept {
        if (probability <= 0.0f) {
            return false;
        }
        if (probability >= 1.0f) {
            return true;
        }
        return next_f32() < probability;
    }

    [[nodiscard]] constexpr const State& state() const noexcept { return s_; }

    constexpr bool operator==(const Rng&) const noexcept = default;

private:
    State s_{};
};

} // namespace cc
