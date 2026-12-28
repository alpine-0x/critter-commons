#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cc {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

enum class Topology : uint8_t {
    Toroidal = 0,
    Bounded = 1,
};

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    constexpr Vec2 operator+(Vec2 o) const noexcept { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(Vec2 o) const noexcept { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(float s) const noexcept { return {x * s, y * s}; }
    Vec2& operator+=(Vec2 o) noexcept { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(Vec2 o) noexcept { x -= o.x; y -= o.y; return *this; }
    Vec2& operator*=(float s) noexcept { x *= s; y *= s; return *this; }

    [[nodiscard]] constexpr float length_sq() const noexcept { return x * x + y * y; }
    [[nodiscard]] float length() const noexcept { return std::sqrt(length_sq()); }
};

struct EntityHandle {
    static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

    uint32_t slot = kInvalidSlot;
    uint32_t generation = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept { return slot != kInvalidSlot; }
    constexpr bool operator==(const EntityHandle&) const noexcept = default;
};

inline constexpr EntityHandle kInvalidHandle{};

// Wraps coordinate v into [0, extent) safely in IEEE-754 float32.
[[nodiscard]] inline float wrap_coord(float v, float extent) noexcept {
    if (extent <= 0.0f || !std::isfinite(v)) {
        return 0.0f;
    }
    float r = std::fmod(v, extent);
    if (r < 0.0f) {
        r += extent;
    }
    // Guard against -eps + extent rounding up to extent in float32, and -0.0f.
    if (r >= extent || r == 0.0f) {
        r = 0.0f;
    }
    return r;
}

// Clamps coordinate v into [0, nextafter(extent, 0)] so floor(v / extent * N) < N.
[[nodiscard]] inline float clamp_coord(float v, float extent) noexcept {
    if (extent <= 0.0f || !std::isfinite(v)) {
        return 0.0f;
    }
    const float max_val = std::nextafter(extent, 0.0f);
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (v >= max_val) {
        return max_val;
    }
    return v;
}

[[nodiscard]] inline float apply_topology_coord(float v, float extent, Topology topology) noexcept {
    return topology == Topology::Toroidal ? wrap_coord(v, extent) : clamp_coord(v, extent);
}

// Shortest signed delta from `from` to `to` under the given topology.
[[nodiscard]] inline float shortest_delta(float from, float to, float extent, Topology topology) noexcept {
    float d = to - from;
    if (topology == Topology::Toroidal && extent > 0.0f) {
        const float half = 0.5f * extent;
        if (d > half || d < -half) {
            d = std::fmod(d + half, extent);
            if (d < 0.0f) {
                d += extent;
            }
            d -= half;
        }
    }
    return d;
}

[[nodiscard]] inline Vec2 shortest_delta_vec(Vec2 from, Vec2 to, float width, float height, Topology topology) noexcept {
    return {
        shortest_delta(from.x, to.x, width, topology),
        shortest_delta(from.y, to.y, height, topology),
    };
}

// Wraps angle into [-pi, pi).
[[nodiscard]] inline float wrap_angle(float angle) noexcept {
    if (!std::isfinite(angle)) {
        return 0.0f;
    }
    float r = std::fmod(angle + kPi, kTwoPi);
    if (r < 0.0f) {
        r += kTwoPi;
    }
    r -= kPi;
    if (r >= kPi) {
        r -= kTwoPi;
    }
    return r == 0.0f ? 0.0f : r;
}

[[nodiscard]] inline int wrap_grid_index(int idx, int size) noexcept {
    if (size <= 0) {
        return 0;
    }
    int r = idx % size;
    return r < 0 ? r + size : r;
}

[[nodiscard]] inline int clamp_grid_index(int idx, int size) noexcept {
    if (size <= 0) {
        return 0;
    }
    return std::clamp(idx, 0, size - 1);
}

// Deterministic FNV-1a 64-bit hasher for state verification.
class StateHasher {
public:
    static constexpr uint64_t kOffsetBasis = 14695981039346656037ULL;
    static constexpr uint64_t kPrime = 1099511628211ULL;

    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            hash_ ^= (v & 0xFFULL);
            hash_ *= kPrime;
            v >>= 8;
        }
    }

    void mix_u32(uint32_t v) noexcept {
        for (int i = 0; i < 4; ++i) {
            hash_ ^= (v & 0xFFU);
            hash_ *= kPrime;
            v >>= 8;
        }
    }

    void mix_u8(uint8_t v) noexcept {
        hash_ ^= v;
        hash_ *= kPrime;
    }

    void mix_f32(float v) noexcept {
        // Canonicalize -0.0f to +0.0f and NaN to a single canonical bit pattern.
        if (v == 0.0f) {
            v = 0.0f;
        } else if (std::isnan(v)) {
            mix_u32(0x7FC00000U);
            return;
        }
        mix_u32(std::bit_cast<uint32_t>(v));
    }

    void mix_f64(double v) noexcept {
        if (v == 0.0) {
            v = 0.0;
        } else if (std::isnan(v)) {
            mix_u64(0x7FF8000000000000ULL);
            return;
        }
        mix_u64(std::bit_cast<uint64_t>(v));
    }

    [[nodiscard]] uint64_t finish() const noexcept { return hash_; }

private:
    uint64_t hash_ = kOffsetBasis;
};

} // namespace cc
