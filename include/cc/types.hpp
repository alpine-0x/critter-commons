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

enum class MapPreset : uint8_t {
    Archipelago = 0,
    RiverDelta = 1,
    VolcanicAtoll = 2,
    AlpineLakes = 3,
    CanyonOasis = 4,
    Continent = 5,
};

enum class BiomeTarget : uint8_t {
    Diverse = 0,
    DeepSea = 1,
    ShallowsReef = 2,
    BeachMarsh = 3,
    Meadow = 4,
    Forest = 5,
    Desert = 6,
    Alpine = 7,
    Swamp = 8,
    Savanna = 9,
    Tundra = 10,
    Volcanic = 11,
};

enum class WeatherKind : uint8_t {
    Clear = 0,
    OvercastFog = 1,
    Rain = 2,
    Thunderstorm = 3,
    DroughtHeatwave = 4,
    SnowStorm = 5,
};

enum class WeatherMode : uint8_t {
    Dynamic = 0,
    PinnedClear = 1,
    PinnedOvercastFog = 2,
    PinnedRain = 3,
    PinnedThunderstorm = 4,
    PinnedDroughtHeatwave = 5,
    PinnedSnowStorm = 6,
};

enum class StartOrigin : uint8_t {
    MultiHabitat = 0,
    AquaticOrigin = 1,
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

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator+(Vec3 o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(Vec3 o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    Vec3& operator+=(Vec3 o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(Vec3 o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
    Vec3& operator/=(float s) noexcept { x /= s; y /= s; z /= s; return *this; }

    [[nodiscard]] constexpr float dot(Vec3 o) const noexcept {
        return x * o.x + y * o.y + z * o.z;
    }

    [[nodiscard]] constexpr Vec3 cross(Vec3 o) const noexcept {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x,
        };
    }

    [[nodiscard]] constexpr float length_sq() const noexcept { return x * x + y * y + z * z; }
    [[nodiscard]] float length() const noexcept { return std::sqrt(length_sq()); }

    [[nodiscard]] Vec3 normalized(Vec3 fallback = {0.0f, 0.0f, 0.0f}) const noexcept {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            return fallback;
        }
        const double dx = static_cast<double>(x);
        const double dy = static_cast<double>(y);
        const double dz = static_cast<double>(z);
        const double len_sq = dx * dx + dy * dy + dz * dz;
        if (!std::isfinite(len_sq) || len_sq <= 1e-12) {
            return fallback;
        }
        const double inv_len = 1.0 / std::sqrt(len_sq);
        const Vec3 res{
            static_cast<float>(dx * inv_len),
            static_cast<float>(dy * inv_len),
            static_cast<float>(dz * inv_len),
        };
        if (!std::isfinite(res.x) || !std::isfinite(res.y) || !std::isfinite(res.z)) {
            return fallback;
        }
        return {
            res.x == 0.0f ? 0.0f : res.x,
            res.y == 0.0f ? 0.0f : res.y,
            res.z == 0.0f ? 0.0f : res.z,
        };
    }
};

[[nodiscard]] constexpr Vec3 operator*(float s, Vec3 v) noexcept { return {s * v.x, s * v.y, s * v.z}; }
[[nodiscard]] constexpr float dot(Vec3 a, Vec3 b) noexcept { return a.dot(b); }
[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept { return a.cross(b); }

// Right-handed Z-up quaternion rotation helper:
// Identity basis: forward = (+1, 0, 0), right = (0, -1, 0), up = (0, 0, +1).
// Intrinsic yaw-pitch-roll (from_euler_yxz):
//   yaw   : rotation around +Z (CCW in XY plane, matches 2D heading cos/sin)
//   pitch : rotation around local right (-Y), positive pitches nose UP toward +Z
//   roll  : rotation around local forward (+X), positive banks right wing down
struct Quat {
    float w = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    [[nodiscard]] static constexpr Quat identity() noexcept {
        return {1.0f, 0.0f, 0.0f, 0.0f};
    }

    [[nodiscard]] Quat normalized() const noexcept {
        const double dw = static_cast<double>(w);
        const double dx = static_cast<double>(x);
        const double dy = static_cast<double>(y);
        const double dz = static_cast<double>(z);
        const double len_sq = dw * dw + dx * dx + dy * dy + dz * dz;
        if (!std::isfinite(len_sq) || len_sq <= 1e-20) {
            return identity();
        }
        const double inv = 1.0 / std::sqrt(len_sq);
        float rw = static_cast<float>(dw * inv);
        float rx = static_cast<float>(dx * inv);
        float ry = static_cast<float>(dy * inv);
        float rz = static_cast<float>(dz * inv);
        if (!std::isfinite(rw) || !std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz)) {
            return identity();
        }
        // Canonicalize hemisphere and -0.0f for deterministic serialization/hashing.
        if (rw < 0.0f || (rw == 0.0f && (rx < 0.0f || (rx == 0.0f && (ry < 0.0f || (ry == 0.0f && rz < 0.0f)))))) {
            rw = -rw;
            rx = -rx;
            ry = -ry;
            rz = -rz;
        }
        return {
            rw == 0.0f ? 0.0f : rw,
            rx == 0.0f ? 0.0f : rx,
            ry == 0.0f ? 0.0f : ry,
            rz == 0.0f ? 0.0f : rz,
        };
    }

    [[nodiscard]] static Quat from_axis_angle(Vec3 axis, float radians) noexcept {
        if (!std::isfinite(radians)) {
            return identity();
        }
        const Vec3 u = axis.normalized({0.0f, 0.0f, 0.0f});
        if (u.length_sq() <= 0.5f) {
            return identity();
        }
        const float half = 0.5f * radians;
        const float s = std::sin(half);
        const float c = std::cos(half);
        return Quat{c, u.x * s, u.y * s, u.z * s}.normalized();
    }

    [[nodiscard]] static Quat from_euler_yxz(float yaw, float pitch, float roll) noexcept {
        if (!std::isfinite(yaw)) yaw = 0.0f;
        if (!std::isfinite(pitch)) pitch = 0.0f;
        if (!std::isfinite(roll)) roll = 0.0f;

        const float hy = 0.5f * yaw;
        const float hp = 0.5f * pitch;
        const float hr = 0.5f * roll;

        const Quat q_yaw{std::cos(hy), 0.0f, 0.0f, std::sin(hy)};
        const Quat q_pitch{std::cos(hp), 0.0f, -std::sin(hp), 0.0f};
        const Quat q_roll{std::cos(hr), std::sin(hr), 0.0f, 0.0f};
        return (q_yaw * q_pitch * q_roll).normalized();
    }

    [[nodiscard]] constexpr Quat conjugate() const noexcept {
        return {w, -x, -y, -z};
    }

    [[nodiscard]] constexpr Quat operator*(Quat o) const noexcept {
        return {
            w * o.w - x * o.x - y * o.y - z * o.z,
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
        };
    }

    [[nodiscard]] constexpr Vec3 rotate_vec(Vec3 v) const noexcept {
        const Vec3 qv{x, y, z};
        const Vec3 t = qv.cross(v) * 2.0f;
        return v + t * w + qv.cross(t);
    }

    [[nodiscard]] constexpr Vec3 forward() const noexcept {
        return rotate_vec({1.0f, 0.0f, 0.0f});
    }

    [[nodiscard]] constexpr Vec3 right() const noexcept {
        return rotate_vec({0.0f, -1.0f, 0.0f});
    }

    [[nodiscard]] constexpr Vec3 up() const noexcept {
        return rotate_vec({0.0f, 0.0f, 1.0f});
    }
};

// 3x3 rotation matrix helper stored as column vectors (cx, cy, cz) mapping local -> world.
struct Mat3 {
    Vec3 cx{1.0f, 0.0f, 0.0f};
    Vec3 cy{0.0f, 1.0f, 0.0f};
    Vec3 cz{0.0f, 0.0f, 1.0f};

    [[nodiscard]] static constexpr Mat3 identity() noexcept {
        return {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
        };
    }

    [[nodiscard]] static Mat3 from_quat(Quat q) noexcept {
        const Quat u = q.normalized();
        return {
            u.rotate_vec({1.0f, 0.0f, 0.0f}),
            u.rotate_vec({0.0f, 1.0f, 0.0f}),
            u.rotate_vec({0.0f, 0.0f, 1.0f}),
        };
    }

    [[nodiscard]] static Mat3 from_euler_yxz(float yaw, float pitch, float roll) noexcept {
        return from_quat(Quat::from_euler_yxz(yaw, pitch, roll));
    }

    [[nodiscard]] constexpr Vec3 rotate_vec(Vec3 v) const noexcept {
        return {
            cx.x * v.x + cy.x * v.y + cz.x * v.z,
            cx.y * v.x + cy.y * v.y + cz.y * v.z,
            cx.z * v.x + cy.z * v.y + cz.z * v.z,
        };
    }

    [[nodiscard]] constexpr Mat3 transpose() const noexcept {
        return {
            {cx.x, cy.x, cz.x},
            {cx.y, cy.y, cz.y},
            {cx.z, cy.z, cz.z},
        };
    }

    [[nodiscard]] constexpr Mat3 operator*(Mat3 o) const noexcept {
        return {
            rotate_vec(o.cx),
            rotate_vec(o.cy),
            rotate_vec(o.cz),
        };
    }

    [[nodiscard]] constexpr Vec3 forward() const noexcept { return cx; }
    [[nodiscard]] constexpr Vec3 right() const noexcept { return -cy; }
    [[nodiscard]] constexpr Vec3 up() const noexcept { return cz; }
};

struct EntityHandle {
    static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

    uint32_t slot = kInvalidSlot;
    uint32_t generation = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept { return slot != kInvalidSlot; }
    constexpr bool operator==(const EntityHandle&) const noexcept = default;
};

inline constexpr EntityHandle kInvalidHandle{};

struct WorldObjectHandle {
    static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

    uint32_t slot = kInvalidSlot;
    uint32_t generation = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept { return slot != kInvalidSlot; }
    constexpr bool operator==(const WorldObjectHandle&) const noexcept = default;
};

inline constexpr WorldObjectHandle kInvalidObjectHandle{};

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
