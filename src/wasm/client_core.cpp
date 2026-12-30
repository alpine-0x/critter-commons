#include "cc/wasm_client_core.hpp"

#if !defined(__wasm32__)
#include <vector>
#endif

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

// ============================================================================
// Freestanding Runtime (wasm32-unknown-unknown zero-import support)
// ============================================================================

#if defined(__wasm32__)
extern "C" {
extern unsigned char __heap_base;

__attribute__((no_builtin("memcpy")))
void* memcpy(void* dst, const void* src, size_t n) {
    volatile unsigned char* d = static_cast<volatile unsigned char*>(dst);
    const volatile unsigned char* s = static_cast<const volatile unsigned char*>(src);
    for (size_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

__attribute__((no_builtin("memset")))
void* memset(void* dst, int c, size_t n) {
    volatile unsigned char* d = static_cast<volatile unsigned char*>(dst);
    const unsigned char v = static_cast<unsigned char>(c);
    for (size_t i = 0; i < n; ++i) {
        d[i] = v;
    }
    return dst;
}

__attribute__((no_builtin("memmove")))
void* memmove(void* dst, const void* src, size_t n) {
    volatile unsigned char* d = static_cast<volatile unsigned char*>(dst);
    const volatile unsigned char* s = static_cast<const volatile unsigned char*>(src);
    if (d < s) {
        for (size_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    } else if (d > s) {
        for (size_t i = n; i > 0; --i) {
            d[i - 1] = s[i - 1];
        }
    }
    return dst;
}
} // extern "C"
#endif

namespace {

constexpr float kPiF = 3.14159265358979323846f;
constexpr float kTwoPiF = 6.28318530717958647692f;
[[maybe_unused]] constexpr float kHalfPiF = 1.57079632679489661923f;
constexpr double kPiD = 3.14159265358979323846;
constexpr double kHalfPiD = 1.57079632679489661923;
constexpr double kTwoOverPiD = 0.63661977236758134308;

// Entity flags & organ constants matching include/cc/entity_pool.hpp & include/cc/morphology.hpp
constexpr uint8_t kEntFlagDormant = 1U << 1;
constexpr uint8_t kEntFlagSpore = 1U << 3;
[[maybe_unused]] constexpr uint8_t kEffectFlagWebbed = 1U << 1;
constexpr uint8_t kEffectFlagShocking = 1U << 2;
constexpr uint8_t kEffectFlagLaunching = 1U << 3;

constexpr uint8_t kEffKindSilkProj = 0U;
constexpr uint8_t kEffKindWebAnchor = 1U;
constexpr uint8_t kEffKindInkCloud = 2U;
constexpr uint8_t kEffKindVenomGlob = 3U;
constexpr uint8_t kEffKindElecPulse = 4U;
constexpr uint8_t kEffKindAcoustRing = 5U;

constexpr uint32_t kMaxOverlayPixels = cc::kMaxFieldOverlayDim * cc::kMaxFieldOverlayDim;
constexpr uint32_t kMaxFloraSitesCap = 65536U;
constexpr uint32_t kMaxFloraChunksCap = 4096U;
constexpr float kFloraChunkWorldSize = 256.0f;

// ============================================================================
// Freestanding Bit-Level & Math Utilities (Safe Under -ffast-math)
// ============================================================================

[[nodiscard]] inline uint32_t f32_to_bits(float v) noexcept {
    uint32_t b = 0;
    __builtin_memcpy(&b, &v, 4);
    return b;
}

[[nodiscard]] inline float bits_to_f32(uint32_t b) noexcept {
    float v = 0.0f;
    __builtin_memcpy(&v, &b, 4);
    return v;
}

[[nodiscard]] inline bool bits_is_finite(uint32_t b) noexcept {
    return (b & 0x7F800000U) != 0x7F800000U;
}

[[nodiscard]] inline bool cc_isfinite(float v) noexcept {
    return bits_is_finite(f32_to_bits(v));
}

[[nodiscard]] inline float cc_fabsf(float v) noexcept {
    return bits_to_f32(f32_to_bits(v) & 0x7FFFFFFFU);
}

[[nodiscard]] inline float cc_minf(float a, float b) noexcept {
    return a < b ? a : b;
}

[[nodiscard]] inline float cc_maxf(float a, float b) noexcept {
    return a > b ? a : b;
}

[[nodiscard]] inline float cc_clampf(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

[[nodiscard]] inline uint32_t cc_minu(uint32_t a, uint32_t b) noexcept {
    return a < b ? a : b;
}

[[nodiscard]] inline uint32_t cc_maxu(uint32_t a, uint32_t b) noexcept {
    return a > b ? a : b;
}

[[nodiscard]] inline int32_t cc_clampi(int32_t v, int32_t lo, int32_t hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

[[nodiscard]] inline float cc_lerpf(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

[[nodiscard]] inline float cc_floorf(float x) noexcept {
    if (!cc_isfinite(x)) return 0.0f;
#if defined(__wasm32__)
    return __builtin_floorf(x);
#else
    if (x >= -2147483648.0f && x < 2147483648.0f) {
        const int32_t i = static_cast<int32_t>(x);
        if (static_cast<float>(i) == x) return x;
        return (x < static_cast<float>(i)) ? static_cast<float>(i - 1) : static_cast<float>(i);
    }
    return x;
#endif
}

[[nodiscard]] inline float cc_ceilf(float x) noexcept {
    if (!cc_isfinite(x)) return 0.0f;
#if defined(__wasm32__)
    return __builtin_ceilf(x);
#else
    if (x >= -2147483648.0f && x < 2147483648.0f) {
        const int32_t i = static_cast<int32_t>(x);
        if (static_cast<float>(i) == x) return x;
        return (x > static_cast<float>(i)) ? static_cast<float>(i + 1) : static_cast<float>(i);
    }
    return x;
#endif
}

[[nodiscard]] inline float cc_roundf(float x) noexcept {
    if (!cc_isfinite(x)) return 0.0f;
    return (x >= 0.0f) ? cc_floorf(x + 0.5f) : cc_ceilf(x - 0.5f);
}

[[nodiscard]] inline double cc_floor_d(double x) noexcept {
#if defined(__wasm32__)
    return __builtin_floor(x);
#else
    if (x >= -4503599627370496.0 && x < 4503599627370496.0) {
        const int64_t i = static_cast<int64_t>(x);
        return (x < static_cast<double>(i)) ? static_cast<double>(i - 1) : static_cast<double>(i);
    }
    return x;
#endif
}

[[nodiscard]] inline double cc_ceil_d(double x) noexcept {
#if defined(__wasm32__)
    return __builtin_ceil(x);
#else
    if (x >= -4503599627370496.0 && x < 4503599627370496.0) {
        const int64_t i = static_cast<int64_t>(x);
        return (x > static_cast<double>(i)) ? static_cast<double>(i + 1) : static_cast<double>(i);
    }
    return x;
#endif
}

[[nodiscard]] inline double cc_round_d(double x) noexcept {
    return (x >= 0.0) ? cc_floor_d(x + 0.5) : cc_ceil_d(x - 0.5);
}

[[nodiscard]] inline float cc_sqrtf(float x) noexcept {
    if (!cc_isfinite(x) || x <= 0.0f) return 0.0f;
#if defined(__wasm32__)
    return __builtin_sqrtf(x);
#else
    double y = static_cast<double>(x);
    uint32_t i = f32_to_bits(x);
    i = 0x1FBD1DF5U + (i >> 1);
    double g = static_cast<double>(bits_to_f32(i));
    g = 0.5 * (g + y / g);
    g = 0.5 * (g + y / g);
    g = 0.5 * (g + y / g);
    g = 0.5 * (g + y / g);
    return static_cast<float>(g);
#endif
}

// Overflow-free double-precision modular reduction for arbitrary finite floats (zero integer casts).
[[nodiscard]] inline double cc_fmod_pos_d(double x, double period) noexcept {
    if (!(period > 0.0)) return 0.0;
    const double ax = (x < 0.0) ? -x : x;
    if (ax <= 1.0e8 * period) {
        const double q = x / period;
        const double t = (q >= 0.0) ? cc_floor_d(q) : cc_ceil_d(q);
        return x - t * period;
    }
    double scale = period;
    while (scale * 2.0 <= ax) {
        scale *= 2.0;
    }
    double r = x;
    while (scale >= period) {
        if (r >= scale) r -= scale;
        else if (r <= -scale) r += scale;
        scale *= 0.5;
    }
    return r;
}

[[nodiscard]] inline float cc_fmodf(float x, float y) noexcept {
    if (!cc_isfinite(x) || !cc_isfinite(y) || y == 0.0f) return 0.0f;
    const double yd = (y < 0.0f) ? -static_cast<double>(y) : static_cast<double>(y);
    return static_cast<float>(cc_fmod_pos_d(static_cast<double>(x), yd));
}

// High-precision Cody-Waite range-reduced sin/cos for unbounded gait_phase values.
inline void cc_sincos_impl(float x, float& out_s, float& out_c) noexcept {
    if (!cc_isfinite(x)) {
        out_s = 0.0f;
        out_c = 1.0f;
        return;
    }
    constexpr double kTwoPiD = 6.283185307179586476925286766559;
    double xd = static_cast<double>(x);
    if (xd > 1.0e8 || xd < -1.0e8) {
        xd = cc_fmod_pos_d(xd, kTwoPiD);
    }
    const double k = cc_round_d(xd * kTwoOverPiD);
    const int64_t q = static_cast<int64_t>(k);

    // 3-part pi/2 reduction in double precision (< 1e-12 residual across huge inputs)
    constexpr double kPio2_1 = 1.57079632673412561417;
    constexpr double kPio2_2 = 6.07710050630396597660e-11;
    constexpr double kPio2_3 = 2.02226624879595063154e-21;
    const double r = ((xd - k * kPio2_1) - k * kPio2_2) - k * kPio2_3;
    const double r2 = r * r;

    const double s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 +
                     r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0 - r2 / 39916800.0)))));
    const double c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 +
                     r2 * (1.0 / 40320.0 - r2 / 3628800.0))));

    switch (static_cast<uint32_t>(q) & 3U) {
        case 0U: out_s = static_cast<float>(s);  out_c = static_cast<float>(c);  break;
        case 1U: out_s = static_cast<float>(c);  out_c = static_cast<float>(-s); break;
        case 2U: out_s = static_cast<float>(-s); out_c = static_cast<float>(-c); break;
        default: out_s = static_cast<float>(-c); out_c = static_cast<float>(s);  break;
    }
}

[[nodiscard]] inline float cc_sinf(float x) noexcept {
    float s = 0.0f;
    float c = 1.0f;
    cc_sincos_impl(x, s, c);
    return s;
}

[[nodiscard]] inline float cc_cosf(float x) noexcept {
    float s = 0.0f;
    float c = 1.0f;
    cc_sincos_impl(x, s, c);
    return c;
}

[[maybe_unused]] [[nodiscard]] inline float cc_atan2f(float y, float x) noexcept {
    if (!cc_isfinite(y) || !cc_isfinite(x)) return 0.0f;
    if (x == 0.0f && y == 0.0f) return 0.0f;
    const float ax = cc_fabsf(x);
    const float ay = cc_fabsf(y);
    const float mn = cc_minf(ax, ay);
    const float mx = cc_maxf(ax, ay);
    const double t = static_cast<double>(mn) / static_cast<double>(mx);
    const double t2 = t * t;
    // Minimax rational/poly atan on [0, 1] accurate to ~1e-7
    double a = t * (0.9999999935 + t2 * (-0.3333322014 + t2 * (0.1999173131 +
               t2 * (-0.1419112842 + t2 * (0.1058325410 + t2 * (-0.0729098000 +
               t2 * (0.0394022300 - t2 * 0.0132110400)))))));
    if (ay > ax) a = kHalfPiD - a;
    if (x < 0.0f) a = kPiD - a;
    if (y < 0.0f) a = -a;
    return static_cast<float>(a);
}

[[nodiscard]] inline float cc_expf(float x) noexcept {
    if (!cc_isfinite(x)) return 0.0f;
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr double kInvLn2 = 1.44269504088896340736;
    constexpr double kLn2Hi = 0.69314718055994530942;
    const double xd = static_cast<double>(x);
    const double kd = cc_round_d(xd * kInvLn2);
    const int32_t k = static_cast<int32_t>(kd);
    const double r = xd - kd * kLn2Hi;
    const double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 +
                     r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    const uint32_t pow2_bits = static_cast<uint32_t>(k + 127) << 23;
    return static_cast<float>(p) * bits_to_f32(pow2_bits);
}

[[nodiscard]] inline float cc_wrap_angle(float a) noexcept {
    if (!cc_isfinite(a)) return 0.0f;
    constexpr double kTwoPiD = 6.283185307179586476925286766559;
    double r = cc_fmod_pos_d(static_cast<double>(a) + kPiD, kTwoPiD);
    if (r < 0.0) r += kTwoPiD;
    r -= kPiD;
    if (r >= kPiD) r -= kTwoPiD;
    const float rf = static_cast<float>(r);
    return rf == 0.0f ? 0.0f : rf;
}

[[nodiscard]] inline float cc_lerp_angle(float a, float b, float t) noexcept {
    return cc_wrap_angle(a + cc_wrap_angle(b - a) * t);
}

[[nodiscard]] inline float cc_shortest_delta(float from, float to, float extent, uint32_t topo) noexcept {
    float d = to - from;
    if (topo == 0U && extent > 0.0f) {
        const float half = 0.5f * extent;
        if (d > half || d < -half) {
            d = cc_fmodf(d + half, extent);
            if (d < 0.0f) d += extent;
            d -= half;
        }
    }
    return d;
}

// ============================================================================
// Unaligned Little-Endian Wire Readers (Zero UB)
// ============================================================================

[[nodiscard]] inline uint8_t read_u8(const uint8_t* p) noexcept { return p[0]; }
[[nodiscard]] inline int8_t read_i8(const uint8_t* p) noexcept { return static_cast<int8_t>(p[0]); }

[[nodiscard]] inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

[[nodiscard]] inline int16_t read_i16_le(const uint8_t* p) noexcept {
    return static_cast<int16_t>(read_u16_le(p));
}

[[nodiscard]] inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

[[nodiscard]] inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (uint32_t i = 0; i < 8U; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8U);
    }
    return v;
}

[[nodiscard]] inline bool read_f32_le_checked(const uint8_t* p, float& out) noexcept {
    const uint32_t bits = read_u32_le(p);
    if (!bits_is_finite(bits)) {
        out = 0.0f;
        return false;
    }
    out = bits_to_f32(bits);
    return true;
}

[[nodiscard]] inline float read_f32_le_safe(const uint8_t* p) noexcept {
    const uint32_t bits = read_u32_le(p);
    return bits_is_finite(bits) ? bits_to_f32(bits) : 0.0f;
}

inline void write_u32_unaligned(void* dst, uint32_t v) noexcept {
    __builtin_memcpy(dst, &v, 4);
}

// ============================================================================
// 3D Math (Quaternion Z-up right-handed matching cc::Quat & math3d.js)
// ============================================================================

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Quatf {
    float w = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    [[nodiscard]] Quatf normalized() const noexcept {
        const double dw = static_cast<double>(w);
        const double dx = static_cast<double>(x);
        const double dy = static_cast<double>(y);
        const double dz = static_cast<double>(z);
        const double len_sq = dw * dw + dx * dx + dy * dy + dz * dz;
        if (!(len_sq > 1e-20)) {
            return {1.0f, 0.0f, 0.0f, 0.0f};
        }
        const float inv = 1.0f / cc_sqrtf(static_cast<float>(len_sq));
        float rw = w * inv;
        float rx = x * inv;
        float ry = y * inv;
        float rz = z * inv;
        if (!cc_isfinite(rw) || !cc_isfinite(rx) || !cc_isfinite(ry) || !cc_isfinite(rz)) {
            return {1.0f, 0.0f, 0.0f, 0.0f};
        }
        return {rw, rx, ry, rz};
    }

    [[nodiscard]] Quatf operator*(const Quatf& o) const noexcept {
        return {
            w * o.w - x * o.x - y * o.y - z * o.z,
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
        };
    }

    [[nodiscard]] static Quatf from_euler_yxz(float yaw, float pitch, float roll) noexcept {
        const float hy = 0.5f * (cc_isfinite(yaw) ? yaw : 0.0f);
        const float hp = 0.5f * (cc_isfinite(pitch) ? pitch : 0.0f);
        const float hr = 0.5f * (cc_isfinite(roll) ? roll : 0.0f);

        float sy = 0.0f, cy = 1.0f;
        float sp = 0.0f, cp = 1.0f;
        float sr = 0.0f, cr = 1.0f;
        cc_sincos_impl(hy, sy, cy);
        cc_sincos_impl(hp, sp, cp);
        cc_sincos_impl(hr, sr, cr);

        const float ypw = cy * cp;
        const float ypx = sy * sp;
        const float ypy = -cy * sp;
        const float ypz = sy * cp;

        const Quatf q{
            ypw * cr - ypx * sr,
            ypw * sr + ypx * cr,
            ypy * cr + ypz * sr,
            ypz * cr - ypy * sr,
        };
        return q.normalized();
    }

    [[nodiscard]] Vec3f forward() const noexcept {
        return {
            1.0f - 2.0f * (y * y + z * z),
            2.0f * (x * y + w * z),
            2.0f * (x * z - w * y),
        };
    }

    [[nodiscard]] Vec3f rotate_vec(Vec3f v) const noexcept {
        const float tx = 2.0f * (y * v.z - z * v.y);
        const float ty = 2.0f * (z * v.x - x * v.z);
        const float tz = 2.0f * (x * v.y - y * v.x);
        return {
            v.x + w * tx + (y * tz - z * ty),
            v.y + w * ty + (z * tx - x * tz),
            v.z + w * tz + (x * ty - y * tx),
        };
    }
};

// ============================================================================
// Internal Compact Pools (Pre-Allocated in Linear Arena)
// ============================================================================

struct WireSegment {
    int8_t parent_idx;
    uint8_t organ_type;
    int8_t side;
    uint8_t gp_channel;
    uint8_t hp_u8;
    uint8_t param;
    uint8_t attach_u_u8;
    uint8_t length_u8;
    uint8_t rx_u8;
    uint8_t ry_u8;
    uint8_t cpg_freq_u8;
    uint8_t cpg_water_scale_u8;
    int16_t attach_yaw_q;
    int16_t attach_pitch_q;
    int16_t rest_yaw_q;
    int16_t rest_pitch_q;
    int8_t cpg_amp_pitch_i8;
    int8_t cpg_amp_yaw_i8;
    int16_t cpg_phase_q;
};
static_assert(sizeof(WireSegment) == cc::kWireSegBytes, "WireSegment must be 24 bytes");

struct NearEntityData {
    uint64_t id;
    uint32_t slot;
    uint32_t species_id;
    float com_x;
    float com_y;
    float com_z;
    float x;
    float y;
    float z;
    float px;
    float py;
    float pz;
    float gait_phase;
    float p_gait_phase;
    float yaw;
    float pitch;
    float roll;
    float pyaw;
    float ppitch;
    float proll;
    float gait_drive;
    float turn;
    float pitch_jump;
    float limb_action;
    float bounding_radius;
    float r;
    float g;
    float b;
    float glow;
    float hp;
    float ingest;
    float display;
    float vocal;
    uint16_t group_id16;
    uint8_t r8;
    uint8_t g8;
    uint8_t b8;
    uint8_t glow4;
    uint8_t hp8;
    uint8_t flags;
    uint8_t in_group;
    uint8_t effect_flags;
    uint8_t pattern_byte;
    uint8_t grown_count;
    uint8_t sex;
    uint8_t social_role;
    uint8_t has_prev;
};

struct LatchRecord {
    float ax, ay, az;
    float bx, by, bz;
    uint8_t latch_type;
};

struct SocialLinkRecord {
    float ax, ay, az;
    float bx, by, bz;
    uint8_t link_type;
};

struct WorldEffectRecord {
    uint8_t kind;
    uint8_t flags;
    float age_frac;
    float r, g, b;
    float x, y, z;
    float bx, by, bz;
    float radius;
};

struct WorldObjectRecord {
    uint8_t kind;
    uint8_t flags;
    float progress;
    float r, g, b;
    float x, y, z;
    float radius;
};

struct FloraSite {
    float x, y, z;
    float base_scale;
    float r, g, b;
    float yaw;
    float prio;
    uint16_t gx, gy;
    uint8_t kind; // 0=tree, 1=shrub, 2=kelp, 3=rock
};

struct FloraChunk {
    uint32_t offset;
    uint32_t count;
};

struct OrganTempMeta {
    uint8_t mesh_id;
};

// Organ role accent colors matching web/js/renderer.js ORGAN_TINT
constexpr float kOrganTint[18][4] = {
    {1.00f, 0.96f, 0.88f, 0.12f}, // 0 Core
    {0.35f, 0.82f, 0.98f, 0.24f}, // 1 Mouth
    {0.95f, 0.88f, 0.80f, 0.45f}, // 2 Spike
    {0.62f, 0.70f, 0.78f, 0.45f}, // 3 Armor
    {1.00f, 0.65f, 0.35f, 0.16f}, // 4 Muscle
    {0.96f, 0.98f, 1.00f, 0.75f}, // 5 Eye
    {0.18f, 0.86f, 0.38f, 0.52f}, // 6 Photosynthesizer
    {0.98f, 0.88f, 0.35f, 0.26f}, // 7 Fat
    {0.78f, 0.35f, 0.96f, 0.44f}, // 8 Venom
    {0.20f, 0.88f, 0.78f, 0.34f}, // 9 Pheromone
    {0.90f, 0.48f, 0.92f, 0.34f}, // 10 Grip
    {0.68f, 0.94f, 0.24f, 0.42f}, // 11 SporeSac
    {0.78f, 0.90f, 0.98f, 0.28f}, // 12 Wing
    {0.96f, 0.45f, 0.72f, 0.42f}, // 13 VocalSac
    {0.98f, 0.76f, 0.20f, 0.30f}, // 14 Ear
    {0.66f, 0.34f, 0.96f, 0.46f}, // 15 BioLauncher
    {0.14f, 0.88f, 0.96f, 0.50f}, // 16 Electrogen
    {0.98f, 0.44f, 0.54f, 0.44f}, // 17 Crest
};

// ============================================================================
// Global State (< 4 KiB in .bss; all large arrays live inside the linear arena)
// ============================================================================

struct ClientCoreState {
    bool initialized = false;
    bool world_ready = false;
    int32_t last_error = 0;

    // Linear arena layout:
    // [0 .. fixed_end)       -> pre-allocated pools & VBO buffers (fixed in cc_wasm_init)
    // [fixed_end .. terr_end)-> terrain + flora buffers (allocated/reused in WORLD_INIT)
    // [terr_end .. pkt_end)  -> incoming packet buffer (grown in cc_wasm_packet_buf_ptr)
    uintptr_t arena_base_addr = 0;
    uint32_t arena_total_bytes = 0;
    uint32_t fixed_end = 0;
    uint32_t terrain_bytes = 0;
    uint32_t packet_cap = 0;

    // Near-AOI slot pool
    uint32_t slot_cap = 0;
    uint32_t* slot_to_dense = nullptr;
    uint32_t* active_slots = nullptr;
    uint32_t near_count = 0;
    NearEntityData* near_ents = nullptr;
    WireSegment* near_segs = nullptr; // kWasmMaxNearEntities * kWireMaxBodySegments

    // Macro SoA (4-wide SIMD frustum culling)
    uint32_t macro_count = 0;
    float* macro_x = nullptr;
    float* macro_y = nullptr;
    float* macro_z = nullptr;
    uint32_t* macro_packed = nullptr;

    // Micro SoA
    uint32_t micro_count = 0;
    float* micro_x = nullptr;
    float* micro_y = nullptr;
    float* micro_z = nullptr;
    float* micro_yaw = nullptr;
    float* micro_phase = nullptr;
    uint8_t* micro_guild = nullptr;

    // Transient lists
    uint32_t latch_count = 0;
    LatchRecord* latches = nullptr;
    uint32_t social_link_count = 0;
    SocialLinkRecord* social_links = nullptr;
    uint32_t effect_count = 0;
    WorldEffectRecord* effects = nullptr;
    uint32_t world_obj_count = 0;
    WorldObjectRecord* world_objs = nullptr;

    // Pre-allocated output VBO buffers
    WasmVisibleTerrainChunk* visible_chunks = nullptr;
    float* terrain_chunk_verts = nullptr; // 24576 * 5 floats (20 B/vert)
    float* organ_inst_buf = nullptr;      // 65536 * 12 floats (48 B/inst)
    float* organ_temp_buf = nullptr;      // 65536 * 12 floats
    uint8_t* organ_temp_mesh = nullptr;   // 65536 bytes
    float* macro_inst_buf = nullptr;      // 131072 * 4 floats (16 B/inst)
    float* shadow_inst_buf = nullptr;     // 12288 * 8 floats (32 B/inst)
    float* micro_inst_buf = nullptr;      // 16384 * 8 floats (32 B/inst)
    float* flora_inst_buf = nullptr;      // 32768 * 8 floats (32 B/inst)
    float* world_obj_inst_buf = nullptr;  // 2048 * 8 floats (32 B/inst)
    float* effect_inst_buf = nullptr;     // 512 * 8 floats (32 B/inst)
    float* line_vert_buf = nullptr;       // 65536 * 4 floats (16 B/vert)
    WasmHerdLabel* herd_labels = nullptr; // 256 * 24 B

    // Fixed-size 256x256 overlay RGBA buffers + flora chunks
    uint8_t* eco_rgba = nullptr;          // kMaxOverlayPixels * 4
    uint8_t* phero_rgba = nullptr;        // kMaxOverlayPixels * 4
    uint8_t* plant_ov = nullptr;          // kMaxOverlayPixels
    FloraSite* flora_sites = nullptr;     // kMaxFloraSitesCap
    uint32_t flora_site_count = 0;
    FloraChunk* flora_chunks = nullptr;   // kMaxFloraChunksCap
    uint32_t flora_chunk_cols = 0;
    uint32_t flora_chunk_rows = 0;

    // Terrain dynamic region buffers (allocated inside [fixed_end .. fixed_end + terrain_bytes))
    uint16_t* height_u16 = nullptr;
    uint8_t* biome = nullptr;
    uint8_t* moisture = nullptr;
    uint8_t* river_flux = nullptr;
    int8_t* flow_vx = nullptr;
    int8_t* flow_vy = nullptr;
    uint8_t* height_rgba = nullptr;
    uint8_t* chunk_dirty = nullptr;

    // World & frame state
    uint64_t seed = 0;
    float sea_level = 0.0f;
    float max_z_wire = 320.0f;
    double last_delta_ms = 0.0;
    double delta_interval_ms = 33.3;

    // Interactive brush & vision state
    int32_t brush_active = 0;
    float brush_wx = 0.0f;
    float brush_wy = 0.0f;
    float brush_radius = 64.0f;
    uint32_t brush_rgba = 0xE672C458U;

    int32_t vision_active = 0;
    float vision_max_range = 96.0f;
    float vision_half_fov = 0.85f;
    float vision_hit_dist = 1.0f;
    float vision_hit_rel_angle = 0.0f;
    float vision_hit_rel_pitch = 0.0f;

    WasmFrameDescriptor desc{};
};

ClientCoreState g_core;
alignas(16) uint8_t g_scratch_buf[256];

#if !defined(__wasm32__)
std::vector<uint8_t> g_host_arena;
#endif

// ============================================================================
// Linear Memory Arena Manager
// ============================================================================

[[nodiscard]] inline uint32_t align16_u32(uint32_t v) noexcept {
    return (v + 15U) & ~15U;
}

[[maybe_unused]] [[nodiscard]] inline uintptr_t align16_ptr(uintptr_t v) noexcept {
    return (v + 15U) & ~uintptr_t{15U};
}

[[nodiscard]] bool arena_ensure_bytes(uint32_t needed_bytes) noexcept {
    if (needed_bytes <= g_core.arena_total_bytes) {
        return true;
    }
#if defined(__wasm32__)
    const uint64_t req_end = static_cast<uint64_t>(g_core.arena_base_addr) + needed_bytes;
    const uint64_t cur_mem_bytes = static_cast<uint64_t>(__builtin_wasm_memory_size(0)) * 65536ULL;
    if (req_end > cur_mem_bytes) {
        const uint64_t diff = req_end - cur_mem_bytes;
        const uint64_t pages = (diff + 65535ULL) / 65536ULL;
        const int32_t prev = __builtin_wasm_memory_grow(0, static_cast<int32_t>(pages));
        if (prev < 0) {
            g_core.last_error = -1;
            return false;
        }
    }
    g_core.arena_total_bytes = needed_bytes;
    return true;
#else
    g_host_arena.resize(needed_bytes);
    g_core.arena_base_addr = reinterpret_cast<uintptr_t>(g_host_arena.data());
    g_core.arena_total_bytes = needed_bytes;
    return true;
#endif
}

[[nodiscard]] uint32_t compute_fixed_end(uint32_t slot_cap) noexcept {
    uint32_t off = 0U;
    off += align16_u32(slot_cap * 4U);
    off += align16_u32(kWasmMaxNearEntities * 4U);
    off += align16_u32(kWasmMaxNearEntities * static_cast<uint32_t>(sizeof(NearEntityData)));
    off += align16_u32(kWasmMaxNearEntities * cc::kWireMaxBodySegments * static_cast<uint32_t>(sizeof(WireSegment)));

    off += align16_u32(kWasmMaxMacroEntities * 4U) * 4U;

    off += align16_u32(kWasmMaxMicroEntities * 4U) * 5U;
    off += align16_u32(kWasmMaxMicroEntities);

    off += align16_u32(kWasmMaxLatches * static_cast<uint32_t>(sizeof(LatchRecord)));
    off += align16_u32(kWasmMaxSocialLinks * static_cast<uint32_t>(sizeof(SocialLinkRecord)));
    off += align16_u32(kWasmMaxWorldEffects * static_cast<uint32_t>(sizeof(WorldEffectRecord)));
    off += align16_u32(kWasmMaxWorldObjects * static_cast<uint32_t>(sizeof(WorldObjectRecord)));

    off += align16_u32(kWasmMaxVisibleChunks * static_cast<uint32_t>(sizeof(WasmVisibleTerrainChunk)));
    off += align16_u32(kWasmMaxTerrainChunkVerts * 20U);
    off += align16_u32(kWasmMaxOrganInsts * 48U);
    off += align16_u32(kWasmMaxOrganInsts * 48U);
    off += align16_u32(kWasmMaxOrganInsts);
    off += align16_u32(kWasmMaxMacroInsts * 16U);
    off += align16_u32(kWasmMaxShadowInsts * 32U);
    off += align16_u32(kWasmMaxMicroInsts * 32U);
    off += align16_u32(kWasmMaxFloraInsts * 32U);
    off += align16_u32(kWasmMaxWorldObjInsts * 32U);
    off += align16_u32(kWasmMaxEffectInsts * 32U);
    off += align16_u32(kWasmMaxLineVerts * 16U);
    off += align16_u32(kWasmMaxHerdLabels * static_cast<uint32_t>(sizeof(WasmHerdLabel)));

    off += align16_u32(kMaxOverlayPixels * 4U) * 2U;
    off += align16_u32(kMaxOverlayPixels);
    off += align16_u32(kMaxFloraSitesCap * static_cast<uint32_t>(sizeof(FloraSite)));
    off += align16_u32(kMaxFloraChunksCap * static_cast<uint32_t>(sizeof(FloraChunk)));
    return off;
}

// Rebinds all arena-backed pointers after arena_base_addr may have moved (host vector resize)
// or after layout changes in cc_wasm_init / WORLD_INIT.
void bind_fixed_pointers() noexcept {
    if (g_core.arena_base_addr == 0U) return;
    uint8_t* base = reinterpret_cast<uint8_t*>(g_core.arena_base_addr);
    uint32_t off = 0U;
    auto alloc = [&](uint32_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off += align16_u32(bytes);
        return p;
    };

    g_core.slot_to_dense = reinterpret_cast<uint32_t*>(alloc(g_core.slot_cap * 4U));
    g_core.active_slots = reinterpret_cast<uint32_t*>(alloc(kWasmMaxNearEntities * 4U));
    g_core.near_ents = reinterpret_cast<NearEntityData*>(alloc(kWasmMaxNearEntities * static_cast<uint32_t>(sizeof(NearEntityData))));
    g_core.near_segs = reinterpret_cast<WireSegment*>(alloc(kWasmMaxNearEntities * cc::kWireMaxBodySegments * static_cast<uint32_t>(sizeof(WireSegment))));

    g_core.macro_x = reinterpret_cast<float*>(alloc(kWasmMaxMacroEntities * 4U));
    g_core.macro_y = reinterpret_cast<float*>(alloc(kWasmMaxMacroEntities * 4U));
    g_core.macro_z = reinterpret_cast<float*>(alloc(kWasmMaxMacroEntities * 4U));
    g_core.macro_packed = reinterpret_cast<uint32_t*>(alloc(kWasmMaxMacroEntities * 4U));

    g_core.micro_x = reinterpret_cast<float*>(alloc(kWasmMaxMicroEntities * 4U));
    g_core.micro_y = reinterpret_cast<float*>(alloc(kWasmMaxMicroEntities * 4U));
    g_core.micro_z = reinterpret_cast<float*>(alloc(kWasmMaxMicroEntities * 4U));
    g_core.micro_yaw = reinterpret_cast<float*>(alloc(kWasmMaxMicroEntities * 4U));
    g_core.micro_phase = reinterpret_cast<float*>(alloc(kWasmMaxMicroEntities * 4U));
    g_core.micro_guild = alloc(kWasmMaxMicroEntities);

    g_core.latches = reinterpret_cast<LatchRecord*>(alloc(kWasmMaxLatches * static_cast<uint32_t>(sizeof(LatchRecord))));
    g_core.social_links = reinterpret_cast<SocialLinkRecord*>(alloc(kWasmMaxSocialLinks * static_cast<uint32_t>(sizeof(SocialLinkRecord))));
    g_core.effects = reinterpret_cast<WorldEffectRecord*>(alloc(kWasmMaxWorldEffects * static_cast<uint32_t>(sizeof(WorldEffectRecord))));
    g_core.world_objs = reinterpret_cast<WorldObjectRecord*>(alloc(kWasmMaxWorldObjects * static_cast<uint32_t>(sizeof(WorldObjectRecord))));

    g_core.visible_chunks = reinterpret_cast<WasmVisibleTerrainChunk*>(alloc(kWasmMaxVisibleChunks * static_cast<uint32_t>(sizeof(WasmVisibleTerrainChunk))));
    g_core.terrain_chunk_verts = reinterpret_cast<float*>(alloc(kWasmMaxTerrainChunkVerts * 20U));
    g_core.organ_inst_buf = reinterpret_cast<float*>(alloc(kWasmMaxOrganInsts * 48U));
    g_core.organ_temp_buf = reinterpret_cast<float*>(alloc(kWasmMaxOrganInsts * 48U));
    g_core.organ_temp_mesh = alloc(kWasmMaxOrganInsts);
    g_core.macro_inst_buf = reinterpret_cast<float*>(alloc(kWasmMaxMacroInsts * 16U));
    g_core.shadow_inst_buf = reinterpret_cast<float*>(alloc(kWasmMaxShadowInsts * 32U));
    g_core.micro_inst_buf = reinterpret_cast<float*>(alloc(kWasmMaxMicroInsts * 32U));
    g_core.flora_inst_buf = reinterpret_cast<float*>(alloc(kWasmMaxFloraInsts * 32U));
    g_core.world_obj_inst_buf = reinterpret_cast<float*>(alloc(kWasmMaxWorldObjInsts * 32U));
    g_core.effect_inst_buf = reinterpret_cast<float*>(alloc(kWasmMaxEffectInsts * 32U));
    g_core.line_vert_buf = reinterpret_cast<float*>(alloc(kWasmMaxLineVerts * 16U));
    g_core.herd_labels = reinterpret_cast<WasmHerdLabel*>(alloc(kWasmMaxHerdLabels * static_cast<uint32_t>(sizeof(WasmHerdLabel))));

    g_core.eco_rgba = alloc(kMaxOverlayPixels * 4U);
    g_core.phero_rgba = alloc(kMaxOverlayPixels * 4U);
    g_core.plant_ov = alloc(kMaxOverlayPixels);
    g_core.flora_sites = reinterpret_cast<FloraSite*>(alloc(kMaxFloraSitesCap * static_cast<uint32_t>(sizeof(FloraSite))));
    g_core.flora_chunks = reinterpret_cast<FloraChunk*>(alloc(kMaxFloraChunksCap * static_cast<uint32_t>(sizeof(FloraChunk))));

    g_core.fixed_end = off;

    g_core.desc.visible_chunks_ptr = g_core.visible_chunks;
    g_core.desc.terrain_chunk_vert_ptr = g_core.terrain_chunk_verts;
    g_core.desc.organ_inst_ptr = g_core.organ_inst_buf;
    g_core.desc.macro_inst_ptr = g_core.macro_inst_buf;
    g_core.desc.shadow_inst_ptr = g_core.shadow_inst_buf;
    g_core.desc.micro_inst_ptr = g_core.micro_inst_buf;
    g_core.desc.flora_inst_ptr = g_core.flora_inst_buf;
    g_core.desc.world_obj_inst_ptr = g_core.world_obj_inst_buf;
    g_core.desc.effect_inst_ptr = g_core.effect_inst_buf;
    g_core.desc.line_vert_ptr = g_core.line_vert_buf;
    g_core.desc.herd_labels_ptr = g_core.herd_labels;
}

void bind_terrain_pointers(uint32_t gw, uint32_t gh) noexcept {
    if (g_core.arena_base_addr == 0U || gw == 0U || gh == 0U) {
        g_core.height_u16 = nullptr;
        g_core.biome = nullptr;
        g_core.moisture = nullptr;
        g_core.river_flux = nullptr;
        g_core.flow_vx = nullptr;
        g_core.flow_vy = nullptr;
        g_core.height_rgba = nullptr;
        g_core.chunk_dirty = nullptr;
        return;
    }
    const uint32_t n = gw * gh;
    const uint32_t ccols = (gw <= 1U) ? 1U : ((gw - 2U) / kWasmTerrainChunkCells + 1U);
    const uint32_t crows = (gh <= 1U) ? 1U : ((gh - 2U) / kWasmTerrainChunkCells + 1U);
    const uint32_t num_chunks = ccols * crows;

    uint8_t* base = reinterpret_cast<uint8_t*>(g_core.arena_base_addr) + g_core.fixed_end;
    uint32_t off = 0U;
    auto alloc = [&](uint32_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off += align16_u32(bytes);
        return p;
    };

    g_core.height_u16 = reinterpret_cast<uint16_t*>(alloc(n * 2U));
    g_core.biome = alloc(n);
    g_core.moisture = alloc(n);
    g_core.river_flux = alloc(n);
    g_core.flow_vx = reinterpret_cast<int8_t*>(alloc(n));
    g_core.flow_vy = reinterpret_cast<int8_t*>(alloc(n));
    g_core.height_rgba = alloc(n * 4U);
    g_core.chunk_dirty = alloc(num_chunks);
    g_core.terrain_bytes = off;
}

[[nodiscard]] uint32_t compute_terrain_bytes(uint32_t gw, uint32_t gh) noexcept {
    const uint64_t n = static_cast<uint64_t>(gw) * static_cast<uint64_t>(gh);
    if (n == 0ULL || n > 4194304ULL) return 0U; // Max 2048x2048 grid
    const uint32_t nu = static_cast<uint32_t>(n);
    const uint32_t ccols = (gw <= 1U) ? 1U : ((gw - 2U) / kWasmTerrainChunkCells + 1U);
    const uint32_t crows = (gh <= 1U) ? 1U : ((gh - 2U) / kWasmTerrainChunkCells + 1U);
    return align16_u32(nu * 2U) +
           align16_u32(nu) * 5U +
           align16_u32(nu * 4U) +
           align16_u32(ccols * crows);
}

[[nodiscard]] inline uint8_t* packet_buf_raw() noexcept {
    if (g_core.arena_base_addr == 0U) return nullptr;
    return reinterpret_cast<uint8_t*>(g_core.arena_base_addr) + g_core.fixed_end + g_core.terrain_bytes;
}

// ============================================================================
// Terrain Sampling, Raycasting & Deterministic Flora Scatter
// ============================================================================

[[nodiscard]] float sample_height_internal(float wx, float wy) noexcept {
    if (!g_core.world_ready || !g_core.height_u16) return 0.0f;
    const uint32_t gw = g_core.desc.grid_width;
    const uint32_t gh = g_core.desc.grid_height;
    const float ww = g_core.desc.world_width;
    const float wh = g_core.desc.world_height;
    if (gw < 2U || gh < 2U || !(ww > 0.0f) || !(wh > 0.0f)) return 0.0f;
    if (!cc_isfinite(wx) || !cc_isfinite(wy)) return 0.0f;

    const bool toroidal = (g_core.desc.topology == 0U);
    float fx = 0.0f;
    float fy = 0.0f;
    if (toroidal) {
        double rx_d = cc_fmod_pos_d(static_cast<double>(wx), static_cast<double>(ww));
        if (rx_d < 0.0) rx_d += static_cast<double>(ww);
        double ry_d = cc_fmod_pos_d(static_cast<double>(wy), static_cast<double>(wh));
        if (ry_d < 0.0) ry_d += static_cast<double>(wh);
        fx = static_cast<float>(rx_d / static_cast<double>(ww)) * static_cast<float>(gw) - 0.5f;
        fy = static_cast<float>(ry_d / static_cast<double>(wh)) * static_cast<float>(gh) - 0.5f;
    } else {
        fx = cc_clampf((wx / ww) * static_cast<float>(gw) - 0.5f, -1.0f, static_cast<float>(gw));
        fy = cc_clampf((wy / wh) * static_cast<float>(gh) - 0.5f, -1.0f, static_cast<float>(gh));
    }

    const int32_t x0 = static_cast<int32_t>(cc_floorf(fx));
    const int32_t y0 = static_cast<int32_t>(cc_floorf(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    auto wrap_or_clamp = [&](int32_t i, uint32_t n) -> uint32_t {
        if (toroidal) {
            const int32_t ni = static_cast<int32_t>(n);
            int32_t r = i % ni;
            if (r < 0) r += ni;
            return static_cast<uint32_t>(r);
        }
        if (i < 0) return 0U;
        if (static_cast<uint32_t>(i) >= n) return n - 1U;
        return static_cast<uint32_t>(i);
    };

    const uint32_t gx0 = wrap_or_clamp(x0, gw);
    const uint32_t gx1 = wrap_or_clamp(x0 + 1, gw);
    const uint32_t gy0 = wrap_or_clamp(y0, gh);
    const uint32_t gy1 = wrap_or_clamp(y0 + 1, gh);

    const float scale = g_core.desc.terrain_height_scale / 65535.0f;
    const float h00 = static_cast<float>(g_core.height_u16[gy0 * gw + gx0]);
    const float h10 = static_cast<float>(g_core.height_u16[gy0 * gw + gx1]);
    const float h01 = static_cast<float>(g_core.height_u16[gy1 * gw + gx0]);
    const float h11 = static_cast<float>(g_core.height_u16[gy1 * gw + gx1]);

    const float hx0 = h00 + (h10 - h00) * tx;
    const float hx1 = h01 + (h11 - h01) * tx;
    return (hx0 + (hx1 - hx0) * ty) * scale;
}

[[nodiscard]] inline float hash_seed(int32_t a, int32_t b, int32_t seed) noexcept {
    uint32_t h = static_cast<uint32_t>(a) * 374761393U +
                 static_cast<uint32_t>(b) * 668265263U +
                 static_cast<uint32_t>(seed) * 1442695041U;
    h = (h ^ (h >> 13U)) * 1274126177U;
    h = h ^ (h >> 16U);
    return static_cast<float>(h) / 4294967296.0f;
}

void rebuild_flora_sites() noexcept {
    g_core.flora_site_count = 0U;
    const uint32_t gw = g_core.desc.grid_width;
    const uint32_t gh = g_core.desc.grid_height;
    const float ww = g_core.desc.world_width;
    const float wh = g_core.desc.world_height;
    if (gw < 3U || gh < 3U || !(ww > 0.0f) || !(wh > 0.0f)) return;

    const float cw = ww / static_cast<float>(gw);
    const float ch = wh / static_cast<float>(gh);
    const float sea_z = g_core.sea_level * g_core.desc.terrain_height_scale;
    const int32_t seed_i = static_cast<int32_t>(g_core.seed & 0xFFFFFFFFULL);
    const float h_scale = g_core.desc.terrain_height_scale / 65535.0f;

    const uint32_t step = cc_maxu(1U, gw / (gw > 256U ? 220U : 64U));
    uint32_t count = 0U;

    for (uint32_t gy = 1U; gy < gh - 1U && count < kMaxFloraSitesCap; gy += step) {
        for (uint32_t gx = 1U; gx < gw - 1U && count < kMaxFloraSitesCap; gx += step) {
            const uint32_t idx = gy * gw + gx;
            const uint8_t b = g_core.biome[idx];
            const int32_t igx = static_cast<int32_t>(gx);
            const int32_t igy = static_cast<int32_t>(gy);

            const float r0 = hash_seed(igx, igy, seed_i + 11);
            const float r1 = hash_seed(igx, igy, seed_i + 37);
            const float r2 = hash_seed(igx, igy, seed_i + 73);
            const float r3 = hash_seed(igx, igy, seed_i + 131);

            const float wx = (static_cast<float>(gx) + 0.15f + r1 * 0.7f) * cw;
            const float wy = (static_cast<float>(gy) + 0.15f + r2 * 0.7f) * ch;
            const float wz = sample_height_internal(wx, wy);
            const float depth = sea_z - wz;
            const float yaw = r3 * kTwoPiF;

            const float dhx = static_cast<float>(static_cast<int32_t>(g_core.height_u16[idx + 1U]) -
                                                 static_cast<int32_t>(g_core.height_u16[idx - 1U]));
            const float dhy = static_cast<float>(static_cast<int32_t>(g_core.height_u16[idx + gw]) -
                                                 static_cast<int32_t>(g_core.height_u16[idx - gw]));
            const float slx = cc_fabsf(dhx) * h_scale / (2.0f * cw);
            const float sly = cc_fabsf(dhy) * h_scale / (2.0f * ch);
            const float slope = cc_sqrtf(slx * slx + sly * sly);

            auto push_site = [&](uint8_t kind, float z_off, float bs, float cr, float cg, float cb, float prio) {
                if (count >= kMaxFloraSitesCap) return;
                g_core.flora_sites[count++] = FloraSite{
                    wx, wy, wz + z_off, bs, cr, cg, cb, yaw, prio,
                    static_cast<uint16_t>(gx), static_cast<uint16_t>(gy), kind
                };
            };

            if (b == 4U && depth < -1.0f && slope < 0.75f) {
                if (r0 < 0.72f) {
                    push_site(0U, -0.3f, 13.0f + r3 * 12.0f, 0.16f + r1 * 0.10f, 0.42f + r2 * 0.16f, 0.15f + r1 * 0.06f, r0);
                } else {
                    push_site(1U, -0.2f, 6.0f + r3 * 5.0f, 0.20f, 0.50f + r2 * 0.12f, 0.18f, r0);
                }
            } else if (b == 3U && depth < -0.5f && slope < 0.65f) {
                if (r0 < 0.14f) {
                    push_site(0U, -0.3f, 11.0f + r3 * 9.0f, 0.24f + r1 * 0.08f, 0.52f + r2 * 0.14f, 0.18f, r0);
                } else if (r0 < 0.72f) {
                    push_site(1U, -0.15f, 5.5f + r3 * 4.5f, 0.26f + r1 * 0.10f, 0.58f + r2 * 0.16f, 0.18f, r0);
                }
            } else if (b == 2U && depth < 1.5f && slope < 0.6f) {
                if (r0 < 0.34f && depth < 0.2f) {
                    push_site(1U, -0.1f, 5.0f + r3 * 5.0f, 0.38f, 0.54f + r2 * 0.10f, 0.22f, r0);
                } else if (r0 > 0.88f) {
                    push_site(3U, -0.4f, 3.5f + r3 * 5.0f, 0.44f, 0.43f, 0.41f, r0 * 0.5f);
                }
            } else if ((b == 1U || b == 0U) && depth > 3.0f && depth < 42.0f) {
                if (r0 < 0.55f) {
                    const float max_kh = cc_maxf(4.0f, cc_minf(depth * 0.85f, 22.0f));
                    push_site(2U, -0.2f, cc_minf(max_kh, 9.0f + r3 * 12.0f), 0.12f + r1 * 0.08f, 0.52f + r2 * 0.18f, 0.28f + r1 * 0.12f, r0);
                } else if (r0 > 0.86f && depth < 24.0f) {
                    push_site(3U, -0.5f, 4.0f + r3 * 6.0f, 0.36f + r1 * 0.12f, 0.40f + r2 * 0.10f, 0.38f, r0 * 0.5f);
                }
            } else if ((b == 5U || b == 6U) && depth < -1.0f) {
                if (r0 < 0.22f) {
                    const bool alp = (b == 6U);
                    push_site(3U, -0.4f, 4.5f + r3 * 6.5f, alp ? 0.48f : 0.62f, alp ? 0.50f : 0.48f, alp ? 0.54f : 0.34f, r0);
                } else if (b == 5U && r0 > 0.86f) {
                    push_site(1U, -0.1f, 4.0f + r3 * 3.5f, 0.46f, 0.50f, 0.24f, r0);
                }
            } else if (b == 7U && depth < 0.5f && slope < 0.65f) {
                // Swamp: dense mossy bayou cypress trees + wetland reeds
                if (r0 < 0.56f && depth < -0.2f) {
                    push_site(0U, -0.35f, 12.0f + r3 * 11.0f, 0.14f + r1 * 0.08f, 0.34f + r2 * 0.12f, 0.16f + r1 * 0.05f, r0);
                } else if (r0 < 0.88f) {
                    push_site(1U, -0.15f, 5.5f + r3 * 5.0f, 0.22f + r1 * 0.06f, 0.42f + r2 * 0.12f, 0.18f, r0);
                }
            } else if (b == 8U && depth < -0.5f && slope < 0.65f) {
                // Savanna: scattered flat-top acacias, golden grass tufts & terracotta boulders
                if (r0 < 0.18f) {
                    push_site(0U, -0.3f, 11.5f + r3 * 8.5f, 0.32f + r1 * 0.10f, 0.44f + r2 * 0.12f, 0.16f, r0);
                } else if (r0 < 0.64f) {
                    push_site(1U, -0.12f, 4.8f + r3 * 4.2f, 0.58f + r1 * 0.10f, 0.52f + r2 * 0.08f, 0.20f, r0);
                } else if (r0 > 0.86f) {
                    push_site(3U, -0.4f, 4.0f + r3 * 6.0f, 0.54f, 0.40f, 0.30f, r0 * 0.5f);
                }
            } else if (b == 9U && depth < -0.5f) {
                // Tundra: frost-gray glacial erratic boulders & sparse rust/amber dwarf lichen scrub
                if (r0 < 0.24f) {
                    push_site(3U, -0.4f, 4.0f + r3 * 6.0f, 0.48f + r1 * 0.08f, 0.52f + r2 * 0.06f, 0.56f, r0);
                } else if (r0 > 0.72f && slope < 0.55f) {
                    push_site(1U, -0.1f, 3.8f + r3 * 3.0f, 0.46f + r1 * 0.10f, 0.38f + r2 * 0.08f, 0.24f, r0);
                }
            } else if (b == 10U && depth < -0.5f) {
                // Volcanic: dark jagged basalt rock spires & sparse ash-hardy scrub
                if (r0 < 0.36f) {
                    push_site(3U, -0.45f, 5.0f + r3 * 8.0f, 0.22f + r1 * 0.06f, 0.20f + r2 * 0.05f, 0.21f, r0);
                } else if (r0 > 0.90f && slope < 0.45f) {
                    push_site(1U, -0.1f, 3.5f + r3 * 3.0f, 0.34f, 0.36f, 0.22f, r0);
                }
            }
        }
    }

    // Spatial bin sites into 256-unit chunks in-place (counting sort with zero extra memory via chunk offsets).
    const float raw_cols = cc_clampf(cc_ceilf(ww / kFloraChunkWorldSize), 1.0f, static_cast<float>(kMaxFloraChunksCap));
    const float raw_rows = cc_clampf(cc_ceilf(wh / kFloraChunkWorldSize), 1.0f, static_cast<float>(kMaxFloraChunksCap));
    uint32_t cols = cc_maxu(1U, static_cast<uint32_t>(raw_cols));
    uint32_t rows = cc_maxu(1U, static_cast<uint32_t>(raw_rows));
    while (cols * rows > kMaxFloraChunksCap) {
        if (cols >= rows) cols = cc_maxu(1U, cols / 2U);
        else rows = cc_maxu(1U, rows / 2U);
    }
    const float chunk_w = ww / static_cast<float>(cols);
    const float chunk_h = wh / static_cast<float>(rows);
    g_core.flora_chunk_cols = cols;
    g_core.flora_chunk_rows = rows;
    const uint32_t total_chunks = cols * rows;

    for (uint32_t c = 0U; c < total_chunks; ++c) {
        g_core.flora_chunks[c].offset = 0U;
        g_core.flora_chunks[c].count = 0U;
    }

    auto chunk_of = [&](const FloraSite& s) -> uint32_t {
        const float fcx = cc_clampf(cc_floorf(s.x / chunk_w), 0.0f, static_cast<float>(cols - 1U));
        const float fcy = cc_clampf(cc_floorf(s.y / chunk_h), 0.0f, static_cast<float>(rows - 1U));
        const uint32_t cx = static_cast<uint32_t>(fcx);
        const uint32_t cy = static_cast<uint32_t>(fcy);
        return cy * cols + cx;
    };

    for (uint32_t i = 0U; i < count; ++i) {
        ++g_core.flora_chunks[chunk_of(g_core.flora_sites[i])].count;
    }

    // Prefix sums; use organ_temp_buf (unused outside build_frame) as temporary scatter buffer!
    uint32_t run = 0U;
    for (uint32_t c = 0U; c < total_chunks; ++c) {
        g_core.flora_chunks[c].offset = run;
        run += g_core.flora_chunks[c].count;
        g_core.flora_chunks[c].count = 0U;
    }
    static_assert(
        static_cast<uint64_t>(sizeof(FloraSite)) * kMaxFloraSitesCap <=
        static_cast<uint64_t>(kWasmMaxOrganInsts) * 48ULL,
        "organ_temp_buf must accommodate FloraSite scratch sort"
    );
    FloraSite* sorted_tmp = reinterpret_cast<FloraSite*>(g_core.organ_temp_buf);
    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t ch_idx = chunk_of(g_core.flora_sites[i]);
        const uint32_t dst = g_core.flora_chunks[ch_idx].offset + g_core.flora_chunks[ch_idx].count++;
        sorted_tmp[dst] = g_core.flora_sites[i];
    }
    for (uint32_t i = 0U; i < count; ++i) {
        g_core.flora_sites[i] = sorted_tmp[i];
    }
    g_core.flora_site_count = count;
}

// ============================================================================
// NearSlotPool Operations
// ============================================================================

void clear_near_entities() noexcept {
    for (uint32_t i = 0U; i < g_core.near_count; ++i) {
        const uint32_t s = g_core.active_slots[i];
        if (s < g_core.slot_cap) {
            g_core.slot_to_dense[s] = UINT32_MAX;
        }
    }
    g_core.near_count = 0U;
}

void remove_near_slot(uint32_t slot) noexcept {
    if (slot >= g_core.slot_cap) return;
    const uint32_t dense = g_core.slot_to_dense[slot];
    if (dense == UINT32_MAX || dense >= g_core.near_count) return;

    const uint32_t last = g_core.near_count - 1U;
    if (dense != last) {
        const uint32_t moved_slot = g_core.active_slots[last];
        g_core.active_slots[dense] = moved_slot;
        if (moved_slot < g_core.slot_cap) {
            g_core.slot_to_dense[moved_slot] = dense;
        }
        g_core.near_ents[dense] = g_core.near_ents[last];
        const WireSegment* src_segs = g_core.near_segs + last * cc::kWireMaxBodySegments;
        WireSegment* dst_segs = g_core.near_segs + dense * cc::kWireMaxBodySegments;
        for (uint32_t k = 0U; k < cc::kWireMaxBodySegments; ++k) {
            dst_segs[k] = src_segs[k];
        }
    }
    g_core.slot_to_dense[slot] = UINT32_MAX;
    g_core.near_count = last;
}

[[nodiscard]] int32_t find_near_dense_by_id(uint64_t id) noexcept {
    if (id == 0ULL) return -1;
    for (uint32_t i = 0U; i < g_core.near_count; ++i) {
        if (g_core.near_ents[i].id == id) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

// ============================================================================
// Packet Ingestion (Strict Bounds Pre-Validation + Zero-Alloc Hot Path)
// ============================================================================

[[nodiscard]] int32_t ingest_world_init(const uint8_t* data, uint32_t len) noexcept {
    if (len < cc::kWireWorldInitHdrBytes) return kWasmIngestInvalid;

    const uint8_t topo = read_u8(data + 2);
    const uint32_t world_epoch = read_u32_le(data + 4);
    const uint64_t seed = read_u64_le(data + 8);
    float world_w = 0.0f, world_h = 0.0f, sea_level = 0.0f, height_scale = 0.0f, max_flow = 0.0f;
    if (!read_f32_le_checked(data + 16, world_w) || !(world_w > 0.0f)) return kWasmIngestInvalid;
    if (!read_f32_le_checked(data + 20, world_h) || !(world_h > 0.0f)) return kWasmIngestInvalid;
    const uint32_t gw = read_u32_le(data + 24);
    const uint32_t gh = read_u32_le(data + 28);
    if (!read_f32_le_checked(data + 32, sea_level)) return kWasmIngestInvalid;
    if (!read_f32_le_checked(data + 36, height_scale) || !(height_scale > 0.0f)) return kWasmIngestInvalid;
    const uint8_t map_preset = read_u8(data + 40);
    const uint8_t start_origin = read_u8(data + 41);
    const uint8_t biome_target = read_u8(data + 42);
    const uint8_t weather_mode_flags = read_u8(data + 43);
    const uint32_t wire_max_entities = read_u32_le(data + 84);
    if (!read_f32_le_checked(data + 96, max_flow)) max_flow = 1.0f;
    float weather_intensity = 1.0f;
    if (!read_f32_le_checked(data + 100, weather_intensity) || weather_intensity < 0.0f) weather_intensity = 1.0f;

    if (gw == 0U || gh == 0U || gw > 2048U || gh > 2048U) return kWasmIngestInvalid;
    const uint64_t n64 = static_cast<uint64_t>(gw) * static_cast<uint64_t>(gh);
    if (n64 > 4194304ULL || n64 * 7ULL > static_cast<uint64_t>(len - cc::kWireWorldInitHdrBytes)) {
        return kWasmIngestInvalid;
    }

    const uint32_t needed_slot_cap = cc_maxu(kWasmMinSlotCap, cc_minu(wire_max_entities, kWasmMaxSlotCap));
    const uint32_t old_slot_cap = g_core.slot_cap;
    const uint32_t old_fixed_end = g_core.fixed_end;
    const uint32_t new_fixed_end = (needed_slot_cap > old_slot_cap)
        ? compute_fixed_end(needed_slot_cap)
        : old_fixed_end;

    const uint32_t old_terr_bytes = g_core.terrain_bytes;
    const uint32_t new_terr_bytes = compute_terrain_bytes(gw, gh);
    if (new_terr_bytes == 0U) return kWasmIngestInvalid;

    const uint32_t old_pkt_off = old_fixed_end + old_terr_bytes;
    const uint32_t new_pkt_off = new_fixed_end + new_terr_bytes;

    // Ensure arena holds new_fixed_end + new_terr_bytes + packet_cap (relocating packet_buf if offset grew).
    if (new_pkt_off > old_pkt_off) {
        const uint32_t needed = new_pkt_off + g_core.packet_cap;
        if (!arena_ensure_bytes(needed)) return kWasmIngestInvalid;
        uint8_t* base = reinterpret_cast<uint8_t*>(g_core.arena_base_addr);
        uint8_t* old_pkt = base + old_pkt_off;
        uint8_t* new_pkt = base + new_pkt_off;
        // Move active incoming packet bytes safely forward before writing fixed/terrain arrays.
        for (uint32_t i = len; i > 0U; --i) {
            new_pkt[i - 1U] = old_pkt[i - 1U];
        }
        data = new_pkt;
    }

    if (needed_slot_cap > old_slot_cap) {
        g_core.slot_cap = needed_slot_cap;
        g_core.near_count = 0U;
    }
    bind_fixed_pointers();
    if (needed_slot_cap > old_slot_cap) {
        for (uint32_t i = 0U; i < g_core.slot_cap; ++i) {
            g_core.slot_to_dense[i] = UINT32_MAX;
        }
    }
    bind_terrain_pointers(gw, gh);

    const uint32_t n = static_cast<uint32_t>(n64);
    uint32_t off = cc::kWireWorldInitHdrBytes;
    for (uint32_t i = 0U; i < n; ++i) {
        g_core.height_u16[i] = read_u16_le(data + off);
        off += 2U;
    }
    for (uint32_t i = 0U; i < n; ++i) g_core.biome[i] = data[off++];
    for (uint32_t i = 0U; i < n; ++i) g_core.moisture[i] = data[off++];
    for (uint32_t i = 0U; i < n; ++i) g_core.river_flux[i] = data[off++];
    for (uint32_t i = 0U; i < n; ++i) g_core.flow_vx[i] = static_cast<int8_t>(data[off++]);
    for (uint32_t i = 0U; i < n; ++i) g_core.flow_vy[i] = static_cast<int8_t>(data[off++]);

    for (uint32_t i = 0U; i < n; ++i) {
        const uint16_t h16 = g_core.height_u16[i];
        const uint32_t o = i * 4U;
        g_core.height_rgba[o] = static_cast<uint8_t>((h16 >> 8U) & 0xFFU);
        g_core.height_rgba[o + 1U] = static_cast<uint8_t>(h16 & 0xFFU);
        g_core.height_rgba[o + 2U] = g_core.biome[i];
        g_core.height_rgba[o + 3U] = 255U;
    }

    const uint32_t ccols = (gw <= 1U) ? 1U : ((gw - 2U) / kWasmTerrainChunkCells + 1U);
    const uint32_t crows = (gh <= 1U) ? 1U : ((gh - 2U) / kWasmTerrainChunkCells + 1U);
    for (uint32_t i = 0U; i < ccols * crows; ++i) {
        g_core.chunk_dirty[i] = 1U;
    }

    const uint32_t ov_w = cc_minu(gw, cc::kMaxFieldOverlayDim);
    const uint32_t ov_h = cc_minu(gh, cc::kMaxFieldOverlayDim);
    const uint32_t ov_n = ov_w * ov_h;
    for (uint32_t i = 0U; i < ov_n; ++i) {
        const uint32_t o = i * 4U;
        g_core.eco_rgba[o] = 0U;
        g_core.eco_rgba[o + 1U] = 0U;
        g_core.eco_rgba[o + 2U] = 0U;
        g_core.eco_rgba[o + 3U] = 128U;
        g_core.phero_rgba[o] = 0U;
        g_core.phero_rgba[o + 1U] = 0U;
        g_core.phero_rgba[o + 2U] = 0U;
        g_core.phero_rgba[o + 3U] = 255U;
        g_core.plant_ov[i] = 0U;
    }

    clear_near_entities();
    g_core.macro_count = 0U;
    g_core.micro_count = 0U;
    g_core.latch_count = 0U;
    g_core.social_link_count = 0U;
    g_core.effect_count = 0U;
    g_core.world_obj_count = 0U;

    g_core.seed = seed;
    g_core.sea_level = sea_level;
    const float sea_z = sea_level * height_scale;
    g_core.max_z_wire = cc_maxf(sea_z, height_scale) + cc_maxf(64.0f, 0.75f * height_scale);

    g_core.desc.tick = 0ULL;
    g_core.desc.frame_seq = 0U;
    g_core.desc.world_epoch = world_epoch;
    g_core.desc.alive_count = 0U;
    g_core.desc.sim_flags = 0U;
    g_core.desc.speed_x10 = 10U;
    g_core.desc.sea_level_z = sea_z;
    g_core.desc.world_width = world_w;
    g_core.desc.world_height = world_h;
    g_core.desc.terrain_height_scale = height_scale;
    g_core.desc.max_flow = max_flow;
    g_core.desc.grid_width = gw;
    g_core.desc.grid_height = gh;
    g_core.desc.overlay_width = ov_w;
    g_core.desc.overlay_height = ov_h;
    g_core.desc.topology = topo;
    g_core.desc.map_preset = map_preset;
    g_core.desc.start_origin = start_origin;
    g_core.desc.biome_target = biome_target;
    g_core.desc.weather_kind = 0U;
    g_core.desc.weather_mode_flags = weather_mode_flags;
    g_core.desc.weather_intensity = weather_intensity;
    g_core.desc.cloud_cover = 0.08f;
    g_core.desc.precip_intensity = 0.0f;
    g_core.desc.snow_frac = 0.0f;
    g_core.desc.fog_density = 0.0f;
    g_core.desc.lightning_flash = 0.0f;
    g_core.desc.wind_vx = 0.0f;
    g_core.desc.wind_vy = 0.0f;
    g_core.desc.front_x = 0.5f * world_w;
    g_core.desc.front_y = 0.5f * world_h;
    g_core.desc.front_radius = 0.0f;
    g_core.desc.front_kind = 255U;
    g_core.desc.tex_dirty_mask = kWasmTexDirtyEco | kWasmTexDirtyPhero | kWasmTexDirtyHeight;
    g_core.desc.terrain_chunk_cols = ccols;
    g_core.desc.terrain_chunk_rows = crows;

    g_core.world_ready = true;
    rebuild_flora_sites();
    return kWasmIngestWorldInit;
}

[[nodiscard]] int32_t ingest_frame_delta(const uint8_t* data, uint32_t len, double now_ms) noexcept {
    if (!g_core.world_ready || len < cc::kWireFrameDeltaHdrBytes) return kWasmIngestInvalid;

    const uint8_t sim_flags = read_u8(data + 2);
    const uint8_t speed_x10 = read_u8(data + 3);
    const bool is_keyframe = (sim_flags & cc::kFrameFlagKeyframe) != 0U;
    const bool has_macro = (sim_flags & cc::kFrameFlagHasMacro) != 0U;

    // 1. Strict overflow-safe structural bounds pre-validation (zero state mutation on reject)
    uint32_t probe = cc::kWireFrameDeltaHdrBytes;
    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t rem_cnt = read_u32_le(data + probe); probe += 4U;
    if (rem_cnt > (len - probe) / 4U) return kWasmIngestInvalid;
    probe += rem_cnt * 4U;

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t struct_cnt = read_u32_le(data + probe); probe += 4U;
    for (uint32_t i = 0U; i < struct_cnt; ++i) {
        if (probe + cc::kWireStructEntHdrBytes > len) return kWasmIngestInvalid;
        const uint8_t grown_cnt = read_u8(data + probe + 28U);
        if (grown_cnt > cc::kWireMaxBodySegments) return kWasmIngestInvalid;
        const uint32_t seg_bytes = static_cast<uint32_t>(grown_cnt) * cc::kWireSegBytes;
        if (cc::kWireStructEntHdrBytes + seg_bytes > len - probe) return kWasmIngestInvalid;
        probe += cc::kWireStructEntHdrBytes + seg_bytes;
    }

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t kin_cnt = read_u32_le(data + probe); probe += 4U;
    if (kin_cnt > (len - probe) / cc::kWireNearKinBytes) return kWasmIngestInvalid;
    probe += kin_cnt * cc::kWireNearKinBytes;

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t macro_cnt = read_u32_le(data + probe); probe += 4U;
    if (has_macro) {
        if (macro_cnt > (len - probe) / cc::kWireMacroBytes) return kWasmIngestInvalid;
        probe += macro_cnt * cc::kWireMacroBytes;
    }

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t latch_cnt = read_u32_le(data + probe); probe += 4U;
    if (latch_cnt > (len - probe) / cc::kWireLatchBytes) return kWasmIngestInvalid;
    probe += latch_cnt * cc::kWireLatchBytes;

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t sl_cnt = read_u32_le(data + probe); probe += 4U;
    if (sl_cnt > (len - probe) / cc::kWireSocialLinkBytes) return kWasmIngestInvalid;
    probe += sl_cnt * cc::kWireSocialLinkBytes;

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t micro_cnt = read_u32_le(data + probe); probe += 4U;
    if (micro_cnt > (len - probe) / cc::kWireMicroFaunaBytes) return kWasmIngestInvalid;
    probe += micro_cnt * cc::kWireMicroFaunaBytes;

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t effect_cnt = read_u32_le(data + probe); probe += 4U;
    if (effect_cnt > (len - probe) / cc::kWireWorldEffectBytes) return kWasmIngestInvalid;
    probe += effect_cnt * cc::kWireWorldEffectBytes;

    if (probe + 4U > len) return kWasmIngestInvalid;
    const uint32_t obj_cnt = read_u32_le(data + probe); probe += 4U;
    if (obj_cnt > (len - probe) / cc::kWireWorldObjectBytes) return kWasmIngestInvalid;

    // 2. Commit validated frame header & interpolation timing
    if (g_core.last_delta_ms > 0.0) {
        const double dt_ms = now_ms - g_core.last_delta_ms;
        if (dt_ms > 5.0 && dt_ms < 250.0) {
            g_core.delta_interval_ms = g_core.delta_interval_ms * 0.7 + dt_ms * 0.3;
        }
    }
    g_core.last_delta_ms = now_ms;

    const uint64_t tick = read_u64_le(data + 4U);
    const uint32_t frame_seq = read_u32_le(data + 12U);
    const uint32_t world_epoch = read_u32_le(data + 16U);
    const float tps = read_f32_le_safe(data + 20U);
    const float sunlight = read_f32_le_safe(data + 24U);
    const float temp_offset = read_f32_le_safe(data + 28U);
    const float day_phase = read_f32_le_safe(data + 32U);
    const float season_phase = read_f32_le_safe(data + 36U);
    const uint32_t alive_count = read_u32_le(data + 40U);
    float sea_z = 0.0f;
    const bool sea_ok = read_f32_le_checked(data + 44U, sea_z);

    // Live camera-local weather & primary synoptic front ([48..75])
    const uint8_t weather_kind = read_u8(data + 48U);
    const uint8_t weather_mode_flags = read_u8(data + 49U);
    const float cloud_cover = static_cast<float>(read_u8(data + 50U)) * (1.0f / 255.0f);
    const float lightning_flash = static_cast<float>(read_u8(data + 51U)) * (1.0f / 255.0f);
    const float wind_vx = read_f32_le_safe(data + 52U);
    const float wind_vy = read_f32_le_safe(data + 56U);
    const float precip_intensity = cc_clampf(read_f32_le_safe(data + 60U), 0.0f, 1.0f);
    const float fog_density = cc_clampf(read_f32_le_safe(data + 64U), 0.0f, 1.0f);
    const float snow_frac = static_cast<float>(read_u8(data + 68U)) * (1.0f / 255.0f);
    const uint8_t front_kind = read_u8(data + 69U);
    const float front_x = static_cast<float>(read_u16_le(data + 70U)) * (1.0f / 65535.0f) * g_core.desc.world_width;
    const float front_y = static_cast<float>(read_u16_le(data + 72U)) * (1.0f / 65535.0f) * g_core.desc.world_height;
    const float max_wdim = cc_maxf(g_core.desc.world_width, g_core.desc.world_height);
    const float front_rad = static_cast<float>(read_u16_le(data + 74U)) * (1.0f / 65535.0f) * max_wdim;

    if (is_keyframe || world_epoch != g_core.desc.world_epoch) {
        clear_near_entities();
    }

    g_core.desc.tick = tick;
    g_core.desc.frame_seq = frame_seq;
    g_core.desc.world_epoch = world_epoch;
    g_core.desc.sim_flags = sim_flags;
    g_core.desc.speed_x10 = speed_x10;
    g_core.desc.measured_tps = tps;
    g_core.desc.sunlight = sunlight;
    g_core.desc.temp_offset = temp_offset;
    g_core.desc.day_phase = day_phase;
    g_core.desc.season_phase = season_phase;
    g_core.desc.alive_count = alive_count;
    g_core.desc.weather_kind = weather_kind;
    g_core.desc.weather_mode_flags = weather_mode_flags;
    g_core.desc.cloud_cover = cloud_cover;
    g_core.desc.precip_intensity = precip_intensity;
    g_core.desc.snow_frac = snow_frac;
    g_core.desc.fog_density = fog_density;
    g_core.desc.lightning_flash = lightning_flash;
    g_core.desc.wind_vx = wind_vx;
    g_core.desc.wind_vy = wind_vy;
    g_core.desc.front_x = front_x;
    g_core.desc.front_y = front_y;
    g_core.desc.front_radius = front_rad;
    g_core.desc.front_kind = front_kind;
    if (sea_ok) {
        g_core.desc.sea_level_z = sea_z;
        g_core.max_z_wire = cc_maxf(sea_z, g_core.desc.terrain_height_scale) +
                            cc_maxf(64.0f, 0.75f * g_core.desc.terrain_height_scale);
    }

    // Snapshot previous poses for 60 FPS interpolation
    for (uint32_t i = 0U; i < g_core.near_count; ++i) {
        NearEntityData& ent = g_core.near_ents[i];
        ent.px = ent.x;
        ent.py = ent.y;
        ent.pz = ent.z;
        ent.pyaw = ent.yaw;
        ent.ppitch = ent.pitch;
        ent.proll = ent.roll;
        ent.p_gait_phase = ent.gait_phase;
    }

    uint32_t off = cc::kWireFrameDeltaHdrBytes;

    // Section A: Removed Near-AOI Slots
    off += 4U;
    for (uint32_t i = 0U; i < rem_cnt; ++i) {
        remove_near_slot(read_u32_le(data + off));
        off += 4U;
    }

    // Section B: Added / Structurally Changed Near-AOI Entities
    off += 4U;

    for (uint32_t i = 0U; i < struct_cnt; ++i) {
        const uint32_t slot = read_u32_le(data + off);
        const uint64_t id = read_u64_le(data + off + 4U);
        const uint32_t species_id = read_u32_le(data + off + 12U);
        const float com_x = read_f32_le_safe(data + off + 16U);
        const float com_y = read_f32_le_safe(data + off + 20U);
        const float com_z = read_f32_le_safe(data + off + 24U);
        const uint8_t grown_cnt = read_u8(data + off + 28U);
        const uint8_t bound_rad_x10 = read_u8(data + off + 29U);
        const uint8_t pattern_byte = read_u8(data + off + 30U);
        off += cc::kWireStructEntHdrBytes;

        const uint32_t seg_block_bytes = static_cast<uint32_t>(grown_cnt) * cc::kWireSegBytes;
        if (slot >= g_core.slot_cap) {
            off += seg_block_bytes;
            continue;
        }

        uint32_t dense = g_core.slot_to_dense[slot];
        if (dense != UINT32_MAX && dense < g_core.near_count && g_core.near_ents[dense].id != id) {
            remove_near_slot(slot);
            dense = UINT32_MAX;
        }

        if (dense == UINT32_MAX) {
            if (g_core.near_count >= kWasmMaxNearEntities) {
                off += seg_block_bytes;
                continue;
            }
            dense = g_core.near_count++;
            g_core.slot_to_dense[slot] = dense;
            g_core.active_slots[dense] = slot;
            NearEntityData& ent = g_core.near_ents[dense];
            ent = NearEntityData{};
            ent.id = id;
            ent.slot = slot;
            ent.r = 0.4f; ent.g = 0.8f; ent.b = 0.5f;
            ent.r8 = 102U; ent.g8 = 204U; ent.b8 = 128U;
            ent.hp = 1.0f; ent.hp8 = 255U;
            ent.flags = 1U;
        }

        NearEntityData& ent = g_core.near_ents[dense];
        ent.species_id = species_id;
        ent.com_x = com_x;
        ent.com_y = com_y;
        ent.com_z = com_z;
        ent.bounding_radius = static_cast<float>(bound_rad_x10) * 0.1f;
        ent.pattern_byte = pattern_byte;
        ent.grown_count = grown_cnt;

        WireSegment* segs = g_core.near_segs + dense * cc::kWireMaxBodySegments;
        for (uint32_t s = 0U; s < grown_cnt; ++s) {
            const uint8_t* sp = data + off;
            WireSegment& ws = segs[s];
            ws.parent_idx = read_i8(sp + 0U);
            ws.organ_type = read_u8(sp + 1U);
            ws.side = read_i8(sp + 2U);
            ws.gp_channel = read_u8(sp + 3U);
            ws.hp_u8 = read_u8(sp + 4U);
            ws.param = read_u8(sp + 5U);
            ws.attach_u_u8 = read_u8(sp + 6U);
            ws.length_u8 = read_u8(sp + 7U);
            ws.rx_u8 = read_u8(sp + 8U);
            ws.ry_u8 = read_u8(sp + 9U);
            ws.cpg_freq_u8 = read_u8(sp + 10U);
            ws.cpg_water_scale_u8 = read_u8(sp + 11U);
            ws.attach_yaw_q = read_i16_le(sp + 12U);
            ws.attach_pitch_q = read_i16_le(sp + 14U);
            ws.rest_yaw_q = read_i16_le(sp + 16U);
            ws.rest_pitch_q = read_i16_le(sp + 18U);
            ws.cpg_amp_pitch_i8 = read_i8(sp + 20U);
            ws.cpg_amp_yaw_i8 = read_i8(sp + 21U);
            ws.cpg_phase_q = read_i16_le(sp + 22U);
            off += cc::kWireSegBytes;
        }
    }

    // Section C_Near: 40 B per near entity
    off += 4U;
    constexpr float kInvAngle = kPiF / 32767.0f;
    constexpr float kInvAct = 1.0f / 127.0f;
    for (uint32_t i = 0U; i < kin_cnt; ++i) {
        const uint8_t* kp = data + off;
        off += cc::kWireNearKinBytes;
        const uint32_t slot = read_u32_le(kp + 0U);
        if (slot >= g_core.slot_cap) continue;
        const uint32_t dense = g_core.slot_to_dense[slot];
        if (dense == UINT32_MAX || dense >= g_core.near_count) continue;

        const float x = read_f32_le_safe(kp + 4U);
        const float y = read_f32_le_safe(kp + 8U);
        const float z = read_f32_le_safe(kp + 12U);
        const float gait_phase = read_f32_le_safe(kp + 16U);
        const float yaw = static_cast<float>(read_i16_le(kp + 20U)) * kInvAngle;
        const float pitch = static_cast<float>(read_i16_le(kp + 22U)) * kInvAngle;
        const float roll = static_cast<float>(read_i16_le(kp + 24U)) * kInvAngle;

        NearEntityData& ent = g_core.near_ents[dense];
        if (ent.has_prev == 0U) {
            ent.px = x; ent.py = y; ent.pz = z;
            ent.pyaw = yaw; ent.ppitch = pitch; ent.proll = roll;
            ent.p_gait_phase = gait_phase;
            ent.has_prev = 1U;
        }
        ent.x = x; ent.y = y; ent.z = z;
        ent.gait_phase = gait_phase;
        ent.yaw = yaw; ent.pitch = pitch; ent.roll = roll;
        ent.gait_drive = static_cast<float>(read_i8(kp + 26U)) * kInvAct;
        ent.turn = static_cast<float>(read_i8(kp + 27U)) * kInvAct;
        ent.pitch_jump = static_cast<float>(read_i8(kp + 28U)) * kInvAct;
        ent.limb_action = static_cast<float>(read_i8(kp + 29U)) * kInvAct;

        ent.r8 = read_u8(kp + 30U);
        ent.g8 = read_u8(kp + 31U);
        ent.b8 = read_u8(kp + 32U);
        ent.r = static_cast<float>(ent.r8) / 255.0f;
        ent.g = static_cast<float>(ent.g8) / 255.0f;
        ent.b = static_cast<float>(ent.b8) / 255.0f;

        const uint8_t glow4_ef4 = read_u8(kp + 33U);
        ent.glow4 = glow4_ef4 & 0x0FU;
        ent.glow = static_cast<float>(ent.glow4) / 15.0f;
        ent.effect_flags = (glow4_ef4 >> 4U) & 0x0FU;

        const uint8_t flags_grp = read_u8(kp + 34U);
        ent.flags = flags_grp & 0x3FU;
        ent.in_group = (flags_grp & 0x40U) != 0U ? 1U : 0U;

        ent.hp8 = read_u8(kp + 35U);
        ent.hp = static_cast<float>(ent.hp8) / 255.0f;
        ent.group_id16 = read_u16_le(kp + 36U);

        const uint8_t social_packed = read_u8(kp + 38U);
        ent.sex = social_packed & 0x03U;
        ent.social_role = (social_packed >> 2U) & 0x07U;

        const uint8_t idv = read_u8(kp + 39U);
        ent.ingest = static_cast<float>(idv & 0x07U) / 7.0f;
        ent.display = static_cast<float>((idv >> 3U) & 0x07U) / 7.0f;
        ent.vocal = static_cast<float>((idv >> 6U) & 0x03U) / 3.0f;
    }

    // Section C_Macro: 8 B per macro organism
    off += 4U;
    if (has_macro) {
        const float ww = g_core.desc.world_width;
        const float wh = g_core.desc.world_height;
        const float max_zw = g_core.max_z_wire;
        constexpr float kInvU16 = 1.0f / 65535.0f;
        constexpr float kInvZ11 = 1.0f / 2047.0f;
        const uint32_t cap_macro = cc_minu(macro_cnt, kWasmMaxMacroEntities);
        for (uint32_t i = 0U; i < cap_macro; ++i) {
            const uint8_t* mp = data + off + i * cc::kWireMacroBytes;
            const uint16_t xq = read_u16_le(mp + 0U);
            const uint16_t yq = read_u16_le(mp + 2U);
            const uint16_t z11_yaw5 = read_u16_le(mp + 4U);
            const uint16_t rgb_rad_dorm = read_u16_le(mp + 6U);

            g_core.macro_x[i] = static_cast<float>(xq) * kInvU16 * ww;
            g_core.macro_y[i] = static_cast<float>(yq) * kInvU16 * wh;
            g_core.macro_z[i] = static_cast<float>(z11_yaw5 & 0x07FFU) * kInvZ11 * max_zw;

            const uint32_t yaw5 = (z11_yaw5 >> 11U) & 0x1FU;
            const uint32_t r4 = rgb_rad_dorm & 0x0FU;
            const uint32_t g4 = (rgb_rad_dorm >> 4U) & 0x0FU;
            const uint32_t b4 = (rgb_rad_dorm >> 8U) & 0x0FU;
            const uint32_t rad3 = (rgb_rad_dorm >> 12U) & 0x07U;
            const uint32_t dorm = (rgb_rad_dorm >> 15U) & 0x01U;
            g_core.macro_packed[i] = yaw5 | (r4 << 5U) | (g4 << 9U) | (b4 << 13U) |
                                     (rad3 << 17U) | (dorm << 20U);
        }
        g_core.macro_count = cap_macro;
        off += macro_cnt * cc::kWireMacroBytes;
    }

    // Section D: Latches (33 B each)
    off += 4U;
    const uint32_t cap_latch = cc_minu(latch_cnt, kWasmMaxLatches);
    for (uint32_t i = 0U; i < cap_latch; ++i) {
        const uint8_t* lp = data + off + i * cc::kWireLatchBytes;
        g_core.latches[i] = LatchRecord{
            read_f32_le_safe(lp + 8U),
            read_f32_le_safe(lp + 12U),
            read_f32_le_safe(lp + 16U),
            read_f32_le_safe(lp + 20U),
            read_f32_le_safe(lp + 24U),
            read_f32_le_safe(lp + 28U),
            read_u8(lp + 32U),
        };
    }
    g_core.latch_count = cap_latch;
    off += latch_cnt * cc::kWireLatchBytes;

    // Section E: Social Links (33 B each)
    off += 4U;
    const uint32_t cap_sl = cc_minu(sl_cnt, kWasmMaxSocialLinks);
    for (uint32_t i = 0U; i < cap_sl; ++i) {
        const uint8_t* sp = data + off + i * cc::kWireSocialLinkBytes;
        g_core.social_links[i] = SocialLinkRecord{
            read_f32_le_safe(sp + 8U),
            read_f32_le_safe(sp + 12U),
            read_f32_le_safe(sp + 16U),
            read_f32_le_safe(sp + 20U),
            read_f32_le_safe(sp + 24U),
            read_f32_le_safe(sp + 28U),
            read_u8(sp + 32U),
        };
    }
    g_core.social_link_count = cap_sl;
    off += sl_cnt * cc::kWireSocialLinkBytes;

    // Section F: Micro-Fauna (8 B each)
    off += 4U;
    {
        const float ww = g_core.desc.world_width;
        const float wh = g_core.desc.world_height;
        const float max_zw = g_core.max_z_wire;
        constexpr float kInvU16 = 1.0f / 65535.0f;
        constexpr float kInvYaw8 = kPiF / 127.0f;
        constexpr float kInvPh6 = kTwoPiF / 63.0f;
        const uint32_t cap_mf = cc_minu(micro_cnt, kWasmMaxMicroEntities);
        for (uint32_t i = 0U; i < cap_mf; ++i) {
            const uint8_t* mp = data + off + i * cc::kWireMicroFaunaBytes;
            g_core.micro_x[i] = static_cast<float>(read_u16_le(mp + 0U)) * kInvU16 * ww;
            g_core.micro_y[i] = static_cast<float>(read_u16_le(mp + 2U)) * kInvU16 * wh;
            g_core.micro_z[i] = static_cast<float>(read_u16_le(mp + 4U)) * kInvU16 * max_zw;
            g_core.micro_yaw[i] = static_cast<float>(read_i8(mp + 6U)) * kInvYaw8;
            const uint8_t gp = read_u8(mp + 7U);
            g_core.micro_guild[i] = gp & 0x03U;
            g_core.micro_phase[i] = static_cast<float>((gp >> 2U) & 0x3FU) * kInvPh6 - kPiF;
        }
        g_core.micro_count = cap_mf;
        off += micro_cnt * cc::kWireMicroFaunaBytes;
    }

    // Section G: World Effects (36 B each)
    off += 4U;
    const uint32_t cap_ef = cc_minu(effect_cnt, kWasmMaxWorldEffects);
    for (uint32_t i = 0U; i < cap_ef; ++i) {
        const uint8_t* ep = data + off + i * cc::kWireWorldEffectBytes;
        g_core.effects[i] = WorldEffectRecord{
            read_u8(ep + 0U),
            read_u8(ep + 1U),
            static_cast<float>(read_u8(ep + 2U)) / 255.0f,
            static_cast<float>(read_u8(ep + 3U)) / 255.0f,
            static_cast<float>(read_u8(ep + 4U)) / 255.0f,
            static_cast<float>(read_u8(ep + 5U)) / 255.0f,
            read_f32_le_safe(ep + 8U),
            read_f32_le_safe(ep + 12U),
            read_f32_le_safe(ep + 16U),
            read_f32_le_safe(ep + 20U),
            read_f32_le_safe(ep + 24U),
            read_f32_le_safe(ep + 28U),
            read_f32_le_safe(ep + 32U),
        };
    }
    g_core.effect_count = cap_ef;
    off += effect_cnt * cc::kWireWorldEffectBytes;

    // Section H: World Objects (32 B each)
    off += 4U;
    const uint32_t cap_wo = cc_minu(obj_cnt, kWasmMaxWorldObjects);
    for (uint32_t i = 0U; i < cap_wo; ++i) {
        const uint8_t* op = data + off + i * cc::kWireWorldObjectBytes;
        g_core.world_objs[i] = WorldObjectRecord{
            read_u8(op + 4U),
            read_u8(op + 5U),
            static_cast<float>(read_u8(op + 6U)) / 255.0f,
            static_cast<float>(read_u8(op + 7U)) / 255.0f,
            static_cast<float>(read_u8(op + 8U)) / 255.0f,
            static_cast<float>(read_u8(op + 9U)) / 255.0f,
            read_f32_le_safe(op + 12U),
            read_f32_le_safe(op + 16U),
            read_f32_le_safe(op + 20U),
            read_f32_le_safe(op + 24U),
        };
    }
    g_core.world_obj_count = cap_wo;

    return kWasmIngestFrameDelta;
}

[[nodiscard]] int32_t ingest_field_snapshot(const uint8_t* data, uint32_t len) noexcept {
    if (!g_core.world_ready || len < cc::kWireFieldSnapshotHdrBytes) return kWasmIngestInvalid;
    const uint8_t mask = read_u8(data + 2U);
    const uint32_t ov_w = read_u32_le(data + 4U);
    const uint32_t ov_h = read_u32_le(data + 8U);
    const uint32_t gw = g_core.desc.grid_width;
    const uint32_t gh = g_core.desc.grid_height;
    if (gw == 0U || gh == 0U || ov_w == 0U || ov_h == 0U ||
        ov_w > cc::kMaxFieldOverlayDim || ov_h > cc::kMaxFieldOverlayDim) {
        return kWasmIngestInvalid;
    }

    const uint32_t ov_n = ov_w * ov_h;
    uint32_t off = cc::kWireFieldSnapshotHdrBytes;

    // Validate full expected payload length before mutating textures
    uint32_t needed_bytes = off;
    for (uint32_t bit = 0U; bit < 7U; ++bit) {
        if ((mask & (1U << bit)) != 0U) {
            if (ov_n > len - needed_bytes) return kWasmIngestInvalid;
            needed_bytes += ov_n;
        }
    }
    const uint32_t full_n = gw * gh;
    if ((mask & cc::kFieldLayerTerrain) != 0U) {
        if (4U + 7U * full_n > len - needed_bytes) return kWasmIngestInvalid;
    }

    if ((mask & 0x7FU) != 0U) {
        g_core.desc.overlay_width = ov_w;
        g_core.desc.overlay_height = ov_h;
    }

    auto read_eco_chan = [&](uint8_t layer_bit, uint32_t rgba_chan, bool store_plant) {
        if ((mask & layer_bit) != 0U) {
            for (uint32_t i = 0U; i < ov_n; ++i) {
                const uint8_t v = data[off + i];
                g_core.eco_rgba[i * 4U + rgba_chan] = v;
                if (store_plant) g_core.plant_ov[i] = v;
            }
            off += ov_n;
            g_core.desc.tex_dirty_mask |= kWasmTexDirtyEco;
        }
    };
    read_eco_chan(cc::kFieldLayerPlant, 0U, true);
    read_eco_chan(cc::kFieldLayerNutrient, 1U, false);
    read_eco_chan(cc::kFieldLayerDetritus, 2U, false);
    read_eco_chan(cc::kFieldLayerTemperature, 3U, false);

    auto read_phero_chan = [&](uint8_t layer_bit, uint32_t rgba_chan) {
        if ((mask & layer_bit) != 0U) {
            for (uint32_t i = 0U; i < ov_n; ++i) {
                g_core.phero_rgba[i * 4U + rgba_chan] = data[off + i];
            }
            off += ov_n;
            g_core.desc.tex_dirty_mask |= kWasmTexDirtyPhero;
        }
    };
    read_phero_chan(cc::kFieldLayerPhero0, 0U);
    read_phero_chan(cc::kFieldLayerPhero1, 1U);
    read_phero_chan(cc::kFieldLayerPhero2, 2U);

    if ((mask & cc::kFieldLayerTerrain) != 0U) {
        float mf = 1.0f;
        if (read_f32_le_checked(data + off, mf)) {
            g_core.desc.max_flow = mf;
        }
        off += 4U;
        for (uint32_t i = 0U; i < full_n; ++i) {
            g_core.height_u16[i] = read_u16_le(data + off);
            off += 2U;
        }
        for (uint32_t i = 0U; i < full_n; ++i) g_core.biome[i] = data[off++];
        for (uint32_t i = 0U; i < full_n; ++i) g_core.moisture[i] = data[off++];
        for (uint32_t i = 0U; i < full_n; ++i) g_core.river_flux[i] = data[off++];
        for (uint32_t i = 0U; i < full_n; ++i) g_core.flow_vx[i] = static_cast<int8_t>(data[off++]);
        for (uint32_t i = 0U; i < full_n; ++i) g_core.flow_vy[i] = static_cast<int8_t>(data[off++]);

        for (uint32_t i = 0U; i < full_n; ++i) {
            const uint16_t h16 = g_core.height_u16[i];
            const uint32_t o = i * 4U;
            g_core.height_rgba[o] = static_cast<uint8_t>((h16 >> 8U) & 0xFFU);
            g_core.height_rgba[o + 1U] = static_cast<uint8_t>(h16 & 0xFFU);
            g_core.height_rgba[o + 2U] = g_core.biome[i];
            g_core.height_rgba[o + 3U] = 255U;
        }
        const uint32_t num_chunks = g_core.desc.terrain_chunk_cols * g_core.desc.terrain_chunk_rows;
        for (uint32_t c = 0U; c < num_chunks; ++c) {
            g_core.chunk_dirty[c] = 1U;
        }
        g_core.desc.tex_dirty_mask |= kWasmTexDirtyHeight;
        rebuild_flora_sites();
    }

    return kWasmIngestFieldSnapshot;
}

[[nodiscard]] int32_t ingest_terrain_patch(const uint8_t* data, uint32_t len) noexcept {
    if (!g_core.world_ready || len < cc::kWireTerrainPatchHdrBytes) return kWasmIngestInvalid;
    const uint32_t gw = read_u32_le(data + 4U);
    const uint32_t gh = read_u32_le(data + 8U);
    if (gw != g_core.desc.grid_width || gh != g_core.desc.grid_height) return kWasmIngestInvalid;

    const uint32_t x0 = read_u16_le(data + 12U);
    const uint32_t y0 = read_u16_le(data + 14U);
    const uint32_t rw = read_u16_le(data + 16U);
    const uint32_t rh = read_u16_le(data + 18U);
    if (rw == 0U || rh == 0U || x0 + rw > gw || y0 + rh > gh) return kWasmIngestInvalid;

    const uint32_t patch_n = rw * rh;
    if (patch_n * 7U > len - cc::kWireTerrainPatchHdrBytes) return kWasmIngestInvalid;

    float mf = 1.0f;
    if (read_f32_le_checked(data + 20U, mf)) {
        g_core.desc.max_flow = mf;
    }

    uint32_t off = cc::kWireTerrainPatchHdrBytes;
    for (uint32_t py = 0U; py < rh; ++py) {
        const uint32_t row = (y0 + py) * gw + x0;
        for (uint32_t px = 0U; px < rw; ++px) {
            g_core.height_u16[row + px] = read_u16_le(data + off);
            off += 2U;
        }
    }
    for (uint32_t py = 0U; py < rh; ++py) {
        const uint32_t row = (y0 + py) * gw + x0;
        for (uint32_t px = 0U; px < rw; ++px) g_core.biome[row + px] = data[off++];
    }
    for (uint32_t py = 0U; py < rh; ++py) {
        const uint32_t row = (y0 + py) * gw + x0;
        for (uint32_t px = 0U; px < rw; ++px) g_core.moisture[row + px] = data[off++];
    }
    for (uint32_t py = 0U; py < rh; ++py) {
        const uint32_t row = (y0 + py) * gw + x0;
        for (uint32_t px = 0U; px < rw; ++px) g_core.river_flux[row + px] = data[off++];
    }
    for (uint32_t py = 0U; py < rh; ++py) {
        const uint32_t row = (y0 + py) * gw + x0;
        for (uint32_t px = 0U; px < rw; ++px) g_core.flow_vx[row + px] = static_cast<int8_t>(data[off++]);
    }
    for (uint32_t py = 0U; py < rh; ++py) {
        const uint32_t row = (y0 + py) * gw + x0;
        for (uint32_t px = 0U; px < rw; ++px) g_core.flow_vy[row + px] = static_cast<int8_t>(data[off++]);
    }

    for (uint32_t py = 0U; py < rh; ++py) {
        const uint32_t row = (y0 + py) * gw + x0;
        for (uint32_t px = 0U; px < rw; ++px) {
            const uint32_t i = row + px;
            const uint16_t h16 = g_core.height_u16[i];
            const uint32_t o = i * 4U;
            g_core.height_rgba[o] = static_cast<uint8_t>((h16 >> 8U) & 0xFFU);
            g_core.height_rgba[o + 1U] = static_cast<uint8_t>(h16 & 0xFFU);
            g_core.height_rgba[o + 2U] = g_core.biome[i];
            g_core.height_rgba[o + 3U] = 255U;
        }
    }

    const uint32_t mx0 = (x0 > 0U) ? (x0 - 1U) : 0U;
    const uint32_t my0 = (y0 > 0U) ? (y0 - 1U) : 0U;
    const uint32_t mx1 = cc_minu(gw - 1U, x0 + rw);
    const uint32_t my1 = cc_minu(gh - 1U, y0 + rh);
    const uint32_t ccols = g_core.desc.terrain_chunk_cols;
    const uint32_t crows = g_core.desc.terrain_chunk_rows;
    const uint32_t cx0 = cc_minu(ccols - 1U, mx0 / kWasmTerrainChunkCells);
    const uint32_t cx1 = cc_minu(ccols - 1U, mx1 / kWasmTerrainChunkCells);
    const uint32_t cy0 = cc_minu(crows - 1U, my0 / kWasmTerrainChunkCells);
    const uint32_t cy1 = cc_minu(crows - 1U, my1 / kWasmTerrainChunkCells);
    for (uint32_t cy = cy0; cy <= cy1; ++cy) {
        for (uint32_t cx = cx0; cx <= cx1; ++cx) {
            g_core.chunk_dirty[cy * ccols + cx] = 1U;
        }
    }
    g_core.desc.tex_dirty_mask |= kWasmTexDirtyHeight;
    return kWasmIngestTerrainPatch;
}

// ============================================================================
// Frustum Extraction, Pose Interpolation & C++ 3D CPG Forward Kinematics
// ============================================================================

struct FrustumPlanes {
    float p[24]; // 6 planes * (nx, ny, nz, d)
};

void extract_frustum_planes(const float* m, FrustumPlanes& out) noexcept {
    auto set_plane = [&](uint32_t off, float a, float b, float c, float d) {
        const float len = cc_sqrtf(a * a + b * b + c * c);
        const float inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
        out.p[off] = a * inv;
        out.p[off + 1U] = b * inv;
        out.p[off + 2U] = c * inv;
        out.p[off + 3U] = d * inv;
    };
    set_plane(0U,  m[3] + m[0], m[7] + m[4], m[11] + m[8],  m[15] + m[12]);
    set_plane(4U,  m[3] - m[0], m[7] - m[4], m[11] - m[8],  m[15] - m[12]);
    set_plane(8U,  m[3] + m[1], m[7] + m[5], m[11] + m[9],  m[15] + m[13]);
    set_plane(12U, m[3] - m[1], m[7] - m[5], m[11] - m[9],  m[15] - m[13]);
    set_plane(16U, m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]);
    set_plane(20U, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
}

[[nodiscard]] inline bool in_frustum_sphere(const FrustumPlanes& fp, float x, float y, float z, float r) noexcept {
    for (uint32_t o = 0U; o < 24U; o += 4U) {
        if (fp.p[o] * x + fp.p[o + 1U] * y + fp.p[o + 2U] * z + fp.p[o + 3U] < -r) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] float compute_interp_t(const NearEntityData& ent, double now_ms) noexcept {
    if ((g_core.desc.sim_flags & cc::kFrameFlagPaused) != 0U || ent.has_prev == 0U) {
        return 1.0f;
    }
    const double denom = (g_core.delta_interval_ms > 16.0) ? g_core.delta_interval_ms : 16.0;
    const float t = cc_clampf(static_cast<float>((now_ms - g_core.last_delta_ms) / denom), 0.0f, 1.15f);
    const float dx = ent.x - ent.px;
    const float dy = ent.y - ent.py;
    const float dz = ent.z - ent.pz;
    return (dx * dx + dy * dy + dz * dz < 25000.0f) ? t : 1.0f;
}

void interpolate_entity_pose(
    const NearEntityData& ent,
    double now_ms,
    float& out_x, float& out_y, float& out_z,
    float& out_yaw, float& out_pitch, float& out_roll,
    float& out_phase
) noexcept {
    const float t = compute_interp_t(ent, now_ms);
    if (t >= 0.9999f && t <= 1.0001f) {
        out_x = ent.x; out_y = ent.y; out_z = ent.z;
        out_yaw = ent.yaw; out_pitch = ent.pitch; out_roll = ent.roll;
        out_phase = ent.gait_phase;
    } else {
        out_x = cc_lerpf(ent.px, ent.x, t);
        out_y = cc_lerpf(ent.py, ent.y, t);
        out_z = cc_lerpf(ent.pz, ent.z, t);
        out_yaw = cc_lerp_angle(ent.pyaw, ent.yaw, t);
        out_pitch = cc_lerp_angle(ent.ppitch, ent.pitch, t);
        out_roll = cc_lerp_angle(ent.proll, ent.roll, t);
        const float pdiff = ent.gait_phase - ent.p_gait_phase;
        out_phase = (cc_fabsf(pdiff) > 50.0f) ? ent.gait_phase : (ent.p_gait_phase + pdiff * t);
    }
}

struct FkWorkspace {
    Vec3f joint_pos[cc::kWireMaxBodySegments];
    Vec3f tip_pos[cc::kWireMaxBodySegments];
    Quatf world_quats[cc::kWireMaxBodySegments];
};

// Matches src/morphology.cpp::evaluate_segment_poses() and web/js/math3d.js::evaluateCreatureFK().
void evaluate_creature_fk(
    const NearEntityData& ent,
    const WireSegment* segs,
    float sea_z,
    float rx, float ry, float rz,
    float yaw, float pitch, float roll,
    float gait_phase,
    FkWorkspace& out
) noexcept {
    const uint32_t count = cc_minu(ent.grown_count, cc::kWireMaxBodySegments);
    if (count == 0U) return;

    constexpr float kInvAngle = kPiF / 32767.0f;
    constexpr float kInvLen = cc::kWireSegLenMax / 255.0f;
    constexpr float kInvRad = cc::kWireSegRadMax / 255.0f;
    constexpr float kInvFreq = cc::kWireCpgFreqMax / 255.0f;
    constexpr float kInvWater = cc::kWireCpgWaterScaleMax / 255.0f;
    constexpr float kInvAmp = cc::kWireCpgAmpMax / 127.0f;

    const Quatf q_root = Quatf::from_euler_yxz(yaw, pitch, roll);
    const float drive = cc_clampf(ent.gait_drive, -1.0f, 1.0f);
    const float turn_cmd = cc_clampf(ent.turn, -1.0f, 1.0f);
    const float pj_cmd = cc_clampf(ent.pitch_jump, -1.0f, 1.0f);
    const float la_cmd = cc_clampf(ent.limb_action, -1.0f, 1.0f);

    const float core_rx = static_cast<float>(segs[0].rx_u8) * kInvRad;
    const float core_ry = static_cast<float>(segs[0].ry_u8) * kInvRad;
    const float core_r = cc_maxf(cc_maxf(core_rx, core_ry), 0.5f);
    const float wb = cc_clampf((sea_z - rz + 0.5f * core_r) / cc_maxf(core_r * 1.5f, 2.0f), 0.0f, 1.0f);

    Vec3f raw_joint[cc::kWireMaxBodySegments];
    Vec3f raw_tip[cc::kWireMaxBodySegments];
    Quatf local_orient[cc::kWireMaxBodySegments];

    for (uint32_t k = 0U; k < count; ++k) {
        const WireSegment& seg = segs[k];
        const float seg_len = static_cast<float>(seg.length_u8) * kInvLen;
        if (k == 0U) {
            const float half_l = 0.5f * seg_len;
            raw_joint[0] = {-half_l, 0.0f, 0.0f};
            raw_tip[0] = {half_l, 0.0f, 0.0f};
            local_orient[0] = {1.0f, 0.0f, 0.0f, 0.0f};
        } else {
            const uint32_t p = (seg.parent_idx >= 0 && static_cast<uint32_t>(seg.parent_idx) < k)
                ? static_cast<uint32_t>(seg.parent_idx)
                : 0U;
            const float attach_u = static_cast<float>(seg.attach_u_u8) / 255.0f;
            raw_joint[k] = {
                raw_joint[p].x + (raw_tip[p].x - raw_joint[p].x) * attach_u,
                raw_joint[p].y + (raw_tip[p].y - raw_joint[p].y) * attach_u,
                raw_joint[p].z + (raw_tip[p].z - raw_joint[p].z) * attach_u,
            };

            const int8_t side = seg.side;
            const float cpg_water_scale = static_cast<float>(seg.cpg_water_scale_u8) * kInvWater;
            const float env_scale = 1.0f + wb * (cpg_water_scale - 1.0f);
            const float attach_yaw = static_cast<float>(seg.attach_yaw_q) * kInvAngle;
            const float attach_pitch = static_cast<float>(seg.attach_pitch_q) * kInvAngle;
            const float rest_yaw = static_cast<float>(seg.rest_yaw_q) * kInvAngle;
            const float rest_pitch = static_cast<float>(seg.rest_pitch_q) * kInvAngle;
            const float cpg_freq = static_cast<float>(seg.cpg_freq_u8) * kInvFreq;
            const float cpg_phase = static_cast<float>(seg.cpg_phase_q) * kInvAngle;
            const float cpg_amp_pitch = static_cast<float>(seg.cpg_amp_pitch_i8) * kInvAmp;
            const float cpg_amp_yaw = static_cast<float>(seg.cpg_amp_yaw_i8) * kInvAmp;

            float seg_drive = drive;
            float rudder_yaw = 0.0f;
            if (side > 0) {
                seg_drive = cc_clampf(drive - cc::kWireCpgTurnScale * turn_cmd, -1.0f, 1.0f);
            } else if (side < 0) {
                seg_drive = cc_clampf(drive + cc::kWireCpgTurnScale * turn_cmd, -1.0f, 1.0f);
            } else if (cc_cosf(attach_yaw) < -0.5f) {
                rudder_yaw = cc::kWireCpgRudderScale * turn_cmd;
            }

            const float theta = gait_phase * cpg_freq + cpg_phase;
            float s_th = 0.0f, c_th = 1.0f;
            cc_sincos_impl(theta, s_th, c_th);

            const float drive_amp = seg_drive * env_scale;
            const float lift_base = (side != 0)
                ? cc_minf(1.0f, cc_maxf(cc_fabsf(drive), cc::kWireCpgLiftTurnScale * cc_fabsf(turn_cmd)))
                : cc_fabsf(drive);
            const float lift_amp = lift_base * env_scale;
            const float yaw_osc = -cpg_amp_yaw * s_th * drive_amp;
            const float pitch_osc = cpg_amp_pitch * c_th * lift_amp;

            float gp_pitch = 0.0f;
            float gp_yaw = 0.0f;
            if (seg.gp_channel == 1U) {
                gp_pitch = cc::kWireGpChannel1PitchScale * pj_cmd;
            } else if (seg.gp_channel == 2U) {
                gp_pitch = cc::kWireGpChannel2PitchScale * la_cmd;
                if (side > 0) gp_yaw = -cc::kWireGpChannel2YawScale * la_cmd;
                else if (side < 0) gp_yaw = cc::kWireGpChannel2YawScale * la_cmd;
            }

            const float active_pitch = cc_clampf(
                rest_pitch + pitch_osc + gp_pitch, cc::kWireJointPitchMin, cc::kWireJointPitchMax
            );
            const float active_yaw = cc_clampf(
                rest_yaw + yaw_osc + gp_yaw + rudder_yaw, cc::kWireJointYawMin, cc::kWireJointYawMax
            );

            const Quatf q_attach = Quatf::from_euler_yxz(attach_yaw, attach_pitch, 0.0f);
            const Quatf q_joint = Quatf::from_euler_yxz(active_yaw, active_pitch, 0.0f);
            local_orient[k] = (local_orient[p] * q_attach * q_joint).normalized();
            const Vec3f fwd = local_orient[k].forward();
            raw_tip[k] = {
                raw_joint[k].x + fwd.x * seg_len,
                raw_joint[k].y + fwd.y * seg_len,
                raw_joint[k].z + fwd.z * seg_len,
            };
        }

        const Vec3f lj{raw_joint[k].x - ent.com_x, raw_joint[k].y - ent.com_y, raw_joint[k].z - ent.com_z};
        const Vec3f lt{raw_tip[k].x - ent.com_x, raw_tip[k].y - ent.com_y, raw_tip[k].z - ent.com_z};
        const Vec3f wj = q_root.rotate_vec(lj);
        const Vec3f wt = q_root.rotate_vec(lt);
        out.joint_pos[k] = {rx + wj.x, ry + wj.y, rz + wj.z};
        out.tip_pos[k] = {rx + wt.x, ry + wt.y, rz + wt.z};
        out.world_quats[k] = (q_root * local_orient[k]).normalized();
    }
}

// ============================================================================
// Line Emitter Helpers (16 B/vertex: float x, y, z; uint32_t rgba_packed)
// ============================================================================

inline void push_line_seg(
    uint32_t& vert_count,
    float ax, float ay, float az, uint32_t col_a,
    float bx, float by, float bz, uint32_t col_b
) noexcept {
    if (vert_count + 2U > kWasmMaxLineVerts) return;
    float* dst = g_core.line_vert_buf + vert_count * 4U;
    dst[0] = ax; dst[1] = ay; dst[2] = az;
    write_u32_unaligned(dst + 3, col_a);
    dst[4] = bx; dst[5] = by; dst[6] = bz;
    write_u32_unaligned(dst + 7, col_b);
    vert_count += 2U;
}

inline void push_circle_xy(
    uint32_t& vert_count,
    float cx, float cy, float cz, float rad,
    uint32_t segs, uint32_t rgba, bool conform_terrain
) noexcept {
    float prev_x = cx + rad;
    float prev_y = cy;
    float prev_z = conform_terrain ? (sample_height_internal(prev_x, prev_y) + 1.0f) : cz;
    for (uint32_t i = 1U; i <= segs; ++i) {
        const float a = (static_cast<float>(i) / static_cast<float>(segs)) * kTwoPiF;
        float sa = 0.0f, ca = 1.0f;
        cc_sincos_impl(a, sa, ca);
        const float nx = cx + ca * rad;
        const float ny = cy + sa * rad;
        const float nz = conform_terrain ? (sample_height_internal(nx, ny) + 1.0f) : cz;
        push_line_seg(vert_count, prev_x, prev_y, prev_z, rgba, nx, ny, nz, rgba);
        prev_x = nx; prev_y = ny; prev_z = nz;
    }
}

[[nodiscard]] inline uint32_t pack_rgba_u32(uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8U) |
           (static_cast<uint32_t>(b) << 16U) |
           (static_cast<uint32_t>(a) << 24U);
}

// ============================================================================
// Frame Assembly Sub-Passes
// ============================================================================

inline void push_organ_temp(
    uint32_t& temp_count,
    uint32_t* bucket_counts,
    uint8_t mesh_id,
    float jx, float jy, float jz, float len,
    const Quatf& q,
    float rx, float ry,
    float sr, float sg, float sb,
    uint8_t hp8,
    uint32_t flags_base_bits, // bits 0..14 & 20..21 & 26..31
    uint32_t anim_q5,
    uint32_t glow4
) noexcept {
    if (temp_count >= kWasmMaxOrganInsts || mesh_id >= kWasmOrganAtlasMeshCount) return;
    const uint32_t idx = temp_count++;
    g_core.organ_temp_mesh[idx] = mesh_id;
    ++bucket_counts[mesh_id];

    float* o = g_core.organ_temp_buf + idx * 12U;
    o[0] = jx;
    o[1] = jy;
    o[2] = jz;
    o[3] = len;
    o[4] = q.x;
    o[5] = q.y;
    o[6] = q.z;
    o[7] = q.w;
    o[8] = rx;
    o[9] = ry;

    const uint32_t r8 = static_cast<uint32_t>(cc_clampi(static_cast<int32_t>(cc_roundf(cc_clampf(sr, 0.0f, 1.0f) * 255.0f)), 0, 255));
    const uint32_t g8 = static_cast<uint32_t>(cc_clampi(static_cast<int32_t>(cc_roundf(cc_clampf(sg, 0.0f, 1.0f) * 255.0f)), 0, 255));
    const uint32_t b8 = static_cast<uint32_t>(cc_clampi(static_cast<int32_t>(cc_roundf(cc_clampf(sb, 0.0f, 1.0f) * 255.0f)), 0, 255));
    const uint32_t w0 = r8 | (g8 << 8U) | (b8 << 16U) | (static_cast<uint32_t>(hp8) << 24U);
    const uint32_t w1 = flags_base_bits | ((anim_q5 & 0x1FU) << 15U) | ((glow4 & 0x0FU) << 22U);
    write_u32_unaligned(o + 10, w0);
    write_u32_unaligned(o + 11, w1);
}

void build_terrain_chunks_visibility(const FrustumPlanes& fp, const float* cam_eye, float px_per_unit) noexcept {
    const uint32_t cols = g_core.desc.terrain_chunk_cols;
    const uint32_t rows = g_core.desc.terrain_chunk_rows;
    const uint32_t gw = g_core.desc.grid_width;
    const uint32_t gh = g_core.desc.grid_height;
    if (cols == 0U || rows == 0U || gw == 0U || gh == 0U) {
        g_core.desc.visible_chunk_count = 0U;
        return;
    }

    const float cw = g_core.desc.world_width / static_cast<float>(gw);
    const float ch = g_core.desc.world_height / static_cast<float>(gh);
    const float chunk_wx = static_cast<float>(kWasmTerrainChunkCells) * cw;
    const float chunk_wy = static_cast<float>(kWasmTerrainChunkCells) * ch;
    const float mid_z = g_core.desc.terrain_height_scale * 0.45f;
    const float chunk_rad = cc_sqrtf(0.25f * (chunk_wx * chunk_wx + chunk_wy * chunk_wy) +
                                     g_core.desc.terrain_height_scale * g_core.desc.terrain_height_scale * 0.36f) + 24.0f;

    uint32_t vis = 0U;
    for (uint32_t cy = 0U; cy < rows && vis < kWasmMaxVisibleChunks; ++cy) {
        const float wcy = (static_cast<float>(cy) + 0.5f) * chunk_wy;
        for (uint32_t cx = 0U; cx < cols && vis < kWasmMaxVisibleChunks; ++cx) {
            const float wcx = (static_cast<float>(cx) + 0.5f) * chunk_wx;
            if (!in_frustum_sphere(fp, wcx, wcy, mid_z, chunk_rad)) continue;

            const float dx = wcx - cam_eye[0];
            const float dy = wcy - cam_eye[1];
            const float dz = mid_z - cam_eye[2];
            const float dist_sq = dx * dx + dy * dy + dz * dz;

            uint16_t lod = 2U;
            if (px_per_unit >= 0.35f && dist_sq < 1600.0f * 1600.0f) {
                lod = 0U;
            } else if (px_per_unit >= 0.14f && dist_sq < 3600.0f * 3600.0f) {
                lod = 1U;
            }

            g_core.visible_chunks[vis++] = WasmVisibleTerrainChunk{
                static_cast<uint16_t>(cx),
                static_cast<uint16_t>(cy),
                lod,
                static_cast<uint16_t>(g_core.chunk_dirty[cy * cols + cx] != 0U ? 1U : 0U),
            };
        }
    }
    g_core.desc.visible_chunk_count = vis;
}

void build_flora_pass(const FrustumPlanes& fp, const float* cam_eye, uint32_t quality_mode) noexcept {
    for (uint32_t k = 0U; k < kWasmFloraBucketCount; ++k) {
        g_core.desc.flora_offsets[k] = 0U;
        g_core.desc.flora_counts[k] = 0U;
    }
    if (g_core.flora_site_count == 0U || g_core.flora_chunk_cols == 0U || g_core.flora_chunk_rows == 0U) {
        return;
    }

    const float density = (quality_mode == kWasmQualityPixel3x) ? 0.65f
                        : ((quality_mode == kWasmQualityCrisp1x) ? 1.00f : 0.85f);
    const float f_dist = (quality_mode == kWasmQualityPixel3x) ? 2000.0f
                       : ((quality_mode == kWasmQualityCrisp1x) ? 2800.0f : 2400.0f);
    const float max_dist_sq = f_dist * f_dist;

    const float ex = cam_eye[0];
    const float ey = cam_eye[1];
    const float ww = g_core.desc.world_width;
    const float wh = g_core.desc.world_height;
    const uint32_t cols = g_core.flora_chunk_cols;
    const uint32_t rows = g_core.flora_chunk_rows;
    const float chunk_w = ww / static_cast<float>(cols);
    const float chunk_h = wh / static_cast<float>(rows);

    auto clamp_chunk_idx = [](float val, uint32_t limit) -> uint32_t {
        const float f = cc_clampf(cc_floorf(val), 0.0f, static_cast<float>(limit - 1U));
        return static_cast<uint32_t>(f);
    };
    const uint32_t cx0 = clamp_chunk_idx((ex - f_dist) / chunk_w, cols);
    const uint32_t cx1 = clamp_chunk_idx((ex + f_dist) / chunk_w, cols);
    const uint32_t cy0 = clamp_chunk_idx((ey - f_dist) / chunk_h, rows);
    const uint32_t cy1 = clamp_chunk_idx((ey + f_dist) / chunk_h, rows);

    const float mid_z = g_core.desc.terrain_height_scale * 0.45f;
    const float chunk_rad = cc_sqrtf(0.25f * (chunk_w * chunk_w + chunk_h * chunk_h) +
                                     g_core.desc.terrain_height_scale * g_core.desc.terrain_height_scale * 0.36f) + 28.0f;

    // Collect visible flora chunk indices into a small stack array
    uint32_t vis_chunks[512];
    uint32_t vis_chunk_cnt = 0U;
    for (uint32_t cy = cy0; cy <= cy1 && vis_chunk_cnt < 512U; ++cy) {
        const float ccy = (static_cast<float>(cy) + 0.5f) * chunk_h;
        for (uint32_t cx = cx0; cx <= cx1 && vis_chunk_cnt < 512U; ++cx) {
            const uint32_t ch_idx = cy * cols + cx;
            if (g_core.flora_chunks[ch_idx].count == 0U) continue;
            const float ccx = (static_cast<float>(cx) + 0.5f) * chunk_w;
            if (!in_frustum_sphere(fp, ccx, ccy, mid_z, chunk_rad)) continue;
            vis_chunks[vis_chunk_cnt++] = ch_idx;
        }
    }

    const uint32_t gw = g_core.desc.grid_width;
    const uint32_t gh = g_core.desc.grid_height;
    const uint32_t ow = g_core.desc.overlay_width;
    const uint32_t oh = g_core.desc.overlay_height;
    uint32_t out_total = 0U;

    for (uint32_t kind = 0U; kind < kWasmFloraBucketCount; ++kind) {
        g_core.desc.flora_offsets[kind] = out_total;
        uint32_t kind_cnt = 0U;
        for (uint32_t vi = 0U; vi < vis_chunk_cnt && out_total < kWasmMaxFloraInsts; ++vi) {
            const FloraChunk ch_info = g_core.flora_chunks[vis_chunks[vi]];
            const FloraSite* sites = g_core.flora_sites + ch_info.offset;
            for (uint32_t i = 0U; i < ch_info.count && out_total < kWasmMaxFloraInsts; ++i) {
                const FloraSite& s = sites[i];
                if (s.kind != kind || s.prio > density) continue;
                const float dx = s.x - ex;
                const float dy = s.y - ey;
                if (dx * dx + dy * dy > max_dist_sq) continue;

                float scale = s.base_scale;
                if (kind != 3U && ow > 0U && oh > 0U && gw > 0U && gh > 0U) {
                    const uint32_t ox = cc_minu(ow - 1U, (static_cast<uint32_t>(s.gx) * ow) / gw);
                    const uint32_t oy = cc_minu(oh - 1U, (static_cast<uint32_t>(s.gy) * oh) / gh);
                    const float p_norm = static_cast<float>(g_core.plant_ov[oy * ow + ox]) / 255.0f;
                    if (p_norm < 0.035f) continue;
                    scale *= (0.35f + 0.95f * cc_sqrtf(p_norm));
                }

                float* dst = g_core.flora_inst_buf + out_total * 8U;
                dst[0] = s.x; dst[1] = s.y; dst[2] = s.z; dst[3] = scale;
                dst[4] = s.r; dst[5] = s.g; dst[6] = s.b; dst[7] = s.yaw;
                ++out_total;
                ++kind_cnt;
            }
        }
        g_core.desc.flora_counts[kind] = kind_cnt;
    }
}

void build_macro_simd_pass(const FrustumPlanes& fp, uint32_t& macro_out) noexcept {
    const uint32_t n = g_core.macro_count;
    if (n == 0U || macro_out >= kWasmMaxMacroInsts) return;

#if defined(__wasm_simd128__)
    const v128_t r_neg = wasm_f32x4_splat(-12.0f);
    const v128_t p0x = wasm_f32x4_splat(fp.p[0]),  p0y = wasm_f32x4_splat(fp.p[1]),  p0z = wasm_f32x4_splat(fp.p[2]),  p0d = wasm_f32x4_splat(fp.p[3]);
    const v128_t p1x = wasm_f32x4_splat(fp.p[4]),  p1y = wasm_f32x4_splat(fp.p[5]),  p1z = wasm_f32x4_splat(fp.p[6]),  p1d = wasm_f32x4_splat(fp.p[7]);
    const v128_t p2x = wasm_f32x4_splat(fp.p[8]),  p2y = wasm_f32x4_splat(fp.p[9]),  p2z = wasm_f32x4_splat(fp.p[10]), p2d = wasm_f32x4_splat(fp.p[11]);
    const v128_t p3x = wasm_f32x4_splat(fp.p[12]), p3y = wasm_f32x4_splat(fp.p[13]), p3z = wasm_f32x4_splat(fp.p[14]), p3d = wasm_f32x4_splat(fp.p[15]);
    const v128_t p4x = wasm_f32x4_splat(fp.p[16]), p4y = wasm_f32x4_splat(fp.p[17]), p4z = wasm_f32x4_splat(fp.p[18]), p4d = wasm_f32x4_splat(fp.p[19]);
    const v128_t p5x = wasm_f32x4_splat(fp.p[20]), p5y = wasm_f32x4_splat(fp.p[21]), p5z = wasm_f32x4_splat(fp.p[22]), p5d = wasm_f32x4_splat(fp.p[23]);

    uint32_t i = 0U;
    for (; i + 4U <= n && macro_out + 4U <= kWasmMaxMacroInsts; i += 4U) {
        const v128_t vx = wasm_v128_load(g_core.macro_x + i);
        const v128_t vy = wasm_v128_load(g_core.macro_y + i);
        const v128_t vz = wasm_v128_load(g_core.macro_z + i);

        auto test_plane = [&](v128_t nx, v128_t ny, v128_t nz, v128_t d) -> v128_t {
            const v128_t s = wasm_f32x4_add(
                wasm_f32x4_add(wasm_f32x4_mul(nx, vx), wasm_f32x4_mul(ny, vy)),
                wasm_f32x4_add(wasm_f32x4_mul(nz, vz), d)
            );
            return wasm_f32x4_ge(s, r_neg);
        };

        v128_t m = wasm_v128_and(test_plane(p0x, p0y, p0z, p0d), test_plane(p1x, p1y, p1z, p1d));
        m = wasm_v128_and(m, wasm_v128_and(test_plane(p2x, p2y, p2z, p2d), test_plane(p3x, p3y, p3z, p3d)));
        m = wasm_v128_and(m, wasm_v128_and(test_plane(p4x, p4y, p4z, p4d), test_plane(p5x, p5y, p5z, p5d)));

        const int32_t mask = wasm_i32x4_bitmask(m);
        if (mask == 0) continue;
        for (uint32_t b = 0U; b < 4U; ++b) {
            if ((mask & (1 << b)) != 0) {
                float* dst = g_core.macro_inst_buf + macro_out * 4U;
                dst[0] = g_core.macro_x[i + b];
                dst[1] = g_core.macro_y[i + b];
                dst[2] = g_core.macro_z[i + b];
                write_u32_unaligned(dst + 3, g_core.macro_packed[i + b]);
                ++macro_out;
            }
        }
    }
    for (; i < n && macro_out < kWasmMaxMacroInsts; ++i) {
        const float mx = g_core.macro_x[i];
        const float my = g_core.macro_y[i];
        const float mz = g_core.macro_z[i];
        if (!in_frustum_sphere(fp, mx, my, mz, 12.0f)) continue;
        float* dst = g_core.macro_inst_buf + macro_out * 4U;
        dst[0] = mx; dst[1] = my; dst[2] = mz;
        write_u32_unaligned(dst + 3, g_core.macro_packed[i]);
        ++macro_out;
    }
#else
    for (uint32_t i = 0U; i < n && macro_out < kWasmMaxMacroInsts; ++i) {
        const float mx = g_core.macro_x[i];
        const float my = g_core.macro_y[i];
        const float mz = g_core.macro_z[i];
        if (!in_frustum_sphere(fp, mx, my, mz, 12.0f)) continue;
        float* dst = g_core.macro_inst_buf + macro_out * 4U;
        dst[0] = mx; dst[1] = my; dst[2] = mz;
        write_u32_unaligned(dst + 3, g_core.macro_packed[i]);
        ++macro_out;
    }
#endif
}

void build_micro_pass(const FrustumPlanes& fp, const float* cam_eye, uint32_t quality_mode) noexcept {
    const uint32_t cnt = g_core.micro_count;
    if (cnt == 0U) {
        g_core.desc.micro_count = 0U;
        return;
    }
    const float f_dist = (quality_mode == kWasmQualityPixel3x) ? 2000.0f
                       : ((quality_mode == kWasmQualityCrisp1x) ? 2800.0f : 2400.0f);
    const float m_dist = cc_maxf(1800.0f, f_dist * 1.15f);
    const float max_dist_sq = m_dist * m_dist;
    const float ex = cam_eye[0];
    const float ey = cam_eye[1];

    uint32_t out = 0U;
    for (uint32_t i = 0U; i < cnt && out < kWasmMaxMicroInsts; ++i) {
        const float mx = g_core.micro_x[i];
        const float my = g_core.micro_y[i];
        const float dx = mx - ex;
        const float dy = my - ey;
        if (dx * dx + dy * dy > max_dist_sq) continue;
        const float mz = g_core.micro_z[i];
        if (!in_frustum_sphere(fp, mx, my, mz, 4.0f)) continue;

        const uint8_t g = g_core.micro_guild[i];
        const float sc = (g == 0U) ? 1.55f : ((g == 1U) ? 1.40f : 1.35f);
        float* dst = g_core.micro_inst_buf + out * 8U;
        dst[0] = mx;
        dst[1] = my;
        dst[2] = mz;
        dst[3] = g_core.micro_yaw[i];
        dst[4] = static_cast<float>(g);
        dst[5] = g_core.micro_phase[i];
        dst[6] = sc;
        dst[7] = 0.0f;
        ++out;
    }
    g_core.desc.micro_count = out;
}

void build_world_objects_pass(const FrustumPlanes& fp) noexcept {
    const uint32_t cnt = g_core.world_obj_count;
    uint32_t out_total = 0U;
    for (uint32_t kind = 0U; kind < kWasmWorldObjBucketCount; ++kind) {
        g_core.desc.world_obj_offsets[kind] = out_total;
        uint32_t kcnt = 0U;
        for (uint32_t i = 0U; i < cnt && out_total < kWasmMaxWorldObjInsts; ++i) {
            const WorldObjectRecord& obj = g_core.world_objs[i];
            const uint32_t k_norm = (obj.kind < 3U) ? obj.kind : 2U;
            if (k_norm != kind) continue;
            if (!in_frustum_sphere(fp, obj.x, obj.y, obj.z, cc_maxf(obj.radius * 1.6f, 5.0f))) continue;

            float* dst = g_core.world_obj_inst_buf + out_total * 8U;
            dst[0] = obj.x;
            dst[1] = obj.y;
            dst[2] = obj.z;
            dst[3] = cc_maxf(1.0f, obj.radius);
            dst[4] = obj.r;
            dst[5] = obj.g;
            dst[6] = obj.b;
            dst[7] = static_cast<float>(k_norm * 8U + (obj.flags & 7U)) + cc_clampf(obj.progress, 0.0f, 0.99f);
            ++out_total;
            ++kcnt;
        }
        g_core.desc.world_obj_counts[kind] = kcnt;
    }
}

void build_effects_pass(const FrustumPlanes& fp, bool show_acoustics) noexcept {
    const uint32_t cnt = g_core.effect_count;
    uint32_t out_total = 0U;

    // Bucket 0: Spheres (InkCloud, SilkProjectile, VenomGlobule)
    g_core.desc.effect_offsets[0] = 0U;
    uint32_t sph_cnt = 0U;
    for (uint32_t i = 0U; i < cnt && out_total < kWasmMaxEffectInsts; ++i) {
        const WorldEffectRecord& ef = g_core.effects[i];
        if (!in_frustum_sphere(fp, ef.x, ef.y, ef.z, cc_maxf(ef.radius * 1.4f, 8.0f))) continue;
        const float fade = 1.0f - ef.age_frac;
        float alpha = -1.0f;
        if (ef.kind == kEffKindInkCloud) {
            alpha = cc_minf(0.82f, fade * 1.15f);
        } else if (ef.kind == kEffKindSilkProj || ef.kind == kEffKindVenomGlob) {
            alpha = 0.88f;
        }
        if (alpha >= 0.0f) {
            float* dst = g_core.effect_inst_buf + out_total * 8U;
            dst[0] = ef.x; dst[1] = ef.y; dst[2] = ef.z; dst[3] = ef.radius;
            dst[4] = ef.r; dst[5] = ef.g; dst[6] = ef.b;
            dst[7] = static_cast<float>(ef.kind) + cc_clampf(alpha, 0.02f, 0.96f);
            ++out_total;
            ++sph_cnt;
        }
    }
    g_core.desc.effect_counts[0] = sph_cnt;

    // Bucket 1: Expanding Wave Rings (AcousticRing, non-endpoint ElectricPulse)
    g_core.desc.effect_offsets[1] = out_total;
    uint32_t ring_cnt = 0U;
    if (show_acoustics) {
        for (uint32_t i = 0U; i < cnt && out_total < kWasmMaxEffectInsts; ++i) {
            const WorldEffectRecord& ef = g_core.effects[i];
            if (!in_frustum_sphere(fp, ef.x, ef.y, ef.z, cc_maxf(ef.radius * 1.4f, 8.0f))) continue;
            const float fade = 1.0f - ef.age_frac;
            float alpha = -1.0f;
            if (ef.kind == kEffKindAcoustRing) {
                alpha = fade * 0.72f;
            } else if (ef.kind == kEffKindElecPulse && (ef.flags & 2U) == 0U) {
                alpha = fade * 0.90f;
            }
            if (alpha >= 0.0f) {
                float* dst = g_core.effect_inst_buf + out_total * 8U;
                dst[0] = ef.x; dst[1] = ef.y; dst[2] = ef.z; dst[3] = ef.radius;
                dst[4] = ef.r; dst[5] = ef.g; dst[6] = ef.b;
                dst[7] = static_cast<float>(ef.kind) + cc_clampf(alpha, 0.02f, 0.96f);
                ++out_total;
                ++ring_cnt;
            }
        }
    }
    g_core.desc.effect_counts[1] = ring_cnt;
}

} // namespace

// ============================================================================
// Exported C ABI Implementation
// ============================================================================

extern "C" {

CC_WASM_EXPORT int32_t cc_wasm_init(uint32_t max_entities) {
    const uint32_t clamped = cc_maxu(256U, cc_minu(max_entities, kWasmMaxSlotCap));
    const uint32_t slot_cap = cc_maxu(kWasmMinSlotCap, clamped);

    g_core.slot_cap = slot_cap;
    g_core.world_ready = false;
    g_core.last_error = 0;
    g_core.near_count = 0U;
    g_core.macro_count = 0U;
    g_core.micro_count = 0U;
    g_core.latch_count = 0U;
    g_core.social_link_count = 0U;
    g_core.effect_count = 0U;
    g_core.world_obj_count = 0U;
    g_core.flora_site_count = 0U;
    g_core.terrain_bytes = 0U;
    g_core.last_delta_ms = 0.0;
    g_core.delta_interval_ms = 33.3;
    g_core.brush_active = 0;
    g_core.vision_active = 0;

#if defined(__wasm32__)
    g_core.arena_base_addr = align16_ptr(reinterpret_cast<uintptr_t>(&__heap_base));
    const uint64_t mem_bytes = static_cast<uint64_t>(__builtin_wasm_memory_size(0)) * 65536ULL;
    g_core.arena_total_bytes = (mem_bytes > g_core.arena_base_addr)
        ? static_cast<uint32_t>(mem_bytes - g_core.arena_base_addr)
        : 0U;
#else
    g_core.arena_total_bytes = static_cast<uint32_t>(g_host_arena.size());
    g_core.arena_base_addr = reinterpret_cast<uintptr_t>(g_host_arena.data());
#endif

    // Compute fixed_end purely from integer sizes before ensuring arena memory (zero null-pointer offset UB)
    g_core.fixed_end = compute_fixed_end(slot_cap);
    const uint32_t init_pkt_cap = 1048576U; // 1 MiB initial packet buffer
    g_core.packet_cap = init_pkt_cap;
    if (!arena_ensure_bytes(g_core.fixed_end + init_pkt_cap)) {
        return 0;
    }

    g_core.desc = WasmFrameDescriptor{};
    bind_fixed_pointers();

    for (uint32_t i = 0U; i < slot_cap; ++i) {
        g_core.slot_to_dense[i] = UINT32_MAX;
    }

    g_core.initialized = true;
    return 1;
}

CC_WASM_EXPORT uint8_t* cc_wasm_packet_buf_ptr(uint32_t min_cap) {
    if (!g_core.initialized) {
        if (cc_wasm_init(kWasmMinSlotCap) == 0) return nullptr;
    }
    const uint32_t req = (min_cap > 0U) ? min_cap : 1024U;
    if (req > g_core.packet_cap) {
        const uint32_t next_cap = align16_u32(cc_maxu(req, g_core.packet_cap * 2U));
        if (!arena_ensure_bytes(g_core.fixed_end + g_core.terrain_bytes + next_cap)) {
            return nullptr;
        }
        bind_fixed_pointers();
        bind_terrain_pointers(g_core.desc.grid_width, g_core.desc.grid_height);
        g_core.packet_cap = next_cap;
    }
    return packet_buf_raw();
}

CC_WASM_EXPORT uint8_t* cc_wasm_scratch_ptr(void) {
    return g_scratch_buf;
}

CC_WASM_EXPORT int32_t cc_wasm_get_last_error(void) {
    return g_core.last_error;
}

CC_WASM_EXPORT int32_t cc_wasm_ingest_packet(uint32_t byte_len, double now_ms) {
    if (!g_core.initialized || byte_len < 4U || byte_len > g_core.packet_cap) {
        return kWasmIngestInvalid;
    }
    const uint8_t* data = packet_buf_raw();
    const uint8_t msg_type = read_u8(data + 0U);
    const uint8_t version = read_u8(data + 1U);
    if (version != cc::kWireProtocolVersion) {
        return kWasmIngestInvalid;
    }

    switch (static_cast<cc::WireMsgType>(msg_type)) {
        case cc::WireMsgType::WorldInit:
            return ingest_world_init(data, byte_len);
        case cc::WireMsgType::FrameDelta:
            return ingest_frame_delta(data, byte_len, now_ms);
        case cc::WireMsgType::FieldSnapshot:
            return ingest_field_snapshot(data, byte_len);
        case cc::WireMsgType::TerrainPatch:
            return ingest_terrain_patch(data, byte_len);
    }
    return kWasmIngestInvalid;
}

CC_WASM_EXPORT void cc_wasm_set_brush_state(
    int32_t active,
    float wx,
    float wy,
    float radius,
    uint32_t rgba_packed
) {
    g_core.brush_active = active;
    g_core.brush_wx = cc_isfinite(wx) ? wx : 0.0f;
    g_core.brush_wy = cc_isfinite(wy) ? wy : 0.0f;
    g_core.brush_radius = cc_isfinite(radius) ? cc_maxf(1.0f, radius) : 64.0f;
    g_core.brush_rgba = rgba_packed;
}

CC_WASM_EXPORT void cc_wasm_set_vision_state(
    int32_t active,
    float max_range,
    float half_fov,
    float hit_dist,
    float hit_rel_angle,
    float hit_rel_pitch
) {
    g_core.vision_active = active;
    g_core.vision_max_range = cc_isfinite(max_range) ? cc_maxf(1.0f, max_range) : 96.0f;
    g_core.vision_half_fov = cc_isfinite(half_fov) ? cc_clampf(half_fov, 0.01f, kPiF) : 0.85f;
    g_core.vision_hit_dist = cc_isfinite(hit_dist) ? cc_clampf(hit_dist, 0.0f, 1.0f) : 1.0f;
    g_core.vision_hit_rel_angle = cc_isfinite(hit_rel_angle) ? hit_rel_angle : 0.0f;
    g_core.vision_hit_rel_pitch = cc_isfinite(hit_rel_pitch) ? hit_rel_pitch : 0.0f;
}

CC_WASM_EXPORT void cc_wasm_build_frame(
    double now_ms,
    const float* view_proj_16,
    const float* cam_eye_3,
    float px_per_unit,
    uint32_t quality_mode,
    uint32_t overlay_flags,
    uint32_t selected_id_lo,
    uint32_t selected_id_hi
) {
    if (!g_core.initialized || !g_core.world_ready || view_proj_16 == nullptr || cam_eye_3 == nullptr) {
        g_core.desc.visible_chunk_count = 0U;
        g_core.desc.organ_total_count = 0U;
        g_core.desc.macro_count = 0U;
        g_core.desc.shadow_count = 0U;
        g_core.desc.micro_count = 0U;
        g_core.desc.line_vert_count = 0U;
        g_core.desc.herd_label_count = 0U;
        for (uint32_t k = 0U; k < kWasmOrganAtlasMeshCount; ++k) { g_core.desc.organ_offsets[k] = 0U; g_core.desc.organ_counts[k] = 0U; }
        for (uint32_t k = 0U; k < kWasmFloraBucketCount; ++k) { g_core.desc.flora_offsets[k] = 0U; g_core.desc.flora_counts[k] = 0U; }
        for (uint32_t k = 0U; k < kWasmWorldObjBucketCount; ++k) { g_core.desc.world_obj_offsets[k] = 0U; g_core.desc.world_obj_counts[k] = 0U; }
        for (uint32_t k = 0U; k < kWasmEffectBucketCount; ++k) { g_core.desc.effect_offsets[k] = 0U; g_core.desc.effect_counts[k] = 0U; }
        return;
    }

    FrustumPlanes fp{};
    extract_frustum_planes(view_proj_16, fp);

    const float cam_x = cam_eye_3[0];
    const float cam_y = cam_eye_3[1];
    const float cam_z = cam_eye_3[2];
    const uint64_t selected_id = static_cast<uint64_t>(selected_id_lo) |
                                 (static_cast<uint64_t>(selected_id_hi) << 32U);

    // 1. Terrain chunk visibility & LOD selection
    build_terrain_chunks_visibility(fp, cam_eye_3, px_per_unit);

    // 2. Flora & boulders
    build_flora_pass(fp, cam_eye_3, quality_mode);

    // 3. Creatures (60 FPS interpolation, frustum culling, C++ FK, organ bucketing, LOD2 folding, shadows)
    uint32_t organ_temp_cnt = 0U;
    uint32_t bucket_counts[kWasmOrganAtlasMeshCount] = {};
    uint32_t shadow_cnt = 0U;
    uint32_t macro_out = 0U;
    uint32_t line_verts = 0U;
    uint32_t herd_cnt = 0U;

    struct HerdAcc {
        float sx, sy, sz;
        uint32_t n;
        uint32_t group_id;
        uint32_t has_hunter;
    };
    HerdAcc herd_accs[kWasmMaxHerdLabels];
    uint32_t herd_acc_cnt = 0U;

    uint16_t sel_group_id16 = 0U;
    bool sel_found = false;
    float sel_pose[6] = {};
    float sel_bound_rad = 4.0f;
    uint32_t sel_dense = UINT32_MAX;

    const float sea_z = g_core.desc.sea_level_z;
    const Quatf q_roll90{0.70710678f, 0.70710678f, 0.0f, 0.0f};
    const float lod0_dist_sq = 950.0f * 950.0f;
    const float lod1_dist_sq = 2200.0f * 2200.0f;
    const float social_dist_sq = 2800.0f * 2800.0f;
    const bool show_social = (overlay_flags & kWasmOverlaySocial) != 0U;

    if (selected_id != 0ULL) {
        const int32_t sd = find_near_dense_by_id(selected_id);
        if (sd >= 0) {
            sel_dense = static_cast<uint32_t>(sd);
            sel_group_id16 = g_core.near_ents[sel_dense].group_id16;
        }
    }

    FkWorkspace fk{};
    constexpr float kInvLen = cc::kWireSegLenMax / 255.0f;
    constexpr float kInvRad = cc::kWireSegRadMax / 255.0f;
    for (uint32_t i = 0U; i < g_core.near_count; ++i) {
        const NearEntityData& ent = g_core.near_ents[i];
        const WireSegment* segs = g_core.near_segs + i * cc::kWireMaxBodySegments;
        if (ent.grown_count == 0U) continue;

        float x = 0.0f, y = 0.0f, z = 0.0f;
        float yaw = 0.0f, pitch = 0.0f, roll = 0.0f, phase = 0.0f;
        interpolate_entity_pose(ent, now_ms, x, y, z, yaw, pitch, roll, phase);

        const bool is_selected = (selected_id != 0ULL && ent.id == selected_id);
        if (is_selected) {
            sel_found = true;
            sel_pose[0] = x; sel_pose[1] = y; sel_pose[2] = z;
            sel_pose[3] = yaw; sel_pose[4] = pitch; sel_pose[5] = roll;
            sel_bound_rad = ent.bounding_radius;
            sel_dense = i;
        }

        if (!is_selected && !in_frustum_sphere(fp, x, y, z, cc_maxf(ent.bounding_radius * 1.6f, 8.0f))) {
            continue;
        }

        const float dx_c = x - cam_x;
        const float dy_c = y - cam_y;
        const float dz_c = z - cam_z;
        const float cam_dist_sq = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c;

        // Social overlay rings, Alpha crowns & herd label accumulation
        if (show_social && cam_dist_sq <= social_dist_sq && (ent.group_id16 != 0U || ent.social_role == 4U)) {
            if (ent.group_id16 != 0U && ent.in_group != 0U) {
                uint32_t found_h = UINT32_MAX;
                for (uint32_t h = 0U; h < herd_acc_cnt; ++h) {
                    if (herd_accs[h].group_id == ent.group_id16) {
                        found_h = h;
                        break;
                    }
                }
                if (found_h == UINT32_MAX && herd_acc_cnt < kWasmMaxHerdLabels) {
                    found_h = herd_acc_cnt++;
                    herd_accs[found_h] = HerdAcc{0.0f, 0.0f, 0.0f, 0U, ent.group_id16, 0U};
                }
                if (found_h != UINT32_MAX) {
                    herd_accs[found_h].sx += x;
                    herd_accs[found_h].sy += y;
                    herd_accs[found_h].sz += z;
                    ++herd_accs[found_h].n;
                    if (ent.social_role == 3U) herd_accs[found_h].has_hunter = 1U;
                }
                const bool is_sel_grp = (sel_group_id16 != 0U && ent.group_id16 == sel_group_id16);
                const uint8_t cr = static_cast<uint8_t>(60U + ((ent.group_id16 * 73U) & 0xBFU));
                const uint8_t cg = static_cast<uint8_t>(80U + ((ent.group_id16 * 137U) & 0x9FU));
                const uint8_t cb = static_cast<uint8_t>(90U + ((ent.group_id16 * 199U) & 0x9FU));
                const uint32_t ring_col = pack_rgba_u32(cr, cg, cb, is_sel_grp ? 210U : 110U);
                push_circle_xy(line_verts, x, y, z, cc_maxf(5.5f, ent.bounding_radius * 1.15f), 12U, ring_col, false);
            }
            if (ent.social_role == 4U) {
                const float cz = z + cc_maxf(6.5f, ent.bounding_radius * 1.15f) + 4.5f;
                const uint32_t gold = pack_rgba_u32(251U, 191U, 36U, 245U);
                push_line_seg(line_verts, x - 3.5f, y, cz, gold, x, y, cz + 4.5f, gold);
                push_line_seg(line_verts, x, y, cz + 4.5f, gold, x + 3.5f, y, cz, gold);
                push_line_seg(line_verts, x - 3.5f, y, cz, gold, x + 3.5f, y, cz, gold);
            }
        }

        // LOD2 folding into macroInstBuf for distant Near-AOI creatures
        if (!is_selected && cam_dist_sq >= lod1_dist_sq) {
            if (macro_out < kWasmMaxMacroInsts) {
                const float yaw_norm = cc_clampf((cc_wrap_angle(yaw) + kPiF) / kTwoPiF, 0.0f, 1.0f);
                const uint32_t yaw5 = static_cast<uint32_t>(cc_roundf(yaw_norm * 31.0f));
                const uint32_t r4 = (ent.r8 >> 4U) & 0x0FU;
                const uint32_t g4 = (ent.g8 >> 4U) & 0x0FU;
                const uint32_t b4 = (ent.b8 >> 4U) & 0x0FU;
                const float rad_scaled = cc_clampf((ent.bounding_radius - 1.5f) * 0.5f, 0.0f, 7.0f);
                const uint32_t rad3 = static_cast<uint32_t>(cc_roundf(rad_scaled));
                const uint32_t dorm = ((ent.flags & kEntFlagDormant) != 0U) ? 1U : 0U;
                const uint32_t spore = ((ent.flags & kEntFlagSpore) != 0U) ? 1U : 0U;
                const uint32_t packed = yaw5 | (r4 << 5U) | (g4 << 9U) | (b4 << 13U) |
                                        (rad3 << 17U) | (dorm << 20U) | (spore << 21U);
                float* mdst = g_core.macro_inst_buf + macro_out * 4U;
                mdst[0] = x; mdst[1] = y; mdst[2] = z;
                write_u32_unaligned(mdst + 3, packed);
                ++macro_out;
            }
            continue;
        }

        const bool is_lod0 = is_selected || (cam_dist_sq < lod0_dist_sq);
        evaluate_creature_fk(ent, segs, sea_z, x, y, z, yaw, pitch, roll, phase, fk);

        // Ground contact shadow disc (LOD0 only)
        if (is_lod0 && shadow_cnt < kWasmMaxShadowInsts) {
            const float terr_z = sample_height_internal(x, y);
            const float h_above = cc_maxf(0.0f, z - terr_z);
            if (h_above < 140.0f) {
                const float sh_alpha = 0.42f * cc_expf(-h_above * 0.024f);
                if (sh_alpha > 0.025f) {
                    const float sh_rad = cc_maxf(2.6f, ent.bounding_radius * (0.95f + h_above * 0.012f));
                    float* sdst = g_core.shadow_inst_buf + shadow_cnt * 8U;
                    sdst[0] = x; sdst[1] = y; sdst[2] = terr_z + 0.24f; sdst[3] = sh_rad;
                    sdst[4] = sh_alpha; sdst[5] = yaw; sdst[6] = 1.25f; sdst[7] = 0.0f;
                    ++shadow_cnt;
                }
            }
        }

        const uint32_t slot_tag6 = (ent.slot % 63U) + 1U;
        const uint32_t status_bits = static_cast<uint32_t>(ent.effect_flags & 0x03U);
        const uint32_t flags_base_bits =
            static_cast<uint32_t>(ent.flags & 0x3FU) |
            (is_selected ? (1U << 6U) : 0U) |
            (static_cast<uint32_t>(ent.pattern_byte) << 7U) |
            (status_bits << 20U) |
            (slot_tag6 << 26U);
        const bool is_alpha = (ent.social_role == 4U);
        const float alpha_scale = is_alpha ? 1.06f : 1.0f;

        const uint32_t seg_cnt = cc_minu(ent.grown_count, cc::kWireMaxBodySegments);
        for (uint32_t k = 0U; k < seg_cnt; ++k) {
            const WireSegment& seg = segs[k];
            const Vec3f& jp = fk.joint_pos[k];
            const Quatf& q = fk.world_quats[k];
            const uint8_t ot = (seg.organ_type < 18U) ? seg.organ_type : 0U;
            const float* tint = kOrganTint[ot];

            float sr = cc_lerpf(ent.r, tint[0], tint[3]);
            float sg = cc_lerpf(ent.g, tint[1], tint[3]);
            float sb = cc_lerpf(ent.b, tint[2], tint[3]);
            if (is_alpha && k == 0U) {
                sr = cc_lerpf(sr, 1.0f, 0.22f);
                sg = cc_lerpf(sg, 0.84f, 0.22f);
                sb = cc_lerpf(sb, 0.24f, 0.22f);
            }

            const float glow_f = ent.glow +
                ((ot == 9U || ot == 16U) ? 0.16f : 0.0f) +
                ((ot == 17U) ? ent.display * 0.35f : 0.0f) +
                ((is_alpha && k == 0U) ? 0.12f : 0.0f);
            const uint32_t glow4 = static_cast<uint32_t>(cc_roundf(cc_clampf(glow_f * 15.0f, 0.0f, 15.0f)));

            const float seg_len = static_cast<float>(seg.length_u8) * kInvLen;
            const float seg_rx = static_cast<float>(seg.rx_u8) * kInvRad;
            const float seg_ry = static_cast<float>(seg.ry_u8) * kInvRad;
            const float s_len = seg_len * (k == 0U ? alpha_scale : 1.0f);
            const float s_rx = seg_rx * alpha_scale;
            const float s_ry = seg_ry * alpha_scale;

            float anim_val = 0.0f;
            if (ot == 1U) {
                anim_val = cc_maxf(ent.ingest, cc_fabsf(ent.limb_action));
            } else if (ot == 10U) {
                const uint8_t lt = (ent.flags >> 4U) & 3U;
                anim_val = (lt > 0U) ? 1.0f : cc_maxf(0.0f, ent.limb_action);
            } else if (ot == 13U) {
                anim_val = ent.vocal;
            } else if (ot == 8U || ot == 9U || ot == 11U) {
                anim_val = cc_minf(1.0f, 0.22f + 0.45f * ent.glow);
            } else if (ot == 17U) {
                anim_val = ent.display;
            } else if (ot == 15U) {
                anim_val = ((ent.effect_flags & kEffectFlagLaunching) != 0U) ? 1.0f : 0.12f;
            } else if (ot == 16U) {
                anim_val = ((ent.effect_flags & kEffectFlagShocking) != 0U) ? 1.0f : 0.16f;
            }
            const uint32_t anim_q5 = static_cast<uint32_t>(cc_roundf(cc_clampf(anim_val * 31.0f, 0.0f, 31.0f)));
            const uint8_t seg_hp8 = seg.hp_u8;

            if (ot == 5U) {
                // Eye: stalk (0: BodyPrism) + eyeball (1: EyeGem)
                push_organ_temp(
                    organ_temp_cnt, bucket_counts, 0U,
                    jp.x, jp.y, jp.z, s_len * 0.72f, q, s_rx * 0.68f, s_ry * 0.68f,
                    ent.r * 0.85f, ent.g * 0.85f, ent.b * 0.85f,
                    seg_hp8, flags_base_bits, anim_q5, glow4
                );
                const float eye_r = cc_maxf(s_rx, s_ry) * 0.90f;
                const Vec3f fwd = q.forward();
                const float off_e = s_len * 0.72f;
                push_organ_temp(
                    organ_temp_cnt, bucket_counts, 1U,
                    jp.x + fwd.x * off_e, jp.y + fwd.y * off_e, jp.z + fwd.z * off_e,
                    eye_r, q, eye_r, eye_r,
                    0.96f, 0.98f, 1.0f,
                    seg_hp8, flags_base_bits, anim_q5, glow4
                );
            } else if (ot == 1U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 6U, jp.x, jp.y, jp.z, s_len, q, s_rx, s_ry, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 2U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 2U, jp.x, jp.y, jp.z, s_len, q, s_rx, s_ry, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 3U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 3U, jp.x, jp.y, jp.z, s_len, q, s_rx, s_ry, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 6U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 4U, jp.x, jp.y, jp.z, s_len, q, s_rx * 1.15f, s_ry * 1.05f, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 10U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 7U, jp.x, jp.y, jp.z, s_len, q, s_rx, s_ry, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 8U || ot == 9U || ot == 11U || ot == 13U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 8U, jp.x, jp.y, jp.z, s_len, q, s_rx * 1.05f, s_ry * 1.05f, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 12U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 5U, jp.x, jp.y, jp.z, s_len, q, s_rx * 1.12f, s_ry * 1.05f, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 14U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 10U, jp.x, jp.y, jp.z, s_len, q, s_rx * 1.10f, s_ry * 1.10f, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 15U || ot == 16U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 10U, jp.x, jp.y, jp.z, s_len, q, s_rx, s_ry, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else if (ot == 17U) {
                push_organ_temp(organ_temp_cnt, bucket_counts, 9U, jp.x, jp.y, jp.z, s_len, q, s_rx * 1.15f, s_ry * 1.10f, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
            } else {
                const bool is_horiz_fin = (k > 0U && seg_rx > seg_ry * 1.65f && ot == 4U);
                const bool is_vert_fin = (k > 0U && seg_ry > seg_rx * 1.65f && ot == 4U);
                if (is_horiz_fin) {
                    push_organ_temp(organ_temp_cnt, bucket_counts, 4U, jp.x, jp.y, jp.z, s_len, q, s_rx, s_ry, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
                } else if (is_vert_fin) {
                    const Quatf q_vert = (q * q_roll90).normalized();
                    push_organ_temp(organ_temp_cnt, bucket_counts, 4U, jp.x, jp.y, jp.z, s_len, q_vert, s_ry, s_rx, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
                } else {
                    push_organ_temp(organ_temp_cnt, bucket_counts, 0U, jp.x, jp.y, jp.z, s_len, q, s_rx, s_ry, sr, sg, sb, seg_hp8, flags_base_bits, anim_q5, glow4);
                }
            }
        }
    }

    // Scatter temp organs into contiguous atlas mesh buckets [0..10]
    uint32_t run_off = 0U;
    uint32_t write_cursors[kWasmOrganAtlasMeshCount] = {};
    for (uint32_t m = 0U; m < kWasmOrganAtlasMeshCount; ++m) {
        g_core.desc.organ_offsets[m] = run_off;
        g_core.desc.organ_counts[m] = bucket_counts[m];
        write_cursors[m] = run_off;
        run_off += bucket_counts[m];
    }
    for (uint32_t i = 0U; i < organ_temp_cnt; ++i) {
        const uint8_t mid = g_core.organ_temp_mesh[i];
        const uint32_t dst_idx = write_cursors[mid]++;
        const float* src = g_core.organ_temp_buf + i * 12U;
        float* dst = g_core.organ_inst_buf + dst_idx * 12U;
        for (uint32_t f = 0U; f < 12U; ++f) {
            dst[f] = src[f];
        }
    }
    g_core.desc.organ_total_count = organ_temp_cnt;
    g_core.desc.shadow_count = shadow_cnt;

    // 4. Macro organisms (SIMD128 frustum culling appended after LOD2 near-folded entities)
    build_macro_simd_pass(fp, macro_out);
    g_core.desc.macro_count = macro_out;

    // 5. Micro-fauna, world objects & world effects
    build_micro_pass(fp, cam_eye_3, quality_mode);
    build_world_objects_pass(fp);
    build_effects_pass(fp, (overlay_flags & kWasmOverlayAcoustics) != 0U);

    // 6. Herd labels
    for (uint32_t h = 0U; h < herd_acc_cnt && herd_cnt < kWasmMaxHerdLabels; ++h) {
        const HerdAcc& ha = herd_accs[h];
        if (ha.n < 2U) continue;
        const float inv_n = 1.0f / static_cast<float>(ha.n);
        g_core.herd_labels[herd_cnt++] = WasmHerdLabel{
            ha.sx * inv_n,
            ha.sy * inv_n,
            ha.sz * inv_n + 16.0f,
            ha.group_id,
            ha.n,
            ha.has_hunter,
        };
    }
    g_core.desc.herd_label_count = herd_cnt;

    // 7. In-world depth-tested GL_LINES overlay pass
    // 7a. Current / River Flow Vectors
    if ((overlay_flags & kWasmOverlayFlow) != 0U && g_core.flow_vx != nullptr && g_core.flow_vy != nullptr) {
        const uint32_t gw = g_core.desc.grid_width;
        const uint32_t gh = g_core.desc.grid_height;
        const float cw = g_core.desc.world_width / static_cast<float>(gw);
        const float ch = g_core.desc.world_height / static_cast<float>(gh);
        const uint32_t step = cc_maxu(3U, gw / 26U);
        const float max_flow = cc_maxf(g_core.desc.max_flow, 1e-4f);
        const uint32_t flow_col = pack_rgba_u32(125U, 211U, 252U, 155U);

        for (uint32_t gy = step >> 1U; gy < gh; gy += step) {
            for (uint32_t gx = step >> 1U; gx < gw; gx += step) {
                const uint32_t idx = gy * gw + gx;
                const float vx = (static_cast<float>(g_core.flow_vx[idx]) / 127.0f) * max_flow;
                const float vy = (static_cast<float>(g_core.flow_vy[idx]) / 127.0f) * max_flow;
                const float mag = cc_sqrtf(vx * vx + vy * vy);
                if (mag < 0.8f) continue;
                const float wx = (static_cast<float>(gx) + 0.5f) * cw;
                const float wy = (static_cast<float>(gy) + 0.5f) * ch;
                if (!in_frustum_sphere(fp, wx, wy, sea_z, 40.0f)) continue;
                const float wz = cc_maxf(sample_height_internal(wx, wy) + 1.5f, sea_z + 0.8f);
                const float sc = cc_minf(34.0f, 8.0f + mag * 1.1f) / mag;
                const float ex = wx + vx * sc;
                const float ey = wy + vy * sc;
                const float ez = cc_maxf(sample_height_internal(ex, ey) + 1.5f, sea_z + 0.8f);
                push_line_seg(line_verts, wx, wy, wz, flow_col, ex, ey, ez, flow_col);

                const float nx = (vx / mag);
                const float ny = (vy / mag);
                const float px = -ny;
                const float py = nx;
                const float ah = 4.2f;
                push_line_seg(line_verts, ex, ey, ez, flow_col, ex - nx * ah + px * (ah * 0.55f), ey - ny * ah + py * (ah * 0.55f), ez, flow_col);
                push_line_seg(line_verts, ex, ey, ez, flow_col, ex - nx * ah - px * (ah * 0.55f), ey - ny * ah - py * (ah * 0.55f), ez, flow_col);
            }
        }
    }

    // 7b. Active Latches
    for (uint32_t i = 0U; i < g_core.latch_count; ++i) {
        const LatchRecord& l = g_core.latches[i];
        const uint32_t col = (l.latch_type == 2U) ? pack_rgba_u32(232U, 121U, 249U, 230U)
                           : ((l.latch_type == 3U) ? pack_rgba_u32(245U, 158U, 11U, 235U)
                                                   : pack_rgba_u32(251U, 191U, 36U, 215U));
        push_line_seg(line_verts, l.ax, l.ay, l.az, col, l.bx, l.by, l.bz, col);
    }

    // 7c. Endpoint-linked Electric Arcs & Web Tethers
    for (uint32_t i = 0U; i < g_core.effect_count; ++i) {
        const WorldEffectRecord& ef = g_core.effects[i];
        if ((ef.flags & 2U) == 0U) continue;
        const float dx_w = cc_shortest_delta(ef.x, ef.bx, g_core.desc.world_width, g_core.desc.topology);
        const float dy_w = cc_shortest_delta(ef.y, ef.by, g_core.desc.world_height, g_core.desc.topology);
        const float bx = ef.x + dx_w;
        const float by = ef.y + dy_w;
        const float bz = ef.bz;
        const float fade = cc_clampf(1.0f - ef.age_frac, 0.1f, 1.0f);
        const uint8_t alpha8 = static_cast<uint8_t>(cc_roundf(fade * 235.0f));

        if (ef.kind == kEffKindElecPulse) {
            const uint32_t arc_col = pack_rgba_u32(56U, 232U, 255U, alpha8);
            const float len = cc_sqrtf(dx_w * dx_w + dy_w * dy_w) + 1e-4f;
            const float nx = -dy_w / len;
            const float ny = dx_w / len;
            const float jitter = cc_minf(6.0f, len * 0.12f);
            float px = ef.x, py = ef.y, pz = ef.z;
            for (uint32_t s = 1U; s <= 5U; ++s) {
                const float t = static_cast<float>(s) / 5.0f;
                const float j = (s < 5U) ? cc_sinf(static_cast<float>(now_ms) * 0.045f + static_cast<float>(i) * 3.7f + static_cast<float>(s) * 4.3f) * jitter : 0.0f;
                const float qx = ef.x + dx_w * t + nx * j;
                const float qy = ef.y + dy_w * t + ny * j;
                const float qz = cc_lerpf(ef.z, bz, t);
                push_line_seg(line_verts, px, py, pz, arc_col, qx, qy, qz, arc_col);
                px = qx; py = qy; pz = qz;
            }
        } else if (ef.kind == kEffKindWebAnchor) {
            const uint32_t web_col = pack_rgba_u32(232U, 240U, 255U, alpha8);
            push_line_seg(line_verts, ef.x, ef.y, ef.z, web_col, bx, by, bz, web_col);
        }
    }

    // 7d. Social Links
    if (show_social) {
        for (uint32_t i = 0U; i < g_core.social_link_count; ++i) {
            const SocialLinkRecord& sl = g_core.social_links[i];
            uint32_t col = pack_rgba_u32(52U, 211U, 153U, 185U);
            if (sl.link_type == 4U) col = pack_rgba_u32(163U, 230U, 53U, 230U);
            else if (sl.link_type == 2U) col = pack_rgba_u32(244U, 63U, 94U, 210U);
            else if (sl.link_type == 3U) col = pack_rgba_u32(251U, 191U, 36U, 245U);
            push_line_seg(line_verts, sl.ax, sl.ay, sl.az + 2.0f, col, sl.bx, sl.by, sl.bz + 2.0f, col);
        }
    }

    // 7e. Selected Creature Halo & 3D Eye Vision Cones / Hit Ray
    if (sel_found) {
        const uint32_t sel_col = pack_rgba_u32(76U, 201U, 232U, 240U);
        const float ring_r = cc_maxf(6.0f, sel_bound_rad * 1.45f);
        push_circle_xy(line_verts, sel_pose[0], sel_pose[1], sel_pose[2], ring_r, 24U, sel_col, false);

        if ((overlay_flags & kWasmOverlayVision) != 0U && g_core.vision_active != 0 && sel_dense < g_core.near_count) {
            const NearEntityData& sel_ent = g_core.near_ents[sel_dense];
            const WireSegment* sel_segs = g_core.near_segs + sel_dense * cc::kWireMaxBodySegments;
            const float sel_t = compute_interp_t(sel_ent, now_ms);
            const float pdiff = sel_ent.gait_phase - sel_ent.p_gait_phase;
            const float sel_phase = (sel_t >= 0.9999f || cc_fabsf(pdiff) > 50.0f)
                ? sel_ent.gait_phase
                : (sel_ent.p_gait_phase + pdiff * sel_t);

            evaluate_creature_fk(
                sel_ent, sel_segs, sea_z,
                sel_pose[0], sel_pose[1], sel_pose[2],
                sel_pose[3], sel_pose[4], sel_pose[5],
                sel_phase, fk
            );

            const float range = g_core.vision_max_range;
            const float hfov = g_core.vision_half_fov;
            const float cone_r = cc_sinf(hfov) * range;
            const float cone_l = cc_cosf(hfov) * range;
            const uint32_t cone_col = pack_rgba_u32(76U, 201U, 232U, 110U);
            const uint32_t seg_cnt = cc_minu(sel_ent.grown_count, cc::kWireMaxBodySegments);

            for (uint32_t k = 0U; k < seg_cnt; ++k) {
                if (sel_segs[k].organ_type != 5U) continue;
                const float ex = 0.5f * (fk.joint_pos[k].x + fk.tip_pos[k].x);
                const float ey = 0.5f * (fk.joint_pos[k].y + fk.tip_pos[k].y);
                const float ez = 0.5f * (fk.joint_pos[k].z + fk.tip_pos[k].z);
                const Vec3f fwd = fk.world_quats[k].forward();

                Vec3f up{0.0f, 0.0f, 1.0f};
                if (cc_fabsf(fwd.z) > 0.92f) up = {1.0f, 0.0f, 0.0f};
                Vec3f right{
                    fwd.y * up.z - fwd.z * up.y,
                    fwd.z * up.x - fwd.x * up.z,
                    fwd.x * up.y - fwd.y * up.x,
                };
                const float r_len = cc_sqrtf(right.x * right.x + right.y * right.y + right.z * right.z);
                const float inv_r = (r_len > 1e-6f) ? (1.0f / r_len) : 1.0f;
                right.x *= inv_r; right.y *= inv_r; right.z *= inv_r;
                const Vec3f binorm{
                    right.y * fwd.z - right.z * fwd.y,
                    right.z * fwd.x - right.x * fwd.z,
                    right.x * fwd.y - right.y * fwd.x,
                };

                constexpr uint32_t kRimSegs = 12U;
                float prev_rx = 0.0f, prev_ry = 0.0f, prev_rz = 0.0f;
                float first_rx = 0.0f, first_ry = 0.0f, first_rz = 0.0f;
                for (uint32_t r = 0U; r < kRimSegs; ++r) {
                    const float phi = (static_cast<float>(r) / static_cast<float>(kRimSegs)) * kTwoPiF;
                    float sp = 0.0f, cp = 1.0f;
                    cc_sincos_impl(phi, sp, cp);
                    const float fx = ex + fwd.x * cone_l + (right.x * cp + binorm.x * sp) * cone_r;
                    const float fy = ey + fwd.y * cone_l + (right.y * cp + binorm.y * sp) * cone_r;
                    const float fz = ez + fwd.z * cone_l + (right.z * cp + binorm.z * sp) * cone_r;
                    if ((r % 3U) == 0U) {
                        push_line_seg(line_verts, ex, ey, ez, cone_col, fx, fy, fz, cone_col);
                    }
                    if (r == 0U) {
                        first_rx = fx; first_ry = fy; first_rz = fz;
                    } else {
                        push_line_seg(line_verts, prev_rx, prev_ry, prev_rz, cone_col, fx, fy, fz, cone_col);
                    }
                    prev_rx = fx; prev_ry = fy; prev_rz = fz;
                }
                push_line_seg(line_verts, prev_rx, prev_ry, prev_rz, cone_col, first_rx, first_ry, first_rz, cone_col);
            }

            if (g_core.vision_hit_dist < 0.999f) {
                const float hit_d = g_core.vision_hit_dist * range;
                const float ra = g_core.vision_hit_rel_angle;
                const float rp = g_core.vision_hit_rel_pitch;
                const float crp = cc_cosf(rp);
                const Vec3f ldir{crp * cc_cosf(ra), crp * cc_sinf(ra), cc_sinf(rp)};
                const Quatf q_root = Quatf::from_euler_yxz(sel_pose[3], sel_pose[4], sel_pose[5]);
                const Vec3f wdir = q_root.rotate_vec(ldir);
                const uint32_t hit_col = pack_rgba_u32(250U, 204U, 21U, 240U);
                push_line_seg(
                    line_verts,
                    sel_pose[0], sel_pose[1], sel_pose[2], hit_col,
                    sel_pose[0] + wdir.x * hit_d, sel_pose[1] + wdir.y * hit_d, sel_pose[2] + wdir.z * hit_d, hit_col
                );
            }
        }
    }

    // 7f. Terrain-Conforming 3D Brush Ring + Crosshair
    if (g_core.brush_active != 0) {
        const float bx = g_core.brush_wx;
        const float by = g_core.brush_wy;
        const float bz = sample_height_internal(bx, by) + 1.0f;
        push_circle_xy(line_verts, bx, by, bz, g_core.brush_radius, 32U, g_core.brush_rgba, true);
        push_line_seg(line_verts, bx - 4.0f, by, bz, g_core.brush_rgba, bx + 4.0f, by, bz, g_core.brush_rgba);
        push_line_seg(line_verts, bx, by - 4.0f, bz, g_core.brush_rgba, bx, by + 4.0f, bz, g_core.brush_rgba);
    }

    // 7g. Zero-Allocation 3D Weather Particles (Wind-tilted Rain, Snowflakes, Drought Dust)
    {
        const float precip = g_core.desc.precip_intensity;
        const float snow_f = g_core.desc.snow_frac;
        const float wvx = g_core.desc.wind_vx;
        const float wvy = g_core.desc.wind_vy;
        const float wspd = cc_sqrtf(wvx * wvx + wvy * wvy);
        const bool is_dust = (g_core.desc.weather_kind == 4U && wspd > 10.0f && precip <= 0.04f);

        if ((precip > 0.04f || is_dust) && line_verts + 64U < kWasmMaxLineVerts) {
            // Compute camera ground focus from view_proj row 2 so rain/snow fills both ortho & perspective views.
            float fx = view_proj_16[2];
            float fy = view_proj_16[6];
            float fz = view_proj_16[10];
            if (fz > 0.0f) { fx = -fx; fy = -fy; fz = -fz; }
            const float flen = cc_sqrtf(fx * fx + fy * fy + fz * fz);
            if (flen > 1e-5f) {
                const float inv_fl = 1.0f / flen;
                fx *= inv_fl; fy *= inv_fl; fz *= inv_fl;
            } else {
                fx = 0.0f; fy = 0.0f; fz = -1.0f;
            }
            const float ray_t = (fz < -0.05f && cam_z > sea_z)
                ? cc_clampf((cam_z - sea_z) / (-fz), 80.0f, 3200.0f)
                : 600.0f;
            const float focus_x = cc_clampf(cam_x + fx * ray_t, 0.0f, g_core.desc.world_width);
            const float focus_y = cc_clampf(cam_y + fy * ray_t, 0.0f, g_core.desc.world_height);

            const float box_span = cc_clampf(ray_t * 0.72f, 240.0f, 1500.0f);
            const float box_h = cc_clampf(g_core.desc.terrain_height_scale * 1.45f, 160.0f, 320.0f);
            const float z_base = sea_z - 12.0f;
            const float t_sec = static_cast<float>(now_ms * 0.001);

            const float strength = is_dust ? cc_clampf((wspd - 10.0f) / 30.0f, 0.15f, 0.70f) : precip;
            const uint32_t max_p = (quality_mode == kWasmQualityCrisp1x) ? 680U : 460U;
            const uint32_t p_count = cc_minu(max_p, 80U + static_cast<uint32_t>(strength * static_cast<float>(max_p - 80U)));
            const bool is_snow = (!is_dust && snow_f >= 0.45f);
            const float fall_spd = is_dust ? 8.0f : (is_snow ? 34.0f : (165.0f + 75.0f * precip));
            const float wind_drift_scale = is_dust ? 3.2f : (is_snow ? 1.8f : 1.4f);

            const uint8_t alpha8 = static_cast<uint8_t>(cc_clampf(
                (is_dust ? 95.0f : (is_snow ? 185.0f : 155.0f)) * (0.45f + 0.55f * strength),
                48.0f, 225.0f
            ));
            const uint32_t col_head = is_dust
                ? pack_rgba_u32(226U, 184U, 126U, alpha8)
                : (is_snow ? pack_rgba_u32(240U, 248U, 255U, alpha8)
                           : pack_rgba_u32(184U, 222U, 255U, alpha8));
            const uint32_t col_tail = is_dust
                ? pack_rgba_u32(204U, 162U, 108U, static_cast<uint8_t>(alpha8 / 3U))
                : (is_snow ? pack_rgba_u32(214U, 232U, 248U, static_cast<uint8_t>(alpha8 / 2U))
                           : pack_rgba_u32(148U, 192U, 236U, static_cast<uint8_t>(alpha8 / 3U)));

            const float inv_span = 1.0f / box_span;
            const float inv_h = 1.0f / box_h;
            for (uint32_t p = 0U; p < p_count; ++p) {
                const float rx = hash_seed(static_cast<int32_t>(p), 17, 0x5241494E);
                const float ry = hash_seed(static_cast<int32_t>(p), 53, 0x534E4F57);
                const float rz = hash_seed(static_cast<int32_t>(p), 97, 0x57494E44);

                float ux = rx + (wvx * wind_drift_scale * t_sec) * inv_span;
                float uy = ry + (wvy * wind_drift_scale * t_sec) * inv_span;
                float uz = rz - (fall_spd * t_sec) * inv_h;
                ux -= cc_floorf(ux);
                uy -= cc_floorf(uy);
                uz -= cc_floorf(uz);

                const float px = focus_x + (ux - 0.5f) * box_span;
                const float py = focus_y + (uy - 0.5f) * box_span;
                const float pz = z_base + uz * box_h;
                if (!in_frustum_sphere(fp, px, py, pz, 24.0f)) continue;

                if (is_snow) {
                    const float flut = cc_sinf(t_sec * 3.1f + static_cast<float>(p) * 1.7f) * 3.5f;
                    const float sx = px + flut;
                    const float sy = py + cc_cosf(t_sec * 2.4f + static_cast<float>(p) * 2.3f) * 3.5f;
                    const float fl_r = 2.4f + 1.4f * rx;
                    push_line_seg(line_verts, sx - fl_r, sy, pz, col_head, sx + fl_r, sy, pz, col_tail);
                    push_line_seg(line_verts, sx, sy, pz - fl_r, col_head, sx, sy, pz + fl_r, col_tail);
                } else if (is_dust) {
                    const float streak_t = 0.28f;
                    push_line_seg(
                        line_verts,
                        px, py, pz, col_head,
                        px - wvx * streak_t, py - wvy * streak_t, pz + 1.5f, col_tail
                    );
                } else {
                    const float streak_t = 0.085f + 0.045f * precip;
                    push_line_seg(
                        line_verts,
                        px, py, pz, col_head,
                        px - wvx * wind_drift_scale * streak_t * 0.65f,
                        py - wvy * wind_drift_scale * streak_t * 0.65f,
                        pz + fall_spd * streak_t,
                        col_tail
                    );
                }
            }
        }
    }

    g_core.desc.line_vert_count = line_verts;
}

CC_WASM_EXPORT const WasmFrameDescriptor* cc_wasm_get_frame_desc(void) {
    return &g_core.desc;
}

CC_WASM_EXPORT int32_t cc_wasm_is_terrain_chunk_dirty(uint32_t chunk_x, uint32_t chunk_y) {
    if (!g_core.world_ready || !g_core.chunk_dirty) return 0;
    const uint32_t cols = g_core.desc.terrain_chunk_cols;
    const uint32_t rows = g_core.desc.terrain_chunk_rows;
    if (chunk_x >= cols || chunk_y >= rows) return 0;
    return g_core.chunk_dirty[chunk_y * cols + chunk_x] != 0U ? 1 : 0;
}

CC_WASM_EXPORT uint32_t cc_wasm_build_terrain_chunk_mesh(uint32_t chunk_x, uint32_t chunk_y, uint32_t lod) {
    if (!g_core.world_ready || !g_core.height_u16 || !g_core.terrain_chunk_verts) return 0U;
    const uint32_t cols = g_core.desc.terrain_chunk_cols;
    const uint32_t rows = g_core.desc.terrain_chunk_rows;
    const uint32_t gw = g_core.desc.grid_width;
    const uint32_t gh = g_core.desc.grid_height;
    if (chunk_x >= cols || chunk_y >= rows || gw < 2U || gh < 2U) return 0U;

    const uint32_t gx0 = chunk_x * kWasmTerrainChunkCells;
    const uint32_t gy0 = chunk_y * kWasmTerrainChunkCells;
    const uint32_t gx1 = cc_minu(gw - 1U, gx0 + kWasmTerrainChunkCells);
    const uint32_t gy1 = cc_minu(gh - 1U, gy0 + kWasmTerrainChunkCells);
    if (gx0 >= gx1 || gy0 >= gy1) {
        g_core.chunk_dirty[chunk_y * cols + chunk_x] = 0U;
        return 0U;
    }

    const uint32_t stride = (lod == 0U) ? 1U : ((lod == 1U) ? 2U : 4U);
    const float ww = g_core.desc.world_width;
    const float wh = g_core.desc.world_height;
    const float cw = ww / static_cast<float>(gw);
    const float ch = wh / static_cast<float>(gh);
    const float h_scale = g_core.desc.terrain_height_scale / 65535.0f;
    const float sea_z = g_core.desc.sea_level_z;
    const float step_z = cc_maxf(2.0f, g_core.desc.terrain_height_scale / 56.0f);

    auto h_raw = [&](int32_t gx, int32_t gy) -> float {
        const uint32_t cx = static_cast<uint32_t>(cc_clampi(gx, 0, static_cast<int32_t>(gw) - 1));
        const uint32_t cy = static_cast<uint32_t>(cc_clampi(gy, 0, static_cast<int32_t>(gh) - 1));
        return static_cast<float>(g_core.height_u16[cy * gw + cx]) * h_scale;
    };

    // Stepped terrace elevation quantization above sea level for crisp isometric pixel-3D cliff facets
    auto h_terraced = [&](uint32_t gx, uint32_t gy) -> float {
        const float rz = static_cast<float>(g_core.height_u16[gy * gw + gx]) * h_scale;
        if (rz <= sea_z) return rz;
        const float rel = rz - sea_z;
        const float lvl = cc_floorf(rel / step_z);
        const float frac = (rel - lvl * step_z) / step_z;
        const float riser = cc_clampf((frac - 0.35f) / 0.30f, 0.0f, 1.0f);
        return sea_z + (lvl + riser) * step_z;
    };

    auto emit_vertex = [&](uint32_t& vcnt, uint32_t gx, uint32_t gy) {
        if (vcnt >= kWasmMaxTerrainChunkVerts) return;
        const uint32_t idx = gy * gw + gx;
        const float wx = (gx == 0U) ? 0.0f : ((gx == gw - 1U) ? ww : (static_cast<float>(gx) + 0.5f) * cw);
        const float wy = (gy == 0U) ? 0.0f : ((gy == gh - 1U) ? wh : (static_cast<float>(gy) + 0.5f) * ch);
        const float wz = h_terraced(gx, gy);

        const float dzdx = (h_raw(static_cast<int32_t>(gx) + 1, static_cast<int32_t>(gy)) -
                            h_raw(static_cast<int32_t>(gx) - 1, static_cast<int32_t>(gy))) / (2.0f * cw);
        const float dzdy = (h_raw(static_cast<int32_t>(gx), static_cast<int32_t>(gy) + 1) -
                            h_raw(static_cast<int32_t>(gx), static_cast<int32_t>(gy) - 1)) / (2.0f * ch);
        const float nlen = cc_sqrtf(dzdx * dzdx + dzdy * dzdy + 1.0f);
        const float nz = (nlen > 1e-6f) ? (1.0f / nlen) : 1.0f;
        const float slope = cc_clampf(1.0f - nz, 0.0f, 1.0f);

        const float u_f = cc_clampf((static_cast<float>(gx) + 0.5f) / static_cast<float>(gw), 0.0f, 1.0f);
        const float v_f = cc_clampf((static_cast<float>(gy) + 0.5f) / static_cast<float>(gh), 0.0f, 1.0f);
        const uint32_t u16 = static_cast<uint32_t>(cc_roundf(u_f * 65535.0f));
        const uint32_t v16 = static_cast<uint32_t>(cc_roundf(v_f * 65535.0f));
        const uint32_t uv_u16x2 = u16 | (v16 << 16U);

        const uint32_t slope_u8 = static_cast<uint32_t>(cc_roundf(cc_clampf(slope, 0.0f, 1.0f) * 255.0f));
        const uint32_t meta_u8x4 =
            static_cast<uint32_t>(g_core.biome[idx]) |
            (static_cast<uint32_t>(g_core.moisture[idx]) << 8U) |
            (static_cast<uint32_t>(g_core.river_flux[idx]) << 16U) |
            (slope_u8 << 24U);

        float* dst = g_core.terrain_chunk_verts + vcnt * 5U;
        dst[0] = wx;
        dst[1] = wy;
        dst[2] = wz;
        write_u32_unaligned(dst + 3, uv_u16x2);
        write_u32_unaligned(dst + 4, meta_u8x4);
        ++vcnt;
    };

    uint32_t vcnt = 0U;
    for (uint32_t gy = gy0; gy < gy1; gy += stride) {
        const uint32_t ny = cc_minu(gy + stride, gy1);
        for (uint32_t gx = gx0; gx < gx1; gx += stride) {
            const uint32_t nx = cc_minu(gx + stride, gx1);
            emit_vertex(vcnt, gx, gy);
            emit_vertex(vcnt, nx, gy);
            emit_vertex(vcnt, nx, ny);
            emit_vertex(vcnt, gx, gy);
            emit_vertex(vcnt, nx, ny);
            emit_vertex(vcnt, gx, ny);
        }
    }

    g_core.chunk_dirty[chunk_y * cols + chunk_x] = 0U;
    return vcnt;
}

CC_WASM_EXPORT const uint8_t* cc_wasm_get_eco_rgba_ptr(uint32_t* out_w, uint32_t* out_h) {
    if (out_w) *out_w = g_core.desc.overlay_width;
    if (out_h) *out_h = g_core.desc.overlay_height;
    return g_core.eco_rgba;
}

CC_WASM_EXPORT const uint8_t* cc_wasm_get_phero_rgba_ptr(uint32_t* out_w, uint32_t* out_h) {
    if (out_w) *out_w = g_core.desc.overlay_width;
    if (out_h) *out_h = g_core.desc.overlay_height;
    return g_core.phero_rgba;
}

CC_WASM_EXPORT const uint8_t* cc_wasm_get_height_rgba_ptr(uint32_t* out_w, uint32_t* out_h) {
    if (out_w) *out_w = g_core.desc.grid_width;
    if (out_h) *out_h = g_core.desc.grid_height;
    return g_core.height_rgba;
}

CC_WASM_EXPORT void cc_wasm_clear_tex_dirty(uint32_t mask) {
    g_core.desc.tex_dirty_mask &= ~mask;
}

CC_WASM_EXPORT float cc_wasm_sample_height(float wx, float wy) {
    return sample_height_internal(wx, wy);
}

CC_WASM_EXPORT int32_t cc_wasm_raycast_terrain(
    float ox,
    float oy,
    float oz,
    float dx,
    float dy,
    float dz,
    float* out_hit_4
) {
    if (!g_core.world_ready || !g_core.height_u16 || out_hit_4 == nullptr) return 0;
    if (!cc_isfinite(ox) || !cc_isfinite(oy) || !cc_isfinite(oz) ||
        !cc_isfinite(dx) || !cc_isfinite(dy) || !cc_isfinite(dz)) {
        return 0;
    }

    const float ww = g_core.desc.world_width;
    const float wh = g_core.desc.world_height;
    const float max_z = g_core.desc.terrain_height_scale * 1.05f;
    const float min_z = -10.0f;
    const float sea_z = g_core.desc.sea_level_z;

    const float diag = cc_sqrtf(ww * ww + wh * wh);
    const float max_ray_dist = cc_maxf(8000.0f, diag * 2.5f + max_z * 2.0f);
    float t_min = 0.5f;
    float t_max = max_ray_dist;

    auto clip_slab = [&](float o, float d, float lo, float hi) -> bool {
        if (cc_fabsf(d) > 1e-6f) {
            const float ta = (lo - o) / d;
            const float tb = (hi - o) / d;
            const float tlo = cc_minf(ta, tb);
            const float thi = cc_maxf(ta, tb);
            if (thi < t_min || tlo > t_max) return false;
            t_min = cc_maxf(t_min, tlo);
            t_max = cc_minf(t_max, thi);
            return true;
        }
        return o >= lo && o <= hi;
    };

    bool inside_box = clip_slab(oz, dz, min_z, max_z);
    if (inside_box && g_core.desc.topology != 0U) {
        inside_box = clip_slab(ox, dx, 0.0f, ww) && clip_slab(oy, dy, 0.0f, wh);
    }

    if (!inside_box || t_min > t_max) {
        if (cc_fabsf(dz) > 1e-5f) {
            const float ts = (sea_z - oz) / dz;
            if (ts > 0.0f && ts < max_ray_dist) {
                out_hit_4[0] = ox + dx * ts;
                out_hit_4[1] = oy + dy * ts;
                out_hit_4[2] = sea_z;
                out_hit_4[3] = 0.0f;
                return 1;
            }
        }
        return 0;
    }

    const uint32_t steps = (cc_maxf(ww, wh) > 4096.0f) ? 144U : 96U;
    const float dt = (t_max - t_min) / static_cast<float>(steps);
    float prev_t = t_min;
    const float start_x = ox + dx * prev_t;
    const float start_y = oy + dy * prev_t;
    const float start_z = oz + dz * prev_t;
    const float start_hz = sample_height_internal(start_x, start_y);
    if (start_z <= start_hz) {
        out_hit_4[0] = start_x;
        out_hit_4[1] = start_y;
        out_hit_4[2] = start_hz;
        out_hit_4[3] = 1.0f;
        return 1;
    }

    for (uint32_t i = 1U; i <= steps; ++i) {
        const float t = t_min + static_cast<float>(i) * dt;
        const float px = ox + dx * t;
        const float py = oy + dy * t;
        const float pz = oz + dz * t;
        const float hz = sample_height_internal(px, py);

        if (pz <= hz) {
            float lo = prev_t;
            float hi = t;
            for (uint32_t it = 0U; it < 10U; ++it) {
                const float mid = 0.5f * (lo + hi);
                const float mx = ox + dx * mid;
                const float my = oy + dy * mid;
                const float mz = oz + dz * mid;
                if (mz - sample_height_internal(mx, my) > 0.0f) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const float best_t = 0.5f * (lo + hi);
            const float bx = ox + dx * best_t;
            const float by = oy + dy * best_t;
            const float bz = sample_height_internal(bx, by);
            out_hit_4[0] = bx;
            out_hit_4[1] = by;
            out_hit_4[2] = bz;
            out_hit_4[3] = 1.0f;
            return 1;
        }
        prev_t = t;
    }

    if (cc_fabsf(dz) > 1e-5f) {
        const float ts = (sea_z - oz) / dz;
        if (ts > 0.0f && ts < max_ray_dist) {
            out_hit_4[0] = ox + dx * ts;
            out_hit_4[1] = oy + dy * ts;
            out_hit_4[2] = sea_z;
            out_hit_4[3] = 0.0f;
            return 1;
        }
    }
    return 0;
}

CC_WASM_EXPORT int32_t cc_wasm_get_entity_pose(
    uint32_t id_lo,
    uint32_t id_hi,
    double now_ms,
    float* out_pose_7
) {
    if (!g_core.initialized || out_pose_7 == nullptr) return 0;
    const uint64_t id = static_cast<uint64_t>(id_lo) | (static_cast<uint64_t>(id_hi) << 32U);
    const int32_t dense = find_near_dense_by_id(id);
    if (dense < 0) return 0;

    const NearEntityData& ent = g_core.near_ents[static_cast<uint32_t>(dense)];
    float phase = 0.0f;
    interpolate_entity_pose(
        ent, now_ms,
        out_pose_7[0], out_pose_7[1], out_pose_7[2],
        out_pose_7[3], out_pose_7[4], out_pose_7[5],
        phase
    );
    out_pose_7[6] = ent.bounding_radius;
    return 1;
}

} // extern "C"
