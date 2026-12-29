#pragma once

#include "cc/config.hpp"
#include "cc/types.hpp"

#include <cstdint>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

constexpr uint32_t kMaxWorldEffects = 512U;
constexpr uint32_t kWorldEffectVisualReserve = 64U; // Keep headroom for gameplay projectiles/ink/webs

enum class WorldEffectKind : uint8_t {
    SilkProjectile = 0, // Sticky web bolt -> slows (drag x4) & briefly tethers target
    WebAnchor = 1,      // Persistent silk snare tether linking webbed entity to anchor point
    InkCloud = 2,       // Expanding dark translucent cloud blocking Eye LOS rays (~4s)
    VenomGlobule = 3,   // Short-range toxic spit globule applying toxin_load on contact
    ElectricPulse = 4,  // Bio-electric stun arc / shockwave (2x range underwater)
    AcousticRing = 5,   // Visual expanding acoustic ring cue emitted by VocalSac
    Count = 6
};

constexpr uint32_t kWorldEffectKindCount = static_cast<uint32_t>(WorldEffectKind::Count);

constexpr uint8_t kWorldEffectFlagUnderwater = 1U << 0;
constexpr uint8_t kWorldEffectFlagHasEndpoint = 1U << 1;

struct WorldEffectDesc {
    WorldEffectKind kind = WorldEffectKind::InkCloud;
    uint64_t source_id = 0;
    uint32_t source_species = 0;
    EntityHandle target_handle = kInvalidHandle;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float vx = 0.0f; // Velocity for projectiles, OR endpoint bx/by/bz for WebAnchor/ElectricPulse
    float vy = 0.0f;
    float vz = 0.0f;
    float radius = 2.0f;
    float max_radius = 2.0f;
    float color_r = 0.5f;
    float color_g = 0.5f;
    float color_b = 0.5f;
    float payload = 0.0f;
    uint16_t max_age_ticks = 60;
    uint8_t flags = 0;
};

// Zero-allocation, deterministic SoA pool for transient non-matter biological effects:
// Silk projectiles, web tethers, LOS-blocking ink clouds, spit venom globules,
// bio-electric stun pulses, and expanding vocal rings.
class WorldEffectPool {
public:
    WorldEffectPool() = default;

    void init(uint32_t capacity = kMaxWorldEffects);
    void clear() noexcept;

    // Appends an effect into the pre-allocated SoA pool (returns false if capacity exhausted).
    bool spawn(const WorldEffectDesc& desc) noexcept;

    // O(1) swap-and-pop removal of dense index `idx`.
    void despawn_dense(uint32_t idx) noexcept;

    // Rebuilds compact index list of active InkClouds for O(1) early-out LOS checks in Phase 1A.
    void rebuild_ink_index() noexcept;

    // Parallel-safe read-only 3D ray-vs-InkCloud earliest entry distance in [0, dist_lim]
    // (returns dist_lim + 1.0f if unblocked).
    [[nodiscard]] float ray_ink_hit_distance(
        Vec3 origin,
        Vec3 dir,
        float dist_lim,
        const WorldConfig& config
    ) const noexcept;

    // Parallel-safe read-only 3D segment-vs-InkCloud sphere occlusion test for Eye vision rays.
    [[nodiscard]] bool ray_blocked_by_ink(
        Vec3 origin,
        Vec3 dir,
        float dist_lim,
        const WorldConfig& config
    ) const noexcept;

    [[nodiscard]] uint32_t count() const noexcept { return count_; }
    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] uint32_t ink_count() const noexcept { return ink_count_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0U; }

    void hash_state(StateHasher& hasher) const noexcept;

    // Public dense SoA arrays (valid indices: [0, count())).
    std::vector<uint8_t> kind;
    std::vector<uint64_t> source_id;
    std::vector<uint32_t> source_species;
    std::vector<EntityHandle> target_handle;
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> z;
    std::vector<float> vx;
    std::vector<float> vy;
    std::vector<float> vz;
    std::vector<float> radius;
    std::vector<float> max_radius;
    std::vector<float> color_r;
    std::vector<float> color_g;
    std::vector<float> color_b;
    std::vector<float> payload;
    std::vector<uint16_t> age_ticks;
    std::vector<uint16_t> max_age_ticks;
    std::vector<uint8_t> flags;

private:
    friend struct WorldPersistenceAccess;

    void copy_dense_entry(uint32_t dst, uint32_t src) noexcept;

    uint32_t capacity_ = 0;
    uint32_t count_ = 0;
    uint32_t ink_count_ = 0;
    std::vector<uint32_t> ink_indices_;
};

} // namespace cc
