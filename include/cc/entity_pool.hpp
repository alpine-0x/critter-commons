#pragma once

#include "cc/brain.hpp"
#include "cc/morphology.hpp"
#include "cc/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

constexpr uint8_t kEntityFlagAlive = 1U << 0;
constexpr uint8_t kEntityFlagDormant = 1U << 1;
constexpr uint8_t kEntityFlagPendingDeath = 1U << 2;
constexpr uint8_t kEntityFlagSpore = 1U << 3;
constexpr uint8_t kEntityFlagManualControl = 1U << 4;

enum class SimLodTier : uint8_t {
    Active60Hz = 0,
    Cruise30Hz = 1,
    DormantOrSpore = 2,
};

static_assert(kOrganTypeCount <= 24, "EntityPool::organ_mask packs OrganType bits 0..23 and Eye count in bits 24..27");

struct EntitySpawnDesc {
    // 3D position, orientation & kinematics
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float yaw = 0.0f;
    float pitch = 0.0f;
    float roll = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float vz = 0.0f;
    float omega_yaw = 0.0f;
    float omega_pitch = 0.0f;
    float omega_roll = 0.0f;
    float gait_phase = 0.0f;

    // Rigid-body & vital defaults (used directly when use_blueprint == false)
    float radius = 6.0f;
    float mass = 1.0f;
    float inertia = 18.0f;
    float drag = 1.4f;
    float energy = 10.0f;
    float max_energy = 25.0f;
    float hp = 10.0f;
    float max_hp = 10.0f;
    float biomass = 1.0f;
    float oxygen = 1.0f;
    float hydration = 1.0f;
    float color_r = 0.3f;
    float color_g = 0.8f;
    float color_b = 0.4f;
    uint32_t species_id = 1;
    uint8_t flags = kEntityFlagAlive;

    // 3D segment-tree morphology & physiology options.
    // When use_blueprint == false, spawns a 1-segment Core using the explicit mass/inertia/radius/hp/energy above.
    bool use_blueprint = false;
    BodyBlueprint blueprint{};
    uint32_t initial_grown_segments = 0; // 0 = grow entire blueprint; 1 = 1-segment zygote; N = first N segments
    float drag_scale = 1.4f;
    PhysiologyTraits traits{};
    bool use_traits_color = false;
    uint64_t parent_id = 0;
    float initial_energy_ratio = -1.0f; // >= 0 overrides energy = max_energy * ratio when use_blueprint == true

    // Plastic CTRNN brain & lineage options.
    bool use_brain = false;
    BrainGenome brain{};
    uint32_t generation = 0;

    // Social identity & family options.
    BiologicalSex sex = BiologicalSex::Hermaphrodite;
    uint32_t group_id = 0;
    uint32_t family_id = 0;
    SocialRole social_role = SocialRole::Solitary;
    EntityHandle family_parent = kInvalidHandle;
};

// Pre-allocated Structure-of-Arrays (SoA) entity pool with generational handles.
// Guaranteed zero heap allocations during spawn, despawn, and simulation ticks after init().
class EntityPool {
public:
    EntityPool() = default;
    explicit EntityPool(uint32_t capacity);

    void init(uint32_t capacity);
    void clear() noexcept;

    [[nodiscard]] EntityHandle spawn(const EntitySpawnDesc& desc) noexcept;
    bool despawn(EntityHandle handle) noexcept;
    bool despawn_dense(uint32_t dense_idx) noexcept;

    [[nodiscard]] bool is_alive(EntityHandle handle) const noexcept;
    [[nodiscard]] uint32_t resolve_dense(EntityHandle handle) const noexcept;
    [[nodiscard]] EntityHandle handle_at(uint32_t dense_idx) const noexcept;
    [[nodiscard]] uint32_t slot_at(uint32_t dense_idx) const noexcept {
        return (dense_idx < count_) ? dense_to_slot_[dense_idx] : EntityHandle::kInvalidSlot;
    }
    [[nodiscard]] uint32_t find_dense_by_id(uint64_t entity_id) const noexcept;

    // Synchronizes rigid-body & vital SoA scalars (mass, inv_mass, inertia, inv_inertia, inv_inertia_3d,
    // drag, radius, max_energy, max_hp, hp, organ_mask, core_rz_cached) from body[dense_idx].
    void sync_body_scalars(uint32_t dense_idx) noexcept;
    void sync_trait_scalars(uint32_t dense_idx) noexcept;
    void rebuild_derived_caches() noexcept;

    [[nodiscard]] static constexpr uint32_t pack_organ_mask(
        const std::array<uint8_t, kOrganTypeCount>& counts
    ) noexcept {
        uint32_t mask = 0U;
        for (uint32_t t = 0; t < kOrganTypeCount; ++t) {
            if (counts[t] > 0U) {
                mask |= (1U << t);
            }
        }
        const uint32_t eyes = counts[static_cast<uint8_t>(OrganType::Eye)] < 15U
            ? counts[static_cast<uint8_t>(OrganType::Eye)]
            : 15U;
        return mask | (eyes << 24U);
    }

    [[nodiscard]] static constexpr bool mask_has_organ(uint32_t mask, OrganType type) noexcept {
        return (mask & (1U << static_cast<uint8_t>(type))) != 0U;
    }

    [[nodiscard]] static constexpr uint8_t mask_eye_count(uint32_t mask) noexcept {
        return static_cast<uint8_t>((mask >> 24U) & 0xFU);
    }

    [[nodiscard]] uint32_t count() const noexcept { return count_; }
    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }
    [[nodiscard]] bool full() const noexcept { return count_ >= capacity_; }
    [[nodiscard]] uint64_t next_id() const noexcept { return next_id_; }

    // Dense SoA arrays (valid indices: [0, count())).
    // Identity & lifecycle
    std::vector<uint64_t> id;
    std::vector<uint64_t> parent_id;
    std::vector<uint32_t> species_id;
    std::vector<uint32_t> generation;
    std::vector<uint32_t> age_ticks;
    std::vector<uint32_t> spore_cooldown;
    std::vector<uint32_t> repro_cooldown;
    std::vector<uint8_t> flags;

    // 3D rigid-body kinematics & dynamics
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> z;
    std::vector<float> yaw;
    std::vector<float> pitch;
    std::vector<float> roll;
    std::vector<float> vx;
    std::vector<float> vy;
    std::vector<float> vz;
    std::vector<float> omega_yaw;
    std::vector<float> omega_pitch;
    std::vector<float> omega_roll;
    std::vector<float> gait_phase;
    std::vector<float> radius;
    std::vector<float> mass;
    std::vector<float> inv_mass;
    std::vector<float> inertia;
    std::vector<float> inv_inertia;
    std::vector<Vec3> inv_inertia_3d;
    std::vector<float> drag;

    // Vitals, habitat physiology, coloration & toxins
    std::vector<float> energy;
    std::vector<float> max_energy;
    std::vector<float> hp;
    std::vector<float> max_hp;
    std::vector<float> biomass;
    std::vector<float> toxin_load;
    std::vector<float> oxygen;
    std::vector<float> hydration;
    std::vector<float> limb_contact_frac;
    std::vector<float> color_r;
    std::vector<float> color_g;
    std::vector<float> color_b;

    // Hot cached phenotype & adaptive Sim-LOD SoA scalars (avoid touching 1 KB structs in broadphase/vision/Cruise)
    std::vector<uint32_t> organ_mask;
    std::vector<uint8_t> sim_lod_tier;
    std::vector<uint8_t> pattern_byte_cached;
    std::vector<float> display_cached;
    std::vector<float> glow_cached;
    std::vector<float> core_rz_cached;
    std::vector<float> diet_cached;
    std::vector<float> sociability_cached;
    std::vector<float> dom_drive_cached;
    std::vector<float> pack_coord_cached;
    std::vector<Vec3> cached_prop_force_local;
    std::vector<Vec3> cached_prop_torque_local;
    std::vector<float> cached_prop_burn;

    // Milestone B organ status & cooldown state
    std::vector<uint16_t> stun_ticks;
    std::vector<uint16_t> web_ticks;
    std::vector<float> web_anchor_x;
    std::vector<float> web_anchor_y;
    std::vector<float> web_anchor_z;
    std::vector<uint16_t> vocal_cooldown;
    std::vector<uint16_t> launch_cooldown;
    std::vector<uint16_t> shock_cooldown;

    // 3D articulated morphology, physiology traits, Plastic CTRNN brain, actuators & latch state
    std::vector<BodyBlueprint> blueprint;
    std::vector<BodyState> body;
    std::vector<PhysiologyTraits> traits;
    std::vector<BrainGenome> brain;
    std::vector<BrainRuntimeState> brain_state;
    std::vector<ActuatorState> actuators;
    std::vector<MultiVisionReading> vision;
    std::vector<LatchType> latch_type;
    std::vector<EntityHandle> latch_target;
    std::vector<WorldObjectHandle> carried_object_handle;
    std::vector<uint8_t> latch_local_cell;
    std::vector<uint8_t> latch_host_cell;
    std::vector<float> latch_anchor_x;
    std::vector<float> latch_anchor_y;
    std::vector<float> latch_anchor_z;

    // Persistent social identity, hierarchy & family state
    std::vector<BiologicalSex> sex;
    std::vector<uint32_t> group_id;
    std::vector<uint32_t> family_id;
    std::vector<SocialRole> social_role;
    std::vector<float> dominance_score;
    std::vector<float> dominance_elo;
    std::vector<uint32_t> dominance_wins;
    std::vector<uint32_t> dominance_cooldown;
    std::vector<EntityHandle> group_alpha;
    std::vector<EntityHandle> family_parent;
    std::vector<EntityHandle> pack_target;
    std::vector<uint32_t> pack_target_timer;
    std::vector<float> alarm_level;
    std::vector<uint16_t> isolation_ticks;
    std::vector<uint16_t> group_size_cached;
    std::vector<uint8_t> social_activity_flags;
    std::vector<EntityHandle> spar_partner;
    std::vector<float> courtship_display_score;
    std::vector<float> courtship_song_score;

    // Parallel Phase 1 scratch outputs (written only by entity i's worker, read in Phase 2)
    std::vector<float> force_x;
    std::vector<float> force_y;
    std::vector<float> force_z;
    std::vector<float> torque_yaw;
    std::vector<float> torque_pitch;
    std::vector<float> torque_roll;
    std::vector<float> muscle_energy_burn;
    std::vector<float> sensed_sunlight;
    std::vector<float> sensed_temperature;
    std::vector<float> sensed_nutrient;
    std::vector<float> sensed_plant;
    std::vector<float> sensed_detritus;
    std::vector<float> sensed_water_depth;
    std::vector<float> sensed_slope_fwd;
    std::vector<float> sensed_flow_x;
    std::vector<float> sensed_flow_y;
    std::vector<float> sensed_pheromone_0;
    std::vector<float> sensed_pheromone_1;
    std::vector<float> sensed_pheromone_2;
    std::vector<std::array<Vec2, 3>> sensed_pheromone_grad;
    std::vector<float> emit_pheromone_0;
    std::vector<float> emit_pheromone_1;
    std::vector<float> emit_pheromone_2;
    std::vector<float> nearest_dist_sq;
    std::vector<uint32_t> nearest_neighbor_dense;
    std::vector<uint32_t> neighbor_count;
    std::vector<uint8_t> touched_rock;
    std::vector<uint8_t> touched_entity;
    std::vector<float> sensed_social_ang;
    std::vector<float> sensed_social_dist;
    std::vector<float> sensed_kin_density;
    std::vector<float> sensed_dom_diff;
    std::vector<float> sensed_pack_target_ang;
    std::vector<float> sensed_group_alarm;
    std::vector<Vec2> sensed_herd_align_dir;
    std::vector<float> sensed_altitude;
    std::vector<float> sensed_updraft;
    std::vector<float> sensed_micro_dist;
    std::vector<float> sensed_micro_ang;
    std::vector<uint32_t> nearest_micro_idx;
    std::vector<float> sensed_sound_intensity;
    std::vector<float> sensed_sound_ang;
    std::vector<float> sensed_sound_pitch;
    std::vector<float> sensed_sound_is_kin;
    std::vector<float> sensed_shelter;

private:
    friend struct WorldPersistenceAccess;
    void copy_dense_entry(uint32_t dst, uint32_t src) noexcept;
    [[nodiscard]] uint32_t hash_entity_id(uint64_t entity_id) const noexcept;
    void id_hash_insert(uint64_t entity_id, uint32_t slot) noexcept;
    void id_hash_erase(uint64_t entity_id) noexcept;

    uint32_t capacity_ = 0;
    uint32_t count_ = 0;
    uint64_t next_id_ = 1;

    std::vector<uint32_t> dense_to_slot_;
    std::vector<uint32_t> slot_to_dense_;
    std::vector<uint32_t> slot_generation_;
    std::vector<uint32_t> free_slots_;
    uint32_t free_top_ = 0;

    // Zero-tombstone open-addressed hash table mapping entity_id -> EntityHandle::slot in O(1).
    uint32_t id_hash_mask_ = 0;
    std::vector<uint64_t> id_hash_keys_;
    std::vector<uint32_t> id_hash_slots_;
};

} // namespace cc
