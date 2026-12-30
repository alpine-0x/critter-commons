#pragma once

#include "cc/acoustics.hpp"
#include "cc/brain.hpp"
#include "cc/config.hpp"
#include "cc/entity_pool.hpp"
#include "cc/field_grid.hpp"
#include "cc/genetics.hpp"
#include "cc/micro_fauna.hpp"
#include "cc/morphology.hpp"
#include "cc/spatial_hash.hpp"
#include "cc/thread_pool.hpp"
#include "cc/types.hpp"
#include "cc/world_effects.hpp"
#include "cc/world_objects.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

struct SimStats {
    uint64_t tick = 0;
    uint32_t alive_entities = 0;
    uint32_t total_cells = 0;
    uint32_t dormant_entities = 0;
    uint32_t spore_entities = 0;
    uint32_t latched_entities = 0;
    uint32_t extant_species = 0;
    uint32_t total_species = 0;
    uint32_t extinct_species = 0;
    uint32_t max_generation = 0;
    uint64_t total_spawns = 0;
    uint64_t total_deaths = 0;
    uint64_t total_spores_launched = 0;
    uint64_t total_asexual_births = 0;
    uint64_t total_sexual_births = 0;
    uint64_t total_abiogenesis_spawns = 0;
    uint64_t total_mutations = 0;
    uint64_t total_cells_grown = 0;
    uint64_t total_cells_severed = 0;
    double dissolved_nutrient = 0.0;
    double plant_biomass = 0.0;
    double detritus = 0.0;
    double entity_biomass = 0.0;
    double total_matter = 0.0;
    double mean_energy = 0.0;
    double mean_genome_length = 0.0;
    double mean_mutation_rate = 0.0;
    double mean_diet = 0.0;
    double mean_toxin_resistance = 0.0;
    double mean_temp_preference = 0.0;
    double mean_mating_preference = 0.0;
    double mean_cells_per_entity = 0.0;
    uint32_t trophic_autotrophs = 0;
    uint32_t trophic_herbivores = 0;
    uint32_t trophic_omnivores = 0;
    uint32_t trophic_carnivores = 0;
    uint32_t trophic_parasites = 0;
    uint32_t trophic_scavengers = 0;
    uint32_t habitat_aquatic = 0;
    uint32_t habitat_amphibious = 0;
    uint32_t habitat_terrestrial = 0;
    uint32_t habitat_aerial = 0;
    uint32_t micro_fauna_count = 0;
    uint32_t micro_insects = 0;
    uint32_t micro_beetles = 0;
    uint32_t micro_plankton = 0;
    double micro_fauna_biomass = 0.0;
    uint32_t world_objects_count = 0;
    uint32_t carcass_count = 0;
    uint32_t egg_count = 0;
    uint32_t food_cache_count = 0;
    double world_objects_biomass = 0.0;
    uint64_t total_eggs_laid = 0;
    uint64_t total_eggs_hatched = 0;
    uint64_t total_eggs_eaten = 0;
    uint64_t total_carcasses_spawned = 0;
    float effective_sea_level_z = 0.0f;
    double mean_oxygen = 0.0;
    double mean_hydration = 0.0;
    double mean_aquatic_terrestrial = 0.0;
    float global_sunlight = 0.0f;
    float global_temp_offset = 0.0f;
    float day_phase = 0.0f;
    float season_phase = 0.0f;
    WeatherKind current_weather_kind = WeatherKind::Clear;
    float mean_wind_speed = 0.0f;
    std::array<uint32_t, kCellTypeCount> cell_type_counts{};

    // Socialization telemetry
    uint32_t active_groups = 0;
    uint32_t grouped_entities = 0;
    uint32_t alpha_entities = 0;
    uint32_t bonded_juveniles = 0;
    uint32_t sex_hermaphrodite = 0;
    uint32_t sex_male = 0;
    uint32_t sex_female = 0;
    uint64_t total_dominance_contests = 0;
    uint64_t total_pack_kills = 0;
    uint64_t total_parental_feeds = 0;
    double mean_sociability = 0.0;
    double mean_dominance_drive = 0.0;
    double mean_parental_care = 0.0;
    double mean_pack_coordination = 0.0;
    double mean_sexual_dimorphism = 0.0;

    // Cognition, courtship, cultural learning & symbiosis telemetry (Milestone D)
    double mean_brain_plasticity_delta = 0.0;
    uint32_t active_acoustic_events = 0;
    uint32_t active_world_effects = 0;
    uint64_t total_courtship_matings = 0;
    uint64_t total_symbiotic_cleanings = 0;
    uint64_t total_cultural_imitations = 0;
    double mean_mate_selectivity = 0.0;
    double mean_courtship_score = 0.0;
};

struct LiveClimateUpdate {
    bool has_base_temperature = false;
    float base_temperature = 20.0f;
    bool has_temp_season_amp = false;
    float temp_season_amp = 8.0f;
    bool has_temp_day_amp = false;
    float temp_day_amp = 3.0f;
    bool has_plant_growth_rate = false;
    float plant_growth_rate = 0.08f;
    bool has_current_strength = false;
    float current_strength = 18.0f;
    bool has_mutation_rate_scale = false;
    float mutation_rate_scale = 1.0f;
    bool has_abiogenesis_floor = false;
    uint32_t abiogenesis_floor = 0;
    bool has_enable_ecology = false;
    bool enable_ecology = true;
    bool has_enable_reproduction = false;
    bool enable_reproduction = true;
    bool has_enable_social = false;
    bool enable_social = true;
    bool has_enable_weather = false;
    bool enable_weather = true;
    bool has_weather_mode = false;
    WeatherMode weather_mode = WeatherMode::Dynamic;
    bool has_weather_intensity = false;
    float weather_intensity = 1.0f;
};

struct CellContact {
    uint32_t other_dense = 0;
    uint8_t cell_a = 0;
    uint8_t cell_b = 0;
    float nx = 0.0f;
    float ny = 0.0f;
    float nz = 0.0f;
    float penetration = 0.0f;
    float rel_ax = 0.0f;
    float rel_ay = 0.0f;
    float rel_az = 0.0f;
    float rel_bx = 0.0f;
    float rel_by = 0.0f;
    float rel_bz = 0.0f;
};

enum class BirthKind : uint8_t {
    Spore = 0,
    Asexual = 1,
    Sexual = 2,
};

struct PendingBirth {
    EntitySpawnDesc desc{};
    uint32_t parent_species_id = 0;
    BirthKind kind = BirthKind::Asexual;
    uint32_t mutation_events = 0;
    bool lay_as_egg = false;
    bool from_egg = false;
    bool is_courtship_mating = false;
};

// Deterministic multi-threaded simulation core using a two-phase step:
//   Phase 1 (Parallel Read/Compute): 3D field sensing, Eye directional vision with ridge/rock LOS,
//            3D capsule-vs-capsule segment narrowphase contact detection, Plastic CTRNN brain
//            execution, CPG forward kinematics, articulated limb-impulse ground contact & hydrodynamics.
//   Phase 2 (Ordered Commit): pairwise 3D rigid-body impulses, sexual crossover mating, segment combat
//            (Spike/Mouth/Venom/Grip), segment severing & disconnection pruning, Grip latches,
//            terrain/rock/wall collision resolution, respiration/hydration/dormancy/toxins/photosynthesis/
//            grazing/scavenging/pheromones/growth/asexual budding/spores, death sweep, phylogeny speciation
//            commit & soft abiogenesis floor.
class Simulation {
public:
    static constexpr uint32_t kMaxContactsPerEntity = 8;
    static constexpr uint32_t kMaxContactsPerPair = 2;
    static constexpr uint32_t kMaxContactTileDim = 256;
    static constexpr uint32_t kMaxContactTiles = kMaxContactTileDim * kMaxContactTileDim;

    explicit Simulation(const WorldConfig& config);

    // Advances the simulation by one fixed timestep (config.dt).
    void step();

    // Advances the simulation by `steps` fixed timesteps.
    void step_n(uint64_t steps);

    // Spawns an entity directly into the pool (caller should invoke between steps).
    // Automatically resolves position according to topology and registers its species in phylogeny.
    EntityHandle spawn_entity(EntitySpawnDesc desc);

    // Extracts the full Genome (blueprint + traits + Plastic CTRNN brain) of a living entity.
    [[nodiscard]] Genome extract_genome(uint32_t dense_idx) const noexcept;

    // Non-mutating debug evaluation of entity `dense_idx`'s Plastic CTRNN brain for live inspection.
    bool evaluate_entity_brain_debug(uint32_t dense_idx, BrainDebugState& out) const noexcept;

    // Optional UI hint promoting the currently inspected entity to full 60 Hz Tier-0 Sim-LOD.
    void set_inspected_entity_id(uint64_t entity_id) noexcept { inspected_entity_id_ = entity_id; }
    [[nodiscard]] uint64_t inspected_entity_id() const noexcept { return inspected_entity_id_; }

    // Interactive inspection & God-mode sandbox helpers (caller invokes between steps).
    [[nodiscard]] uint32_t find_dense_by_id(uint64_t entity_id) const noexcept;
    [[nodiscard]] uint32_t pick_entity_at(float wx, float wy, float max_dist) const noexcept;
    [[nodiscard]] uint32_t pick_entity_at_3d(float wx, float wy, float wz, float max_dist) const noexcept;
    [[nodiscard]] uint32_t pick_entity_ray(Vec3 ray_origin, Vec3 ray_dir, float max_dist) const noexcept;
    [[nodiscard]] uint32_t find_species_member(uint32_t species_id) const noexcept;
    void apply_live_climate(const LiveClimateUpdate& upd);
    uint32_t apply_terrain_sculpt_brush(float wx, float wy, float radius, float delta_height);
    uint32_t apply_rock_brush(float wx, float wy, float radius, bool add_rock);
    uint32_t cull_in_radius(float wx, float wy, float radius);
    uint32_t cull_fraction(float fraction, uint64_t seed_salt = 0);
    bool kill_entity_by_id(uint64_t entity_id);
    uint32_t mutate_in_radius(float wx, float wy, float radius, float intensity, uint64_t seed_salt = 0);
    bool mutate_entity_by_id(uint64_t entity_id, float intensity, uint64_t seed_salt = 0);
    EntityHandle spawn_archetype_at(uint32_t archetype_idx, float wx, float wy, uint64_t seed_salt = 0);
    EntityHandle spawn_genome_at(
        const Genome& genome,
        float wx,
        float wy,
        uint32_t preferred_species_id = 0,
        uint32_t generation = 0
    );

    [[nodiscard]] const WorldConfig& config() const noexcept { return config_; }
    [[nodiscard]] uint64_t tick() const noexcept { return tick_; }
    [[nodiscard]] uint32_t thread_count() const noexcept { return thread_pool_.thread_count(); }
    [[nodiscard]] ThreadPool& thread_pool() const noexcept { return thread_pool_; }

    [[nodiscard]] const EntityPool& entities() const noexcept { return pool_; }
    [[nodiscard]] EntityPool& entities_mut() noexcept { return pool_; }
    [[nodiscard]] const FieldGrid& fields() const noexcept { return fields_; }
    [[nodiscard]] FieldGrid& fields_mut() noexcept { return fields_; }
    [[nodiscard]] const MicroFaunaPool& micro_fauna() const noexcept { return micro_pool_; }
    [[nodiscard]] MicroFaunaPool& micro_fauna_mut() noexcept { return micro_pool_; }
    [[nodiscard]] const AcousticField& acoustics() const noexcept { return acoustics_; }
    [[nodiscard]] AcousticField& acoustics_mut() noexcept { return acoustics_; }
    [[nodiscard]] const WorldEffectPool& world_effects() const noexcept { return world_effects_; }
    [[nodiscard]] WorldEffectPool& world_effects_mut() noexcept { return world_effects_; }
    [[nodiscard]] const WorldObjectPool& world_objects() const noexcept { return world_objects_; }
    [[nodiscard]] WorldObjectPool& world_objects_mut() noexcept { return world_objects_; }
    [[nodiscard]] const SpatialHashGrid& spatial_hash() const noexcept { return spatial_hash_; }
    [[nodiscard]] const PhylogenyTracker& phylogeny() const noexcept { return phylogeny_; }

    [[nodiscard]] SimStats compute_stats() const noexcept;
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
    friend struct WorldPersistenceAccess;
    struct UninitializedTag {};
    Simulation(const WorldConfig& config, UninitializedTag);

    void init_scratch_buffers();
    void spawn_initial_population();
    void sync_entity_poses(uint32_t dense_idx) noexcept;
    void apply_mutated_genome(uint32_t dense_idx, const Genome& g) noexcept;
    [[nodiscard]] float compute_forward_slope(
        float px,
        float py,
        float pz,
        float core_rz,
        float cos_a,
        float sin_a,
        float look_ahead,
        uint8_t touched_rock
    ) const noexcept;
    struct SocialSenseSample {
        float social_ang = 0.0f;
        float social_dist = 1.0f;
        float kin_density = 0.0f;
        float dom_diff = 0.0f;
        float pack_target_ang = 0.0f;
        float group_alarm = 0.0f;
        Vec2 herd_align_dir{0.0f, 0.0f};
    };

    [[nodiscard]] SocialSenseSample compute_entity_social_sensors(uint32_t dense_idx) const noexcept;
    [[nodiscard]] MultiVisionReading compute_entity_vision(
        uint32_t dense_idx,
        Vec3 root_pos,
        Quat root_orient,
        float sensed_kin_density
    ) const noexcept;
    [[nodiscard]] std::array<float, kBrainSensorCount> build_sensor_inputs(
        uint32_t dense_idx,
        float cos_a,
        float sin_a
    ) const noexcept;
    [[nodiscard]] BrainDriveContext build_drive_context(
        uint32_t dense_idx,
        const std::array<float, kBrainSensorCount>& sensors
    ) const noexcept;
    void phase1_parallel_compute();
    void phase2_ordered_commit();
    void phase2_fast_parallel_commit();
    void commit_world_effects_and_triggers(float dt, float sea_z) noexcept;
    void commit_world_objects_and_carrying(float dt, float sea_z, uint32_t active_entity_count) noexcept;
    void commit_pending_birth(PendingBirth& pb) noexcept;
    void release_carried_object(uint32_t entity_dense) noexcept;
    void spawn_carcass_or_detritus(
        float px,
        float py,
        float pz,
        float bio,
        float r,
        float g,
        float b,
        uint32_t species_id,
        bool allow_carcass
    ) noexcept;
    void resolve_contact_pair_fast(
        uint32_t i,
        const CellContact* slots,
        uint32_t k,
        uint32_t group_end,
        uint32_t count,
        uint32_t worker_slot,
        std::atomic<uint32_t>& reserved_pop,
        uint64_t& local_contests,
        uint64_t& local_cleanings
    ) noexcept;
    void apply_cell_combat_fast(
        uint32_t attacker,
        uint8_t att_cell,
        uint32_t defender,
        uint8_t def_cell,
        float nx_att_to_def,
        float ny_att_to_def,
        float nz_att_to_def,
        float closing_speed,
        float dt
    ) noexcept;
    void run_abiogenesis_floor();

    [[nodiscard]] float compute_entity_dominance(uint32_t dense_idx) const noexcept;
    [[nodiscard]] float compute_suitor_courtship_score(uint32_t chooser, uint32_t suitor) const noexcept;
    [[nodiscard]] bool evaluate_mate_choice(uint32_t i, uint32_t j, bool& out_is_courtship) const noexcept;
    bool try_symbiotic_cleaning(uint32_t cleaner, uint32_t host, float dt) noexcept;
    void update_entity_courtship_scores(uint32_t i, float dt, bool active) noexcept;
    void apply_juvenile_social_learning(uint32_t child, uint32_t count, float dt) noexcept;
    [[nodiscard]] VisionSocialRelation classify_social_relation(uint32_t observer, uint32_t target) const noexcept;
    bool try_dominance_spar(
        uint32_t a,
        uint32_t b,
        float nx_a_to_b,
        float ny_a_to_b,
        float nz_a_to_b,
        float closing_speed
    ) noexcept;
    void update_social_groups() noexcept;

    void apply_cell_combat(
        uint32_t attacker,
        uint8_t att_cell,
        uint32_t defender,
        uint8_t def_cell,
        float nx_att_to_def,
        float ny_att_to_def,
        float nz_att_to_def,
        float closing_speed,
        float dt
    ) noexcept;

    WorldConfig config_;
    mutable ThreadPool thread_pool_;
    EntityPool pool_;
    SpatialHashGrid spatial_hash_;
    FieldGrid fields_;
    MicroFaunaPool micro_pool_;
    AcousticField acoustics_;
    WorldEffectPool world_effects_;
    WorldObjectPool world_objects_;
    PhylogenyTracker phylogeny_;

    enum class OrganTriggerKind : uint8_t {
        VocalSac = 0,
        BioLauncher = 1,
        Electrogen = 2,
    };

    struct PendingEffectTrigger {
        OrganTriggerKind kind = OrganTriggerKind::VocalSac;
        uint32_t entity_dense = 0;
        uint8_t param = 0;
        uint8_t underwater = 0;
        Vec3 origin{};
        Vec3 dir{1.0f, 0.0f, 0.0f};
    };

    struct EggRaidAlert {
        EntityHandle parent = kInvalidHandle;
        EntityHandle raider = kInvalidHandle;
    };

    std::array<MicroLure, 64> crest_lures_{};
    uint32_t crest_lure_count_ = 0U;
    std::vector<PendingEffectTrigger> pending_effect_triggers_;
    std::vector<std::vector<PendingEffectTrigger>> tls_effect_triggers_;
    std::vector<std::vector<EggRaidAlert>> tls_egg_raid_alerts_;

    // Pre-allocated Phase 1 -> Phase 2 scratch buffers (zero per-tick heap allocations).
    std::vector<CellContact> contacts_;
    std::vector<uint32_t> contact_counts_;
    std::vector<uint8_t> body_dirty_;
    std::vector<uint8_t> mated_this_tick_;
    std::vector<float> sep_dx_;
    std::vector<float> sep_dy_;
    std::vector<float> sep_dz_;
    std::vector<float> next_gait_phase_;
    std::vector<uint16_t> cell_occupancy_;
    std::vector<PendingBirth> pending_births_;
    std::vector<uint32_t> social_id_order_;
    std::vector<uint32_t> social_group_ids_;
    std::vector<uint32_t> social_group_sizes_;
    std::vector<uint32_t> social_group_alpha_dense_;
    std::vector<float> social_group_alpha_dom_;
    std::vector<float> social_group_dim_sum_;
    std::vector<uint8_t> social_group_has_male_;
    std::vector<uint8_t> sparred_this_tick_;
    std::vector<uint8_t> pack_hit_this_tick_;

    // Unlocked FastParallel Phase-2 pre-allocated tile, TLS birth, and mailbox buffers.
    std::vector<std::vector<PendingBirth>> tls_pending_births_;
    std::vector<uint32_t> contact_tile_heads_;
    std::vector<uint32_t> contact_entity_next_;
    std::array<std::vector<uint32_t>, 4> active_tiles_by_color_{};
    std::vector<uint32_t> alert_attacker_dense_;
    std::vector<uint32_t> active_host_latches_;
    std::vector<uint32_t> active_juveniles_;
    std::vector<uint8_t> social_near_my_group_;
    std::vector<uint32_t> social_best_join_gid_;
    std::vector<uint32_t> social_best_solo_;
    uint64_t inspected_entity_id_ = 0;

    uint64_t tick_ = 0;
    uint64_t total_spawns_ = 0;
    uint64_t total_deaths_ = 0;
    uint64_t total_spores_launched_ = 0;
    uint64_t total_asexual_births_ = 0;
    uint64_t total_sexual_births_ = 0;
    uint64_t total_abiogenesis_spawns_ = 0;
    uint64_t total_mutations_ = 0;
    uint64_t total_cells_grown_ = 0;
    uint64_t total_cells_severed_ = 0;
    uint32_t next_group_id_ = 1;
    uint64_t total_dominance_contests_ = 0;
    uint64_t total_pack_kills_ = 0;
    uint64_t total_parental_feeds_ = 0;
    uint64_t total_eggs_laid_ = 0;
    uint64_t total_eggs_hatched_ = 0;
    uint64_t total_eggs_eaten_ = 0;
    uint64_t total_carcasses_spawned_ = 0;
    uint64_t total_courtship_matings_ = 0;
    uint64_t total_symbiotic_cleanings_ = 0;
    uint64_t total_cultural_imitations_ = 0;
};

} // namespace cc
