#pragma once

#include "cc/types.hpp"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cc {

enum class DeterminismMode : uint8_t {
    FastParallel = 0,  // Unlocked parallel 4-color Phase 2A + atomic Phase 2D (default)
    StrictBitwise = 1, // Canonical dense-order Phase 2 commit (1..N thread bitwise identical)
};

struct WorldConfig {
    // Spatial dimensions
    float world_width = 4096.0f;
    float world_height = 4096.0f;
    uint32_t grid_width = 256;
    uint32_t grid_height = 256;
    float spatial_cell_size = 32.0f;
    Topology topology = Topology::Bounded;

    // Simulation execution & Tier-2 scaling controls
    uint64_t seed = 42;
    float dt = 1.0f / 60.0f;
    uint32_t num_threads = 0; // 0 = auto (hardware_concurrency)
    uint32_t max_entities = 65536;
    uint32_t initial_entities = 2000;
    DeterminismMode determinism_mode = DeterminismMode::FastParallel;
    uint32_t perception_stride_ticks = 4;    // Staggered 15 Hz unified vision/social/audio/micro scan
    uint32_t field_step_interval_ticks = 4;  // 15 Hz conservative FieldGrid transport & biology
    bool enable_sim_lod = true;              // Tier-2 activity-adaptive CTRNN & CPG limb sub-stepping
    uint32_t brain_cruise_stride_ticks = 2;  // 30 Hz exact-exponential CTRNN step when free-cruising
    uint32_t fk_cruise_stride_ticks = 2;     // 30 Hz cached body-frame CPG force evaluation when cruising

    // Terrain, 3D world & biome generation
    MapPreset map_preset = MapPreset::Continent;
    BiomeTarget biome_target = BiomeTarget::Diverse;
    StartOrigin start_origin = StartOrigin::MultiHabitat;
    bool enable_weather = true;
    WeatherMode weather_mode = WeatherMode::Dynamic;
    float weather_intensity = 1.0f;      // [0, 3] global multiplier on wind, precipitation & front vigor
    float sea_level = 0.42f;             // Normalized [0, 1] water surface level
    float terrain_height_scale = 160.0f; // World Z units at normalized elevation 1.0
    uint32_t erosion_droplets = 12000;   // Hydraulic erosion droplets at 128x128 reference scale
    float gravity = 95.0f;               // Downward acceleration on land (world units/s^2)
    float buoyancy_strength = 115.0f;    // Upward buoyancy acceleration scale underwater
    float water_drag = 1.6f;             // Hydrodynamic linear drag coefficient underwater
    float ground_friction = 4.5f;        // Terrestrial ground sliding friction coefficient
    float oxygen_drain_rate = 0.08f;     // Oxygen fraction/sec drained outside preferred respiratory medium
    float desiccation_rate = 0.04f;      // Hydration fraction/sec drained in hot/dry biomes
    float rock_threshold = 0.72f;        // Legacy normalized elevation rock barrier threshold
    float base_temperature = 20.0f;      // Celsius
    float temp_lat_gradient = 10.0f;     // Equator-to-pole gradient
    float temp_season_amp = 8.0f;        // Seasonal swing amplitude
    float temp_day_amp = 3.0f;           // Diurnal temperature swing
    uint64_t day_length_ticks = 1800;    // 30s at 60Hz
    uint64_t season_length_ticks = 14400; // 8 days per year

    // Nutrient, plant & detritus cycle
    float initial_dissolved_nutrient = 1.4f; // Per 16x16 reference cell area (auto-scaled by cell area)
    float initial_plant_biomass = 0.70f;     // Per 16x16 reference cell area (auto-scaled by cell area)
    float plant_carrying_capacity = 2.5f;
    float plant_growth_rate = 0.28f;         // Units/sec scaled by sunlight & nutrient
    float detritus_decay_rate = 0.05f;       // Fraction/sec decaying into dissolved nutrient
    float nutrient_diffusion = 0.12f;        // Conservative diffusion rate (clamped <= 0.2 per step)
    float nutrient_advection = 0.35f;        // Conservative flow advection coupling for dissolved nutrients
    float detritus_advection = 0.25f;        // Conservative flow advection coupling for drifting detritus

    // Current / flow field
    float current_strength = 18.0f;          // Max ambient current speed (world units/sec)
    float flow_drag = 0.8f;                  // Coupling of creatures to water current

    // 3-channel pheromone grid
    float pheromone_diffusion[3] = {0.10f, 0.14f, 0.08f};
    float pheromone_decay[3] = {0.06f, 0.12f, 0.04f}; // Fraction/sec

    // Entity baseline & Milestone 2 multi-cell physics / ecology parameters
    float entity_radius = 6.0f;
    float hex_cell_radius = 3.5f;            // Radius of each hex cell in multi-cell bodies
    float sensor_radius = 48.0f;
    float eye_vision_range = 96.0f;          // Max Eye ray/cone range at full contrast
    float eye_half_fov = 0.85f;              // Eye cone half-angle in radians (~49 deg)
    float max_speed = 90.0f;
    float max_omega = 7.0f;
    float linear_drag = 1.4f;
    float angular_drag = 3.0f;
    float restitution = 0.25f;               // Rigid-body collision bounciness [0, 1]
    float basal_energy_burn = 0.08f;         // Baseline metabolic rate scale (Energy/sec per Core equiv)
    float dormancy_upkeep_scale = 0.15f;     // Fraction of basal upkeep burned while dormant
    float temp_penalty_rate = 0.008f;        // Extra metabolic burn per degC beyond comfort band
    float graze_rate = 0.45f;                // Plant / detritus biomass ingested per second per Mouth
    float energy_per_plant = 15.0f;          // ATP energy extracted per unit plant biomass
    float energy_per_detritus = 14.0f;       // ATP energy extracted per unit meat/detritus biomass
    float photosynthesis_rate = 3.2f;        // ATP/sec per Photosynthesizer cell at full sunlight
    float muscle_thrust_force = 42.0f;       // Thrust force per Muscle cell at full drive
    float muscle_steer_torque = 200.0f;      // Steering torque per Muscle cell at full turn
    float muscle_energy_cost = 0.05f;        // Energy/sec per fully driven Muscle cell
    float spike_base_damage = 1.8f;          // Base Spike puncture damage per impact
    float spike_velocity_damage = 0.09f;     // Extra Spike damage per unit closing speed
    float mouth_bite_rate = 3.5f;            // HP damage/sec per biting Mouth cell
    float mouth_bite_energy_gain = 0.55f;    // ATP energy gained per HP bitten from prey (< cell_regen_energy_cost)
    float venom_base_dose = 4.5f;            // Toxin dose injected on Venom contact
    float toxin_hp_damage_rate = 0.35f;      // HP/sec lost per unit toxin load
    float toxin_energy_drain_rate = 0.20f;   // Energy/sec drained per unit toxin load
    float toxin_decay_rate = 0.35f;          // Natural toxin clearance rate (1/sec)
    float pheromone_emit_cost = 0.18f;       // Energy cost per unit pheromone emitted
    float color_mod_energy_cost = 0.08f;     // Energy/sec for active coloration / glow
    float parasite_siphon_rate = 1.8f;       // Energy/sec siphoned by Grip host latch
    float rock_anchor_drag = 18.0f;          // Extra holding drag when Grip is anchored to rock
    float cell_regen_rate = 1.2f;            // HP/sec regenerated per damaged cell
    float cell_regen_energy_cost = 1.10f;    // Energy spent per HP regenerated (> mouth_bite_energy_gain)
    float cell_growth_energy_cost = 4.5f;    // Energy spent to bud one new cell along blueprint
    float spore_launch_energy = 8.5f;        // Parent energy cost to launch a spore
    float spore_launch_speed = 18.0f;        // Initial drift impulse of launched spore
    uint32_t spore_cooldown_ticks = 360;     // Cooldown between spore launches
    uint32_t spore_min_drift_ticks = 60;     // Min drift ticks before spore can germinate
    uint32_t spore_max_drift_ticks = 480;    // Max drift ticks before forced germination
    bool enable_ecology = true;              // Grazing, photosynthesis, combat, growth, spores, death

    // Milestone 3 genetics, reproduction, speciation & abiogenesis parameters
    float mutation_rate_scale = 1.0f;        // Global multiplier on creature evolvable mutation_rate
    float sexual_energy_cost_scale = 0.65f;  // Per-parent energy multiplier for sexual mating (< 1.0 favors sex)
    float repro_min_energy = 9.0f;           // Minimum absolute energy required to reproduce
    float mating_distance_threshold = 0.35f; // Max genetic distance for two creatures to mate sexually
    float speciation_threshold = 0.28f;      // Genetic distance from species representative to branch a new clade
    uint32_t repro_cooldown_ticks = 240;     // Cooldown ticks between reproduction events
    uint32_t repro_min_age_ticks = 150;      // Minimum age ticks before reproduction
    uint32_t abiogenesis_floor = 0;          // 0 = disabled; >0 = spawn primordial seeds when alive < floor
    uint32_t abiogenesis_interval_ticks = 60;// Ticks between abiogenesis floor checks
    uint32_t abiogenesis_batch = 2;          // Max primordial seeds spawned per abiogenesis check
    bool enable_reproduction = true;         // Asexual budding & sexual crossover reproduction

    // Socialization: herds, pack hunting, alpha dominance & families
    bool enable_social = true;
    float social_radius = 120.0f;                 // Radius for herd/pack cohesion, alarm, and rally
    uint32_t max_group_size = 24;                 // Soft cap per herd/pack so mega-blobs split cleanly
    uint32_t social_update_interval_ticks = 10;   // Cadence of deterministic group/alpha maintenance
    float pack_flank_damage_bonus = 0.18f;        // Extra melee/bite damage per cooperating packmate
    float pack_flank_damage_cap = 0.60f;          // Max pack flanking multiplier bonus
    float dominance_spar_damage_scale = 0.20f;    // Non-lethal damage scale during ritualized sparring
    uint32_t dominance_cooldown_ticks = 360;      // Cooldown ticks between dominance contests
    float parental_feed_rate = 2.4f;              // Energy/sec transferred from parent to hungry juvenile
    float parental_biomass_feed_rate = 0.12f;     // Biomass/sec transferred (strictly conserved)
    uint32_t juvenile_bond_max_age_ticks = 900;   // Max age ticks before offspring becomes independent

    // Emergent 3D aerodynamics & lightweight micro-fauna swarm tier
    float aero_lift_scale = 1.0f;                 // Global gliding airfoil lift multiplier
    float aero_flap_scale = 1.0f;                 // Global flapping wing thrust/lift multiplier
    float aero_updraft_scale = 1.0f;              // Global thermal & ridge updraft velocity multiplier
    float wing_energy_cost = 0.045f;              // Energy/sec per reference Wing at full flapping drive
    bool enable_micro_fauna = true;               // Lightweight non-GP swarm tier (insects, beetles, zooplankton)
    uint32_t max_micro_fauna = 6144;              // Pre-allocated MicroFaunaPool capacity
    uint32_t initial_micro_fauna = 2400;          // Initial micro-fauna seeded across air/land/water
    float micro_eat_energy_scale = 22.0f;         // ATP energy gained per unit micro-fauna biomass eaten

    // Milestone C: Interactive world objects (carcasses, eggs, food caches), tides & shelter cover
    bool enable_world_objects = true;             // Interactive carcasses, eggs/nests & food caches
    uint32_t max_world_objects = 2048;            // Pre-allocated WorldObjectPool capacity
    float carcass_decay_rate = 0.045f;            // Fraction/sec carcass decays into detritus/nutrient
    uint32_t egg_incubation_ticks = 120;          // Base ticks for an egg to hatch at optimal warmth
    float tide_amplitude = 2.2f;                  // Intertidal sea-level oscillation amplitude (world Z)
    uint64_t tide_period_ticks = 3600;            // Ticks per full sinusoidal tidal cycle (60s at 60Hz)

    [[nodiscard]] std::optional<std::string> validate() const {
        auto is_pos = [](float v) noexcept { return std::isfinite(v) && v > 0.0f; };
        auto is_nonneg = [](float v) noexcept { return std::isfinite(v) && v >= 0.0f; };

        if (!is_pos(world_width) || world_width > 65536.0f) {
            return "world_width must be finite and in (0, 65536]";
        }
        if (!is_pos(world_height) || world_height > 65536.0f) {
            return "world_height must be finite and in (0, 65536]";
        }
        if (grid_width < 4 || grid_height < 4) {
            return "grid_width and grid_height must be >= 4";
        }
        if (static_cast<uint64_t>(grid_width) * static_cast<uint64_t>(grid_height) > 16777216ULL) {
            return "grid_width * grid_height must be <= 16777216";
        }
        if (!is_pos(spatial_cell_size)) {
            return "spatial_cell_size must be finite and > 0";
        }
        const double est_cols = std::ceil(static_cast<double>(world_width) / static_cast<double>(spatial_cell_size));
        const double est_rows = std::ceil(static_cast<double>(world_height) / static_cast<double>(spatial_cell_size));
        if (!(est_cols >= 1.0 && est_rows >= 1.0) || est_cols > 65536.0 || est_rows > 65536.0 ||
            (est_cols * est_rows) > 16777216.0) {
            return "spatial hash grid dimensions exceed safe limit (max 16777216 cells)";
        }
        if (!is_pos(dt)) {
            return "dt must be finite and > 0";
        }
        if (max_entities == 0) {
            return "max_entities must be > 0";
        }
        if (initial_entities > max_entities) {
            return "initial_entities cannot exceed max_entities";
        }
        if (static_cast<uint8_t>(determinism_mode) > static_cast<uint8_t>(DeterminismMode::StrictBitwise)) {
            return "determinism_mode must be a valid DeterminismMode";
        }
        if (perception_stride_ticks == 0 || perception_stride_ticks > 16U ||
            field_step_interval_ticks == 0 || field_step_interval_ticks > 16U ||
            brain_cruise_stride_ticks == 0 || brain_cruise_stride_ticks > 8U ||
            fk_cruise_stride_ticks == 0 || fk_cruise_stride_ticks > 8U) {
            return "multi-rate stride parameters must be in valid positive ranges";
        }
        if (static_cast<uint8_t>(map_preset) > static_cast<uint8_t>(MapPreset::Continent)) {
            return "map_preset must be a valid MapPreset";
        }
        if (static_cast<uint8_t>(biome_target) > static_cast<uint8_t>(BiomeTarget::Volcanic)) {
            return "biome_target must be a valid BiomeTarget";
        }
        if (static_cast<uint8_t>(start_origin) > static_cast<uint8_t>(StartOrigin::AquaticOrigin)) {
            return "start_origin must be a valid StartOrigin";
        }
        if (static_cast<uint8_t>(weather_mode) > static_cast<uint8_t>(WeatherMode::PinnedSnowStorm)) {
            return "weather_mode must be a valid WeatherMode";
        }
        if (!is_nonneg(weather_intensity) || weather_intensity > 3.0f) {
            return "weather_intensity must be finite and in [0, 3]";
        }
        if (!std::isfinite(sea_level) || sea_level < 0.0f || sea_level > 1.0f) {
            return "sea_level must be finite and in [0, 1]";
        }
        if (!is_pos(terrain_height_scale)) {
            return "terrain_height_scale must be finite and > 0";
        }
        if (erosion_droplets > 2000000U) {
            return "erosion_droplets exceeds safe limit (max 2000000)";
        }
        if (!is_nonneg(gravity) || !is_nonneg(buoyancy_strength) ||
            !is_nonneg(water_drag) || !is_nonneg(ground_friction) ||
            !is_nonneg(oxygen_drain_rate) || !is_nonneg(desiccation_rate)) {
            return "3D physics and habitat physiology parameters must be finite and >= 0";
        }
        if (!std::isfinite(rock_threshold) || !std::isfinite(base_temperature) ||
            !std::isfinite(temp_lat_gradient) || !std::isfinite(temp_season_amp) ||
            !std::isfinite(temp_day_amp)) {
            return "terrain and temperature parameters must be finite";
        }
        if (day_length_ticks == 0 || season_length_ticks == 0) {
            return "day_length_ticks and season_length_ticks must be > 0";
        }
        if (!is_nonneg(initial_dissolved_nutrient) || !is_nonneg(initial_plant_biomass) ||
            !is_nonneg(plant_carrying_capacity) || !is_nonneg(plant_growth_rate) ||
            !is_nonneg(detritus_decay_rate) || !is_nonneg(nutrient_diffusion) ||
            !is_nonneg(nutrient_advection) || !is_nonneg(detritus_advection)) {
            return "nutrient, plant, and detritus parameters must be finite and >= 0";
        }
        if (!is_nonneg(current_strength) || !is_nonneg(flow_drag)) {
            return "current_strength and flow_drag must be finite and >= 0";
        }
        for (int ch = 0; ch < 3; ++ch) {
            if (!is_nonneg(pheromone_diffusion[ch]) || !is_nonneg(pheromone_decay[ch])) {
                return "pheromone diffusion and decay parameters must be finite and >= 0";
            }
        }
        if (!is_pos(entity_radius) || !is_pos(hex_cell_radius) ||
            !is_nonneg(sensor_radius) || !is_nonneg(eye_vision_range) ||
            !is_pos(eye_half_fov) || eye_half_fov > kPi ||
            !is_nonneg(max_speed) || !is_nonneg(max_omega) ||
            !is_nonneg(linear_drag) || !is_nonneg(angular_drag) ||
            !is_nonneg(restitution) || restitution > 1.0f ||
            !is_nonneg(basal_energy_burn) || !is_nonneg(dormancy_upkeep_scale) ||
            !is_nonneg(temp_penalty_rate) || !is_nonneg(graze_rate) ||
            !is_nonneg(energy_per_plant) || !is_nonneg(energy_per_detritus) ||
            !is_nonneg(photosynthesis_rate) || !is_nonneg(muscle_thrust_force) ||
            !is_nonneg(muscle_steer_torque) || !is_nonneg(muscle_energy_cost) ||
            !is_nonneg(spike_base_damage) || !is_nonneg(spike_velocity_damage) ||
            !is_nonneg(mouth_bite_rate) || !is_nonneg(mouth_bite_energy_gain) ||
            !is_nonneg(venom_base_dose) || !is_nonneg(toxin_hp_damage_rate) ||
            !is_nonneg(toxin_energy_drain_rate) || !is_nonneg(toxin_decay_rate) ||
            !is_nonneg(pheromone_emit_cost) || !is_nonneg(color_mod_energy_cost) ||
            !is_nonneg(parasite_siphon_rate) || !is_nonneg(rock_anchor_drag) ||
            !is_nonneg(cell_regen_rate) || !is_nonneg(cell_regen_energy_cost) ||
            !is_nonneg(cell_growth_energy_cost) || !is_nonneg(spore_launch_energy) ||
            !is_nonneg(spore_launch_speed)) {
            return "entity physics and ecology parameters must be finite and valid";
        }
        if (!is_nonneg(mutation_rate_scale) ||
            !is_pos(sexual_energy_cost_scale) || sexual_energy_cost_scale > 2.0f ||
            !is_nonneg(repro_min_energy) ||
            !is_nonneg(mating_distance_threshold) ||
            !is_nonneg(speciation_threshold) ||
            abiogenesis_interval_ticks == 0 ||
            abiogenesis_batch == 0) {
            return "genetics, reproduction, and abiogenesis parameters must be finite and valid";
        }
        if (!is_nonneg(social_radius) ||
            max_group_size < 2 ||
            social_update_interval_ticks == 0 ||
            !is_nonneg(pack_flank_damage_bonus) ||
            !is_nonneg(pack_flank_damage_cap) ||
            !is_nonneg(dominance_spar_damage_scale) || dominance_spar_damage_scale > 1.0f ||
            !is_nonneg(parental_feed_rate) ||
            !is_nonneg(parental_biomass_feed_rate)) {
            return "socialization parameters must be finite and valid";
        }
        if (!is_nonneg(aero_lift_scale) ||
            !is_nonneg(aero_flap_scale) ||
            !is_nonneg(aero_updraft_scale) ||
            !is_nonneg(wing_energy_cost) ||
            !is_nonneg(micro_eat_energy_scale) ||
            max_micro_fauna > 524288U ||
            initial_micro_fauna > max_micro_fauna) {
            return "aerodynamics and micro-fauna parameters must be finite and valid";
        }
        if (max_world_objects > 16384U ||
            !is_nonneg(carcass_decay_rate) ||
            egg_incubation_ticks == 0U ||
            !is_nonneg(tide_amplitude) || tide_amplitude > 200.0f ||
            tide_period_ticks == 0ULL) {
            return "world objects and tidal cycle parameters must be finite and valid";
        }
        return std::nullopt;
    }
};

} // namespace cc
