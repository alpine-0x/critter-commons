#pragma once

#include "cc/config.hpp"
#include "cc/thread_pool.hpp"
#include "cc/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

enum class BiomeType : uint8_t {
    DeepSea = 0,
    ShallowsReef = 1,
    BeachMarsh = 2,
    Meadow = 3,
    Forest = 4,
    Desert = 5,
    Alpine = 6,
    Swamp = 7,
    Savanna = 8,
    Tundra = 9,
    Volcanic = 10,
};

inline constexpr uint32_t kBiomeTypeCount = 11U;
inline constexpr uint32_t kMaxWeatherFronts = 3U;

struct WeatherFront {
    WeatherKind kind = WeatherKind::Clear;
    uint8_t active = 0;
    float cx = 0.0f;
    float cy = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float rx = 900.0f;
    float ry = 700.0f;
    float angle = 0.0f;
    float peak_intensity = 0.0f;
    uint64_t start_tick = 0;
    uint64_t duration_ticks = 1800;
};

struct LocalWeatherSample {
    WeatherKind kind = WeatherKind::Clear;
    float cloud_cover = 0.0f;      // [0, 1] sunlight & thermal attenuation
    float precip = 0.0f;           // [0, 1] liquid rain or snow rate
    float snow_frac = 0.0f;        // [0, 1] 1 = snow/frost, 0 = liquid rain
    float fog = 0.0f;              // [0, 1] 3D Eye vision range attenuation
    float drought = 0.0f;          // [0, 1] heatwave / desiccation boost
    float temp_offset_c = 0.0f;    // Local front thermal anomaly (degC)
    Vec2 wind{0.0f, 0.0f};         // World XY wind velocity (world units/sec)
};

struct WeatherState {
    WeatherKind global_kind = WeatherKind::Clear;
    float base_wind_vx = 6.0f;
    float base_wind_vy = 2.0f;
    float mean_cloud_cover = 0.10f;
    float mean_precip = 0.0f;
    float mean_fog = 0.0f;
    float lightning_flash = 0.0f;  // [0, 1] decays smoothly after thunderbolts
    uint64_t last_tick = 0;
    uint64_t next_spawn_tick = 240;
    uint32_t front_serial = 0;
    std::array<WeatherFront, kMaxWeatherFronts> fronts{};
};

struct MatterSummary {
    double dissolved_nutrient = 0.0;
    double plant_biomass = 0.0;
    double detritus = 0.0;

    [[nodiscard]] double total() const noexcept {
        return dissolved_nutrient + plant_biomass + detritus;
    }
};

struct CycleState {
    float day_phase = 0.0f;         // [0, 1)
    float season_phase = 0.0f;      // [0, 1)
    float global_sunlight = 1.0f;   // [0.02, 1.0]
    float global_temp_offset = 0.0f;
    float tide_phase = 0.0f;        // [0, 1)
    float tide_offset_z = 0.0f;     // World Z tidal offset from base_sea_level_z
};

struct TerrainDirtyRect {
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t x1 = 0;
    uint32_t y1 = 0;
    bool valid = false;
    bool full_refresh = false;
};

// 3D amphibious environmental heightfield & ecological grid with deterministic eroded
// multi-biome maps, rivers, coastal/ocean currents, day/night & seasonal cycles,
// strictly conservative nutrient/plant/detritus cycle, and 3-channel diffusing pheromones.
class FieldGrid {
public:
    static constexpr uint32_t kPheromoneChannels = 3;
    static constexpr float kReferenceCellArea = 256.0f; // 16 x 16 reference cell area (2048 / 128)

    FieldGrid() = default;

    void init(const WorldConfig& config, ThreadPool* pool = nullptr);

    // Advances day/night and seasonal scalar cycle state without running full grid diffusion.
    void update_cycle_only(uint64_t tick) noexcept { update_cycle(tick); }

    // Advances cycles, conservative nutrient diffusion/advection, biome-driven plant growth,
    // detritus decay, and 3-channel pheromone diffusion/decay. Deterministic across thread counts.
    void step(uint64_t tick, float dt, ThreadPool* pool = nullptr);

    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }
    [[nodiscard]] uint32_t cell_count() const noexcept { return width_ * height_; }
    [[nodiscard]] float cell_width() const noexcept { return cell_w_; }
    [[nodiscard]] float cell_height() const noexcept { return cell_h_; }
    // Area scale relative to a 16x16 reference cell so carrying capacity scales naturally with world area.
    [[nodiscard]] float cell_area_scale() const noexcept {
        return std::max(1e-4f, (cell_w_ * cell_h_) / kReferenceCellArea);
    }
    [[nodiscard]] Topology topology() const noexcept { return config_.topology; }
    [[nodiscard]] MapPreset map_preset() const noexcept { return config_.map_preset; }
    [[nodiscard]] BiomeTarget biome_target() const noexcept { return config_.biome_target; }
    [[nodiscard]] const WeatherState& weather_state() const noexcept { return weather_; }
    [[nodiscard]] float base_sea_level_z() const noexcept { return config_.sea_level * config_.terrain_height_scale; }
    // Static mean sea level (MSL) datum separating permanent aquatic bathymetry from terrestrial biomes.
    [[nodiscard]] float sea_level_z() const noexcept { return base_sea_level_z(); }
    // Dynamic intertidal sea level at arbitrary tick: base_sea_z + tide_amplitude * sin(2*pi*tick/period).
    [[nodiscard]] float effective_sea_level_z(uint64_t tick) const noexcept {
        const float base = base_sea_level_z();
        if (config_.sea_level <= 0.0f || config_.tide_amplitude <= 0.0f || config_.tide_period_ticks == 0ULL) {
            return base;
        }
        const float amp = std::min(config_.tide_amplitude, config_.terrain_height_scale * 0.45f);
        const double phase = static_cast<double>(tick % config_.tide_period_ticks) /
                             static_cast<double>(config_.tide_period_ticks);
        const float offset = amp * std::sin(kTwoPi * static_cast<float>(phase));
        return std::clamp(base + offset, 0.0f, config_.terrain_height_scale);
    }
    // Live dynamic intertidal sea level for the current simulation tick.
    [[nodiscard]] float effective_sea_level_z() const noexcept {
        const float base = base_sea_level_z();
        if (config_.sea_level <= 0.0f || config_.tide_amplitude <= 0.0f) {
            return base;
        }
        return std::clamp(base + cycle_.tide_offset_z, 0.0f, config_.terrain_height_scale);
    }
    [[nodiscard]] float terrain_height_scale() const noexcept { return config_.terrain_height_scale; }
    [[nodiscard]] const CycleState& cycle_state() const noexcept { return cycle_; }
    [[nodiscard]] uint32_t passable_cell_count() const noexcept { return passable_cells_; }

    [[nodiscard]] uint32_t index_of(int gx, int gy) const noexcept;
    void world_to_grid(float wx, float wy, int& gx, int& gy) const noexcept;

    [[nodiscard]] bool is_rock_cell(int gx, int gy) const noexcept;
    [[nodiscard]] bool is_rock_at(float wx, float wy) const noexcept;

    // Bilinear & spatial sampling (world coordinates).
    [[nodiscard]] float sample_height(float wx, float wy) const noexcept;
    [[nodiscard]] Vec3 sample_normal(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_slope(float wx, float wy) const noexcept;
    // Positive underwater relative to static mean sea level (sea_level_z - height).
    [[nodiscard]] float sample_water_depth(float wx, float wy) const noexcept;
    // Positive underwater relative to live dynamic tidal sea level (effective_sea_level_z - height).
    [[nodiscard]] float sample_effective_water_depth(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_moisture(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_river_flux(float wx, float wy) const noexcept;
    [[nodiscard]] BiomeType sample_biome(float wx, float wy) const noexcept;

    [[nodiscard]] float sample_sunlight(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_temperature(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_geothermal(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_nutrient(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_plant(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_detritus(float wx, float wy) const noexcept;
    [[nodiscard]] Vec2 sample_flow(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_updraft(float wx, float wy) const noexcept;
    [[nodiscard]] LocalWeatherSample sample_weather(float wx, float wy) const noexcept;
    [[nodiscard]] Vec2 sample_wind(float wx, float wy, float wz = 0.0f) const noexcept;
    [[nodiscard]] float sample_vision_weather_scale(float wx, float wy, float water_depth) const noexcept;
    void trigger_lightning_flash(float intensity = 1.0f) noexcept;

    [[nodiscard]] static LocalWeatherSample evaluate_weather_at(
        const WeatherState& ws,
        float wx,
        float wy,
        float world_w,
        float world_h,
        Topology topology,
        float weather_intensity,
        bool enable_weather,
        WeatherMode weather_mode,
        float local_temp_c = 18.0f,
        bool cold_biome = false) noexcept;
    // Canopy (Forest/dense flora) & rock ledge/cliff shelter cover in [0, 1].
    [[nodiscard]] float sample_shelter(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_pheromone(uint32_t channel, float wx, float wy) const noexcept;
    [[nodiscard]] Vec2 sample_pheromone_gradient(uint32_t channel, float wx, float wy) const noexcept;
    // Evaluates local biome background RGB [0, 1] for Eye vision contrast & camouflage.
    void sample_biome_color(float wx, float wy, float& r, float& g, float& b) const noexcept;

    // Ecological matter & pheromone mutation helpers (called in Commit Phase).
    // Returns exact plant biomass removed (<= requested and <= cell stock).
    float graze_plant(float wx, float wy, float requested) noexcept;
    // Returns exact detritus/meat biomass removed (<= requested and <= cell stock).
    float consume_detritus(float wx, float wy, float requested) noexcept;
    // Returns exact dissolved nutrient removed (<= requested and <= cell stock).
    float consume_nutrient(float wx, float wy, float requested) noexcept;
    // Reads exact cell stock of dissolved nutrient at (wx, wy) without mutating.
    [[nodiscard]] float nutrient_at(float wx, float wy) const noexcept;
    // Deposits detritus into cell (strictly conserving matter); returns true if deposited.
    bool deposit_detritus(float wx, float wy, float amount) noexcept;
    // Deposits mineralized metabolic waste into dissolved nutrient (strictly conserving matter).
    bool deposit_nutrient(float wx, float wy, float amount) noexcept;
    // Emits pheromone into the grid cell.
    void emit_pheromone(uint32_t channel, float wx, float wy, float amount) noexcept;

    // Lock-free atomic ecological matter & pheromone mutation helpers for unlocked multi-threaded Phase 2D.
    // Every atomic take/deposit strictly preserves non-negativity and IEEE-754 closed-system mass conservation.
    float atomic_graze_plant(float wx, float wy, float requested) noexcept;
    float atomic_consume_detritus(float wx, float wy, float requested) noexcept;
    float atomic_consume_nutrient(float wx, float wy, float requested) noexcept;
    bool atomic_deposit_detritus(float wx, float wy, float amount) noexcept;
    bool atomic_deposit_nutrient(float wx, float wy, float amount) noexcept;
    void atomic_emit_pheromone(uint32_t channel, float wx, float wy, float amount) noexcept;

    void mark_all_pheromone_tiles_active() noexcept;
    bool consume_dirty_rect(TerrainDirtyRect& out) noexcept;

    // God-mode sandbox brushes (respect topology, guard non-finite inputs).
    // Returns number of grid cells modified.
    // Smoothly raises/lowers terrain elevation (world Z units) and recomputes normals,
    // slopes, rivers, moisture, biomes, sunlight, and currents without altering matter totals.
    uint32_t apply_terrain_sculpt_brush(float wx, float wy, float radius, float delta_height);
    uint32_t apply_nutrient_brush(float wx, float wy, float radius, float amount) noexcept;
    uint32_t apply_plant_brush(float wx, float wy, float radius, float amount) noexcept;
    uint32_t apply_detritus_brush(float wx, float wy, float radius, float amount) noexcept;
    uint32_t apply_pheromone_brush(uint32_t channel, float wx, float wy, float radius, float amount) noexcept;
    uint32_t apply_temperature_brush(float wx, float wy, float radius, float delta_celsius) noexcept;

    // Synchronizes live-editable climate/ecology config parameters (base_temperature,
    // temp_season_amp, temp_day_amp, plant_growth_rate, current_strength, day/season lengths).
    void sync_live_config(const WorldConfig& config, uint64_t current_tick);

    // Direct cell accessors for testing, analytics, and god-mode tools.
    [[nodiscard]] const std::vector<uint8_t>& rock_mask() const noexcept { return rock_; }
    [[nodiscard]] const std::vector<float>& elevation() const noexcept { return elevation_; }
    [[nodiscard]] const std::vector<float>& normal_x() const noexcept { return normal_x_; }
    [[nodiscard]] const std::vector<float>& normal_y() const noexcept { return normal_y_; }
    [[nodiscard]] const std::vector<float>& normal_z() const noexcept { return normal_z_; }
    [[nodiscard]] const std::vector<float>& slope() const noexcept { return slope_; }
    [[nodiscard]] const std::vector<float>& moisture() const noexcept { return moisture_; }
    [[nodiscard]] const std::vector<float>& river_flux() const noexcept { return river_flux_; }
    [[nodiscard]] const std::vector<uint8_t>& biome() const noexcept { return biome_; }
    [[nodiscard]] const std::vector<float>& base_light() const noexcept { return base_light_; }
    [[nodiscard]] const std::vector<float>& base_temperature() const noexcept { return base_temperature_; }
    [[nodiscard]] const std::vector<float>& geothermal() const noexcept { return geothermal_; }
    [[nodiscard]] const std::vector<float>& sunlight() const noexcept { return sunlight_; }
    [[nodiscard]] const std::vector<float>& temperature() const noexcept { return temperature_; }
    [[nodiscard]] const std::vector<float>& dissolved_nutrient() const noexcept { return dissolved_nutrient_; }
    [[nodiscard]] const std::vector<float>& plant_biomass() const noexcept { return plant_biomass_; }
    [[nodiscard]] const std::vector<float>& detritus() const noexcept { return detritus_; }
    [[nodiscard]] const std::vector<float>& flow_vx() const noexcept { return flow_vx_; }
    [[nodiscard]] const std::vector<float>& flow_vy() const noexcept { return flow_vy_; }
    [[nodiscard]] const std::vector<float>& pheromone(uint32_t ch) const noexcept { return pheromone_[ch]; }

    [[nodiscard]] std::vector<float>& dissolved_nutrient_mut() noexcept { return dissolved_nutrient_; }
    [[nodiscard]] std::vector<float>& plant_biomass_mut() noexcept { return plant_biomass_; }
    [[nodiscard]] std::vector<float>& detritus_mut() noexcept { return detritus_; }
    [[nodiscard]] std::vector<float>& pheromone_mut(uint32_t ch) noexcept { return pheromone_[ch]; }

    [[nodiscard]] MatterSummary compute_matter_summary() const noexcept;
    void hash_state(StateHasher& hasher) const noexcept;

private:
    friend struct WorldPersistenceAccess;
    [[nodiscard]] float sample_bilinear(const std::vector<float>& field, float wx, float wy) const noexcept;
    void update_cycle(uint64_t tick) noexcept;
    void init_weather() noexcept;
    void step_weather(uint64_t tick) noexcept;
    void step_weather_one_tick(uint64_t tick) noexcept;
    void update_weather_summaries() noexcept;
    void generate_preset_heightfield(std::vector<float>& norm_h, ThreadPool* pool = nullptr);
    void compute_geothermal_field(ThreadPool* pool = nullptr);
    void apply_hydraulic_erosion(std::vector<float>& norm_h);
    void apply_thermal_relaxation(std::vector<float>& norm_h);
    void recompute_normals_and_slopes(ThreadPool* pool = nullptr);
    void compute_base_temperature(ThreadPool* pool = nullptr);
    void recompute_rivers_moisture_and_biomes();
    void recompute_biomes_and_canopy_light() noexcept;
    void recompute_rock_and_base_light();
    void generate_hybrid_flow(ThreadPool* pool = nullptr);
    void recompute_derived_layers_for_load();
    void step_nutrients_and_biology(float dt, ThreadPool* pool);
    void step_pheromones(float dt, ThreadPool* pool);
    void init_pheromone_tiles();
    void mark_pheromone_cell_active(uint32_t channel, int gx, int gy) noexcept;
    void record_dirty_cell(uint32_t gx, uint32_t gy) noexcept;

    WorldConfig config_{};
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    float cell_w_ = 1.0f;
    float cell_h_ = 1.0f;
    float inv_cell_w_ = 1.0f;
    float inv_cell_h_ = 1.0f;
    uint32_t passable_cells_ = 0;
    CycleState cycle_{};
    WeatherState weather_{};

    // Static / terrain layers
    std::vector<uint8_t> rock_;
    std::vector<float> elevation_;
    std::vector<float> normal_x_;
    std::vector<float> normal_y_;
    std::vector<float> normal_z_;
    std::vector<float> slope_;
    std::vector<float> moisture_;
    std::vector<float> river_flux_;
    std::vector<uint8_t> biome_;
    std::vector<float> base_light_;
    std::vector<float> base_temperature_;
    std::vector<float> geothermal_;
    std::vector<float> flow_vx_;
    std::vector<float> flow_vy_;

    // Dynamic environmental & ecological layers
    std::vector<float> sunlight_;
    std::vector<float> temperature_;
    std::vector<float> dissolved_nutrient_;
    std::vector<float> nutrient_back_;
    std::vector<float> plant_biomass_;
    std::vector<float> detritus_;
    std::vector<float> detritus_back_;

    // 3-channel double-buffered pheromone grids + sparse 16x16 active-tile masks
    static constexpr uint32_t kPheroTileSize = 16U;
    uint32_t phero_tile_cols_ = 0;
    uint32_t phero_tile_rows_ = 0;
    std::array<std::vector<float>, kPheromoneChannels> pheromone_;
    std::array<std::vector<float>, kPheromoneChannels> pheromone_back_;
    std::array<std::vector<uint8_t>, kPheromoneChannels> phero_tile_active_;
    std::array<std::vector<uint8_t>, kPheromoneChannels> phero_tile_eval_;
    std::array<std::vector<uint8_t>, kPheromoneChannels> phero_tile_next_;

    TerrainDirtyRect dirty_rect_{};
};

} // namespace cc
