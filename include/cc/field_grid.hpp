#pragma once

#include "cc/config.hpp"
#include "cc/thread_pool.hpp"
#include "cc/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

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
};

// 2D environmental field grid with procedural biomes/rocks, day/night & seasonal cycles,
// strictly conservative nutrient/plant/detritus cycle, curl-noise flow field, and
// 3-channel diffusing pheromone grids.
class FieldGrid {
public:
    static constexpr uint32_t kPheromoneChannels = 3;

    FieldGrid() = default;

    void init(const WorldConfig& config);

    // Advances cycles, conservative nutrient diffusion, plant growth, detritus decay,
    // and 3-channel pheromone diffusion/decay. Deterministic across thread counts.
    void step(uint64_t tick, float dt, ThreadPool* pool = nullptr);

    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }
    [[nodiscard]] uint32_t cell_count() const noexcept { return width_ * height_; }
    [[nodiscard]] float cell_width() const noexcept { return cell_w_; }
    [[nodiscard]] float cell_height() const noexcept { return cell_h_; }
    [[nodiscard]] Topology topology() const noexcept { return config_.topology; }
    [[nodiscard]] const CycleState& cycle_state() const noexcept { return cycle_; }
    [[nodiscard]] uint32_t passable_cell_count() const noexcept { return passable_cells_; }

    [[nodiscard]] uint32_t index_of(int gx, int gy) const noexcept;
    void world_to_grid(float wx, float wy, int& gx, int& gy) const noexcept;

    [[nodiscard]] bool is_rock_cell(int gx, int gy) const noexcept;
    [[nodiscard]] bool is_rock_at(float wx, float wy) const noexcept;

    // Bilinear sampling (world coordinates).
    [[nodiscard]] float sample_sunlight(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_temperature(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_nutrient(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_plant(float wx, float wy) const noexcept;
    [[nodiscard]] float sample_detritus(float wx, float wy) const noexcept;
    [[nodiscard]] Vec2 sample_flow(float wx, float wy) const noexcept;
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
    // Deposits detritus into nearest passable cell; returns true if deposited.
    bool deposit_detritus(float wx, float wy, float amount) noexcept;
    // Emits pheromone into the grid cell (no-op on rock).
    void emit_pheromone(uint32_t channel, float wx, float wy, float amount) noexcept;

    // God-mode sandbox brushes (respect topology, guard non-finite inputs).
    // Returns number of grid cells modified.
    uint32_t apply_rock_brush(float wx, float wy, float radius, bool add_rock);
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
    [[nodiscard]] const std::vector<float>& base_light() const noexcept { return base_light_; }
    [[nodiscard]] const std::vector<float>& base_temperature() const noexcept { return base_temperature_; }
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
    void generate_terrain_and_biomes();
    void generate_curl_flow();
    void step_nutrients_and_biology(float dt, ThreadPool* pool);
    void step_pheromones(float dt, ThreadPool* pool);

    WorldConfig config_{};
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    float cell_w_ = 1.0f;
    float cell_h_ = 1.0f;
    float inv_cell_w_ = 1.0f;
    float inv_cell_h_ = 1.0f;
    uint32_t passable_cells_ = 0;
    CycleState cycle_{};

    // Static / terrain layers
    std::vector<uint8_t> rock_;
    std::vector<float> elevation_;
    std::vector<float> base_light_;
    std::vector<float> base_temperature_;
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

    // 3-channel double-buffered pheromone grids
    std::array<std::vector<float>, kPheromoneChannels> pheromone_;
    std::array<std::vector<float>, kPheromoneChannels> pheromone_back_;
};

} // namespace cc
