#include "cc/field_grid.hpp"
#include "cc/rng.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <numeric>

namespace cc {

namespace {

constexpr float kFlushZeroThreshold = 1e-7f;
constexpr float kAltitudeTempLapse = 14.0f; // degC cooling from sea level to max elevation

[[nodiscard]] inline float hash_2d_f32(int x, int y, uint64_t seed) noexcept {
    const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(x));
    const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(y));
    const uint64_t h = derive_seed(seed, ux, uy);
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

[[nodiscard]] inline float smoothstep(float t) noexcept {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return c * c * (3.0f - 2.0f * c);
}

[[nodiscard]] inline float smootherstep(float t) noexcept {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return c * c * c * (c * (c * 6.0f - 15.0f) + 10.0f);
}

[[nodiscard]] inline float smoothstep_range(float edge0, float edge1, float x) noexcept {
    if (std::abs(edge1 - edge0) < 1e-6f) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    return smoothstep((x - edge0) / (edge1 - edge0));
}

// Non-repeating C2-continuous 2D value noise (zero tile wrap/repetition).
[[nodiscard]] float value_noise_2d(float x, float y, uint64_t seed) noexcept {
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const float tx = smootherstep(x - static_cast<float>(x0));
    const float ty = smootherstep(y - static_cast<float>(y0));

    const float v00 = hash_2d_f32(x0, y0, seed);
    const float v10 = hash_2d_f32(x0 + 1, y0, seed);
    const float v01 = hash_2d_f32(x0, y0 + 1, seed);
    const float v11 = hash_2d_f32(x0 + 1, y0 + 1, seed);

    const float a = v00 + (v10 - v00) * tx;
    const float b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

[[nodiscard]] float fbm_2d(
    float x,
    float y,
    int octaves,
    uint64_t seed,
    float lacunarity = 2.03f,
    float gain = 0.5f
) noexcept {
    float sum = 0.0f;
    float amp = 1.0f;
    float norm = 0.0f;
    float freq = 1.0f;

    for (int oct = 0; oct < octaves; ++oct) {
        const uint64_t oct_seed = derive_seed(seed, static_cast<uint64_t>(oct), 0xA511ULL);
        sum += amp * value_noise_2d(x * freq, y * freq, oct_seed);
        norm += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    return norm > 0.0f ? (sum / norm) : 0.0f;
}

[[nodiscard]] float ridged_fbm_2d(float x, float y, int octaves, uint64_t seed) noexcept {
    float sum = 0.0f;
    float amp = 1.0f;
    float norm = 0.0f;
    float freq = 1.0f;

    for (int oct = 0; oct < octaves; ++oct) {
        const uint64_t oct_seed = derive_seed(seed, static_cast<uint64_t>(oct), 0x521DULL);
        const float n = value_noise_2d(x * freq, y * freq, oct_seed);
        const float ridge = 1.0f - std::abs(2.0f * n - 1.0f);
        sum += amp * (ridge * ridge);
        norm += amp;
        amp *= 0.5f;
        freq *= 2.07f;
    }
    return norm > 0.0f ? (sum / norm) : 0.0f;
}

[[nodiscard]] float domain_warped_fbm(
    float u,
    float v,
    float base_freq,
    int octaves,
    float warp_amp,
    uint64_t seed
) noexcept {
    const float sx = u * base_freq;
    const float sy = v * base_freq;
    const float wx = (fbm_2d(sx + 3.17f, sy + 1.93f, 3, derive_seed(seed, 11ULL, 0x1111ULL)) - 0.5f) * warp_amp;
    const float wy = (fbm_2d(sx + 7.41f, sy + 5.29f, 3, derive_seed(seed, 22ULL, 0x2222ULL)) - 0.5f) * warp_amp;
    return fbm_2d(sx + wx, sy + wy, octaves, derive_seed(seed, 33ULL, 0x3333ULL));
}

[[nodiscard]] float domain_warped_ridged(
    float u,
    float v,
    float base_freq,
    int octaves,
    float warp_amp,
    uint64_t seed
) noexcept {
    const float sx = u * base_freq;
    const float sy = v * base_freq;
    const float wx = (fbm_2d(sx + 2.31f, sy + 4.77f, 3, derive_seed(seed, 44ULL, 0x4444ULL)) - 0.5f) * warp_amp;
    const float wy = (fbm_2d(sx + 6.83f, sy + 1.19f, 3, derive_seed(seed, 55ULL, 0x5555ULL)) - 0.5f) * warp_amp;
    return ridged_fbm_2d(sx + wx, sy + wy, octaves, derive_seed(seed, 66ULL, 0x6666ULL));
}

// Seamless periodic 2D value noise used ONLY for ocean curl streamfunction in Toroidal mode.
[[nodiscard]] float periodic_value_noise(
    float u,
    float v,
    int period_x,
    int period_y,
    uint64_t seed
) noexcept {
    const float fx = u * static_cast<float>(period_x);
    const float fy = v * static_cast<float>(period_y);

    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const float tx = smoothstep(fx - static_cast<float>(x0));
    const float ty = smoothstep(fy - static_cast<float>(y0));

    const int ix0 = wrap_grid_index(x0, period_x);
    const int ix1 = wrap_grid_index(x0 + 1, period_x);
    const int iy0 = wrap_grid_index(y0, period_y);
    const int iy1 = wrap_grid_index(y0 + 1, period_y);

    const float v00 = hash_2d_f32(ix0, iy0, seed);
    const float v10 = hash_2d_f32(ix1, iy0, seed);
    const float v01 = hash_2d_f32(ix0, iy1, seed);
    const float v11 = hash_2d_f32(ix1, iy1, seed);

    const float a = v00 + (v10 - v00) * tx;
    const float b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

[[nodiscard]] float periodic_fbm(
    float u,
    float v,
    int base_period,
    int octaves,
    uint64_t seed
) noexcept {
    float sum = 0.0f;
    float amp = 1.0f;
    float norm = 0.0f;
    int period = std::max(1, base_period);

    for (int oct = 0; oct < octaves; ++oct) {
        const uint64_t oct_seed = derive_seed(seed, static_cast<uint64_t>(oct), 0xF00DU);
        sum += amp * periodic_value_noise(u, v, period, period, oct_seed);
        norm += amp;
        amp *= 0.5f;
        period *= 2;
    }
    return norm > 0.0f ? (sum / norm) : 0.0f;
}

[[nodiscard]] inline float biome_carrying_capacity_scale(BiomeType b) noexcept {
    switch (b) {
        case BiomeType::DeepSea:      return 0.35f;
        case BiomeType::ShallowsReef: return 0.90f;
        case BiomeType::BeachMarsh:   return 0.72f;
        case BiomeType::Meadow:       return 0.88f;
        case BiomeType::Forest:       return 1.00f;
        case BiomeType::Desert:       return 0.24f;
        case BiomeType::Alpine:       return 0.32f;
        case BiomeType::Swamp:        return 1.08f;
        case BiomeType::Savanna:      return 0.70f;
        case BiomeType::Tundra:       return 0.36f;
        case BiomeType::Volcanic:     return 0.42f;
    }
    return 0.60f;
}

[[nodiscard]] inline float biome_fertility_scale(BiomeType b) noexcept {
    switch (b) {
        case BiomeType::DeepSea:      return 0.45f;
        case BiomeType::ShallowsReef: return 1.05f;
        case BiomeType::BeachMarsh:   return 0.85f;
        case BiomeType::Meadow:       return 1.00f;
        case BiomeType::Forest:       return 1.15f;
        case BiomeType::Desert:       return 0.45f;
        case BiomeType::Alpine:       return 0.55f;
        case BiomeType::Swamp:        return 1.18f;
        case BiomeType::Savanna:      return 0.84f;
        case BiomeType::Tundra:       return 0.58f;
        case BiomeType::Volcanic:     return 0.76f;
    }
    return 0.80f;
}

[[nodiscard]] inline float temperature_suitability(float temp_c) noexcept {
    const float diff = (temp_c - 18.0f) / 22.0f;
    return std::clamp(std::exp(-diff * diff), 0.05f, 1.0f);
}

[[nodiscard]] inline float preset_ambient_moisture(MapPreset preset) noexcept {
    switch (preset) {
        case MapPreset::Archipelago:   return 0.36f;
        case MapPreset::RiverDelta:    return 0.34f;
        case MapPreset::VolcanicAtoll: return 0.35f;
        case MapPreset::AlpineLakes:   return 0.40f;
        case MapPreset::CanyonOasis:   return 0.10f;
        case MapPreset::Continent:     return 0.32f;
    }
    return 0.34f;
}

struct BiomeProfile {
    float sea_bias = 0.0f;
    float relief_scale = 1.0f;
    float temp_offset = 0.0f;
    float moisture_offset = 0.0f;
    float geothermal_boost = 0.0f;
};

[[nodiscard]] inline BiomeProfile biome_profile(BiomeTarget target) noexcept {
    switch (target) {
        case BiomeTarget::Diverse:      return { 0.00f, 1.00f,   0.0f,  0.00f, 0.00f};
        case BiomeTarget::DeepSea:      return {-0.26f, 0.78f,  -1.5f,  0.12f, 0.32f};
        case BiomeTarget::ShallowsReef: return {-0.08f, 0.36f,   3.5f,  0.15f, 0.05f};
        case BiomeTarget::BeachMarsh:   return { 0.03f, 0.26f,   2.0f,  0.16f, 0.00f};
        case BiomeTarget::Meadow:       return { 0.15f, 0.48f,  -1.5f, -0.02f, 0.00f};
        case BiomeTarget::Forest:       return { 0.18f, 0.66f,  -1.0f,  0.34f, 0.00f};
        case BiomeTarget::Desert:       return { 0.20f, 0.66f,   8.0f, -0.40f, 0.00f};
        case BiomeTarget::Alpine:       return { 0.38f, 1.12f, -12.5f,  0.06f, 0.00f};
        case BiomeTarget::Swamp:        return { 0.08f, 0.24f,   4.0f,  0.48f, 0.00f};
        case BiomeTarget::Savanna:      return { 0.17f, 0.48f,   8.5f, -0.14f, 0.00f};
        case BiomeTarget::Tundra:       return { 0.15f, 0.40f, -13.5f,  0.02f, 0.00f};
        case BiomeTarget::Volcanic:     return { 0.22f, 1.02f,   5.5f, -0.10f, 0.82f};
    }
    return {};
}

[[nodiscard]] inline float elevation_temp_cooling(float elev_z, float sea_z, float h_scale) noexcept {
    if (elev_z >= sea_z) {
        const float alt_norm = (elev_z - sea_z) / std::max(h_scale, 1e-4f);
        return alt_norm * kAltitudeTempLapse;
    }
    const float depth_norm = (sea_z - elev_z) / std::max(sea_z, 1e-4f);
    return depth_norm * 4.5f;
}

[[nodiscard]] inline BiomeType classify_biome(
    float z,
    float sea_z,
    float sea_span,
    float land_span,
    float moisture_val,
    float flux_val,
    float base_temp,
    float slope_val,
    float geothermal_val,
    BiomeTarget target
) noexcept {
    if (z < sea_z) {
        const float depth_norm = (sea_z - z) / sea_span;
        const float deep_thresh = (target == BiomeTarget::ShallowsReef) ? 0.42f : 0.28f;
        return (depth_norm > deep_thresh) ? BiomeType::DeepSea : BiomeType::ShallowsReef;
    }
    const float alt_norm = (z - sea_z) / land_span;

    // Geothermal / basalt volcanic zones
    const float volc_thresh = (target == BiomeTarget::Volcanic) ? 0.30f : 0.56f;
    if (geothermal_val > volc_thresh && alt_norm > (target == BiomeTarget::Volcanic ? 0.04f : 0.10f)) {
        return BiomeType::Volcanic;
    }

    // High-altitude peaks, cold highlands, or deeply frozen terrain (e.g. freeze brush)
    if (alt_norm > 0.64f || (base_temp < 2.2f && alt_norm > 0.26f) ||
        (base_temp < -10.0f && target != BiomeTarget::Tundra)) {
        return BiomeType::Alpine;
    }

    // Sub-arctic / cold permafrost lowlands
    const float tundra_temp_cap = (target == BiomeTarget::Tundra) ? 10.5f : 8.2f;
    if (base_temp < tundra_temp_cap && alt_norm >= (target == BiomeTarget::Tundra ? 0.03f : 0.07f)) {
        return BiomeType::Tundra;
    }

    // Coastal beaches, estuaries, and salt marshes
    const float beach_alt = (target == BiomeTarget::BeachMarsh) ? 0.24f : 0.075f;
    if (alt_norm < beach_alt) {
        if (target == BiomeTarget::Swamp && alt_norm >= 0.03f && moisture_val > 0.60f && slope_val < 0.34f) {
            return BiomeType::Swamp;
        }
        return BiomeType::BeachMarsh;
    }

    // Low-gradient flooded bayous & cypress swamps
    const bool swamp_match = (target == BiomeTarget::Swamp)
        ? (alt_norm < 0.40f && moisture_val > 0.58f && slope_val < 0.36f)
        : (alt_norm < 0.27f && moisture_val > 0.68f && slope_val < 0.28f && base_temp >= 11.0f &&
           target != BiomeTarget::Forest);
    if (swamp_match) {
        return BiomeType::Swamp;
    }

    // Secondary wet coastal marsh band
    if (alt_norm < 0.15f && (moisture_val > 0.62f || flux_val > 0.22f) && target != BiomeTarget::Forest) {
        return BiomeType::BeachMarsh;
    }

    // Arid deserts
    const float desert_moist = (target == BiomeTarget::Desert) ? 0.38f : 0.31f;
    if (moisture_val < desert_moist && flux_val < 0.16f) {
        return BiomeType::Desert;
    }

    // Warm seasonal grasslands / acacia savannas
    const bool savanna_match = (target == BiomeTarget::Savanna)
        ? (base_temp > 16.5f && moisture_val >= 0.22f && moisture_val <= 0.62f && alt_norm < 0.56f)
        : (base_temp > 21.0f && moisture_val >= 0.31f && moisture_val <= 0.54f && alt_norm < 0.46f &&
           target != BiomeTarget::Meadow);
    if (savanna_match) {
        return BiomeType::Savanna;
    }

    // Moist temperate & tropical woodlands
    const float forest_moist = (target == BiomeTarget::Forest) ? 0.46f : 0.57f;
    if (moisture_val > forest_moist) {
        return BiomeType::Forest;
    }

    return BiomeType::Meadow;
}

[[nodiscard]] inline WeatherKind pinned_mode_to_kind(WeatherMode mode) noexcept {
    switch (mode) {
        case WeatherMode::PinnedClear:           return WeatherKind::Clear;
        case WeatherMode::PinnedOvercastFog:     return WeatherKind::OvercastFog;
        case WeatherMode::PinnedRain:            return WeatherKind::Rain;
        case WeatherMode::PinnedThunderstorm:    return WeatherKind::Thunderstorm;
        case WeatherMode::PinnedDroughtHeatwave: return WeatherKind::DroughtHeatwave;
        case WeatherMode::PinnedSnowStorm:       return WeatherKind::SnowStorm;
        case WeatherMode::Dynamic:               return WeatherKind::Clear;
    }
    return WeatherKind::Clear;
}

} // namespace

void FieldGrid::init_pheromone_tiles() {
    phero_tile_cols_ = (width_ + kPheroTileSize - 1U) / kPheroTileSize;
    phero_tile_rows_ = (height_ + kPheroTileSize - 1U) / kPheroTileSize;
    const size_t ntiles = static_cast<size_t>(phero_tile_cols_) * static_cast<size_t>(phero_tile_rows_);
    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        phero_tile_active_[ch].assign(ntiles, 0U);
        phero_tile_eval_[ch].assign(ntiles, 0U);
        phero_tile_next_[ch].assign(ntiles, 0U);
    }
}

void FieldGrid::mark_pheromone_cell_active(uint32_t channel, int gx, int gy) noexcept {
    if (channel >= kPheromoneChannels || phero_tile_cols_ == 0U || phero_tile_rows_ == 0U) {
        return;
    }
    const uint32_t tx = std::min(static_cast<uint32_t>(std::max(0, gx)) / kPheroTileSize, phero_tile_cols_ - 1U);
    const uint32_t ty = std::min(static_cast<uint32_t>(std::max(0, gy)) / kPheroTileSize, phero_tile_rows_ - 1U);
    const size_t tidx = static_cast<size_t>(ty) * phero_tile_cols_ + tx;
    std::atomic_ref<uint8_t>(phero_tile_active_[channel][tidx]).store(1U, std::memory_order_relaxed);
}

void FieldGrid::mark_all_pheromone_tiles_active() noexcept {
    phero_tile_cols_ = (width_ + kPheroTileSize - 1U) / kPheroTileSize;
    phero_tile_rows_ = (height_ + kPheroTileSize - 1U) / kPheroTileSize;
    const size_t ntiles = static_cast<size_t>(phero_tile_cols_) * static_cast<size_t>(phero_tile_rows_);
    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        phero_tile_active_[ch].assign(ntiles, 1U);
        phero_tile_eval_[ch].assign(ntiles, 0U);
        phero_tile_next_[ch].assign(ntiles, 0U);
    }
}

void FieldGrid::record_dirty_cell(uint32_t gx, uint32_t gy) noexcept {
    if (!dirty_rect_.valid) {
        dirty_rect_.valid = true;
        dirty_rect_.x0 = gx;
        dirty_rect_.y0 = gy;
        dirty_rect_.x1 = gx;
        dirty_rect_.y1 = gy;
    } else {
        dirty_rect_.x0 = std::min(dirty_rect_.x0, gx);
        dirty_rect_.y0 = std::min(dirty_rect_.y0, gy);
        dirty_rect_.x1 = std::max(dirty_rect_.x1, gx);
        dirty_rect_.y1 = std::max(dirty_rect_.y1, gy);
    }
}

bool FieldGrid::consume_dirty_rect(TerrainDirtyRect& out) noexcept {
    if (!dirty_rect_.valid) {
        return false;
    }
    out = dirty_rect_;
    dirty_rect_ = TerrainDirtyRect{};
    return true;
}

void FieldGrid::init(const WorldConfig& config, ThreadPool* pool) {
    config_ = config;
    width_ = config.grid_width;
    height_ = config.grid_height;
    cell_w_ = config.world_width / static_cast<float>(width_);
    cell_h_ = config.world_height / static_cast<float>(height_);
    inv_cell_w_ = static_cast<float>(width_) / config.world_width;
    inv_cell_h_ = static_cast<float>(height_) / config.world_height;
    dirty_rect_ = TerrainDirtyRect{};

    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);

    rock_.assign(n, 0U);
    elevation_.assign(n, 0.0f);
    normal_x_.assign(n, 0.0f);
    normal_y_.assign(n, 0.0f);
    normal_z_.assign(n, 1.0f);
    slope_.assign(n, 0.0f);
    moisture_.assign(n, 0.5f);
    river_flux_.assign(n, 0.0f);
    biome_.assign(n, static_cast<uint8_t>(BiomeType::ShallowsReef));
    base_light_.assign(n, 0.0f);
    base_temperature_.assign(n, config.base_temperature);
    geothermal_.assign(n, 0.0f);
    flow_vx_.assign(n, 0.0f);
    flow_vy_.assign(n, 0.0f);

    sunlight_.assign(n, 0.0f);
    temperature_.assign(n, config.base_temperature);
    dissolved_nutrient_.assign(n, 0.0f);
    nutrient_back_.assign(n, 0.0f);
    plant_biomass_.assign(n, 0.0f);
    detritus_.assign(n, 0.0f);
    detritus_back_.assign(n, 0.0f);

    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        pheromone_[ch].assign(n, 0.0f);
        pheromone_back_[ch].assign(n, 0.0f);
    }
    init_pheromone_tiles();

    std::vector<float> norm_h(n, 0.5f);
    generate_preset_heightfield(norm_h, pool);
    apply_hydraulic_erosion(norm_h);
    apply_thermal_relaxation(norm_h);

    for (size_t i = 0; i < n; ++i) {
        elevation_[i] = std::clamp(norm_h[i], 0.0f, 1.0f) * config_.terrain_height_scale;
    }

    recompute_normals_and_slopes(pool);
    compute_geothermal_field(pool);
    compute_base_temperature(pool);
    recompute_rivers_moisture_and_biomes();
    recompute_rock_and_base_light();
    generate_hybrid_flow(pool);
    init_weather();
    update_cycle(0);

    // Initialize dynamic sunlight, temperature, nutrients, and biome-matched plant biomass.
    // Scale per-cell stocks & capacities by cell_area_scale() so ecosystem carrying capacity
    // scales proportionally with world area (world_width * world_height) regardless of grid resolution.
    const float sea_z = base_sea_level_z();
    const float area_scale = cell_area_scale();
    const float cap = config_.plant_carrying_capacity * area_scale;
    for (size_t i = 0; i < n; ++i) {
        sunlight_[i] = base_light_[i] * cycle_.global_sunlight;
        temperature_[i] = base_temperature_[i] + cycle_.global_temp_offset;
        dissolved_nutrient_[i] = config_.initial_dissolved_nutrient * area_scale;
        detritus_[i] = 0.0f;

        const BiomeType b = static_cast<BiomeType>(biome_[i]);
        const float local_cap = cap * biome_carrying_capacity_scale(b);
        const float temp_suit = temperature_suitability(base_temperature_[i]);
        const float eco_factor = (elevation_[i] < sea_z)
            ? (base_light_[i] * temp_suit * biome_fertility_scale(b))
            : (moisture_[i] * base_light_[i] * temp_suit * std::clamp(1.0f - 0.65f * slope_[i], 0.15f, 1.0f) *
               biome_fertility_scale(b));
        plant_biomass_[i] = std::min(
            local_cap,
            config_.initial_plant_biomass * area_scale * std::clamp(eco_factor, 0.05f, 1.25f)
        );
    }
}

void FieldGrid::generate_preset_heightfield(std::vector<float>& norm_h, ThreadPool* pool) {
    const uint64_t terrain_seed = derive_seed(config_.seed, 101ULL, 0xBEEFULL);
    const uint64_t detail_seed = derive_seed(config_.seed, 103ULL, 0xD37AULL);
    Rng rng(derive_seed(config_.seed, 107ULL, 0x151AULL));

    // Seeded macro-layout parameters per preset so different seeds yield distinct worlds.
    struct IslandSeed {
        float cx;
        float cy;
        float rx;
        float ry;
        float peak;
    };
    std::array<IslandSeed, 5> islands{};
    for (size_t k = 0; k < islands.size(); ++k) {
        const float angle = (static_cast<float>(k) / static_cast<float>(islands.size())) * kTwoPi +
                            rng.uniform_f32(-0.45f, 0.45f);
        const float dist = (k == 0) ? rng.uniform_f32(0.04f, 0.16f) : rng.uniform_f32(0.24f, 0.44f);
        islands[k] = {
            0.5f + std::cos(angle) * dist,
            0.5f + std::sin(angle) * dist,
            rng.uniform_f32(0.14f, 0.25f),
            rng.uniform_f32(0.14f, 0.25f),
            (k == 0) ? rng.uniform_f32(0.55f, 0.72f) : rng.uniform_f32(0.36f, 0.56f),
        };
    }

    const float atoll_breach_angle = rng.uniform_f32(0.0f, kTwoPi);
    const float canyon_phase = rng.uniform_f32(0.0f, kTwoPi);
    const float canyon_dir_sign = rng.next_f32() < 0.5f ? 1.0f : -1.0f;

    struct LakeSeed {
        float cx;
        float cy;
        float r;
        float depth;
    };
    const std::array<LakeSeed, 3> alpine_lakes = {{
        {0.50f + rng.uniform_f32(-0.10f, 0.10f), 0.50f + rng.uniform_f32(-0.10f, 0.10f), rng.uniform_f32(0.16f, 0.21f), 0.48f},
        {0.31f + rng.uniform_f32(-0.06f, 0.06f), 0.36f + rng.uniform_f32(-0.06f, 0.06f), rng.uniform_f32(0.11f, 0.15f), 0.40f},
        {0.68f + rng.uniform_f32(-0.06f, 0.06f), 0.64f + rng.uniform_f32(-0.06f, 0.06f), rng.uniform_f32(0.11f, 0.15f), 0.40f},
    }};

    // Continent tectonic plate seeds, mountain spine orientation, inland sea & offshore barrier islands.
    const float cont_cx = 0.50f + rng.uniform_f32(-0.07f, 0.07f);
    const float cont_cy = 0.50f + rng.uniform_f32(-0.07f, 0.07f);
    const float spine_angle = rng.uniform_f32(-0.75f, 0.75f);
    const float spine_cos = std::cos(spine_angle);
    const float spine_sin = std::sin(spine_angle);
    const float spine_shift = rng.uniform_f32(-0.10f, 0.10f);
    const float inland_cx = cont_cx + rng.uniform_f32(-0.16f, 0.16f);
    const float inland_cy = cont_cy + rng.uniform_f32(-0.14f, 0.14f);
    const float inland_r = rng.uniform_f32(0.09f, 0.15f);

    // Biome-specific micro-habitat refugia seeds (oases, calderas, waterholes, seamounts).
    const std::array<LakeSeed, 3> refugia_pockets = {{
        {0.34f + rng.uniform_f32(-0.08f, 0.08f), 0.42f + rng.uniform_f32(-0.08f, 0.08f), rng.uniform_f32(0.08f, 0.13f), 0.34f},
        {0.66f + rng.uniform_f32(-0.08f, 0.08f), 0.58f + rng.uniform_f32(-0.08f, 0.08f), rng.uniform_f32(0.07f, 0.12f), 0.30f},
        {0.50f + rng.uniform_f32(-0.12f, 0.12f), 0.28f + rng.uniform_f32(-0.06f, 0.06f), rng.uniform_f32(0.06f, 0.10f), 0.28f},
    }};

    const BiomeProfile bp = biome_profile(config_.biome_target);
    const float sea_norm = config_.sea_level;
    const float world_scale_blend = std::clamp(
        (std::min(config_.world_width, config_.world_height) - 1024.0f) / 3072.0f,
        0.0f,
        1.0f
    );

    auto gen_rows = [&](size_t y_beg, size_t y_end) {
        for (size_t yu = y_beg; yu < y_end; ++yu) {
            const uint32_t y = static_cast<uint32_t>(yu);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
            const float dy = 2.0f * v - 1.0f;
            const float wy = v * config_.world_height;

            for (uint32_t x = 0; x < width_; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
            const float dx = 2.0f * u - 1.0f;
            const float wx = u * config_.world_width;
            const float r = std::sqrt(dx * dx + dy * dy);
            const float edge_dist = std::min({u, 1.0f - u, v, 1.0f - v});
            const size_t idx = static_cast<size_t>(y) * width_ + x;

            const float macro_uv = domain_warped_fbm(u, v, 3.2f, 5, 0.55f, terrain_seed);
            const float ridge_uv = domain_warped_ridged(u, v, 3.6f, 4, 0.45f, detail_seed);
            const float micro_uv = (fbm_2d(u * 10.0f, v * 10.0f, 3, derive_seed(detail_seed, 9ULL, 0x9999ULL)) - 0.5f) * 0.07f;

            // Multi-scale world-space noise layers so 4096x4096+ maps develop finer coves,
            // tectonic sub-ranges, dunes, bommies & crags instead of stretching 2048 shapes.
            const float ws_tectonic = domain_warped_fbm(
                wx / 1450.0f, wy / 1450.0f, 1.0f, 4, 0.48f, derive_seed(terrain_seed, 301ULL, 0x7EC7ULL)
            );
            const float ws_ridge = domain_warped_ridged(
                wx / 640.0f, wy / 640.0f, 1.0f, 4, 0.42f, derive_seed(detail_seed, 302ULL, 0x81D6ULL)
            );
            const float ws_meso = fbm_2d(
                wx / 260.0f, wy / 260.0f, 3, derive_seed(detail_seed, 303ULL, 0x3E50ULL)
            ) - 0.5f;
            const float ws_crag = fbm_2d(
                wx / 90.0f, wy / 90.0f, 2, derive_seed(detail_seed, 304ULL, 0xC8A6ULL)
            ) - 0.5f;

            const float macro = macro_uv * (1.0f - 0.35f * world_scale_blend) + ws_tectonic * (0.35f * world_scale_blend);
            const float ridge = ridge_uv * (1.0f - 0.40f * world_scale_blend) + ws_ridge * (0.40f * world_scale_blend);
            const float micro = micro_uv + (0.045f * ws_meso + 0.025f * ws_crag) * world_scale_blend;

            float h = 0.5f;

            switch (config_.map_preset) {
                case MapPreset::Archipelago: {
                    float island_lift = 0.0f;
                    for (const IslandSeed& isl : islands) {
                        const float ix = (u - isl.cx) / isl.rx;
                        const float iy = (v - isl.cy) / isl.ry;
                        const float d2 = ix * ix + iy * iy;
                        const float g = std::exp(-d2 * 1.45f) * isl.peak;
                        island_lift = std::max(island_lift, g);
                    }
                    // Natural outer ocean framing so islands never touch/clip world borders.
                    const float ocean_frame = smoothstep_range(0.98f, 0.58f, r) *
                                              smoothstep_range(0.02f, 0.14f, edge_dist);
                    const float land_shape = 0.16f + (island_lift * 0.72f + macro * 0.36f + ridge * 0.24f) * ocean_frame;
                    h = land_shape + micro * ocean_frame;
                    break;
                }

                case MapPreset::RiverDelta: {
                    // Northern highland mountains (v near 0) sloping down into alluvial delta & southern sea (v near 1).
                    const float slope_north_south = 1.0f - smoothstep_range(0.05f, 0.86f, v);
                    const float north_mountains = smoothstep_range(0.45f, 0.06f, v) * (0.28f + 0.34f * ridge);
                    // Slight east-west valley funneling toward central braided delta.
                    const float valley_x = std::abs(u - 0.5f);
                    const float side_hills = smoothstep_range(0.22f, 0.48f, valley_x) *
                                             smoothstep_range(0.75f, 0.15f, v) * 0.18f;
                    // Domain-warped main river channel + distributary branches carving from north to south.
                    const float warp = (fbm_2d(u * 3.5f, v * 3.5f, 3, derive_seed(terrain_seed, 71ULL, 0x1234ULL)) - 0.5f) * 0.22f;
                    const float main_dist = std::abs((u + warp) - 0.5f);
                    const float branch_offset = 0.16f * smoothstep_range(0.42f, 0.80f, v);
                    const float branch_l = std::abs((u + warp * 0.7f) - (0.5f - branch_offset));
                    const float branch_r = std::abs((u + warp * 0.7f) - (0.5f + branch_offset));
                    const float chan_d = std::min({main_dist, branch_l + 0.04f, branch_r + 0.04f});
                    const float channel_carve = (1.0f - smoothstep_range(0.015f, 0.10f, chan_d)) *
                                                smoothstep_range(0.08f, 0.30f, v) * 0.15f;
                    // Deepen southern ocean border cleanly.
                    const float south_sea = smoothstep_range(0.72f, 0.96f, v) * 0.24f;

                    h = 0.20f + 0.44f * slope_north_south + north_mountains + side_hills +
                        (macro - 0.45f) * 0.24f - channel_carve - south_sea + micro;
                    break;
                }

                case MapPreset::VolcanicAtoll: {
                    const float angle = std::atan2(dy, dx);
                    const float warp_r = r + (macro - 0.5f) * 0.18f;
                    // Caldera ring peak around warp_r = 0.44.
                    const float ring_dist = std::abs(warp_r - 0.44f);
                    const float caldera_ring = std::exp(-(ring_dist * ring_dist) / (2.0f * 0.135f * 0.135f)) *
                                               (0.58f + 0.28f * ridge);
                    // Carved volcanic breach channel connecting central lagoon to outer ocean.
                    const float ang_diff = std::abs(wrap_angle(angle - atoll_breach_angle));
                    const float breach = (1.0f - smoothstep_range(0.08f, 0.34f, ang_diff)) *
                                         smoothstep_range(0.18f, 0.32f, warp_r) *
                                         smoothstep_range(0.72f, 0.52f, warp_r);
                    // Sheltered turquoise lagoon inside ring + small central volcanic vent shoal.
                    const float lagoon_bowl = (1.0f - smoothstep_range(0.18f, 0.38f, warp_r)) * 0.14f;
                    const float central_islet = std::exp(-(warp_r * warp_r) / (2.0f * 0.075f * 0.075f)) * 0.24f;
                    // Outer ocean dropoff.
                    const float outer_ocean = smoothstep_range(0.95f, 0.55f, r) *
                                              smoothstep_range(0.02f, 0.12f, edge_dist);
                    h = 0.14f + (0.14f + caldera_ring * (1.0f - 0.72f * breach) - lagoon_bowl + central_islet +
                                 (macro - 0.45f) * 0.18f) * outer_ocean + micro * outer_ocean;
                    break;
                }

                case MapPreset::AlpineLakes: {
                    // Natural outer mountain basin rim framing the entire world.
                    const float rim = smoothstep_range(0.24f, 0.03f, edge_dist);
                    const float base_mountains = 0.46f + 0.34f * ridge + 0.16f * (macro - 0.5f) + 0.30f * rim;
                    // Carve 3 deep glacial alpine lakes in the interior basin.
                    float lake_carve = 0.0f;
                    for (const LakeSeed& lk : alpine_lakes) {
                        const float ldx = u - lk.cx + (macro - 0.5f) * 0.07f;
                        const float ldy = v - lk.cy + (ridge - 0.5f) * 0.05f;
                        const float ld = std::sqrt(ldx * ldx + ldy * ldy) / lk.r;
                        const float bowl = (1.0f - smoothstep_range(0.25f, 1.15f, ld)) * lk.depth;
                        lake_carve = std::max(lake_carve, bowl);
                    }
                    h = base_mountains - lake_carve * (1.0f - 0.85f * rim) + micro;
                    break;
                }

                case MapPreset::CanyonOasis: {
                    // Winding domain-warped river canyon slicing through arid sandstone mesas.
                    const float warp = (fbm_2d(u * 2.8f, v * 2.8f, 3, derive_seed(terrain_seed, 88ULL, 0xCA05ULL)) - 0.5f) * 0.28f;
                    const float canyon_center_y = 0.5f + canyon_dir_sign * 0.16f * std::sin(kTwoPi * u * 1.15f + canyon_phase) + warp;
                    const float canyon_dist = std::abs(v - canyon_center_y);
                    // Central oasis lake widening along the canyon floor.
                    const float oasis_r = std::hypot(u - 0.5f, v - canyon_center_y);
                    const float oasis_widen = std::exp(-(oasis_r * oasis_r) / (2.0f * 0.16f * 0.16f)) * 0.10f;
                    const float canyon_wall = smoothstep_range(0.05f + oasis_widen, 0.18f + oasis_widen, canyon_dist);
                    // High sandstone plateau with natural terraced mesa steps.
                    const float raw_plateau = 0.64f + 0.18f * macro + 0.14f * ridge;
                    const float terraced = std::floor(raw_plateau * 7.0f) / 7.0f * 0.45f + raw_plateau * 0.55f;
                    // Outer canyon rim lift frames the world cleanly.
                    const float border_mesa = smoothstep_range(0.14f, 0.02f, edge_dist) * 0.10f;
                    const float canyon_floor = 0.25f + 0.13f * macro - 0.10f * std::exp(-(oasis_r * oasis_r) / (2.0f * 0.13f * 0.13f));
                    h = canyon_floor + (terraced + border_mesa - canyon_floor) * canyon_wall + micro * 0.7f;
                    break;
                }

                case MapPreset::Continent: {
                    // Multi-plate continental landmass with indented bays/peninsulas, tectonic mountain spine,
                    // rain-shadow interior basins, an inland sea/lake, and offshore reef barrier islands.
                    const float cu = (u - cont_cx) / 0.42f;
                    const float cv = (v - cont_cy) / 0.40f;
                    const float cr = std::sqrt(cu * cu + cv * cv) + (macro - 0.5f) * 0.44f + ws_meso * 0.12f;
                    const float ocean_frame = smoothstep_range(0.02f, 0.13f, edge_dist);
                    const float cont_plate = (1.0f - smoothstep_range(0.42f, 1.04f, cr)) * ocean_frame;

                    // Offshore barrier islands & reef shelf around the continental margin.
                    float barrier = 0.0f;
                    for (size_t k = 1; k < islands.size(); ++k) {
                        const IslandSeed& isl = islands[k];
                        const float ix = (u - isl.cx) / (isl.rx * 0.75f);
                        const float iy = (v - isl.cy) / (isl.ry * 0.75f);
                        const float g = std::exp(-(ix * ix + iy * iy) * 2.1f) * (isl.peak * 0.55f);
                        barrier = std::max(barrier, g);
                    }
                    barrier *= ocean_frame;

                    // Interior tectonic mountain spine running across the continent (generates real rain shadows).
                    const float rot_x = (u - cont_cx) * spine_cos - (v - cont_cy) * spine_sin;
                    const float rot_y = (u - cont_cx) * spine_sin + (v - cont_cy) * spine_cos;
                    const float spine_d = std::abs(rot_x - spine_shift + (macro - 0.5f) * 0.12f);
                    const float spine_len = 1.0f - smoothstep_range(0.18f, 0.42f, std::abs(rot_y));
                    const float spine_lift = std::exp(-(spine_d * spine_d) / (2.0f * 0.085f * 0.085f)) *
                                             spine_len * (0.12f + 0.18f * ridge) * cont_plate;

                    // Interior lowland basin / inland lake so freshwater habitats thrive deep inland.
                    const float ld = std::hypot(u - inland_cx, v - inland_cy) / inland_r;
                    const float inland_basin = (1.0f - smoothstep_range(0.22f, 1.15f, ld + ws_meso * 0.25f)) *
                                               0.20f * smoothstep_range(0.35f, 0.80f, cont_plate);

                    const float base_shelf = 0.12f + 0.14f * ws_tectonic * ocean_frame;
                    const float plate_body = cont_plate * (0.28f + 0.18f * macro + 0.10f * ridge);
                    const float barrier_body = barrier * (0.58f + 0.26f * macro);
                    const float land_body = std::max(plate_body, barrier_body);
                    h = base_shelf + land_body + spine_lift - inland_basin + micro * (0.4f + 0.6f * ocean_frame);
                    break;
                }
            }

            // Apply biome-targeted procedural landform shaping when a specific biome is requested.
            if (config_.biome_target != BiomeTarget::Diverse) {
                float shaped = sea_norm + (h - sea_norm) * bp.relief_scale + bp.sea_bias;
                switch (config_.biome_target) {
                    case BiomeTarget::DeepSea: {
                        // Abyssal trenches + pelagic seamounts with rare rocky islets.
                        const float seamount = std::pow(std::clamp(ridge, 0.0f, 1.0f), 3.6f) * 0.38f;
                        const float trench = smoothstep_range(0.58f, 0.88f, ws_tectonic) * 0.14f;
                        shaped = std::min(shaped, sea_norm - 0.10f) - trench + seamount + 0.04f * ws_meso;
                        break;
                    }
                    case BiomeTarget::ShallowsReef: {
                        // Sunlit continental shelf + cellular coral bommies & tidal sand channels.
                        const float bommies = std::pow(std::clamp(ws_ridge, 0.0f, 1.0f), 2.0f) * 0.11f;
                        const float channel = (1.0f - smoothstep_range(0.02f, 0.10f, std::abs(ws_meso))) * 0.08f;
                        shaped = sea_norm - 0.055f + (h - 0.5f) * 0.22f + bommies - channel + 0.02f * ws_crag;
                        break;
                    }
                    case BiomeTarget::BeachMarsh: {
                        // Barrier sandbars, salt marshes & tidal lagoons hovering right around sea level.
                        const float sandbar = 0.055f * std::sin(wx / 170.0f + macro * 5.0f);
                        const float tidal_cut = (1.0f - smoothstep_range(0.02f, 0.09f, std::abs(ws_meso))) * 0.085f;
                        shaped = sea_norm + 0.045f + (h - 0.5f) * 0.18f + sandbar - tidal_cut + 0.02f * ws_crag;
                        break;
                    }
                    case BiomeTarget::Meadow: {
                        // Gentle pastoral hills with meandering creek valleys & occasional ponds.
                        const float rolling = (macro - 0.5f) * 0.18f + ws_meso * 0.05f;
                        float pond = 0.0f;
                        for (const LakeSeed& pk : refugia_pockets) {
                            const float d = std::hypot(u - pk.cx, v - pk.cy) / (pk.r * 0.85f);
                            pond = std::max(pond, (1.0f - smoothstep_range(0.25f, 1.05f, d)) * 0.24f);
                        }
                        shaped = sea_norm + 0.18f + (h - 0.5f) * 0.30f + rolling - pond;
                        break;
                    }
                    case BiomeTarget::Forest: {
                        // Undulating forested ridges, sheltered valleys & headwater creeks.
                        const float hills = (macro - 0.45f) * 0.22f + ridge * 0.16f + ws_meso * 0.06f;
                        const float creek = (1.0f - smoothstep_range(0.015f, 0.08f, std::abs(ws_tectonic - 0.5f))) * 0.16f;
                        shaped = sea_norm + 0.21f + (h - 0.5f) * 0.36f + hills - creek;
                        break;
                    }
                    case BiomeTarget::Desert: {
                        // Wind-sculpted barchan dune waves, sandstone mesa steps & sunken oasis pools.
                        const float dune_phase = wx / 68.0f + wy / 175.0f + macro * 4.5f;
                        const float dunes = 0.045f * std::sin(dune_phase) + 0.022f * std::sin(dune_phase * 2.1f + 0.8f);
                        const float raw_mesa = sea_norm + 0.20f + (h - 0.5f) * 0.36f + 0.14f * ridge;
                        const float mesa = std::floor(raw_mesa * 8.0f) / 8.0f * 0.35f + raw_mesa * 0.65f;
                        float oasis = 0.0f;
                        for (size_t k = 0; k < 2; ++k) {
                            const LakeSeed& pk = refugia_pockets[k];
                            const float d = std::hypot(u - pk.cx, v - pk.cy) / (pk.r * 0.78f);
                            oasis = std::max(oasis, (1.0f - smoothstep_range(0.20f, 1.05f, d)) * 0.32f);
                        }
                        shaped = mesa + dunes - oasis + 0.02f * ws_crag;
                        break;
                    }
                    case BiomeTarget::Alpine: {
                        // Glaciated mountain ridges, cirques & emerald glacial tarn lakes.
                        float tarn = 0.0f;
                        for (const LakeSeed& pk : refugia_pockets) {
                            const float d = std::hypot(u - pk.cx, v - pk.cy) / (pk.r * 0.90f);
                            tarn = std::max(tarn, (1.0f - smoothstep_range(0.20f, 1.05f, d)) * 0.42f);
                        }
                        shaped = sea_norm + 0.34f + (h - 0.5f) * 0.38f + 0.26f * ridge - tarn + 0.04f * ws_crag;
                        break;
                    }
                    case BiomeTarget::Swamp: {
                        // Low alluvial bayou flats crisscrossed by sinuous channels & cypress hummocks.
                        const float bayou_field = domain_warped_fbm(wx / 320.0f, wy / 320.0f, 1.0f, 3, 0.75f, derive_seed(terrain_seed, 515ULL, 0x5A3FULL));
                        const float channel = (1.0f - smoothstep_range(0.015f, 0.075f, std::abs(bayou_field - 0.5f))) * 0.14f;
                        const float hummock = std::max(0.0f, ws_crag) * 0.09f;
                        shaped = sea_norm + 0.085f + (h - 0.5f) * 0.14f + hummock - channel;
                        break;
                    }
                    case BiomeTarget::Savanna: {
                        // Broad sunlit plateaus punctuated by steep granite kopjes & scattered waterholes.
                        const float kopje = std::pow(std::clamp(ws_ridge, 0.0f, 1.0f), 3.4f) * 0.24f;
                        float waterhole = 0.0f;
                        for (const LakeSeed& pk : refugia_pockets) {
                            const float d = std::hypot(u - pk.cx, v - pk.cy) / (pk.r * 0.72f);
                            waterhole = std::max(waterhole, (1.0f - smoothstep_range(0.22f, 1.05f, d)) * 0.26f);
                        }
                        shaped = sea_norm + 0.17f + (h - 0.5f) * 0.22f + kopje - waterhole + 0.03f * ws_meso;
                        break;
                    }
                    case BiomeTarget::Tundra: {
                        // Permafrost moraine flats dotted with thermokarst kettle ponds.
                        const float kettle = smoothstep_range(-0.18f, -0.34f, ws_meso) * 0.22f;
                        const float moraine = ridge * 0.12f + (macro - 0.5f) * 0.14f;
                        shaped = sea_norm + 0.15f + (h - 0.5f) * 0.22f + moraine - kettle + 0.025f * ws_crag;
                        break;
                    }
                    case BiomeTarget::Volcanic: {
                        // Shield caldera ridges, stepped basalt lava terraces, fissure rifts & crater pools.
                        const float raw_v = sea_norm + 0.20f + (h - 0.45f) * 0.42f + 0.26f * ridge;
                        const float basalt_steps = std::floor(raw_v * 9.0f) / 9.0f * 0.32f + raw_v * 0.68f;
                        const float rift = (1.0f - smoothstep_range(0.015f, 0.065f, std::abs(ws_tectonic - 0.5f))) * 0.18f;
                        float crater = 0.0f;
                        for (size_t k = 0; k < 2; ++k) {
                            const LakeSeed& pk = refugia_pockets[k];
                            const float d = std::hypot(u - pk.cx, v - pk.cy) / (pk.r * 0.85f);
                            const float rim = std::exp(-((d - 0.85f) * (d - 0.85f)) / 0.14f) * 0.16f;
                            const float bowl = (1.0f - smoothstep_range(0.18f, 0.78f, d)) * 0.30f;
                            crater += rim - bowl;
                        }
                        shaped = basalt_steps + crater - rift + 0.04f * ws_crag;
                        break;
                    }
                    case BiomeTarget::Diverse:
                        break;
                }
                h = shaped;
            }

            norm_h[idx] = std::clamp(h, 0.02f, 0.98f);
        }
        }
    };
    if (pool != nullptr && height_ >= 32U) {
        pool->parallel_for(0, height_, 8U, gen_rows);
    } else {
        gen_rows(0, height_);
    }
}

void FieldGrid::compute_geothermal_field(ThreadPool* pool) {
    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    geothermal_.assign(n, 0.0f);
    if (n == 0U) {
        return;
    }

    const uint64_t geo_seed = derive_seed(config_.seed, 251ULL, 0x6E07ULL);
    const BiomeProfile bp = biome_profile(config_.biome_target);
    const float sea_z = base_sea_level_z();
    const float h_scale = std::max(config_.terrain_height_scale, 1e-4f);
    const float land_span = std::max(h_scale - sea_z, 1e-4f);

    auto geo_rows = [&](size_t y_beg, size_t y_end) {
        for (size_t yu = y_beg; yu < y_end; ++yu) {
            const uint32_t y = static_cast<uint32_t>(yu);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
            const float wy = v * config_.world_height;
            const float dy = 2.0f * v - 1.0f;

            for (uint32_t x = 0; x < width_; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
                const float wx = u * config_.world_width;
                const float dx = 2.0f * u - 1.0f;
                const size_t idx = static_cast<size_t>(y) * width_ + x;

                const float hotspot_n = domain_warped_ridged(
                    wx / 720.0f + 1.3f, wy / 720.0f + 2.7f, 1.0f, 3, 0.35f, geo_seed
                );
                const float vent_n = fbm_2d(wx / 220.0f, wy / 220.0f, 3, derive_seed(geo_seed, 19ULL, 0xF12EULL));
                const float z = elevation_[idx];
                const float alt_norm = std::max(0.0f, (z - sea_z) / land_span);

                float g = 0.0f;
                if (config_.biome_target == BiomeTarget::Volcanic) {
                    g = std::clamp(0.42f + 0.52f * hotspot_n + 0.25f * slope_[idx] + 0.20f * (vent_n - 0.5f), 0.0f, 1.0f);
                } else {
                    // VolcanicAtoll naturally hosts volcanic caldera/central vent geothermal activity.
                    if (config_.map_preset == MapPreset::VolcanicAtoll) {
                        const float r = std::sqrt(dx * dx + dy * dy);
                        const float ring = std::exp(-((r - 0.44f) * (r - 0.44f)) / (2.0f * 0.14f * 0.14f));
                        const float core = std::exp(-(r * r) / (2.0f * 0.12f * 0.12f));
                        g = std::max(g, (0.48f * ring + 0.65f * core) * (0.65f + 0.55f * hotspot_n));
                    }
                    // Natural rare volcanic hotspots on high steep tectonic peaks & deep-sea vents.
                    if (z >= sea_z) {
                        const float peak_hot = smoothstep_range(0.68f, 0.90f, hotspot_n) *
                                               smoothstep_range(0.28f, 0.65f, alt_norm);
                        g = std::max(g, peak_hot * (0.72f + 0.35f * slope_[idx]));
                    } else {
                        const float vent_hot = smoothstep_range(0.74f, 0.92f, hotspot_n) * (0.55f + 0.45f * bp.geothermal_boost);
                        g = std::max(g, vent_hot);
                    }
                }
                geothermal_[idx] = std::clamp(g, 0.0f, 1.0f);
            }
        }
    };
    if (pool != nullptr && height_ >= 32U) {
        pool->parallel_for(0, height_, 8U, geo_rows);
    } else {
        geo_rows(0, height_);
    }
}

void FieldGrid::apply_hydraulic_erosion(std::vector<float>& norm_h) {
    if (config_.erosion_droplets == 0U || width_ < 4U || height_ < 4U) {
        return;
    }

    // Scale droplet count proportionally to grid cell count relative to 128x128 so erosion
    // intensity stays physically consistent across small test grids and full-size 256x256+ worlds.
    const uint64_t cells = static_cast<uint64_t>(width_) * static_cast<uint64_t>(height_);
    const uint64_t scaled = (static_cast<uint64_t>(config_.erosion_droplets) * cells) / (128ULL * 128ULL);
    const uint64_t max_droplets = std::min<uint64_t>(static_cast<uint64_t>(config_.erosion_droplets) * 4ULL, 64000ULL);
    const uint32_t droplets = static_cast<uint32_t>(
        std::clamp<uint64_t>(scaled, std::min<uint64_t>(config_.erosion_droplets, 256ULL), std::max<uint64_t>(config_.erosion_droplets, max_droplets))
    );

    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);
    const float sea_norm = config_.sea_level;

    // Normalized 3x3 erosion brush weights (center + 4 axial + 4 diagonal, sum == 1).
    static constexpr int kOffX[9] = {0, -1, 1, 0, 0, -1, 1, -1, 1};
    static constexpr int kOffY[9] = {0, 0, 0, -1, 1, -1, -1, 1, 1};
    static constexpr float kBrushW[9] = {
        0.34f,
        0.11f, 0.11f, 0.11f, 0.11f,
        0.055f, 0.055f, 0.055f, 0.055f
    };

    Rng rng(derive_seed(config_.seed, 404ULL, 0xE205ULL));

    constexpr int kMaxSteps = 48;
    constexpr float kInertia = 0.25f;
    constexpr float kSedimentCapFactor = 3.5f;
    constexpr float kMinSedimentCap = 0.004f;
    constexpr float kErodeSpeed = 0.26f;
    constexpr float kDepositSpeed = 0.28f;
    constexpr float kEvaporateSpeed = 0.025f;
    constexpr float kGravityE = 4.0f;

    const float min_cell = std::min(cell_w_, cell_h_);
    const float step_scale_x = min_cell / std::max(cell_w_, 1e-4f);
    const float step_scale_y = min_cell / std::max(cell_h_, 1e-4f);

    auto sample_h_and_grad = [&](float px, float py, float& out_h, float& gx, float& gy) noexcept {
        int x0 = 0;
        int y0 = 0;
        int x1 = 0;
        int y1 = 0;
        float u = 0.0f;
        float v = 0.0f;
        if (toroidal) {
            const float wx = wrap_coord(px, static_cast<float>(w));
            const float wy = wrap_coord(py, static_cast<float>(h));
            x0 = std::clamp(static_cast<int>(std::floor(wx)), 0, w - 1);
            y0 = std::clamp(static_cast<int>(std::floor(wy)), 0, h - 1);
            x1 = (x0 + 1 < w) ? (x0 + 1) : 0;
            y1 = (y0 + 1 < h) ? (y0 + 1) : 0;
            u = std::clamp(wx - static_cast<float>(x0), 0.0f, 1.0f);
            v = std::clamp(wy - static_cast<float>(y0), 0.0f, 1.0f);
        } else {
            x0 = std::clamp(static_cast<int>(std::floor(px)), 0, w - 2);
            y0 = std::clamp(static_cast<int>(std::floor(py)), 0, h - 2);
            x1 = x0 + 1;
            y1 = y0 + 1;
            u = std::clamp(px - static_cast<float>(x0), 0.0f, 1.0f);
            v = std::clamp(py - static_cast<float>(y0), 0.0f, 1.0f);
        }

        const float h00 = norm_h[static_cast<size_t>(y0) * width_ + static_cast<size_t>(x0)];
        const float h10 = norm_h[static_cast<size_t>(y0) * width_ + static_cast<size_t>(x1)];
        const float h01 = norm_h[static_cast<size_t>(y1) * width_ + static_cast<size_t>(x0)];
        const float h11 = norm_h[static_cast<size_t>(y1) * width_ + static_cast<size_t>(x1)];

        // World-space isotropic slope gradient (equals cell gradient when cell_w_ == cell_h_).
        gx = ((h10 - h00) * (1.0f - v) + (h11 - h01) * v) * step_scale_x;
        gy = ((h01 - h00) * (1.0f - u) + (h11 - h10) * u) * step_scale_y;
        out_h = (h00 * (1.0f - u) + h10 * u) * (1.0f - v) + (h01 * (1.0f - u) + h11 * u) * v;
    };

    for (uint32_t d = 0; d < droplets; ++d) {
        float px = toroidal
            ? rng.uniform_f32(0.0f, static_cast<float>(w))
            : rng.uniform_f32(1.0f, static_cast<float>(w - 2));
        float py = toroidal
            ? rng.uniform_f32(0.0f, static_cast<float>(h))
            : rng.uniform_f32(1.0f, static_cast<float>(h - 2));
        float dir_x = 0.0f;
        float dir_y = 0.0f;
        float speed = 1.0f;
        float water = 1.0f;
        float sediment = 0.0f;

        for (int step = 0; step < kMaxSteps; ++step) {
            int node_x = 0;
            int node_y = 0;
            int next_x = 0;
            int next_y = 0;
            float cell_u = 0.0f;
            float cell_v = 0.0f;
            if (toroidal) {
                const float wx = wrap_coord(px, static_cast<float>(w));
                const float wy = wrap_coord(py, static_cast<float>(h));
                node_x = std::clamp(static_cast<int>(std::floor(wx)), 0, w - 1);
                node_y = std::clamp(static_cast<int>(std::floor(wy)), 0, h - 1);
                next_x = (node_x + 1 < w) ? (node_x + 1) : 0;
                next_y = (node_y + 1 < h) ? (node_y + 1) : 0;
                cell_u = std::clamp(wx - static_cast<float>(node_x), 0.0f, 1.0f);
                cell_v = std::clamp(wy - static_cast<float>(node_y), 0.0f, 1.0f);
            } else {
                node_x = std::clamp(static_cast<int>(std::floor(px)), 0, w - 2);
                node_y = std::clamp(static_cast<int>(std::floor(py)), 0, h - 2);
                next_x = node_x + 1;
                next_y = node_y + 1;
                cell_u = std::clamp(px - static_cast<float>(node_x), 0.0f, 1.0f);
                cell_v = std::clamp(py - static_cast<float>(node_y), 0.0f, 1.0f);
            }

            float old_h = 0.0f;
            float grad_x = 0.0f;
            float grad_y = 0.0f;
            sample_h_and_grad(px, py, old_h, grad_x, grad_y);

            dir_x = dir_x * kInertia - grad_x * (1.0f - kInertia);
            dir_y = dir_y * kInertia - grad_y * (1.0f - kInertia);
            const float dlen = std::sqrt(dir_x * dir_x + dir_y * dir_y);
            if (dlen <= 1e-6f) {
                const float angle = rng.uniform_f32(0.0f, kTwoPi);
                dir_x = std::cos(angle);
                dir_y = std::sin(angle);
            } else {
                dir_x /= dlen;
                dir_y /= dlen;
            }

            const float nx = px + dir_x * step_scale_x;
            const float ny = py + dir_y * step_scale_y;
            if (!toroidal && (nx < 1.0f || nx >= static_cast<float>(w - 2) ||
                              ny < 1.0f || ny >= static_cast<float>(h - 2))) {
                break;
            }

            float wrapped_nx = nx;
            float wrapped_ny = ny;
            if (toroidal) {
                wrapped_nx = wrap_coord(nx, static_cast<float>(w));
                wrapped_ny = wrap_coord(ny, static_cast<float>(h));
            }

            float new_h = 0.0f;
            float dummy_gx = 0.0f;
            float dummy_gy = 0.0f;
            sample_h_and_grad(wrapped_nx, wrapped_ny, new_h, dummy_gx, dummy_gy);

            const float delta_h = new_h - old_h;
            const float capacity = std::max(-delta_h * speed * water * kSedimentCapFactor, kMinSedimentCap);

            if (sediment > capacity || delta_h > 0.0f) {
                const float deposit = (delta_h > 0.0f)
                    ? std::min(delta_h, sediment)
                    : (sediment - capacity) * kDepositSpeed;
                sediment -= deposit;

                const size_t i00 = static_cast<size_t>(node_y) * width_ + static_cast<size_t>(node_x);
                const size_t i10 = static_cast<size_t>(node_y) * width_ + static_cast<size_t>(next_x);
                const size_t i01 = static_cast<size_t>(next_y) * width_ + static_cast<size_t>(node_x);
                const size_t i11 = static_cast<size_t>(next_y) * width_ + static_cast<size_t>(next_x);

                norm_h[i00] = std::min(1.0f, norm_h[i00] + deposit * (1.0f - cell_u) * (1.0f - cell_v));
                norm_h[i10] = std::min(1.0f, norm_h[i10] + deposit * cell_u * (1.0f - cell_v));
                norm_h[i01] = std::min(1.0f, norm_h[i01] + deposit * (1.0f - cell_u) * cell_v);
                norm_h[i11] = std::min(1.0f, norm_h[i11] + deposit * cell_u * cell_v);
            } else {
                const float erode_amount = std::min((capacity - sediment) * kErodeSpeed, -delta_h);
                float actually_eroded = 0.0f;
                for (int k = 0; k < 9; ++k) {
                    const int ex = node_x + kOffX[k];
                    const int ey = node_y + kOffY[k];
                    if (!toroidal && (ex < 0 || ex >= w || ey < 0 || ey >= h)) {
                        continue;
                    }
                    const size_t eidx = index_of(ex, ey);
                    const float delta = std::min(norm_h[eidx], erode_amount * kBrushW[k]);
                    norm_h[eidx] -= delta;
                    actually_eroded += delta;
                }
                sediment += actually_eroded;
            }

            // Downhill movement (delta_h < 0) accelerates droplet; uphill decelerates it.
            speed = std::sqrt(std::clamp(speed * speed - delta_h * kGravityE, 0.01f, 25.0f));
            water *= (1.0f - kEvaporateSpeed);
            px = wrapped_nx;
            py = wrapped_ny;

            // Deposit alluvial fan & terminate once droplet enters deep water.
            if (new_h < sea_norm - 0.03f) {
                if (sediment > 0.0f) {
                    const size_t dep_idx = index_of(static_cast<int>(std::floor(px)), static_cast<int>(std::floor(py)));
                    norm_h[dep_idx] = std::min(1.0f, norm_h[dep_idx] + sediment * 0.5f);
                }
                break;
            }
            if (water < 0.02f) {
                break;
            }
        }
    }
}

void FieldGrid::apply_thermal_relaxation(std::vector<float>& norm_h) {
    if (width_ < 4U || height_ < 4U) {
        return;
    }
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const size_t n = norm_h.size();
    const bool toroidal = (config_.topology == Topology::Toroidal);

    // Physical talus angle ~52 deg converted into per-axis normalized height difference per cell
    // so anisotropic grids relax at the same physical slope angle along X and Y.
    const float h_scale_safe = std::max(config_.terrain_height_scale, 1.0f);
    const float talus_x = std::clamp((1.25f * cell_w_) / h_scale_safe, 0.025f, 0.14f);
    const float talus_y = std::clamp((1.25f * cell_h_) / h_scale_safe, 0.025f, 0.14f);

    static constexpr int kDx[4] = {-1, 1, 0, 0};
    static constexpr int kDy[4] = {0, 0, -1, 1};
    const std::array<float, 4> talus_dir = {talus_x, talus_x, talus_y, talus_y};

    std::vector<float> delta(n, 0.0f);
    constexpr int kIterations = 6;
    for (int iter = 0; iter < kIterations; ++iter) {
        std::fill(delta.begin(), delta.end(), 0.0f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
                const float self_h = norm_h[idx];
                float max_excess = 0.0f;
                float sum_excess = 0.0f;
                std::array<float, 4> ex{};
                std::array<size_t, 4> nb_idx{};
                int count = 0;

                for (int k = 0; k < 4; ++k) {
                    const int nx = x + kDx[k];
                    const int ny = y + kDy[k];
                    if (!toroidal && (nx < 0 || nx >= w || ny < 0 || ny >= h)) {
                        continue;
                    }
                    const size_t nidx = index_of(nx, ny);
                    const float diff = self_h - norm_h[nidx];
                    if (diff > talus_dir[k]) {
                        const float excess = diff - talus_dir[k];
                        ex[count] = excess;
                        nb_idx[count] = nidx;
                        max_excess = std::max(max_excess, excess);
                        sum_excess += excess;
                        ++count;
                    }
                }

                if (count > 0 && sum_excess > 1e-6f) {
                    const float transfer = 0.32f * max_excess;
                    delta[idx] -= transfer;
                    for (int k = 0; k < count; ++k) {
                        delta[nb_idx[k]] += transfer * (ex[k] / sum_excess);
                    }
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            norm_h[i] = std::clamp(norm_h[i] + delta[i], 0.0f, 1.0f);
        }
    }
}

void FieldGrid::recompute_normals_and_slopes(ThreadPool* pool) {
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);

    normal_x_.resize(n);
    normal_y_.resize(n);
    normal_z_.resize(n);
    slope_.resize(n);

    auto calc_rows = [&](size_t y_beg, size_t y_end) {
        for (size_t yu = y_beg; yu < y_end; ++yu) {
            const int y = static_cast<int>(yu);
            const int ym = toroidal ? wrap_grid_index(y - 1, h) : std::max(0, y - 1);
            const int yp = toroidal ? wrap_grid_index(y + 1, h) : std::min(h - 1, y + 1);
            const float dy_span = (toroidal || (y > 0 && y + 1 < h)) ? (2.0f * cell_h_) : cell_h_;

            for (int x = 0; x < w; ++x) {
                const int xm = toroidal ? wrap_grid_index(x - 1, w) : std::max(0, x - 1);
                const int xp = toroidal ? wrap_grid_index(x + 1, w) : std::min(w - 1, x + 1);
                const float dx_span = (toroidal || (x > 0 && x + 1 < w)) ? (2.0f * cell_w_) : cell_w_;

                const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
                const float z_xm = elevation_[static_cast<size_t>(y) * width_ + static_cast<size_t>(xm)];
                const float z_xp = elevation_[static_cast<size_t>(y) * width_ + static_cast<size_t>(xp)];
                const float z_ym = elevation_[static_cast<size_t>(ym) * width_ + static_cast<size_t>(x)];
                const float z_yp = elevation_[static_cast<size_t>(yp) * width_ + static_cast<size_t>(x)];

                const float dz_dx = (z_xp - z_xm) / std::max(dx_span, 1e-4f);
                const float dz_dy = (z_yp - z_ym) / std::max(dy_span, 1e-4f);

                const Vec3 nrm = Vec3{-dz_dx, -dz_dy, 1.0f}.normalized({0.0f, 0.0f, 1.0f});
                normal_x_[idx] = nrm.x;
                normal_y_[idx] = nrm.y;
                normal_z_[idx] = nrm.z;
                slope_[idx] = std::clamp(std::sqrt(nrm.x * nrm.x + nrm.y * nrm.y), 0.0f, 1.0f);
            }
        }
    };
    if (pool != nullptr && height_ >= 64U) {
        pool->parallel_for(0, height_, 16U, calc_rows);
    } else {
        calc_rows(0, height_);
    }
}

void FieldGrid::compute_base_temperature(ThreadPool* pool) {
    const uint64_t temp_seed = derive_seed(config_.seed, 202ULL, 0xCAFEULL);
    const float sea_z = base_sea_level_z();
    const float h_scale = std::max(config_.terrain_height_scale, 1e-4f);

    auto temp_rows = [&](size_t y_beg, size_t y_end) {
        for (size_t yu = y_beg; yu < y_end; ++yu) {
            const uint32_t y = static_cast<uint32_t>(yu);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
            const float lat_term = (config_.topology == Topology::Toroidal)
                ? std::cos(kTwoPi * v)
                : -std::cos(kPi * v);

            for (uint32_t x = 0; x < width_; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
                const size_t idx = static_cast<size_t>(y) * width_ + x;

                const float temp_noise = (fbm_2d(u * 3.0f, v * 3.0f, 3, temp_seed) - 0.5f) * 4.0f;
                const float elev_cool = elevation_temp_cooling(elevation_[idx], sea_z, h_scale);

                const float preset_temp_offset = (config_.map_preset == MapPreset::CanyonOasis)
                    ? 5.5f
                    : ((config_.map_preset == MapPreset::AlpineLakes) ? -4.0f : 0.0f);
                const BiomeProfile bp = biome_profile(config_.biome_target);
                const float lat_scale = (config_.biome_target == BiomeTarget::Diverse) ? 1.0f : 0.42f;
                const float geo_heat = (idx < geothermal_.size()) ? (geothermal_[idx] * 9.5f) : 0.0f;

                base_temperature_[idx] = std::clamp(
                    config_.base_temperature + preset_temp_offset + bp.temp_offset +
                    config_.temp_lat_gradient * lat_scale * lat_term + temp_noise + geo_heat - elev_cool,
                    -40.0f,
                    80.0f
                );
            }
        }
    };
    if (pool != nullptr && height_ >= 32U) {
        pool->parallel_for(0, height_, 8U, temp_rows);
    } else {
        temp_rows(0, height_);
    }
}

void FieldGrid::recompute_rivers_moisture_and_biomes() {
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);
    const float sea_z = base_sea_level_z();
    const float h_scale = std::max(config_.terrain_height_scale, 1e-4f);
    const float land_span = std::max(h_scale - sea_z, 1e-4f);
    const float sea_span = std::max(sea_z, 1e-4f);

    river_flux_.assign(n, 0.0f);
    moisture_.assign(n, 0.5f);
    biome_.assign(n, static_cast<uint8_t>(BiomeType::ShallowsReef));

    // 1. Deterministic multi-flow steepest-descent hydrological river accumulation (highest -> lowest).
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (elevation_[a] != elevation_[b]) {
            return elevation_[a] > elevation_[b];
        }
        return a < b;
    });

    std::vector<float> accum(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        if (elevation_[i] >= sea_z) {
            const float norm_e = std::clamp(elevation_[i] / h_scale, 0.0f, 1.0f);
            accum[i] = 0.65f + 0.70f * norm_e;
        }
    }

    static constexpr int kDx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int kDy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const float diag_dist = std::hypot(cell_w_, cell_h_);
    const std::array<float, 8> dist8 = {
        diag_dist, cell_h_, diag_dist,
        cell_w_,            cell_w_,
        diag_dist, cell_h_, diag_dist
    };

    for (uint32_t idx_u : order) {
        const size_t idx = static_cast<size_t>(idx_u);
        const float z_self = elevation_[idx];
        if (z_self < sea_z) {
            continue;
        }

        const int x = static_cast<int>(idx_u % width_);
        const int y = static_cast<int>(idx_u / width_);

        std::array<size_t, 8> lower_nb{};
        std::array<float, 8> weights{};
        float weight_sum = 0.0f;
        int lower_count = 0;

        for (int k = 0; k < 8; ++k) {
            const int nx = x + kDx8[k];
            const int ny = y + kDy8[k];
            if (!toroidal && (nx < 0 || nx >= w || ny < 0 || ny >= h)) {
                continue;
            }
            const size_t nidx = index_of(nx, ny);
            const float dz = z_self - elevation_[nidx];
            if (dz > 1e-5f) {
                const float sl = dz / dist8[k];
                const float wt = sl * sl;
                lower_nb[lower_count] = nidx;
                weights[lower_count] = wt;
                weight_sum += wt;
                ++lower_count;
            }
        }

        if (lower_count > 0 && weight_sum > 1e-12f) {
            const float flow = accum[idx];
            for (int k = 0; k < lower_count; ++k) {
                accum[lower_nb[k]] += flow * (weights[k] / weight_sum);
            }
        }
    }

    // Normalize river_flux into [0, 1] scaled smoothly with grid resolution.
    const float ref_river = std::max(3.0f, 0.0045f * static_cast<float>(n));
    const float norm_denom = std::log1p(14.0f);
    for (size_t i = 0; i < n; ++i) {
        if (accum[i] > 1.35f) {
            const float excess = accum[i] - 1.35f;
            river_flux_[i] = std::clamp(std::log1p(excess / ref_river) / norm_denom, 0.0f, 1.0f);
        } else {
            river_flux_[i] = 0.0f;
        }
    }

    // 2. Water proximity via O(N) chamfer distance transform from underwater & strong river cells.
    //    In Toroidal mode, run 2 wrapped passes so water proximity wraps seamlessly across borders.
    const float max_dist = config_.world_width + config_.world_height;
    std::vector<float> dist_water(n, max_dist);
    for (size_t i = 0; i < n; ++i) {
        if (elevation_[i] < sea_z || river_flux_[i] >= 0.35f) {
            dist_water[i] = 0.0f;
        }
    }

    const int chamfer_passes = toroidal ? 2 : 1;
    for (int pass = 0; pass < chamfer_passes; ++pass) {
        // Forward pass (top-left -> bottom-right)
        for (int y = 0; y < h; ++y) {
            const bool has_ym = toroidal || (y > 0);
            const size_t ym_row = static_cast<size_t>(toroidal ? wrap_grid_index(y - 1, h) : std::max(0, y - 1)) * width_;
            const size_t y_row = static_cast<size_t>(y) * width_;
            for (int x = 0; x < w; ++x) {
                const size_t idx = y_row + static_cast<size_t>(x);
                float d = dist_water[idx];
                const bool has_xm = toroidal || (x > 0);
                const bool has_xp = toroidal || (x + 1 < w);
                const size_t xm = static_cast<size_t>(toroidal ? wrap_grid_index(x - 1, w) : std::max(0, x - 1));
                const size_t xp = static_cast<size_t>(toroidal ? wrap_grid_index(x + 1, w) : std::min(w - 1, x + 1));
                if (has_xm) d = std::min(d, dist_water[y_row + xm] + cell_w_);
                if (has_ym) d = std::min(d, dist_water[ym_row + static_cast<size_t>(x)] + cell_h_);
                if (has_xm && has_ym) d = std::min(d, dist_water[ym_row + xm] + diag_dist);
                if (has_xp && has_ym) d = std::min(d, dist_water[ym_row + xp] + diag_dist);
                dist_water[idx] = d;
            }
        }
        // Backward pass (bottom-right -> top-left)
        for (int y = h - 1; y >= 0; --y) {
            const bool has_yp = toroidal || (y + 1 < h);
            const size_t yp_row = static_cast<size_t>(toroidal ? wrap_grid_index(y + 1, h) : std::min(h - 1, y + 1)) * width_;
            const size_t y_row = static_cast<size_t>(y) * width_;
            for (int x = w - 1; x >= 0; --x) {
                const size_t idx = y_row + static_cast<size_t>(x);
                float d = dist_water[idx];
                const bool has_xm = toroidal || (x > 0);
                const bool has_xp = toroidal || (x + 1 < w);
                const size_t xm = static_cast<size_t>(toroidal ? wrap_grid_index(x - 1, w) : std::max(0, x - 1));
                const size_t xp = static_cast<size_t>(toroidal ? wrap_grid_index(x + 1, w) : std::min(w - 1, x + 1));
                if (has_xp) d = std::min(d, dist_water[y_row + xp] + cell_w_);
                if (has_yp) d = std::min(d, dist_water[yp_row + static_cast<size_t>(x)] + cell_h_);
                if (has_xp && has_yp) d = std::min(d, dist_water[yp_row + xp] + diag_dist);
                if (has_xm && has_yp) d = std::min(d, dist_water[yp_row + xm] + diag_dist);
                dist_water[idx] = d;
            }
        }
    }

    // 3. Orographic rainfall sweep (prevailing westerly +X wind carrying ocean vapor over ridges).
    //    In Toroidal mode, run a warm-up lap before recording so x = 0 / x = w - 1 has no seam.
    std::vector<float> orographic(n, 0.0f);
    const float inv_w_cells = 1.0f / static_cast<float>(std::max(1U, width_));
    const int oro_laps = toroidal ? 2 : 1;
    for (int y = 0; y < h; ++y) {
        float air_vapor = 0.65f;
        float prev_z = toroidal
            ? elevation_[static_cast<size_t>(y) * width_ + static_cast<size_t>(w - 1)]
            : elevation_[static_cast<size_t>(y) * width_];
        for (int lap = 0; lap < oro_laps; ++lap) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
                const float z = elevation_[idx];
                if (z < sea_z) {
                    air_vapor = std::min(1.0f, air_vapor + 4.0f * inv_w_cells);
                    if (lap == oro_laps - 1) {
                        orographic[idx] = 0.5f;
                    }
                } else {
                    const float dz_norm = (z - prev_z) / h_scale;
                    float rain = 0.25f * air_vapor;
                    if (dz_norm > 0.0f) {
                        const float lift_rain = std::min(air_vapor * 0.65f, dz_norm * 4.5f * air_vapor);
                        rain += lift_rain;
                        air_vapor = std::max(0.05f, air_vapor - lift_rain * 0.85f);
                    } else {
                        // Leeward rain shadow
                        air_vapor = std::max(0.05f, air_vapor - 0.6f * inv_w_cells);
                        rain *= 0.65f;
                    }
                    if (lap == oro_laps - 1) {
                        orographic[idx] = std::clamp(rain, 0.0f, 1.0f);
                    }
                }
                prev_z = z;
            }
        }
    }

    // 4. Combine water proximity + river flow accumulation + orographic rainfall -> moisture & biome.
    const float decay_len = std::max({
        cell_w_,
        cell_h_,
        0.14f * std::min(config_.world_width, config_.world_height),
        1e-4f
    });
    const float ambient_m = preset_ambient_moisture(config_.map_preset);
    const BiomeProfile bp = biome_profile(config_.biome_target);

    for (size_t i = 0; i < n; ++i) {
        const float z = elevation_[i];
        const float geo = (i < geothermal_.size()) ? geothermal_[i] : 0.0f;
        if (z < sea_z) {
            moisture_[i] = 1.0f;
            biome_[i] = static_cast<uint8_t>(
                classify_biome(z, sea_z, sea_span, land_span, 1.0f, river_flux_[i], base_temperature_[i], slope_[i], geo, config_.biome_target)
            );
            continue;
        }

        const float water_prox = std::exp(-dist_water[i] / decay_len);
        const float river_boost = 0.58f * std::clamp(river_flux_[i] * 1.55f, 0.0f, 1.0f);
        float raw_m = 0.38f * water_prox + river_boost + 0.42f * orographic[i] + ambient_m * 0.45f + bp.moisture_offset;
        // Gently center moisture distribution for intermediate-moisture target biomes so refugia stay distinct.
        if (config_.biome_target == BiomeTarget::Meadow) {
            raw_m = 0.50f * raw_m + 0.50f * 0.46f;
        } else if (config_.biome_target == BiomeTarget::Savanna) {
            raw_m = 0.55f * raw_m + 0.45f * 0.40f;
        }
        const float m = std::clamp(raw_m, 0.03f, 1.0f);
        moisture_[i] = m;
        biome_[i] = static_cast<uint8_t>(
            classify_biome(z, sea_z, sea_span, land_span, m, river_flux_[i], base_temperature_[i], slope_[i], geo, config_.biome_target)
        );
    }
}

void FieldGrid::recompute_biomes_and_canopy_light() noexcept {
    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    if (n == 0U) {
        return;
    }
    const float sea_z = base_sea_level_z();
    const float h_scale = std::max(config_.terrain_height_scale, 1e-4f);
    const float land_span = std::max(h_scale - sea_z, 1e-4f);
    const float sea_span = std::max(sea_z, 1e-4f);

    for (size_t i = 0; i < n; ++i) {
        const float z = elevation_[i];
        const float geo = (i < geothermal_.size()) ? geothermal_[i] : 0.0f;
        const BiomeType b = classify_biome(
            z, sea_z, sea_span, land_span, moisture_[i], river_flux_[i], base_temperature_[i], slope_[i], geo, config_.biome_target
        );
        biome_[i] = static_cast<uint8_t>(b);
        if (z >= sea_z) {
            const float aspect_light = 0.75f + 0.25f * std::clamp(normal_z_[i], 0.0f, 1.0f);
            const float canopy_scale = (b == BiomeType::Forest || b == BiomeType::Swamp) ? 0.88f : 1.0f;
            base_light_[i] = std::clamp(aspect_light * canopy_scale, 0.50f, 1.0f);
            sunlight_[i] = base_light_[i] * cycle_.global_sunlight;
        }
    }
}

void FieldGrid::recompute_rock_and_base_light() {
    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    const float sea_z = base_sea_level_z();
    const float h_scale = std::max(config_.terrain_height_scale, 1e-4f);
    const float sea_span = std::max(sea_z, 1e-4f);

    passable_cells_ = 0U;
    size_t lowest_idx = 0U;
    float lowest_z = (n > 0U) ? elevation_[0] : 0.0f;

    for (size_t i = 0; i < n; ++i) {
        const float z = elevation_[i];
        if (z < lowest_z) {
            lowest_z = z;
            lowest_idx = i;
        }
        const float norm_e = z / h_scale;
        const bool is_rock = norm_e >= config_.rock_threshold;
        rock_[i] = is_rock ? 1U : 0U;
        if (!is_rock) {
            ++passable_cells_;
        }

        if (z < sea_z) {
            // Beer-Lambert underwater light attenuation: ShallowsReef stays sunlit, DeepSea dims.
            const float depth_norm = std::clamp((sea_z - z) / sea_span, 0.0f, 1.0f);
            base_light_[i] = std::clamp(0.08f + 0.88f * std::exp(-3.2f * depth_norm), 0.10f, 0.96f);
        } else {
            // Terrestrial sunlight modulated gently by terrain normal and canopy cover.
            const float aspect_light = 0.75f + 0.25f * std::clamp(normal_z_[i], 0.0f, 1.0f);
            const BiomeType b = static_cast<BiomeType>(biome_[i]);
            const float canopy_scale = (b == BiomeType::Forest || b == BiomeType::Swamp) ? 0.88f : 1.0f;
            base_light_[i] = std::clamp(aspect_light * canopy_scale, 0.50f, 1.0f);
        }
    }

    // Safety guarantee: keep at least 1 passable cell for legacy rock-based queries.
    if (passable_cells_ == 0U && n > 0U) {
        rock_[lowest_idx] = 0U;
        passable_cells_ = 1U;
    }
}

void FieldGrid::generate_hybrid_flow(ThreadPool* pool) {
    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    if (config_.current_strength <= 0.0f || n == 0U) {
        std::fill(flow_vx_.begin(), flow_vx_.end(), 0.0f);
        std::fill(flow_vy_.begin(), flow_vy_.end(), 0.0f);
        return;
    }

    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);
    const float sea_z = base_sea_level_z();

    const uint64_t psi_seed = derive_seed(config_.seed, 303ULL, 0xC001ULL);
    std::vector<float> psi(n, 0.0f);

    auto psi_rows = [&](size_t y_beg, size_t y_end) {
        for (size_t yu = y_beg; yu < y_end; ++yu) {
            const uint32_t y = static_cast<uint32_t>(yu);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
            for (uint32_t x = 0; x < width_; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
                const size_t idx = static_cast<size_t>(y) * width_ + x;
                float val = toroidal
                    ? periodic_fbm(u, v, 3, 3, psi_seed)
                    : fbm_2d(u * 3.5f, v * 3.5f, 3, psi_seed);
                if (!toroidal) {
                    val *= std::sin(kPi * u) * std::sin(kPi * v);
                }
                psi[idx] = val;
            }
        }
    };
    if (pool != nullptr && height_ >= 32U) {
        pool->parallel_for(0, height_, 8U, psi_rows);
    } else {
        psi_rows(0, height_);
    }

    double psi_sum = 0.0;
    size_t water_count = 0U;
    for (size_t idx = 0; idx < n; ++idx) {
        if (elevation_[idx] < sea_z) {
            psi_sum += static_cast<double>(psi[idx]);
            ++water_count;
        }
    }

    if (water_count > 0U && water_count < n) {
        const float psi_mean = static_cast<float>(psi_sum / static_cast<double>(water_count));
        std::vector<float> water_mask(n, 0.0f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
                if (elevation_[idx] >= sea_z) {
                    water_mask[idx] = 0.0f;
                    continue;
                }
                int wet_nb = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (elevation_[index_of(x + dx, y + dy)] < sea_z) {
                            ++wet_nb;
                        }
                    }
                }
                water_mask[idx] = static_cast<float>(wet_nb) / 9.0f;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            psi[i] = (psi[i] - psi_mean) * water_mask[i];
        }
    }

    std::vector<float> curl_vx(n, 0.0f);
    std::vector<float> curl_vy(n, 0.0f);
    float max_curl = 0.0f;
    const float inv_2cell_h = 0.5f / cell_h_;
    const float inv_2cell_w = 0.5f / cell_w_;

    for (int y = 0; y < h; ++y) {
        const int ym = toroidal ? wrap_grid_index(y - 1, h) : clamp_grid_index(y - 1, h);
        const int yp = toroidal ? wrap_grid_index(y + 1, h) : clamp_grid_index(y + 1, h);
        for (int x = 0; x < w; ++x) {
            const int xm = toroidal ? wrap_grid_index(x - 1, w) : clamp_grid_index(x - 1, w);
            const int xp = toroidal ? wrap_grid_index(x + 1, w) : clamp_grid_index(x + 1, w);
            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            if (elevation_[idx] >= sea_z) {
                continue;
            }
            const float dpsi_dy = (psi[static_cast<size_t>(yp) * width_ + static_cast<size_t>(x)] -
                                   psi[static_cast<size_t>(ym) * width_ + static_cast<size_t>(x)]) * inv_2cell_h;
            const float dpsi_dx = (psi[static_cast<size_t>(y) * width_ + static_cast<size_t>(xp)] -
                                   psi[static_cast<size_t>(y) * width_ + static_cast<size_t>(xm)]) * inv_2cell_w;
            curl_vx[idx] = dpsi_dy;
            curl_vy[idx] = -dpsi_dx;
            const float spd = std::hypot(dpsi_dy, -dpsi_dx);
            if (spd > max_curl) {
                max_curl = spd;
            }
        }
    }

    if (max_curl > 1e-6f) {
        const float ocean_target = (water_count == n) ? config_.current_strength : (0.85f * config_.current_strength);
        const float scale = ocean_target / max_curl;
        for (size_t i = 0; i < n; ++i) {
            curl_vx[i] *= scale;
            curl_vy[i] *= scale;
        }
    }

    // 2. Combine downhill river/runoff currents on land & estuaries with underwater curl currents.
    static constexpr int kDx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int kDy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const float diag_dist = std::hypot(cell_w_, cell_h_);
    const float probe_step = 0.5f * std::min(cell_w_, cell_h_);
    const std::array<float, 8> dist8 = {
        diag_dist, cell_h_, diag_dist,
        cell_w_,            cell_w_,
        diag_dist, cell_h_, diag_dist
    };

    auto combine_flow_rows = [&](size_t y_beg, size_t y_end) {
        for (size_t yu = y_beg; yu < y_end; ++yu) {
            const int y = static_cast<int>(yu);
            const float cell_wy = (static_cast<float>(y) + 0.5f) * cell_h_;
            for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            const float z = elevation_[idx];
            const float flux = river_flux_[idx];

            const float cell_wx = (static_cast<float>(x) + 0.5f) * cell_w_;
            auto descends_strictly = [&](float ux, float uy) noexcept -> bool {
                // 1. Exact one-sided bilinear directional derivative dh/ds at s = 0+ along (ux, uy):
                //    prevents bilinear saddle quads from climbing uphill for small s > 0 before
                //    dipping below z by probe_step.
                double dz_x = 0.0;
                if (ux > 0.0f) {
                    const int nx = toroidal ? wrap_grid_index(x + 1, w) : std::min(w - 1, x + 1);
                    dz_x = static_cast<double>(elevation_[static_cast<size_t>(y) * width_ + static_cast<size_t>(nx)]) -
                           static_cast<double>(z);
                } else if (ux < 0.0f) {
                    const int nx = toroidal ? wrap_grid_index(x - 1, w) : std::max(0, x - 1);
                    dz_x = static_cast<double>(elevation_[static_cast<size_t>(y) * width_ + static_cast<size_t>(nx)]) -
                           static_cast<double>(z);
                }
                double dz_y = 0.0;
                if (uy > 0.0f) {
                    const int ny = toroidal ? wrap_grid_index(y + 1, h) : std::min(h - 1, y + 1);
                    dz_y = static_cast<double>(elevation_[static_cast<size_t>(ny) * width_ + static_cast<size_t>(x)]) -
                           static_cast<double>(z);
                } else if (uy < 0.0f) {
                    const int ny = toroidal ? wrap_grid_index(y - 1, h) : std::max(0, y - 1);
                    dz_y = static_cast<double>(elevation_[static_cast<size_t>(ny) * width_ + static_cast<size_t>(x)]) -
                           static_cast<double>(z);
                }
                const double dh_ds_0 =
                    dz_x * (std::abs(static_cast<double>(ux)) / static_cast<double>(cell_w_)) +
                    dz_y * (std::abs(static_cast<double>(uy)) / static_cast<double>(cell_h_));
                if (!(dh_ds_0 < 0.0)) {
                    return false;
                }
                // 2. Finite-step descent in float32 sample_height along the true world-space
                //    direction using uniform scalar step probe_step. Since h(s) - z is quadratic
                //    in s across the single bilinear quad on (0, probe_step], dh_ds_0 < 0 and
                //    h(probe_step) < z together guarantee h(s) < z for all s in (0, probe_step].
                const float next_h = sample_height(
                    cell_wx + ux * probe_step,
                    cell_wy + uy * probe_step
                );
                return next_h < z;
            };

            // Compute strictly-downhill drainage direction from lower 8-neighbors using the
            // same slope-squared multi-flow weights as river_flux_ accumulation (so V-shaped
            // valleys and canyons route water down the channel rather than into side walls).
            float dx_down = 0.0f;
            float dy_down = 0.0f;
            float best_valid_slope = 0.0f;
            float best_valid_dx = 0.0f;
            float best_valid_dy = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const int nx = x + kDx8[k];
                const int ny = y + kDy8[k];
                if (!toroidal && (nx < 0 || nx >= w || ny < 0 || ny >= h)) {
                    continue;
                }
                const float drop = z - elevation_[index_of(nx, ny)];
                if (drop > 1e-5f) {
                    const float sl = drop / dist8[k];
                    const float wt = sl * sl;
                    const float ux = (static_cast<float>(kDx8[k]) * cell_w_) / dist8[k];
                    const float uy = (static_cast<float>(kDy8[k]) * cell_h_) / dist8[k];
                    dx_down += wt * ux;
                    dy_down += wt * uy;
                    if (sl > best_valid_slope && descends_strictly(ux, uy)) {
                        best_valid_slope = sl;
                        best_valid_dx = ux;
                        best_valid_dy = uy;
                    }
                }
            }

            const float dlen = std::hypot(dx_down, dy_down);
            if (dlen > 1e-6f) {
                dx_down /= dlen;
                dy_down /= dlen;
                if (!descends_strictly(dx_down, dy_down)) {
                    if (best_valid_slope > 0.0f) {
                        dx_down = best_valid_dx;
                        dy_down = best_valid_dy;
                    } else {
                        dx_down = 0.0f;
                        dy_down = 0.0f;
                    }
                }
            } else if (best_valid_slope > 0.0f) {
                dx_down = best_valid_dx;
                dy_down = best_valid_dy;
            } else {
                dx_down = 0.0f;
                dy_down = 0.0f;
            }

            if (z >= sea_z) {
                // Land & rivers: strictly downhill flow driven by river_flux and wet-slope runoff.
                const float river_mag = std::pow(std::clamp(flux, 0.0f, 1.0f), 0.65f);
                const float runoff_mag = 0.22f * slope_[idx] * (0.15f + 0.85f * moisture_[idx]);
                const float speed = config_.current_strength * std::clamp(0.95f * river_mag + runoff_mag, 0.0f, 1.0f);
                flow_vx_[idx] = dx_down * speed;
                flow_vy_[idx] = dy_down * speed;
            } else {
                // Underwater: ocean curl currents + outgoing river plume in shallow coastal estuaries.
                float vx = curl_vx[idx];
                float vy = curl_vy[idx];
                if (flux > 0.02f) {
                    const float estuary_spd = config_.current_strength * std::clamp(0.75f * flux, 0.0f, 0.75f);
                    vx += dx_down * estuary_spd;
                    vy += dy_down * estuary_spd;
                    const float spd = std::hypot(vx, vy);
                    if (spd > config_.current_strength) {
                        const float s = config_.current_strength / spd;
                        vx *= s;
                        vy *= s;
                    }
                }
                flow_vx_[idx] = vx;
                flow_vy_[idx] = vy;
            }
        }
        }
    };
    if (pool != nullptr && height_ >= 32U) {
        pool->parallel_for(0, height_, 8U, combine_flow_rows);
    } else {
        combine_flow_rows(0, height_);
    }
}

void FieldGrid::recompute_derived_layers_for_load() {
    recompute_normals_and_slopes();
    compute_geothermal_field();
    recompute_rivers_moisture_and_biomes();
}

void FieldGrid::init_weather() noexcept {
    weather_ = WeatherState{};
    weather_.last_tick = 0ULL;
    weather_.front_serial = 0U;
    weather_.lightning_flash = 0.0f;

    const float inten = std::clamp(config_.weather_intensity, 0.0f, 3.0f);
    const float base_ang = 0.42f;
    const float base_spd = (config_.enable_weather ? 7.5f : 0.0f) * std::min(inten, 2.0f);
    weather_.base_wind_vx = std::cos(base_ang) * base_spd;
    weather_.base_wind_vy = std::sin(base_ang) * base_spd;

    Rng rng(derive_seed(config_.seed, 0x57544852ULL, 1ULL));
    weather_.next_spawn_tick = 120ULL + static_cast<uint64_t>(rng.range_u32(180U));

    if (!config_.enable_weather) {
        weather_.global_kind = WeatherKind::Clear;
        weather_.mean_cloud_cover = 0.06f;
        weather_.mean_precip = 0.0f;
        weather_.mean_fog = 0.0f;
        return;
    }

    if (config_.weather_mode != WeatherMode::Dynamic) {
        step_weather_one_tick(0ULL);
    } else {
        update_weather_summaries();
    }
}

void FieldGrid::update_weather_summaries() noexcept {
    if (!config_.enable_weather) {
        weather_.global_kind = WeatherKind::Clear;
        weather_.mean_cloud_cover = 0.06f;
        weather_.mean_precip = 0.0f;
        weather_.mean_fog = 0.0f;
        return;
    }

    const float inten = std::clamp(config_.weather_intensity, 0.0f, 3.0f);
    if (config_.weather_mode != WeatherMode::Dynamic) {
        const WeatherKind pk = pinned_mode_to_kind(config_.weather_mode);
        weather_.global_kind = pk;
        const float eff = std::clamp(0.80f * inten, 0.0f, 1.0f);
        switch (pk) {
            case WeatherKind::Clear:
                weather_.mean_cloud_cover = 0.08f;
                weather_.mean_precip = 0.0f;
                weather_.mean_fog = 0.0f;
                break;
            case WeatherKind::OvercastFog:
                weather_.mean_cloud_cover = std::clamp(0.10f + 0.78f * eff, 0.0f, 1.0f);
                weather_.mean_precip = 0.0f;
                weather_.mean_fog = std::clamp(0.82f * eff, 0.0f, 1.0f);
                break;
            case WeatherKind::Rain:
                weather_.mean_cloud_cover = std::clamp(0.12f + 0.82f * eff, 0.0f, 1.0f);
                weather_.mean_precip = std::clamp(0.76f * eff, 0.0f, 1.0f);
                weather_.mean_fog = std::clamp(0.26f * eff, 0.0f, 1.0f);
                break;
            case WeatherKind::Thunderstorm:
                weather_.mean_cloud_cover = std::clamp(0.14f + 0.86f * eff, 0.0f, 1.0f);
                weather_.mean_precip = std::clamp(0.95f * eff, 0.0f, 1.0f);
                weather_.mean_fog = std::clamp(0.42f * eff, 0.0f, 1.0f);
                break;
            case WeatherKind::DroughtHeatwave:
                weather_.mean_cloud_cover = 0.03f;
                weather_.mean_precip = 0.0f;
                weather_.mean_fog = std::clamp(0.10f * eff, 0.0f, 1.0f);
                break;
            case WeatherKind::SnowStorm:
                weather_.mean_cloud_cover = std::clamp(0.12f + 0.84f * eff, 0.0f, 1.0f);
                weather_.mean_precip = std::clamp(0.80f * eff, 0.0f, 1.0f);
                weather_.mean_fog = std::clamp(0.58f * eff, 0.0f, 1.0f);
                break;
        }
        return;
    }

    // Dynamic fronts: integrate area-weighted coverage across the world.
    const float world_area = std::max(1.0f, config_.world_width * config_.world_height);
    float cloud = 0.08f;
    float precip = 0.0f;
    float fog = 0.0f;
    WeatherKind dom_kind = WeatherKind::Clear;
    float best_score = 0.04f;

    for (const WeatherFront& f : weather_.fronts) {
        if (f.active == 0U || f.peak_intensity <= 1e-4f) {
            continue;
        }
        const uint64_t age = (weather_.last_tick >= f.start_tick) ? (weather_.last_tick - f.start_tick) : 0ULL;
        const float u_age = static_cast<float>(age) / static_cast<float>(std::max<uint64_t>(1ULL, f.duration_ticks));
        const float env = smoothstep_range(0.0f, 0.14f, u_age) * (1.0f - smoothstep_range(0.84f, 1.0f, u_age));
        const float area_frac = std::clamp((0.55f * kPi * f.rx * f.ry) / world_area, 0.05f, 1.0f);
        const float s = std::clamp(env * f.peak_intensity * inten, 0.0f, 1.0f);
        const float cov = s * area_frac;
        if (cov > best_score) {
            best_score = cov;
            dom_kind = f.kind;
        }
        switch (f.kind) {
            case WeatherKind::Clear:
                break;
            case WeatherKind::OvercastFog:
                cloud += 0.78f * cov;
                fog += 0.85f * cov;
                break;
            case WeatherKind::Rain:
                cloud += 0.86f * cov;
                precip += 0.76f * cov;
                fog += 0.28f * cov;
                break;
            case WeatherKind::Thunderstorm:
                cloud += 0.96f * cov;
                precip += 0.98f * cov;
                fog += 0.44f * cov;
                break;
            case WeatherKind::DroughtHeatwave:
                cloud *= (1.0f - 0.55f * cov);
                fog += 0.08f * cov;
                break;
            case WeatherKind::SnowStorm:
                cloud += 0.88f * cov;
                precip += 0.82f * cov;
                fog += 0.62f * cov;
                break;
        }
    }

    weather_.global_kind = dom_kind;
    weather_.mean_cloud_cover = std::clamp(cloud, 0.02f, 1.0f);
    weather_.mean_precip = std::clamp(precip, 0.0f, 1.0f);
    weather_.mean_fog = std::clamp(fog, 0.0f, 1.0f);
}

void FieldGrid::step_weather_one_tick(uint64_t tick) noexcept {
    const float dt = std::max(config_.dt, 1e-4f);
    const float inten = std::clamp(config_.weather_intensity, 0.0f, 3.0f);
    weather_.last_tick = tick;
    weather_.lightning_flash = std::max(0.0f, weather_.lightning_flash - dt * 2.8f);

    if (!config_.enable_weather) {
        weather_.base_wind_vx = 0.0f;
        weather_.base_wind_vy = 0.0f;
        for (WeatherFront& f : weather_.fronts) {
            f.active = 0U;
        }
        update_weather_summaries();
        return;
    }

    // Smoothly rotating prevailing synoptic wind driven by season + gentle slow meander.
    const float wind_ang = 0.42f + kTwoPi * cycle_.season_phase +
                           0.35f * std::sin(static_cast<float>(tick % 125664ULL) * 0.0005f);
    float wind_spd = (6.5f + 3.0f * std::cos(kTwoPi * cycle_.season_phase)) * std::min(inten, 2.2f);
    if (config_.weather_mode == WeatherMode::PinnedThunderstorm) {
        wind_spd = 26.0f * std::min(inten, 2.0f);
    } else if (config_.weather_mode == WeatherMode::PinnedSnowStorm) {
        wind_spd = 22.0f * std::min(inten, 2.0f);
    } else if (config_.weather_mode == WeatherMode::PinnedRain) {
        wind_spd = 14.0f * std::min(inten, 2.0f);
    } else if (config_.weather_mode == WeatherMode::PinnedClear) {
        wind_spd = 5.0f * std::min(inten, 1.5f);
    }
    weather_.base_wind_vx = std::cos(wind_ang) * wind_spd;
    weather_.base_wind_vy = std::sin(wind_ang) * wind_spd;

    if (config_.weather_mode != WeatherMode::Dynamic) {
        const WeatherKind pk = pinned_mode_to_kind(config_.weather_mode);
        const float max_dim = std::max(config_.world_width, config_.world_height);
        for (size_t i = 1; i < weather_.fronts.size(); ++i) {
            weather_.fronts[i].active = 0U;
        }
        WeatherFront& pf = weather_.fronts[0];
        if (pk == WeatherKind::Clear || inten <= 1e-4f) {
            pf.active = 0U;
        } else {
            pf.kind = pk;
            pf.active = 1U;
            pf.cx = 0.5f * config_.world_width;
            pf.cy = 0.5f * config_.world_height;
            pf.vx = weather_.base_wind_vx;
            pf.vy = weather_.base_wind_vy;
            pf.rx = 1.45f * max_dim;
            pf.ry = 1.45f * max_dim;
            pf.angle = wind_ang;
            pf.peak_intensity = std::clamp(0.85f, 0.0f, 1.0f);
            pf.start_tick = 0ULL;
            pf.duration_ticks = 1000000ULL;
        }
        update_weather_summaries();
        return;
    }

    // Dynamic synoptic fronts: advect active fronts and retire expired/exited ones.
    const bool toroidal = (config_.topology == Topology::Toroidal);
    for (WeatherFront& f : weather_.fronts) {
        if (f.active == 0U) {
            continue;
        }
        f.cx += f.vx * dt;
        f.cy += f.vy * dt;
        if (toroidal) {
            f.cx = wrap_coord(f.cx, config_.world_width);
            f.cy = wrap_coord(f.cy, config_.world_height);
        }
        const uint64_t age = (tick >= f.start_tick) ? (tick - f.start_tick) : 0ULL;
        const bool out_of_bounds = !toroidal && (
            f.cx < -f.rx * 1.25f || f.cx > config_.world_width + f.rx * 1.25f ||
            f.cy < -f.ry * 1.25f || f.cy > config_.world_height + f.ry * 1.25f
        );
        if (age >= f.duration_ticks || out_of_bounds) {
            f.active = 0U;
        }
    }

    // Deterministically spawn a new moving front when due.
    if (tick >= weather_.next_spawn_tick && inten > 0.01f) {
        size_t free_slot = weather_.fronts.size();
        for (size_t i = 0; i < weather_.fronts.size(); ++i) {
            if (weather_.fronts[i].active == 0U) {
                free_slot = i;
                break;
            }
        }
        Rng rng(derive_seed(config_.seed, static_cast<uint64_t>(weather_.front_serial++), 0x57544852ULL));
        if (free_slot < weather_.fronts.size()) {
            const float season_wave = std::sin(kTwoPi * cycle_.season_phase);
            // Relative weights: OvercastFog, Rain, Thunderstorm, DroughtHeatwave, SnowStorm
            std::array<float, 5> w = {1.1f, 1.8f, 1.1f, 0.7f, 0.45f};
            if (season_wave < -0.25f) {
                w[0] += 0.6f; // fog
                w[4] += 1.6f; // snowstorm in winter
                w[3] *= 0.25f;
            } else if (season_wave > 0.25f) {
                w[2] += 0.9f; // summer thunderstorms
                w[3] += 1.0f; // summer heatwaves
                w[4] *= 0.15f;
            }
            switch (config_.biome_target) {
                case BiomeTarget::Tundra:
                case BiomeTarget::Alpine:
                    w[4] += 2.6f;
                    w[0] += 0.9f;
                    w[3] *= 0.1f;
                    break;
                case BiomeTarget::Desert:
                case BiomeTarget::Savanna:
                case BiomeTarget::Volcanic:
                    w[3] += 2.2f;
                    w[2] += 0.5f;
                    w[4] *= 0.05f;
                    break;
                case BiomeTarget::Swamp:
                case BiomeTarget::Forest:
                case BiomeTarget::BeachMarsh:
                    w[0] += 1.0f;
                    w[1] += 1.6f;
                    w[2] += 0.9f;
                    w[3] *= 0.25f;
                    break;
                case BiomeTarget::DeepSea:
                case BiomeTarget::ShallowsReef:
                    w[1] += 1.1f;
                    w[2] += 1.2f;
                    break;
                case BiomeTarget::Diverse:
                case BiomeTarget::Meadow:
                    break;
            }
            if (config_.map_preset == MapPreset::AlpineLakes) {
                w[4] += 1.2f;
            } else if (config_.map_preset == MapPreset::CanyonOasis) {
                w[3] += 1.2f;
            }

            float wsum = 0.0f;
            for (float v : w) wsum += v;
            float pick = rng.uniform_f32(0.0f, std::max(wsum, 1e-4f));
            WeatherKind chosen = WeatherKind::Rain;
            static constexpr std::array<WeatherKind, 5> kKinds = {
                WeatherKind::OvercastFog,
                WeatherKind::Rain,
                WeatherKind::Thunderstorm,
                WeatherKind::DroughtHeatwave,
                WeatherKind::SnowStorm,
            };
            for (size_t k = 0; k < kKinds.size(); ++k) {
                pick -= w[k];
                if (pick <= 0.0f || k + 1 == kKinds.size()) {
                    chosen = kKinds[k];
                    break;
                }
            }

            const float max_dim = std::max(config_.world_width, config_.world_height);
            const float rx = max_dim * rng.uniform_f32(0.24f, 0.46f);
            const float ry = rx * rng.uniform_f32(0.62f, 0.92f);
            const float dir_ang = wind_ang + rng.uniform_f32(-0.55f, 0.55f);
            const float dir_x = std::cos(dir_ang);
            const float dir_y = std::sin(dir_ang);
            // Scale front transit speed mildly with world size so storms traverse across the map naturally.
            const float size_speed_scale = std::clamp(max_dim / 2048.0f, 0.45f, 2.2f);
            const float base_front_spd = (chosen == WeatherKind::Thunderstorm || chosen == WeatherKind::SnowStorm)
                ? rng.uniform_f32(28.0f, 46.0f)
                : rng.uniform_f32(16.0f, 30.0f);
            const float front_spd = base_front_spd * size_speed_scale;

            // Spawn slightly upwind of the map center or edge so the front sweeps cleanly across the world.
            const float perp_x = -dir_y;
            const float perp_y = dir_x;
            const float lateral_off = rng.uniform_f32(-0.36f, 0.36f) * std::min(config_.world_width, config_.world_height);
            const float entry_dist = 0.52f * max_dim + 0.35f * rx;
            float sx = 0.5f * config_.world_width - dir_x * entry_dist + perp_x * lateral_off;
            float sy = 0.5f * config_.world_height - dir_y * entry_dist + perp_y * lateral_off;
            if (toroidal) {
                sx = wrap_coord(sx, config_.world_width);
                sy = wrap_coord(sy, config_.world_height);
            }

            WeatherFront& nf = weather_.fronts[free_slot];
            nf.kind = chosen;
            nf.active = 1U;
            nf.cx = sx;
            nf.cy = sy;
            nf.vx = dir_x * front_spd;
            nf.vy = dir_y * front_spd;
            nf.rx = rx;
            nf.ry = ry;
            nf.angle = dir_ang;
            nf.peak_intensity = rng.uniform_f32(0.58f, 1.0f);
            nf.start_tick = tick;
            nf.duration_ticks = 2200ULL + static_cast<uint64_t>(rng.range_u32(2600U));
        }
        weather_.next_spawn_tick = tick + 480ULL + static_cast<uint64_t>(rng.range_u32(960U));
    }

    update_weather_summaries();
}

void FieldGrid::step_weather(uint64_t tick) noexcept {
    if (!config_.enable_weather || config_.weather_mode != WeatherMode::Dynamic) {
        if (tick > weather_.last_tick) {
            const uint64_t steps = std::min<uint64_t>(tick - weather_.last_tick, 256ULL);
            const uint64_t start_t = tick - steps + 1ULL;
            for (uint64_t t = start_t; t <= tick; ++t) {
                step_weather_one_tick(t);
            }
        } else {
            step_weather_one_tick(tick);
        }
        return;
    }

    if (tick <= weather_.last_tick) {
        update_weather_summaries();
        return;
    }
    const uint64_t delta = tick - weather_.last_tick;
    if (delta <= 512ULL) {
        for (uint64_t t = weather_.last_tick + 1ULL; t <= tick; ++t) {
            step_weather_one_tick(t);
        }
    } else {
        // Large tick jump (e.g., standalone test stepping straight to tick 10000): step at bounded cost.
        const uint64_t start_t = tick - 255ULL;
        weather_.last_tick = start_t - 1ULL;
        for (uint64_t t = start_t; t <= tick; ++t) {
            step_weather_one_tick(t);
        }
    }
}

void FieldGrid::trigger_lightning_flash(float intensity) noexcept {
    if (!std::isfinite(intensity) || intensity <= 0.0f) {
        return;
    }
    weather_.lightning_flash = std::max(weather_.lightning_flash, std::clamp(intensity, 0.0f, 1.0f));
}

LocalWeatherSample FieldGrid::evaluate_weather_at(
    const WeatherState& ws,
    float wx,
    float wy,
    float world_w,
    float world_h,
    Topology topology,
    float weather_intensity,
    bool enable_weather,
    WeatherMode weather_mode,
    float local_temp_c,
    bool cold_biome
) noexcept {
    LocalWeatherSample out{};
    out.kind = WeatherKind::Clear;
    out.cloud_cover = 0.08f;
    out.wind = {ws.base_wind_vx, ws.base_wind_vy};

    if (!enable_weather) {
        out.cloud_cover = 0.05f;
        out.wind = {0.0f, 0.0f};
        return out;
    }

    const float inten = std::clamp(weather_intensity, 0.0f, 3.0f);
    if (inten <= 1e-4f) {
        return out;
    }

    const bool is_pinned = (weather_mode != WeatherMode::Dynamic);
    float best_strength = 0.08f;

    for (const WeatherFront& f : ws.fronts) {
        if (f.active == 0U || f.peak_intensity <= 1e-4f || f.rx <= 1e-3f || f.ry <= 1e-3f) {
            continue;
        }
        float w_space = 1.0f;
        float lx = 0.0f;
        float ly = 0.0f;
        if (!is_pinned) {
            const float dx = shortest_delta(f.cx, wx, world_w, topology);
            const float dy = shortest_delta(f.cy, wy, world_h, topology);
            const float ca = std::cos(f.angle);
            const float sa = std::sin(f.angle);
            lx = dx * ca + dy * sa;
            ly = -dx * sa + dy * ca;
            const float nx = lx / f.rx;
            const float ny = ly / f.ry;
            const float d2 = nx * nx + ny * ny;
            if (d2 >= 1.0f) {
                continue;
            }
            const float fall = 1.0f - d2;
            w_space = fall * fall;
        }

        float env = 1.0f;
        if (!is_pinned) {
            const uint64_t age = (ws.last_tick >= f.start_tick) ? (ws.last_tick - f.start_tick) : 0ULL;
            const float u_age = static_cast<float>(age) / static_cast<float>(std::max<uint64_t>(1ULL, f.duration_ticks));
            env = smoothstep_range(0.0f, 0.14f, u_age) * (1.0f - smoothstep_range(0.84f, 1.0f, u_age));
        }

        const float s = std::clamp(w_space * env * f.peak_intensity * inten, 0.0f, 1.0f);
        if (s <= 1e-4f) {
            continue;
        }
        if (s > best_strength) {
            best_strength = s;
            out.kind = f.kind;
        }

        switch (f.kind) {
            case WeatherKind::Clear:
                break;
            case WeatherKind::OvercastFog:
                out.cloud_cover += 0.80f * s;
                out.fog += 0.88f * s;
                out.temp_offset_c -= 2.5f * s;
                out.wind.x += 0.22f * f.vx * s;
                out.wind.y += 0.22f * f.vy * s;
                break;
            case WeatherKind::Rain:
                out.cloud_cover += 0.88f * s;
                out.precip += 0.78f * s;
                out.fog += 0.30f * s;
                out.temp_offset_c -= 3.5f * s;
                out.wind.x += 0.45f * f.vx * s;
                out.wind.y += 0.45f * f.vy * s;
                break;
            case WeatherKind::Thunderstorm: {
                out.cloud_cover += 0.98f * s;
                out.precip += 1.00f * s;
                out.fog += 0.45f * s;
                out.temp_offset_c -= 4.5f * s;
                out.wind.x += 0.85f * f.vx * s;
                out.wind.y += 0.85f * f.vy * s;
                // Gentle cyclonic swirl inside storm cells.
                const float r_swirl = std::hypot(lx, ly);
                if (r_swirl > 1.0f) {
                    const float sw = 12.0f * s / r_swirl;
                    out.wind.x += -ly * sw;
                    out.wind.y += lx * sw;
                }
                break;
            }
            case WeatherKind::DroughtHeatwave:
                out.cloud_cover *= (1.0f - 0.80f * s);
                out.drought += 1.00f * s;
                out.fog += 0.10f * s;
                out.temp_offset_c += 9.5f * s;
                out.wind.x += 0.30f * f.vx * s;
                out.wind.y += 0.30f * f.vy * s;
                break;
            case WeatherKind::SnowStorm:
                out.cloud_cover += 0.90f * s;
                out.precip += 0.82f * s;
                out.snow_frac += 1.00f * s;
                out.fog += 0.65f * s;
                out.temp_offset_c -= 11.0f * s;
                out.wind.x += 0.72f * f.vx * s;
                out.wind.y += 0.72f * f.vy * s;
                break;
        }
    }

    // Rain falling onto freezing altitudes/biomes turns into snow smoothly.
    const float eff_temp = local_temp_c + out.temp_offset_c;
    if (out.precip > 0.04f && (eff_temp < 2.5f || cold_biome)) {
        const float cold_snow = cold_biome
            ? std::clamp((7.0f - eff_temp) / 6.0f, 0.35f, 1.0f)
            : std::clamp((2.5f - eff_temp) / 4.5f, 0.0f, 1.0f);
        out.snow_frac = std::max(out.snow_frac, cold_snow);
        if (out.snow_frac > 0.65f && (out.kind == WeatherKind::Rain || out.kind == WeatherKind::Thunderstorm)) {
            out.kind = WeatherKind::SnowStorm;
        }
    }

    out.cloud_cover = std::clamp(out.cloud_cover, 0.02f, 1.0f);
    out.precip = std::clamp(out.precip, 0.0f, 1.0f);
    out.snow_frac = std::clamp(out.snow_frac, 0.0f, 1.0f);
    out.fog = std::clamp(out.fog, 0.0f, 1.0f);
    out.drought = std::clamp(out.drought, 0.0f, 1.0f);
    // Cap wind speed to keep flight aerodynamics physically well-behaved even at weather_intensity = 3.0.
    const float wspd = out.wind.length();
    constexpr float kMaxWindSpeed = 65.0f;
    if (wspd > kMaxWindSpeed) {
        out.wind *= (kMaxWindSpeed / wspd);
    }
    return out;
}

void FieldGrid::update_cycle(uint64_t tick) noexcept {
    const double day_t = static_cast<double>(tick % config_.day_length_ticks) /
                         static_cast<double>(config_.day_length_ticks);
    const double season_t = static_cast<double>(tick % config_.season_length_ticks) /
                            static_cast<double>(config_.season_length_ticks);

    cycle_.day_phase = static_cast<float>(day_t);
    cycle_.season_phase = static_cast<float>(season_t);

    // Day sun peaks at day_phase = 0.25, reaches night trough around 0.75.
    const float day_wave = std::sin(kTwoPi * cycle_.day_phase);
    const float day_sun = std::max(0.0f, day_wave);
    const float season_wave = std::sin(kTwoPi * cycle_.season_phase);
    const float season_sun = 0.65f + 0.35f * season_wave;

    cycle_.global_sunlight = std::clamp(0.02f + 0.98f * day_sun * season_sun, 0.02f, 1.0f);
    cycle_.global_temp_offset =
        config_.temp_season_amp * season_wave +
        config_.temp_day_amp * std::sin(kTwoPi * cycle_.day_phase - 0.5f);

    if (config_.sea_level > 0.0f && config_.tide_amplitude > 0.0f && config_.tide_period_ticks > 0ULL) {
        const float amp = std::min(config_.tide_amplitude, config_.terrain_height_scale * 0.45f);
        const double tide_t = static_cast<double>(tick % config_.tide_period_ticks) /
                              static_cast<double>(config_.tide_period_ticks);
        cycle_.tide_phase = static_cast<float>(tide_t);
        cycle_.tide_offset_z = amp * std::sin(kTwoPi * cycle_.tide_phase);
    } else {
        cycle_.tide_phase = 0.0f;
        cycle_.tide_offset_z = 0.0f;
    }

    step_weather(tick);
}

void FieldGrid::step(uint64_t tick, float dt, ThreadPool* pool) {
    update_cycle(tick);
    if (width_ == 0U || height_ == 0U || !std::isfinite(dt) || dt < 0.0f) {
        return;
    }
    step_nutrients_and_biology(dt, pool);
    step_pheromones(dt, pool);
}

void FieldGrid::step_nutrients_and_biology(float dt, ThreadPool* pool) {
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);
    const float sea_z = effective_sea_level_z();

    // Clamp diffusion alpha <= 0.14 and Courant advection <= 0.08 so 4*(alpha + |c|) <= 0.88 < 1.0,
    // guaranteeing unconditional non-negativity and exact symmetric face-flux conservation
    // across land, coastlines, rivers, deltas, and underwater cells.
    const float diff_alpha = std::clamp(config_.nutrient_diffusion * dt * 10.0f, 0.0f, 0.14f);
    const double nutr_adv_kx = static_cast<double>(config_.nutrient_advection * dt) * static_cast<double>(inv_cell_w_);
    const double nutr_adv_ky = static_cast<double>(config_.nutrient_advection * dt) * static_cast<double>(inv_cell_h_);
    const double detr_adv_kx = static_cast<double>(config_.detritus_advection * dt) * static_cast<double>(inv_cell_w_);
    const double detr_adv_ky = static_cast<double>(config_.detritus_advection * dt) * static_cast<double>(inv_cell_h_);
    const bool do_nutr_adv = (config_.current_strength > 0.0f && config_.nutrient_advection > 0.0f);
    const bool do_detr_adv = (config_.current_strength > 0.0f && config_.detritus_advection > 0.0f);
    constexpr double kMaxCourant = 0.08;

    const float decay_frac = std::clamp(config_.detritus_decay_rate * dt, 0.0f, 1.0f);
    const float growth_dt = std::max(0.0f, config_.plant_growth_rate * dt);
    const float cap = config_.plant_carrying_capacity;
    const float g_sun = cycle_.global_sunlight;
    const float g_temp = cycle_.global_temp_offset;

    auto cell_diff_cond = [&](size_t idx) noexcept -> double {
        // Underwater diffuses freely (1.0); land diffuses scaled by moisture [0.25, 1.0].
        return (elevation_[idx] < sea_z) ? 1.0 : (0.25 + 0.75 * static_cast<double>(moisture_[idx]));
    };

    // Phase A: Conservative symmetric-flux 4-neighbor diffusion + upwind flow advection for nutrients & detritus.
    auto transport_rows = [&](size_t y_begin, size_t y_end) {
        for (size_t yu = y_begin; yu < y_end; ++yu) {
            const int y = static_cast<int>(yu);
            const size_t row = yu * width_;

            const bool has_up = toroidal || (y > 0);
            const bool has_down = toroidal || (y + 1 < h);
            const size_t row_up = static_cast<size_t>(toroidal ? wrap_grid_index(y - 1, h) : std::max(0, y - 1)) * width_;
            const size_t row_down = static_cast<size_t>(toroidal ? wrap_grid_index(y + 1, h) : std::min(h - 1, y + 1)) * width_;

            for (int x = 0; x < w; ++x) {
                const size_t idx = row + static_cast<size_t>(x);

                const double self_n = static_cast<double>(dissolved_nutrient_[idx]);
                const double self_d = static_cast<double>(detritus_[idx]);
                const double self_vx = static_cast<double>(flow_vx_[idx]);
                const double self_vy = static_cast<double>(flow_vy_[idx]);
                const double self_cond = cell_diff_cond(idx);
                double n_diff_flux = 0.0;
                double n_adv_flux = 0.0;
                double d_adv_flux = 0.0;

                // Up neighbor (y - 1): positive flow_vy moves FROM up INTO self.
                if (has_up) {
                    const size_t nb = row_up + static_cast<size_t>(x);
                    const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                    if (diff_alpha > 0.0f) {
                        const double k_face = 0.5 * (cell_diff_cond(nb) + self_cond);
                        n_diff_flux += k_face * (nb_n - self_n);
                    }
                    if (do_nutr_adv || do_detr_adv) {
                        const double vy_face = 0.5 * (static_cast<double>(flow_vy_[nb]) + self_vy);
                        if (do_nutr_adv) {
                            const double c = std::clamp(vy_face * nutr_adv_ky, -kMaxCourant, kMaxCourant);
                            n_adv_flux += (c >= 0.0) ? (c * nb_n) : (c * self_n);
                        }
                        if (do_detr_adv) {
                            const double c = std::clamp(vy_face * detr_adv_ky, -kMaxCourant, kMaxCourant);
                            const double nb_d = static_cast<double>(detritus_[nb]);
                            d_adv_flux += (c >= 0.0) ? (c * nb_d) : (c * self_d);
                        }
                    }
                }
                // Down neighbor (y + 1): positive flow_vy moves FROM self INTO down.
                if (has_down) {
                    const size_t nb = row_down + static_cast<size_t>(x);
                    const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                    if (diff_alpha > 0.0f) {
                        const double k_face = 0.5 * (self_cond + cell_diff_cond(nb));
                        n_diff_flux += k_face * (nb_n - self_n);
                    }
                    if (do_nutr_adv || do_detr_adv) {
                        const double vy_face = 0.5 * (self_vy + static_cast<double>(flow_vy_[nb]));
                        if (do_nutr_adv) {
                            const double c = std::clamp(vy_face * nutr_adv_ky, -kMaxCourant, kMaxCourant);
                            n_adv_flux += (c >= 0.0) ? (-c * self_n) : (-c * nb_n);
                        }
                        if (do_detr_adv) {
                            const double c = std::clamp(vy_face * detr_adv_ky, -kMaxCourant, kMaxCourant);
                            const double nb_d = static_cast<double>(detritus_[nb]);
                            d_adv_flux += (c >= 0.0) ? (-c * self_d) : (-c * nb_d);
                        }
                    }
                }
                // Left neighbor (x - 1): positive flow_vx moves FROM left INTO self.
                if (toroidal || x > 0) {
                    const int xl = toroidal ? wrap_grid_index(x - 1, w) : (x - 1);
                    const size_t nb = row + static_cast<size_t>(xl);
                    const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                    if (diff_alpha > 0.0f) {
                        const double k_face = 0.5 * (cell_diff_cond(nb) + self_cond);
                        n_diff_flux += k_face * (nb_n - self_n);
                    }
                    if (do_nutr_adv || do_detr_adv) {
                        const double vx_face = 0.5 * (static_cast<double>(flow_vx_[nb]) + self_vx);
                        if (do_nutr_adv) {
                            const double c = std::clamp(vx_face * nutr_adv_kx, -kMaxCourant, kMaxCourant);
                            n_adv_flux += (c >= 0.0) ? (c * nb_n) : (c * self_n);
                        }
                        if (do_detr_adv) {
                            const double c = std::clamp(vx_face * detr_adv_kx, -kMaxCourant, kMaxCourant);
                            const double nb_d = static_cast<double>(detritus_[nb]);
                            d_adv_flux += (c >= 0.0) ? (c * nb_d) : (c * self_d);
                        }
                    }
                }
                // Right neighbor (x + 1): positive flow_vx moves FROM self INTO right.
                if (toroidal || x + 1 < w) {
                    const int xr = toroidal ? wrap_grid_index(x + 1, w) : (x + 1);
                    const size_t nb = row + static_cast<size_t>(xr);
                    const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                    if (diff_alpha > 0.0f) {
                        const double k_face = 0.5 * (self_cond + cell_diff_cond(nb));
                        n_diff_flux += k_face * (nb_n - self_n);
                    }
                    if (do_nutr_adv || do_detr_adv) {
                        const double vx_face = 0.5 * (self_vx + static_cast<double>(flow_vx_[nb]));
                        if (do_nutr_adv) {
                            const double c = std::clamp(vx_face * nutr_adv_kx, -kMaxCourant, kMaxCourant);
                            n_adv_flux += (c >= 0.0) ? (-c * self_n) : (-c * nb_n);
                        }
                        if (do_detr_adv) {
                            const double c = std::clamp(vx_face * detr_adv_kx, -kMaxCourant, kMaxCourant);
                            const double nb_d = static_cast<double>(detritus_[nb]);
                            d_adv_flux += (c >= 0.0) ? (-c * self_d) : (-c * nb_d);
                        }
                    }
                }

                const double updated_n = self_n + static_cast<double>(diff_alpha) * n_diff_flux + n_adv_flux;
                const double updated_d = self_d + d_adv_flux;
                nutrient_back_[idx] = updated_n > 0.0 ? static_cast<float>(updated_n) : 0.0f;
                detritus_back_[idx] = updated_d > 0.0 ? static_cast<float>(updated_d) : 0.0f;
            }
        }
    };

    const size_t eco_grain = std::max<size_t>(16U, 4096U / std::max<size_t>(width_, 1U));
    if (pool != nullptr) {
        pool->parallel_for(0, height_, eco_grain, transport_rows);
    } else {
        transport_rows(0, height_);
    }

    // Phase B: Update weather-coupled sunlight, temperature, conservative detritus decay -> nutrient,
    // and biome-wired conservative dissolved nutrient -> plant biomass growth.
    const bool any_active_front = config_.enable_weather && (
        weather_.fronts[0].active != 0U ||
        weather_.fronts[1].active != 0U ||
        weather_.fronts[2].active != 0U
    );
    auto biology_rows = [&](size_t y_begin, size_t y_end) {
        for (size_t yu = y_begin; yu < y_end; ++yu) {
            const size_t row = yu * width_;
            const float cell_wy = (static_cast<float>(yu) + 0.5f) * cell_h_;
            for (uint32_t x = 0; x < width_; ++x) {
                const size_t idx = row + x;
                const BiomeType b = static_cast<BiomeType>(biome_[idx]);
                const float base_t = base_temperature_[idx] + g_temp;

                float cloud_atten = 1.0f;
                float temp_delta_w = 0.0f;
                float eff_moist = moisture_[idx];
                if (any_active_front) {
                    const float cell_wx = (static_cast<float>(x) + 0.5f) * cell_w_;
                    const bool cold_b = (b == BiomeType::Alpine || b == BiomeType::Tundra);
                    const LocalWeatherSample lw = evaluate_weather_at(
                        weather_, cell_wx, cell_wy, config_.world_width, config_.world_height,
                        config_.topology, config_.weather_intensity, config_.enable_weather,
                        config_.weather_mode, base_t, cold_b
                    );
                    cloud_atten = 1.0f - 0.62f * lw.cloud_cover;
                    temp_delta_w = lw.temp_offset_c;
                    eff_moist = std::clamp(moisture_[idx] + 0.35f * lw.precip - 0.22f * lw.drought, 0.03f, 1.0f);
                }

                const float local_temp = std::clamp(base_t + temp_delta_w, -50.0f, 85.0f);
                temperature_[idx] = local_temp;

                const float local_sun = std::max(0.01f, base_light_[idx] * g_sun * cloud_atten);
                sunlight_[idx] = local_sun;

                float n = nutrient_back_[idx];
                float p = plant_biomass_[idx];
                float d = detritus_back_[idx];

                const float local_moist = eff_moist;
                // Exact conservative detritus -> dissolved nutrient decay.
                if (d > 0.0f && decay_frac > 0.0f) {
                    const float eff_decay = std::clamp(decay_frac * (0.40f + 0.60f * local_moist), 0.0f, 1.0f);
                    const float decayed = d * eff_decay;
                    d -= decayed;
                    if (d < kFlushZeroThreshold) {
                        n += d;
                        d = 0.0f;
                    }
                    n += decayed;
                }

                // Exact conservative dissolved nutrient -> plant biomass growth wired to biomes,
                // with Michaelis-Menten nutrient uptake, logistic carrying-capacity taper, and
                // cell-area scaling so areal productivity scales cleanly with world size.
                const float area_scale = cell_area_scale();
                const float local_cap = cap * biome_carrying_capacity_scale(b) * area_scale;
                if (n > 0.0f && p < local_cap && growth_dt > 0.0f && local_sun > 0.0f && local_cap > 1e-4f) {
                    const float temp_suit = temperature_suitability(local_temp);
                    const float fert = biome_fertility_scale(b);
                    float eco_mult = 0.0f;
                    if (elevation_[idx] < sea_z) {
                        // Aquatic plants thrive in sunlit shallows/reefs, tapering off in deep dark seas.
                        eco_mult = local_sun * temp_suit * fert;
                    } else {
                        // Terrestrial plant growth scales with moisture * sunlight * temp_suitability.
                        const float slope_ok = std::clamp(1.0f - 0.65f * slope_[idx], 0.15f, 1.0f);
                        eco_mult = local_moist * local_sun * temp_suit * slope_ok * fert;
                    }
                    const float nutr_lim = n / (n + 0.35f * area_scale);
                    const float cap_lim = std::max(0.0f, 1.0f - p / local_cap);
                    const float potential = growth_dt * eco_mult * nutr_lim * cap_lim * (0.22f * area_scale + p);
                    const float room = local_cap - p;
                    const float grown = std::min({n, room, potential});
                    if (grown > 0.0f) {
                        n -= grown;
                        p += grown;
                    }
                }

                // Strictly conservative natural plant senescence / turnover:
                // 85% mineralizes directly back to dissolved nutrients (preventing nutrient lock-up
                // without turning all vegetation into a carnivore detritus buffet) and 15% sheds as detritus.
                // Gated on active growth & decay so frozen-field unit tests remain undisturbed.
                if (p > 0.0f && growth_dt > 0.0f && decay_frac > 0.0f && local_cap > 1e-4f) {
                    const float crowd = std::clamp(p / local_cap, 0.0f, 1.5f);
                    const float sen_rate = (0.0025f + 0.0085f * crowd) * dt;
                    const float shed = std::min(p, p * std::clamp(sen_rate, 0.0f, 0.25f));
                    const float to_detr = shed * 0.25f;
                    const float to_nutr = shed - to_detr;
                    p -= shed;
                    d += to_detr;
                    n += to_nutr;
                }

                dissolved_nutrient_[idx] = std::max(0.0f, n);
                plant_biomass_[idx] = std::max(0.0f, p);
                detritus_[idx] = std::max(0.0f, d);
            }
        }
    };

    if (pool != nullptr) {
        pool->parallel_for(0, height_, eco_grain, biology_rows);
    } else {
        biology_rows(0, height_);
    }
}

void FieldGrid::step_pheromones(float dt, ThreadPool* pool) {
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);
    if (phero_tile_cols_ == 0U || phero_tile_rows_ == 0U) {
        init_pheromone_tiles();
    }

    std::array<float, kPheromoneChannels> diff_alphas{};
    std::array<float, kPheromoneChannels> retains{};
    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        diff_alphas[ch] = std::clamp(config_.pheromone_diffusion[ch] * dt * 10.0f, 0.0f, 0.2f);
        retains[ch] = std::exp(-std::max(0.0f, config_.pheromone_decay[ch]) * dt);
    }

    const int tcols = static_cast<int>(phero_tile_cols_);
    const int trows = static_cast<int>(phero_tile_rows_);
    const size_t ntiles = static_cast<size_t>(tcols) * static_cast<size_t>(trows);

    struct EvalTask {
        uint32_t ch;
        uint32_t tx;
        uint32_t ty;
    };
    std::vector<EvalTask> tasks;
    tasks.reserve(kPheromoneChannels * ntiles);

    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        const auto& act = phero_tile_active_[ch];
        auto& eval = phero_tile_eval_[ch];
        auto& next = phero_tile_next_[ch];
        if (act.size() != ntiles) {
            phero_tile_active_[ch].assign(ntiles, 1U);
            eval.assign(ntiles, 0U);
            next.assign(ntiles, 0U);
        }
        std::fill(eval.begin(), eval.end(), 0U);
        std::fill(next.begin(), next.end(), 0U);

        for (int ty = 0; ty < trows; ++ty) {
            for (int tx = 0; tx < tcols; ++tx) {
                if (act[static_cast<size_t>(ty) * phero_tile_cols_ + static_cast<size_t>(tx)] == 0U) {
                    continue;
                }
                static constexpr int kTdx[5] = {0, -1, 1, 0, 0};
                static constexpr int kTdy[5] = {0, 0, 0, -1, 1};
                for (int d = 0; d < 5; ++d) {
                    int ntx = tx + kTdx[d];
                    int nty = ty + kTdy[d];
                    if (toroidal) {
                        ntx = wrap_grid_index(ntx, tcols);
                        nty = wrap_grid_index(nty, trows);
                    } else if (ntx < 0 || ntx >= tcols || nty < 0 || nty >= trows) {
                        continue;
                    }
                    eval[static_cast<size_t>(nty) * phero_tile_cols_ + static_cast<size_t>(ntx)] = 1U;
                }
            }
        }
        for (int ty = 0; ty < trows; ++ty) {
            for (int tx = 0; tx < tcols; ++tx) {
                if (eval[static_cast<size_t>(ty) * phero_tile_cols_ + static_cast<size_t>(tx)] != 0U) {
                    tasks.push_back(EvalTask{ch, static_cast<uint32_t>(tx), static_cast<uint32_t>(ty)});
                }
            }
        }
    }

    if (tasks.empty()) {
        return;
    }

    auto eval_tiles = [&](size_t t_beg, size_t t_end) {
        for (size_t ti = t_beg; ti < t_end; ++ti) {
            const EvalTask et = tasks[ti];
            const uint32_t ch = et.ch;
            const float diff_alpha = diff_alphas[ch];
            const float retain = retains[ch];
            const auto& src = pheromone_[ch];
            auto& dst = pheromone_back_[ch];

            const int x_start = static_cast<int>(et.tx * kPheroTileSize);
            const int x_stop = std::min(w, x_start + static_cast<int>(kPheroTileSize));
            const int y_start = static_cast<int>(et.ty * kPheroTileSize);
            const int y_stop = std::min(h, y_start + static_cast<int>(kPheroTileSize));

            bool any_nonzero = false;
            for (int y = y_start; y < y_stop; ++y) {
                const size_t row = static_cast<size_t>(y) * width_;
                const bool has_up = toroidal || (y > 0);
                const bool has_down = toroidal || (y + 1 < h);
                const size_t row_up = static_cast<size_t>(toroidal ? wrap_grid_index(y - 1, h) : std::max(0, y - 1)) * width_;
                const size_t row_down = static_cast<size_t>(toroidal ? wrap_grid_index(y + 1, h) : std::min(h - 1, y + 1)) * width_;

                for (int x = x_start; x < x_stop; ++x) {
                    const size_t idx = row + static_cast<size_t>(x);
                    const float self_v = src[idx];
                    float flux = 0.0f;
                    if (diff_alpha > 0.0f) {
                        if (has_up) {
                            flux += src[row_up + static_cast<size_t>(x)] - self_v;
                        }
                        if (has_down) {
                            flux += src[row_down + static_cast<size_t>(x)] - self_v;
                        }
                        if (toroidal || x > 0) {
                            const int xl = toroidal ? wrap_grid_index(x - 1, w) : (x - 1);
                            flux += src[row + static_cast<size_t>(xl)] - self_v;
                        }
                        if (toroidal || x + 1 < w) {
                            const int xr = toroidal ? wrap_grid_index(x + 1, w) : (x + 1);
                            flux += src[row + static_cast<size_t>(xr)] - self_v;
                        }
                    }

                    float val = (self_v + diff_alpha * flux) * retain;
                    if (val < kFlushZeroThreshold) {
                        val = 0.0f;
                    } else {
                        any_nonzero = true;
                    }
                    dst[idx] = val;
                }
            }
            phero_tile_next_[ch][static_cast<size_t>(et.ty) * phero_tile_cols_ + et.tx] = any_nonzero ? 1U : 0U;
        }
    };

    if (pool != nullptr && tasks.size() >= 16U) {
        pool->parallel_for(0, tasks.size(), 8U, eval_tiles);
    } else {
        eval_tiles(0, tasks.size());
    }

    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        pheromone_[ch].swap(pheromone_back_[ch]);
    }

    // Zero newly-deactivated tiles in pheromone_back_ so both double buffers stay 0.0f on inactive tiles.
    auto clean_retired = [&](size_t t_beg, size_t t_end) {
        for (size_t ti = t_beg; ti < t_end; ++ti) {
            const EvalTask et = tasks[ti];
            const size_t tidx = static_cast<size_t>(et.ty) * phero_tile_cols_ + et.tx;
            if (phero_tile_next_[et.ch][tidx] != 0U) {
                continue;
            }
            auto& back = pheromone_back_[et.ch];
            const int x_start = static_cast<int>(et.tx * kPheroTileSize);
            const int x_stop = std::min(w, x_start + static_cast<int>(kPheroTileSize));
            const int y_start = static_cast<int>(et.ty * kPheroTileSize);
            const int y_stop = std::min(h, y_start + static_cast<int>(kPheroTileSize));
            for (int y = y_start; y < y_stop; ++y) {
                const size_t row = static_cast<size_t>(y) * width_;
                std::fill(back.begin() + static_cast<ptrdiff_t>(row + static_cast<size_t>(x_start)),
                          back.begin() + static_cast<ptrdiff_t>(row + static_cast<size_t>(x_stop)),
                          0.0f);
            }
        }
    };
    if (pool != nullptr && tasks.size() >= 32U) {
        pool->parallel_for(0, tasks.size(), 16U, clean_retired);
    } else {
        clean_retired(0, tasks.size());
    }

    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        phero_tile_active_[ch].swap(phero_tile_next_[ch]);
    }
}

uint32_t FieldGrid::index_of(int gx, int gy) const noexcept {
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const int ix = (config_.topology == Topology::Toroidal)
        ? wrap_grid_index(gx, w)
        : clamp_grid_index(gx, w);
    const int iy = (config_.topology == Topology::Toroidal)
        ? wrap_grid_index(gy, h)
        : clamp_grid_index(gy, h);
    return static_cast<uint32_t>(iy) * width_ + static_cast<uint32_t>(ix);
}

void FieldGrid::world_to_grid(float wx, float wy, int& gx, int& gy) const noexcept {
    const float nx = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float ny = apply_topology_coord(wy, config_.world_height, config_.topology);
    gx = std::clamp(static_cast<int>(std::floor(nx * inv_cell_w_)), 0, static_cast<int>(width_) - 1);
    gy = std::clamp(static_cast<int>(std::floor(ny * inv_cell_h_)), 0, static_cast<int>(height_) - 1);
}

bool FieldGrid::is_rock_cell(int gx, int gy) const noexcept {
    if (width_ == 0 || height_ == 0) {
        return false;
    }
    return rock_[index_of(gx, gy)] != 0U;
}

bool FieldGrid::is_rock_at(float wx, float wy) const noexcept {
    if (width_ == 0 || height_ == 0) {
        return false;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    return rock_[static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)] != 0U;
}

float FieldGrid::sample_bilinear(const std::vector<float>& field, float wx, float wy) const noexcept {
    if (width_ == 0 || height_ == 0 || field.empty()) {
        return 0.0f;
    }
    const float nx = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float ny = apply_topology_coord(wy, config_.world_height, config_.topology);

    // Cell centers lie at (cx + 0.5) * cell_w.
    const float fx = nx * inv_cell_w_ - 0.5f;
    const float fy = ny * inv_cell_h_ - 0.5f;

    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const float v00 = std::atomic_ref<const float>(field[index_of(x0, y0)]).load(std::memory_order_relaxed);
    const float v10 = std::atomic_ref<const float>(field[index_of(x0 + 1, y0)]).load(std::memory_order_relaxed);
    const float v01 = std::atomic_ref<const float>(field[index_of(x0, y0 + 1)]).load(std::memory_order_relaxed);
    const float v11 = std::atomic_ref<const float>(field[index_of(x0 + 1, y0 + 1)]).load(std::memory_order_relaxed);

    const float a = v00 + (v10 - v00) * tx;
    const float b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

float FieldGrid::sample_height(float wx, float wy) const noexcept {
    return sample_bilinear(elevation_, wx, wy);
}

Vec3 FieldGrid::sample_normal(float wx, float wy) const noexcept {
    if (width_ == 0 || height_ == 0 || normal_x_.empty()) {
        return {0.0f, 0.0f, 1.0f};
    }
    const Vec3 raw{
        sample_bilinear(normal_x_, wx, wy),
        sample_bilinear(normal_y_, wx, wy),
        sample_bilinear(normal_z_, wx, wy),
    };
    return raw.normalized({0.0f, 0.0f, 1.0f});
}

float FieldGrid::sample_slope(float wx, float wy) const noexcept {
    return sample_bilinear(slope_, wx, wy);
}

float FieldGrid::sample_water_depth(float wx, float wy) const noexcept {
    if (width_ == 0U || height_ == 0U || elevation_.empty()) {
        return 0.0f;
    }
    return sea_level_z() - sample_height(wx, wy);
}

float FieldGrid::sample_effective_water_depth(float wx, float wy) const noexcept {
    if (width_ == 0U || height_ == 0U || elevation_.empty()) {
        return 0.0f;
    }
    return effective_sea_level_z() - sample_height(wx, wy);
}

float FieldGrid::sample_moisture(float wx, float wy) const noexcept {
    return sample_bilinear(moisture_, wx, wy);
}

float FieldGrid::sample_river_flux(float wx, float wy) const noexcept {
    return sample_bilinear(river_flux_, wx, wy);
}

BiomeType FieldGrid::sample_biome(float wx, float wy) const noexcept {
    if (width_ == 0 || height_ == 0 || biome_.empty()) {
        return BiomeType::ShallowsReef;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    return static_cast<BiomeType>(biome_[static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)]);
}

float FieldGrid::sample_sunlight(float wx, float wy) const noexcept {
    return sample_bilinear(sunlight_, wx, wy);
}

float FieldGrid::sample_temperature(float wx, float wy) const noexcept {
    return sample_bilinear(temperature_, wx, wy);
}

float FieldGrid::sample_geothermal(float wx, float wy) const noexcept {
    return sample_bilinear(geothermal_, wx, wy);
}

float FieldGrid::sample_nutrient(float wx, float wy) const noexcept {
    return sample_bilinear(dissolved_nutrient_, wx, wy);
}

float FieldGrid::sample_plant(float wx, float wy) const noexcept {
    return sample_bilinear(plant_biomass_, wx, wy);
}

float FieldGrid::sample_detritus(float wx, float wy) const noexcept {
    return sample_bilinear(detritus_, wx, wy);
}

Vec2 FieldGrid::sample_flow(float wx, float wy) const noexcept {
    return {
        sample_bilinear(flow_vx_, wx, wy),
        sample_bilinear(flow_vy_, wx, wy),
    };
}

LocalWeatherSample FieldGrid::sample_weather(float wx, float wy) const noexcept {
    if (width_ == 0U || height_ == 0U || biome_.empty()) {
        return LocalWeatherSample{};
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    const BiomeType b = static_cast<BiomeType>(biome_[idx]);
    const float local_base_t = base_temperature_[idx] + cycle_.global_temp_offset;
    const bool cold_b = (b == BiomeType::Alpine || b == BiomeType::Tundra);
    return evaluate_weather_at(
        weather_, wx, wy, config_.world_width, config_.world_height,
        config_.topology, config_.weather_intensity, config_.enable_weather,
        config_.weather_mode, local_base_t, cold_b
    );
}

Vec2 FieldGrid::sample_wind(float wx, float wy, float wz) const noexcept {
    if (!config_.enable_weather || width_ == 0U || height_ == 0U) {
        return {0.0f, 0.0f};
    }
    const LocalWeatherSample lw = sample_weather(wx, wy);
    const float base_z = std::max(sample_height(wx, wy), effective_sea_level_z());
    const float agl = std::max(0.0f, wz - base_z);
    const float alt_scale = 1.0f + 0.45f * std::clamp(agl / 80.0f, 0.0f, 1.0f);
    // Ground-level canopy/rock shelter gently reduces wind speed close to terrain.
    const float shelter_damp = (agl < 18.0f) ? (1.0f - 0.35f * sample_shelter(wx, wy) * (1.0f - agl / 18.0f)) : 1.0f;
    return lw.wind * (alt_scale * shelter_damp);
}

float FieldGrid::sample_vision_weather_scale(float wx, float wy, float water_depth) const noexcept {
    if (!config_.enable_weather || width_ == 0U || height_ == 0U) {
        return 1.0f;
    }
    const LocalWeatherSample lw = sample_weather(wx, wy);
    if (water_depth > 2.0f) {
        return std::clamp(1.0f - 0.08f * lw.cloud_cover, 0.85f, 1.0f);
    }
    return std::clamp(1.0f - 0.42f * lw.fog - 0.16f * lw.precip, 0.50f, 1.0f);
}

float FieldGrid::sample_updraft(float wx, float wy) const noexcept {
    if (width_ == 0U || height_ == 0U || elevation_.empty()) {
        return 0.0f;
    }
    const float wd = sample_effective_water_depth(wx, wy);
    const LocalWeatherSample lw = sample_weather(wx, wy);
    // Solar thermal lift over warm, dry sunlit land (boosted in Clear/Drought, suppressed under Rain/Clouds).
    float thermal = 0.0f;
    if (wd <= 0.0f) {
        const float sun = std::clamp(cycle_.global_sunlight, 0.0f, 1.0f);
        const float temp = sample_temperature(wx, wy);
        const float moist = std::clamp(sample_moisture(wx, wy), 0.0f, 1.0f);
        const float temp_warmth = std::clamp((temp - 14.0f) / 18.0f, 0.0f, 1.35f);
        const float dryness = 1.0f - 0.65f * moist;
        const float weather_therm = (1.0f - 0.62f * lw.cloud_cover) *
                                    (1.0f - 0.70f * lw.precip) *
                                    (1.0f + 0.42f * lw.drought);
        const float geo_therm = 0.35f * sample_geothermal(wx, wy);
        thermal = sun * temp_warmth * dryness * 0.95f * std::max(0.05f, weather_therm) + geo_therm;
    } else {
        // Gentle cool downdraft over open deep ocean water
        thermal = -0.06f * std::clamp(wd / std::max(effective_sea_level_z(), 1.0f), 0.0f, 1.0f);
    }

    // Orographic ridge lift on windward slopes driven by live weather wind (with seasonal fallback).
    float ridge = 0.0f;
    const float sl = sample_slope(wx, wy);
    if (sl > 0.12f) {
        const Vec3 nrm = sample_normal(wx, wy);
        float wind_x = 0.0f;
        float wind_y = 0.0f;
        float wind_scale = 0.0f;
        const float live_wspd = lw.wind.length();
        if (config_.enable_weather && live_wspd > 0.5f) {
            wind_x = lw.wind.x / live_wspd;
            wind_y = lw.wind.y / live_wspd;
            wind_scale = std::clamp(live_wspd / 12.0f, 0.25f, 2.0f);
        } else if (config_.current_strength > 0.0f) {
            const float wind_ang = 0.55f + kTwoPi * cycle_.season_phase;
            wind_x = std::cos(wind_ang);
            wind_y = std::sin(wind_ang);
            wind_scale = std::clamp(config_.current_strength / 18.0f, 0.0f, 1.5f);
        }
        // Windward slope faces into the wind: dot(normal_xy, -wind) > 0
        const float windward = -(nrm.x * wind_x + nrm.y * wind_y);
        if (windward > 0.0f && wind_scale > 0.0f) {
            ridge = windward * (sl - 0.10f) * 2.2f * wind_scale;
        }
    }

    return std::clamp(thermal + ridge, -0.25f, 1.5f);
}

float FieldGrid::sample_shelter(float wx, float wy) const noexcept {
    if (width_ == 0U || height_ == 0U || biome_.empty()) {
        return 0.0f;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    const BiomeType b = static_cast<BiomeType>(biome_[idx]);

    // 1. Canopy cover from Forest / dense vegetation biomass.
    const float local_cap = std::max(0.25f, config_.plant_carrying_capacity * cell_area_scale());
    const float plant_v = std::atomic_ref<const float>(plant_biomass_[idx]).load(std::memory_order_relaxed);
    const float plant_frac = std::clamp(plant_v / local_cap, 0.0f, 1.0f);

    float canopy = 0.0f;
    if (b == BiomeType::Forest || b == BiomeType::Swamp) {
        canopy = std::clamp(0.32f + 0.60f * plant_frac, 0.0f, 0.92f);
    } else if (b == BiomeType::Savanna) {
        canopy = std::clamp(0.16f + 0.40f * plant_frac, 0.0f, 0.55f);
    } else if (b == BiomeType::Meadow || b == BiomeType::BeachMarsh || b == BiomeType::ShallowsReef) {
        canopy = std::clamp(0.42f * std::max(0.0f, plant_frac - 0.20f), 0.0f, 0.45f);
    } else if (b == BiomeType::Tundra) {
        canopy = std::clamp(0.18f * plant_frac, 0.0f, 0.22f);
    }

    // 2. Rock ledge / cavern overhang cover from adjacent rock_mask cells & steep cliff faces.
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);
    static constexpr int kDx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
    static constexpr int kDy[8] = {0, 0, -1, 1, -1, -1, 1, 1};
    static constexpr float kW[8] = {0.26f, 0.26f, 0.26f, 0.26f, 0.13f, 0.13f, 0.13f, 0.13f};

    float rock_cover = 0.0f;
    if (rock_[idx] != 0U) {
        rock_cover = 0.85f;
    } else {
        for (int k = 0; k < 8; ++k) {
            const int nx = gx + kDx[k];
            const int ny = gy + kDy[k];
            if (!toroidal && (nx < 0 || nx >= w || ny < 0 || ny >= h)) {
                continue;
            }
            const uint32_t nidx = index_of(nx, ny);
            if (rock_[nidx] != 0U) {
                rock_cover += kW[k];
            } else if (slope_[nidx] >= 0.48f) {
                rock_cover += kW[k] * 0.45f;
            }
        }
        if (slope_[idx] >= 0.42f) {
            rock_cover += 0.16f;
        }
        rock_cover = std::clamp(rock_cover, 0.0f, 0.85f);
    }

    return std::clamp(canopy + rock_cover * (1.0f - 0.35f * canopy), 0.0f, 1.0f);
}

float FieldGrid::sample_pheromone(uint32_t channel, float wx, float wy) const noexcept {
    if (channel >= kPheromoneChannels) {
        return 0.0f;
    }
    return sample_bilinear(pheromone_[channel], wx, wy);
}

Vec2 FieldGrid::sample_pheromone_gradient(uint32_t channel, float wx, float wy) const noexcept {
    if (channel >= kPheromoneChannels || width_ == 0 || height_ == 0) {
        return {0.0f, 0.0f};
    }
    const float px = sample_bilinear(pheromone_[channel], wx + cell_w_, wy);
    const float mx = sample_bilinear(pheromone_[channel], wx - cell_w_, wy);
    const float py = sample_bilinear(pheromone_[channel], wx, wy + cell_h_);
    const float my = sample_bilinear(pheromone_[channel], wx, wy - cell_h_);
    return {
        (px - mx) / (2.0f * cell_w_),
        (py - my) / (2.0f * cell_h_),
    };
}

void FieldGrid::sample_biome_color(float wx, float wy, float& r, float& g, float& b) const noexcept {
    if (width_ == 0 || height_ == 0) {
        r = 0.1f;
        g = 0.25f;
        b = 0.35f;
        return;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    const float light = std::clamp(sunlight_[idx], 0.0f, 1.0f);
    const float cap = std::max(config_.plant_carrying_capacity, 0.1f);
    const float plant_frac = std::clamp(plant_biomass_[idx] / cap, 0.0f, 1.0f);
    const float detr_frac = std::clamp(detritus_[idx] / 2.0f, 0.0f, 1.0f);

    float br = 0.12f;
    float bg = 0.30f;
    float bb = 0.42f;
    switch (static_cast<BiomeType>(biome_[idx])) {
        case BiomeType::DeepSea:
            br = 0.04f + 0.06f * light;
            bg = 0.10f + 0.16f * light;
            bb = 0.22f + 0.28f * light;
            break;
        case BiomeType::ShallowsReef:
            br = 0.10f + 0.14f * light;
            bg = 0.28f + 0.32f * light;
            bb = 0.36f + 0.30f * light;
            break;
        case BiomeType::BeachMarsh:
            br = 0.56f * (0.45f + 0.55f * light);
            bg = 0.52f * (0.45f + 0.55f * light);
            bb = 0.36f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Meadow:
            br = 0.30f * (0.45f + 0.55f * light);
            bg = 0.54f * (0.45f + 0.55f * light);
            bb = 0.22f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Forest:
            br = 0.14f * (0.45f + 0.55f * light);
            bg = 0.38f * (0.45f + 0.55f * light);
            bb = 0.16f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Desert:
            br = 0.72f * (0.45f + 0.55f * light);
            bg = 0.56f * (0.45f + 0.55f * light);
            bb = 0.34f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Alpine:
            br = 0.62f * (0.45f + 0.55f * light);
            bg = 0.65f * (0.45f + 0.55f * light);
            bb = 0.70f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Swamp:
            br = 0.16f * (0.45f + 0.55f * light);
            bg = 0.30f * (0.45f + 0.55f * light);
            bb = 0.18f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Savanna:
            br = 0.64f * (0.45f + 0.55f * light);
            bg = 0.54f * (0.45f + 0.55f * light);
            bb = 0.24f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Tundra:
            br = 0.46f * (0.45f + 0.55f * light);
            bg = 0.50f * (0.45f + 0.55f * light);
            bb = 0.52f * (0.45f + 0.55f * light);
            break;
        case BiomeType::Volcanic:
            br = 0.20f * (0.45f + 0.55f * light);
            bg = 0.18f * (0.45f + 0.55f * light);
            bb = 0.19f * (0.45f + 0.55f * light);
            break;
    }

    // Blend living plant vegetation tint.
    br = br * (1.0f - 0.38f * plant_frac) + 0.16f * (0.38f * plant_frac);
    bg = bg * (1.0f - 0.45f * plant_frac) + 0.58f * (0.45f * plant_frac);
    bb = bb * (1.0f - 0.45f * plant_frac) + 0.18f * (0.45f * plant_frac);

    // Subtle warm-brown tint from organic detritus.
    br = br * (1.0f - 0.30f * detr_frac) + 0.45f * (0.30f * detr_frac);
    bg = bg * (1.0f - 0.30f * detr_frac) + 0.30f * (0.30f * detr_frac);
    bb = bb * (1.0f - 0.30f * detr_frac) + 0.18f * (0.30f * detr_frac);

    r = std::clamp(br, 0.0f, 1.0f);
    g = std::clamp(bg, 0.0f, 1.0f);
    b = std::clamp(bb, 0.0f, 1.0f);
}

float FieldGrid::graze_plant(float wx, float wy, float requested) noexcept {
    if (!(requested > 0.0f) || !std::isfinite(requested) || width_ == 0 || height_ == 0) {
        return 0.0f;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    const float taken = std::min(requested, plant_biomass_[idx]);
    plant_biomass_[idx] -= taken;
    if (plant_biomass_[idx] < 0.0f) {
        plant_biomass_[idx] = 0.0f;
    }
    return taken;
}

float FieldGrid::consume_detritus(float wx, float wy, float requested) noexcept {
    if (!(requested > 0.0f) || !std::isfinite(requested) || width_ == 0 || height_ == 0) {
        return 0.0f;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    const float taken = std::min(requested, detritus_[idx]);
    detritus_[idx] -= taken;
    if (detritus_[idx] < 0.0f) {
        detritus_[idx] = 0.0f;
    }
    return taken;
}

float FieldGrid::consume_nutrient(float wx, float wy, float requested) noexcept {
    if (!(requested > 0.0f) || !std::isfinite(requested) || width_ == 0 || height_ == 0) {
        return 0.0f;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    const float taken = std::min(requested, dissolved_nutrient_[idx]);
    dissolved_nutrient_[idx] -= taken;
    if (dissolved_nutrient_[idx] < 0.0f) {
        dissolved_nutrient_[idx] = 0.0f;
    }
    return taken;
}

float FieldGrid::nutrient_at(float wx, float wy) const noexcept {
    if (width_ == 0 || height_ == 0) {
        return 0.0f;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    return dissolved_nutrient_[idx];
}

bool FieldGrid::deposit_detritus(float wx, float wy, float amount) noexcept {
    if (!(amount > 0.0f) || !std::isfinite(amount) || width_ == 0 || height_ == 0) {
        return false;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    detritus_[idx] += amount;
    return true;
}

bool FieldGrid::deposit_nutrient(float wx, float wy, float amount) noexcept {
    if (!(amount > 0.0f) || !std::isfinite(amount) || width_ == 0 || height_ == 0) {
        return false;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    dissolved_nutrient_[idx] += amount;
    return true;
}

void FieldGrid::emit_pheromone(uint32_t channel, float wx, float wy, float amount) noexcept {
    if (channel >= kPheromoneChannels || !(amount > 0.0f) || !std::isfinite(amount) ||
        width_ == 0 || height_ == 0) {
        return;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    pheromone_[channel][idx] = std::min(100.0f, pheromone_[channel][idx] + amount);
    mark_pheromone_cell_active(channel, gx, gy);
}

namespace {

[[nodiscard]] inline float atomic_take_nonneg(float& cell, float requested) noexcept {
    std::atomic_ref<float> ref(cell);
    float cur = ref.load(std::memory_order_relaxed);
    for (;;) {
        if (!(cur > 0.0f)) {
            return 0.0f;
        }
        const float want = std::min(requested, cur);
        const float next = std::max(0.0f, cur - want);
        const float taken = cur - next;
        if (ref.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return taken;
        }
    }
}

inline void atomic_add_f32(float& cell, float amount) noexcept {
    std::atomic_ref<float> ref(cell);
    float cur = ref.load(std::memory_order_relaxed);
    while (!ref.compare_exchange_weak(cur, cur + amount, std::memory_order_relaxed, std::memory_order_relaxed)) {}
}

inline void atomic_add_clamped_f32(float& cell, float amount, float hi) noexcept {
    std::atomic_ref<float> ref(cell);
    float cur = ref.load(std::memory_order_relaxed);
    for (;;) {
        const float next = std::min(hi, cur + amount);
        if (ref.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return;
        }
    }
}

} // namespace

float FieldGrid::atomic_graze_plant(float wx, float wy, float requested) noexcept {
    if (!(requested > 0.0f) || !std::isfinite(requested) || width_ == 0 || height_ == 0) {
        return 0.0f;
    }
    int gx = 0, gy = 0;
    world_to_grid(wx, wy, gx, gy);
    return atomic_take_nonneg(plant_biomass_[static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)], requested);
}

float FieldGrid::atomic_consume_detritus(float wx, float wy, float requested) noexcept {
    if (!(requested > 0.0f) || !std::isfinite(requested) || width_ == 0 || height_ == 0) {
        return 0.0f;
    }
    int gx = 0, gy = 0;
    world_to_grid(wx, wy, gx, gy);
    return atomic_take_nonneg(detritus_[static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)], requested);
}

float FieldGrid::atomic_consume_nutrient(float wx, float wy, float requested) noexcept {
    if (!(requested > 0.0f) || !std::isfinite(requested) || width_ == 0 || height_ == 0) {
        return 0.0f;
    }
    int gx = 0, gy = 0;
    world_to_grid(wx, wy, gx, gy);
    return atomic_take_nonneg(dissolved_nutrient_[static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)], requested);
}

bool FieldGrid::atomic_deposit_detritus(float wx, float wy, float amount) noexcept {
    if (!(amount > 0.0f) || !std::isfinite(amount) || width_ == 0 || height_ == 0) {
        return false;
    }
    int gx = 0, gy = 0;
    world_to_grid(wx, wy, gx, gy);
    atomic_add_f32(detritus_[static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)], amount);
    return true;
}

bool FieldGrid::atomic_deposit_nutrient(float wx, float wy, float amount) noexcept {
    if (!(amount > 0.0f) || !std::isfinite(amount) || width_ == 0 || height_ == 0) {
        return false;
    }
    int gx = 0, gy = 0;
    world_to_grid(wx, wy, gx, gy);
    atomic_add_f32(dissolved_nutrient_[static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)], amount);
    return true;
}

void FieldGrid::atomic_emit_pheromone(uint32_t channel, float wx, float wy, float amount) noexcept {
    if (channel >= kPheromoneChannels || !(amount > 0.0f) || !std::isfinite(amount) ||
        width_ == 0 || height_ == 0) {
        return;
    }
    int gx = 0, gy = 0;
    world_to_grid(wx, wy, gx, gy);
    atomic_add_clamped_f32(pheromone_[channel][static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx)], amount, 100.0f);
    mark_pheromone_cell_active(channel, gx, gy);
}

namespace {

template <typename Fn>
uint32_t for_each_brush_cell(
    uint32_t width,
    uint32_t height,
    float world_w,
    float world_h,
    float cell_w,
    float cell_h,
    Topology topology,
    float wx,
    float wy,
    float radius,
    Fn&& fn
) {
    if (width == 0 || height == 0 || !std::isfinite(wx) || !std::isfinite(wy) ||
        !std::isfinite(radius) || radius <= 0.0f) {
        return 0U;
    }
    const float cx = apply_topology_coord(wx, world_w, topology);
    const float cy = apply_topology_coord(wy, world_h, topology);
    const float r = std::clamp(radius, 0.5f * std::min(cell_w, cell_h), std::max(world_w, world_h));
    const float r_sq = r * r;

    const int rx = std::min(static_cast<int>(std::ceil(r / cell_w)) + 1, static_cast<int>(width));
    const int ry = std::min(static_cast<int>(std::ceil(r / cell_h)) + 1, static_cast<int>(height));
    const int cgx = std::clamp(static_cast<int>(std::floor(cx / cell_w)), 0, static_cast<int>(width) - 1);
    const int cgy = std::clamp(static_cast<int>(std::floor(cy / cell_h)), 0, static_cast<int>(height) - 1);

    const bool full_x = (topology == Topology::Toroidal && (2 * rx + 1) >= static_cast<int>(width));
    const bool full_y = (topology == Topology::Toroidal && (2 * ry + 1) >= static_cast<int>(height));

    const int x_lo = full_x ? 0 : (cgx - rx);
    const int x_hi = full_x ? (static_cast<int>(width) - 1) : (cgx + rx);
    const int y_lo = full_y ? 0 : (cgy - ry);
    const int y_hi = full_y ? (static_cast<int>(height) - 1) : (cgy + ry);

    uint32_t modified = 0U;
    for (int gy_raw = y_lo; gy_raw <= y_hi; ++gy_raw) {
        int gy = gy_raw;
        if (topology == Topology::Toroidal) {
            gy = wrap_grid_index(gy, static_cast<int>(height));
        } else if (gy < 0 || gy >= static_cast<int>(height)) {
            continue;
        }
        const float cell_cy = (static_cast<float>(gy) + 0.5f) * cell_h;
        const float dy = shortest_delta(cy, cell_cy, world_h, topology);
        const float dy_sq = dy * dy;
        if (dy_sq > r_sq) {
            continue;
        }

        for (int gx_raw = x_lo; gx_raw <= x_hi; ++gx_raw) {
            int gx = gx_raw;
            if (topology == Topology::Toroidal) {
                gx = wrap_grid_index(gx, static_cast<int>(width));
            } else if (gx < 0 || gx >= static_cast<int>(width)) {
                continue;
            }
            const float cell_cx = (static_cast<float>(gx) + 0.5f) * cell_w;
            const float dx = shortest_delta(cx, cell_cx, world_w, topology);
            const float d_sq = dx * dx + dy_sq;
            if (d_sq > r_sq) {
                continue;
            }
            const float falloff = 1.0f - std::sqrt(d_sq) / r;
            const size_t idx = static_cast<size_t>(gy) * width + static_cast<size_t>(gx);
            if (fn(idx, std::clamp(falloff, 0.0f, 1.0f))) {
                ++modified;
            }
        }
    }
    return modified;
}

} // namespace

uint32_t FieldGrid::apply_terrain_sculpt_brush(float wx, float wy, float radius, float delta_height) {
    if (!std::isfinite(delta_height) || delta_height == 0.0f || width_ == 0 || height_ == 0) {
        return 0U;
    }
    const float h_scale = std::max(config_.terrain_height_scale, 1e-4f);
    const float sea_z = base_sea_level_z();

    const uint32_t modified = for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float falloff) -> bool {
            const float weight = smoothstep(falloff);
            if (weight <= 1e-5f) {
                return false;
            }
            const float old_h = elevation_[idx];
            const float new_h = std::clamp(old_h + delta_height * weight, 0.0f, h_scale);
            const float dh = new_h - old_h;
            if (std::abs(dh) <= 1e-6f) {
                return false;
            }
            elevation_[idx] = new_h;
            const float cool_delta =
                elevation_temp_cooling(old_h, sea_z, h_scale) -
                elevation_temp_cooling(new_h, sea_z, h_scale);
            base_temperature_[idx] = std::clamp(base_temperature_[idx] + cool_delta, -40.0f, 80.0f);
            record_dirty_cell(static_cast<uint32_t>(idx % width_), static_cast<uint32_t>(idx / width_));
            return true;
        }
    );

    if (modified > 0U) {
        const size_t n = elevation_.size();
        // Expand dirty rect by 2-cell halo for normal/slope/flow neighborhood stencil.
        if (dirty_rect_.valid) {
            dirty_rect_.x0 = (dirty_rect_.x0 >= 2U) ? (dirty_rect_.x0 - 2U) : 0U;
            dirty_rect_.y0 = (dirty_rect_.y0 >= 2U) ? (dirty_rect_.y0 - 2U) : 0U;
            dirty_rect_.x1 = std::min(width_ - 1U, dirty_rect_.x1 + 2U);
            dirty_rect_.y1 = std::min(height_ - 1U, dirty_rect_.y1 + 2U);
        }
        const uint64_t dirty_area = dirty_rect_.valid
            ? (static_cast<uint64_t>(dirty_rect_.x1 - dirty_rect_.x0 + 1U) *
               static_cast<uint64_t>(dirty_rect_.y1 - dirty_rect_.y0 + 1U))
            : n;

        // On continental grids (> 256x256), perform O(brush_area) localized recompute in < 0.5 ms
        // instead of global O(N log N) 1M-cell river sort on every interactive brush drag.
        if (n > 65536U && dirty_rect_.valid && dirty_area * 3ULL < n) {
            const int w = static_cast<int>(width_);
            const int h = static_cast<int>(height_);
            const bool toroidal = (config_.topology == Topology::Toroidal);
            const float land_span = std::max(h_scale - sea_z, 1e-4f);
            const float sea_span = std::max(sea_z, 1e-4f);
            const int x0 = static_cast<int>(dirty_rect_.x0);
            const int x1 = static_cast<int>(dirty_rect_.x1);
            const int y0 = static_cast<int>(dirty_rect_.y0);
            const int y1 = static_cast<int>(dirty_rect_.y1);

            for (int y = y0; y <= y1; ++y) {
                const int ym = toroidal ? wrap_grid_index(y - 1, h) : std::max(0, y - 1);
                const int yp = toroidal ? wrap_grid_index(y + 1, h) : std::min(h - 1, y + 1);
                const float dy_span = (toroidal || (y > 0 && y + 1 < h)) ? (2.0f * cell_h_) : cell_h_;
                for (int x = x0; x <= x1; ++x) {
                    const int xm = toroidal ? wrap_grid_index(x - 1, w) : std::max(0, x - 1);
                    const int xp = toroidal ? wrap_grid_index(x + 1, w) : std::min(w - 1, x + 1);
                    const float dx_span = (toroidal || (x > 0 && x + 1 < w)) ? (2.0f * cell_w_) : cell_w_;
                    const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);

                    const float z_xm = elevation_[static_cast<size_t>(y) * width_ + static_cast<size_t>(xm)];
                    const float z_xp = elevation_[static_cast<size_t>(y) * width_ + static_cast<size_t>(xp)];
                    const float z_ym = elevation_[static_cast<size_t>(ym) * width_ + static_cast<size_t>(x)];
                    const float z_yp = elevation_[static_cast<size_t>(yp) * width_ + static_cast<size_t>(x)];
                    const float dz_dx = (z_xp - z_xm) / std::max(dx_span, 1e-4f);
                    const float dz_dy = (z_yp - z_ym) / std::max(dy_span, 1e-4f);
                    const Vec3 nrm = Vec3{-dz_dx, -dz_dy, 1.0f}.normalized({0.0f, 0.0f, 1.0f});
                    normal_x_[idx] = nrm.x;
                    normal_y_[idx] = nrm.y;
                    normal_z_[idx] = nrm.z;
                    slope_[idx] = std::clamp(std::sqrt(nrm.x * nrm.x + nrm.y * nrm.y), 0.0f, 1.0f);

                    const float z = elevation_[idx];
                    if (z < sea_z) {
                        moisture_[idx] = 1.0f;
                    }
                    const float geo = (idx < geothermal_.size()) ? geothermal_[idx] : 0.0f;
                    const BiomeType bm = classify_biome(
                        z, sea_z, sea_span, land_span, moisture_[idx], river_flux_[idx],
                        base_temperature_[idx], slope_[idx], geo, config_.biome_target
                    );
                    biome_[idx] = static_cast<uint8_t>(bm);

                    const bool was_rock = (rock_[idx] != 0U);
                    const bool now_rock = (z / h_scale) >= config_.rock_threshold;
                    rock_[idx] = now_rock ? 1U : 0U;
                    if (was_rock && !now_rock) {
                        ++passable_cells_;
                    } else if (!was_rock && now_rock && passable_cells_ > 1U) {
                        --passable_cells_;
                    }

                    if (z < sea_z) {
                        const float depth_norm = std::clamp((sea_z - z) / sea_span, 0.0f, 1.0f);
                        base_light_[idx] = std::clamp(0.08f + 0.88f * std::exp(-3.2f * depth_norm), 0.10f, 0.96f);
                    } else {
                        const float aspect_light = 0.75f + 0.25f * std::clamp(nrm.z, 0.0f, 1.0f);
                        const float canopy_scale = (bm == BiomeType::Forest || bm == BiomeType::Swamp) ? 0.88f : 1.0f;
                        base_light_[idx] = std::clamp(aspect_light * canopy_scale, 0.50f, 1.0f);
                    }
                    sunlight_[idx] = base_light_[idx] * cycle_.global_sunlight;
                    temperature_[idx] = base_temperature_[idx] + cycle_.global_temp_offset;
                }
            }
        } else {
            dirty_rect_.full_refresh = true;
            recompute_normals_and_slopes();
            recompute_rivers_moisture_and_biomes();
            recompute_rock_and_base_light();
            for (size_t i = 0; i < n; ++i) {
                sunlight_[i] = base_light_[i] * cycle_.global_sunlight;
                temperature_[i] = base_temperature_[i] + cycle_.global_temp_offset;
            }
            generate_hybrid_flow();
        }
    }
    return modified;
}

uint32_t FieldGrid::apply_nutrient_brush(float wx, float wy, float radius, float amount) noexcept {
    if (!std::isfinite(amount) || amount == 0.0f) {
        return 0U;
    }
    return for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float falloff) -> bool {
            const float delta = amount * (0.35f + 0.65f * falloff);
            dissolved_nutrient_[idx] = std::clamp(dissolved_nutrient_[idx] + delta, 0.0f, 25.0f);
            return true;
        }
    );
}

uint32_t FieldGrid::apply_plant_brush(float wx, float wy, float radius, float amount) noexcept {
    if (!std::isfinite(amount) || amount == 0.0f) {
        return 0U;
    }
    const float cap = std::max(0.0f, config_.plant_carrying_capacity);
    return for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float falloff) -> bool {
            const float delta = amount * (0.35f + 0.65f * falloff);
            plant_biomass_[idx] = std::clamp(plant_biomass_[idx] + delta, 0.0f, cap);
            return true;
        }
    );
}

uint32_t FieldGrid::apply_detritus_brush(float wx, float wy, float radius, float amount) noexcept {
    if (!std::isfinite(amount) || amount == 0.0f) {
        return 0U;
    }
    return for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float falloff) -> bool {
            const float delta = amount * (0.35f + 0.65f * falloff);
            detritus_[idx] = std::clamp(detritus_[idx] + delta, 0.0f, 25.0f);
            return true;
        }
    );
}

uint32_t FieldGrid::apply_pheromone_brush(
    uint32_t channel, float wx, float wy, float radius, float amount
) noexcept {
    if (channel >= kPheromoneChannels || !std::isfinite(amount) || amount == 0.0f) {
        return 0U;
    }
    return for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float falloff) -> bool {
            const float delta = amount * (0.35f + 0.65f * falloff);
            pheromone_[channel][idx] = std::clamp(pheromone_[channel][idx] + delta, 0.0f, 100.0f);
            if (pheromone_[channel][idx] > 0.0f) {
                mark_pheromone_cell_active(channel, static_cast<int>(idx % width_), static_cast<int>(idx / width_));
            }
            return true;
        }
    );
}

uint32_t FieldGrid::apply_temperature_brush(float wx, float wy, float radius, float delta_celsius) noexcept {
    if (!std::isfinite(delta_celsius) || delta_celsius == 0.0f) {
        return 0U;
    }
    const uint32_t modified = for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float falloff) -> bool {
            const float delta = delta_celsius * (0.35f + 0.65f * falloff);
            base_temperature_[idx] = std::clamp(base_temperature_[idx] + delta, -40.0f, 80.0f);
            temperature_[idx] = base_temperature_[idx] + cycle_.global_temp_offset;
            return true;
        }
    );
    if (modified > 0U) {
        recompute_biomes_and_canopy_light();
    }
    return modified;
}

void FieldGrid::sync_live_config(const WorldConfig& config, uint64_t current_tick) {
    const float temp_shift = config.base_temperature - config_.base_temperature;
    const bool flow_changed = std::abs(config.current_strength - config_.current_strength) > 1e-6f;
    const bool was_pinned = (config_.weather_mode != WeatherMode::Dynamic);

    config_.base_temperature = config.base_temperature;
    config_.temp_season_amp = config.temp_season_amp;
    config_.temp_day_amp = config.temp_day_amp;
    config_.day_length_ticks = std::max<uint64_t>(1ULL, config.day_length_ticks);
    config_.season_length_ticks = std::max<uint64_t>(1ULL, config.season_length_ticks);
    config_.plant_growth_rate = std::max(0.0f, config.plant_growth_rate);
    config_.current_strength = std::max(0.0f, config.current_strength);
    config_.enable_weather = config.enable_weather;
    config_.weather_mode = config.weather_mode;
    config_.weather_intensity = std::clamp(config.weather_intensity, 0.0f, 3.0f);

    if (was_pinned && config_.weather_mode == WeatherMode::Dynamic) {
        for (WeatherFront& f : weather_.fronts) {
            f.active = 0U;
        }
        weather_.next_spawn_tick = current_tick + 90ULL;
    }

    update_cycle(current_tick);
    const size_t n = base_temperature_.size();
    for (size_t i = 0; i < n; ++i) {
        if (temp_shift != 0.0f) {
            base_temperature_[i] = std::clamp(base_temperature_[i] + temp_shift, -40.0f, 80.0f);
        }
        temperature_[i] = base_temperature_[i] + cycle_.global_temp_offset;
        sunlight_[i] = base_light_[i] * cycle_.global_sunlight;
    }

    if (temp_shift != 0.0f) {
        recompute_biomes_and_canopy_light();
    }
    if (flow_changed) {
        generate_hybrid_flow();
    }
}

MatterSummary FieldGrid::compute_matter_summary() const noexcept {
    MatterSummary summary{};
    const size_t n = dissolved_nutrient_.size();
    for (size_t i = 0; i < n; ++i) {
        summary.dissolved_nutrient += static_cast<double>(dissolved_nutrient_[i]);
        summary.plant_biomass += static_cast<double>(plant_biomass_[i]);
        summary.detritus += static_cast<double>(detritus_[i]);
    }
    return summary;
}

void FieldGrid::hash_state(StateHasher& hasher) const noexcept {
    hasher.mix_u32(width_);
    hasher.mix_u32(height_);
    hasher.mix_u8(static_cast<uint8_t>(config_.map_preset));
    hasher.mix_u8(static_cast<uint8_t>(config_.biome_target));
    hasher.mix_u8(config_.enable_weather ? 1U : 0U);
    hasher.mix_u8(static_cast<uint8_t>(config_.weather_mode));
    hasher.mix_f32(config_.weather_intensity);
    hasher.mix_f32(cycle_.day_phase);
    hasher.mix_f32(cycle_.season_phase);
    hasher.mix_f32(cycle_.global_sunlight);
    hasher.mix_f32(cycle_.global_temp_offset);
    hasher.mix_f32(cycle_.tide_phase);
    hasher.mix_f32(cycle_.tide_offset_z);

    hasher.mix_u8(static_cast<uint8_t>(weather_.global_kind));
    hasher.mix_f32(weather_.base_wind_vx);
    hasher.mix_f32(weather_.base_wind_vy);
    hasher.mix_f32(weather_.mean_cloud_cover);
    hasher.mix_f32(weather_.mean_precip);
    hasher.mix_f32(weather_.mean_fog);
    hasher.mix_f32(weather_.lightning_flash);
    hasher.mix_u64(weather_.last_tick);
    hasher.mix_u64(weather_.next_spawn_tick);
    hasher.mix_u32(weather_.front_serial);
    for (const WeatherFront& f : weather_.fronts) {
        hasher.mix_u8(static_cast<uint8_t>(f.kind));
        hasher.mix_u8(f.active);
        hasher.mix_f32(f.cx);
        hasher.mix_f32(f.cy);
        hasher.mix_f32(f.vx);
        hasher.mix_f32(f.vy);
        hasher.mix_f32(f.rx);
        hasher.mix_f32(f.ry);
        hasher.mix_f32(f.angle);
        hasher.mix_f32(f.peak_intensity);
        hasher.mix_u64(f.start_tick);
        hasher.mix_u64(f.duration_ticks);
    }

    const size_t n = dissolved_nutrient_.size();
    for (size_t i = 0; i < n; ++i) {
        hasher.mix_u8(rock_[i]);
        hasher.mix_u8(biome_[i]);
        hasher.mix_f32(elevation_[i]);
        hasher.mix_f32(normal_x_[i]);
        hasher.mix_f32(normal_y_[i]);
        hasher.mix_f32(normal_z_[i]);
        hasher.mix_f32(slope_[i]);
        hasher.mix_f32(moisture_[i]);
        hasher.mix_f32(river_flux_[i]);
        hasher.mix_f32(i < geothermal_.size() ? geothermal_[i] : 0.0f);
        hasher.mix_f32(flow_vx_[i]);
        hasher.mix_f32(flow_vy_[i]);
        hasher.mix_f32(sunlight_[i]);
        hasher.mix_f32(temperature_[i]);
        hasher.mix_f32(dissolved_nutrient_[i]);
        hasher.mix_f32(plant_biomass_[i]);
        hasher.mix_f32(detritus_[i]);
        hasher.mix_f32(pheromone_[0][i]);
        hasher.mix_f32(pheromone_[1][i]);
        hasher.mix_f32(pheromone_[2][i]);
    }
}

} // namespace cc
