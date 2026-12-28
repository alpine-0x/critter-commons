#include "cc/field_grid.hpp"
#include "cc/rng.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace cc {

namespace {

constexpr float kFlushZeroThreshold = 1e-7f;

[[nodiscard]] inline float hash_2d_f32(int x, int y, uint64_t seed) noexcept {
    const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(x));
    const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(y));
    const uint64_t h = derive_seed(seed, ux, uy);
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

[[nodiscard]] inline float smoothstep(float t) noexcept {
    return t * t * (3.0f - 2.0f * t);
}

// Seamless periodic 2D value noise over [0, 1)^2 with integer frequency (period_x, period_y).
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

} // namespace

void FieldGrid::init(const WorldConfig& config) {
    config_ = config;
    width_ = config.grid_width;
    height_ = config.grid_height;
    cell_w_ = config.world_width / static_cast<float>(width_);
    cell_h_ = config.world_height / static_cast<float>(height_);
    inv_cell_w_ = static_cast<float>(width_) / config.world_width;
    inv_cell_h_ = static_cast<float>(height_) / config.world_height;

    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);

    rock_.assign(n, 0U);
    elevation_.assign(n, 0.0f);
    base_light_.assign(n, 0.0f);
    base_temperature_.assign(n, config.base_temperature);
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

    generate_terrain_and_biomes();
    generate_curl_flow();
    update_cycle(0);

    // Initialize dynamic sunlight/temperature and initial nutrient/plant stocks.
    for (size_t i = 0; i < n; ++i) {
        if (rock_[i] != 0U) {
            sunlight_[i] = 0.0f;
            temperature_[i] = base_temperature_[i] + cycle_.global_temp_offset;
            dissolved_nutrient_[i] = 0.0f;
            plant_biomass_[i] = 0.0f;
            detritus_[i] = 0.0f;
        } else {
            sunlight_[i] = base_light_[i] * cycle_.global_sunlight;
            temperature_[i] = base_temperature_[i] + cycle_.global_temp_offset;
            dissolved_nutrient_[i] = config_.initial_dissolved_nutrient;
            plant_biomass_[i] = std::min(
                config_.plant_carrying_capacity,
                config_.initial_plant_biomass * base_light_[i]
            );
            detritus_[i] = 0.0f;
        }
    }
}

void FieldGrid::generate_terrain_and_biomes() {
    const uint64_t terrain_seed = derive_seed(config_.seed, 101ULL, 0xBEEFULL);
    const uint64_t temp_seed = derive_seed(config_.seed, 202ULL, 0xCAFEULL);

    passable_cells_ = 0;
    for (uint32_t y = 0; y < height_; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
        const float lat_term = (config_.topology == Topology::Toroidal)
            ? std::cos(kTwoPi * v)
            : std::cos(kPi * v);

        for (uint32_t x = 0; x < width_; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
            const size_t idx = static_cast<size_t>(y) * width_ + x;

            const float elev = periodic_fbm(u, v, 4, 4, terrain_seed);
            elevation_[idx] = elev;

            const bool is_rock = elev >= config_.rock_threshold;
            rock_[idx] = is_rock ? 1U : 0U;

            if (is_rock) {
                base_light_[idx] = 0.0f;
            } else {
                ++passable_cells_;
                // Higher elevation below rock threshold => sunlit shallows; low => deep dark zones.
                const float norm_depth = config_.rock_threshold > 1e-4f
                    ? std::clamp(elev / config_.rock_threshold, 0.0f, 1.0f)
                    : 0.5f;
                base_light_[idx] = 0.15f + 0.85f * norm_depth;
            }

            const float temp_noise = (periodic_fbm(u, v, 3, 3, temp_seed) - 0.5f) * 4.0f;
            const float depth_cool = (1.0f - base_light_[idx]) * 4.0f;
            base_temperature_[idx] =
                config_.base_temperature + config_.temp_lat_gradient * lat_term + temp_noise - depth_cool;
        }
    }

    // Safety guarantee: ensure at least a small central patch is passable even if user sets extreme threshold.
    if (passable_cells_ == 0U && width_ > 0U && height_ > 0U) {
        const size_t center = static_cast<size_t>(height_ / 2U) * width_ + (width_ / 2U);
        rock_[center] = 0U;
        base_light_[center] = 1.0f;
        passable_cells_ = 1U;
    }
}

void FieldGrid::generate_curl_flow() {
    const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    if (config_.current_strength <= 0.0f) {
        std::fill(flow_vx_.begin(), flow_vx_.end(), 0.0f);
        std::fill(flow_vy_.begin(), flow_vy_.end(), 0.0f);
        return;
    }

    // Scalar streamfunction psi(x, y): curl(psi) = (dpsi/dy, -dpsi/dx) is divergence-free.
    const uint64_t psi_seed = derive_seed(config_.seed, 303ULL, 0xC001ULL);
    std::vector<float> psi(n, 0.0f);

    double psi_sum = 0.0;
    for (uint32_t y = 0; y < height_; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
        for (uint32_t x = 0; x < width_; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
            const size_t idx = static_cast<size_t>(y) * width_ + x;
            float val = periodic_fbm(u, v, 3, 3, psi_seed);
            // Smoothly taper streamfunction near walls in Bounded mode so flow doesn't push into walls.
            if (config_.topology == Topology::Bounded) {
                const float taper_x = std::sin(kPi * u);
                const float taper_y = std::sin(kPi * v);
                val *= taper_x * taper_y;
            }
            psi[idx] = val;
            psi_sum += static_cast<double>(val);
        }
    }

    // When rock barriers exist, smoothly taper zero-mean psi to 0 at rock boundaries so
    // currents curve tangentially around obstacles while remaining divergence-free in open water.
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    if (passable_cells_ < n && n > 0) {
        const float psi_mean = static_cast<float>(psi_sum / static_cast<double>(n));
        std::vector<float> open_mask(n, 0.0f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
                if (rock_[idx] != 0U) {
                    open_mask[idx] = 0.0f;
                    continue;
                }
                int open_nb = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (rock_[index_of(x + dx, y + dy)] == 0U) {
                            ++open_nb;
                        }
                    }
                }
                open_mask[idx] = static_cast<float>(open_nb) / 9.0f;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            psi[i] = (psi[i] - psi_mean) * open_mask[i];
        }
    }

    float max_speed = 0.0f;
    const float inv_2cell_h = 0.5f / cell_h_;
    const float inv_2cell_w = 0.5f / cell_w_;

    for (int y = 0; y < h; ++y) {
        const int ym = (config_.topology == Topology::Toroidal)
            ? wrap_grid_index(y - 1, h)
            : clamp_grid_index(y - 1, h);
        const int yp = (config_.topology == Topology::Toroidal)
            ? wrap_grid_index(y + 1, h)
            : clamp_grid_index(y + 1, h);

        for (int x = 0; x < w; ++x) {
            const int xm = (config_.topology == Topology::Toroidal)
                ? wrap_grid_index(x - 1, w)
                : clamp_grid_index(x - 1, w);
            const int xp = (config_.topology == Topology::Toroidal)
                ? wrap_grid_index(x + 1, w)
                : clamp_grid_index(x + 1, w);

            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            if (rock_[idx] != 0U) {
                flow_vx_[idx] = 0.0f;
                flow_vy_[idx] = 0.0f;
                continue;
            }

            const float dpsi_dy = (psi[static_cast<size_t>(yp) * width_ + static_cast<size_t>(x)] -
                                   psi[static_cast<size_t>(ym) * width_ + static_cast<size_t>(x)]) * inv_2cell_h;
            const float dpsi_dx = (psi[static_cast<size_t>(y) * width_ + static_cast<size_t>(xp)] -
                                   psi[static_cast<size_t>(y) * width_ + static_cast<size_t>(xm)]) * inv_2cell_w;

            flow_vx_[idx] = dpsi_dy;
            flow_vy_[idx] = -dpsi_dx;
            const float spd = std::sqrt(flow_vx_[idx] * flow_vx_[idx] + flow_vy_[idx] * flow_vy_[idx]);
            if (spd > max_speed) {
                max_speed = spd;
            }
        }
    }

    if (max_speed > 1e-6f) {
        const float scale = config_.current_strength / max_speed;
        for (size_t i = 0; i < n; ++i) {
            flow_vx_[i] *= scale;
            flow_vy_[i] *= scale;
        }
    }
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
}

void FieldGrid::step(uint64_t tick, float dt, ThreadPool* pool) {
    update_cycle(tick);
    step_nutrients_and_biology(dt, pool);
    step_pheromones(dt, pool);
}

void FieldGrid::step_nutrients_and_biology(float dt, ThreadPool* pool) {
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);

    // Clamp diffusion alpha <= 0.14 and Courant advection <= 0.08 so 4*(alpha + |c|) <= 0.88 < 1.0,
    // guaranteeing unconditional non-negativity and exact symmetric face-flux conservation.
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
                if (rock_[idx] != 0U) {
                    nutrient_back_[idx] = 0.0f;
                    detritus_back_[idx] = 0.0f;
                    continue;
                }

                const double self_n = static_cast<double>(dissolved_nutrient_[idx]);
                const double self_d = static_cast<double>(detritus_[idx]);
                const double self_vx = static_cast<double>(flow_vx_[idx]);
                const double self_vy = static_cast<double>(flow_vy_[idx]);
                double n_diff_flux = 0.0;
                double n_adv_flux = 0.0;
                double d_adv_flux = 0.0;

                // Up neighbor (y - 1): positive flow_vy moves FROM up INTO self.
                if (has_up) {
                    const size_t nb = row_up + static_cast<size_t>(x);
                    if (rock_[nb] == 0U) {
                        const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                        if (diff_alpha > 0.0f) {
                            n_diff_flux += nb_n - self_n;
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
                }
                // Down neighbor (y + 1): positive flow_vy moves FROM self INTO down.
                if (has_down) {
                    const size_t nb = row_down + static_cast<size_t>(x);
                    if (rock_[nb] == 0U) {
                        const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                        if (diff_alpha > 0.0f) {
                            n_diff_flux += nb_n - self_n;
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
                }
                // Left neighbor (x - 1): positive flow_vx moves FROM left INTO self.
                if (toroidal || x > 0) {
                    const int xl = toroidal ? wrap_grid_index(x - 1, w) : (x - 1);
                    const size_t nb = row + static_cast<size_t>(xl);
                    if (rock_[nb] == 0U) {
                        const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                        if (diff_alpha > 0.0f) {
                            n_diff_flux += nb_n - self_n;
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
                }
                // Right neighbor (x + 1): positive flow_vx moves FROM self INTO right.
                if (toroidal || x + 1 < w) {
                    const int xr = toroidal ? wrap_grid_index(x + 1, w) : (x + 1);
                    const size_t nb = row + static_cast<size_t>(xr);
                    if (rock_[nb] == 0U) {
                        const double nb_n = static_cast<double>(dissolved_nutrient_[nb]);
                        if (diff_alpha > 0.0f) {
                            n_diff_flux += nb_n - self_n;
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
                }

                const double updated_n = self_n + static_cast<double>(diff_alpha) * n_diff_flux + n_adv_flux;
                const double updated_d = self_d + d_adv_flux;
                nutrient_back_[idx] = updated_n > 0.0 ? static_cast<float>(updated_n) : 0.0f;
                detritus_back_[idx] = updated_d > 0.0 ? static_cast<float>(updated_d) : 0.0f;
            }
        }
    };

    if (pool != nullptr) {
        pool->parallel_for(0, height_, 2, transport_rows);
    } else {
        transport_rows(0, height_);
    }

    // Phase B: Update sunlight, temperature, detritus decay -> nutrient, and sunlit nutrient -> plant.
    auto biology_rows = [&](size_t y_begin, size_t y_end) {
        for (size_t yu = y_begin; yu < y_end; ++yu) {
            const size_t row = yu * width_;
            for (uint32_t x = 0; x < width_; ++x) {
                const size_t idx = row + x;
                temperature_[idx] = base_temperature_[idx] + g_temp;

                if (rock_[idx] != 0U) {
                    sunlight_[idx] = 0.0f;
                    dissolved_nutrient_[idx] = 0.0f;
                    plant_biomass_[idx] = 0.0f;
                    detritus_[idx] = 0.0f;
                    continue;
                }

                const float local_sun = base_light_[idx] * g_sun;
                sunlight_[idx] = local_sun;

                float n = nutrient_back_[idx];
                float p = plant_biomass_[idx];
                float d = detritus_back_[idx];

                // Exact conservative detritus -> dissolved nutrient decay.
                if (d > 0.0f && decay_frac > 0.0f) {
                    const float decayed = d * decay_frac;
                    d -= decayed;
                    if (d < kFlushZeroThreshold) {
                        n += d;
                        d = 0.0f;
                    }
                    n += decayed;
                }

                // Exact conservative dissolved nutrient -> plant biomass growth driven by sunlight.
                if (n > 0.0f && p < cap && growth_dt > 0.0f && local_sun > 0.0f) {
                    const float potential = growth_dt * local_sun * (0.1f + p);
                    const float room = cap - p;
                    const float grown = std::min({n, room, potential});
                    if (grown > 0.0f) {
                        n -= grown;
                        p += grown;
                    }
                }

                dissolved_nutrient_[idx] = std::max(0.0f, n);
                plant_biomass_[idx] = std::max(0.0f, p);
                detritus_[idx] = std::max(0.0f, d);
            }
        }
    };

    if (pool != nullptr) {
        pool->parallel_for(0, height_, 2, biology_rows);
    } else {
        biology_rows(0, height_);
    }
}

void FieldGrid::step_pheromones(float dt, ThreadPool* pool) {
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    const bool toroidal = (config_.topology == Topology::Toroidal);

    std::array<float, kPheromoneChannels> diff_alphas{};
    std::array<float, kPheromoneChannels> retains{};
    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        diff_alphas[ch] = std::clamp(config_.pheromone_diffusion[ch] * dt * 10.0f, 0.0f, 0.2f);
        retains[ch] = std::exp(-std::max(0.0f, config_.pheromone_decay[ch]) * dt);
    }

    const size_t total_rows = static_cast<size_t>(kPheromoneChannels) * static_cast<size_t>(height_);
    auto update_rows = [&](size_t task_begin, size_t task_end) {
        for (size_t task = task_begin; task < task_end; ++task) {
            const uint32_t ch = static_cast<uint32_t>(task / height_);
            const size_t yu = task % height_;
            const int y = static_cast<int>(yu);
            const size_t row = yu * width_;

            const float diff_alpha = diff_alphas[ch];
            const float retain = retains[ch];
            const auto& src = pheromone_[ch];
            auto& dst = pheromone_back_[ch];

            const bool has_up = toroidal || (y > 0);
            const bool has_down = toroidal || (y + 1 < h);
            const size_t row_up = static_cast<size_t>(toroidal ? wrap_grid_index(y - 1, h) : std::max(0, y - 1)) * width_;
            const size_t row_down = static_cast<size_t>(toroidal ? wrap_grid_index(y + 1, h) : std::min(h - 1, y + 1)) * width_;

            for (int x = 0; x < w; ++x) {
                const size_t idx = row + static_cast<size_t>(x);
                if (rock_[idx] != 0U) {
                    dst[idx] = 0.0f;
                    continue;
                }

                const float self_v = src[idx];
                float flux = 0.0f;
                if (diff_alpha > 0.0f) {
                    if (has_up) {
                        const size_t nb = row_up + static_cast<size_t>(x);
                        if (rock_[nb] == 0U) flux += src[nb] - self_v;
                    }
                    if (has_down) {
                        const size_t nb = row_down + static_cast<size_t>(x);
                        if (rock_[nb] == 0U) flux += src[nb] - self_v;
                    }
                    if (toroidal || x > 0) {
                        const int xl = toroidal ? wrap_grid_index(x - 1, w) : (x - 1);
                        const size_t nb = row + static_cast<size_t>(xl);
                        if (rock_[nb] == 0U) flux += src[nb] - self_v;
                    }
                    if (toroidal || x + 1 < w) {
                        const int xr = toroidal ? wrap_grid_index(x + 1, w) : (x + 1);
                        const size_t nb = row + static_cast<size_t>(xr);
                        if (rock_[nb] == 0U) flux += src[nb] - self_v;
                    }
                }

                float val = (self_v + diff_alpha * flux) * retain;
                if (val < kFlushZeroThreshold) {
                    val = 0.0f;
                }
                dst[idx] = val;
            }
        }
    };

    if (pool != nullptr) {
        pool->parallel_for(0, total_rows, 2, update_rows);
    } else {
        update_rows(0, total_rows);
    }

    for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
        pheromone_[ch].swap(pheromone_back_[ch]);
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
    if (width_ == 0 || height_ == 0) {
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

    const float v00 = field[index_of(x0, y0)];
    const float v10 = field[index_of(x0 + 1, y0)];
    const float v01 = field[index_of(x0, y0 + 1)];
    const float v11 = field[index_of(x0 + 1, y0 + 1)];

    const float a = v00 + (v10 - v00) * tx;
    const float b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

float FieldGrid::sample_sunlight(float wx, float wy) const noexcept {
    return sample_bilinear(sunlight_, wx, wy);
}

float FieldGrid::sample_temperature(float wx, float wy) const noexcept {
    return sample_bilinear(temperature_, wx, wy);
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
    if (rock_[idx] != 0U) {
        r = 0.30f;
        g = 0.28f;
        b = 0.26f;
        return;
    }
    const float light = std::clamp(sunlight_[idx], 0.0f, 1.0f);
    const float cap = std::max(config_.plant_carrying_capacity, 0.1f);
    const float plant_frac = std::clamp(plant_biomass_[idx] / cap, 0.0f, 1.0f);
    const float detr_frac = std::clamp(detritus_[idx] / 2.0f, 0.0f, 1.0f);

    // Base water color interpolates from deep navy (dark) to sunlit teal-blue (shallow).
    float br = 0.05f + 0.12f * light;
    float bg = 0.10f + 0.35f * light;
    float bb = 0.20f + 0.38f * light;

    // Blend green algae tint from plant biomass.
    br = br * (1.0f - 0.5f * plant_frac) + 0.16f * plant_frac;
    bg = bg * (1.0f - 0.6f * plant_frac) + 0.62f * plant_frac;
    bb = bb * (1.0f - 0.6f * plant_frac) + 0.18f * plant_frac;

    // Subtle warm-brown tint from organic detritus.
    br = br * (1.0f - 0.35f * detr_frac) + 0.45f * detr_frac;
    bg = bg * (1.0f - 0.35f * detr_frac) + 0.30f * detr_frac;
    bb = bb * (1.0f - 0.35f * detr_frac) + 0.18f * detr_frac;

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
    if (rock_[idx] != 0U) {
        return 0.0f;
    }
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
    if (rock_[idx] != 0U) {
        return 0.0f;
    }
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
    if (rock_[idx] != 0U) {
        return 0.0f;
    }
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
    return rock_[idx] != 0U ? 0.0f : dissolved_nutrient_[idx];
}

bool FieldGrid::deposit_detritus(float wx, float wy, float amount) noexcept {
    if (!(amount > 0.0f) || !std::isfinite(amount) || width_ == 0 || height_ == 0) {
        return false;
    }
    int gx = 0;
    int gy = 0;
    world_to_grid(wx, wy, gx, gy);
    const size_t idx = static_cast<size_t>(gy) * width_ + static_cast<size_t>(gx);
    if (rock_[idx] == 0U) {
        detritus_[idx] += amount;
        return true;
    }

    // Fallback: deposit into nearest passable cell in expanding perimeter ring (O(r) per ring).
    const int max_ring = static_cast<int>(std::max(width_, height_));
    for (int r = 1; r <= max_ring; ++r) {
        for (int dy = -r; dy <= r; ++dy) {
            const int step_x = (std::abs(dy) == r) ? 1 : (2 * r);
            for (int dx = -r; dx <= r; dx += step_x) {
                const uint32_t nb = index_of(gx + dx, gy + dy);
                if (rock_[nb] == 0U) {
                    detritus_[nb] += amount;
                    return true;
                }
            }
        }
    }
    return false;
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
    if (rock_[idx] != 0U) {
        return;
    }
    pheromone_[channel][idx] = std::min(100.0f, pheromone_[channel][idx] + amount);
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

    // Track visited indices only when toroidal brush spans >= half the grid to avoid double-application.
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

uint32_t FieldGrid::apply_rock_brush(float wx, float wy, float radius, bool add_rock) {
    const uint32_t modified = for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float /*falloff*/) -> bool {
            if (add_rock) {
                if (rock_[idx] != 0U || passable_cells_ <= 1U) {
                    return false;
                }
                rock_[idx] = 1U;
                --passable_cells_;
                base_light_[idx] = 0.0f;
                sunlight_[idx] = 0.0f;
                dissolved_nutrient_[idx] = 0.0f;
                plant_biomass_[idx] = 0.0f;
                detritus_[idx] = 0.0f;
                for (uint32_t ch = 0; ch < kPheromoneChannels; ++ch) {
                    pheromone_[ch][idx] = 0.0f;
                }
                flow_vx_[idx] = 0.0f;
                flow_vy_[idx] = 0.0f;
                return true;
            } else {
                if (rock_[idx] == 0U) {
                    return false;
                }
                rock_[idx] = 0U;
                ++passable_cells_;
                const float norm_depth = config_.rock_threshold > 1e-4f
                    ? std::clamp(elevation_[idx] / config_.rock_threshold, 0.0f, 1.0f)
                    : 0.65f;
                base_light_[idx] = 0.15f + 0.85f * norm_depth;
                sunlight_[idx] = base_light_[idx] * cycle_.global_sunlight;
                return true;
            }
        }
    );
    if (modified > 0U) {
        generate_curl_flow();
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
            if (rock_[idx] != 0U) {
                return false;
            }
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
            if (rock_[idx] != 0U) {
                return false;
            }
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
            if (rock_[idx] != 0U) {
                return false;
            }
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
            if (rock_[idx] != 0U) {
                return false;
            }
            const float delta = amount * (0.35f + 0.65f * falloff);
            pheromone_[channel][idx] = std::clamp(pheromone_[channel][idx] + delta, 0.0f, 100.0f);
            return true;
        }
    );
}

uint32_t FieldGrid::apply_temperature_brush(float wx, float wy, float radius, float delta_celsius) noexcept {
    if (!std::isfinite(delta_celsius) || delta_celsius == 0.0f) {
        return 0U;
    }
    return for_each_brush_cell(
        width_, height_, config_.world_width, config_.world_height, cell_w_, cell_h_,
        config_.topology, wx, wy, radius,
        [&](size_t idx, float falloff) -> bool {
            const float delta = delta_celsius * (0.35f + 0.65f * falloff);
            base_temperature_[idx] = std::clamp(base_temperature_[idx] + delta, -40.0f, 80.0f);
            temperature_[idx] = base_temperature_[idx] + cycle_.global_temp_offset;
            return true;
        }
    );
}

void FieldGrid::sync_live_config(const WorldConfig& config, uint64_t current_tick) {
    const float temp_shift = config.base_temperature - config_.base_temperature;
    const bool flow_changed = std::abs(config.current_strength - config_.current_strength) > 1e-6f;

    config_.base_temperature = config.base_temperature;
    config_.temp_season_amp = config.temp_season_amp;
    config_.temp_day_amp = config.temp_day_amp;
    config_.day_length_ticks = std::max<uint64_t>(1ULL, config.day_length_ticks);
    config_.season_length_ticks = std::max<uint64_t>(1ULL, config.season_length_ticks);
    config_.plant_growth_rate = std::max(0.0f, config.plant_growth_rate);
    config_.current_strength = std::max(0.0f, config.current_strength);

    update_cycle(current_tick);
    const size_t n = base_temperature_.size();
    for (size_t i = 0; i < n; ++i) {
        if (temp_shift != 0.0f) {
            base_temperature_[i] = std::clamp(base_temperature_[i] + temp_shift, -40.0f, 80.0f);
        }
        temperature_[i] = base_temperature_[i] + cycle_.global_temp_offset;
        sunlight_[i] = (rock_[i] == 0U) ? (base_light_[i] * cycle_.global_sunlight) : 0.0f;
    }

    if (flow_changed) {
        generate_curl_flow();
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
    hasher.mix_f32(cycle_.day_phase);
    hasher.mix_f32(cycle_.season_phase);
    hasher.mix_f32(cycle_.global_sunlight);
    hasher.mix_f32(cycle_.global_temp_offset);

    const size_t n = dissolved_nutrient_.size();
    for (size_t i = 0; i < n; ++i) {
        hasher.mix_u8(rock_[i]);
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
