#include "cc/micro_fauna.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace cc {

namespace {

constexpr float kMicroRockBarrierHeight = 10.0f;
constexpr uint64_t kMicroRngSalt = 0x4D4943524F53574DULL;

[[nodiscard]] inline float finite_or(float v, float fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

} // namespace

void MicroFaunaPool::init(const WorldConfig& config) {
    capacity_ = config.enable_micro_fauna ? config.max_micro_fauna : 0U;
    count_ = 0U;
    const float min_micro_cell = std::max(32.0f, config.spatial_cell_size);
    const uint32_t cap_gw = std::max(256U, static_cast<uint32_t>(std::ceil(config.world_width / min_micro_cell)));
    const uint32_t cap_gh = std::max(256U, static_cast<uint32_t>(std::ceil(config.world_height / min_micro_cell)));
    grid_w_ = std::min(std::max(1U, config.grid_width), cap_gw);
    grid_h_ = std::min(std::max(1U, config.grid_height), cap_gh);
    inv_cell_w_ = static_cast<float>(grid_w_) / std::max(config.world_width, 1e-4f);
    inv_cell_h_ = static_cast<float>(grid_h_) / std::max(config.world_height, 1e-4f);

    guild.assign(capacity_, 0U);
    x.assign(capacity_, 0.0f);
    y.assign(capacity_, 0.0f);
    z.assign(capacity_, 0.0f);
    vx.assign(capacity_, 0.0f);
    vy.assign(capacity_, 0.0f);
    vz.assign(capacity_, 0.0f);
    yaw.assign(capacity_, 0.0f);
    biomass.assign(capacity_, 0.0f);
    energy.assign(capacity_, 0.0f);
    age_ticks.assign(capacity_, 0U);
    phase.assign(capacity_, 0.0f);

    next_vx.assign(capacity_, 0.0f);
    next_vy.assign(capacity_, 0.0f);
    next_vz.assign(capacity_, 0.0f);
    next_yaw.assign(capacity_, 0.0f);
    eaten_flag.assign(capacity_, 0U);

    const size_t total_cells = static_cast<size_t>(grid_w_) * static_cast<size_t>(grid_h_);
    active_cell_count_ = 0U;
    cell_offsets_.assign(total_cells + 1U, 0U);
    cell_counts_.assign(total_cells, 0U);
    entity_cell_.assign(capacity_, 0U);
    entity_slot_in_cell_.assign(capacity_, 0U);
    active_cells_.assign(std::min<size_t>(capacity_, total_cells) + 1U, 0U);
    sorted_indices_.assign(capacity_, 0U);
}

void MicroFaunaPool::clear() noexcept {
    count_ = 0U;
    for (uint32_t k = 0; k < active_cell_count_; ++k) {
        cell_counts_[active_cells_[k]] = 0U;
    }
    active_cell_count_ = 0U;
}

bool MicroFaunaPool::spawn(
    MicroGuild g,
    float px,
    float py,
    float pz,
    float pyaw,
    float bio,
    float eng,
    float p_phase
) noexcept {
    if (count_ >= capacity_) {
        return false;
    }
    const uint32_t idx = count_++;
    const uint8_t gi = static_cast<uint8_t>(g);
    guild[idx] = gi < kMicroGuildCount ? gi : 0U;
    x[idx] = finite_or(px);
    y[idx] = finite_or(py);
    z[idx] = finite_or(pz);
    vx[idx] = 0.0f;
    vy[idx] = 0.0f;
    vz[idx] = 0.0f;
    yaw[idx] = wrap_angle(finite_or(pyaw));
    biomass[idx] = std::max(0.0f, finite_or(bio, kInitialBiomass));
    energy[idx] = std::clamp(finite_or(eng, 0.85f), 0.0f, kMaxEnergy);
    age_ticks[idx] = 0U;
    phase[idx] = wrap_angle(finite_or(p_phase));
    next_vx[idx] = 0.0f;
    next_vy[idx] = 0.0f;
    next_vz[idx] = 0.0f;
    next_yaw[idx] = yaw[idx];
    eaten_flag[idx] = 0U;
    return true;
}

void MicroFaunaPool::seed_initial(const FieldGrid& fields, const WorldConfig& config, Rng& rng) noexcept {
    clear();
    if (!config.enable_micro_fauna || capacity_ == 0U) {
        return;
    }
    const uint32_t target = std::min(config.initial_micro_fauna, capacity_);
    if (target == 0U) {
        return;
    }

    const float sea_z = fields.effective_sea_level_z();
    const float margin = std::min(12.0f, 0.05f * std::min(config.world_width, config.world_height));
    const float x_lo = margin;
    const float x_hi = std::max(x_lo + 1.0f, config.world_width - margin);
    const float y_lo = margin;
    const float y_hi = std::max(y_lo + 1.0f, config.world_height - margin);

    // Target mix: ~38% FlyingInsect, ~24% GroundBeetle, ~38% Zooplankton.
    const uint32_t n_insects = (target * 38U) / 100U;
    const uint32_t n_beetles = (target * 24U) / 100U;
    const uint32_t n_plankton = target - n_insects - n_beetles;

    auto seed_guild = [&](MicroGuild g, uint32_t desired) {
        uint32_t spawned = 0U;
        const uint32_t max_attempts = desired * 16U + 64U;
        for (uint32_t attempt = 0; attempt < max_attempts && spawned < desired && count_ < capacity_; ++attempt) {
            const float px = rng.uniform_f32(x_lo, x_hi);
            const float py = rng.uniform_f32(y_lo, y_hi);
            const float terr_z = fields.sample_height(px, py);
            const float wd = sea_z - terr_z;
            const bool is_rock = fields.is_rock_at(px, py);

            if (g == MicroGuild::FlyingInsect) {
                if (wd > 1.5f) {
                    continue;
                }
                const float alt = rng.uniform_f32(4.0f, 26.0f);
                const float pz = std::max(terr_z, sea_z) + alt;
                const float heading = rng.uniform_f32(-kPi, kPi);
                const float size = rng.uniform_f32(0.70f, 1.15f);
                const float phase = rng.uniform_f32(-kPi, kPi);
                if (spawn(g, px, py, pz, heading, kInitialBiomass, size, phase)) {
                    ++spawned;
                }
            } else if (g == MicroGuild::GroundBeetle) {
                if (wd > 0.5f || is_rock) {
                    continue;
                }
                const float pz = terr_z + 0.6f;
                const float heading = rng.uniform_f32(-kPi, kPi);
                const float size = rng.uniform_f32(0.70f, 1.15f);
                const float phase = rng.uniform_f32(-kPi, kPi);
                if (spawn(g, px, py, pz, heading, kInitialBiomass, size, phase)) {
                    ++spawned;
                }
            } else {
                if (wd < 3.0f || is_rock) {
                    continue;
                }
                const float z_lo = terr_z + 1.0f;
                const float z_hi = std::max(z_lo + 0.5f, sea_z - 1.2f);
                const float pz = rng.uniform_f32(z_lo, z_hi);
                const float heading = rng.uniform_f32(-kPi, kPi);
                const float size = rng.uniform_f32(0.70f, 1.15f);
                const float phase = rng.uniform_f32(-kPi, kPi);
                if (spawn(g, px, py, pz, heading, kInitialBiomass, size, phase)) {
                    ++spawned;
                }
            }
        }
    };

    seed_guild(MicroGuild::FlyingInsect, n_insects);
    seed_guild(MicroGuild::GroundBeetle, n_beetles);
    seed_guild(MicroGuild::Zooplankton, n_plankton);
    rebuild_spatial_grid(config);
}

uint32_t MicroFaunaPool::grid_cell_index(int gx, int gy, Topology topo) const noexcept {
    const int w = static_cast<int>(grid_w_);
    const int h = static_cast<int>(grid_h_);
    const int ix = (topo == Topology::Toroidal) ? wrap_grid_index(gx, w) : clamp_grid_index(gx, w);
    const int iy = (topo == Topology::Toroidal) ? wrap_grid_index(gy, h) : clamp_grid_index(gy, h);
    return static_cast<uint32_t>(iy) * grid_w_ + static_cast<uint32_t>(ix);
}

void MicroFaunaPool::world_to_cell(float wx, float wy, const WorldConfig& config, int& gx, int& gy) const noexcept {
    const float nx = apply_topology_coord(wx, config.world_width, config.topology);
    const float ny = apply_topology_coord(wy, config.world_height, config.topology);
    gx = std::clamp(static_cast<int>(std::floor(nx * inv_cell_w_)), 0, static_cast<int>(grid_w_) - 1);
    gy = std::clamp(static_cast<int>(std::floor(ny * inv_cell_h_)), 0, static_cast<int>(grid_h_) - 1);
}

void MicroFaunaPool::rebuild_spatial_grid(
    const WorldConfig& config,
    ThreadPool* thread_pool,
    bool deterministic_order
) noexcept {
    const size_t total_cells = static_cast<size_t>(grid_w_) * static_cast<size_t>(grid_h_);
    if (thread_pool != nullptr && thread_pool->thread_count() > 1U && active_cell_count_ >= 4096U) {
        thread_pool->parallel_for(0, active_cell_count_, 1024U, [&](size_t beg, size_t end) {
            for (size_t k = beg; k < end; ++k) {
                cell_counts_[active_cells_[k]] = 0U;
            }
        });
    } else {
        for (uint32_t k = 0; k < active_cell_count_; ++k) {
            cell_counts_[active_cells_[k]] = 0U;
        }
    }
    active_cell_count_ = 0U;

    if (count_ == 0U || total_cells == 0U) {
        return;
    }

    if (thread_pool != nullptr && thread_pool->thread_count() > 1U && count_ >= 1024U) {
        std::atomic<uint32_t> active_cnt{0U};
        thread_pool->parallel_for(0, count_, 512U, [&](size_t beg, size_t end) {
            for (size_t iu = beg; iu < end; ++iu) {
                const uint32_t i = static_cast<uint32_t>(iu);
                int gx = 0;
                int gy = 0;
                world_to_cell(x[i], y[i], config, gx, gy);
                const uint32_t cidx = static_cast<uint32_t>(gy) * grid_w_ + static_cast<uint32_t>(gx);
                entity_cell_[i] = cidx;
                const uint32_t pos_in_cell =
                    std::atomic_ref<uint32_t>(cell_counts_[cidx]).fetch_add(1U, std::memory_order_relaxed);
                entity_slot_in_cell_[i] = pos_in_cell;
                if (pos_in_cell == 0U) {
                    const uint32_t ac = active_cnt.fetch_add(1U, std::memory_order_relaxed);
                    active_cells_[ac] = cidx;
                }
            }
        });
        active_cell_count_ = active_cnt.load(std::memory_order_relaxed);

        uint32_t running = 0U;
        for (uint32_t k = 0; k < active_cell_count_; ++k) {
            const uint32_t c = active_cells_[k];
            cell_offsets_[c] = running;
            running += cell_counts_[c];
        }

        thread_pool->parallel_for(0, count_, 512U, [&](size_t beg, size_t end) {
            for (size_t iu = beg; iu < end; ++iu) {
                const uint32_t i = static_cast<uint32_t>(iu);
                const uint32_t c = entity_cell_[i];
                sorted_indices_[cell_offsets_[c] + entity_slot_in_cell_[i]] = i;
            }
        });

        if (deterministic_order) {
            thread_pool->parallel_for(0, active_cell_count_, 256U, [&](size_t beg, size_t end) {
                for (size_t k = beg; k < end; ++k) {
                    const uint32_t c = active_cells_[k];
                    const uint32_t cnt = cell_counts_[c];
                    if (cnt > 1U) {
                        uint32_t* ptr = sorted_indices_.data() + cell_offsets_[c];
                        std::sort(ptr, ptr + cnt);
                    }
                }
            });
        }
        return;
    }

    uint32_t ac = 0U;
    for (uint32_t i = 0; i < count_; ++i) {
        int gx = 0;
        int gy = 0;
        world_to_cell(x[i], y[i], config, gx, gy);
        const uint32_t cidx = static_cast<uint32_t>(gy) * grid_w_ + static_cast<uint32_t>(gx);
        entity_cell_[i] = cidx;
        const uint32_t prev = cell_counts_[cidx]++;
        entity_slot_in_cell_[i] = prev;
        if (prev == 0U) {
            active_cells_[ac++] = cidx;
        }
    }
    active_cell_count_ = ac;

    uint32_t running = 0U;
    for (uint32_t k = 0; k < active_cell_count_; ++k) {
        const uint32_t c = active_cells_[k];
        cell_offsets_[c] = running;
        running += cell_counts_[c];
    }

    for (uint32_t i = 0; i < count_; ++i) {
        const uint32_t c = entity_cell_[i];
        sorted_indices_[cell_offsets_[c] + entity_slot_in_cell_[i]] = i;
    }
}

void MicroFaunaPool::phase1_parallel_compute(
    const FieldGrid& fields,
    const WorldConfig& config,
    uint64_t tick,
    ThreadPool* thread_pool,
    const MicroLure* lures,
    uint32_t lure_count
) noexcept {
    if (count_ == 0U || !config.enable_micro_fauna) {
        return;
    }
    const float sea_z = fields.effective_sea_level_z();
    const float dt = config.dt;
    const float sun = fields.cycle_state().global_sunlight;
    const float cw = fields.cell_width();
    const float ch = fields.cell_height();
    const bool toroidal = (config.topology == Topology::Toroidal);
    const int gw = static_cast<int>(grid_w_);
    const int gh = static_cast<int>(grid_h_);

    auto worker = [&](size_t begin, size_t end) {
        for (size_t iu = begin; iu < end; ++iu) {
            const uint32_t i = static_cast<uint32_t>(iu);
            eaten_flag[i] = 0U;

            const MicroGuild g = static_cast<MicroGuild>(guild[i]);
            const float px = x[i];
            const float py = y[i];
            const float pz = z[i];
            const float cur_vx = vx[i];
            const float cur_vy = vy[i];
            const float cur_vz = vz[i];
            const float cur_yaw = yaw[i];
            const float ph = phase[i];

            Rng rng(derive_seed(config.seed, tick, static_cast<uint64_t>(i) ^ kMicroRngSalt));
            const float jitter_ang = rng.uniform_f32(-0.55f, 0.55f);

            const float terr_z = fields.sample_height(px, py);
            const float wd = sea_z - terr_z;
            float nvx = cur_vx;
            float nvy = cur_vy;
            float nvz = cur_vz;
            float nyaw = cur_yaw;

            if (g == MicroGuild::FlyingInsect) {
                // Cheap boid cohesion/separation with up to 6 same-guild neighbors in local 3x3 cells
                int cgx = 0;
                int cgy = 0;
                world_to_cell(px, py, config, cgx, cgy);

                float coh_x = 0.0f;
                float coh_y = 0.0f;
                float sep_x = 0.0f;
                float sep_y = 0.0f;
                uint32_t nb_cnt = 0U;

                for (int dy = -1; dy <= 1 && nb_cnt < 6U; ++dy) {
                    const int ny_c = cgy + dy;
                    if (!toroidal && (ny_c < 0 || ny_c >= gh)) {
                        continue;
                    }
                    for (int dx = -1; dx <= 1 && nb_cnt < 6U; ++dx) {
                        const int nx_c = cgx + dx;
                        if (!toroidal && (nx_c < 0 || nx_c >= gw)) {
                            continue;
                        }
                        const uint32_t cidx = grid_cell_index(nx_c, ny_c, config.topology);
                        const uint32_t c_cnt = cell_counts_[cidx];
                        if (c_cnt == 0U) {
                            continue;
                        }
                        const uint32_t c_beg = cell_offsets_[cidx];
                        const uint32_t c_end = c_beg + c_cnt;
                        for (uint32_t slot = c_beg; slot < c_end && nb_cnt < 6U; ++slot) {
                            const uint32_t j = sorted_indices_[slot];
                            if (j == i || guild[j] != static_cast<uint8_t>(MicroGuild::FlyingInsect)) {
                                continue;
                            }
                            const float ddx = shortest_delta(px, x[j], config.world_width, config.topology);
                            const float ddy = shortest_delta(py, y[j], config.world_height, config.topology);
                            const float d2 = ddx * ddx + ddy * ddy;
                            if (d2 > 1e-4f && d2 < 900.0f) {
                                coh_x += ddx;
                                coh_y += ddy;
                                if (d2 < 36.0f) {
                                    const float inv_d = 1.0f / std::sqrt(d2);
                                    sep_x -= ddx * inv_d;
                                    sep_y -= ddy * inv_d;
                                }
                                ++nb_cnt;
                            }
                        }
                    }
                }

                // Sample plant gradient so insect swarms drift over lush vegetation
                const float p_xp = fields.sample_plant(px + cw, py);
                const float p_xm = fields.sample_plant(px - cw, py);
                const float p_yp = fields.sample_plant(px, py + ch);
                const float p_ym = fields.sample_plant(px, py - ch);
                float steer_x = (p_xp - p_xm) * 18.0f;
                float steer_y = (p_yp - p_ym) * 18.0f;

                if (nb_cnt > 0U) {
                    const float inv_n = 1.0f / static_cast<float>(nb_cnt);
                    steer_x += coh_x * inv_n * 0.45f + sep_x * 6.0f;
                    steer_y += coh_y * inv_n * 0.45f + sep_y * 6.0f;
                }

                // Avoid drifting out over deep water
                if (wd > 1.0f) {
                    const float h_xp = fields.sample_height(px + cw, py);
                    const float h_xm = fields.sample_height(px - cw, py);
                    const float h_yp = fields.sample_height(px, py + ch);
                    const float h_ym = fields.sample_height(px, py - ch);
                    steer_x += (h_xp - h_xm) * 2.5f;
                    steer_y += (h_yp - h_ym) * 2.5f;
                }

                // Bioluminescent Crest lure attraction in dim light
                if (lures != nullptr && lure_count > 0U) {
                    float best_lure_d2 = 1e30f;
                    float ldx_best = 0.0f, ldy_best = 0.0f, lstr = 0.0f;
                    for (uint32_t li = 0; li < lure_count; ++li) {
                        const MicroLure& lu = lures[li];
                        if (lu.underwater != 0U) {
                            continue;
                        }
                        const float ldx = shortest_delta(px, lu.x, config.world_width, config.topology);
                        const float ldy = shortest_delta(py, lu.y, config.world_height, config.topology);
                        const float d2 = ldx * ldx + ldy * ldy;
                        if (d2 > 1.0f && d2 < lu.radius * lu.radius && d2 < best_lure_d2) {
                            best_lure_d2 = d2;
                            ldx_best = ldx;
                            ldy_best = ldy;
                            lstr = lu.strength;
                        }
                    }
                    if (lstr > 0.0f) {
                        const float inv_ld = 1.0f / std::sqrt(best_lure_d2);
                        steer_x += ldx_best * inv_ld * (14.0f * lstr);
                        steer_y += ldy_best * inv_ld * (14.0f * lstr);
                    }
                }

                const float cruise_spd = 18.0f;
                const float fwd_x = std::cos(cur_yaw + jitter_ang * 0.25f);
                const float fwd_y = std::sin(cur_yaw + jitter_ang * 0.25f);
                const Vec2 wind = config.enable_weather ? fields.sample_wind(px, py, pz) : Vec2{0.0f, 0.0f};
                float tx = fwd_x * cruise_spd + steer_x + wind.x * 0.28f;
                float ty = fwd_y * cruise_spd + steer_y + wind.y * 0.28f;
                const float spd = std::hypot(tx, ty);
                if (spd > 28.0f) {
                    const float s = 28.0f / spd;
                    tx *= s;
                    ty *= s;
                }
                const float blend = std::min(1.0f, 4.0f * dt);
                nvx = cur_vx + (tx - cur_vx) * blend;
                nvy = cur_vy + (ty - cur_vy) * blend;

                // Target hover altitude 4..26 units above ground with gentle sinusoidal wing-bob
                const float target_alt = (energy[i] < 0.70f)
                    ? 4.5f
                    : (11.0f + 9.0f * std::sin(ph + static_cast<float>(tick & 0x3FFU) * 0.03f));
                const float updraft = fields.sample_updraft(px, py);
                const float target_z = std::max(terr_z, sea_z) + target_alt + updraft * 3.0f;
                nvz = std::clamp((target_z - pz) * 2.4f + std::sin(ph * 2.0f) * 3.0f, -22.0f, 22.0f);
                if (nvx * nvx + nvy * nvy > 1.0f) {
                    nyaw = wrap_angle(std::atan2(nvy, nvx));
                }
            } else if (g == MicroGuild::GroundBeetle) {
                // Crawls over dry land following detritus + plant gradients, avoiding water & rocks
                const float f_xp = fields.sample_detritus(px + cw, py) * 1.6f + fields.sample_plant(px + cw, py);
                const float f_xm = fields.sample_detritus(px - cw, py) * 1.6f + fields.sample_plant(px - cw, py);
                const float f_yp = fields.sample_detritus(px, py + ch) * 1.6f + fields.sample_plant(px, py + ch);
                const float f_ym = fields.sample_detritus(px, py - ch) * 1.6f + fields.sample_plant(px, py - ch);

                float steer_x = (f_xp - f_xm) * 14.0f;
                float steer_y = (f_yp - f_ym) * 14.0f;
                if (wd > -1.0f) {
                    const float h_xp = fields.sample_height(px + cw, py);
                    const float h_xm = fields.sample_height(px - cw, py);
                    const float h_yp = fields.sample_height(px, py + ch);
                    const float h_ym = fields.sample_height(px, py - ch);
                    steer_x += (h_xp - h_xm) * 3.5f;
                    steer_y += (h_yp - h_ym) * 3.5f;
                }

                const float fwd_x = std::cos(cur_yaw + jitter_ang * 0.30f);
                const float fwd_y = std::sin(cur_yaw + jitter_ang * 0.30f);
                float tx = fwd_x * 9.5f + steer_x;
                float ty = fwd_y * 9.5f + steer_y;
                const float spd = std::hypot(tx, ty);
                if (spd > 14.0f) {
                    const float s = 14.0f / spd;
                    tx *= s;
                    ty *= s;
                }
                const float blend = std::min(1.0f, 5.0f * dt);
                nvx = cur_vx + (tx - cur_vx) * blend;
                nvy = cur_vy + (ty - cur_vy) * blend;
                nvz = 0.0f;
                if (nvx * nvx + nvy * nvy > 0.25f) {
                    nyaw = wrap_angle(std::atan2(nvy, nvx));
                }
            } else {
                // Zooplankton: couples to water flow + diel vertical migration (rises in sun, sinks at night)
                const Vec2 flow = fields.sample_flow(px, py);
                const float n_xp = fields.sample_nutrient(px + cw, py);
                const float n_xm = fields.sample_nutrient(px - cw, py);
                const float n_yp = fields.sample_nutrient(px, py + ch);
                const float n_ym = fields.sample_nutrient(px, py - ch);

                float steer_x = (n_xp - n_xm) * 10.0f;
                float steer_y = (n_yp - n_ym) * 10.0f;
                // Stay in water if near shoreline
                if (wd < 4.0f) {
                    const float h_xp = fields.sample_height(px + cw, py);
                    const float h_xm = fields.sample_height(px - cw, py);
                    const float h_yp = fields.sample_height(px, py + ch);
                    const float h_ym = fields.sample_height(px, py - ch);
                    steer_x -= (h_xp - h_xm) * 3.0f;
                    steer_y -= (h_yp - h_ym) * 3.0f;
                }

                // Deep-sea / dark-water bioluminescent Crest lure attraction for Zooplankton
                float lure_z_bias = 0.0f;
                if (lures != nullptr && lure_count > 0U) {
                    float best_lure_d2 = 1e30f;
                    float ldx_best = 0.0f, ldy_best = 0.0f, ldz_best = 0.0f, lstr = 0.0f;
                    for (uint32_t li = 0; li < lure_count; ++li) {
                        const MicroLure& lu = lures[li];
                        if (lu.underwater == 0U) {
                            continue;
                        }
                        const float ldx = shortest_delta(px, lu.x, config.world_width, config.topology);
                        const float ldy = shortest_delta(py, lu.y, config.world_height, config.topology);
                        const float ldz = lu.z - pz;
                        const float d2 = ldx * ldx + ldy * ldy + ldz * ldz;
                        if (d2 > 1.0f && d2 < lu.radius * lu.radius && d2 < best_lure_d2) {
                            best_lure_d2 = d2;
                            ldx_best = ldx;
                            ldy_best = ldy;
                            ldz_best = ldz;
                            lstr = lu.strength;
                        }
                    }
                    if (lstr > 0.0f) {
                        const float inv_ld = 1.0f / std::sqrt(best_lure_d2);
                        steer_x += ldx_best * inv_ld * (16.0f * lstr);
                        steer_y += ldy_best * inv_ld * (16.0f * lstr);
                        lure_z_bias = ldz_best * inv_ld * (9.0f * lstr);
                    }
                }

                const float fwd_x = std::cos(cur_yaw + jitter_ang * 0.25f);
                const float fwd_y = std::sin(cur_yaw + jitter_ang * 0.25f);
                float tx = flow.x * 0.85f + fwd_x * 6.0f + steer_x;
                float ty = flow.y * 0.85f + fwd_y * 6.0f + steer_y;
                const float spd = std::hypot(tx, ty);
                if (spd > 20.0f) {
                    const float s = 20.0f / spd;
                    tx *= s;
                    ty *= s;
                }
                const float blend = std::min(1.0f, 3.5f * dt);
                nvx = cur_vx + (tx - cur_vx) * blend;
                nvy = cur_vy + (ty - cur_vy) * blend;

                // Diel vertical migration between sunlit upper water and deeper water
                const float z_lo = terr_z + 1.2f;
                const float z_hi = std::max(z_lo + 0.5f, sea_z - 1.5f);
                const float mig_frac = std::clamp(0.25f + 0.60f * sun + 0.10f * std::sin(ph), 0.10f, 0.92f);
                const float target_z = z_lo + (z_hi - z_lo) * mig_frac;
                nvz = std::clamp((target_z - pz) * 1.8f + lure_z_bias, -12.0f, 12.0f);
                if (nvx * nvx + nvy * nvy > 0.25f) {
                    nyaw = wrap_angle(std::atan2(nvy, nvx));
                }
            }

            next_vx[i] = nvx;
            next_vy[i] = nvy;
            next_vz[i] = nvz;
            next_yaw[i] = nyaw;
        }
    };

    if (thread_pool != nullptr && count_ >= 128U) {
        thread_pool->parallel_for(0, count_, 64U, worker);
    } else {
        worker(0, count_);
    }
}

void MicroFaunaPool::phase2_commit(
    FieldGrid& fields,
    const WorldConfig& config,
    uint64_t tick,
    ThreadPool* thread_pool
) noexcept {
    if (count_ == 0U || !config.enable_micro_fauna) {
        return;
    }

    const float dt = config.dt;
    const float sea_z = fields.effective_sea_level_z();
    const float max_world_z = std::max(sea_z, fields.terrain_height_scale()) +
                              std::max(64.0f, 0.75f * fields.terrain_height_scale());
    const float margin = 2.0f;
    const uint32_t orig_count = count_;

    const bool fast_par = (thread_pool != nullptr) &&
                          (thread_pool->thread_count() > 1U) &&
                          (config.determinism_mode == DeterminismMode::FastParallel) &&
                          (orig_count >= 512U);

    if (fast_par) {
        struct PendingMicro {
            MicroGuild g;
            float cx, cy, cz, cyaw, bio, eng, cphase;
        };
        std::array<std::vector<PendingMicro>, 64> tls_births{};
        thread_pool->parallel_for_indexed(0, orig_count, 256U, [&](uint32_t slot_idx, size_t beg, size_t end) {
            auto& local_births = tls_births[std::min<uint32_t>(slot_idx, 63U)];
            for (size_t iu = beg; iu < end; ++iu) {
                const uint32_t i = static_cast<uint32_t>(iu);
                if (std::atomic_ref<const uint8_t>(eaten_flag[i]).load(std::memory_order_relaxed) != 0U) {
                    continue;
                }
                const MicroGuild g = static_cast<MicroGuild>(guild[i]);
                vx[i] = next_vx[i];
                vy[i] = next_vy[i];
                vz[i] = next_vz[i];
                yaw[i] = next_yaw[i];

                float nx = x[i] + vx[i] * dt;
                float ny = y[i] + vy[i] * dt;
                float nz = z[i] + vz[i] * dt;

                if (config.topology == Topology::Toroidal) {
                    nx = wrap_coord(nx, config.world_width);
                    ny = wrap_coord(ny, config.world_height);
                } else {
                    if (nx < margin) {
                        nx = margin;
                        vx[i] = std::abs(vx[i]);
                        yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
                    } else if (nx > config.world_width - margin) {
                        nx = config.world_width - margin;
                        vx[i] = -std::abs(vx[i]);
                        yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
                    }
                    if (ny < margin) {
                        ny = margin;
                        vy[i] = std::abs(vy[i]);
                        yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
                    } else if (ny > config.world_height - margin) {
                        ny = config.world_height - margin;
                        vy[i] = -std::abs(vy[i]);
                        yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
                    }
                }

                const float terr_z = fields.sample_height(nx, ny);
                const bool hit_rock = fields.is_rock_at(nx, ny) && (nz <= terr_z + kMicroRockBarrierHeight);
                if (hit_rock) {
                    nx = x[i];
                    ny = y[i];
                    vx[i] = -vx[i];
                    vy[i] = -vy[i];
                    yaw[i] = wrap_angle(yaw[i] + kPi * 0.75f);
                }

                const float final_terr = fields.sample_height(nx, ny);
                const float wd = sea_z - final_terr;
                if (g == MicroGuild::FlyingInsect) {
                    const float floor_z = std::max(final_terr, sea_z) + 1.5f;
                    const float ceil_z = std::min(max_world_z, std::max(final_terr, sea_z) + 42.0f);
                    nz = std::clamp(nz, floor_z, ceil_z);
                } else if (g == MicroGuild::GroundBeetle) {
                    if (wd > 1.0f) {
                        nx = x[i];
                        ny = y[i];
                        vx[i] = -vx[i];
                        vy[i] = -vy[i];
                        yaw[i] = wrap_angle(yaw[i] + kPi * 0.7f);
                        nz = fields.sample_height(nx, ny) + 0.6f;
                    } else {
                        nz = final_terr + 0.6f;
                    }
                } else {
                    const float safe_sea_z = std::min(sea_z, fields.sea_level_z());
                    const float plankton_ceil = safe_sea_z - 0.8f;
                    const float safe_wd = safe_sea_z - final_terr;
                    if (safe_wd < 1.7f) {
                        nx = x[i];
                        ny = y[i];
                        vx[i] = -vx[i];
                        vy[i] = -vy[i];
                        yaw[i] = wrap_angle(yaw[i] + kPi * 0.7f);
                        const float cur_terr = fields.sample_height(nx, ny);
                        const float lo_z = std::min(cur_terr + 0.8f, plankton_ceil);
                        nz = std::clamp(z[i], lo_z, plankton_ceil);
                    } else {
                        const float lo_z = std::min(final_terr + 0.8f, plankton_ceil);
                        nz = std::clamp(nz, lo_z, plankton_ceil);
                    }
                }

                x[i] = nx;
                y[i] = ny;
                z[i] = nz;
                age_ticks[i] += 1U;
                phase[i] = wrap_angle(phase[i] + (g == MicroGuild::FlyingInsect ? 18.0f : 4.5f) * dt);

                if (config.enable_ecology) {
                    const float upkeep = (g == MicroGuild::FlyingInsect) ? 0.042f : 0.028f;
                    energy[i] = std::max(0.0f, energy[i] - upkeep * dt);

                    const float req = 0.012f * dt;
                    if (g == MicroGuild::FlyingInsect) {
                        if (wd <= 1.0f) {
                            const float grazed = fields.atomic_graze_plant(nx, ny, req);
                            if (grazed > 0.0f) {
                                const float assim = grazed * 0.45f;
                                const float miner = grazed - assim;
                                biomass[i] += assim;
                                (void)fields.atomic_deposit_nutrient(nx, ny, miner);
                                energy[i] = std::min(kMaxEnergy, energy[i] + grazed * 30.0f);
                            }
                        }
                    } else if (g == MicroGuild::GroundBeetle) {
                        if (wd <= 1.0f) {
                            float eaten_mat = fields.atomic_consume_detritus(nx, ny, req);
                            if (eaten_mat < req * 0.5f) {
                                eaten_mat += fields.atomic_graze_plant(nx, ny, (req - eaten_mat) * 0.65f);
                            }
                            if (eaten_mat > 0.0f) {
                                const float assim = eaten_mat * 0.45f;
                                const float miner = eaten_mat - assim;
                                biomass[i] += assim;
                                (void)fields.atomic_deposit_nutrient(nx, ny, miner);
                                energy[i] = std::min(kMaxEnergy, energy[i] + eaten_mat * 26.0f);
                            }
                        }
                    } else {
                        if (wd >= 1.5f) {
                            const float uptake = fields.atomic_consume_nutrient(nx, ny, req * 0.50f);
                            if (uptake > 0.0f) {
                                const float sun = fields.sample_sunlight(nx, ny);
                                biomass[i] += uptake;
                                energy[i] = std::min(kMaxEnergy, energy[i] + uptake * (26.0f + 22.0f * sun));
                            }
                        }
                    }

                    if (biomass[i] >= kSplitBiomass && energy[i] >= 0.72f && orig_count < capacity_) {
                        const float child_bio = biomass[i] * 0.5f;
                        biomass[i] -= child_bio;
                        energy[i] *= 0.5f;

                        Rng srng(derive_seed(config.seed, tick, (static_cast<uint64_t>(i) << 8U) ^ 0x53504C4954ULL));
                        const float ang = srng.uniform_f32(-kPi, kPi);
                        float cx = apply_topology_coord(nx + std::cos(ang) * 2.5f, config.world_width, config.topology);
                        float cy = apply_topology_coord(ny + std::sin(ang) * 2.5f, config.world_height, config.topology);
                        if (fields.is_rock_at(cx, cy) && nz <= fields.sample_height(cx, cy) + kMicroRockBarrierHeight) {
                            cx = nx;
                            cy = ny;
                        }
                        const float c_terr = fields.sample_height(cx, cy);
                        float cz = nz;
                        if (g == MicroGuild::GroundBeetle) {
                            cz = c_terr + 0.6f;
                        } else if (g == MicroGuild::Zooplankton) {
                            cz = std::clamp(nz, c_terr + 0.8f, std::max(c_terr + 1.0f, sea_z - 0.8f));
                        } else {
                            cz = std::max(nz, std::max(c_terr, sea_z) + 1.5f);
                        }
                        local_births.push_back(PendingMicro{
                            g, cx, cy, cz, wrap_angle(yaw[i] + 0.4f), child_bio, energy[i], wrap_angle(phase[i] + kPi)
                        });
                    }
                }
            }
        });

        for (const auto& lb : tls_births) {
            for (const PendingMicro& pm : lb) {
                if (!spawn(pm.g, pm.cx, pm.cy, pm.cz, pm.cyaw, pm.bio, pm.eng, pm.cphase)) {
                    (void)fields.deposit_detritus(pm.cx, pm.cy, pm.bio);
                }
            }
        }

        for (uint32_t rev = count_; rev > 0U; --rev) {
            const uint32_t i = rev - 1U;
            if (eaten_flag[i] != 0U) {
                despawn_dense(i);
                continue;
            }
            if (config.enable_ecology &&
                (energy[i] <= 0.0f || age_ticks[i] >= kMaxAgeTicks || biomass[i] < 1e-6f)) {
                if (biomass[i] > 0.0f) {
                    (void)fields.deposit_detritus(x[i], y[i], biomass[i]);
                }
                despawn_dense(i);
            }
        }
        return;
    }

    for (uint32_t i = 0; i < orig_count; ++i) {
        if (eaten_flag[i] != 0U) {
            continue;
        }

        const MicroGuild g = static_cast<MicroGuild>(guild[i]);
        vx[i] = next_vx[i];
        vy[i] = next_vy[i];
        vz[i] = next_vz[i];
        yaw[i] = next_yaw[i];

        float nx = x[i] + vx[i] * dt;
        float ny = y[i] + vy[i] * dt;
        float nz = z[i] + vz[i] * dt;

        // World boundary handling
        if (config.topology == Topology::Toroidal) {
            nx = wrap_coord(nx, config.world_width);
            ny = wrap_coord(ny, config.world_height);
        } else {
            if (nx < margin) {
                nx = margin;
                vx[i] = std::abs(vx[i]);
                yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
            } else if (nx > config.world_width - margin) {
                nx = config.world_width - margin;
                vx[i] = -std::abs(vx[i]);
                yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
            }
            if (ny < margin) {
                ny = margin;
                vy[i] = std::abs(vy[i]);
                yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
            } else if (ny > config.world_height - margin) {
                ny = config.world_height - margin;
                vy[i] = -std::abs(vy[i]);
                yaw[i] = wrap_angle(std::atan2(vy[i], vx[i]));
            }
        }

        const float terr_z = fields.sample_height(nx, ny);
        const bool hit_rock = fields.is_rock_at(nx, ny) && (nz <= terr_z + kMicroRockBarrierHeight);
        if (hit_rock) {
            nx = x[i];
            ny = y[i];
            vx[i] = -vx[i];
            vy[i] = -vy[i];
            yaw[i] = wrap_angle(yaw[i] + kPi * 0.75f);
        }

        const float final_terr = fields.sample_height(nx, ny);
        const float wd = sea_z - final_terr;
        if (g == MicroGuild::FlyingInsect) {
            const float floor_z = std::max(final_terr, sea_z) + 1.5f;
            const float ceil_z = std::min(max_world_z, std::max(final_terr, sea_z) + 42.0f);
            nz = std::clamp(nz, floor_z, ceil_z);
        } else if (g == MicroGuild::GroundBeetle) {
            if (wd > 1.0f) {
                // Bounce back onto dry land
                nx = x[i];
                ny = y[i];
                vx[i] = -vx[i];
                vy[i] = -vy[i];
                yaw[i] = wrap_angle(yaw[i] + kPi * 0.7f);
                nz = fields.sample_height(nx, ny) + 0.6f;
            } else {
                nz = final_terr + 0.6f;
            }
        } else {
            // Zooplankton must remain underwater below both live tidal surface and mean sea level.
            const float safe_sea_z = std::min(sea_z, fields.sea_level_z());
            const float plankton_ceil = safe_sea_z - 0.8f;
            const float safe_wd = safe_sea_z - final_terr;
            if (safe_wd < 1.7f) {
                nx = x[i];
                ny = y[i];
                vx[i] = -vx[i];
                vy[i] = -vy[i];
                yaw[i] = wrap_angle(yaw[i] + kPi * 0.7f);
                const float cur_terr = fields.sample_height(nx, ny);
                const float lo_z = std::min(cur_terr + 0.8f, plankton_ceil);
                nz = std::clamp(z[i], lo_z, plankton_ceil);
            } else {
                const float lo_z = std::min(final_terr + 0.8f, plankton_ceil);
                nz = std::clamp(nz, lo_z, plankton_ceil);
            }
        }

        x[i] = nx;
        y[i] = ny;
        z[i] = nz;
        age_ticks[i] += 1U;
        phase[i] = wrap_angle(phase[i] + (g == MicroGuild::FlyingInsect ? 18.0f : 4.5f) * dt);

        // Strictly matter-conserving feeding & metabolism (gated by config.enable_ecology)
        if (config.enable_ecology) {
            const float upkeep = (g == MicroGuild::FlyingInsect) ? 0.042f : 0.028f;
            energy[i] = std::max(0.0f, energy[i] - upkeep * dt);

            const float req = 0.012f * dt;
            if (g == MicroGuild::FlyingInsect) {
                if (wd <= 1.0f) {
                    const float grazed = fields.graze_plant(nx, ny, req);
                    if (grazed > 0.0f) {
                        const float assim = grazed * 0.45f;
                        const float miner = grazed - assim;
                        biomass[i] += assim;
                        fields.deposit_nutrient(nx, ny, miner);
                        energy[i] = std::min(kMaxEnergy, energy[i] + grazed * 30.0f);
                    }
                }
            } else if (g == MicroGuild::GroundBeetle) {
                if (wd <= 1.0f) {
                    float eaten_mat = fields.consume_detritus(nx, ny, req);
                    if (eaten_mat < req * 0.5f) {
                        eaten_mat += fields.graze_plant(nx, ny, (req - eaten_mat) * 0.65f);
                    }
                    if (eaten_mat > 0.0f) {
                        const float assim = eaten_mat * 0.45f;
                        const float miner = eaten_mat - assim;
                        biomass[i] += assim;
                        fields.deposit_nutrient(nx, ny, miner);
                        energy[i] = std::min(kMaxEnergy, energy[i] + eaten_mat * 26.0f);
                    }
                }
            } else {
                if (wd >= 1.5f) {
                    const float uptake = fields.consume_nutrient(nx, ny, req * 0.50f);
                    if (uptake > 0.0f) {
                        const float sun = fields.sample_sunlight(nx, ny);
                        biomass[i] += uptake;
                        energy[i] = std::min(kMaxEnergy, energy[i] + uptake * (26.0f + 22.0f * sun));
                    }
                }
            }

            // Binary fission when biomass & energy threshold reached
            if (biomass[i] >= kSplitBiomass && energy[i] >= 0.72f && count_ < capacity_) {
                const float child_bio = biomass[i] * 0.5f;
                biomass[i] -= child_bio;
                energy[i] *= 0.5f;

                Rng srng(derive_seed(config.seed, tick, (static_cast<uint64_t>(i) << 8U) ^ 0x53504C4954ULL));
                const float ang = srng.uniform_f32(-kPi, kPi);
                float cx = apply_topology_coord(nx + std::cos(ang) * 2.5f, config.world_width, config.topology);
                float cy = apply_topology_coord(ny + std::sin(ang) * 2.5f, config.world_height, config.topology);
                if (fields.is_rock_at(cx, cy) && nz <= fields.sample_height(cx, cy) + kMicroRockBarrierHeight) {
                    cx = nx;
                    cy = ny;
                }
                const float c_terr = fields.sample_height(cx, cy);
                float cz = nz;
                if (g == MicroGuild::GroundBeetle) {
                    cz = c_terr + 0.6f;
                } else if (g == MicroGuild::Zooplankton) {
                    cz = std::clamp(nz, c_terr + 0.8f, std::max(c_terr + 1.0f, sea_z - 0.8f));
                } else {
                    cz = std::max(nz, std::max(c_terr, sea_z) + 1.5f);
                }
                (void)spawn(g, cx, cy, cz, wrap_angle(yaw[i] + 0.4f), child_bio, energy[i], wrap_angle(phase[i] + kPi));
            }
        }
    }

    // Reverse sweep for eaten or dead micro-fauna (exact detritus return on natural death)
    for (uint32_t rev = count_; rev > 0U; --rev) {
        const uint32_t i = rev - 1U;
        if (eaten_flag[i] != 0U) {
            despawn_dense(i);
            continue;
        }
        if (config.enable_ecology &&
            (energy[i] <= 0.0f || age_ticks[i] >= kMaxAgeTicks || biomass[i] < 1e-6f)) {
            if (biomass[i] > 0.0f) {
                fields.deposit_detritus(x[i], y[i], biomass[i]);
            }
            despawn_dense(i);
        }
    }
}

MicroQueryResult MicroFaunaPool::find_nearest_edible(
    float px,
    float py,
    float pz,
    float yaw_rad,
    float search_radius,
    const WorldConfig& config
) const noexcept {
    MicroQueryResult out{};
    if (count_ == 0U || !config.enable_micro_fauna || search_radius <= 0.0f) {
        return out;
    }

    const float max_d2 = search_radius * search_radius;
    int cgx = 0;
    int cgy = 0;
    world_to_cell(px, py, config, cgx, cgy);

    const int rx = std::min(6, static_cast<int>(std::ceil(search_radius * inv_cell_w_)));
    const int ry = std::min(6, static_cast<int>(std::ceil(search_radius * inv_cell_h_)));
    const bool toroidal = (config.topology == Topology::Toroidal);
    const int gw = static_cast<int>(grid_w_);
    const int gh = static_cast<int>(grid_h_);

    float best_d2 = max_d2;
    uint32_t best_idx = kInvalidMicroIdx;
    float best_dx = 0.0f;
    float best_dy = 0.0f;

    for (int dy = -ry; dy <= ry; ++dy) {
        const int ny_c = cgy + dy;
        if (!toroidal && (ny_c < 0 || ny_c >= gh)) {
            continue;
        }
        for (int dx = -rx; dx <= rx; ++dx) {
            const int nx_c = cgx + dx;
            if (!toroidal && (nx_c < 0 || nx_c >= gw)) {
                continue;
            }
            const uint32_t cidx = grid_cell_index(nx_c, ny_c, config.topology);
            const uint32_t c_cnt = cell_counts_[cidx];
            if (c_cnt == 0U) {
                continue;
            }
            const uint32_t c_beg = cell_offsets_[cidx];
            const uint32_t c_end = c_beg + c_cnt;
            for (uint32_t slot = c_beg; slot < c_end; ++slot) {
                const uint32_t j = sorted_indices_[slot];
                if (j >= count_) {
                    continue;
                }
                const float ddx = shortest_delta(px, x[j], config.world_width, config.topology);
                const float ddy = shortest_delta(py, y[j], config.world_height, config.topology);
                const float ddz = z[j] - pz;
                const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 < best_d2 || (d2 == best_d2 && j < best_idx)) {
                    best_d2 = d2;
                    best_idx = j;
                    best_dx = ddx;
                    best_dy = ddy;
                }
            }
        }
    }

    if (best_idx != kInvalidMicroIdx) {
        out.index = best_idx;
        out.distance = std::sqrt(best_d2);
        const float target_ang = std::atan2(best_dy, best_dx);
        out.rel_yaw = wrap_angle(target_ang - yaw_rad);
    }
    return out;
}

float MicroFaunaPool::claim_eaten(uint32_t idx) noexcept {
    if (idx >= count_) {
        return 0.0f;
    }
    if (std::atomic_ref<uint8_t>(eaten_flag[idx]).exchange(1U, std::memory_order_acq_rel) != 0U) {
        return 0.0f;
    }
    const float bio = biomass[idx];
    biomass[idx] = 0.0f;
    return bio;
}

void MicroFaunaPool::despawn_dense(uint32_t idx) noexcept {
    if (idx >= count_) {
        return;
    }
    const uint32_t last = count_ - 1U;
    if (idx != last) {
        copy_dense_entry(idx, last);
    }
    --count_;
}

void MicroFaunaPool::copy_dense_entry(uint32_t dst, uint32_t src) noexcept {
    guild[dst] = guild[src];
    x[dst] = x[src];
    y[dst] = y[src];
    z[dst] = z[src];
    vx[dst] = vx[src];
    vy[dst] = vy[src];
    vz[dst] = vz[src];
    yaw[dst] = yaw[src];
    biomass[dst] = biomass[src];
    energy[dst] = energy[src];
    age_ticks[dst] = age_ticks[src];
    phase[dst] = phase[src];
    next_vx[dst] = next_vx[src];
    next_vy[dst] = next_vy[src];
    next_vz[dst] = next_vz[src];
    next_yaw[dst] = next_yaw[src];
    eaten_flag[dst] = eaten_flag[src];
}

MicroFaunaSummary MicroFaunaPool::compute_summary() const noexcept {
    MicroFaunaSummary s{};
    s.total = count_;
    for (uint32_t i = 0; i < count_; ++i) {
        s.biomass += static_cast<double>(biomass[i]);
        switch (static_cast<MicroGuild>(guild[i])) {
            case MicroGuild::FlyingInsect: ++s.insects; break;
            case MicroGuild::GroundBeetle: ++s.beetles; break;
            default: ++s.plankton; break;
        }
    }
    return s;
}

double MicroFaunaPool::total_biomass() const noexcept {
    double sum = 0.0;
    for (uint32_t i = 0; i < count_; ++i) {
        sum += static_cast<double>(biomass[i]);
    }
    return sum;
}

void MicroFaunaPool::hash_state(StateHasher& hasher) const noexcept {
    hasher.mix_u32(count_);
    for (uint32_t i = 0; i < count_; ++i) {
        hasher.mix_u8(guild[i]);
        hasher.mix_f32(x[i]);
        hasher.mix_f32(y[i]);
        hasher.mix_f32(z[i]);
        hasher.mix_f32(vx[i]);
        hasher.mix_f32(vy[i]);
        hasher.mix_f32(vz[i]);
        hasher.mix_f32(yaw[i]);
        hasher.mix_f32(biomass[i]);
        hasher.mix_f32(energy[i]);
        hasher.mix_u32(age_ticks[i]);
        hasher.mix_f32(phase[i]);
    }
}

} // namespace cc
