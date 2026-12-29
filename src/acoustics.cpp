#include "cc/acoustics.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

namespace cc {

namespace {

[[nodiscard]] inline float sanitize_clamped(float v, float lo, float hi, float fallback = 0.0f) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    const float c = std::clamp(v, lo, hi);
    return (c == 0.0f) ? 0.0f : c;
}

} // namespace

void AcousticField::init(const WorldConfig& config) {
    capacity_ = kMaxAcousticEvents;
    count_ = 0U;
    const uint32_t target_gw = static_cast<uint32_t>(std::max(1.0f, std::ceil(config.world_width / 128.0f)));
    const uint32_t target_gh = static_cast<uint32_t>(std::max(1.0f, std::ceil(config.world_height / 128.0f)));
    grid_w_ = std::clamp(target_gw, 1U, std::max(1U, config.grid_width));
    grid_h_ = std::clamp(target_gh, 1U, std::max(1U, config.grid_height));
    cell_w_ = std::max(1e-3f, config.world_width / static_cast<float>(grid_w_));
    cell_h_ = std::max(1e-3f, config.world_height / static_cast<float>(grid_h_));
    inv_cell_w_ = 1.0f / cell_w_;
    inv_cell_h_ = 1.0f / cell_h_;
    max_event_radius_ = 0.0f;
    grid_dirty_ = false;

    const size_t total_cells = static_cast<size_t>(grid_w_) * static_cast<size_t>(grid_h_);
    active_cell_count_ = 0U;
    events_.assign(capacity_, AcousticEvent{});
    cell_offsets_.assign(total_cells + 1U, 0U);
    cell_counts_.assign(total_cells, 0U);
    event_cell_.assign(capacity_, 0U);
    event_slot_in_cell_.assign(capacity_, 0U);
    active_cells_.assign(std::min<size_t>(capacity_, total_cells) + 1U, 0U);
    sorted_indices_.assign(capacity_, 0U);
}

void AcousticField::clear() noexcept {
    count_ = 0U;
    max_event_radius_ = 0.0f;
    grid_dirty_ = true;
}

bool AcousticField::emit(const AcousticEvent& ev) noexcept {
    std::atomic_ref<uint32_t> cnt_ref(count_);
    if (cnt_ref.load(std::memory_order_relaxed) >= capacity_) {
        return false;
    }
    if (!std::isfinite(ev.x) || !std::isfinite(ev.y) || !std::isfinite(ev.z) ||
        !std::isfinite(ev.intensity) || !std::isfinite(ev.radius)) {
        return false;
    }
    const float inten = sanitize_clamped(ev.intensity, 0.0f, 1.5f);
    const float rad = sanitize_clamped(ev.radius, 0.0f, 2000.0f);
    if (inten <= 1e-4f || rad <= 1e-3f) {
        return false;
    }

    const uint32_t idx = cnt_ref.fetch_add(1U, std::memory_order_relaxed);
    if (idx >= capacity_) {
        cnt_ref.store(capacity_, std::memory_order_relaxed);
        return false;
    }

    AcousticEvent clean = ev;
    clean.intensity = inten;
    clean.radius = rad;
    clean.pitch = sanitize_clamped(ev.pitch, 0.0f, 1.0f);
    clean.is_underwater = (ev.is_underwater != 0U) ? 1U : 0U;
    if (static_cast<uint8_t>(clean.kind) >= static_cast<uint8_t>(SoundKind::Count)) {
        clean.kind = SoundKind::Movement;
    }

    events_[idx] = clean;
    std::atomic_ref<float> max_r_ref(max_event_radius_);
    float cur_r = max_r_ref.load(std::memory_order_relaxed);
    while (rad > cur_r && !max_r_ref.compare_exchange_weak(cur_r, rad, std::memory_order_relaxed)) {}
    std::atomic_ref<bool>(grid_dirty_).store(true, std::memory_order_relaxed);
    return true;
}

void AcousticField::world_to_cell(float wx, float wy, const WorldConfig& config, int& gx, int& gy) const noexcept {
    const float cx = apply_topology_coord(wx, config.world_width, config.topology);
    const float cy = apply_topology_coord(wy, config.world_height, config.topology);
    gx = static_cast<int>(std::floor(cx * inv_cell_w_));
    gy = static_cast<int>(std::floor(cy * inv_cell_h_));
    if (config.topology == Topology::Toroidal) {
        gx = ((gx % static_cast<int>(grid_w_)) + static_cast<int>(grid_w_)) % static_cast<int>(grid_w_);
        gy = ((gy % static_cast<int>(grid_h_)) + static_cast<int>(grid_h_)) % static_cast<int>(grid_h_);
    } else {
        gx = std::clamp(gx, 0, static_cast<int>(grid_w_) - 1);
        gy = std::clamp(gy, 0, static_cast<int>(grid_h_) - 1);
    }
}

uint32_t AcousticField::cell_index(int gx, int gy, Topology topo) const noexcept {
    if (topo == Topology::Toroidal) {
        gx = ((gx % static_cast<int>(grid_w_)) + static_cast<int>(grid_w_)) % static_cast<int>(grid_w_);
        gy = ((gy % static_cast<int>(grid_h_)) + static_cast<int>(grid_h_)) % static_cast<int>(grid_h_);
    } else {
        gx = std::clamp(gx, 0, static_cast<int>(grid_w_) - 1);
        gy = std::clamp(gy, 0, static_cast<int>(grid_h_) - 1);
    }
    return static_cast<uint32_t>(gy) * grid_w_ + static_cast<uint32_t>(gx);
}

void AcousticField::rebuild_spatial_grid(const WorldConfig& config) noexcept {
    const size_t total_cells = static_cast<size_t>(grid_w_) * static_cast<size_t>(grid_h_);
    if (total_cells == 0U) {
        return;
    }
    if (count_ > capacity_) {
        count_ = capacity_;
    }
    for (uint32_t k = 0; k < active_cell_count_; ++k) {
        cell_counts_[active_cells_[k]] = 0U;
    }
    active_cell_count_ = 0U;
    max_event_radius_ = 0.0f;

    uint32_t ac = 0U;
    for (uint32_t i = 0; i < count_; ++i) {
        int gx = 0;
        int gy = 0;
        world_to_cell(events_[i].x, events_[i].y, config, gx, gy);
        const uint32_t cid = static_cast<uint32_t>(gy) * grid_w_ + static_cast<uint32_t>(gx);
        event_cell_[i] = cid;
        const uint32_t prev = cell_counts_[cid]++;
        event_slot_in_cell_[i] = prev;
        if (prev == 0U) {
            active_cells_[ac++] = cid;
        }
        if (events_[i].radius > max_event_radius_) {
            max_event_radius_ = events_[i].radius;
        }
    }
    active_cell_count_ = ac;

    uint32_t offset = 0U;
    for (uint32_t k = 0; k < active_cell_count_; ++k) {
        const uint32_t c = active_cells_[k];
        cell_offsets_[c] = offset;
        offset += cell_counts_[c];
    }

    for (uint32_t i = 0; i < count_; ++i) {
        const uint32_t cid = event_cell_[i];
        sorted_indices_[cell_offsets_[cid] + event_slot_in_cell_[i]] = i;
    }
    grid_dirty_ = false;
}

AcousticSenseResult AcousticField::sense(
    float px,
    float py,
    float pz,
    float yaw_rad,
    bool listener_underwater,
    uint64_t listener_id,
    uint32_t listener_species,
    uint32_t listener_group,
    uint32_t listener_family,
    float range_mult,
    const WorldConfig& config
) const noexcept {
    AcousticSenseResult out{};
    if (count_ == 0U || grid_w_ == 0U || grid_h_ == 0U || !(max_event_radius_ > 0.0f)) {
        return out;
    }

    const float r_mult = std::clamp(std::isfinite(range_mult) ? range_mult : 1.0f, 0.1f, 4.0f);
    // Account for 1.2x underwater acoustic range bonus when computing search window.
    const float max_query_r = max_event_radius_ * r_mult * 1.20f;
    const int rx = static_cast<int>(std::ceil(max_query_r * inv_cell_w_));
    const int ry = static_cast<int>(std::ceil(max_query_r * inv_cell_h_));

    int cx = 0;
    int cy = 0;
    world_to_cell(px, py, config, cx, cy);

    const Topology topo = config.topology;
    const int gw = static_cast<int>(grid_w_);
    const int gh = static_cast<int>(grid_h_);

    const bool full_x = (topo == Topology::Toroidal) && (2 * rx + 1 >= gw);
    const bool full_y = (topo == Topology::Toroidal) && (2 * ry + 1 >= gh);
    const int x0 = full_x ? 0 : (topo == Topology::Bounded ? std::max(0, cx - rx) : (cx - rx));
    const int x1 = full_x ? (gw - 1) : (topo == Topology::Bounded ? std::min(gw - 1, cx + rx) : (cx + rx));
    const int y0 = full_y ? 0 : (topo == Topology::Bounded ? std::max(0, cy - ry) : (cy - ry));
    const int y1 = full_y ? (gh - 1) : (topo == Topology::Bounded ? std::min(gh - 1, cy + ry) : (cy + ry));

    float best_perceived = 0.0f;
    uint64_t best_src_id = std::numeric_limits<uint64_t>::max();
    uint32_t best_ev_idx = std::numeric_limits<uint32_t>::max();
    float best_dx = 0.0f;
    float best_dy = 0.0f;

    for (int gy = y0; gy <= y1; ++gy) {
        for (int gx = x0; gx <= x1; ++gx) {
            const uint32_t cid = cell_index(gx, gy, topo);
            const uint32_t cnt = cell_counts_[cid];
            if (cnt == 0U) {
                continue;
            }
            const uint32_t begin = cell_offsets_[cid];
            const uint32_t end = begin + cnt;
            for (uint32_t pos = begin; pos < end; ++pos) {
                const uint32_t e_idx = sorted_indices_[pos];
                if (e_idx >= count_) {
                    continue;
                }
                const AcousticEvent& ev = events_[e_idx];
                if (ev.source_id != 0ULL && ev.source_id == listener_id) {
                    continue;
                }

                const bool ev_underwater = (ev.is_underwater != 0U);
                const bool same_medium = (ev_underwater == listener_underwater);
                const float medium_factor = same_medium ? 1.0f : 0.35f;
                const float eff_r = ev.radius * r_mult * ((ev_underwater && listener_underwater) ? 1.20f : 1.0f);
                if (eff_r <= 1e-3f) {
                    continue;
                }

                const Vec2 d2 = shortest_delta_vec(
                    {px, py}, {ev.x, ev.y},
                    config.world_width, config.world_height, topo
                );
                const float dz = ev.z - pz;
                const float d_sq = d2.x * d2.x + d2.y * d2.y + dz * dz;
                if (d_sq >= eff_r * eff_r) {
                    continue;
                }

                const float d = std::sqrt(d_sq);
                const float frac = d / eff_r;
                const float perceived = std::clamp(
                    ev.intensity * medium_factor * (1.0f - frac) * (1.0f - 0.5f * frac),
                    0.0f, 1.0f
                );
                if (perceived <= 1e-4f) {
                    continue;
                }

                const bool better = (perceived > best_perceived) ||
                    (perceived == best_perceived &&
                     (ev.source_id < best_src_id ||
                      (ev.source_id == best_src_id && e_idx < best_ev_idx)));
                if (better) {
                    best_perceived = perceived;
                    best_src_id = ev.source_id;
                    best_ev_idx = e_idx;
                    best_dx = d2.x;
                    best_dy = d2.y;
                }
            }
        }
    }

    if (best_ev_idx != std::numeric_limits<uint32_t>::max()) {
        const AcousticEvent& ev = events_[best_ev_idx];
        out.intensity = best_perceived;
        const float d_xy = std::hypot(best_dx, best_dy);
        out.rel_ang = (d_xy > 1e-4f)
            ? (wrap_angle(std::atan2(best_dy, best_dx) - yaw_rad) / kPi)
            : 0.0f;
        out.pitch = ev.pitch;
        out.kind = ev.kind;
        const bool same_kin =
            (listener_group != 0U && ev.group_id == listener_group) ||
            (listener_family != 0U && ev.family_id == listener_family) ||
            (listener_species != 0U && ev.species_id == listener_species);
        out.is_kin = same_kin ? 1.0f : -1.0f;
    }

    return out;
}

void AcousticField::hash_state(StateHasher& hasher) const noexcept {
    hasher.mix_u32(count_);
    for (uint32_t i = 0; i < count_; ++i) {
        const AcousticEvent& ev = events_[i];
        hasher.mix_f32(ev.x);
        hasher.mix_f32(ev.y);
        hasher.mix_f32(ev.z);
        hasher.mix_f32(ev.intensity);
        hasher.mix_f32(ev.radius);
        hasher.mix_f32(ev.pitch);
        hasher.mix_u64(ev.source_id);
        hasher.mix_u32(ev.species_id);
        hasher.mix_u32(ev.group_id);
        hasher.mix_u32(ev.family_id);
        hasher.mix_u8(static_cast<uint8_t>(ev.kind));
        hasher.mix_u8(ev.is_underwater);
    }
}

} // namespace cc
