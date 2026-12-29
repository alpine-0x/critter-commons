#include "cc/world_effects.hpp"

#include <algorithm>
#include <cmath>

namespace cc {

namespace {

[[nodiscard]] inline float sanitize_f(float v, float fallback = 0.0f) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return (v == 0.0f) ? 0.0f : v;
}

[[nodiscard]] inline float sanitize_pos_f(float v, float lo, float hi, float fallback) noexcept {
    const float r = std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
    return (r == 0.0f) ? 0.0f : r;
}

} // namespace

void WorldEffectPool::init(uint32_t capacity) {
    capacity_ = std::max<uint32_t>(capacity, 16U);
    count_ = 0U;
    ink_count_ = 0U;

    kind.assign(capacity_, 0U);
    source_id.assign(capacity_, 0ULL);
    source_species.assign(capacity_, 0U);
    target_handle.assign(capacity_, kInvalidHandle);
    x.assign(capacity_, 0.0f);
    y.assign(capacity_, 0.0f);
    z.assign(capacity_, 0.0f);
    vx.assign(capacity_, 0.0f);
    vy.assign(capacity_, 0.0f);
    vz.assign(capacity_, 0.0f);
    radius.assign(capacity_, 1.0f);
    max_radius.assign(capacity_, 1.0f);
    color_r.assign(capacity_, 0.5f);
    color_g.assign(capacity_, 0.5f);
    color_b.assign(capacity_, 0.5f);
    payload.assign(capacity_, 0.0f);
    age_ticks.assign(capacity_, 0U);
    max_age_ticks.assign(capacity_, 1U);
    flags.assign(capacity_, 0U);
    ink_indices_.assign(capacity_, 0U);
}

void WorldEffectPool::clear() noexcept {
    count_ = 0U;
    ink_count_ = 0U;
}

bool WorldEffectPool::spawn(const WorldEffectDesc& desc) noexcept {
    if (capacity_ == 0U || count_ >= capacity_) {
        return false;
    }
    const bool is_visual_only = (desc.kind == WorldEffectKind::AcousticRing);
    if (is_visual_only && (count_ + kWorldEffectVisualReserve >= capacity_)) {
        return false;
    }
    const uint8_t k_raw = static_cast<uint8_t>(desc.kind);
    if (k_raw >= kWorldEffectKindCount) {
        return false;
    }

    const uint32_t idx = count_++;
    kind[idx] = k_raw;
    source_id[idx] = desc.source_id;
    source_species[idx] = desc.source_species;
    target_handle[idx] = desc.target_handle;
    x[idx] = sanitize_f(desc.x);
    y[idx] = sanitize_f(desc.y);
    z[idx] = sanitize_f(desc.z);
    vx[idx] = sanitize_f(desc.vx);
    vy[idx] = sanitize_f(desc.vy);
    vz[idx] = sanitize_f(desc.vz);
    radius[idx] = sanitize_pos_f(desc.radius, 0.2f, 256.0f, 2.0f);
    max_radius[idx] = sanitize_pos_f(desc.max_radius, radius[idx], 512.0f, radius[idx]);
    color_r[idx] = sanitize_pos_f(desc.color_r, 0.0f, 1.0f, 0.5f);
    color_g[idx] = sanitize_pos_f(desc.color_g, 0.0f, 1.0f, 0.5f);
    color_b[idx] = sanitize_pos_f(desc.color_b, 0.0f, 1.0f, 0.5f);
    payload[idx] = sanitize_f(desc.payload);
    age_ticks[idx] = 0U;
    max_age_ticks[idx] = std::max<uint16_t>(desc.max_age_ticks, 1U);
    flags[idx] = desc.flags;

    if (desc.kind == WorldEffectKind::InkCloud && ink_count_ < capacity_) {
        ink_indices_[ink_count_++] = idx;
    }
    return true;
}

void WorldEffectPool::copy_dense_entry(uint32_t dst, uint32_t src) noexcept {
    kind[dst] = kind[src];
    source_id[dst] = source_id[src];
    source_species[dst] = source_species[src];
    target_handle[dst] = target_handle[src];
    x[dst] = x[src];
    y[dst] = y[src];
    z[dst] = z[src];
    vx[dst] = vx[src];
    vy[dst] = vy[src];
    vz[dst] = vz[src];
    radius[dst] = radius[src];
    max_radius[dst] = max_radius[src];
    color_r[dst] = color_r[src];
    color_g[dst] = color_g[src];
    color_b[dst] = color_b[src];
    payload[dst] = payload[src];
    age_ticks[dst] = age_ticks[src];
    max_age_ticks[dst] = max_age_ticks[src];
    flags[dst] = flags[src];
}

void WorldEffectPool::despawn_dense(uint32_t idx) noexcept {
    if (idx >= count_) {
        return;
    }
    const uint32_t last = count_ - 1U;
    const uint8_t ink_raw = static_cast<uint8_t>(WorldEffectKind::InkCloud);
    const bool removed_is_ink = (kind[idx] == ink_raw);
    const bool moved_is_ink = (idx != last) && (kind[last] == ink_raw);

    if (idx != last) {
        copy_dense_entry(idx, last);
    }
    --count_;

    // Maintain ink_indices_ incrementally so ray_blocked_by_ink() never observes stale indices.
    if (removed_is_ink) {
        for (uint32_t k = 0; k < ink_count_; ++k) {
            if (ink_indices_[k] == idx) {
                ink_indices_[k] = ink_indices_[ink_count_ - 1U];
                --ink_count_;
                break;
            }
        }
    }
    if (moved_is_ink) {
        for (uint32_t k = 0; k < ink_count_; ++k) {
            if (ink_indices_[k] == last) {
                ink_indices_[k] = idx;
                break;
            }
        }
    }
}

void WorldEffectPool::rebuild_ink_index() noexcept {
    ink_count_ = 0U;
    for (uint32_t i = 0; i < count_; ++i) {
        if (kind[i] == static_cast<uint8_t>(WorldEffectKind::InkCloud)) {
            ink_indices_[ink_count_++] = i;
        }
    }
}

float WorldEffectPool::ray_ink_hit_distance(
    Vec3 origin,
    Vec3 dir,
    float dist_lim,
    const WorldConfig& config
) const noexcept {
    if (ink_count_ == 0U || !(dist_lim > 1e-4f)) {
        return dist_lim + 1.0f;
    }
    const float world_w = config.world_width;
    const float world_h = config.world_height;
    const Topology topo = config.topology;
    const uint8_t ink_raw = static_cast<uint8_t>(WorldEffectKind::InkCloud);
    float best_t = dist_lim + 1.0f;

    for (uint32_t k = 0; k < ink_count_; ++k) {
        const uint32_t idx = ink_indices_[k];
        if (idx >= count_ || kind[idx] != ink_raw) {
            continue;
        }
        const float r = radius[idx];
        const float r_sq = r * r;
        // Shortest wrapped vector from ray origin to InkCloud center
        const float ocx = shortest_delta(origin.x, x[idx], world_w, topo);
        const float ocy = shortest_delta(origin.y, y[idx], world_h, topo);
        const float ocz = z[idx] - origin.z;

        const float oc_sq = ocx * ocx + ocy * ocy + ocz * ocz;
        if (oc_sq <= r_sq) {
            return 0.0f;
        }

        // Closest point parameter t along normalized ray segment [0, dist_lim]
        const float proj = ocx * dir.x + ocy * dir.y + ocz * dir.z;
        const float t_clamped = std::clamp(proj, 0.0f, dist_lim);
        const float dx = ocx - dir.x * t_clamped;
        const float dy = ocy - dir.y * t_clamped;
        const float dz = ocz - dir.z * t_clamped;
        if (dx * dx + dy * dy + dz * dz <= r_sq) {
            const float perp_sq = std::max(0.0f, oc_sq - proj * proj);
            const float half_chord = std::sqrt(std::max(0.0f, r_sq - perp_sq));
            const float t_enter = std::max(0.0f, proj - half_chord);
            if (t_enter < best_t) {
                best_t = t_enter;
            }
        }
    }
    return best_t;
}

bool WorldEffectPool::ray_blocked_by_ink(
    Vec3 origin,
    Vec3 dir,
    float dist_lim,
    const WorldConfig& config
) const noexcept {
    return ray_ink_hit_distance(origin, dir, dist_lim, config) <= dist_lim;
}

void WorldEffectPool::hash_state(StateHasher& hasher) const noexcept {
    hasher.mix_u32(count_);
    hasher.mix_u32(ink_count_);
    for (uint32_t i = 0; i < count_; ++i) {
        hasher.mix_u8(kind[i]);
        hasher.mix_u64(source_id[i]);
        hasher.mix_u32(source_species[i]);
        hasher.mix_u32(target_handle[i].slot);
        hasher.mix_u32(target_handle[i].generation);
        hasher.mix_f32(x[i]);
        hasher.mix_f32(y[i]);
        hasher.mix_f32(z[i]);
        hasher.mix_f32(vx[i]);
        hasher.mix_f32(vy[i]);
        hasher.mix_f32(vz[i]);
        hasher.mix_f32(radius[i]);
        hasher.mix_f32(max_radius[i]);
        hasher.mix_f32(color_r[i]);
        hasher.mix_f32(color_g[i]);
        hasher.mix_f32(color_b[i]);
        hasher.mix_f32(payload[i]);
        hasher.mix_u32(age_ticks[i]);
        hasher.mix_u32(max_age_ticks[i]);
        hasher.mix_u8(flags[i]);
    }
}

} // namespace cc
