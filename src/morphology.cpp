#include "cc/morphology.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cc {

namespace {

constexpr std::array<OrganSpec, kOrganTypeCount> kOrganSpecs = {{
    // type, name, mass, max_hp, drag, basal_upkeep, energy_capacity, biomass_cost, damage_reduction
    {OrganType::Core,             "Core",             1.00f, 18.0f, 0.25f, 0.14f, 24.0f, 0.40f, 0.00f},
    {OrganType::Mouth,            "Mouth",            0.90f, 10.0f, 0.22f, 0.12f,  4.0f, 0.30f, 0.00f},
    {OrganType::Spike,            "Spike",            1.30f, 12.0f, 0.30f, 0.26f,  2.0f, 0.35f, 0.15f},
    {OrganType::Armor,            "Armor",            2.20f, 34.0f, 0.90f, 0.16f,  2.0f, 0.50f, 0.68f},
    {OrganType::Muscle,           "Muscle",           1.20f, 11.0f, 0.28f, 0.18f,  4.0f, 0.35f, 0.00f},
    {OrganType::Eye,              "Eye",              0.70f,  8.0f, 0.16f, 0.15f,  2.0f, 0.25f, 0.00f},
    {OrganType::Photosynthesizer, "Photosynthesizer", 0.80f,  9.0f, 0.32f, 0.05f,  6.0f, 0.25f, 0.00f},
    {OrganType::Fat,              "Fat",              1.10f, 12.0f, 0.26f, 0.04f, 30.0f, 0.45f, 0.00f},
    {OrganType::Venom,            "Venom",            0.95f,  9.0f, 0.22f, 0.22f,  3.0f, 0.30f, 0.00f},
    {OrganType::PheromoneGland,   "PheromoneGland",   0.80f,  8.0f, 0.20f, 0.12f,  3.0f, 0.25f, 0.00f},
    {OrganType::Grip,             "Grip",             1.00f, 12.0f, 0.26f, 0.14f,  3.0f, 0.30f, 0.10f},
    {OrganType::SporeSac,         "SporeSac",         1.00f,  9.0f, 0.24f, 0.14f,  8.0f, 0.35f, 0.00f},
    {OrganType::Wing,             "Wing",             0.42f,  7.0f, 0.16f, 0.11f,  2.0f, 0.22f, 0.00f},
    {OrganType::VocalSac,         "VocalSac",         0.65f,  7.5f, 0.22f, 0.12f,  3.0f, 0.22f, 0.00f},
    {OrganType::Ear,              "Ear",              0.55f,  7.0f, 0.16f, 0.11f,  2.0f, 0.20f, 0.00f},
    {OrganType::BioLauncher,      "BioLauncher",      1.05f, 10.0f, 0.24f, 0.20f,  4.0f, 0.34f, 0.00f},
    {OrganType::Electrogen,       "Electrogen",       1.15f, 11.0f, 0.25f, 0.24f,  6.0f, 0.36f, 0.00f},
    {OrganType::Crest,            "Crest",            0.48f,  6.5f, 0.18f, 0.09f,  2.0f, 0.18f, 0.00f},
}};

constexpr std::array<const char*, kArchetypeCount> kArchetypeNames = {{
    "Aquatic Grazer",
    "Aquatic Hunter",
    "Kelp Autotroph",
    "Amphibious Crawler",
    "Coastal Parasite",
    "Quadruped Meadow Grazer",
    "Raptorial Land Predator",
    "Armored Scavenger",
    "Sky Glider",
    "Aerial Raptor",
    "Hover Pollinator",
    "Abyssal Serpent",
    "Saltatorial Hopper",
    "Canopy Flora",
}};

[[nodiscard]] inline float canonical_zero(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

[[nodiscard]] inline float sanitize_clamp(float v, float lo, float hi, float fallback) noexcept {
    const float r = std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
    return canonical_zero(r);
}

[[nodiscard]] inline float sanitize_angle(float v, float fallback = 0.0f) noexcept {
    const float r = std::isfinite(v) ? wrap_angle(v) : fallback;
    return canonical_zero(r);
}

[[nodiscard]] inline OrganType sanitize_organ_type(OrganType t, bool allow_core) noexcept {
    const uint8_t raw = static_cast<uint8_t>(t);
    if (raw >= kOrganTypeCount) {
        return allow_core ? OrganType::Core : OrganType::Fat;
    }
    if (!allow_core && t == OrganType::Core) {
        return OrganType::Fat;
    }
    return t;
}

[[nodiscard]] inline int8_t infer_direct_side(const SegmentGene& seg) noexcept {
    if (is_segment_on_centerline(seg)) {
        return 0;
    }
    const float sy = std::sin(seg.attach_yaw);
    if (std::abs(sy) >= kSymmetryAxisEps) {
        return sy > 0.0f ? 1 : -1;
    }
    return seg.rest_yaw >= 0.0f ? 1 : -1;
}

[[nodiscard]] inline float mirror_pair_error(
    const SegmentGene& a,
    const SegmentGene& b,
    int8_t side_a
) noexcept {
    const float expected_phase_b = sanitize_angle(
        a.cpg_phase + ((side_a >= 0) ? a.cpg_mirror_phase : -a.cpg_mirror_phase)
    );
    return std::abs(a.attach_u - b.attach_u) +
           std::abs(wrap_angle(a.attach_yaw + b.attach_yaw)) +
           std::abs(a.attach_pitch - b.attach_pitch) +
           std::abs(a.length - b.length) * 0.10f +
           std::abs(a.radius_x - b.radius_x) * 0.25f +
           std::abs(a.radius_y - b.radius_y) * 0.25f +
           std::abs(a.rest_pitch - b.rest_pitch) * 0.25f +
           std::abs(a.rest_yaw + b.rest_yaw) * 0.50f +
           std::abs(a.cpg_amp_pitch - b.cpg_amp_pitch) * 0.25f +
           std::abs(a.cpg_amp_yaw + b.cpg_amp_yaw) * 0.25f +
           std::abs(a.cpg_freq_mult - b.cpg_freq_mult) * 0.20f +
           std::abs(wrap_angle(b.cpg_phase - expected_phase_b)) * 0.15f +
           std::abs(wrap_angle(a.cpg_mirror_phase - b.cpg_mirror_phase)) * 0.15f +
           std::abs(a.cpg_water_scale - b.cpg_water_scale) * 0.15f +
           ((a.gp_channel != b.gp_channel) ? 0.50f : 0.0f) +
           ((a.param != b.param) ? 0.25f : 0.0f);
}

[[nodiscard]] inline bool segments_are_mirror_pair(const SegmentGene& a, const SegmentGene& b) noexcept {
    if (a.type != b.type) {
        return false;
    }
    if (std::abs(a.attach_u - b.attach_u) > 0.08f) {
        return false;
    }
    if (std::abs(wrap_angle(a.attach_yaw + b.attach_yaw)) > 0.16f) {
        return false;
    }
    if (std::abs(a.attach_pitch - b.attach_pitch) > 0.16f) {
        return false;
    }
    if (std::abs(a.rest_yaw + b.rest_yaw) > 0.20f) {
        return false;
    }
    return true;
}

// Helper for concise archetype construction.
[[nodiscard]] SegmentGene make_seg(
    int8_t parent_idx,
    OrganType type,
    float attach_u,
    float attach_yaw,
    float attach_pitch,
    float length,
    float radius_x,
    float radius_y,
    float rest_pitch = 0.0f,
    float rest_yaw = 0.0f,
    float cpg_amp_pitch = 0.0f,
    float cpg_amp_yaw = 0.0f,
    float cpg_freq_mult = 1.0f,
    float cpg_phase = 0.0f,
    float cpg_mirror_phase = kPi,
    float cpg_water_scale = 1.0f,
    uint8_t gp_channel = 0,
    uint8_t param = 0
) noexcept {
    SegmentGene s{};
    s.parent_idx = parent_idx;
    s.type = type;
    s.param = param;
    s.attach_u = attach_u;
    s.attach_yaw = attach_yaw;
    s.attach_pitch = attach_pitch;
    s.length = length;
    s.radius_x = radius_x;
    s.radius_y = radius_y;
    s.rest_pitch = rest_pitch;
    s.rest_yaw = rest_yaw;
    s.cpg_amp_pitch = cpg_amp_pitch;
    s.cpg_amp_yaw = cpg_amp_yaw;
    s.cpg_freq_mult = cpg_freq_mult;
    s.cpg_phase = cpg_phase;
    s.cpg_mirror_phase = cpg_mirror_phase;
    s.cpg_water_scale = cpg_water_scale;
    s.gp_channel = gp_channel;
    return s;
}

} // namespace

const OrganSpec& organ_spec(OrganType type) noexcept {
    const uint8_t idx = static_cast<uint8_t>(type);
    return kOrganSpecs[idx < kOrganTypeCount ? idx : 0U];
}

const char* organ_type_name(OrganType type) noexcept {
    return organ_spec(type).name;
}

const char* archetype_name(ArchetypeKind kind) noexcept {
    const uint8_t idx = static_cast<uint8_t>(kind);
    return idx < kArchetypeCount ? kArchetypeNames[idx] : kArchetypeNames[0];
}

// ============================================================================
// Shape-Driven Physical Metrics
// ============================================================================

float segment_volume_ratio(const SegmentGene& seg) noexcept {
    const float len = sanitize_clamp(seg.length, kSegLengthMin, kSegLengthMax, kSegRefLength);
    const float rx = sanitize_clamp(seg.radius_x, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float ry = sanitize_clamp(seg.radius_y, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    return (len * rx * ry) / kSegRefVolume;
}

float segment_mass(const SegmentGene& seg) noexcept {
    const OrganSpec& sp = organ_spec(seg.type);
    const float vol_ratio = std::clamp(segment_volume_ratio(seg), 0.30f, 5.0f);
    return sp.mass * vol_ratio;
}

float segment_max_hp(const SegmentGene& seg) noexcept {
    const OrganSpec& sp = organ_spec(seg.type);
    const float scale = std::clamp(std::sqrt(segment_volume_ratio(seg)), 0.55f, 2.5f);
    return sp.max_hp * scale;
}

float segment_biomass_cost(const SegmentGene& seg) noexcept {
    const OrganSpec& sp = organ_spec(seg.type);
    const float scale = std::clamp(std::sqrt(segment_volume_ratio(seg)), 0.55f, 2.5f);
    return sp.biomass_cost * scale;
}

float segment_energy_capacity(const SegmentGene& seg) noexcept {
    const OrganSpec& sp = organ_spec(seg.type);
    const float scale = std::clamp(std::sqrt(segment_volume_ratio(seg)), 0.60f, 2.5f);
    return sp.energy_capacity * scale;
}

float segment_basal_upkeep(const SegmentGene& seg) noexcept {
    const OrganSpec& sp = organ_spec(seg.type);
    const float scale = std::clamp(std::sqrt(segment_volume_ratio(seg)), 0.60f, 2.5f);
    return sp.basal_upkeep * scale;
}

float segment_drag(const SegmentGene& seg) noexcept {
    const OrganSpec& sp = organ_spec(seg.type);
    const float scale = std::clamp(std::sqrt(segment_volume_ratio(seg)), 0.50f, 2.5f);
    return sp.drag * scale;
}

float segment_flatness(const SegmentGene& seg) noexcept {
    const float rx = sanitize_clamp(seg.radius_x, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float ry = sanitize_clamp(seg.radius_y, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float hi = std::max(rx, ry);
    const float lo = std::max(std::min(rx, ry), 0.1f);
    return hi / lo;
}

float segment_fin_area(const SegmentGene& seg) noexcept {
    const float len = sanitize_clamp(seg.length, kSegLengthMin, kSegLengthMax, kSegRefLength);
    const float rx = sanitize_clamp(seg.radius_x, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float ry = sanitize_clamp(seg.radius_y, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float flat = segment_flatness(seg);
    const float broad_width = 2.0f * std::max(rx, ry);
    const float flat_boost = std::clamp(0.35f + 0.55f * (flat - 1.0f), 0.35f, 2.2f);
    return len * broad_width * flat_boost;
}

float segment_wing_area(const SegmentGene& seg) noexcept {
    const float len = sanitize_clamp(seg.length, kSegLengthMin, kSegLengthMax, kSegRefLength);
    const float rx = sanitize_clamp(seg.radius_x, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float ry = sanitize_clamp(seg.radius_y, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float flat = segment_flatness(seg);
    if (seg.type == OrganType::Wing) {
        const float broad_width = 2.0f * std::max(rx, ry);
        const float flat_boost = std::clamp(0.45f + 0.50f * (flat - 1.0f), 0.45f, 2.2f);
        return len * broad_width * flat_boost * 1.35f;
    }
    if ((seg.type == OrganType::Muscle || seg.type == OrganType::Photosynthesizer) &&
        flat >= 2.0f && rx > ry) {
        const float broad_width = 2.0f * rx;
        const float flat_boost = std::clamp(0.45f + 0.40f * (flat - 1.0f), 0.45f, 1.8f);
        return 0.30f * len * broad_width * flat_boost;
    }
    return 0.0f;
}

float segment_bounding_radius(const SegmentGene& seg) noexcept {
    const float rx = sanitize_clamp(seg.radius_x, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    const float ry = sanitize_clamp(seg.radius_y, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    return std::max(rx, ry);
}

bool segment_is_fin_like(const SegmentGene& seg) noexcept {
    return segment_flatness(seg) >= 1.8f;
}

bool segment_is_wing_like(const SegmentGene& seg) noexcept {
    if (seg.type == OrganType::Wing) {
        return true;
    }
    return (seg.type == OrganType::Muscle || seg.type == OrganType::Photosynthesizer) &&
           segment_flatness(seg) >= 2.0f && seg.radius_x > seg.radius_y;
}

bool segment_is_leg_like(const SegmentGene& seg) noexcept {
    const float len = sanitize_clamp(seg.length, kSegLengthMin, kSegLengthMax, kSegRefLength);
    const float rad = segment_bounding_radius(seg);
    return (len / std::max(2.0f * rad, 0.1f)) >= 1.45f && !segment_is_fin_like(seg);
}

// ============================================================================
// Symmetry & Sanitization
// ============================================================================

bool is_segment_on_centerline(const SegmentGene& seg) noexcept {
    const float sy = std::abs(std::sin(sanitize_angle(seg.attach_yaw)));
    const float ry = std::abs(sanitize_clamp(seg.rest_yaw, kSegRestYawMin, kSegRestYawMax, 0.0f));
    return sy < kSymmetryAxisEps && ry < kSymmetryAxisEps;
}

std::array<int8_t, kMaxBodySegments> compute_segment_sides(const BodyBlueprint& bp) noexcept {
    std::array<int8_t, kMaxBodySegments> sides{};
    sides.fill(0);
    const uint32_t n = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    sides[0] = 0;
    for (uint32_t i = 1; i < n; ++i) {
        const int8_t p = bp.segments[i].parent_idx;
        if (p > 0 && static_cast<uint32_t>(p) < i && sides[static_cast<uint32_t>(p)] != 0) {
            sides[i] = sides[static_cast<uint32_t>(p)];
        } else {
            sides[i] = infer_direct_side(bp.segments[i]);
        }
    }
    return sides;
}

SegmentGene make_mirrored_segment(
    const SegmentGene& seg,
    int8_t mirror_parent_idx,
    int8_t src_side
) noexcept {
    SegmentGene m = seg;
    m.parent_idx = mirror_parent_idx;
    m.attach_yaw = sanitize_angle(-seg.attach_yaw);
    m.rest_yaw = canonical_zero(-seg.rest_yaw);
    m.cpg_amp_yaw = canonical_zero(-seg.cpg_amp_yaw);
    // Left (+1) is primary phase P; Right (-1) is P + mirror_phase.
    // Mirroring -1 -> +1 subtracts mirror_phase so the operation is an exact involution for all mirror_phase.
    const float phase_delta = (src_side >= 0) ? seg.cpg_mirror_phase : -seg.cpg_mirror_phase;
    m.cpg_phase = sanitize_angle(seg.cpg_phase + phase_delta);
    return m;
}

int8_t find_mirror_segment(const BodyBlueprint& bp, uint32_t seg_idx) noexcept {
    const uint32_t n = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    if (!bp.bilateral_symmetry || seg_idx == 0U || seg_idx >= n) {
        return -1;
    }
    const auto sides = compute_segment_sides(bp);
    if (sides[seg_idx] == 0) {
        return -1;
    }

    // Precompute child counts so coincident limbs with distinct subtrees disambiguate cleanly.
    std::array<uint8_t, kMaxBodySegments> child_cnt{};
    for (uint32_t k = 1; k < n; ++k) {
        const int8_t p = bp.segments[k].parent_idx;
        if (p >= 0 && static_cast<uint32_t>(p) < n) {
            ++child_cnt[static_cast<uint32_t>(p)];
        }
    }

    // Build deterministic 1-to-1 mirror mapping in topological order (parents always precede children).
    std::array<int8_t, kMaxBodySegments> mirror_of{};
    mirror_of.fill(-1);
    std::array<uint8_t, kMaxBodySegments> used{};

    for (uint32_t i = 1; i < n; ++i) {
        if (sides[i] == 0 || mirror_of[i] >= 0) {
            continue;
        }
        const int8_t pi = bp.segments[i].parent_idx;
        if (pi < 0 || static_cast<uint32_t>(pi) >= i) {
            continue;
        }
        const int8_t target_parent = (sides[static_cast<uint32_t>(pi)] == 0)
            ? pi
            : mirror_of[static_cast<uint32_t>(pi)];
        if (target_parent < 0) {
            continue;
        }

        int8_t best_j = -1;
        float best_err = 1e9f;
        for (uint32_t j = i + 1; j < n; ++j) {
            if (used[j] != 0U || sides[j] != -sides[i]) {
                continue;
            }
            if (bp.segments[j].parent_idx != target_parent) {
                continue;
            }
            if (!segments_are_mirror_pair(bp.segments[i], bp.segments[j])) {
                continue;
            }
            const float child_diff = std::abs(
                static_cast<float>(child_cnt[i]) - static_cast<float>(child_cnt[j])
            ) * 0.50f;
            const float err = mirror_pair_error(bp.segments[i], bp.segments[j], sides[i]) + child_diff;
            if (err < best_err) {
                best_err = err;
                best_j = static_cast<int8_t>(j);
            }
        }
        if (best_j >= 0) {
            mirror_of[i] = best_j;
            mirror_of[static_cast<uint32_t>(best_j)] = static_cast<int8_t>(i);
            used[i] = 1U;
            used[static_cast<uint32_t>(best_j)] = 1U;
        }
    }

    return mirror_of[seg_idx];
}

SegmentGene sanitize_segment(const SegmentGene& raw, bool is_root) noexcept {
    SegmentGene g{};
    g.parent_idx = is_root ? -1 : raw.parent_idx;
    g.type = is_root ? OrganType::Core : sanitize_organ_type(raw.type, false);
    g.param = static_cast<uint8_t>(raw.param % 3U);

    g.attach_u = is_root ? 0.0f : sanitize_clamp(raw.attach_u, kSegAttachUMin, kSegAttachUMax, 0.5f);
    g.attach_yaw = is_root ? 0.0f : sanitize_angle(raw.attach_yaw, 0.0f);
    g.attach_pitch = is_root ? 0.0f : sanitize_clamp(raw.attach_pitch, kSegAttachPitchMin, kSegAttachPitchMax, 0.0f);
    g.length = sanitize_clamp(raw.length, kSegLengthMin, kSegLengthMax, kSegRefLength);
    g.radius_x = sanitize_clamp(raw.radius_x, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);
    g.radius_y = sanitize_clamp(raw.radius_y, kSegRadiusMin, kSegRadiusMax, kSegRefRadius);

    g.rest_pitch = is_root ? 0.0f : sanitize_clamp(raw.rest_pitch, kSegRestPitchMin, kSegRestPitchMax, 0.0f);
    g.rest_yaw = is_root ? 0.0f : sanitize_clamp(raw.rest_yaw, kSegRestYawMin, kSegRestYawMax, 0.0f);
    g.cpg_amp_pitch = is_root ? 0.0f : sanitize_clamp(raw.cpg_amp_pitch, -kSegCpgAmpMax, kSegCpgAmpMax, 0.0f);
    g.cpg_amp_yaw = is_root ? 0.0f : sanitize_clamp(raw.cpg_amp_yaw, -kSegCpgAmpMax, kSegCpgAmpMax, 0.0f);
    g.cpg_freq_mult = is_root ? 1.0f : sanitize_clamp(raw.cpg_freq_mult, kSegCpgFreqMin, kSegCpgFreqMax, 1.0f);
    g.cpg_phase = is_root ? 0.0f : sanitize_angle(raw.cpg_phase, 0.0f);
    g.cpg_mirror_phase = is_root ? 0.0f : sanitize_angle(raw.cpg_mirror_phase, kPi);
    g.cpg_water_scale = is_root ? 1.0f : sanitize_clamp(raw.cpg_water_scale, kSegCpgWaterScaleMin, kSegCpgWaterScaleMax, 1.0f);
    g.gp_channel = is_root ? 0U : static_cast<uint8_t>(raw.gp_channel % 3U);
    return g;
}

BodyBlueprint sanitize_blueprint(const BodyBlueprint& raw) noexcept {
    const uint32_t raw_count = std::clamp<uint32_t>(raw.count, 1U, kMaxBodySegments);

    // 1. BFS from root 0 over raw segments: strips cycles, invalid parent indices, and disconnected islands,
    //    and brings reachable nodes into topological BFS order.
    std::array<SegmentGene, kMaxBodySegments> clean{};
    uint32_t clean_count = 0;

    std::array<int8_t, kMaxBodySegments> raw_to_clean{};
    raw_to_clean.fill(-1);
    std::array<uint32_t, kMaxBodySegments> queue{};
    uint32_t q_head = 0;
    uint32_t q_tail = 0;

    clean[0] = sanitize_segment(raw.segments[0], true);
    raw_to_clean[0] = 0;
    clean_count = 1U;
    queue[q_tail++] = 0U;

    while (q_head < q_tail && clean_count < kMaxBodySegments) {
        const uint32_t raw_parent = queue[q_head++];
        const int8_t mapped_parent = raw_to_clean[raw_parent];
        for (uint32_t j = 1; j < raw_count && clean_count < kMaxBodySegments; ++j) {
            if (raw_to_clean[j] >= 0) {
                continue;
            }
            if (raw.segments[j].parent_idx == static_cast<int8_t>(raw_parent)) {
                SegmentGene sg = sanitize_segment(raw.segments[j], false);
                sg.parent_idx = mapped_parent;
                raw_to_clean[j] = static_cast<int8_t>(clean_count);
                clean[clean_count++] = sg;
                queue[q_tail++] = j;
            }
        }
    }

    if (!raw.bilateral_symmetry) {
        BodyBlueprint out{};
        out.bilateral_symmetry = false;
        out.count = static_cast<uint8_t>(clean_count);
        for (uint32_t i = 0; i < clean_count; ++i) {
            out.segments[i] = clean[i];
        }
        return out;
    }

    // 2. Bilateral symmetry classification: snap centerline nodes cleanly onto sagittal plane,
    //    and identify lateral subtrees attached to centerline nodes.
    std::array<int8_t, kMaxBodySegments> side{};
    side.fill(0);
    for (uint32_t i = 1; i < clean_count; ++i) {
        const uint32_t p = static_cast<uint32_t>(clean[i].parent_idx);
        if (side[p] != 0) {
            side[i] = side[p];
        } else if (is_segment_on_centerline(clean[i])) {
            side[i] = 0;
            clean[i].attach_yaw = (std::cos(clean[i].attach_yaw) >= 0.0f) ? 0.0f : sanitize_angle(kPi);
            clean[i].rest_yaw = 0.0f;
        } else {
            side[i] = infer_direct_side(clean[i]);
        }
    }

    // 3. Pair existing +1 and -1 lateral roots attached to the same centerline parent using minimum-error matching
    //    so re-sanitizing an already-mirrored blueprint is strictly idempotent even with similar limbs.
    std::array<uint8_t, kMaxBodySegments> consumed_right{};
    std::array<uint32_t, kMaxBodySegments> primary_roots{};
    uint32_t primary_root_count = 0;

    for (uint32_t i = 1; i < clean_count; ++i) {
        if (side[i] != 1) {
            continue;
        }
        const int8_t p = clean[i].parent_idx;
        if (side[static_cast<uint32_t>(p)] != 0) {
            continue;
        }
        primary_roots[primary_root_count++] = i;
        // Mark the best-matching unconsumed right-side sibling as paired.
        int8_t best_j = -1;
        float best_err = 1e9f;
        for (uint32_t j = 1; j < clean_count; ++j) {
            if (consumed_right[j] != 0U || side[j] != -1) {
                continue;
            }
            if (clean[j].parent_idx == p && segments_are_mirror_pair(clean[i], clean[j])) {
                const float err = mirror_pair_error(clean[i], clean[j], +1);
                if (err < best_err) {
                    best_err = err;
                    best_j = static_cast<int8_t>(j);
                }
            }
        }
        if (best_j >= 0) {
            consumed_right[static_cast<uint32_t>(best_j)] = 1U;
        }
    }
    // Any unpaired right-side (-1) lateral subtree becomes a primary root too (unmirrored to +1, then mirrored to -1).
    for (uint32_t j = 1; j < clean_count; ++j) {
        if (side[j] == -1 && consumed_right[j] == 0U && side[static_cast<uint32_t>(clean[j].parent_idx)] == 0) {
            primary_roots[primary_root_count++] = j;
        }
    }

    // 4. Emit all centerline segments first, then symmetric (L, R) subtree pairs within kMaxBodySegments.
    std::array<SegmentGene, kMaxBodySegments> expanded{};
    uint32_t exp_count = 0;
    std::array<int8_t, kMaxBodySegments> center_map{};
    center_map.fill(-1);

    for (uint32_t i = 0; i < clean_count && exp_count < kMaxBodySegments; ++i) {
        if (side[i] != 0) {
            continue;
        }
        SegmentGene g = clean[i];
        if (i > 0U) {
            g.parent_idx = center_map[static_cast<uint32_t>(clean[i].parent_idx)];
            if (g.parent_idx < 0) {
                continue;
            }
        }
        center_map[i] = static_cast<int8_t>(exp_count);
        expanded[exp_count++] = g;
    }

    for (uint32_t r_idx = 0; r_idx < primary_root_count; ++r_idx) {
        const uint32_t root = primary_roots[r_idx];
        const int8_t mapped_c_parent = center_map[static_cast<uint32_t>(clean[root].parent_idx)];
        if (mapped_c_parent < 0) {
            continue;
        }
        const uint32_t avail_pairs = (kMaxBodySegments - exp_count) / 2U;
        if (avail_pairs == 0U) {
            break;
        }

        // Collect subtree nodes in BFS order (already topological in `clean`).
        std::array<uint32_t, kMaxBodySegments> sub_nodes{};
        uint32_t sub_count = 0;
        std::array<int8_t, kMaxBodySegments> in_sub{};
        in_sub.fill(-1);

        sub_nodes[sub_count] = root;
        in_sub[root] = static_cast<int8_t>(sub_count);
        ++sub_count;

        for (uint32_t idx = 0; idx < sub_count && sub_count < avail_pairs; ++idx) {
            const uint32_t cur = sub_nodes[idx];
            for (uint32_t c = cur + 1; c < clean_count && sub_count < avail_pairs; ++c) {
                if (clean[c].parent_idx == static_cast<int8_t>(cur) && in_sub[c] < 0) {
                    in_sub[c] = static_cast<int8_t>(sub_count);
                    sub_nodes[sub_count++] = c;
                }
            }
        }

        const bool src_is_right = (side[root] == -1);
        std::array<int8_t, kMaxBodySegments> left_idx{};
        std::array<int8_t, kMaxBodySegments> right_idx{};

        for (uint32_t s = 0; s < sub_count; ++s) {
            const uint32_t orig = sub_nodes[s];
            const int8_t lp = (s == 0U)
                ? mapped_c_parent
                : left_idx[static_cast<uint32_t>(in_sub[static_cast<uint32_t>(clean[orig].parent_idx)])];
            const int8_t rp = (s == 0U)
                ? mapped_c_parent
                : right_idx[static_cast<uint32_t>(in_sub[static_cast<uint32_t>(clean[orig].parent_idx)])];

            SegmentGene left_seg = src_is_right
                ? make_mirrored_segment(clean[orig], lp, -1)
                : clean[orig];
            left_seg.parent_idx = lp;

            const SegmentGene right_seg = make_mirrored_segment(left_seg, rp, +1);

            left_idx[s] = static_cast<int8_t>(exp_count);
            expanded[exp_count++] = left_seg;

            right_idx[s] = static_cast<int8_t>(exp_count);
            expanded[exp_count++] = right_seg;
        }
    }

    // 5. Final canonical BFS pass from root 0 so topological growth order is guaranteed.
    BodyBlueprint out{};
    out.bilateral_symmetry = true;
    out.count = 0;

    std::array<int8_t, kMaxBodySegments> exp_to_out{};
    exp_to_out.fill(-1);
    q_head = 0;
    q_tail = 0;

    out.segments[0] = expanded[0];
    exp_to_out[0] = 0;
    out.count = 1U;
    queue[q_tail++] = 0U;

    while (q_head < q_tail && out.count < kMaxBodySegments) {
        const uint32_t cur = queue[q_head++];
        const int8_t out_parent = exp_to_out[cur];
        for (uint32_t j = 1; j < exp_count && out.count < kMaxBodySegments; ++j) {
            if (exp_to_out[j] < 0 && expanded[j].parent_idx == static_cast<int8_t>(cur)) {
                SegmentGene g = expanded[j];
                g.parent_idx = out_parent;
                exp_to_out[j] = static_cast<int8_t>(out.count);
                out.segments[out.count++] = g;
                queue[q_tail++] = j;
            }
        }
    }

    if (out.count == 0U) {
        out.segments[0] = sanitize_segment(SegmentGene{}, true);
        out.count = 1U;
    }
    return out;
}

PhysiologyTraits sanitize_traits(const PhysiologyTraits& raw) noexcept {
    PhysiologyTraits t{};
    t.diet = sanitize_clamp(raw.diet, 0.0f, 1.0f, 0.0f);
    t.toxin_resistance = sanitize_clamp(raw.toxin_resistance, 0.0f, 1.0f, 0.1f);
    t.temp_preference = sanitize_clamp(raw.temp_preference, -30.0f, 70.0f, 20.0f);
    t.aquatic_terrestrial = sanitize_clamp(raw.aquatic_terrestrial, 0.0f, 1.0f, 0.5f);
    t.buoyancy_bias = sanitize_clamp(raw.buoyancy_bias, -1.0f, 1.0f, 0.0f);
    t.base_r = sanitize_clamp(raw.base_r, 0.0f, 1.0f, 0.3f);
    t.base_g = sanitize_clamp(raw.base_g, 0.0f, 1.0f, 0.8f);
    t.base_b = sanitize_clamp(raw.base_b, 0.0f, 1.0f, 0.4f);
    t.growth_energy_ratio = sanitize_clamp(raw.growth_energy_ratio, 0.15f, 0.98f, 0.55f);
    t.spore_energy_ratio = sanitize_clamp(raw.spore_energy_ratio, 0.25f, 0.98f, 0.68f);
    t.repro_energy_ratio = sanitize_clamp(raw.repro_energy_ratio, 0.35f, 0.98f, 0.70f);
    t.offspring_energy_share = sanitize_clamp(raw.offspring_energy_share, 0.20f, 0.65f, 0.42f);
    t.mating_preference = sanitize_clamp(raw.mating_preference, 0.0f, 1.0f, 0.50f);
    t.mutation_rate = sanitize_clamp(raw.mutation_rate, 0.005f, 0.45f, 0.08f);
    t.sociability = sanitize_clamp(raw.sociability, 0.0f, 1.0f, 0.35f);
    t.dominance_drive = sanitize_clamp(raw.dominance_drive, 0.0f, 1.0f, 0.35f);
    t.parental_care = sanitize_clamp(raw.parental_care, 0.0f, 1.0f, 0.30f);
    t.pack_coordination = sanitize_clamp(raw.pack_coordination, 0.0f, 1.0f, 0.30f);
    t.sexual_dimorphism = sanitize_clamp(raw.sexual_dimorphism, 0.0f, 1.0f, 0.35f);
    t.pattern_type = static_cast<uint8_t>(raw.pattern_type % kSkinPatternTypeCount);
    t.pattern_scale = sanitize_clamp(raw.pattern_scale, 0.15f, 1.0f, 0.50f);
    t.pattern_contrast = sanitize_clamp(raw.pattern_contrast, 0.0f, 1.0f, 0.35f);
    t.oviparity = sanitize_clamp(raw.oviparity, 0.0f, 1.0f, 0.25f);
    t.mate_pref_ornament = sanitize_clamp(raw.mate_pref_ornament, 0.0f, 1.0f, 0.35f);
    t.mate_pref_song = sanitize_clamp(raw.mate_pref_song, 0.0f, 1.0f, 0.35f);
    t.mate_pref_dominance = sanitize_clamp(raw.mate_pref_dominance, 0.0f, 1.0f, 0.30f);
    t.mate_selectivity = sanitize_clamp(raw.mate_selectivity, 0.0f, 1.0f, 0.08f);
    return t;
}

// ============================================================================
// BodyState Initialization, Mass/Inertia/Fin Physics & Forward Kinematics
// ============================================================================

void init_body_state(
    BodyState& body,
    const BodyBlueprint& bp,
    uint32_t initial_grown_segments,
    float drag_scale
) noexcept {
    body = BodyState{};

    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    const uint32_t to_grow = (initial_grown_segments == 0U)
        ? bp_count
        : std::clamp<uint32_t>(initial_grown_segments, 1U, bp_count);

    body.grown_mask = 0U;
    for (uint32_t k = 0; k < to_grow; ++k) {
        body.grown_mask |= (1U << k);
        body.segment_hp[k] = segment_max_hp(bp.segments[k]);
    }

    (void)recompute_body_physics(body, bp, drag_scale);
}

Vec3 recompute_body_physics(
    BodyState& body,
    const BodyBlueprint& bp,
    float drag_scale
) noexcept {
    const Vec3 old_com = body.com;
    const float safe_drag_scale = (std::isfinite(drag_scale) && drag_scale >= 0.0f) ? drag_scale : 1.0f;
    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);

    const uint32_t valid_bits = (bp_count >= 32U) ? 0xFFFFFFFFU : ((1U << bp_count) - 1U);
    body.grown_mask &= valid_bits;

    body.type_counts.fill(0U);
    body.segment_side = compute_segment_sides(bp);

    std::array<Vec3, kMaxBodySegments> raw_joint{};
    std::array<Vec3, kMaxBodySegments> raw_tip{};
    std::array<Quat, kMaxBodySegments> local_orient{};
    for (uint32_t k = 0; k < kMaxBodySegments; ++k) {
        local_orient[k] = Quat::identity();
    }

    float sum_mass = 0.0f;
    Vec3 sum_mpos{};
    float sum_drag = 0.0f;
    float sum_fin = 0.0f;
    float sum_wing = 0.0f;
    float sum_max_e = 0.0f;
    float sum_max_hp = 0.0f;
    float sum_hp = 0.0f;
    float sum_upkeep = 0.0f;
    float sum_bio = 0.0f;
    uint8_t grown_cnt = 0;
    uint32_t connected_mask = 0U;

    for (uint32_t k = 0; k < bp_count; ++k) {
        if ((body.grown_mask & (1U << k)) == 0U) {
            body.segment_hp[k] = 0.0f;
            body.poses[k] = SegmentPose{};
            continue;
        }
        const SegmentGene& seg = bp.segments[k];
        if (k == 0U) {
            const float half_l = 0.5f * seg.length;
            raw_joint[k] = {-half_l, 0.0f, 0.0f};
            raw_tip[k] = {half_l, 0.0f, 0.0f};
            local_orient[k] = Quat::identity();
            connected_mask |= 1U;
        } else {
            if (seg.parent_idx < 0 || static_cast<uint32_t>(seg.parent_idx) >= k ||
                (connected_mask & (1U << static_cast<uint32_t>(seg.parent_idx))) == 0U) {
                // Disconnected segment awaiting prune_disconnected_segments: never teleport to Core.
                body.poses[k] = SegmentPose{};
                continue;
            }
            const uint32_t p = static_cast<uint32_t>(seg.parent_idx);
            raw_joint[k] = raw_joint[p] + (raw_tip[p] - raw_joint[p]) * seg.attach_u;
            const Quat q_attach = Quat::from_euler_yxz(seg.attach_yaw, seg.attach_pitch, 0.0f);
            const Quat q_rest = Quat::from_euler_yxz(seg.rest_yaw, seg.rest_pitch, 0.0f);
            local_orient[k] = (local_orient[p] * q_attach * q_rest).normalized();
            raw_tip[k] = raw_joint[k] + local_orient[k].forward() * seg.length;
            connected_mask |= (1U << k);
        }

        const Vec3 mid = (raw_joint[k] + raw_tip[k]) * 0.5f;
        const float m_k = segment_mass(seg);
        const float max_hp_k = segment_max_hp(seg);

        sum_mass += m_k;
        sum_mpos += mid * m_k;
        sum_drag += segment_drag(seg);
        sum_fin += segment_fin_area(seg);
        sum_wing += segment_wing_area(seg);
        sum_max_e += segment_energy_capacity(seg);
        sum_max_hp += max_hp_k;
        body.segment_hp[k] = std::clamp(body.segment_hp[k], 0.0f, max_hp_k);
        sum_hp += body.segment_hp[k];
        sum_upkeep += segment_basal_upkeep(seg);
        sum_bio += segment_biomass_cost(seg);

        const uint8_t t_idx = static_cast<uint8_t>(seg.type);
        if (t_idx < kOrganTypeCount) {
            ++body.type_counts[t_idx];
        }
        ++grown_cnt;
    }

    if (grown_cnt == 0U || sum_mass <= 1e-6f) {
        body.grown_count = 0U;
        body.com = {};
        body.bounding_radius = kSegRefRadius;
        body.total_mass = 1.0f;
        body.inertia_diag = {8.0f, 8.0f, 8.0f};
        body.total_inertia = 8.0f;
        body.total_fin_area = 0.0f;
        body.total_wing_area = 0.0f;
        body.total_drag = safe_drag_scale;
        body.total_max_energy = 1.0f;
        body.total_max_hp = 1.0f;
        body.total_hp = 0.0f;
        body.total_upkeep = 0.0f;
        body.living_biomass = 0.0f;
        body.max_biomass = 1.0f;
        return {};
    }

    const Vec3 new_com = sum_mpos / sum_mass;

    float ix = 0.0f;
    float iy = 0.0f;
    float iz = 0.0f;
    float max_bound_r = kSegRefRadius;

    for (uint32_t k = 0; k < bp_count; ++k) {
        if ((connected_mask & (1U << k)) == 0U) {
            continue;
        }
        const SegmentGene& seg = bp.segments[k];
        const Vec3 lj = raw_joint[k] - new_com;
        const Vec3 lt = raw_tip[k] - new_com;
        const Vec3 lm = (lj + lt) * 0.5f;

        body.poses[k].local_joint = lj;
        body.poses[k].local_tip = lt;
        body.poses[k].local_orient = local_orient[k];

        // Exact rotated solid-ellipsoid principal moments + parallel axis theorem in body frame.
        const float m_k = segment_mass(seg);
        const float a = 0.5f * seg.length;
        const float b = seg.radius_x;
        const float c = seg.radius_y;
        const float ix_local = 0.2f * m_k * (b * b + c * c);
        const float iy_local = 0.2f * m_k * (a * a + c * c);
        const float iz_local = 0.2f * m_k * (a * a + b * b);
        const Mat3 rot = Mat3::from_quat(local_orient[k]);
        const float ix_rot = rot.cx.x * rot.cx.x * ix_local + rot.cy.x * rot.cy.x * iy_local + rot.cz.x * rot.cz.x * iz_local;
        const float iy_rot = rot.cx.y * rot.cx.y * ix_local + rot.cy.y * rot.cy.y * iy_local + rot.cz.y * rot.cz.y * iz_local;
        const float iz_rot = rot.cx.z * rot.cx.z * ix_local + rot.cy.z * rot.cy.z * iy_local + rot.cz.z * rot.cz.z * iz_local;
        ix += ix_rot + m_k * (lm.y * lm.y + lm.z * lm.z);
        iy += iy_rot + m_k * (lm.x * lm.x + lm.z * lm.z);
        iz += iz_rot + m_k * (lm.x * lm.x + lm.y * lm.y);

        const float seg_rad = segment_bounding_radius(seg);
        const float reach_j = lj.length() + seg_rad;
        const float reach_t = lt.length() + seg_rad;
        max_bound_r = std::max({max_bound_r, reach_j, reach_t});
    }

    body.grown_count = grown_cnt;
    body.com = new_com;
    body.bounding_radius = std::max(max_bound_r, 0.5f);
    body.total_mass = sum_mass;
    body.inertia_diag = {
        std::max(ix, 0.5f),
        std::max(iy, 0.5f),
        std::max(iz, 0.5f),
    };
    body.total_inertia = body.inertia_diag.z;
    body.total_fin_area = sum_fin;
    body.total_wing_area = sum_wing;
    body.total_drag = safe_drag_scale * 4.0f * (sum_drag / sum_mass);
    body.total_max_energy = std::max(sum_max_e, 1.0f);
    body.total_max_hp = std::max(sum_max_hp, 1.0f);
    body.total_hp = sum_hp;
    body.total_upkeep = sum_upkeep;
    body.living_biomass = sum_bio;
    body.max_biomass = sum_bio + 1.2f +
        0.9f * static_cast<float>(body.type_counts[static_cast<uint8_t>(OrganType::Fat)]);

    return new_com - old_com;
}

void evaluate_segment_poses(
    BodyState& body,
    const BodyBlueprint& bp,
    Vec3 root_pos,
    Quat root_orient,
    float gait_phase,
    float gait_drive,
    float turn,
    float pitch_jump,
    float limb_action,
    float water_blend,
    float dt,
    SegmentWorldWorkspace* out_world,
    bool prev_world_valid
) noexcept {
    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    const Vec3 safe_root_pos{
        std::isfinite(root_pos.x) ? root_pos.x : 0.0f,
        std::isfinite(root_pos.y) ? root_pos.y : 0.0f,
        std::isfinite(root_pos.z) ? root_pos.z : 0.0f,
    };
    const Quat q_root = root_orient.normalized();
    const float safe_phase = std::isfinite(gait_phase) ? gait_phase : 0.0f;
    const float drive = std::isfinite(gait_drive) ? std::clamp(gait_drive, -1.0f, 1.0f) : 0.0f;
    const float turn_cmd = std::isfinite(turn) ? std::clamp(turn, -1.0f, 1.0f) : 0.0f;
    const float pj_cmd = std::isfinite(pitch_jump) ? std::clamp(pitch_jump, -1.0f, 1.0f) : 0.0f;
    const float la_cmd = std::isfinite(limb_action) ? std::clamp(limb_action, -1.0f, 1.0f) : 0.0f;
    const float wb = std::isfinite(water_blend) ? std::clamp(water_blend, 0.0f, 1.0f) : 0.0f;
    const bool compute_vel = (out_world != nullptr) && prev_world_valid && std::isfinite(dt) && dt > 1e-6f;
    const float inv_dt = compute_vel ? (1.0f / dt) : 0.0f;

    std::array<Vec3, kMaxBodySegments> raw_joint{};
    std::array<Vec3, kMaxBodySegments> raw_tip{};
    std::array<Quat, kMaxBodySegments> local_orient{};
    for (uint32_t k = 0; k < bp_count; ++k) {
        local_orient[k] = Quat::identity();
    }

    uint32_t connected_mask = 0U;

    for (uint32_t k = 0; k < bp_count; ++k) {
        if (!body.is_segment_grown(k)) {
            body.poses[k] = SegmentPose{};
            if (out_world != nullptr) {
                (*out_world)[k] = SegmentWorldPose{};
            }
            continue;
        }

        const SegmentGene& seg = bp.segments[k];
        const Vec3 prev_tip = (out_world != nullptr) ? (*out_world)[k].tip_pos : Vec3{};
        const bool seg_had_prev_pose = compute_vel &&
            ((*out_world)[k].tip_pos - (*out_world)[k].joint_pos).length_sq() > 1e-8f;

        float active_pitch = 0.0f;
        float active_yaw = 0.0f;

        if (k == 0U) {
            const float half_l = 0.5f * seg.length;
            raw_joint[k] = {-half_l, 0.0f, 0.0f};
            raw_tip[k] = {half_l, 0.0f, 0.0f};
            local_orient[k] = Quat::identity();
            connected_mask |= 1U;
        } else {
            if (seg.parent_idx < 0 || static_cast<uint32_t>(seg.parent_idx) >= k ||
                (connected_mask & (1U << static_cast<uint32_t>(seg.parent_idx))) == 0U) {
                body.poses[k] = SegmentPose{};
                if (out_world != nullptr) {
                    (*out_world)[k] = SegmentWorldPose{};
                }
                continue;
            }
            const uint32_t p = static_cast<uint32_t>(seg.parent_idx);
            raw_joint[k] = raw_joint[p] + (raw_tip[p] - raw_joint[p]) * seg.attach_u;

            const int8_t side = body.segment_side[k];
            const float env_scale = 1.0f + wb * (seg.cpg_water_scale - 1.0f);

            float seg_drive = drive;
            float rudder_yaw = 0.0f;
            if (side > 0) {
                seg_drive = std::clamp(drive - 0.85f * turn_cmd, -1.0f, 1.0f);
            } else if (side < 0) {
                seg_drive = std::clamp(drive + 0.85f * turn_cmd, -1.0f, 1.0f);
            } else if (std::cos(seg.attach_yaw) < -0.5f) {
                rudder_yaw = 0.35f * turn_cmd;
            }

            const float theta = safe_phase * seg.cpg_freq_mult + seg.cpg_phase;
            const float drive_amp = seg_drive * env_scale;
            const float lift_base = (side != 0)
                ? std::min(1.0f, std::max(std::abs(drive), 0.70f * std::abs(turn_cmd)))
                : std::abs(drive);
            const float lift_amp = lift_base * env_scale;
            const float yaw_osc = -seg.cpg_amp_yaw * std::sin(theta) * drive_amp;
            const float pitch_osc = seg.cpg_amp_pitch * std::cos(theta) * lift_amp;

            float gp_pitch = 0.0f;
            float gp_yaw = 0.0f;
            if (seg.gp_channel == 1U) {
                gp_pitch = 0.65f * pj_cmd;
            } else if (seg.gp_channel == 2U) {
                gp_pitch = 0.55f * la_cmd;
                if (side > 0) {
                    gp_yaw = -0.45f * la_cmd;
                } else if (side < 0) {
                    gp_yaw = 0.45f * la_cmd;
                }
            }

            active_pitch = std::clamp(seg.rest_pitch + pitch_osc + gp_pitch, -1.45f, 1.45f);
            active_yaw = std::clamp(seg.rest_yaw + yaw_osc + gp_yaw + rudder_yaw, -1.80f, 1.80f);

            const Quat q_attach = Quat::from_euler_yxz(seg.attach_yaw, seg.attach_pitch, 0.0f);
            const Quat q_joint = Quat::from_euler_yxz(active_yaw, active_pitch, 0.0f);
            local_orient[k] = (local_orient[p] * q_attach * q_joint).normalized();
            raw_tip[k] = raw_joint[k] + local_orient[k].forward() * seg.length;
            connected_mask |= (1U << k);
        }

        SegmentPose& pose = body.poses[k];
        pose.local_joint = raw_joint[k] - body.com;
        pose.local_tip = raw_tip[k] - body.com;
        pose.local_orient = local_orient[k];

        if (out_world != nullptr) {
            SegmentWorldPose& wp = (*out_world)[k];
            wp.joint_pos = safe_root_pos + q_root.rotate_vec(pose.local_joint);
            wp.tip_pos = safe_root_pos + q_root.rotate_vec(pose.local_tip);
            wp.world_orient = (q_root * local_orient[k]).normalized();
            wp.joint_pitch = active_pitch;
            wp.joint_yaw = active_yaw;
            wp.tip_vel = seg_had_prev_pose ? ((wp.tip_pos - prev_tip) * inv_dt) : Vec3{};
        }
    }

    for (uint32_t k = bp_count; k < kMaxBodySegments; ++k) {
        body.poses[k] = SegmentPose{};
        if (out_world != nullptr) {
            (*out_world)[k] = SegmentWorldPose{};
        }
    }
}

void evaluate_segment_sweep_poses(
    BodyState& body,
    const BodyBlueprint& bp,
    Vec3 root_pos,
    Quat root_orient,
    float old_phase,
    float new_phase,
    float gait_drive,
    float turn,
    float pitch_jump,
    float limb_action,
    float water_blend,
    float dt,
    SegmentWorldWorkspace& out_world
) noexcept {
    // Fast path: when phase did not advance (dormant, spore, or zero drive/turn), a single FK pass
    // produces exactposes and zero sweep tip_vel in half the work!
    if (std::abs(new_phase - old_phase) <= 1e-7f || !(std::isfinite(dt) && dt > 1e-6f)) {
        evaluate_segment_poses(
            body, bp, root_pos, root_orient,
            new_phase, gait_drive, turn, pitch_jump, limb_action, water_blend,
            0.0f, &out_world, false
        );
        return;
    }
    evaluate_segment_poses(
        body, bp, root_pos, root_orient,
        old_phase, gait_drive, turn, pitch_jump, limb_action, water_blend,
        0.0f, &out_world, false
    );
    evaluate_segment_poses(
        body, bp, root_pos, root_orient,
        new_phase, gait_drive, turn, pitch_jump, limb_action, water_blend,
        dt, &out_world, true
    );
}

uint32_t find_next_growth_segment(
    const BodyState& body,
    const BodyBlueprint& bp
) noexcept {
    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    const uint32_t valid_bits = (bp_count >= 32U) ? 0xFFFFFFFFU : ((1U << bp_count) - 1U);
    if ((body.grown_mask & valid_bits) == valid_bits) {
        return kMaxBodySegments;
    }
    for (uint32_t k = 1; k < bp_count; ++k) {
        if ((body.grown_mask & (1U << k)) != 0U) {
            continue;
        }
        const int8_t p = bp.segments[k].parent_idx;
        if (p >= 0 && static_cast<uint32_t>(p) < bp_count &&
            (body.grown_mask & (1U << static_cast<uint32_t>(p))) != 0U) {
            return k;
        }
    }
    return kMaxBodySegments;
}

uint32_t prune_disconnected_segments(
    BodyState& body,
    const BodyBlueprint& bp,
    float& out_biomass
) noexcept {
    out_biomass = 0.0f;
    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    if ((body.grown_mask & 1U) == 0U) {
        return 0U;
    }

    uint32_t reachable_mask = 1U;
    std::array<uint32_t, kMaxBodySegments> queue{};
    uint32_t q_head = 0;
    uint32_t q_tail = 0;
    queue[q_tail++] = 0U;

    while (q_head < q_tail) {
        const uint32_t cur = queue[q_head++];
        for (uint32_t j = 1; j < bp_count; ++j) {
            const uint32_t bit = 1U << j;
            if ((body.grown_mask & bit) != 0U &&
                (reachable_mask & bit) == 0U &&
                bp.segments[j].parent_idx == static_cast<int8_t>(cur)) {
                reachable_mask |= bit;
                queue[q_tail++] = j;
            }
        }
    }

    const uint32_t disconnected_mask = body.grown_mask & ~reachable_mask;
    if (disconnected_mask == 0U) {
        return 0U;
    }

    uint32_t pruned = 0;
    uint8_t alive_cnt = 0;
    for (uint32_t k = 0; k < bp_count; ++k) {
        const uint32_t bit = 1U << k;
        if ((disconnected_mask & bit) != 0U) {
            out_biomass += segment_biomass_cost(bp.segments[k]);
            body.segment_hp[k] = 0.0f;
            body.poses[k] = SegmentPose{};
            ++pruned;
        } else if ((reachable_mask & bit) != 0U) {
            ++alive_cnt;
        }
    }
    body.grown_mask = reachable_mask;
    body.grown_count = alive_cnt;
    return pruned;
}

// ============================================================================
// 8 Multi-Habitat 3D Primordial Archetypes + Aquatic-Origin Seed
// ============================================================================

// 1. Aquatic Grazer: streamlined fish with pectoral fins, undulating caudal tail, eyes, mouth, pheromone gland, fat.
BodyBlueprint make_aquatic_grazer_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 5.4f, 2.0f, 1.7f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, -0.08f, 2.6f, 1.3f, 1.1f);
    // Bilateral Eyes on anterior sides
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.85f, 0.48f, 0.18f, 1.8f, 0.75f, 0.75f);
    // Bilateral flat pectoral fins (radius_x >> radius_y => high fin flatness)
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.62f, 1.35f, -0.15f, 4.6f, 1.9f, 0.45f,
        -0.10f, 0.15f, 0.25f, 0.55f, 1.1f, 0.0f, 0.0f, 1.35f, 1U
    );
    // Undulating caudal swimming tail (centerline posterior)
    const int8_t tail_base = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.0f, kPi, 0.0f, 4.8f, 0.55f, 2.1f,
        0.0f, 0.0f, 0.0f, 0.65f, 1.4f, 0.0f, 0.0f, 1.50f, 0U
    );
    raw.segments[n++] = make_seg(
        tail_base, OrganType::Fat, 1.0f, 0.0f, 0.0f, 3.6f, 0.45f, 2.3f,
        0.0f, 0.0f, 0.0f, 0.50f, 1.4f, 0.7f, 0.0f, 1.50f, 0U
    );
    // Dorsal food-trail PheromoneGland (channel 0), lateral-line Ear & escape Ink BioLauncher (param=1)
    raw.segments[n++] = make_seg(0, OrganType::PheromoneGland, 0.40f, 0.0f, 0.95f, 2.4f, 0.50f, 1.4f, 0, 0, 0, 0, 1, 0, kPi, 1, 0, 0);
    raw.segments[n++] = make_seg(0, OrganType::Ear, 0.65f, 1.10f, 0.22f, 1.6f, 0.45f, 0.80f);
    raw.segments[n++] = make_seg(0, OrganType::BioLauncher, 0.12f, kPi, -0.35f, 2.4f, 0.80f, 0.80f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_aquatic_grazer_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.05f;
    t.toxin_resistance = 0.12f;
    t.temp_preference = 18.0f;
    t.aquatic_terrestrial = 0.05f;
    t.buoyancy_bias = 0.05f;
    t.base_r = 0.25f;
    t.base_g = 0.78f;
    t.base_b = 0.72f;
    t.sociability = 0.82f;
    t.dominance_drive = 0.25f;
    t.parental_care = 0.40f;
    t.pack_coordination = 0.20f;
    t.sexual_dimorphism = 0.45f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::Countershaded);
    t.pattern_scale = 0.45f;
    t.pattern_contrast = 0.48f;
    t.oviparity = 0.25f;
    return sanitize_traits(t);
}

// 2. Aquatic Hunter: sleek predatory swimmer with front spike, bilateral jaws/eyes, muscular tail fin & venom spine.
BodyBlueprint make_aquatic_hunter_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 6.2f, 2.1f, 1.8f);
    raw.segments[n++] = make_seg(0, OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.2f, 0.95f, 0.85f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 2U);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 0.92f, 0.35f, -0.10f, 2.8f, 1.0f, 0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 2U);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.84f, 0.52f, 0.25f, 1.9f, 0.75f, 0.75f);
    // Hydrofoil pectoral fins (gp_channel = 1 for dive/climb pitch)
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.55f, 1.38f, -0.10f, 5.4f, 2.1f, 0.45f,
        0.0f, 0.20f, 0.20f, 0.50f, 1.3f, 0.0f, 0.0f, 1.45f, 1U
    );
    // Dorsal Venom spine & lateral-line Ears
    raw.segments[n++] = make_seg(0, OrganType::Venom, 0.48f, 0.0f, 1.05f, 3.2f, 0.55f, 1.35f);
    raw.segments[n++] = make_seg(0, OrganType::Ear, 0.72f, 0.95f, 0.18f, 1.7f, 0.45f, 0.82f);
    // Powerful 2-segment caudal propulsion tail
    const int8_t tail1 = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.0f, kPi, 0.0f, 5.5f, 0.65f, 2.2f,
        0.0f, 0.0f, 0.0f, 0.75f, 1.6f, 0.0f, 0.0f, 1.60f, 0U
    );
    raw.segments[n++] = make_seg(
        tail1, OrganType::Muscle, 1.0f, 0.0f, 0.0f, 4.4f, 0.45f, 2.6f,
        0.0f, 0.0f, 0.0f, 0.65f, 1.6f, 0.85f, 0.0f, 1.65f, 0U
    );
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_aquatic_hunter_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.95f;
    t.toxin_resistance = 0.42f;
    t.temp_preference = 19.0f;
    t.aquatic_terrestrial = 0.05f;
    t.buoyancy_bias = 0.0f;
    t.base_r = 0.85f;
    t.base_g = 0.22f;
    t.base_b = 0.28f;
    t.sociability = 0.65f;
    t.dominance_drive = 0.70f;
    t.parental_care = 0.50f;
    t.pack_coordination = 0.72f;
    t.sexual_dimorphism = 0.65f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::Countershaded);
    t.pattern_scale = 0.50f;
    t.pattern_contrast = 0.55f;
    t.oviparity = 0.62f;
    return sanitize_traits(t);
}

// 3. Kelp Autotroph: buoyant sunlit marine autotroph with rising Photosynthesizer stalk/fronds, SporeSac, Grip holdfast, Fat.
BodyBlueprint make_kelp_autotroph_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 4.5f, 1.8f, 1.8f);
    // Primary rising Photosynthesizer stalk at index 1 so 2-segment juveniles photosynthesize immediately!
    const int8_t stalk = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Photosynthesizer, 0.70f, 0.0f, 1.15f, 5.2f, 2.2f, 0.50f,
        0.0f, 0.0f, 0.12f, 0.15f, 0.5f, 0.0f, 0.0f, 1.2f
    );
    // SporeSac & Eye & Ventral Grip holdfast
    raw.segments[n++] = make_seg(0, OrganType::SporeSac, 0.15f, kPi, 0.35f, 2.8f, 1.4f, 1.4f);
    raw.segments[n++] = make_seg(0, OrganType::Grip, 0.30f, 0.0f, -1.25f, 3.6f, 1.1f, 1.1f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 1.0f, 0.0f, 0.35f, 1.8f, 0.8f, 0.8f);
    // Broad bilateral Photosynthesizer fronds + Fat buoyancy bladder
    raw.segments[n++] = make_seg(
        stalk, OrganType::Photosynthesizer, 0.60f, 1.20f, 0.25f, 5.5f, 2.6f, 0.40f,
        0.15f, 0.0f, 0.18f, 0.20f, 0.5f, 0.4f, kPi, 1.3f
    );
    raw.segments[n++] = make_seg(
        stalk, OrganType::Fat, 1.0f, 0.0f, 0.25f, 3.4f, 1.5f, 1.5f
    );
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_kelp_autotroph_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.0f;
    t.toxin_resistance = 0.15f;
    t.temp_preference = 20.0f;
    t.aquatic_terrestrial = 0.15f;
    t.buoyancy_bias = 0.35f;
    t.base_r = 0.18f;
    t.base_g = 0.84f;
    t.base_b = 0.34f;
    t.sociability = 0.10f;
    t.dominance_drive = 0.05f;
    t.parental_care = 0.10f;
    t.pack_coordination = 0.05f;
    t.sexual_dimorphism = 0.05f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::CamoSpots);
    t.pattern_scale = 0.45f;
    t.pattern_contrast = 0.35f;
    t.oviparity = 0.10f;
    return sanitize_traits(t);
}

// 4. Amphibious Crawler: salamander/mudskipper with 4 articulated paddle-legs & swimming tail.
BodyBlueprint make_amphibious_crawler_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 6.4f, 2.0f, 1.5f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, -0.10f, 2.8f, 1.3f, 1.0f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.88f, 0.45f, 0.32f, 1.8f, 0.75f, 0.75f);
    // Fore paddle-leg (2-segment articulated chain, anti-phase trot)
    const int8_t fore_u = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.76f, 1.40f, -0.35f, 3.8f, 1.25f, 0.85f,
        -0.25f, 0.0f, 0.35f, 0.48f, 1.2f, 0.0f, kPi, 1.20f, 0U
    );
    raw.segments[n++] = make_seg(
        fore_u, OrganType::Muscle, 1.0f, 0.0f, -0.55f, 3.6f, 1.45f, 0.65f,
        -0.30f, 0.0f, 0.30f, 0.32f, 1.2f, 0.55f, kPi, 1.25f, 0U
    );
    // Hind paddle-leg (diagonal phase offset pi from fore leg)
    const int8_t hind_u = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.22f, 1.50f, -0.35f, 4.0f, 1.30f, 0.85f,
        -0.25f, 0.0f, 0.35f, 0.48f, 1.2f, kPi, kPi, 1.20f, 1U
    );
    raw.segments[n++] = make_seg(
        hind_u, OrganType::Muscle, 1.0f, 0.0f, -0.55f, 3.8f, 1.50f, 0.65f,
        -0.30f, 0.0f, 0.30f, 0.32f, 1.2f, wrap_angle(kPi + 0.55f), kPi, 1.25f, 0U
    );
    // Swimming tail + Fat reserve
    const int8_t tail = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.0f, kPi, -0.05f, 5.2f, 0.70f, 1.85f,
        0.0f, 0.0f, 0.0f, 0.60f, 1.2f, 0.3f, 0.0f, 1.45f, 0U
    );
    raw.segments[n++] = make_seg(tail, OrganType::Fat, 1.0f, 0.0f, 0.0f, 3.4f, 0.55f, 1.6f, 0.0f, 0.0f, 0.0f, 0.45f, 1.2f, 0.9f, 0.0f, 1.45f);
    raw.segments[n++] = make_seg(0, OrganType::VocalSac, 0.82f, 0.0f, -0.45f, 2.0f, 0.95f, 0.85f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_amphibious_crawler_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.35f;
    t.toxin_resistance = 0.22f;
    t.temp_preference = 21.0f;
    t.aquatic_terrestrial = 0.50f;
    t.buoyancy_bias = -0.10f;
    t.base_r = 0.32f;
    t.base_g = 0.68f;
    t.base_b = 0.42f;
    t.sociability = 0.50f;
    t.dominance_drive = 0.35f;
    t.parental_care = 0.70f;
    t.pack_coordination = 0.25f;
    t.sexual_dimorphism = 0.50f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::CamoSpots);
    t.pattern_scale = 0.58f;
    t.pattern_contrast = 0.55f;
    t.oviparity = 0.85f;
    return sanitize_traits(t);
}

// 5. Coastal Parasite: agile clinging amphibious leech-tick with anterior Grip, Mouth, Venom, Eyes & darting fin-legs.
BodyBlueprint make_coastal_parasite_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 4.4f, 1.6f, 1.3f);
    raw.segments[n++] = make_seg(0, OrganType::Grip, 1.0f, 0.0f, 0.0f, 3.0f, 1.1f, 0.95f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 2U);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 0.90f, 0.0f, -0.35f, 2.4f, 0.95f, 0.85f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.82f, 0.50f, 0.25f, 1.6f, 0.65f, 0.65f);
    raw.segments[n++] = make_seg(0, OrganType::Venom, 0.60f, 0.95f, 0.15f, 2.6f, 0.70f, 0.70f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, kPi, 1.0f, 2U);
    // Agile swimming/crawling fin-legs
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.45f, 1.45f, -0.25f, 4.0f, 1.4f, 0.55f,
        -0.15f, 0.0f, 0.30f, 0.58f, 1.6f, 0.0f, kPi, 1.35f, 0U
    );
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.0f, kPi, 0.0f, 4.2f, 0.55f, 1.55f,
        0.0f, 0.0f, 0.0f, 0.70f, 1.8f, 0.0f, 0.0f, 1.50f, 0U
    );
    // Anterior silk/web snare BioLauncher (param=0)
    raw.segments[n++] = make_seg(0, OrganType::BioLauncher, 0.95f, 0.0f, 0.32f, 2.2f, 0.72f, 0.72f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_coastal_parasite_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.85f;
    t.toxin_resistance = 0.50f;
    t.temp_preference = 22.0f;
    t.aquatic_terrestrial = 0.45f;
    t.buoyancy_bias = -0.05f;
    t.base_r = 0.72f;
    t.base_g = 0.24f;
    t.base_b = 0.76f;
    t.sociability = 0.15f;
    t.dominance_drive = 0.15f;
    t.parental_care = 0.10f;
    t.pack_coordination = 0.15f;
    t.sexual_dimorphism = 0.20f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::WarningStripes);
    t.pattern_scale = 0.65f;
    t.pattern_contrast = 0.70f;
    t.oviparity = 0.20f;
    return sanitize_traits(t);
}

// 6. Quadruped Meadow Grazer: 4 cylindrical 2-segment legs (diagonal trot gait), grazing neck+Mouth, Eyes, Fat, PheromoneGland.
BodyBlueprint make_quadruped_grazer_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 7.2f, 2.3f, 2.0f);
    // Anterior grazing Mouth at depth 1 + Eyes + posterior Fat reserve
    const int8_t head = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 0.95f, 0.0f, -0.15f, 3.2f, 1.3f, 1.1f);
    raw.segments[n++] = make_seg(head, OrganType::Eye, 0.80f, 0.55f, 0.28f, 1.6f, 0.70f, 0.70f);
    raw.segments[n++] = make_seg(0, OrganType::Fat, 0.10f, kPi, 0.15f, 2.8f, 1.6f, 1.4f);
    // Fore cylindrical legs (length >> diameter => leg-like)
    const int8_t fore_u = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.78f, 1.32f, -0.75f, 4.4f, 0.95f, 0.95f,
        -0.30f, 0.0f, 0.42f, 0.52f, 1.3f, 0.0f, kPi, 0.65f, 1U
    );
    raw.segments[n++] = make_seg(
        fore_u, OrganType::Muscle, 1.0f, 0.0f, -0.35f, 4.2f, 0.80f, 0.80f,
        -0.15f, 0.0f, 0.28f, 0.22f, 1.3f, 0.55f, kPi, 0.65f, 0U
    );
    // Hind cylindrical legs (diagonal trot phase offset kPi)
    const int8_t hind_u = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.18f, 1.40f, -0.75f, 4.6f, 1.05f, 1.00f,
        -0.30f, 0.0f, 0.42f, 0.52f, 1.3f, kPi, kPi, 0.65f, 1U
    );
    raw.segments[n++] = make_seg(
        hind_u, OrganType::Muscle, 1.0f, 0.0f, -0.35f, 4.4f, 0.82f, 0.82f,
        -0.15f, 0.0f, 0.28f, 0.22f, 1.3f, wrap_angle(kPi + 0.55f), kPi, 0.65f, 0U
    );
    // Tail PheromoneGland (channel 0: herd food trail), bilateral predator-warning Ears & alarm VocalSac
    raw.segments[n++] = make_seg(0, OrganType::PheromoneGland, 0.0f, kPi, 0.10f, 3.0f, 0.85f, 0.85f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0);
    raw.segments[n++] = make_seg(head, OrganType::Ear, 0.35f, 1.05f, 0.65f, 2.0f, 0.72f, 0.42f);
    raw.segments[n++] = make_seg(0, OrganType::VocalSac, 0.88f, 0.0f, -0.45f, 2.0f, 0.95f, 0.85f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_quadruped_grazer_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.05f;
    t.toxin_resistance = 0.18f;
    t.temp_preference = 22.0f;
    t.aquatic_terrestrial = 0.95f;
    t.buoyancy_bias = -0.25f;
    t.base_r = 0.68f;
    t.base_g = 0.76f;
    t.base_b = 0.30f;
    t.sociability = 0.85f;
    t.dominance_drive = 0.55f;
    t.parental_care = 0.75f;
    t.pack_coordination = 0.20f;
    t.sexual_dimorphism = 0.70f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::Countershaded);
    t.pattern_scale = 0.45f;
    t.pattern_contrast = 0.45f;
    t.oviparity = 0.15f;
    return sanitize_traits(t);
}

// 7. Raptorial Land Predator: agile sprinter with pouncing hind legs (gp_channel=1), striking Spike forelimbs (gp_channel=2), Venom & balancing tail.
BodyBlueprint make_raptorial_predator_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 6.6f, 2.0f, 1.8f);
    // Head + Mouth + Eyes
    const int8_t head = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, 0.10f, 3.2f, 1.25f, 1.1f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 2U);
    raw.segments[n++] = make_seg(head, OrganType::Eye, 0.70f, 0.45f, 0.28f, 1.7f, 0.72f, 0.72f);
    // Raptorial striking forelimbs tipped with Spikes (gp_channel = 2)
    const int8_t arm = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.80f, 0.95f, -0.35f, 3.8f, 0.90f, 0.90f,
        -0.20f, -0.25f, 0.25f, 0.35f, 1.5f, 0.0f, kPi, 0.70f, 2U
    );
    raw.segments[n++] = make_seg(
        arm, OrganType::Spike, 1.0f, -0.30f, -0.15f, 3.8f, 0.75f, 0.70f,
        0.0f, 0.0f, 0.0f, 0.0f, 1.5f, 0.0f, kPi, 0.70f, 2U
    );
    // Powerful running & pouncing hind legs (gp_channel = 1)
    const int8_t thigh = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.28f, 1.25f, -0.78f, 5.0f, 1.15f, 1.10f,
        -0.25f, 0.0f, 0.50f, 0.62f, 1.6f, 0.0f, kPi, 0.65f, 1U
    );
    raw.segments[n++] = make_seg(
        thigh, OrganType::Muscle, 1.0f, 0.0f, -0.35f, 4.8f, 0.85f, 0.85f,
        -0.15f, 0.0f, 0.35f, 0.30f, 1.6f, 0.60f, kPi, 0.65f, 1U
    );
    // Venom fang gland, ranged Venom Spit BioLauncher (param=2) & balancing tail
    raw.segments[n++] = make_seg(head, OrganType::Venom, 0.90f, 0.0f, -0.35f, 2.2f, 0.65f, 0.65f);
    raw.segments[n++] = make_seg(head, OrganType::BioLauncher, 0.95f, 0.0f, 0.20f, 2.2f, 0.68f, 0.65f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 2);
    raw.segments[n++] = make_seg(0, OrganType::Muscle, 0.0f, kPi, 0.12f, 5.8f, 0.85f, 0.95f, 0.0f, 0.0f, 0.12f, 0.35f, 1.6f, 0.0f, 0.0f, 1.1f);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_raptorial_predator_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.95f;
    t.toxin_resistance = 0.45f;
    t.temp_preference = 24.0f;
    t.aquatic_terrestrial = 0.95f;
    t.buoyancy_bias = -0.30f;
    t.base_r = 0.90f;
    t.base_g = 0.30f;
    t.base_b = 0.16f;
    t.sociability = 0.75f;
    t.dominance_drive = 0.80f;
    t.parental_care = 0.65f;
    t.pack_coordination = 0.88f;
    t.sexual_dimorphism = 0.75f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::WarningStripes);
    t.pattern_scale = 0.60f;
    t.pattern_contrast = 0.78f;
    t.oviparity = 0.82f;
    return sanitize_traits(t);
}

// 8. Armored Scavenger: heavy shell beetle-crab with dorsal Armor plates, sturdy Grip-tipped legs, Mouth, Fat, alarm PheromoneGland.
BodyBlueprint make_armored_scavenger_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 6.2f, 2.6f, 1.9f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, -0.20f, 2.8f, 1.4f, 1.0f, 0, 0, 0, 0, 1, 0, 0, 1, 2U);
    // Dorsal bilateral Armor carapace plates
    raw.segments[n++] = make_seg(0, OrganType::Armor, 0.55f, 0.65f, 0.65f, 4.2f, 2.2f, 0.85f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.90f, 0.45f, 0.20f, 1.6f, 0.70f, 0.70f);
    // Fore sturdy climbing legs with Grip tips
    const int8_t leg1 = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.70f, 1.42f, -0.55f, 3.8f, 1.05f, 1.00f,
        -0.25f, 0.0f, 0.35f, 0.42f, 1.0f, 0.0f, kPi, 0.75f, 0U
    );
    raw.segments[n++] = make_seg(
        leg1, OrganType::Grip, 1.0f, 0.0f, -0.45f, 3.2f, 0.85f, 0.85f,
        -0.20f, 0.0f, 0.22f, 0.20f, 1.0f, 0.50f, kPi, 0.75f, 2U
    );
    // Hind sturdy legs
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.25f, 1.55f, -0.60f, 4.2f, 1.10f, 1.00f,
        -0.25f, 0.0f, 0.35f, 0.42f, 1.0f, kPi, kPi, 0.75f, 0U
    );
    // Posterior Fat + alarm PheromoneGland (channel 1)
    raw.segments[n++] = make_seg(0, OrganType::Fat, 0.05f, kPi, 0.15f, 3.4f, 1.8f, 1.4f);
    raw.segments[n++] = make_seg(0, OrganType::PheromoneGland, 0.10f, kPi, 0.70f, 2.2f, 0.85f, 0.85f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_armored_scavenger_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.70f;
    t.toxin_resistance = 0.55f;
    t.temp_preference = 23.0f;
    t.aquatic_terrestrial = 0.80f;
    t.buoyancy_bias = -0.45f;
    t.base_r = 0.58f;
    t.base_g = 0.48f;
    t.base_b = 0.34f;
    t.sociability = 0.25f;
    t.dominance_drive = 0.65f;
    t.parental_care = 0.20f;
    t.pack_coordination = 0.20f;
    t.sexual_dimorphism = 0.50f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::CamoSpots);
    t.pattern_scale = 0.48f;
    t.pattern_contrast = 0.45f;
    t.oviparity = 0.78f;
    return sanitize_traits(t);
}

// 9. Sky Glider: broad high-aspect soaring glider with synchronized 2-segment wings, tail stabilizer & flocking pheromone.
BodyBlueprint make_sky_glider_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 5.0f, 1.3f, 1.1f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, -0.08f, 2.4f, 0.90f, 0.78f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.86f, 0.42f, 0.20f, 1.6f, 0.65f, 0.65f);
    // Broad 2-segment bilateral soaring Wing pair (cpg_mirror_phase = 0 for synchronized flapping)
    const int8_t wing_in = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Wing, 0.62f, 1.48f, 0.08f, 7.5f, 2.6f, 0.35f,
        0.04f, 0.0f, 0.55f, 0.12f, 1.35f, 0.0f, 0.0f, 0.35f, 1U
    );
    raw.segments[n++] = make_seg(
        wing_in, OrganType::Wing, 1.0f, -0.08f, 0.04f, 6.5f, 2.2f, 0.35f,
        0.02f, 0.0f, 0.42f, 0.08f, 1.35f, 0.42f, 0.0f, 0.35f, 1U
    );
    // Feathered horizontal tail Wing stabilizer
    raw.segments[n++] = make_seg(
        0, OrganType::Wing, 0.0f, kPi, 0.05f, 4.6f, 2.1f, 0.35f,
        0.05f, 0.0f, 0.10f, 0.15f, 1.35f, 0.0f, 0.0f, 0.50f, 1U
    );
    // Dorsal flock-trail PheromoneGland (channel 0), ornamental Crest & courtship VocalSac (param=1)
    raw.segments[n++] = make_seg(0, OrganType::PheromoneGland, 0.28f, 0.0f, 0.85f, 2.0f, 0.55f, 0.85f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0);
    raw.segments[n++] = make_seg(0, OrganType::Crest, 0.78f, 0.0f, 0.82f, 2.6f, 1.35f, 0.40f);
    raw.segments[n++] = make_seg(0, OrganType::VocalSac, 0.86f, 0.0f, -0.45f, 1.8f, 0.80f, 0.75f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_sky_glider_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.35f;
    t.toxin_resistance = 0.18f;
    t.temp_preference = 21.0f;
    t.aquatic_terrestrial = 0.92f;
    t.buoyancy_bias = 0.15f;
    t.base_r = 0.78f;
    t.base_g = 0.88f;
    t.base_b = 0.96f;
    t.repro_energy_ratio = 0.66f;
    t.sociability = 0.72f;
    t.dominance_drive = 0.25f;
    t.parental_care = 0.55f;
    t.pack_coordination = 0.25f;
    t.sexual_dimorphism = 0.45f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::Countershaded);
    t.pattern_scale = 0.40f;
    t.pattern_contrast = 0.42f;
    t.oviparity = 0.88f;
    t.mate_pref_ornament = 0.55f;
    t.mate_pref_song = 0.55f;
    t.mate_pref_dominance = 0.20f;
    t.mate_selectivity = 0.12f;
    return sanitize_traits(t);
}

// 10. Aerial Raptor: agile flapping diving predator with muscular wing shoulders, wide primaries, ventral Spike talons & tail rudder.
BodyBlueprint make_aerial_raptor_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 5.4f, 1.4f, 1.2f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, -0.10f, 2.6f, 0.95f, 0.85f, 0, 0, 0, 0, 1, 0, 0, 1, 2U);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.88f, 0.38f, 0.22f, 1.7f, 0.68f, 0.68f);
    // Powered bilateral wings: Muscle shoulder -> Wing primary -> Wing tip
    const int8_t shoulder = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.65f, 1.44f, 0.10f, 3.6f, 1.45f, 0.45f,
        0.04f, 0.0f, 0.68f, 0.18f, 1.90f, 0.0f, 0.0f, 0.45f, 1U
    );
    const int8_t primary = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        shoulder, OrganType::Wing, 1.0f, -0.06f, 0.02f, 6.8f, 2.45f, 0.35f,
        0.02f, 0.0f, 0.58f, 0.12f, 1.90f, 0.35f, 0.0f, 0.35f, 1U
    );
    raw.segments[n++] = make_seg(
        primary, OrganType::Wing, 1.0f, -0.10f, 0.02f, 5.4f, 1.95f, 0.35f,
        0.0f, 0.0f, 0.38f, 0.08f, 1.90f, 0.72f, 0.0f, 0.35f, 1U
    );
    // Ventral striking Spike talons (gp_channel = 2)
    raw.segments[n++] = make_seg(
        0, OrganType::Spike, 0.46f, 0.52f, -0.95f, 3.2f, 0.62f, 0.60f,
        -0.15f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 2U
    );
    // Steering tail Wing & acute bilateral Ears
    raw.segments[n++] = make_seg(
        0, OrganType::Wing, 0.0f, kPi, 0.06f, 4.4f, 1.95f, 0.35f,
        0.04f, 0.0f, 0.12f, 0.22f, 1.90f, 0.0f, 0.0f, 0.50f, 1U
    );
    raw.segments[n++] = make_seg(0, OrganType::Ear, 0.80f, 0.92f, 0.38f, 1.6f, 0.52f, 0.38f);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_aerial_raptor_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.95f;
    t.toxin_resistance = 0.35f;
    t.temp_preference = 22.0f;
    t.aquatic_terrestrial = 0.96f;
    t.buoyancy_bias = 0.05f;
    t.base_r = 0.62f;
    t.base_g = 0.34f;
    t.base_b = 0.18f;
    t.sociability = 0.30f;
    t.dominance_drive = 0.78f;
    t.parental_care = 0.58f;
    t.pack_coordination = 0.40f;
    t.sexual_dimorphism = 0.60f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::Countershaded);
    t.pattern_scale = 0.55f;
    t.pattern_contrast = 0.60f;
    t.oviparity = 0.92f;
    t.mate_pref_ornament = 0.25f;
    t.mate_pref_song = 0.20f;
    t.mate_pref_dominance = 0.70f;
    t.mate_selectivity = 0.12f;
    return sanitize_traits(t);
}

// 11. Hover Pollinator / Insect: tiny, fast-reproducing 4-wing buzzer with high-frequency CPG wings & food-trail gland.
BodyBlueprint make_hover_insect_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 2.6f, 0.95f, 0.85f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, -0.18f, 1.6f, 0.55f, 0.50f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.88f, 0.52f, 0.20f, 1.5f, 0.55f, 0.55f);
    // Fore buzzing Wing pair
    raw.segments[n++] = make_seg(
        0, OrganType::Wing, 0.72f, 1.38f, 0.22f, 4.6f, 1.60f, 0.35f,
        0.05f, 0.0f, 0.85f, 0.28f, 3.20f, 0.0f, 0.0f, 0.30f, 1U
    );
    // Hind buzzing Wing pair (phase-offset for continuous hover lift)
    raw.segments[n++] = make_seg(
        0, OrganType::Wing, 0.36f, 1.55f, 0.18f, 4.0f, 1.40f, 0.35f,
        0.04f, 0.0f, 0.78f, 0.22f, 3.20f, 1.15f, 0.0f, 0.30f, 1U
    );
    // Posterior PheromoneGland (channel 0: flower/plant trail) & display Crest
    raw.segments[n++] = make_seg(0, OrganType::PheromoneGland, 0.0f, kPi, -0.05f, 2.2f, 0.72f, 0.68f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0);
    raw.segments[n++] = make_seg(0, OrganType::Crest, 0.78f, 0.0f, 0.85f, 1.8f, 0.85f, 0.35f);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_hover_insect_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.15f;
    t.toxin_resistance = 0.20f;
    t.temp_preference = 23.0f;
    t.aquatic_terrestrial = 0.90f;
    t.buoyancy_bias = 0.10f;
    t.base_r = 0.95f;
    t.base_g = 0.80f;
    t.base_b = 0.18f;
    t.growth_energy_ratio = 0.45f;
    t.repro_energy_ratio = 0.52f;
    t.offspring_energy_share = 0.38f;
    t.sociability = 0.60f;
    t.dominance_drive = 0.15f;
    t.parental_care = 0.15f;
    t.pack_coordination = 0.15f;
    t.sexual_dimorphism = 0.20f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::WarningStripes);
    t.pattern_scale = 0.78f;
    t.pattern_contrast = 0.85f;
    t.oviparity = 0.86f;
    t.mate_pref_ornament = 0.70f;
    t.mate_pref_song = 0.20f;
    t.mate_pref_dominance = 0.15f;
    t.mate_selectivity = 0.12f;
    return sanitize_traits(t);
}

// 12. Abyssal Serpent: 7-segment articulated traveling-wave undulating aquatic eel/sea-snake with Venom tail tip.
BodyBlueprint make_abyssal_serpent_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 5.2f, 1.4f, 1.5f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, 0.0f, 2.8f, 1.0f, 1.0f, 0, 0, 0, 0, 1, 0, 0, 1, 2U);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.86f, 0.48f, 0.22f, 1.6f, 0.65f, 0.65f);
    // 4 chained undulating Muscle body segments + Fat + Venom tip (traveling wave phase 0.0 -> 3.0)
    const int8_t seg1 = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.0f, kPi, 0.0f, 4.6f, 0.60f, 1.95f,
        0.0f, 0.0f, 0.0f, 0.55f, 1.60f, 0.00f, 0.0f, 1.60f, 0U
    );
    const int8_t seg2 = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        seg1, OrganType::Muscle, 1.0f, 0.0f, 0.0f, 4.4f, 0.55f, 2.05f,
        0.0f, 0.0f, 0.0f, 0.60f, 1.60f, 0.75f, 0.0f, 1.65f, 0U
    );
    const int8_t seg3 = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        seg2, OrganType::Muscle, 1.0f, 0.0f, 0.0f, 4.2f, 0.50f, 2.10f,
        0.0f, 0.0f, 0.0f, 0.65f, 1.60f, 1.50f, 0.0f, 1.65f, 0U
    );
    const int8_t seg4 = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        seg3, OrganType::Muscle, 1.0f, 0.0f, 0.0f, 4.0f, 0.45f, 2.15f,
        0.0f, 0.0f, 0.0f, 0.70f, 1.60f, 2.25f, 0.0f, 1.70f, 0U
    );
    const int8_t fat_seg = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        seg4, OrganType::Fat, 1.0f, 0.0f, 0.0f, 3.4f, 0.45f, 1.85f,
        0.0f, 0.0f, 0.0f, 0.55f, 1.60f, 2.85f, 0.0f, 1.65f, 0U
    );
    raw.segments[n++] = make_seg(
        fat_seg, OrganType::Venom, 1.0f, 0.0f, 0.0f, 3.4f, 0.45f, 1.45f,
        0.0f, 0.0f, 0.0f, 0.50f, 1.60f, 3.00f, 0.0f, 1.65f, 0U
    );
    // Deep-sea bioluminescent lure Crest & bio-electric Electrogen organ
    raw.segments[n++] = make_seg(0, OrganType::Crest, 0.72f, 0.0f, 0.95f, 3.2f, 1.55f, 0.42f);
    raw.segments[n++] = make_seg(0, OrganType::Electrogen, 0.32f, 0.0f, 0.85f, 3.0f, 1.05f, 0.90f);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_abyssal_serpent_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.75f;
    t.toxin_resistance = 0.48f;
    t.temp_preference = 16.0f;
    t.aquatic_terrestrial = 0.12f;
    t.buoyancy_bias = -0.05f;
    t.base_r = 0.16f;
    t.base_g = 0.42f;
    t.base_b = 0.88f;
    t.sociability = 0.22f;
    t.dominance_drive = 0.50f;
    t.parental_care = 0.18f;
    t.pack_coordination = 0.25f;
    t.sexual_dimorphism = 0.35f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::BiolumBands);
    t.pattern_scale = 0.55f;
    t.pattern_contrast = 0.88f;
    t.oviparity = 0.72f;
    t.mate_pref_ornament = 0.75f;
    t.mate_pref_song = 0.15f;
    t.mate_pref_dominance = 0.35f;
    t.mate_selectivity = 0.12f;
    return sanitize_traits(t);
}

// 13. Saltatorial Hopper: frog/hopper with compact torso, raised Eyes, stabilizing forelegs & synchronized bilateral jumping hind legs.
BodyBlueprint make_saltatorial_hopper_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 4.4f, 1.7f, 1.4f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, -0.05f, 2.4f, 1.05f, 0.85f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 0.85f, 0.45f, 0.46f, 1.6f, 0.68f, 0.68f);
    // Small stabilizing forelegs
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.76f, 1.20f, -0.65f, 3.2f, 0.72f, 0.72f,
        -0.25f, 0.0f, 0.28f, 0.35f, 1.25f, 0.0f, 0.0f, 0.90f, 0U
    );
    // Oversized folded 2-segment bilateral hind jumping legs (cpg_mirror_phase = 0, gp_channel = 1 for synchronized leaps)
    const int8_t femur = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Muscle, 0.20f, 1.42f, -0.45f, 5.2f, 1.15f, 1.05f,
        0.22f, 0.0f, 0.65f, 0.45f, 1.40f, 0.0f, 0.0f, 1.15f, 1U
    );
    raw.segments[n++] = make_seg(
        femur, OrganType::Muscle, 1.0f, 0.0f, -0.85f, 5.4f, 0.82f, 0.78f,
        -0.45f, 0.0f, 0.55f, 0.25f, 1.40f, 0.40f, 0.0f, 1.25f, 1U
    );
    raw.segments[n++] = make_seg(0, OrganType::Fat, 0.05f, kPi, 0.12f, 2.6f, 1.35f, 1.15f);
    // Frog throat VocalSac (param=1 courtship/croak) & tympanic Ears
    raw.segments[n++] = make_seg(0, OrganType::VocalSac, 0.88f, 0.0f, -0.52f, 2.0f, 1.10f, 0.95f, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1);
    raw.segments[n++] = make_seg(0, OrganType::Ear, 0.68f, 1.15f, 0.35f, 1.5f, 0.55f, 0.55f);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_saltatorial_hopper_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.45f;
    t.toxin_resistance = 0.25f;
    t.temp_preference = 22.0f;
    t.aquatic_terrestrial = 0.65f;
    t.buoyancy_bias = -0.10f;
    t.base_r = 0.34f;
    t.base_g = 0.82f;
    t.base_b = 0.28f;
    t.sociability = 0.38f;
    t.dominance_drive = 0.30f;
    t.parental_care = 0.30f;
    t.pack_coordination = 0.15f;
    t.sexual_dimorphism = 0.40f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::CamoSpots);
    t.pattern_scale = 0.55f;
    t.pattern_contrast = 0.62f;
    t.oviparity = 0.25f;
    t.mate_pref_ornament = 0.25f;
    t.mate_pref_song = 0.75f;
    t.mate_pref_dominance = 0.25f;
    t.mate_selectivity = 0.12f;
    return sanitize_traits(t);
}

// 14. Canopy Flora: rooted terrestrial photosynthetic plant-animal with broad solar fronds, Fat tuber, Venom thorns & SporeSac.
BodyBlueprint make_canopy_flora_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 4.2f, 1.8f, 1.6f);
    // Primary ascending Photosynthesizer stem at index 1 so 2-segment juveniles photosynthesize immediately
    const int8_t stem = static_cast<int8_t>(n);
    raw.segments[n++] = make_seg(
        0, OrganType::Photosynthesizer, 0.65f, 0.0f, 1.20f, 5.8f, 1.7f, 0.55f,
        0.0f, 0.0f, 0.08f, 0.10f, 0.45f, 0.0f, 0.0f, 1.0f
    );
    // Depth-1 SporeSac & ventral Grip root anchor & basal Fat storage tuber (parallels KelpAutotroph resilience)
    raw.segments[n++] = make_seg(0, OrganType::SporeSac, 0.20f, kPi, 0.55f, 2.8f, 1.35f, 1.35f);
    raw.segments[n++] = make_seg(0, OrganType::Grip, 0.35f, 0.0f, -1.25f, 3.8f, 1.15f, 1.15f);
    raw.segments[n++] = make_seg(0, OrganType::Eye, 1.0f, 0.0f, 0.30f, 1.6f, 0.70f, 0.70f);
    raw.segments[n++] = make_seg(0, OrganType::Fat, 0.10f, kPi, -0.20f, 3.2f, 1.50f, 1.40f);
    // Broad bilateral solar fronds
    raw.segments[n++] = make_seg(
        stem, OrganType::Photosynthesizer, 0.72f, 1.25f, 0.20f, 5.8f, 2.8f, 0.40f,
        0.10f, 0.0f, 0.12f, 0.12f, 0.45f, 0.35f, kPi, 1.0f
    );
    // Defensive bilateral Venom thorns on Core
    raw.segments[n++] = make_seg(0, OrganType::Venom, 0.62f, 1.10f, 0.45f, 3.2f, 0.55f, 0.55f);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_canopy_flora_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.0f;
    t.toxin_resistance = 0.45f;
    t.temp_preference = 23.0f;
    t.aquatic_terrestrial = 0.92f;
    t.buoyancy_bias = -0.35f;
    t.base_r = 0.26f;
    t.base_g = 0.76f;
    t.base_b = 0.22f;
    t.sociability = 0.08f;
    t.dominance_drive = 0.05f;
    t.parental_care = 0.05f;
    t.pack_coordination = 0.05f;
    t.sexual_dimorphism = 0.05f;
    t.pattern_type = static_cast<uint8_t>(SkinPatternType::CamoSpots);
    t.pattern_scale = 0.45f;
    t.pattern_contrast = 0.35f;
    t.oviparity = 0.10f;
    return sanitize_traits(t);
}

// 15. Aquatic-Origin Seed: simple evolvable aquatic primordial ancestor for StartOrigin::AquaticOrigin.
BodyBlueprint make_aquatic_origin_seed_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.segments[n++] = make_seg(-1, OrganType::Core, 0.0f, 0.0f, 0.0f, 4.5f, 1.8f, 1.6f);
    raw.segments[n++] = make_seg(0, OrganType::Mouth, 1.0f, 0.0f, 0.0f, 2.2f, 1.1f, 1.0f);
    raw.segments[n++] = make_seg(0, OrganType::Photosynthesizer, 0.55f, 1.25f, 0.10f, 3.6f, 1.8f, 0.45f, 0.0f, 0.0f, 0.15f, 0.35f, 1.0f, 0.0f, 0.0f, 1.3f);
    raw.segments[n++] = make_seg(0, OrganType::Muscle, 0.0f, kPi, 0.0f, 4.2f, 0.55f, 1.7f, 0.0f, 0.0f, 0.0f, 0.60f, 1.2f, 0.0f, 0.0f, 1.4f);
    raw.count = n;
    return sanitize_blueprint(raw);
}

PhysiologyTraits make_aquatic_origin_seed_traits() noexcept {
    PhysiologyTraits t{};
    t.diet = 0.15f;
    t.toxin_resistance = 0.10f;
    t.temp_preference = 20.0f;
    t.aquatic_terrestrial = 0.10f;
    t.buoyancy_bias = 0.05f;
    t.base_r = 0.28f;
    t.base_g = 0.80f;
    t.base_b = 0.60f;
    t.sociability = 0.20f;
    t.dominance_drive = 0.15f;
    t.parental_care = 0.15f;
    t.pack_coordination = 0.15f;
    t.sexual_dimorphism = 0.10f;
    t.oviparity = 0.20f;
    return sanitize_traits(t);
}

BodyBlueprint make_archetype_blueprint(uint32_t archetype_idx) noexcept {
    switch (archetype_idx % kArchetypeCount) {
        case 0U: return make_aquatic_grazer_blueprint();
        case 1U: return make_aquatic_hunter_blueprint();
        case 2U: return make_kelp_autotroph_blueprint();
        case 3U: return make_amphibious_crawler_blueprint();
        case 4U: return make_coastal_parasite_blueprint();
        case 5U: return make_quadruped_grazer_blueprint();
        case 6U: return make_raptorial_predator_blueprint();
        case 7U: return make_armored_scavenger_blueprint();
        case 8U: return make_sky_glider_blueprint();
        case 9U: return make_aerial_raptor_blueprint();
        case 10U: return make_hover_insect_blueprint();
        case 11U: return make_abyssal_serpent_blueprint();
        case 12U: return make_saltatorial_hopper_blueprint();
        default: return make_canopy_flora_blueprint();
    }
}

PhysiologyTraits make_archetype_traits(uint32_t archetype_idx) noexcept {
    switch (archetype_idx % kArchetypeCount) {
        case 0U: return make_aquatic_grazer_traits();
        case 1U: return make_aquatic_hunter_traits();
        case 2U: return make_kelp_autotroph_traits();
        case 3U: return make_amphibious_crawler_traits();
        case 4U: return make_coastal_parasite_traits();
        case 5U: return make_quadruped_grazer_traits();
        case 6U: return make_raptorial_predator_traits();
        case 7U: return make_armored_scavenger_traits();
        case 8U: return make_sky_glider_traits();
        case 9U: return make_aerial_raptor_traits();
        case 10U: return make_hover_insect_traits();
        case 11U: return make_abyssal_serpent_traits();
        case 12U: return make_saltatorial_hopper_traits();
        default: return make_canopy_flora_traits();
    }
}

} // namespace cc
