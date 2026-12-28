#include "cc/morphology.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cc {

namespace {

constexpr std::array<CellSpec, kCellTypeCount> kCellSpecs = {{
    // type, name, mass, max_hp, drag, basal_upkeep, energy_capacity, biomass_cost, damage_reduction
    {CellType::Core,             "Core",             1.00f, 18.0f, 0.25f, 0.14f, 24.0f, 0.40f, 0.00f},
    {CellType::Mouth,            "Mouth",            0.90f, 10.0f, 0.22f, 0.12f,  4.0f, 0.30f, 0.00f},
    {CellType::Spike,            "Spike",            1.30f, 12.0f, 0.30f, 0.26f,  2.0f, 0.35f, 0.15f},
    {CellType::Armor,            "Armor",            2.20f, 34.0f, 0.90f, 0.16f,  2.0f, 0.50f, 0.68f},
    {CellType::Muscle,           "Muscle",           1.20f, 11.0f, 0.28f, 0.18f,  4.0f, 0.35f, 0.00f},
    {CellType::Eye,              "Eye",              0.70f,  8.0f, 0.16f, 0.15f,  2.0f, 0.25f, 0.00f},
    {CellType::Photosynthesizer, "Photosynthesizer", 0.80f,  9.0f, 0.32f, 0.05f,  6.0f, 0.25f, 0.00f},
    {CellType::Fat,              "Fat",              1.10f, 12.0f, 0.26f, 0.04f, 30.0f, 0.45f, 0.00f},
    {CellType::Venom,            "Venom",            0.95f,  9.0f, 0.22f, 0.22f,  3.0f, 0.30f, 0.00f},
    {CellType::PheromoneGland,   "PheromoneGland",   0.80f,  8.0f, 0.20f, 0.12f,  3.0f, 0.25f, 0.00f},
    {CellType::Grip,             "Grip",             1.00f, 12.0f, 0.26f, 0.14f,  3.0f, 0.30f, 0.10f},
    {CellType::SporeSac,         "SporeSac",         1.00f,  9.0f, 0.24f, 0.14f,  8.0f, 0.35f, 0.00f},
}};

[[nodiscard]] inline float sanitize_clamp(float v, float lo, float hi, float fallback) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}

[[nodiscard]] inline CellType sanitize_cell_type(CellType t, bool allow_core) noexcept {
    const uint8_t raw = static_cast<uint8_t>(t);
    if (raw >= kCellTypeCount) {
        return allow_core ? CellType::Core : CellType::Fat;
    }
    if (!allow_core && t == CellType::Core) {
        return CellType::Fat;
    }
    return t;
}

} // namespace

const CellSpec& cell_spec(CellType type) noexcept {
    const uint8_t idx = static_cast<uint8_t>(type);
    return kCellSpecs[idx < kCellTypeCount ? idx : 0U];
}

const char* cell_type_name(CellType type) noexcept {
    return cell_spec(type).name;
}

BodyBlueprint sanitize_blueprint(const BodyBlueprint& raw) noexcept {
    std::array<CellGene, kMaxBodyCells> dedup{};
    uint32_t dedup_count = 0;

    // Cell 0 is always the Core at (0, 0).
    CellGene core_gene{};
    core_gene.q = 0;
    core_gene.r = 0;
    core_gene.type = CellType::Core;
    core_gene.orientation = (raw.count > 0) ? static_cast<uint8_t>(raw.cells[0].orientation % 6U) : 0U;
    core_gene.param = (raw.count > 0) ? raw.cells[0].param : 0U;
    dedup[dedup_count++] = core_gene;

    auto has_coord = [&](int8_t q, int8_t r) noexcept {
        for (uint32_t i = 0; i < dedup_count; ++i) {
            if (dedup[i].q == q && dedup[i].r == r) {
                return true;
            }
        }
        return false;
    };

    const uint32_t input_count = std::min<uint32_t>(raw.count, kMaxBodyCells);
    constexpr int kMaxHexCoordDist = static_cast<int>(kMaxBodyCells) - 1;
    for (uint32_t i = 0; i < input_count && dedup_count < kMaxBodyCells; ++i) {
        const CellGene& src = raw.cells[i];
        const int8_t q = src.q;
        const int8_t r = src.r;
        if (q == 0 && r == 0) {
            continue; // Origin reserved for Core.
        }
        // Cube-distance bound is strictly invariant under hex_mirror(q, r) = (q + r, -r)
        // and prevents int8 overflow while permitting any connected <=32-cell morphology.
        if (hex_distance(0, 0, q, r) > kMaxHexCoordDist) {
            continue;
        }
        if (has_coord(q, r)) {
            continue;
        }

        const bool want_mirror = raw.bilateral_symmetry && r != 0;
        int8_t mq = q;
        int8_t mr = r;
        bool add_mirror = false;
        if (want_mirror) {
            const auto mirrored = hex_mirror(q, r);
            mq = mirrored.first;
            mr = mirrored.second;
            add_mirror = !has_coord(mq, mr);
            if (add_mirror && (dedup_count + 2U > kMaxBodyCells)) {
                continue; // Preserve strict bilateral symmetry at kMaxBodyCells cap.
            }
        }

        CellGene g{};
        g.q = q;
        g.r = r;
        g.type = sanitize_cell_type(src.type, false);
        g.orientation = static_cast<uint8_t>(src.orientation % 6U);
        g.param = src.param;
        dedup[dedup_count++] = g;

        if (add_mirror) {
            CellGene mg = g;
            mg.q = mq;
            mg.r = mr;
            mg.orientation = hex_mirror_dir(g.orientation);
            dedup[dedup_count++] = mg;
        }
    }

    // BFS from Core (0, 0) so all surviving cells are connected and ordered for valid cell-by-cell growth.
    BodyBlueprint out{};
    out.bilateral_symmetry = raw.bilateral_symmetry;
    out.count = 0;

    std::array<uint8_t, kMaxBodyCells> visited{};
    std::array<uint32_t, kMaxBodyCells> queue{};
    uint32_t q_head = 0;
    uint32_t q_tail = 0;

    visited[0] = 1U;
    queue[q_tail++] = 0U;

    while (q_head < q_tail && out.count < kMaxBodyCells) {
        const uint32_t cur = queue[q_head++];
        const CellGene& cg = dedup[cur];
        out.cells[out.count++] = cg;

        for (uint32_t j = 1; j < dedup_count; ++j) {
            if (visited[j] == 0U && hex_are_adjacent(cg.q, cg.r, dedup[j].q, dedup[j].r)) {
                visited[j] = 1U;
                queue[q_tail++] = j;
            }
        }
    }

    if (out.count == 0) {
        out.cells[0] = core_gene;
        out.count = 1;
    }
    return out;
}

PhysiologyTraits sanitize_traits(const PhysiologyTraits& raw) noexcept {
    PhysiologyTraits t{};
    t.diet = sanitize_clamp(raw.diet, 0.0f, 1.0f, 0.0f);
    t.toxin_resistance = sanitize_clamp(raw.toxin_resistance, 0.0f, 1.0f, 0.1f);
    t.temp_preference = sanitize_clamp(raw.temp_preference, -30.0f, 70.0f, 20.0f);
    t.base_r = sanitize_clamp(raw.base_r, 0.0f, 1.0f, 0.3f);
    t.base_g = sanitize_clamp(raw.base_g, 0.0f, 1.0f, 0.8f);
    t.base_b = sanitize_clamp(raw.base_b, 0.0f, 1.0f, 0.4f);
    t.growth_energy_ratio = sanitize_clamp(raw.growth_energy_ratio, 0.15f, 0.98f, 0.65f);
    t.spore_energy_ratio = sanitize_clamp(raw.spore_energy_ratio, 0.25f, 0.98f, 0.75f);
    t.repro_energy_ratio = sanitize_clamp(raw.repro_energy_ratio, 0.35f, 0.98f, 0.78f);
    t.offspring_energy_share = sanitize_clamp(raw.offspring_energy_share, 0.20f, 0.65f, 0.42f);
    t.mating_preference = sanitize_clamp(raw.mating_preference, 0.0f, 1.0f, 0.50f);
    t.mutation_rate = sanitize_clamp(raw.mutation_rate, 0.005f, 0.45f, 0.08f);
    return t;
}

void init_body_state(
    BodyState& body,
    const BodyBlueprint& bp,
    uint32_t initial_grown_cells,
    float cell_radius,
    float drag_scale
) noexcept {
    body = BodyState{};
    body.cell_radius = (std::isfinite(cell_radius) && cell_radius > 0.2f) ? cell_radius : 4.0f;

    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodyCells);
    const uint32_t to_grow = (initial_grown_cells == 0U)
        ? bp_count
        : std::clamp<uint32_t>(initial_grown_cells, 1U, bp_count);

    body.grown_mask = 0U;
    for (uint32_t k = 0; k < to_grow; ++k) {
        body.grown_mask |= (1U << k);
        body.cell_hp[k] = cell_spec(bp.cells[k].type).max_hp;
    }

    (void)recompute_body_physics(body, bp, drag_scale);
}

Vec2 recompute_body_physics(
    BodyState& body,
    const BodyBlueprint& bp,
    float drag_scale
) noexcept {
    const float old_com_x = body.com_x;
    const float old_com_y = body.com_y;
    const float r = (std::isfinite(body.cell_radius) && body.cell_radius > 0.2f) ? body.cell_radius : 4.0f;
    const float safe_drag_scale = (std::isfinite(drag_scale) && drag_scale >= 0.0f) ? drag_scale : 1.0f;
    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodyCells);

    // Mask out any bits outside [0, bp_count).
    const uint32_t valid_bits = (bp_count >= 32U) ? 0xFFFFFFFFU : ((1U << bp_count) - 1U);
    body.grown_mask &= valid_bits;

    body.type_counts.fill(0U);

    float sum_mass = 0.0f;
    float sum_mx = 0.0f;
    float sum_my = 0.0f;
    float sum_drag = 0.0f;
    float sum_max_e = 0.0f;
    float sum_max_hp = 0.0f;
    float sum_hp = 0.0f;
    float sum_upkeep = 0.0f;
    float sum_bio = 0.0f;
    uint8_t grown_cnt = 0;

    std::array<Vec2, kMaxBodyCells> raw_pos{};

    for (uint32_t k = 0; k < bp_count; ++k) {
        if ((body.grown_mask & (1U << k)) == 0U) {
            body.cell_lx[k] = 0.0f;
            body.cell_ly[k] = 0.0f;
            body.cell_hp[k] = 0.0f;
            continue;
        }
        const CellGene& g = bp.cells[k];
        const CellSpec& sp = cell_spec(g.type);
        const Vec2 p = hex_to_local(g.q, g.r, r);
        raw_pos[k] = p;

        sum_mass += sp.mass;
        sum_mx += sp.mass * p.x;
        sum_my += sp.mass * p.y;
        sum_drag += sp.drag;
        sum_max_e += sp.energy_capacity;
        sum_max_hp += sp.max_hp;
        body.cell_hp[k] = std::clamp(body.cell_hp[k], 0.0f, sp.max_hp);
        sum_hp += body.cell_hp[k];
        sum_upkeep += sp.basal_upkeep;
        sum_bio += sp.biomass_cost;

        const uint8_t t_idx = static_cast<uint8_t>(g.type);
        if (t_idx < kCellTypeCount) {
            ++body.type_counts[t_idx];
        }
        ++grown_cnt;
    }

    if (grown_cnt == 0 || sum_mass <= 1e-6f) {
        // Defensive fallback for empty mask (e.g. just before death sweep).
        body.grown_count = 0;
        body.com_x = 0.0f;
        body.com_y = 0.0f;
        body.bounding_radius = r;
        body.total_mass = 1.0f;
        body.total_inertia = 0.5f * r * r;
        body.total_drag = safe_drag_scale;
        body.total_max_energy = 1.0f;
        body.total_max_hp = 1.0f;
        body.total_hp = 0.0f;
        body.total_upkeep = 0.0f;
        body.living_biomass = 0.0f;
        body.max_biomass = 1.0f;
        return {0.0f, 0.0f};
    }

    const float new_com_x = sum_mx / sum_mass;
    const float new_com_y = sum_my / sum_mass;

    float sum_inertia = 0.0f;
    float max_bound_r = r;
    const float disk_i_factor = 0.5f * r * r;

    for (uint32_t k = 0; k < bp_count; ++k) {
        if ((body.grown_mask & (1U << k)) == 0U) {
            continue;
        }
        const float lx = raw_pos[k].x - new_com_x;
        const float ly = raw_pos[k].y - new_com_y;
        body.cell_lx[k] = lx;
        body.cell_ly[k] = ly;

        const float dist_sq = lx * lx + ly * ly;
        const float m_k = cell_spec(bp.cells[k].type).mass;
        sum_inertia += m_k * (disk_i_factor + dist_sq);

        const float cell_reach = std::sqrt(dist_sq) + r;
        if (cell_reach > max_bound_r) {
            max_bound_r = cell_reach;
        }
    }

    body.grown_count = grown_cnt;
    body.com_x = new_com_x;
    body.com_y = new_com_y;
    body.bounding_radius = max_bound_r;
    body.total_mass = sum_mass;
    body.total_inertia = std::max(sum_inertia, 1e-3f);
    // Calibrated so a 1-cell Core (drag=0.25, mass=1.0) has drag rate == safe_drag_scale.
    body.total_drag = safe_drag_scale * 4.0f * (sum_drag / sum_mass);
    body.total_max_energy = std::max(sum_max_e, 1.0f);
    body.total_max_hp = std::max(sum_max_hp, 1.0f);
    body.total_hp = sum_hp;
    body.total_upkeep = sum_upkeep;
    body.living_biomass = sum_bio;
    // Storage biomass reserve scales with living body plus extra capacity from Core & Fat cells.
    body.max_biomass = sum_bio + 1.2f + 0.9f * static_cast<float>(body.type_counts[static_cast<uint8_t>(CellType::Fat)]);

    return {new_com_x - old_com_x, new_com_y - old_com_y};
}

uint32_t find_next_growth_cell(
    const BodyState& body,
    const BodyBlueprint& bp
) noexcept {
    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodyCells);
    const uint32_t valid_bits = (bp_count >= 32U) ? 0xFFFFFFFFU : ((1U << bp_count) - 1U);
    if ((body.grown_mask & valid_bits) == valid_bits) {
        return kMaxBodyCells;
    }
    for (uint32_t k = 1; k < bp_count; ++k) {
        if ((body.grown_mask & (1U << k)) != 0U) {
            continue;
        }
        const CellGene& cand = bp.cells[k];
        for (uint32_t a = 0; a < bp_count; ++a) {
            if ((body.grown_mask & (1U << a)) != 0U &&
                hex_are_adjacent(cand.q, cand.r, bp.cells[a].q, bp.cells[a].r)) {
                return k;
            }
        }
    }
    return kMaxBodyCells;
}

uint32_t prune_disconnected_cells(
    BodyState& body,
    const BodyBlueprint& bp,
    float& out_biomass
) noexcept {
    out_biomass = 0.0f;
    const uint32_t bp_count = std::clamp<uint32_t>(bp.count, 1U, kMaxBodyCells);
    if ((body.grown_mask & 1U) == 0U) {
        // Core itself is destroyed; caller handles entity death.
        return 0U;
    }

    uint32_t reachable_mask = 1U;
    std::array<uint32_t, kMaxBodyCells> queue{};
    uint32_t q_head = 0;
    uint32_t q_tail = 0;
    queue[q_tail++] = 0U;

    while (q_head < q_tail) {
        const uint32_t cur = queue[q_head++];
        const CellGene& cg = bp.cells[cur];
        for (uint32_t j = 1; j < bp_count; ++j) {
            const uint32_t bit = 1U << j;
            if ((body.grown_mask & bit) != 0U && (reachable_mask & bit) == 0U &&
                hex_are_adjacent(cg.q, cg.r, bp.cells[j].q, bp.cells[j].r)) {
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
            out_biomass += cell_spec(bp.cells[k].type).biomass_cost;
            body.cell_hp[k] = 0.0f;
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
// Primordial Archetype Blueprints (covering all 12 cell types)
// ============================================================================

BodyBlueprint make_autotroph_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.cells[n++] = {0, 0, CellType::Core, 0, 0};
    raw.cells[n++] = {0, 1, CellType::Photosynthesizer, 1, 0}; // mirrored to (1, -1)
    raw.cells[n++] = {1, 0, CellType::Eye, 0, 0};
    raw.cells[n++] = {-1, 0, CellType::SporeSac, 3, 0};
    raw.cells[n++] = {-1, 1, CellType::Fat, 2, 0};             // mirrored to (0, -1)
    raw.count = n;
    return sanitize_blueprint(raw);
}

BodyBlueprint make_grazer_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.cells[n++] = {0, 0, CellType::Core, 0, 0};
    raw.cells[n++] = {1, 0, CellType::Mouth, 0, 0};
    raw.cells[n++] = {-1, 1, CellType::Muscle, 0, 0};          // mirrored to (0, -1), forward thrust
    raw.cells[n++] = {0, 1, CellType::Eye, 0, 0};              // mirrored to (1, -1)
    raw.cells[n++] = {-1, 0, CellType::PheromoneGland, 3, 0};  // channel 0 (food trail)
    raw.cells[n++] = {-2, 1, CellType::Fat, 0, 0};             // mirrored to (-1, -1)
    raw.count = n;
    return sanitize_blueprint(raw);
}

BodyBlueprint make_predator_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.cells[n++] = {0, 0, CellType::Core, 0, 0};
    raw.cells[n++] = {1, 0, CellType::Spike, 0, 0};
    raw.cells[n++] = {0, 1, CellType::Mouth, 0, 0};            // mirrored to (1, -1)
    raw.cells[n++] = {-1, 1, CellType::Muscle, 0, 0};          // mirrored to (0, -1)
    raw.cells[n++] = {1, 1, CellType::Eye, 0, 0};              // mirrored to (2, -1)
    raw.cells[n++] = {-1, 0, CellType::Muscle, 0, 0};
    raw.cells[n++] = {0, 2, CellType::Venom, 1, 0};            // mirrored to (2, -2)
    raw.count = n;
    return sanitize_blueprint(raw);
}

BodyBlueprint make_armored_scavenger_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.cells[n++] = {0, 0, CellType::Core, 0, 0};
    raw.cells[n++] = {1, 0, CellType::Mouth, 0, 0};
    raw.cells[n++] = {0, 1, CellType::Armor, 1, 0};            // mirrored to (1, -1)
    raw.cells[n++] = {-1, 0, CellType::Muscle, 0, 0};
    raw.cells[n++] = {-1, 1, CellType::Fat, 2, 0};             // mirrored to (0, -1)
    raw.cells[n++] = {-2, 0, CellType::PheromoneGland, 3, 1};  // channel 1 (alarm)
    raw.count = n;
    return sanitize_blueprint(raw);
}

BodyBlueprint make_parasite_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = false;
    uint8_t n = 0;
    raw.cells[n++] = {0, 0, CellType::Core, 0, 0};
    raw.cells[n++] = {1, 0, CellType::Grip, 0, 0};
    raw.cells[n++] = {0, 1, CellType::Mouth, 0, 0};
    raw.cells[n++] = {-1, 0, CellType::Muscle, 0, 0};
    raw.cells[n++] = {1, -1, CellType::Eye, 0, 0};
    raw.cells[n++] = {0, -1, CellType::Venom, 5, 0};
    raw.count = n;
    return sanitize_blueprint(raw);
}

BodyBlueprint make_anchored_filter_blueprint() noexcept {
    BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.cells[n++] = {0, 0, CellType::Core, 0, 0};
    raw.cells[n++] = {-1, 0, CellType::Grip, 3, 0};
    raw.cells[n++] = {0, 1, CellType::Photosynthesizer, 1, 0}; // mirrored to (1, -1)
    raw.cells[n++] = {1, 0, CellType::Mouth, 0, 0};
    raw.cells[n++] = {-1, 1, CellType::SporeSac, 2, 0};        // mirrored to (0, -1)
    raw.count = n;
    return sanitize_blueprint(raw);
}

} // namespace cc
