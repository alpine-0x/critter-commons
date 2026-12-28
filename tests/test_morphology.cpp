#include "test_framework.hpp"

#include "cc/morphology.hpp"

#include <array>
#include <cmath>
#include <set>
#include <string>

namespace {

void test_all_12_cell_specs() {
    CC_CHECK_EQ(cc::kCellTypeCount, 12U);

    std::set<std::string> names;
    for (uint32_t i = 0; i < cc::kCellTypeCount; ++i) {
        const auto type = static_cast<cc::CellType>(i);
        const cc::CellSpec& sp = cc::cell_spec(type);
        CC_CHECK_EQ(static_cast<uint32_t>(sp.type), i);
        CC_CHECK(sp.name != nullptr && std::string(sp.name).size() > 0);
        names.insert(sp.name);
        CC_CHECK(std::isfinite(sp.mass) && sp.mass > 0.0f);
        CC_CHECK(std::isfinite(sp.max_hp) && sp.max_hp > 0.0f);
        CC_CHECK(std::isfinite(sp.drag) && sp.drag > 0.0f);
        CC_CHECK(std::isfinite(sp.basal_upkeep) && sp.basal_upkeep > 0.0f);
        CC_CHECK(std::isfinite(sp.energy_capacity) && sp.energy_capacity > 0.0f);
        CC_CHECK(std::isfinite(sp.biomass_cost) && sp.biomass_cost > 0.0f);
        CC_CHECK(std::isfinite(sp.damage_reduction) && sp.damage_reduction >= 0.0f && sp.damage_reduction < 1.0f);
    }
    CC_CHECK_EQ(names.size(), 12U);

    // Biological trade-off checks from design spec.
    const auto& armor = cc::cell_spec(cc::CellType::Armor);
    const auto& fat = cc::cell_spec(cc::CellType::Fat);
    const auto& spike = cc::cell_spec(cc::CellType::Spike);
    const auto& core = cc::cell_spec(cc::CellType::Core);
    const auto& eye = cc::cell_spec(cc::CellType::Eye);

    CC_CHECK(armor.max_hp > core.max_hp);
    CC_CHECK(armor.mass > core.mass * 1.8f);
    CC_CHECK(armor.drag > core.drag * 2.5f);
    CC_CHECK(armor.damage_reduction >= 0.60f);

    CC_CHECK(fat.energy_capacity > core.energy_capacity);
    CC_CHECK(fat.basal_upkeep < core.basal_upkeep);

    CC_CHECK(spike.basal_upkeep > core.basal_upkeep);
    CC_CHECK(eye.mass < core.mass);

    // Out-of-range enum value safely falls back to Core.
    const cc::CellSpec& fallback = cc::cell_spec(static_cast<cc::CellType>(99));
    CC_CHECK(fallback.type == cc::CellType::Core);
}

void test_hex_coordinates_and_symmetry() {
    const float r = 4.0f;
    const cc::Vec2 origin = cc::hex_to_local(0, 0, r);
    CC_CHECK_NEAR(origin.x, 0.0f, 1e-6f);
    CC_CHECK_NEAR(origin.y, 0.0f, 1e-6f);

    for (uint8_t d = 0; d < 6; ++d) {
        const auto [q, rq] = cc::kHexDirs[d];
        CC_CHECK_EQ(cc::hex_distance(0, 0, q, rq), 1);
        CC_CHECK(cc::hex_are_adjacent(0, 0, q, rq));

        const cc::Vec2 p = cc::hex_to_local(q, rq, r);
        CC_CHECK_NEAR(p.length(), 2.0f * r, 1e-5f);

        // Direction unit vector matches hex neighbor vector direction.
        const cc::Vec2 u = cc::hex_dir_unit(d);
        CC_CHECK_NEAR(u.length(), 1.0f, 1e-5f);
        CC_CHECK_NEAR(u.x, p.x / (2.0f * r), 1e-5f);
        CC_CHECK_NEAR(u.y, p.y / (2.0f * r), 1e-5f);

        // Mirror direction reflects across y = 0 and is an involution.
        const uint8_t md = cc::hex_mirror_dir(d);
        CC_CHECK_EQ(cc::hex_mirror_dir(md), d);
        const cc::Vec2 mu = cc::hex_dir_unit(md);
        CC_CHECK_NEAR(mu.x, u.x, 1e-5f);
        CC_CHECK_NEAR(mu.y, -u.y, 1e-5f);
    }

    // Bilateral coordinate mirror preserves x, negates y, and is an exact involution.
    for (int8_t q = -4; q <= 4; ++q) {
        for (int8_t rq = -4; rq <= 4; ++rq) {
            const auto [mq, mr] = cc::hex_mirror(q, rq);
            const auto [q2, r2] = cc::hex_mirror(mq, mr);
            CC_CHECK_EQ(q2, q);
            CC_CHECK_EQ(r2, rq);

            const cc::Vec2 p1 = cc::hex_to_local(q, rq, r);
            const cc::Vec2 p2 = cc::hex_to_local(mq, mr, r);
            CC_CHECK_NEAR(p2.x, p1.x, 1e-5f);
            CC_CHECK_NEAR(p2.y, -p1.y, 1e-5f);
        }
    }
}

void test_blueprint_sanitization_bfs_and_symmetry() {
    cc::BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;
    raw.cells[n++] = {0, 0, cc::CellType::Spike, 0, 0}; // Origin forced to Core
    raw.cells[n++] = {2, 0, cc::CellType::Spike, 0, 0}; // Connected via (1,0) listed later!
    raw.cells[n++] = {1, 0, cc::CellType::Mouth, 0, 0}; // Adjacent to Core
    raw.cells[n++] = {1, 0, cc::CellType::Armor, 0, 0}; // Duplicate coord (ignored)
    raw.cells[n++] = {0, 1, cc::CellType::Muscle, 1, 0}; // Mirrored to (1, -1) with dir 5
    raw.cells[n++] = {5, 5, cc::CellType::Venom, 0, 0}; // Disconnected island (stripped!)
    raw.cells[n++] = {-1, 0, cc::CellType::Core, 3, 0}; // Extra Core -> sanitized to Fat
    raw.count = n;

    const cc::BodyBlueprint bp = cc::sanitize_blueprint(raw);
    CC_CHECK(bp.cells[0].type == cc::CellType::Core);
    CC_CHECK_EQ(bp.cells[0].q, 0);
    CC_CHECK_EQ(bp.cells[0].r, 0);

    // Expected surviving cells: Core(0,0), Mouth(1,0), Spike(2,0), Muscle(0,1), Muscle(1,-1), Fat(-1,0) = 6 cells.
    CC_CHECK_EQ(bp.count, 6U);

    // Verify BFS growth-order invariant: every cell k >= 1 is adjacent to some earlier cell < k.
    bool found_mirrored_muscle = false;
    bool found_sanitized_fat = false;
    for (uint32_t k = 1; k < bp.count; ++k) {
        bool has_earlier_nb = false;
        for (uint32_t p = 0; p < k; ++p) {
            if (cc::hex_are_adjacent(bp.cells[k].q, bp.cells[k].r, bp.cells[p].q, bp.cells[p].r)) {
                has_earlier_nb = true;
                break;
            }
        }
        CC_CHECK(has_earlier_nb);
        CC_CHECK(bp.cells[k].type != cc::CellType::Core);

        if (bp.cells[k].q == 1 && bp.cells[k].r == -1) {
            CC_CHECK(bp.cells[k].type == cc::CellType::Muscle);
            CC_CHECK_EQ(bp.cells[k].orientation, 5U);
            found_mirrored_muscle = true;
        }
        if (bp.cells[k].q == -1 && bp.cells[k].r == 0) {
            CC_CHECK(bp.cells[k].type == cc::CellType::Fat);
            found_sanitized_fat = true;
        }
    }
    CC_CHECK(found_mirrored_muscle);
    CC_CHECK(found_sanitized_fat);
}

void test_rigid_body_mass_com_inertia_and_drag() {
    const float r = 4.0f;
    const float drag_scale = 1.4f;

    // 1-cell Core check.
    cc::BodyBlueprint single{};
    single.count = 1;
    single.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    single = cc::sanitize_blueprint(single);

    cc::BodyState b1{};
    cc::init_body_state(b1, single, 0, r, drag_scale);
    const float m_core = cc::cell_spec(cc::CellType::Core).mass;
    CC_CHECK_NEAR(b1.total_mass, m_core, 1e-5f);
    CC_CHECK_NEAR(b1.com_x, 0.0f, 1e-5f);
    CC_CHECK_NEAR(b1.com_y, 0.0f, 1e-5f);
    CC_CHECK_NEAR(b1.total_inertia, 0.5f * m_core * r * r, 1e-4f);
    CC_CHECK_NEAR(b1.bounding_radius, r, 1e-5f);
    CC_CHECK_NEAR(b1.total_drag, drag_scale, 1e-4f);

    // Asymmetric 2-cell: Core(0,0) + Armor(1,0).
    cc::BodyBlueprint asym{};
    asym.count = 2;
    asym.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    asym.cells[1] = {1, 0, cc::CellType::Armor, 0, 0};
    asym = cc::sanitize_blueprint(asym);

    cc::BodyState b2{};
    cc::init_body_state(b2, asym, 0, r, drag_scale);
    const float m_armor = cc::cell_spec(cc::CellType::Armor).mass;
    const float total_m = m_core + m_armor;
    const float expected_com_x = (m_armor * (2.0f * r)) / total_m;
    const float lx0 = 0.0f - expected_com_x;
    const float lx1 = (2.0f * r) - expected_com_x;
    const float expected_i =
        m_core * (0.5f * r * r + lx0 * lx0) +
        m_armor * (0.5f * r * r + lx1 * lx1);

    CC_CHECK_NEAR(b2.total_mass, total_m, 1e-5f);
    CC_CHECK_NEAR(b2.com_x, expected_com_x, 1e-5f);
    CC_CHECK_NEAR(b2.com_y, 0.0f, 1e-5f);
    CC_CHECK_NEAR(b2.cell_lx[0], lx0, 1e-5f);
    CC_CHECK_NEAR(b2.cell_lx[1], lx1, 1e-5f);
    CC_CHECK_NEAR(b2.total_inertia, expected_i, 1e-3f);
    CC_CHECK(b2.total_drag > b1.total_drag); // Armor imposes drag penalty.
    CC_CHECK(b2.bounding_radius > b1.bounding_radius);
}

void test_disconnection_pruning_and_growth_order() {
    cc::BodyBlueprint raw{};
    raw.bilateral_symmetry = false;
    raw.count = 5;
    raw.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    raw.cells[1] = {1, 0, cc::CellType::Muscle, 0, 0};
    raw.cells[2] = {2, 0, cc::CellType::Spike, 0, 0};
    raw.cells[3] = {3, 0, cc::CellType::Venom, 0, 0};
    raw.cells[4] = {0, 1, cc::CellType::Eye, 1, 0};
    const cc::BodyBlueprint bp = cc::sanitize_blueprint(raw);
    CC_CHECK_EQ(bp.count, 5U);

    cc::BodyState b{};
    cc::init_body_state(b, bp, 0, 4.0f, 1.4f);
    CC_CHECK_EQ(b.grown_count, 5U);

    // Find index of Muscle(1,0), Spike(2,0), Venom(3,0).
    uint32_t idx_muscle = 99, idx_spike = 99, idx_venom = 99, idx_eye = 99;
    for (uint32_t k = 0; k < bp.count; ++k) {
        if (bp.cells[k].type == cc::CellType::Muscle) idx_muscle = k;
        if (bp.cells[k].type == cc::CellType::Spike) idx_spike = k;
        if (bp.cells[k].type == cc::CellType::Venom) idx_venom = k;
        if (bp.cells[k].type == cc::CellType::Eye) idx_eye = k;
    }
    CC_CHECK(idx_muscle < 5U && idx_spike < 5U && idx_venom < 5U && idx_eye < 5U);

    // Sever Muscle(1,0): Spike(2,0) and Venom(3,0) become disconnected from Core!
    b.grown_mask &= ~(1U << idx_muscle);
    b.cell_hp[idx_muscle] = 0.0f;

    float detached_bio = 0.0f;
    const uint32_t pruned = cc::prune_disconnected_cells(b, bp, detached_bio);
    CC_CHECK_EQ(pruned, 2U);
    const float expected_bio =
        cc::cell_spec(cc::CellType::Spike).biomass_cost +
        cc::cell_spec(cc::CellType::Venom).biomass_cost;
    CC_CHECK_NEAR(detached_bio, expected_bio, 1e-5f);

    CC_CHECK(b.is_cell_grown(0));
    CC_CHECK(b.is_cell_grown(idx_eye));
    CC_CHECK(!b.is_cell_grown(idx_muscle));
    CC_CHECK(!b.is_cell_grown(idx_spike));
    CC_CHECK(!b.is_cell_grown(idx_venom));

    // Next eligible growth cell must be Muscle (adjacent to Core), NOT Spike/Venom.
    const uint32_t next_k = cc::find_next_growth_cell(b, bp);
    CC_CHECK_EQ(next_k, idx_muscle);
}

void test_primordial_archetypes_cover_all_12_cell_types() {
    const std::array<cc::BodyBlueprint, 6> archetypes = {{
        cc::make_autotroph_blueprint(),
        cc::make_grazer_blueprint(),
        cc::make_predator_blueprint(),
        cc::make_armored_scavenger_blueprint(),
        cc::make_parasite_blueprint(),
        cc::make_anchored_filter_blueprint(),
    }};

    std::array<uint32_t, cc::kCellTypeCount> seen{};
    for (const auto& bp : archetypes) {
        CC_CHECK(bp.count >= 4U && bp.count <= cc::kMaxBodyCells);
        CC_CHECK(bp.cells[0].type == cc::CellType::Core);
        for (uint32_t k = 0; k < bp.count; ++k) {
            ++seen[static_cast<uint8_t>(bp.cells[k].type)];
        }
    }
    for (uint32_t t = 0; t < cc::kCellTypeCount; ++t) {
        CC_CHECK(seen[t] > 0U);
    }
}

void test_blueprint_sanitization_idempotency_and_max_symmetry() {
    // 1. Bilateral mirror symmetry + idempotency for coordinates with q + r > 12.
    cc::BodyBlueprint chain_raw{};
    chain_raw.bilateral_symmetry = true;
    uint8_t n = 0;
    for (int8_t k = 0; k <= 10; ++k) {
        chain_raw.cells[n++] = {k, 0, (k == 0) ? cc::CellType::Core : cc::CellType::Fat, 0, 0};
    }
    for (int8_t r = 1; r <= 5; ++r) {
        chain_raw.cells[n++] = {10, r, cc::CellType::Muscle, 1, 0};
    }
    chain_raw.count = n;

    const cc::BodyBlueprint bp1 = cc::sanitize_blueprint(chain_raw);
    const cc::BodyBlueprint bp2 = cc::sanitize_blueprint(bp1);
    CC_CHECK_EQ(bp1.count, bp2.count);
    for (uint32_t k = 0; k < bp1.count; ++k) {
        CC_CHECK_EQ(bp1.cells[k].q, bp2.cells[k].q);
        CC_CHECK_EQ(bp1.cells[k].r, bp2.cells[k].r);
        CC_CHECK(bp1.cells[k].type == bp2.cells[k].type);
        CC_CHECK_EQ(bp1.cells[k].orientation, bp2.cells[k].orientation);
    }
    // Every off-axis cell must have its exact mirror present.
    for (uint32_t k = 0; k < bp1.count; ++k) {
        if (bp1.cells[k].r == 0) continue;
        const auto [mq, mr] = cc::hex_mirror(bp1.cells[k].q, bp1.cells[k].r);
        bool found_mirror = false;
        for (uint32_t j = 0; j < bp1.count; ++j) {
            if (bp1.cells[j].q == mq && bp1.cells[j].r == mr) {
                found_mirror = true;
                break;
            }
        }
        CC_CHECK(found_mirror);
    }

    // 2. Bilateral symmetry near kMaxBodyCells = 32 must NOT insert an unpaired 32nd off-axis cell.
    cc::BodyBlueprint full_raw{};
    full_raw.bilateral_symmetry = true;
    uint8_t fn = 0;
    full_raw.cells[fn++] = {0, 0, cc::CellType::Core, 0, 0};
    // Add 16 connected off-axis cells (1 + 16*2 = 33 > 32), so only 15 full pairs (31 cells) fit!
    for (int8_t q = 0; q < 8; ++q) {
        full_raw.cells[fn++] = {q, 1, cc::CellType::Fat, 0, 0};
        full_raw.cells[fn++] = {q, 2, cc::CellType::Armor, 0, 0};
    }
    full_raw.count = fn;
    const cc::BodyBlueprint bp_full = cc::sanitize_blueprint(full_raw);
    CC_CHECK(bp_full.count <= cc::kMaxBodyCells);
    for (uint32_t k = 0; k < bp_full.count; ++k) {
        if (bp_full.cells[k].r == 0) continue;
        const auto [mq, mr] = cc::hex_mirror(bp_full.cells[k].q, bp_full.cells[k].r);
        bool found_mirror = false;
        for (uint32_t j = 0; j < bp_full.count; ++j) {
            if (bp_full.cells[j].q == mq && bp_full.cells[j].r == mr) {
                found_mirror = true;
                break;
            }
        }
        CC_CHECK(found_mirror);
    }

    // 3. Connected 16-cell straight chain (0,0)..(15,0) must not be truncated at q = 12.
    cc::BodyBlueprint worm_raw{};
    worm_raw.bilateral_symmetry = false;
    worm_raw.count = 16;
    for (uint8_t k = 0; k < 16; ++k) {
        worm_raw.cells[k] = {static_cast<int8_t>(k), 0, (k == 0) ? cc::CellType::Core : cc::CellType::Muscle, 0, 0};
    }
    const cc::BodyBlueprint bp_worm = cc::sanitize_blueprint(worm_raw);
    CC_CHECK_EQ(bp_worm.count, 16U);
    CC_CHECK_EQ(bp_worm.cells[15].q, 15);
}

} // namespace

int main() {
    CC_RUN_TEST(test_all_12_cell_specs);
    CC_RUN_TEST(test_hex_coordinates_and_symmetry);
    CC_RUN_TEST(test_blueprint_sanitization_bfs_and_symmetry);
    CC_RUN_TEST(test_rigid_body_mass_com_inertia_and_drag);
    CC_RUN_TEST(test_disconnection_pruning_and_growth_order);
    CC_RUN_TEST(test_primordial_archetypes_cover_all_12_cell_types);
    CC_RUN_TEST(test_blueprint_sanitization_idempotency_and_max_symmetry);
    return cc_test::summary("test_morphology");
}
