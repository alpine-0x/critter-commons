#include "test_framework.hpp"

#include "cc/morphology.hpp"
#include "cc/rng.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <string>

namespace {

bool segments_bitwise_eq(const cc::SegmentGene& a, const cc::SegmentGene& b) {
    return a.parent_idx == b.parent_idx &&
           a.type == b.type &&
           a.param == b.param &&
           a.attach_u == b.attach_u &&
           a.attach_yaw == b.attach_yaw &&
           a.attach_pitch == b.attach_pitch &&
           a.length == b.length &&
           a.radius_x == b.radius_x &&
           a.radius_y == b.radius_y &&
           a.rest_pitch == b.rest_pitch &&
           a.rest_yaw == b.rest_yaw &&
           a.cpg_amp_pitch == b.cpg_amp_pitch &&
           a.cpg_amp_yaw == b.cpg_amp_yaw &&
           a.cpg_freq_mult == b.cpg_freq_mult &&
           a.cpg_phase == b.cpg_phase &&
           a.cpg_mirror_phase == b.cpg_mirror_phase &&
           a.cpg_water_scale == b.cpg_water_scale &&
           a.gp_channel == b.gp_channel;
}

void test_all_12_organ_specs() {
    CC_CHECK_EQ(cc::kOrganTypeCount, 18U);

    std::set<std::string> names;
    for (uint32_t i = 0; i < cc::kOrganTypeCount; ++i) {
        const auto type = static_cast<cc::OrganType>(i);
        const cc::OrganSpec& sp = cc::organ_spec(type);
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
    CC_CHECK_EQ(names.size(), 18U);

    const auto& armor = cc::organ_spec(cc::OrganType::Armor);
    const auto& fat = cc::organ_spec(cc::OrganType::Fat);
    const auto& spike = cc::organ_spec(cc::OrganType::Spike);
    const auto& core = cc::organ_spec(cc::OrganType::Core);
    const auto& eye = cc::organ_spec(cc::OrganType::Eye);
    const auto& wing = cc::organ_spec(cc::OrganType::Wing);
    CC_CHECK(wing.mass < eye.mass);
    CC_CHECK(wing.max_hp < core.max_hp);

    CC_CHECK(armor.max_hp > core.max_hp);
    CC_CHECK(armor.mass > core.mass * 1.8f);
    CC_CHECK(armor.drag > core.drag * 2.5f);
    CC_CHECK(armor.damage_reduction >= 0.60f);

    CC_CHECK(fat.energy_capacity > core.energy_capacity);
    CC_CHECK(fat.basal_upkeep < core.basal_upkeep);

    CC_CHECK(spike.basal_upkeep > core.basal_upkeep);
    CC_CHECK(eye.mass < core.mass);

    const cc::OrganSpec& fallback = cc::organ_spec(static_cast<cc::OrganType>(99));
    CC_CHECK(fallback.type == cc::OrganType::Core);
}

void test_shape_driven_fin_vs_leg_metrics() {
    // Reference Core matches exact 1.0x OrganSpec calibration.
    cc::SegmentGene ref_core{};
    ref_core = cc::sanitize_segment(ref_core, true);
    CC_CHECK_NEAR(cc::segment_volume_ratio(ref_core), 1.0f, 1e-5f);
    CC_CHECK_NEAR(cc::segment_mass(ref_core), cc::organ_spec(cc::OrganType::Core).mass, 1e-5f);
    CC_CHECK_NEAR(cc::segment_max_hp(ref_core), cc::organ_spec(cc::OrganType::Core).max_hp, 1e-5f);
    CC_CHECK_NEAR(cc::segment_biomass_cost(ref_core), cc::organ_spec(cc::OrganType::Core).biomass_cost, 1e-5f);

    // Flat wide fin vs cylindrical leg of similar volume.
    cc::SegmentGene fin{};
    fin.type = cc::OrganType::Muscle;
    fin.length = 5.0f;
    fin.radius_x = 2.0f;
    fin.radius_y = 0.45f; // Flatness = 4.44

    cc::SegmentGene leg{};
    leg.type = cc::OrganType::Muscle;
    leg.length = 5.0f;
    leg.radius_x = 0.95f;
    leg.radius_y = 0.95f; // Cylindrical, length / (2*r) = 2.63

    CC_CHECK(cc::segment_is_fin_like(fin));
    CC_CHECK(!cc::segment_is_leg_like(fin));
    CC_CHECK(cc::segment_is_leg_like(leg));
    CC_CHECK(!cc::segment_is_fin_like(leg));
    CC_CHECK(cc::segment_fin_area(fin) > cc::segment_fin_area(leg) * 4.0f);
}

void test_blueprint_sanitization_bfs_cycles_and_nan() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    cc::BodyBlueprint raw{};
    raw.bilateral_symmetry = false;
    uint8_t n = 0;

    // 0: Root (forced to Core, parent_idx = -1, NaN dimensions clamped)
    raw.segments[n].parent_idx = 5;
    raw.segments[n].type = cc::OrganType::Spike;
    raw.segments[n].length = nan;
    raw.segments[n].radius_x = inf;
    raw.segments[n].radius_y = -10.0f;
    ++n;

    // 1: Child of node 2 (out-of-order! Node 2 is listed AFTER node 1)
    raw.segments[n].parent_idx = 2;
    raw.segments[n].type = cc::OrganType::Spike;
    raw.segments[n].attach_u = 1.0f;
    raw.segments[n].length = 3.0f;
    ++n;

    // 2: Direct child of root 0 (extra Core -> sanitized to Fat)
    raw.segments[n].parent_idx = 0;
    raw.segments[n].type = cc::OrganType::Core;
    raw.segments[n].attach_u = 1.0f;
    raw.segments[n].length = 4.0f;
    ++n;

    // 3 & 4: Disconnected 2-cycle (3 -> 4 -> 3) must be completely stripped!
    raw.segments[n].parent_idx = 4;
    raw.segments[n].type = cc::OrganType::Venom;
    ++n;
    raw.segments[n].parent_idx = 3;
    raw.segments[n].type = cc::OrganType::Armor;
    ++n;

    // 5: Invalid out-of-range parent index -> stripped!
    raw.segments[n].parent_idx = 20;
    raw.segments[n].type = cc::OrganType::Mouth;
    ++n;

    raw.count = n;
    const cc::BodyBlueprint bp = cc::sanitize_blueprint(raw);

    CC_CHECK_EQ(bp.count, 3U);
    CC_CHECK_EQ(bp.segments[0].parent_idx, -1);
    CC_CHECK(bp.segments[0].type == cc::OrganType::Core);
    CC_CHECK(std::isfinite(bp.segments[0].length) && bp.segments[0].length >= cc::kSegLengthMin);
    CC_CHECK(bp.segments[0].radius_x <= cc::kSegRadiusMax);
    CC_CHECK(bp.segments[0].radius_y >= cc::kSegRadiusMin);

    // BFS topological ordering: parent_idx < idx for every segment >= 1.
    CC_CHECK_EQ(bp.segments[1].parent_idx, 0);
    CC_CHECK(bp.segments[1].type == cc::OrganType::Fat); // Extra Core sanitized to Fat
    CC_CHECK_EQ(bp.segments[2].parent_idx, 1);
    CC_CHECK(bp.segments[2].type == cc::OrganType::Spike);
}

void test_bilateral_symmetry_subtrees_mirror_phase_and_idempotency() {
    cc::BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    uint8_t n = 0;

    // 0: Core
    raw.segments[n++] = cc::sanitize_segment(cc::SegmentGene{}, true);
    // 1: Centerline anterior Mouth (attach_yaw = 0)
    cc::SegmentGene head{};
    head.parent_idx = 0;
    head.type = cc::OrganType::Mouth;
    head.attach_u = 1.0f;
    head.attach_yaw = 0.0f;
    raw.segments[n++] = head;
    // 2: Centerline posterior tail (attach_yaw = pi) - MUST NOT duplicate!
    cc::SegmentGene tail{};
    tail.parent_idx = 0;
    tail.type = cc::OrganType::Muscle;
    tail.attach_u = 0.0f;
    tail.attach_yaw = cc::kPi;
    tail.cpg_amp_yaw = 0.6f;
    raw.segments[n++] = tail;
    // 3: Left upper leg (attach_yaw = +1.3) -> child 4: Left lower leg (attach_yaw = 0)
    cc::SegmentGene upper{};
    upper.parent_idx = 0;
    upper.type = cc::OrganType::Muscle;
    upper.attach_u = 0.7f;
    upper.attach_yaw = 1.3f;
    upper.attach_pitch = -0.5f;
    upper.cpg_amp_yaw = 0.45f;
    upper.cpg_amp_pitch = 0.35f;
    upper.cpg_phase = 0.25f;
    upper.cpg_mirror_phase = cc::kPi * 0.5f; // Arbitrary non-pi phase offset!
    raw.segments[n++] = upper;

    cc::SegmentGene lower{};
    lower.parent_idx = 3;
    lower.type = cc::OrganType::Grip;
    lower.attach_u = 1.0f;
    lower.attach_yaw = 0.1f;
    lower.attach_pitch = -0.4f;
    lower.cpg_amp_yaw = 0.25f;
    lower.cpg_phase = 0.8f;
    lower.cpg_mirror_phase = cc::kPi;
    raw.segments[n++] = lower;

    // 5: Unpaired RIGHT-only Eye (attach_yaw = -0.5) -> should ALSO mirror to Left (+0.5)!
    cc::SegmentGene r_eye{};
    r_eye.parent_idx = 0;
    r_eye.type = cc::OrganType::Eye;
    r_eye.attach_u = 0.9f;
    r_eye.attach_yaw = -0.5f;
    r_eye.cpg_phase = 1.0f;
    r_eye.cpg_mirror_phase = 0.4f;
    raw.segments[n++] = r_eye;

    raw.count = n;

    // Expected: Core + head + tail (3 centerline) + (upper+lower)*2 (4) + eye*2 (2) = 9 segments.
    const cc::BodyBlueprint bp1 = cc::sanitize_blueprint(raw);
    CC_CHECK_EQ(bp1.count, 9U);

    // Strict idempotency: sanitizing again produces bitwise-identical result!
    const cc::BodyBlueprint bp2 = cc::sanitize_blueprint(bp1);
    CC_CHECK_EQ(bp1.count, bp2.count);
    for (uint32_t k = 0; k < bp1.count; ++k) {
        CC_CHECK(segments_bitwise_eq(bp1.segments[k], bp2.segments[k]));
    }

    // Verify mirror pairing involution, negated yaw / cpg_amp_yaw, and exact phase offset.
    const auto sides = cc::compute_segment_sides(bp1);
    uint32_t left_cnt = 0, right_cnt = 0, center_cnt = 0;
    for (uint32_t k = 0; k < bp1.count; ++k) {
        if (sides[k] == 0) {
            ++center_cnt;
            CC_CHECK_EQ(cc::find_mirror_segment(bp1, k), -1);
        } else {
            if (sides[k] > 0) ++left_cnt;
            else ++right_cnt;
            const int8_t m = cc::find_mirror_segment(bp1, k);
            CC_CHECK(m >= 1 && static_cast<uint32_t>(m) < bp1.count && static_cast<uint32_t>(m) != k);
            CC_CHECK_EQ(cc::find_mirror_segment(bp1, static_cast<uint32_t>(m)), static_cast<int8_t>(k));
            CC_CHECK_EQ(sides[static_cast<uint32_t>(m)], -sides[k]);
            if (sides[k] > 0) {
                const auto& ls = bp1.segments[k];
                const auto& rs = bp1.segments[static_cast<uint32_t>(m)];
                CC_CHECK(ls.type == rs.type);
                CC_CHECK_NEAR(cc::wrap_angle(ls.attach_yaw + rs.attach_yaw), 0.0f, 1e-5f);
                CC_CHECK_NEAR(ls.cpg_amp_yaw + rs.cpg_amp_yaw, 0.0f, 1e-5f);
                CC_CHECK_NEAR(cc::wrap_angle(rs.cpg_phase - (ls.cpg_phase + ls.cpg_mirror_phase)), 0.0f, 1e-5f);
            }
        }
    }
    CC_CHECK_EQ(center_cnt, 3U);
    CC_CHECK_EQ(left_cnt, 3U);
    CC_CHECK_EQ(right_cnt, 3U);

    // Bilateral cap test: adding 15 lateral branches (1 + 30 > 24) must NEVER emit an unpaired lateral segment!
    cc::BodyBlueprint cap_raw{};
    cap_raw.bilateral_symmetry = true;
    cap_raw.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    uint8_t cn = 1;
    for (int i = 0; i < 15 && cn < cc::kMaxBodySegments; ++i) {
        cc::SegmentGene s{};
        s.parent_idx = 0;
        s.type = cc::OrganType::Muscle;
        s.attach_u = static_cast<float>(i) / 15.0f;
        s.attach_yaw = 1.2f;
        cap_raw.segments[cn++] = s;
    }
    cap_raw.count = cn;
    const cc::BodyBlueprint bp_cap = cc::sanitize_blueprint(cap_raw);
    CC_CHECK(bp_cap.count <= cc::kMaxBodySegments);
    const auto cap_sides = cc::compute_segment_sides(bp_cap);
    for (uint32_t k = 1; k < bp_cap.count; ++k) {
        if (cap_sides[k] != 0) {
            const int8_t mk = cc::find_mirror_segment(bp_cap, k);
            CC_CHECK(mk >= 1 && static_cast<uint32_t>(mk) < bp_cap.count);
        }
    }
}

void test_3d_mass_com_inertia_and_fin_area() {
    const float drag_scale = 1.4f;

    cc::BodyBlueprint single{};
    single.count = 1;
    single.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    single = cc::sanitize_blueprint(single);

    cc::BodyState b1{};
    cc::init_body_state(b1, single, 0, drag_scale);
    CC_CHECK_NEAR(b1.total_mass, cc::organ_spec(cc::OrganType::Core).mass, 1e-5f);
    CC_CHECK_NEAR(b1.com.x, 0.0f, 1e-5f);
    CC_CHECK_NEAR(b1.com.y, 0.0f, 1e-5f);
    CC_CHECK_NEAR(b1.com.z, 0.0f, 1e-5f);
    CC_CHECK(b1.inertia_diag.x > 0.0f && b1.inertia_diag.y > 0.0f && b1.inertia_diag.z > 0.0f);
    CC_CHECK_NEAR(b1.total_inertia, b1.inertia_diag.z, 1e-5f);
    CC_CHECK_NEAR(b1.total_drag, drag_scale, 1e-4f);

    // Asymmetric 2-segment body: Core + heavy Armor mounted anteriorly (+X) and slightly upward (+Z).
    cc::BodyBlueprint asym{};
    asym.count = 2;
    asym.segments[0] = single.segments[0];
    cc::SegmentGene arm{};
    arm.parent_idx = 0;
    arm.type = cc::OrganType::Armor;
    arm.attach_u = 1.0f;
    arm.attach_pitch = 0.4f;
    arm.length = 4.5f;
    arm.radius_x = 1.8f;
    arm.radius_y = 1.8f;
    asym.segments[1] = arm;
    asym = cc::sanitize_blueprint(asym);

    cc::BodyState b2{};
    cc::init_body_state(b2, asym, 0, drag_scale);
    CC_CHECK(b2.total_mass > b1.total_mass * 2.5f);
    CC_CHECK(b2.com.x > 1.5f);
    CC_CHECK(b2.com.z > 0.3f);
    CC_CHECK(b2.inertia_diag.z > b1.inertia_diag.z);
    CC_CHECK(b2.total_drag > b1.total_drag);
    CC_CHECK(b2.bounding_radius > b1.bounding_radius);
}

void test_forward_kinematics_cpg_gp_channels_and_tip_velocity() {
    const cc::BodyBlueprint bp = cc::make_quadruped_grazer_blueprint();
    cc::BodyState body{};
    cc::init_body_state(body, bp, 0, 1.4f);

    const cc::Vec3 root_pos{120.0f, 240.0f, 55.0f};
    const cc::Quat root_orient = cc::Quat::from_euler_yxz(0.65f, 0.20f, -0.15f);

    // First FK evaluation initializes poses with zero tip velocity.
    cc::SegmentWorldWorkspace wp{};
    cc::evaluate_segment_poses(body, bp, root_pos, root_orient, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f / 60.0f, &wp, false);

    for (uint32_t k = 0; k < bp.count; ++k) {
        const auto& seg = bp.segments[k];
        const auto& pose = wp[k];
        // Exact segment length invariant in world space.
        CC_CHECK_NEAR((pose.tip_pos - pose.joint_pos).length(), seg.length, 1e-4f);
        CC_CHECK_NEAR(pose.tip_vel.length(), 0.0f, 1e-6f);
        // Exact parent-child attachment continuity in world space.
        if (k >= 1U) {
            const auto& ppose = wp[static_cast<uint32_t>(seg.parent_idx)];
            const cc::Vec3 expected_joint = ppose.joint_pos + (ppose.tip_pos - ppose.joint_pos) * seg.attach_u;
            CC_CHECK_NEAR((pose.joint_pos - expected_joint).length(), 0.0f, 1e-4f);
        }
    }

    // Second FK evaluation at advanced gait phase produces accurate non-zero tip velocity for CPG limbs.
    std::array<cc::Vec3, cc::kMaxBodySegments> prev_tips{};
    for (uint32_t k = 0; k < bp.count; ++k) {
        prev_tips[k] = wp[k].tip_pos;
    }
    const float dt = 1.0f / 60.0f;
    cc::evaluate_segment_poses(body, bp, root_pos, root_orient, 0.25f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, dt, &wp, true);

    bool saw_moving_limb = false;
    for (uint32_t k = 1; k < bp.count; ++k) {
        const cc::Vec3 expected_vel = (wp[k].tip_pos - prev_tips[k]) / dt;
        CC_CHECK_NEAR((wp[k].tip_vel - expected_vel).length(), 0.0f, 1e-3f);
        if (bp.segments[k].type == cc::OrganType::Muscle && wp[k].tip_vel.length() > 1.0f) {
            saw_moving_limb = true;
        }
    }
    CC_CHECK(saw_moving_limb);

    // Verify anti-phase left/right leg pitch lift & water_scale blending & gp_channel modulation.
    cc::BodyBlueprint test_bp{};
    test_bp.bilateral_symmetry = true;
    test_bp.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    cc::SegmentGene leg{};
    leg.parent_idx = 0;
    leg.type = cc::OrganType::Muscle;
    leg.attach_u = 0.5f;
    leg.attach_yaw = 1.5f;
    leg.cpg_amp_pitch = 0.4f;
    leg.cpg_amp_yaw = 0.5f;
    leg.cpg_phase = 0.0f;
    leg.cpg_mirror_phase = cc::kPi; // Anti-phase
    leg.cpg_water_scale = 2.0f;
    leg.gp_channel = 1U;            // Responds to pitch_jump
    test_bp.segments[1] = leg;

    cc::SegmentGene claw{};
    claw.parent_idx = 0;
    claw.type = cc::OrganType::Spike;
    claw.attach_u = 1.0f;
    claw.attach_yaw = 0.0f;
    claw.gp_channel = 2U;           // Responds to limb_action
    test_bp.segments[2] = claw;
    test_bp.count = 3;
    test_bp = cc::sanitize_blueprint(test_bp);

    cc::BodyState bs_land{}, bs_water{}, bs_gp{};
    cc::init_body_state(bs_land, test_bp);
    cc::init_body_state(bs_water, test_bp);
    cc::init_body_state(bs_gp, test_bp);

    cc::SegmentWorldWorkspace wp_land{}, wp_water{}, wp_gp{};
    cc::evaluate_segment_poses(bs_land, test_bp, {}, cc::Quat::identity(), 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, &wp_land);
    cc::evaluate_segment_poses(bs_water, test_bp, {}, cc::Quat::identity(), 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, &wp_water);
    cc::evaluate_segment_poses(bs_gp, test_bp, {}, cc::Quat::identity(), 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, &wp_gp);

    uint32_t idx_l = 99, idx_r = 99, idx_claw = 99;
    for (uint32_t k = 1; k < test_bp.count; ++k) {
        if (test_bp.segments[k].type == cc::OrganType::Muscle) {
            if (bs_land.segment_side[k] > 0) idx_l = k;
            else idx_r = k;
        } else if (test_bp.segments[k].type == cc::OrganType::Spike) {
            idx_claw = k;
        }
    }
    CC_CHECK(idx_l < test_bp.count && idx_r < test_bp.count && idx_claw < test_bp.count);
    // At phase=0 with anti-phase mirror_phase=pi: left pitch is +0.4, right pitch is -0.4!
    CC_CHECK_NEAR(wp_land[idx_l].joint_pitch, 0.4f, 1e-4f);
    CC_CHECK_NEAR(wp_land[idx_r].joint_pitch, -0.4f, 1e-4f);
    // Underwater (cpg_water_scale = 2.0): amplitude doubles to +0.8 / -0.8!
    CC_CHECK_NEAR(wp_water[idx_l].joint_pitch, 0.8f, 1e-4f);
    CC_CHECK_NEAR(wp_water[idx_r].joint_pitch, -0.8f, 1e-4f);
    // GP channels modulate joints even when gait_drive == 0!
    CC_CHECK(wp_gp[idx_l].joint_pitch > 0.5f);
    CC_CHECK(wp_gp[idx_claw].joint_pitch > 0.4f);
}

void test_severing_pruning_and_growth_order() {
    cc::BodyBlueprint raw{};
    raw.bilateral_symmetry = false;
    raw.count = 5;
    raw.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);

    cc::SegmentGene s1{}; s1.parent_idx = 0; s1.type = cc::OrganType::Muscle; s1.attach_u = 1.0f;
    cc::SegmentGene s2{}; s2.parent_idx = 1; s2.type = cc::OrganType::Spike;  s2.attach_u = 1.0f;
    cc::SegmentGene s3{}; s3.parent_idx = 2; s3.type = cc::OrganType::Venom;  s3.attach_u = 1.0f;
    cc::SegmentGene s4{}; s4.parent_idx = 0; s4.type = cc::OrganType::Eye;    s4.attach_u = 0.8f; s4.attach_yaw = 0.5f;
    raw.segments[1] = s1;
    raw.segments[2] = s2;
    raw.segments[3] = s3;
    raw.segments[4] = s4;

    const cc::BodyBlueprint bp = cc::sanitize_blueprint(raw);
    CC_CHECK_EQ(bp.count, 5U);

    cc::BodyState b{};
    cc::init_body_state(b, bp, 0, 1.4f);
    CC_CHECK_EQ(b.grown_count, 5U);

    uint32_t idx_m = 99, idx_s = 99, idx_v = 99, idx_e = 99;
    for (uint32_t k = 1; k < bp.count; ++k) {
        if (bp.segments[k].type == cc::OrganType::Muscle) idx_m = k;
        if (bp.segments[k].type == cc::OrganType::Spike) idx_s = k;
        if (bp.segments[k].type == cc::OrganType::Venom) idx_v = k;
        if (bp.segments[k].type == cc::OrganType::Eye) idx_e = k;
    }
    CC_CHECK(idx_m < 5U && idx_s < 5U && idx_v < 5U && idx_e < 5U);

    // Sever upper limb Muscle: Spike and Venom distal subtree must detach and return exact biomass!
    b.grown_mask &= ~(1U << idx_m);
    b.segment_hp[idx_m] = 0.0f;

    float detached_bio = 0.0f;
    const uint32_t pruned = cc::prune_disconnected_segments(b, bp, detached_bio);
    CC_CHECK_EQ(pruned, 2U);
    const float expected_bio =
        cc::segment_biomass_cost(bp.segments[idx_s]) +
        cc::segment_biomass_cost(bp.segments[idx_v]);
    CC_CHECK_NEAR(detached_bio, expected_bio, 1e-5f);

    CC_CHECK(b.is_segment_grown(0));
    CC_CHECK(b.is_segment_grown(idx_e));
    CC_CHECK(!b.is_segment_grown(idx_m));
    CC_CHECK(!b.is_segment_grown(idx_s));
    CC_CHECK(!b.is_segment_grown(idx_v));

    // Next eligible growth segment must be proximal Muscle (parent = Core), NOT distal Spike/Venom.
    CC_CHECK_EQ(cc::find_next_growth_segment(b, bp), idx_m);
}

void test_all_8_archetypes_and_aquatic_seed() {
    std::array<uint32_t, cc::kOrganTypeCount> seen{};
    uint32_t aquatic_cnt = 0, amphib_cnt = 0, terrestrial_cnt = 0;

    for (uint32_t a = 0; a < cc::kArchetypeCount; ++a) {
        const cc::BodyBlueprint bp = cc::make_archetype_blueprint(a);
        const cc::BodyBlueprint bp_re = cc::sanitize_blueprint(bp);
        const cc::PhysiologyTraits tr = cc::make_archetype_traits(a);

        CC_CHECK(bp.count >= 5U && bp.count <= cc::kMaxBodySegments);
        CC_CHECK_EQ(bp.count, bp_re.count);
        CC_CHECK(bp.segments[0].type == cc::OrganType::Core);
        CC_CHECK_EQ(bp.segments[0].parent_idx, -1);

        for (uint32_t k = 0; k < bp.count; ++k) {
            CC_CHECK(segments_bitwise_eq(bp.segments[k], bp_re.segments[k]));
            if (k >= 1U) {
                CC_CHECK(bp.segments[k].parent_idx >= 0 && static_cast<uint32_t>(bp.segments[k].parent_idx) < k);
            }
            ++seen[static_cast<uint8_t>(bp.segments[k].type)];
        }

        if (tr.aquatic_terrestrial < 0.25f) ++aquatic_cnt;
        else if (tr.aquatic_terrestrial <= 0.65f) ++amphib_cnt;
        else ++terrestrial_cnt;

        // Verify BodyState & FK evaluate cleanly with finite values.
        cc::BodyState bs{};
        cc::init_body_state(bs, bp);
        cc::evaluate_segment_poses(bs, bp, {10, 20, 30}, cc::Quat::identity(), 1.2f, 0.8f, 0.2f, 0.1f, 0.1f, 0.5f);
        CC_CHECK(std::isfinite(bs.total_mass) && bs.total_mass > 0.0f);
        CC_CHECK(std::isfinite(bs.total_fin_area) && bs.total_fin_area > 0.0f);
    }

    // All 12 OrganTypes must be covered across the 8 primordial archetypes.
    for (uint32_t t = 0; t < cc::kOrganTypeCount; ++t) {
        CC_CHECK(seen[t] > 0U);
    }
    CC_CHECK(aquatic_cnt >= 2U && amphib_cnt >= 2U && terrestrial_cnt >= 3U);

    // Aquatic Grazer should have fin-like segments; Quadruped Grazer should have leg-like segments.
    const auto aq_g = cc::make_aquatic_grazer_blueprint();
    const auto q_g = cc::make_quadruped_grazer_blueprint();
    bool has_fin = false, has_leg = false;
    for (uint32_t k = 1; k < aq_g.count; ++k) {
        if (cc::segment_is_fin_like(aq_g.segments[k])) has_fin = true;
    }
    for (uint32_t k = 1; k < q_g.count; ++k) {
        if (cc::segment_is_leg_like(q_g.segments[k])) has_leg = true;
    }
    CC_CHECK(has_fin);
    CC_CHECK(has_leg);

    // Aquatic-origin seed check.
    const auto seed_bp = cc::make_aquatic_origin_seed_blueprint();
    const auto seed_tr = cc::make_aquatic_origin_seed_traits();
    CC_CHECK(seed_bp.count >= 4U && seed_bp.count <= cc::kMaxBodySegments);
    CC_CHECK(seed_tr.aquatic_terrestrial < 0.25f);
}

void test_edge_cases_bounds_nan_and_new_growth_velocity() {
    // 1. count == 0 and count > kMaxBodySegments sanitize safely to valid trees.
    cc::BodyBlueprint empty_bp{};
    empty_bp.count = 0;
    const cc::BodyBlueprint san_empty = cc::sanitize_blueprint(empty_bp);
    CC_CHECK_EQ(san_empty.count, 1U);
    CC_CHECK(san_empty.segments[0].type == cc::OrganType::Core);
    CC_CHECK_EQ(san_empty.segments[0].parent_idx, -1);

    cc::BodyBlueprint over_bp{};
    over_bp.bilateral_symmetry = false;
    over_bp.count = 200;
    over_bp.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    for (uint32_t k = 1; k < cc::kMaxBodySegments; ++k) {
        over_bp.segments[k].parent_idx = 0;
        over_bp.segments[k].type = cc::OrganType::Muscle;
    }
    const cc::BodyBlueprint san_over = cc::sanitize_blueprint(over_bp);
    CC_CHECK_EQ(san_over.count, cc::kMaxBodySegments);

    // 2. evaluate_segment_poses with NaN inputs & zero Quat stays 100% finite.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const cc::BodyBlueprint qg = cc::make_quadruped_grazer_blueprint();
    cc::BodyState bs{};
    cc::SegmentWorldWorkspace nan_wp{};
    cc::init_body_state(bs, qg, 2U, 1.4f);
    cc::evaluate_segment_poses(bs, qg, {nan, nan, nan}, cc::Quat{0, 0, 0, 0}, nan, nan, nan, nan, nan, nan, nan, &nan_wp);
    for (uint32_t k = 0; k < qg.count; ++k) {
        CC_CHECK(std::isfinite(nan_wp[k].joint_pos.x) && std::isfinite(nan_wp[k].joint_pos.y) && std::isfinite(nan_wp[k].joint_pos.z));
        CC_CHECK(std::isfinite(nan_wp[k].tip_pos.x) && std::isfinite(nan_wp[k].tip_pos.y) && std::isfinite(nan_wp[k].tip_pos.z));
        CC_CHECK(std::isfinite(nan_wp[k].tip_vel.x) && std::isfinite(nan_wp[k].tip_vel.y) && std::isfinite(nan_wp[k].tip_vel.z));
    }

    // 3. Newly-grown segment far from origin must NOT produce a phantom tip_vel spike!
    cc::BodyState grow_bs{};
    cc::SegmentWorldWorkspace grow_wp{};
    cc::init_body_state(grow_bs, qg, 2U, 1.4f);
    const cc::Vec3 far_pos{500.0f, 600.0f, 120.0f};
    cc::evaluate_segment_poses(grow_bs, qg, far_pos, cc::Quat::identity(), 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f / 60.0f, &grow_wp, false);
    const uint32_t next_seg = cc::find_next_growth_segment(grow_bs, qg);
    CC_CHECK(next_seg >= 2U && next_seg < qg.count);
    grow_bs.grown_mask |= (1U << next_seg);
    grow_bs.segment_hp[next_seg] = cc::segment_max_hp(qg.segments[next_seg]);
    (void)cc::recompute_body_physics(grow_bs, qg, 1.4f);
    cc::evaluate_segment_poses(grow_bs, qg, far_pos, cc::Quat::identity(), 0.05f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f / 60.0f, &grow_wp, true);
    CC_CHECK_NEAR(grow_wp[next_seg].tip_vel.length(), 0.0f, 1e-5f);
}

void test_disconnected_segment_no_teleport_and_3d_symmetry_invariants() {
    // 1. Orphaned grown segments awaiting prune_disconnected_segments must NOT teleport onto Core or spike tip_vel!
    cc::BodyBlueprint chain{};
    chain.bilateral_symmetry = false;
    chain.count = 4;
    chain.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    for (uint32_t k = 1; k < 4; ++k) {
        cc::SegmentGene s{};
        s.parent_idx = static_cast<int8_t>(k - 1U);
        s.type = (k == 1U) ? cc::OrganType::Muscle : ((k == 2U) ? cc::OrganType::Spike : cc::OrganType::Venom);
        s.attach_u = 1.0f;
        s.length = 4.5f;
        chain.segments[k] = s;
    }
    chain = cc::sanitize_blueprint(chain);

    cc::BodyState bs{};
    cc::SegmentWorldWorkspace chain_wp{};
    cc::init_body_state(bs, chain, 0, 1.4f);
    const cc::Vec3 pos{200.0f, 300.0f, 40.0f};
    cc::evaluate_segment_poses(bs, chain, pos, cc::Quat::identity(), 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f / 60.0f, &chain_wp, false);

    // Sever segment 1 mid-tick while bits 2 and 3 are still set in grown_mask!
    bs.grown_mask &= ~(1U << 1U);
    bs.segment_hp[1] = 0.0f;

    cc::evaluate_segment_poses(bs, chain, pos, cc::Quat::identity(), 0.1f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f / 60.0f, &chain_wp, true);
    // Segments 2 and 3 must be cleanly zeroed (NOT teleported to pos with massive tip_vel).
    CC_CHECK_NEAR(chain_wp[2].joint_pos.length(), 0.0f, 1e-6f);
    CC_CHECK_NEAR(chain_wp[2].tip_pos.length(), 0.0f, 1e-6f);
    CC_CHECK_NEAR(chain_wp[2].tip_vel.length(), 0.0f, 1e-6f);
    CC_CHECK_NEAR(chain_wp[3].joint_pos.length(), 0.0f, 1e-6f);
    CC_CHECK_NEAR(chain_wp[3].tip_pos.length(), 0.0f, 1e-6f);
    CC_CHECK_NEAR(chain_wp[3].tip_vel.length(), 0.0f, 1e-6f);

    // recompute_body_physics must exclude disconnected segments from mass/inertia while leaving grown_mask for pruning.
    (void)cc::recompute_body_physics(bs, chain, 1.4f);
    CC_CHECK_NEAR(bs.total_mass, cc::segment_mass(chain.segments[0]), 1e-5f);
    CC_CHECK_EQ(bs.grown_count, 1U);
    float detached_bio = 0.0f;
    CC_CHECK_EQ(cc::prune_disconnected_segments(bs, chain, detached_bio), 2U);
    CC_CHECK_NEAR(
        detached_bio,
        cc::segment_biomass_cost(chain.segments[2]) + cc::segment_biomass_cost(chain.segments[3]),
        1e-5f
    );

    // 2. Centerline gp_channel == 2 segments must stay strictly on the sagittal plane (joint_yaw == 0, local_tip.y == 0).
    for (uint32_t arch : {1U, 4U, 6U, 7U}) {
        const cc::BodyBlueprint bp = cc::make_archetype_blueprint(arch);
        cc::BodyState st{};
        cc::SegmentWorldWorkspace st_wp{};
        cc::init_body_state(st, bp, 0, 1.4f);
        cc::evaluate_segment_poses(st, bp, {}, cc::Quat::identity(), 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, &st_wp);
        bool saw_center_gp2 = false;
        for (uint32_t k = 1; k < bp.count; ++k) {
            if (st.segment_side[k] == 0 && bp.segments[k].gp_channel == 2U) {
                saw_center_gp2 = true;
                CC_CHECK_NEAR(st_wp[k].joint_yaw, 0.0f, 1e-6f);
                CC_CHECK_NEAR(st.poses[k].local_tip.y, 0.0f, 1e-5f);
            }
        }
        CC_CHECK(saw_center_gp2);
    }

    // 3. Exact 3D XZ-plane reflection symmetry of depth-2 bilateral limbs under active in-phase CPG + GP limb_action.
    cc::BodyBlueprint sym_chain{};
    sym_chain.bilateral_symmetry = true;
    sym_chain.count = 3;
    sym_chain.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    sym_chain.segments[1].parent_idx = 0;
    sym_chain.segments[1].type = cc::OrganType::Muscle;
    sym_chain.segments[1].attach_u = 0.7f;
    sym_chain.segments[1].attach_yaw = 1.2f;
    sym_chain.segments[1].attach_pitch = -0.35f;
    sym_chain.segments[1].rest_yaw = 0.2f;
    sym_chain.segments[1].rest_pitch = -0.25f;
    sym_chain.segments[1].cpg_amp_yaw = 0.45f;
    sym_chain.segments[1].cpg_amp_pitch = 0.30f;
    sym_chain.segments[1].cpg_mirror_phase = 0.0f; // In-phase
    sym_chain.segments[1].gp_channel = 2U;
    sym_chain.segments[2].parent_idx = 1;
    sym_chain.segments[2].type = cc::OrganType::Spike;
    sym_chain.segments[2].attach_u = 1.0f;
    sym_chain.segments[2].attach_yaw = -0.35f;
    sym_chain.segments[2].attach_pitch = -0.20f;
    sym_chain.segments[2].cpg_amp_yaw = 0.25f;
    sym_chain.segments[2].cpg_mirror_phase = 0.0f;
    sym_chain.segments[2].gp_channel = 2U;
    sym_chain = cc::sanitize_blueprint(sym_chain);

    cc::BodyState sym_bs{};
    cc::init_body_state(sym_bs, sym_chain, 0, 1.4f);
    cc::evaluate_segment_poses(sym_bs, sym_chain, {}, cc::Quat::identity(), 0.7f, 0.9f, 0.0f, 0.3f, 0.8f, 0.4f);
    for (uint32_t k = 1; k < sym_chain.count; ++k) {
        if (sym_bs.segment_side[k] > 0) {
            const int8_t m = cc::find_mirror_segment(sym_chain, k);
            CC_CHECK(m >= 1);
            const auto& pl = sym_bs.poses[k];
            const auto& pr = sym_bs.poses[static_cast<uint32_t>(m)];
            CC_CHECK_NEAR(pl.local_joint.x, pr.local_joint.x, 1e-4f);
            CC_CHECK_NEAR(pl.local_joint.y, -pr.local_joint.y, 1e-4f);
            CC_CHECK_NEAR(pl.local_joint.z, pr.local_joint.z, 1e-4f);
            CC_CHECK_NEAR(pl.local_tip.x, pr.local_tip.x, 1e-4f);
            CC_CHECK_NEAR(pl.local_tip.y, -pr.local_tip.y, 1e-4f);
            CC_CHECK_NEAR(pl.local_tip.z, pr.local_tip.z, 1e-4f);
        }
    }

    // 4. Exact 3D ellipsoid principal inertia: slender body rolls far easier than it yaws/pitches.
    cc::BodyBlueprint slender{};
    slender.count = 1;
    slender.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    slender.segments[0].length = 12.0f;
    slender.segments[0].radius_x = 1.0f;
    slender.segments[0].radius_y = 1.0f;
    slender = cc::sanitize_blueprint(slender);
    cc::BodyState sbs{};
    cc::init_body_state(sbs, slender, 0, 1.4f);
    CC_CHECK(sbs.inertia_diag.x < sbs.inertia_diag.z * 0.25f);
    CC_CHECK_NEAR(sbs.inertia_diag.y, sbs.inertia_diag.z, 1e-4f);
}

void test_adversarial_mirror_disambiguation_and_fuzz() {
    // 1. Two coincident lateral limbs with identical (type, attach_u, attach_yaw, attach_pitch, length)
    //    but distinct shapes (fin vs leg) & distinct children (Spike vs Grip), right twins swapped!
    cc::BodyBlueprint amb{};
    amb.bilateral_symmetry = true;
    amb.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);

    cc::SegmentGene l1{};
    l1.parent_idx = 0; l1.type = cc::OrganType::Muscle;
    l1.attach_u = 0.5f; l1.attach_yaw = 1.0f; l1.attach_pitch = -0.3f;
    l1.length = 4.5f; l1.radius_x = 2.6f; l1.radius_y = 0.45f; // Flat fin
    l1.cpg_phase = 0.1f; l1.cpg_mirror_phase = 0.0f;

    cc::SegmentGene l2{};
    l2.parent_idx = 0; l2.type = cc::OrganType::Muscle;
    l2.attach_u = 0.5f; l2.attach_yaw = 1.0f; l2.attach_pitch = -0.3f;
    l2.length = 4.5f; l2.radius_x = 0.85f; l2.radius_y = 0.85f; // Round leg
    l2.cpg_phase = 2.2f; l2.cpg_mirror_phase = cc::kPi;

    // Deliberately list R2 BEFORE R1!
    amb.segments[1] = l1;
    amb.segments[2] = l2;
    amb.segments[3] = cc::make_mirrored_segment(l2, 0, +1);
    amb.segments[4] = cc::make_mirrored_segment(l1, 0, +1);
    cc::SegmentGene c1{}; c1.parent_idx = 1; c1.type = cc::OrganType::Spike; c1.attach_u = 1.0f;
    cc::SegmentGene c2{}; c2.parent_idx = 2; c2.type = cc::OrganType::Grip;  c2.attach_u = 1.0f;
    amb.segments[5] = c1;
    amb.segments[6] = c2;
    amb.segments[7] = cc::make_mirrored_segment(c2, 3, +1);
    amb.segments[8] = cc::make_mirrored_segment(c1, 4, +1);
    amb.count = 9;

    const auto amb_sides = cc::compute_segment_sides(amb);
    for (uint32_t k = 1; k < amb.count; ++k) {
        const int8_t m = cc::find_mirror_segment(amb, k);
        CC_CHECK(m >= 1 && static_cast<uint32_t>(m) < amb.count);
        CC_CHECK_EQ(cc::find_mirror_segment(amb, static_cast<uint32_t>(m)), static_cast<int8_t>(k));
        CC_CHECK_EQ(amb_sides[static_cast<uint32_t>(m)], -amb_sides[k]);
        CC_CHECK(amb.segments[k].type == amb.segments[static_cast<uint32_t>(m)].type);
        CC_CHECK_NEAR(amb.segments[k].radius_x, amb.segments[static_cast<uint32_t>(m)].radius_x, 1e-5f);
    }

    // 2. Deep chain of depth 23 + bilateral symmetry toggle (true -> false -> true).
    cc::BodyBlueprint deep{};
    deep.bilateral_symmetry = false;
    deep.count = cc::kMaxBodySegments;
    deep.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    for (uint32_t k = 1; k < cc::kMaxBodySegments; ++k) {
        deep.segments[k].parent_idx = static_cast<int8_t>(k - 1U);
        deep.segments[k].type = cc::OrganType::Muscle;
        deep.segments[k].attach_u = 1.0f;
        deep.segments[k].attach_yaw = (k == 1U) ? 1.1f : 0.0f;
    }
    const cc::BodyBlueprint deep_asym = cc::sanitize_blueprint(deep);
    CC_CHECK_EQ(deep_asym.count, cc::kMaxBodySegments);
    cc::BodyBlueprint deep_sym_raw = deep_asym;
    deep_sym_raw.bilateral_symmetry = true;
    const cc::BodyBlueprint deep_sym = cc::sanitize_blueprint(deep_sym_raw);
    CC_CHECK_EQ(deep_sym.count, 23U); // 1 Core + 11 left + 11 right
    cc::BodyBlueprint toggled = deep_sym;
    toggled.bilateral_symmetry = false;
    toggled = cc::sanitize_blueprint(toggled);
    toggled.bilateral_symmetry = true;
    toggled = cc::sanitize_blueprint(toggled);
    CC_CHECK_EQ(toggled.count, deep_sym.count);
    for (uint32_t k = 0; k < deep_sym.count; ++k) {
        CC_CHECK(segments_bitwise_eq(toggled.segments[k], deep_sym.segments[k]));
    }

    // 3. 300-iteration fuzz of adversarial non-canonical trees checking strict idempotency & mirror involution.
    cc::Rng rng(0xF0221234ULL);
    for (int iter = 0; iter < 300; ++iter) {
        cc::BodyBlueprint raw{};
        raw.bilateral_symmetry = rng.chance(0.75f);
        raw.count = static_cast<uint8_t>(1U + rng.range_u32(cc::kMaxBodySegments));
        raw.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
        for (uint32_t k = 1; k < raw.count; ++k) {
            cc::SegmentGene s{};
            s.parent_idx = static_cast<int8_t>(rng.range_u32(k));
            s.type = static_cast<cc::OrganType>(1U + rng.range_u32(cc::kOrganTypeCount - 1U));
            s.param = static_cast<uint8_t>(rng.range_u32(5U));
            s.attach_u = rng.uniform_f32(-0.2f, 1.2f);
            const uint32_t ymode = rng.range_u32(5U);
            if (ymode == 0U) s.attach_yaw = 0.0f;
            else if (ymode == 1U) s.attach_yaw = cc::kPi;
            else if (ymode == 2U) s.attach_yaw = -cc::kPi;
            else if (ymode == 3U) s.attach_yaw = rng.uniform_f32(-0.05f, 0.05f);
            else s.attach_yaw = rng.uniform_f32(-cc::kPi, cc::kPi);
            s.attach_pitch = rng.uniform_f32(-2.0f, 2.0f);
            s.length = rng.uniform_f32(0.5f, 18.0f);
            s.radius_x = rng.uniform_f32(0.1f, 7.0f);
            s.radius_y = rng.uniform_f32(0.1f, 7.0f);
            s.rest_pitch = rng.uniform_f32(-2.0f, 2.0f);
            s.rest_yaw = rng.chance(0.5f) ? 0.0f : rng.uniform_f32(-2.0f, 2.0f);
            s.cpg_amp_pitch = rng.uniform_f32(-1.5f, 1.5f);
            s.cpg_amp_yaw = rng.uniform_f32(-1.5f, 1.5f);
            s.cpg_freq_mult = rng.uniform_f32(0.1f, 5.0f);
            s.cpg_phase = rng.uniform_f32(-4.0f, 4.0f);
            s.cpg_mirror_phase = rng.chance(0.4f) ? (rng.chance(0.5f) ? cc::kPi : -cc::kPi) : rng.uniform_f32(-cc::kPi, cc::kPi);
            s.cpg_water_scale = rng.uniform_f32(0.0f, 3.0f);
            s.gp_channel = static_cast<uint8_t>(rng.range_u32(5U));
            raw.segments[k] = s;
        }

        const cc::BodyBlueprint bp1 = cc::sanitize_blueprint(raw);
        const cc::BodyBlueprint bp2 = cc::sanitize_blueprint(bp1);
        CC_CHECK(bp1.count >= 1U && bp1.count <= cc::kMaxBodySegments);
        CC_CHECK_EQ(bp1.count, bp2.count);

        const auto sides = cc::compute_segment_sides(bp1);
        for (uint32_t k = 0; k < bp1.count; ++k) {
            CC_CHECK(segments_bitwise_eq(bp1.segments[k], bp2.segments[k]));
            CC_CHECK(segments_bitwise_eq(bp1.segments[k], cc::sanitize_segment(bp1.segments[k], k == 0U)));
            if (k >= 1U) {
                CC_CHECK(bp1.segments[k].parent_idx >= 0 && static_cast<uint32_t>(bp1.segments[k].parent_idx) < k);
            }
            if (bp1.bilateral_symmetry && sides[k] != 0) {
                const int8_t m = cc::find_mirror_segment(bp1, k);
                CC_CHECK(m >= 1 && static_cast<uint32_t>(m) < bp1.count);
                CC_CHECK_EQ(cc::find_mirror_segment(bp1, static_cast<uint32_t>(m)), static_cast<int8_t>(k));
                CC_CHECK_EQ(sides[static_cast<uint32_t>(m)], -sides[k]);
            }
        }
    }
}

void test_milestone_b_organs_and_skin_patterns() {
    // Verify the 5 new organ types have valid distinct names and physical specs.
    const auto& vocal = cc::organ_spec(cc::OrganType::VocalSac);
    const auto& ear = cc::organ_spec(cc::OrganType::Ear);
    const auto& launcher = cc::organ_spec(cc::OrganType::BioLauncher);
    const auto& electro = cc::organ_spec(cc::OrganType::Electrogen);
    const auto& crest = cc::organ_spec(cc::OrganType::Crest);
    CC_CHECK_EQ(std::string(vocal.name), "VocalSac");
    CC_CHECK_EQ(std::string(ear.name), "Ear");
    CC_CHECK_EQ(std::string(launcher.name), "BioLauncher");
    CC_CHECK_EQ(std::string(electro.name), "Electrogen");
    CC_CHECK_EQ(std::string(crest.name), "Crest");
    CC_CHECK(crest.mass < launcher.mass);
    CC_CHECK(ear.mass < electro.mass);

    // Sanitization & clamping of procedural skin pattern traits (including NaN/Inf/out-of-range).
    cc::PhysiologyTraits bad{};
    bad.pattern_type = 99U;
    bad.pattern_scale = std::numeric_limits<float>::quiet_NaN();
    bad.pattern_contrast = 5.0f;
    const cc::PhysiologyTraits clean = cc::sanitize_traits(bad);
    CC_CHECK(clean.pattern_type < cc::kSkinPatternTypeCount);
    CC_CHECK(std::isfinite(clean.pattern_scale) && clean.pattern_scale >= 0.15f && clean.pattern_scale <= 1.0f);
    CC_CHECK_NEAR(clean.pattern_contrast, 1.0f, 1e-6f);

    // Packing skin pattern byte covers all 5 pattern types without colliding bitfields.
    for (uint8_t pt = 0; pt < cc::kSkinPatternTypeCount; ++pt) {
        cc::PhysiologyTraits t{};
        t.pattern_type = pt;
        t.pattern_scale = 0.85f;
        t.pattern_contrast = 0.90f;
        const uint8_t pb = cc::pack_skin_pattern_byte(t);
        CC_CHECK_EQ(static_cast<uint8_t>(pb & 0x07U), pt);
        CC_CHECK(((pb >> 3U) & 0x03U) >= 2U);
        CC_CHECK(((pb >> 5U) & 0x07U) >= 6U);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_all_12_organ_specs);
    CC_RUN_TEST(test_shape_driven_fin_vs_leg_metrics);
    CC_RUN_TEST(test_blueprint_sanitization_bfs_cycles_and_nan);
    CC_RUN_TEST(test_bilateral_symmetry_subtrees_mirror_phase_and_idempotency);
    CC_RUN_TEST(test_3d_mass_com_inertia_and_fin_area);
    CC_RUN_TEST(test_forward_kinematics_cpg_gp_channels_and_tip_velocity);
    CC_RUN_TEST(test_severing_pruning_and_growth_order);
    CC_RUN_TEST(test_all_8_archetypes_and_aquatic_seed);
    CC_RUN_TEST(test_edge_cases_bounds_nan_and_new_growth_velocity);
    CC_RUN_TEST(test_disconnected_segment_no_teleport_and_3d_symmetry_invariants);
    CC_RUN_TEST(test_adversarial_mirror_disambiguation_and_fuzz);
    CC_RUN_TEST(test_milestone_b_organs_and_skin_patterns);
    return cc_test::summary("test_morphology");
}
