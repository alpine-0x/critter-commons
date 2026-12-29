#include "cc/genetics.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cc {

namespace {

[[nodiscard]] inline OrganType random_non_core_organ_type(Rng& rng) noexcept {
    // OrganType::Mouth (1) .. OrganType::SporeSac (11)
    return static_cast<OrganType>(1U + rng.range_u32(kOrganTypeCount - 1U));
}

[[nodiscard]] inline uint8_t random_writable_reg(Rng& rng) noexcept {
    return static_cast<uint8_t>(kGpMemoryBase + rng.range_u32(kGpMemoryCount + kGpOutputCount));
}

[[nodiscard]] inline uint8_t random_readable_reg(Rng& rng) noexcept {
    return static_cast<uint8_t>(rng.range_u32(kGpTotalRegs));
}

[[nodiscard]] inline std::array<uint8_t, kMaxBodySegments> compute_child_counts(const BodyBlueprint& bp) noexcept {
    std::array<uint8_t, kMaxBodySegments> ch{};
    const uint32_t n = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    for (uint32_t i = 1; i < n; ++i) {
        const int8_t p = bp.segments[i].parent_idx;
        if (p >= 0 && static_cast<uint32_t>(p) < n) {
            ++ch[static_cast<uint32_t>(p)];
        }
    }
    return ch;
}

[[nodiscard]] inline std::array<uint8_t, kMaxBodySegments> compute_depths(const BodyBlueprint& bp) noexcept {
    std::array<uint8_t, kMaxBodySegments> depth{};
    const uint32_t n = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    depth[0] = 0U;
    for (uint32_t i = 1; i < n; ++i) {
        uint8_t d = 0U;
        uint32_t cur = i;
        for (uint32_t hop = 0; hop < n; ++hop) {
            const int8_t p = bp.segments[cur].parent_idx;
            if (p < 0 || static_cast<uint32_t>(p) >= n || static_cast<uint32_t>(p) == cur) {
                break;
            }
            ++d;
            cur = static_cast<uint32_t>(p);
            if (cur == 0U) {
                break;
            }
        }
        depth[i] = d;
    }
    return depth;
}

// Removes segments marked in `remove_mask` (never removes index 0) and remaps surviving parent indices.
void remove_segments_masked(BodyBlueprint& bp, uint32_t remove_mask) noexcept {
    remove_mask &= ~1U; // Never remove Core (0).
    const uint32_t n = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    std::array<int8_t, kMaxBodySegments> old_to_new{};
    old_to_new.fill(-1);
    std::array<SegmentGene, kMaxBodySegments> kept{};
    uint32_t out_n = 0;

    for (uint32_t i = 0; i < n; ++i) {
        if ((remove_mask & (1U << i)) != 0U) {
            continue;
        }
        SegmentGene g = bp.segments[i];
        if (i > 0U) {
            if (g.parent_idx < 0 || static_cast<uint32_t>(g.parent_idx) >= n) {
                continue;
            }
            const int8_t np = old_to_new[static_cast<uint32_t>(g.parent_idx)];
            if (np < 0) {
                continue;
            }
            g.parent_idx = np;
        }
        old_to_new[i] = static_cast<int8_t>(out_n);
        kept[out_n++] = g;
    }

    bp.count = static_cast<uint8_t>(std::max<uint32_t>(out_n, 1U));
    for (uint32_t i = 0; i < bp.count; ++i) {
        bp.segments[i] = kept[i];
    }
}

[[nodiscard]] SegmentGene make_random_bud_segment(int8_t parent_idx, int8_t parent_side, bool sym, Rng& rng) noexcept {
    SegmentGene g{};
    g.parent_idx = parent_idx;
    g.type = random_non_core_organ_type(rng);
    g.param = static_cast<uint8_t>(rng.range_u32(3U));
    g.attach_u = rng.uniform_f32(0.15f, 1.0f);
    if (parent_side == 0 && sym) {
        // Choose centerline (0 or pi) or lateral (+yaw, mirrored automatically to -yaw).
        if (rng.chance(0.32f)) {
            g.attach_yaw = rng.chance(0.55f) ? 0.0f : kPi;
        } else {
            g.attach_yaw = rng.uniform_f32(0.30f, 2.65f);
        }
    } else if (parent_side == 0) {
        g.attach_yaw = rng.uniform_f32(-kPi, kPi);
    } else {
        g.attach_yaw = rng.uniform_f32(-0.65f, 0.65f);
    }
    g.attach_pitch = rng.uniform_f32(-0.95f, 0.85f);
    g.length = rng.uniform_f32(2.2f, 6.0f);
    g.radius_x = rng.uniform_f32(0.65f, 2.2f);
    g.radius_y = rng.uniform_f32(0.45f, 2.0f);
    g.rest_pitch = rng.uniform_f32(-0.45f, 0.35f);
    g.rest_yaw = (parent_side == 0 && sym && is_segment_on_centerline(g))
        ? 0.0f
        : rng.uniform_f32(-0.35f, 0.35f);

    if (g.type == OrganType::Wing) {
        g.length = rng.uniform_f32(3.5f, 7.5f);
        g.radius_x = rng.uniform_f32(1.4f, 2.6f);
        g.radius_y = rng.uniform_f32(0.35f, 0.50f);
        g.cpg_amp_pitch = rng.uniform_f32(0.30f, 0.75f);
        g.cpg_amp_yaw = rng.uniform_f32(-0.20f, 0.20f);
        g.cpg_freq_mult = rng.uniform_f32(1.10f, 2.60f);
        g.cpg_phase = rng.uniform_f32(-kPi, kPi);
        g.cpg_mirror_phase = 0.0f;
        g.cpg_water_scale = rng.uniform_f32(0.25f, 0.55f);
    } else if (g.type == OrganType::Muscle || rng.chance(0.35f)) {
        g.cpg_amp_pitch = rng.uniform_f32(0.0f, 0.55f);
        g.cpg_amp_yaw = rng.uniform_f32(-0.65f, 0.65f);
        g.cpg_freq_mult = rng.uniform_f32(0.75f, 1.85f);
        g.cpg_phase = rng.uniform_f32(-kPi, kPi);
        g.cpg_mirror_phase = rng.chance(0.65f) ? kPi : 0.0f;
        g.cpg_water_scale = rng.uniform_f32(0.60f, 1.55f);
    } else {
        g.cpg_mirror_phase = kPi;
        g.cpg_water_scale = 1.0f;
    }
    g.gp_channel = rng.chance(0.65f) ? 0U : static_cast<uint8_t>(1U + rng.range_u32(2U));
    return sanitize_segment(g, false);
}

// Collects all indices in the subtree rooted at `root_idx` within a sanitized blueprint.
uint32_t collect_subtree(
    const BodyBlueprint& bp,
    uint32_t root_idx,
    std::array<uint32_t, kMaxBodySegments>& out_nodes
) noexcept {
    const uint32_t n = std::clamp<uint32_t>(bp.count, 1U, kMaxBodySegments);
    if (root_idx >= n) {
        return 0U;
    }
    uint32_t cnt = 0;
    std::array<uint8_t, kMaxBodySegments> in_sub{};
    out_nodes[cnt++] = root_idx;
    in_sub[root_idx] = 1U;
    for (uint32_t i = root_idx + 1U; i < n; ++i) {
        const int8_t p = bp.segments[i].parent_idx;
        if (p >= 0 && static_cast<uint32_t>(p) < n && in_sub[static_cast<uint32_t>(p)] != 0U) {
            in_sub[i] = 1U;
            out_nodes[cnt++] = i;
        }
    }
    return cnt;
}

// Copies a root-attached subtree from `src` into `dst` (attaching subtree root to Core 0),
// respecting `kMaxBodySegments` (accounting for bilateral mirror doubling of lateral nodes if needed).
bool append_subtree_to_child(
    BodyBlueprint& dst,
    const BodyBlueprint& src,
    uint32_t root_idx,
    uint32_t& effective_used_slots,
    bool dst_symmetric
) noexcept {
    std::array<uint32_t, kMaxBodySegments> nodes{};
    const uint32_t sub_sz = collect_subtree(src, root_idx, nodes);
    if (sub_sz == 0U) {
        return false;
    }
    uint32_t slot_cost = sub_sz;
    if (dst_symmetric) {
        const bool root_is_lateral = !is_segment_on_centerline(src.segments[root_idx]);
        if (root_is_lateral) {
            slot_cost = 2U * sub_sz;
        } else if (!src.bilateral_symmetry) {
            // An asymmetric parent's centerline subtree may carry unpaired lateral branches that mirror in sanitize_blueprint.
            const auto src_sides = compute_segment_sides(src);
            uint32_t lateral_cnt = 0U;
            for (uint32_t s = 1; s < sub_sz; ++s) {
                if (src_sides[nodes[s]] != 0) {
                    ++lateral_cnt;
                }
            }
            slot_cost = sub_sz + lateral_cnt;
        }
    }
    if (effective_used_slots + slot_cost > kMaxBodySegments || dst.count + sub_sz > kMaxBodySegments) {
        return false;
    }

    std::array<int8_t, kMaxBodySegments> src_to_dst{};
    src_to_dst.fill(-1);
    for (uint32_t s = 0; s < sub_sz; ++s) {
        const uint32_t orig = nodes[s];
        SegmentGene g = src.segments[orig];
        if (s == 0U) {
            g.parent_idx = 0;
        } else {
            const int8_t mp = src_to_dst[static_cast<uint32_t>(g.parent_idx)];
            if (mp < 0) {
                return false;
            }
            g.parent_idx = mp;
        }
        src_to_dst[orig] = static_cast<int8_t>(dst.count);
        dst.segments[dst.count++] = g;
    }
    effective_used_slots += slot_cost;
    return true;
}

[[nodiscard]] float segment_pair_distance(
    const SegmentGene& a, uint8_t depth_a, OrganType parent_type_a,
    const SegmentGene& b, uint8_t depth_b, OrganType parent_type_b
) noexcept {
    float d = 0.0f;
    if (a.type != b.type) {
        d += 0.28f;
    }
    if (parent_type_a != parent_type_b) {
        d += 0.06f;
    }
    d += 0.09f * std::min(1.0f, std::abs(static_cast<float>(depth_a) - static_cast<float>(depth_b)) / 4.0f);
    d += 0.06f * std::abs(a.attach_u - b.attach_u);
    d += 0.07f * std::min(1.0f, std::abs(std::abs(a.attach_yaw) - std::abs(b.attach_yaw)) / kPi);
    d += 0.05f * std::min(1.0f, std::abs(a.attach_pitch - b.attach_pitch) / 2.8f);
    d += 0.07f * std::min(1.0f, std::abs(a.length - b.length) / (kSegLengthMax - kSegLengthMin));
    d += 0.06f * std::min(1.0f, (std::abs(a.radius_x - b.radius_x) + std::abs(a.radius_y - b.radius_y)) / (2.0f * (kSegRadiusMax - kSegRadiusMin)));
    d += 0.04f * std::min(1.0f, std::abs(segment_flatness(a) - segment_flatness(b)) / 4.0f);
    d += 0.06f * std::min(1.0f, (std::abs(a.rest_pitch - b.rest_pitch) / (kSegRestPitchMax - kSegRestPitchMin) +
                                 std::abs(std::abs(a.rest_yaw) - std::abs(b.rest_yaw)) / kSegRestYawMax) * 0.5f);
    d += 0.05f * std::min(1.0f, (std::abs(a.cpg_amp_pitch - b.cpg_amp_pitch) + std::abs(std::abs(a.cpg_amp_yaw) - std::abs(b.cpg_amp_yaw))) / (2.0f * kSegCpgAmpMax));
    d += 0.03f * std::min(1.0f, std::abs(a.cpg_freq_mult - b.cpg_freq_mult) / (kSegCpgFreqMax - kSegCpgFreqMin));
    d += 0.04f * std::min(1.0f, std::abs(wrap_angle(a.cpg_mirror_phase - b.cpg_mirror_phase)) / kPi);
    d += 0.02f * std::min(1.0f, std::abs(a.cpg_water_scale - b.cpg_water_scale) / (kSegCpgWaterScaleMax - kSegCpgWaterScaleMin));
    if (a.gp_channel != b.gp_channel) {
        d += 0.02f;
    }
    return d;
}

} // namespace

void sanitize_genome(Genome& genome) noexcept {
    genome.blueprint = sanitize_blueprint(genome.blueprint);
    genome.traits = sanitize_traits(genome.traits);
    sanitize_program(genome.program);
}

void hash_genome(const Genome& genome, StateHasher& hasher) noexcept {
    const BodyBlueprint& bp = genome.blueprint;
    hasher.mix_u8(bp.count);
    hasher.mix_u8(bp.bilateral_symmetry ? 1U : 0U);
    const uint32_t n = std::min<uint32_t>(bp.count, kMaxBodySegments);
    for (uint32_t i = 0; i < n; ++i) {
        const SegmentGene& s = bp.segments[i];
        hasher.mix_u8(static_cast<uint8_t>(s.parent_idx));
        hasher.mix_u8(static_cast<uint8_t>(s.type));
        hasher.mix_u8(s.param);
        hasher.mix_f32(s.attach_u);
        hasher.mix_f32(s.attach_yaw);
        hasher.mix_f32(s.attach_pitch);
        hasher.mix_f32(s.length);
        hasher.mix_f32(s.radius_x);
        hasher.mix_f32(s.radius_y);
        hasher.mix_f32(s.rest_pitch);
        hasher.mix_f32(s.rest_yaw);
        hasher.mix_f32(s.cpg_amp_pitch);
        hasher.mix_f32(s.cpg_amp_yaw);
        hasher.mix_f32(s.cpg_freq_mult);
        hasher.mix_f32(s.cpg_phase);
        hasher.mix_f32(s.cpg_mirror_phase);
        hasher.mix_f32(s.cpg_water_scale);
        hasher.mix_u8(s.gp_channel);
    }

    const PhysiologyTraits& t = genome.traits;
    hasher.mix_f32(t.diet);
    hasher.mix_f32(t.toxin_resistance);
    hasher.mix_f32(t.temp_preference);
    hasher.mix_f32(t.aquatic_terrestrial);
    hasher.mix_f32(t.buoyancy_bias);
    hasher.mix_f32(t.base_r);
    hasher.mix_f32(t.base_g);
    hasher.mix_f32(t.base_b);
    hasher.mix_f32(t.growth_energy_ratio);
    hasher.mix_f32(t.spore_energy_ratio);
    hasher.mix_f32(t.repro_energy_ratio);
    hasher.mix_f32(t.offspring_energy_share);
    hasher.mix_f32(t.mating_preference);
    hasher.mix_f32(t.mutation_rate);
    hasher.mix_f32(t.sociability);
    hasher.mix_f32(t.dominance_drive);
    hasher.mix_f32(t.parental_care);
    hasher.mix_f32(t.pack_coordination);
    hasher.mix_f32(t.sexual_dimorphism);

    hash_program(genome.program, hasher);
}

Genome make_archetype_genome(uint32_t archetype_idx) noexcept {
    Genome g{};
    g.blueprint = make_archetype_blueprint(archetype_idx);
    g.traits = make_archetype_traits(archetype_idx);
    g.program = make_archetype_program(archetype_idx);
    sanitize_genome(g);
    return g;
}

Genome make_aquatic_origin_seed_genome() noexcept {
    Genome g{};
    g.blueprint = make_aquatic_origin_seed_blueprint();
    g.traits = make_aquatic_origin_seed_traits();
    g.program = make_aquatic_origin_seed_program();
    sanitize_genome(g);
    return g;
}

GpInstruction random_gp_instruction(Rng& rng) noexcept {
    GpInstruction inst{};
    const uint8_t op = static_cast<uint8_t>(1U + rng.range_u32(kGpOpcodeCount - 1U));
    inst.opcode = op;
    inst.dst = random_writable_reg(rng);
    inst.src0 = random_readable_reg(rng);
    inst.src1 = random_readable_reg(rng);
    inst.src2 = random_readable_reg(rng);

    const GpOpcode eop = static_cast<GpOpcode>(op);
    if (eop == GpOpcode::JmpIf || eop == GpOpcode::JmpIfNot || eop == GpOpcode::Jmp) {
        int16_t off = static_cast<int16_t>(static_cast<int32_t>(rng.range_u32(15U)) - 6);
        if (off == 0) {
            off = 2;
        }
        inst.imm = off;
        inst.flags = rng.chance(0.15f) ? kGpFlagNegA : 0U;
    } else {
        inst.imm = gp_encode_imm(rng.uniform_f32(-2.0f, 2.0f));
        uint8_t fl = 0U;
        if (rng.chance(0.35f)) {
            fl |= kGpFlagUseImmB;
        }
        if (rng.chance(0.12f)) {
            fl |= kGpFlagNegA;
        }
        if (rng.chance(0.12f)) {
            fl |= kGpFlagNegB;
        }
        inst.flags = fl;
    }
    return inst;
}

uint32_t mutate_blueprint(BodyBlueprint& bp, Rng& rng, float rate) noexcept {
    bp = sanitize_blueprint(bp);
    const float r = std::clamp(std::isfinite(rate) ? rate : 0.0f, 0.0f, 1.0f);
    if (r <= 0.0f) {
        return 0U;
    }

    uint32_t mutations = 0;

    // 1. Continuous Core shape mutation (index 0).
    if (rng.chance(r * 0.45f)) {
        bp.segments[0].length += rng.normal_f32() * 0.55f;
        bp.segments[0].radius_x += rng.normal_f32() * 0.25f;
        bp.segments[0].radius_y += rng.normal_f32() * 0.25f;
        bp.segments[0] = sanitize_segment(bp.segments[0], true);
        ++mutations;
    }

    // 2. Point & continuous mutations on existing non-Core segments (keeping bilateral pairs synchronized).
    {
        const auto sides = compute_segment_sides(bp);
        for (uint32_t i = 1; i < bp.count; ++i) {
            const int8_t mirror_i = bp.bilateral_symmetry ? find_mirror_segment(bp, i) : -1;
            // Roll once per symmetric pair (on the primary index).
            if (mirror_i >= 0 && static_cast<uint32_t>(mirror_i) < i) {
                continue;
            }
            if (!rng.chance(r * 0.55f)) {
                continue;
            }

            SegmentGene& seg = bp.segments[i];
            const uint32_t kind = rng.range_u32(7U);
            switch (kind) {
                case 0U: // Swap organ type
                    seg.type = random_non_core_organ_type(rng);
                    break;
                case 1U: // Mutate length & radii
                    seg.length += rng.normal_f32() * 0.65f;
                    seg.radius_x += rng.normal_f32() * 0.25f;
                    seg.radius_y += rng.normal_f32() * 0.25f;
                    break;
                case 2U: { // Mutate flatness (fin <-> cylindrical leg continuum)
                    const float aspect_delta = std::exp(rng.normal_f32() * 0.28f);
                    seg.radius_x *= aspect_delta;
                    seg.radius_y /= aspect_delta;
                    break;
                }
                case 3U: // Mutate attachment point & angles
                    seg.attach_u += rng.normal_f32() * 0.12f;
                    if (!bp.bilateral_symmetry || sides[i] != 0) {
                        seg.attach_yaw = wrap_angle(seg.attach_yaw + rng.normal_f32() * 0.22f);
                        // Keep lateral ROOTS (attached to centerline) on their own hemisphere off the sagittal plane;
                        // distal children of lateral limbs may freely have attach_yaw near 0.
                        const bool is_lateral_root = bp.bilateral_symmetry && sides[i] != 0 &&
                            seg.parent_idx >= 0 && static_cast<uint32_t>(seg.parent_idx) < bp.count &&
                            sides[static_cast<uint32_t>(seg.parent_idx)] == 0;
                        if (is_lateral_root && static_cast<float>(sides[i]) * std::sin(seg.attach_yaw) < kSymmetryAxisEps * 1.5f) {
                            const float safe_mag = (std::cos(seg.attach_yaw) >= 0.0f) ? 0.25f : (kPi - 0.25f);
                            seg.attach_yaw = (sides[i] > 0) ? safe_mag : -safe_mag;
                        }
                    }
                    seg.attach_pitch += rng.normal_f32() * 0.20f;
                    break;
                case 4U: // Mutate CPG amplitudes & frequency
                    seg.cpg_amp_pitch += rng.normal_f32() * 0.16f;
                    seg.cpg_amp_yaw += rng.normal_f32() * 0.18f;
                    seg.cpg_freq_mult *= std::exp(rng.normal_f32() * 0.18f);
                    break;
                case 5U: // Mutate CPG phase, mirror phase, water scale & rest pose
                    seg.cpg_phase = wrap_angle(seg.cpg_phase + rng.normal_f32() * 0.45f);
                    if (rng.chance(0.25f)) {
                        seg.cpg_mirror_phase = rng.chance(0.5f) ? 0.0f : kPi;
                    } else {
                        seg.cpg_mirror_phase = wrap_angle(seg.cpg_mirror_phase + rng.normal_f32() * 0.35f);
                    }
                    seg.cpg_water_scale += rng.normal_f32() * 0.22f;
                    seg.rest_pitch += rng.normal_f32() * 0.16f;
                    if (!bp.bilateral_symmetry || sides[i] != 0) {
                        seg.rest_yaw += rng.normal_f32() * 0.16f;
                    }
                    break;
                default: // Mutate GP channel & organ param
                    if (rng.chance(0.5f)) {
                        seg.gp_channel = static_cast<uint8_t>(rng.range_u32(3U));
                    } else {
                        seg.param = static_cast<uint8_t>(rng.range_u32(3U));
                    }
                    break;
            }
            seg = sanitize_segment(seg, false);

            if (mirror_i >= 0 && static_cast<uint32_t>(mirror_i) < bp.count) {
                const int8_t mp = bp.segments[static_cast<uint32_t>(mirror_i)].parent_idx;
                bp.segments[static_cast<uint32_t>(mirror_i)] = make_mirrored_segment(seg, mp, sides[i]);
            }
            ++mutations;
        }
    }

    // 3. Structural mutation A: Bud a new limb/organ segment off an existing parent.
    if (bp.count < kMaxBodySegments && rng.chance(r * 0.55f)) {
        const auto sides = compute_segment_sides(bp);
        for (int attempt = 0; attempt < 6; ++attempt) {
            const uint32_t p = rng.range_u32(bp.count);
            const int8_t p_side = sides[p];
            const int8_t mp = (bp.bilateral_symmetry && p_side != 0) ? find_mirror_segment(bp, p) : -1;

            SegmentGene bud = make_random_bud_segment(static_cast<int8_t>(p), p_side, bp.bilateral_symmetry, rng);
            const bool needs_pair = bp.bilateral_symmetry && (p_side != 0 || !is_segment_on_centerline(bud));
            const uint32_t needed = needs_pair ? 2U : 1U;
            if (bp.count + needed > kMaxBodySegments) {
                continue;
            }
            if (bp.bilateral_symmetry && p_side != 0) {
                if (mp < 0) {
                    continue;
                }
                bp.segments[bp.count++] = bud;
                bp.segments[bp.count++] = make_mirrored_segment(bud, mp, p_side);
            } else {
                bp.segments[bp.count++] = bud;
                if (needs_pair) {
                    bp.segments[bp.count++] = make_mirrored_segment(bud, static_cast<int8_t>(p), +1);
                }
            }
            ++mutations;
            break;
        }
        bp = sanitize_blueprint(bp);
    }

    // 4. Structural mutation B: Extend an existing distal limb chain.
    if (bp.count > 1U && bp.count < kMaxBodySegments && rng.chance(r * 0.45f)) {
        const auto ch = compute_child_counts(bp);
        const auto sides = compute_segment_sides(bp);
        std::array<uint32_t, kMaxBodySegments> leaves{};
        uint32_t leaf_cnt = 0;
        for (uint32_t i = 1; i < bp.count; ++i) {
            if (ch[i] != 0U) {
                continue;
            }
            if (bp.bilateral_symmetry && sides[i] < 0) {
                continue; // Pick centerline or left (+1) leaf and mirror cleanly.
            }
            leaves[leaf_cnt++] = i;
        }
        if (leaf_cnt > 0U) {
            const uint32_t leaf = leaves[rng.range_u32(leaf_cnt)];
            const int8_t l_side = sides[leaf];
            const int8_t m_leaf = (bp.bilateral_symmetry && l_side != 0) ? find_mirror_segment(bp, leaf) : -1;
            const bool needs_pair = bp.bilateral_symmetry && l_side != 0;
            if ((!needs_pair && bp.count + 1U <= kMaxBodySegments) ||
                (needs_pair && m_leaf >= 0 && bp.count + 2U <= kMaxBodySegments)) {
                const SegmentGene& base = bp.segments[leaf];
                SegmentGene ext = base;
                ext.parent_idx = static_cast<int8_t>(leaf);
                ext.attach_u = 1.0f;
                ext.attach_yaw = (bp.bilateral_symmetry && l_side == 0) ? 0.0f : rng.uniform_f32(-0.35f, 0.35f);
                ext.attach_pitch = rng.uniform_f32(-0.55f, 0.35f);
                ext.length = base.length * rng.uniform_f32(0.70f, 1.05f);
                ext.radius_x = base.radius_x * rng.uniform_f32(0.75f, 1.0f);
                ext.radius_y = base.radius_y * rng.uniform_f32(0.75f, 1.0f);
                ext.cpg_phase = wrap_angle(base.cpg_phase + rng.uniform_f32(0.25f, 0.90f));
                if (rng.chance(0.45f)) {
                    ext.type = random_non_core_organ_type(rng);
                }
                ext = sanitize_segment(ext, false);

                bp.segments[bp.count++] = ext;
                if (needs_pair) {
                    bp.segments[bp.count++] = make_mirrored_segment(ext, m_leaf, l_side);
                }
                ++mutations;
                bp = sanitize_blueprint(bp);
            }
        }
    }

    // 5. Structural mutation C: Prune a distal leaf segment (or symmetric distal leaf pair).
    if (bp.count > 1U && rng.chance(r * 0.50f)) {
        const auto ch = compute_child_counts(bp);
        std::array<uint32_t, kMaxBodySegments> leaves{};
        uint32_t leaf_cnt = 0;
        for (uint32_t i = 1; i < bp.count; ++i) {
            if (ch[i] == 0U) {
                leaves[leaf_cnt++] = i;
            }
        }
        if (leaf_cnt > 0U) {
            const uint32_t rem = leaves[rng.range_u32(leaf_cnt)];
            uint32_t rem_mask = 1U << rem;
            if (bp.bilateral_symmetry) {
                const int8_t m_rem = find_mirror_segment(bp, rem);
                if (m_rem >= 1 && static_cast<uint32_t>(m_rem) < bp.count) {
                    rem_mask |= (1U << static_cast<uint32_t>(m_rem));
                }
            }
            remove_segments_masked(bp, rem_mask);
            ++mutations;
        }
    }

    // 6. Rare toggle of bilateral symmetry.
    if (rng.chance(r * 0.10f)) {
        bp.bilateral_symmetry = !bp.bilateral_symmetry;
        ++mutations;
    }

    bp = sanitize_blueprint(bp);
    return mutations;
}

uint32_t mutate_traits(PhysiologyTraits& tr, Rng& rng, float rate) noexcept {
    tr = sanitize_traits(tr);
    const float r = std::clamp(std::isfinite(rate) ? rate : 0.0f, 0.0f, 1.0f);
    if (r <= 0.0f) {
        return 0U;
    }

    uint32_t mutations = 0;
    auto perturb = [&](float& field, float sigma) noexcept {
        if (rng.chance(std::min(0.95f, r * 1.25f))) {
            field += rng.normal_f32() * sigma;
            ++mutations;
        }
    };

    perturb(tr.diet, 0.08f);
    perturb(tr.toxin_resistance, 0.08f);
    perturb(tr.temp_preference, 2.5f);
    perturb(tr.aquatic_terrestrial, 0.07f);
    perturb(tr.buoyancy_bias, 0.10f);
    perturb(tr.base_r, 0.08f);
    perturb(tr.base_g, 0.08f);
    perturb(tr.base_b, 0.08f);
    perturb(tr.growth_energy_ratio, 0.05f);
    perturb(tr.spore_energy_ratio, 0.05f);
    perturb(tr.repro_energy_ratio, 0.05f);
    perturb(tr.offspring_energy_share, 0.04f);
    perturb(tr.mating_preference, 0.08f);
    perturb(tr.sociability, 0.07f);
    perturb(tr.dominance_drive, 0.07f);
    perturb(tr.parental_care, 0.07f);
    perturb(tr.pack_coordination, 0.07f);
    perturb(tr.sexual_dimorphism, 0.07f);

    if (rng.chance(std::min(0.80f, r * 1.0f))) {
        tr.mutation_rate *= std::exp(rng.normal_f32() * 0.22f);
        ++mutations;
    }

    tr = sanitize_traits(tr);
    return mutations;
}

uint32_t mutate_program(GpProgram& prog, Rng& rng, float rate) noexcept {
    sanitize_program(prog);
    const float r = std::clamp(std::isfinite(rate) ? rate : 0.0f, 0.0f, 1.0f);
    if (r <= 0.0f) {
        return 0U;
    }

    uint32_t mutations = 0;

    if (prog.length == 0U && rng.chance(std::min(1.0f, r * 2.0f))) {
        prog.code[0] = random_gp_instruction(rng);
        prog.length = 1U;
        ++mutations;
    }

    for (uint32_t i = 0; i < prog.length; ++i) {
        if (!rng.chance(r * 0.65f)) {
            continue;
        }
        GpInstruction& inst = prog.code[i];
        const uint32_t field = rng.range_u32(7U);
        switch (field) {
            case 0U: {
                inst.opcode = static_cast<uint8_t>(rng.range_u32(kGpOpcodeCount));
                const GpOpcode new_op = static_cast<GpOpcode>(inst.opcode);
                if ((new_op == GpOpcode::JmpIf || new_op == GpOpcode::JmpIfNot || new_op == GpOpcode::Jmp) &&
                    (inst.imm == 0 || inst.imm < -16 || inst.imm > 16)) {
                    int16_t off = static_cast<int16_t>(static_cast<int32_t>(rng.range_u32(15U)) - 6);
                    if (off == 0) {
                        off = 2;
                    }
                    inst.imm = off;
                }
                break;
            }
            case 1U:
                inst.dst = random_writable_reg(rng);
                break;
            case 2U:
                inst.src0 = random_readable_reg(rng);
                break;
            case 3U:
                inst.src1 = random_readable_reg(rng);
                break;
            case 4U:
                inst.src2 = random_readable_reg(rng);
                break;
            case 5U:
                inst.flags ^= static_cast<uint8_t>(1U << rng.range_u32(3U));
                break;
            default: {
                const GpOpcode op = static_cast<GpOpcode>(inst.opcode % kGpOpcodeCount);
                if (op == GpOpcode::JmpIf || op == GpOpcode::JmpIfNot || op == GpOpcode::Jmp) {
                    int16_t off = static_cast<int16_t>(static_cast<int32_t>(rng.range_u32(15U)) - 6);
                    if (off == 0) {
                        off = 1;
                    }
                    inst.imm = off;
                } else {
                    const float cur = gp_decode_imm(inst.imm);
                    inst.imm = gp_encode_imm(cur + rng.normal_f32() * 0.35f);
                }
                break;
            }
        }
        ++mutations;
    }

    if (prog.length < kMaxGpInstructions && rng.chance(r * 0.55f)) {
        const uint32_t pos = rng.range_u32(static_cast<uint32_t>(prog.length) + 1U);
        for (uint32_t k = prog.length; k > pos; --k) {
            prog.code[k] = prog.code[k - 1U];
        }
        prog.code[pos] = random_gp_instruction(rng);
        ++prog.length;
        ++mutations;
    }

    if (prog.length > 1U && rng.chance(r * 0.45f)) {
        const uint32_t pos = rng.range_u32(prog.length);
        for (uint32_t k = pos + 1U; k < prog.length; ++k) {
            prog.code[k - 1U] = prog.code[k];
        }
        --prog.length;
        ++mutations;
    }

    if (prog.length >= 2U && rng.chance(r * 0.25f)) {
        if (prog.length < kMaxGpInstructions && rng.chance(0.5f)) {
            const uint32_t src = rng.range_u32(prog.length);
            const uint32_t dst_pos = rng.range_u32(static_cast<uint32_t>(prog.length) + 1U);
            const GpInstruction dup = prog.code[src];
            for (uint32_t k = prog.length; k > dst_pos; --k) {
                prog.code[k] = prog.code[k - 1U];
            }
            prog.code[dst_pos] = dup;
            ++prog.length;
            ++mutations;
        } else {
            const uint32_t a = rng.range_u32(prog.length - 1U);
            std::swap(prog.code[a], prog.code[a + 1U]);
            ++mutations;
        }
    }

    sanitize_program(prog);
    return mutations;
}

uint32_t mutate_genome(Genome& genome, Rng& rng, float rate_scale) noexcept {
    sanitize_genome(genome);
    const float scale = (std::isfinite(rate_scale) && rate_scale >= 0.0f) ? rate_scale : 0.0f;
    const float eff_rate = std::clamp(genome.traits.mutation_rate * scale, 0.0f, 1.0f);
    if (eff_rate <= 0.0f) {
        return 0U;
    }
    uint32_t total = 0;
    total += mutate_blueprint(genome.blueprint, rng, eff_rate);
    total += mutate_traits(genome.traits, rng, eff_rate);
    total += mutate_program(genome.program, rng, eff_rate);
    return total;
}

BodyBlueprint crossover_blueprints(const BodyBlueprint& a, const BodyBlueprint& b, Rng& rng) noexcept {
    const BodyBlueprint sa = sanitize_blueprint(a);
    const BodyBlueprint sb = sanitize_blueprint(b);

    BodyBlueprint child{};
    child.bilateral_symmetry = rng.chance(0.5f) ? sa.bilateral_symmetry : sb.bilateral_symmetry;

    // Blend or choose Core torso dimensions from parents.
    const float alpha = rng.uniform_f32(0.0f, 1.0f);
    SegmentGene core = rng.chance(0.5f) ? sa.segments[0] : sb.segments[0];
    core.length = sa.segments[0].length + alpha * (sb.segments[0].length - sa.segments[0].length);
    core.radius_x = sa.segments[0].radius_x + alpha * (sb.segments[0].radius_x - sa.segments[0].radius_x);
    core.radius_y = sa.segments[0].radius_y + alpha * (sb.segments[0].radius_y - sa.segments[0].radius_y);
    child.segments[0] = sanitize_segment(core, true);
    child.count = 1U;
    uint32_t effective_slots = 1U;

    const auto sides_a = compute_segment_sides(sa);
    const auto sides_b = compute_segment_sides(sb);

    // Collect primary root-attached limb/organ subtrees from each parent.
    // When child is bilaterally symmetric, skip right-side (-1) mirrors if parent already mirrored them
    // so sanitize_blueprint regenerates exact matching bilateral pairs.
    std::array<uint32_t, kMaxBodySegments> mods_a{};
    uint32_t cnt_a = 0;
    for (uint32_t i = 1; i < sa.count; ++i) {
        if (sa.segments[i].parent_idx != 0) {
            continue;
        }
        if (child.bilateral_symmetry && sa.bilateral_symmetry && sides_a[i] < 0) {
            continue;
        }
        mods_a[cnt_a++] = i;
    }

    std::array<uint32_t, kMaxBodySegments> mods_b{};
    uint32_t cnt_b = 0;
    for (uint32_t i = 1; i < sb.count; ++i) {
        if (sb.segments[i].parent_idx != 0) {
            continue;
        }
        if (child.bilateral_symmetry && sb.bilateral_symmetry && sides_b[i] < 0) {
            continue;
        }
        mods_b[cnt_b++] = i;
    }

    // Anterior/posterior cut point along parent Core attach_u [0, 1] recombines whole limb/organ modules cleanly.
    const float cut_u = rng.uniform_f32(0.25f, 0.75f);
    const bool flip = rng.chance(0.5f);

    uint32_t added_a = 0;
    uint32_t added_b = 0;
    for (uint32_t k = 0; k < cnt_a; ++k) {
        const uint32_t root = mods_a[k];
        const bool on_a_side = flip ? (sa.segments[root].attach_u <= cut_u) : (sa.segments[root].attach_u >= cut_u);
        if (on_a_side && append_subtree_to_child(child, sa, root, effective_slots, child.bilateral_symmetry)) {
            ++added_a;
        }
    }
    for (uint32_t k = 0; k < cnt_b; ++k) {
        const uint32_t root = mods_b[k];
        const bool on_b_side = flip ? (sb.segments[root].attach_u > cut_u) : (sb.segments[root].attach_u < cut_u);
        if (on_b_side && append_subtree_to_child(child, sb, root, effective_slots, child.bilateral_symmetry)) {
            ++added_b;
        }
    }

    // Fallback: if one side contributed nothing (e.g. all modules clustered past cut_u), pick a module from it.
    if (added_a == 0U && cnt_a > 0U) {
        const uint32_t pick = mods_a[rng.range_u32(cnt_a)];
        (void)append_subtree_to_child(child, sa, pick, effective_slots, child.bilateral_symmetry);
    }
    if (added_b == 0U && cnt_b > 0U) {
        const uint32_t pick = mods_b[rng.range_u32(cnt_b)];
        (void)append_subtree_to_child(child, sb, pick, effective_slots, child.bilateral_symmetry);
    }

    return sanitize_blueprint(child);
}

PhysiologyTraits crossover_traits(const PhysiologyTraits& a, const PhysiologyTraits& b, Rng& rng) noexcept {
    const PhysiologyTraits sa = sanitize_traits(a);
    const PhysiologyTraits sb = sanitize_traits(b);

    auto mix = [&](float va, float vb) noexcept {
        if (rng.chance(0.5f)) {
            const float alpha = rng.uniform_f32(0.0f, 1.0f);
            return va + alpha * (vb - va);
        }
        return rng.chance(0.5f) ? va : vb;
    };

    PhysiologyTraits c{};
    c.diet = mix(sa.diet, sb.diet);
    c.toxin_resistance = mix(sa.toxin_resistance, sb.toxin_resistance);
    c.temp_preference = mix(sa.temp_preference, sb.temp_preference);
    c.aquatic_terrestrial = mix(sa.aquatic_terrestrial, sb.aquatic_terrestrial);
    c.buoyancy_bias = mix(sa.buoyancy_bias, sb.buoyancy_bias);
    c.base_r = mix(sa.base_r, sb.base_r);
    c.base_g = mix(sa.base_g, sb.base_g);
    c.base_b = mix(sa.base_b, sb.base_b);
    c.growth_energy_ratio = mix(sa.growth_energy_ratio, sb.growth_energy_ratio);
    c.spore_energy_ratio = mix(sa.spore_energy_ratio, sb.spore_energy_ratio);
    c.repro_energy_ratio = mix(sa.repro_energy_ratio, sb.repro_energy_ratio);
    c.offspring_energy_share = mix(sa.offspring_energy_share, sb.offspring_energy_share);
    c.mating_preference = mix(sa.mating_preference, sb.mating_preference);
    c.mutation_rate = mix(sa.mutation_rate, sb.mutation_rate);
    c.sociability = mix(sa.sociability, sb.sociability);
    c.dominance_drive = mix(sa.dominance_drive, sb.dominance_drive);
    c.parental_care = mix(sa.parental_care, sb.parental_care);
    c.pack_coordination = mix(sa.pack_coordination, sb.pack_coordination);
    c.sexual_dimorphism = mix(sa.sexual_dimorphism, sb.sexual_dimorphism);
    return sanitize_traits(c);
}

GpProgram crossover_programs(const GpProgram& a, const GpProgram& b, Rng& rng) noexcept {
    GpProgram sa = a;
    GpProgram sb = b;
    sanitize_program(sa);
    sanitize_program(sb);

    if (sa.length == 0U) {
        return sb;
    }
    if (sb.length == 0U) {
        return sa;
    }

    const GpProgram& primary = rng.chance(0.5f) ? sa : sb;
    const GpProgram& donor = (&primary == &sa) ? sb : sa;

    uint32_t a1 = rng.range_u32(static_cast<uint32_t>(primary.length) + 1U);
    uint32_t a2 = rng.range_u32(static_cast<uint32_t>(primary.length) + 1U);
    if (a1 > a2) {
        std::swap(a1, a2);
    }

    uint32_t b1 = rng.range_u32(static_cast<uint32_t>(donor.length) + 1U);
    uint32_t b2 = rng.range_u32(static_cast<uint32_t>(donor.length) + 1U);
    if (b1 > b2) {
        std::swap(b1, b2);
    }

    GpProgram child{};
    uint32_t out = 0;
    for (uint32_t i = 0; i < a1 && out < kMaxGpInstructions; ++i) {
        child.code[out++] = primary.code[i];
    }
    for (uint32_t i = b1; i < b2 && out < kMaxGpInstructions; ++i) {
        child.code[out++] = donor.code[i];
    }
    for (uint32_t i = a2; i < primary.length && out < kMaxGpInstructions; ++i) {
        child.code[out++] = primary.code[i];
    }
    if (out == 0U) {
        child.code[out++] = primary.code[0];
    }
    child.length = static_cast<uint8_t>(out);
    sanitize_program(child);
    return child;
}

Genome crossover_genomes_raw(const Genome& a, const Genome& b, Rng& rng) noexcept {
    Genome child{};
    child.blueprint = crossover_blueprints(a.blueprint, b.blueprint, rng);
    child.traits = crossover_traits(a.traits, b.traits, rng);
    child.program = crossover_programs(a.program, b.program, rng);
    sanitize_genome(child);
    return child;
}

Genome crossover_genomes(const Genome& a, const Genome& b, Rng& rng, float mutation_rate_scale) noexcept {
    Genome child = crossover_genomes_raw(a, b, rng);
    (void)mutate_genome(child, rng, mutation_rate_scale);
    return child;
}

float compute_blueprint_distance(const BodyBlueprint& a, const BodyBlueprint& b) noexcept {
    const uint32_t na = std::clamp<uint32_t>(a.count, 1U, kMaxBodySegments);
    const uint32_t nb = std::clamp<uint32_t>(b.count, 1U, kMaxBodySegments);

    // 1. Organ-type histogram L1 distance.
    std::array<int, kOrganTypeCount> hist_a{};
    std::array<int, kOrganTypeCount> hist_b{};
    for (uint32_t i = 0; i < na; ++i) {
        const uint8_t t = static_cast<uint8_t>(a.segments[i].type);
        if (t < kOrganTypeCount) {
            ++hist_a[t];
        }
    }
    for (uint32_t i = 0; i < nb; ++i) {
        const uint8_t t = static_cast<uint8_t>(b.segments[i].type);
        if (t < kOrganTypeCount) {
            ++hist_b[t];
        }
    }
    int hist_diff = 0;
    for (uint32_t t = 0; t < kOrganTypeCount; ++t) {
        hist_diff += std::abs(hist_a[t] - hist_b[t]);
    }
    const float hist_d = static_cast<float>(hist_diff) / static_cast<float>(na + nb);

    // 2. Exact-symmetric Chamfer distance over 3D segment tree topology, shape, and CPG parameters.
    const auto depth_a = compute_depths(a);
    const auto depth_b = compute_depths(b);
    auto parent_type_of = [](const BodyBlueprint& bp, uint32_t idx, uint32_t count) noexcept -> OrganType {
        const int8_t p = bp.segments[idx].parent_idx;
        if (p < 0 || static_cast<uint32_t>(p) >= count) {
            return OrganType::Core;
        }
        return bp.segments[static_cast<uint32_t>(p)].type;
    };

    float sum_ab = 0.0f;
    for (uint32_t i = 0; i < na; ++i) {
        const OrganType pta = parent_type_of(a, i, na);
        float best = 1e9f;
        for (uint32_t j = 0; j < nb; ++j) {
            best = std::min(best, segment_pair_distance(
                a.segments[i], depth_a[i], pta,
                b.segments[j], depth_b[j], parent_type_of(b, j, nb)
            ));
        }
        sum_ab += best;
    }
    float sum_ba = 0.0f;
    for (uint32_t j = 0; j < nb; ++j) {
        const OrganType ptb = parent_type_of(b, j, nb);
        float best = 1e9f;
        for (uint32_t i = 0; i < na; ++i) {
            best = std::min(best, segment_pair_distance(
                b.segments[j], depth_b[j], ptb,
                a.segments[i], depth_a[i], parent_type_of(a, i, na)
            ));
        }
        sum_ba += best;
    }
    const float mean_ab = sum_ab / static_cast<float>(na);
    const float mean_ba = sum_ba / static_cast<float>(nb);
    const float chamfer_d = 0.5f * (mean_ab + mean_ba);

    // 3. Segment count & bilateral symmetry difference.
    const float count_d = std::abs(static_cast<float>(na) - static_cast<float>(nb)) /
                          static_cast<float>(std::max(na, nb));
    const float sym_d = (a.bilateral_symmetry == b.bilateral_symmetry) ? 0.0f : 0.12f;

    return std::clamp(0.40f * hist_d + 0.55f * chamfer_d + 0.15f * count_d + sym_d, 0.0f, 1.5f);
}

float compute_traits_distance(const PhysiologyTraits& a, const PhysiologyTraits& b) noexcept {
    const float d_diet = std::abs(a.diet - b.diet);
    const float d_tox = std::abs(a.toxin_resistance - b.toxin_resistance);
    const float d_temp = std::min(1.0f, std::abs(a.temp_preference - b.temp_preference) / 35.0f);
    const float d_hab = std::abs(a.aquatic_terrestrial - b.aquatic_terrestrial);
    const float d_buoy = std::abs(a.buoyancy_bias - b.buoyancy_bias) * 0.5f;
    const float d_col = (std::abs(a.base_r - b.base_r) +
                         std::abs(a.base_g - b.base_g) +
                         std::abs(a.base_b - b.base_b)) / 3.0f;
    const float d_grow = std::abs(a.growth_energy_ratio - b.growth_energy_ratio);
    const float d_repro = std::abs(a.repro_energy_ratio - b.repro_energy_ratio);
    const float d_share = std::abs(a.offspring_energy_share - b.offspring_energy_share) * 2.0f;
    const float d_mate = std::abs(a.mating_preference - b.mating_preference);
    const float d_soc = std::abs(a.sociability - b.sociability);
    const float d_dom = std::abs(a.dominance_drive - b.dominance_drive);
    const float d_care = std::abs(a.parental_care - b.parental_care);
    const float d_pack = std::abs(a.pack_coordination - b.pack_coordination);
    const float d_dim = std::abs(a.sexual_dimorphism - b.sexual_dimorphism);

    const float weighted =
        0.17f * d_diet +
        0.08f * d_tox +
        0.10f * d_temp +
        0.17f * d_hab +
        0.05f * d_buoy +
        0.10f * d_col +
        0.03f * d_grow +
        0.05f * d_repro +
        0.03f * d_share +
        0.04f * d_mate +
        0.05f * d_soc +
        0.04f * d_dom +
        0.03f * d_care +
        0.03f * d_pack +
        0.03f * d_dim;
    return std::clamp(weighted, 0.0f, 1.5f);
}

float compute_program_distance(const GpProgram& a, const GpProgram& b) noexcept {
    const uint32_t na = std::min<uint32_t>(a.length, kMaxGpInstructions);
    const uint32_t nb = std::min<uint32_t>(b.length, kMaxGpInstructions);
    if (na == 0U && nb == 0U) {
        return 0.0f;
    }

    const uint32_t max_n = std::max(na, nb);
    const uint32_t min_n = std::min(na, nb);

    std::array<int, kGpOpcodeCount> hist_a{};
    std::array<int, kGpOpcodeCount> hist_b{};
    for (uint32_t i = 0; i < na; ++i) {
        ++hist_a[a.code[i].opcode % kGpOpcodeCount];
    }
    for (uint32_t i = 0; i < nb; ++i) {
        ++hist_b[b.code[i].opcode % kGpOpcodeCount];
    }
    int hist_diff = 0;
    for (uint32_t op = 0; op < kGpOpcodeCount; ++op) {
        hist_diff += std::abs(hist_a[op] - hist_b[op]);
    }
    const float hist_d = static_cast<float>(hist_diff) / static_cast<float>(na + nb);

    float pos_diff = static_cast<float>(max_n - min_n);
    for (uint32_t i = 0; i < min_n; ++i) {
        const GpInstruction& ia = a.code[i];
        const GpInstruction& ib = b.code[i];
        if (ia == ib) {
            continue;
        }
        float d = 0.0f;
        if (ia.opcode != ib.opcode) d += 0.42f;
        if (ia.dst != ib.dst) d += 0.18f;
        if (ia.src0 != ib.src0) d += 0.11f;
        if (ia.src1 != ib.src1) d += 0.09f;
        if (ia.src2 != ib.src2) d += 0.07f;
        if (ia.flags != ib.flags) d += 0.05f;
        if (ia.imm != ib.imm) d += 0.08f;
        pos_diff += d;
    }
    const float pos_d = pos_diff / static_cast<float>(max_n);

    return std::clamp(0.40f * hist_d + 0.60f * pos_d, 0.0f, 1.5f);
}

float compute_genome_distance(const Genome& a, const Genome& b) noexcept {
    const float dm = compute_blueprint_distance(a.blueprint, b.blueprint);
    const float dt = compute_traits_distance(a.traits, b.traits);
    const float dp = compute_program_distance(a.program, b.program);
    return 0.40f * dm + 0.30f * dt + 0.30f * dp;
}

// ============================================================================
// PhylogenyTracker
// ============================================================================

void PhylogenyTracker::clear() noexcept {
    next_species_id_ = 1U;
    records_.clear();
}

SpeciesRecord* PhylogenyTracker::find_species_mut(uint32_t species_id) noexcept {
    auto it = std::lower_bound(
        records_.begin(), records_.end(), species_id,
        [](const SpeciesRecord& rec, uint32_t id) { return rec.species_id < id; }
    );
    if (it != records_.end() && it->species_id == species_id) {
        return &(*it);
    }
    return nullptr;
}

const SpeciesRecord* PhylogenyTracker::find_species(uint32_t species_id) const noexcept {
    auto it = std::lower_bound(
        records_.begin(), records_.end(), species_id,
        [](const SpeciesRecord& rec, uint32_t id) { return rec.species_id < id; }
    );
    if (it != records_.end() && it->species_id == species_id) {
        return &(*it);
    }
    return nullptr;
}

SpeciesRecord& PhylogenyTracker::insert_record(SpeciesRecord rec) {
    sanitize_genome(rec.representative);
    if (records_.empty() || rec.species_id > records_.back().species_id) {
        records_.push_back(std::move(rec));
        return records_.back();
    }
    auto it = std::lower_bound(
        records_.begin(), records_.end(), rec.species_id,
        [](const SpeciesRecord& existing, uint32_t id) { return existing.species_id < id; }
    );
    if (it != records_.end() && it->species_id == rec.species_id) {
        *it = std::move(rec);
        return *it;
    }
    return *records_.insert(it, std::move(rec));
}

uint32_t PhylogenyTracker::register_founder_species(
    const Genome& representative,
    uint64_t founder_entity_id,
    uint64_t tick,
    uint32_t preferred_id
) {
    uint32_t sid = preferred_id;
    if (sid == 0U || find_species(sid) != nullptr) {
        do {
            if (next_species_id_ == 0U) {
                next_species_id_ = 1U;
            }
            sid = next_species_id_++;
            if (next_species_id_ == 0U) {
                next_species_id_ = 1U;
            }
        } while (find_species(sid) != nullptr);
    } else if (sid >= next_species_id_) {
        next_species_id_ = (sid == 0xFFFFFFFFU) ? 1U : (sid + 1U);
    }

    SpeciesRecord rec{};
    rec.species_id = sid;
    rec.parent_species_id = 0U;
    rec.founder_entity_id = founder_entity_id;
    rec.founded_tick = tick;
    rec.extinct_tick = 0ULL;
    rec.alive_count = 0U;
    rec.peak_population = 0U;
    rec.total_births = 0ULL;
    rec.total_deaths = 0ULL;
    rec.max_generation = 0U;
    rec.representative = representative;
    (void)insert_record(std::move(rec));
    return sid;
}

uint32_t PhylogenyTracker::ensure_species_registered(
    uint32_t species_id,
    const Genome& representative,
    uint64_t founder_entity_id,
    uint64_t tick
) {
    if (species_id != 0U && find_species(species_id) != nullptr) {
        return species_id;
    }
    return register_founder_species(representative, founder_entity_id, tick, species_id);
}

uint32_t PhylogenyTracker::classify_offspring(
    uint32_t parent_species_id,
    const Genome& child_genome,
    uint64_t child_entity_id,
    uint64_t tick,
    float speciation_threshold
) {
    const SpeciesRecord* parent_rec = find_species(parent_species_id);
    if (parent_rec == nullptr) {
        return register_founder_species(child_genome, child_entity_id, tick, 0U);
    }

    const float thresh = (std::isfinite(speciation_threshold) && speciation_threshold >= 0.0f)
        ? speciation_threshold
        : 0.28f;
    const float dist = compute_genome_distance(child_genome, parent_rec->representative);
    if (dist <= thresh) {
        return parent_species_id;
    }

    uint32_t best_daughter = 0U;
    float best_daughter_dist = thresh;
    for (const SpeciesRecord& rec : records_) {
        if (rec.alive_count == 0U || rec.parent_species_id != parent_species_id) {
            continue;
        }
        const float d = compute_genome_distance(child_genome, rec.representative);
        if (d <= best_daughter_dist && (best_daughter == 0U || d < best_daughter_dist)) {
            best_daughter_dist = d;
            best_daughter = rec.species_id;
        }
    }
    if (best_daughter != 0U) {
        return best_daughter;
    }

    uint32_t new_sid = 0U;
    do {
        if (next_species_id_ == 0U) {
            next_species_id_ = 1U;
        }
        new_sid = next_species_id_++;
        if (next_species_id_ == 0U) {
            next_species_id_ = 1U;
        }
    } while (find_species(new_sid) != nullptr);

    SpeciesRecord rec{};
    rec.species_id = new_sid;
    rec.parent_species_id = parent_species_id;
    rec.founder_entity_id = child_entity_id;
    rec.founded_tick = tick;
    rec.extinct_tick = 0ULL;
    rec.alive_count = 0U;
    rec.peak_population = 0U;
    rec.total_births = 0ULL;
    rec.total_deaths = 0ULL;
    rec.max_generation = 0U;
    rec.representative = child_genome;
    (void)insert_record(std::move(rec));
    return new_sid;
}

void PhylogenyTracker::on_entity_spawned(uint32_t species_id, uint32_t generation, uint64_t /*tick*/) noexcept {
    SpeciesRecord* rec = find_species_mut(species_id);
    if (rec == nullptr) {
        return;
    }
    ++rec->alive_count;
    ++rec->total_births;
    if (rec->alive_count > rec->peak_population) {
        rec->peak_population = rec->alive_count;
    }
    if (generation > rec->max_generation) {
        rec->max_generation = generation;
    }
    rec->extinct_tick = 0ULL;
}

void PhylogenyTracker::on_entity_died(uint32_t species_id, uint64_t tick) noexcept {
    SpeciesRecord* rec = find_species_mut(species_id);
    if (rec == nullptr) {
        return;
    }
    if (rec->alive_count > 0U) {
        --rec->alive_count;
    }
    ++rec->total_deaths;
    if (rec->alive_count == 0U && rec->extinct_tick == 0ULL) {
        rec->extinct_tick = tick == 0ULL ? 1ULL : tick;
    }
}

uint32_t PhylogenyTracker::extant_species_count() const noexcept {
    uint32_t cnt = 0;
    for (const SpeciesRecord& r : records_) {
        if (r.alive_count > 0U) {
            ++cnt;
        }
    }
    return cnt;
}

uint32_t PhylogenyTracker::extinct_species_count() const noexcept {
    uint32_t cnt = 0;
    for (const SpeciesRecord& r : records_) {
        if (r.alive_count == 0U) {
            ++cnt;
        }
    }
    return cnt;
}

void PhylogenyTracker::restore(uint32_t next_species_id, std::vector<SpeciesRecord> records) {
    records_.clear();
    records_.reserve(records.size());
    std::sort(records.begin(), records.end(), [](const SpeciesRecord& a, const SpeciesRecord& b) {
        return a.species_id < b.species_id;
    });
    uint32_t max_id = 0U;
    for (SpeciesRecord& r : records) {
        if (r.species_id == 0U) {
            continue;
        }
        if (!records_.empty() && records_.back().species_id == r.species_id) {
            continue;
        }
        sanitize_genome(r.representative);
        if (r.species_id > max_id) {
            max_id = r.species_id;
        }
        records_.push_back(std::move(r));
    }
    const uint32_t min_next = (max_id == 0xFFFFFFFFU) ? 1U : (max_id + 1U);
    next_species_id_ = (next_species_id >= min_next && next_species_id != 0U) ? next_species_id : min_next;
    if (next_species_id_ == 0U) {
        next_species_id_ = 1U;
    }
}

void PhylogenyTracker::hash_state(StateHasher& hasher) const noexcept {
    hasher.mix_u32(next_species_id_);
    hasher.mix_u32(static_cast<uint32_t>(records_.size()));
    for (const SpeciesRecord& r : records_) {
        hasher.mix_u32(r.species_id);
        hasher.mix_u32(r.parent_species_id);
        hasher.mix_u64(r.founder_entity_id);
        hasher.mix_u64(r.founded_tick);
        hasher.mix_u64(r.extinct_tick);
        hasher.mix_u32(r.alive_count);
        hasher.mix_u32(r.peak_population);
        hasher.mix_u64(r.total_births);
        hasher.mix_u64(r.total_deaths);
        hasher.mix_u32(r.max_generation);
        hash_genome(r.representative, hasher);
    }
}

} // namespace cc
