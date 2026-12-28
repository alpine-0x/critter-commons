#include "cc/genetics.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cc {

namespace {

[[nodiscard]] inline CellType random_non_core_cell_type(Rng& rng) noexcept {
    // CellType::Mouth (1) .. CellType::SporeSac (11)
    return static_cast<CellType>(1U + rng.range_u32(kCellTypeCount - 1U));
}

[[nodiscard]] inline uint8_t random_writable_reg(Rng& rng) noexcept {
    return static_cast<uint8_t>(kGpMemoryBase + rng.range_u32(kGpMemoryCount + kGpOutputCount));
}

[[nodiscard]] inline uint8_t random_readable_reg(Rng& rng) noexcept {
    return static_cast<uint8_t>(rng.range_u32(kGpTotalRegs));
}

[[nodiscard]] inline bool blueprint_has_coord(const BodyBlueprint& bp, uint32_t count, int8_t q, int8_t r) noexcept {
    for (uint32_t i = 0; i < count; ++i) {
        if (bp.cells[i].q == q && bp.cells[i].r == r) {
            return true;
        }
    }
    return false;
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
    const uint32_t n = std::min<uint32_t>(bp.count, kMaxBodyCells);
    for (uint32_t i = 0; i < n; ++i) {
        hasher.mix_u8(static_cast<uint8_t>(bp.cells[i].q));
        hasher.mix_u8(static_cast<uint8_t>(bp.cells[i].r));
        hasher.mix_u8(static_cast<uint8_t>(bp.cells[i].type));
        hasher.mix_u8(bp.cells[i].orientation);
        hasher.mix_u8(bp.cells[i].param);
    }

    const PhysiologyTraits& t = genome.traits;
    hasher.mix_f32(t.diet);
    hasher.mix_f32(t.toxin_resistance);
    hasher.mix_f32(t.temp_preference);
    hasher.mix_f32(t.base_r);
    hasher.mix_f32(t.base_g);
    hasher.mix_f32(t.base_b);
    hasher.mix_f32(t.growth_energy_ratio);
    hasher.mix_f32(t.spore_energy_ratio);
    hasher.mix_f32(t.repro_energy_ratio);
    hasher.mix_f32(t.offspring_energy_share);
    hasher.mix_f32(t.mating_preference);
    hasher.mix_f32(t.mutation_rate);

    hash_program(genome.program, hasher);
}

GpInstruction random_gp_instruction(Rng& rng) noexcept {
    GpInstruction inst{};
    // Slightly favor active ops over NOP.
    const uint8_t op = static_cast<uint8_t>(1U + rng.range_u32(kGpOpcodeCount - 1U));
    inst.opcode = op;
    inst.dst = random_writable_reg(rng);
    inst.src0 = random_readable_reg(rng);
    inst.src1 = random_readable_reg(rng);
    inst.src2 = random_readable_reg(rng);

    const GpOpcode eop = static_cast<GpOpcode>(op);
    if (eop == GpOpcode::JmpIf || eop == GpOpcode::JmpIfNot || eop == GpOpcode::Jmp) {
        // Bounded relative branch offset in [-6, +8], avoiding 0.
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

    // 1. Point mutations on existing non-Core cells.
    auto find_coord_idx = [&](int8_t q, int8_t r_coord) noexcept -> uint32_t {
        for (uint32_t k = 1; k < bp.count; ++k) {
            if (bp.cells[k].q == q && bp.cells[k].r == r_coord) {
                return k;
            }
        }
        return kMaxBodyCells;
    };

    for (uint32_t i = 1; i < bp.count; ++i) {
        if (rng.chance(r * 0.45f)) {
            const uint32_t kind = rng.range_u32(3U);
            if (kind == 0U) {
                bp.cells[i].type = random_non_core_cell_type(rng);
            } else if (kind == 1U) {
                bp.cells[i].orientation = static_cast<uint8_t>(rng.range_u32(6U));
            } else {
                bp.cells[i].param = static_cast<uint8_t>(rng.range_u32(3U));
            }
            // Keep bilateral mirror partner synchronized so sanitize_blueprint preserves mutations
            // regardless of which half of the symmetric pair was hit.
            if (bp.bilateral_symmetry && bp.cells[i].r != 0) {
                const auto [mq, mr] = hex_mirror(bp.cells[i].q, bp.cells[i].r);
                const uint32_t mi = find_coord_idx(mq, mr);
                if (mi < bp.count && mi != i) {
                    bp.cells[mi].type = bp.cells[i].type;
                    bp.cells[mi].orientation = hex_mirror_dir(bp.cells[i].orientation);
                    bp.cells[mi].param = bp.cells[i].param;
                }
            }
            ++mutations;
        }
    }

    // 2. Structural cell addition adjacent to an existing cell.
    if (bp.count < kMaxBodyCells && rng.chance(r * 0.70f)) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            const uint32_t anchor = rng.range_u32(bp.count);
            const uint32_t dir = rng.range_u32(6U);
            const int nq = static_cast<int>(bp.cells[anchor].q) + static_cast<int>(kHexDirs[dir].first);
            const int nr = static_cast<int>(bp.cells[anchor].r) + static_cast<int>(kHexDirs[dir].second);
            if (nq < -120 || nq > 120 || nr < -120 || nr > 120) {
                continue;
            }
            const int8_t cq = static_cast<int8_t>(nq);
            const int8_t cr = static_cast<int8_t>(nr);
            if (hex_distance(0, 0, cq, cr) >= static_cast<int>(kMaxBodyCells)) {
                continue;
            }
            if (!blueprint_has_coord(bp, bp.count, cq, cr)) {
                CellGene ng{};
                ng.q = cq;
                ng.r = cr;
                ng.type = random_non_core_cell_type(rng);
                ng.orientation = static_cast<uint8_t>(rng.range_u32(6U));
                ng.param = static_cast<uint8_t>(rng.range_u32(3U));
                bp.cells[bp.count++] = ng;
                ++mutations;
                break;
            }
        }
    }

    // 3. Structural cell removal (never removes Core at index 0).
    if (bp.count > 1U && rng.chance(r * 0.55f)) {
        const uint32_t rem = 1U + rng.range_u32(bp.count - 1U);
        const int8_t rem_q = bp.cells[rem].q;
        const int8_t rem_r = bp.cells[rem].r;
        for (uint32_t k = rem + 1U; k < bp.count; ++k) {
            bp.cells[k - 1U] = bp.cells[k];
        }
        --bp.count;
        // For bilaterally symmetric blueprints, also remove the mirror partner so
        // sanitize_blueprint does not immediately regenerate the deleted organ pair.
        if (bp.bilateral_symmetry && rem_r != 0 && bp.count > 1U) {
            const auto [mq, mr] = hex_mirror(rem_q, rem_r);
            const uint32_t mi = find_coord_idx(mq, mr);
            if (mi < bp.count) {
                for (uint32_t k = mi + 1U; k < bp.count; ++k) {
                    bp.cells[k - 1U] = bp.cells[k];
                }
                --bp.count;
            }
        }
        ++mutations;
    }

    // 4. Rare toggle of bilateral symmetry.
    if (rng.chance(r * 0.12f)) {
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
    perturb(tr.base_r, 0.08f);
    perturb(tr.base_g, 0.08f);
    perturb(tr.base_b, 0.08f);
    perturb(tr.growth_energy_ratio, 0.05f);
    perturb(tr.spore_energy_ratio, 0.05f);
    perturb(tr.repro_energy_ratio, 0.05f);
    perturb(tr.offspring_energy_share, 0.04f);
    perturb(tr.mating_preference, 0.08f);

    // Log-normal self-adaptation of evolvable mutation_rate.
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

    // Ensure empty programs can seed an instruction.
    if (prog.length == 0U && rng.chance(std::min(1.0f, r * 2.0f))) {
        prog.code[0] = random_gp_instruction(rng);
        prog.length = 1U;
        ++mutations;
    }

    // 1. Point mutations across existing instructions.
    for (uint32_t i = 0; i < prog.length; ++i) {
        if (!rng.chance(r * 0.65f)) {
            continue;
        }
        GpInstruction& inst = prog.code[i];
        const uint32_t field = rng.range_u32(7U);
        switch (field) {
            case 0U: { // Opcode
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
            case 1U: // dst
                inst.dst = random_writable_reg(rng);
                break;
            case 2U: // src0
                inst.src0 = random_readable_reg(rng);
                break;
            case 3U: // src1
                inst.src1 = random_readable_reg(rng);
                break;
            case 4U: // src2
                inst.src2 = random_readable_reg(rng);
                break;
            case 5U: // flags
                inst.flags ^= static_cast<uint8_t>(1U << rng.range_u32(3U));
                break;
            default: { // immediate perturbation or jump tweak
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

    // 2. Structural insertion of a new instruction.
    if (prog.length < kMaxGpInstructions && rng.chance(r * 0.55f)) {
        const uint32_t pos = rng.range_u32(static_cast<uint32_t>(prog.length) + 1U);
        for (uint32_t k = prog.length; k > pos; --k) {
            prog.code[k] = prog.code[k - 1U];
        }
        prog.code[pos] = random_gp_instruction(rng);
        ++prog.length;
        ++mutations;
    }

    // 3. Structural deletion of an instruction (keeps at least 1 instruction).
    if (prog.length > 1U && rng.chance(r * 0.45f)) {
        const uint32_t pos = rng.range_u32(prog.length);
        for (uint32_t k = pos + 1U; k < prog.length; ++k) {
            prog.code[k - 1U] = prog.code[k];
        }
        --prog.length;
        ++mutations;
    }

    // 4. Gene duplication or adjacent swap (promotes modular GP evolution).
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
    child.cells[0] = rng.chance(0.5f) ? sa.cells[0] : sb.cells[0];
    child.count = 1U;

    // Spatial/modular recombination: choose a random cut axis orientation in axial coords
    // and combine one half-plane from parent A with the complementary half-plane from parent B.
    const uint32_t axis = rng.range_u32(3U);
    const bool flip = rng.chance(0.5f);
    auto side_val = [&](const CellGene& g) noexcept -> int {
        if (axis == 0U) return static_cast<int>(g.q);
        if (axis == 1U) return static_cast<int>(g.r);
        return static_cast<int>(g.q) + static_cast<int>(g.r);
    };

    auto try_add = [&](const CellGene& g) noexcept {
        if (child.count >= kMaxBodyCells || (g.q == 0 && g.r == 0)) {
            return;
        }
        if (!blueprint_has_coord(child, child.count, g.q, g.r)) {
            child.cells[child.count++] = g;
        }
    };

    // Pass 1: preferred half-plane modules from A and B.
    for (uint32_t i = 1; i < sa.count; ++i) {
        const int s = side_val(sa.cells[i]);
        if ((flip ? (s <= 0) : (s >= 0))) {
            try_add(sa.cells[i]);
        }
    }
    for (uint32_t i = 1; i < sb.count; ++i) {
        const int s = side_val(sb.cells[i]);
        if ((flip ? (s > 0) : (s < 0))) {
            try_add(sb.cells[i]);
        }
    }
    // Pass 2: fill in shared/connecting modules from either parent so connectivity is preserved cleanly.
    const uint32_t max_len = std::max<uint32_t>(sa.count, sb.count);
    for (uint32_t i = 1; i < max_len && child.count < kMaxBodyCells; ++i) {
        const bool pick_a = rng.chance(0.5f);
        if (pick_a) {
            if (i < sa.count && rng.chance(0.35f)) try_add(sa.cells[i]);
            if (i < sb.count && rng.chance(0.35f)) try_add(sb.cells[i]);
        } else {
            if (i < sb.count && rng.chance(0.35f)) try_add(sb.cells[i]);
            if (i < sa.count && rng.chance(0.35f)) try_add(sa.cells[i]);
        }
    }

    return sanitize_blueprint(child);
}

PhysiologyTraits crossover_traits(const PhysiologyTraits& a, const PhysiologyTraits& b, Rng& rng) noexcept {
    const PhysiologyTraits sa = sanitize_traits(a);
    const PhysiologyTraits sb = sanitize_traits(b);

    auto mix = [&](float va, float vb) noexcept {
        if (rng.chance(0.5f)) {
            // Smooth linear interpolation between parent trait values.
            const float alpha = rng.uniform_f32(0.0f, 1.0f);
            return va + alpha * (vb - va);
        }
        return rng.chance(0.5f) ? va : vb;
    };

    PhysiologyTraits c{};
    c.diet = mix(sa.diet, sb.diet);
    c.toxin_resistance = mix(sa.toxin_resistance, sb.toxin_resistance);
    c.temp_preference = mix(sa.temp_preference, sb.temp_preference);
    c.base_r = mix(sa.base_r, sb.base_r);
    c.base_g = mix(sa.base_g, sb.base_g);
    c.base_b = mix(sa.base_b, sb.base_b);
    c.growth_energy_ratio = mix(sa.growth_energy_ratio, sb.growth_energy_ratio);
    c.spore_energy_ratio = mix(sa.spore_energy_ratio, sb.spore_energy_ratio);
    c.repro_energy_ratio = mix(sa.repro_energy_ratio, sb.repro_energy_ratio);
    c.offspring_energy_share = mix(sa.offspring_energy_share, sb.offspring_energy_share);
    c.mating_preference = mix(sa.mating_preference, sb.mating_preference);
    c.mutation_rate = mix(sa.mutation_rate, sb.mutation_rate);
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

    // Two-point linear GP block crossover: A[0..a1) + B[b1..b2) + A[a2..lenA)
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
    const uint32_t na = std::clamp<uint32_t>(a.count, 1U, kMaxBodyCells);
    const uint32_t nb = std::clamp<uint32_t>(b.count, 1U, kMaxBodyCells);

    // 1. Cell-type histogram L1 distance normalized by max cell count.
    std::array<int, kCellTypeCount> hist_a{};
    std::array<int, kCellTypeCount> hist_b{};
    for (uint32_t i = 0; i < na; ++i) {
        const uint8_t t = static_cast<uint8_t>(a.cells[i].type);
        if (t < kCellTypeCount) {
            ++hist_a[t];
        }
    }
    for (uint32_t i = 0; i < nb; ++i) {
        const uint8_t t = static_cast<uint8_t>(b.cells[i].type);
        if (t < kCellTypeCount) {
            ++hist_b[t];
        }
    }
    int hist_diff = 0;
    for (uint32_t t = 0; t < kCellTypeCount; ++t) {
        hist_diff += std::abs(hist_a[t] - hist_b[t]);
    }
    const float hist_d = static_cast<float>(hist_diff) / static_cast<float>(na + nb);

    // 2. Spatial hex-coordinate cell identity Jaccard distance (exact match on (q, r, type)).
    uint32_t matched = 0;
    for (uint32_t i = 0; i < na; ++i) {
        for (uint32_t j = 0; j < nb; ++j) {
            if (a.cells[i].q == b.cells[j].q &&
                a.cells[i].r == b.cells[j].r &&
                a.cells[i].type == b.cells[j].type) {
                ++matched;
                break;
            }
        }
    }
    const uint32_t union_cnt = na + nb - matched;
    const float spatial_d = union_cnt > 0U
        ? (1.0f - static_cast<float>(matched) / static_cast<float>(union_cnt))
        : 0.0f;

    // 3. Symmetry difference.
    const float sym_d = (a.bilateral_symmetry == b.bilateral_symmetry) ? 0.0f : 0.12f;

    return std::clamp(0.45f * hist_d + 0.50f * spatial_d + sym_d, 0.0f, 1.5f);
}

float compute_traits_distance(const PhysiologyTraits& a, const PhysiologyTraits& b) noexcept {
    const float d_diet = std::abs(a.diet - b.diet);
    const float d_tox = std::abs(a.toxin_resistance - b.toxin_resistance);
    const float d_temp = std::min(1.0f, std::abs(a.temp_preference - b.temp_preference) / 35.0f);
    const float d_col = (std::abs(a.base_r - b.base_r) +
                         std::abs(a.base_g - b.base_g) +
                         std::abs(a.base_b - b.base_b)) / 3.0f;
    const float d_grow = std::abs(a.growth_energy_ratio - b.growth_energy_ratio);
    const float d_repro = std::abs(a.repro_energy_ratio - b.repro_energy_ratio);
    const float d_share = std::abs(a.offspring_energy_share - b.offspring_energy_share) * 2.0f;
    const float d_mate = std::abs(a.mating_preference - b.mating_preference);

    const float weighted =
        0.24f * d_diet +
        0.14f * d_tox +
        0.16f * d_temp +
        0.16f * d_col +
        0.06f * d_grow +
        0.08f * d_repro +
        0.06f * d_share +
        0.10f * d_mate;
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

    // 1. Opcode histogram L1 distance.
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

    // 2. Positional instruction similarity across aligned prefix + length penalty.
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

    // Check existing extant daughter clades of parent_species_id before branching a duplicate clade.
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

    // Speciation event: branch a new daughter clade from parent_species_id!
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
