#pragma once

#include "cc/brain.hpp"
#include "cc/morphology.hpp"
#include "cc/rng.hpp"
#include "cc/types.hpp"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cc {

// Complete dual GA (morphology + physiology/life-history) + Plastic CTRNN genome.
struct Genome {
    BodyBlueprint blueprint{};
    PhysiologyTraits traits{};
    BrainGenome brain{};
};

void sanitize_genome(Genome& genome) noexcept;
void hash_genome(const Genome& genome, StateHasher& hasher) noexcept;

// Builds complete multi-habitat primordial archetype genomes (0..13) and aquatic-origin seed.
[[nodiscard]] Genome make_archetype_genome(uint32_t archetype_idx) noexcept;
[[nodiscard]] Genome make_aquatic_origin_seed_genome() noexcept;

// Generates a random valid Plastic CTRNN synapse targeting active hidden or output nodes.
[[nodiscard]] BrainSynapse random_brain_synapse(uint8_t active_hidden, Rng& rng) noexcept;

// Mutation operators (return count of mutation events applied).
uint32_t mutate_blueprint(BodyBlueprint& bp, Rng& rng, float rate) noexcept;
uint32_t mutate_traits(PhysiologyTraits& tr, Rng& rng, float rate) noexcept;
uint32_t mutate_brain(BrainGenome& brain, Rng& rng, float rate) noexcept;
uint32_t mutate_genome(Genome& genome, Rng& rng, float rate_scale = 1.0f) noexcept;

// Crossover operators (recombining two parents deterministically).
[[nodiscard]] BodyBlueprint crossover_blueprints(const BodyBlueprint& a, const BodyBlueprint& b, Rng& rng) noexcept;
[[nodiscard]] PhysiologyTraits crossover_traits(const PhysiologyTraits& a, const PhysiologyTraits& b, Rng& rng) noexcept;
[[nodiscard]] BrainGenome crossover_brains(const BrainGenome& a, const BrainGenome& b, Rng& rng) noexcept;
[[nodiscard]] Genome crossover_genomes_raw(const Genome& a, const Genome& b, Rng& rng) noexcept;
[[nodiscard]] Genome crossover_genomes(const Genome& a, const Genome& b, Rng& rng, float mutation_rate_scale = 1.0f) noexcept;

// Deterministic, symmetric genetic distance metrics in [0, +inf) (typically [0, 1]).
[[nodiscard]] float compute_blueprint_distance(const BodyBlueprint& a, const BodyBlueprint& b) noexcept;
[[nodiscard]] float compute_traits_distance(const PhysiologyTraits& a, const PhysiologyTraits& b) noexcept;
[[nodiscard]] float compute_brain_distance(const BrainGenome& a, const BrainGenome& b) noexcept;
[[nodiscard]] float compute_brain_distance_sanitized(const BrainGenome& a, const BrainGenome& b) noexcept;
[[nodiscard]] float compute_genome_distance(const Genome& a, const Genome& b) noexcept;
[[nodiscard]] float compute_genome_distance_sanitized(const Genome& a, const Genome& b) noexcept;
[[nodiscard]] float compute_entity_genome_distance(
    const BodyBlueprint& bp_a,
    const PhysiologyTraits& tr_a,
    const BrainGenome& br_a,
    const BodyBlueprint& bp_b,
    const PhysiologyTraits& tr_b,
    const BrainGenome& br_b
) noexcept;

// Species clade metadata tracked by PhylogenyTracker.
struct SpeciesRecord {
    uint32_t species_id = 0;
    uint32_t parent_species_id = 0; // 0 for primordial/abiogenesis founder clades
    uint64_t founder_entity_id = 0;
    uint64_t founded_tick = 0;
    uint64_t extinct_tick = 0;      // 0 while extant (alive_count > 0)
    uint32_t alive_count = 0;
    uint32_t peak_population = 0;
    uint64_t total_births = 0;
    uint64_t total_deaths = 0;
    uint32_t max_generation = 0;
    Genome representative{};
};

// Deterministic clade & species lineage tracker using genetic-distance clustering.
class PhylogenyTracker {
public:
    void clear() noexcept;

    // Registers a new founder species (parent_species_id = 0). If preferred_id != 0 and unused, uses it.
    uint32_t register_founder_species(
        const Genome& representative,
        uint64_t founder_entity_id,
        uint64_t tick,
        uint32_t preferred_id = 0
    );

    // Ensures `species_id` exists in the registry (registers as founder if missing). Returns resolved id.
    uint32_t ensure_species_registered(
        uint32_t species_id,
        const Genome& representative,
        uint64_t founder_entity_id,
        uint64_t tick
    );

    // Classifies an offspring relative to its primary parent species.
    // If genetic distance from parent species' representative exceeds `speciation_threshold`,
    // branches a new daughter clade with parent_species_id = parent_species_id.
    // Note: does NOT increment alive_count; call on_entity_spawned() once the entity is committed.
    uint32_t classify_offspring(
        uint32_t parent_species_id,
        const Genome& child_genome,
        uint64_t child_entity_id,
        uint64_t tick,
        float speciation_threshold
    );

    void on_entity_spawned(uint32_t species_id, uint32_t generation, uint64_t tick) noexcept;
    void on_entity_died(uint32_t species_id, uint64_t tick) noexcept;

    [[nodiscard]] const SpeciesRecord* find_species(uint32_t species_id) const noexcept;
    [[nodiscard]] const std::vector<SpeciesRecord>& all_species() const noexcept { return records_; }
    [[nodiscard]] uint32_t extant_species_count() const noexcept;
    [[nodiscard]] uint32_t extinct_species_count() const noexcept;
    [[nodiscard]] uint32_t total_species_count() const noexcept { return static_cast<uint32_t>(records_.size()); }
    [[nodiscard]] uint32_t next_species_id() const noexcept { return next_species_id_; }

    // Restores full state (used by .ccworld deserialization).
    void restore(uint32_t next_species_id, std::vector<SpeciesRecord> records);

    void hash_state(StateHasher& hasher) const noexcept;

private:
    [[nodiscard]] SpeciesRecord* find_species_mut(uint32_t species_id) noexcept;
    SpeciesRecord& insert_record(SpeciesRecord rec);
    void add_extant_daughter(uint32_t parent_sid, uint32_t daughter_sid);
    void remove_extant_daughter(uint32_t parent_sid, uint32_t daughter_sid) noexcept;
    void rebuild_extant_daughters();

    uint32_t next_species_id_ = 1;
    std::vector<SpeciesRecord> records_; // Always kept sorted ascending by species_id.
    // parent_species_id -> sorted ascending list of extant (alive_count > 0) daughter species_ids.
    // Note: individual vectors are always iterated in sorted species_id order (never map bucket order).
    std::unordered_map<uint32_t, std::vector<uint32_t>> extant_daughters_;
};

} // namespace cc
