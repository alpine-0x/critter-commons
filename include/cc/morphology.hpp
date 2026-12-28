#pragma once

#include "cc/types.hpp"

#include <array>
#include <cmath>
#include <cstdint>

namespace cc {

constexpr uint32_t kMaxBodyCells = 32;
constexpr float kSqrt3 = 1.7320508075688772f;
constexpr float kHalfSqrt3 = 0.8660254037844386f;

enum class CellType : uint8_t {
    Core = 0,             // Metabolic hub, GP brain host, digests ingested matter into ATP
    Mouth = 1,            // Grazes plants/algae, eats detritus/meat, bites soft enemy cells
    Spike = 2,            // Velocity- and mass-scaled melee puncture weapon
    Armor = 3,            // High HP and spike/bite damage reduction; heavy mass & drag
    Muscle = 4,           // Directional thrust & rotational torque relative to center of mass
    Eye = 5,              // Directional vision ray/cone (distance, RGB, contrast, target class)
    Photosynthesizer = 6, // Passive solar ATP generation
    Fat = 7,              // Expands max energy & biomass reserve capacity
    Venom = 8,            // Injects toxin on contact / poisons attackers on bite
    PheromoneGland = 9,   // Emits selected pheromone channel into world grid
    Grip = 10,            // Anchors to rock obstacles OR latches onto living host to siphon energy
    SporeSac = 11,        // Launches low-cost drifting propagule spores
    Count = 12
};

constexpr uint32_t kCellTypeCount = static_cast<uint32_t>(CellType::Count);

struct CellSpec {
    CellType type = CellType::Core;
    const char* name = "Core";
    float mass = 1.0f;
    float max_hp = 10.0f;
    float drag = 0.25f;
    float basal_upkeep = 0.10f;     // Energy/sec baseline multiplier
    float energy_capacity = 4.0f;   // Contribution to max_energy
    float biomass_cost = 0.30f;     // Physical biomass per grown cell
    float damage_reduction = 0.0f;  // Fraction [0, 1) of melee/bite damage negated
};

[[nodiscard]] const CellSpec& cell_spec(CellType type) noexcept;
[[nodiscard]] const char* cell_type_name(CellType type) noexcept;

enum class LatchType : uint8_t {
    None = 0,
    Rock = 1,
    Host = 2,
};

enum class VisionTargetClass : uint8_t {
    None = 0,
    Creature = 1,
    Spore = 2,
    Rock = 3,
    Food = 4,
};

struct VisionReading {
    float distance = 1.0f;     // Normalized [0, 1], 1.0 = nothing detected
    float rel_angle = 0.0f;    // Relative angle [-pi, pi] in creature local frame
    float color_r = 0.0f;
    float color_g = 0.0f;
    float color_b = 0.0f;
    float contrast = 0.0f;     // Visual contrast against local biome background [0, 1]
    VisionTargetClass target_class = VisionTargetClass::None;
    uint32_t target_dense = EntityHandle::kInvalidSlot;
};

struct CellGene {
    int8_t q = 0;
    int8_t r = 0;
    CellType type = CellType::Core;
    uint8_t orientation = 0; // 0..5 => local angle = orientation * (pi / 3)
    uint8_t param = 0;       // Cell-specific parameter (e.g., pheromone channel 0..2)
};

struct BodyBlueprint {
    std::array<CellGene, kMaxBodyCells> cells{};
    uint8_t count = 1;
    bool bilateral_symmetry = false;
};

struct PhysiologyTraits {
    float diet = 0.0f;                    // [0, 1]: 0=herbivore, 0.5=omnivore, 1=carnivore/scavenger
    float toxin_resistance = 0.1f;        // [0, 1]: mitigates incoming toxin & speeds detoxification
    float temp_preference = 20.0f;        // Optimal ambient temperature (Celsius)
    float base_r = 0.3f;                  // Genetic base RGB [0, 1]
    float base_g = 0.8f;
    float base_b = 0.4f;
    float growth_energy_ratio = 0.65f;    // Fraction of max_energy required to grow next cell
    float spore_energy_ratio = 0.75f;     // Fraction of max_energy required to launch a spore
    float repro_energy_ratio = 0.78f;     // Fraction of max_energy required for asexual/sexual reproduction
    float offspring_energy_share = 0.42f; // Fraction of parent energy invested in offspring
    float mating_preference = 0.50f;      // [0, 1]: 0=asexual bias, 1=sexual bias
    float mutation_rate = 0.08f;          // [0.005, 0.45]: evolvable mutation rate
};

struct ActuatorState {
    float thrust = 0.0f;                          // [-1, 1] Muscle forward/reverse drive
    float turn = 0.0f;                            // [-1, 1] Muscle steering torque
    float ingest = 0.0f;                          // [0, 1] Mouth grazing / scavenging / biting
    float latch = 0.0f;                           // [0, 1] > 0.5 engages Grip rock/host latch
    float venom = 0.0f;                           // [0, 1] Active venom injection boost
    std::array<float, 3> pheromone_emit = {0.0f, 0.0f, 0.0f}; // [0, 1] per channel
    float color_shift_r = 0.0f;                   // [-1, 1] dynamic color shift
    float color_shift_g = 0.0f;                   // [-1, 1]
    float color_shift_b = 0.0f;                   // [-1, 1]
    float color_glow = 0.0f;                      // [0, 1] active bioluminescent glow
    bool want_dormant = false;                    // Dormancy / torpor toggle
    bool want_spore = false;                      // SporeSac launch request
    bool want_reproduce_asexual = false;          // Mitosis / budding reproduction trigger
    bool want_reproduce_sexual = false;           // Sexual mating readiness trigger
};

struct BodyState {
    std::array<float, kMaxBodyCells> cell_hp{};
    std::array<float, kMaxBodyCells> cell_lx{}; // Local offset relative to current CoM
    std::array<float, kMaxBodyCells> cell_ly{};
    uint32_t grown_mask = 1U;                   // Bit k == 1 iff blueprint cell k is alive & attached
    uint8_t grown_count = 1;
    float cell_radius = 4.0f;
    float com_x = 0.0f;                         // CoM in raw hex lattice space
    float com_y = 0.0f;
    float bounding_radius = 4.0f;
    float total_mass = 1.0f;
    float total_inertia = 8.0f;
    float total_drag = 1.0f;
    float total_max_energy = 24.0f;
    float total_max_hp = 18.0f;
    float total_hp = 18.0f;
    float total_upkeep = 0.14f;
    float living_biomass = 0.40f;
    float max_biomass = 1.20f;
    std::array<uint8_t, kCellTypeCount> type_counts{};

    [[nodiscard]] bool is_cell_grown(uint32_t k) const noexcept {
        return k < kMaxBodyCells && ((grown_mask & (1U << k)) != 0U);
    }
};

// Six unit hex neighbor steps in axial (q, r) coordinates matching orientation 0..5.
inline constexpr std::array<std::pair<int8_t, int8_t>, 6> kHexDirs = {{
    {1, 0},   // dir 0: 0 deg (+X)
    {0, 1},   // dir 1: 60 deg
    {-1, 1},  // dir 2: 120 deg
    {-1, 0},  // dir 3: 180 deg (-X)
    {0, -1},  // dir 4: 240 deg
    {1, -1},  // dir 5: 300 deg
}};

[[nodiscard]] constexpr Vec2 hex_to_local(int8_t q, int8_t r, float cell_radius) noexcept {
    const float spacing = 2.0f * cell_radius;
    const float fq = static_cast<float>(q);
    const float fr = static_cast<float>(r);
    return {
        spacing * (fq + 0.5f * fr),
        spacing * (kHalfSqrt3 * fr),
    };
}

[[nodiscard]] constexpr int hex_distance(int8_t q1, int8_t r1, int8_t q2, int8_t r2) noexcept {
    const int dq = static_cast<int>(q1) - static_cast<int>(q2);
    const int dr = static_cast<int>(r1) - static_cast<int>(r2);
    const int ds = -dq - dr;
    const int aq = dq < 0 ? -dq : dq;
    const int ar = dr < 0 ? -dr : dr;
    const int as = ds < 0 ? -ds : ds;
    return (aq + ar + as) / 2;
}

[[nodiscard]] constexpr bool hex_are_adjacent(int8_t q1, int8_t r1, int8_t q2, int8_t r2) noexcept {
    return hex_distance(q1, r1, q2, r2) == 1;
}

// Bilateral mirror across the local forward (+X, y = 0) axis.
[[nodiscard]] constexpr std::pair<int8_t, int8_t> hex_mirror(int8_t q, int8_t r) noexcept {
    return {static_cast<int8_t>(q + r), static_cast<int8_t>(-r)};
}

[[nodiscard]] constexpr uint8_t hex_mirror_dir(uint8_t dir) noexcept {
    return static_cast<uint8_t>((6U - (dir % 6U)) % 6U);
}

[[nodiscard]] inline Vec2 hex_dir_unit(uint8_t orientation) noexcept {
    constexpr std::array<Vec2, 6> kUnit = {{
        {1.0f, 0.0f},
        {0.5f, kHalfSqrt3},
        {-0.5f, kHalfSqrt3},
        {-1.0f, 0.0f},
        {-0.5f, -kHalfSqrt3},
        {0.5f, -kHalfSqrt3},
    }};
    return kUnit[orientation % 6U];
}

// Transforms a local CoM-relative offset (lx, ly) into world delta given precomputed (cos_a, sin_a).
[[nodiscard]] constexpr Vec2 local_to_world_offset(float lx, float ly, float cos_a, float sin_a) noexcept {
    return {
        lx * cos_a - ly * sin_a,
        lx * sin_a + ly * cos_a,
    };
}

// Validates, deduplicates, expands bilateral symmetry (if enabled), and orders cells in BFS
// topological order from Core (0, 0) so cell-by-cell growth is always connected.
BodyBlueprint sanitize_blueprint(const BodyBlueprint& raw) noexcept;

// Sanitizes physiological traits to finite, valid ranges.
PhysiologyTraits sanitize_traits(const PhysiologyTraits& raw) noexcept;

// Initializes BodyState for a sanitized blueprint with `initial_grown_cells` cells grown
// (0 = grow entire blueprint; clamped to [1, bp.count]).
void init_body_state(
    BodyState& body,
    const BodyBlueprint& bp,
    uint32_t initial_grown_cells,
    float cell_radius,
    float drag_scale = 1.0f
) noexcept;

// Recomputes CoM, cell_lx/ly, bounding_radius, mass, inertia, drag, capacities, and type counts
// from the currently grown cells. Returns the shift in raw lattice CoM (new_com - old_com).
Vec2 recompute_body_physics(
    BodyState& body,
    const BodyBlueprint& bp,
    float drag_scale = 1.0f
) noexcept;

// Finds the next blueprint cell index eligible to grow (not yet grown, adjacent to an alive cell).
// Returns kMaxBodyCells if the body is fully grown or no adjacent cell exists.
[[nodiscard]] uint32_t find_next_growth_cell(
    const BodyState& body,
    const BodyBlueprint& bp
) noexcept;

// Removes any non-core cells that are no longer connected to Core (0, 0) after damage/severing.
// Returns the number of detached cells pruned and writes their total biomass cost into `out_biomass`.
uint32_t prune_disconnected_cells(
    BodyState& body,
    const BodyBlueprint& bp,
    float& out_biomass
) noexcept;

// Primordial archetype blueprints covering all 12 cell types.
[[nodiscard]] BodyBlueprint make_autotroph_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_grazer_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_predator_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_armored_scavenger_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_parasite_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_anchored_filter_blueprint() noexcept;

} // namespace cc
