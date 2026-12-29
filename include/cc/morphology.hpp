#pragma once

#include "cc/social.hpp"
#include "cc/types.hpp"

#include <array>
#include <cmath>
#include <cstdint>

namespace cc {

constexpr uint32_t kMaxBodySegments = 24;
constexpr uint32_t kMaxBodyCells = kMaxBodySegments; // Compatibility alias for Milestone 7/8 transition
constexpr uint32_t kArchetypeCount = 14;

// Physical bounds for sanitized SegmentGene fields.
constexpr float kSegAttachUMin = 0.0f;
constexpr float kSegAttachUMax = 1.0f;
constexpr float kSegAttachPitchMin = -1.40f;
constexpr float kSegAttachPitchMax = 1.40f;
constexpr float kSegLengthMin = 1.5f;
constexpr float kSegLengthMax = 14.0f;
constexpr float kSegRadiusMin = 0.35f;
constexpr float kSegRadiusMax = 5.5f;
constexpr float kSegRestPitchMin = -1.35f;
constexpr float kSegRestPitchMax = 1.35f;
constexpr float kSegRestYawMin = -1.50f;
constexpr float kSegRestYawMax = 1.50f;
constexpr float kSegCpgAmpMax = 1.20f;
constexpr float kSegCpgFreqMin = 0.25f;
constexpr float kSegCpgFreqMax = 4.0f;
constexpr float kSegCpgWaterScaleMin = 0.15f;
constexpr float kSegCpgWaterScaleMax = 2.5f;
constexpr float kSymmetryAxisEps = 0.08f;

// Reference segment geometry corresponding to 1.0x OrganSpec nominal mass/HP/biomass.
constexpr float kSegRefLength = 4.5f;
constexpr float kSegRefRadius = 1.8f;
constexpr float kSegRefVolume = kSegRefLength * kSegRefRadius * kSegRefRadius;

enum class OrganType : uint8_t {
    Core = 0,             // Metabolic hub, GP brain host, digests ingested matter into ATP
    Mouth = 1,            // Grazes plants/algae, eats detritus/meat, bites soft enemy segments
    Spike = 2,            // Velocity- and mass-scaled melee puncture weapon / claw
    Armor = 3,            // High HP and spike/bite damage reduction; heavy mass & drag
    Muscle = 4,           // Motorized limb/tail segment producing locomotion & CPG torque
    Eye = 5,              // Directional 3D vision cone (distance, yaw/pitch, RGB, contrast, class)
    Photosynthesizer = 6, // Passive solar ATP generation (frond/leaf)
    Fat = 7,              // Expands max energy & biomass reserve capacity
    Venom = 8,            // Injects toxin on contact / poisons attackers on bite
    PheromoneGland = 9,   // Emits selected pheromone channel into world grid
    Grip = 10,            // Anchors to substrate/cliffs OR latches onto living host to siphon energy
    SporeSac = 11,        // Launches low-cost drifting propagule spores
    Wing = 12,            // Lightweight aerodynamic airfoil membrane producing lift & flapping thrust
    VocalSac = 13,        // Active acoustic emitter controlled by O_VOCAL + seg.param pitch/call register
    Ear = 14,             // Directional mechanoreceptor / lateral line (2.5x acoustic range & precise azimuth)
    BioLauncher = 15,     // Ranged bio-effector (param%3: 0=Silk/Web, 1=Ink/Smoke LOS blocker, 2=Spit Venom)
    Electrogen = 16,      // Short-range bio-electric stun pulse (O_SHOCK, 2x range underwater)
    Crest = 17,           // Lightweight ornamental display frill / deep-sea bioluminescent micro-fauna lure
    Count = 18
};

enum class SkinPatternType : uint8_t {
    Solid = 0,
    Countershaded = 1,
    WarningStripes = 2,
    CamoSpots = 3,
    BiolumBands = 4,
    Count = 5
};
constexpr uint32_t kSkinPatternTypeCount = static_cast<uint32_t>(SkinPatternType::Count);

using CellType = OrganType; // Compatibility alias for Milestone 7/8 transition
constexpr uint32_t kOrganTypeCount = static_cast<uint32_t>(OrganType::Count);
constexpr uint32_t kCellTypeCount = kOrganTypeCount;

enum class ArchetypeKind : uint8_t {
    AquaticGrazer = 0,
    AquaticHunter = 1,
    KelpAutotroph = 2,
    AmphibiousCrawler = 3,
    CoastalParasite = 4,
    QuadrupedGrazer = 5,
    RaptorialPredator = 6,
    ArmoredScavenger = 7,
    SkyGlider = 8,
    AerialRaptor = 9,
    HoverInsect = 10,
    AbyssalSerpent = 11,
    SaltatorialHopper = 12,
    CanopyFlora = 13,
    Count = 14
};

struct OrganSpec {
    OrganType type = OrganType::Core;
    const char* name = "Core";
    float mass = 1.0f;
    float max_hp = 10.0f;
    float drag = 0.25f;
    float basal_upkeep = 0.10f;     // Energy/sec baseline multiplier
    float energy_capacity = 4.0f;   // Contribution to max_energy
    float biomass_cost = 0.30f;     // Physical biomass per grown segment
    float damage_reduction = 0.0f;  // Fraction [0, 1) of melee/bite damage negated
};

using CellSpec = OrganSpec;

[[nodiscard]] const OrganSpec& organ_spec(OrganType type) noexcept;
[[nodiscard]] const char* organ_type_name(OrganType type) noexcept;
[[nodiscard]] inline const OrganSpec& cell_spec(OrganType type) noexcept { return organ_spec(type); }
[[nodiscard]] inline const char* cell_type_name(OrganType type) noexcept { return organ_type_name(type); }

enum class LatchType : uint8_t {
    None = 0,
    Rock = 1,
    Host = 2,
    CarryObject = 3,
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
    float rel_angle = 0.0f;    // Horizontal relative yaw [-pi, pi] in creature local frame
    float rel_pitch = 0.0f;    // Vertical relative pitch [-pi/2, pi/2] in creature local frame
    float color_r = 0.0f;
    float color_g = 0.0f;
    float color_b = 0.0f;
    float contrast = 0.0f;     // Visual contrast against local biome background [0, 1]
    VisionTargetClass target_class = VisionTargetClass::None;
    VisionSocialRelation social_rel = VisionSocialRelation::None;
    float target_dominance = 0.0f;
    uint32_t target_dense = EntityHandle::kInvalidSlot;
};

// 3-slot simultaneous 3D vision reading + closest-overall primary summary for HUD/inspector.
struct MultiVisionReading {
    VisionReading primary{};        // Closest overall detected target
    VisionReading threat_or_prey{}; // Slot 0: Closest non-kin/non-groupmate Creature or Spore
    VisionReading kin_or_mate{};    // Slot 1: Closest Kin, Groupmate, Alpha, or compatible conspecific
    VisionReading food_or_hazard{}; // Slot 2: Closest Food/Carcass/Egg or Rock obstacle
};

// 3D articulated body segment gene forming a rooted tree from Core (index 0, parent_idx = -1).
struct SegmentGene {
    // Topology
    int8_t parent_idx = -1;       // -1 for Root Core; 0 <= parent_idx < self_idx after BFS sanitization
    OrganType type = OrganType::Core;
    uint8_t param = 0;            // Organ-specific param (e.g., pheromone channel 0..2)

    // Attachment & Shape
    float attach_u = 0.5f;        // Attachment point along parent [0, 1] (0 = joint base, 1 = tip)
    float attach_yaw = 0.0f;      // Relative yaw [-pi, pi]; +left (+Y), -right (-Y)
    float attach_pitch = 0.0f;    // Relative pitch [-1.4, 1.4]; +up (+Z), -down (-Z)
    float length = kSegRefLength; // Segment length in world units
    float radius_x = kSegRefRadius; // Width (local Y half-axis)
    float radius_y = kSegRefRadius; // Thickness/height (local Z half-axis); flat => fin, cylindrical => leg

    // Motorized Joint & CPG Oscillator
    float rest_pitch = 0.0f;      // Resting joint pitch offset (rad)
    float rest_yaw = 0.0f;        // Resting joint yaw offset (rad)
    float cpg_amp_pitch = 0.0f;   // Pitch CPG oscillation amplitude (rad)
    float cpg_amp_yaw = 0.0f;     // Yaw CPG oscillation amplitude (rad; negated on mirror right side)
    float cpg_freq_mult = 1.0f;   // Oscillator frequency multiplier [0.25, 4.0]
    float cpg_phase = 0.0f;       // Oscillator phase offset [-pi, pi)
    float cpg_mirror_phase = kPi; // Phase offset added to mirrored twin (0 = in-phase, pi = anti-phase)
    float cpg_water_scale = 1.0f; // Amplitude multiplier when submerged [0.15, 2.5]
    uint8_t gp_channel = 0;       // 0 = pure CPG, 1 = pitch/hop (O_PITCH_JUMP), 2 = limb action (O_LIMB_ACTION)
};

struct BodyBlueprint {
    std::array<SegmentGene, kMaxBodySegments> segments{};
    uint8_t count = 1;
    bool bilateral_symmetry = false;
};

struct PhysiologyTraits {
    float diet = 0.0f;                    // [0, 1]: 0=herbivore, 0.5=omnivore, 1=carnivore/scavenger
    float toxin_resistance = 0.1f;        // [0, 1]: mitigates incoming toxin & speeds detoxification
    float temp_preference = 20.0f;        // Optimal ambient temperature (Celsius)
    float aquatic_terrestrial = 0.5f;     // [0, 1]: 0=gills (aquatic), 0.5=amphibious, 1=lungs (terrestrial)
    float buoyancy_bias = 0.0f;           // [-1, 1]: -1=heavy/sinker, 0=neutral, +1=buoyant/floater
    float base_r = 0.3f;                  // Genetic base RGB [0, 1]
    float base_g = 0.8f;
    float base_b = 0.4f;
    float growth_energy_ratio = 0.55f;    // Fraction of max_energy required to grow next segment
    float spore_energy_ratio = 0.68f;     // Fraction of max_energy required to launch a spore
    float repro_energy_ratio = 0.70f;     // Fraction of max_energy required for asexual/sexual reproduction
    float offspring_energy_share = 0.42f; // Fraction of parent energy invested in offspring
    float mating_preference = 0.50f;      // [0, 1]: 0=asexual bias, 1=sexual bias
    float mutation_rate = 0.08f;          // [0.005, 0.45]: evolvable mutation rate
    float sociability = 0.35f;            // [0, 1]: herd/pack affinity & group cohesion
    float dominance_drive = 0.35f;        // [0, 1]: alpha contest ambition & leadership
    float parental_care = 0.30f;          // [0, 1]: family bonding, juvenile feeding & protection
    float pack_coordination = 0.30f;      // [0, 1]: group hunting rally, flanking & kill sharing
    float sexual_dimorphism = 0.35f;      // [0, 1]: < 0.25 allows hermaphrodites; >= 0.25 Male/Female split + dimorphic traits
    uint8_t pattern_type = 0;             // SkinPatternType [0..4]: Solid/Countershaded/WarningStripes/CamoSpots/BiolumBands
    float pattern_scale = 0.50f;          // [0.15, 1.0]: procedural skin pattern frequency/scale
    float pattern_contrast = 0.35f;       // [0, 1]: procedural skin pattern contrast & aposematic/camo salience
    float oviparity = 0.25f;              // [0, 1]: < 0.50 live birth (viviparous), >= 0.50 lays incubated Egg (oviparous)
    float mate_pref_ornament = 0.35f;     // [0, 1]: sexual selection weight for Crest flare, glow & skin contrast
    float mate_pref_song = 0.35f;         // [0, 1]: sexual selection weight for recent VocalSac courtship calls
    float mate_pref_dominance = 0.30f;    // [0, 1]: sexual selection weight for suitor dominance & vigor
    float mate_selectivity = 0.08f;       // [0, 1]: minimum weighted courtship score threshold required to accept a suitor
};

[[nodiscard]] constexpr uint8_t pack_skin_pattern_byte(const PhysiologyTraits& t) noexcept {
    const uint8_t ptype = static_cast<uint8_t>(t.pattern_type % kSkinPatternTypeCount) & 0x07U;
    const float sc_n = (t.pattern_scale - 0.15f) / 0.85f;
    const int sc_q = static_cast<int>(sc_n * 3.0f + 0.5f);
    const uint8_t sc2 = static_cast<uint8_t>(sc_q < 0 ? 0 : (sc_q > 3 ? 3 : sc_q));
    const int ct_q = static_cast<int>(t.pattern_contrast * 7.0f + 0.5f);
    const uint8_t ct3 = static_cast<uint8_t>(ct_q < 0 ? 0 : (ct_q > 7 ? 7 : ct_q));
    return static_cast<uint8_t>(ptype | (sc2 << 3U) | (ct3 << 5U));
}

struct ActuatorState {
    float gait_drive = 0.0f;                      // [-1, 1] Primary locomotion / CPG gait drive
    float thrust = 0.0f;                          // Mirror of gait_drive for legacy compatibility
    float turn = 0.0f;                            // [-1, 1] Differential left/right steering & rudder
    float pitch_jump = 0.0f;                      // [-1, 1] Pitch / dive / hop control (gp_channel == 1)
    float limb_action = 0.0f;                     // [-1, 1] Active strike / jaw / pincer control (gp_channel == 2)
    float ingest = 0.0f;                          // [0, 1] Mouth grazing / scavenging / biting
    float latch = 0.0f;                           // [0, 1] > 0.5 engages Grip substrate/host latch
    float venom = 0.0f;                           // [0, 1] Active venom injection boost
    std::array<float, 3> pheromone_emit = {0.0f, 0.0f, 0.0f}; // [0, 1] per channel
    float color_shift = 0.0f;                     // [-1, 1] Unified active chromatic shift (O_COLOR_RGB)
    float color_shift_r = 0.0f;                   // Derived RGB shift components [-1, 1]
    float color_shift_g = 0.0f;
    float color_shift_b = 0.0f;
    float color_glow = 0.0f;                      // [0, 1] Active bioluminescent glow
    bool want_dormant = false;                    // Dormancy / torpor toggle
    bool want_spore = false;                      // SporeSac launch request
    bool want_reproduce_asexual = false;          // Mitosis / budding reproduction trigger
    bool want_reproduce_sexual = false;           // Sexual mating readiness trigger
    float social_cohesion = 0.0f;                 // [-1, 1]: >0 flock/follow group or parent, <0 disperse
    float social_signal = 0.0f;                   // [-1, 1]: >0.5 rally/alarm/display, <-0.5 submit/yield
    float share_care = 0.0f;                      // [0, 1]: >0.5 actively feed hungry nearby juveniles/kin
    float dominance_act = 0.0f;                   // [0, 1]: >0.5 challenge rival / stand ground in dominance spar
    float display = 0.0f;                         // [0, 1]: Crest/frill display & lure flare (Milestone B)
    float vocal = 0.0f;                           // [0, 1]: Active VocalSac emission intensity (Milestone B)
    float launch = 0.0f;                          // [0, 1]: BioLauncher projectile fire trigger (Milestone B)
    float shock = 0.0f;                           // [0, 1]: Electrogen stun pulse trigger (Milestone B)
    float carry = 0.0f;                           // [0, 1]: Grip object carrying trigger (Milestone C)
    float court = 0.0f;                           // [0, 1]: Active courtship display/approach drive (Milestone D)
};

// Compact CoM-relative 3D pose for a single body segment (40 bytes, down from 104 bytes).
// World-space positions and sweep velocities are evaluated into stack-allocated SegmentWorldPose
// workspaces during Pass 1B, keeping BodyState L1/L2-compact across 100,000+ organisms.
struct SegmentPose {
    Vec3 local_joint{};     // Body-local CoM-relative joint base position (12 B)
    Vec3 local_tip{};       // Body-local CoM-relative distal tip position (12 B)
    Quat local_orient{};    // Body-local segment orientation (+X along joint -> tip) (16 B)

    [[nodiscard]] constexpr Vec3 local_mid() const noexcept {
        return (local_joint + local_tip) * 0.5f;
    }

    [[nodiscard]] Vec3 world_mid(Vec3 root_pos, Quat root_orient) const noexcept {
        return root_pos + root_orient.rotate_vec(local_mid());
    }
};
static_assert(sizeof(SegmentPose) == 40, "SegmentPose must be compact 40 bytes");

// Transient stack-allocated world-space forward-kinematics output for Pass 1B limb forces & tests.
struct SegmentWorldPose {
    Vec3 joint_pos{};       // World-space joint base position
    Vec3 tip_pos{};         // World-space distal tip position
    Quat world_orient{};    // World-space segment orientation (+X along joint -> tip)
    Vec3 tip_vel{};         // World-space distal tip velocity (world units/sec)
    float joint_pitch = 0.0f;
    float joint_yaw = 0.0f;

    [[nodiscard]] constexpr Vec3 mid_pos() const noexcept {
        return (joint_pos + tip_pos) * 0.5f;
    }
};
using SegmentWorldWorkspace = std::array<SegmentWorldPose, kMaxBodySegments>;

struct BodyState {
    std::array<float, kMaxBodySegments> segment_hp{};
    std::array<SegmentPose, kMaxBodySegments> poses{};
    std::array<int8_t, kMaxBodySegments> segment_side{}; // -1 = right, 0 = centerline, +1 = left
    uint32_t grown_mask = 1U;                            // Bit k == 1 iff blueprint segment k is alive & attached
    uint8_t grown_count = 1;
    Vec3 com{};                                          // Rest-pose CoM in raw segment-tree space
    float bounding_radius = 4.0f;
    float total_mass = 1.0f;
    Vec3 inertia_diag{8.0f, 8.0f, 8.0f};                 // 3D principal inertia (Ix, Iy, Iz) about CoM
    float total_inertia = 8.0f;                          // Yaw inertia (= inertia_diag.z)
    float total_fin_area = 0.0f;                         // Hydrodynamic fin area summed over grown segments
    float total_wing_area = 0.0f;                        // Aerodynamic wing area summed over grown segments
    float total_drag = 1.0f;
    float total_max_energy = 24.0f;
    float total_max_hp = 18.0f;
    float total_hp = 18.0f;
    float total_upkeep = 0.14f;
    float living_biomass = 0.40f;
    float max_biomass = 1.20f;
    std::array<uint8_t, kOrganTypeCount> type_counts{};

    [[nodiscard]] bool is_segment_grown(uint32_t k) const noexcept {
        return k < kMaxBodySegments && ((grown_mask & (1U << k)) != 0U);
    }

    [[nodiscard]] bool is_cell_grown(uint32_t k) const noexcept {
        return is_segment_grown(k);
    }
};

// Transforms a local 2D CoM-relative offset (lx, ly) into world delta given precomputed (cos_a, sin_a).
[[nodiscard]] constexpr Vec2 local_to_world_offset(float lx, float ly, float cos_a, float sin_a) noexcept {
    return {
        lx * cos_a - ly * sin_a,
        lx * sin_a + ly * cos_a,
    };
}

// Shape-driven physical metrics for individual 3D segments.
[[nodiscard]] float segment_volume_ratio(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_mass(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_max_hp(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_biomass_cost(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_energy_capacity(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_basal_upkeep(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_drag(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_flatness(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_fin_area(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_wing_area(const SegmentGene& seg) noexcept;
[[nodiscard]] float segment_bounding_radius(const SegmentGene& seg) noexcept;
[[nodiscard]] bool segment_is_fin_like(const SegmentGene& seg) noexcept;
[[nodiscard]] bool segment_is_wing_like(const SegmentGene& seg) noexcept;
[[nodiscard]] bool segment_is_leg_like(const SegmentGene& seg) noexcept;

// Symmetry helpers for 3D segment trees.
[[nodiscard]] bool is_segment_on_centerline(const SegmentGene& seg) noexcept;
[[nodiscard]] std::array<int8_t, kMaxBodySegments> compute_segment_sides(const BodyBlueprint& bp) noexcept;
[[nodiscard]] SegmentGene make_mirrored_segment(
    const SegmentGene& seg,
    int8_t mirror_parent_idx,
    int8_t src_side
) noexcept;
[[nodiscard]] int8_t find_mirror_segment(const BodyBlueprint& bp, uint32_t seg_idx) noexcept;

// Sanitizes a single SegmentGene's dimensions, angles, CPG parameters, and organ type.
[[nodiscard]] SegmentGene sanitize_segment(const SegmentGene& raw, bool is_root) noexcept;

// Validates, clamps, expands bilateral symmetry of left/right limb subtrees (if enabled),
// and orders all reachable segments in canonical BFS topological order from Core (index 0).
[[nodiscard]] BodyBlueprint sanitize_blueprint(const BodyBlueprint& raw) noexcept;

// Sanitizes physiological traits to finite, valid ranges.
[[nodiscard]] PhysiologyTraits sanitize_traits(const PhysiologyTraits& raw) noexcept;

// Initializes BodyState for a sanitized blueprint with `initial_grown_segments` segments grown
// (0 = grow entire blueprint; clamped to [1, bp.count]).
void init_body_state(
    BodyState& body,
    const BodyBlueprint& bp,
    uint32_t initial_grown_segments = 0,
    float drag_scale = 1.0f
) noexcept;

// Recomputes 3D CoM, rest-pose local segment poses, bounding_radius, mass, 3D inertia_diag,
// fin area, drag, capacities, segment sides, and type counts from currently grown segments.
// Returns the 3D shift in raw tree CoM (new_com - old_com).
Vec3 recompute_body_physics(
    BodyState& body,
    const BodyBlueprint& bp,
    float drag_scale = 1.0f
) noexcept;

// Forward kinematics evaluator: updates CoM-local `body.poses[k]` and optionally writes
// world-space `joint_pos`, `tip_pos`, `world_orient`, `joint_pitch/yaw`, and `tip_vel`
// into `out_world`. When `out_world == nullptr`, skips world-space quaternion rotations.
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
    float dt = 0.0f,
    SegmentWorldWorkspace* out_world = nullptr,
    bool prev_world_valid = false
) noexcept;

// Fast fused Pass-1B sweep FK evaluator: evaluates `old_phase -> new_phase` in stack memory,
// updates `body.poses` to `new_phase`, and populates `out_world` with exact `tip_vel`.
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
) noexcept;

// Finds the next blueprint segment index eligible to grow (ungrown with a currently grown parent).
// Returns kMaxBodySegments if the body is fully grown or no eligible segment exists.
[[nodiscard]] uint32_t find_next_growth_segment(
    const BodyState& body,
    const BodyBlueprint& bp
) noexcept;
[[nodiscard]] inline uint32_t find_next_growth_cell(
    const BodyState& body,
    const BodyBlueprint& bp
) noexcept {
    return find_next_growth_segment(body, bp);
}

// Removes any non-core segments whose parent chain no longer connects to Core (index 0).
// Returns the number of detached segments pruned and writes their total biomass cost into `out_biomass`.
uint32_t prune_disconnected_segments(
    BodyState& body,
    const BodyBlueprint& bp,
    float& out_biomass
) noexcept;
inline uint32_t prune_disconnected_cells(
    BodyState& body,
    const BodyBlueprint& bp,
    float& out_biomass
) noexcept {
    return prune_disconnected_segments(body, bp, out_biomass);
}

// ============================================================================
// 14 Multi-Habitat 3D Primordial Archetypes + Aquatic-Origin Seed
// ============================================================================
[[nodiscard]] const char* archetype_name(ArchetypeKind kind) noexcept;

[[nodiscard]] BodyBlueprint make_aquatic_grazer_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_aquatic_hunter_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_kelp_autotroph_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_amphibious_crawler_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_coastal_parasite_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_quadruped_grazer_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_raptorial_predator_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_armored_scavenger_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_sky_glider_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_aerial_raptor_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_hover_insect_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_abyssal_serpent_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_saltatorial_hopper_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_canopy_flora_blueprint() noexcept;
[[nodiscard]] BodyBlueprint make_aquatic_origin_seed_blueprint() noexcept;

[[nodiscard]] PhysiologyTraits make_aquatic_grazer_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_aquatic_hunter_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_kelp_autotroph_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_amphibious_crawler_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_coastal_parasite_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_quadruped_grazer_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_raptorial_predator_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_armored_scavenger_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_sky_glider_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_aerial_raptor_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_hover_insect_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_abyssal_serpent_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_saltatorial_hopper_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_canopy_flora_traits() noexcept;
[[nodiscard]] PhysiologyTraits make_aquatic_origin_seed_traits() noexcept;

[[nodiscard]] BodyBlueprint make_archetype_blueprint(uint32_t archetype_idx) noexcept;
[[nodiscard]] PhysiologyTraits make_archetype_traits(uint32_t archetype_idx) noexcept;

// Legacy archetype blueprint aliases for Milestone 7/8 transition.
[[nodiscard]] inline BodyBlueprint make_autotroph_blueprint() noexcept { return make_kelp_autotroph_blueprint(); }
[[nodiscard]] inline BodyBlueprint make_grazer_blueprint() noexcept { return make_aquatic_grazer_blueprint(); }
[[nodiscard]] inline BodyBlueprint make_predator_blueprint() noexcept { return make_aquatic_hunter_blueprint(); }
[[nodiscard]] inline BodyBlueprint make_parasite_blueprint() noexcept { return make_coastal_parasite_blueprint(); }
[[nodiscard]] inline BodyBlueprint make_anchored_filter_blueprint() noexcept { return make_kelp_autotroph_blueprint(); }

} // namespace cc
