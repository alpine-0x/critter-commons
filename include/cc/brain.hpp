#pragma once

#include "cc/morphology.hpp"
#include "cc/types.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace cc {

// ============================================================================
// Sparse Neuromodulated Plastic CTRNN + Explicit Homeostatic Drives
// ============================================================================
// Fixed-capacity, zero-allocation continuous-time recurrent neural network:
//   - 64 Inputs  = 59 multi-modal sensors + 5 explicit homeostatic drives
//   - 20 Hidden  = leaky recurrent CTRNN neurons with evolvable time constants
//   - 28 Outputs = 26 actuators (all locomotion/combat/social/repro + Milestones B-D)
//                  + 2 internal neuromodulation & attention neurons
//   - Up to 192 sparse synapses with Q8.8 base weights & 3-factor Hebbian plasticity

constexpr uint32_t kBrainSensorCount = 59;
constexpr uint32_t kBrainDriveCount = 5;
constexpr uint32_t kBrainInputCount = kBrainSensorCount + kBrainDriveCount; // 64
constexpr uint32_t kBrainHiddenCount = 20;
constexpr uint32_t kBrainOutputCount = 28; // 26 actuators + O_MODULATOR & O_ATTENTION
constexpr uint32_t kBrainTotalNodes = kBrainInputCount + kBrainHiddenCount + kBrainOutputCount; // 112

constexpr uint32_t kBrainDriveBase = kBrainSensorCount;                     // 59
constexpr uint32_t kBrainHiddenBase = kBrainInputCount;                     // 64
constexpr uint32_t kBrainOutputBase = kBrainInputCount + kBrainHiddenCount; // 84

constexpr uint32_t kMaxBrainSynapses = 192;
constexpr uint8_t kMinActiveHidden = 2;
constexpr uint8_t kMaxActiveHidden = static_cast<uint8_t>(kBrainHiddenCount);

constexpr float kBrainWeightScale = 1.0f / 256.0f;     // Q8.8 base weight scale
constexpr float kBrainBaseWeightMax = 8.0f;            // [-8.0, +8.0] -> [-2048, +2048]
constexpr float kBrainLiveWeightMax = 6.0f;            // Runtime plastic weight clamp
constexpr float kBrainLiveWeightScale = 1.0f / 4096.0f;// Q3.12 live plastic weight scale (16x Q8.8)
constexpr int16_t kBrainLiveWeightMaxQ = 24576;        // 6.0f * 4096.0f = 24576 <= 32767
constexpr float kBrainPlasticRateMax = 0.6f;           // plastic_q [-127..127] -> [-0.6, +0.6]
constexpr float kBrainTauMin = 0.05f;              // Seconds
constexpr float kBrainTauMax = 8.0f;               // Seconds
constexpr float kBrainBiasMax = 2.0f;

// Synapse flag bits.
constexpr uint8_t kSynapseFlagEnabled = 1U << 0;
constexpr uint8_t kSynapseRuleShift = 1U;
constexpr uint8_t kSynapseRuleMask = 0x06U; // bits 1..2

enum class PlasticityRule : uint8_t {
    Hebbian = 0,       // Oja-stabilized 3-factor Hebbian: eta * mod * (pre * post - decay * post^2 * w)
    AntiHebb = 1,      // Anti-Hebbian decorrelation / habituation
    ModulatedOnly = 2, // Presynaptic-gated value/aversion learning: eta * mod * pre
    Count = 3
};

// Named node indices across the 112-node CTRNN graph.
enum BrainNode : uint8_t {
    // Bank 0A: Vitals, Environment, Touch & Clock Sensors [0..24]
    S_ENERGY = 0,         // [0, 1] Energy fraction
    S_HP = 1,             // [0, 1] HP fraction
    S_OXYGEN = 2,         // [0, 1] Respiratory oxygen reserve
    S_HYDRATION = 3,      // [0, 1] Hydration reserve
    S_TOXIN = 4,          // [0, 2] Scaled toxin load
    S_SUN = 5,            // [0, 1] Local sunlight
    S_TEMP_DIFF = 6,      // [-1, 1] (local_temp - temp_pref) * 0.05
    S_NUTRIENT = 7,       // Local dissolved nutrient density
    S_PLANT = 8,          // Local plant/algae density
    S_DETRITUS = 9,       // Local detritus density
    S_WATER_DEPTH = 10,   // [-2, 2] Positive underwater, negative on land
    S_SLOPE_FWD = 11,     // [-2, 2] Terrain slope ahead along heading
    S_PITCH = 12,         // [-1.5, 1.5] Current torso pitch (rad)
    S_LIMB_CONTACT = 13,  // [0, 1] Fraction of limbs in ground contact
    S_FLOW_FWD = 14,      // Water current forward component
    S_FLOW_LAT = 15,      // Water current lateral component
    S_PHERO0 = 16,        // Food pheromone intensity
    S_PHERO1 = 17,        // Alarm pheromone intensity
    S_PHERO2 = 18,        // Territory/mate pheromone intensity
    S_P0_LAT = 19,        // Food pheromone lateral gradient
    S_P1_LAT = 20,        // Alarm pheromone lateral gradient
    S_TOUCH_ENT = 21,     // {0, 1} Contacting another entity
    S_LATCH = 22,         // [0, 1] Active Grip latch indicator
    S_CLOCK_SIN = 23,     // [-1, 1] Internal oscillator sin
    S_CLOCK_COS = 24,     // [-1, 1] Internal oscillator cos

    // Bank 0B: Social, Aerial & Micro-Fauna Sensors [25..35]
    S_SOCIAL_ANG = 25,    // [-1, 1] Relative yaw to herd/pack center, Alpha, or parent
    S_SOCIAL_DIST = 26,   // [0, 1] Normalized distance to social anchor
    S_KIN_DENSITY = 27,   // [0, 1] Normalized nearby groupmates & family kin
    S_DOM_DIFF = 28,      // [-1, 1] tanh((rival_dom - self_dom) * 0.25)
    S_PACK_TGT_ANG = 29,  // [-1, 1] Relative yaw to active pack hunt target
    S_ALARM = 30,         // [0, 1] Local / propagated herd alarm
    S_SOCIAL_ROLE = 31,   // [0, 1] Current social role scaled [0..1]
    S_ALTITUDE = 32,      // [0, 1] Normalized height above max(terrain_z, sea_z)
    S_UPDRAFT = 33,       // [-0.25, 1.5] Thermal/orographic updraft strength
    S_MICRO_DIST = 34,    // [0, 1] Proximity (1 - dist) to nearest edible micro-fauna (0 = none)
    S_MICRO_ANG = 35,     // [-1, 1] Relative yaw to nearest edible micro-fauna

    // Bank 0C: 3-Slot 3D Vision [36..50]
    // Slot 0: Closest non-kin/non-groupmate Creature or Spore
    S_THREAT_DIST = 36,     // [0, 1] Proximity (1 - d) of threat/prey (0 = none)
    S_THREAT_ANG = 37,      // [-1, 1] Horizontal yaw / pi
    S_THREAT_PITCH = 38,    // [-1, 1] Vertical pitch / (pi/2)
    S_THREAT_R = 39,        // [0, 1] Target RGB red
    S_THREAT_G = 40,        // [0, 1] Target RGB green
    S_THREAT_B = 41,        // [0, 1] Target RGB blue
    S_THREAT_CONTRAST = 42, // [0, 1] Target visual contrast (aposematic salience)
    // Slot 1: Closest Kin, Groupmate, Alpha, or compatible-sex conspecific
    S_MATE_DIST = 43,       // [0, 1] Proximity (1 - d) of kin/mate (0 = none)
    S_MATE_ANG = 44,        // [-1, 1] Horizontal yaw / pi
    S_MATE_DOM = 45,        // [-1, 1] Relative dominance of seen kin/mate
    S_MATE_REL = 46,        // [0, 1] Relation (0.33=Kin, 0.67=Groupmate, 1.0=Alpha)
    // Slot 2: Closest Food/Carcass/Egg or Rock hazard
    S_OBJ_DIST = 47,        // [0, 1] Proximity (1 - d) of object (0 = none)
    S_OBJ_ANG = 48,         // [-1, 1] Horizontal yaw / pi
    S_OBJ_PITCH = 49,       // [-1, 1] Vertical pitch / (pi/2)
    S_OBJ_CLASS = 50,       // +1.0 = Food/Carcass/Egg, -1.0 = Rock/Hazard, 0.0 = None

    // Bank 0D: Acoustics / Vibration & Proprioception [51..58]
    S_SOUND_INTENSITY = 51, // [0, 1] Strongest audible sound/vibration amplitude
    S_SOUND_ANG = 52,       // [-1, 1] Relative yaw / pi toward sound source
    S_SOUND_PITCH = 53,     // [0, 1] Normalized frequency / sound kind cue
    S_SOUND_IS_KIN = 54,    // +1.0 = kin/groupmate, -1.0 = non-kin, 0.0 = silent
    S_SPEED = 55,           // [0, 1] Normalized torso speed tanh(|v| / 25)
    S_THREAT_DOM = 56,      // [-1, 1] Relative dominance of threat/prey vs self
    S_SHELTER = 57,         // [0, 1] Local canopy/ledge shelter cover (Milestone C)
    S_AGE_NORM = 58,        // [0, 1] Normalized maturity progress

    // Bank 0E: Explicit Homeostatic Drives [59..63]
    D_HUNGER = 59,
    D_FEAR = 60,
    D_MATING = 61,
    D_SOCIAL = 62,
    D_FATIGUE = 63,

    // Bank 1: Leaky Recurrent CTRNN Hidden Neurons [64..83]
    H0 = 64,  H1 = 65,  H2 = 66,  H3 = 67,  H4 = 68,
    H5 = 69,  H6 = 70,  H7 = 71,  H8 = 72,  H9 = 73,
    H10 = 74, H11 = 75, H12 = 76, H13 = 77, H14 = 78,
    H15 = 79, H16 = 80, H17 = 81, H18 = 82, H19 = 83,

    // Bank 2: Actuator Outputs + Internal Neuromodulation [84..111]
    O_GAIT_DRIVE = 84,      // [-1, 1] Primary locomotion / CPG gait drive
    O_TURN = 85,            // [-1, 1] Differential steering & rudder yaw
    O_PITCH_JUMP = 86,      // [-1, 1] Dive/climb pitch or terrestrial hop/pounce
    O_LIMB_ACTION = 87,     // [-1, 1] Active strike / jaw / pincer actuation
    O_INGEST = 88,          // [0, 1] Mouth grazing / scavenging / biting
    O_LATCH = 89,           // [0, 1] Grip substrate/host latch
    O_VENOM = 90,           // [0, 1] Active venom injection boost
    O_PHERO0 = 91,          // [0, 1] Food pheromone emission
    O_PHERO1 = 92,          // [0, 1] Alarm pheromone emission
    O_PHERO2 = 93,          // [0, 1] Territory/mate pheromone emission
    O_COLOR_RGB = 94,       // [-1, 1] Active chromatic shift (warm <-> cool)
    O_GLOW = 95,            // [0, 1] Active bioluminescent glow
    O_DORMANT = 96,         // > 0.5 Dormancy / torpor toggle
    O_SPORE = 97,           // > 0.5 SporeSac launch request
    O_REPRO_ASEX = 98,      // > 0.5 Asexual reproduction trigger
    O_REPRO_SEX = 99,       // > 0.5 Sexual reproduction trigger
    O_SOCIAL_COHESION = 100,// [-1, 1] Flocking/following drive
    O_SOCIAL_SIGNAL = 101,  // [-1, 1] Rally/alarm/display (> 0.5) or appease (< -0.5)
    O_SHARE_CARE = 102,     // [0, 1] Parental provisioning & cleaner grooming
    O_DOMINANCE = 103,      // [0, 1] Rival dominance challenge / stand ground
    O_DISPLAY = 104,        // [0, 1] Crest/frill display & lure flare (Milestone B)
    O_VOCAL = 105,          // [0, 1] Active VocalSac call trigger (Milestone B)
    O_LAUNCH = 106,         // [0, 1] BioLauncher projectile fire (Milestone B)
    O_SHOCK = 107,          // [0, 1] Electrogen stun pulse (Milestone B)
    O_CARRY = 108,          // [0, 1] Grip object carrying (Milestone C)
    O_COURT = 109,          // [0, 1] Active courtship drive (Milestone D)
    O_MODULATOR = 110,      // [-1, 1] Internal cognitive neuromodulator
    O_ATTENTION = 111,      // [-1, 1] Internal attentional gain/gate
};

struct BrainSynapse {
    uint8_t src = 0;                     // [0 .. kBrainOutputBase - 1]
    uint8_t dst = kBrainHiddenBase;      // [kBrainHiddenBase .. kBrainTotalNodes - 1]
    int16_t weight_q = 0;                // Q8.8 base genetic weight in [-8.0, +8.0]
    int8_t  plastic_q = 0;               // [-127..127] -> evolvable plasticity rate eta in [-0.6, +0.6]
    uint8_t flags = kSynapseFlagEnabled; // bit 0: enabled, bits 1..2: PlasticityRule

    constexpr bool operator==(const BrainSynapse&) const noexcept = default;
};
static_assert(sizeof(BrainSynapse) == 6, "BrainSynapse must be exactly 6 bytes packed");

struct BrainGenome {
    std::array<BrainSynapse, kMaxBrainSynapses> synapses{};
    std::array<float, kBrainHiddenCount> hidden_tau{
        0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f,
        0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f
    };
    std::array<float, kBrainHiddenCount> hidden_bias{};
    std::array<float, kBrainOutputCount> output_bias{};
    uint16_t synapse_count = 0;
    uint8_t  active_hidden = 6;       // Evolvable active hidden count [2..20]
    uint8_t  plasticity_decay_q = 24; // Homeostatic weight return-to-baseline rate [0..255]

    // Derived execution caches populated by sanitize_brain() (excluded from genetic operator== & hash):
    std::array<float, kBrainHiddenCount> hidden_inv_tau{
        2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f,
        2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f
    };
    uint16_t recurrent_syn_begin = 0; // First synapse index with src >= kBrainHiddenBase
    uint16_t plastic_syn_begin = 0;   // First enabled plastic synapse index
    uint16_t plastic_syn_end = 0;     // One-past-last enabled plastic synapse index
    uint16_t plastic_syn_count = 0;   // Number of enabled synapses with plastic_q != 0
    bool caches_valid = false;

    constexpr bool operator==(const BrainGenome& o) const noexcept {
        if (synapse_count != o.synapse_count ||
            active_hidden != o.active_hidden ||
            plasticity_decay_q != o.plasticity_decay_q) {
            return false;
        }
        const uint32_t n = synapse_count <= kMaxBrainSynapses ? synapse_count : kMaxBrainSynapses;
        for (uint32_t i = 0; i < n; ++i) {
            if (!(synapses[i] == o.synapses[i])) {
                return false;
            }
        }
        for (uint32_t i = 0; i < kBrainHiddenCount; ++i) {
            if (hidden_tau[i] != o.hidden_tau[i] || hidden_bias[i] != o.hidden_bias[i]) {
                return false;
            }
        }
        for (uint32_t i = 0; i < kBrainOutputCount; ++i) {
            if (output_bias[i] != o.output_bias[i]) {
                return false;
            }
        }
        return true;
    }
};

[[nodiscard]] constexpr int16_t brain_encode_live_weight(float w) noexcept {
    if (!(w == w)) {
        return 0;
    }
    const float clamped = w > kBrainLiveWeightMax ? kBrainLiveWeightMax
                        : (w < -kBrainLiveWeightMax ? -kBrainLiveWeightMax : w);
    const float scaled = clamped * 4096.0f;
    const int iv = static_cast<int>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
    return static_cast<int16_t>(iv > kBrainLiveWeightMaxQ ? kBrainLiveWeightMaxQ
                               : (iv < -kBrainLiveWeightMaxQ ? -kBrainLiveWeightMaxQ : iv));
}

[[nodiscard]] constexpr float brain_decode_live_weight(int16_t wq) noexcept {
    return static_cast<float>(wq) * kBrainLiveWeightScale;
}

struct BrainRuntimeState {
    std::array<float, kBrainHiddenCount> hidden{};          // Persistent recurrent state [-1, 1]
    std::array<int16_t, kMaxBrainSynapses> live_weights_q{};// Q3.12 lifetime-adapted weights (init from genome)
    std::array<float, kBrainDriveCount> drives{};           // Hunger, Fear, Mating, Social, Fatigue
    float last_reward_mod = 0.0f;                           // Cached 3-factor neuromodulator [-1, 1]
    float prev_energy_frac = 0.5f;
    float prev_hp_frac = 1.0f;
    float prev_toxin = 0.0f;

    [[nodiscard]] constexpr float live_weight(size_t idx) const noexcept {
        return brain_decode_live_weight(live_weights_q[idx]);
    }

    constexpr void set_live_weight(size_t idx, float w) noexcept {
        live_weights_q[idx] = brain_encode_live_weight(w);
    }
};

struct BrainDriveContext {
    float energy_frac = 0.5f;
    float hp_frac = 1.0f;
    float toxin_norm = 0.0f;
    float alarm = 0.0f;
    float threat_prox = 0.0f;
    float threat_dom = 0.0f;
    float kin_density = 0.0f;
    float sociability = 0.35f;
    float repro_energy_ratio = 0.70f;
    float oxygen = 1.0f;
    float hydration = 1.0f;
    float sunlight = 0.5f;
    float speed_norm = 0.0f;
    bool repro_ready = false;
    bool is_herbivore = false;
};

struct BrainDebugState {
    std::array<float, kBrainTotalNodes> nodes{};
    std::array<float, kBrainDriveCount> drives{};
    float last_reward_mod = 0.0f;
    float mean_plastic_delta = 0.0f;
};

// Fixed-point encoding/decoding helpers for synapse weights & plasticity rates.
[[nodiscard]] constexpr int16_t brain_encode_weight(float w) noexcept {
    if (!(w == w)) {
        return 0;
    }
    const float clamped = w > kBrainBaseWeightMax ? kBrainBaseWeightMax
                        : (w < -kBrainBaseWeightMax ? -kBrainBaseWeightMax : w);
    const float scaled = clamped * 256.0f;
    return static_cast<int16_t>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
}

[[nodiscard]] constexpr float brain_decode_weight(int16_t wq) noexcept {
    return static_cast<float>(wq) * kBrainWeightScale;
}

[[nodiscard]] constexpr int8_t brain_encode_plastic(float eta) noexcept {
    if (!(eta == eta)) {
        return 0;
    }
    const float clamped = eta > kBrainPlasticRateMax ? kBrainPlasticRateMax
                        : (eta < -kBrainPlasticRateMax ? -kBrainPlasticRateMax : eta);
    const float scaled = (clamped / kBrainPlasticRateMax) * 127.0f;
    const int iv = static_cast<int>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
    return static_cast<int8_t>(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
}

[[nodiscard]] constexpr float brain_decode_plastic(int8_t pq) noexcept {
    return (static_cast<float>(pq) / 127.0f) * kBrainPlasticRateMax;
}

[[nodiscard]] constexpr uint8_t make_synapse_flags(
    bool enabled = true,
    PlasticityRule rule = PlasticityRule::Hebbian
) noexcept {
    const uint8_t r = static_cast<uint8_t>(static_cast<uint8_t>(rule) % static_cast<uint8_t>(PlasticityRule::Count));
    return static_cast<uint8_t>((enabled ? kSynapseFlagEnabled : 0U) | (r << kSynapseRuleShift));
}

[[nodiscard]] constexpr bool synapse_enabled(const BrainSynapse& s) noexcept {
    return (s.flags & kSynapseFlagEnabled) != 0U;
}

[[nodiscard]] constexpr PlasticityRule synapse_rule(const BrainSynapse& s) noexcept {
    const uint8_t r = static_cast<uint8_t>((s.flags & kSynapseRuleMask) >> kSynapseRuleShift);
    return (r < static_cast<uint8_t>(PlasticityRule::Count))
        ? static_cast<PlasticityRule>(r)
        : PlasticityRule::Hebbian;
}

[[nodiscard]] constexpr uint16_t synapse_key(uint8_t src, uint8_t dst) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(src) << 8) | static_cast<uint16_t>(dst));
}

// Sanitizes a BrainGenome in-place: clamps parameters, normalizes endpoints,
// merges duplicate (src, dst) synapses, and sorts canonically by synapse_key(src, dst).
void sanitize_brain(BrainGenome& brain) noexcept;

// Initializes runtime state (live_weights copied from genetic weights, hidden zeroed).
void init_brain_runtime(
    BrainRuntimeState& state,
    const BrainGenome& genome,
    float energy_frac = 0.5f,
    float hp_frac = 1.0f,
    float toxin_norm = 0.0f
) noexcept;

// Computes the 5 explicit homeostatic drives in [0, 1].
[[nodiscard]] std::array<float, kBrainDriveCount> compute_homeostatic_drives(
    const BrainDriveContext& ctx
) noexcept;

// Deterministic zero-alloc CTRNN integration + 3-factor neuromodulated Hebbian plasticity step.
// Updates `state` in-place (hidden, live_weights, drives, reward_mod, prev_*), writes raw tanh
// outputs into `out_outputs`, and optionally populates `debug_out`.
void step_brain(
    const BrainGenome& genome,
    const std::array<float, kBrainSensorCount>& sensors,
    const BrainDriveContext& drive_ctx,
    float dt,
    BrainRuntimeState& state,
    std::array<float, kBrainOutputCount>& out_outputs,
    BrainDebugState* debug_out = nullptr,
    bool apply_plasticity = true,
    bool fast_math = false
) noexcept;

// Translates the 28 CTRNN output values into a clamped ActuatorState.
[[nodiscard]] ActuatorState actuators_from_brain_outputs(
    const std::array<float, kBrainOutputCount>& outputs
) noexcept;

// Mean absolute plastic weight divergence |live_w - base_w| across enabled plastic synapses.
[[nodiscard]] float compute_brain_plasticity_delta(
    const BrainGenome& genome,
    const BrainRuntimeState& state
) noexcept;

// Naming & CLI inspection utilities.
[[nodiscard]] const char* brain_node_name(uint8_t node) noexcept;
[[nodiscard]] const char* brain_drive_name(uint32_t drive_idx) noexcept;
[[nodiscard]] const char* plasticity_rule_name(PlasticityRule rule) noexcept;
[[nodiscard]] std::string describe_brain(
    const BrainGenome& genome,
    const BrainRuntimeState* runtime = nullptr
);

// Deterministic state hashing for genomes and runtime states.
void hash_brain(const BrainGenome& brain, StateHasher& hasher) noexcept;
void hash_brain_runtime(
    const BrainRuntimeState& state,
    uint16_t synapse_count,
    StateHasher& hasher
) noexcept;

// Primordial Plastic CTRNN brains for all 14 multi-habitat 3D archetypes + aquatic-origin seed.
[[nodiscard]] BrainGenome make_aquatic_grazer_brain() noexcept;
[[nodiscard]] BrainGenome make_aquatic_hunter_brain() noexcept;
[[nodiscard]] BrainGenome make_kelp_autotroph_brain() noexcept;
[[nodiscard]] BrainGenome make_amphibious_crawler_brain() noexcept;
[[nodiscard]] BrainGenome make_coastal_parasite_brain() noexcept;
[[nodiscard]] BrainGenome make_quadruped_grazer_brain() noexcept;
[[nodiscard]] BrainGenome make_raptorial_predator_brain() noexcept;
[[nodiscard]] BrainGenome make_armored_scavenger_brain() noexcept;
[[nodiscard]] BrainGenome make_sky_glider_brain() noexcept;
[[nodiscard]] BrainGenome make_aerial_raptor_brain() noexcept;
[[nodiscard]] BrainGenome make_hover_insect_brain() noexcept;
[[nodiscard]] BrainGenome make_abyssal_serpent_brain() noexcept;
[[nodiscard]] BrainGenome make_saltatorial_hopper_brain() noexcept;
[[nodiscard]] BrainGenome make_canopy_flora_brain() noexcept;
[[nodiscard]] BrainGenome make_aquatic_origin_seed_brain() noexcept;
[[nodiscard]] BrainGenome make_archetype_brain(uint32_t archetype_idx) noexcept;

} // namespace cc
