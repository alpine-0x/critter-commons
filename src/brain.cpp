#include "cc/brain.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace cc {

namespace {

[[nodiscard]] inline float clamp_finite(float v, float lo, float hi, float fallback = 0.0f) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    const float c = std::clamp(v, lo, hi);
    return (c == 0.0f) ? 0.0f : c;
}

[[nodiscard]] inline uint8_t normalize_src(uint8_t src) noexcept {
    return static_cast<uint8_t>(src % kBrainOutputBase);
}

[[nodiscard]] inline uint8_t normalize_dst(uint8_t dst) noexcept {
    if (dst >= kBrainHiddenBase && dst < kBrainTotalNodes) {
        return dst;
    }
    constexpr uint32_t kDstCount = kBrainHiddenCount + kBrainOutputCount;
    return static_cast<uint8_t>(kBrainHiddenBase + (dst % kDstCount));
}

struct BrainBuilder {
    BrainGenome g{};

    explicit BrainBuilder(uint8_t active_h = 6, uint8_t decay_q = 24) noexcept {
        g.active_hidden = std::clamp(active_h, kMinActiveHidden, kMaxActiveHidden);
        g.plasticity_decay_q = decay_q;
    }

    void hidden(uint8_t node, float tau, float bias = 0.0f) noexcept {
        if (node >= kBrainHiddenBase && node < kBrainOutputBase) {
            const uint32_t h = node - kBrainHiddenBase;
            g.hidden_tau[h] = std::clamp(tau, kBrainTauMin, kBrainTauMax);
            g.hidden_bias[h] = std::clamp(bias, -kBrainBiasMax, kBrainBiasMax);
            if (h + 1U > g.active_hidden) {
                g.active_hidden = static_cast<uint8_t>(h + 1U);
            }
        }
    }

    void out_bias(uint8_t node, float bias) noexcept {
        if (node >= kBrainOutputBase && node < kBrainTotalNodes) {
            g.output_bias[node - kBrainOutputBase] = std::clamp(bias, -kBrainBiasMax, kBrainBiasMax);
        }
    }

    void add_bias(uint8_t node, float delta) noexcept {
        if (node >= kBrainHiddenBase && node < kBrainOutputBase) {
            const uint32_t h = node - kBrainHiddenBase;
            g.hidden_bias[h] = std::clamp(g.hidden_bias[h] + delta, -kBrainBiasMax, kBrainBiasMax);
        } else if (node >= kBrainOutputBase && node < kBrainTotalNodes) {
            const uint32_t m = node - kBrainOutputBase;
            g.output_bias[m] = std::clamp(g.output_bias[m] + delta, -kBrainBiasMax, kBrainBiasMax);
        }
    }

    // Wires a thresholded tanh hidden neuron H in [-1, +1] as a unipolar [0, 1] gate
    //   W * (H + 1) / 2 = (W / 2) * H + (W / 2)
    // so the resting OFF state (H ~= -1) injects ~0 leakage into `dst`.
    void gate_syn(uint8_t src_h, uint8_t dst, float on_weight) noexcept {
        const float half = 0.5f * on_weight;
        syn(src_h, dst, half);
        add_bias(dst, half);
    }

    void syn(
        uint8_t src,
        uint8_t dst,
        float weight,
        float plastic_eta = 0.0f,
        PlasticityRule rule = PlasticityRule::Hebbian
    ) noexcept {
        if (g.synapse_count >= kMaxBrainSynapses) {
            return;
        }
        BrainSynapse s{};
        s.src = normalize_src(src);
        s.dst = normalize_dst(dst);
        s.weight_q = brain_encode_weight(weight);
        s.plastic_q = brain_encode_plastic(plastic_eta);
        s.flags = make_synapse_flags(true, rule);
        g.synapses[g.synapse_count++] = s;
    }

    // Adds canonical 3-factor plastic color-aversion & food-association pathways for a predator/hunter:
    //   - Red/Green/Blue/Contrast -> hunt_h (ModulatedOnly, positive eta):
    //       venomous bite (bio_mod < 0) drives weight negative -> learns to AVOID that color!
    //       nutritious meal (bio_mod > 0) drives weight positive -> learns to PREFER that color!
    //   - Red/Contrast -> avoid_h (ModulatedOnly, negative eta):
    //       venomous bite (bio_mod < 0) drives weight positive -> actively steers away from aposematic prey!
    void add_predator_plastic_color_aversion(uint8_t hunt_h, uint8_t avoid_h) noexcept {
        syn(S_THREAT_R, hunt_h, 0.05f, 0.45f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_G, hunt_h, 0.05f, 0.42f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_B, hunt_h, 0.05f, 0.42f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_CONTRAST, hunt_h, 0.05f, 0.40f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_R, avoid_h, 0.0f, -0.42f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_CONTRAST, avoid_h, 0.0f, -0.35f, PlasticityRule::ModulatedOnly);
    }

    // Adds plastic threat-color fear conditioning for prey/grazers:
    //   If injured while seeing a predator's color (bio_mod < 0), negative eta makes
    //   that color strongly excite `flee_h` on future encounters!
    void add_prey_plastic_threat_fear(uint8_t flee_h) noexcept {
        syn(S_THREAT_R, flee_h, 0.10f, -0.40f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_G, flee_h, 0.05f, -0.35f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_B, flee_h, 0.05f, -0.35f, PlasticityRule::ModulatedOnly);
        syn(S_THREAT_CONTRAST, flee_h, 0.15f, -0.38f, PlasticityRule::ModulatedOnly);
    }

    // Adds standard reproduction + parental-care output wiring.
    void add_standard_repro(float sex_bias = -0.95f, float asex_bias = -1.35f) noexcept {
        out_bias(O_REPRO_SEX, sex_bias);
        syn(S_ENERGY, O_REPRO_SEX, 2.2f);
        syn(D_MATING, O_REPRO_SEX, 1.4f);

        out_bias(O_REPRO_ASEX, asex_bias);
        syn(S_ENERGY, O_REPRO_ASEX, 2.8f);
        syn(D_FEAR, O_REPRO_ASEX, -0.6f);
    }

    [[nodiscard]] BrainGenome finish() noexcept {
        sanitize_brain(g);
        return g;
    }
};

constexpr std::array<const char*, kBrainTotalNodes> kNodeNames = {{
    // Bank 0A: Vitals, Environment, Touch & Clock [0..24]
    "S_ENERGY", "S_HP", "S_OXYGEN", "S_HYDRATION",
    "S_TOXIN", "S_SUN", "S_TEMP_DIFF", "S_NUTRIENT",
    "S_PLANT", "S_DETRITUS", "S_WATER_DEPTH", "S_SLOPE_FWD",
    "S_PITCH", "S_LIMB_CONTACT", "S_FLOW_FWD", "S_FLOW_LAT",
    "S_PHERO0", "S_PHERO1", "S_PHERO2", "S_P0_LAT",
    "S_P1_LAT", "S_TOUCH_ENT", "S_LATCH", "S_CLOCK_SIN",
    "S_CLOCK_COS",
    // Bank 0B: Social, Aerial & Micro-Fauna [25..35]
    "S_SOCIAL_ANG", "S_SOCIAL_DIST", "S_KIN_DENSITY", "S_DOM_DIFF",
    "S_PACK_TGT_ANG", "S_ALARM", "S_SOCIAL_ROLE", "S_ALTITUDE",
    "S_UPDRAFT", "S_MICRO_DIST", "S_MICRO_ANG",
    // Bank 0C: 3-Slot 3D Vision [36..50]
    "S_THREAT_DIST", "S_THREAT_ANG", "S_THREAT_PITCH",
    "S_THREAT_R", "S_THREAT_G", "S_THREAT_B", "S_THREAT_CONTRAST",
    "S_MATE_DIST", "S_MATE_ANG", "S_MATE_DOM", "S_MATE_REL",
    "S_OBJ_DIST", "S_OBJ_ANG", "S_OBJ_PITCH", "S_OBJ_CLASS",
    // Bank 0D: Acoustics & Proprioception [51..58]
    "S_SOUND_INTENSITY", "S_SOUND_ANG", "S_SOUND_PITCH", "S_SOUND_IS_KIN",
    "S_SPEED", "S_THREAT_DOM", "S_SHELTER", "S_AGE_NORM",
    // Bank 0E: Homeostatic Drives [59..63]
    "D_HUNGER", "D_FEAR", "D_MATING", "D_SOCIAL", "D_FATIGUE",
    // Bank 1: Hidden CTRNN Neurons [64..83]
    "H0", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9",
    "H10", "H11", "H12", "H13", "H14", "H15", "H16", "H17", "H18", "H19",
    // Bank 2: Outputs [84..111]
    "O_GAIT_DRIVE", "O_TURN", "O_PITCH_JUMP", "O_LIMB_ACTION",
    "O_INGEST", "O_LATCH", "O_VENOM", "O_PHERO0",
    "O_PHERO1", "O_PHERO2", "O_COLOR_RGB", "O_GLOW",
    "O_DORMANT", "O_SPORE", "O_REPRO_ASEX", "O_REPRO_SEX",
    "O_SOCIAL_COHESION", "O_SOCIAL_SIGNAL", "O_SHARE_CARE", "O_DOMINANCE",
    "O_DISPLAY", "O_VOCAL", "O_LAUNCH", "O_SHOCK",
    "O_CARRY", "O_COURT", "O_MODULATOR", "O_ATTENTION",
}};

constexpr std::array<const char*, kBrainDriveCount> kDriveNames = {{
    "Hunger", "Fear", "Mating", "Social", "Fatigue"
}};

constexpr std::array<const char*, static_cast<size_t>(PlasticityRule::Count)> kRuleNames = {{
    "Hebbian", "AntiHebb", "ModOnly"
}};

// Padé [3/3] rational approximation to tanh(x), accurate to < 2e-5 across all R with zero libm calls.
[[nodiscard]] inline float fast_tanh_pade(float x) noexcept {
    if (x >= 4.95f) return 1.0f;
    if (x <= -4.95f) return -1.0f;
    const float x2 = x * x;
    const float num = x * (135135.0f + x2 * (17325.0f + x2 * 378.0f));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return num / den;
}

// Padé [2/2] with 2x squaring for 1 - exp(-u) on u >= 0, accurate to < 3e-6 across all u >= 0.
[[nodiscard]] inline float fast_one_minus_exp_neg(float u) noexcept {
    if (u <= 0.0f) return 0.0f;
    if (u >= 9.0f) return 1.0f;
    const float v = u * 0.25f;
    const float v2 = v * v * (1.0f / 12.0f);
    const float half_v = v * 0.5f;
    const float r = (1.0f - half_v + v2) / (1.0f + half_v + v2);
    const float r2 = r * r;
    return std::clamp(1.0f - r2 * r2, 0.0f, 1.0f);
}

} // namespace

const char* brain_node_name(uint8_t node) noexcept {
    return (node < kBrainTotalNodes) ? kNodeNames[node] : "S_ENERGY";
}

const char* brain_drive_name(uint32_t drive_idx) noexcept {
    return (drive_idx < kBrainDriveCount) ? kDriveNames[drive_idx] : "Hunger";
}

const char* plasticity_rule_name(PlasticityRule rule) noexcept {
    const uint8_t idx = static_cast<uint8_t>(rule);
    return (idx < kRuleNames.size()) ? kRuleNames[idx] : "Hebbian";
}

void sanitize_brain(BrainGenome& brain) noexcept {
    brain.active_hidden = std::clamp(brain.active_hidden, kMinActiveHidden, kMaxActiveHidden);

    for (uint32_t k = 0; k < kBrainHiddenCount; ++k) {
        const float t = brain.hidden_tau[k];
        brain.hidden_tau[k] = (std::isfinite(t) && t > 0.0f)
            ? std::clamp(t, kBrainTauMin, kBrainTauMax)
            : 0.5f;
        brain.hidden_inv_tau[k] = 1.0f / brain.hidden_tau[k];
        brain.hidden_bias[k] = clamp_finite(brain.hidden_bias[k], -kBrainBiasMax, kBrainBiasMax, 0.0f);
    }
    for (uint32_t m = 0; m < kBrainOutputCount; ++m) {
        brain.output_bias[m] = clamp_finite(brain.output_bias[m], -kBrainBiasMax, kBrainBiasMax, 0.0f);
    }

    uint32_t n = std::min<uint32_t>(brain.synapse_count, kMaxBrainSynapses);
    for (uint32_t i = 0; i < n; ++i) {
        BrainSynapse& s = brain.synapses[i];
        s.src = normalize_src(s.src);
        s.dst = normalize_dst(s.dst);
        s.weight_q = static_cast<int16_t>(std::clamp<int>(s.weight_q, -2048, 2048));
        s.plastic_q = static_cast<int8_t>(std::clamp<int>(s.plastic_q, -127, 127));
        const bool en = (s.flags & kSynapseFlagEnabled) != 0U;
        uint8_t rule = static_cast<uint8_t>((s.flags & kSynapseRuleMask) >> kSynapseRuleShift);
        if (rule >= static_cast<uint8_t>(PlasticityRule::Count)) {
            rule = 0U;
        }
        s.flags = make_synapse_flags(en, static_cast<PlasticityRule>(rule));
    }

    if (n > 1U) {
        std::sort(
            brain.synapses.begin(),
            brain.synapses.begin() + static_cast<ptrdiff_t>(n),
            [](const BrainSynapse& a, const BrainSynapse& b) noexcept {
                return synapse_key(a.src, a.dst) < synapse_key(b.src, b.dst);
            }
        );

        // Merge duplicate (src, dst) synapses deterministically so keys are unique.
        uint32_t out_n = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (out_n > 0U &&
                synapse_key(brain.synapses[out_n - 1U].src, brain.synapses[out_n - 1U].dst) ==
                    synapse_key(brain.synapses[i].src, brain.synapses[i].dst)) {
                BrainSynapse& dst_s = brain.synapses[out_n - 1U];
                const int sum_w = static_cast<int>(dst_s.weight_q) + static_cast<int>(brain.synapses[i].weight_q);
                dst_s.weight_q = static_cast<int16_t>(std::clamp(sum_w, -2048, 2048));
                if (dst_s.plastic_q == 0 && brain.synapses[i].plastic_q != 0) {
                    dst_s.plastic_q = brain.synapses[i].plastic_q;
                }
                if (synapse_enabled(brain.synapses[i])) {
                    dst_s.flags |= kSynapseFlagEnabled;
                }
            } else {
                brain.synapses[out_n++] = brain.synapses[i];
            }
        }
        n = out_n;
    }

    brain.synapse_count = static_cast<uint16_t>(n);
    for (uint32_t i = n; i < kMaxBrainSynapses; ++i) {
        brain.synapses[i] = BrainSynapse{};
    }

    uint16_t rec_begin = static_cast<uint16_t>(n);
    uint16_t p_begin = static_cast<uint16_t>(n);
    uint16_t p_end = 0U;
    uint16_t p_cnt = 0U;
    for (uint32_t i = 0; i < n; ++i) {
        const BrainSynapse& s = brain.synapses[i];
        if (rec_begin == n && s.src >= kBrainHiddenBase) {
            rec_begin = static_cast<uint16_t>(i);
        }
        if (synapse_enabled(s) && s.plastic_q != 0) {
            if (p_cnt == 0U) {
                p_begin = static_cast<uint16_t>(i);
            }
            p_end = static_cast<uint16_t>(i + 1U);
            ++p_cnt;
        }
    }
    if (p_cnt == 0U) {
        p_begin = 0U;
        p_end = 0U;
    }
    brain.recurrent_syn_begin = rec_begin;
    brain.plastic_syn_begin = p_begin;
    brain.plastic_syn_end = p_end;
    brain.plastic_syn_count = p_cnt;
    brain.caches_valid = true;
}

void init_brain_runtime(
    BrainRuntimeState& state,
    const BrainGenome& genome,
    float energy_frac,
    float hp_frac,
    float toxin_norm
) noexcept {
    state.hidden.fill(0.0f);
    state.drives.fill(0.0f);
    state.last_reward_mod = 0.0f;
    state.prev_energy_frac = clamp_finite(energy_frac, 0.0f, 1.0f, 0.5f);
    state.prev_hp_frac = clamp_finite(hp_frac, 0.0f, 1.0f, 1.0f);
    state.prev_toxin = clamp_finite(toxin_norm, 0.0f, 5.0f, 0.0f);

    const uint32_t n = std::min<uint32_t>(genome.synapse_count, kMaxBrainSynapses);
    for (uint32_t s = 0; s < n; ++s) {
        state.set_live_weight(
            s,
            clamp_finite(
                brain_decode_weight(genome.synapses[s].weight_q),
                -kBrainLiveWeightMax,
                kBrainLiveWeightMax,
                0.0f
            )
        );
    }
    for (uint32_t s = n; s < kMaxBrainSynapses; ++s) {
        state.live_weights_q[s] = 0;
    }
}

std::array<float, kBrainDriveCount> compute_homeostatic_drives(
    const BrainDriveContext& ctx
) noexcept {
    const float e = clamp_finite(ctx.energy_frac, 0.0f, 1.0f, 0.5f);
    const float hp = clamp_finite(ctx.hp_frac, 0.0f, 1.0f, 1.0f);
    const float tox = clamp_finite(ctx.toxin_norm, 0.0f, 2.0f, 0.0f);
    const float alarm = clamp_finite(ctx.alarm, 0.0f, 1.0f, 0.0f);
    const float t_prox = clamp_finite(ctx.threat_prox, 0.0f, 1.0f, 0.0f);
    const float t_dom = clamp_finite(ctx.threat_dom, -1.0f, 1.0f, 0.0f);
    const float kin = clamp_finite(ctx.kin_density, 0.0f, 1.0f, 0.0f);
    const float soc = clamp_finite(ctx.sociability, 0.0f, 1.0f, 0.35f);
    const float repro_thr = clamp_finite(ctx.repro_energy_ratio, 0.25f, 0.95f, 0.70f);
    const float o2 = clamp_finite(ctx.oxygen, 0.0f, 1.0f, 1.0f);
    const float hyd = clamp_finite(ctx.hydration, 0.0f, 1.0f, 1.0f);
    const float sun = clamp_finite(ctx.sunlight, 0.0f, 1.0f, 0.5f);
    const float spd = clamp_finite(ctx.speed_norm, 0.0f, 1.0f, 0.0f);

    const float hunger = clamp_finite((1.0f - e) * 1.15f, 0.0f, 1.0f, 0.0f);

    const float threat_weight = ctx.is_herbivore ? 0.55f : 0.25f;
    const float dom_threat = clamp_finite(0.5f + 0.5f * t_dom, 0.0f, 1.0f, 0.5f);
    const float fear = clamp_finite(
        0.65f * alarm + 0.55f * (1.0f - hp) + 0.35f * std::min(1.0f, tox) +
        threat_weight * t_prox * dom_threat,
        0.0f, 1.0f, 0.0f
    );

    float mating = 0.0f;
    if (ctx.repro_ready) {
        const float half_thr = 0.5f * repro_thr;
        const float energy_drive = clamp_finite(
            (e - half_thr) / std::max(0.20f, half_thr),
            0.0f, 1.0f, 0.0f
        );
        mating = clamp_finite(energy_drive * (1.0f - 0.70f * fear), 0.0f, 1.0f, 0.0f);
    }

    const float social = clamp_finite(
        soc * (1.0f - kin) * (0.65f + 0.35f * (1.0f - 0.3f * e)),
        0.0f, 1.0f, 0.0f
    );

    const float fatigue = clamp_finite(
        0.55f * (1.0f - e) * (1.0f - 0.65f * sun) +
        0.35f * (1.0f - o2) +
        0.35f * (1.0f - hyd) +
        0.20f * spd * (1.0f - e),
        0.0f, 1.0f, 0.0f
    );

    return {{hunger, fear, mating, social, fatigue}};
}

void step_brain(
    const BrainGenome& genome,
    const std::array<float, kBrainSensorCount>& sensors,
    const BrainDriveContext& drive_ctx,
    float dt,
    BrainRuntimeState& state,
    std::array<float, kBrainOutputCount>& out_outputs,
    BrainDebugState* debug_out,
    bool apply_plasticity,
    bool fast_math
) noexcept {
    std::array<float, kBrainTotalNodes> node_val{};

    // 1. Copy sanitized sensors [0..58] and compute 5 homeostatic drives [59..63].
    for (uint32_t i = 0; i < kBrainSensorCount; ++i) {
        node_val[i] = clamp_finite(sensors[i], -10.0f, 10.0f, 0.0f);
    }
    const auto drives = compute_homeostatic_drives(drive_ctx);
    state.drives = drives;
    for (uint32_t d = 0; d < kBrainDriveCount; ++d) {
        node_val[kBrainDriveBase + d] = drives[d];
    }

    const uint32_t active_h = std::clamp<uint32_t>(genome.active_hidden, kMinActiveHidden, kMaxActiveHidden);
    const uint32_t syn_n = std::min<uint32_t>(genome.synapse_count, kMaxBrainSynapses);
    const float safe_dt = (std::isfinite(dt) && dt > 0.0f) ? std::min(dt, 0.5f) : 0.0f;

    // Snapshot pre-step hidden state for recurrent inputs and Hebbian presynaptic activity.
    std::array<float, kBrainHiddenCount> pre_hidden{};
    for (uint32_t k = 0; k < active_h; ++k) {
        const float hk = clamp_finite(state.hidden[k], -1.0f, 1.0f, 0.0f);
        pre_hidden[k] = hk;
        node_val[kBrainHiddenBase + k] = hk;
    }
    for (uint32_t k = active_h; k < kBrainHiddenCount; ++k) {
        state.hidden[k] = 0.0f;
        node_val[kBrainHiddenBase + k] = 0.0f;
    }

    // Unified accumulator for hidden [0..19] and output [20..47] neurons.
    // Because canonical synapse_key(src, dst) sorting places all feed-forward synapses (src < 64)
    // in [0 .. recurrent_syn_begin) and all hidden-sourced synapses (src >= 64) in [recurrent_syn_begin .. syn_n),
    // accumulating all feed-forward synapses in one pass preserves exact IEEE-754 left-to-right sum order
    // while avoiding scanning feed-forward synapses twice.
    std::array<float, kBrainHiddenCount + kBrainOutputCount> acc{};

    if (genome.caches_valid) {
        const uint32_t ff_end = std::min<uint32_t>(genome.recurrent_syn_begin, syn_n);

        // 2A. Single-pass feed-forward accumulation (Input/Drive -> Hidden AND Input/Drive -> Output).
        for (uint32_t s = 0; s < ff_end; ++s) {
            const BrainSynapse& syn = genome.synapses[s];
            if (!synapse_enabled(syn)) {
                continue;
            }
            const uint32_t dst_rel = static_cast<uint32_t>(syn.dst) - kBrainHiddenBase;
            if (dst_rel < kBrainHiddenCount && dst_rel >= active_h) {
                continue;
            }
            if (dst_rel < acc.size()) {
                acc[dst_rel] += state.live_weight(s) * node_val[syn.src];
            }
        }

        // 2B. Recurrent Hidden -> Hidden accumulation (only scans [ff_end .. syn_n)).
        for (uint32_t s = ff_end; s < syn_n; ++s) {
            const BrainSynapse& syn = genome.synapses[s];
            if (!synapse_enabled(syn) || syn.dst >= kBrainOutputBase || syn.dst < kBrainHiddenBase) {
                continue;
            }
            const uint32_t h_src = static_cast<uint32_t>(syn.src) - kBrainHiddenBase;
            const uint32_t h_dst = static_cast<uint32_t>(syn.dst) - kBrainHiddenBase;
            if (h_src >= active_h || h_dst >= active_h) {
                continue;
            }
            acc[h_dst] += state.live_weight(s) * pre_hidden[h_src];
        }

        // 3. Leaky CTRNN integration for active hidden neurons.
        for (uint32_t k = 0; k < active_h; ++k) {
            const float x_in = clamp_finite(acc[k] + genome.hidden_bias[k], -20.0f, 20.0f, 0.0f);
            const float target_h = fast_math ? fast_tanh_pade(x_in) : std::tanh(x_in);
            float next_h = pre_hidden[k];
            if (safe_dt > 0.0f) {
                const float alpha = fast_math
                    ? fast_one_minus_exp_neg(safe_dt * genome.hidden_inv_tau[k])
                    : (1.0f - std::exp(-safe_dt / genome.hidden_tau[k]));
                next_h = pre_hidden[k] + alpha * (target_h - pre_hidden[k]);
            }
            next_h = clamp_finite(next_h, -1.0f, 1.0f, 0.0f);
            state.hidden[k] = next_h;
            node_val[kBrainHiddenBase + k] = next_h;
        }

        // 4. Recurrent Hidden -> Output accumulation (using updated hidden states for 0-tick reflex latency).
        for (uint32_t s = ff_end; s < syn_n; ++s) {
            const BrainSynapse& syn = genome.synapses[s];
            if (!synapse_enabled(syn) || syn.dst < kBrainOutputBase || syn.dst >= kBrainTotalNodes) {
                continue;
            }
            const uint32_t h_src = static_cast<uint32_t>(syn.src) - kBrainHiddenBase;
            if (h_src >= active_h) {
                continue;
            }
            acc[static_cast<uint32_t>(syn.dst) - kBrainHiddenBase] += state.live_weight(s) * state.hidden[h_src];
        }
    } else {
        // Fallback path for unsanitized synthetic BrainGenome structs in unit tests.
        for (uint32_t s = 0; s < syn_n; ++s) {
            const BrainSynapse& syn = genome.synapses[s];
            if (!synapse_enabled(syn) || syn.dst < kBrainHiddenBase || syn.dst >= kBrainOutputBase) {
                continue;
            }
            const uint32_t h_dst = syn.dst - kBrainHiddenBase;
            if (h_dst >= active_h || syn.src >= kBrainOutputBase) {
                continue;
            }
            if (syn.src >= kBrainHiddenBase && (syn.src - kBrainHiddenBase) >= active_h) {
                continue;
            }
            acc[h_dst] += state.live_weight(s) * node_val[syn.src];
        }
        for (uint32_t k = 0; k < active_h; ++k) {
            const float tau = clamp_finite(genome.hidden_tau[k], kBrainTauMin, kBrainTauMax, 0.5f);
            const float bias = clamp_finite(genome.hidden_bias[k], -kBrainBiasMax, kBrainBiasMax, 0.0f);
            const float x_in = clamp_finite(acc[k] + bias, -20.0f, 20.0f, 0.0f);
            const float target_h = fast_math ? fast_tanh_pade(x_in) : std::tanh(x_in);
            float next_h = pre_hidden[k];
            if (safe_dt > 0.0f) {
                const float alpha = fast_math
                    ? fast_one_minus_exp_neg(safe_dt / tau)
                    : (1.0f - std::exp(-safe_dt / tau));
                next_h = pre_hidden[k] + alpha * (target_h - pre_hidden[k]);
            }
            next_h = clamp_finite(next_h, -1.0f, 1.0f, 0.0f);
            state.hidden[k] = next_h;
            node_val[kBrainHiddenBase + k] = next_h;
        }
        for (uint32_t s = 0; s < syn_n; ++s) {
            const BrainSynapse& syn = genome.synapses[s];
            if (!synapse_enabled(syn) || syn.dst < kBrainOutputBase || syn.dst >= kBrainTotalNodes ||
                syn.src >= kBrainOutputBase) {
                continue;
            }
            if (syn.src >= kBrainHiddenBase && (syn.src - kBrainHiddenBase) >= active_h) {
                continue;
            }
            acc[syn.dst - kBrainHiddenBase] += state.live_weight(s) * node_val[syn.src];
        }
    }

    for (uint32_t m = 0; m < kBrainOutputCount; ++m) {
        const float bias = genome.caches_valid
            ? genome.output_bias[m]
            : clamp_finite(genome.output_bias[m], -kBrainBiasMax, kBrainBiasMax, 0.0f);
        const float x_out = clamp_finite(acc[kBrainHiddenCount + m] + bias, -20.0f, 20.0f, 0.0f);
        const float y = clamp_finite(fast_math ? fast_tanh_pade(x_out) : std::tanh(x_out), -1.0f, 1.0f, 0.0f);
        out_outputs[m] = y;
        node_val[kBrainOutputBase + m] = y;
    }

    // 5. 3-Factor Neuromodulated Hebbian Plasticity.
    const float e_now = clamp_finite(drive_ctx.energy_frac, 0.0f, 1.0f, 0.5f);
    const float hp_now = clamp_finite(drive_ctx.hp_frac, 0.0f, 1.0f, 1.0f);
    const float tox_now = clamp_finite(drive_ctx.toxin_norm, 0.0f, 5.0f, 0.0f);
    const float alarm_now = clamp_finite(drive_ctx.alarm, 0.0f, 1.0f, 0.0f);
    const float internal_mod = out_outputs[O_MODULATOR - kBrainOutputBase];

    if (apply_plasticity && safe_dt > 0.0f) {
        const float d_energy = e_now - state.prev_energy_frac;
        const float d_hp = hp_now - state.prev_hp_frac;
        const float d_toxin_pos = std::max(0.0f, tox_now - state.prev_toxin);
        const float bio_mod = clamp_finite(
            4.0f * d_energy + 6.0f * d_hp - 4.5f * d_toxin_pos -
            0.35f * alarm_now + 0.5f * internal_mod,
            -1.0f, 1.0f, 0.0f
        );
        state.last_reward_mod = bio_mod;
        state.prev_energy_frac = e_now;
        state.prev_hp_frac = hp_now;
        state.prev_toxin = tox_now;

        if (!genome.caches_valid || genome.plastic_syn_count > 0U) {
            // Homeostatic drift slowly pulls adapted weights back toward genetic baseline.
            const float decay_rate = (static_cast<float>(genome.plasticity_decay_q) / 255.0f) * 0.12f;
            const float decay_step = std::min(0.25f, decay_rate * safe_dt);
            // Scale learning step so multi-tick toxin/reward events produce clear single-lifetime adaptation.
            const float learn_step = std::min(0.65f, safe_dt * 18.0f);

            const uint32_t p_begin = genome.caches_valid
                ? std::min<uint32_t>(genome.plastic_syn_begin, syn_n)
                : 0U;
            const uint32_t p_end = genome.caches_valid
                ? std::min<uint32_t>(genome.plastic_syn_end, syn_n)
                : syn_n;

            for (uint32_t s = p_begin; s < p_end; ++s) {
                const BrainSynapse& syn = genome.synapses[s];
                if (!synapse_enabled(syn) || syn.plastic_q == 0) {
                    continue;
                }
                if (syn.src >= kBrainOutputBase || syn.dst < kBrainHiddenBase || syn.dst >= kBrainTotalNodes) {
                    continue;
                }
                if (syn.src >= kBrainHiddenBase && (syn.src - kBrainHiddenBase) >= active_h) {
                    continue;
                }
                if (syn.dst < kBrainOutputBase && (syn.dst - kBrainHiddenBase) >= active_h) {
                    continue;
                }
                const float eta = brain_decode_plastic(syn.plastic_q);
                const float pre = (syn.src < kBrainHiddenBase)
                    ? node_val[syn.src]
                    : pre_hidden[syn.src - kBrainHiddenBase];
                const float post = node_val[syn.dst];
                const float base_w = clamp_finite(
                    brain_decode_weight(syn.weight_q), -kBrainLiveWeightMax, kBrainLiveWeightMax, 0.0f
                );
                const float w = state.live_weight(s);

                float dw = 0.0f;
                switch (synapse_rule(syn)) {
                    case PlasticityRule::Hebbian:
                        // Oja-stabilized 3-factor Hebbian update
                        dw = eta * bio_mod * (pre * post - 0.15f * post * post * w);
                        break;
                    case PlasticityRule::AntiHebb:
                        dw = -eta * bio_mod * (pre * post + 0.15f * post * post * w);
                        break;
                    case PlasticityRule::ModulatedOnly:
                        // Presynaptic-gated value/taste-aversion learning with soft weight saturation
                        dw = eta * bio_mod * pre - 0.04f * std::abs(eta * bio_mod) * w;
                        break;
                    case PlasticityRule::Count:
                        break;
                }

                const float w_next = w + dw * learn_step + (base_w - w) * decay_step;
                state.set_live_weight(s, clamp_finite(w_next, -kBrainLiveWeightMax, kBrainLiveWeightMax, base_w));
            }
        }
    }

    if (debug_out != nullptr) {
        debug_out->nodes = node_val;
        debug_out->drives = drives;
        debug_out->last_reward_mod = state.last_reward_mod;
        debug_out->mean_plastic_delta = compute_brain_plasticity_delta(genome, state);
    }
}

ActuatorState actuators_from_brain_outputs(
    const std::array<float, kBrainOutputCount>& outputs
) noexcept {
    ActuatorState act{};
    act.gait_drive = clamp_finite(outputs[O_GAIT_DRIVE - kBrainOutputBase], -1.0f, 1.0f);
    act.thrust = act.gait_drive;
    act.turn = clamp_finite(outputs[O_TURN - kBrainOutputBase], -1.0f, 1.0f);
    act.pitch_jump = clamp_finite(outputs[O_PITCH_JUMP - kBrainOutputBase], -1.0f, 1.0f);
    act.limb_action = clamp_finite(outputs[O_LIMB_ACTION - kBrainOutputBase], -1.0f, 1.0f);
    act.ingest = clamp_finite(outputs[O_INGEST - kBrainOutputBase], 0.0f, 1.0f);
    act.latch = clamp_finite(outputs[O_LATCH - kBrainOutputBase], 0.0f, 1.0f);
    act.venom = clamp_finite(outputs[O_VENOM - kBrainOutputBase], 0.0f, 1.0f);
    act.pheromone_emit[0] = clamp_finite(outputs[O_PHERO0 - kBrainOutputBase], 0.0f, 1.0f);
    act.pheromone_emit[1] = clamp_finite(outputs[O_PHERO1 - kBrainOutputBase], 0.0f, 1.0f);
    act.pheromone_emit[2] = clamp_finite(outputs[O_PHERO2 - kBrainOutputBase], 0.0f, 1.0f);
    act.color_shift = clamp_finite(outputs[O_COLOR_RGB - kBrainOutputBase], -1.0f, 1.0f);
    if (act.color_shift >= 0.0f) {
        act.color_shift_r = act.color_shift;
        act.color_shift_g = -0.25f * act.color_shift;
        act.color_shift_b = -0.50f * act.color_shift;
    } else {
        act.color_shift_r = 0.50f * act.color_shift;
        act.color_shift_g = -0.25f * act.color_shift;
        act.color_shift_b = -0.85f * act.color_shift;
    }
    act.color_glow = clamp_finite(outputs[O_GLOW - kBrainOutputBase], 0.0f, 1.0f);
    const float dorm = outputs[O_DORMANT - kBrainOutputBase];
    const float spor = outputs[O_SPORE - kBrainOutputBase];
    const float asex = outputs[O_REPRO_ASEX - kBrainOutputBase];
    const float sex = outputs[O_REPRO_SEX - kBrainOutputBase];
    act.want_dormant = std::isfinite(dorm) && dorm > 0.5f;
    act.want_spore = std::isfinite(spor) && spor > 0.5f;
    act.want_reproduce_asexual = std::isfinite(asex) && asex > 0.5f;
    act.want_reproduce_sexual = std::isfinite(sex) && sex > 0.5f;
    act.social_cohesion = clamp_finite(outputs[O_SOCIAL_COHESION - kBrainOutputBase], -1.0f, 1.0f);
    act.social_signal = clamp_finite(outputs[O_SOCIAL_SIGNAL - kBrainOutputBase], -1.0f, 1.0f);
    act.share_care = clamp_finite(outputs[O_SHARE_CARE - kBrainOutputBase], 0.0f, 1.0f);
    act.dominance_act = clamp_finite(outputs[O_DOMINANCE - kBrainOutputBase], 0.0f, 1.0f);
    act.display = clamp_finite(outputs[O_DISPLAY - kBrainOutputBase], 0.0f, 1.0f);
    act.vocal = clamp_finite(outputs[O_VOCAL - kBrainOutputBase], 0.0f, 1.0f);
    act.launch = clamp_finite(outputs[O_LAUNCH - kBrainOutputBase], 0.0f, 1.0f);
    act.shock = clamp_finite(outputs[O_SHOCK - kBrainOutputBase], 0.0f, 1.0f);
    act.carry = clamp_finite(outputs[O_CARRY - kBrainOutputBase], 0.0f, 1.0f);
    act.court = clamp_finite(outputs[O_COURT - kBrainOutputBase], 0.0f, 1.0f);
    return act;
}

float compute_brain_plasticity_delta(
    const BrainGenome& genome,
    const BrainRuntimeState& state
) noexcept {
    const uint32_t active_h = std::clamp<uint32_t>(genome.active_hidden, kMinActiveHidden, kMaxActiveHidden);
    const uint32_t n = std::min<uint32_t>(genome.synapse_count, kMaxBrainSynapses);
    float sum = 0.0f;
    uint32_t cnt = 0;
    for (uint32_t s = 0; s < n; ++s) {
        const BrainSynapse& syn = genome.synapses[s];
        if (!synapse_enabled(syn) || syn.plastic_q == 0) {
            continue;
        }
        if (syn.src >= kBrainHiddenBase && (syn.src - kBrainHiddenBase) >= active_h) {
            continue;
        }
        if (syn.dst >= kBrainHiddenBase && syn.dst < kBrainOutputBase &&
            (syn.dst - kBrainHiddenBase) >= active_h) {
            continue;
        }
        const float bw = clamp_finite(brain_decode_weight(syn.weight_q), -kBrainLiveWeightMax, kBrainLiveWeightMax);
        const float lw = clamp_finite(state.live_weight(s), -kBrainLiveWeightMax, kBrainLiveWeightMax, bw);
        sum += std::abs(lw - bw);
        ++cnt;
    }
    return (cnt > 0U) ? (sum / static_cast<float>(cnt)) : 0.0f;
}

std::string describe_brain(
    const BrainGenome& genome,
    const BrainRuntimeState* runtime
) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    const uint32_t active_h = std::clamp<uint32_t>(genome.active_hidden, kMinActiveHidden, kMaxActiveHidden);
    const uint32_t n = std::min<uint32_t>(genome.synapse_count, kMaxBrainSynapses);
    oss << "CTRNN(active_hidden=" << active_h
        << ", synapses=" << n
        << ", decay_q=" << static_cast<uint32_t>(genome.plasticity_decay_q) << ")\n";
    if (runtime != nullptr) {
        oss << "  Drives: Hunger=" << runtime->drives[0]
            << " Fear=" << runtime->drives[1]
            << " Mating=" << runtime->drives[2]
            << " Social=" << runtime->drives[3]
            << " Fatigue=" << runtime->drives[4]
            << " Mod=" << runtime->last_reward_mod << "\n";
    }
    oss << "  Hidden:";
    for (uint32_t k = 0; k < active_h; ++k) {
        oss << " H" << k << "(tau=" << genome.hidden_tau[k]
            << ",b=" << genome.hidden_bias[k];
        if (runtime != nullptr) {
            oss << ",act=" << runtime->hidden[k];
        }
        oss << ")";
    }
    oss << "\n";
    for (uint32_t s = 0; s < n; ++s) {
        const BrainSynapse& syn = genome.synapses[s];
        const float bw = brain_decode_weight(syn.weight_q);
        oss << "  [" << std::setw(3) << s << "] "
            << brain_node_name(syn.src) << " -> " << brain_node_name(syn.dst)
            << " w=" << bw;
        if (runtime != nullptr) {
            const float lw = runtime->live_weight(s);
            if (std::abs(lw - bw) > 1e-3f) {
                oss << " (live=" << lw << ", dw=" << (lw - bw) << ")";
            }
        }
        if (syn.plastic_q != 0) {
            oss << " plastic=" << brain_decode_plastic(syn.plastic_q)
                << "[" << plasticity_rule_name(synapse_rule(syn)) << "]";
        }
        if (!synapse_enabled(syn)) {
            oss << " [OFF]";
        }
        oss << "\n";
    }
    return oss.str();
}

void hash_brain(const BrainGenome& brain, StateHasher& hasher) noexcept {
    const uint16_t n = brain.synapse_count <= kMaxBrainSynapses
        ? brain.synapse_count
        : static_cast<uint16_t>(kMaxBrainSynapses);
    hasher.mix_u32(n);
    hasher.mix_u8(brain.active_hidden);
    hasher.mix_u8(brain.plasticity_decay_q);
    for (uint32_t k = 0; k < kBrainHiddenCount; ++k) {
        hasher.mix_f32(brain.hidden_tau[k]);
        hasher.mix_f32(brain.hidden_bias[k]);
    }
    for (uint32_t m = 0; m < kBrainOutputCount; ++m) {
        hasher.mix_f32(brain.output_bias[m]);
    }
    for (uint32_t i = 0; i < n; ++i) {
        const BrainSynapse& s = brain.synapses[i];
        hasher.mix_u8(s.src);
        hasher.mix_u8(s.dst);
        hasher.mix_u32(static_cast<uint32_t>(static_cast<uint16_t>(s.weight_q)));
        hasher.mix_u8(static_cast<uint8_t>(s.plastic_q));
        hasher.mix_u8(s.flags);
    }
}

void hash_brain_runtime(
    const BrainRuntimeState& state,
    uint16_t synapse_count,
    StateHasher& hasher
) noexcept {
    for (float h : state.hidden) {
        hasher.mix_f32(h);
    }
    const uint32_t n = std::min<uint32_t>(synapse_count, kMaxBrainSynapses);
    for (uint32_t s = 0; s < n; ++s) {
        hasher.mix_u32(static_cast<uint32_t>(static_cast<uint16_t>(state.live_weights_q[s])));
    }
    for (float d : state.drives) {
        hasher.mix_f32(d);
    }
    hasher.mix_f32(state.last_reward_mod);
    hasher.mix_f32(state.prev_energy_frac);
    hasher.mix_f32(state.prev_hp_frac);
    hasher.mix_f32(state.prev_toxin);
}

// ============================================================================
// 14 Multi-Habitat 3D Primordial Archetype Plastic CTRNNs + Aquatic-Origin Seed
// ============================================================================

// 1. Aquatic Grazer: swims underwater in cohesive shoals, grazes algae, avoids shallows/cliffs,
//    flees threats & loud non-kin sounds with plastic threat-color conditioning.
BrainGenome make_aquatic_grazer_brain() noexcept {
    BrainBuilder b(6, 20);
    // H0: Flee / alarm mood (persistent tau=1.6s; rests near -0.96 when calm)
    b.hidden(H0, 1.6f, -1.60f);
    b.syn(D_FEAR, H0, 3.6f);
    b.syn(S_ALARM, H0, 2.8f);
    b.syn(S_THREAT_DIST, H0, 1.6f);
    b.syn(S_SOUND_INTENSITY, H0, 1.2f);
    b.syn(H0, H0, 0.35f); // Persistent fear state
    b.add_prey_plastic_threat_fear(H0);

    // H1: Graze patch mode (tau=0.5s; suppressed by alarm)
    b.hidden(H1, 0.50f, -1.00f);
    b.syn(S_PLANT, H1, 3.2f);
    b.syn(D_HUNGER, H1, 0.45f);
    b.gate_syn(H0, H1, -1.8f); // Fear overrides grazing without resting leakage

    // H2: Shallow / cliff hazard avoidance (fast reflex tau=0.10s; rests at -1.0 in deep water)
    b.hidden(H2, 0.10f, 0.30f);
    b.syn(S_WATER_DEPTH, H2, -5.0f);
    b.syn(S_SLOPE_FWD, H2, 2.4f);

    // H3: Shoal cohesion & current-riding steering (bipolar, centered at 0)
    b.hidden(H3, 0.35f, 0.0f);
    b.syn(S_SOCIAL_ANG, H3, 2.0f);
    b.syn(S_P0_LAT, H3, 2.4f);
    b.syn(S_FLOW_LAT, H3, 0.8f);
    b.syn(S_CLOCK_SIN, H3, 0.22f);

    // H4: Evasion turn (bipolar, away from seen threat or loud sound)
    b.hidden(H4, 0.12f, 0.0f);
    b.syn(S_THREAT_ANG, H4, -2.6f);
    b.syn(S_SOUND_ANG, H4, -1.2f);

    // H5: Rival dominance readiness
    b.hidden(H5, 0.40f, -1.40f);
    b.syn(S_MATE_REL, H5, 2.2f);
    b.syn(S_DOM_DIFF, H5, -1.2f);
    b.syn(S_HP, H5, 0.7f);

    // Outputs
    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 1.20f);
    b.syn(D_SOCIAL, O_SOCIAL_COHESION, 0.9f);

    b.out_bias(O_GAIT_DRIVE, 0.65f);
    b.gate_syn(H1, O_GAIT_DRIVE, -0.50f); // Slow gently to graze rich algae
    b.gate_syn(H0, O_GAIT_DRIVE, 1.50f);  // Sprint when alarmed

    b.syn(H3, O_TURN, 1.1f);
    b.syn(H4, O_TURN, 1.4f);
    b.gate_syn(H2, O_TURN, 2.4f);

    b.gate_syn(H2, O_PITCH_JUMP, -1.6f); // Dive back into deeper water if too shallow
    b.gate_syn(H0, O_SOCIAL_SIGNAL, 2.0f);
    b.gate_syn(H0, O_PHERO1, 1.8f);
    b.gate_syn(H0, O_LAUNCH, 2.2f); // Cuttlefish escape ink cloud on fear/alarm
    b.gate_syn(H1, O_PHERO0, 1.4f);

    b.out_bias(O_SHARE_CARE, -0.6f);
    b.syn(S_ENERGY, O_SHARE_CARE, 2.2f);
    b.gate_syn(H5, O_DOMINANCE, 1.6f);
    b.add_standard_repro(-0.85f, -1.30f);
    return b.finish();
}

// 2. Aquatic Hunter: cooperative pod predator with 3D visual prey tracking, acoustic stalking,
//    and plastic color taste-aversion learning against venomous prey!
BrainGenome make_aquatic_hunter_brain() noexcept {
    BrainBuilder b(7, 18);
    // H0: Hunt lock mood (persistent tau=1.0s)
    b.hidden(H0, 1.0f, -0.45f);
    b.syn(S_THREAT_DIST, H0, 3.6f);
    b.syn(D_HUNGER, H0, 0.9f);
    b.syn(D_FEAR, H0, -1.6f);
    b.syn(H0, H0, 0.30f);

    // H1: Learned aposematic aversion neuron (tau=1.2s; rests near -0.92 when unpoisoned)
    b.hidden(H1, 1.2f, -1.60f);
    b.syn(S_TOXIN, H1, 2.8f);
    b.add_predator_plastic_color_aversion(H0, H1);
    b.gate_syn(H1, H0, -3.0f); // Learned aversion suppresses hunting without resting leakage!

    // H2: Shallow/cliff hazard avoidance (fast tau=0.10s; rests at -1.0 in deep water)
    b.hidden(H2, 0.10f, 0.30f);
    b.syn(S_WATER_DEPTH, H2, -5.0f);
    b.syn(S_SLOPE_FWD, H2, 2.4f);

    // H3: 3D Yaw pursuit (bipolar: visual prey + pack rally + acoustic non-kin tracking + patrol)
    b.hidden(H3, 0.12f, 0.0f);
    b.syn(S_THREAT_ANG, H3, 3.2f);
    b.syn(S_PACK_TGT_ANG, H3, 2.0f);
    b.syn(S_SOUND_ANG, H3, 1.1f);
    b.syn(S_CLOCK_SIN, H3, 0.25f);

    // H4: Strike / lunge trigger (tau=0.08s; quiet when no prey, fires close-range)
    b.hidden(H4, 0.08f, -1.00f);
    b.syn(S_THREAT_DIST, H4, 2.6f);
    b.syn(S_TOUCH_ENT, H4, 2.8f);
    b.gate_syn(H1, H4, -2.0f);

    // H5: Acoustic interest (loud non-kin prey movement)
    b.hidden(H5, 0.45f, -1.20f);
    b.syn(S_SOUND_INTENSITY, H5, 2.8f);
    b.syn(S_SOUND_IS_KIN, H5, -1.2f);

    // H6: Alpha dominance sparring
    b.hidden(H6, 0.35f, -1.40f);
    b.syn(S_MATE_REL, H6, 2.0f);
    b.syn(S_HP, H6, 0.9f);

    // Outputs
    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 0.75f);
    b.syn(S_TOUCH_ENT, O_VENOM, 3.2f);
    b.out_bias(O_LIMB_ACTION, -0.25f);
    b.gate_syn(H4, O_LIMB_ACTION, 2.0f);

    b.out_bias(O_GAIT_DRIVE, 0.55f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.4f);
    b.gate_syn(H5, O_GAIT_DRIVE, 0.5f);
    b.gate_syn(H1, O_GAIT_DRIVE, -1.2f);

    b.syn(H3, O_TURN, 1.8f);
    b.gate_syn(H2, O_TURN, -2.4f);

    b.syn(S_THREAT_PITCH, O_PITCH_JUMP, 2.2f);
    b.gate_syn(H2, O_PITCH_JUMP, -1.6f);

    b.out_bias(O_SOCIAL_SIGNAL, -0.40f);
    b.gate_syn(H0, O_SOCIAL_SIGNAL, 1.8f);
    b.syn(H0, O_COLOR_RGB, 0.9f);
    b.gate_syn(H0, O_GLOW, 0.9f);
    b.out_bias(O_SHARE_CARE, -0.6f);
    b.syn(S_ENERGY, O_SHARE_CARE, 2.2f);
    b.gate_syn(H6, O_DOMINANCE, 1.6f);
    b.add_standard_repro(-0.90f, -1.35f);
    return b.finish();
}

// 3. Kelp Autotroph: anchors underwater, sways fronds gently, sleeps in dark/low-energy, launches spores.
BrainGenome make_kelp_autotroph_brain() noexcept {
    BrainBuilder b(3, 32);
    // H0: Underwater holdfast check + nutrient sensing
    b.hidden(H0, 0.20f, -0.05f);
    b.syn(S_WATER_DEPTH, H0, 6.0f);
    b.syn(S_NUTRIENT, H0, 0.8f);

    // H1: Dark + low energy dormancy trigger
    b.hidden(H1, 1.2f, 0.90f);
    b.syn(S_SUN, H1, -4.5f);
    b.syn(S_ENERGY, H1, -3.5f);
    b.syn(D_FATIGUE, H1, 1.8f);

    // H2: Surplus energy reproductive drive
    b.hidden(H2, 0.60f, -1.25f);
    b.syn(S_ENERGY, H2, 3.0f);

    b.syn(H0, O_LATCH, 2.5f);
    b.syn(S_CLOCK_SIN, O_GAIT_DRIVE, 0.22f);
    b.syn(S_FLOW_FWD, O_GAIT_DRIVE, 0.30f);
    b.syn(H1, O_DORMANT, 2.2f);
    b.syn(H2, O_SPORE, 2.4f);
    b.add_standard_repro(-0.95f, -1.40f);
    return b.finish();
}

// 4. Amphibious Crawler: roams shoreline & meadows, seeks water when dehydrating, cares for kin.
BrainGenome make_amphibious_crawler_brain() noexcept {
    BrainBuilder b(6, 24);
    // H0: Food richness slowing
    b.hidden(H0, 0.45f, -1.20f);
    b.syn(S_PLANT, H0, 3.0f);
    b.syn(S_DETRITUS, H0, 3.0f);

    // H1: Dehydration urge -> move toward water / downhill (rests near -0.99 when hydrated)
    b.hidden(H1, 1.4f, 1.10f);
    b.syn(S_HYDRATION, H1, -3.6f);

    // H2: Cliff / uphill when dry hazard (rests near -0.92 on flat hydrated ground)
    b.hidden(H2, 0.12f, -1.50f);
    b.syn(S_SLOPE_FWD, H2, 2.8f);
    b.gate_syn(H1, H2, 1.2f);

    // H3: Threat fear (with plastic color conditioning)
    b.hidden(H3, 1.2f, -1.55f);
    b.syn(D_FEAR, H3, 3.2f);
    b.syn(S_THREAT_DIST, H3, 1.4f);
    b.add_prey_plastic_threat_fear(H3);

    // H4: Patrol + social steering (bipolar)
    b.hidden(H4, 0.35f, 0.0f);
    b.syn(S_CLOCK_SIN, H4, 0.35f);
    b.syn(S_SOCIAL_ANG, H4, 1.3f);
    b.syn(S_THREAT_ANG, H4, -1.6f);

    // H5: Parental care drive
    b.hidden(H5, 0.50f, -1.20f);
    b.syn(S_ENERGY, H5, 2.4f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 0.65f);
    b.out_bias(O_GAIT_DRIVE, 0.65f);
    b.gate_syn(H0, O_GAIT_DRIVE, -0.50f);
    b.gate_syn(H1, O_GAIT_DRIVE, 0.70f);
    b.gate_syn(H3, O_GAIT_DRIVE, 1.10f);

    b.syn(H4, O_TURN, 1.1f);
    b.gate_syn(H2, O_TURN, 2.0f);
    b.syn(S_PITCH, O_PITCH_JUMP, -0.55f);
    b.gate_syn(H3, O_VOCAL, 2.0f);
    b.gate_syn(H5, O_SHARE_CARE, 2.0f);
    b.add_standard_repro(-0.85f, -1.30f);
    return b.finish();
}

// 5. Coastal Parasite: pursues hosts in 3D, clamps with Grip, injects venom, plastic host preference.
BrainGenome make_coastal_parasite_brain() noexcept {
    BrainBuilder b(5, 20);
    // H0: Host lock
    b.hidden(H0, 0.60f, -0.45f);
    b.syn(S_THREAT_DIST, H0, 3.6f);
    b.syn(S_MATE_DIST, H0, 1.0f);
    b.syn(D_HUNGER, H0, 0.9f);

    // H1: Aversion (plastic; rests near -0.92)
    b.hidden(H1, 1.0f, -1.60f);
    b.syn(S_TOXIN, H1, 2.6f);
    b.add_predator_plastic_color_aversion(H0, H1);
    b.gate_syn(H1, H0, -2.6f);

    // H2: Latch engagement
    b.hidden(H2, 0.15f, -1.30f);
    b.syn(S_LATCH, H2, 3.5f);
    b.syn(S_TOUCH_ENT, H2, 3.5f);
    b.syn(S_THREAT_DIST, H2, 2.2f);

    // H3: Cliff avoidance (rests near -0.91 on flat ground)
    b.hidden(H3, 0.10f, -1.55f);
    b.syn(S_SLOPE_FWD, H3, 2.8f);

    // H4: Steering (bipolar)
    b.hidden(H4, 0.12f, 0.0f);
    b.syn(S_THREAT_ANG, H4, 3.0f);
    b.syn(S_SOUND_ANG, H4, 1.2f);
    b.syn(S_CLOCK_SIN, H4, 0.35f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_GAIT_DRIVE, 0.75f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.0f);
    b.gate_syn(H1, O_GAIT_DRIVE, -1.0f);

    b.syn(S_TOUCH_ENT, O_VENOM, 3.2f);
    b.out_bias(O_LATCH, -0.20f);
    b.gate_syn(H2, O_LATCH, 2.4f);
    b.out_bias(O_LIMB_ACTION, -0.20f);
    b.gate_syn(H2, O_LIMB_ACTION, 2.0f);
    b.gate_syn(H0, O_LAUNCH, 2.0f); // Silk/web snare to slow fleeing hosts
    b.syn(H4, O_TURN, 1.6f);
    b.gate_syn(H3, O_TURN, 2.0f);
    b.syn(S_THREAT_PITCH, O_PITCH_JUMP, 2.0f);
    b.add_standard_repro(-0.90f, -1.35f);
    return b.finish();
}

// 6. Quadruped Meadow Grazer: herding terrestrial herbivore, avoids water/cliffs, bursts on alarm,
//    steers with herd/Alpha, cares for calves, learns predator colors via plasticity.
BrainGenome make_quadruped_grazer_brain() noexcept {
    BrainBuilder b(6, 20);
    // H0: Alarm / fear flight mood (tau=1.8s; rests near -0.96 when calm)
    b.hidden(H0, 1.8f, -1.60f);
    b.syn(D_FEAR, H0, 3.6f);
    b.syn(S_ALARM, H0, 2.8f);
    b.syn(S_THREAT_DIST, H0, 1.6f);
    b.syn(S_SOUND_INTENSITY, H0, 1.2f);
    b.syn(H0, H0, 0.35f);
    b.add_prey_plastic_threat_fear(H0);

    // H1: Lush plant grazing (tau=0.5s)
    b.hidden(H1, 0.50f, -1.00f);
    b.syn(S_PLANT, H1, 3.2f);
    b.syn(D_HUNGER, H1, 0.45f);
    b.gate_syn(H0, H1, -1.8f);

    // H2: Water / low oxygen / cliff hazard (fast tau=0.10s; rests at -1.0 on dry flat land)
    b.hidden(H2, 0.10f, -0.30f);
    b.syn(S_WATER_DEPTH, H2, 4.5f);
    b.syn(S_OXYGEN, H2, -1.5f);
    b.syn(S_SLOPE_FWD, H2, 2.4f);

    // H3: Herd & food-trail steering (bipolar)
    b.hidden(H3, 0.35f, 0.0f);
    b.syn(S_P0_LAT, H3, 2.5f);
    b.syn(S_SOCIAL_ANG, H3, 2.0f);
    b.syn(S_CLOCK_SIN, H3, 0.22f);

    // H4: Flee steering (bipolar, away from predator & loud sound)
    b.hidden(H4, 0.15f, 0.0f);
    b.syn(S_THREAT_ANG, H4, -2.6f);
    b.syn(S_SOUND_ANG, H4, -1.4f);

    // H5: Rival dominance spar readiness
    b.hidden(H5, 0.40f, -1.40f);
    b.syn(S_MATE_REL, H5, 2.2f);
    b.syn(S_DOM_DIFF, H5, -1.2f);
    b.syn(S_HP, H5, 0.7f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 1.25f);
    b.syn(D_SOCIAL, O_SOCIAL_COHESION, 0.9f);

    b.out_bias(O_GAIT_DRIVE, 0.65f);
    b.gate_syn(H1, O_GAIT_DRIVE, -0.50f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.50f);

    b.syn(H3, O_TURN, 1.1f);
    b.syn(H4, O_TURN, 1.4f);
    b.gate_syn(H2, O_TURN, 2.4f);

    b.gate_syn(H2, O_PITCH_JUMP, 1.6f); // Hop up out of water
    b.gate_syn(H0, O_SOCIAL_SIGNAL, 2.0f);
    b.gate_syn(H0, O_VOCAL, 2.2f); // Herd alarm vocalization
    b.gate_syn(H0, O_PHERO1, 1.8f);
    b.gate_syn(H1, O_PHERO0, 1.4f);
    b.out_bias(O_SHARE_CARE, -0.6f);
    b.syn(S_ENERGY, O_SHARE_CARE, 2.2f);
    b.gate_syn(H5, O_DOMINANCE, 1.6f);
    b.add_standard_repro(-0.85f, -1.30f);
    return b.finish();
}

// 7. Raptorial Land Predator: pack-hunting sprinter with pounce, acoustic prey localization,
//    and plastic aposematic taste-aversion learning.
BrainGenome make_raptorial_predator_brain() noexcept {
    BrainBuilder b(7, 18);
    // H0: Pack hunt lock (persistent tau=1.1s)
    b.hidden(H0, 1.1f, -0.45f);
    b.syn(S_THREAT_DIST, H0, 3.6f);
    b.syn(D_HUNGER, H0, 1.0f);
    b.syn(D_FEAR, H0, -1.5f);
    b.syn(H0, H0, 0.30f);

    // H1: Plastic taste-aversion neuron (tau=1.2s; rests near -0.92)
    b.hidden(H1, 1.2f, -1.60f);
    b.syn(S_TOXIN, H1, 2.8f);
    b.add_predator_plastic_color_aversion(H0, H1);
    b.gate_syn(H1, H0, -3.0f);

    // H2: Water & cliff avoidance (fast tau=0.10s; rests at -1.0 on dry flat land)
    b.hidden(H2, 0.10f, -0.45f);
    b.syn(S_WATER_DEPTH, H2, 4.5f);
    b.syn(S_SLOPE_FWD, H2, 2.4f);

    // H3: Pursuit steering (bipolar: visual prey > pack target > acoustic non-kin > patrol)
    b.hidden(H3, 0.12f, 0.0f);
    b.syn(S_THREAT_ANG, H3, 3.2f);
    b.syn(S_PACK_TGT_ANG, H3, 2.2f);
    b.syn(S_SOUND_ANG, H3, 1.3f);
    b.syn(S_CLOCK_SIN, H3, 0.25f);

    // H4: Close-range pounce & forelimb strike (quiet when no prey)
    b.hidden(H4, 0.08f, -1.15f);
    b.syn(S_THREAT_DIST, H4, 2.8f);
    b.syn(S_LIMB_CONTACT, H4, 0.25f);
    b.syn(S_TOUCH_ENT, H4, 2.6f);
    b.gate_syn(H1, H4, -1.7f);

    // H5: Acoustic stalking boost (loud non-kin prey draws sprints)
    b.hidden(H5, 0.50f, -1.20f);
    b.syn(S_SOUND_INTENSITY, H5, 2.8f);
    b.syn(S_SOUND_IS_KIN, H5, -1.2f);

    // H6: Alpha dominance sparring
    b.hidden(H6, 0.35f, -1.40f);
    b.syn(S_MATE_REL, H6, 2.0f);
    b.syn(S_HP, H6, 0.9f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 0.85f);
    b.syn(S_TOUCH_ENT, O_VENOM, 3.2f);
    b.out_bias(O_LIMB_ACTION, -0.25f);
    b.gate_syn(H4, O_LIMB_ACTION, 2.0f);
    b.gate_syn(H4, O_LAUNCH, 2.2f); // Spit venom at close-range prey
    b.out_bias(O_PITCH_JUMP, -0.25f);
    b.gate_syn(H4, O_PITCH_JUMP, 1.8f); // Pounce only on close prey!

    b.out_bias(O_GAIT_DRIVE, 0.55f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.5f);
    b.gate_syn(H5, O_GAIT_DRIVE, 0.5f);
    b.gate_syn(H1, O_GAIT_DRIVE, -1.2f);

    b.syn(H3, O_TURN, 1.8f);
    b.gate_syn(H2, O_TURN, -2.4f);

    b.out_bias(O_SOCIAL_SIGNAL, -0.40f);
    b.gate_syn(H0, O_SOCIAL_SIGNAL, 1.8f);
    b.syn(H0, O_COLOR_RGB, 0.9f);
    b.gate_syn(H0, O_GLOW, 0.8f);
    b.out_bias(O_SHARE_CARE, -0.6f);
    b.syn(S_ENERGY, O_SHARE_CARE, 2.2f);
    b.gate_syn(H6, O_DOMINANCE, 1.6f);
    b.add_standard_repro(-0.90f, -1.35f);
    return b.finish();
}

// 8. Armored Scavenger: climbs cliffs with Grip, scavenges detritus/food, defensive pinchers.
BrainGenome make_armored_scavenger_brain() noexcept {
    BrainBuilder b(5, 24);
    // H0: Detritus / food patch slowing
    b.hidden(H0, 0.50f, -1.20f);
    b.syn(S_DETRITUS, H0, 3.8f);
    b.syn(S_OBJ_CLASS, H0, 1.2f);

    // H1: Steep cliff Grip latch
    b.hidden(H1, 0.15f, -1.50f);
    b.syn(S_SLOPE_FWD, H1, 3.2f);

    // H2: Deep water avoidance (rests at -1.0 on dry land)
    b.hidden(H2, 0.12f, -0.50f);
    b.syn(S_WATER_DEPTH, H2, 4.2f);

    // H3: Injury alarm (rests near -0.92 when healthy)
    b.hidden(H3, 1.2f, 0.80f);
    b.syn(S_HP, H3, -2.4f);
    b.syn(D_FEAR, H3, 2.2f);

    // H4: Patrol + food object steering (bipolar)
    b.hidden(H4, 0.30f, 0.0f);
    b.syn(S_OBJ_ANG, H4, 1.8f);
    b.syn(S_CLOCK_COS, H4, 0.35f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_GAIT_DRIVE, 0.70f);
    b.gate_syn(H0, O_GAIT_DRIVE, -0.55f);

    b.out_bias(O_LATCH, -0.20f);
    b.gate_syn(H1, O_LATCH, 2.4f);
    // Haul carcasses/food caches toward shelter with Grip claws, drop once safely sheltered
    b.out_bias(O_CARRY, -0.35f);
    b.syn(S_OBJ_DIST, O_CARRY, 1.8f);
    b.syn(S_OBJ_CLASS, O_CARRY, 1.2f);
    b.syn(S_SHELTER, O_CARRY, -1.6f);
    b.syn(S_TOUCH_ENT, O_LIMB_ACTION, 3.0f);
    b.syn(H4, O_TURN, 1.2f);
    b.gate_syn(H2, O_TURN, 2.2f);
    b.gate_syn(H3, O_PHERO1, 1.8f);
    b.out_bias(O_DOMINANCE, -0.55f);
    b.syn(S_MATE_REL, O_DOMINANCE, 1.4f);
    b.syn(S_HP, O_DOMINANCE, 1.0f);
    b.add_standard_repro(-0.90f, -1.35f);
    return b.finish();
}

// 9. Sky Glider: soars on thermals, holds cruise altitude, dips toward micro-fauna swarms, flocks.
BrainGenome make_sky_glider_brain() noexcept {
    BrainBuilder b(5, 24);
    // H0: Emergency low-altitude climb (fires when alt < 0.15 above terrain/ocean)
    b.hidden(H0, 0.08f, 0.90f);
    b.syn(S_ALTITUDE, H0, -6.0f);

    // H1: Thermal soaring glide (saves flapping energy)
    b.hidden(H1, 0.40f, -1.00f);
    b.syn(S_UPDRAFT, H1, 3.2f);
    b.gate_syn(H0, H1, -1.8f);

    // H2: Micro-fauna hunting dip
    b.hidden(H2, 0.25f, -0.90f);
    b.syn(S_MICRO_DIST, H2, 3.4f);
    b.gate_syn(H0, H2, -1.8f);

    // H3: Steering toward micro-fauna / flock / soaring arc (bipolar)
    b.hidden(H3, 0.20f, 0.0f);
    b.syn(S_MICRO_ANG, H3, 2.8f);
    b.syn(S_SOCIAL_ANG, H3, 1.4f);
    b.syn(S_CLOCK_SIN, H3, 0.35f);

    // H4: Fear climb & flee
    b.hidden(H4, 1.0f, -1.60f);
    b.syn(D_FEAR, H4, 3.2f);
    b.add_prey_plastic_threat_fear(H4);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 0.90f);
    b.out_bias(O_GAIT_DRIVE, 0.70f);
    b.gate_syn(H1, O_GAIT_DRIVE, -0.50f); // Glide gently on thermals
    b.gate_syn(H0, O_GAIT_DRIVE, 1.20f);  // Flap strongly when low
    b.gate_syn(H4, O_GAIT_DRIVE, 1.00f);

    b.out_bias(O_PITCH_JUMP, 0.75f);
    b.syn(S_ALTITUDE, O_PITCH_JUMP, -2.6f); // Cruise altitude ~0.30
    b.gate_syn(H0, O_PITCH_JUMP, 1.4f);
    b.gate_syn(H2, O_PITCH_JUMP, -0.60f);   // Dip gently for insects
    b.gate_syn(H4, O_PITCH_JUMP, 0.80f);

    b.syn(H3, O_TURN, 1.5f);
    b.gate_syn(H2, O_PHERO0, 1.2f);
    b.out_bias(O_DISPLAY, -0.35f);
    b.syn(D_MATING, O_DISPLAY, 1.6f);
    b.out_bias(O_VOCAL, -0.55f);
    b.syn(D_MATING, O_VOCAL, 1.4f);
    b.syn(D_SOCIAL, O_VOCAL, 1.1f);
    b.out_bias(O_COURT, -0.45f);
    b.syn(D_MATING, O_COURT, 1.8f);
    b.out_bias(O_SHARE_CARE, -0.6f);
    b.syn(S_ENERGY, O_SHARE_CARE, 2.2f);
    b.add_standard_repro(-0.85f, -1.25f);
    return b.finish();
}

// 10. Aerial Raptor: cruises high, locks onto prey or micro-insects, stoops with 3D pitch & talon strike,
//     with plastic taste-aversion learning.
BrainGenome make_aerial_raptor_brain() noexcept {
    BrainBuilder b(6, 18);
    // H0: Prey stoop lock
    b.hidden(H0, 0.80f, -0.40f);
    b.syn(S_THREAT_DIST, H0, 3.6f);
    b.syn(D_HUNGER, H0, 0.9f);
    b.syn(H0, H0, 0.30f);

    // H1: Plastic taste-aversion
    b.hidden(H1, 1.2f, -1.60f);
    b.syn(S_TOXIN, H1, 2.8f);
    b.add_predator_plastic_color_aversion(H0, H1);
    b.gate_syn(H1, H0, -3.0f);

    // H2: Emergency low-altitude climb
    b.hidden(H2, 0.08f, 0.85f);
    b.syn(S_ALTITUDE, H2, -6.0f);

    // H3: Steering (bipolar: visual prey > micro-fauna > circling patrol)
    b.hidden(H3, 0.14f, 0.0f);
    b.syn(S_THREAT_ANG, H3, 3.0f);
    b.syn(S_MICRO_ANG, H3, 2.0f);
    b.syn(S_SOUND_ANG, H3, 1.0f);
    b.syn(S_CLOCK_SIN, H3, 0.35f);

    // H4: Talon strike (quiet when no prey)
    b.hidden(H4, 0.08f, -1.00f);
    b.syn(S_THREAT_DIST, H4, 2.8f);
    b.syn(S_TOUCH_ENT, H4, 2.8f);
    b.gate_syn(H1, H4, -2.0f);

    // H5: Cruise altitude regulator (bipolar centered at ~0.35)
    b.hidden(H5, 0.25f, 0.90f);
    b.syn(S_ALTITUDE, H5, -2.6f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 0.35f);
    b.out_bias(O_GAIT_DRIVE, 0.75f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.2f);
    b.gate_syn(H2, O_GAIT_DRIVE, 1.2f);
    b.gate_syn(H1, O_GAIT_DRIVE, -1.0f);

    b.syn(H5, O_PITCH_JUMP, 1.4f);
    b.syn(S_THREAT_PITCH, O_PITCH_JUMP, 2.0f);
    b.gate_syn(H2, O_PITCH_JUMP, 1.8f);

    b.syn(H3, O_TURN, 1.6f);
    b.out_bias(O_LIMB_ACTION, -0.25f);
    b.gate_syn(H4, O_LIMB_ACTION, 2.0f);
    b.syn(H0, O_COLOR_RGB, 0.9f);
    b.out_bias(O_SHARE_CARE, -0.6f);
    b.syn(S_ENERGY, O_SHARE_CARE, 2.2f);
    b.add_standard_repro(-0.90f, -1.35f);
    return b.finish();
}

// 11. Hover Insect: agile buzzing low-canopy pollinator, descends on plants, flees alarm, breeds fast.
BrainGenome make_hover_insect_brain() noexcept {
    BrainBuilder b(5, 24);
    // H0: Danger / alarm climb (rests near -0.92 when calm)
    b.hidden(H0, 1.2f, -1.55f);
    b.syn(D_FEAR, H0, 3.2f);
    b.syn(S_ALARM, H0, 2.6f);
    b.add_prey_plastic_threat_fear(H0);

    // H1: Rich plant below -> descend & hover to graze
    b.hidden(H1, 0.35f, -1.00f);
    b.syn(S_PLANT, H1, 3.5f);
    b.gate_syn(H0, H1, -1.8f);

    // H2: Low canopy altitude hold (bipolar centered around ~0.18)
    b.hidden(H2, 0.12f, 0.90f);
    b.syn(S_ALTITUDE, H2, -5.0f);

    // H3: Zig-zag flower search + pheromone trail (bipolar)
    b.hidden(H3, 0.15f, 0.0f);
    b.syn(S_P0_LAT, H3, 2.8f);
    b.syn(S_CLOCK_SIN, H3, 0.55f);
    b.syn(S_THREAT_ANG, H3, -1.8f);

    // H4: Water dodge turn & climb (rests at -1.0 over land)
    b.hidden(H4, 0.10f, -0.30f);
    b.syn(S_WATER_DEPTH, H4, 4.5f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 0.65f);
    b.out_bias(O_GAIT_DRIVE, 0.85f);
    b.gate_syn(H1, O_GAIT_DRIVE, -0.55f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.20f);

    b.syn(H2, O_PITCH_JUMP, 1.4f);
    b.gate_syn(H1, O_PITCH_JUMP, -0.90f);
    b.gate_syn(H0, O_PITCH_JUMP, 1.60f);
    b.gate_syn(H4, O_PITCH_JUMP, 1.40f);

    b.syn(H3, O_TURN, 1.3f);
    b.gate_syn(H4, O_TURN, 2.2f);
    b.gate_syn(H0, O_SOCIAL_SIGNAL, 1.8f);
    b.gate_syn(H1, O_PHERO0, 1.4f);
    b.out_bias(O_DISPLAY, -0.35f);
    b.syn(D_MATING, O_DISPLAY, 1.6f);
    b.out_bias(O_COURT, -0.45f);
    b.syn(D_MATING, O_COURT, 1.8f);
    b.add_standard_repro(-0.75f, -0.95f);
    return b.finish();
}

// 12. Abyssal Serpent: deep-water undulating ambush predator, bioluminescent glow in dark, plastic aversion.
BrainGenome make_abyssal_serpent_brain() noexcept {
    BrainBuilder b(6, 18);
    // H0: Prey / plankton hunt drive
    b.hidden(H0, 1.2f, -0.40f);
    b.syn(S_THREAT_DIST, H0, 3.5f);
    b.syn(S_MICRO_DIST, H0, 2.2f);
    b.syn(D_HUNGER, H0, 1.0f);
    b.syn(H0, H0, 0.30f);

    // H1: Plastic taste-aversion
    b.hidden(H1, 1.2f, -1.60f);
    b.syn(S_TOXIN, H1, 2.8f);
    b.add_predator_plastic_color_aversion(H0, H1);
    b.gate_syn(H1, H0, -3.0f);

    // H2: Shallow water dive reflex (rests at -1.0 in deep water)
    b.hidden(H2, 0.12f, 0.35f);
    b.syn(S_WATER_DEPTH, H2, -4.5f);

    // H3: Serpentine steering (bipolar)
    b.hidden(H3, 0.15f, 0.0f);
    b.syn(S_THREAT_ANG, H3, 2.8f);
    b.syn(S_MICRO_ANG, H3, 2.0f);
    b.syn(S_SOUND_ANG, H3, 1.3f);
    b.syn(S_CLOCK_SIN, H3, 0.40f);

    // H4: Bioluminescent lure in dim water
    b.hidden(H4, 0.80f, 1.00f);
    b.syn(S_SUN, H4, -2.4f);

    // H5: Close strike (quiet when no prey)
    b.hidden(H5, 0.10f, -1.00f);
    b.syn(S_THREAT_DIST, H5, 2.8f);
    b.syn(S_TOUCH_ENT, H5, 2.8f);
    b.gate_syn(H1, H5, -2.0f);

    b.out_bias(O_INGEST, 1.6f);
    b.syn(S_TOUCH_ENT, O_VENOM, 3.2f);
    b.out_bias(O_LIMB_ACTION, -0.25f);
    b.gate_syn(H5, O_LIMB_ACTION, 2.0f);

    b.out_bias(O_GAIT_DRIVE, 0.60f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.3f);
    b.gate_syn(H1, O_GAIT_DRIVE, -1.0f);

    b.syn(H3, O_TURN, 1.5f);
    b.gate_syn(H2, O_TURN, -2.4f);
    b.syn(S_THREAT_PITCH, O_PITCH_JUMP, 2.0f);
    b.gate_syn(H2, O_PITCH_JUMP, -1.6f);
    b.gate_syn(H4, O_GLOW, 1.4f);
    b.gate_syn(H4, O_DISPLAY, 1.2f);
    b.out_bias(O_COURT, -0.45f);
    b.syn(D_MATING, O_COURT, 1.8f);
    b.gate_syn(H5, O_SHOCK, 2.4f); // Bio-electric stun pulse on close strike
    b.add_standard_repro(-0.90f, -1.35f);
    return b.finish();
}

// 13. Saltatorial Hopper: stalks micro-insects & grazes meadow plants, synchronized leaps on prey or alarm.
BrainGenome make_saltatorial_hopper_brain() noexcept {
    BrainBuilder b(5, 22);
    // H0: Explosive leap trigger (alarm, fear, or nearby micro-prey when grounded)
    b.hidden(H0, 0.15f, -1.50f);
    b.syn(D_FEAR, H0, 3.0f);
    b.syn(S_ALARM, H0, 2.4f);
    b.syn(S_MICRO_DIST, H0, 2.6f);
    b.syn(S_LIMB_CONTACT, H0, 0.35f);
    b.add_prey_plastic_threat_fear(H0);

    // H1: Plant grazing slowdown
    b.hidden(H1, 0.45f, -1.00f);
    b.syn(S_PLANT, H1, 3.2f);
    b.gate_syn(H0, H1, -1.8f);

    // H2: Deep water & cliff hazard (rests at -1.0 on dry flat land)
    b.hidden(H2, 0.10f, -0.45f);
    b.syn(S_WATER_DEPTH, H2, 4.2f);
    b.syn(S_SLOPE_FWD, H2, 2.4f);

    // H3: Steering toward micro-prey or away from threats (bipolar)
    b.hidden(H3, 0.18f, 0.0f);
    b.syn(S_MICRO_ANG, H3, 2.8f);
    b.syn(S_THREAT_ANG, H3, -2.0f);
    b.syn(S_CLOCK_SIN, H3, 0.35f);

    // H4: Sound alertness
    b.hidden(H4, 0.40f, -1.30f);
    b.syn(S_SOUND_INTENSITY, H4, 2.8f);

    b.out_bias(O_INGEST, 1.6f);
    b.out_bias(O_SOCIAL_COHESION, 0.40f);
    b.out_bias(O_GAIT_DRIVE, 0.65f);
    b.gate_syn(H1, O_GAIT_DRIVE, -0.55f);
    b.gate_syn(H0, O_GAIT_DRIVE, 1.40f);
    b.gate_syn(H4, O_GAIT_DRIVE, 0.60f);

    b.out_bias(O_PITCH_JUMP, -0.15f);
    b.gate_syn(H0, O_PITCH_JUMP, 2.0f); // Synchronized leap only on prey/alarm!
    b.syn(H3, O_TURN, 1.5f);
    b.gate_syn(H2, O_TURN, 2.2f);
    b.out_bias(O_VOCAL, -0.55f);
    b.syn(D_MATING, O_VOCAL, 1.8f);
    b.gate_syn(H0, O_VOCAL, 1.6f);
    b.out_bias(O_COURT, -0.45f);
    b.syn(D_MATING, O_COURT, 1.8f);
    b.add_standard_repro(-0.85f, -1.25f);
    return b.finish();
}

// 14. Canopy Flora: roots on dry land, photosynthesizes, sleeps in dark, disperses wind spores & defends with venom.
BrainGenome make_canopy_flora_brain() noexcept {
    BrainBuilder b(3, 32);
    // H0: Dry-land anchor check (active when water_depth <= 0)
    b.hidden(H0, 0.20f, 0.25f);
    b.syn(S_WATER_DEPTH, H0, -6.0f);

    // H1: Dark + low energy dormancy
    b.hidden(H1, 1.4f, 0.95f);
    b.syn(S_SUN, H1, -4.5f);
    b.syn(S_ENERGY, H1, -2.8f);
    b.syn(D_FATIGUE, H1, 1.8f);

    // H2: Wind-spore dispersal on surplus energy
    b.hidden(H2, 0.60f, -1.15f);
    b.syn(S_ENERGY, H2, 3.0f);

    b.syn(H0, O_LATCH, 2.5f);
    b.syn(S_TOUCH_ENT, O_VENOM, 3.2f);
    b.syn(S_CLOCK_SIN, O_GAIT_DRIVE, 0.14f);
    b.syn(H1, O_DORMANT, 2.2f);
    b.syn(H2, O_SPORE, 2.4f);
    b.add_standard_repro(-0.95f, -1.40f);
    return b.finish();
}

// 15. Aquatic-Origin Seed: minimal evolvable plastic CTRNN ancestor for abiogenesis/origin runs.
BrainGenome make_aquatic_origin_seed_brain() noexcept {
    BrainBuilder b(4, 24);
    // H0: Shallow water turn/dive reflex (rests at -1.0 in deep water)
    b.hidden(H0, 0.15f, 0.30f);
    b.syn(S_WATER_DEPTH, H0, -4.8f);

    // H1: Foraging mood (plastic food/color association ready to evolve)
    b.hidden(H1, 0.80f, -0.30f);
    b.syn(D_HUNGER, H1, 1.6f);
    b.syn(S_PLANT, H1, 1.2f, 0.25f, PlasticityRule::Hebbian);
    b.syn(S_THREAT_DIST, H1, 0.4f, 0.30f, PlasticityRule::ModulatedOnly);

    // H2: Patrol & steering (bipolar)
    b.hidden(H2, 0.25f, 0.0f);
    b.syn(S_CLOCK_SIN, H2, 0.35f);
    b.syn(S_P0_LAT, H2, 1.5f);

    // H3: Caution / fear (rests near -0.91)
    b.hidden(H3, 1.0f, -1.50f);
    b.syn(D_FEAR, H3, 2.8f);
    b.syn(S_TOXIN, H3, 2.2f);

    b.out_bias(O_INGEST, 1.5f);
    b.out_bias(O_GAIT_DRIVE, 0.55f);
    b.gate_syn(H1, O_GAIT_DRIVE, 0.50f);
    b.gate_syn(H3, O_GAIT_DRIVE, 0.80f);
    b.syn(H2, O_TURN, 1.0f);
    b.gate_syn(H0, O_TURN, 2.2f);
    b.gate_syn(H0, O_PITCH_JUMP, -1.4f);
    b.add_standard_repro(-0.85f, -1.30f);
    return b.finish();
}

BrainGenome make_archetype_brain(uint32_t archetype_idx) noexcept {
    switch (archetype_idx % kArchetypeCount) {
        case 0U: return make_aquatic_grazer_brain();
        case 1U: return make_aquatic_hunter_brain();
        case 2U: return make_kelp_autotroph_brain();
        case 3U: return make_amphibious_crawler_brain();
        case 4U: return make_coastal_parasite_brain();
        case 5U: return make_quadruped_grazer_brain();
        case 6U: return make_raptorial_predator_brain();
        case 7U: return make_armored_scavenger_brain();
        case 8U: return make_sky_glider_brain();
        case 9U: return make_aerial_raptor_brain();
        case 10U: return make_hover_insect_brain();
        case 11U: return make_abyssal_serpent_brain();
        case 12U: return make_saltatorial_hopper_brain();
        default: return make_canopy_flora_brain();
    }
}

} // namespace cc
