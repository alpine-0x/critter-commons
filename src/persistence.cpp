#include "cc/persistence.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace cc {

namespace {

constexpr size_t kHeaderSize = 32;
constexpr uint32_t kMaxSerializedNameBytes = 1024;
constexpr uint32_t kMaxSerializedSpecies = 2000000;
constexpr uint32_t kMaxSerializedEntities = 4000000;

[[nodiscard]] uint64_t fnv1a_64(const uint8_t* data, size_t len) noexcept {
    uint64_t h = StateHasher::kOffsetBasis;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= StateHasher::kPrime;
    }
    return h;
}

class BinaryWriter {
public:
    explicit BinaryWriter(size_t reserve_bytes = 256) {
        buf_.reserve(reserve_bytes);
    }

    void write_u8(uint8_t v) { buf_.push_back(v); }
    void write_i8(int8_t v) { write_u8(static_cast<uint8_t>(v)); }
    void write_bool(bool v) { write_u8(v ? 1U : 0U); }

    void write_u16(uint16_t v) {
        const uint8_t tmp[2] = {
            static_cast<uint8_t>(v & 0xFFU),
            static_cast<uint8_t>((v >> 8) & 0xFFU),
        };
        write_bytes(tmp, 2);
    }
    void write_i16(int16_t v) { write_u16(static_cast<uint16_t>(v)); }

    void write_u32(uint32_t v) {
        const uint8_t tmp[4] = {
            static_cast<uint8_t>(v & 0xFFU),
            static_cast<uint8_t>((v >> 8) & 0xFFU),
            static_cast<uint8_t>((v >> 16) & 0xFFU),
            static_cast<uint8_t>((v >> 24) & 0xFFU),
        };
        write_bytes(tmp, 4);
    }

    void write_u64(uint64_t v) {
        const uint8_t tmp[8] = {
            static_cast<uint8_t>(v & 0xFFULL),
            static_cast<uint8_t>((v >> 8) & 0xFFULL),
            static_cast<uint8_t>((v >> 16) & 0xFFULL),
            static_cast<uint8_t>((v >> 24) & 0xFFULL),
            static_cast<uint8_t>((v >> 32) & 0xFFULL),
            static_cast<uint8_t>((v >> 40) & 0xFFULL),
            static_cast<uint8_t>((v >> 48) & 0xFFULL),
            static_cast<uint8_t>((v >> 56) & 0xFFULL),
        };
        write_bytes(tmp, 8);
    }

    void write_f32(float v) {
        write_u32(std::bit_cast<uint32_t>(v));
    }

    void write_f64(double v) {
        write_u64(std::bit_cast<uint64_t>(v));
    }

    void write_bytes(const uint8_t* data, size_t n) {
        if (n > 0) {
            buf_.insert(buf_.end(), data, data + n);
        }
    }

    void write_f32_vec(const std::vector<float>& vec) {
        for (float v : vec) {
            write_f32(v);
        }
    }

    [[nodiscard]] const std::vector<uint8_t>& buffer() const noexcept { return buf_; }
    [[nodiscard]] std::vector<uint8_t> take() noexcept { return std::move(buf_); }

private:
    std::vector<uint8_t> buf_;
};

class BinaryReader {
public:
    BinaryReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    [[nodiscard]] size_t remaining() const noexcept { return size_ - pos_; }

    bool read_u8(uint8_t& out) noexcept {
        if (remaining() < 1) return false;
        out = data_[pos_++];
        return true;
    }

    bool read_i8(int8_t& out) noexcept {
        uint8_t raw = 0;
        if (!read_u8(raw)) return false;
        out = static_cast<int8_t>(raw);
        return true;
    }

    bool read_bool(bool& out) noexcept {
        uint8_t raw = 0;
        if (!read_u8(raw) || raw > 1U) return false;
        out = (raw != 0U);
        return true;
    }

    bool read_u16(uint16_t& out) noexcept {
        if (remaining() < 2) return false;
        out = static_cast<uint16_t>(data_[pos_]) |
              static_cast<uint16_t>(static_cast<uint16_t>(data_[pos_ + 1]) << 8);
        pos_ += 2;
        return true;
    }

    bool read_i16(int16_t& out) noexcept {
        uint16_t raw = 0;
        if (!read_u16(raw)) return false;
        out = static_cast<int16_t>(raw);
        return true;
    }

    bool read_u32(uint32_t& out) noexcept {
        if (remaining() < 4) return false;
        out = static_cast<uint32_t>(data_[pos_]) |
              (static_cast<uint32_t>(data_[pos_ + 1]) << 8) |
              (static_cast<uint32_t>(data_[pos_ + 2]) << 16) |
              (static_cast<uint32_t>(data_[pos_ + 3]) << 24);
        pos_ += 4;
        return true;
    }

    bool read_u64(uint64_t& out) noexcept {
        if (remaining() < 8) return false;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<uint64_t>(data_[pos_ + static_cast<size_t>(i)]) << (i * 8);
        }
        pos_ += 8;
        out = v;
        return true;
    }

    bool read_f32(float& out) noexcept {
        uint32_t bits = 0;
        if (!read_u32(bits)) return false;
        out = std::bit_cast<float>(bits);
        return true;
    }

    bool read_finite_f32(float& out) noexcept {
        float v = 0.0f;
        if (!read_f32(v) || !std::isfinite(v)) return false;
        out = v;
        return true;
    }

    bool read_bytes(uint8_t* dst, size_t n) noexcept {
        if (remaining() < n) return false;
        if (n > 0) {
            std::memcpy(dst, data_ + pos_, n);
            pos_ += n;
        }
        return true;
    }

    bool read_finite_f32_vec(std::vector<float>& vec, size_t count, bool require_nonneg = false) {
        if (remaining() < count * 4) return false;
        vec.resize(count);
        for (size_t i = 0; i < count; ++i) {
            if (!read_finite_f32(vec[i])) return false;
            if (require_nonneg && vec[i] < 0.0f) return false;
        }
        return true;
    }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
};

std::vector<uint8_t> wrap_with_header(uint32_t magic, uint32_t version, const std::vector<uint8_t>& payload) {
    BinaryWriter out(kHeaderSize + payload.size());
    out.write_u32(magic);
    out.write_u32(version);
    out.write_u32(0U); // flags
    out.write_u32(0U); // reserved
    out.write_u64(static_cast<uint64_t>(payload.size()));
    out.write_u64(fnv1a_64(payload.data(), payload.size()));
    out.write_bytes(payload.data(), payload.size());
    return out.take();
}

bool unwrap_header(
    const uint8_t* bytes,
    size_t size,
    uint32_t expected_magic,
    uint32_t expected_version,
    const uint8_t*& out_payload,
    size_t& out_payload_size,
    uint32_t& out_version,
    std::string* err
) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (bytes == nullptr || size < kHeaderSize) {
        return fail("Binary buffer too small for header");
    }
    BinaryReader hdr(bytes, kHeaderSize);
    uint32_t magic = 0, version = 0, flags = 0, reserved = 0;
    uint64_t payload_size = 0, checksum = 0;
    if (!hdr.read_u32(magic) || !hdr.read_u32(version) || !hdr.read_u32(flags) ||
        !hdr.read_u32(reserved) || !hdr.read_u64(payload_size) || !hdr.read_u64(checksum)) {
        return fail("Failed to read binary header");
    }
    if (magic != expected_magic) {
        return fail("Invalid binary file magic");
    }
    if (version != expected_version) {
        return fail("Unsupported binary format version");
    }
    if (payload_size != static_cast<uint64_t>(size - kHeaderSize)) {
        return fail("Payload size mismatch (truncated or trailing data)");
    }
    const uint8_t* payload = bytes + kHeaderSize;
    const size_t psize = static_cast<size_t>(payload_size);
    const uint64_t actual_csum = fnv1a_64(payload, psize);
    if (actual_csum != checksum) {
        return fail("Payload checksum mismatch (corrupt data)");
    }
    out_payload = payload;
    out_payload_size = psize;
    out_version = version;
    return true;
}

void write_blueprint(BinaryWriter& w, const BodyBlueprint& bp) {
    const uint8_t n = std::min<uint8_t>(bp.count, static_cast<uint8_t>(kMaxBodySegments));
    w.write_u8(n);
    w.write_bool(bp.bilateral_symmetry);
    for (uint32_t i = 0; i < n; ++i) {
        const SegmentGene& s = bp.segments[i];
        w.write_i8(s.parent_idx);
        w.write_u8(static_cast<uint8_t>(s.type));
        w.write_u8(s.param);
        w.write_f32(s.attach_u);
        w.write_f32(s.attach_yaw);
        w.write_f32(s.attach_pitch);
        w.write_f32(s.length);
        w.write_f32(s.radius_x);
        w.write_f32(s.radius_y);
        w.write_f32(s.rest_pitch);
        w.write_f32(s.rest_yaw);
        w.write_f32(s.cpg_amp_pitch);
        w.write_f32(s.cpg_amp_yaw);
        w.write_f32(s.cpg_freq_mult);
        w.write_f32(s.cpg_phase);
        w.write_f32(s.cpg_mirror_phase);
        w.write_f32(s.cpg_water_scale);
        w.write_u8(s.gp_channel);
    }
}

bool read_blueprint(BinaryReader& r, BodyBlueprint& bp) {
    bp = BodyBlueprint{};
    uint8_t n = 0;
    if (!r.read_u8(n) || n == 0U || n > kMaxBodySegments) {
        return false;
    }
    if (!r.read_bool(bp.bilateral_symmetry)) {
        return false;
    }
    bp.count = n;
    for (uint32_t i = 0; i < n; ++i) {
        SegmentGene& s = bp.segments[i];
        uint8_t type_raw = 0;
        if (!r.read_i8(s.parent_idx) ||
            !r.read_u8(type_raw) ||
            !r.read_u8(s.param) ||
            !r.read_finite_f32(s.attach_u) ||
            !r.read_finite_f32(s.attach_yaw) ||
            !r.read_finite_f32(s.attach_pitch) ||
            !r.read_finite_f32(s.length) ||
            !r.read_finite_f32(s.radius_x) ||
            !r.read_finite_f32(s.radius_y) ||
            !r.read_finite_f32(s.rest_pitch) ||
            !r.read_finite_f32(s.rest_yaw) ||
            !r.read_finite_f32(s.cpg_amp_pitch) ||
            !r.read_finite_f32(s.cpg_amp_yaw) ||
            !r.read_finite_f32(s.cpg_freq_mult) ||
            !r.read_finite_f32(s.cpg_phase) ||
            !r.read_finite_f32(s.cpg_mirror_phase) ||
            !r.read_finite_f32(s.cpg_water_scale) ||
            !r.read_u8(s.gp_channel)) {
            return false;
        }
        if (type_raw >= kOrganTypeCount) {
            return false;
        }
        s.type = static_cast<OrganType>(type_raw);
    }
    return true;
}

void write_traits(BinaryWriter& w, const PhysiologyTraits& t) {
    w.write_f32(t.diet);
    w.write_f32(t.toxin_resistance);
    w.write_f32(t.temp_preference);
    w.write_f32(t.aquatic_terrestrial);
    w.write_f32(t.buoyancy_bias);
    w.write_f32(t.base_r);
    w.write_f32(t.base_g);
    w.write_f32(t.base_b);
    w.write_f32(t.growth_energy_ratio);
    w.write_f32(t.spore_energy_ratio);
    w.write_f32(t.repro_energy_ratio);
    w.write_f32(t.offspring_energy_share);
    w.write_f32(t.mating_preference);
    w.write_f32(t.mutation_rate);
    w.write_f32(t.sociability);
    w.write_f32(t.dominance_drive);
    w.write_f32(t.parental_care);
    w.write_f32(t.pack_coordination);
    w.write_f32(t.sexual_dimorphism);
    w.write_u8(t.pattern_type);
    w.write_f32(t.pattern_scale);
    w.write_f32(t.pattern_contrast);
    w.write_f32(t.oviparity);
    w.write_f32(t.mate_pref_ornament);
    w.write_f32(t.mate_pref_song);
    w.write_f32(t.mate_pref_dominance);
    w.write_f32(t.mate_selectivity);
}

bool read_traits(BinaryReader& r, PhysiologyTraits& t) {
    return r.read_finite_f32(t.diet) &&
           r.read_finite_f32(t.toxin_resistance) &&
           r.read_finite_f32(t.temp_preference) &&
           r.read_finite_f32(t.aquatic_terrestrial) &&
           r.read_finite_f32(t.buoyancy_bias) &&
           r.read_finite_f32(t.base_r) &&
           r.read_finite_f32(t.base_g) &&
           r.read_finite_f32(t.base_b) &&
           r.read_finite_f32(t.growth_energy_ratio) &&
           r.read_finite_f32(t.spore_energy_ratio) &&
           r.read_finite_f32(t.repro_energy_ratio) &&
           r.read_finite_f32(t.offspring_energy_share) &&
           r.read_finite_f32(t.mating_preference) &&
           r.read_finite_f32(t.mutation_rate) &&
           r.read_finite_f32(t.sociability) &&
           r.read_finite_f32(t.dominance_drive) &&
           r.read_finite_f32(t.parental_care) &&
           r.read_finite_f32(t.pack_coordination) &&
           r.read_finite_f32(t.sexual_dimorphism) &&
           r.read_u8(t.pattern_type) && t.pattern_type < kSkinPatternTypeCount &&
           r.read_finite_f32(t.pattern_scale) &&
           r.read_finite_f32(t.pattern_contrast) &&
           r.read_finite_f32(t.oviparity) &&
           r.read_finite_f32(t.mate_pref_ornament) &&
           r.read_finite_f32(t.mate_pref_song) &&
           r.read_finite_f32(t.mate_pref_dominance) &&
           r.read_finite_f32(t.mate_selectivity);
}

void write_brain(BinaryWriter& w, const BrainGenome& b) {
    const uint16_t n = std::min<uint16_t>(b.synapse_count, static_cast<uint16_t>(kMaxBrainSynapses));
    w.write_u16(n);
    w.write_u8(b.active_hidden);
    w.write_u8(b.plasticity_decay_q);
    for (uint32_t k = 0; k < kBrainHiddenCount; ++k) {
        w.write_f32(b.hidden_tau[k]);
        w.write_f32(b.hidden_bias[k]);
    }
    for (uint32_t m = 0; m < kBrainOutputCount; ++m) {
        w.write_f32(b.output_bias[m]);
    }
    for (uint32_t i = 0; i < n; ++i) {
        const BrainSynapse& s = b.synapses[i];
        w.write_u8(s.src);
        w.write_u8(s.dst);
        w.write_i16(s.weight_q);
        w.write_i8(s.plastic_q);
        w.write_u8(s.flags);
    }
}

bool read_brain(BinaryReader& r, BrainGenome& b) {
    b = BrainGenome{};
    uint16_t n = 0;
    if (!r.read_u16(n) || n > kMaxBrainSynapses ||
        !r.read_u8(b.active_hidden) ||
        b.active_hidden < kMinActiveHidden || b.active_hidden > kMaxActiveHidden ||
        !r.read_u8(b.plasticity_decay_q)) {
        return false;
    }
    for (uint32_t k = 0; k < kBrainHiddenCount; ++k) {
        if (!r.read_finite_f32(b.hidden_tau[k]) || b.hidden_tau[k] <= 0.0f ||
            !r.read_finite_f32(b.hidden_bias[k])) {
            return false;
        }
    }
    for (uint32_t m = 0; m < kBrainOutputCount; ++m) {
        if (!r.read_finite_f32(b.output_bias[m])) {
            return false;
        }
    }
    b.synapse_count = n;
    for (uint32_t i = 0; i < n; ++i) {
        BrainSynapse& s = b.synapses[i];
        if (!r.read_u8(s.src) || !r.read_u8(s.dst) || !r.read_i16(s.weight_q) ||
            !r.read_i8(s.plastic_q) || !r.read_u8(s.flags)) {
            return false;
        }
    }
    sanitize_brain(b);
    return true;
}

void write_brain_runtime(BinaryWriter& w, const BrainRuntimeState& st, uint16_t synapse_count) {
    const uint32_t n = std::min<uint32_t>(synapse_count, kMaxBrainSynapses);
    for (float h : st.hidden) {
        w.write_f32(h);
    }
    for (uint32_t s = 0; s < n; ++s) {
        w.write_i16(st.live_weights_q[s]);
    }
    for (float d : st.drives) {
        w.write_f32(d);
    }
    w.write_f32(st.last_reward_mod);
    w.write_f32(st.prev_energy_frac);
    w.write_f32(st.prev_hp_frac);
    w.write_f32(st.prev_toxin);
}

bool read_brain_runtime(BinaryReader& r, BrainRuntimeState& st, uint16_t synapse_count) {
    st = BrainRuntimeState{};
    const uint32_t n = std::min<uint32_t>(synapse_count, kMaxBrainSynapses);
    for (float& h : st.hidden) {
        if (!r.read_finite_f32(h)) return false;
        h = std::clamp(h, -1.0f, 1.0f);
    }
    for (uint32_t s = 0; s < n; ++s) {
        int16_t q = 0;
        if (!r.read_i16(q)) return false;
        st.live_weights_q[s] = std::clamp<int16_t>(q, -kBrainLiveWeightMaxQ, kBrainLiveWeightMaxQ);
    }
    for (uint32_t s = n; s < kMaxBrainSynapses; ++s) {
        st.live_weights_q[s] = 0;
    }
    for (float& d : st.drives) {
        if (!r.read_finite_f32(d)) return false;
        d = std::clamp(d, 0.0f, 1.0f);
    }
    if (!r.read_finite_f32(st.last_reward_mod) ||
        !r.read_finite_f32(st.prev_energy_frac) ||
        !r.read_finite_f32(st.prev_hp_frac) ||
        !r.read_finite_f32(st.prev_toxin)) {
        return false;
    }
    st.last_reward_mod = std::clamp(st.last_reward_mod, -1.0f, 1.0f);
    st.prev_energy_frac = std::clamp(st.prev_energy_frac, 0.0f, 1.0f);
    st.prev_hp_frac = std::clamp(st.prev_hp_frac, 0.0f, 1.0f);
    st.prev_toxin = std::clamp(st.prev_toxin, 0.0f, 5.0f);
    return true;
}

void write_genome(BinaryWriter& w, const Genome& g) {
    write_blueprint(w, g.blueprint);
    write_traits(w, g.traits);
    write_brain(w, g.brain);
}

bool read_genome(BinaryReader& r, Genome& g) {
    if (!read_blueprint(r, g.blueprint) || !read_traits(r, g.traits) || !read_brain(r, g.brain)) {
        return false;
    }
    sanitize_genome(g);
    return true;
}

void write_config(BinaryWriter& w, const WorldConfig& c) {
    w.write_f32(c.world_width);
    w.write_f32(c.world_height);
    w.write_u32(c.grid_width);
    w.write_u32(c.grid_height);
    w.write_f32(c.spatial_cell_size);
    w.write_u8(static_cast<uint8_t>(c.topology));

    w.write_u64(c.seed);
    w.write_f32(c.dt);
    w.write_u32(c.num_threads);
    w.write_u32(c.max_entities);
    w.write_u32(c.initial_entities);
    w.write_u8(static_cast<uint8_t>(c.determinism_mode));
    w.write_u32(c.perception_stride_ticks);
    w.write_u32(c.field_step_interval_ticks);
    w.write_bool(c.enable_sim_lod);
    w.write_u32(c.brain_cruise_stride_ticks);
    w.write_u32(c.fk_cruise_stride_ticks);

    w.write_u8(static_cast<uint8_t>(c.map_preset));
    w.write_u8(static_cast<uint8_t>(c.biome_target));
    w.write_u8(static_cast<uint8_t>(c.start_origin));
    w.write_bool(c.enable_weather);
    w.write_u8(static_cast<uint8_t>(c.weather_mode));
    w.write_f32(c.weather_intensity);
    w.write_f32(c.sea_level);
    w.write_f32(c.terrain_height_scale);
    w.write_u32(c.erosion_droplets);
    w.write_f32(c.gravity);
    w.write_f32(c.buoyancy_strength);
    w.write_f32(c.water_drag);
    w.write_f32(c.ground_friction);
    w.write_f32(c.oxygen_drain_rate);
    w.write_f32(c.desiccation_rate);

    w.write_f32(c.rock_threshold);
    w.write_f32(c.base_temperature);
    w.write_f32(c.temp_lat_gradient);
    w.write_f32(c.temp_season_amp);
    w.write_f32(c.temp_day_amp);
    w.write_u64(c.day_length_ticks);
    w.write_u64(c.season_length_ticks);

    w.write_f32(c.initial_dissolved_nutrient);
    w.write_f32(c.initial_plant_biomass);
    w.write_f32(c.plant_carrying_capacity);
    w.write_f32(c.plant_growth_rate);
    w.write_f32(c.detritus_decay_rate);
    w.write_f32(c.nutrient_diffusion);
    w.write_f32(c.nutrient_advection);
    w.write_f32(c.detritus_advection);

    w.write_f32(c.current_strength);
    w.write_f32(c.flow_drag);

    for (int ch = 0; ch < 3; ++ch) {
        w.write_f32(c.pheromone_diffusion[ch]);
        w.write_f32(c.pheromone_decay[ch]);
    }

    w.write_f32(c.entity_radius);
    w.write_f32(c.hex_cell_radius);
    w.write_f32(c.sensor_radius);
    w.write_f32(c.eye_vision_range);
    w.write_f32(c.eye_half_fov);
    w.write_f32(c.max_speed);
    w.write_f32(c.max_omega);
    w.write_f32(c.linear_drag);
    w.write_f32(c.angular_drag);
    w.write_f32(c.restitution);
    w.write_f32(c.basal_energy_burn);
    w.write_f32(c.dormancy_upkeep_scale);
    w.write_f32(c.temp_penalty_rate);
    w.write_f32(c.graze_rate);
    w.write_f32(c.energy_per_plant);
    w.write_f32(c.energy_per_detritus);
    w.write_f32(c.photosynthesis_rate);
    w.write_f32(c.muscle_thrust_force);
    w.write_f32(c.muscle_steer_torque);
    w.write_f32(c.muscle_energy_cost);
    w.write_f32(c.spike_base_damage);
    w.write_f32(c.spike_velocity_damage);
    w.write_f32(c.mouth_bite_rate);
    w.write_f32(c.mouth_bite_energy_gain);
    w.write_f32(c.venom_base_dose);
    w.write_f32(c.toxin_hp_damage_rate);
    w.write_f32(c.toxin_energy_drain_rate);
    w.write_f32(c.toxin_decay_rate);
    w.write_f32(c.pheromone_emit_cost);
    w.write_f32(c.color_mod_energy_cost);
    w.write_f32(c.parasite_siphon_rate);
    w.write_f32(c.rock_anchor_drag);
    w.write_f32(c.cell_regen_rate);
    w.write_f32(c.cell_regen_energy_cost);
    w.write_f32(c.cell_growth_energy_cost);
    w.write_f32(c.spore_launch_energy);
    w.write_f32(c.spore_launch_speed);
    w.write_u32(c.spore_cooldown_ticks);
    w.write_u32(c.spore_min_drift_ticks);
    w.write_u32(c.spore_max_drift_ticks);
    w.write_bool(c.enable_ecology);

    w.write_f32(c.mutation_rate_scale);
    w.write_f32(c.sexual_energy_cost_scale);
    w.write_f32(c.repro_min_energy);
    w.write_f32(c.mating_distance_threshold);
    w.write_f32(c.speciation_threshold);
    w.write_u32(c.repro_cooldown_ticks);
    w.write_u32(c.repro_min_age_ticks);
    w.write_u32(c.abiogenesis_floor);
    w.write_u32(c.abiogenesis_interval_ticks);
    w.write_u32(c.abiogenesis_batch);
    w.write_bool(c.enable_reproduction);

    w.write_bool(c.enable_social);
    w.write_f32(c.social_radius);
    w.write_u32(c.max_group_size);
    w.write_u32(c.social_update_interval_ticks);
    w.write_f32(c.pack_flank_damage_bonus);
    w.write_f32(c.pack_flank_damage_cap);
    w.write_f32(c.dominance_spar_damage_scale);
    w.write_u32(c.dominance_cooldown_ticks);
    w.write_f32(c.parental_feed_rate);
    w.write_f32(c.parental_biomass_feed_rate);
    w.write_u32(c.juvenile_bond_max_age_ticks);

    w.write_f32(c.aero_lift_scale);
    w.write_f32(c.aero_flap_scale);
    w.write_f32(c.aero_updraft_scale);
    w.write_f32(c.wing_energy_cost);
    w.write_bool(c.enable_micro_fauna);
    w.write_u32(c.max_micro_fauna);
    w.write_u32(c.initial_micro_fauna);
    w.write_f32(c.micro_eat_energy_scale);

    w.write_bool(c.enable_world_objects);
    w.write_u32(c.max_world_objects);
    w.write_f32(c.carcass_decay_rate);
    w.write_u32(c.egg_incubation_ticks);
    w.write_f32(c.tide_amplitude);
    w.write_u64(c.tide_period_ticks);
}

bool read_config(BinaryReader& r, WorldConfig& c) {
    uint8_t topo_raw = 0;
    uint8_t det_raw = 0;
    uint8_t preset_raw = 0;
    uint8_t biome_target_raw = 0;
    uint8_t origin_raw = 0;
    uint8_t weather_mode_raw = 0;
    bool ok =
        r.read_finite_f32(c.world_width) &&
        r.read_finite_f32(c.world_height) &&
        r.read_u32(c.grid_width) &&
        r.read_u32(c.grid_height) &&
        r.read_finite_f32(c.spatial_cell_size) &&
        r.read_u8(topo_raw) && topo_raw <= 1U &&
        r.read_u64(c.seed) &&
        r.read_finite_f32(c.dt) &&
        r.read_u32(c.num_threads) &&
        r.read_u32(c.max_entities) &&
        r.read_u32(c.initial_entities) &&
        r.read_u8(det_raw) && det_raw <= static_cast<uint8_t>(DeterminismMode::StrictBitwise) &&
        r.read_u32(c.perception_stride_ticks) &&
        r.read_u32(c.field_step_interval_ticks) &&
        r.read_bool(c.enable_sim_lod) &&
        r.read_u32(c.brain_cruise_stride_ticks) &&
        r.read_u32(c.fk_cruise_stride_ticks) &&
        r.read_u8(preset_raw) && preset_raw <= static_cast<uint8_t>(MapPreset::Continent) &&
        r.read_u8(biome_target_raw) && biome_target_raw <= static_cast<uint8_t>(BiomeTarget::Volcanic) &&
        r.read_u8(origin_raw) && origin_raw <= static_cast<uint8_t>(StartOrigin::AquaticOrigin) &&
        r.read_bool(c.enable_weather) &&
        r.read_u8(weather_mode_raw) && weather_mode_raw <= static_cast<uint8_t>(WeatherMode::PinnedSnowStorm) &&
        r.read_finite_f32(c.weather_intensity) &&
        r.read_finite_f32(c.sea_level) &&
        r.read_finite_f32(c.terrain_height_scale) &&
        r.read_u32(c.erosion_droplets) &&
        r.read_finite_f32(c.gravity) &&
        r.read_finite_f32(c.buoyancy_strength) &&
        r.read_finite_f32(c.water_drag) &&
        r.read_finite_f32(c.ground_friction) &&
        r.read_finite_f32(c.oxygen_drain_rate) &&
        r.read_finite_f32(c.desiccation_rate) &&
        r.read_finite_f32(c.rock_threshold) &&
        r.read_finite_f32(c.base_temperature) &&
        r.read_finite_f32(c.temp_lat_gradient) &&
        r.read_finite_f32(c.temp_season_amp) &&
        r.read_finite_f32(c.temp_day_amp) &&
        r.read_u64(c.day_length_ticks) &&
        r.read_u64(c.season_length_ticks) &&
        r.read_finite_f32(c.initial_dissolved_nutrient) &&
        r.read_finite_f32(c.initial_plant_biomass) &&
        r.read_finite_f32(c.plant_carrying_capacity) &&
        r.read_finite_f32(c.plant_growth_rate) &&
        r.read_finite_f32(c.detritus_decay_rate) &&
        r.read_finite_f32(c.nutrient_diffusion) &&
        r.read_finite_f32(c.nutrient_advection) &&
        r.read_finite_f32(c.detritus_advection) &&
        r.read_finite_f32(c.current_strength) &&
        r.read_finite_f32(c.flow_drag);
    if (!ok) return false;
    c.topology = static_cast<Topology>(topo_raw);
    c.determinism_mode = static_cast<DeterminismMode>(det_raw);
    c.map_preset = static_cast<MapPreset>(preset_raw);
    c.biome_target = static_cast<BiomeTarget>(biome_target_raw);
    c.start_origin = static_cast<StartOrigin>(origin_raw);
    c.weather_mode = static_cast<WeatherMode>(weather_mode_raw);

    for (int ch = 0; ch < 3; ++ch) {
        if (!r.read_finite_f32(c.pheromone_diffusion[ch]) ||
            !r.read_finite_f32(c.pheromone_decay[ch])) {
            return false;
        }
    }

    ok =
        r.read_finite_f32(c.entity_radius) &&
        r.read_finite_f32(c.hex_cell_radius) &&
        r.read_finite_f32(c.sensor_radius) &&
        r.read_finite_f32(c.eye_vision_range) &&
        r.read_finite_f32(c.eye_half_fov) &&
        r.read_finite_f32(c.max_speed) &&
        r.read_finite_f32(c.max_omega) &&
        r.read_finite_f32(c.linear_drag) &&
        r.read_finite_f32(c.angular_drag) &&
        r.read_finite_f32(c.restitution) &&
        r.read_finite_f32(c.basal_energy_burn) &&
        r.read_finite_f32(c.dormancy_upkeep_scale) &&
        r.read_finite_f32(c.temp_penalty_rate) &&
        r.read_finite_f32(c.graze_rate) &&
        r.read_finite_f32(c.energy_per_plant) &&
        r.read_finite_f32(c.energy_per_detritus) &&
        r.read_finite_f32(c.photosynthesis_rate) &&
        r.read_finite_f32(c.muscle_thrust_force) &&
        r.read_finite_f32(c.muscle_steer_torque) &&
        r.read_finite_f32(c.muscle_energy_cost) &&
        r.read_finite_f32(c.spike_base_damage) &&
        r.read_finite_f32(c.spike_velocity_damage) &&
        r.read_finite_f32(c.mouth_bite_rate) &&
        r.read_finite_f32(c.mouth_bite_energy_gain) &&
        r.read_finite_f32(c.venom_base_dose) &&
        r.read_finite_f32(c.toxin_hp_damage_rate) &&
        r.read_finite_f32(c.toxin_energy_drain_rate) &&
        r.read_finite_f32(c.toxin_decay_rate) &&
        r.read_finite_f32(c.pheromone_emit_cost) &&
        r.read_finite_f32(c.color_mod_energy_cost) &&
        r.read_finite_f32(c.parasite_siphon_rate) &&
        r.read_finite_f32(c.rock_anchor_drag) &&
        r.read_finite_f32(c.cell_regen_rate) &&
        r.read_finite_f32(c.cell_regen_energy_cost) &&
        r.read_finite_f32(c.cell_growth_energy_cost) &&
        r.read_finite_f32(c.spore_launch_energy) &&
        r.read_finite_f32(c.spore_launch_speed) &&
        r.read_u32(c.spore_cooldown_ticks) &&
        r.read_u32(c.spore_min_drift_ticks) &&
        r.read_u32(c.spore_max_drift_ticks) &&
        r.read_bool(c.enable_ecology) &&
        r.read_finite_f32(c.mutation_rate_scale) &&
        r.read_finite_f32(c.sexual_energy_cost_scale) &&
        r.read_finite_f32(c.repro_min_energy) &&
        r.read_finite_f32(c.mating_distance_threshold) &&
        r.read_finite_f32(c.speciation_threshold) &&
        r.read_u32(c.repro_cooldown_ticks) &&
        r.read_u32(c.repro_min_age_ticks) &&
        r.read_u32(c.abiogenesis_floor) &&
        r.read_u32(c.abiogenesis_interval_ticks) &&
        r.read_u32(c.abiogenesis_batch) &&
        r.read_bool(c.enable_reproduction) &&
        r.read_bool(c.enable_social) &&
        r.read_finite_f32(c.social_radius) &&
        r.read_u32(c.max_group_size) &&
        r.read_u32(c.social_update_interval_ticks) &&
        r.read_finite_f32(c.pack_flank_damage_bonus) &&
        r.read_finite_f32(c.pack_flank_damage_cap) &&
        r.read_finite_f32(c.dominance_spar_damage_scale) &&
        r.read_u32(c.dominance_cooldown_ticks) &&
        r.read_finite_f32(c.parental_feed_rate) &&
        r.read_finite_f32(c.parental_biomass_feed_rate) &&
        r.read_u32(c.juvenile_bond_max_age_ticks) &&
        r.read_finite_f32(c.aero_lift_scale) &&
        r.read_finite_f32(c.aero_flap_scale) &&
        r.read_finite_f32(c.aero_updraft_scale) &&
        r.read_finite_f32(c.wing_energy_cost) &&
        r.read_bool(c.enable_micro_fauna) &&
        r.read_u32(c.max_micro_fauna) &&
        r.read_u32(c.initial_micro_fauna) &&
        r.read_finite_f32(c.micro_eat_energy_scale) &&
        r.read_bool(c.enable_world_objects) &&
        r.read_u32(c.max_world_objects) &&
        r.read_finite_f32(c.carcass_decay_rate) &&
        r.read_u32(c.egg_incubation_ticks) &&
        r.read_finite_f32(c.tide_amplitude) &&
        r.read_u64(c.tide_period_ticks);
    if (!ok) return false;
    if (c.max_entities > kMaxSerializedEntities) return false;
    return !c.validate().has_value();
}

void write_actuators(BinaryWriter& w, const ActuatorState& a, bool manual_ctrl) {
    const float eff_drive = (std::abs(a.gait_drive) > 1e-6f || !manual_ctrl) ? a.gait_drive : a.thrust;
    w.write_f32(eff_drive);
    w.write_f32(a.turn);
    w.write_f32(a.pitch_jump);
    w.write_f32(a.limb_action);
    w.write_f32(a.ingest);
    w.write_f32(a.latch);
    w.write_f32(a.venom);
    w.write_f32(a.pheromone_emit[0]);
    w.write_f32(a.pheromone_emit[1]);
    w.write_f32(a.pheromone_emit[2]);
    w.write_f32(a.color_shift);
    w.write_f32(a.color_shift_r);
    w.write_f32(a.color_shift_g);
    w.write_f32(a.color_shift_b);
    w.write_f32(a.color_glow);
    w.write_bool(a.want_dormant);
    w.write_bool(a.want_spore);
    w.write_bool(a.want_reproduce_asexual);
    w.write_bool(a.want_reproduce_sexual);
    w.write_f32(a.social_cohesion);
    w.write_f32(a.social_signal);
    w.write_f32(a.share_care);
    w.write_f32(a.dominance_act);
    w.write_f32(a.display);
    w.write_f32(a.vocal);
    w.write_f32(a.launch);
    w.write_f32(a.shock);
    w.write_f32(a.carry);
    w.write_f32(a.court);
}

bool read_actuators(BinaryReader& r, ActuatorState& a) {
    const bool ok =
        r.read_finite_f32(a.gait_drive) &&
        r.read_finite_f32(a.turn) &&
        r.read_finite_f32(a.pitch_jump) &&
        r.read_finite_f32(a.limb_action) &&
        r.read_finite_f32(a.ingest) &&
        r.read_finite_f32(a.latch) &&
        r.read_finite_f32(a.venom) &&
        r.read_finite_f32(a.pheromone_emit[0]) &&
        r.read_finite_f32(a.pheromone_emit[1]) &&
        r.read_finite_f32(a.pheromone_emit[2]) &&
        r.read_finite_f32(a.color_shift) &&
        r.read_finite_f32(a.color_shift_r) &&
        r.read_finite_f32(a.color_shift_g) &&
        r.read_finite_f32(a.color_shift_b) &&
        r.read_finite_f32(a.color_glow) &&
        r.read_bool(a.want_dormant) &&
        r.read_bool(a.want_spore) &&
        r.read_bool(a.want_reproduce_asexual) &&
        r.read_bool(a.want_reproduce_sexual) &&
        r.read_finite_f32(a.social_cohesion) &&
        r.read_finite_f32(a.social_signal) &&
        r.read_finite_f32(a.share_care) &&
        r.read_finite_f32(a.dominance_act) &&
        r.read_finite_f32(a.display) &&
        r.read_finite_f32(a.vocal) &&
        r.read_finite_f32(a.launch) &&
        r.read_finite_f32(a.shock) &&
        r.read_finite_f32(a.carry) &&
        r.read_finite_f32(a.court);
    a.thrust = a.gait_drive;
    return ok;
}

void write_body_state(BinaryWriter& w, const BodyState& b, uint8_t bp_count) {
    const uint32_t n = std::min<uint32_t>(bp_count, kMaxBodySegments);
    w.write_u32(b.grown_mask);
    w.write_u8(b.grown_count);
    w.write_f32(b.com.x);
    w.write_f32(b.com.y);
    w.write_f32(b.com.z);
    w.write_f32(b.bounding_radius);
    w.write_f32(b.total_mass);
    w.write_f32(b.inertia_diag.x);
    w.write_f32(b.inertia_diag.y);
    w.write_f32(b.inertia_diag.z);
    w.write_f32(b.total_fin_area);
    w.write_f32(b.total_wing_area);
    w.write_f32(b.total_drag);
    w.write_f32(b.total_max_energy);
    w.write_f32(b.total_max_hp);
    w.write_f32(b.total_hp);
    w.write_f32(b.total_upkeep);
    w.write_f32(b.living_biomass);
    w.write_f32(b.max_biomass);
    for (uint32_t t = 0; t < kOrganTypeCount; ++t) {
        w.write_u8(b.type_counts[t]);
    }
    for (uint32_t k = 0; k < n; ++k) {
        w.write_f32(b.segment_hp[k]);
    }
}

bool validate_entity_blueprint(const BodyBlueprint& bp) noexcept {
    if (bp.count == 0U || bp.count > kMaxBodySegments) {
        return false;
    }
    auto in_range = [](float v, float lo, float hi) noexcept {
        return std::isfinite(v) && v >= lo && v <= hi;
    };
    const SegmentGene& root = bp.segments[0];
    if (root.parent_idx != -1 || root.type != OrganType::Core || root.param >= 3U || root.gp_channel >= 3U ||
        !in_range(root.length, kSegLengthMin, kSegLengthMax) ||
        !in_range(root.radius_x, kSegRadiusMin, kSegRadiusMax) ||
        !in_range(root.radius_y, kSegRadiusMin, kSegRadiusMax)) {
        return false;
    }
    for (uint32_t i = 1; i < bp.count; ++i) {
        const SegmentGene& s = bp.segments[i];
        if (s.type == OrganType::Core || static_cast<uint8_t>(s.type) >= kOrganTypeCount ||
            s.param >= 3U || s.gp_channel >= 3U ||
            s.parent_idx < 0 || static_cast<uint32_t>(s.parent_idx) >= i ||
            !in_range(s.attach_u, kSegAttachUMin, kSegAttachUMax) ||
            !std::isfinite(s.attach_yaw) ||
            !in_range(s.attach_pitch, kSegAttachPitchMin, kSegAttachPitchMax) ||
            !in_range(s.length, kSegLengthMin, kSegLengthMax) ||
            !in_range(s.radius_x, kSegRadiusMin, kSegRadiusMax) ||
            !in_range(s.radius_y, kSegRadiusMin, kSegRadiusMax) ||
            !in_range(s.rest_pitch, kSegRestPitchMin, kSegRestPitchMax) ||
            !in_range(s.rest_yaw, kSegRestYawMin, kSegRestYawMax) ||
            !in_range(s.cpg_amp_pitch, -kSegCpgAmpMax, kSegCpgAmpMax) ||
            !in_range(s.cpg_amp_yaw, -kSegCpgAmpMax, kSegCpgAmpMax) ||
            !in_range(s.cpg_freq_mult, kSegCpgFreqMin, kSegCpgFreqMax) ||
            !std::isfinite(s.cpg_phase) || !std::isfinite(s.cpg_mirror_phase) ||
            !in_range(s.cpg_water_scale, kSegCpgWaterScaleMin, kSegCpgWaterScaleMax)) {
            return false;
        }
    }
    return true;
}

bool validate_entity_traits(const PhysiologyTraits& t) noexcept {
    auto in_range = [](float v, float lo, float hi) noexcept {
        return std::isfinite(v) && v >= lo && v <= hi;
    };
    return in_range(t.diet, 0.0f, 1.0f) &&
           in_range(t.toxin_resistance, 0.0f, 1.0f) &&
           in_range(t.temp_preference, -30.0f, 70.0f) &&
           in_range(t.aquatic_terrestrial, 0.0f, 1.0f) &&
           in_range(t.buoyancy_bias, -1.0f, 1.0f) &&
           in_range(t.base_r, 0.0f, 1.0f) &&
           in_range(t.base_g, 0.0f, 1.0f) &&
           in_range(t.base_b, 0.0f, 1.0f) &&
           in_range(t.growth_energy_ratio, 0.15f, 0.98f) &&
           in_range(t.spore_energy_ratio, 0.25f, 0.98f) &&
           in_range(t.repro_energy_ratio, 0.35f, 0.98f) &&
           in_range(t.offspring_energy_share, 0.20f, 0.65f) &&
           in_range(t.mating_preference, 0.0f, 1.0f) &&
           in_range(t.mutation_rate, 0.005f, 0.45f) &&
           in_range(t.sociability, 0.0f, 1.0f) &&
           in_range(t.dominance_drive, 0.0f, 1.0f) &&
           in_range(t.parental_care, 0.0f, 1.0f) &&
           in_range(t.pack_coordination, 0.0f, 1.0f) &&
           in_range(t.sexual_dimorphism, 0.0f, 1.0f) &&
           t.pattern_type < kSkinPatternTypeCount &&
           in_range(t.pattern_scale, 0.15f, 1.0f) &&
           in_range(t.pattern_contrast, 0.0f, 1.0f) &&
           in_range(t.oviparity, 0.0f, 1.0f) &&
           in_range(t.mate_pref_ornament, 0.0f, 1.0f) &&
           in_range(t.mate_pref_song, 0.0f, 1.0f) &&
           in_range(t.mate_pref_dominance, 0.0f, 1.0f) &&
           in_range(t.mate_selectivity, 0.0f, 1.0f);
}

bool read_body_state(BinaryReader& r, BodyState& b, uint8_t bp_count) {
    b = BodyState{};
    const uint32_t n = std::min<uint32_t>(bp_count, kMaxBodySegments);
    bool ok =
        r.read_u32(b.grown_mask) &&
        r.read_u8(b.grown_count) && b.grown_count <= kMaxBodySegments &&
        r.read_finite_f32(b.com.x) &&
        r.read_finite_f32(b.com.y) &&
        r.read_finite_f32(b.com.z) &&
        r.read_finite_f32(b.bounding_radius) && b.bounding_radius > 0.0f &&
        r.read_finite_f32(b.total_mass) && b.total_mass > 0.0f &&
        r.read_finite_f32(b.inertia_diag.x) && b.inertia_diag.x > 0.0f &&
        r.read_finite_f32(b.inertia_diag.y) && b.inertia_diag.y > 0.0f &&
        r.read_finite_f32(b.inertia_diag.z) && b.inertia_diag.z > 0.0f &&
        r.read_finite_f32(b.total_fin_area) && b.total_fin_area >= 0.0f &&
        r.read_finite_f32(b.total_wing_area) && b.total_wing_area >= 0.0f &&
        r.read_finite_f32(b.total_drag) && b.total_drag >= 0.0f &&
        r.read_finite_f32(b.total_max_energy) && b.total_max_energy > 0.0f &&
        r.read_finite_f32(b.total_max_hp) && b.total_max_hp > 0.0f &&
        r.read_finite_f32(b.total_hp) && b.total_hp >= 0.0f &&
        r.read_finite_f32(b.total_upkeep) && b.total_upkeep >= 0.0f &&
        r.read_finite_f32(b.living_biomass) && b.living_biomass >= 0.0f &&
        r.read_finite_f32(b.max_biomass) && b.max_biomass >= 0.0f;
    if (!ok) return false;
    b.total_inertia = b.inertia_diag.z;
    for (uint32_t t = 0; t < kOrganTypeCount; ++t) {
        if (!r.read_u8(b.type_counts[t])) return false;
    }
    for (uint32_t k = 0; k < n; ++k) {
        if (!r.read_finite_f32(b.segment_hp[k]) || b.segment_hp[k] < 0.0f) {
            return false;
        }
    }
    return true;
}

bool write_all_file(const std::string& path, const std::vector<uint8_t>& bytes, std::string* err) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Failed to open file for writing: " + path;
        return false;
    }
    if (!bytes.empty()) {
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    if (!ofs.good()) {
        if (err) *err = "I/O error while writing file: " + path;
        return false;
    }
    return true;
}

bool read_all_file(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open file for reading: " + path;
        return false;
    }
    const std::streampos sz = ifs.tellg();
    if (sz < 0) {
        if (err) *err = "Failed to determine file size: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!out.empty()) {
        ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }
    if (!ifs.good() && !ifs.eof()) {
        if (err) *err = "I/O error while reading file: " + path;
        return false;
    }
    return true;
}

} // namespace

// Internal friend bridge granting clean access to EntityPool, FieldGrid, and Simulation internals.
struct WorldPersistenceAccess {
    static std::vector<uint8_t> serialize(const Simulation& sim) {
        BinaryWriter w(65536);

        // 1. WorldConfig
        write_config(w, sim.config_);

        // 2. Simulation counters
        w.write_u64(sim.tick_);
        w.write_u64(sim.total_spawns_);
        w.write_u64(sim.total_deaths_);
        w.write_u64(sim.total_spores_launched_);
        w.write_u64(sim.total_asexual_births_);
        w.write_u64(sim.total_sexual_births_);
        w.write_u64(sim.total_abiogenesis_spawns_);
        w.write_u64(sim.total_mutations_);
        w.write_u64(sim.total_cells_grown_);
        w.write_u64(sim.total_cells_severed_);
        w.write_u32(sim.next_group_id_);
        w.write_u64(sim.total_dominance_contests_);
        w.write_u64(sim.total_pack_kills_);
        w.write_u64(sim.total_parental_feeds_);
        w.write_u64(sim.total_eggs_laid_);
        w.write_u64(sim.total_eggs_hatched_);
        w.write_u64(sim.total_eggs_eaten_);
        w.write_u64(sim.total_carcasses_spawned_);
        w.write_u64(sim.total_courtship_matings_);
        w.write_u64(sim.total_symbiotic_cleanings_);
        w.write_u64(sim.total_cultural_imitations_);

        // 3. EntityPool state (preserving exact generational handle tables & dense layout)
        const EntityPool& p = sim.pool_;
        w.write_u32(p.capacity_);
        w.write_u32(p.count_);
        w.write_u64(p.next_id_);
        w.write_u32(p.free_top_);
        for (uint32_t i = 0; i < p.count_; ++i) {
            w.write_u32(p.dense_to_slot_[i]);
        }
        for (uint32_t s = 0; s < p.capacity_; ++s) {
            w.write_u32(p.slot_generation_[s]);
        }
        for (uint32_t f = 0; f < p.free_top_; ++f) {
            w.write_u32(p.free_slots_[f]);
        }

        for (uint32_t i = 0; i < p.count_; ++i) {
            w.write_u64(p.id[i]);
            w.write_u64(p.parent_id[i]);
            w.write_u32(p.species_id[i]);
            w.write_u32(p.generation[i]);
            w.write_u32(p.age_ticks[i]);
            w.write_u32(p.spore_cooldown[i]);
            w.write_u32(p.repro_cooldown[i]);
            w.write_u8(p.flags[i]);
            w.write_u8(p.touched_rock[i]);
            w.write_u8(p.touched_entity[i]);

            w.write_f32(p.x[i]);
            w.write_f32(p.y[i]);
            w.write_f32(p.z[i]);
            w.write_f32(p.yaw[i]);
            w.write_f32(p.pitch[i]);
            w.write_f32(p.roll[i]);
            w.write_f32(p.vx[i]);
            w.write_f32(p.vy[i]);
            w.write_f32(p.vz[i]);
            w.write_f32(p.omega_yaw[i]);
            w.write_f32(p.omega_pitch[i]);
            w.write_f32(p.omega_roll[i]);
            w.write_f32(p.gait_phase[i]);
            w.write_f32(p.radius[i]);
            w.write_f32(p.mass[i]);
            w.write_f32(p.inertia[i]);
            w.write_f32(p.drag[i]);

            w.write_f32(p.energy[i]);
            w.write_f32(p.max_energy[i]);
            w.write_f32(p.hp[i]);
            w.write_f32(p.max_hp[i]);
            w.write_f32(p.biomass[i]);
            w.write_f32(p.toxin_load[i]);
            w.write_f32(p.oxygen[i]);
            w.write_f32(p.hydration[i]);
            w.write_f32(p.limb_contact_frac[i]);
            w.write_f32(p.color_r[i]);
            w.write_f32(p.color_g[i]);
            w.write_f32(p.color_b[i]);

            write_blueprint(w, p.blueprint[i]);
            write_body_state(w, p.body[i], p.blueprint[i].count);
            write_traits(w, p.traits[i]);
            write_brain(w, p.brain[i]);
            write_brain_runtime(w, p.brain_state[i], p.brain[i].synapse_count);
            write_actuators(w, p.actuators[i], (p.flags[i] & kEntityFlagManualControl) != 0U);

            w.write_u8(static_cast<uint8_t>(p.latch_type[i]));
            w.write_u32(p.latch_target[i].slot);
            w.write_u32(p.latch_target[i].generation);
            w.write_u8(p.latch_local_cell[i]);
            w.write_u8(p.latch_host_cell[i]);
            w.write_f32(p.latch_anchor_x[i]);
            w.write_f32(p.latch_anchor_y[i]);
            w.write_f32(p.latch_anchor_z[i]);

            w.write_u8(static_cast<uint8_t>(p.sex[i]));
            w.write_u32(p.group_id[i]);
            w.write_u32(p.family_id[i]);
            w.write_u8(static_cast<uint8_t>(p.social_role[i]));
            w.write_f32(p.dominance_score[i]);
            w.write_f32(p.dominance_elo[i]);
            w.write_u32(p.dominance_wins[i]);
            w.write_u32(p.dominance_cooldown[i]);
            w.write_u32(p.group_alpha[i].slot);
            w.write_u32(p.group_alpha[i].generation);
            w.write_u32(p.family_parent[i].slot);
            w.write_u32(p.family_parent[i].generation);
            w.write_u32(p.pack_target[i].slot);
            w.write_u32(p.pack_target[i].generation);
            w.write_u32(p.pack_target_timer[i]);
            w.write_f32(p.alarm_level[i]);
            w.write_u16(p.isolation_ticks[i]);
            w.write_u16(p.group_size_cached[i]);
            w.write_u8(p.social_activity_flags[i]);
            w.write_u32(p.spar_partner[i].slot);
            w.write_u32(p.spar_partner[i].generation);
            w.write_f32(p.courtship_display_score[i]);
            w.write_f32(p.courtship_song_score[i]);

            w.write_u16(p.stun_ticks[i]);
            w.write_u16(p.web_ticks[i]);
            w.write_f32(p.web_anchor_x[i]);
            w.write_f32(p.web_anchor_y[i]);
            w.write_f32(p.web_anchor_z[i]);
            w.write_u16(p.vocal_cooldown[i]);
            w.write_u16(p.launch_cooldown[i]);
            w.write_u16(p.shock_cooldown[i]);
            w.write_u32(p.carried_object_handle[i].slot);
            w.write_u32(p.carried_object_handle[i].generation);
        }

        // 4. FieldGrid 3D state
        const FieldGrid& fg = sim.fields_;
        w.write_u32(fg.width_);
        w.write_u32(fg.height_);
        w.write_u32(fg.passable_cells_);
        w.write_f32(fg.cycle_.day_phase);
        w.write_f32(fg.cycle_.season_phase);
        w.write_f32(fg.cycle_.global_sunlight);
        w.write_f32(fg.cycle_.global_temp_offset);
        w.write_f32(fg.cycle_.tide_phase);
        w.write_f32(fg.cycle_.tide_offset_z);

        w.write_u8(static_cast<uint8_t>(fg.weather_.global_kind));
        w.write_f32(fg.weather_.base_wind_vx);
        w.write_f32(fg.weather_.base_wind_vy);
        w.write_f32(fg.weather_.mean_cloud_cover);
        w.write_f32(fg.weather_.mean_precip);
        w.write_f32(fg.weather_.mean_fog);
        w.write_f32(fg.weather_.lightning_flash);
        w.write_u64(fg.weather_.last_tick);
        w.write_u64(fg.weather_.next_spawn_tick);
        w.write_u32(fg.weather_.front_serial);
        for (const WeatherFront& wf : fg.weather_.fronts) {
            w.write_u8(static_cast<uint8_t>(wf.kind));
            w.write_u8(wf.active);
            w.write_f32(wf.cx);
            w.write_f32(wf.cy);
            w.write_f32(wf.vx);
            w.write_f32(wf.vy);
            w.write_f32(wf.rx);
            w.write_f32(wf.ry);
            w.write_f32(wf.angle);
            w.write_f32(wf.peak_intensity);
            w.write_u64(wf.start_tick);
            w.write_u64(wf.duration_ticks);
        }

        w.write_bytes(fg.rock_.data(), fg.rock_.size());
        w.write_bytes(fg.biome_.data(), fg.biome_.size());
        w.write_f32_vec(fg.elevation_);
        w.write_f32_vec(fg.normal_x_);
        w.write_f32_vec(fg.normal_y_);
        w.write_f32_vec(fg.normal_z_);
        w.write_f32_vec(fg.slope_);
        w.write_f32_vec(fg.moisture_);
        w.write_f32_vec(fg.river_flux_);
        w.write_f32_vec(fg.geothermal_);
        w.write_f32_vec(fg.base_light_);
        w.write_f32_vec(fg.base_temperature_);
        w.write_f32_vec(fg.flow_vx_);
        w.write_f32_vec(fg.flow_vy_);
        w.write_f32_vec(fg.sunlight_);
        w.write_f32_vec(fg.temperature_);
        w.write_f32_vec(fg.dissolved_nutrient_);
        w.write_f32_vec(fg.plant_biomass_);
        w.write_f32_vec(fg.detritus_);
        for (uint32_t ch = 0; ch < FieldGrid::kPheromoneChannels; ++ch) {
            w.write_f32_vec(fg.pheromone_[ch]);
        }

        // 5. PhylogenyTracker state
        const PhylogenyTracker& phy = sim.phylogeny_;
        w.write_u32(phy.next_species_id());
        const auto& recs = phy.all_species();
        w.write_u32(static_cast<uint32_t>(recs.size()));
        for (const SpeciesRecord& rec : recs) {
            w.write_u32(rec.species_id);
            w.write_u32(rec.parent_species_id);
            w.write_u64(rec.founder_entity_id);
            w.write_u64(rec.founded_tick);
            w.write_u64(rec.extinct_tick);
            w.write_u32(rec.alive_count);
            w.write_u32(rec.peak_population);
            w.write_u64(rec.total_births);
            w.write_u64(rec.total_deaths);
            w.write_u32(rec.max_generation);
            write_genome(w, rec.representative);
        }

        // 6. MicroFaunaPool state
        const MicroFaunaPool& mp = sim.micro_pool_;
        w.write_u32(mp.count_);
        for (uint32_t i = 0; i < mp.count_; ++i) {
            w.write_u8(mp.guild[i]);
            w.write_f32(mp.x[i]);
            w.write_f32(mp.y[i]);
            w.write_f32(mp.z[i]);
            w.write_f32(mp.vx[i]);
            w.write_f32(mp.vy[i]);
            w.write_f32(mp.vz[i]);
            w.write_f32(mp.yaw[i]);
            w.write_f32(mp.biomass[i]);
            w.write_f32(mp.energy[i]);
            w.write_u32(mp.age_ticks[i]);
            w.write_f32(mp.phase[i]);
        }

        // 7. AcousticField state
        const AcousticField& ac = sim.acoustics_;
        w.write_u32(ac.count_);
        for (uint32_t i = 0; i < ac.count_; ++i) {
            const AcousticEvent& ev = ac.events_[i];
            w.write_f32(ev.x);
            w.write_f32(ev.y);
            w.write_f32(ev.z);
            w.write_f32(ev.intensity);
            w.write_f32(ev.radius);
            w.write_f32(ev.pitch);
            w.write_u64(ev.source_id);
            w.write_u32(ev.species_id);
            w.write_u32(ev.group_id);
            w.write_u32(ev.family_id);
            w.write_u8(static_cast<uint8_t>(ev.kind));
            w.write_u8(ev.is_underwater);
        }

        // 8. WorldEffectPool state
        const WorldEffectPool& we = sim.world_effects_;
        w.write_u32(we.count_);
        for (uint32_t i = 0; i < we.count_; ++i) {
            w.write_u8(we.kind[i]);
            w.write_u64(we.source_id[i]);
            w.write_u32(we.source_species[i]);
            w.write_u32(we.target_handle[i].slot);
            w.write_u32(we.target_handle[i].generation);
            w.write_f32(we.x[i]);
            w.write_f32(we.y[i]);
            w.write_f32(we.z[i]);
            w.write_f32(we.vx[i]);
            w.write_f32(we.vy[i]);
            w.write_f32(we.vz[i]);
            w.write_f32(we.radius[i]);
            w.write_f32(we.max_radius[i]);
            w.write_f32(we.color_r[i]);
            w.write_f32(we.color_g[i]);
            w.write_f32(we.color_b[i]);
            w.write_f32(we.payload[i]);
            w.write_u16(we.age_ticks[i]);
            w.write_u16(we.max_age_ticks[i]);
            w.write_u8(we.flags[i]);
        }

        // 9. WorldObjectPool state (preserving exact generational handles & egg genomes)
        const WorldObjectPool& wo = sim.world_objects_;
        w.write_u32(wo.capacity_);
        w.write_u32(wo.count_);
        w.write_u64(wo.next_id_);
        w.write_u32(wo.free_top_);
        for (uint32_t i = 0; i < wo.count_; ++i) {
            w.write_u32(wo.dense_to_slot_[i]);
        }
        for (uint32_t s = 0; s < wo.capacity_; ++s) {
            w.write_u32(wo.slot_generation_[s]);
        }
        for (uint32_t f = 0; f < wo.free_top_; ++f) {
            w.write_u32(wo.free_slots_[f]);
        }
        for (uint32_t i = 0; i < wo.count_; ++i) {
            w.write_u64(wo.id[i]);
            w.write_u8(wo.kind[i]);
            w.write_f32(wo.x[i]);
            w.write_f32(wo.y[i]);
            w.write_f32(wo.z[i]);
            w.write_f32(wo.vx[i]);
            w.write_f32(wo.vy[i]);
            w.write_f32(wo.vz[i]);
            w.write_f32(wo.radius[i]);
            w.write_f32(wo.biomass[i]);
            w.write_f32(wo.energy[i]);
            w.write_f32(wo.color_r[i]);
            w.write_f32(wo.color_g[i]);
            w.write_f32(wo.color_b[i]);
            w.write_u32(wo.species_id[i]);
            w.write_u32(wo.family_id[i]);
            w.write_u32(wo.group_id[i]);
            w.write_u32(wo.generation[i]);
            w.write_u64(wo.parent_id[i]);
            w.write_u32(wo.parent_handle[i].slot);
            w.write_u32(wo.parent_handle[i].generation);
            w.write_u32(wo.carrier_handle[i].slot);
            w.write_u32(wo.carrier_handle[i].generation);
            w.write_f32(wo.incubation_progress[i]);
            w.write_u32(wo.age_ticks[i]);
            w.write_u32(wo.max_age_ticks[i]);
            w.write_u8(wo.birth_kind[i]);
            w.write_u8(wo.sex[i]);
            w.write_u32(wo.mutation_events[i]);
            w.write_u8(wo.flags[i]);
            if ((wo.flags[i] & kWorldObjectFlagHasGenome) != 0U) {
                write_genome(w, wo.egg_genome[i]);
            }
        }

        return wrap_with_header(kWorldMagic, kWorldFormatVersion, w.buffer());
    }

    static std::unique_ptr<Simulation> deserialize(
        const uint8_t* bytes,
        size_t size,
        std::string* err,
        std::optional<uint32_t> thread_override
    ) {
        auto fail = [&](const std::string& msg) -> std::unique_ptr<Simulation> {
            if (err) *err = msg;
            return nullptr;
        };

        const uint8_t* payload = nullptr;
        size_t payload_size = 0;
        uint32_t version = 0;
        if (!unwrap_header(bytes, size, kWorldMagic, kWorldFormatVersion, payload, payload_size, version, err)) {
            return nullptr;
        }
        (void)version;

        BinaryReader r(payload, payload_size);

        // 1. WorldConfig
        WorldConfig cfg{};
        if (!read_config(r, cfg)) {
            return fail("Invalid or truncated WorldConfig in .ccworld");
        }
        if (thread_override.has_value()) {
            cfg.num_threads = *thread_override;
        }

        // Pre-allocation payload size guard: reject crafted small payloads claiming huge capacity/grid
        // before allocating EntityPool, scratch buffers, or FieldGrid arrays.
        const uint64_t expected_grid_cells = static_cast<uint64_t>(cfg.grid_width) * static_cast<uint64_t>(cfg.grid_height);
        const uint64_t min_slot_bytes =
            static_cast<uint64_t>(cfg.max_entities) * 8ULL +
            static_cast<uint64_t>(cfg.max_world_objects) * 8ULL; // slot_generation + (dense|free)
        const uint64_t min_grid_bytes = expected_grid_cells * 78ULL; // 1B rock + 1B biome + 19 * 4B float layers
        if (static_cast<uint64_t>(r.remaining()) < min_slot_bytes + min_grid_bytes) {
            return fail("Payload too small for declared WorldConfig capacity/grid dimensions");
        }

        auto sim = std::unique_ptr<Simulation>(new Simulation(cfg, Simulation::UninitializedTag{}));

        // 2. Simulation counters
        if (!r.read_u64(sim->tick_) ||
            !r.read_u64(sim->total_spawns_) ||
            !r.read_u64(sim->total_deaths_) ||
            !r.read_u64(sim->total_spores_launched_) ||
            !r.read_u64(sim->total_asexual_births_) ||
            !r.read_u64(sim->total_sexual_births_) ||
            !r.read_u64(sim->total_abiogenesis_spawns_) ||
            !r.read_u64(sim->total_mutations_) ||
            !r.read_u64(sim->total_cells_grown_) ||
            !r.read_u64(sim->total_cells_severed_) ||
            !r.read_u32(sim->next_group_id_) || sim->next_group_id_ == 0U ||
            !r.read_u64(sim->total_dominance_contests_) ||
            !r.read_u64(sim->total_pack_kills_) ||
            !r.read_u64(sim->total_parental_feeds_) ||
            !r.read_u64(sim->total_eggs_laid_) ||
            !r.read_u64(sim->total_eggs_hatched_) ||
            !r.read_u64(sim->total_eggs_eaten_) ||
            !r.read_u64(sim->total_carcasses_spawned_) ||
            !r.read_u64(sim->total_courtship_matings_) ||
            !r.read_u64(sim->total_symbiotic_cleanings_) ||
            !r.read_u64(sim->total_cultural_imitations_)) {
            return fail("Truncated simulation counters in .ccworld");
        }

        // 3. EntityPool state
        EntityPool& p = sim->pool_;
        uint32_t cap = 0, cnt = 0, free_top = 0;
        uint64_t next_id = 0;
        if (!r.read_u32(cap) || !r.read_u32(cnt) || !r.read_u64(next_id) || !r.read_u32(free_top)) {
            return fail("Truncated EntityPool header in .ccworld");
        }
        if (cap != cfg.max_entities || cnt > cap || free_top > cap || (cnt + free_top) != cap) {
            return fail("Corrupt EntityPool capacity/count/free_top invariants in .ccworld");
        }

        p.init(cap);
        p.count_ = cnt;
        p.next_id_ = next_id;
        p.free_top_ = free_top;

        std::vector<uint8_t> slot_seen(cap, 0U);
        std::fill(p.slot_to_dense_.begin(), p.slot_to_dense_.end(), EntityHandle::kInvalidSlot);
        std::fill(p.dense_to_slot_.begin(), p.dense_to_slot_.end(), EntityHandle::kInvalidSlot);

        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t slot = 0;
            if (!r.read_u32(slot) || slot >= cap || slot_seen[slot] != 0U) {
                return fail("Corrupt dense_to_slot table in .ccworld");
            }
            slot_seen[slot] = 1U;
            p.dense_to_slot_[i] = slot;
            p.slot_to_dense_[slot] = i;
        }
        for (uint32_t s = 0; s < cap; ++s) {
            if (!r.read_u32(p.slot_generation_[s])) {
                return fail("Truncated slot_generation table in .ccworld");
            }
        }
        for (uint32_t f = 0; f < free_top; ++f) {
            uint32_t slot = 0;
            if (!r.read_u32(slot) || slot >= cap || slot_seen[slot] != 0U) {
                return fail("Corrupt free_slots table in .ccworld");
            }
            slot_seen[slot] = 1U;
            p.free_slots_[f] = slot;
        }

        std::vector<uint64_t> seen_entity_ids;
        seen_entity_ids.reserve(cnt);

        for (uint32_t i = 0; i < cnt; ++i) {
            bool ok =
                r.read_u64(p.id[i]) && p.id[i] != 0ULL && p.id[i] < p.next_id_ &&
                r.read_u64(p.parent_id[i]) &&
                r.read_u32(p.species_id[i]) && p.species_id[i] != 0U &&
                r.read_u32(p.generation[i]) &&
                r.read_u32(p.age_ticks[i]) &&
                r.read_u32(p.spore_cooldown[i]) &&
                r.read_u32(p.repro_cooldown[i]) &&
                r.read_u8(p.flags[i]) &&
                (p.flags[i] & kEntityFlagAlive) != 0U &&
                (p.flags[i] & kEntityFlagPendingDeath) == 0U &&
                (p.flags[i] & ~0x1FU) == 0U &&
                r.read_u8(p.touched_rock[i]) && p.touched_rock[i] <= 1U &&
                r.read_u8(p.touched_entity[i]) && p.touched_entity[i] <= 1U &&
                r.read_finite_f32(p.x[i]) && p.x[i] >= 0.0f && p.x[i] <= cfg.world_width &&
                r.read_finite_f32(p.y[i]) && p.y[i] >= 0.0f && p.y[i] <= cfg.world_height &&
                r.read_finite_f32(p.z[i]) && std::abs(p.z[i]) <= 1e6f &&
                r.read_finite_f32(p.yaw[i]) &&
                r.read_finite_f32(p.pitch[i]) && std::abs(p.pitch[i]) <= 1.55f &&
                r.read_finite_f32(p.roll[i]) &&
                r.read_finite_f32(p.vx[i]) &&
                r.read_finite_f32(p.vy[i]) &&
                r.read_finite_f32(p.vz[i]) &&
                r.read_finite_f32(p.omega_yaw[i]) &&
                r.read_finite_f32(p.omega_pitch[i]) &&
                r.read_finite_f32(p.omega_roll[i]) &&
                r.read_finite_f32(p.gait_phase[i]) &&
                r.read_finite_f32(p.radius[i]) && p.radius[i] > 0.0f &&
                r.read_finite_f32(p.mass[i]) && p.mass[i] > 0.0f &&
                r.read_finite_f32(p.inertia[i]) && p.inertia[i] > 0.0f &&
                r.read_finite_f32(p.drag[i]) && p.drag[i] >= 0.0f &&
                r.read_finite_f32(p.energy[i]) && p.energy[i] >= 0.0f &&
                r.read_finite_f32(p.max_energy[i]) && p.max_energy[i] > 0.0f &&
                r.read_finite_f32(p.hp[i]) && p.hp[i] >= 0.0f &&
                r.read_finite_f32(p.max_hp[i]) && p.max_hp[i] > 0.0f &&
                r.read_finite_f32(p.biomass[i]) && p.biomass[i] >= 0.0f &&
                r.read_finite_f32(p.toxin_load[i]) && p.toxin_load[i] >= 0.0f &&
                r.read_finite_f32(p.oxygen[i]) && p.oxygen[i] >= 0.0f && p.oxygen[i] <= 1.0f &&
                r.read_finite_f32(p.hydration[i]) && p.hydration[i] >= 0.0f && p.hydration[i] <= 1.0f &&
                r.read_finite_f32(p.limb_contact_frac[i]) && p.limb_contact_frac[i] >= 0.0f && p.limb_contact_frac[i] <= 1.0f &&
                r.read_finite_f32(p.color_r[i]) &&
                r.read_finite_f32(p.color_g[i]) &&
                r.read_finite_f32(p.color_b[i]);
            if (!ok) {
                return fail("Truncated or invalid entity scalar state in .ccworld");
            }
            seen_entity_ids.push_back(p.id[i]);
            p.inv_mass[i] = 1.0f / p.mass[i];
            p.inv_inertia[i] = 1.0f / p.inertia[i];

            if (!read_blueprint(r, p.blueprint[i]) ||
                !read_body_state(r, p.body[i], p.blueprint[i].count) ||
                !read_traits(r, p.traits[i]) ||
                !read_brain(r, p.brain[i])) {
                return fail("Truncated or invalid entity morphology/genome in .ccworld");
            }
            if (!validate_entity_blueprint(p.blueprint[i])) {
                return fail("Corrupt entity blueprint (Core, duplicates, or connectivity) in .ccworld");
            }
            if (!validate_entity_traits(p.traits[i])) {
                return fail("Out-of-range entity physiology traits in .ccworld");
            }
            if ((p.body[i].grown_mask & 1U) == 0U ||
                (p.blueprint[i].count < 32U && (p.body[i].grown_mask >> p.blueprint[i].count) != 0U) ||
                static_cast<uint32_t>(std::popcount(p.body[i].grown_mask)) != static_cast<uint32_t>(p.body[i].grown_count)) {
                return fail("Corrupt entity grown_mask/grown_count invariants in .ccworld");
            }
            std::array<uint8_t, kOrganTypeCount> expected_counts{};
            for (uint32_t k = 0; k < p.blueprint[i].count; ++k) {
                if (p.body[i].is_segment_grown(k)) {
                    ++expected_counts[static_cast<uint8_t>(p.blueprint[i].segments[k].type)];
                }
            }
            if (p.body[i].type_counts != expected_counts) {
                return fail("Corrupt entity body type_counts mismatch in .ccworld");
            }
            // Re-evaluate deterministic rest-pose local geometry & segment_side while preserving
            // all serialized physical scalars, 3D inertia, and per-segment HP (including custom 1-segment max_hp).
            const Vec3 saved_com = p.body[i].com;
            const float saved_total_drag = p.body[i].total_drag;
            const float saved_mass = p.body[i].total_mass;
            const Vec3 saved_inertia_diag = p.body[i].inertia_diag;
            const float saved_inertia = p.body[i].total_inertia;
            const float saved_fin_area = p.body[i].total_fin_area;
            const float saved_wing_area = p.body[i].total_wing_area;
            const float saved_max_e = p.body[i].total_max_energy;
            const float saved_max_hp = p.body[i].total_max_hp;
            const float saved_hp = p.body[i].total_hp;
            const float saved_upkeep = p.body[i].total_upkeep;
            const float saved_bound = p.body[i].bounding_radius;
            const float saved_bio = p.body[i].living_biomass;
            const float saved_max_bio = p.body[i].max_biomass;
            const auto saved_seg_hp = p.body[i].segment_hp;
            (void)recompute_body_physics(p.body[i], p.blueprint[i], cfg.linear_drag);
            p.body[i].com = saved_com;
            p.body[i].total_drag = saved_total_drag;
            p.body[i].total_mass = saved_mass;
            p.body[i].inertia_diag = saved_inertia_diag;
            p.body[i].total_inertia = saved_inertia;
            p.body[i].total_fin_area = saved_fin_area;
            p.body[i].total_wing_area = saved_wing_area;
            p.body[i].total_max_energy = saved_max_e;
            p.body[i].total_max_hp = saved_max_hp;
            p.body[i].total_hp = saved_hp;
            p.body[i].total_upkeep = saved_upkeep;
            p.body[i].bounding_radius = saved_bound;
            p.body[i].living_biomass = saved_bio;
            p.body[i].max_biomass = saved_max_bio;
            for (uint32_t k = 0; k < p.blueprint[i].count; ++k) {
                if (p.body[i].is_segment_grown(k)) {
                    p.body[i].segment_hp[k] = saved_seg_hp[k];
                }
            }
            p.inv_inertia_3d[i] = {
                1.0f / std::max(p.body[i].inertia_diag.x, 1e-4f),
                1.0f / std::max(p.body[i].inertia_diag.y, 1e-4f),
                1.0f / std::max(p.body[i].inertia_diag.z, 1e-4f)
            };
            if (!read_brain_runtime(r, p.brain_state[i], p.brain[i].synapse_count)) {
                return fail("Invalid brain runtime state in .ccworld");
            }
            if (!read_actuators(r, p.actuators[i])) {
                return fail("Invalid actuator state in .ccworld");
            }

            uint8_t lt_raw = 0;
            if (!r.read_u8(lt_raw) || lt_raw > 3U ||
                !r.read_u32(p.latch_target[i].slot) ||
                !r.read_u32(p.latch_target[i].generation) ||
                !r.read_u8(p.latch_local_cell[i]) || p.latch_local_cell[i] >= kMaxBodySegments ||
                !r.read_u8(p.latch_host_cell[i]) || p.latch_host_cell[i] >= kMaxBodySegments ||
                !r.read_finite_f32(p.latch_anchor_x[i]) ||
                !r.read_finite_f32(p.latch_anchor_y[i]) ||
                !r.read_finite_f32(p.latch_anchor_z[i])) {
                return fail("Invalid latch state in .ccworld");
            }
            p.latch_type[i] = static_cast<LatchType>(lt_raw);
            if (p.latch_type[i] != LatchType::None) {
                if (p.latch_local_cell[i] >= p.blueprint[i].count ||
                    !p.body[i].is_segment_grown(p.latch_local_cell[i]) ||
                    p.blueprint[i].segments[p.latch_local_cell[i]].type != OrganType::Grip) {
                    return fail("Invalid active latch_local_cell in .ccworld");
                }
            }

            uint8_t sex_raw = 0;
            uint8_t role_raw = 0;
            if (!r.read_u8(sex_raw) || sex_raw >= static_cast<uint8_t>(BiologicalSex::Count) ||
                !r.read_u32(p.group_id[i]) ||
                !r.read_u32(p.family_id[i]) ||
                !r.read_u8(role_raw) || role_raw >= static_cast<uint8_t>(SocialRole::Count) ||
                !r.read_finite_f32(p.dominance_score[i]) || p.dominance_score[i] < 0.0f ||
                !r.read_finite_f32(p.dominance_elo[i]) ||
                !r.read_u32(p.dominance_wins[i]) ||
                !r.read_u32(p.dominance_cooldown[i]) ||
                !r.read_u32(p.group_alpha[i].slot) ||
                !r.read_u32(p.group_alpha[i].generation) ||
                !r.read_u32(p.family_parent[i].slot) ||
                !r.read_u32(p.family_parent[i].generation) ||
                !r.read_u32(p.pack_target[i].slot) ||
                !r.read_u32(p.pack_target[i].generation) ||
                !r.read_u32(p.pack_target_timer[i]) ||
                !r.read_finite_f32(p.alarm_level[i]) || p.alarm_level[i] < 0.0f || p.alarm_level[i] > 1.0f ||
                !r.read_u16(p.isolation_ticks[i]) ||
                !r.read_u16(p.group_size_cached[i]) ||
                !r.read_u8(p.social_activity_flags[i]) ||
                !r.read_u32(p.spar_partner[i].slot) ||
                !r.read_u32(p.spar_partner[i].generation) ||
                !r.read_finite_f32(p.courtship_display_score[i]) ||
                p.courtship_display_score[i] < 0.0f || p.courtship_display_score[i] > 1.0f ||
                !r.read_finite_f32(p.courtship_song_score[i]) ||
                p.courtship_song_score[i] < 0.0f || p.courtship_song_score[i] > 1.0f) {
                return fail("Invalid entity social state in .ccworld");
            }
            if (!r.read_u16(p.stun_ticks[i]) ||
                !r.read_u16(p.web_ticks[i]) ||
                !r.read_finite_f32(p.web_anchor_x[i]) ||
                !r.read_finite_f32(p.web_anchor_y[i]) ||
                !r.read_finite_f32(p.web_anchor_z[i]) ||
                !r.read_u16(p.vocal_cooldown[i]) ||
                !r.read_u16(p.launch_cooldown[i]) ||
                !r.read_u16(p.shock_cooldown[i]) ||
                !r.read_u32(p.carried_object_handle[i].slot) ||
                !r.read_u32(p.carried_object_handle[i].generation)) {
                return fail("Invalid entity effect status/cooldown state in .ccworld");
            }
            p.sex[i] = static_cast<BiologicalSex>(sex_raw);
            p.social_role[i] = static_cast<SocialRole>(role_raw);
        }

        // Reject duplicate entity IDs and validate active Host latch target cell indices.
        std::sort(seen_entity_ids.begin(), seen_entity_ids.end());
        for (size_t i = 1; i < seen_entity_ids.size(); ++i) {
            if (seen_entity_ids[i] == seen_entity_ids[i - 1]) {
                return fail("Duplicate entity ID in .ccworld");
            }
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            if (p.latch_type[i] == LatchType::Host) {
                const uint32_t h = p.resolve_dense(p.latch_target[i]);
                if (h != EntityHandle::kInvalidSlot && p.latch_host_cell[i] >= p.blueprint[h].count) {
                    return fail("Out-of-bounds latch_host_cell for living host in .ccworld");
                }
            }
        }

        // 4. FieldGrid state
        FieldGrid& fg = sim->fields_;
        uint32_t gw = 0, gh = 0, passable = 0;
        if (!r.read_u32(gw) || !r.read_u32(gh) || !r.read_u32(passable)) {
            return fail("Truncated FieldGrid header in .ccworld");
        }
        if (gw != cfg.grid_width || gh != cfg.grid_height) {
            return fail("FieldGrid dimensions mismatch WorldConfig in .ccworld");
        }
        const size_t ncells = static_cast<size_t>(gw) * static_cast<size_t>(gh);
        if (passable > ncells) {
            return fail("Invalid FieldGrid passable_cells count in .ccworld");
        }

        fg.config_ = cfg;
        fg.width_ = gw;
        fg.height_ = gh;
        fg.cell_w_ = cfg.world_width / static_cast<float>(gw);
        fg.cell_h_ = cfg.world_height / static_cast<float>(gh);
        // Must match FieldGrid::init() bit-for-bit (including non-power-of-two grid dimensions).
        fg.inv_cell_w_ = static_cast<float>(gw) / cfg.world_width;
        fg.inv_cell_h_ = static_cast<float>(gh) / cfg.world_height;
        fg.passable_cells_ = passable;

        if (!r.read_finite_f32(fg.cycle_.day_phase) ||
            !r.read_finite_f32(fg.cycle_.season_phase) ||
            !r.read_finite_f32(fg.cycle_.global_sunlight) ||
            !r.read_finite_f32(fg.cycle_.global_temp_offset) ||
            !r.read_finite_f32(fg.cycle_.tide_phase) || fg.cycle_.tide_phase < 0.0f || fg.cycle_.tide_phase > 1.0f ||
            !r.read_finite_f32(fg.cycle_.tide_offset_z)) {
            return fail("Invalid FieldGrid cycle state in .ccworld");
        }

        uint8_t wk_raw = 0;
        if (!r.read_u8(wk_raw) || wk_raw > static_cast<uint8_t>(WeatherKind::SnowStorm) ||
            !r.read_finite_f32(fg.weather_.base_wind_vx) ||
            !r.read_finite_f32(fg.weather_.base_wind_vy) ||
            !r.read_finite_f32(fg.weather_.mean_cloud_cover) ||
            !r.read_finite_f32(fg.weather_.mean_precip) ||
            !r.read_finite_f32(fg.weather_.mean_fog) ||
            !r.read_finite_f32(fg.weather_.lightning_flash) ||
            !r.read_u64(fg.weather_.last_tick) ||
            !r.read_u64(fg.weather_.next_spawn_tick) ||
            !r.read_u32(fg.weather_.front_serial)) {
            return fail("Invalid FieldGrid weather state in .ccworld");
        }
        fg.weather_.global_kind = static_cast<WeatherKind>(wk_raw);
        for (WeatherFront& wf : fg.weather_.fronts) {
            uint8_t fkind_raw = 0;
            if (!r.read_u8(fkind_raw) || fkind_raw > static_cast<uint8_t>(WeatherKind::SnowStorm) ||
                !r.read_u8(wf.active) || wf.active > 1U ||
                !r.read_finite_f32(wf.cx) ||
                !r.read_finite_f32(wf.cy) ||
                !r.read_finite_f32(wf.vx) ||
                !r.read_finite_f32(wf.vy) ||
                !r.read_finite_f32(wf.rx) || wf.rx <= 0.0f ||
                !r.read_finite_f32(wf.ry) || wf.ry <= 0.0f ||
                !r.read_finite_f32(wf.angle) ||
                !r.read_finite_f32(wf.peak_intensity) || wf.peak_intensity < 0.0f || wf.peak_intensity > 1.001f ||
                !r.read_u64(wf.start_tick) ||
                !r.read_u64(wf.duration_ticks) || wf.duration_ticks == 0ULL) {
                return fail("Invalid FieldGrid weather front in .ccworld");
            }
            wf.kind = static_cast<WeatherKind>(fkind_raw);
        }

        fg.rock_.resize(ncells);
        if (!r.read_bytes(fg.rock_.data(), ncells)) {
            return fail("Truncated FieldGrid rock mask in .ccworld");
        }
        uint32_t actual_passable = 0U;
        for (uint8_t& rk : fg.rock_) {
            if (rk > 1U) {
                return fail("Invalid FieldGrid rock mask byte in .ccworld");
            }
            if (rk == 0U) {
                ++actual_passable;
            }
        }
        if (actual_passable != passable) {
            return fail("FieldGrid passable_cells count mismatch with rock mask in .ccworld");
        }

        fg.biome_.resize(ncells);
        if (!r.read_bytes(fg.biome_.data(), ncells)) {
            return fail("Truncated FieldGrid biome layer in .ccworld");
        }
        for (uint8_t bm : fg.biome_) {
            if (bm > static_cast<uint8_t>(BiomeType::Volcanic)) {
                return fail("Invalid FieldGrid biome ID in .ccworld");
            }
        }

        if (!r.read_finite_f32_vec(fg.elevation_, ncells) ||
            !r.read_finite_f32_vec(fg.normal_x_, ncells) ||
            !r.read_finite_f32_vec(fg.normal_y_, ncells) ||
            !r.read_finite_f32_vec(fg.normal_z_, ncells) ||
            !r.read_finite_f32_vec(fg.slope_, ncells, true) ||
            !r.read_finite_f32_vec(fg.moisture_, ncells, true) ||
            !r.read_finite_f32_vec(fg.river_flux_, ncells, true) ||
            !r.read_finite_f32_vec(fg.geothermal_, ncells, true) ||
            !r.read_finite_f32_vec(fg.base_light_, ncells, true) ||
            !r.read_finite_f32_vec(fg.base_temperature_, ncells) ||
            !r.read_finite_f32_vec(fg.flow_vx_, ncells) ||
            !r.read_finite_f32_vec(fg.flow_vy_, ncells) ||
            !r.read_finite_f32_vec(fg.sunlight_, ncells, true) ||
            !r.read_finite_f32_vec(fg.temperature_, ncells) ||
            !r.read_finite_f32_vec(fg.dissolved_nutrient_, ncells, true) ||
            !r.read_finite_f32_vec(fg.plant_biomass_, ncells, true) ||
            !r.read_finite_f32_vec(fg.detritus_, ncells, true)) {
            return fail("Truncated or invalid FieldGrid layer in .ccworld");
        }
        for (size_t idx = 0; idx < ncells; ++idx) {
            if (fg.slope_[idx] > 1.001f || fg.moisture_[idx] > 1.001f || fg.river_flux_[idx] > 1.001f) {
                return fail("Out-of-range FieldGrid slope/moisture/river_flux value in .ccworld");
            }
        }
        fg.nutrient_back_.assign(ncells, 0.0f);
        fg.detritus_back_.assign(ncells, 0.0f);

        for (uint32_t ch = 0; ch < FieldGrid::kPheromoneChannels; ++ch) {
            if (!r.read_finite_f32_vec(fg.pheromone_[ch], ncells, true)) {
                return fail("Truncated or invalid pheromone layer in .ccworld");
            }
            fg.pheromone_back_[ch].assign(ncells, 0.0f);
        }
        fg.mark_all_pheromone_tiles_active();

        p.rebuild_derived_caches();

        // Reconstruct deterministic CoM-local 3D segment poses for every entity immediately on load
        // (matching Simulation::sync_entity_poses bit-for-bit).
        for (uint32_t i = 0; i < cnt; ++i) {
            sim->sync_entity_poses(i);
        }

        // 5. PhylogenyTracker state
        uint32_t next_sid = 1U;
        uint32_t num_species = 0U;
        if (!r.read_u32(next_sid) || next_sid == 0U ||
            !r.read_u32(num_species) || num_species > kMaxSerializedSpecies) {
            return fail("Invalid PhylogenyTracker header in .ccworld");
        }
        // Minimum serialized size per SpeciesRecord is >= 100 bytes (guard against OOM reserve).
        if (static_cast<uint64_t>(num_species) > static_cast<uint64_t>(r.remaining()) / 100ULL) {
            return fail("Payload too small for declared PhylogenyTracker species count");
        }
        std::vector<SpeciesRecord> recs;
        recs.reserve(num_species);
        std::vector<uint32_t> seen_species_ids;
        seen_species_ids.reserve(num_species);
        for (uint32_t s = 0; s < num_species; ++s) {
            SpeciesRecord rec{};
            if (!r.read_u32(rec.species_id) || rec.species_id == 0U || rec.species_id >= next_sid ||
                !r.read_u32(rec.parent_species_id) ||
                !r.read_u64(rec.founder_entity_id) ||
                !r.read_u64(rec.founded_tick) ||
                !r.read_u64(rec.extinct_tick) ||
                !r.read_u32(rec.alive_count) ||
                !r.read_u32(rec.peak_population) || rec.alive_count > rec.peak_population ||
                !r.read_u64(rec.total_births) ||
                !r.read_u64(rec.total_deaths) ||
                !r.read_u32(rec.max_generation) ||
                !read_genome(r, rec.representative)) {
                return fail("Truncated or invalid SpeciesRecord in .ccworld");
            }
            seen_species_ids.push_back(rec.species_id);
            recs.push_back(std::move(rec));
        }
        std::sort(seen_species_ids.begin(), seen_species_ids.end());
        for (size_t s = 1; s < seen_species_ids.size(); ++s) {
            if (seen_species_ids[s] == seen_species_ids[s - 1]) {
                return fail("Duplicate species_id in PhylogenyTracker in .ccworld");
            }
        }
        sim->phylogeny_.restore(next_sid, std::move(recs));
        for (uint32_t i = 0; i < cnt; ++i) {
            if (sim->phylogeny_.find_species(p.species_id[i]) == nullptr) {
                return fail("Entity references unregistered species_id in .ccworld");
            }
        }

        // 6. MicroFaunaPool state
        MicroFaunaPool& mp = sim->micro_pool_;
        uint32_t micro_cnt = 0U;
        if (!r.read_u32(micro_cnt) || micro_cnt > mp.capacity_) {
            return fail("Invalid MicroFaunaPool count in .ccworld");
        }
        if (static_cast<uint64_t>(micro_cnt) * 45ULL > static_cast<uint64_t>(r.remaining())) {
            return fail("Truncated MicroFaunaPool payload in .ccworld");
        }
        mp.count_ = micro_cnt;
        for (uint32_t i = 0; i < micro_cnt; ++i) {
            if (!r.read_u8(mp.guild[i]) || mp.guild[i] >= kMicroGuildCount ||
                !r.read_finite_f32(mp.x[i]) || mp.x[i] < 0.0f || mp.x[i] > cfg.world_width ||
                !r.read_finite_f32(mp.y[i]) || mp.y[i] < 0.0f || mp.y[i] > cfg.world_height ||
                !r.read_finite_f32(mp.z[i]) || std::abs(mp.z[i]) > 1e6f ||
                !r.read_finite_f32(mp.vx[i]) ||
                !r.read_finite_f32(mp.vy[i]) ||
                !r.read_finite_f32(mp.vz[i]) ||
                !r.read_finite_f32(mp.yaw[i]) ||
                !r.read_finite_f32(mp.biomass[i]) || mp.biomass[i] < 0.0f ||
                !r.read_finite_f32(mp.energy[i]) || mp.energy[i] < 0.0f ||
                !r.read_u32(mp.age_ticks[i]) ||
                !r.read_finite_f32(mp.phase[i])) {
                return fail("Invalid MicroFaunaPool entry in .ccworld");
            }
            mp.eaten_flag[i] = 0U;
        }
        mp.rebuild_spatial_grid(cfg);

        // 7. AcousticField state
        AcousticField& ac = sim->acoustics_;
        ac.clear();
        uint32_t ac_cnt = 0U;
        if (!r.read_u32(ac_cnt) || ac_cnt > ac.capacity_) {
            return fail("Invalid AcousticField count in .ccworld");
        }
        if (static_cast<uint64_t>(ac_cnt) * 46ULL > static_cast<uint64_t>(r.remaining())) {
            return fail("Truncated AcousticField payload in .ccworld");
        }
        for (uint32_t i = 0; i < ac_cnt; ++i) {
            AcousticEvent ev{};
            uint8_t kind_raw = 0U;
            if (!r.read_finite_f32(ev.x) ||
                !r.read_finite_f32(ev.y) ||
                !r.read_finite_f32(ev.z) ||
                !r.read_finite_f32(ev.intensity) || ev.intensity < 0.0f || ev.intensity > 1.5f ||
                !r.read_finite_f32(ev.radius) || ev.radius < 0.0f || ev.radius > 2000.0f ||
                !r.read_finite_f32(ev.pitch) || ev.pitch < 0.0f || ev.pitch > 1.0f ||
                !r.read_u64(ev.source_id) ||
                !r.read_u32(ev.species_id) ||
                !r.read_u32(ev.group_id) ||
                !r.read_u32(ev.family_id) ||
                !r.read_u8(kind_raw) || kind_raw >= static_cast<uint8_t>(SoundKind::Count) ||
                !r.read_u8(ev.is_underwater) || ev.is_underwater > 1U) {
                return fail("Invalid AcousticEvent in .ccworld");
            }
            ev.kind = static_cast<SoundKind>(kind_raw);
            ac.events_[ac.count_++] = ev;
        }
        ac.rebuild_spatial_grid(cfg);

        // 8. WorldEffectPool state
        WorldEffectPool& we = sim->world_effects_;
        we.clear();
        uint32_t we_cnt = 0U;
        if (!r.read_u32(we_cnt) || we_cnt > we.capacity_) {
            return fail("Invalid WorldEffectPool count in .ccworld");
        }
        if (static_cast<uint64_t>(we_cnt) * 74ULL > static_cast<uint64_t>(r.remaining())) {
            return fail("Truncated WorldEffectPool payload in .ccworld");
        }
        we.count_ = we_cnt;
        for (uint32_t i = 0; i < we_cnt; ++i) {
            if (!r.read_u8(we.kind[i]) || we.kind[i] >= kWorldEffectKindCount ||
                !r.read_u64(we.source_id[i]) ||
                !r.read_u32(we.source_species[i]) ||
                !r.read_u32(we.target_handle[i].slot) ||
                !r.read_u32(we.target_handle[i].generation) ||
                !r.read_finite_f32(we.x[i]) ||
                !r.read_finite_f32(we.y[i]) ||
                !r.read_finite_f32(we.z[i]) ||
                !r.read_finite_f32(we.vx[i]) ||
                !r.read_finite_f32(we.vy[i]) ||
                !r.read_finite_f32(we.vz[i]) ||
                !r.read_finite_f32(we.radius[i]) || we.radius[i] <= 0.0f || we.radius[i] > 512.0f ||
                !r.read_finite_f32(we.max_radius[i]) || we.max_radius[i] <= 0.0f || we.max_radius[i] > 512.0f ||
                !r.read_finite_f32(we.color_r[i]) || we.color_r[i] < 0.0f || we.color_r[i] > 1.0f ||
                !r.read_finite_f32(we.color_g[i]) || we.color_g[i] < 0.0f || we.color_g[i] > 1.0f ||
                !r.read_finite_f32(we.color_b[i]) || we.color_b[i] < 0.0f || we.color_b[i] > 1.0f ||
                !r.read_finite_f32(we.payload[i]) ||
                !r.read_u16(we.age_ticks[i]) ||
                !r.read_u16(we.max_age_ticks[i]) || we.max_age_ticks[i] == 0U ||
                !r.read_u8(we.flags[i])) {
                return fail("Invalid WorldEffect entry in .ccworld");
            }
        }
        we.rebuild_ink_index();

        // 9. WorldObjectPool state
        WorldObjectPool& wo = sim->world_objects_;
        uint32_t wo_cap = 0U, wo_cnt = 0U, wo_free_top = 0U;
        uint64_t wo_next_id = 1ULL;
        if (!r.read_u32(wo_cap) || !r.read_u32(wo_cnt) || !r.read_u64(wo_next_id) || !r.read_u32(wo_free_top)) {
            return fail("Truncated WorldObjectPool header in .ccworld");
        }
        if (wo_cap != cfg.max_world_objects || wo_cnt > wo_cap || wo_free_top > wo_cap ||
            (wo_cnt + wo_free_top) != wo_cap) {
            return fail("Corrupt WorldObjectPool capacity/count/free_top invariants in .ccworld");
        }
        wo.init(cfg);
        wo.count_ = wo_cnt;
        wo.next_id_ = wo_next_id;
        wo.free_top_ = wo_free_top;

        std::vector<uint8_t> wo_slot_seen(wo_cap, 0U);
        std::fill(wo.slot_to_dense_.begin(), wo.slot_to_dense_.end(), WorldObjectHandle::kInvalidSlot);
        std::fill(wo.dense_to_slot_.begin(), wo.dense_to_slot_.end(), WorldObjectHandle::kInvalidSlot);
        for (uint32_t i = 0; i < wo_cnt; ++i) {
            uint32_t slot = 0U;
            if (!r.read_u32(slot) || slot >= wo_cap || wo_slot_seen[slot] != 0U) {
                return fail("Corrupt WorldObjectPool dense_to_slot table in .ccworld");
            }
            wo_slot_seen[slot] = 1U;
            wo.dense_to_slot_[i] = slot;
            wo.slot_to_dense_[slot] = i;
        }
        for (uint32_t s = 0; s < wo_cap; ++s) {
            if (!r.read_u32(wo.slot_generation_[s]) || wo.slot_generation_[s] == 0U) {
                return fail("Corrupt WorldObjectPool slot_generation table in .ccworld");
            }
        }
        for (uint32_t f = 0; f < wo_free_top; ++f) {
            uint32_t slot = 0U;
            if (!r.read_u32(slot) || slot >= wo_cap || wo_slot_seen[slot] != 0U) {
                return fail("Corrupt WorldObjectPool free_slots table in .ccworld");
            }
            wo_slot_seen[slot] = 1U;
            wo.free_slots_[f] = slot;
        }
        std::vector<uint64_t> seen_wo_ids;
        seen_wo_ids.reserve(wo_cnt);
        for (uint32_t i = 0; i < wo_cnt; ++i) {
            if (!r.read_u64(wo.id[i]) || wo.id[i] == 0ULL || wo.id[i] >= wo.next_id_ ||
                !r.read_u8(wo.kind[i]) || wo.kind[i] >= kObjectKindCount ||
                !r.read_finite_f32(wo.x[i]) || wo.x[i] < 0.0f || wo.x[i] > cfg.world_width ||
                !r.read_finite_f32(wo.y[i]) || wo.y[i] < 0.0f || wo.y[i] > cfg.world_height ||
                !r.read_finite_f32(wo.z[i]) || std::abs(wo.z[i]) > 1e6f ||
                !r.read_finite_f32(wo.vx[i]) ||
                !r.read_finite_f32(wo.vy[i]) ||
                !r.read_finite_f32(wo.vz[i]) ||
                !r.read_finite_f32(wo.radius[i]) || wo.radius[i] <= 0.0f || wo.radius[i] > 64.0f ||
                !r.read_finite_f32(wo.biomass[i]) || wo.biomass[i] < 0.0f ||
                !r.read_finite_f32(wo.energy[i]) || wo.energy[i] < 0.0f ||
                !r.read_finite_f32(wo.color_r[i]) || wo.color_r[i] < 0.0f || wo.color_r[i] > 1.0f ||
                !r.read_finite_f32(wo.color_g[i]) || wo.color_g[i] < 0.0f || wo.color_g[i] > 1.0f ||
                !r.read_finite_f32(wo.color_b[i]) || wo.color_b[i] < 0.0f || wo.color_b[i] > 1.0f ||
                !r.read_u32(wo.species_id[i]) ||
                !r.read_u32(wo.family_id[i]) ||
                !r.read_u32(wo.group_id[i]) ||
                !r.read_u32(wo.generation[i]) ||
                !r.read_u64(wo.parent_id[i]) ||
                !r.read_u32(wo.parent_handle[i].slot) ||
                !r.read_u32(wo.parent_handle[i].generation) ||
                !r.read_u32(wo.carrier_handle[i].slot) ||
                !r.read_u32(wo.carrier_handle[i].generation) ||
                !r.read_finite_f32(wo.incubation_progress[i]) || wo.incubation_progress[i] < 0.0f ||
                !r.read_u32(wo.age_ticks[i]) ||
                !r.read_u32(wo.max_age_ticks[i]) || wo.max_age_ticks[i] == 0U ||
                !r.read_u8(wo.birth_kind[i]) || wo.birth_kind[i] > 2U ||
                !r.read_u8(wo.sex[i]) || wo.sex[i] >= static_cast<uint8_t>(BiologicalSex::Count) ||
                !r.read_u32(wo.mutation_events[i]) ||
                !r.read_u8(wo.flags[i]) || (wo.flags[i] & ~0x0FU) != 0U) {
                return fail("Invalid WorldObject entry in .ccworld");
            }
            seen_wo_ids.push_back(wo.id[i]);
            if (static_cast<ObjectKind>(wo.kind[i]) == ObjectKind::Egg &&
                (wo.flags[i] & kWorldObjectFlagHasGenome) == 0U) {
                return fail("Egg WorldObject missing genome flag in .ccworld");
            }
            if ((wo.flags[i] & kWorldObjectFlagHasGenome) != 0U) {
                if (!read_genome(r, wo.egg_genome[i])) {
                    return fail("Invalid Egg Genome in WorldObjectPool in .ccworld");
                }
            }
        }
        std::sort(seen_wo_ids.begin(), seen_wo_ids.end());
        for (size_t i = 1; i < seen_wo_ids.size(); ++i) {
            if (seen_wo_ids[i] == seen_wo_ids[i - 1]) {
                return fail("Duplicate WorldObject ID in .ccworld");
            }
        }
        // Cross-validate EntityPool <-> WorldObjectPool CarryObject handle bijections.
        for (uint32_t i = 0; i < cnt; ++i) {
            if (p.latch_type[i] == LatchType::CarryObject) {
                const uint32_t od = wo.resolve_dense(p.carried_object_handle[i]);
                if (p.latch_local_cell[i] >= p.blueprint[i].count ||
                    od == WorldObjectHandle::kInvalidSlot ||
                    (wo.flags[od] & kWorldObjectFlagCarried) == 0U ||
                    wo.carrier_handle[od] != p.handle_at(i)) {
                    return fail("Inconsistent CarryObject link on entity in .ccworld");
                }
            } else if (p.carried_object_handle[i].is_valid()) {
                return fail("Dangling carried_object_handle on non-carrying entity in .ccworld");
            }
        }
        for (uint32_t o = 0; o < wo_cnt; ++o) {
            if ((wo.flags[o] & kWorldObjectFlagCarried) != 0U) {
                const uint32_t cd = p.resolve_dense(wo.carrier_handle[o]);
                if (cd == EntityHandle::kInvalidSlot ||
                    p.latch_type[cd] != LatchType::CarryObject ||
                    p.carried_object_handle[cd] != wo.handle_at(o)) {
                    return fail("Inconsistent carried WorldObject carrier_handle in .ccworld");
                }
            } else if (wo.carrier_handle[o].is_valid()) {
                return fail("Dangling carrier_handle on uncarried WorldObject in .ccworld");
            }
        }
        wo.rebuild_spatial_grid(cfg);

        if (r.remaining() != 0U) {
            return fail("Unexpected trailing bytes in .ccworld payload");
        }

        // Rebuild spatial hash index for immediate inspection or stepping.
        sim->spatial_hash_.rebuild(p.x.data(), p.y.data(), p.radius.data(), p.count());
        return sim;
    }
};

// ============================================================================
// Public .ccgenome & .ccworld API
// ============================================================================

std::vector<uint8_t> serialize_genome(const GenomeFileData& data) {
    Genome clean = data.genome;
    sanitize_genome(clean);

    BinaryWriter w(512);
    w.write_u32(data.species_id);
    w.write_u32(data.generation);
    const uint32_t name_len = static_cast<uint32_t>(
        std::min<size_t>(data.name.size(), kMaxSerializedNameBytes)
    );
    w.write_u32(name_len);
    if (name_len > 0U) {
        w.write_bytes(reinterpret_cast<const uint8_t*>(data.name.data()), name_len);
    }
    write_genome(w, clean);
    return wrap_with_header(kGenomeMagic, kGenomeFormatVersion, w.buffer());
}

bool deserialize_genome(
    const uint8_t* bytes,
    size_t size,
    GenomeFileData& out,
    std::string* err
) {
    const uint8_t* payload = nullptr;
    size_t payload_size = 0;
    uint32_t version = 0;
    if (!unwrap_header(bytes, size, kGenomeMagic, kGenomeFormatVersion, payload, payload_size, version, err)) {
        return false;
    }
    (void)version;

    BinaryReader r(payload, payload_size);
    GenomeFileData tmp{};
    uint32_t name_len = 0;
    if (!r.read_u32(tmp.species_id) || !r.read_u32(tmp.generation) || !r.read_u32(name_len)) {
        if (err) *err = "Truncated .ccgenome metadata";
        return false;
    }
    if (name_len > kMaxSerializedNameBytes || r.remaining() < name_len) {
        if (err) *err = "Invalid .ccgenome name length";
        return false;
    }
    tmp.name.resize(name_len);
    if (name_len > 0U && !r.read_bytes(reinterpret_cast<uint8_t*>(tmp.name.data()), name_len)) {
        if (err) *err = "Truncated .ccgenome name";
        return false;
    }
    if (!read_genome(r, tmp.genome)) {
        if (err) *err = "Invalid or truncated genome payload in .ccgenome";
        return false;
    }
    if (r.remaining() != 0U) {
        if (err) *err = "Unexpected trailing bytes in .ccgenome payload";
        return false;
    }
    out = std::move(tmp);
    return true;
}

bool save_genome_file(const std::string& path, const GenomeFileData& data, std::string* err) {
    return write_all_file(path, serialize_genome(data), err);
}

bool load_genome_file(const std::string& path, GenomeFileData& out, std::string* err) {
    std::vector<uint8_t> bytes;
    if (!read_all_file(path, bytes, err)) {
        return false;
    }
    return deserialize_genome(bytes.data(), bytes.size(), out, err);
}

std::vector<uint8_t> serialize_world(const Simulation& sim) {
    return WorldPersistenceAccess::serialize(sim);
}

std::unique_ptr<Simulation> deserialize_world(
    const uint8_t* bytes,
    size_t size,
    std::string* err,
    std::optional<uint32_t> thread_override
) {
    return WorldPersistenceAccess::deserialize(bytes, size, err, thread_override);
}

bool save_world_file(const std::string& path, const Simulation& sim, std::string* err) {
    return write_all_file(path, serialize_world(sim), err);
}

std::unique_ptr<Simulation> load_world_file(
    const std::string& path,
    std::string* err,
    std::optional<uint32_t> thread_override
) {
    std::vector<uint8_t> bytes;
    if (!read_all_file(path, bytes, err)) {
        return nullptr;
    }
    return deserialize_world(bytes.data(), bytes.size(), err, thread_override);
}

} // namespace cc
