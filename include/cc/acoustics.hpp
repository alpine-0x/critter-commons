#pragma once

#include "cc/config.hpp"
#include "cc/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

constexpr uint32_t kMaxAcousticEvents = 4096;

enum class SoundKind : uint8_t {
    Movement = 0,     // Passive locomotion / wing flap / combat impact vibration
    Alarm = 1,        // Warning / distress call
    Courtship = 2,    // Mating song / display call (Milestone B/D)
    Rally = 3,        // Pack hunt rally call
    Echolocation = 4, // Active sonar ping (Milestone B)
    Count = 5
};

struct AcousticEvent {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float intensity = 0.0f;    // Source amplitude [0, 1.5]
    float radius = 0.0f;       // Audible range in world units
    float pitch = 0.0f;        // Normalized frequency / kind cue [0, 1]
    uint64_t source_id = 0;    // Emitter entity id (ignored by emitter)
    uint32_t species_id = 0;
    uint32_t group_id = 0;
    uint32_t family_id = 0;
    SoundKind kind = SoundKind::Movement;
    uint8_t is_underwater = 0; // 1 if emitted underwater, 0 in air/land
};

struct AcousticSenseResult {
    float intensity = 0.0f; // Perceived loudness [0, 1]
    float rel_ang = 0.0f;   // Relative yaw / pi in [-1, 1]
    float pitch = 0.0f;     // Normalized frequency / kind [0, 1]
    float is_kin = 0.0f;    // +1.0 = kin/groupmate/same-species, -1.0 = stranger, 0.0 = silent
    SoundKind kind = SoundKind::Movement;
};

// Zero-allocation fixed-capacity per-tick acoustic / vibration field with flat CSR spatial index.
// Written strictly in Phase 2 (ordered commit) and queried read-only in Phase 1A (parallel).
class AcousticField {
public:
    AcousticField() = default;

    void init(const WorldConfig& config);
    void clear() noexcept;

    // Appends an acoustic event (Phase 2 only; ignored if pool is full or invalid).
    bool emit(const AcousticEvent& ev) noexcept;

    // Rebuilds flat CSR spatial grid over active events (O(N), zero alloc).
    void rebuild_spatial_grid(const WorldConfig& config) noexcept;

    // Parallel-safe read-only query returning the strongest audible event in range.
    [[nodiscard]] AcousticSenseResult sense(
        float px,
        float py,
        float pz,
        float yaw_rad,
        bool listener_underwater,
        uint64_t listener_id,
        uint32_t listener_species,
        uint32_t listener_group,
        uint32_t listener_family,
        float range_mult,
        const WorldConfig& config
    ) const noexcept;

    [[nodiscard]] uint32_t count() const noexcept {
        return std::min(capacity_, std::atomic_ref<const uint32_t>(count_).load(std::memory_order_relaxed));
    }
    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool is_grid_dirty() const noexcept {
        return std::atomic_ref<const bool>(grid_dirty_).load(std::memory_order_relaxed);
    }
    [[nodiscard]] const AcousticEvent& event_at(uint32_t idx) const noexcept { return events_[idx]; }

    void hash_state(StateHasher& hasher) const noexcept;

private:
    friend struct WorldPersistenceAccess;

    void world_to_cell(float wx, float wy, const WorldConfig& config, int& gx, int& gy) const noexcept;
    [[nodiscard]] uint32_t cell_index(int gx, int gy, Topology topo) const noexcept;

    uint32_t capacity_ = 0;
    uint32_t count_ = 0;
    uint32_t grid_w_ = 0;
    uint32_t grid_h_ = 0;
    float cell_w_ = 1.0f;
    float cell_h_ = 1.0f;
    float inv_cell_w_ = 1.0f;
    float inv_cell_h_ = 1.0f;
    float max_event_radius_ = 0.0f;
    bool grid_dirty_ = false;
    uint32_t active_cell_count_ = 0;

    std::vector<AcousticEvent> events_;
    std::vector<uint32_t> cell_offsets_;
    std::vector<uint32_t> cell_counts_;
    std::vector<uint32_t> event_cell_;
    std::vector<uint32_t> event_slot_in_cell_;
    std::vector<uint32_t> active_cells_;
    std::vector<uint32_t> sorted_indices_;
};

} // namespace cc
