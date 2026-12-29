#pragma once

#include "cc/config.hpp"
#include "cc/field_grid.hpp"
#include "cc/rng.hpp"
#include "cc/thread_pool.hpp"
#include "cc/types.hpp"

#include <cstdint>
#include <limits>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

enum class MicroGuild : uint8_t {
    FlyingInsect = 0, // Hovering insects over vegetated land
    GroundBeetle = 1, // Crawling detritivores/grazers on dry land
    Zooplankton = 2,  // Drifting aquatic micro-fauna in water currents
    Count = 3
};

constexpr uint32_t kMicroGuildCount = static_cast<uint32_t>(MicroGuild::Count);
constexpr uint32_t kInvalidMicroIdx = std::numeric_limits<uint32_t>::max();

struct MicroFaunaSummary {
    uint32_t total = 0;
    uint32_t insects = 0;
    uint32_t beetles = 0;
    uint32_t plankton = 0;
    double biomass = 0.0;
};

struct MicroQueryResult {
    uint32_t index = kInvalidMicroIdx;
    float distance = 0.0f;
    float rel_yaw = 0.0f;
};

struct MicroLure {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float radius = 0.0f;
    float strength = 0.0f;
    uint8_t underwater = 0;
};

// Zero-allocation, deterministic, strictly matter-conserving lightweight swarm tier
// for basal micro-organisms (flying insects, ground beetles, zooplankton).
// Non-GP, non-FK point-mass steering with an embedded flat CSR grid for O(1) cell queries.
class MicroFaunaPool {
public:
    static constexpr float kInitialBiomass = 0.045f;
    static constexpr float kSplitBiomass = 0.085f;
    static constexpr float kMaxEnergy = 1.60f;
    static constexpr uint32_t kMaxAgeTicks = 5400U;

    MicroFaunaPool() = default;

    void init(const WorldConfig& config);
    void clear() noexcept;

    // Deterministically seeds micro-fauna across valid air/land/water habitats.
    void seed_initial(const FieldGrid& fields, const WorldConfig& config, Rng& rng) noexcept;

    // Spawns one micro-organism if capacity allows.
    bool spawn(
        MicroGuild g,
        float px,
        float py,
        float pz,
        float pyaw,
        float bio,
        float eng,
        float p_phase
    ) noexcept;

    // Rebuilds flat CSR spatial grid aligned to FieldGrid cells (O(active), zero alloc).
    void rebuild_spatial_grid(
        const WorldConfig& config,
        ThreadPool* thread_pool = nullptr,
        bool deterministic_order = true
    ) noexcept;

    // Phase 1: parallel read-only steering computation into next_* scratch arrays.
    void phase1_parallel_compute(
        const FieldGrid& fields,
        const WorldConfig& config,
        uint64_t tick,
        ThreadPool* thread_pool,
        const MicroLure* lures = nullptr,
        uint32_t lure_count = 0U
    ) noexcept;

    // Phase 2: integration, feeding, fission, and death/predation sweep (parallel in FastParallel mode).
    void phase2_commit(
        FieldGrid& fields,
        const WorldConfig& config,
        uint64_t tick,
        ThreadPool* thread_pool = nullptr
    ) noexcept;

    // Read-only nearest edible micro-fauna query (safe to call from Phase 1A workers).
    [[nodiscard]] MicroQueryResult find_nearest_edible(
        float px,
        float py,
        float pz,
        float yaw_rad,
        float search_radius,
        const WorldConfig& config
    ) const noexcept;

    // Marks micro-organism `idx` as eaten in Phase 2 (returns its exact biomass, or 0 if already eaten).
    [[nodiscard]] float claim_eaten(uint32_t idx) noexcept;

    [[nodiscard]] uint32_t count() const noexcept { return count_; }
    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0U; }

    [[nodiscard]] MicroFaunaSummary compute_summary() const noexcept;
    [[nodiscard]] double total_biomass() const noexcept;
    void hash_state(StateHasher& hasher) const noexcept;

    // Public dense SoA arrays (valid indices: [0, count())).
    std::vector<uint8_t> guild;
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> z;
    std::vector<float> vx;
    std::vector<float> vy;
    std::vector<float> vz;
    std::vector<float> yaw;
    std::vector<float> biomass;
    std::vector<float> energy;
    std::vector<uint32_t> age_ticks;
    std::vector<float> phase;

    // Phase-1 scratch & Phase-2 claim buffers.
    std::vector<float> next_vx;
    std::vector<float> next_vy;
    std::vector<float> next_vz;
    std::vector<float> next_yaw;
    std::vector<uint8_t> eaten_flag;

private:
    friend struct WorldPersistenceAccess;

    void despawn_dense(uint32_t idx) noexcept;
    void copy_dense_entry(uint32_t dst, uint32_t src) noexcept;
    [[nodiscard]] uint32_t grid_cell_index(int gx, int gy, Topology topo) const noexcept;
    void world_to_cell(float wx, float wy, const WorldConfig& config, int& gx, int& gy) const noexcept;

    uint32_t capacity_ = 0;
    uint32_t count_ = 0;
    uint32_t grid_w_ = 0;
    uint32_t grid_h_ = 0;
    float inv_cell_w_ = 1.0f;
    float inv_cell_h_ = 1.0f;

    // Flat CSR spatial index with sparse active-cell tracking (pre-allocated in init()).
    uint32_t active_cell_count_ = 0;
    std::vector<uint32_t> cell_offsets_;
    std::vector<uint32_t> cell_counts_;
    std::vector<uint32_t> entity_cell_;
    std::vector<uint32_t> entity_slot_in_cell_;
    std::vector<uint32_t> active_cells_;
    std::vector<uint32_t> sorted_indices_;
};

} // namespace cc
