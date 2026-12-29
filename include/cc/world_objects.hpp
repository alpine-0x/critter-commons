#pragma once

#include "cc/config.hpp"
#include "cc/genetics.hpp"
#include "cc/types.hpp"

#include <cstdint>
#include <limits>
#include <vector>

namespace cc {

struct WorldPersistenceAccess;

constexpr uint32_t kMaxWorldObjects = 2048U;
constexpr float kMaxWorldObjectRadius = 12.0f;
constexpr uint32_t kInvalidObjectIdx = std::numeric_limits<uint32_t>::max();

enum class ObjectKind : uint8_t {
    Carcass = 0,   // Spawned on creature death holding exact pool_.biomass[i]; decays into detritus/nutrient
    Egg = 1,       // Laid by oviparous parents holding zygote biomass + energy + Genome; hatches in Phase 2F
    FoodCache = 2, // Stored plant/meat morsels accumulated near nests/shelters for survival
    Count = 3
};

constexpr uint32_t kObjectKindCount = static_cast<uint32_t>(ObjectKind::Count);

constexpr uint8_t kWorldObjectFlagCarried = 1U << 0;
constexpr uint8_t kWorldObjectFlagBrooded = 1U << 1;
constexpr uint8_t kWorldObjectFlagSheltered = 1U << 2;
constexpr uint8_t kWorldObjectFlagHasGenome = 1U << 3;

struct WorldObjectDesc {
    ObjectKind kind = ObjectKind::Carcass;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float vz = 0.0f;
    float radius = 2.5f;
    float biomass = 0.0f;
    float energy = 0.0f;
    float color_r = 0.55f;
    float color_g = 0.36f;
    float color_b = 0.24f;
    uint32_t species_id = 0;
    uint32_t family_id = 0;
    uint32_t group_id = 0;
    uint32_t generation = 0;
    uint64_t parent_id = 0;
    EntityHandle parent_handle = kInvalidHandle;
    uint32_t max_age_ticks = 3600;
    uint8_t birth_kind = 1; // BirthKind::Asexual
    uint8_t sex = 0;        // BiologicalSex::Hermaphrodite
    uint32_t mutation_events = 0;
    uint8_t flags = 0;
};

struct WorldObjectSummary {
    uint32_t total = 0;
    uint32_t carcasses = 0;
    uint32_t eggs = 0;
    uint32_t food_caches = 0;
    double total_biomass = 0.0;
};

struct WorldObjectQueryResult {
    uint32_t index = kInvalidObjectIdx;
    float distance = 0.0f;
    float rel_yaw = 0.0f;
};

// Zero-allocation, deterministic, strictly matter-conserving SoA pool for interactive
// physical world objects (Carcasses, Incubating Eggs, and Nest/Food Caches) with
// generational handles and an embedded flat CSR spatial grid.
class WorldObjectPool {
public:
    WorldObjectPool() = default;

    void init(const WorldConfig& config);
    void clear() noexcept;

    // Spawns an interactive world object into the pre-allocated pool.
    // Returns kInvalidObjectHandle if capacity is exhausted (caller must conserve biomass!).
    [[nodiscard]] WorldObjectHandle spawn(
        const WorldObjectDesc& desc,
        const Genome* optional_egg_genome = nullptr
    ) noexcept;

    bool despawn(WorldObjectHandle handle) noexcept;
    bool despawn_dense(uint32_t dense_idx) noexcept;

    [[nodiscard]] bool is_alive(WorldObjectHandle handle) const noexcept;
    [[nodiscard]] uint32_t resolve_dense(WorldObjectHandle handle) const noexcept;
    [[nodiscard]] WorldObjectHandle handle_at(uint32_t dense_idx) const noexcept;
    [[nodiscard]] uint32_t slot_at(uint32_t dense_idx) const noexcept {
        return (dense_idx < count_) ? dense_to_slot_[dense_idx] : WorldObjectHandle::kInvalidSlot;
    }

    // Rebuilds flat CSR spatial grid aligned to FieldGrid cells (O(active), zero alloc).
    void rebuild_spatial_grid(const WorldConfig& config) noexcept;

    // Strictly matter-conserving biomass bite/consumption (sequential & lock-free atomic).
    // If `crossed_below_out` is non-null, sets it to true iff THIS bite transitioned biomass
    // from `>= threshold` to `< threshold` (guaranteeing exact once-only egg-destruction counting).
    [[nodiscard]] float consume_biomass(
        uint32_t dense_idx,
        float requested,
        bool* crossed_below_out = nullptr,
        float threshold = 0.0f
    ) noexcept;
    [[nodiscard]] float atomic_consume_biomass(
        uint32_t dense_idx,
        float requested,
        bool* crossed_below_out = nullptr,
        float threshold = 0.0f
    ) noexcept;

    // Read-only nearest matching object query (safe to call from Phase 1A parallel workers).
    // `kind_mask`: bit k enables ObjectKind(k); `skip_carried`: ignores objects currently carried.
    [[nodiscard]] WorldObjectQueryResult find_nearest(
        float px,
        float py,
        float pz,
        float yaw_rad,
        float search_radius,
        uint8_t kind_mask,
        bool skip_carried,
        const WorldConfig& config
    ) const noexcept;

    // Read-only circular spatial query invoking cb(uint32_t obj_dense, float dx, float dy, float dist_sq).
    template <typename Fn>
    void query_circle(
        float px,
        float py,
        float search_radius,
        const WorldConfig& config,
        Fn&& cb
    ) const noexcept {
        if (count_ == 0U || grid_w_ == 0U || grid_h_ == 0U ||
            !std::isfinite(search_radius) || !(search_radius > 0.0f)) {
            return;
        }
        int cx = 0;
        int cy = 0;
        world_to_cell(px, py, config, cx, cy);
        const float q_r = search_radius + kMaxWorldObjectRadius;
        const int gw = static_cast<int>(grid_w_);
        const int gh = static_cast<int>(grid_h_);
        const int rx = static_cast<int>(std::min(static_cast<float>(gw), std::ceil(q_r * inv_cell_w_)));
        const int ry = static_cast<int>(std::min(static_cast<float>(gh), std::ceil(q_r * inv_cell_h_)));
        const bool toroidal = (config.topology == Topology::Toroidal);
        const bool full_x = toroidal && (2 * rx + 1 >= gw);
        const bool full_y = toroidal && (2 * ry + 1 >= gh);
        const float ww = config.world_width;
        const float wh = config.world_height;

        const int y_lo = full_y ? 0 : (toroidal ? (cy - ry) : std::max(0, cy - ry));
        const int y_hi = full_y ? (gh - 1) : (toroidal ? (cy + ry) : std::min(gh - 1, cy + ry));
        const int x_lo = full_x ? 0 : (toroidal ? (cx - rx) : std::max(0, cx - rx));
        const int x_hi = full_x ? (gw - 1) : (toroidal ? (cx + rx) : std::min(gw - 1, cx + rx));

        for (int gy = y_lo; gy <= y_hi; ++gy) {
            const int wy = (toroidal && !full_y) ? wrap_grid_index(gy, gh) : gy;
            const uint32_t row_base = static_cast<uint32_t>(wy) * grid_w_;
            for (int gx = x_lo; gx <= x_hi; ++gx) {
                const int wx = (toroidal && !full_x) ? wrap_grid_index(gx, gw) : gx;
                const uint32_t cell = row_base + static_cast<uint32_t>(wx);
                const uint32_t cnt = cell_counts_[cell];
                if (cnt == 0U) {
                    continue;
                }
                const uint32_t start = cell_offsets_[cell];
                const uint32_t end = start + cnt;
                for (uint32_t k = start; k < end; ++k) {
                    const uint32_t idx = sorted_indices_[k];
                    const float dx = shortest_delta(px, x[idx], ww, config.topology);
                    const float dy = shortest_delta(py, y[idx], wh, config.topology);
                    const float lim = search_radius + radius[idx];
                    const float d2 = dx * dx + dy * dy;
                    if (d2 <= lim * lim) {
                        cb(idx, dx, dy, d2);
                    }
                }
            }
        }
    }

    [[nodiscard]] uint32_t count() const noexcept { return count_; }
    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0U; }
    [[nodiscard]] bool full() const noexcept { return count_ >= capacity_; }
    [[nodiscard]] uint64_t next_id() const noexcept { return next_id_; }

    [[nodiscard]] WorldObjectSummary compute_summary() const noexcept;
    [[nodiscard]] double total_biomass() const noexcept;
    void hash_state(StateHasher& hasher) const noexcept;

    // Public dense SoA arrays (valid indices: [0, count())).
    std::vector<uint64_t> id;
    std::vector<uint8_t> kind;
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> z;
    std::vector<float> vx;
    std::vector<float> vy;
    std::vector<float> vz;
    std::vector<float> radius;
    std::vector<float> biomass;
    std::vector<float> energy;
    std::vector<float> color_r;
    std::vector<float> color_g;
    std::vector<float> color_b;
    std::vector<uint32_t> species_id;
    std::vector<uint32_t> family_id;
    std::vector<uint32_t> group_id;
    std::vector<uint32_t> generation;
    std::vector<uint64_t> parent_id;
    std::vector<EntityHandle> parent_handle;
    std::vector<EntityHandle> carrier_handle;
    std::vector<float> incubation_progress;
    std::vector<uint32_t> age_ticks;
    std::vector<uint32_t> max_age_ticks;
    std::vector<uint8_t> birth_kind;
    std::vector<uint8_t> sex;
    std::vector<uint32_t> mutation_events;
    std::vector<uint8_t> flags;
    std::vector<Genome> egg_genome;

private:
    friend struct WorldPersistenceAccess;

    void copy_dense_entry(uint32_t dst, uint32_t src) noexcept;
    [[nodiscard]] uint32_t grid_cell_index(int gx, int gy, Topology topo) const noexcept;
    void world_to_cell(float wx, float wy, const WorldConfig& config, int& gx, int& gy) const noexcept;

    uint32_t capacity_ = 0;
    uint32_t count_ = 0;
    uint64_t next_id_ = 1;
    uint32_t grid_w_ = 0;
    uint32_t grid_h_ = 0;
    float inv_cell_w_ = 1.0f;
    float inv_cell_h_ = 1.0f;

    // Generational handle tables (pre-allocated in init()).
    std::vector<uint32_t> dense_to_slot_;
    std::vector<uint32_t> slot_to_dense_;
    std::vector<uint32_t> slot_generation_;
    std::vector<uint32_t> free_slots_;
    uint32_t free_top_ = 0;

    // Flat CSR spatial index with sparse active-cell tracking (pre-allocated in init()).
    uint32_t active_cell_count_ = 0;
    std::vector<uint32_t> cell_offsets_;
    std::vector<uint32_t> cell_counts_;
    std::vector<uint32_t> obj_cell_;
    std::vector<uint32_t> active_cells_;
    std::vector<uint32_t> sorted_indices_;
};

} // namespace cc
