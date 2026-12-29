---
name: edit-simulation
description: >-
  Use this skill when modifying the C++20 simulation core (src/simulation.cpp, field_grid,
  morphology, gp_vm, genetics, entity_pool, spatial_hash, or persistence) to preserve bitwise
  determinism, zero-alloc hot loops, matter conservation, and persistence round-trips.
---

# Editing the Simulation Core

## Before Editing

1. Read [docs/architecture.md](../../../docs/architecture.md) for the `Simulation::step()` Phase 1 / Phase 2A–2F pipeline and coordinate conventions (`+X` forward, `-Y` right, `+Z` up; `water_depth = sea_level_z - height`).
2. If adding or modifying fields in `EntityPool`, `WorldConfig`, `SegmentGene`, `PhysiologyTraits`, `GpOpcode`/`GpReg`, or enums, read [docs/persistence-and-invariants.md](../../../docs/persistence-and-invariants.md) and follow the corresponding checklist.

## Rules While Editing

1. **Respect Phase 1 vs Phase 2 boundaries** (`src/simulation.cpp`):
   - In `phase1_parallel_compute()`, workers must ONLY read immutable tick-start state and write to index `i` of per-entity scratch arrays (`pool_.force_*`, `contacts_`, `next_gait_phase_`, etc.).
   - All cross-entity mutations, field mutations (`graze_plant`, `deposit_detritus`, `emit_pheromone`), spawns (`pending_births_`), and despawns (`despawn_dense`) MUST happen in `phase2_ordered_commit()` in canonical dense-index order.
2. **Keep the hot loop zero-allocation**:
   - Do not allocate `std::vector`, `std::string`, or `std::unordered_map` inside `Simulation::step()`, `FieldGrid::step()`, or `execute_gp_program()`. Pre-allocate scratch buffers in `init()` / `init_scratch_buffers()`.
3. **Preserve deterministic randomness and math**:
   - Derive per-entity/per-tick PRNGs with `cc::Rng(derive_seed(config_.seed, tick_, entity_id))`.
   - Never use `std::rand`, `std::random_device`, wall-clock time, or unordered container iteration in simulation logic.
   - Guard float inputs against NaN/Inf and canonicalize angles (`wrap_angle`) and quaternions (`Quat::normalized()`).
4. **Preserve closed-system matter conservation**:
   - Every unit of creature biomass gained (growth, abiogenesis, birth) must be drawn from existing parent biomass or `fields_.consume_*()`.
   - Every severed segment or dead entity must return its biomass via `fields_.deposit_detritus()`.
5. **Mirror CPG / FK changes to JS**:
   - If you change `evaluate_segment_poses()` in `src/morphology.cpp`, apply the exact same change to `evaluateCreatureFK()` in `web/js/math3d.js`.

## Validation Steps

1. Run the most relevant unit test(s) first:
   ```bash
   ./scripts/check.sh --test "test_simulation|test_cells_and_physics|test_persistence"
   ```
2. Run the static invariant check + full test suite + determinism verification:
   ```bash
   ./scripts/check.sh && ./scripts/check.sh --determinism
   ```
3. If you changed threading, SoA layout, or pointer/index math, also run `./scripts/build.sh --asan` and `./scripts/build.sh --tsan`.
