# Architecture Reference — Critter Commons 3D

Read this document when modifying core simulation logic, physics, terrain/ecology, threading, or adding tests.

## 1. Module Dependency Graph

```text
types.hpp (Vec2, Vec3, Quat, Mat3, Topology, MapPreset, StartOrigin, EntityHandle, StateHasher)
 ├── rng.hpp (SplitMix64, derive_seed, Xoshiro256++)
 ├── config.hpp (WorldConfig + validate())
 ├── thread_pool.hpp (persistent zero-alloc fork-join ThreadPool)
 ├── spatial_hash.hpp (zero-alloc flat CSR XY broadphase)
 ├── field_grid.hpp (3D eroded heightfield, biomes, rivers, flow, nutrients/plants/detritus, 3-ch pheromones)
 └── morphology.hpp (24-segment 3D tree, 12 OrganTypes, CPG FK, 8 archetypes)
      ├── gp_vm.hpp (64-register Linear GP bytecode VM, 31 opcodes, disassembler)
      │    └── genetics.hpp (Genome, mutation, crossover, genetic distance, PhylogenyTracker)
      └── entity_pool.hpp (pre-allocated SoA pool with generational EntityHandles)
           └── simulation.hpp (two-phase deterministic engine)
                ├── persistence.hpp (.ccworld CCWD v2 / .ccgenome CCGN v2)
                └── protocol.hpp (binary protocol v2 + JSON telemetry)
                     └── server.hpp + net_utils.hpp + embedded_assets.hpp (HTTP/1.1 + WS server)
                          └── main.cpp (CLI, headless benchmark, --serve)
```

## 2. Coordinate System & Math Conventions (`include/cc/types.hpp`)

- **Right-handed Z-up**:
  - Identity basis: `forward = (+1, 0, 0)`, `right = (0, -1, 0)`, `up = (0, 0, +1)` (so `+Y` is local left!).
  - Intrinsic `Quat::from_euler_yxz(yaw, pitch, roll)` = `q_yaw * q_pitch * q_roll`:
    - `yaw`: rotation about `+Z` (CCW in XY plane, matches `cos(yaw), sin(yaw)`).
    - `pitch`: rotation about local right (`-Y`), positive pitches nose **up** toward `+Z`.
    - `roll`: rotation about local forward (`+X`), positive banks right wing down.
  - `Quat::normalized()` canonicalizes hemisphere (`w >= 0` lexicographically) and `-0.0f` to `+0.0f` for bitwise determinism.
- **Terrain & Water**:
  - Normalized elevation `[0, 1]` scales to world `Z` via `terrain_height_scale` (default `160.0f`).
  - `sea_level_z() = config_.sea_level * config_.terrain_height_scale`.
  - `sample_water_depth(wx, wy) = sea_level_z - height`: **positive underwater**, **negative on land**.
- **Topologies**:
  - `Topology::Bounded` (default in 3D presets): coordinates clamp to `[0, nextafter(extent, 0)]` via `clamp_coord`.
  - `Topology::Toroidal`: coordinates wrap into `[0, extent)` via `wrap_coord`; use `shortest_delta` / `shortest_delta_vec` for all pairwise deltas.

## 3. Two-Phase Deterministic Step (`src/simulation.cpp`)

`Simulation::step()` runs three stages in fixed order:
1. `fields_.step(tick_, config_.dt, &thread_pool_)` — advances diurnal/seasonal cycles, conservative nutrient diffusion/advection, biome-driven plant growth, detritus decay, and 3-channel pheromone diffusion/decay.
2. `phase1_parallel_compute()` — **read-only over shared entity state**; parallelized across `ThreadPool`, writing strictly to per-entity scratch arrays:
   - Rebuild `spatial_hash_` from dense SoA `(x, y, radius)`.
   - **Pass 1A** (parallel over dense `i`):
     1. Sample 3D environmental fields (`sunlight`, `temperature`, `nutrient`, `plant`, `detritus`, `water_depth`, `slope_fwd`, `flow`, 3-ch `pheromones` + gradients).
     2. Broadphase XY CSR query + 3D Z-interval & capsule-vs-capsule segment narrowphase contact detection (`j > i` deduplication; up to `kMaxContactsPerEntity = 24` contacts per entity stored in `contacts_` / `contact_counts_`).
     3. 3D `Eye` directional vision cones (`compute_entity_vision`) with heightfield ridge & rock LOS occlusion and biome contrast.
     4. Execute 64-register Linear GP VM (`execute_gp_program` → `actuators[i]`; skipped if `kEntityFlagManualControl` is set).
   - **Pass 1B** (parallel over dense `i`):
     5. Advance CPG `gait_phase` into `next_gait_phase_[i]` and evaluate previous/current 3D FK poses (`evaluate_segment_poses`) to obtain per-segment `tip_vel`.
     6. Articulated limb-impulse ground contact (emergent walking, hopping, cliff friction, asymmetric limping).
     7. Hydrodynamics (fin-face drag, oscillating-foil sculling thrust, buoyancy, roll/pitch righting torque).
3. `phase2_ordered_commit()` — **single-threaded canonical dense-index order** (`0..count-1`) guaranteeing identical floating-point commit order across 1..N threads:
   - Commit dormancy flags up-front so sub-steps see consistent state.
   - **Step 2A**: Pairwise 3D rigid-body segment collision impulses, positional separation (`sep_dx_/dy_/dz_`), sexual crossover mating (`mated_this_tick_`), and segment combat (`apply_cell_combat`: `Spike`, `Mouth`, `Venom`, `Grip` host latch).
   - **Step 2B**: Segment severing, BFS disconnection pruning (`prune_disconnected_segments`), CoM shift + `recompute_body_physics` + `pool_.sync_body_scalars(i)`.
   - **Step 2C**: Resolve active `Grip` latches (host parasite siphon & rock anchor).
   - **Step 2D**: 3D velocity/orientation integration, terrain/rock/wall containment (3-stage fallback: block rotation → block translation → revert), active coloration commit, respiration (gills↔lungs oxygen) & desiccation (hydration), toxins, spore drift/germination vs photosynthesis/grazing/scavenging/pheromone emission/regeneration/developmental growth/asexual budding/spore launch.
   - **Step 2E**: Reverse-order death sweep (`count-1` down to `0`) depositing `pool_.biomass[i]` into detritus, updating `phylogeny_.on_entity_died`, and calling `pool_.despawn_dense(i)` (swap-and-pop).
   - **Step 2F**: Commit queued `pending_births_` in canonical order with `phylogeny_.classify_offspring()` speciation, then `run_abiogenesis_floor()` (if `abiogenesis_floor > 0`, drawing seed biomass strictly from dissolved nutrients).
   - Increment `tick_`.

## 4. Threading & Server Architecture (`src/thread_pool.cpp`, `src/server.cpp`)

- **`ThreadPool`**: Persistent worker threads synchronized via mutex/CV generation counters and atomic `next_index_` work stealing. Nested `parallel_for` executes inline sequentially.
- **`SimServer`**: Two background threads:
  - `sim_thread_` (`sim_loop`): drains `cmd_queue_`, steps `Simulation` under `sim_mutex_`, captures `FrameSnapshot` / field snapshots / analytics / phylogeny, pushes `BroadcastPayload` to `outbox_`, and writes a byte to `wake_pipe_` to wake `poll()`.
  - `net_thread_` (`net_loop`): non-blocking `poll()` over `listen_fd_`, `wake_pipe_[0]`, and client sockets; serves HTTP/1.1 + REST + RFC 6455 WebSockets; manages per-client `DeltaEncoderState` and send-buffer backpressure (dropping stale deltas and marking `needs_keyframe_`).
  - **Lock ordering rule**: Never lock `sim_mutex_` while holding `cmd_mutex_` or `outbox_mutex_`. Always swap/move out of `cmd_queue_` or `outbox_` under their short-lived lock, release it, then acquire `sim_mutex_` if needed.

## 5. Test Suite Map (`tests/`)

All tests use the zero-dependency header `tests/test_framework.hpp` (`CC_CHECK`, `CC_CHECK_EQ`, `CC_CHECK_NEAR`, `CC_RUN_TEST`, `cc_test::summary`) and are registered via `cc_add_test(...)` in `CMakeLists.txt`:

| Test Binary | Covers |
| :--- | :--- |
| `test_rng` | SplitMix64, `derive_seed`, Xoshiro256++ ranges/floats/normals |
| `test_entity_pool` | Generational handles, swap-and-pop despawn, SoA sync, zero-alloc invariants |
| `test_spatial_hash` | Toroidal & Bounded CSR queries, large radii, duplicate-free determinism |
| `test_field_grid` | 5 map presets, erosion, biomes, rivers, flow, matter conservation, terrain sculpt brush |
| `test_morphology` | 24-segment sanitization, bilateral mirroring, 3D CoM/inertia, CPG FK, sever/prune, 8 archetypes |
| `test_gp_vm` | 31 opcodes, Q8.8 immediates, read-only sensors, step budget, NaN/div0 safety, disassembler |
| `test_genetics_and_speciation` | Blueprint/trait/GP mutation & crossover, symmetric distance, `PhylogenyTracker` clades |
| `test_persistence` | `.ccworld` & `.ccgenome` v2 round-trip, FNV-1a corruption checks, bitwise continuation |
| `test_cells_and_physics` | 3D limb-impulse walking/swimming, segment combat, vision LOS, respiration/hydration, latches, spores |
| `test_simulation` | End-to-end multi-thread determinism, closed-system matter conservation, reproduction, abiogenesis |
| `test_net_and_protocol` | SHA-1, Base64, RFC 6455 WS codec, HTTP parser, flat JSON parser, binary protocol v2 & delta compression |
| `test_server_integration` | Live `SimServer` HTTP static/embedded assets, REST world/genome endpoints, WS commands & backpressure |
