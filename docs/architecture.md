# Architecture Reference — Critter Commons

Read this document when modifying core simulation logic, physics, terrain/ecology, threading, or adding tests.

## 1. Module Dependency Graph

```text
types.hpp (Vec2, Vec3, Quat, Mat3, Topology, MapPreset, BiomeTarget, WeatherKind, WeatherMode, StartOrigin, EntityHandle, StateHasher)
 ├── rng.hpp (SplitMix64, derive_seed, Xoshiro256++)
 ├── config.hpp (WorldConfig + validate())
 ├── thread_pool.hpp (persistent zero-alloc spin-then-park fork-join ThreadPool)
 ├── spatial_hash.hpp (sparse active-cell parallel CSR XY broadphase + 2D ray traversal)
 ├── micro_fauna.hpp + acoustics.hpp (parallel micro-fauna & coarse L1-resident lock-free acoustic field)
 ├── field_grid.hpp (3D eroded heightfield, 11 biomes + geothermal, biome-targeted procedural generator, rivers, flow, synoptic weather fronts & wind, atomic nutrients/plants/detritus, sparse 16x16 pheromones)
 └── morphology.hpp (24-segment 3D tree, 40 B SegmentPose CPG FK, 14 archetypes)
      ├── brain.hpp (plastic CTRNN brain with Q3.12 live_weights_q & Padé fast math)
      │    └── genetics.hpp (Genome, mutation, crossover, zero-copy genetic distance, PhylogenyTracker)
      └── entity_pool.hpp (pre-allocated SoA pool + hot scalar caches + O(1) ID hash table)
           └── simulation.hpp (dual-mode engine: FastParallel default + StrictBitwise opt-in)
                ├── persistence.hpp (.ccworld CCWD v3 / .ccgenome CCGN v3)
                └── protocol.hpp (camera-AOI binary protocol v4 + macro impostors + terrain patches)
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

## 3. Dual-Mode Step Execution (`src/simulation.cpp`)

`Simulation::step()` supports two execution modes configured by `WorldConfig::determinism_mode`:
- **`DeterminismMode::FastParallel` (default)**: Runs `phase1_parallel_compute()` followed by `phase2_fast_parallel_commit()`:
  - **Step 2A**: 4-color spatial macro-tile parallel collision impulses, positional separation, sexual crossover mating (into thread-local birth buffers), and segment combat (`apply_cell_combat_fast`).
  - **Step 2B & 2D**: Parallel segment pruning, 3D integration, rock/wall containment, respiration/hydration, lock-free `std::atomic_ref<float>` ecology (`atomic_graze_plant`, `atomic_consume_detritus`, `atomic_consume_nutrient`, `atomic_deposit_*`), developmental growth, asexual budding, and spore launch.
  - **Step 2E & 2F**: Reverse-order death sweep depositing biomass to detritus, followed by deterministic commit of thread-local birth queues and `run_abiogenesis_floor()`.
- **`DeterminismMode::StrictBitwise` (`--deterministic`)**: Runs `phase1_parallel_compute()` followed by single-threaded canonical `phase2_ordered_commit()` (`0..count-1`), guaranteeing bitwise-identical state hashes across `1..N` threads (and across GCC/Clang when built with `--strict-fp` / `-DCC_STRICT_FP_DETERMINISM=ON`).
- **3-Tier Adaptive Simulation Activity LOD & Staggered Perception**:
  - `Active60Hz` (contacts, combat, rocks, latches, high alarm, manual control, or UI-inspected entity), `Cruise30Hz` (2-tick staggered brain/FK updates with cached body-frame propulsion forces), and `DormantOrSpore` (passive physics + instant `Active60Hz` wake on contact).
  - Long-range vision, social neighborhood, and micro-fauna queries refresh on a staggered 15 Hz schedule (`perception_stride_ticks = 4`) while tight capsule collisions and coarse-grid acoustics run every tick at 60 Hz.
  - `FieldGrid::step()` runs every `field_step_interval_ticks` (default `4`, scaled by `dt * stride`) with sparse `16×16` active-tile pheromone diffusion.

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
| `test_field_grid` | 6 map presets (`Continent` default), 11 biome targets, erosion, rivers, geothermal, synoptic weather fronts, flow, matter conservation, terrain sculpt brush |
| `test_morphology` | 24-segment sanitization, bilateral mirroring, 3D CoM/inertia, CPG FK, sever/prune, 14 archetypes |
| `test_brain` | Plastic CTRNN (64 inputs, 20 hidden, 28 outputs, 192 synapses), Q3.12 weights, 3-factor Hebbian plasticity, NaN/Inf safety |
| `test_genetics_and_speciation` | Blueprint/trait/CTRNN mutation & crossover, symmetric distance, `PhylogenyTracker` clades |
| `test_persistence` | `.ccworld` & `.ccgenome` v3 round-trip, FNV-1a corruption checks, bitwise continuation |
| `test_cells_and_physics` | 3D limb-impulse walking/swimming, segment combat, vision LOS, respiration/hydration, latches, spores |
| `test_simulation` | End-to-end multi-thread determinism, closed-system matter conservation, reproduction, abiogenesis |
| `test_net_and_protocol` | SHA-1, Base64, RFC 6455 WS codec, HTTP parser, flat JSON parser, binary protocol v4, AOI macro impostors & terrain patches |
| `test_server_integration` | Live `SimServer` HTTP static/embedded assets, REST world/genome v3 endpoints, WS `set_view` AOI & backpressure |
| `test_social` | Herd/pack social groups, dominance ELO, alarm propagation, parental care & courtship |
| `test_flight_and_microfauna` | 3D flapping/gliding aerodynamics, thermal/orographic updrafts, micro-fauna food web & acoustics |
| `test_high_scale_parallel` | 8-thread `FastParallel` 12k+ race/matter verification, `StrictBitwise` 1-vs-8 large-grid parity, 3-tier Sim-LOD promotion, continental `1024×1024` localized sculpt & sparse pheromones |
| `test_world_pools_and_acoustics` | `WorldObjectPool`, `WorldEffectPool`, acoustic field propagation, carrying & tidal shelter |
| `test_client_core` | Native C++ tests for freestanding `src/wasm/client_core.cpp` (v4 decode, SIMD culling, FK, terrain chunk meshing) |
| `test_cli` | Python CLI integration tests (`--help`, headless run, save/load, genome export, scaling benchmark, `--serve`) |
| `test_js_unit` / `test_js_wasm` | Node.js unit tests (`math3d`, `meshes3d`, `protocol`, `inspector`/`charts`/`renderer`) and end-to-end `client_core.wasm` bridge tests |
