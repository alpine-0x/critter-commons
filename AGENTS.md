# Critter Commons 3D — Agent Guide

Zero-dependency C++20 3D amphibious artificial-life simulator with articulated segment-tree creatures, eroded multi-biome heightfield terrain, 64-register Linear GP brains, deterministic multi-threading, v2 binary persistence/protocol, and an embedded instanced WebGL2 browser UI.

> **Current architecture note**: Milestones 5–9 upgraded the engine in-place from 2D hex-cells to **3D articulated segment trees** (`kMaxBodySegments = 24`). Some legacy aliases (`CellType = OrganType`, `kMaxBodyCells = kMaxBodySegments`, `tests/test_cells_and_physics.cpp`) and older Milestone 1–4 sections in `README.md` still use "cell" terminology — treat the headers in `include/cc/` as the source of truth.

## Build, Test & Verify Commands

**In-source CMake builds are disabled.** Always build into `$HOME/.cache/projects/...` via `scripts/build.sh` or `scripts/check.sh`:

```bash
# Fast daily check: static invariants + JS syntax + GCC Release build + full CTest
./scripts/check.sh

# Tight iteration on a single test target (CTest regex)
./scripts/check.sh --test test_morphology

# Static invariants + JS syntax only (no C++ recompile, <1s)
./scripts/check.sh --invariants-only

# Determinism verification (headless multi-thread + snapshot check)
./scripts/check.sh --determinism

# Full pre-merge sweep: invariants + JS + GCC Release + Clang Release + ASan/UBSan + TSan + determinism
./scripts/check.sh --full
```

Lower-level build helper (`scripts/build.sh`):
- `./scripts/build.sh --release` (GCC, default) | `--clang --release` | `--asan` | `--tsan` | `--no-test` | `--print-build-dir`
- Rapid frontend iteration without recompiling C++: `"$(./scripts/build.sh --release --print-build-dir)/critter_commons" --serve --port 8080 --web-dir web`

## Repository Map

| Area | Paths | Responsibility |
| :--- | :--- | :--- |
| Math & Config | `include/cc/types.hpp`, `config.hpp`, `rng.hpp` | `Vec2`/`Vec3`/`Quat`/`Mat3`, topology wrapping, `StateHasher`, `WorldConfig::validate()`, SplitMix64 + Xoshiro256++ |
| Morphology & Brains | `include/cc/morphology.hpp`, `gp_vm.hpp`, `genetics.hpp` + `src/` | 24-segment 3D trees, CPG FK (`evaluate_segment_poses`), 64-reg Linear GP VM, GA+GP mutation/crossover, `PhylogenyTracker` |
| Simulation Core | `include/cc/entity_pool.hpp`, `spatial_hash.hpp`, `field_grid.hpp`, `thread_pool.hpp`, `simulation.hpp` + `src/` | Zero-alloc SoA pool, CSR broadphase, eroded multi-biome heightfield & ecology, fork-join `ThreadPool`, two-phase `Simulation::step()` |
| Persistence | `include/cc/persistence.hpp`, `src/persistence.cpp` | `.ccworld` (`CCWD` v2) and `.ccgenome` (`CCGN` v2) binary snapshots with FNV-1a checksums |
| Server & Protocol | `include/cc/net_utils.hpp`, `protocol.hpp`, `server.hpp`, `embedded_assets.hpp` + `src/` | Built-in HTTP/1.1 + RFC 6455 WebSocket server, binary protocol v2 delta encoder, compile-time `web/` embedder |
| WebGL2 Frontend | `web/index.html`, `web/styles.css`, `web/js/{app,protocol,math3d,meshes3d,renderer,inspector,charts}.js` | Zero-dependency ES-Module instanced WebGL2 renderer, client-side deterministic FK, inspector & charts |
| CLI & Tests | `src/main.cpp`, `tests/test_framework.hpp`, `tests/test_*.cpp` | Headless CLI/benchmark/server entrypoint + 12 CTest suites |

## Hard Invariants (Do Not Violate)

1. **Zero external dependencies**: C++20 STL + POSIX sockets/threads only; vanilla ES-Module JS + WebGL2 only.
2. **Bitwise determinism across 1..N threads and GCC/Clang**:
   - Keep `-ffp-contract=off` in `CMakeLists.txt`.
   - `Simulation::step()` uses a strict two-phase loop: **Phase 1** (`phase1_parallel_compute`) writes ONLY to per-entity scratch arrays; **Phase 2** (`phase2_ordered_commit`) mutates shared state in canonical dense-index order.
   - Use `cc::Rng` / `derive_seed(config_.seed, tick_, ...)` — never `std::rand`, wall-clock time, pointer addresses, or `std::unordered_map` iteration order inside simulation logic.
   - Canonicalize quaternions (`Quat::normalized()`), angles (`wrap_angle()`), and `-0.0f`/NaN in hashes (`StateHasher`).
3. **Zero heap allocations in the hot simulation loop**: Pre-allocate all scratch buffers in `EntityPool::init()`, `SpatialHashGrid::init()`, `Simulation::init_scratch_buffers()`, and `ThreadPool`. Keep `GpProgram` / `BodyBlueprint` / `BodyState` fixed-capacity inline arrays.
4. **Strict closed-system matter conservation**: `dissolved_nutrient + plant_biomass + detritus + entity_biomass` must remain constant across ticks (outside god-mode brushes). Keep `mouth_bite_energy_gain < cell_regen_energy_cost` to prevent energy exploits.
5. **Strict server lock ordering (`SimServer`)**: Never acquire `sim_mutex_` while holding `cmd_mutex_` or `outbox_mutex_`.
6. **Flat JSON WebSocket commands**: `parse_flat_json_object` in `src/net_utils.cpp` parses flat `{"key": scalar}` objects only — do not send nested JSON objects from `web/js/` to the server.

## Cross-File Change Checklists

Before finishing any change, verify all coupled locations (and run `./scripts/check.sh --invariants-only`):

- **Adding/modifying an `EntityPool` SoA field**: Update `include/cc/entity_pool.hpp` → `EntityPool::init()` → `EntityPool::spawn()` → **`EntityPool::copy_dense_entry()`** (swap-and-pop despawn silently corrupts state if missed!) → `src/persistence.cpp` (if persisted) → `Simulation::compute_state_hash()`.
- **Changing CPG / Forward Kinematics or Euler/Quat math**: Update both `src/morphology.cpp` (`evaluate_segment_poses`) and `web/js/math3d.js` (`evaluateCreatureFK`, `quatFromEulerYXZ`, `computeWaterBlend`) identically.
- **Changing binary wire protocol v2 or enums (`OrganType`, `BiomeType`, `MapPreset`, `StartOrigin`, `FIELD_LAYER`)**: Update `include/cc/protocol.hpp`, `src/protocol.cpp`, `web/js/protocol.js`, and `tests/test_net_and_protocol.cpp`.
- **Adding a file under `web/`**: Add it to `CC_WEB_ASSETS` in `CMakeLists.txt` so `cc_embed_assets` compiles it into the binary.
- **Adding a `WorldConfig`, `SegmentGene`, `PhysiologyTraits`, or `Simulation` counter field**: Update `WorldConfig::validate()` (if config), `src/persistence.cpp` (`WorldPersistenceAccess`), `compute_state_hash()`, and `tests/test_persistence.cpp`.
- **Adding a test file under `tests/`**: Register it with `cc_add_test(...)` in `CMakeLists.txt`.

## Detailed Docs & Skills (Read On Demand)

- **Architecture, `simulation.cpp` landmarks, math & threading**: [docs/architecture.md](docs/architecture.md)
- **Wire protocol v2, WS/REST API & WebGL2 frontend**: [docs/protocol-and-frontend.md](docs/protocol-and-frontend.md)
- **Persistence v2 formats & subsystem change checklists**: [docs/persistence-and-invariants.md](docs/persistence-and-invariants.md)
- **Workspace skills (`.agents/skills/`)**: `verify-change`, `edit-simulation`, `edit-protocol-and-ui`
