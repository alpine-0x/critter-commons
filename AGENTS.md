# Critter Commons — Agent Guide

Zero-dependency C++20 3D amphibious & aerial artificial-life simulator with articulated segment-tree creatures, eroded multi-biome continental heightfield terrain (up to `1024×1024` / `16384×16384`), plastic CTRNN brains, unlocked parallel multi-threading (`FastParallel` default + opt-in `StrictBitwise` determinism), `.ccworld`/`.ccgenome` v3 binary persistence, Wire Protocol v4, a freestanding `wasm32` C++20 client core (`client_core.wasm`), and an embedded Isometric Pixel-3D WebGL2 browser UI (90s Maxis field-workstation theme) capable of 50,000–100,000+ living organisms.

> **Current architecture note**: Milestones 5–9 upgraded the engine in-place from 2D hex-cells to **3D articulated segment trees** (`kMaxBodySegments = 24`). Some legacy aliases (`CellType = OrganType`, `kMaxBodyCells = kMaxBodySegments`, `tests/test_cells_and_physics.cpp`) still use "cell" terminology — treat the headers in `include/cc/` as the source of truth.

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
- `./scripts/build.sh --release` (GCC, default `-ffp-contract=fast`) | `--clang --release` | `--strict-fp` (`-ffp-contract=off`) | `--asan` | `--tsan` | `--no-test` | `--print-build-dir`
- Rapid frontend iteration without recompiling C++: `"$(./scripts/build.sh --release --print-build-dir)/critter_commons" --serve --port 8080 --web-dir web`

## Repository Map

| Area | Paths | Responsibility |
| :--- | :--- | :--- |
| Math & Config | `include/cc/types.hpp`, `config.hpp`, `rng.hpp` | `Vec2`/`Vec3`/`Quat`/`Mat3`, topology wrapping, `StateHasher`, `WorldConfig::validate()`, SplitMix64 + Xoshiro256++ |
| Morphology & Brains | `include/cc/morphology.hpp`, `brain.hpp`, `genetics.hpp` + `src/` | 24-segment 3D trees, 40 B `SegmentPose` CPG FK, Q3.12 plastic CTRNN brains, mutation/crossover, `PhylogenyTracker` |
| Simulation Core | `include/cc/entity_pool.hpp`, `spatial_hash.hpp`, `micro_fauna.hpp`, `acoustics.hpp`, `field_grid.hpp`, `thread_pool.hpp`, `simulation.hpp` + `src/` | Zero-alloc SoA pool + O(1) ID table, sparse/parallel CSR broadphases, eroded heightfield & atomic ecology, spin-then-park `ThreadPool`, `FastParallel` / `StrictBitwise` `Simulation::step()` |
| Persistence | `include/cc/persistence.hpp`, `src/persistence.cpp` | `.ccworld` (`CCWD` v3) and `.ccgenome` (`CCGN` v3) binary snapshots with FNV-1a checksums |
| Server & Protocol | `include/cc/wire_format.hpp`, `net_utils.hpp`, `protocol.hpp`, `server.hpp`, `embedded_assets.hpp` + `src/` | Shared v4 wire contract, HTTP/1.1 + RFC 6455 WebSocket server, zoom/viewport-filtered v4 delta encoder (`40 B` `C_Near` + `8 B` `C_Macro`) + terrain patches, compile-time `web/` + `/wasm/client_core.wasm` embedder |
| WASM Client Core | `include/cc/wasm_client_core.hpp`, `src/wasm/client_core.cpp`, `web/js/wasm_bridge.js` | Freestanding `wasm32` (`-nostdlib -msimd128 -ffast-math`) linear-arena client engine: bounds-checked v4 packet decode, SIMD frustum culling, `64×64` terraced terrain chunks, 60 FPS CPG FK, LOD2 folding, raycasting & packed VBOs |
| WebGL2 Frontend | `web/index.html`, `web/styles.css`, `web/js/{app,protocol,math3d,meshes3d,renderer,inspector,charts}.js` | Zero-dependency ES-Module Isometric Pixel-3D WebGL2 renderer (`pixelFbo` + 1px depth/ID ink outlines + 4×4 Bayer dithering, 11-organ faceted atlas, ortho iso + perspective toggle), 90s Maxis UI (`#world-labels`), inspector & charts |
| CLI & Tests | `src/main.cpp`, `tests/test_framework.hpp`, `tests/test_*.cpp`, `tests/test_cli.py`, `tests/js/` | Headless CLI/benchmark/server entrypoint + 20 CTest suites (17 C++ incl. native `test_client_core`, `test_cli`, `test_js_unit`, `test_js_wasm`) |

## Hard Invariants (Do Not Violate)

1. **Zero external dependencies**: C++20 STL + POSIX sockets/threads only; vanilla ES-Module JS + WebGL2 only.
2. **Dual-mode execution (`FastParallel` default + opt-in `StrictBitwise` determinism)**:
   - Default `DeterminismMode::FastParallel` enables `-ffp-contract=fast`, 4-color spatial macro-tile parallel Step 2A, parallel Step 2B/2D, lock-free `std::atomic_ref<float>` ecology transactions, and thread-local birth buffers while preserving exact closed-system matter conservation.
   - Opt-in `DeterminismMode::StrictBitwise` (`--deterministic`, paired with `--strict-fp` / `-DCC_STRICT_FP_DETERMINISM=ON` for GCC/Clang parity) runs **Phase 1** (`phase1_parallel_compute`) into per-entity scratch arrays and **Phase 2** (`phase2_ordered_commit`) sequentially in canonical dense-index order.
   - Use `cc::Rng` / `derive_seed(config_.seed, tick_, ...)` — never `std::rand`, wall-clock time, pointer addresses, or `std::unordered_map` iteration order inside simulation logic.
   - Canonicalize quaternions (`Quat::normalized()`), angles (`wrap_angle()`), and `-0.0f`/NaN in hashes (`StateHasher`).
3. **Zero heap allocations in the hot simulation loop**: Pre-allocate all scratch buffers in `EntityPool::init()`, `SpatialHashGrid::init()`, `Simulation::init_scratch_buffers()`, and `ThreadPool`. Keep `BrainGenome` / `BrainRuntimeState` / `BodyBlueprint` / `BodyState` fixed-capacity inline arrays.
4. **Strict closed-system matter conservation**: `dissolved_nutrient + plant_biomass + detritus + entity_biomass + micro_fauna_biomass` must remain constant across ticks (outside god-mode brushes) in both `FastParallel` and `StrictBitwise` modes. Keep `mouth_bite_energy_gain < cell_regen_energy_cost` to prevent energy exploits.
5. **Strict server lock ordering (`SimServer`)**: Never acquire `sim_mutex_` while holding `cmd_mutex_` or `outbox_mutex_`.
6. **Flat JSON WebSocket commands**: `parse_flat_json_object` in `src/net_utils.cpp` parses flat `{"key": scalar}` objects only — do not send nested JSON objects from `web/js/` to the server.

## Cross-File Change Checklists

Before finishing any change, verify all coupled locations (and run `./scripts/check.sh --invariants-only`):

- **Adding/modifying an `EntityPool` SoA field**: Update `include/cc/entity_pool.hpp` → `EntityPool::init()` → `EntityPool::spawn()` → **`EntityPool::copy_dense_entry()`** (swap-and-pop despawn silently corrupts state if missed!) → `src/persistence.cpp` (if persisted) → `Simulation::compute_state_hash()`.
- **Changing CPG / Forward Kinematics or Euler/Quat math**: Update `src/morphology.cpp` (`evaluate_segment_poses`), `src/wasm/client_core.cpp` (WASM 3D CPG FK), `web/js/math3d.js` (`evaluateCreatureFK`, `quatFromEulerYXZ`, `computeWaterBlend`), and shared constants in `include/cc/wire_format.hpp` identically.
- **Changing binary wire protocol v4 or enums (`OrganType`, `BiomeType`, `BiomeTarget`, `MapPreset`, `WeatherKind`, `WeatherMode`, `StartOrigin`, `FIELD_LAYER`)**: Update `include/cc/wire_format.hpp`, `include/cc/protocol.hpp`, `src/protocol.cpp`, `include/cc/wasm_client_core.hpp`, `src/wasm/client_core.cpp`, `web/js/wasm_bridge.js`, `web/js/protocol.js`, `tests/test_net_and_protocol.cpp`, and `tests/test_client_core.cpp`.
- **Adding a file under `web/`**: Add it to `CC_WEB_ASSETS` in `CMakeLists.txt` so `cc_embed_assets` compiles it into the binary (and never store generated `.wasm` inside `web/`).
- **Adding a `WorldConfig`, `SegmentGene`, `PhysiologyTraits`, or `Simulation` counter field**: Update `WorldConfig::validate()` (if config), `src/persistence.cpp` (`WorldPersistenceAccess`), `compute_state_hash()`, and `tests/test_persistence.cpp`.
- **Adding a test file under `tests/`**: Register it with `cc_add_test(...)` in `CMakeLists.txt`.

## Detailed Docs & Skills (Read On Demand)

- **Architecture, `simulation.cpp` landmarks, math & threading**: [docs/architecture.md](docs/architecture.md)
- **Wire protocol v4, WS/REST API, WASM core & Pixel-3D frontend**: [docs/protocol-and-frontend.md](docs/protocol-and-frontend.md)
- **Persistence v3 formats & subsystem change checklists**: [docs/persistence-and-invariants.md](docs/persistence-and-invariants.md)
- **Workspace skills (`.agents/skills/`)**: `verify-change`, `edit-simulation`, `edit-protocol-and-ui`
