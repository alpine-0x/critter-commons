# Critter Commons

High-performance, zero-dependency C++20 2D evolutionary artificial life simulation.

## Milestone 4 — Embedded Server & WebGL2 Frontend

Implemented components (building on Milestones 1–3):
- **Zero-Dependency HTTP/1.1 + RFC 6455 Binary WebSocket Server (`include/cc/net_utils.hpp`, `include/cc/server.hpp`, `src/net_utils.cpp`, `src/server.cpp`)**:
  - Built-in RFC 3174 SHA-1, RFC 4648 Base64, streaming masked/fragmented RFC 6455 WebSocket frame codec, HTTP/1.1 parser, and flat JSON command parser with zero third-party dependencies.
  - Non-blocking `poll()` network thread decoupled from the multi-threaded simulation loop via lock-minimal snapshot outbox, wakeup pipe, and per-client send-buffer backpressure (dropping stale deltas and seamlessly resyncing via keyframe).
  - Build-time asset embedding (`src/embed_assets.cpp`, `include/cc/embedded_assets.hpp`) compiling the `web/` ES Modules directly into the single `critter_commons` binary (with optional `--web-dir` disk override).
  - REST persistence endpoints: `GET /api/world/download`, `POST /api/world/upload`, `GET /api/genome/export?id=<id>`, `POST /api/genome/import?x=<x>&y=<y>`, and `GET /api/status`.
- **Binary Delta Wire Protocol (`include/cc/protocol.hpp`, `src/protocol.cpp`, `web/js/protocol.js`)**:
  - `MSG_WORLD_INIT (0x01)` (world config, topology, rock mask, elevation, quantized curl flow), `MSG_FRAME_DELTA (0x02)` (per-client delta-compressed removed IDs, structurally changed hex-cell layouts, moving/changed kinematics, and active latch tethers), and `MSG_FIELD_SNAPSHOT (0x03)` (bitmask-filtered quantized `R8` field layers).
  - Structured JSON telemetry for deep Linear GP inspection, ecology/trophic analytics history, and phylogeny clade tracking.
- **Self-Contained WebGL2 + Canvas2D Browser UI (`web/index.html`, `web/styles.css`, `web/js/*.js`)**:
  - **Multi-Layer WebGL2 Viewport (`web/js/renderer.js`)**: Smooth pan/zoom/touch-pinch with toroidal wrap tiling, instanced SDF hex-cell rendering with distinct procedural glyphs for all 12 cell types, active coloration/glow, damage/dormancy/spore cues, latch tethers, and toggleable overlays for Biomes, Nutrients, Temperature, 2D Currents, 3-Channel Pheromones, and Eye Vision Cones/Rays.
  - **Deep Creature & GP Debugger (`web/js/inspector.js`)**: Click-to-select & follow camera, interactive Canvas2D hex-lattice anatomy & per-cell HP diagram, physiology traits, disassembled Linear GP bytecode, and live 64-register bank visualizer (`Sensors`, `Memory`, `Outputs`).
  - **Live Ecology & Phylogeny Analytics (`web/js/charts.js`)**: Real-time HiDPI charts for population/states, matter/biomass conservation, 6-guild trophic breakdown, evolved trait trends, and interactive clade lineage tree + species locator table.
  - **God-Mode Sandbox Controls (`web/js/app.js`)**: Play/Pause/Step/Speed & uncapped Turbo Fast-Forward, interactive map brushes (`+Rock`, `-Rock`, `Nutrient`, `Plant`, `Detritus`, `Heat`, `Cold`, `Pheromone 0/1/2`, `Spawn`, `Mutate`, `Cull`), live climate & evolution sliders, extinction cull, world generator, and `.ccworld` / `.ccgenome` save/load/import/export.

## Milestone 3 — Linear GP VM, Genetics, Speciation & Persistence

Implemented components (building on Milestones 1 & 2):
- **Linear GP Register-Based Bytecode VM (`include/cc/gp_vm.hpp`, `src/gp_vm.cpp`)**:
  - Packed 8-byte `GpInstruction` format in flat per-entity arrays (`kMaxGpInstructions = 64`, bounded `kMaxVmSteps = 96`, zero per-tick heap allocations, NaN/Inf/div-by-zero safe).
  - 64-register architecture: 32 read-only sensor registers (`S_ENERGY`..`S_CLOCK_COS` including local-frame water current, 3-channel pheromone concentrations & gradients, Eye vision, touch/latch, neighbor count, biological clock), 16 persistent memory registers (`M0`..`M15`), and 16 actuator outputs (`O_THRUST`..`O_REPRO_SEX`).
  - Full opcode set (arithmetic, math/trig/clamp/sqrt/tanh, comparisons, `Select`, bounded relative branches, Q8.8 bitwise & `Step`/`Pulse` signal ops), human-readable disassembler (`disassemble_program`), non-mutating live register evaluator (`Simulation::evaluate_entity_gp_debug`), and primordial archetype GP programs.
- **Dual GA + Linear GP Genetics & Phylogeny (`include/cc/genetics.hpp`, `src/genetics.cpp`)**:
  - `Genome` combining `BodyBlueprint`, `PhysiologyTraits` (including `offspring_energy_share`, `mating_preference`, and evolvable `mutation_rate`), and `GpProgram`.
  - Symmetry-preserving structural & point blueprint mutations, log-normal self-adapting trait mutations, GP point/insertion/deletion/duplication/swap mutations, spatial blueprint crossover, trait interpolation/recombination, and two-point GP block crossover.
  - Symmetric genetic distance metric (`compute_genome_distance`) and `PhylogenyTracker` clade lineage registry (genetic-distance clustering with daughter-clade grouping, births/deaths/peak population/extinction tracking).
- **Hybrid Reproduction, Speciation & Abiogenesis (`src/simulation.cpp`)**:
  - Replaced Milestone 2 heuristics with live Linear GP VM execution (preserving `kEntityFlagManualControl` for tests).
  - Matter-conserving asexual budding, mutated `SporeSac` propagules, sexual GA+GP crossover mating (within `mating_distance_threshold` at reduced per-parent energy cost, biased by `mating_preference`), and configurable soft abiogenesis floor (`--abiogenesis-floor`) drawing seed biomass strictly from dissolved nutrients.
- **Versioned Compact Binary Persistence (`include/cc/persistence.hpp`, `src/persistence.cpp`)**:
  - `.ccworld` (`CCWD` v1) full deterministic world snapshots (config, counters, generational `EntityPool`, GP brains/memory, `FieldGrid`, `PhylogenyTracker`) with FNV-1a checksum and full invariant validation, preserving bitwise-identical continuation across GCC/Clang and non-power-of-two grids.
  - `.ccgenome` (`CCGN` v1) portable single-creature/species genome export/import.

## Milestone 2 — Multi-Cell Rigid Physics & Ecology

Implemented components (building on Milestone 1):
- **Hex-Lattice Morphology & Body Builder (`include/cc/morphology.hpp`, `src/morphology.cpp`)**:
  - Axial `(q, r)` blueprints up to `32` cells with optional bilateral symmetry, idempotent BFS sanitization from `Core (0, 0)`, and 6 primordial archetype blueprints covering all 12 cell types.
  - Dynamic rigid-body properties (`recompute_body_physics`): mass, center of mass (CoM), parallel-axis moment of inertia, drag, bounding radius, capacities, and CoM-preserving shifts on growth/severing.
  - Cell-by-cell developmental growth (`find_next_growth_cell`), per-cell HP/regeneration, severing, and BFS disconnection pruning (`prune_disconnected_cells`).
- **All 12 Cell Types & Whole-Body Mechanics (`src/simulation.cpp`, `include/cc/entity_pool.hpp`)**:
  - **Core**: `Core`, `Mouth` (diet-tuned grazing/scavenging/biting), `Spike` (velocity/mass-scaled puncture), `Armor` (damage reduction + mass/drag trade-off), `Muscle` (directional thrust, `r × F` CoM torque, differential steering), `Eye` (directional vision cone with per-target LOS rock occlusion & biome camouflage contrast), `Photosynthesizer`, `Fat`.
  - **Specialized**: `Venom` (contact/bite toxin + `toxin_resistance`), `PheromoneGland` (3-channel emission), `Grip` (rock anchoring against currents OR living host latch & energy/biomass siphon), `SporeSac` (current-drifting 1-cell propagules that germinate in favorable conditions).
  - **Whole-Body**: `Active Coloration & Signaling` and `Dormancy / Torpor`.
- **Rigid-Body Narrowphase & Exact Rock/Wall Containment (`src/simulation.cpp`, `src/field_grid.cpp`)**:
  - Bounding-circle broadphase → per-cell narrowphase impulse/separation physics, exact multi-cell circle-vs-rock-tile-AABB containment (for interior rocks and Bounded walls), and strictly conservative upwind flow advection for dissolved nutrients and detritus.

## Milestone 1 — Core Engine & Deterministic Loop

Implemented components:
- **CMake C++20 Scaffold**: Zero external dependencies (`-Wall -Wextra -Wpedantic -ffp-contract=off`), out-of-source build enforcement redirecting artifacts to the VM's local `ext4` cache (`$HOME/.cache/projects/...`).
- **Deterministic PRNG (`include/cc/rng.hpp`)**: SplitMix64 seed expansion/derivation (`derive_seed`) + Xoshiro256++ with unbiased integer ranges, dyadic floats, and normal sampling.
- **Pre-allocated SoA Entity Pool (`include/cc/entity_pool.hpp`)**: Cache-friendly Structure-of-Arrays buffers with generational `EntityHandle`s, O(1) swap-and-pop despawn, and zero per-tick heap allocations.
- **Zero-Alloc CSR Spatial Hash (`include/cc/spatial_hash.hpp`)**: Flat counting-sort broadphase supporting both `Toroidal` (wrap-around) and `Bounded` topologies without duplicate cell visits or overflow on large query radii.
- **Environmental Field Grids (`include/cc/field_grid.hpp`)**:
  - Seamless periodic multi-octave procedural biomes, depth-based light attenuation, temperature gradients, and rock barriers.
  - Day/night and seasonal cycles.
  - Strictly matter-conserving dissolved nutrient ↔ plant biomass ↔ detritus cycle with symmetric zero-flux diffusion across rock barriers and bounded walls.
  - Divergence-free curl-noise 2D water current field.
  - 3-channel double-buffered diffusing & decaying pheromone grids with bilinear sampling and gradients.
- **Two-Phase Deterministic Parallel Loop (`include/cc/thread_pool.hpp`, `include/cc/simulation.hpp`)**:
  - Persistent zero-allocation fork-join `ThreadPool`.
  - Phase 1 (Parallel Read/Compute) + Phase 2 (Canonical Ordered Commit) guaranteeing bitwise-identical state across 1..N threads.
- **Headless CLI & Scaling Benchmark (`src/main.cpp`)**.

## Building & Testing

Always build outside the `virtiofs` workspace into `$HOME/.cache/projects/...` using `scripts/build.sh`:

```bash
# Release build (GCC 14) + full CTest suite
./scripts/build.sh --release

# Clang 19 Release build + tests
./scripts/build.sh --clang --release

# Debug build with ASan + UBSan
./scripts/build.sh --asan

# Debug build with ThreadSanitizer
./scripts/build.sh --tsan
```

## Running Interactive Server Mode (WebGL2 Browser UI)

```bash
BUILD_DIR="$(./scripts/build.sh --release --print-build-dir)"

# Start embedded HTTP + binary WebSocket server on port 8080 (open http://localhost:8080/ in browser)
"$BUILD_DIR/critter_commons" --serve --port 8080 --entities 1500

# Resume a saved .ccworld interactively (starting paused)
"$BUILD_DIR/critter_commons" --serve --port 8080 --load-world /tmp/run.ccworld --paused
```

## Running the Headless CLI & Benchmark

```bash
BUILD_DIR="$(./scripts/build.sh --release --print-build-dir)"

# Run thread scaling & cross-thread determinism benchmark
"$BUILD_DIR/critter_commons" --benchmark --entities 4000 --ticks 500

# Run with periodic telemetry, abiogenesis floor, disassembly, persistence & determinism check
"$BUILD_DIR/critter_commons" --entities 4000 --ticks 1000 --report-every 200 \
  --abiogenesis-floor 50 --disassemble-top \
  --save-world /tmp/run.ccworld --export-genome /tmp/top.ccgenome --verify-determinism

# Resume from a saved .ccworld snapshot
"$BUILD_DIR/critter_commons" --load-world /tmp/run.ccworld --ticks 500
```
