# Critter Commons 3D

**An open-source 3D artificial-life sandbox where articulated creatures evolve, swim, walk, fly, hunt, herd, and learn across living continents — right in your browser.**

<p align="center">
  <img src="docs/media/gameplay.gif" alt="Critter Commons 3D live isometric gameplay showing articulated creatures crawling, swimming, and flying across a sunlit river valley" width="864" />
</p>

## Overview

Critter Commons 3D is an evolutionary ecosystem simulator inspired by classic 1990s Maxis sandboxes like *SimLife* and *SimEarth*, reimagined in crisp Isometric Pixel-3D at massive scale.

Generate an eroded continent, archipelago, river delta, or volcanic atoll, seed it with primitive organisms — or start all life in the sea and let it conquer land and sky — and watch natural selection unfold in real time. Every creature grows a physical, multi-segmented 3D body powered by an evolving neural network that can also adapt during its lifetime. Nothing is scripted: gaits, grazing herds, cooperative hunting packs, courtship displays, flight, scavenging, and new species all emerge from physics, ecology, and competition inside a closed, matter-conserving world.

You can watch your world evolve like a living terrarium, click any creature to inspect its 3D anatomy and live firing brain, or intervene with god-mode brushes to sculpt terrain, reshape the climate, introduce mutants, and save or share worlds and evolved genomes.

## Screenshots

| Multi-Biome Living World | 3D Creature Anatomy & Vision |
| :---: | :---: |
| ![Isometric Pixel-3D world overview](docs/media/world-overview.png) | ![3D Limb Tree and creature inspector](docs/media/creature-inspector.png) |
| **Plastic CTRNN Brain & Drives** | **Live Ecology & Clade Analytics** |
| ![Live Plastic CTRNN neural network and homeostatic drives](docs/media/creature-brain.png) | ![Real-time population, matter conservation, and trophic charts](docs/media/ecology-analytics.png) |

## Key Features

- **Eroded 3D Worlds & Dynamic Weather** — Generate 6 distinct landform presets (`continent`, `archipelago`, `river_delta`, `volcanic_atoll`, `alpine_lakes`, `canyon_oasis`) across 11 biomes, complete with hydraulic erosion, flowing rivers, tides, day/night and seasonal cycles, and moving weather fronts (rain, fog, thunderstorms, snow, and droughts).
- **Articulated 3D Bodies & 18 Organ Types** — Creatures evolve branching skeletons of up to 24 segments with developmental growth, bilateral symmetry, and 18 functional organs: muscles, wings, eyes, mouths, spikes, armor, fat reserves, photosynthesizers, venom, pheromone glands, gripping appendages, spore sacs, vocal sacs, ears, bio-launchers (webs, ink clouds, spit venom), electro-stun organs, and bioluminescent crests.
- **Brains That Evolve & Learn** — Each organism is controlled by a sparse, plastic neural network paired with explicit homeostatic drives (hunger, fear, mating, sociality, fatigue) and per-joint central pattern generators (CPGs) that produce emergent swimming, crawling, walking, hopping, and flapping or gliding flight.
- **Closed-System Ecology & Social Behavior** — Nutrients, plants, basal micro-fauna swarms (insects, beetles, zooplankton), carcasses, incubating eggs, and food caches all obey strict matter conservation. Creatures form herds and hunting packs, establish dominance hierarchies, emit acoustic alarm and courtship calls, and care for offspring.
- **Isometric Pixel-3D Field Workstation** — Explore your simulation through a retro Maxis-style WebGL2 interface with 1px depth/ID ink outlines, Bayer dithering, orthographic isometric and perspective cameras, live 3D anatomy & neural-circuit debuggers, phylogeny clade trees, and interactive terrain-sculpting and climate tools.
- **Portable Worlds & Species** — Save and reload entire worlds (`.ccworld`) or export and drop individual evolved creatures (`.ccgenome`) into brand-new ecosystems.

## Technical Overview

Critter Commons 3D is built from scratch with **zero external runtime dependencies** — just C++20, POSIX threads/sockets, WebAssembly, and vanilla WebGL2 ES Modules compiled into a single self-contained binary.

- **High-Scale C++20 Simulation Core** — Pre-allocated Structure-of-Arrays (SoA) entity, object, effect, and micro-fauna pools with zero hot-loop heap allocations, sparse parallel CSR spatial hashing, adaptive 3-tier simulation LOD, and a lock-free `FastParallel` stepper capable of simulating tens of thousands of living organisms. An opt-in `--deterministic` (`StrictBitwise`) mode guarantees bitwise-identical state across thread counts and compilers.
- **Plastic CTRNN & 3D Limb-Impulse Physics** — Fixed-capacity continuous-time recurrent neural networks (64 inputs, 20 hidden neurons, 28 outputs, up to 192 synapses with 3-factor Hebbian plasticity) drive 3D segment-tree forward kinematics, limb-terrain/water impulse locomotion, aerodynamics, and line-of-sight 3D vision cones.
- **Embedded Server, Binary Protocol v4 & Freestanding WASM Client** — A built-in HTTP/1.1 + RFC 6455 WebSocket server streams zoom- and viewport-culled binary deltas (`Wire Protocol v4`) and localized terrain patches directly to a freestanding `wasm32` C++20 client core (`-nostdlib -msimd128`). The WASM module handles packet decoding, SIMD frustum culling, 60 FPS creature kinematics, terrain chunk meshing, and VBO packing for the WebGL2 renderer.
- **Further Reading** — Deep-dive contributor docs live in [docs/architecture.md](docs/architecture.md), [docs/protocol-and-frontend.md](docs/protocol-and-frontend.md), and [docs/persistence-and-invariants.md](docs/persistence-and-invariants.md).

## Build & Run

### Requirements

- Linux / POSIX environment
- **CMake 3.20+**
- **GCC 14+** or **Clang 19+** (C++20)
- **Clang + `wasm-ld`** (`/usr/bin/clang++`, `/usr/bin/wasm-ld`) to build the embedded `wasm32` client core
- Any modern **WebGL2-capable browser** (plus optional `python3` and `node` for CLI/JS tests)

### Quick Start

In-source CMake builds are disabled; use `scripts/build.sh` to build out-of-source and run the test suite:

```bash
# Build Release binary (with embedded WASM + WebGL2 UI) and run CTest
./scripts/build.sh --release

# Launch the interactive server and open http://localhost:8080/ in your browser
"$(./scripts/build.sh --release --print-build-dir)/critter_commons" --serve --port 8080
```

### Launch Examples

```bash
BIN="$(./scripts/build.sh --release --print-build-dir)/critter_commons"

# Start an Aquatic-Origin evolutionary run on a Volcanic Atoll
"$BIN" --serve --port 8080 --entities 2000 --preset volcanic_atoll --origin aquatic

# Generate a custom biome world with dynamic weather
"$BIN" --serve --port 8080 --preset archipelago --biome diverse --weather dynamic

# Resume a saved .ccworld snapshot interactively (starting paused)
"$BIN" --serve --port 8080 --load-world /tmp/world.ccworld --paused

# Run a headless simulation, save snapshot, and export the top evolved genome
"$BIN" --entities 2000 --ticks 1000 --preset continent --report-every 200 \
  --save-world /tmp/world.ccworld --export-genome /tmp/top.ccgenome

# Run the multi-core scaling & determinism benchmark
"$BIN" --benchmark --entities 1000 --ticks 500 --preset archipelago --verify-determinism
```

Run `"$BIN" --help` for all CLI flags (world size, grid resolution, weather modes, abiogenesis floor, deterministic mode, etc.).

### Controls

| Input | Action |
| :--- | :--- |
| **Left-Click** / **Drag** | Inspect creature / pan camera (or paint with active god-mode brush) |
| **Right-Drag** / **Scroll** | Orbit & tilt 3D camera / zoom in & out |
| **WASD** / **Arrow Keys** | Pan across the world |
| **Q** / **E** | Snap isometric angle ±45° (hold to orbit smoothly) |
| **P** / **V** / **F** | Toggle Ortho/Perspective / Top-Down view / Fit World |
| **Space** / **`.`** / **C** | Play & Pause / Step 1 tick / Follow selected creature |

### Running Verification Checks

```bash
# Static cross-file invariants, JS tests, GCC Release build, and full CTest suite
./scripts/check.sh

# Full pre-merge sweep (GCC, Clang, ASan/UBSan, TSan, and cross-compiler determinism)
./scripts/check.sh --full
```

## License

Released under the [MIT License](LICENSE).
