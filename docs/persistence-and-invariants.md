# Persistence v3 & Multi-File Invariant Checklists

Read this document when adding or modifying fields in `EntityPool`, `WorldConfig`, `BodyBlueprint`/`SegmentGene`, `PhysiologyTraits`, `BrainGenome`, `FieldGrid`, `PhylogenyTracker`, or `Simulation`.

## 1. Binary Persistence Formats (`include/cc/persistence.hpp`, `src/persistence.cpp`)

- **`.ccworld`**: Magic `CCWD` (`0x44574343U`), `kWorldFormatVersion = 3U`.
  - Fixed 32-byte header + little-endian payload + FNV-1a 64-bit integrity checksum.
  - Serializes: `WorldConfig` (including `biome_target`, `enable_weather`, `weather_mode`, `weather_intensity`, `determinism_mode`, `perception_stride_ticks`, `field_step_interval_ticks`, `enable_sim_lod`, `brain_cruise_stride_ticks`, `fk_cruise_stride_ticks`), simulation tick & telemetry counters, `EntityPool` (including slot generations, free-list metadata, `BrainGenome`, and Q3.12 `int16_t live_weights_q[192]` in `BrainRuntimeState`), `MicroFaunaPool`, `FieldGrid` (heightfield, rock, base temp, geothermal, dynamic matter/pheromone layers, and `WeatherState` with up to 3 active `WeatherFront`s — derived layers recomputed via `recompute_derived_layers_for_load()`), and `PhylogenyTracker`.
  - Uses `friend struct WorldPersistenceAccess` in `EntityPool`, `FieldGrid`, and `Simulation` to save/restore internal state without breaking encapsulation.
  - Round-trip invariant: in `DeterminismMode::StrictBitwise`, `save_world` → `load_world` → `step_n(K)` must produce the **exact same `compute_state_hash()`** as continuing directly.
- **`.ccgenome`**: Magic `CCGN` (`0x4E474343U`), `kGenomeFormatVersion = 3U`.
  - Serializes `GenomeFileData`: `species_id`, `generation`, `name`, `BodyBlueprint` (`SegmentGene` array), `PhysiologyTraits`, `BrainGenome`.

## 2. Subsystem Change Checklists

### A. Adding a Field to `EntityPool` (SoA)
`EntityPool::despawn_dense()` uses O(1) swap-and-pop via `copy_dense_entry(dst, src)`. Forgetting to copy a persistent SoA vector causes silent cross-entity state corruption after the first death!

1. `include/cc/entity_pool.hpp`: Declare `std::vector<T> field_name;` (and `EntitySpawnDesc` field if configurable at spawn).
2. `src/entity_pool.cpp`:
   - `EntityPool::init()`: `field_name.assign(capacity, default_val);`
   - `EntityPool::spawn()`: initialize `field_name[idx]`.
   - `EntityPool::copy_dense_entry()`: **`field_name[dst] = field_name[src];`** (checked statically by `scripts/check_invariants.py`!).
   - `EntityPool::sync_body_scalars()` if derived from `BodyState`.
3. `src/persistence.cpp`: Serialize & deserialize in `.ccworld` v2 if the field is persistent state (not Phase-1 scratch).
4. `src/simulation.cpp`: Include in `compute_state_hash()` if persistent state.
5. `tests/test_entity_pool.cpp` & `tests/test_persistence.cpp`: Verify swap-and-pop preservation and `.ccworld` round-trip.

### B. Adding a Field to `WorldConfig`
1. `include/cc/config.hpp`: Add field with safe default AND add bounds/finiteness check in `WorldConfig::validate()`.
2. `src/persistence.cpp`: Serialize & deserialize in `write_world_config` / `read_world_config`.
3. `src/simulation.cpp`: Include in `compute_state_hash()`; if live-editable, also wire `LiveClimateUpdate` + `apply_live_climate()` + `FieldGrid::sync_live_config()`.
4. `src/protocol.cpp` & `web/js/protocol.js`: Only if the frontend needs it in `MSG_WORLD_INIT` or `set_climate`.
5. `src/main.cpp`: Only if exposed as a CLI flag.

### C. Adding or Changing `SegmentGene` / `PhysiologyTraits`
1. `include/cc/morphology.hpp` & `src/morphology.cpp`: Add field, physical bounds constants, `sanitize_segment()` or `sanitize_traits()`, and `recompute_body_physics()` / `evaluate_segment_poses()`.
2. `src/genetics.cpp`: Update `mutate_blueprint()`/`mutate_traits()`, `crossover_blueprints()`/`crossover_traits()`, `compute_*_distance()`, and `hash_genome()`.
3. `src/persistence.cpp`: Update genome & world serializers.
4. If visually relevant to 3D FK or rendering: update `SnapshotSegment` (`include/cc/protocol.hpp`, `src/protocol.cpp`), `web/js/protocol.js`, and `web/js/math3d.js::evaluateCreatureFK()`.

### D. Adding a `GpOpcode` or `GpReg`
1. `include/cc/gp_vm.hpp`: Update `GpOpcode` (before `Count`) or `GpReg` (keep total = 64: `[0..31]` read-only sensors, `[32..47]` persistent memory, `[48..63]` outputs; keep `sizeof(GpInstruction) == 8`).
2. `src/gp_vm.cpp`: Update `execute_gp_program()`, `sanitize_program()`, `gp_opcode_name()`, `gp_register_name()`, `disassemble_instruction()`, and `actuators_from_gp_outputs()` (if output).
3. `src/simulation.cpp`: Update `build_sensor_inputs()` (if sensor) or actuator handling in Phase 1/2 (if output).
4. `tests/test_gp_vm.cpp`: Add unit tests for new opcode/register, NaN/Inf safety, and disassembly.

### E. Changing Enums (`OrganType`, `BiomeType`, `BiomeTarget`, `MapPreset`, `WeatherKind`, `WeatherMode`, `StartOrigin`, `ArchetypeKind`)
1. C++ definitions: `include/cc/types.hpp`, `include/cc/field_grid.hpp`, `include/cc/morphology.hpp`.
2. C++ tables/switches: `organ_spec()` / `organ_type_name()` / `archetype_name()` in `src/morphology.cpp`, `WorldConfig::validate()` in `include/cc/config.hpp`, `src/field_grid.cpp`, `src/main.cpp`, `src/server.cpp`.
3. Frontend tables: `CELL_NAMES`, `CELL_COLORS`, `BIOME_NAMES`, `BIOME_TARGETS`, `MAP_PRESETS`, `WEATHER_NAMES`, `WEATHER_MODES`, `START_ORIGINS` in `web/js/protocol.js` (verified by `scripts/check_invariants.py`), plus rendering/meshes in `web/js/renderer.js` and `web/js/inspector.js`.
