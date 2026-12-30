# Wire Protocol v4, WASM Client Core, Server API & Pixel-3D Frontend

Read this document when editing `include/cc/wire_format.hpp`, `include/cc/protocol.hpp`, `src/protocol.cpp`, `src/server.cpp`, `src/net_utils.cpp`, `include/cc/wasm_client_core.hpp`, `src/wasm/client_core.cpp`, or anything under `web/`.

## 1. Binary WebSocket Protocol v4 (`kWireProtocolVersion = 4`)

All multi-byte values are **little-endian**. Every binary message starts with `[msg_type: u8, version: u8, ...]`.
Shared freestanding contract: `include/cc/wire_format.hpp`.
C++ encoder: `src/protocol.cpp` (`DeltaEncoderState`).
Client decoder: `src/wasm/client_core.cpp` (invoked from JS via `web/js/wasm_bridge.js` and `web/js/protocol.js`).

### Message Types (`WireMsgType` / `WIRE_MSG`)
- **`0x01` `WorldInit`** (`104 B` header + `7 * gw * gh` grid payload): World dimensions (default `4096×4096`, `256×256` grid), topology, `cfg_flags` (`eco=1, repro=2, social=4, weather=8`), `map_preset`, `start_origin`, `biome_target` (`+42`), `weather_mode` (`+43`), `sea_level`, `terrain_height_scale`, `max_flow`, climate/ecology config, `weather_intensity` (`+100..103`), followed by grid layers (`n = gw * gh`):
  - `heightU16` (`u16[n]`), `biome` (`u8[n]`, 11 biomes `0..10`), `moisture` (`u8[n]`), `riverFlux` (`u8[n]`), `flowVx` (`i8[n]`), `flowVy` (`i8[n]`).
- **`0x02` `FrameDelta`**: Per-client camera-AOI, zoom-level, and viewport-AABB filtered delta-compressed frame (`DeltaEncoderState` indexed by `uint32_t slot`). `76 B` header (`+0..47`: `sim_flags`, `speed_x10`, `tick`, `frame_seq`, `world_epoch`, `measured_tps`, `global_sunlight`, `global_temp_offset`, `day_phase`, `season_phase`, `alive_count`, `sea_level_z`; `+48..75`: `weather_kind`, `weather_flags`, `precip_u8`, `cloud_u8`, `fog_u8`, `lightning_u8`, `wind_vx_i8`, `wind_vy_i8`, `front_cx`, `front_cy`, `front_rx`, `front_ry`, `front_angle` — sampled at camera center) followed by nine sections in exact order:
  - **Section A (Removed Near-AOI Slots)**: `removed_count: u32`, then `slot: u32` (`4 B` each).
  - **Section B (Added / Structurally Changed Near-AOI)**: `struct_count: u32`, each entity = `32 B` header (`slot: u32`, `id: u64`, `species_id: u32`, `com_x/y/z: f32`, `grown_count: u8`, `bound_rad_x10: u8`, `pattern_byte: u8`, `pad: u8`) + `grown_count * 24 B` `SnapshotSegment`.
  - **Section C_Near (Near-AOI 3D Kinematics & Visuals, `<= 12,288`)**: `kin_count: u32`, `40 B` per entity:
    - `+0..3`: `slot: u32`
    - `+4..19`: `x, y, z, gait_phase: f32`
    - `+20..25`: `yaw_q, pitch_q, roll_q: i16` (`[-32767..32767] -> [-pi, pi]`)
    - `+26..29`: `gait_drive_i8, turn_i8, pitch_jump_i8, limb_action_i8: i8` (`[-127..127] -> [-1, 1]`)
    - `+30..32`: `r, g, b: u8`
    - `+33`: `glow4_ef4: u8` (`glow_q4 | (effect_flags << 4)`)
    - `+34`: `flags_grpBit: u8` (`(flags & 0x3F) | in_group_bit6`)
    - `+35`: `hp_u8: u8`
    - `+36..37`: `group_id16: u16` (non-zero 16-bit fold when `group_id != 0`)
    - `+38`: `social_packed: u8` (`bits 0..1` sex, `bits 2..4` role [4=Alpha], `bit 5` alarmed, `bit 6` sparring, `bit 7` feeding)
    - `+39`: `ingest3_disp3_voc2: u8` (`ingest_q3 | (display_q3 << 3) | (vocal_q2 << 6)`)
  - **Section C_Macro (Far-Field Continental Impostors)**: `macro_count: u32`, then (when `sim_flags & kFrameFlagHasMacro`) `8 B` per macro organism:
    - `+0..3`: `x_q: u16`, `y_q: u16` (`[0..65535] -> [0, world_width/height]`)
    - `+4..5`: `z11_yaw5: u16` (`z_q11` over `[0, max_z_wire]` | `(yaw_q5 << 11)`)
    - `+6..7`: `rgb444_rad3_flag1: u16` (`r4 | (g4 << 4) | (b4 << 8) | (rad3 << 12) | (dormant << 15)`, `radius = 1.5 + rad3 * 2.0`)
  - **Section D (Active Latches)**: `latch_count: u32`, `33 B` per latch (`id: u64`, `ax,ay,az,bx,by,bz: f32`, `latch_type: u8`).
  - **Section E (Social Links)**: `social_link_count: u32`, `33 B` per link (`src_id: u64`, `ax,ay,az,bx,by,bz: f32`, `link_type: u8`).
  - **Section F (Viewport-Culled Micro-Fauna, `<= 16,384`)**: `micro_count: u32`, `8 B` per micro-fauna (`x_q, y_q, z_q: u16`, `yaw_i8: i8`, `guild_phase: u8`).
  - **Section G (World Effects)**: `effect_count: u32`, `36 B` per effect (`kind, flags, age_frac_u8, r, g, b: u8`, `pad: u16`, `x,y,z,bx,by,bz,radius: f32`).
  - **Section H (World Objects)**: `obj_count: u32`, `32 B` per object (`id: u32`, `kind, flags, progress_u8, r, g, b: u8`, `biomass_x100: u16`, `x,y,z,radius,aux: f32`).
- **`0x03` `FieldSnapshot`** (`20 B` header): Bitmask-filtered grid layers (`FIELD_LAYER` bits `0..7`: `ov_w, ov_h` overlay bytes downsampled to `<= 256×256` on continental grids, plus optional `kFieldLayerTerrain` with `max_flow: f32` + `7 * gw * gh` bytes).
- **`0x04` `TerrainPatch`** (`24 B` header): Localized sub-rectangle `[x0, y0, rw, rh]` (`u16` each) + `max_flow: f32` + `7 * rw * rh` patched terrain bytes after live god-mode terrain sculpting.

### Zoom-Scale Macro Promotion & Server-Side Viewport-AABB Culling
- `ClientViewState` carries `cam_x/y/z`, `aoi_radius`, `selected_id`, plus `px_per_unit`, `has_bounds`, and `view_min_x/y`, `view_max_x/y` (updated lock-free on `net_thread_` via `set_view`).
- **Zoom-Out Macro Promotion**: When `view.has_view && view.px_per_unit < 0.20f`, `DeltaEncoderState::encode_delta()` clamps `effective_aoi_r = 0.0f` and promotes all visible organisms to `Section C_Macro`, keeping only `view.selected_id` in Near-AOI (`Section C_Near`).
- **Server-Side Viewport-AABB Culling**: `in_view_bounds()` filters `Section C_Macro` and `Section F` (decoding quantized `x_q, y_q` before striding/capping to `kMaxStreamMicroFauna = 16,384`), supporting both `Topology::Bounded` and `Topology::Toroidal` wrap-around.

### Shared Constants (`include/cc/wire_format.hpp`)
Both backend (`src/protocol.cpp`) and WASM client core (`src/wasm/client_core.cpp`) include `include/cc/wire_format.hpp` directly:
- `kWireProtocolVersion = 4U`, `kMaxNearStreamEntities = 12288U`, `kMaxStreamMicroFauna = 16384U`, `kMaxFieldOverlayDim = 256U`
- Quantization bounds: `kWireSegLenMax = 14.0f`, `kWireSegRadMax = 5.5f`, `kWireCpgFreqMax = 4.0f`, `kWireCpgWaterScaleMax = 2.5f`, `kWireCpgAmpMax = 1.25f`
- Shared FK constants (`kWireMaxBodySegments = 24U`, `kWireCpgTurnScale = 0.85f`, `kWireCpgRudderScale = 0.35f`, `kWireCpgLiftTurnScale = 0.70f`, `kWireGpChannel1PitchScale = 0.65f`, `kWireGpChannel2PitchScale = 0.55f`, `kWireGpChannel2YawScale = 0.45f`, `kWireJointPitchMin/Max = ±1.45f`, `kWireJointYawMin/Max = ±1.80f`).

> `scripts/check_invariants.py` verifies `wire_format.hpp`, `wasm_client_core.hpp`, `wasm_bridge.js`, `protocol.js`, `math3d.js`, `inspector.js`, and enum table lengths automatically.

## 2. Freestanding `wasm32` C++20 Client Core (`src/wasm/client_core.cpp`)

- **Build & Embedding**: Compiled out-of-source by CMake via `/usr/bin/clang++` + `/usr/bin/wasm-ld` (`--target=wasm32-unknown-unknown -std=c++20 -nostdlib -fno-exceptions -fno-rtti -ffast-math -msimd128 -O3 -Wl,--no-entry -Wl,--export-dynamic -Wl,--initial-memory=20971520`) to `${CMAKE_CURRENT_BINARY_DIR}/generated/wasm/client_core.wasm` (never inside `web/`), then embedded by `cc_embed_assets` at `/wasm/client_core.wasm` (`Content-Type: application/wasm`).
- **Zero Imports & Native Testability**: Provides freestanding math (`cc_sqrtf`, `cc_sinf`, `cc_cosf`, `cc_atan2f`, `cc_expf`, `cc_fmodf`, etc. with full `2π` reduction), IEEE-754 bit-level finiteness checks safe under `-ffast-math`, unaligned byte-safe wire reads, `wasm_simd128` frustum culling with scalar fallback, and compiles natively under GCC/Clang (`test_client_core`, ASan/UBSan, TSan).
- **Pre-Allocated Linear Arena (`cc_wasm_init`)**: Allocates flat pools once (`NearSlotPool` `131,072` sparse → `12,288` dense × 24 `24 B` `WireSegment`s, `MacroSoA` `131,072`, `MicroSoA` `16,384`, `FloraChunkPool`, `WorldObjectList`, `WorldEffectList`, `LatchList`, `SocialLinkList`, `TerrainGrid` + RGBA textures + `chunk_dirty` bitset) and fixed-cap VBO output slices — **zero allocations during `FRAME_DELTA` or `cc_wasm_build_frame()`**.
- **Exported C ABI (`include/cc/wasm_client_core.hpp`)**: `cc_wasm_init`, `cc_wasm_packet_buf_ptr`, `cc_wasm_scratch_ptr`, `cc_wasm_ingest_packet`, `cc_wasm_get_last_error`, `cc_wasm_set_brush_state`, `cc_wasm_set_vision_state`, `cc_wasm_build_frame`, `cc_wasm_get_frame_desc` (`WasmFrameDescriptor`, `400 B` on `wasm32`, including weather & target-biome fields at `+340..+399`), `cc_wasm_is_terrain_chunk_dirty`, `cc_wasm_build_terrain_chunk_mesh` (`64×64` terraced chunks at stride LOD `0/1/2`, `20 B/vert`), `cc_wasm_get_eco/phero/height_rgba_ptr`, `cc_wasm_clear_tex_dirty`, `cc_wasm_sample_height`, `cc_wasm_raycast_terrain`, `cc_wasm_get_entity_pose`.
- **JS Bridge (`web/js/wasm_bridge.js`)**: Instantiates `/wasm/client_core.wasm`, refreshes cached typed array views (`U8`, `U16`, `I32`, `U32`, `F32`) automatically on `memory.buffer` growth, and exposes `WasmClientCore` / `wasmCore`.

## 3. Server HTTP & WebSocket API (`src/server.cpp`)

### HTTP Endpoints
- `GET /ws` — RFC 6455 WebSocket upgrade.
- `GET /api/status` — JSON server/sim status summary.
- `GET /api/world/download` — Downloads live `.ccworld` v3 binary snapshot.
- `POST /api/world/upload` — Uploads `.ccworld` v3 binary snapshot and resets `world_epoch_`.
- `GET /api/genome/export?id=<entity_id>` — Exports `.ccgenome` v3 for an entity.
- `POST /api/genome/import?x=<wx>&y=<wy>` — Spawns uploaded `.ccgenome` v3 at `(wx, wy)`.
- Static files (`/` → `/index.html`, `/styles.css`, `/js/*.js`, `/wasm/client_core.wasm`): served from `--web-dir` if specified (with `/wasm/client_core.wasm` falling back to `find_embedded_asset()` when not on disk), otherwise from compile-time `find_embedded_asset()` (`src/embed_assets.cpp`). `.wasm` is always served with `Content-Type: application/wasm`.

### WebSocket Text (JSON) Commands (`process_command_locked`)
> **Constraint**: `parse_flat_json_object()` in `src/net_utils.cpp` only parses **flat JSON objects** (`{"cmd": "...", "key": number|string|bool|null}`). Never add nested objects or arrays to client→server commands.

Supported commands:
- Simulation control: `set_pause`, `step`, `set_speed`, `set_turbo`, `set_climate`, `reset_world`
- Overlays, camera AOI & inspection: `set_overlays`, `set_view` (`x`, `y`, `z`, `dist`, `aoi`, `px_per_u`, `vmin_x`, `vmin_y`, `vmax_x`, `vmax_y`, `inspect_id` — handled lock-free on `net_thread_`, waking `sim_loop_` on view changes so panning/zooming while paused streams newly visible macro/micro entities), `select_entity`, `pick_entity`, `locate_entity`, `locate_species`
- God-mode tools: `sculpt_terrain`, `brush` (`sculpt_raise`/`raise`, `sculpt_lower`/`lower`, `rock_add`, `rock_erase`, `nutrient`, `plant`, `detritus`, `phero0`/`1`/`2`, `heat`, `cold`, `cull`, `mutate`), `spawn`, `cull_fraction`, `kill_entity`, `mutate_entity`

Server→client JSON text messages (encoded in `src/protocol.cpp`):
- Inspector (`encode_inspector_json`), Analytics (`encode_analytics_json`), Phylogeny (`encode_phylogeny_json`).

## 4. Isometric Pixel-3D WebGL2 Renderer & 90s Maxis UI (`web/`)

Zero-dependency ES Modules loaded directly by `web/index.html`:

| File | Responsibility |
| :--- | :--- |
| `web/js/wasm_bridge.js` | `/wasm/client_core.wasm` loader, auto-resyncing typed memory views, `WasmClientCore` ABI wrapper |
| `web/js/protocol.js` | `WIRE_PROTOCOL_VERSION = 4`, enum/color tables, `SimConnection`, `WorldClientState` delegating binary decode/storage to `WasmClientCore` |
| `web/js/math3d.js` | Z-up quaternions, `mat4Ortho`/`mat4Perspective`, sub-texel snap, ortho/persp `unprojectScreenRay`, client-side FK (`evaluateCreatureFK`, `MAX_SEGS = 24`) |
| `web/js/meshes3d.js` | Unified 11-organ faceted low-poly Organ Atlas (`buildOrganMeshAtlas`, 74 tris total, 0 joint spheres), 4-tri macro chevron, faceted flora & world objects |
| `web/js/renderer.js` | Isometric Pixel-3D WebGL2 renderer (`pixelFbo` at `pixel2x`/`pixel3x`/`crisp1x`, 5-tap `POST_FS` 1px depth+ID ink outlines + 3-band cel + 4×4 Bayer dithering, ortho isometric default + `P` perspective toggle, 7-pass draw loop + `POST_FS` + `#world-labels`) |
| `web/js/inspector.js` | Faceted pixel-crisp 3D isometric `#anatomy-canvas` turntable + bio-circuit oscilloscope `#brain-canvas`, traits, GP disassembly & live 64-register viewer |
| `web/js/charts.js` | Stepped pixel Canvas2D ecology, matter conservation, trophic guild, trait trend & phylogeny clade charts |
| `web/js/app.js` | `async boot()` (`await WasmClientCore.init(131072)` before `conn.connect()`), camera/view sync (`Q`/`E` 45° snaps, `P` Ortho/Persp, `vmin/vmax` + `px_per_u`), pose follow via `getEntityPose`, god-mode brushes, 90s Maxis UI controls |

### Critical C++ ↔ WASM ↔ JS FK Mirror Invariant
`src/wasm/client_core.cpp` executes the 60 FPS creature CPG FK for the main WebGL2 viewport, while `web/js/math3d.js::evaluateCreatureFK()` remains synchronized for Inspector/utility parity. Any change to `src/morphology.cpp::evaluate_segment_poses()` (`0.85` turn scaling, `0.35` rudder, `0.70` lift-turn, CPG `sin`/`cos` signs, `gp_channel` gains `0.65`/`0.55`/`0.45`, joint clamps `[-1.45, 1.45]` / `[-1.80, 1.80]`, `computeWaterBlend`) **must be mirrored identically** in `include/cc/wire_format.hpp`, `src/wasm/client_core.cpp`, and `web/js/math3d.js`.

### Embedded Asset Pipeline
- Every file under `web/` must be listed in `CC_WEB_ASSETS` in `CMakeLists.txt` (never place compiled `.wasm` binaries inside `web/`).
- During CMake build, `client_core.wasm` is compiled to `${CMAKE_CURRENT_BINARY_DIR}/generated/wasm/client_core.wasm` and passed to `cc_embed_assets` (`src/embed_assets.cpp`) as `/wasm/client_core.wasm=<path>` alongside `${CC_WEB_ASSETS}`.
- Always validate static invariants & JS syntax with `./scripts/check.sh --invariants-only` (`scripts/check_invariants.py` + `node --check web/js/*.js`).
