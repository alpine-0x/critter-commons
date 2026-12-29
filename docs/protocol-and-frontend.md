# Wire Protocol v3, Server API & WebGL2 Frontend

Read this document when editing `include/cc/protocol.hpp`, `src/protocol.cpp`, `src/server.cpp`, `src/net_utils.cpp`, or anything under `web/`.

## 1. Binary WebSocket Protocol v3 (`kWireProtocolVersion = 3`)

All multi-byte values are **little-endian**. Every binary message starts with `[msg_type: u8, version: u8, ...]`.
C++ encoder: `src/protocol.cpp`. JS decoder: `web/js/protocol.js` (`WorldClientState`).

### Message Types (`WireMsgType` / `WIRE_MSG`)
- **`0x01` `WorldInit`**: World dimensions, grid size, topology, `map_preset`, `start_origin`, `sea_level`, `terrain_height_scale`, climate/ecology config, followed by grid layers (`n = grid_width * grid_height`):
  - `heightU16` (`u16[n]`), `biome` (`u8[n]`), `moisture` (`u8[n]`), `riverFlux` (`u8[n]`), `flowVx` (`i8[n]`), `flowVy` (`i8[n]`).
- **`0x02` `FrameDelta`**: Per-client camera-AOI dual-tier delta-compressed frame (`DeltaEncoderState` indexed by `uint32_t slot`). Header (48 bytes) includes `simFlags`, `speedX10`, `tick`, `frameSeq`, `worldEpoch`, `tps`, `sunlight`, `tempOffset`, `dayPhase`, `seasonPhase`, `aliveCount`, `microCount`, followed by six sections:
  - **Section A (Removed Near-AOI Slots)**: `removedCount: u32`, then `slot: u32` each.
  - **Section B (Added / Structurally Changed Near-AOI)**: `structCount: u32`, each entity = 28-byte header (`slot`, `id`, `speciesId`, `comX/Y/Z`, `grownCount`, `boundRadX10`, `socialRole`, `reserved`) + `grownCount * 24` bytes of `SnapshotSegment`.
  - **Section C (Near-AOI 3D Kinematics & Visuals, `<= 12,288`)**: `kinCount: u32`, 36 bytes per entity (`slot: u32`, `x/y/z`, `gaitPhase`, quantized `yaw/pitch/roll`, `gaitDrive/turn/pitchJump/limbAction`, `r/g/b/glow`, `flags`, `hp`, `display`, `Reserved`).
  - **Section C_Macro (Far-Field Continental Impostors)**: `macroCount: u32`, 12 bytes per entity (`x: u16`, `y: u16`, `z: i16`, `yaw: i8`, `rad: u8`, `r/g/b: u8`, `flags: u8`) decoded into a zero-alloc `Float32Array` GPU instance stream.
  - **Section D (Active Latches & Projectiles)**: `latchCount: u32`, 32 bytes per latch (`slot: u32`, `ax/ay/az`, `bx/by/bz`, `latchType`, 3 reserved).
  - **Section E (AOI-Filtered Micro-Fauna, `<= 16,384`)**: `microSentCount: u32`, 16 bytes per micro-fauna (`x/y/z`, `kind`, `yawQ`, `sizeQ`, `lumQ`).
- **`0x03` `FieldSnapshot`**: Bitmask-filtered grid layers (`FIELD_LAYER` bits 0..7) prefixed by `[sendW: u16, sendH: u16]` (dynamic ecology/pheromone overlays automatically downsample to `<= 256×256` on continental `1024×1024` grids).
- **`0x04` `TerrainPatch`**: Localized sub-rectangle `[x0: u16, y0: u16, w: u16, h: u16]` + patched `heightU16`, `biome`, `moisture`, `riverFlux`, `flowVx`, `flowVy` after live god-mode terrain sculpting.

### Quantization Constants (Must Match Exactly Between `src/protocol.cpp` and `web/js/protocol.js`)

| Field | C++ (`src/protocol.cpp`) | JS (`web/js/protocol.js`) | Range |
| :--- | :--- | :--- | :--- |
| Segment length | `kWireSegLenMax = 14.0f` (`u8`) | `invLen = 14.0 / 255.0` | `[0, 14.0]` |
| Segment radius X/Y | `kWireSegRadMax = 5.5f` (`u8`) | `invRad = 5.5 / 255.0` | `[0, 5.5]` |
| CPG frequency | `kWireCpgFreqMax = 4.0f` (`u8`) | `invFreq = 4.0 / 255.0` | `[0, 4.0]` |
| CPG water scale | `kWireCpgWaterScaleMax = 2.5f` (`u8`) | `invWater = 2.5 / 255.0` | `[0, 2.5]` |
| CPG amplitude | `kWireCpgAmpMax = 1.25f` (`i8`) | `invAmp = 1.25 / 127.0` | `[-1.25, 1.25]` |
| Angles (yaw/pitch/roll/phase) | `[-32767, 32767]` (`i16`) | `invAngle = Math.PI / 32767.0` | `[-pi, pi]` |

> `scripts/check_invariants.py` automatically verifies these constants and all enum lengths between C++ and JS.

## 2. Server HTTP & WebSocket API (`src/server.cpp`)

### HTTP Endpoints
- `GET /ws` — RFC 6455 WebSocket upgrade.
- `GET /api/status` — JSON server/sim status summary.
- `GET /api/world/download` — Downloads live `.ccworld` v2 binary snapshot.
- `POST /api/world/upload` — Uploads `.ccworld` v2 binary snapshot and resets `world_epoch_`.
- `GET /api/genome/export?id=<entity_id>` — Exports `.ccgenome` v2 for an entity.
- `POST /api/genome/import?x=<wx>&y=<wy>` — Spawns uploaded `.ccgenome` v2 at `(wx, wy)`.
- Static files (`/` → `/index.html`, `/styles.css`, `/js/*.js`): served from `--web-dir` if specified, otherwise from compile-time `find_embedded_asset()` (`src/embed_assets.cpp`).

### WebSocket Text (JSON) Commands (`process_command_locked`)
> **Constraint**: `parse_flat_json_object()` in `src/net_utils.cpp` only parses **flat JSON objects** (`{"action": "...", "key": number|string|bool|null}`). Never add nested objects or arrays to client→server commands.

Supported `action` values:
- Simulation control: `set_pause`, `step`, `set_speed`, `set_climate`, `reset_world`
- Overlays, camera AOI & inspection: `set_overlays`, `set_view` (`cam_x`, `cam_y`, `cam_z`, `aoi_r`, `inspect_id` — handled lock-free on `net_thread_`), `select_entity`, `pick_entity`, `locate_species`
- God-mode tools: `sculpt_terrain`, `brush` (`sculpt_raise`/`raise`, `sculpt_lower`/`lower`, `rock_add`, `rock_erase`, `nutrient`, `plant`, `detritus`, `pheromone_0`/`1`/`2`, `heat`, `cold`, `cull`, `mutate`), `spawn`, `cull_fraction`, `kill_entity`, `mutate_entity`

Server→client JSON text messages (encoded in `src/protocol.cpp`):
- Inspector (`encode_inspector_json`), Analytics (`encode_analytics_json`), Phylogeny (`encode_phylogeny_json`).

## 3. WebGL2 Frontend Architecture (`web/`)

Zero-dependency ES Modules loaded directly by `web/index.html`:

| File | Responsibility |
| :--- | :--- |
| `web/js/protocol.js` | Binary v2 decoder (`WorldClientState`), WebSocket client (`SimConnection`), enum/color lookup tables |
| `web/js/math3d.js` | Z-up quaternions, `mat4` camera/projection, heightfield raycasting, **client-side FK (`evaluateCreatureFK`)** |
| `web/js/meshes3d.js` | Procedural 3D meshes (tapered capsule, sphere, eye, spike, armor plate, fin/frond, shadow disc, tree, shrub, kelp, rock) |
| `web/js/renderer.js` | Instanced WebGL2 renderer (~10–14 draw calls/frame): multi-biome terrain, Fresnel water, flora, articulated creatures, shadows, latches, overlays, Orbit/RTS/Top-Down/Follow cameras |
| `web/js/inspector.js` | 3D anatomy preview, oxygen/hydration/vitals, physiology traits, GP disassembly & live 64-register viewer |
| `web/js/charts.js` | HiDPI Canvas2D ecology, matter conservation, trophic guild, trait trend & phylogeny clade charts |
| `web/js/app.js` | Main UI controller, animation loop, pose interpolation, keyboard/mouse/touch input, god-mode brushes, save/load |

### Critical C++ ↔ JS FK Mirror Invariant
Because `MSG_FRAME_DELTA` streams only compact torso poses + segment trees (not per-frame world matrices for every limb), `web/js/math3d.js::evaluateCreatureFK()` reconstructs limb positions on the client at 60 FPS.
Any change to `src/morphology.cpp::evaluate_segment_poses()` (differential turn scaling `0.85`, rudder `0.35`, CPG `sin`/`cos` phase signs, `gp_channel` gains `0.65`/`0.55`/`0.45`, joint clamp ranges `[-1.45, 1.45]` / `[-1.80, 1.80]`, or `computeWaterBlend`) **must be mirrored identically** in `web/js/math3d.js`.

### Embedded Asset Pipeline
- Every file under `web/` must be listed in `CC_WEB_ASSETS` in `CMakeLists.txt`.
- During CMake build, `cc_embed_assets` (`src/embed_assets.cpp`) generates `${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_assets.cpp`.
- For rapid UI iteration without rebuilding C++, pass `--web-dir web` to `critter_commons --serve`.
- Always validate JS syntax with `node --check web/js/*.js` (included in `./scripts/check.sh`).
