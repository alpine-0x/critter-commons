---
name: edit-protocol-and-ui
description: >-
  Use this skill when modifying the binary WebSocket protocol v2, embedded HTTP/WS server
  (src/protocol.cpp, src/server.cpp, src/net_utils.cpp), or the zero-dependency WebGL2
  browser frontend under web/.
---

# Editing Protocol v2, Server API & WebGL2 Frontend

## Before Editing

1. Read [docs/protocol-and-frontend.md](../../../docs/protocol-and-frontend.md) for the exact binary packet layouts, quantization tables, REST/WS endpoints, and frontend module map.

## Rules While Editing

1. **Keep C++ and JS wire formats in lockstep**:
   - Every change to `include/cc/protocol.hpp` / `src/protocol.cpp` (`MSG_WORLD_INIT`, `MSG_FRAME_DELTA`, `MSG_FIELD_SNAPSHOT`, `SnapshotSegment`, `FIELD_LAYER`, quantization constants) must be updated identically in `web/js/protocol.js` (including the bounds pre-validation probe at the top of `_decodeFrameDelta`).
2. **Keep WebSocket commands flat JSON**:
   - `parse_flat_json_object()` in `src/net_utils.cpp` supports only flat `{"action": "...", "key": scalar}` JSON objects. Do not send nested objects or arrays from JS to the server.
3. **Preserve `SimServer` lock ordering**:
   - Never acquire `sim_mutex_` while holding `cmd_mutex_` or `outbox_mutex_`.
4. **Keep embedded web assets registered**:
   - Any new file under `web/` MUST be added to `CC_WEB_ASSETS` in `CMakeLists.txt`.
   - Maintain zero third-party JS/CSS dependencies (vanilla ES Modules + WebGL2).
5. **Fast UI iteration without C++ rebuilds**:
   ```bash
   BUILD_DIR="$(./scripts/build.sh --release --print-build-dir)"
   "$BUILD_DIR/critter_commons" --serve --port 8080 --web-dir web
   ```
   Remember to rebuild C++ before finishing so `cc_embed_assets` embeds your updated `web/` files into the binary.

## Validation Steps

1. Run static C++↔JS parity and JS syntax checks:
   ```bash
   ./scripts/check.sh --invariants-only
   ```
2. Build (re-embedding `web/`) and run protocol + server integration tests:
   ```bash
   ./scripts/check.sh --test "test_net_and_protocol|test_server_integration"
   ```
3. If you changed `src/server.cpp` threading or socket handling, run ThreadSanitizer:
   ```bash
   ./scripts/build.sh --tsan
   ```
