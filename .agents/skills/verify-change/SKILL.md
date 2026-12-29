---
name: verify-change
description: >-
  Use this skill to validate any change in critter-commons with the right depth of checks:
  fast invariant/JS checks, targeted single-suite CTest runs, sanitizer sweeps (ASan/UBSan/TSan),
  cross-compiler GCC/Clang builds, and bitwise determinism verification.
---

# Verify Changes in Critter Commons

Choose the verification tier that matches your change scope. Always use `./scripts/check.sh` or `./scripts/build.sh` so builds go to `$HOME/.cache/projects/...` (in-source CMake builds are disabled).

## Verification Tiers

1. **Instant static & JS check (<1s, no C++ compile)**:
   ```bash
   ./scripts/check.sh --invariants-only
   ```
   Verifies `CC_WEB_ASSETS` sync, CTest registration, C++↔JS protocol/enum/quantization parity, `EntityPool` SoA `copy_dense_entry` completeness, determinism hazards (`std::rand`), and `node --check` on all `web/js/*.js`.

2. **Targeted tight loop during active editing**:
   ```bash
   ./scripts/check.sh --test <ctest_regex>
   # Examples:
   ./scripts/check.sh --test test_morphology
   ./scripts/check.sh --test "test_net_and_protocol|test_server_integration"
   ```

3. **Standard post-edit check (default)**:
   ```bash
   ./scripts/check.sh
   ```
   Runs static invariants + JS syntax + GCC Release build + full 12-suite CTest run.

4. **Determinism check** (required after editing `simulation`, `field_grid`, `morphology`, `gp_vm`, `genetics`, `entity_pool`, `spatial_hash`, or `persistence`):
   ```bash
   ./scripts/check.sh --determinism
   ```
   Runs `critter_commons --benchmark --entities 400 --ticks 200 --verify-determinism` and verifies bitwise-identical state hashes across thread counts.

5. **Full pre-merge sweep** (required after threading, server, memory/SoA, or large physics/protocol changes):
   ```bash
   ./scripts/check.sh --full
   ```
   Runs invariants + JS syntax + GCC Release + Clang Release + ASan/UBSan + TSan + determinism verification (including GCC vs Clang hash parity).

## Interpreting Common Failures

- **Determinism hash mismatch across thread counts**: A Phase 1 worker mutated shared state, iterated in non-deterministic order, or used non-canonical float/quaternion math. Inspect `phase1_parallel_compute()` vs `phase2_ordered_commit()`.
- **Matter conservation failure**: Biomass was created/destroyed without matching `fields_.consume_*` / `fields_.deposit_*`, or a dead/pruned segment's biomass wasn't returned to detritus.
- **TSan warning in `SimServer`**: Check lock ordering in `src/server.cpp` (`sim_mutex_` must never be acquired while holding `cmd_mutex_` or `outbox_mutex_`).
- **Compiler warning promoted/visible**: Builds compile with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -ffp-contract=off`. Fix all new warnings before finishing.
