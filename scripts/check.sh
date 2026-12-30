#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

MODE="quick"
TEST_FILTER=""
BUILD_FLAGS=()

usage() {
    cat <<EOF
Usage: $0 [options]
  --quick              Static invariants + JS syntax + GCC Release build + full CTest (default)
  --invariants-only    Run static cross-file invariant checks + JS syntax check only (<1s)
  --test <regex>       Static invariants + JS syntax + build + run matching CTest suite(s)
  --determinism        Run headless multi-thread determinism verification on GCC Release build
  --full               Full sweep: invariants, JS, GCC Release, Clang Release, ASan/UBSan, TSan,
                       and cross-thread + cross-compiler determinism check
  --clang              Pass --clang to scripts/build.sh (for --quick / --test)
  --debug              Pass --debug to scripts/build.sh (for --quick / --test)
  --asan               Pass --asan to scripts/build.sh (for --quick / --test)
  --tsan               Pass --tsan to scripts/build.sh (for --quick / --test)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick) MODE="quick"; shift ;;
        --invariants-only) MODE="invariants"; shift ;;
        --test)
            if [[ $# -lt 2 ]]; then
                echo "--test requires a CTest regex argument" >&2
                exit 2
            fi
            MODE="test"
            TEST_FILTER="$2"
            shift 2
            ;;
        --determinism) MODE="determinism"; shift ;;
        --full) MODE="full"; shift ;;
        --clang|--debug|--release|--relwithdebinfo|--asan|--tsan|--gcc|--strict-fp)
            BUILD_FLAGS+=("$1")
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

run_invariants_and_js() {
    echo "==> Static repository invariants"
    python3 "$ROOT_DIR/scripts/check_invariants.py"

    if command -v node >/dev/null 2>&1; then
        echo "==> JavaScript syntax check (node --check)"
        for js_file in "$ROOT_DIR"/web/js/*.js; do
            node --check "$js_file"
        done
        echo "[PASS] All web/js/*.js files parsed cleanly."

        echo "==> JavaScript unit tests (node --test)"
        node --test \
            "$ROOT_DIR/tests/js/math3d.test.mjs" \
            "$ROOT_DIR/tests/js/meshes3d.test.mjs" \
            "$ROOT_DIR/tests/js/protocol.test.mjs" \
            "$ROOT_DIR/tests/js/inspector_charts_renderer.test.mjs"
        echo "[PASS] All JS unit tests passed."
    else
        echo "[WARN] node not found; skipping JS syntax check and JS unit tests."
    fi
}

run_determinism_check() {
    local bin="$1"
    local label="$2"
    echo "==> StrictBitwise determinism check ($label)"
    "$bin" --benchmark --entities 400 --ticks 200 --preset archipelago --origin multi --deterministic --verify-determinism
    echo "==> FastParallel multi-thread matter conservation check ($label)"
    "$bin" --benchmark --entities 1200 --ticks 120 --preset archipelago --origin multi --fast-parallel
}

case "$MODE" in
    invariants)
        run_invariants_and_js
        ;;
    quick)
        run_invariants_and_js
        echo "==> Build & CTest (${BUILD_FLAGS[*]:---release})"
        if [[ ${#BUILD_FLAGS[@]} -eq 0 ]]; then
            "$ROOT_DIR/scripts/build.sh" --release
        else
            "$ROOT_DIR/scripts/build.sh" "${BUILD_FLAGS[@]}"
        fi
        ;;
    test)
        run_invariants_and_js
        echo "==> Build & targeted CTest (-R '$TEST_FILTER')"
        if [[ ${#BUILD_FLAGS[@]} -eq 0 ]]; then
            "$ROOT_DIR/scripts/build.sh" --release --no-test
            BUILD_DIR="$("$ROOT_DIR/scripts/build.sh" --release --print-build-dir)"
        else
            "$ROOT_DIR/scripts/build.sh" "${BUILD_FLAGS[@]}" --no-test
            BUILD_DIR="$("$ROOT_DIR/scripts/build.sh" "${BUILD_FLAGS[@]}" --print-build-dir)"
        fi
        JOBS="$(nproc 2>/dev/null || echo 4)"
        ctest --test-dir "$BUILD_DIR" --output-on-failure --parallel "$JOBS" -R "$TEST_FILTER"
        ;;
    determinism)
        "$ROOT_DIR/scripts/build.sh" --release --no-test
        GCC_DIR="$("$ROOT_DIR/scripts/build.sh" --release --print-build-dir)"
        run_determinism_check "$GCC_DIR/critter_commons" "GCC Release"
        ;;
    full)
        run_invariants_and_js

        echo "==> GCC Release build + CTest"
        "$ROOT_DIR/scripts/build.sh" --release
        GCC_DIR="$("$ROOT_DIR/scripts/build.sh" --release --print-build-dir)"

        if command -v clang++ >/dev/null 2>&1; then
            echo "==> Clang Release build + CTest"
            "$ROOT_DIR/scripts/build.sh" --clang --release
            CLANG_DIR="$("$ROOT_DIR/scripts/build.sh" --clang --release --print-build-dir)"
        else
            CLANG_DIR=""
            echo "[WARN] clang++ not found; skipping Clang Release build."
        fi

        echo "==> ASan + UBSan build + CTest"
        "$ROOT_DIR/scripts/build.sh" --asan

        echo "==> ThreadSanitizer build + CTest"
        "$ROOT_DIR/scripts/build.sh" --tsan

        run_determinism_check "$GCC_DIR/critter_commons" "GCC Release"

        if [[ -n "$CLANG_DIR" ]]; then
            echo "==> Cross-compiler StrictBitwise determinism parity (GCC vs Clang, --strict-fp)"
            "$ROOT_DIR/scripts/build.sh" --release --strict-fp --no-test
            GCC_STRICT_DIR="$("$ROOT_DIR/scripts/build.sh" --release --strict-fp --print-build-dir)"
            "$ROOT_DIR/scripts/build.sh" --clang --release --strict-fp --no-test
            CLANG_STRICT_DIR="$("$ROOT_DIR/scripts/build.sh" --clang --release --strict-fp --print-build-dir)"
            GCC_HASH="$("$GCC_STRICT_DIR/critter_commons" --deterministic --entities 300 --ticks 150 --seed 12345 --threads 4 | awk '/State Hash:/ {print $3}' | tail -n 1 || true)"
            CLANG_HASH="$("$CLANG_STRICT_DIR/critter_commons" --deterministic --entities 300 --ticks 150 --seed 12345 --threads 4 | awk '/State Hash:/ {print $3}' | tail -n 1 || true)"
            if [[ -n "$GCC_HASH" && "$GCC_HASH" == "$CLANG_HASH" ]]; then
                echo "[PASS] GCC and Clang produced identical 4-thread State Hash $GCC_HASH"
            else
                echo "[FAIL] Cross-compiler hash mismatch: GCC='$GCC_HASH' vs Clang='$CLANG_HASH'" >&2
                exit 1
            fi
        fi
        ;;
esac

echo "Check '$MODE' succeeded."
