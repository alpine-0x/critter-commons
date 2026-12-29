#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT_NAME="$(basename "$ROOT_DIR")"
PATH_HASH="$(printf '%s\n' "$ROOT_DIR" | sha1sum | cut -c1-8)"
CACHE_ROOT="$HOME/.cache/projects/${PROJECT_NAME}-${PATH_HASH}"

BUILD_TYPE="Release"
COMPILER="g++"
RUN_TESTS=1
EXTRA_CMAKE_ARGS=()

usage() {
    cat <<EOF
Usage: $0 [options]
  --debug              Build Debug configuration
  --release            Build Release configuration (default)
  --relwithdebinfo     Build RelWithDebInfo configuration
  --clang              Use clang++ instead of g++
  --gcc                Use g++ (default)
  --asan               Enable AddressSanitizer + UndefinedBehaviorSanitizer (implies Debug)
  --tsan               Enable ThreadSanitizer (implies Debug)
  --strict-fp          Enable -ffp-contract=off (CC_STRICT_FP_DETERMINISM=ON) for cross-compiler hash parity
  --no-test            Build without running ctest
  --print-build-dir    Print resolved ext4 build directory and exit
  -h, --help           Show this help
EOF
}

SANITIZER_SUFFIX=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --debug) BUILD_TYPE="Debug"; shift ;;
        --release) BUILD_TYPE="Release"; shift ;;
        --relwithdebinfo) BUILD_TYPE="RelWithDebInfo"; shift ;;
        --clang) COMPILER="clang++"; shift ;;
        --gcc) COMPILER="g++"; shift ;;
        --asan)
            BUILD_TYPE="Debug"
            SANITIZER_SUFFIX="-asan"
            EXTRA_CMAKE_ARGS+=("-DCC_ENABLE_ASAN_UBSAN=ON")
            shift
            ;;
        --tsan)
            BUILD_TYPE="Debug"
            SANITIZER_SUFFIX="-tsan"
            EXTRA_CMAKE_ARGS+=("-DCC_ENABLE_TSAN=ON")
            shift
            ;;
        --strict-fp)
            SANITIZER_SUFFIX="${SANITIZER_SUFFIX}-strictfp"
            EXTRA_CMAKE_ARGS+=("-DCC_STRICT_FP_DETERMINISM=ON")
            shift
            ;;
        --no-test) RUN_TESTS=0; shift ;;
        --print-build-dir) PRINT_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

BUILD_DIR="${CACHE_ROOT}/cmake-${COMPILER}-${BUILD_TYPE,,}${SANITIZER_SUFFIX}"

if [[ "${PRINT_ONLY:-0}" -eq 1 ]]; then
    echo "$BUILD_DIR"
    exit 0
fi

mkdir -p "$BUILD_DIR"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_CXX_COMPILER="$COMPILER" \
    ${EXTRA_CMAKE_ARGS[@]+"${EXTRA_CMAKE_ARGS[@]}"}

JOBS="$(nproc 2>/dev/null || echo 4)"
cmake --build "$BUILD_DIR" --parallel "$JOBS"

if [[ "$RUN_TESTS" -eq 1 ]]; then
    ctest --test-dir "$BUILD_DIR" --output-on-failure --parallel "$JOBS"
fi

echo "Build complete: ${BUILD_DIR}/critter_commons"
