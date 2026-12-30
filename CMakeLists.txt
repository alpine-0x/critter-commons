cmake_minimum_required(VERSION 3.20)
project(critter_commons VERSION 0.1.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR
        "In-source builds are disabled to keep the workspace clean.\n"
        "Use ./scripts/build.sh or specify an external build directory:\n"
        "  cmake -B \"$HOME/.cache/projects/$(basename \"$PWD\")-$(pwd -P | sha1sum | cut -c1-8)/cmake\" -DCMAKE_BUILD_TYPE=Release"
    )
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CC_BUILD_TESTS "Build Critter Commons unit and integration tests" ON)
option(CC_ENABLE_NATIVE_OPT "Enable -mcpu=native / -march=native in Release builds" ON)
option(CC_STRICT_FP_DETERMINISM "Use -ffp-contract=off for cross-compiler bitwise hash parity" OFF)
option(CC_ENABLE_ASAN_UBSAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(CC_ENABLE_TSAN "Enable ThreadSanitizer" OFF)

find_package(Threads REQUIRED)
include(CheckCXXCompilerFlag)

add_library(cc_compile_options INTERFACE)
target_compile_features(cc_compile_options INTERFACE cxx_std_20)
target_compile_options(cc_compile_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wno-sign-conversion
)
if(CC_STRICT_FP_DETERMINISM)
    target_compile_options(cc_compile_options INTERFACE
        -ffp-contract=off
        -fno-builtin-sincos
        -fno-builtin-sincosf
    )
else()
    target_compile_options(cc_compile_options INTERFACE -ffp-contract=fast)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    target_compile_options(cc_compile_options INTERFACE -O3)
    if(CC_ENABLE_NATIVE_OPT)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
            check_cxx_compiler_flag("-mcpu=native" CC_HAS_MCPU_NATIVE)
            if(CC_HAS_MCPU_NATIVE)
                target_compile_options(cc_compile_options INTERFACE -mcpu=native)
            endif()
        else()
            check_cxx_compiler_flag("-march=native" CC_HAS_MARCH_NATIVE)
            if(CC_HAS_MARCH_NATIVE)
                target_compile_options(cc_compile_options INTERFACE -march=native)
            endif()
        endif()
    endif()
endif()

if(CC_ENABLE_ASAN_UBSAN AND CC_ENABLE_TSAN)
    message(FATAL_ERROR "Cannot enable both ASAN/UBSAN and TSAN at the same time.")
endif()

if(CC_ENABLE_ASAN_UBSAN)
    target_compile_options(cc_compile_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(cc_compile_options INTERFACE -fsanitize=address,undefined)
endif()

if(CC_ENABLE_TSAN)
    target_compile_options(cc_compile_options INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
    target_link_options(cc_compile_options INTERFACE -fsanitize=thread)
endif()

set(CC_WEB_ASSETS
    ${CMAKE_CURRENT_SOURCE_DIR}/web/index.html
    ${CMAKE_CURRENT_SOURCE_DIR}/web/styles.css
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/wasm_bridge.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/math3d.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/meshes3d.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/protocol.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/renderer.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/inspector.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/charts.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/js/app.js
)

find_program(CC_WASM_CLANG NAMES clang++ clang++-21 clang++-20 clang++-19 clang++-18 HINTS /usr/bin /usr/local/bin /opt/homebrew/opt/llvm/bin REQUIRED)
find_program(CC_WASM_LD NAMES wasm-ld wasm-ld-21 wasm-ld-20 wasm-ld-19 wasm-ld-18 HINTS /usr/bin /usr/local/bin /opt/homebrew/opt/llvm/bin REQUIRED)

set(CC_CLIENT_WASM "${CMAKE_CURRENT_BINARY_DIR}/generated/wasm/client_core.wasm")
add_custom_command(
    OUTPUT "${CC_CLIENT_WASM}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated/wasm"
    COMMAND "${CC_WASM_CLANG}"
        --target=wasm32-unknown-unknown
        "-fuse-ld=${CC_WASM_LD}"
        -std=c++20
        -nostdlib
        -fno-exceptions
        -fno-rtti
        -ffast-math
        -msimd128
        -O3
        -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
        -Wl,--no-entry
        -Wl,--export-dynamic
        -Wl,--initial-memory=20971520
        "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm/client_core.cpp"
        -o "${CC_CLIENT_WASM}"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm/client_core.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/cc/wasm_client_core.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/cc/wire_format.hpp"
    COMMENT "Compiling freestanding C++20 WASM client core"
    VERBATIM
)

add_executable(cc_embed_assets src/embed_assets.cpp)
target_compile_features(cc_embed_assets PRIVATE cxx_std_20)

set(CC_EMBEDDED_ASSETS_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_assets.cpp")
add_custom_command(
    OUTPUT ${CC_EMBEDDED_ASSETS_CPP}
    COMMAND cc_embed_assets ${CC_EMBEDDED_ASSETS_CPP} ${CMAKE_CURRENT_SOURCE_DIR}/web ${CC_WEB_ASSETS} "/wasm/client_core.wasm=${CC_CLIENT_WASM}"
    DEPENDS cc_embed_assets ${CC_WEB_ASSETS} "${CC_CLIENT_WASM}"
    COMMENT "Embedding web frontend assets and WASM core into C++20 binary"
    VERBATIM
)

add_library(critter_core STATIC
    src/thread_pool.cpp
    src/morphology.cpp
    src/brain.cpp
    src/acoustics.cpp
    src/genetics.cpp
    src/entity_pool.cpp
    src/spatial_hash.cpp
    src/field_grid.cpp
    src/micro_fauna.cpp
    src/world_effects.cpp
    src/world_objects.cpp
    src/simulation.cpp
    src/persistence.cpp
    src/net_utils.cpp
    src/protocol.cpp
    src/server.cpp
    ${CC_EMBEDDED_ASSETS_CPP}
)

target_include_directories(critter_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(critter_core PUBLIC
    cc_compile_options
    Threads::Threads
)

add_executable(critter_commons
    src/main.cpp
)

target_link_libraries(critter_commons PRIVATE
    critter_core
)

if(CC_BUILD_TESTS)
    enable_testing()

    function(cc_add_test test_name test_src)
        add_executable(${test_name} ${test_src})
        target_link_libraries(${test_name} PRIVATE critter_core)
        target_include_directories(${test_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    cc_add_test(test_rng tests/test_rng.cpp)
    cc_add_test(test_entity_pool tests/test_entity_pool.cpp)
    cc_add_test(test_spatial_hash tests/test_spatial_hash.cpp)
    cc_add_test(test_field_grid tests/test_field_grid.cpp)
    cc_add_test(test_morphology tests/test_morphology.cpp)
    cc_add_test(test_brain tests/test_brain.cpp)
    cc_add_test(test_genetics_and_speciation tests/test_genetics_and_speciation.cpp)
    cc_add_test(test_persistence tests/test_persistence.cpp)
    cc_add_test(test_cells_and_physics tests/test_cells_and_physics.cpp)
    cc_add_test(test_simulation tests/test_simulation.cpp)
    cc_add_test(test_net_and_protocol tests/test_net_and_protocol.cpp)
    cc_add_test(test_server_integration tests/test_server_integration.cpp)
    cc_add_test(test_social tests/test_social.cpp)
    cc_add_test(test_flight_and_microfauna tests/test_flight_and_microfauna.cpp)
    cc_add_test(test_high_scale_parallel tests/test_high_scale_parallel.cpp)
    cc_add_test(test_world_pools_and_acoustics tests/test_world_pools_and_acoustics.cpp)
    cc_add_test(test_client_core tests/test_client_core.cpp)
    target_sources(test_client_core PRIVATE src/wasm/client_core.cpp)

    find_program(CC_PYTHON3 NAMES python3)
    if(CC_PYTHON3)
        add_test(
            NAME test_cli
            COMMAND "${CC_PYTHON3}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.py" "$<TARGET_FILE:critter_commons>"
        )
    else()
        message(WARNING "python3 not found; skipping test_cli CTest registration")
    endif()

    find_program(CC_NODE NAMES node)
    if(CC_NODE)
        add_test(
            NAME test_js_unit
            COMMAND "${CC_NODE}" --test
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/js/math3d.test.mjs"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/js/meshes3d.test.mjs"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/js/protocol.test.mjs"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/js/inspector_charts_renderer.test.mjs"
        )
        add_test(
            NAME test_js_wasm
            COMMAND "${CC_NODE}" --test "${CMAKE_CURRENT_SOURCE_DIR}/tests/js/wasm_bridge_e2e.test.mjs"
        )
        set_tests_properties(test_js_wasm PROPERTIES
            ENVIRONMENT "CC_CLIENT_WASM_PATH=${CC_CLIENT_WASM}"
        )
    else()
        message(WARNING "node not found; skipping test_js_unit and test_js_wasm CTest registration")
    endif()
endif()
