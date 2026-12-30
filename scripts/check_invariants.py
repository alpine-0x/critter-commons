#!/usr/bin/env python3
"""Static cross-file invariant checker for Critter Commons 3D.

Verifies mechanical invariants that frequently drift across C++, CMake, WASM, and WebGL2 JS:
  1. All web/ assets are listed in CMakeLists.txt (CC_WEB_ASSETS) and vice versa (and no .wasm under web/).
  2. All tests/test_*.cpp files are registered via cc_add_test() in CMakeLists.txt.
  3. Every public dense SoA vector in EntityPool is initialized in init() and copied
     in copy_dense_entry() (prevents silent swap-and-pop corruption on despawn).
  4. C++ <-> WASM <-> JS Wire Protocol v4 constants (include/cc/wire_format.hpp),
     WASM client core ABI (include/cc/wasm_client_core.hpp <-> web/js/wasm_bridge.js),
     quantization scales, bitmasks, MAX_SEGS, and enum table lengths match exactly.
  5. Determinism & workspace hygiene (-ffp-contract=off, no std::rand/rand(), no
     in-source CMake artifacts).
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def extract_brace_block(text: str, anchor_pattern: str) -> str:
    m = re.search(anchor_pattern, text, flags=re.S)
    if not m:
        raise ValueError(f"Could not find anchor pattern: {anchor_pattern}")
    brace_start = text.find("{", m.end() - 1)
    if brace_start < 0:
        raise ValueError(f"Could not find opening brace for: {anchor_pattern}")
    depth = 0
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : idx]
    raise ValueError(f"Unclosed brace block for: {anchor_pattern}")


def check_web_assets(errors: list[str]) -> None:
    cmake = read_text("CMakeLists.txt")
    m = re.search(r"set\s*\(\s*CC_WEB_ASSETS\b(.*?)\)", cmake, flags=re.S)
    if not m:
        errors.append("CMakeLists.txt: could not locate CC_WEB_ASSETS list")
        return

    cmake_assets = set()
    for token in m.group(1).split():
        cleaned = token.replace("${CMAKE_CURRENT_SOURCE_DIR}/", "").strip()
        if cleaned.startswith("web/"):
            cmake_assets.add(cleaned)

    disk_assets = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "web").rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(ROOT).parts)
    }

    missing_in_cmake = sorted(disk_assets - cmake_assets)
    missing_on_disk = sorted(cmake_assets - disk_assets)
    if missing_in_cmake:
        errors.append(
            "CMakeLists.txt CC_WEB_ASSETS is missing web files: "
            + ", ".join(missing_in_cmake)
        )
    if missing_on_disk:
        errors.append(
            "CMakeLists.txt CC_WEB_ASSETS references non-existent files: "
            + ", ".join(missing_on_disk)
        )
    wasm_in_web = sorted(p for p in disk_assets if p.endswith(".wasm"))
    if wasm_in_web:
        errors.append(
            "Generated .wasm binaries must live in build dir, never under web/: "
            + ", ".join(wasm_in_web)
        )


def check_ctest_registration(errors: list[str]) -> None:
    cmake = read_text("CMakeLists.txt")
    registered = set(re.findall(r"cc_add_test\s*\(\s*\S+\s+(tests/test_\S+\.cpp)\s*\)", cmake))
    disk_tests = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "tests").glob("test_*.cpp")
        if p.is_file()
    }

    missing_in_cmake = sorted(disk_tests - registered)
    missing_on_disk = sorted(registered - disk_tests)
    if missing_in_cmake:
        errors.append(
            "CMakeLists.txt cc_add_test() is missing test files: "
            + ", ".join(missing_in_cmake)
        )
    if missing_on_disk:
        errors.append(
            "CMakeLists.txt cc_add_test() references non-existent files: "
            + ", ".join(missing_on_disk)
        )


def check_entity_pool_soa(errors: list[str]) -> None:
    hpp = strip_cpp_comments(read_text("include/cc/entity_pool.hpp"))
    cpp = strip_cpp_comments(read_text("src/entity_pool.cpp"))

    class_body = extract_brace_block(hpp, r"class\s+EntityPool\s*\{")
    # Public section ends at `private:`
    public_part = class_body.split("private:", 1)[0]

    # Match `std::vector<...> name;` (including nested templates like std::array<Vec2, 3>)
    soa_fields = re.findall(r"std::vector<[^;]+?>\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*;", public_part)
    if not soa_fields:
        errors.append("include/cc/entity_pool.hpp: failed to parse public SoA vector fields")
        return

    init_body = extract_brace_block(cpp, r"void\s+EntityPool::init\s*\([^)]*\)\s*\{")
    copy_body = extract_brace_block(
        cpp, r"void\s+EntityPool::copy_dense_entry\s*\([^)]*\)\s*noexcept\s*\{"
    )

    missing_init = [
        f for f in soa_fields if not re.search(rf"\b{re.escape(f)}\s*\.\s*(assign|resize)\s*\(", init_body)
    ]
    missing_copy = [
        f for f in soa_fields
        if not re.search(rf"\b{re.escape(f)}\s*\[\s*dst\s*\]\s*=\s*{re.escape(f)}\s*\[\s*src\s*\]", copy_body)
    ]

    if missing_init:
        errors.append(
            "EntityPool::init() does not initialize SoA field(s): " + ", ".join(missing_init)
        )
    if missing_copy:
        errors.append(
            "EntityPool::copy_dense_entry() does not copy SoA field(s) (breaks swap-and-pop despawn): "
            + ", ".join(missing_copy)
        )

    # WorldEffectPool SoA sync (include/cc/world_effects.hpp <-> src/world_effects.cpp)
    we_hpp = strip_cpp_comments(read_text("include/cc/world_effects.hpp"))
    we_cpp = strip_cpp_comments(read_text("src/world_effects.cpp"))
    we_class = extract_brace_block(we_hpp, r"class\s+WorldEffectPool\s*\{")
    we_public = we_class.split("private:", 1)[0]
    we_fields = re.findall(r"std::vector<[^;]+?>\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*;", we_public)
    if not we_fields:
        errors.append("include/cc/world_effects.hpp: failed to parse WorldEffectPool public SoA vector fields")
        return
    we_init = extract_brace_block(we_cpp, r"void\s+WorldEffectPool::init\s*\([^)]*\)\s*\{")
    we_copy = extract_brace_block(we_cpp, r"void\s+WorldEffectPool::copy_dense_entry\s*\([^)]*\)\s*noexcept\s*\{")
    we_miss_init = [f for f in we_fields if not re.search(rf"\b{re.escape(f)}\s*\.\s*(assign|resize)\s*\(", we_init)]
    we_miss_copy = [
        f for f in we_fields
        if not re.search(rf"\b{re.escape(f)}\s*\[\s*dst\s*\]\s*=\s*{re.escape(f)}\s*\[\s*src\s*\]", we_copy)
    ]
    if we_miss_init:
        errors.append("WorldEffectPool::init() does not initialize SoA field(s): " + ", ".join(we_miss_init))
    if we_miss_copy:
        errors.append("WorldEffectPool::copy_dense_entry() does not copy SoA field(s): " + ", ".join(we_miss_copy))

    # WorldObjectPool SoA sync (include/cc/world_objects.hpp <-> src/world_objects.cpp)
    wo_hpp = strip_cpp_comments(read_text("include/cc/world_objects.hpp"))
    wo_cpp = strip_cpp_comments(read_text("src/world_objects.cpp"))
    wo_class = extract_brace_block(wo_hpp, r"class\s+WorldObjectPool\s*\{")
    wo_public = wo_class.split("private:", 1)[0]
    wo_fields = re.findall(r"std::vector<[^;]+?>\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*;", wo_public)
    if not wo_fields:
        errors.append("include/cc/world_objects.hpp: failed to parse WorldObjectPool public SoA vector fields")
        return
    wo_init = extract_brace_block(wo_cpp, r"void\s+WorldObjectPool::init\s*\([^)]*\)\s*\{")
    wo_copy = extract_brace_block(wo_cpp, r"void\s+WorldObjectPool::copy_dense_entry\s*\([^)]*\)\s*noexcept\s*\{")
    wo_miss_init = [f for f in wo_fields if not re.search(rf"\b{re.escape(f)}\s*\.\s*(assign|resize)\s*\(", wo_init)]
    wo_miss_copy = [
        f for f in wo_fields
        if not re.search(rf"\b{re.escape(f)}\s*\[\s*dst\s*\]\s*=\s*{re.escape(f)}\s*\[\s*src\s*\]", wo_copy)
    ]
    if wo_miss_init:
        errors.append("WorldObjectPool::init() does not initialize SoA field(s): " + ", ".join(wo_miss_init))
    if wo_miss_copy:
        errors.append("WorldObjectPool::copy_dense_entry() does not copy SoA field(s): " + ", ".join(wo_miss_copy))


def parse_cpp_enum_entries(text: str, enum_name: str) -> list[tuple[str, int]]:
    body = extract_brace_block(text, rf"enum\s+class\s+{re.escape(enum_name)}\s*:\s*uint8_t\s*\{{")
    entries: list[tuple[str, int]] = []
    cur = 0
    for raw in body.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" in item:
            name, val_s = [x.strip() for x in item.split("=", 1)]
            cur = int(val_s, 0)
        else:
            name = item
        entries.append((name, cur))
        cur += 1
    return entries


def check_protocol_and_enum_parity(errors: list[str]) -> None:
    wire_hpp = strip_cpp_comments(read_text("include/cc/wire_format.hpp"))
    wasm_hpp = strip_cpp_comments(read_text("include/cc/wasm_client_core.hpp"))
    client_core_cpp = strip_cpp_comments(read_text("src/wasm/client_core.cpp"))
    proto_hpp = strip_cpp_comments(read_text("include/cc/protocol.hpp"))
    proto_cpp = strip_cpp_comments(read_text("src/protocol.cpp"))
    morph_hpp = strip_cpp_comments(read_text("include/cc/morphology.hpp"))
    field_hpp = strip_cpp_comments(read_text("include/cc/field_grid.hpp"))
    types_hpp = strip_cpp_comments(read_text("include/cc/types.hpp"))
    proto_js = read_text("web/js/protocol.js")
    wasm_bridge_js = read_text("web/js/wasm_bridge.js")
    math_js = read_text("web/js/math3d.js")

    if not re.search(r'#include\s+"cc/wire_format\.hpp"', proto_hpp):
        errors.append('include/cc/protocol.hpp must #include "cc/wire_format.hpp"')
    if not re.search(r'#include\s+"cc/wire_format\.hpp"', wasm_hpp):
        errors.append('include/cc/wasm_client_core.hpp must #include "cc/wire_format.hpp"')

    # 1. Wire protocol version (from include/cc/wire_format.hpp)
    m_cpp_ver = re.search(r"kWireProtocolVersion\s*=\s*(\d+)U?", wire_hpp)
    m_js_ver = re.search(r"WIRE_PROTOCOL_VERSION\s*=\s*(\d+)", proto_js)
    if not m_cpp_ver or not m_js_ver or int(m_cpp_ver.group(1)) != int(m_js_ver.group(1)):
        errors.append(
            f"Wire protocol version mismatch: C++={m_cpp_ver.group(1) if m_cpp_ver else '?'} "
            f"vs JS={m_js_ver.group(1) if m_js_ver else '?'}"
        )

    # 2. WireMsgType hex IDs (from include/cc/wire_format.hpp)
    cpp_msgs = dict(parse_cpp_enum_entries(wire_hpp, "WireMsgType"))
    msg_map = {
        "WorldInit": "WORLD_INIT",
        "FrameDelta": "FRAME_DELTA",
        "FieldSnapshot": "FIELD_SNAPSHOT",
        "TerrainPatch": "TERRAIN_PATCH",
    }
    js_msg_block = extract_brace_block(proto_js, r"WIRE_MSG\s*=\s*\{")
    for cpp_key, js_key in msg_map.items():
        m_js = re.search(rf"\b{js_key}\s*:\s*(0x[0-9a-fA-F]+|\d+)", js_msg_block)
        js_val = int(m_js.group(1), 0) if m_js else None
        if cpp_msgs.get(cpp_key) != js_val:
            errors.append(
                f"WireMsgType.{cpp_key} ({cpp_msgs.get(cpp_key)}) != WIRE_MSG.{js_key} ({js_val})"
            )

    # 3. FIELD_LAYER bitmasks (from include/cc/wire_format.hpp)
    layer_map = {
        "kFieldLayerPlant": "PLANT",
        "kFieldLayerNutrient": "NUTRIENT",
        "kFieldLayerDetritus": "DETRITUS",
        "kFieldLayerTemperature": "TEMPERATURE",
        "kFieldLayerPhero0": "PHERO0",
        "kFieldLayerPhero1": "PHERO1",
        "kFieldLayerPhero2": "PHERO2",
        "kFieldLayerTerrain": "TERRAIN",
    }
    js_layer_block = extract_brace_block(proto_js, r"FIELD_LAYER\s*=\s*\{")
    for cpp_name, js_name in layer_map.items():
        mc = re.search(rf"{cpp_name}\s*=\s*1U?\s*<<\s*(\d+)", wire_hpp)
        mj = re.search(rf"\b{js_name}\s*:\s*1\s*<<\s*(\d+)", js_layer_block)
        if not mc or not mj or int(mc.group(1)) != int(mj.group(1)):
            errors.append(
                f"Field layer shift mismatch for {cpp_name} vs FIELD_LAYER.{js_name}"
            )

    # 4. Enum table lengths (OrganType, SkinPatternType, WorldEffectKind, ObjectKind, BiomeType, MapPreset, StartOrigin)
    we_hpp = strip_cpp_comments(read_text("include/cc/world_effects.hpp"))
    wo_hpp = strip_cpp_comments(read_text("include/cc/world_objects.hpp"))
    organ_entries = [e for e in parse_cpp_enum_entries(morph_hpp, "OrganType") if e[0] != "Count"]
    pattern_entries = [e for e in parse_cpp_enum_entries(morph_hpp, "SkinPatternType") if e[0] != "Count"]
    effect_entries = [e for e in parse_cpp_enum_entries(we_hpp, "WorldEffectKind") if e[0] != "Count"]
    obj_entries = [e for e in parse_cpp_enum_entries(wo_hpp, "ObjectKind") if e[0] != "Count"]
    biome_entries = [e for e in parse_cpp_enum_entries(field_hpp, "BiomeType") if e[0] != "Count"]
    preset_entries = [e for e in parse_cpp_enum_entries(types_hpp, "MapPreset") if e[0] != "Count"]
    biome_target_entries = [e for e in parse_cpp_enum_entries(types_hpp, "BiomeTarget") if e[0] != "Count"]
    weather_kind_entries = [e for e in parse_cpp_enum_entries(types_hpp, "WeatherKind") if e[0] != "Count"]
    weather_mode_entries = [e for e in parse_cpp_enum_entries(types_hpp, "WeatherMode") if e[0] != "Count"]
    origin_entries = [e for e in parse_cpp_enum_entries(types_hpp, "StartOrigin") if e[0] != "Count"]

    def count_js_string_array(var_name: str) -> int:
        m = re.search(rf"export\s+const\s+{var_name}\s*=\s*\[(.*?)\];", proto_js, flags=re.S)
        if not m:
            return -1
        return len(re.findall(r"'[^']*'|\"[^\"]*\"", m.group(1)))

    def count_js_object_array(var_name: str) -> int:
        m = re.search(rf"export\s+const\s+{var_name}\s*=\s*\[(.*?)\];", proto_js, flags=re.S)
        if not m:
            return -1
        return len(re.findall(r"\{[^}]+\}", m.group(1)))

    js_we_block = extract_brace_block(proto_js, r"WORLD_EFFECT_KIND\s*=\s*\{")
    js_we_count = len(re.findall(r"\b[A-Z0-9_]+\s*:\s*\d+", js_we_block))
    js_wo_block = extract_brace_block(proto_js, r"WORLD_OBJECT_KIND\s*=\s*\{")
    js_wo_count = len(re.findall(r"\b[A-Z0-9_]+\s*:\s*\d+", js_wo_block))

    for label, cpp_n, js_n in [
        ("OrganType vs CELL_NAMES", len(organ_entries), count_js_string_array("CELL_NAMES")),
        ("OrganType vs CELL_COLORS", len(organ_entries), count_js_string_array("CELL_COLORS")),
        ("SkinPatternType vs SKIN_PATTERN_NAMES", len(pattern_entries), count_js_string_array("SKIN_PATTERN_NAMES")),
        ("WorldEffectKind vs WORLD_EFFECT_KIND", len(effect_entries), js_we_count),
        ("ObjectKind vs WORLD_OBJECT_KIND", len(obj_entries), js_wo_count),
        ("BiomeType vs BIOME_NAMES", len(biome_entries), count_js_string_array("BIOME_NAMES")),
        ("MapPreset vs MAP_PRESETS", len(preset_entries), count_js_object_array("MAP_PRESETS")),
        ("BiomeTarget vs BIOME_TARGETS", len(biome_target_entries), count_js_object_array("BIOME_TARGETS")),
        ("WeatherKind vs WEATHER_NAMES", len(weather_kind_entries), count_js_string_array("WEATHER_NAMES")),
        ("WeatherMode vs WEATHER_MODES", len(weather_mode_entries), count_js_object_array("WEATHER_MODES")),
        ("StartOrigin vs START_ORIGINS", len(origin_entries), count_js_object_array("START_ORIGINS")),
    ]:
        if cpp_n != js_n:
            errors.append(f"Enum table length mismatch ({label}): C++={cpp_n} vs JS={js_n}")

    # 5. Wire quantization scale parity (defined in include/cc/wire_format.hpp)
    quant_pairs = [
        ("kWireSegLenMax", "invLen"),
        ("kWireSegRadMax", "invRad"),
        ("kWireCpgFreqMax", "invFreq"),
        ("kWireCpgWaterScaleMax", "invWater"),
        ("kWireCpgAmpMax", "invAmp"),
    ]
    for cpp_const, js_var in quant_pairs:
        mc = re.search(rf"{cpp_const}\s*=\s*([0-9]+(?:\.[0-9]+)?)f?", wire_hpp)
        if not mc:
            errors.append(f"include/cc/wire_format.hpp: missing quantization constant {cpp_const}")
            continue
        if not re.search(rf"\b{cpp_const}\b", proto_cpp):
            errors.append(f"src/protocol.cpp does not reference shared {cpp_const} from wire_format.hpp")
        if not re.search(rf"\b{cpp_const}\b", client_core_cpp):
            errors.append(f"src/wasm/client_core.cpp does not reference shared {cpp_const} from wire_format.hpp")
        mj = re.search(rf"const\s+{js_var}\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*/", proto_js)
        if mj and abs(float(mc.group(1)) - float(mj.group(1))) > 1e-6:
            errors.append(
                f"Wire quantization scale mismatch: {cpp_const}={mc.group(1)} "
                f"(include/cc/wire_format.hpp) vs {js_var}={mj.group(1)} (web/js/protocol.js)"
            )

    # 6. kMaxBodySegments vs kWireMaxBodySegments vs MAX_SEGS
    mc_seg = re.search(r"kMaxBodySegments\s*=\s*(\d+)", morph_hpp)
    mw_seg = re.search(r"kWireMaxBodySegments\s*=\s*(\d+)", wire_hpp)
    mj_seg = re.search(r"const\s+MAX_SEGS\s*=\s*(\d+)", math_js)
    if (
        not mc_seg
        or not mw_seg
        or not mj_seg
        or len({int(mc_seg.group(1)), int(mw_seg.group(1)), int(mj_seg.group(1))}) != 1
    ):
        errors.append(
            f"Max segment count mismatch: kMaxBodySegments={mc_seg.group(1) if mc_seg else '?'} "
            f"vs kWireMaxBodySegments={mw_seg.group(1) if mw_seg else '?'} "
            f"vs MAX_SEGS={mj_seg.group(1) if mj_seg else '?'}"
        )

    # 7. Plastic CTRNN bank counts parity (include/cc/brain.hpp <-> web/js/inspector.js)
    brain_hpp = strip_cpp_comments(read_text("include/cc/brain.hpp"))
    insp_js = read_text("web/js/inspector.js")
    brain_consts = [
        ("kBrainSensorCount", "BRAIN_SENSOR_COUNT"),
        ("kBrainDriveCount", "BRAIN_DRIVE_COUNT"),
        ("kBrainHiddenCount", "BRAIN_HIDDEN_COUNT"),
        ("kBrainOutputCount", "BRAIN_OUTPUT_COUNT"),
    ]
    cpp_brain_vals: dict[str, int] = {}
    for cpp_name, js_name in brain_consts:
        mc = re.search(rf"{cpp_name}\s*=\s*(\d+)", brain_hpp)
        mj = re.search(rf"export\s+const\s+{js_name}\s*=\s*(\d+)", insp_js)
        if not mc or not mj or int(mc.group(1)) != int(mj.group(1)):
            errors.append(
                f"CTRNN bank count mismatch: {cpp_name}={mc.group(1) if mc else '?'} "
                f"vs {js_name}={mj.group(1) if mj else '?'}"
            )
        else:
            cpp_brain_vals[cpp_name] = int(mc.group(1))
    if len(cpp_brain_vals) == len(brain_consts):
        expected_in = cpp_brain_vals["kBrainSensorCount"] + cpp_brain_vals["kBrainDriveCount"]
        expected_tot = expected_in + cpp_brain_vals["kBrainHiddenCount"] + cpp_brain_vals["kBrainOutputCount"]
        mj_in = re.search(r"export\s+const\s+BRAIN_INPUT_COUNT\s*=\s*(\d+)", insp_js)
        mj_tot = re.search(r"export\s+const\s+BRAIN_TOTAL_NODES\s*=\s*(\d+)", insp_js)
        if not mj_in or int(mj_in.group(1)) != expected_in:
            errors.append(f"CTRNN input count mismatch: expected {expected_in}, JS={mj_in.group(1) if mj_in else '?'}")
        if not mj_tot or int(mj_tot.group(1)) != expected_tot:
            errors.append(f"CTRNN total node count mismatch: expected {expected_tot}, JS={mj_tot.group(1) if mj_tot else '?'}")

    # 8. WASM Client Core ABI & wasm_bridge.js parity
    for wire_const, wasm_const in [
        ("kMaxNearStreamEntities", "kWasmMaxNearEntities"),
        ("kMaxStreamMicroFauna", "kWasmMaxMicroEntities"),
    ]:
        mw = re.search(rf"\b{wire_const}\s*=\s*(\d+)U?", wire_hpp)
        mc = re.search(rf"\b{wasm_const}\s*=\s*(\d+)U?", wasm_hpp)
        if not mw or not mc or int(mw.group(1)) != int(mc.group(1)):
            errors.append(
                f"WASM streaming cap mismatch: {wire_const}={mw.group(1) if mw else '?'} "
                f"vs {wasm_const}={mc.group(1) if mc else '?'}"
            )

    bridge_enum_checks = [
        (
            "WASM_INGEST",
            [
                ("kWasmIngestInvalid", "INVALID"),
                ("kWasmIngestWorldInit", "WORLD_INIT"),
                ("kWasmIngestFrameDelta", "FRAME_DELTA"),
                ("kWasmIngestFieldSnapshot", "FIELD_SNAPSHOT"),
                ("kWasmIngestTerrainPatch", "TERRAIN_PATCH"),
            ],
            False,
        ),
        (
            "WASM_QUALITY",
            [
                ("kWasmQualityPixel2x", "PIXEL_2X"),
                ("kWasmQualityPixel3x", "PIXEL_3X"),
                ("kWasmQualityCrisp1x", "CRISP_1X"),
            ],
            False,
        ),
        (
            "WASM_OVERLAY",
            [
                ("kWasmOverlayBiome", "BIOME"),
                ("kWasmOverlayNutrient", "NUTRIENT"),
                ("kWasmOverlayTemp", "TEMP"),
                ("kWasmOverlayFlow", "FLOW"),
                ("kWasmOverlayPhero", "PHERO"),
                ("kWasmOverlayVision", "VISION"),
                ("kWasmOverlaySocial", "SOCIAL"),
                ("kWasmOverlayAcoustics", "ACOUSTICS"),
            ],
            True,
        ),
        (
            "WASM_TEX_DIRTY",
            [
                ("kWasmTexDirtyEco", "ECO"),
                ("kWasmTexDirtyPhero", "PHERO"),
                ("kWasmTexDirtyHeight", "HEIGHT"),
            ],
            True,
        ),
    ]
    for js_obj, pairs, is_shift in bridge_enum_checks:
        js_block = extract_brace_block(wasm_bridge_js, rf"{js_obj}\s*=\s*\{{")
        for cpp_name, js_name in pairs:
            if is_shift:
                mc = re.search(rf"\b{cpp_name}\s*=\s*1U?\s*<<\s*(\d+)", wasm_hpp)
                mj = re.search(rf"\b{js_name}\s*:\s*1\s*<<\s*(\d+)", js_block)
            else:
                mc = re.search(rf"\b{cpp_name}\s*=\s*(\d+)U?", wasm_hpp)
                mj = re.search(rf"\b{js_name}\s*:\s*(\d+)", js_block)
            if not mc or not mj or int(mc.group(1)) != int(mj.group(1)):
                errors.append(
                    f"WASM bridge constant mismatch: {cpp_name}={mc.group(1) if mc else '?'} "
                    f"vs {js_obj}.{js_name}={mj.group(1) if mj else '?'}"
                )

    for cpp_cnt, js_field in [
        ("kWasmOrganAtlasMeshCount", "organOffsets"),
        ("kWasmOrganAtlasMeshCount", "organCounts"),
        ("kWasmFloraBucketCount", "floraOffsets"),
        ("kWasmFloraBucketCount", "floraCounts"),
        ("kWasmWorldObjBucketCount", "worldObjOffsets"),
        ("kWasmWorldObjBucketCount", "worldObjCounts"),
        ("kWasmEffectBucketCount", "effectOffsets"),
        ("kWasmEffectBucketCount", "effectCounts"),
    ]:
        mc = re.search(rf"\b{cpp_cnt}\s*=\s*(\d+)U?", wasm_hpp)
        mj = re.search(rf"\b{js_field}\s*:\s*new\s+Uint32Array\((\d+)\)", wasm_bridge_js)
        if not mc or not mj or int(mc.group(1)) != int(mj.group(1)):
            errors.append(
                f"WASM descriptor array length mismatch: {cpp_cnt}={mc.group(1) if mc else '?'} "
                f"vs {js_field}=Uint32Array({mj.group(1) if mj else '?'})"
            )


def check_determinism_and_hygiene(errors: list[str]) -> None:
    cmake = read_text("CMakeLists.txt")
    if "-ffp-contract=off" not in cmake:
        errors.append("CMakeLists.txt: missing mandatory -ffp-contract=off flag for determinism")

    banned_re = re.compile(r"\b(std::rand|srand|rand)\s*\(")
    for folder in ("include", "src"):
        for path in sorted((ROOT / folder).rglob("*")):
            if not path.is_file() or path.suffix not in {".hpp", ".cpp", ".h"}:
                continue
            code = strip_cpp_comments(path.read_text(encoding="utf-8"))
            if banned_re.search(code):
                errors.append(
                    f"{path.relative_to(ROOT).as_posix()}: banned non-deterministic PRNG call (rand/srand); use cc::Rng"
                )

    for forbidden in ("CMakeCache.txt", "Makefile", "build.ninja"):
        if (ROOT / forbidden).exists():
            errors.append(
                f"In-source build artifact found in workspace root: {forbidden} (remove it and use scripts/build.sh)"
            )


def main() -> int:
    errors: list[str] = []
    checks = [
        ("web_assets_sync", check_web_assets),
        ("ctest_registration", check_ctest_registration),
        ("entity_pool_soa_sync", check_entity_pool_soa),
        ("protocol_and_enum_parity", check_protocol_and_enum_parity),
        ("determinism_and_hygiene", check_determinism_and_hygiene),
    ]

    for name, fn in checks:
        before = len(errors)
        fn(errors)
        status = "PASS" if len(errors) == before else "FAIL"
        print(f"[{status}] {name}")

    if errors:
        print("\nInvariant check failed:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nAll static repository invariants passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
