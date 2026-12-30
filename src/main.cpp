#include "cc/config.hpp"
#include "cc/brain.hpp"
#include "cc/persistence.hpp"
#include "cc/server.hpp"
#include "cc/simulation.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_signal_stop{false};

void handle_shutdown_signal(int) {
    g_signal_stop.store(true, std::memory_order_release);
}

struct CliOptions {
    cc::WorldConfig config{};
    uint64_t ticks = 500;
    uint64_t report_every = 0;
    bool verify_determinism = false;
    bool benchmark = false;
    bool max_entities_explicit = false;
    bool disassemble_top = false;
    std::string save_world_path;
    std::string load_world_path;
    std::string export_genome_path;
    // Interactive Server Mode options (Milestone 4)
    bool serve = false;
    bool start_paused = false;
    std::string bind_host = "0.0.0.0";
    uint16_t port = 8080;
    std::string web_dir;
};

const char* preset_name(cc::MapPreset preset) {
    switch (preset) {
        case cc::MapPreset::Archipelago: return "archipelago";
        case cc::MapPreset::RiverDelta: return "river_delta";
        case cc::MapPreset::VolcanicAtoll: return "volcanic_atoll";
        case cc::MapPreset::AlpineLakes: return "alpine_lakes";
        case cc::MapPreset::CanyonOasis: return "canyon_oasis";
        case cc::MapPreset::Continent: return "continent";
        default: return "continent";
    }
}

const char* biome_target_name(cc::BiomeTarget b) {
    switch (b) {
        case cc::BiomeTarget::Diverse: return "diverse";
        case cc::BiomeTarget::DeepSea: return "deep_sea";
        case cc::BiomeTarget::ShallowsReef: return "shallows_reef";
        case cc::BiomeTarget::BeachMarsh: return "beach_marsh";
        case cc::BiomeTarget::Meadow: return "meadow";
        case cc::BiomeTarget::Forest: return "forest";
        case cc::BiomeTarget::Desert: return "desert";
        case cc::BiomeTarget::Alpine: return "alpine";
        case cc::BiomeTarget::Swamp: return "swamp";
        case cc::BiomeTarget::Savanna: return "savanna";
        case cc::BiomeTarget::Tundra: return "tundra";
        case cc::BiomeTarget::Volcanic: return "volcanic";
        default: return "diverse";
    }
}

const char* weather_mode_name(cc::WeatherMode m) {
    switch (m) {
        case cc::WeatherMode::Dynamic: return "dynamic";
        case cc::WeatherMode::PinnedClear: return "clear";
        case cc::WeatherMode::PinnedOvercastFog: return "fog";
        case cc::WeatherMode::PinnedRain: return "rain";
        case cc::WeatherMode::PinnedThunderstorm: return "storm";
        case cc::WeatherMode::PinnedDroughtHeatwave: return "drought";
        case cc::WeatherMode::PinnedSnowStorm: return "snow";
        default: return "dynamic";
    }
}

const char* origin_name(cc::StartOrigin origin) {
    return origin == cc::StartOrigin::AquaticOrigin ? "aquatic" : "multi";
}

bool parse_preset(const std::string& s, cc::MapPreset& out) {
    if (s == "archipelago") { out = cc::MapPreset::Archipelago; return true; }
    if (s == "river_delta") { out = cc::MapPreset::RiverDelta; return true; }
    if (s == "volcanic_atoll") { out = cc::MapPreset::VolcanicAtoll; return true; }
    if (s == "alpine_lakes") { out = cc::MapPreset::AlpineLakes; return true; }
    if (s == "canyon_oasis") { out = cc::MapPreset::CanyonOasis; return true; }
    if (s == "continent") { out = cc::MapPreset::Continent; return true; }
    return false;
}

bool parse_biome_target(const std::string& s, cc::BiomeTarget& out) {
    if (s == "diverse" || s == "auto") { out = cc::BiomeTarget::Diverse; return true; }
    if (s == "deep_sea") { out = cc::BiomeTarget::DeepSea; return true; }
    if (s == "shallows_reef" || s == "reef") { out = cc::BiomeTarget::ShallowsReef; return true; }
    if (s == "beach_marsh" || s == "marsh") { out = cc::BiomeTarget::BeachMarsh; return true; }
    if (s == "meadow") { out = cc::BiomeTarget::Meadow; return true; }
    if (s == "forest") { out = cc::BiomeTarget::Forest; return true; }
    if (s == "desert") { out = cc::BiomeTarget::Desert; return true; }
    if (s == "alpine") { out = cc::BiomeTarget::Alpine; return true; }
    if (s == "swamp") { out = cc::BiomeTarget::Swamp; return true; }
    if (s == "savanna") { out = cc::BiomeTarget::Savanna; return true; }
    if (s == "tundra") { out = cc::BiomeTarget::Tundra; return true; }
    if (s == "volcanic") { out = cc::BiomeTarget::Volcanic; return true; }
    return false;
}

bool parse_weather_mode(const std::string& s, cc::WeatherMode& out) {
    if (s == "dynamic") { out = cc::WeatherMode::Dynamic; return true; }
    if (s == "clear") { out = cc::WeatherMode::PinnedClear; return true; }
    if (s == "fog" || s == "overcast") { out = cc::WeatherMode::PinnedOvercastFog; return true; }
    if (s == "rain") { out = cc::WeatherMode::PinnedRain; return true; }
    if (s == "storm" || s == "thunderstorm") { out = cc::WeatherMode::PinnedThunderstorm; return true; }
    if (s == "drought" || s == "heatwave") { out = cc::WeatherMode::PinnedDroughtHeatwave; return true; }
    if (s == "snow" || s == "blizzard") { out = cc::WeatherMode::PinnedSnowStorm; return true; }
    return false;
}

bool parse_origin(const std::string& s, cc::StartOrigin& out) {
    if (s == "multi" || s == "multi_habitat") { out = cc::StartOrigin::MultiHabitat; return true; }
    if (s == "aquatic" || s == "aquatic_origin") { out = cc::StartOrigin::AquaticOrigin; return true; }
    return false;
}

void print_usage(const char* prog) {
    std::cout
        << "Critter Commons 3D — 3D Amphibious Heightfield Evolutionary Artificial Life Simulator\n"
        << "Usage: " << prog << " [options]\n\n"
        << "Interactive Server Options:\n"
        << "  --serve                     Run embedded HTTP + binary WebSocket server with WebGL2 UI\n"
        << "  --host <ip>                 Bind IPv4 address (default: 0.0.0.0)\n"
        << "  --port <N>                  Bind TCP port, 0 = ephemeral (default: 8080)\n"
        << "  --web-dir <path>            Serve frontend assets from disk instead of embedded binary\n"
        << "  --paused                    Start interactive server paused\n\n"
        << "Simulation & Headless Options:\n"
        << "  --ticks <N>                 Number of simulation ticks to run in headless mode (default: 500)\n"
        << "  --entities <N>              Initial entity count (default: 2000)\n"
        << "  --max-entities <N>          Pre-allocated pool capacity (default: max(65536, entities))\n"
        << "  --threads <N>               Worker thread count, 0 = auto (default: 0)\n"
        << "  --seed <U64>                Deterministic RNG seed (default: 42)\n"
        << "  --world-size <F>            Square world width & height (default: 4096)\n"
        << "  --grid-size <N>             Environmental field grid width & height (default: 256)\n"
        << "  --cell-size <F>             Spatial hash target cell size (default: 32)\n"
        << "  --topology <mode>           'bounded' (default) or 'toroidal'\n"
        << "  --preset <name>             Map preset: continent (default), archipelago, river_delta,\n"
        << "                              volcanic_atoll, alpine_lakes, canyon_oasis\n"
        << "  --biome <name>              Procedural biome target: diverse (default), deep_sea, shallows_reef,\n"
        << "                              beach_marsh, meadow, forest, desert, alpine, swamp, savanna, tundra, volcanic\n"
        << "  --weather <mode>            Weather mode: dynamic (default), off, clear, fog, rain, storm, drought, snow\n"
        << "  --weather-intensity <F>     Global weather vigor multiplier in [0, 3] (default: 1.0)\n"
        << "  --origin <mode>             Start origin: 'multi' (default) or 'aquatic'\n"
        << "  --abiogenesis-floor <N>     Soft abiogenesis population floor (default: 0 = disabled)\n"
        << "  --save-world <path>         Save final world snapshot to .ccworld file (v3)\n"
        << "  --load-world <path>         Load initial world snapshot from .ccworld file (v3)\n"
        << "  --export-genome <path>      Export top living creature's genome to .ccgenome file (v3)\n"
        << "  --disassemble-top           Print Plastic CTRNN brain topology of top creature\n"
        << "  --report-every <N>          Print telemetry every N ticks (default: 0 = summary only)\n"
        << "  --deterministic             Enable StrictBitwise canonical determinism mode (1..N thread hash parity)\n"
        << "  --fast-parallel             Force unlocked FastParallel execution mode (default)\n"
        << "  --no-sim-lod                Disable Tier-2 adaptive 30Hz cruise / dormant simulation LOD\n"
        << "  --perception-stride <N>     Staggered perception stride ticks (default: 4 = 15Hz)\n"
        << "  --field-stride <N>          FieldGrid step interval ticks (default: 4 = 15Hz)\n"
        << "  --micro-fauna <N>           Initial micro-fauna count (default: 2400)\n"
        << "  --max-micro-fauna <N>       Pre-allocated MicroFaunaPool capacity (default: max(6144, micro-fauna))\n"
        << "  --verify-determinism        Compare 1-thread vs --threads final state hashes (implies --deterministic)\n"
        << "  --benchmark                 Run multi-core thread scaling benchmark\n"
        << "  -h, --help                  Show this help message\n";
}

bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] < '0' || s[0] > '9') {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long val = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

bool parse_u32(const std::string& s, uint32_t& out) {
    uint64_t v = 0;
    if (!parse_u64(s, v) || v > 0xFFFFFFFFULL) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_f32(const std::string& s, float& out) {
    if (s.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const float val = std::strtof(s.c_str(), &end);
    if (errno != 0 || end == nullptr || *end != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

std::string hex_hash(uint64_t h) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

void print_stats_line(const cc::SimStats& st) {
    std::cout << "  tick=" << std::setw(6) << st.tick
              << " alive=" << std::setw(5) << st.alive_entities
              << " spp=" << std::setw(3) << st.extant_species << "/" << st.total_species
              << " gen=" << std::setw(2) << st.max_generation
              << " asex=" << std::setw(4) << st.total_asexual_births
              << " sex=" << std::setw(4) << st.total_sexual_births
              << " spores=" << std::setw(4) << st.total_spores_launched
              << " deaths=" << std::setw(4) << st.total_deaths
              << " matter=" << std::fixed << std::setprecision(2) << st.total_matter
              << " sun=" << std::setprecision(2) << st.global_sunlight
              << " meanE=" << std::setprecision(2) << st.mean_energy
              << "\n";
}

struct RunResult {
    double elapsed_sec = 0.0;
    uint64_t final_hash = 0;
    uint64_t total_entity_steps = 0;
    cc::SimStats initial_stats{};
    cc::SimStats final_stats{};
    uint32_t threads_used = 1;
};

RunResult execute_run(const cc::WorldConfig& cfg, uint64_t ticks, uint64_t report_every) {
    cc::Simulation sim(cfg);
    RunResult res{};
    res.threads_used = sim.thread_count();
    res.initial_stats = sim.compute_stats();

    if (report_every > 0) {
        print_stats_line(res.initial_stats);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t t = 1; t <= ticks; ++t) {
        res.total_entity_steps += sim.entities().count();
        sim.step();
        if (report_every > 0 && (t % report_every == 0)) {
            print_stats_line(sim.compute_stats());
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    res.final_stats = sim.compute_stats();
    res.final_hash = sim.compute_state_hash();
    return res;
}

int run_benchmark(const CliOptions& opts) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        hw = 1;
    }

    std::vector<uint32_t> thread_counts = {1};
    for (uint32_t t : {2U, 4U, 8U, hw}) {
        if (t <= hw && std::find(thread_counts.begin(), thread_counts.end(), t) == thread_counts.end()) {
            thread_counts.push_back(t);
        }
    }
    if (opts.config.num_threads > 0 &&
        std::find(thread_counts.begin(), thread_counts.end(), opts.config.num_threads) == thread_counts.end()) {
        thread_counts.push_back(opts.config.num_threads);
    }
    std::sort(thread_counts.begin(), thread_counts.end());

    const bool strict_det =
        (opts.config.determinism_mode == cc::DeterminismMode::StrictBitwise) || opts.verify_determinism;

    std::cout << "=== Critter Commons 3D Headless Scaling Benchmark ===\n"
              << "World: " << opts.config.world_width << "x" << opts.config.world_height
              << " (" << (opts.config.topology == cc::Topology::Toroidal ? "toroidal" : "bounded")
              << ", preset=" << preset_name(opts.config.map_preset)
              << ", biome=" << biome_target_name(opts.config.biome_target)
              << ", weather=" << (opts.config.enable_weather ? weather_mode_name(opts.config.weather_mode) : "off")
              << ", origin=" << origin_name(opts.config.start_origin) << ")"
              << ", FieldGrid: " << opts.config.grid_width << "x" << opts.config.grid_height
              << ", Entities: " << opts.config.initial_entities
              << ", MicroFauna: " << opts.config.initial_micro_fauna
              << ", Ticks: " << opts.ticks
              << ", Mode: " << (strict_det ? "StrictBitwise" : "FastParallel")
              << ", Seed: " << opts.config.seed
              << ", HW Cores: " << hw << "\n\n";

    std::cout << std::left
              << std::setw(9) << "Threads"
              << std::setw(12) << "Time(s)"
              << std::setw(13) << "Ticks/s"
              << std::setw(12) << "ms/tick"
              << std::setw(16) << "MEntity-step/s"
              << std::setw(10) << "Speedup"
              << std::setw(20) << "StateHash"
              << (strict_det ? "DetMatch\n" : "MatterDrift\n");
    std::cout << std::string(104, '-') << "\n";

    double base_sec = 0.0;
    uint64_t ref_hash = 0;
    bool all_match = true;
    bool matter_ok = true;

    for (uint32_t tc : thread_counts) {
        cc::WorldConfig cfg = opts.config;
        cfg.num_threads = tc;
        if (strict_det) {
            cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        }
        const RunResult r = execute_run(cfg, opts.ticks, 0);

        if (tc == thread_counts.front()) {
            base_sec = r.elapsed_sec;
            ref_hash = r.final_hash;
        }

        const double tps = r.elapsed_sec > 0.0 ? static_cast<double>(opts.ticks) / r.elapsed_sec : 0.0;
        const double ms_per_tick = opts.ticks > 0 ? (r.elapsed_sec * 1000.0) / static_cast<double>(opts.ticks) : 0.0;
        const double ment_per_sec = r.elapsed_sec > 0.0
            ? static_cast<double>(r.total_entity_steps) / (r.elapsed_sec * 1e6)
            : 0.0;
        const double speedup = (r.elapsed_sec > 0.0 && base_sec > 0.0) ? (base_sec / r.elapsed_sec) : 1.0;
        const bool match = (r.final_hash == ref_hash);
        if (!match) {
            all_match = false;
        }
        const double drift = std::abs(r.final_stats.total_matter - r.initial_stats.total_matter);
        const double tol = std::max(1e-2, 1e-5 * std::abs(r.initial_stats.total_matter));
        if (drift > tol) {
            matter_ok = false;
        }

        std::cout << std::left
                  << std::setw(9) << tc
                  << std::fixed << std::setprecision(4) << std::setw(12) << r.elapsed_sec
                  << std::setprecision(1) << std::setw(13) << tps
                  << std::setprecision(3) << std::setw(12) << ms_per_tick
                  << std::setprecision(2) << std::setw(16) << ment_per_sec
                  << std::setprecision(2) << std::setw(10) << speedup
                  << std::setw(20) << hex_hash(r.final_hash);
        if (strict_det) {
            std::cout << (match ? "PASS" : "FAIL") << "\n";
        } else {
            std::cout << std::scientific << std::setprecision(2) << drift << "\n";
        }
    }

    if (strict_det) {
        if (!all_match) {
            std::cerr << "\nERROR: Non-deterministic state hash mismatch across thread counts!\n";
            return 1;
        }
        std::cout << "\nAll thread counts matched reference hash " << hex_hash(ref_hash) << " (bitwise deterministic).\n";
    } else {
        if (!matter_ok) {
            std::cerr << "\nERROR: Closed-system matter conservation drift exceeded tolerance!\n";
            return 1;
        }
        std::cout << "\nFastParallel benchmark passed closed-system matter conservation across all thread counts.\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts{};
    bool entities_explicit = false;
    bool threads_explicit = false;
    bool determinism_explicit = false;
    bool max_micro_explicit = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--serve") {
            opts.serve = true;
        } else if (arg == "--paused") {
            opts.start_paused = true;
        } else if (arg == "--host") {
            const char* v = need_val("--host");
            if (!v) return 2;
            opts.bind_host = v;
        } else if (arg == "--port") {
            const char* v = need_val("--port");
            uint32_t p = 0;
            if (!v || !parse_u32(v, p) || p > 65535U) {
                std::cerr << "Invalid --port value\n";
                return 2;
            }
            opts.port = static_cast<uint16_t>(p);
        } else if (arg == "--web-dir") {
            const char* v = need_val("--web-dir");
            if (!v) return 2;
            opts.web_dir = v;
        } else if (arg == "--ticks") {
            const char* v = need_val("--ticks");
            if (!v || !parse_u64(v, opts.ticks)) {
                std::cerr << "Invalid --ticks value\n";
                return 2;
            }
        } else if (arg == "--entities") {
            const char* v = need_val("--entities");
            if (!v || !parse_u32(v, opts.config.initial_entities)) {
                std::cerr << "Invalid --entities value\n";
                return 2;
            }
            entities_explicit = true;
        } else if (arg == "--max-entities") {
            const char* v = need_val("--max-entities");
            if (!v || !parse_u32(v, opts.config.max_entities)) {
                std::cerr << "Invalid --max-entities value\n";
                return 2;
            }
            opts.max_entities_explicit = true;
        } else if (arg == "--threads") {
            const char* v = need_val("--threads");
            if (!v || !parse_u32(v, opts.config.num_threads)) {
                std::cerr << "Invalid --threads value\n";
                return 2;
            }
            threads_explicit = true;
        } else if (arg == "--seed") {
            const char* v = need_val("--seed");
            if (!v || !parse_u64(v, opts.config.seed)) {
                std::cerr << "Invalid --seed value\n";
                return 2;
            }
        } else if (arg == "--world-size") {
            const char* v = need_val("--world-size");
            float ws = 0.0f;
            if (!v || !parse_f32(v, ws)) {
                std::cerr << "Invalid --world-size value\n";
                return 2;
            }
            opts.config.world_width = ws;
            opts.config.world_height = ws;
        } else if (arg == "--grid-size") {
            const char* v = need_val("--grid-size");
            uint32_t gs = 0;
            if (!v || !parse_u32(v, gs)) {
                std::cerr << "Invalid --grid-size value\n";
                return 2;
            }
            opts.config.grid_width = gs;
            opts.config.grid_height = gs;
        } else if (arg == "--cell-size") {
            const char* v = need_val("--cell-size");
            if (!v || !parse_f32(v, opts.config.spatial_cell_size)) {
                std::cerr << "Invalid --cell-size value\n";
                return 2;
            }
        } else if (arg == "--topology") {
            const char* v = need_val("--topology");
            if (!v) return 2;
            const std::string mode(v);
            if (mode == "toroidal") {
                opts.config.topology = cc::Topology::Toroidal;
            } else if (mode == "bounded") {
                opts.config.topology = cc::Topology::Bounded;
            } else {
                std::cerr << "Invalid --topology value: " << mode << " (expected toroidal|bounded)\n";
                return 2;
            }
        } else if (arg == "--preset") {
            const char* v = need_val("--preset");
            if (!v || !parse_preset(v, opts.config.map_preset)) {
                std::cerr << "Invalid --preset value (expected continent|archipelago|river_delta|volcanic_atoll|alpine_lakes|canyon_oasis)\n";
                return 2;
            }
        } else if (arg == "--biome") {
            const char* v = need_val("--biome");
            if (!v || !parse_biome_target(v, opts.config.biome_target)) {
                std::cerr << "Invalid --biome value (expected diverse|deep_sea|shallows_reef|beach_marsh|meadow|forest|desert|alpine|swamp|savanna|tundra|volcanic)\n";
                return 2;
            }
        } else if (arg == "--weather") {
            const char* v = need_val("--weather");
            if (!v) return 2;
            const std::string ws(v);
            if (ws == "off" || ws == "none" || ws == "disabled") {
                opts.config.enable_weather = false;
            } else if (parse_weather_mode(ws, opts.config.weather_mode)) {
                opts.config.enable_weather = true;
            } else {
                std::cerr << "Invalid --weather value (expected dynamic|off|clear|fog|rain|storm|drought|snow)\n";
                return 2;
            }
        } else if (arg == "--weather-intensity") {
            const char* v = need_val("--weather-intensity");
            if (!v || !parse_f32(v, opts.config.weather_intensity)) {
                std::cerr << "Invalid --weather-intensity value\n";
                return 2;
            }
        } else if (arg == "--origin") {
            const char* v = need_val("--origin");
            if (!v || !parse_origin(v, opts.config.start_origin)) {
                std::cerr << "Invalid --origin value (expected multi|aquatic)\n";
                return 2;
            }
        } else if (arg == "--abiogenesis-floor") {
            const char* v = need_val("--abiogenesis-floor");
            if (!v || !parse_u32(v, opts.config.abiogenesis_floor)) {
                std::cerr << "Invalid --abiogenesis-floor value\n";
                return 2;
            }
        } else if (arg == "--save-world") {
            const char* v = need_val("--save-world");
            if (!v) return 2;
            opts.save_world_path = v;
        } else if (arg == "--load-world") {
            const char* v = need_val("--load-world");
            if (!v) return 2;
            opts.load_world_path = v;
        } else if (arg == "--export-genome") {
            const char* v = need_val("--export-genome");
            if (!v) return 2;
            opts.export_genome_path = v;
        } else if (arg == "--disassemble-top") {
            opts.disassemble_top = true;
        } else if (arg == "--report-every") {
            const char* v = need_val("--report-every");
            if (!v || !parse_u64(v, opts.report_every)) {
                std::cerr << "Invalid --report-every value\n";
                return 2;
            }
        } else if (arg == "--deterministic") {
            opts.config.determinism_mode = cc::DeterminismMode::StrictBitwise;
            determinism_explicit = true;
        } else if (arg == "--fast-parallel") {
            opts.config.determinism_mode = cc::DeterminismMode::FastParallel;
            determinism_explicit = true;
        } else if (arg == "--no-sim-lod") {
            opts.config.enable_sim_lod = false;
        } else if (arg == "--perception-stride") {
            const char* v = need_val("--perception-stride");
            if (!v || !parse_u32(v, opts.config.perception_stride_ticks)) {
                std::cerr << "Invalid --perception-stride value\n";
                return 2;
            }
        } else if (arg == "--field-stride") {
            const char* v = need_val("--field-stride");
            if (!v || !parse_u32(v, opts.config.field_step_interval_ticks)) {
                std::cerr << "Invalid --field-stride value\n";
                return 2;
            }
        } else if (arg == "--micro-fauna") {
            const char* v = need_val("--micro-fauna");
            if (!v || !parse_u32(v, opts.config.initial_micro_fauna)) {
                std::cerr << "Invalid --micro-fauna value\n";
                return 2;
            }
        } else if (arg == "--max-micro-fauna") {
            const char* v = need_val("--max-micro-fauna");
            if (!v || !parse_u32(v, opts.config.max_micro_fauna)) {
                std::cerr << "Invalid --max-micro-fauna value\n";
                return 2;
            }
            max_micro_explicit = true;
        } else if (arg == "--verify-determinism") {
            opts.verify_determinism = true;
        } else if (arg == "--benchmark") {
            opts.benchmark = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (opts.verify_determinism && !determinism_explicit) {
        opts.config.determinism_mode = cc::DeterminismMode::StrictBitwise;
    }

    if (opts.serve && !entities_explicit) {
        opts.config.initial_entities = 2000;
    }

    if (!opts.max_entities_explicit) {
        const double area_ratio = (static_cast<double>(opts.config.world_width) *
                                   static_cast<double>(opts.config.world_height)) /
                                  (2048.0 * 2048.0);
        const uint32_t area_cap = static_cast<uint32_t>(
            std::clamp(16384.0 * std::max(1.0, area_ratio), 16384.0, 262144.0)
        );
        opts.config.max_entities = std::max(area_cap, opts.config.initial_entities);
    }

    if (!max_micro_explicit && opts.config.initial_micro_fauna > opts.config.max_micro_fauna) {
        opts.config.max_micro_fauna = opts.config.initial_micro_fauna;
    }

    if (auto err = opts.config.validate(); err.has_value()) {
        std::cerr << "Configuration error: " << *err << "\n";
        return 2;
    }

    if (opts.benchmark) {
        return run_benchmark(opts);
    }

    std::unique_ptr<cc::Simulation> sim_ptr;
    if (!opts.load_world_path.empty()) {
        std::string err;
        const std::optional<uint32_t> thr_override =
            threads_explicit ? std::optional<uint32_t>(opts.config.num_threads) : std::nullopt;
        sim_ptr = cc::load_world_file(opts.load_world_path, &err, thr_override);
        if (!sim_ptr) {
            std::cerr << "Failed to load .ccworld: " << err << "\n";
            return 1;
        }
    } else {
        sim_ptr = std::make_unique<cc::Simulation>(opts.config);
    }

    if (opts.serve) {
        cc::ServerConfig scfg{};
        scfg.bind_host = opts.bind_host;
        scfg.port = opts.port;
        scfg.web_dir = opts.web_dir;
        scfg.start_paused = opts.start_paused;

        cc::SimServer server(std::move(sim_ptr), scfg);
        std::string err;
        if (!server.start(&err)) {
            std::cerr << "Failed to start interactive server: " << err << "\n";
            return 1;
        }

        g_signal_stop.store(false, std::memory_order_release);
        std::signal(SIGINT, handle_shutdown_signal);
        std::signal(SIGTERM, handle_shutdown_signal);
#ifdef SIGPIPE
        std::signal(SIGPIPE, SIG_IGN);
#endif

        std::cout << "Critter Commons Interactive Server running\n"
                  << "  URL:      http://localhost:" << server.bound_port() << "/\n"
                  << "  Bind:     " << opts.bind_host << ":" << server.bound_port() << "\n"
                  << "  Assets:   " << (opts.web_dir.empty() ? "embedded" : opts.web_dir) << "\n"
                  << "  State:    " << (opts.start_paused ? "paused" : "running") << "\n"
                  << "Press Ctrl+C to stop.\n" << std::flush;

        while (!g_signal_stop.load(std::memory_order_acquire) && server.is_running()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        std::cout << "\nShutting down server (tick=" << server.current_tick() << ")...\n";
        server.stop();
        return 0;
    }

    cc::Simulation& sim = *sim_ptr;
    RunResult res{};
    res.threads_used = sim.thread_count();
    res.initial_stats = sim.compute_stats();
    if (opts.report_every > 0) {
        print_stats_line(res.initial_stats);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t t = 1; t <= opts.ticks; ++t) {
        res.total_entity_steps += sim.entities().count();
        sim.step();
        if (opts.report_every > 0 && (t % opts.report_every == 0)) {
            print_stats_line(sim.compute_stats());
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    res.final_stats = sim.compute_stats();
    res.final_hash = sim.compute_state_hash();

    const double tps = res.elapsed_sec > 0.0 ? static_cast<double>(opts.ticks) / res.elapsed_sec : 0.0;
    const double ms_per_tick = opts.ticks > 0 ? (res.elapsed_sec * 1000.0) / static_cast<double>(opts.ticks) : 0.0;
    const double matter_drift = res.final_stats.total_matter - res.initial_stats.total_matter;

    std::cout << "Critter Commons 3D Headless Run Complete\n"
              << "  World:          preset=" << preset_name(sim.config().map_preset)
              << " origin=" << origin_name(sim.config().start_origin)
              << " (" << (sim.config().topology == cc::Topology::Toroidal ? "toroidal" : "bounded") << ")\n"
              << "  Threads:        " << res.threads_used << "\n"
              << "  Ticks:          " << opts.ticks << " (world tick=" << res.final_stats.tick << ")\n"
              << "  Elapsed:        " << std::fixed << std::setprecision(4) << res.elapsed_sec << " s"
              << " (" << std::setprecision(1) << tps << " ticks/s, "
              << std::setprecision(3) << ms_per_tick << " ms/tick)\n"
              << "  Alive Entities: " << res.final_stats.alive_entities
              << " (segments: " << res.final_stats.total_cells
              << ", spores: " << res.final_stats.spore_entities
              << ", latched: " << res.final_stats.latched_entities
              << ", dormant: " << res.final_stats.dormant_entities << ")\n"
              << "  Habitats:       aquatic=" << res.final_stats.habitat_aquatic
              << " amphibious=" << res.final_stats.habitat_amphibious
              << " terrestrial=" << res.final_stats.habitat_terrestrial
              << " meanO2=" << std::setprecision(2) << res.final_stats.mean_oxygen
              << " meanHyd=" << std::setprecision(2) << res.final_stats.mean_hydration << "\n"
              << "  Phylogeny:      extant=" << res.final_stats.extant_species
              << " total_clades=" << res.final_stats.total_species
              << " extinct=" << res.final_stats.extinct_species
              << " max_gen=" << res.final_stats.max_generation
              << " mean_gp_len=" << std::setprecision(1) << res.final_stats.mean_genome_length
              << " mean_mut=" << std::setprecision(3) << res.final_stats.mean_mutation_rate << "\n"
              << "  Lifecycle:      spawns=" << res.final_stats.total_spawns
              << " asex=" << res.final_stats.total_asexual_births
              << " sex=" << res.final_stats.total_sexual_births
              << " spores=" << res.final_stats.total_spores_launched
              << " abio=" << res.final_stats.total_abiogenesis_spawns
              << " deaths=" << res.final_stats.total_deaths
              << " muts=" << res.final_stats.total_mutations << "\n"
              << "  Total Matter:   " << std::setprecision(4) << res.final_stats.total_matter
              << " (drift: " << std::scientific << std::setprecision(3) << matter_drift << ")\n"
              << "  State Hash:     " << hex_hash(res.final_hash) << "\n";

    if (!opts.save_world_path.empty()) {
        std::string err;
        if (!cc::save_world_file(opts.save_world_path, sim, &err)) {
            std::cerr << "Failed to save .ccworld: " << err << "\n";
            return 1;
        }
        std::cout << "  Saved World:    " << opts.save_world_path << "\n";
    }

    if ((!opts.export_genome_path.empty() || opts.disassemble_top) && sim.entities().count() > 0U) {
        const auto& pool = sim.entities();
        uint32_t top_i = 0U;
        for (uint32_t i = 1U; i < pool.count(); ++i) {
            if (pool.energy[i] > pool.energy[top_i]) {
                top_i = i;
            }
        }
        if (!opts.export_genome_path.empty()) {
            cc::GenomeFileData gd{};
            gd.genome = sim.extract_genome(top_i);
            gd.species_id = pool.species_id[top_i];
            gd.generation = pool.generation[top_i];
            gd.name = "species_" + std::to_string(gd.species_id) + "_gen_" + std::to_string(gd.generation);
            std::string err;
            if (!cc::save_genome_file(opts.export_genome_path, gd, &err)) {
                std::cerr << "Failed to export .ccgenome: " << err << "\n";
                return 1;
            }
            std::cout << "  Exported Genome:" << opts.export_genome_path << "\n";
        }
        if (opts.disassemble_top) {
            std::cout << "\n--- Top Creature CTRNN Brain (id=" << pool.id[top_i]
                      << " species=" << pool.species_id[top_i]
                      << " gen=" << pool.generation[top_i]
                      << " segs=" << static_cast<uint32_t>(pool.body[top_i].grown_count)
                      << " E=" << std::fixed << std::setprecision(2) << pool.energy[top_i] << ") ---\n"
                      << cc::describe_brain(pool.brain[top_i], &pool.brain_state[top_i]) << "\n";
        }
    }

    if (opts.verify_determinism) {
        uint64_t ref_hash = 0;
        if (!opts.load_world_path.empty()) {
            std::string err;
            auto ref_sim = cc::load_world_file(opts.load_world_path, &err, 1U);
            if (!ref_sim) {
                std::cerr << "Failed to reload .ccworld for determinism check: " << err << "\n";
                return 1;
            }
            for (uint64_t t = 1; t <= opts.ticks; ++t) {
                ref_sim->step();
            }
            ref_hash = ref_sim->compute_state_hash();
        } else {
            cc::WorldConfig single_cfg = opts.config;
            single_cfg.num_threads = 1;
            ref_hash = execute_run(single_cfg, opts.ticks, 0).final_hash;
        }
        if (ref_hash != res.final_hash) {
            std::cerr << "DETERMINISM FAILURE: " << res.threads_used << "-thread hash "
                      << hex_hash(res.final_hash) << " != 1-thread hash "
                      << hex_hash(ref_hash) << "\n";
            return 1;
        }
        std::cout << "  Determinism:    PASS (matched 1-thread reference hash)\n";
    }

    return 0;
}
