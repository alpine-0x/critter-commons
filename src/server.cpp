#include "cc/server.hpp"
#include "cc/embedded_assets.hpp"
#include "cc/net_utils.hpp"
#include "cc/persistence.hpp"
#include "cc/rng.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace cc {

namespace {

constexpr size_t kMaxHttpReadBuf = 65U * 1024U * 1024U;
constexpr size_t kMaxHttpWriteBuf = 65U * 1024U * 1024U;
constexpr size_t kMaxWsReadBuf = 16U * 1024U * 1024U;
constexpr size_t kMaxClientWriteBuf = 8U * 1024U * 1024U;
constexpr size_t kSoftDropWriteBuf = 2U * 1024U * 1024U;
constexpr size_t kMaxConnections = 64U;
constexpr size_t kMaxAnalyticsHistory = 240U;

bool set_nonblocking(int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

std::string build_http_response(
    int status_code,
    const char* status_text,
    const char* content_type,
    const uint8_t* body,
    size_t body_len,
    const std::string& extra_headers = "",
    bool head_only = false
) {
    std::ostringstream os;
    os << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
       << "Content-Type: " << content_type << "\r\n"
       << "Content-Length: " << body_len << "\r\n"
       << "Cache-Control: no-cache\r\n"
       << "Connection: close\r\n"
       << extra_headers
       << "\r\n";
    std::string resp = os.str();
    if (!head_only && body_len > 0 && body != nullptr) {
        resp.append(reinterpret_cast<const char*>(body), body_len);
    }
    return resp;
}

std::string build_http_text(int status_code, const char* status_text, const char* content_type, std::string_view text) {
    return build_http_response(
        status_code, status_text, content_type,
        reinterpret_cast<const uint8_t*>(text.data()), text.size()
    );
}

bool read_static_from_dir(const std::string& web_dir, std::string_view url_path, std::vector<uint8_t>& out, const char*& mime_out) {
    if (web_dir.empty()) {
        return false;
    }
    std::string rel = (url_path == "/") ? "/index.html" : std::string(url_path);
    if (rel.empty() || rel[0] != '/' || rel.find("..") != std::string::npos || rel.find('\\') != std::string::npos) {
        return false;
    }
    std::error_code ec;
    const std::filesystem::path root = std::filesystem::weakly_canonical(web_dir, ec);
    if (ec) return false;
    const std::filesystem::path target = std::filesystem::weakly_canonical(root / rel.substr(1), ec);
    if (ec) return false;

    const std::string root_str = root.generic_string();
    const std::string target_str = target.generic_string();
    if (target_str.size() <= root_str.size() || target_str.compare(0, root_str.size(), root_str) != 0 ||
        target_str[root_str.size()] != '/') {
        return false;
    }
    if (!std::filesystem::is_regular_file(target, ec) || ec) {
        return false;
    }
    std::ifstream f(target, std::ios::binary);
    if (!f) return false;
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    mime_out = guess_mime_type(rel);
    return true;
}

bool get_json_str(const std::unordered_map<std::string, JsonValue>& m, const char* key, std::string& out) {
    const auto it = m.find(key);
    if (it == m.end() || it->second.type != JsonValue::Type::String) return false;
    out = it->second.str_val;
    return true;
}

bool get_json_num(const std::unordered_map<std::string, JsonValue>& m, const char* key, double& out) {
    const auto it = m.find(key);
    if (it == m.end() || it->second.type != JsonValue::Type::Number) return false;
    out = it->second.num_val;
    return true;
}

bool get_json_bool(const std::unordered_map<std::string, JsonValue>& m, const char* key, bool& out) {
    const auto it = m.find(key);
    if (it == m.end() || it->second.type != JsonValue::Type::Bool) return false;
    out = it->second.bool_val;
    return true;
}

bool parse_double_str(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == nullptr || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_u64_str(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] < '0' || s[0] > '9') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

const char* preset_to_str(MapPreset p) noexcept {
    switch (p) {
        case MapPreset::Archipelago: return "archipelago";
        case MapPreset::RiverDelta: return "river_delta";
        case MapPreset::VolcanicAtoll: return "volcanic_atoll";
        case MapPreset::AlpineLakes: return "alpine_lakes";
        case MapPreset::CanyonOasis: return "canyon_oasis";
        case MapPreset::Continent: return "continent";
    }
    return "continent";
}

const char* biome_target_to_str(BiomeTarget b) noexcept {
    switch (b) {
        case BiomeTarget::Diverse: return "diverse";
        case BiomeTarget::DeepSea: return "deep_sea";
        case BiomeTarget::ShallowsReef: return "shallows_reef";
        case BiomeTarget::BeachMarsh: return "beach_marsh";
        case BiomeTarget::Meadow: return "meadow";
        case BiomeTarget::Forest: return "forest";
        case BiomeTarget::Desert: return "desert";
        case BiomeTarget::Alpine: return "alpine";
        case BiomeTarget::Swamp: return "swamp";
        case BiomeTarget::Savanna: return "savanna";
        case BiomeTarget::Tundra: return "tundra";
        case BiomeTarget::Volcanic: return "volcanic";
    }
    return "diverse";
}

const char* weather_mode_to_str(WeatherMode m) noexcept {
    switch (m) {
        case WeatherMode::Dynamic: return "dynamic";
        case WeatherMode::PinnedClear: return "clear";
        case WeatherMode::PinnedOvercastFog: return "fog";
        case WeatherMode::PinnedRain: return "rain";
        case WeatherMode::PinnedThunderstorm: return "storm";
        case WeatherMode::PinnedDroughtHeatwave: return "drought";
        case WeatherMode::PinnedSnowStorm: return "snow";
    }
    return "dynamic";
}

const char* origin_to_str(StartOrigin o) noexcept {
    switch (o) {
        case StartOrigin::MultiHabitat: return "multi";
        case StartOrigin::AquaticOrigin: return "aquatic";
    }
    return "multi";
}

bool parse_map_preset_str(const std::string& raw, MapPreset& out) noexcept {
    const std::string s = ascii_lower(raw);
    if (s == "archipelago" || s == "0") { out = MapPreset::Archipelago; return true; }
    if (s == "river_delta" || s == "riverdelta" || s == "1") { out = MapPreset::RiverDelta; return true; }
    if (s == "volcanic_atoll" || s == "volcanicatoll" || s == "2") { out = MapPreset::VolcanicAtoll; return true; }
    if (s == "alpine_lakes" || s == "alpinelakes" || s == "3") { out = MapPreset::AlpineLakes; return true; }
    if (s == "canyon_oasis" || s == "canyonoasis" || s == "4") { out = MapPreset::CanyonOasis; return true; }
    if (s == "continent" || s == "5") { out = MapPreset::Continent; return true; }
    return false;
}

bool parse_biome_target_str(const std::string& raw, BiomeTarget& out) noexcept {
    const std::string s = ascii_lower(raw);
    if (s == "diverse" || s == "auto" || s == "0") { out = BiomeTarget::Diverse; return true; }
    if (s == "deep_sea" || s == "deepsea" || s == "1") { out = BiomeTarget::DeepSea; return true; }
    if (s == "shallows_reef" || s == "shallowsreef" || s == "reef" || s == "2") { out = BiomeTarget::ShallowsReef; return true; }
    if (s == "beach_marsh" || s == "beachmarsh" || s == "marsh" || s == "3") { out = BiomeTarget::BeachMarsh; return true; }
    if (s == "meadow" || s == "4") { out = BiomeTarget::Meadow; return true; }
    if (s == "forest" || s == "5") { out = BiomeTarget::Forest; return true; }
    if (s == "desert" || s == "6") { out = BiomeTarget::Desert; return true; }
    if (s == "alpine" || s == "7") { out = BiomeTarget::Alpine; return true; }
    if (s == "swamp" || s == "8") { out = BiomeTarget::Swamp; return true; }
    if (s == "savanna" || s == "9") { out = BiomeTarget::Savanna; return true; }
    if (s == "tundra" || s == "10") { out = BiomeTarget::Tundra; return true; }
    if (s == "volcanic" || s == "11") { out = BiomeTarget::Volcanic; return true; }
    return false;
}

bool parse_weather_mode_str(const std::string& raw, WeatherMode& out) noexcept {
    const std::string s = ascii_lower(raw);
    if (s == "dynamic" || s == "0") { out = WeatherMode::Dynamic; return true; }
    if (s == "clear" || s == "pinned_clear" || s == "1") { out = WeatherMode::PinnedClear; return true; }
    if (s == "fog" || s == "overcast" || s == "overcast_fog" || s == "2") { out = WeatherMode::PinnedOvercastFog; return true; }
    if (s == "rain" || s == "pinned_rain" || s == "3") { out = WeatherMode::PinnedRain; return true; }
    if (s == "storm" || s == "thunderstorm" || s == "4") { out = WeatherMode::PinnedThunderstorm; return true; }
    if (s == "drought" || s == "heatwave" || s == "drought_heatwave" || s == "5") { out = WeatherMode::PinnedDroughtHeatwave; return true; }
    if (s == "snow" || s == "blizzard" || s == "snow_storm" || s == "6") { out = WeatherMode::PinnedSnowStorm; return true; }
    return false;
}

bool parse_start_origin_str(const std::string& raw, StartOrigin& out) noexcept {
    const std::string s = ascii_lower(raw);
    if (s == "multi" || s == "multi_habitat" || s == "multihabitat" || s == "0") {
        out = StartOrigin::MultiHabitat;
        return true;
    }
    if (s == "aquatic" || s == "aquatic_origin" || s == "aquaticorigin" || s == "1") {
        out = StartOrigin::AquaticOrigin;
        return true;
    }
    return false;
}

} // namespace

SimServer::SimServer(std::unique_ptr<Simulation> sim, const ServerConfig& server_cfg)
    : server_cfg_(server_cfg)
    , sim_(std::move(sim))
    , paused_(server_cfg.start_paused) {
    if (sim_) {
        cached_tick_.store(sim_->tick(), std::memory_order_release);
    }
}

SimServer::~SimServer() {
    stop();
}

void SimServer::wake_net_thread() noexcept {
    if (wake_pipe_[1] >= 0) {
        const uint8_t b = 1;
        const ssize_t r = ::write(wake_pipe_[1], &b, 1);
        (void)r;
    }
}

bool SimServer::start(std::string* err_out) {
    if (running_.load(std::memory_order_acquire)) {
        return true;
    }
    if (!sim_) {
        if (err_out) *err_out = "Simulation instance is null";
        return false;
    }

    if (::pipe(wake_pipe_) != 0) {
        if (err_out) *err_out = std::string("pipe() failed: ") + std::strerror(errno);
        return false;
    }
    set_nonblocking(wake_pipe_[0]);
    set_nonblocking(wake_pipe_[1]);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err_out) *err_out = std::string("socket() failed: ") + std::strerror(errno);
        ::close(wake_pipe_[0]); ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        return false;
    }

    int opt = 1;
    (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    set_nonblocking(listen_fd_);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(server_cfg_.port);
    if (server_cfg_.bind_host.empty() || server_cfg_.bind_host == "0.0.0.0" || server_cfg_.bind_host == "*") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, server_cfg_.bind_host.c_str(), &addr.sin_addr) != 1) {
        if (err_out) *err_out = "Invalid bind_host IPv4 address: " + server_cfg_.bind_host;
        ::close(listen_fd_); listen_fd_ = -1;
        ::close(wake_pipe_[0]); ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (err_out) *err_out = std::string("bind() failed: ") + std::strerror(errno);
        ::close(listen_fd_); listen_fd_ = -1;
        ::close(wake_pipe_[0]); ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        return false;
    }

    if (::listen(listen_fd_, 32) != 0) {
        if (err_out) *err_out = std::string("listen() failed: ") + std::strerror(errno);
        ::close(listen_fd_); listen_fd_ = -1;
        ::close(wake_pipe_[0]); ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        return false;
    }

    sockaddr_in actual{};
    socklen_t alen = sizeof(actual);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&actual), &alen) == 0) {
        bound_port_.store(ntohs(actual.sin_port), std::memory_order_release);
    } else {
        bound_port_.store(server_cfg_.port, std::memory_order_release);
    }

    // Seed initial analytics history point.
    {
        std::lock_guard<std::mutex> lock(sim_mutex_);
        analytics_history_.clear();
        pending_state_mutation_ = false;
        const SimStats init_stats = sim_->compute_stats();
        record_analytics_locked(
            init_stats.tick,
            encode_analytics_json(init_stats, 0.0f, paused_, turbo_, speed_x10_)
        );
    }

    stop_requested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);

    net_thread_ = std::thread(&SimServer::net_loop, this);
    sim_thread_ = std::thread(&SimServer::sim_loop, this);
    return true;
}

void SimServer::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    stop_requested_.store(true, std::memory_order_release);
    sim_cv_.notify_all();
    wake_net_thread();

    if (sim_thread_.joinable()) {
        sim_thread_.join();
    }
    if (net_thread_.joinable()) {
        net_thread_.join();
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (wake_pipe_[0] >= 0) {
        ::close(wake_pipe_[0]);
        wake_pipe_[0] = -1;
    }
    if (wake_pipe_[1] >= 0) {
        ::close(wake_pipe_[1]);
        wake_pipe_[1] = -1;
    }
    ws_client_count_.store(0, std::memory_order_release);
}

std::string SimServer::build_status_json() {
    std::lock_guard<std::mutex> lock(sim_mutex_);
    const auto& cfg = sim_->config();
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "{\"ok\":true"
       << ",\"tick\":" << sim_->tick()
       << ",\"alive\":" << sim_->entities().count()
       << ",\"species\":" << sim_->phylogeny().extant_species_count()
       << ",\"paused\":" << (paused_ ? "true" : "false")
       << ",\"turbo\":" << (turbo_ ? "true" : "false")
       << ",\"tps\":" << measured_tps_
       << ",\"clients\":" << ws_client_count_.load(std::memory_order_acquire)
       << ",\"world_width\":" << cfg.world_width
       << ",\"world_height\":" << cfg.world_height
       << ",\"grid_width\":" << cfg.grid_width
       << ",\"grid_height\":" << cfg.grid_height
       << ",\"topology\":\"" << (cfg.topology == Topology::Toroidal ? "toroidal" : "bounded") << "\""
       << ",\"preset\":\"" << preset_to_str(cfg.map_preset) << "\""
       << ",\"biome_target\":\"" << biome_target_to_str(cfg.biome_target) << "\""
       << ",\"weather_mode\":\"" << weather_mode_to_str(cfg.weather_mode) << "\""
       << ",\"enable_weather\":" << (cfg.enable_weather ? "true" : "false")
       << ",\"weather_intensity\":" << cfg.weather_intensity
       << ",\"origin\":\"" << origin_to_str(cfg.start_origin) << "\""
       << ",\"sea_level\":" << cfg.sea_level
       << ",\"terrain_height_scale\":" << cfg.terrain_height_scale
       << "}";
    return os.str();
}

void SimServer::send_initial_sync_for_client(uint64_t client_id) {
    std::lock_guard<std::mutex> lock(sim_mutex_);
    client_overlay_mask_[client_id] = static_cast<uint8_t>(kFieldLayerPlant | kFieldLayerDetritus);
    pending_welcome_clients_.push_back(client_id);
    sim_cv_.notify_one();
}

void SimServer::record_analytics_locked(uint64_t tick, const std::string& json) {
    if (!analytics_history_.empty() && analytics_history_.back().tick == tick) {
        analytics_history_.back().json = json;
        return;
    }
    analytics_history_.push_back(AnalyticsSample{tick, json});
    while (analytics_history_.size() > kMaxAnalyticsHistory) {
        analytics_history_.pop_front();
    }
}

void SimServer::process_command_locked(
    const ClientCommand& cmd,
    BroadcastPayload& out,
    bool& force_field,
    bool& terrain_changed,
    bool& state_mutated
) {
    std::unordered_map<std::string, JsonValue> obj;
    if (!parse_flat_json_object(cmd.json_text, obj)) {
        return;
    }
    std::string action;
    if (!get_json_str(obj, "cmd", action)) {
        return;
    }

    auto send_direct_json = [&](uint64_t cid, std::string text) {
        DirectMsg dm{};
        dm.client_id = cid;
        dm.is_binary = false;
        dm.data.assign(text.begin(), text.end());
        out.direct_msgs.push_back(std::move(dm));
    };

    auto sync_inspected_entity = [&]() {
        uint64_t active_id = 0ULL;
        for (const auto& [cid, sel_id] : client_selected_entity_) {
            (void)cid;
            if (sel_id != 0ULL) {
                active_id = sel_id;
                break;
            }
        }
        sim_->set_inspected_entity_id(active_id);
    };

    if (action == "set_pause") {
        bool p = false;
        if (get_json_bool(obj, "paused", p)) {
            paused_ = p;
        }
    } else if (action == "step") {
        double cnt = 1.0;
        (void)get_json_num(obj, "count", cnt);
        paused_ = true;
        pending_steps_ = std::min<uint32_t>(
            pending_steps_ + static_cast<uint32_t>(std::clamp(std::lround(cnt), 1L, 100L)),
            200U
        );
    } else if (action == "set_speed") {
        double spd = 1.0;
        if (get_json_num(obj, "speed", spd)) {
            speed_x10_ = static_cast<uint8_t>(std::clamp(std::lround(spd * 10.0), 1L, 200L));
        }
        bool tb = false;
        if (get_json_bool(obj, "turbo", tb)) {
            turbo_ = tb;
        }
    } else if (action == "set_overlays") {
        double mask = 0.0;
        if (get_json_num(obj, "mask", mask)) {
            const uint8_t m = static_cast<uint8_t>(std::clamp(std::lround(mask), 0L, 127L));
            client_overlay_mask_[cmd.client_id] = m;
            force_field = true;
        }
    } else if (action == "select_entity") {
        double eid = 0.0;
        if (get_json_num(obj, "id", eid)) {
            const uint64_t id = eid > 0.0 ? static_cast<uint64_t>(std::llround(eid)) : 0ULL;
            if (id == 0ULL) {
                client_selected_entity_.erase(cmd.client_id);
                out.selected_updates.emplace_back(cmd.client_id, 0ULL);
                sync_inspected_entity();
            } else {
                client_selected_entity_[cmd.client_id] = id;
                out.selected_updates.emplace_back(cmd.client_id, id);
                sync_inspected_entity();
                send_direct_json(cmd.client_id, encode_inspector_json(*sim_, id));
            }
        }
    } else if (action == "pick_entity") {
        double max_d = 32.0;
        (void)get_json_num(obj, "max_dist", max_d);
        const float clamped_d = static_cast<float>(std::clamp(max_d, 4.0, 256.0));
        uint32_t idx = EntityHandle::kInvalidSlot;
        bool valid_query = false;

        double ox = 0.0, oy = 0.0, oz = 0.0, dx = 0.0, dy = 0.0, dz = 0.0;
        double wx = 0.0, wy = 0.0, wz = 0.0;
        if (get_json_num(obj, "ox", ox) && get_json_num(obj, "oy", oy) && get_json_num(obj, "oz", oz) &&
            get_json_num(obj, "dx", dx) && get_json_num(obj, "dy", dy) && get_json_num(obj, "dz", dz)) {
            valid_query = true;
            idx = sim_->pick_entity_ray(
                Vec3{static_cast<float>(ox), static_cast<float>(oy), static_cast<float>(oz)},
                Vec3{static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)},
                clamped_d
            );
        } else if (get_json_num(obj, "x", wx) && get_json_num(obj, "y", wy)) {
            valid_query = true;
            if (get_json_num(obj, "z", wz)) {
                idx = sim_->pick_entity_at_3d(
                    static_cast<float>(wx), static_cast<float>(wy), static_cast<float>(wz), clamped_d
                );
            } else {
                idx = sim_->pick_entity_at(
                    static_cast<float>(wx), static_cast<float>(wy), clamped_d
                );
            }
        }

        if (valid_query) {
            if (idx != EntityHandle::kInvalidSlot) {
                const uint64_t id = sim_->entities().id[idx];
                client_selected_entity_[cmd.client_id] = id;
                out.selected_updates.emplace_back(cmd.client_id, id);
                sync_inspected_entity();
                std::ostringstream os;
                os << "{\"type\":\"picked\",\"found\":true,\"id\":" << id
                   << ",\"x\":" << sim_->entities().x[idx]
                   << ",\"y\":" << sim_->entities().y[idx]
                   << ",\"z\":" << sim_->entities().z[idx] << "}";
                send_direct_json(cmd.client_id, os.str());
                send_direct_json(cmd.client_id, encode_inspector_json(*sim_, id));
            } else {
                client_selected_entity_.erase(cmd.client_id);
                out.selected_updates.emplace_back(cmd.client_id, 0ULL);
                sync_inspected_entity();
                send_direct_json(cmd.client_id, "{\"type\":\"picked\",\"found\":false,\"id\":0}");
            }
        }
    } else if (action == "locate_species") {
        double sid = 0.0;
        if (get_json_num(obj, "species_id", sid) && sid >= 1.0) {
            const uint32_t idx = sim_->find_species_member(static_cast<uint32_t>(std::llround(sid)));
            if (idx != EntityHandle::kInvalidSlot) {
                const uint64_t id = sim_->entities().id[idx];
                client_selected_entity_[cmd.client_id] = id;
                out.selected_updates.emplace_back(cmd.client_id, id);
                sync_inspected_entity();
                std::ostringstream os;
                os << "{\"type\":\"located\",\"found\":true,\"id\":" << id
                   << ",\"species_id\":" << sim_->entities().species_id[idx]
                   << ",\"x\":" << sim_->entities().x[idx]
                   << ",\"y\":" << sim_->entities().y[idx]
                   << ",\"z\":" << sim_->entities().z[idx] << "}";
                send_direct_json(cmd.client_id, os.str());
                send_direct_json(cmd.client_id, encode_inspector_json(*sim_, id));
            } else {
                send_direct_json(cmd.client_id, "{\"type\":\"located\",\"found\":false}");
            }
        }
    } else if (action == "locate_entity") {
        double eid = 0.0;
        if (get_json_num(obj, "id", eid) && eid >= 1.0) {
            const uint64_t target_id = static_cast<uint64_t>(std::llround(eid));
            const uint32_t idx = sim_->find_dense_by_id(target_id);
            if (idx != EntityHandle::kInvalidSlot) {
                const uint64_t id = sim_->entities().id[idx];
                client_selected_entity_[cmd.client_id] = id;
                out.selected_updates.emplace_back(cmd.client_id, id);
                sync_inspected_entity();
                std::ostringstream os;
                os << "{\"type\":\"located\",\"found\":true,\"id\":" << id
                   << ",\"species_id\":" << sim_->entities().species_id[idx]
                   << ",\"x\":" << sim_->entities().x[idx]
                   << ",\"y\":" << sim_->entities().y[idx]
                   << ",\"z\":" << sim_->entities().z[idx] << "}";
                send_direct_json(cmd.client_id, os.str());
                send_direct_json(cmd.client_id, encode_inspector_json(*sim_, id));
            } else {
                send_direct_json(cmd.client_id, "{\"type\":\"located\",\"found\":false}");
            }
        }
    } else if (action == "sculpt_terrain") {
        double wx = 0.0, wy = 0.0, radius = 64.0, strength = 1.0, delta_opt = 0.0;
        if (get_json_num(obj, "x", wx) && get_json_num(obj, "y", wy)) {
            (void)get_json_num(obj, "radius", radius);
            (void)get_json_num(obj, "strength", strength);
            const float fx = static_cast<float>(wx);
            const float fy = static_cast<float>(wy);
            const float fr = static_cast<float>(std::clamp(radius, 4.0, 512.0));
            const float fs = static_cast<float>(std::clamp(strength, 0.05, 20.0));
            float delta_h = 0.0f;
            if (get_json_num(obj, "delta", delta_opt)) {
                const float cap = std::max(10.0f, sim_->config().terrain_height_scale * 0.5f);
                delta_h = std::clamp(static_cast<float>(delta_opt), -cap, cap);
            } else {
                std::string mode = "raise";
                (void)get_json_str(obj, "mode", mode);
                const float sign = (ascii_lower(mode) == "lower") ? -1.0f : 1.0f;
                delta_h = sign * (sim_->config().terrain_height_scale * 0.05f) * fs;
            }
            ++brush_salt_;
            if (sim_->apply_terrain_sculpt_brush(fx, fy, fr, delta_h) > 0U) {
                terrain_changed = true;
                force_field = true;
                state_mutated = true;
            }
        }
    } else if (action == "brush") {
        std::string tool;
        double wx = 0.0, wy = 0.0, radius = 48.0, strength = 1.0;
        if (get_json_str(obj, "tool", tool) && get_json_num(obj, "x", wx) && get_json_num(obj, "y", wy)) {
            (void)get_json_num(obj, "radius", radius);
            (void)get_json_num(obj, "strength", strength);
            const float fx = static_cast<float>(wx);
            const float fy = static_cast<float>(wy);
            const float fr = static_cast<float>(std::clamp(radius, 4.0, 512.0));
            const float fs = static_cast<float>(std::clamp(strength, 0.05, 20.0));
            ++brush_salt_;

            if (tool == "sculpt_raise" || tool == "raise") {
                const float delta_h = (sim_->config().terrain_height_scale * 0.05f) * fs;
                if (sim_->apply_terrain_sculpt_brush(fx, fy, fr, delta_h) > 0U) {
                    terrain_changed = true;
                    force_field = true;
                    state_mutated = true;
                }
            } else if (tool == "sculpt_lower" || tool == "lower") {
                const float delta_h = -(sim_->config().terrain_height_scale * 0.05f) * fs;
                if (sim_->apply_terrain_sculpt_brush(fx, fy, fr, delta_h) > 0U) {
                    terrain_changed = true;
                    force_field = true;
                    state_mutated = true;
                }
            } else if (tool == "rock_add") {
                if (sim_->apply_rock_brush(fx, fy, fr, true) > 0U) {
                    terrain_changed = true;
                    force_field = true;
                    state_mutated = true;
                }
            } else if (tool == "rock_erase") {
                if (sim_->apply_rock_brush(fx, fy, fr, false) > 0U) {
                    terrain_changed = true;
                    force_field = true;
                    state_mutated = true;
                }
            } else if (tool == "nutrient") {
                if (sim_->fields_mut().apply_nutrient_brush(fx, fy, fr, 0.8f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "plant") {
                if (sim_->fields_mut().apply_plant_brush(fx, fy, fr, 0.6f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "detritus") {
                if (sim_->fields_mut().apply_detritus_brush(fx, fy, fr, 0.8f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "phero0") {
                if (sim_->fields_mut().apply_pheromone_brush(0, fx, fy, fr, 1.0f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "phero1") {
                if (sim_->fields_mut().apply_pheromone_brush(1, fx, fy, fr, 1.0f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "phero2") {
                if (sim_->fields_mut().apply_pheromone_brush(2, fx, fy, fr, 1.0f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "heat") {
                if (sim_->fields_mut().apply_temperature_brush(fx, fy, fr, 4.0f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "cold") {
                if (sim_->fields_mut().apply_temperature_brush(fx, fy, fr, -4.0f * fs) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "cull") {
                if (sim_->cull_in_radius(fx, fy, fr) > 0U) {
                    state_mutated = true;
                }
                force_field = true;
            } else if (tool == "mutate") {
                if (sim_->mutate_in_radius(fx, fy, fr, fs, brush_salt_) > 0U) {
                    state_mutated = true;
                }
            }
        }
    } else if (action == "spawn") {
        double arch = 0.0, wx = 0.0, wy = 0.0;
        if (get_json_num(obj, "x", wx) && get_json_num(obj, "y", wy)) {
            (void)get_json_num(obj, "archetype", arch);
            ++brush_salt_;
            const EntityHandle h = sim_->spawn_archetype_at(
                static_cast<uint32_t>(std::max(0L, std::lround(arch))),
                static_cast<float>(wx), static_cast<float>(wy), brush_salt_
            );
            if (h.is_valid()) {
                state_mutated = true;
                const uint32_t idx = sim_->entities().resolve_dense(h);
                if (idx != EntityHandle::kInvalidSlot) {
                    const uint64_t id = sim_->entities().id[idx];
                    client_selected_entity_[cmd.client_id] = id;
                    out.selected_updates.emplace_back(cmd.client_id, id);
                    sync_inspected_entity();
                    std::ostringstream os;
                    os << "{\"type\":\"picked\",\"found\":true,\"id\":" << id
                       << ",\"x\":" << sim_->entities().x[idx]
                       << ",\"y\":" << sim_->entities().y[idx]
                       << ",\"z\":" << sim_->entities().z[idx] << "}";
                    send_direct_json(cmd.client_id, os.str());
                    send_direct_json(cmd.client_id, encode_inspector_json(*sim_, id));
                }
            } else {
                send_direct_json(
                    cmd.client_id,
                    "{\"type\":\"toast\",\"msg\":\"Cannot spawn on rock or when entity pool is full\"}"
                );
            }
        }
    } else if (action == "cull_fraction") {
        double frac = 0.5;
        (void)get_json_num(obj, "fraction", frac);
        ++brush_salt_;
        const uint32_t killed = sim_->cull_fraction(static_cast<float>(frac), brush_salt_);
        if (killed > 0U) {
            state_mutated = true;
        }
        force_field = true;
        send_direct_json(
            cmd.client_id,
            std::string("{\"type\":\"toast\",\"msg\":\"Culled ") + std::to_string(killed) + " creatures\"}"
        );
    } else if (action == "kill_entity") {
        double eid = 0.0;
        if (get_json_num(obj, "id", eid) && eid > 0.0) {
            const uint64_t id = static_cast<uint64_t>(std::llround(eid));
            if (sim_->kill_entity_by_id(id)) {
                force_field = true;
                state_mutated = true;
                send_direct_json(cmd.client_id, encode_inspector_json(*sim_, id));
            }
        }
    } else if (action == "mutate_entity") {
        double eid = 0.0, intensity = 1.5;
        if (get_json_num(obj, "id", eid) && eid > 0.0) {
            (void)get_json_num(obj, "intensity", intensity);
            ++brush_salt_;
            const uint64_t id = static_cast<uint64_t>(std::llround(eid));
            if (sim_->mutate_entity_by_id(id, static_cast<float>(intensity), brush_salt_)) {
                state_mutated = true;
                send_direct_json(cmd.client_id, encode_inspector_json(*sim_, id));
            }
        }
    } else if (action == "set_climate") {
        LiveClimateUpdate upd{};
        double v = 0.0;
        bool b = false;
        const float old_flow = sim_->config().current_strength;
        if (get_json_num(obj, "base_temperature", v)) { upd.has_base_temperature = true; upd.base_temperature = static_cast<float>(v); }
        if (get_json_num(obj, "temp_season_amp", v)) { upd.has_temp_season_amp = true; upd.temp_season_amp = static_cast<float>(v); }
        if (get_json_num(obj, "temp_day_amp", v)) { upd.has_temp_day_amp = true; upd.temp_day_amp = static_cast<float>(v); }
        if (get_json_num(obj, "plant_growth_rate", v)) { upd.has_plant_growth_rate = true; upd.plant_growth_rate = static_cast<float>(v); }
        if (get_json_num(obj, "current_strength", v)) { upd.has_current_strength = true; upd.current_strength = static_cast<float>(v); }
        if (get_json_num(obj, "mutation_rate_scale", v)) { upd.has_mutation_rate_scale = true; upd.mutation_rate_scale = static_cast<float>(v); }
        if (get_json_num(obj, "abiogenesis_floor", v)) {
            upd.has_abiogenesis_floor = true;
            upd.abiogenesis_floor = static_cast<uint32_t>(std::max(0L, std::lround(v)));
        }
        if (get_json_bool(obj, "enable_ecology", b)) { upd.has_enable_ecology = true; upd.enable_ecology = b; }
        if (get_json_bool(obj, "enable_reproduction", b)) { upd.has_enable_reproduction = true; upd.enable_reproduction = b; }
        if (get_json_bool(obj, "enable_social", b)) { upd.has_enable_social = true; upd.enable_social = b; }
        if (get_json_bool(obj, "enable_weather", b)) { upd.has_enable_weather = true; upd.enable_weather = b; }
        std::string wm_str;
        if (get_json_str(obj, "weather_mode", wm_str)) {
            WeatherMode wm{};
            if (parse_weather_mode_str(wm_str, wm)) {
                upd.has_weather_mode = true;
                upd.weather_mode = wm;
            }
        } else if (get_json_num(obj, "weather_mode", v)) {
            const long idx = std::clamp(std::lround(v), 0L, 6L);
            upd.has_weather_mode = true;
            upd.weather_mode = static_cast<WeatherMode>(idx);
        }
        if (get_json_num(obj, "weather_intensity", v)) {
            upd.has_weather_intensity = true;
            upd.weather_intensity = static_cast<float>(v);
        }
        sim_->apply_live_climate(upd);
        if (std::abs(sim_->config().current_strength - old_flow) > 1e-4f) {
            terrain_changed = true;
        }
        force_field = true;
        state_mutated = true;
    } else if (action == "reset_world") {
        WorldConfig cfg = sim_->config();
        double v = 0.0;
        std::string topo;
        std::string preset_str;
        std::string origin_str;
        if (get_json_num(obj, "seed", v)) {
            cfg.seed = static_cast<uint64_t>(std::max(0LL, std::llround(v)));
        }
        if (get_json_num(obj, "initial_entities", v)) {
            cfg.initial_entities = static_cast<uint32_t>(std::clamp(std::lround(v), 0L, 131072L));
            cfg.max_entities = std::max({
                cfg.max_entities,
                cfg.initial_entities,
                std::min<uint32_t>(262144U, std::max(16384U, cfg.initial_entities * 2U))
            });
        }
        if (get_json_num(obj, "world_size", v)) {
            const float ws = static_cast<float>(std::clamp(v, 256.0, 32768.0));
            cfg.world_width = ws;
            cfg.world_height = ws;
        }
        if (get_json_num(obj, "grid_size", v)) {
            const uint32_t gs = static_cast<uint32_t>(std::clamp(std::lround(v), 16L, 1024L));
            cfg.grid_width = gs;
            cfg.grid_height = gs;
        }
        if (cfg.enable_micro_fauna && cfg.world_width >= 8192.0f) {
            const float area_ratio = (cfg.world_width * cfg.world_height) / (2048.0f * 2048.0f);
            const uint32_t target_mf = std::clamp<uint32_t>(
                static_cast<uint32_t>(900.0f * std::min(area_ratio, 64.0f)), 900U, 65536U
            );
            cfg.max_micro_fauna = std::max(cfg.max_micro_fauna, std::min<uint32_t>(131072U, target_mf * 2U));
            cfg.initial_micro_fauna = std::min(cfg.max_micro_fauna, std::max(cfg.initial_micro_fauna, target_mf));
        }
        if (get_json_str(obj, "topology", topo)) {
            cfg.topology = (ascii_lower(topo) == "toroidal") ? Topology::Toroidal : Topology::Bounded;
        }
        if (get_json_str(obj, "preset", preset_str)) {
            MapPreset p{};
            if (parse_map_preset_str(preset_str, p)) {
                cfg.map_preset = p;
            }
        } else if (get_json_num(obj, "preset", v)) {
            const long idx = std::clamp(std::lround(v), 0L, 5L);
            cfg.map_preset = static_cast<MapPreset>(idx);
        }
        std::string bt_str;
        if (get_json_str(obj, "biome_target", bt_str)) {
            BiomeTarget bt{};
            if (parse_biome_target_str(bt_str, bt)) {
                cfg.biome_target = bt;
            }
        } else if (get_json_num(obj, "biome_target", v)) {
            const long idx = std::clamp(std::lround(v), 0L, 11L);
            cfg.biome_target = static_cast<BiomeTarget>(idx);
        }
        std::string wm_str;
        if (get_json_str(obj, "weather_mode", wm_str)) {
            WeatherMode wm{};
            if (parse_weather_mode_str(wm_str, wm)) {
                cfg.weather_mode = wm;
            }
        } else if (get_json_num(obj, "weather_mode", v)) {
            const long idx = std::clamp(std::lround(v), 0L, 6L);
            cfg.weather_mode = static_cast<WeatherMode>(idx);
        }
        bool ew = true;
        if (get_json_bool(obj, "enable_weather", ew)) {
            cfg.enable_weather = ew;
        }
        if (get_json_num(obj, "weather_intensity", v)) {
            cfg.weather_intensity = static_cast<float>(std::clamp(v, 0.0, 3.0));
        }
        if (get_json_str(obj, "origin", origin_str)) {
            StartOrigin o{};
            if (parse_start_origin_str(origin_str, o)) {
                cfg.start_origin = o;
            }
        } else if (get_json_num(obj, "origin", v)) {
            const long idx = std::clamp(std::lround(v), 0L, 1L);
            cfg.start_origin = static_cast<StartOrigin>(idx);
        }
        if (get_json_num(obj, "sea_level", v)) {
            cfg.sea_level = static_cast<float>(std::clamp(v, 0.05, 0.90));
        }
        if (!cfg.validate().has_value()) {
            sim_ = std::make_unique<Simulation>(cfg);
            ++world_epoch_;
            cached_tick_.store(sim_->tick(), std::memory_order_release);
            pending_steps_ = 0U;
            pending_state_mutation_ = false;
            measured_tps_ = 0.0f;
            analytics_history_.clear();
            client_selected_entity_.clear();
            out.world_epoch = world_epoch_;
            out.world_init_bytes = encode_world_init(*sim_, world_epoch_);
            out.analytics_json.clear();
            out.phylogeny_json.clear();
            force_field = true;
            terrain_changed = true;
            state_mutated = true;
        }
    }
}

void SimServer::sim_loop() {
    using Clock = std::chrono::steady_clock;
    auto last_loop = Clock::now();
    auto last_frame_pub = last_loop - std::chrono::seconds(1);
    auto last_field_pub = last_loop - std::chrono::seconds(1);
    auto last_analytics_pub = last_loop - std::chrono::seconds(1);
    auto last_phylo_pub = last_loop - std::chrono::seconds(2);
    auto last_inspect_pub = last_loop - std::chrono::seconds(1);
    auto tps_window_start = last_loop;
    uint64_t tps_ticks = 0;
    double step_accum = 0.0;

    while (!stop_requested_.load(std::memory_order_acquire)) {
        // Clear wakeup flag BEFORE draining cmd_queue_ so commands enqueued during drain
        // always leave wakeup_sim_ set for the next wait check.
        const bool woke_external = wakeup_sim_.exchange(false, std::memory_order_acq_rel);

        // Drain client command queue without holding sim_mutex_.
        std::vector<ClientCommand> cmds;
        {
            std::lock_guard<std::mutex> ql(cmd_mutex_);
            cmds.swap(cmd_queue_);
        }

        BroadcastPayload bundle{};
        bool need_publish = woke_external;
        bool force_field = false;
        bool terrain_changed = false;
        bool state_mutated = false;

        {
            std::unique_lock<std::mutex> lock(sim_mutex_);
            const auto now = Clock::now();
            const double dt_wall = std::min(0.1, std::chrono::duration<double>(now - last_loop).count());
            last_loop = now;

            if (pending_state_mutation_) {
                state_mutated = true;
                need_publish = true;
                pending_state_mutation_ = false;
            }

            // Process queued WS commands.
            for (const auto& cmd : cmds) {
                process_command_locked(cmd, bundle, force_field, terrain_changed, state_mutated);
                need_publish = true;
            }

            // Handle newly connected WS clients needing full initial sync.
            if (!pending_welcome_clients_.empty()) {
                const auto init_bytes = encode_world_init(*sim_, world_epoch_);
                const auto phylo = encode_phylogeny_json(*sim_);
                const uint8_t default_mask = static_cast<uint8_t>(
                    kFieldLayerPlant | kFieldLayerDetritus | kFieldLayerNutrient |
                    kFieldLayerTemperature | kFieldLayerPhero0 | kFieldLayerPhero1 | kFieldLayerPhero2
                );
                const auto fields_bytes = encode_field_snapshot(*sim_, default_mask);
                for (uint64_t cid : pending_welcome_clients_) {
                    bundle.direct_msgs.push_back(DirectMsg{cid, true, init_bytes});
                    bundle.direct_msgs.push_back(DirectMsg{cid, true, fields_bytes});
                    // Send analytics history ring buffer.
                    std::ostringstream hist;
                    hist << "{\"type\":\"analytics_history\",\"samples\":[";
                    for (size_t k = 0; k < analytics_history_.size(); ++k) {
                        if (k > 0) hist << ",";
                        hist << analytics_history_[k].json;
                    }
                    hist << "]}";
                    const std::string hs = hist.str();
                    bundle.direct_msgs.push_back(DirectMsg{
                        cid, false, std::vector<uint8_t>(hs.begin(), hs.end())
                    });
                    bundle.direct_msgs.push_back(DirectMsg{
                        cid, false, std::vector<uint8_t>(phylo.begin(), phylo.end())
                    });
                }
                pending_welcome_clients_.clear();
                need_publish = true;
            }

            // Advance simulation ticks according to mode (paused / step / live / turbo).
            uint64_t ticks_ran = 0;
            if (pending_steps_ > 0U) {
                const uint32_t to_run = std::min<uint32_t>(pending_steps_, 10U);
                for (uint32_t s = 0; s < to_run; ++s) {
                    sim_->step();
                    ++ticks_ran;
                }
                pending_steps_ -= to_run;
                need_publish = true;
                force_field = true;
            } else if (!paused_) {
                if (turbo_) {
                    const auto burst_end = now + std::chrono::milliseconds(10);
                    do {
                        sim_->step();
                        ++ticks_ran;
                    } while (Clock::now() < burst_end && !stop_requested_.load(std::memory_order_relaxed));
                    step_accum = 0.0;
                } else {
                    const double target_tps = 60.0 * (static_cast<double>(speed_x10_) / 10.0);
                    step_accum = std::min(step_accum + dt_wall * target_tps, 8.0);
                    const uint32_t steps = static_cast<uint32_t>(step_accum);
                    step_accum -= static_cast<double>(steps);
                    for (uint32_t s = 0; s < steps; ++s) {
                        sim_->step();
                        ++ticks_ran;
                    }
                }
            } else {
                step_accum = 0.0;
            }

            if (ticks_ran > 0) {
                cached_tick_.store(sim_->tick(), std::memory_order_release);
                tps_ticks += ticks_ran;
            }

            const auto after_step = Clock::now();
            const double tps_dt = std::chrono::duration<double>(after_step - tps_window_start).count();
            if (tps_dt >= 0.4) {
                measured_tps_ = paused_ ? 0.0f : static_cast<float>(static_cast<double>(tps_ticks) / tps_dt);
                tps_ticks = 0;
                tps_window_start = after_step;
            }

            const bool has_clients = ws_client_count_.load(std::memory_order_acquire) > 0U ||
                                     !bundle.direct_msgs.empty() || !bundle.world_init_bytes.empty();

            const auto frame_interval = turbo_ ? std::chrono::milliseconds(80) : std::chrono::milliseconds(33);
            const auto field_interval = turbo_ ? std::chrono::milliseconds(200) : std::chrono::milliseconds(160);
            const auto analytics_interval = std::chrono::milliseconds(250);
            const auto phylo_interval = std::chrono::milliseconds(1000);
            const auto inspect_interval = std::chrono::milliseconds(100);

            const bool active_sim = !paused_ || ticks_ran > 0U || need_publish;
            if (has_clients && (need_publish || (active_sim && (after_step - last_frame_pub) >= frame_interval))) {
                bundle.world_epoch = world_epoch_;
                bundle.frame = std::make_shared<FrameSnapshot>(
                    capture_frame_snapshot(
                        *sim_, world_epoch_, paused_, turbo_, speed_x10_, measured_tps_, terrain_changed
                    )
                );
                last_frame_pub = after_step;
            }

            if (has_clients && terrain_changed && bundle.world_init_bytes.empty()) {
                TerrainDirtyRect drect{};
                const uint32_t total_cells = sim_->fields().cell_count();
                if (sim_->fields_mut().consume_dirty_rect(drect) && total_cells > 16384U) {
                    const uint64_t patch_area =
                        static_cast<uint64_t>(drect.x1 - drect.x0 + 1U) *
                        static_cast<uint64_t>(drect.y1 - drect.y0 + 1U);
                    if (patch_area * 2ULL < static_cast<uint64_t>(total_cells)) {
                        auto patch = encode_terrain_patch(*sim_, drect);
                        if (!patch.empty()) {
                            bundle.terrain_patches.push_back(std::move(patch));
                            terrain_changed = false;
                        }
                    }
                } else {
                    (void)sim_->fields_mut().consume_dirty_rect(drect);
                }
            }

            if (has_clients && (force_field || (active_sim && (after_step - last_field_pub) >= field_interval))) {
                uint8_t union_mask = static_cast<uint8_t>(kFieldLayerPlant | kFieldLayerDetritus);
                for (const auto& [cid, mask] : client_overlay_mask_) {
                    union_mask |= mask;
                }
                if (terrain_changed) {
                    union_mask |= kFieldLayerTerrain;
                }
                bundle.field_mask = union_mask;
                bundle.field_bytes = encode_field_snapshot(*sim_, union_mask);
                last_field_pub = after_step;
            }

            const bool should_publish_analytics =
                bundle.analytics_json.empty() &&
                ((ticks_ran > 0 && (paused_ || (after_step - last_analytics_pub) >= analytics_interval)) ||
                 state_mutated);

            if (should_publish_analytics) {
                const SimStats st = sim_->compute_stats();
                const std::string ajson = encode_analytics_json(
                    st, measured_tps_, paused_, turbo_, speed_x10_
                );
                record_analytics_locked(st.tick, ajson);
                if (has_clients) {
                    bundle.analytics_json = ajson;
                }
                last_analytics_pub = after_step;
            }

            if (has_clients && bundle.phylogeny_json.empty() &&
                (need_publish || (active_sim && (after_step - last_phylo_pub) >= phylo_interval))) {
                bundle.phylogeny_json = encode_phylogeny_json(*sim_);
                last_phylo_pub = after_step;
            }

            if (!client_selected_entity_.empty() &&
                (need_publish || (active_sim && (after_step - last_inspect_pub) >= inspect_interval))) {
                std::vector<uint64_t> gone_clients;
                for (const auto& [cid, eid] : client_selected_entity_) {
                    const std::string ij = encode_inspector_json(*sim_, eid);
                    if (sim_->find_dense_by_id(eid) == EntityHandle::kInvalidSlot) {
                        gone_clients.push_back(cid);
                    }
                    bundle.direct_msgs.push_back(DirectMsg{
                        cid, false, std::vector<uint8_t>(ij.begin(), ij.end())
                    });
                }
                for (uint64_t cid : gone_clients) {
                    client_selected_entity_.erase(cid);
                    bundle.selected_updates.emplace_back(cid, 0ULL);
                }
                if (!gone_clients.empty()) {
                    uint64_t active_id = 0ULL;
                    for (const auto& [rcid, rsel] : client_selected_entity_) {
                        (void)rcid;
                        if (rsel != 0ULL) { active_id = rsel; break; }
                    }
                    sim_->set_inspected_entity_id(active_id);
                }
                last_inspect_pub = after_step;
            }

            const bool should_sleep = paused_ && pending_steps_ == 0U;
            if (bundle.frame || !bundle.field_bytes.empty() || !bundle.terrain_patches.empty() ||
                !bundle.selected_updates.empty() || !bundle.analytics_json.empty() ||
                !bundle.phylogeny_json.empty() || !bundle.direct_msgs.empty() || !bundle.world_init_bytes.empty()) {
                {
                    std::lock_guard<std::mutex> ol(outbox_mutex_);
                    if (outbox_.size() >= 4U) {
                        BroadcastPayload merged{};
                        for (auto& old : outbox_) {
                            if (!old.world_init_bytes.empty()) {
                                merged.world_init_bytes = std::move(old.world_init_bytes);
                                merged.world_epoch = old.world_epoch;
                                merged.field_bytes.clear();
                                merged.field_mask = 0U;
                                merged.terrain_patches.clear();
                                merged.analytics_json.clear();
                                merged.phylogeny_json.clear();
                            }
                            if ((old.field_mask & kFieldLayerTerrain) != 0U) {
                                merged.terrain_patches.clear();
                            }
                            if (!old.field_bytes.empty() &&
                                ((old.field_mask & kFieldLayerTerrain) != 0U ||
                                 (merged.field_mask & kFieldLayerTerrain) == 0U)) {
                                merged.field_bytes = std::move(old.field_bytes);
                                merged.field_mask = old.field_mask;
                            }
                            for (auto& tp : old.terrain_patches) {
                                merged.terrain_patches.push_back(std::move(tp));
                            }
                            for (const auto& su : old.selected_updates) {
                                merged.selected_updates.push_back(su);
                            }
                            if (!old.analytics_json.empty()) {
                                merged.analytics_json = std::move(old.analytics_json);
                            }
                            if (!old.phylogeny_json.empty()) {
                                merged.phylogeny_json = std::move(old.phylogeny_json);
                            }
                            for (auto& dm : old.direct_msgs) {
                                merged.direct_msgs.push_back(std::move(dm));
                            }
                        }
                        outbox_.clear();
                        if (!bundle.world_init_bytes.empty()) {
                            merged.field_bytes.clear();
                            merged.field_mask = 0U;
                            merged.terrain_patches.clear();
                            merged.analytics_json.clear();
                            merged.phylogeny_json.clear();
                        } else if ((bundle.field_mask & kFieldLayerTerrain) != 0U) {
                            merged.field_bytes.clear();
                            merged.field_mask = 0U;
                            merged.terrain_patches.clear();
                        }
                        if (!merged.world_init_bytes.empty() || !merged.direct_msgs.empty() ||
                            !merged.terrain_patches.empty() || !merged.selected_updates.empty() ||
                            (merged.field_mask & kFieldLayerTerrain) != 0U ||
                            !merged.analytics_json.empty() || !merged.phylogeny_json.empty()) {
                            outbox_.push_back(std::move(merged));
                        }
                    }
                    outbox_.push_back(std::move(bundle));
                }
                wake_net_thread();
            }

            if (should_sleep) {
                sim_cv_.wait_for(lock, std::chrono::milliseconds(25), [&]() {
                    return stop_requested_.load(std::memory_order_acquire) ||
                           wakeup_sim_.load(std::memory_order_acquire) ||
                           !paused_ || pending_steps_ > 0U || !pending_welcome_clients_.empty() ||
                           pending_state_mutation_;
                });
            } else if (!turbo_) {
                sim_cv_.wait_for(lock, std::chrono::milliseconds(4), [&]() {
                    return stop_requested_.load(std::memory_order_acquire) ||
                           wakeup_sim_.load(std::memory_order_acquire);
                });
            }
        }
    }
}

void SimServer::net_loop() {
    struct Conn {
        uint64_t id = 0;
        int fd = -1;
        bool is_ws = false;
        bool welcomed = false;
        bool peer_eof = false;
        bool close_after_write = false;
        bool dead = false;
        std::vector<uint8_t> read_buf;
        std::vector<uint8_t> write_buf;
        size_t write_off = 0;
        WsFrameDecoder ws_decoder{kMaxWsReadBuf, true};
        DeltaEncoderState delta;
        ClientViewState view;
    };

    std::vector<Conn> conns;
    uint64_t next_conn_id = 1;

    auto compact_write_buf = [](Conn& c) {
        if (c.write_off == 0) return;
        if (c.write_off >= c.write_buf.size()) {
            c.write_buf.clear();
            c.write_off = 0;
        } else if (c.write_off >= 65536U && c.write_off * 2U >= c.write_buf.size()) {
            c.write_buf.erase(c.write_buf.begin(), c.write_buf.begin() + static_cast<std::ptrdiff_t>(c.write_off));
            c.write_off = 0;
        }
    };

    auto queue_write = [&](Conn& c, const uint8_t* data, size_t len) {
        if (c.dead || len == 0) return;
        compact_write_buf(c);
        const size_t pending = c.write_buf.size() - c.write_off;
        const size_t max_buf = c.is_ws ? kMaxClientWriteBuf : kMaxHttpWriteBuf;
        if (pending + len > max_buf) {
            c.dead = true;
            return;
        }
        c.write_buf.insert(c.write_buf.end(), data, data + len);
    };

    auto queue_ws_frame = [&](Conn& c, WsOpcode op, const uint8_t* data, size_t len, bool droppable = false) {
        if (!c.is_ws || c.dead) return;
        const size_t pending = c.write_buf.size() - c.write_off;
        if (droppable && pending > kSoftDropWriteBuf) {
            return;
        }
        const auto frame = ws_encode_frame(op, data, len, false);
        queue_write(c, frame.data(), frame.size());
    };

    auto handle_http_request = [&](Conn& c, const HttpRequest& req) {
        // Check WebSocket Upgrade on /ws
        if (req.method == "GET" && req.path == "/ws") {
            const std::string upgrade = ascii_lower(req.header("upgrade"));
            const std::string conn_hdr = req.header("connection");
            const std::string ws_key = req.header("sec-websocket-key");
            if (upgrade == "websocket" && header_contains_token(conn_hdr, "upgrade") && !ws_key.empty()) {
                const std::string accept = compute_websocket_accept(ws_key);
                std::ostringstream hs;
                hs << "HTTP/1.1 101 Switching Protocols\r\n"
                   << "Upgrade: websocket\r\n"
                   << "Connection: Upgrade\r\n"
                   << "Sec-WebSocket-Accept: " << accept << "\r\n\r\n";
                const std::string hs_str = hs.str();
                queue_write(c, reinterpret_cast<const uint8_t*>(hs_str.data()), hs_str.size());
                c.is_ws = true;
                c.welcomed = false;
                c.close_after_write = false;
                c.delta.reset();
                c.view = ClientViewState{};
                ws_client_count_.fetch_add(1U, std::memory_order_acq_rel);
                send_initial_sync_for_client(c.id);
                return;
            }
            const std::string bad = build_http_text(400, "Bad Request", "text/plain", "Invalid WebSocket upgrade\n");
            queue_write(c, reinterpret_cast<const uint8_t*>(bad.data()), bad.size());
            c.close_after_write = true;
            return;
        }

        // REST API endpoints
        if (req.method == "GET" && req.path == "/api/status") {
            const std::string resp = build_http_text(200, "OK", "application/json", build_status_json());
            queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
            c.close_after_write = true;
            return;
        }

        if (req.method == "GET" && req.path == "/api/world/download") {
            std::vector<uint8_t> bytes;
            uint64_t tick_now = 0;
            {
                std::lock_guard<std::mutex> lock(sim_mutex_);
                bytes = serialize_world(*sim_);
                tick_now = sim_->tick();
            }
            const std::string disp = "Content-Disposition: attachment; filename=\"critter_commons_tick_" +
                                     std::to_string(tick_now) + ".ccworld\"\r\n";
            const std::string resp = build_http_response(
                200, "OK", "application/octet-stream", bytes.data(), bytes.size(), disp
            );
            queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
            c.close_after_write = true;
            return;
        }

        if (req.method == "POST" && req.path == "/api/world/upload") {
            std::string err;
            auto loaded = deserialize_world(req.body.data(), req.body.size(), &err);
            if (!loaded) {
                const std::string body = "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
                const std::string resp = build_http_text(400, "Bad Request", "application/json", body);
                queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                c.close_after_write = true;
                return;
            }
            uint64_t loaded_tick = 0;
            uint32_t loaded_alive = 0;
            BroadcastPayload bp{};
            {
                std::lock_guard<std::mutex> lock(sim_mutex_);
                sim_ = std::move(loaded);
                ++world_epoch_;
                loaded_tick = sim_->tick();
                loaded_alive = sim_->entities().count();
                cached_tick_.store(loaded_tick, std::memory_order_release);
                pending_steps_ = 0U;
                pending_state_mutation_ = false;
                measured_tps_ = 0.0f;
                analytics_history_.clear();
                client_selected_entity_.clear();
                bp.world_epoch = world_epoch_;
                bp.world_init_bytes = encode_world_init(*sim_, world_epoch_);
                bp.frame = std::make_shared<FrameSnapshot>(
                    capture_frame_snapshot(*sim_, world_epoch_, paused_, turbo_, speed_x10_, measured_tps_, true)
                );
                bp.field_mask = static_cast<uint8_t>(
                    kFieldLayerPlant | kFieldLayerDetritus | kFieldLayerNutrient |
                    kFieldLayerTemperature | kFieldLayerPhero0 | kFieldLayerPhero1 | kFieldLayerPhero2
                );
                bp.field_bytes = encode_field_snapshot(*sim_, bp.field_mask);
                const SimStats ul_stats = sim_->compute_stats();
                bp.analytics_json = encode_analytics_json(ul_stats, 0.0f, paused_, turbo_, speed_x10_);
                record_analytics_locked(ul_stats.tick, bp.analytics_json);
                bp.phylogeny_json = encode_phylogeny_json(*sim_);
            }
            {
                std::lock_guard<std::mutex> ol(outbox_mutex_);
                outbox_.push_back(std::move(bp));
            }
            wake_net_thread();
            const std::string body = "{\"ok\":true,\"tick\":" + std::to_string(loaded_tick) +
                                     ",\"alive\":" + std::to_string(loaded_alive) + "}";
            const std::string resp = build_http_text(200, "OK", "application/json", body);
            queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
            c.close_after_write = true;
            return;
        }

        if (req.method == "GET" && req.path == "/api/genome/export") {
            const auto params = parse_query_params(req.query);
            uint64_t eid = 0;
            const auto it = params.find("id");
            if (it == params.end() || !parse_u64_str(it->second, eid)) {
                const std::string resp = build_http_text(400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"Missing id\"}");
                queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                c.close_after_write = true;
                return;
            }
            std::vector<uint8_t> bytes;
            uint32_t species_id = 0;
            bool found = false;
            {
                std::lock_guard<std::mutex> lock(sim_mutex_);
                const uint32_t idx = sim_->find_dense_by_id(eid);
                if (idx != EntityHandle::kInvalidSlot) {
                    GenomeFileData gd{};
                    gd.genome = sim_->extract_genome(idx);
                    gd.species_id = sim_->entities().species_id[idx];
                    gd.generation = sim_->entities().generation[idx];
                    gd.name = "species_" + std::to_string(gd.species_id) + "_id_" + std::to_string(eid);
                    species_id = gd.species_id;
                    bytes = serialize_genome(gd);
                    found = true;
                }
            }
            if (!found) {
                const std::string resp = build_http_text(404, "Not Found", "application/json", "{\"ok\":false,\"error\":\"Entity not found\"}");
                queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                c.close_after_write = true;
                return;
            }
            const std::string disp = "Content-Disposition: attachment; filename=\"species_" +
                                     std::to_string(species_id) + "_id_" + std::to_string(eid) + ".ccgenome\"\r\n";
            const std::string resp = build_http_response(
                200, "OK", "application/octet-stream", bytes.data(), bytes.size(), disp
            );
            queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
            c.close_after_write = true;
            return;
        }

        if (req.method == "POST" && req.path == "/api/genome/import") {
            GenomeFileData gd{};
            std::string err;
            if (!deserialize_genome(req.body.data(), req.body.size(), gd, &err)) {
                const std::string body = "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
                const std::string resp = build_http_text(400, "Bad Request", "application/json", body);
                queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                c.close_after_write = true;
                return;
            }
            const auto params = parse_query_params(req.query);
            double qx = 0.0, qy = 0.0;
            const bool has_xy = params.count("x") && params.count("y") &&
                                parse_double_str(params.at("x"), qx) && parse_double_str(params.at("y"), qy);

            uint64_t new_id = 0;
            uint32_t new_sp = 0;
            float spawn_x = 0.0f, spawn_y = 0.0f;
            bool ok = false;
            {
                std::lock_guard<std::mutex> lock(sim_mutex_);
                if (has_xy) {
                    spawn_x = static_cast<float>(qx);
                    spawn_y = static_cast<float>(qy);
                } else {
                    // Find a passable location near world center.
                    const auto& cfg = sim_->config();
                    spawn_x = cfg.world_width * 0.5f;
                    spawn_y = cfg.world_height * 0.5f;
                    if (sim_->fields().is_rock_at(spawn_x, spawn_y)) {
                        const auto& rocks = sim_->fields().rock_mask();
                        for (uint32_t idx = 0; idx < sim_->fields().cell_count(); ++idx) {
                            if (rocks[idx] == 0U) {
                                spawn_x = (static_cast<float>(idx % sim_->fields().width()) + 0.5f) * sim_->fields().cell_width();
                                spawn_y = (static_cast<float>(idx / sim_->fields().width()) + 0.5f) * sim_->fields().cell_height();
                                break;
                            }
                        }
                    }
                }
                const EntityHandle h = sim_->spawn_genome_at(gd.genome, spawn_x, spawn_y, gd.species_id, gd.generation);
                if (h.is_valid()) {
                    const uint32_t d = sim_->entities().resolve_dense(h);
                    if (d != EntityHandle::kInvalidSlot) {
                        new_id = sim_->entities().id[d];
                        new_sp = sim_->entities().species_id[d];
                        spawn_x = sim_->entities().x[d];
                        spawn_y = sim_->entities().y[d];
                        pending_state_mutation_ = true;
                        ok = true;
                    }
                }
            }
            if (!ok) {
                const std::string resp = build_http_text(
                    409, "Conflict", "application/json",
                    "{\"ok\":false,\"error\":\"Cannot spawn at rock or full entity pool\"}"
                );
                queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                c.close_after_write = true;
                return;
            }
            wakeup_sim_.store(true, std::memory_order_release);
            sim_cv_.notify_one();
            std::ostringstream os;
            os << "{\"ok\":true,\"id\":" << new_id
               << ",\"species_id\":" << new_sp
               << ",\"x\":" << spawn_x
               << ",\"y\":" << spawn_y
               << ",\"name\":\"" << json_escape(gd.name) << "\"}";
            const std::string resp = build_http_text(200, "OK", "application/json", os.str());
            queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
            c.close_after_write = true;
            return;
        }

        // Static web assets (optional disk override first, then embedded binary assets).
        if (req.method == "GET" || req.method == "HEAD") {
            std::vector<uint8_t> disk_bytes;
            const char* mime = nullptr;
            if (read_static_from_dir(server_cfg_.web_dir, req.path, disk_bytes, mime)) {
                const std::string resp = build_http_response(
                    200, "OK", mime,
                    disk_bytes.data(), disk_bytes.size(),
                    "", req.method == "HEAD"
                );
                queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                c.close_after_write = true;
                return;
            }
            if (const EmbeddedAsset* asset = find_embedded_asset(req.path)) {
                const std::string resp = build_http_response(
                    200, "OK", asset->mime_type,
                    asset->data, asset->size,
                    "", req.method == "HEAD"
                );
                queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                c.close_after_write = true;
                return;
            }
            const std::string nf = build_http_text(404, "Not Found", "text/plain", "Not Found\n");
            queue_write(c, reinterpret_cast<const uint8_t*>(nf.data()), nf.size());
            c.close_after_write = true;
            return;
        }

        const std::string ma = build_http_text(405, "Method Not Allowed", "text/plain", "Method Not Allowed\n");
        queue_write(c, reinterpret_cast<const uint8_t*>(ma.data()), ma.size());
        c.close_after_write = true;
    };

    while (!stop_requested_.load(std::memory_order_acquire)) {
        // Drain outbox bundles from sim thread and dispatch to WS clients.
        std::vector<BroadcastPayload> bundles;
        {
            std::lock_guard<std::mutex> ol(outbox_mutex_);
            bundles.swap(outbox_);
        }
        for (const auto& b : bundles) {
            if (!b.world_init_bytes.empty()) {
                for (auto& c : conns) {
                    if (c.is_ws && !c.dead) {
                        c.welcomed = true;
                        c.delta.reset();
                        c.view.selected_id = 0ULL;
                        queue_ws_frame(c, WsOpcode::Binary, b.world_init_bytes.data(), b.world_init_bytes.size(), false);
                    }
                }
            }
            for (const auto& [cid, sel_id] : b.selected_updates) {
                for (auto& c : conns) {
                    if (c.is_ws && !c.dead && c.id == cid) {
                        c.view.selected_id = sel_id;
                        break;
                    }
                }
            }
            for (const auto& dm : b.direct_msgs) {
                for (auto& c : conns) {
                    if (c.is_ws && !c.dead && c.id == dm.client_id) {
                        if (dm.is_binary && !dm.data.empty() &&
                            dm.data[0] == static_cast<uint8_t>(WireMsgType::WorldInit)) {
                            c.welcomed = true;
                            c.delta.reset();
                        }
                        queue_ws_frame(
                            c,
                            dm.is_binary ? WsOpcode::Binary : WsOpcode::Text,
                            dm.data.data(), dm.data.size(),
                            false
                        );
                        break;
                    }
                }
            }
            if (b.frame) {
                for (auto& c : conns) {
                    if (c.is_ws && c.welcomed && !c.dead) {
                        const size_t pending = c.write_buf.size() - c.write_off;
                        if (pending > kSoftDropWriteBuf) {
                            c.delta.mark_needs_keyframe();
                            continue;
                        }
                        const auto delta_bytes = c.delta.encode_delta(*b.frame, false, c.view);
                        queue_ws_frame(c, WsOpcode::Binary, delta_bytes.data(), delta_bytes.size(), false);
                    }
                }
            }
            for (const auto& tp : b.terrain_patches) {
                for (auto& c : conns) {
                    if (c.is_ws && c.welcomed && !c.dead) {
                        queue_ws_frame(c, WsOpcode::Binary, tp.data(), tp.size(), false);
                    }
                }
            }
            if (!b.field_bytes.empty()) {
                const bool droppable = (b.field_mask & kFieldLayerTerrain) == 0U;
                for (auto& c : conns) {
                    if (c.is_ws && c.welcomed && !c.dead) {
                        queue_ws_frame(c, WsOpcode::Binary, b.field_bytes.data(), b.field_bytes.size(), droppable);
                    }
                }
            }
            if (!b.analytics_json.empty()) {
                const auto* ptr = reinterpret_cast<const uint8_t*>(b.analytics_json.data());
                for (auto& c : conns) {
                    if (c.is_ws && c.welcomed && !c.dead) {
                        queue_ws_frame(c, WsOpcode::Text, ptr, b.analytics_json.size(), true);
                    }
                }
            }
            if (!b.phylogeny_json.empty()) {
                const auto* ptr = reinterpret_cast<const uint8_t*>(b.phylogeny_json.data());
                for (auto& c : conns) {
                    if (c.is_ws && c.welcomed && !c.dead) {
                        queue_ws_frame(c, WsOpcode::Text, ptr, b.phylogeny_json.size(), true);
                    }
                }
            }
        }

        // Build pollfd array: [0] = wake_pipe_[0], [1] = listen_fd_, [2..] = connections.
        std::vector<pollfd> pfds;
        pfds.reserve(2 + conns.size());
        pfds.push_back(pollfd{wake_pipe_[0], POLLIN, 0});
        pfds.push_back(pollfd{listen_fd_, POLLIN, 0});
        for (const auto& c : conns) {
            short ev = c.peer_eof ? 0 : POLLIN;
            if (c.write_off < c.write_buf.size()) {
                ev |= POLLOUT;
            }
            pfds.push_back(pollfd{c.fd, ev, 0});
        }

        const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 50);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (ready == 0) {
            continue;
        }

        // Drain wakeup pipe.
        if ((pfds[0].revents & POLLIN) != 0) {
            uint8_t sink[64];
            while (::read(wake_pipe_[0], sink, sizeof(sink)) > 0) {}
        }

        // Accept new TCP connections.
        if ((pfds[1].revents & POLLIN) != 0) {
            while (true) {
                sockaddr_in cli{};
                socklen_t clen = sizeof(cli);
                const int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
                if (cfd < 0) {
                    break;
                }
                if (conns.size() >= kMaxConnections) {
                    ::close(cfd);
                    continue;
                }
                set_nonblocking(cfd);
                int nodelay = 1;
                (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
                Conn c{};
                c.id = next_conn_id++;
                c.fd = cfd;
                conns.push_back(std::move(c));
            }
        }

        // Process I/O on existing connections.
        const size_t existing_count = pfds.size() - 2;
        for (size_t i = 0; i < existing_count; ++i) {
            Conn& c = conns[i];
            const short rev = pfds[i + 2].revents;

            if ((rev & (POLLERR | POLLNVAL)) != 0) {
                c.dead = true;
                continue;
            }

            if ((rev & (POLLIN | POLLHUP)) != 0 && !c.dead && !c.peer_eof) {
                uint8_t tmp[16384];
                while (true) {
                    const ssize_t n = ::recv(c.fd, tmp, sizeof(tmp), 0);
                    if (n > 0) {
                        const size_t limit = c.is_ws ? kMaxWsReadBuf : kMaxHttpReadBuf;
                        if (c.read_buf.size() + static_cast<size_t>(n) > limit) {
                            c.dead = true;
                            break;
                        }
                        c.read_buf.insert(c.read_buf.end(), tmp, tmp + n);
                    } else if (n == 0) {
                        c.peer_eof = true;
                        break;
                    } else {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) {
                            break;
                        }
                        c.dead = true;
                        break;
                    }
                }

                if (!c.dead && !c.is_ws && !c.close_after_write) {
                    HttpRequest req{};
                    size_t consumed = 0;
                    const auto st = parse_http_request(
                        c.read_buf.data(), c.read_buf.size(), req, consumed
                    );
                    if (st == HttpParseStatus::Complete) {
                        c.read_buf.erase(c.read_buf.begin(), c.read_buf.begin() + static_cast<std::ptrdiff_t>(consumed));
                        handle_http_request(c, req);
                    } else if (st == HttpParseStatus::PayloadTooLarge) {
                        const std::string resp = build_http_text(413, "Payload Too Large", "text/plain", "Payload Too Large\n");
                        queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                        c.close_after_write = true;
                    } else if (st == HttpParseStatus::Error) {
                        const std::string resp = build_http_text(400, "Bad Request", "text/plain", "Bad Request\n");
                        queue_write(c, reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
                        c.close_after_write = true;
                    }
                }

                if (!c.dead && c.is_ws && !c.read_buf.empty()) {
                    std::vector<WsFrame> frames;
                    const auto st = c.ws_decoder.feed(c.read_buf, frames);
                    if (st != WsDecodeStatus::Ok) {
                        const uint8_t code[2] = {0x03, 0xEA}; // 1002 protocol error
                        queue_ws_frame(c, WsOpcode::Close, code, 2);
                        c.close_after_write = true;
                    } else {
                        bool wake_sim = false;
                        for (auto& f : frames) {
                            if (f.opcode == WsOpcode::Ping) {
                                queue_ws_frame(c, WsOpcode::Pong, f.payload.data(), f.payload.size());
                            } else if (f.opcode == WsOpcode::Close) {
                                queue_ws_frame(c, WsOpcode::Close, f.payload.data(), std::min<size_t>(f.payload.size(), 2));
                                c.close_after_write = true;
                                break;
                            } else if (f.opcode == WsOpcode::Text) {
                                std::string txt(f.payload.begin(), f.payload.end());
                                if (txt.find("\"request_keyframe\"") != std::string::npos) {
                                    c.delta.mark_needs_keyframe();
                                    wake_sim = true;
                                } else if (txt.find("\"set_view\"") != std::string::npos) {
                                    std::unordered_map<std::string, JsonValue> vobj;
                                    if (parse_flat_json_object(txt, vobj)) {
                                        std::string cmd_name;
                                        if (get_json_str(vobj, "cmd", cmd_name) && cmd_name == "set_view") {
                                            double vx = 0.0, vy = 0.0, vz = 0.0, vdist = 1500.0, vaoi = 0.0;
                                            if (get_json_num(vobj, "x", vx) && get_json_num(vobj, "y", vy)) {
                                                const ClientViewState prev = c.view;
                                                (void)get_json_num(vobj, "z", vz);
                                                (void)get_json_num(vobj, "dist", vdist);
                                                c.view.has_view = true;
                                                c.view.cam_x = static_cast<float>(vx);
                                                c.view.cam_y = static_cast<float>(vy);
                                                c.view.cam_z = static_cast<float>(vz);
                                                c.view.cam_dist = static_cast<float>(std::clamp(vdist, 16.0, 65536.0));
                                                if (get_json_num(vobj, "aoi", vaoi) && vaoi > 0.0) {
                                                    c.view.aoi_radius = static_cast<float>(std::clamp(vaoi, 64.0, 65536.0));
                                                } else {
                                                    c.view.aoi_radius = std::clamp(
                                                        std::max(2600.0f, c.view.cam_dist * 2.25f), 2600.0f, 7500.0f
                                                    );
                                                }
                                                double vppu = 0.0;
                                                if (get_json_num(vobj, "px_per_u", vppu)) {
                                                    c.view.px_per_unit = static_cast<float>(std::clamp(vppu, 1e-4, 100.0));
                                                }
                                                double bminx = 0.0, bminy = 0.0, bmaxx = 0.0, bmaxy = 0.0;
                                                if (get_json_num(vobj, "vmin_x", bminx) &&
                                                    get_json_num(vobj, "vmin_y", bminy) &&
                                                    get_json_num(vobj, "vmax_x", bmaxx) &&
                                                    get_json_num(vobj, "vmax_y", bmaxy)) {
                                                    const float fminx = static_cast<float>(bminx);
                                                    const float fminy = static_cast<float>(bminy);
                                                    const float fmaxx = static_cast<float>(bmaxx);
                                                    const float fmaxy = static_cast<float>(bmaxy);
                                                    if (std::isfinite(fminx) && std::isfinite(fminy) &&
                                                        std::isfinite(fmaxx) && std::isfinite(fmaxy) &&
                                                        fmaxx >= fminx && fmaxy >= fminy) {
                                                        c.view.has_bounds = true;
                                                        c.view.view_min_x = fminx;
                                                        c.view.view_min_y = fminy;
                                                        c.view.view_max_x = fmaxx;
                                                        c.view.view_max_y = fmaxy;
                                                    } else {
                                                        c.view.has_bounds = false;
                                                    }
                                                } else {
                                                    c.view.has_bounds = false;
                                                }

                                                const bool view_changed =
                                                    !prev.has_view ||
                                                    prev.has_bounds != c.view.has_bounds ||
                                                    std::abs(prev.cam_x - c.view.cam_x) > 0.25f ||
                                                    std::abs(prev.cam_y - c.view.cam_y) > 0.25f ||
                                                    std::abs(prev.cam_z - c.view.cam_z) > 0.25f ||
                                                    std::abs(prev.cam_dist - c.view.cam_dist) > 0.25f ||
                                                    std::abs(prev.aoi_radius - c.view.aoi_radius) > 0.5f ||
                                                    std::abs(prev.px_per_unit - c.view.px_per_unit) > 1e-4f ||
                                                    (c.view.has_bounds && (
                                                        std::abs(prev.view_min_x - c.view.view_min_x) > 0.5f ||
                                                        std::abs(prev.view_min_y - c.view.view_min_y) > 0.5f ||
                                                        std::abs(prev.view_max_x - c.view.view_max_x) > 0.5f ||
                                                        std::abs(prev.view_max_y - c.view.view_max_y) > 0.5f));
                                                if (view_changed) {
                                                    wake_sim = true;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    std::lock_guard<std::mutex> ql(cmd_mutex_);
                                    cmd_queue_.push_back(ClientCommand{c.id, std::move(txt)});
                                    wake_sim = true;
                                }
                            }
                        }
                        if (wake_sim) {
                            wakeup_sim_.store(true, std::memory_order_release);
                            sim_cv_.notify_one();
                        }
                    }
                }

                if (!c.dead && c.peer_eof) {
                    if (c.is_ws || c.write_off >= c.write_buf.size()) {
                        c.dead = true;
                    } else {
                        c.close_after_write = true;
                    }
                }
            } else if ((rev & POLLHUP) != 0 && (rev & POLLOUT) == 0) {
                c.dead = true;
                continue;
            }

            if ((rev & POLLOUT) != 0 && !c.dead && c.write_off < c.write_buf.size()) {
                while (c.write_off < c.write_buf.size()) {
                    const size_t rem = c.write_buf.size() - c.write_off;
#ifdef MSG_NOSIGNAL
                    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
                    constexpr int kSendFlags = 0;
#endif
                    const ssize_t n = ::send(
                        c.fd, c.write_buf.data() + c.write_off, rem, kSendFlags
                    );
                    if (n > 0) {
                        c.write_off += static_cast<size_t>(n);
                    } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        break;
                    } else {
                        c.dead = true;
                        break;
                    }
                }
                compact_write_buf(c);
                if (c.write_off >= c.write_buf.size() && c.close_after_write) {
                    c.dead = true;
                }
            }
        }

        // Sweep dead connections.
        std::vector<uint64_t> closed_ws_ids;
        for (size_t i = conns.size(); i-- > 0;) {
            if (conns[i].dead) {
                if (conns[i].is_ws) {
                    ws_client_count_.fetch_sub(1U, std::memory_order_acq_rel);
                    closed_ws_ids.push_back(conns[i].id);
                }
                ::close(conns[i].fd);
                conns.erase(conns.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }
        if (!closed_ws_ids.empty()) {
            std::lock_guard<std::mutex> lock(sim_mutex_);
            for (uint64_t cid : closed_ws_ids) {
                client_selected_entity_.erase(cid);
                client_overlay_mask_.erase(cid);
            }
            uint64_t active_id = 0ULL;
            for (const auto& [rcid, rsel] : client_selected_entity_) {
                (void)rcid;
                if (rsel != 0ULL) { active_id = rsel; break; }
            }
            sim_->set_inspected_entity_id(active_id);
        }
    }

    // Close all remaining sockets on shutdown.
    for (auto& c : conns) {
        if (c.is_ws) {
            ws_client_count_.fetch_sub(1U, std::memory_order_acq_rel);
        }
        ::close(c.fd);
    }
    conns.clear();
}

} // namespace cc
