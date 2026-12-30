#include "test_framework.hpp"

#include "cc/net_utils.hpp"
#include "cc/persistence.hpp"
#include "cc/protocol.hpp"
#include "cc/server.hpp"
#include "cc/wire_format.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

int connect_local(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_all(int fd, const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

struct HttpResp {
    int status = 0;
    std::string headers;
    std::vector<uint8_t> body;
};

HttpResp http_request(
    uint16_t port,
    const std::string& method,
    const std::string& target,
    const std::vector<uint8_t>& body = {}
) {
    HttpResp res{};
    const int fd = connect_local(port);
    if (fd < 0) return res;

    std::string req = method + " " + target + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1\r\n"
                      "Connection: close\r\n";
    if (!body.empty()) {
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n";
    if (!send_str(fd, req) || (!body.empty() && !send_all(fd, body.data(), body.size()))) {
        ::close(fd);
        return res;
    }

    std::vector<uint8_t> raw;
    uint8_t tmp[4096];
    pollfd pfd{fd, POLLIN, 0};
    while (::poll(&pfd, 1, 10000) > 0) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        raw.insert(raw.end(), tmp, tmp + n);
    }
    ::close(fd);

    const std::string_view sv(reinterpret_cast<const char*>(raw.data()), raw.size());
    const size_t sep = sv.find("\r\n\r\n");
    if (sep == std::string_view::npos) return res;
    res.headers = std::string(sv.substr(0, sep));
    const size_t sp1 = res.headers.find(' ');
    if (sp1 != std::string::npos) {
        res.status = std::atoi(res.headers.c_str() + sp1 + 1);
    }
    res.body.assign(raw.begin() + static_cast<std::ptrdiff_t>(sep + 4), raw.end());
    return res;
}

bool read_until_frames(
    int fd,
    std::vector<uint8_t>& buf,
    cc::WsFrameDecoder& dec,
    std::vector<cc::WsFrame>& collected,
    int timeout_ms,
    const std::function<bool(const std::vector<cc::WsFrame>&)>& done_pred
) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    uint8_t tmp[16384];
    while (std::chrono::steady_clock::now() < deadline) {
        if (done_pred(collected)) return true;
        pollfd pfd{fd, POLLIN, 0};
        const int r = ::poll(&pfd, 1, 50);
        if (r > 0 && (pfd.revents & POLLIN) != 0) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            buf.insert(buf.end(), tmp, tmp + n);
            if (dec.feed(buf, collected) != cc::WsDecodeStatus::Ok) {
                return false;
            }
        }
    }
    return done_pred(collected);
}

void test_http_static_and_persistence_endpoints() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 50;
    cfg.max_entities = 256;
    cfg.initial_micro_fauna = 120;
    cfg.max_micro_fauna = 256;
    cfg.num_threads = 2;
    cfg.seed = 777;

    auto sim = std::make_unique<cc::Simulation>(cfg);
    sim->step_n(5);
    const uint64_t sample_eid = sim->entities().id[0];

    cc::ServerConfig scfg{};
    scfg.bind_host = "127.0.0.1";
    scfg.port = 0; // ephemeral
    scfg.start_paused = true;

    cc::SimServer server(std::move(sim), scfg);
    std::string err;
    CC_CHECK(server.start(&err));
    const uint16_t port = server.bound_port();
    CC_CHECK(port > 0);

    // 1. Static embedded frontend files
    const auto r_index = http_request(port, "GET", "/");
    CC_CHECK_EQ(r_index.status, 200);
    CC_CHECK(std::string(r_index.body.begin(), r_index.body.end()).find("Critter Commons") != std::string::npos);

    const auto r_js = http_request(port, "GET", "/js/app.js");
    CC_CHECK_EQ(r_js.status, 200);
    CC_CHECK(r_js.headers.find("application/javascript") != std::string::npos);

    const auto r_m3d = http_request(port, "GET", "/js/math3d.js");
    CC_CHECK_EQ(r_m3d.status, 200);
    const auto r_mesh = http_request(port, "GET", "/js/meshes3d.js");
    CC_CHECK_EQ(r_mesh.status, 200);
    const auto r_bridge = http_request(port, "GET", "/js/wasm_bridge.js");
    CC_CHECK_EQ(r_bridge.status, 200);
    CC_CHECK(r_bridge.headers.find("application/javascript") != std::string::npos);

    const auto r_wasm = http_request(port, "GET", "/wasm/client_core.wasm");
    CC_CHECK_EQ(r_wasm.status, 200);
    CC_CHECK(r_wasm.headers.find("application/wasm") != std::string::npos);
    CC_CHECK(r_wasm.body.size() >= 8U);
    if (r_wasm.body.size() >= 8U) {
        CC_CHECK_EQ(r_wasm.body[0], 0x00U);
        CC_CHECK_EQ(r_wasm.body[1], static_cast<uint8_t>('a'));
        CC_CHECK_EQ(r_wasm.body[2], static_cast<uint8_t>('s'));
        CC_CHECK_EQ(r_wasm.body[3], static_cast<uint8_t>('m'));
        CC_CHECK_EQ(r_wasm.body[4], 0x01U);
        CC_CHECK_EQ(r_wasm.body[5], 0x00U);
        CC_CHECK_EQ(r_wasm.body[6], 0x00U);
        CC_CHECK_EQ(r_wasm.body[7], 0x00U);
    }

    const auto r_404 = http_request(port, "GET", "/nonexistent");
    CC_CHECK_EQ(r_404.status, 404);

    // HEAD / returns true Content-Length > 200 with 0 body bytes
    const auto r_head = http_request(port, "HEAD", "/");
    CC_CHECK_EQ(r_head.status, 200);
    CC_CHECK_EQ(r_head.body.size(), 0U);
    CC_CHECK(r_head.headers.find("Content-Length: 0\r\n") == std::string::npos);

    // Path traversal blocked
    const auto r_trav = http_request(port, "GET", "/../CMakeLists.txt");
    CC_CHECK_EQ(r_trav.status, 404);

    // HTTP half-close (shutdown SHUT_WR immediately after sending request) still receives full 200 response
    {
        const int hfd = connect_local(port);
        CC_CHECK(hfd >= 0);
        const std::string req = "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CC_CHECK(send_str(hfd, req));
        (void)::shutdown(hfd, SHUT_WR);
        std::vector<uint8_t> raw;
        uint8_t tmp[4096];
        pollfd pfd{hfd, POLLIN, 0};
        while (::poll(&pfd, 1, 10000) > 0) {
            const ssize_t n = ::recv(hfd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            raw.insert(raw.end(), tmp, tmp + n);
        }
        ::close(hfd);
        const std::string s(raw.begin(), raw.end());
        CC_CHECK(s.find("200 OK") != std::string::npos);
        CC_CHECK(s.find("\"tick\":5") != std::string::npos);
    }

    // 2. Status API (includes 3D preset, origin, sea_level)
    const auto r_status = http_request(port, "GET", "/api/status");
    CC_CHECK_EQ(r_status.status, 200);
    const std::string status_body(r_status.body.begin(), r_status.body.end());
    CC_CHECK(status_body.find("\"tick\":5") != std::string::npos);
    CC_CHECK(status_body.find("\"paused\":true") != std::string::npos);
    CC_CHECK(status_body.find("\"preset\":\"continent\"") != std::string::npos);
    CC_CHECK(status_body.find("\"biome_target\":\"diverse\"") != std::string::npos);
    CC_CHECK(status_body.find("\"weather_mode\":\"dynamic\"") != std::string::npos);
    CC_CHECK(status_body.find("\"origin\":\"multi\"") != std::string::npos);

    // 3. Download .ccworld -> verify valid binary -> upload back
    const auto r_dl = http_request(port, "GET", "/api/world/download");
    CC_CHECK_EQ(r_dl.status, 200);
    CC_CHECK(r_dl.body.size() > 256U);
    {
        std::string derr;
        auto parsed = cc::deserialize_world(r_dl.body.data(), r_dl.body.size(), &derr);
        CC_CHECK(parsed != nullptr);
        CC_CHECK_EQ(parsed->tick(), 5ULL);
    }

    const auto r_ul = http_request(port, "POST", "/api/world/upload", r_dl.body);
    CC_CHECK_EQ(r_ul.status, 200);
    CC_CHECK(std::string(r_ul.body.begin(), r_ul.body.end()).find("\"ok\":true") != std::string::npos);

    // Corrupt .ccworld rejected cleanly with 400
    const std::vector<uint8_t> junk = {1, 2, 3, 4, 5};
    const auto r_bad_ul = http_request(port, "POST", "/api/world/upload", junk);
    CC_CHECK_EQ(r_bad_ul.status, 400);

    // 4. Export .ccgenome -> Import .ccgenome
    const auto r_gexp = http_request(port, "GET", "/api/genome/export?id=" + std::to_string(sample_eid));
    CC_CHECK_EQ(r_gexp.status, 200);
    CC_CHECK(r_gexp.body.size() > 32U);

    const auto r_gimp = http_request(port, "POST", "/api/genome/import", r_gexp.body);
    CC_CHECK_EQ(r_gimp.status, 200);
    CC_CHECK(std::string(r_gimp.body.begin(), r_gimp.body.end()).find("\"ok\":true") != std::string::npos);

    // Missing entity ID export => 404
    const auto r_g404 = http_request(port, "GET", "/api/genome/export?id=999999999");
    CC_CHECK_EQ(r_g404.status, 404);

    server.stop();
}

void test_websocket_binary_stream_and_commands() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 40;
    cfg.max_entities = 256;
    cfg.initial_micro_fauna = 120;
    cfg.max_micro_fauna = 256;
    cfg.num_threads = 2;
    cfg.seed = 2025;

    auto sim = std::make_unique<cc::Simulation>(cfg);
    const uint64_t target_eid = sim->entities().id[0];

    cc::ServerConfig scfg{};
    scfg.bind_host = "127.0.0.1";
    scfg.port = 0;
    scfg.start_paused = true;

    cc::SimServer server(std::move(sim), scfg);
    CC_CHECK(server.start());
    const uint16_t port = server.bound_port();

    const int fd = connect_local(port);
    CC_CHECK(fd >= 0);

    // Send RFC 6455 Upgrade handshake
    const std::string hs_req =
        "GET /ws HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    CC_CHECK(send_str(fd, hs_req));

    // Read HTTP 101 response + any trailing WS bytes
    std::vector<uint8_t> buf;
    uint8_t tmp[8192];
    size_t hdr_end = std::string::npos;
    const auto hs_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < hs_deadline) {
        pollfd pfd{fd, POLLIN, 0};
        if (::poll(&pfd, 1, 50) > 0) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            buf.insert(buf.end(), tmp, tmp + n);
            const std::string_view sv(reinterpret_cast<const char*>(buf.data()), buf.size());
            hdr_end = sv.find("\r\n\r\n");
            if (hdr_end != std::string_view::npos) break;
        }
    }
    CC_CHECK(hdr_end != std::string::npos);
    const std::string hs_resp(reinterpret_cast<const char*>(buf.data()), hdr_end);
    CC_CHECK(hs_resp.find("101 Switching Protocols") != std::string::npos);
    CC_CHECK(hs_resp.find("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=") != std::string::npos);
    buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4));

    // Server frames are unmasked (require_masked = false on client decoder)
    cc::WsFrameDecoder dec(16U * 1024U * 1024U, false);
    std::vector<cc::WsFrame> frames;
    CC_CHECK(dec.feed(buf, frames) == cc::WsDecodeStatus::Ok);

    // Wait for initial v4 WORLD_INIT + FRAME_DELTA + FIELD_SNAPSHOT + phylogeny
    CC_CHECK_EQ(cc::kWireProtocolVersion, 4U);
    auto has_init_bundle = [](const std::vector<cc::WsFrame>& fs) {
        bool saw_init = false, saw_delta = false, saw_field = false, saw_phylo = false;
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Binary && f.payload.size() >= 2U) {
                if (f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit) &&
                    f.payload[1] == cc::kWireProtocolVersion) saw_init = true;
                if (f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                    f.payload[1] == cc::kWireProtocolVersion) saw_delta = true;
                if (f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot) &&
                    f.payload[1] == cc::kWireProtocolVersion) saw_field = true;
            } else if (f.opcode == cc::WsOpcode::Text) {
                const std::string s(f.payload.begin(), f.payload.end());
                if (s.find("\"type\":\"phylogeny\"") != std::string::npos) saw_phylo = true;
            }
        }
        return saw_init && saw_delta && saw_field && saw_phylo;
    };
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, has_init_bundle));
    CC_CHECK_EQ(server.client_count(), 1U);

    // Send Ping -> expect Pong
    const auto ping = cc::ws_encode_frame(cc::WsOpcode::Ping, reinterpret_cast<const uint8_t*>("abc"), 3, true);
    CC_CHECK(send_all(fd, ping.data(), ping.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [](const std::vector<cc::WsFrame>& fs) {
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Pong &&
                std::string(f.payload.begin(), f.payload.end()) == "abc") {
                return true;
            }
        }
        return false;
    }));

    // Send select_entity -> expect live GP inspector JSON
    const auto sel_cmd = cc::ws_encode_text(
        "{\"cmd\":\"select_entity\",\"id\":" + std::to_string(target_eid) + "}", true
    );
    CC_CHECK(send_all(fd, sel_cmd.data(), sel_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Text) {
                const std::string s(f.payload.begin(), f.payload.end());
                if (s.find("\"type\":\"inspector\"") != std::string::npos &&
                    s.find("\"found\":true") != std::string::npos &&
                    s.find("\"S_ENERGY\"") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    // Send set_view AOI update + request_keyframe while paused -> must wake sim_thread and return v4 keyframe FRAME_DELTA with macro section
    const size_t frames_before_kf = frames.size();
    const auto view_cmd = cc::ws_encode_text("{\"cmd\":\"set_view\",\"x\":64,\"y\":64,\"z\":50,\"dist\":180,\"aoi\":120}", true);
    const auto kf_cmd = cc::ws_encode_text("{\"cmd\":\"request_keyframe\"}", true);
    CC_CHECK(send_all(fd, view_cmd.data(), view_cmd.size()));
    CC_CHECK(send_all(fd, kf_cmd.data(), kf_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = frames_before_kf; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Binary &&
                fs[i].payload.size() >= 4 &&
                fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                fs[i].payload[1] == cc::kWireProtocolVersion &&
                (fs[i].payload[2] & cc::kFrameFlagKeyframe) != 0U &&
                (fs[i].payload[2] & cc::kFrameFlagHasMacro) != 0U) {
                return true;
            }
        }
        return false;
    }));

    // Send step command (count=3) while paused -> verify tick reaches 3
    const auto step_cmd = cc::ws_encode_text("{\"cmd\":\"step\",\"count\":3}", true);
    CC_CHECK(send_all(fd, step_cmd.data(), step_cmd.size()));
    const auto wait_end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (server.current_tick() < 3ULL && std::chrono::steady_clock::now() < wait_end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CC_CHECK_EQ(server.current_tick(), 3ULL);

    // Send Turbo + Unpause -> verify simulation rapidly advances beyond tick 20
    const auto turbo_cmd = cc::ws_encode_text("{\"cmd\":\"set_speed\",\"turbo\":true}", true);
    const auto play_cmd = cc::ws_encode_text("{\"cmd\":\"set_pause\",\"paused\":false}", true);
    CC_CHECK(send_all(fd, turbo_cmd.data(), turbo_cmd.size()));
    CC_CHECK(send_all(fd, play_cmd.data(), play_cmd.size()));

    const auto turbo_end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (server.current_tick() < 25ULL && std::chrono::steady_clock::now() < turbo_end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    CC_CHECK(server.current_tick() >= 25ULL);

    // Pause and exercise God-mode sandbox WS commands (sculpt_terrain, brush, spawn, climate, cull, 3D ray pick, preset reset)
    const auto pause_cmd = cc::ws_encode_text("{\"cmd\":\"set_pause\",\"paused\":true}", true);
    const size_t frames_before_sculpt = frames.size();
    const auto sculpt_raise_cmd = cc::ws_encode_text(
        "{\"cmd\":\"sculpt_terrain\",\"mode\":\"raise\",\"x\":100,\"y\":100,\"radius\":64,\"strength\":2.5}", true
    );
    const auto sculpt_lower_cmd = cc::ws_encode_text(
        "{\"cmd\":\"sculpt_terrain\",\"mode\":\"lower\",\"x\":256,\"y\":256,\"radius\":48,\"strength\":1.5}", true
    );
    const auto nutr_cmd = cc::ws_encode_text(
        "{\"cmd\":\"brush\",\"tool\":\"nutrient\",\"x\":256,\"y\":256,\"radius\":48,\"strength\":2}", true
    );
    const auto spawn_cmd = cc::ws_encode_text(
        "{\"cmd\":\"spawn\",\"archetype\":5,\"x\":256,\"y\":256}", true
    );
    const auto climate_cmd = cc::ws_encode_text(
        "{\"cmd\":\"set_climate\",\"base_temperature\":24.5,\"current_strength\":12.0,\"abiogenesis_floor\":10}", true
    );
    const auto cull_cmd = cc::ws_encode_text("{\"cmd\":\"cull_fraction\",\"fraction\":0.25}", true);
    CC_CHECK(send_all(fd, pause_cmd.data(), pause_cmd.size()));
    CC_CHECK(send_all(fd, sculpt_raise_cmd.data(), sculpt_raise_cmd.size()));
    CC_CHECK(send_all(fd, sculpt_lower_cmd.data(), sculpt_lower_cmd.size()));
    CC_CHECK(send_all(fd, nutr_cmd.data(), nutr_cmd.size()));
    CC_CHECK(send_all(fd, spawn_cmd.data(), spawn_cmd.size()));
    CC_CHECK(send_all(fd, climate_cmd.data(), climate_cmd.size()));
    CC_CHECK(send_all(fd, cull_cmd.data(), cull_cmd.size()));

    // Verify sculpt_terrain triggers v4 FIELD_SNAPSHOT with kFieldLayerTerrain, and spawn emits picked (with z) + toast
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        bool saw_toast = false;
        bool saw_picked = false;
        bool saw_terrain_snap = false;
        for (size_t i = frames_before_sculpt; i < fs.size(); ++i) {
            const auto& f = fs[i];
            if (f.opcode == cc::WsOpcode::Text) {
                const std::string s(f.payload.begin(), f.payload.end());
                if (s.find("\"type\":\"toast\"") != std::string::npos &&
                    s.find("Culled ") != std::string::npos) {
                    saw_toast = true;
                }
                if (s.find("\"type\":\"picked\"") != std::string::npos &&
                    s.find("\"found\":true") != std::string::npos &&
                    s.find("\"z\":") != std::string::npos) {
                    saw_picked = true;
                }
            } else if (f.opcode == cc::WsOpcode::Binary && f.payload.size() >= 20 &&
                       f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot) &&
                       f.payload[1] == cc::kWireProtocolVersion &&
                       (f.payload[2] & cc::kFieldLayerTerrain) != 0U) {
                saw_terrain_snap = true;
            }
        }
        return saw_toast && saw_picked && saw_terrain_snap;
    }));

    // 3D ray picking via WS pick_entity command
    {
        const size_t frames_before_ray = frames.size();
        const auto ray_pick_cmd = cc::ws_encode_text(
            "{\"cmd\":\"pick_entity\",\"ox\":256,\"oy\":256,\"oz\":300,\"dx\":0,\"dy\":0,\"dz\":-1,\"max_dist\":256}",
            true
        );
        CC_CHECK(send_all(fd, ray_pick_cmd.data(), ray_pick_cmd.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = frames_before_ray; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Text) {
                    const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                    if (s.find("\"type\":\"picked\"") != std::string::npos &&
                        s.find("\"found\":true") != std::string::npos &&
                        s.find("\"z\":") != std::string::npos) {
                        return true;
                    }
                }
            }
            return false;
        }));
    }

    // Reset world with preset + origin -> expect fresh v4 WORLD_INIT with VolcanicAtoll + AquaticOrigin
    const size_t frames_before_reset = frames.size();
    const auto reset_cmd = cc::ws_encode_text(
        "{\"cmd\":\"reset_world\",\"seed\":101,\"initial_entities\":30,\"world_size\":512,\"grid_size\":32,\"topology\":\"bounded\",\"preset\":\"volcanic_atoll\",\"origin\":\"aquatic\"}",
        true
    );
    CC_CHECK(send_all(fd, reset_cmd.data(), reset_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = frames_before_reset; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Binary &&
                fs[i].payload.size() >= 104 &&
                fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit) &&
                fs[i].payload[1] == cc::kWireProtocolVersion &&
                fs[i].payload[2] == static_cast<uint8_t>(cc::Topology::Bounded) &&
                fs[i].payload[40] == static_cast<uint8_t>(cc::MapPreset::VolcanicAtoll) &&
                fs[i].payload[41] == static_cast<uint8_t>(cc::StartOrigin::AquaticOrigin)) {
                return true;
            }
        }
        return false;
    }));
    CC_CHECK_EQ(server.current_tick(), 0ULL);
    const auto r_st2 = http_request(port, "GET", "/api/status");
    CC_CHECK_EQ(r_st2.status, 200);
    const std::string st2_body(r_st2.body.begin(), r_st2.body.end());
    CC_CHECK(st2_body.find("\"preset\":\"volcanic_atoll\"") != std::string::npos);
    CC_CHECK(st2_body.find("\"origin\":\"aquatic\"") != std::string::npos);

    // Clean WebSocket Close
    const auto close_fr = cc::ws_encode_frame(cc::WsOpcode::Close, nullptr, 0, true);
    (void)send_all(fd, close_fr.data(), close_fr.size());
    ::close(fd);

    server.stop();
    CC_CHECK_EQ(server.client_count(), 0U);
}

int connect_ws_client(
    uint16_t port,
    std::vector<uint8_t>& buf,
    cc::WsFrameDecoder& dec,
    std::vector<cc::WsFrame>& frames
) {
    const int fd = connect_local(port);
    if (fd < 0) return -1;

    const std::string hs_req =
        "GET /ws HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    if (!send_str(fd, hs_req)) {
        ::close(fd);
        return -1;
    }

    uint8_t tmp[8192];
    size_t hdr_end = std::string::npos;
    const auto hs_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < hs_deadline) {
        pollfd pfd{fd, POLLIN, 0};
        if (::poll(&pfd, 1, 50) > 0) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            buf.insert(buf.end(), tmp, tmp + n);
            const std::string_view sv(reinterpret_cast<const char*>(buf.data()), buf.size());
            hdr_end = sv.find("\r\n\r\n");
            if (hdr_end != std::string_view::npos) break;
        }
    }
    if (hdr_end == std::string::npos) {
        ::close(fd);
        return -1;
    }
    const std::string hs_resp(reinterpret_cast<const char*>(buf.data()), hdr_end);
    if (hs_resp.find("101 Switching Protocols") == std::string::npos) {
        ::close(fd);
        return -1;
    }
    buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4));
    if (dec.feed(buf, frames) != cc::WsDecodeStatus::Ok) {
        ::close(fd);
        return -1;
    }
    return fd;
}

size_t count_substring(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) return 0U;
    size_t count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

std::string fetch_welcome_analytics_history(uint16_t port) {
    std::vector<uint8_t> buf;
    cc::WsFrameDecoder dec(16U * 1024U * 1024U, false);
    std::vector<cc::WsFrame> frames;
    const int fd = connect_ws_client(port, buf, dec, frames);
    CC_CHECK(fd >= 0);

    std::string hist;
    const bool ok = read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Text) {
                const std::string s(f.payload.begin(), f.payload.end());
                if (s.find("\"type\":\"analytics_history\"") != std::string::npos) {
                    hist = s;
                    return true;
                }
            }
        }
        return false;
    });
    CC_CHECK(ok);

    const auto close_fr = cc::ws_encode_frame(cc::WsOpcode::Close, nullptr, 0, true);
    (void)send_all(fd, close_fr.data(), close_fr.size());
    ::close(fd);
    return hist;
}

void test_paused_analytics_no_duplicate_spam() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 40;
    cfg.max_entities = 256;
    cfg.initial_micro_fauna = 120;
    cfg.max_micro_fauna = 256;
    cfg.num_threads = 2;
    cfg.seed = 4242;

    auto sim = std::make_unique<cc::Simulation>(cfg);
    CC_CHECK_EQ(sim->entities().count(), 40U);
    const uint64_t e0_id = sim->entities().id[0];
    const float e0_x = sim->entities().x[0];
    const float e0_y = sim->entities().y[0];
    const uint32_t e0_sp = sim->entities().species_id[0];

    cc::ServerConfig scfg{};
    scfg.bind_host = "127.0.0.1";
    scfg.port = 0;
    scfg.start_paused = true;

    cc::SimServer server(std::move(sim), scfg);
    CC_CHECK(server.start());
    const uint16_t port = server.bound_port();

    // Export entity 0's genome before culling so we can test paused HTTP genome import.
    const auto r_gexp = http_request(port, "GET", "/api/genome/export?id=" + std::to_string(e0_id));
    CC_CHECK_EQ(r_gexp.status, 200);
    CC_CHECK(r_gexp.body.size() > 32U);

    // Connect primary WS client while paused at tick 0.
    std::vector<uint8_t> buf;
    cc::WsFrameDecoder dec(16U * 1024U * 1024U, false);
    std::vector<cc::WsFrame> frames;
    const int fd = connect_ws_client(port, buf, dec, frames);
    CC_CHECK(fd >= 0);

    std::string init_hist;
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        bool saw_delta = false;
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Binary && !f.payload.empty() &&
                f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta)) {
                saw_delta = true;
            } else if (f.opcode == cc::WsOpcode::Text) {
                const std::string s(f.payload.begin(), f.payload.end());
                if (s.find("\"type\":\"analytics_history\"") != std::string::npos) {
                    init_hist = s;
                }
            }
        }
        return saw_delta && !init_hist.empty();
    }));
    CC_CHECK_EQ(count_substring(init_hist, "\"type\":\"analytics\""), 1U);
    CC_CHECK(init_hist.find("\"tick\":0") != std::string::npos);
    CC_CHECK(init_hist.find("\"alive\":40") != std::string::npos);

    // Send read-only commands while paused: must NOT broadcast analytics or grow history.
    const size_t idx_before_ro = frames.size();
    const auto ov_cmd = cc::ws_encode_text("{\"cmd\":\"set_overlays\",\"mask\":127}", true);
    const auto pick_cmd = cc::ws_encode_text(
        "{\"cmd\":\"pick_entity\",\"x\":" + std::to_string(e0_x) +
        ",\"y\":" + std::to_string(e0_y) + ",\"max_dist\":64}", true
    );
    const auto sel_cmd = cc::ws_encode_text(
        "{\"cmd\":\"select_entity\",\"id\":" + std::to_string(e0_id) + "}", true
    );
    const auto loc_cmd = cc::ws_encode_text(
        "{\"cmd\":\"locate_species\",\"species_id\":" + std::to_string(e0_sp) + "}", true
    );
    const auto pause_ro_cmd = cc::ws_encode_text("{\"cmd\":\"set_pause\",\"paused\":true}", true);
    const auto speed_ro_cmd = cc::ws_encode_text("{\"cmd\":\"set_speed\",\"speed\":2.0,\"turbo\":false}", true);
    const auto kf_cmd = cc::ws_encode_text("{\"cmd\":\"request_keyframe\"}", true);

    CC_CHECK(send_all(fd, ov_cmd.data(), ov_cmd.size()));
    CC_CHECK(send_all(fd, pick_cmd.data(), pick_cmd.size()));
    CC_CHECK(send_all(fd, sel_cmd.data(), sel_cmd.size()));
    CC_CHECK(send_all(fd, loc_cmd.data(), loc_cmd.size()));
    CC_CHECK(send_all(fd, pause_ro_cmd.data(), pause_ro_cmd.size()));
    CC_CHECK(send_all(fd, speed_ro_cmd.data(), speed_ro_cmd.size()));
    CC_CHECK(send_all(fd, kf_cmd.data(), kf_cmd.size()));

    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        bool saw_picked = false, saw_located = false, saw_inspector = false, saw_kf = false;
        for (size_t i = idx_before_ro; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"picked\"") != std::string::npos) saw_picked = true;
                if (s.find("\"type\":\"located\"") != std::string::npos) saw_located = true;
                if (s.find("\"type\":\"inspector\"") != std::string::npos) saw_inspector = true;
            } else if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= 4 &&
                       fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                       (fs[i].payload[2] & 4U) != 0U) {
                saw_kf = true;
            }
        }
        return saw_picked && saw_located && saw_inspector && saw_kf;
    }));

    // Ping/Pong barrier to ensure all outbox frames from those read-only commands have arrived.
    const auto ping = cc::ws_encode_frame(
        cc::WsOpcode::Ping, reinterpret_cast<const uint8_t*>("ro_done"), 7, true
    );
    CC_CHECK(send_all(fd, ping.data(), ping.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [](const std::vector<cc::WsFrame>& fs) {
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Pong &&
                std::string(f.payload.begin(), f.payload.end()) == "ro_done") {
                return true;
            }
        }
        return false;
    }));

    size_t analytics_broadcasts = 0;
    for (const auto& f : frames) {
        if (f.opcode == cc::WsOpcode::Text) {
            const std::string s(f.payload.begin(), f.payload.end());
            if (s.find("\"type\":\"analytics_history\"") == std::string::npos &&
                s.find("\"type\":\"analytics\"") != std::string::npos) {
                ++analytics_broadcasts;
            }
        }
    }
    CC_CHECK_EQ(analytics_broadcasts, 0U);

    // A newly connecting client must still see only 1 sample in analytics_history.
    const std::string hist_after_ro = fetch_welcome_analytics_history(port);
    CC_CHECK_EQ(count_substring(hist_after_ro, "\"type\":\"analytics\""), 1U);

    // State-mutating paused actions (cull_fraction, brush, HTTP genome import) should update
    // analytics in place for tick 0 and broadcast fresh stats without duplicating tick-0 history.
    const size_t idx_before_cull = frames.size();
    const auto cull_cmd = cc::ws_encode_text("{\"cmd\":\"cull_fraction\",\"fraction\":0.5}", true);
    CC_CHECK(send_all(fd, cull_cmd.data(), cull_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_cull; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":0") != std::string::npos &&
                    s.find("\"alive\":20") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    const size_t idx_before_brush = frames.size();
    const auto brush_cmd = cc::ws_encode_text(
        "{\"cmd\":\"brush\",\"tool\":\"nutrient\",\"x\":" + std::to_string(e0_x) +
        ",\"y\":" + std::to_string(e0_y) + ",\"radius\":64,\"strength\":2}", true
    );
    CC_CHECK(send_all(fd, brush_cmd.data(), brush_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_brush; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":0") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    const size_t idx_before_imp = frames.size();
    const auto r_gimp = http_request(port, "POST", "/api/genome/import", r_gexp.body);
    CC_CHECK_EQ(r_gimp.status, 200);
    std::unordered_map<std::string, cc::JsonValue> imp_obj;
    CC_CHECK(cc::parse_flat_json_object(std::string(r_gimp.body.begin(), r_gimp.body.end()), imp_obj));
    CC_CHECK(imp_obj.count("id") == 1U && imp_obj["id"].type == cc::JsonValue::Type::Number);
    const uint64_t imported_id = static_cast<uint64_t>(imp_obj["id"].num_val);
    CC_CHECK(imported_id > 0ULL);
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_imp; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":0") != std::string::npos &&
                    s.find("\"alive\":21") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    // Exercise spawn, mutate_entity, kill_entity, and set_climate while paused:
    // each updates tick-0 analytics in place without growing duplicate history.
    const size_t idx_before_spawn = frames.size();
    const auto spawn_cmd = cc::ws_encode_text(
        "{\"cmd\":\"spawn\",\"archetype\":0,\"x\":" + std::to_string(e0_x) +
        ",\"y\":" + std::to_string(e0_y) + "}", true
    );
    CC_CHECK(send_all(fd, spawn_cmd.data(), spawn_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_spawn; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":0") != std::string::npos &&
                    s.find("\"alive\":22") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    const size_t idx_before_mut = frames.size();
    const auto mut_cmd = cc::ws_encode_text(
        "{\"cmd\":\"mutate_entity\",\"id\":" + std::to_string(imported_id) + ",\"intensity\":1.5}", true
    );
    CC_CHECK(send_all(fd, mut_cmd.data(), mut_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_mut; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":0") != std::string::npos &&
                    s.find("\"alive\":22") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    const size_t idx_before_kill = frames.size();
    const auto kill_cmd = cc::ws_encode_text(
        "{\"cmd\":\"kill_entity\",\"id\":" + std::to_string(imported_id) + "}", true
    );
    CC_CHECK(send_all(fd, kill_cmd.data(), kill_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_kill; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":0") != std::string::npos &&
                    s.find("\"alive\":21") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    const size_t idx_before_clim = frames.size();
    const auto clim_cmd = cc::ws_encode_text(
        "{\"cmd\":\"set_climate\",\"base_temperature\":23.0,\"current_strength\":10.0}", true
    );
    CC_CHECK(send_all(fd, clim_cmd.data(), clim_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_clim; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":0") != std::string::npos &&
                    s.find("\"alive\":21") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));

    const std::string hist_after_mut = fetch_welcome_analytics_history(port);
    CC_CHECK_EQ(count_substring(hist_after_mut, "\"type\":\"analytics\""), 1U);
    CC_CHECK(hist_after_mut.find("\"tick\":0") != std::string::npos);
    CC_CHECK(hist_after_mut.find("\"alive\":21") != std::string::npos);

    // Stepping while paused advances ticks and appends a distinct new sample (tick 2).
    const size_t idx_before_step = frames.size();
    const auto step_cmd = cc::ws_encode_text("{\"cmd\":\"step\",\"count\":2}", true);
    CC_CHECK(send_all(fd, step_cmd.data(), step_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_step; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                    s.find("\"tick\":2") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }));
    CC_CHECK_EQ(server.current_tick(), 2ULL);

    const std::string hist_after_step = fetch_welcome_analytics_history(port);
    CC_CHECK_EQ(count_substring(hist_after_step, "\"type\":\"analytics\""), 2U);
    CC_CHECK(hist_after_step.find("\"tick\":0") != std::string::npos);
    CC_CHECK(hist_after_step.find("\"tick\":2") != std::string::npos);

    // Same-batch reset_world + cull_fraction must broadcast & record post-cull analytics (alive:20),
    // not stale pre-cull reset stats (alive:40).
    {
        const size_t idx_before_batch1 = frames.size();
        std::vector<uint8_t> batch = cc::ws_encode_text(
            "{\"cmd\":\"reset_world\",\"seed\":123,\"initial_entities\":40,\"world_size\":512,\"grid_size\":32,\"topology\":\"toroidal\"}",
            true
        );
        const auto c2 = cc::ws_encode_text("{\"cmd\":\"cull_fraction\",\"fraction\":0.5}", true);
        batch.insert(batch.end(), c2.begin(), c2.end());
        CC_CHECK(send_all(fd, batch.data(), batch.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx_before_batch1; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Text) {
                    const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                    if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                        s.find("\"tick\":0") != std::string::npos &&
                        s.find("\"alive\":20") != std::string::npos) {
                        return true;
                    }
                }
            }
            return false;
        }));
        const std::string hist_batch1 = fetch_welcome_analytics_history(port);
        CC_CHECK_EQ(count_substring(hist_batch1, "\"type\":\"analytics\""), 1U);
        CC_CHECK(hist_batch1.find("\"alive\":20") != std::string::npos);
    }

    // Same-batch reset_world + step(2) must broadcast & record tick-2 analytics, not stale tick-0.
    {
        const size_t idx_before_batch2 = frames.size();
        std::vector<uint8_t> batch = cc::ws_encode_text(
            "{\"cmd\":\"reset_world\",\"seed\":124,\"initial_entities\":30,\"world_size\":512,\"grid_size\":32,\"topology\":\"toroidal\"}",
            true
        );
        const auto st2 = cc::ws_encode_text("{\"cmd\":\"step\",\"count\":2}", true);
        batch.insert(batch.end(), st2.begin(), st2.end());
        CC_CHECK(send_all(fd, batch.data(), batch.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx_before_batch2; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Text) {
                    const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                    if (s.find("\"type\":\"analytics\"") != std::string::npos &&
                        s.find("\"tick\":2") != std::string::npos) {
                        return true;
                    }
                }
            }
            return false;
        }));
        CC_CHECK_EQ(server.current_tick(), 2ULL);
        const std::string hist_batch2 = fetch_welcome_analytics_history(port);
        const size_t n_samples = count_substring(hist_batch2, "\"type\":\"analytics\"");
        CC_CHECK(n_samples >= 1U && n_samples <= 2U);
        CC_CHECK(hist_batch2.find("\"tick\":2") != std::string::npos);
    }

    const auto close_fr = cc::ws_encode_frame(cc::WsOpcode::Close, nullptr, 0, true);
    (void)send_all(fd, close_fr.data(), close_fr.size());
    ::close(fd);

    server.stop();
    CC_CHECK_EQ(server.client_count(), 0U);
}

void test_sculpt_terrain_and_world_upload_coalescing() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 40;
    cfg.max_entities = 256;
    cfg.initial_micro_fauna = 120;
    cfg.max_micro_fauna = 256;
    cfg.num_threads = 2;
    cfg.seed = 4242;
    cfg.map_preset = cc::MapPreset::Archipelago;

    auto sim = std::make_unique<cc::Simulation>(cfg);
    // Capture a pre-sculpt snapshot with a distinct seed/terrain to upload later.
    cc::WorldConfig upload_cfg = cfg;
    upload_cfg.seed = 9090;
    upload_cfg.map_preset = cc::MapPreset::VolcanicAtoll;
    cc::Simulation upload_sim(upload_cfg);
    const auto upload_bytes = cc::serialize_world(upload_sim);

    cc::ServerConfig scfg{};
    scfg.bind_host = "127.0.0.1";
    scfg.port = 0;
    scfg.start_paused = false;

    cc::SimServer server(std::move(sim), scfg);
    std::string err;
    CC_CHECK(server.start(&err));
    const uint16_t port = server.bound_port();
    CC_CHECK(port > 0);

    // Connect a WS client and complete initial handshake + WORLD_INIT.
    const int fd = connect_local(port);
    CC_CHECK(fd >= 0);
    const std::string ws_req =
        "GET /ws HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    CC_CHECK(send_str(fd, ws_req));

    std::vector<uint8_t> buf;
    cc::WsFrameDecoder dec(16U * 1024U * 1024U, false);
    std::vector<cc::WsFrame> frames;

    // Wait for HTTP 101 header
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(10000);
        uint8_t tmp[4096];
        bool upgraded = false;
        while (std::chrono::steady_clock::now() < deadline && !upgraded) {
            pollfd pfd{fd, POLLIN, 0};
            if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN) != 0) {
                const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) break;
                buf.insert(buf.end(), tmp, tmp + n);
                const std::string_view sv(reinterpret_cast<const char*>(buf.data()), buf.size());
                const size_t sep = sv.find("\r\n\r\n");
                if (sep != std::string_view::npos) {
                    CC_CHECK(sv.find("101 Switching Protocols") != std::string_view::npos);
                    buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(sep + 4));
                    upgraded = true;
                }
            }
        }
        CC_CHECK(upgraded);
        if (!buf.empty()) {
            CC_CHECK(dec.feed(buf, frames) == cc::WsDecodeStatus::Ok);
        }
    }

    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Binary && f.payload.size() >= 104 &&
                f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit)) {
                return true;
            }
        }
        return false;
    }));

    // Rapidly fire multiple sculpt_terrain commands while live stepping to stress outbox coalescing.
    const size_t idx_before_sculpt = frames.size();
    for (int k = 0; k < 6; ++k) {
        const auto sc = cc::ws_encode_text(
            "{\"cmd\":\"sculpt_terrain\",\"mode\":\"raise\",\"x\":256,\"y\":256,\"radius\":80,\"strength\":2.5}",
            true
        );
        CC_CHECK(send_all(fd, sc.data(), sc.size()));
    }
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_sculpt; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= 20 &&
                fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot) &&
                (fs[i].payload[2] & cc::kFieldLayerTerrain) != 0U) {
                return true;
            }
        }
        return false;
    }));

    // Now send sculpt_terrain + reset_world(CanyonOasis) in the same WS batch (strict FIFO order),
    // then upload a saved VolcanicAtoll world via HTTP /api/world/upload.
    // Verify WORLD_INIT arrives for each new epoch and NO stale terrain snapshot overwrites the upload.
    const size_t idx_before_reset = frames.size();
    std::vector<uint8_t> reset_batch = cc::ws_encode_text(
        "{\"cmd\":\"sculpt_terrain\",\"mode\":\"raise\",\"x\":256,\"y\":256,\"radius\":96,\"strength\":3.0}",
        true
    );
    const auto rst = cc::ws_encode_text(
        "{\"cmd\":\"reset_world\",\"seed\":9091,\"initial_entities\":30,\"world_size\":512,\"grid_size\":32,\"preset\":\"canyon_oasis\",\"origin\":\"aquatic\"}",
        true
    );
    reset_batch.insert(reset_batch.end(), rst.begin(), rst.end());
    CC_CHECK(send_all(fd, reset_batch.data(), reset_batch.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_reset; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= 104 &&
                fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit) &&
                fs[i].payload[40] == static_cast<uint8_t>(cc::MapPreset::CanyonOasis)) {
                return true;
            }
        }
        return false;
    }));

    const size_t idx_before_upload = frames.size();
    const auto r_up = http_request(port, "POST", "/api/world/upload", upload_bytes);
    CC_CHECK_EQ(r_up.status, 200);

    size_t world_init_idx = frames.size();
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_upload; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= 104 &&
                fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit) &&
                fs[i].payload[40] == static_cast<uint8_t>(cc::MapPreset::VolcanicAtoll)) {
                world_init_idx = i;
                return true;
            }
        }
        return false;
    }));
    // Drain trailing frames (200ms) and ensure no stale kFieldLayerTerrain arrived after upload WORLD_INIT.
    (void)read_until_frames(fd, buf, dec, frames, 200, [&](const std::vector<cc::WsFrame>&) {
        return false;
    });
    for (size_t i = world_init_idx + 1; i < frames.size(); ++i) {
        if (frames[i].opcode == cc::WsOpcode::Binary && frames[i].payload.size() >= 20 &&
            frames[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot)) {
            CC_CHECK_EQ(static_cast<uint32_t>(frames[i].payload[2] & cc::kFieldLayerTerrain), 0U);
        }
    }

    const auto close_fr = cc::ws_encode_frame(cc::WsOpcode::Close, nullptr, 0, true);
    (void)send_all(fd, close_fr.data(), close_fr.size());
    ::close(fd);
    server.stop();
    CC_CHECK_EQ(server.client_count(), 0U);
}

uint16_t read_u16_ws(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U));
}

uint32_t read_u32_ws(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8U) |
           (static_cast<uint32_t>(p[2]) << 16U) |
           (static_cast<uint32_t>(p[3]) << 24U);
}

struct WsV4DeltaSummary {
    uint8_t flags = 0;
    uint32_t rem_cnt = 0;
    uint32_t st_cnt = 0;
    uint32_t kin_cnt = 0;
    uint32_t macro_cnt = 0;
    std::vector<std::pair<float, float>> macro_xy;
};

WsV4DeltaSummary parse_ws_v4_delta(const std::vector<uint8_t>& pkt, float world_w, float world_h) {
    WsV4DeltaSummary s{};
    if (pkt.size() < cc::kWireFrameDeltaHdrBytes) return s;
    s.flags = pkt[2];
    size_t off = cc::kWireFrameDeltaHdrBytes;
    s.rem_cnt = read_u32_ws(pkt.data() + off); off += 4U + s.rem_cnt * 4U;
    s.st_cnt = read_u32_ws(pkt.data() + off); off += 4U;
    for (uint32_t i = 0; i < s.st_cnt; ++i) {
        const uint8_t seg_cnt = pkt[off + 28U];
        off += cc::kWireStructEntHdrBytes + static_cast<size_t>(seg_cnt) * cc::kWireSegBytes;
    }
    s.kin_cnt = read_u32_ws(pkt.data() + off); off += 4U + s.kin_cnt * cc::kWireNearKinBytes;
    s.macro_cnt = read_u32_ws(pkt.data() + off); off += 4U;
    if ((s.flags & cc::kFrameFlagHasMacro) != 0U) {
        for (uint32_t i = 0; i < s.macro_cnt; ++i) {
            const float mx = (static_cast<float>(read_u16_ws(pkt.data() + off)) / 65535.0f) * world_w;
            const float my = (static_cast<float>(read_u16_ws(pkt.data() + off + 2U)) / 65535.0f) * world_h;
            s.macro_xy.emplace_back(mx, my);
            off += cc::kWireMacroBytes;
        }
    }
    return s;
}

void test_set_view_zoom_macro_promotion_and_paused_pan() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 40;
    cfg.max_entities = 256;
    cfg.initial_micro_fauna = 24;
    cfg.num_threads = 2;
    cfg.seed = 9191;

    auto sim = std::make_unique<cc::Simulation>(cfg);
    const uint64_t sel_eid = sim->entities().id[0];

    cc::ServerConfig scfg{};
    scfg.bind_host = "127.0.0.1";
    scfg.port = 0;
    scfg.start_paused = true;

    cc::SimServer server(std::move(sim), scfg);
    CC_CHECK(server.start());
    const uint16_t port = server.bound_port();

    std::vector<uint8_t> buf;
    cc::WsFrameDecoder dec(16U * 1024U * 1024U, false);
    std::vector<cc::WsFrame> frames;
    const int fd = connect_ws_client(port, buf, dec, frames);
    CC_CHECK(fd >= 0);

    // Wait for initial WORLD_INIT + FRAME_DELTA while paused
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [](const std::vector<cc::WsFrame>& fs) {
        bool saw_init = false, saw_delta = false;
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Binary && f.payload.size() >= 2U) {
                if (f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit)) saw_init = true;
                if (f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta)) saw_delta = true;
            }
        }
        return saw_init && saw_delta;
    }));

    // Select an entity so we verify it stays in Near-AOI during zoom-out macro promotion
    const size_t idx_before_sel = frames.size();
    const auto sel_cmd = cc::ws_encode_text(
        "{\"cmd\":\"select_entity\",\"id\":" + std::to_string(sel_eid) + "}", true
    );
    CC_CHECK(send_all(fd, sel_cmd.data(), sel_cmd.size()));
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_sel; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Text) {
                const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                if (s.find("\"type\":\"inspector\"") != std::string::npos) return true;
            }
        }
        return false;
    }));

    // Send set_view with zoom-out px_per_u=0.12 (< 0.20) & full-world bounds while PAUSED (no request_keyframe!)
    const size_t idx_before_zoom = frames.size();
    const auto zoom_cmd = cc::ws_encode_text(
        "{\"cmd\":\"set_view\",\"x\":256,\"y\":256,\"z\":100,\"dist\":2000,\"aoi\":4500,"
        "\"px_per_u\":0.12,\"vmin_x\":0,\"vmin_y\":0,\"vmax_x\":512,\"vmax_y\":512}",
        true
    );
    CC_CHECK(send_all(fd, zoom_cmd.data(), zoom_cmd.size()));
    WsV4DeltaSummary zoom_sum{};
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_zoom; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Binary &&
                fs[i].payload.size() >= cc::kWireFrameDeltaHdrBytes &&
                fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                (fs[i].payload[2] & cc::kFrameFlagHasMacro) != 0U) {
                zoom_sum = parse_ws_v4_delta(fs[i].payload, 512.0f, 512.0f);
                return zoom_sum.macro_cnt > 0U;
            }
        }
        return false;
    }));
    // Selected entity stayed in Near-AOI; remaining 39 entities were removed from Near-AOI & promoted to Macro!
    CC_CHECK_EQ(zoom_sum.rem_cnt, 39U);
    CC_CHECK_EQ(zoom_sum.macro_cnt, 39U);

    // Pan/narrow viewport bounds while still PAUSED -> must wake sim and stream AABB-culled macro frame
    const size_t idx_before_pan = frames.size();
    const auto pan_cmd = cc::ws_encode_text(
        "{\"cmd\":\"set_view\",\"x\":100,\"y\":100,\"z\":100,\"dist\":2000,\"aoi\":4500,"
        "\"px_per_u\":0.12,\"vmin_x\":0,\"vmin_y\":0,\"vmax_x\":180,\"vmax_y\":180}",
        true
    );
    CC_CHECK(send_all(fd, pan_cmd.data(), pan_cmd.size()));
    WsV4DeltaSummary pan_sum{};
    bool saw_pan_frame = false;
    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
        for (size_t i = idx_before_pan; i < fs.size(); ++i) {
            if (fs[i].opcode == cc::WsOpcode::Binary &&
                fs[i].payload.size() >= cc::kWireFrameDeltaHdrBytes &&
                fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                (fs[i].payload[2] & cc::kFrameFlagHasMacro) != 0U) {
                pan_sum = parse_ws_v4_delta(fs[i].payload, 512.0f, 512.0f);
                saw_pan_frame = true;
                return true;
            }
        }
        return false;
    }));
    CC_CHECK(saw_pan_frame);
    CC_CHECK(pan_sum.macro_cnt < 39U);
    for (const auto& xy : pan_sum.macro_xy) {
        CC_CHECK(xy.first >= -0.5f && xy.first <= 180.5f);
        CC_CHECK(xy.second >= -0.5f && xy.second <= 180.5f);
    }

    const auto close_fr = cc::ws_encode_frame(cc::WsOpcode::Close, nullptr, 0, true);
    (void)send_all(fd, close_fr.data(), close_fr.size());
    ::close(fd);
    server.stop();
    CC_CHECK_EQ(server.client_count(), 0U);
}

HttpResp raw_http_send(uint16_t port, const std::string& raw_req) {
    HttpResp res{};
    const int fd = connect_local(port);
    if (fd < 0) return res;
    if (!send_str(fd, raw_req)) {
        ::close(fd);
        return res;
    }
    std::vector<uint8_t> raw;
    uint8_t tmp[4096];
    pollfd pfd{fd, POLLIN, 0};
    while (::poll(&pfd, 1, 10000) > 0) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        raw.insert(raw.end(), tmp, tmp + n);
    }
    ::close(fd);

    const std::string_view sv(reinterpret_cast<const char*>(raw.data()), raw.size());
    const size_t sep = sv.find("\r\n\r\n");
    if (sep == std::string_view::npos) return res;
    res.headers = std::string(sv.substr(0, sep));
    const size_t sp1 = res.headers.find(' ');
    if (sp1 != std::string::npos) {
        res.status = std::atoi(res.headers.c_str() + sp1 + 1);
    }
    res.body.assign(raw.begin() + static_cast<std::ptrdiff_t>(sep + 4), raw.end());
    return res;
}

void test_disk_web_dir_and_http_error_codes() {
    namespace fs = std::filesystem;
    const unsigned long pid = static_cast<unsigned long>(::getpid());
    const fs::path tmp_base = fs::temp_directory_path();
    const fs::path web_dir = tmp_base / ("cc_test_web_" + std::to_string(pid));
    const fs::path secret_file = tmp_base / ("cc_test_secret_" + std::to_string(pid) + ".txt");

    struct CleanupGuard {
        fs::path dir;
        fs::path secret;
        ~CleanupGuard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
            fs::remove(secret, ec);
        }
    } cleanup{web_dir, secret_file};

    std::error_code ec;
    fs::remove_all(web_dir, ec);
    fs::create_directories(web_dir / "sub", ec);
    CC_CHECK(!ec);

    {
        std::ofstream f1(web_dir / "index.html", std::ios::binary);
        f1 << "<html>DISK_INDEX_OVERRIDE</html>";
    }
    const std::string css_body = "body { background: #102030; }\n";
    {
        std::ofstream f2(web_dir / "custom.css", std::ios::binary);
        f2 << css_body;
    }
    {
        std::ofstream f3(web_dir / "sub" / "mod.mjs", std::ios::binary);
        f3 << "export const ok = true;\n";
    }
    {
        std::ofstream f4(secret_file, std::ios::binary);
        f4 << "SECRET_SHOULD_NOT_SERVE";
    }

    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 12;
    cfg.max_entities = 64;
    cfg.initial_micro_fauna = 0;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 0.95f;
    cfg.num_threads = 1;

    auto sim = std::make_unique<cc::Simulation>(cfg);
    const uint64_t sample_eid = sim->entities().id[0];
    const auto gbytes = cc::serialize_genome(cc::GenomeFileData{
        sim->extract_genome(0), sim->entities().species_id[0], 0U, "test_g"
    });
    // Paint rock at (256, 256) so /api/genome/import?x=256&y=256 returns 409 Conflict
    CC_CHECK(sim->apply_rock_brush(256.0f, 256.0f, 64.0f, true) > 0U);
    CC_CHECK(sim->fields().is_rock_at(256.0f, 256.0f));

    cc::ServerConfig scfg{};
    scfg.bind_host = "127.0.0.1";
    scfg.port = 0;
    scfg.web_dir = web_dir.string();
    scfg.start_paused = true;

    cc::SimServer server(std::move(sim), scfg);
    CC_CHECK(server.start());
    const uint16_t port = server.bound_port();
    CC_CHECK(port > 0);

    // 1. Disk override serves index.html, custom.css, sub/mod.mjs + HEAD
    const auto r_idx = http_request(port, "GET", "/");
    CC_CHECK_EQ(r_idx.status, 200);
    CC_CHECK_EQ(std::string(r_idx.body.begin(), r_idx.body.end()), "<html>DISK_INDEX_OVERRIDE</html>");

    const auto r_css = http_request(port, "GET", "/custom.css");
    CC_CHECK_EQ(r_css.status, 200);
    CC_CHECK(r_css.headers.find("text/css") != std::string::npos);
    CC_CHECK_EQ(std::string(r_css.body.begin(), r_css.body.end()), css_body);

    const auto r_mjs = http_request(port, "GET", "/sub/mod.mjs");
    CC_CHECK_EQ(r_mjs.status, 200);
    CC_CHECK(r_mjs.headers.find("application/javascript") != std::string::npos);

    const auto r_head = http_request(port, "HEAD", "/custom.css");
    CC_CHECK_EQ(r_head.status, 200);
    CC_CHECK_EQ(r_head.body.size(), 0U);
    CC_CHECK(r_head.headers.find("Content-Length: " + std::to_string(css_body.size()) + "\r\n") != std::string::npos);

    // 2. Traversal rejection ('..', '\') even when target exists outside web_dir
    const auto r_trav1 = http_request(port, "GET", "/../" + secret_file.filename().string());
    CC_CHECK_EQ(r_trav1.status, 404);
    const auto r_trav2 = http_request(port, "GET", "/sub/../../" + secret_file.filename().string());
    CC_CHECK_EQ(r_trav2.status, 404);
    const auto r_trav3 = http_request(port, "GET", "/..\\index.html");
    CC_CHECK_EQ(r_trav3.status, 404);
    const auto r_trav4 = http_request(port, "GET", "/sub/../index.html");
    CC_CHECK_EQ(r_trav4.status, 404);

    // 3. HTTP 400 error paths
    CC_CHECK_EQ(http_request(port, "GET", "/ws").status, 400); // missing Upgrade/Sec-WebSocket-Key
    CC_CHECK_EQ(http_request(port, "GET", "/api/genome/export").status, 400);
    CC_CHECK_EQ(http_request(port, "GET", "/api/genome/export?id=not_a_number").status, 400);
    CC_CHECK_EQ(http_request(port, "POST", "/api/genome/import", {1, 2, 3, 4}).status, 400);
    CC_CHECK_EQ(raw_http_send(port, "GARBAGE_LINE\r\n\r\n").status, 400);
    CC_CHECK_EQ(raw_http_send(port, "GET / HTTP/2.0\r\nHost: 127.0.0.1\r\n\r\n").status, 400);

    // Sanity check valid genome export still works
    CC_CHECK_EQ(http_request(port, "GET", "/api/genome/export?id=" + std::to_string(sample_eid)).status, 200);

    // 4. HTTP 405 Method Not Allowed
    CC_CHECK_EQ(http_request(port, "DELETE", "/api/status").status, 405);

    // 5. HTTP 409 Conflict when importing genome on rock
    const auto r_409 = http_request(port, "POST", "/api/genome/import?x=256&y=256", gbytes);
    CC_CHECK_EQ(r_409.status, 409);
    CC_CHECK(std::string(r_409.body.begin(), r_409.body.end()).find("\"ok\":false") != std::string::npos);

    server.stop();
}

void test_ws_commands_error_resilience_and_unmasked_close() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 24;
    cfg.max_entities = 128;
    cfg.initial_micro_fauna = 16;
    cfg.max_micro_fauna = 64;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 0.95f; // Start rock-free
    cfg.num_threads = 1;
    cfg.seed = 6161;

    auto sim = std::make_unique<cc::Simulation>(cfg);
    const uint64_t target_eid = sim->entities().id[0];

    cc::ServerConfig scfg{};
    scfg.bind_host = "127.0.0.1";
    scfg.port = 0;
    scfg.start_paused = true;

    cc::SimServer server(std::move(sim), scfg);
    CC_CHECK(server.start());
    const uint16_t port = server.bound_port();

    std::vector<uint8_t> buf;
    cc::WsFrameDecoder dec(16U * 1024U * 1024U, false);
    std::vector<cc::WsFrame> frames;
    const int fd = connect_ws_client(port, buf, dec, frames);
    CC_CHECK(fd >= 0);

    CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [](const std::vector<cc::WsFrame>& fs) {
        bool saw_init = false, saw_delta = false;
        for (const auto& f : fs) {
            if (f.opcode == cc::WsOpcode::Binary && f.payload.size() >= 2U) {
                if (f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit)) saw_init = true;
                if (f.payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta)) saw_delta = true;
            }
        }
        return saw_init && saw_delta;
    }));

    // 1. locate_entity (found + missing)
    {
        const size_t idx0 = frames.size();
        const auto f_cmd = cc::ws_encode_text(
            "{\"cmd\":\"locate_entity\",\"id\":" + std::to_string(target_eid) + "}", true
        );
        const auto m_cmd = cc::ws_encode_text("{\"cmd\":\"locate_entity\",\"id\":999999999}", true);
        CC_CHECK(send_all(fd, f_cmd.data(), f_cmd.size()));
        CC_CHECK(send_all(fd, m_cmd.data(), m_cmd.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            bool saw_found = false, saw_insp = false, saw_missing = false;
            for (size_t i = idx0; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Text) {
                    const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                    if (s.find("\"type\":\"located\"") != std::string::npos &&
                        s.find("\"found\":true") != std::string::npos) saw_found = true;
                    if (s.find("\"type\":\"inspector\"") != std::string::npos &&
                        s.find("\"found\":true") != std::string::npos) saw_insp = true;
                    if (s.find("\"type\":\"located\"") != std::string::npos &&
                        s.find("\"found\":false") != std::string::npos) saw_missing = true;
                }
            }
            return saw_found && saw_insp && saw_missing;
        }));
    }

    // 2. pick_entity miss
    {
        const size_t idx0 = frames.size();
        const auto miss_cmd = cc::ws_encode_text(
            "{\"cmd\":\"pick_entity\",\"x\":10,\"y\":10,\"z\":5000,\"max_dist\":4}", true
        );
        CC_CHECK(send_all(fd, miss_cmd.data(), miss_cmd.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx0; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Text) {
                    const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                    if (s.find("\"type\":\"picked\"") != std::string::npos &&
                        s.find("\"found\":false") != std::string::npos &&
                        s.find("\"id\":0") != std::string::npos) {
                        return true;
                    }
                }
            }
            return false;
        }));
    }

    // 3. select_entity id=0 deselects (verified via zoomed-out macro promotion on keyframe)
    {
        const auto zoom_cmd = cc::ws_encode_text(
            "{\"cmd\":\"set_view\",\"x\":256,\"y\":256,\"z\":100,\"dist\":2000,\"aoi\":4500,\"px_per_u\":0.12}", true
        );
        const auto sel_cmd = cc::ws_encode_text(
            "{\"cmd\":\"select_entity\",\"id\":" + std::to_string(target_eid) + "}", true
        );
        CC_CHECK(send_all(fd, zoom_cmd.data(), zoom_cmd.size()));
        CC_CHECK(send_all(fd, sel_cmd.data(), sel_cmd.size()));

        const size_t idx0 = frames.size();
        const auto kf1 = cc::ws_encode_text("{\"cmd\":\"request_keyframe\"}", true);
        CC_CHECK(send_all(fd, kf1.data(), kf1.size()));
        WsV4DeltaSummary s1{};
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx0; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= cc::kWireFrameDeltaHdrBytes &&
                    fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                    (fs[i].payload[2] & cc::kFrameFlagKeyframe) != 0U) {
                    s1 = parse_ws_v4_delta(fs[i].payload, 512.0f, 512.0f);
                    return s1.st_cnt == 1U;
                }
            }
            return false;
        }));

        const size_t idx1 = frames.size();
        const auto desel_cmd = cc::ws_encode_text("{\"cmd\":\"select_entity\",\"id\":0}", true);
        const auto kf2 = cc::ws_encode_text("{\"cmd\":\"request_keyframe\"}", true);
        CC_CHECK(send_all(fd, desel_cmd.data(), desel_cmd.size()));
        CC_CHECK(send_all(fd, kf2.data(), kf2.size()));
        WsV4DeltaSummary s2{};
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx1; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= cc::kWireFrameDeltaHdrBytes &&
                    fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                    (fs[i].payload[2] & cc::kFrameFlagKeyframe) != 0U) {
                    s2 = parse_ws_v4_delta(fs[i].payload, 512.0f, 512.0f);
                    return s2.st_cnt == 0U && s2.macro_cnt >= 24U;
                }
            }
            return false;
        }));
    }

    // 4. brush rock_add -> spawn on rock toast -> rock_erase -> spawn succeeds + other brush tools
    {
        const size_t idx_rock = frames.size();
        const auto rock_add = cc::ws_encode_text(
            "{\"cmd\":\"brush\",\"tool\":\"rock_add\",\"x\":256,\"y\":256,\"radius\":64,\"strength\":1}", true
        );
        CC_CHECK(send_all(fd, rock_add.data(), rock_add.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx_rock; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= 20U &&
                    fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot) &&
                    (fs[i].payload[2] & cc::kFieldLayerTerrain) != 0U) {
                    return true;
                }
            }
            return false;
        }));

        const size_t idx_toast = frames.size();
        const auto sp_rock = cc::ws_encode_text("{\"cmd\":\"spawn\",\"archetype\":0,\"x\":256,\"y\":256}", true);
        CC_CHECK(send_all(fd, sp_rock.data(), sp_rock.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx_toast; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Text) {
                    const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                    if (s.find("\"type\":\"toast\"") != std::string::npos &&
                        s.find("Cannot spawn on rock") != std::string::npos) {
                        return true;
                    }
                }
            }
            return false;
        }));

        const size_t idx_erase = frames.size();
        const auto rock_erase = cc::ws_encode_text(
            "{\"cmd\":\"brush\",\"tool\":\"rock_erase\",\"x\":256,\"y\":256,\"radius\":64,\"strength\":1}", true
        );
        CC_CHECK(send_all(fd, rock_erase.data(), rock_erase.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx_erase; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= 20U &&
                    fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot) &&
                    (fs[i].payload[2] & cc::kFieldLayerTerrain) != 0U) {
                    return true;
                }
            }
            return false;
        }));

        const size_t idx_sp_ok = frames.size();
        CC_CHECK(send_all(fd, sp_rock.data(), sp_rock.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx_sp_ok; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Text) {
                    const std::string s(fs[i].payload.begin(), fs[i].payload.end());
                    if (s.find("\"type\":\"picked\"") != std::string::npos &&
                        s.find("\"found\":true") != std::string::npos) {
                        return true;
                    }
                }
            }
            return false;
        }));

        // Exercise remaining brush variants
        const size_t idx_brushes = frames.size();
        for (const char* tool : {
                 "plant", "detritus", "phero0", "phero1", "phero2",
                 "heat", "cold", "mutate", "cull", "sculpt_raise", "sculpt_lower"
             }) {
            const auto bcmd = cc::ws_encode_text(
                std::string("{\"cmd\":\"brush\",\"tool\":\"") + tool +
                "\",\"x\":128,\"y\":128,\"radius\":48,\"strength\":1.5}",
                true
            );
            CC_CHECK(send_all(fd, bcmd.data(), bcmd.size()));
        }
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx_brushes; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= 20U &&
                    fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot) &&
                    (fs[i].payload[2] & cc::kFieldLayerTerrain) != 0U) {
                    return true;
                }
            }
            return false;
        }));
    }

    // 5. set_climate weather modes & feature toggles
    {
        const size_t idx0 = frames.size();
        const auto clim_cmd = cc::ws_encode_text(
            "{\"cmd\":\"set_climate\",\"weather_mode\":\"rain\",\"enable_weather\":true,\"weather_intensity\":1.8,"
            "\"enable_ecology\":false,\"enable_reproduction\":false,\"enable_social\":false}",
            true
        );
        const auto step_cmd = cc::ws_encode_text("{\"cmd\":\"step\",\"count\":1}", true);
        CC_CHECK(send_all(fd, clim_cmd.data(), clim_cmd.size()));
        CC_CHECK(send_all(fd, step_cmd.data(), step_cmd.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx0; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= cc::kWireFrameDeltaHdrBytes &&
                    fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::FrameDelta) &&
                    fs[i].payload[48] == static_cast<uint8_t>(cc::WeatherKind::Rain)) {
                    return true;
                }
            }
            return false;
        }));
        const auto st = http_request(port, "GET", "/api/status");
        CC_CHECK_EQ(st.status, 200);
        const std::string sb(st.body.begin(), st.body.end());
        CC_CHECK(sb.find("\"weather_mode\":\"rain\"") != std::string::npos);
        CC_CHECK(sb.find("\"weather_intensity\":1.80") != std::string::npos);
    }

    // 6. reset_world biome_target & weather_mode
    {
        const size_t idx0 = frames.size();
        const auto rst = cc::ws_encode_text(
            "{\"cmd\":\"reset_world\",\"seed\":314,\"initial_entities\":16,\"world_size\":512,\"grid_size\":32,"
            "\"biome_target\":\"volcanic\",\"weather_mode\":\"snow\",\"enable_weather\":true,\"weather_intensity\":1.5}",
            true
        );
        CC_CHECK(send_all(fd, rst.data(), rst.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx0; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Binary && fs[i].payload.size() >= cc::kWireWorldInitHdrBytes &&
                    fs[i].payload[0] == static_cast<uint8_t>(cc::WireMsgType::WorldInit) &&
                    fs[i].payload[42] == static_cast<uint8_t>(cc::BiomeTarget::Volcanic) &&
                    (fs[i].payload[43] & 0x7FU) == static_cast<uint8_t>(cc::WeatherMode::PinnedSnowStorm)) {
                    return true;
                }
            }
            return false;
        }));
        const auto st = http_request(port, "GET", "/api/status");
        CC_CHECK_EQ(st.status, 200);
        const std::string sb(st.body.begin(), st.body.end());
        CC_CHECK(sb.find("\"biome_target\":\"volcanic\"") != std::string::npos);
        CC_CHECK(sb.find("\"weather_mode\":\"snow\"") != std::string::npos);
    }

    // 7. Malformed WS JSON resilience: server ignores bad JSON without crashing or dropping connection
    {
        for (const char* bad_txt : {"{not valid json", "[1,2,3]", "{\"no_cmd\":42}"}) {
            const auto bf = cc::ws_encode_text(bad_txt, true);
            CC_CHECK(send_all(fd, bf.data(), bf.size()));
        }
        const size_t idx0 = frames.size();
        const auto ping = cc::ws_encode_frame(cc::WsOpcode::Ping, reinterpret_cast<const uint8_t*>("ok"), 2, true);
        CC_CHECK(send_all(fd, ping.data(), ping.size()));
        CC_CHECK(read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx0; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Pong &&
                    std::string(fs[i].payload.begin(), fs[i].payload.end()) == "ok") {
                    return true;
                }
            }
            return false;
        }));
    }

    // 8. Unmasked WS client frame -> server sends Close 1002 and disconnects
    {
        const size_t idx0 = frames.size();
        const auto unmasked = cc::ws_encode_text("{\"cmd\":\"set_pause\",\"paused\":true}", false);
        CC_CHECK(send_all(fd, unmasked.data(), unmasked.size()));
        bool saw_close_1002 = read_until_frames(fd, buf, dec, frames, 10000, [&](const std::vector<cc::WsFrame>& fs) {
            for (size_t i = idx0; i < fs.size(); ++i) {
                if (fs[i].opcode == cc::WsOpcode::Close && fs[i].payload.size() == 2U &&
                    fs[i].payload[0] == 0x03U && fs[i].payload[1] == 0xEAU) {
                    return true;
                }
            }
            return false;
        });
        CC_CHECK(saw_close_1002);
        const auto wait_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(10000);
        while (server.client_count() > 0U && std::chrono::steady_clock::now() < wait_end) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CC_CHECK_EQ(server.client_count(), 0U);
    }

    ::close(fd);
    server.stop();
}

} // namespace

int main() {
    CC_RUN_TEST(test_http_static_and_persistence_endpoints);
    CC_RUN_TEST(test_websocket_binary_stream_and_commands);
    CC_RUN_TEST(test_paused_analytics_no_duplicate_spam);
    CC_RUN_TEST(test_sculpt_terrain_and_world_upload_coalescing);
    CC_RUN_TEST(test_set_view_zoom_macro_promotion_and_paused_pan);
    CC_RUN_TEST(test_disk_web_dir_and_http_error_codes);
    CC_RUN_TEST(test_ws_commands_error_resilience_and_unmasked_close);
    return cc_test::summary("server_integration");
}
