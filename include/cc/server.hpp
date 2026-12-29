#pragma once

#include "cc/protocol.hpp"
#include "cc/simulation.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cc {

struct ServerConfig {
    std::string bind_host = "0.0.0.0";
    uint16_t port = 8080; // 0 = OS ephemeral port
    std::string web_dir;  // Optional filesystem override; empty = use embedded assets
    bool start_paused = false;
};

// Zero-dependency embedded HTTP/1.1 + RFC 6455 binary WebSocket server
// driving a live Critter Commons simulation.
class SimServer {
public:
    SimServer(std::unique_ptr<Simulation> sim, const ServerConfig& server_cfg = {});
    ~SimServer();

    SimServer(const SimServer&) = delete;
    SimServer& operator=(const SimServer&) = delete;

    // Binds TCP listener and starts simulation & network threads.
    bool start(std::string* err_out = nullptr);

    // Gracefully stops threads and closes all sockets (idempotent).
    void stop();

    [[nodiscard]] bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    [[nodiscard]] uint32_t client_count() const noexcept { return ws_client_count_.load(std::memory_order_acquire); }
    [[nodiscard]] uint64_t current_tick() const noexcept { return cached_tick_.load(std::memory_order_acquire); }

private:
    struct ClientCommand {
        uint64_t client_id = 0;
        std::string json_text;
    };

    struct DirectMsg {
        uint64_t client_id = 0;
        bool is_binary = false;
        std::vector<uint8_t> data;
    };

    struct BroadcastPayload {
        uint32_t world_epoch = 0;
        std::vector<uint8_t> world_init_bytes;   // Non-empty on world reset/load
        std::shared_ptr<FrameSnapshot> frame;    // Non-null when frame updated
        std::vector<uint8_t> field_bytes;        // Non-empty when field snapshot refreshed
        uint8_t field_mask = 0;
        std::vector<std::vector<uint8_t>> terrain_patches; // Localized sculpt sub-rect patches
        std::vector<std::pair<uint64_t, uint64_t>> selected_updates; // (client_id, entity_id)
        std::string analytics_json;
        std::string phylogeny_json;
        std::vector<DirectMsg> direct_msgs;
    };

    struct AnalyticsSample {
        uint64_t tick = 0;
        std::string json;
    };

    void sim_loop();
    void net_loop();
    void wake_net_thread() noexcept;

    void process_command_locked(
        const ClientCommand& cmd,
        BroadcastPayload& out,
        bool& force_field,
        bool& terrain_changed,
        bool& state_mutated
    );
    void record_analytics_locked(uint64_t tick, const std::string& json);
    void send_initial_sync_for_client(uint64_t client_id);
    std::string build_status_json();

    ServerConfig server_cfg_;
    std::unique_ptr<Simulation> sim_;
    mutable std::mutex sim_mutex_;
    std::condition_variable sim_cv_;

    // Simulation execution state (protected by sim_mutex_).
    bool paused_ = false;
    bool turbo_ = false;
    uint8_t speed_x10_ = 10; // 10 => 1.0x (60 tps)
    uint32_t pending_steps_ = 0;
    uint32_t world_epoch_ = 1;
    uint64_t brush_salt_ = 0;
    float measured_tps_ = 0.0f;
    bool pending_state_mutation_ = false;
    std::deque<AnalyticsSample> analytics_history_;
    std::unordered_map<uint64_t, uint64_t> client_selected_entity_; // client_id -> entity_id
    std::unordered_map<uint64_t, uint8_t> client_overlay_mask_;     // client_id -> field layer mask
    std::vector<uint64_t> pending_welcome_clients_;

    // Cross-thread queues (strict lock ordering: never lock sim_mutex_ while holding queue_mutex_).
    std::mutex cmd_mutex_;
    std::vector<ClientCommand> cmd_queue_;

    std::mutex outbox_mutex_;
    std::vector<BroadcastPayload> outbox_;

    int listen_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> wakeup_sim_{false};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<uint32_t> ws_client_count_{0};
    std::atomic<uint64_t> cached_tick_{0};

    std::thread sim_thread_;
    std::thread net_thread_;
};

} // namespace cc
