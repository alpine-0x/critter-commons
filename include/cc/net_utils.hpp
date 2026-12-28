#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cc {

// RFC 3174 SHA-1 hash (used exclusively for RFC 6455 WebSocket handshake).
[[nodiscard]] std::array<uint8_t, 20> sha1_digest(const uint8_t* data, size_t len) noexcept;
[[nodiscard]] std::array<uint8_t, 20> sha1_digest(std::string_view data) noexcept;

// Standard RFC 4648 Base64 encoding.
[[nodiscard]] std::string base64_encode(const uint8_t* data, size_t len);

// Computes Sec-WebSocket-Accept header value from Sec-WebSocket-Key (RFC 6455).
[[nodiscard]] std::string compute_websocket_accept(std::string_view sec_websocket_key);

// RFC 6455 WebSocket opcodes.
enum class WsOpcode : uint8_t {
    Continuation = 0x0,
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xA,
};

struct WsFrame {
    WsOpcode opcode = WsOpcode::Text;
    std::vector<uint8_t> payload;
};

// Encodes a single FIN=1 RFC 6455 WebSocket frame.
// Server-to-client frames use mask=false; client-to-server test frames can use mask=true.
[[nodiscard]] std::vector<uint8_t> ws_encode_frame(
    WsOpcode opcode,
    const uint8_t* payload,
    size_t len,
    bool mask = false,
    uint32_t mask_key = 0x12345678U
);

[[nodiscard]] inline std::vector<uint8_t> ws_encode_text(std::string_view text, bool mask = false) {
    return ws_encode_frame(
        WsOpcode::Text,
        reinterpret_cast<const uint8_t*>(text.data()),
        text.size(),
        mask
    );
}

[[nodiscard]] inline std::vector<uint8_t> ws_encode_binary(const std::vector<uint8_t>& bytes, bool mask = false) {
    return ws_encode_frame(WsOpcode::Binary, bytes.data(), bytes.size(), mask);
}

enum class WsDecodeStatus : uint8_t {
    Ok = 0,
    ProtocolError = 1,
    PayloadTooLarge = 2,
};

// Incremental RFC 6455 frame decoder supporting fragmentation, masking, and interleaved control frames.
class WsFrameDecoder {
public:
    explicit WsFrameDecoder(size_t max_message_bytes = 16U * 1024U * 1024U, bool require_masked = true) noexcept
        : max_message_bytes_(max_message_bytes), require_masked_(require_masked) {}

    // Consumes complete frames from `in_buf` (erasing consumed prefix), appending complete
    // messages (including control frames: Close, Ping, Pong) into `out_frames`.
    [[nodiscard]] WsDecodeStatus feed(
        std::vector<uint8_t>& in_buf,
        std::vector<WsFrame>& out_frames
    );

    void reset() noexcept {
        in_fragment_ = false;
        frag_opcode_ = WsOpcode::Text;
        frag_payload_.clear();
    }

private:
    size_t max_message_bytes_;
    bool require_masked_;
    bool in_fragment_ = false;
    WsOpcode frag_opcode_ = WsOpcode::Text;
    std::vector<uint8_t> frag_payload_;
};

// Minimal HTTP/1.1 request parser.
enum class HttpParseStatus : uint8_t {
    Incomplete = 0,
    Complete = 1,
    Error = 2,
    PayloadTooLarge = 3,
};

struct HttpRequest {
    std::string method;
    std::string raw_target;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers; // Lowercase header names
    std::vector<uint8_t> body;

    [[nodiscard]] std::string header(std::string_view lower_name) const {
        const auto it = headers.find(std::string(lower_name));
        return it != headers.end() ? it->second : std::string{};
    }
};

[[nodiscard]] HttpParseStatus parse_http_request(
    const uint8_t* data,
    size_t len,
    HttpRequest& out,
    size_t& consumed_out,
    size_t max_header_bytes = 16U * 1024U,
    size_t max_body_bytes = 64U * 1024U * 1024U
);

[[nodiscard]] std::unordered_map<std::string, std::string> parse_query_params(std::string_view query);
[[nodiscard]] std::string ascii_lower(std::string_view s);
[[nodiscard]] bool header_contains_token(std::string_view header_val, std::string_view lower_token);

// Minimal JSON string escaper & flat-object parser for WebSocket commands.
[[nodiscard]] std::string json_escape(std::string_view s);

struct JsonValue {
    enum class Type : uint8_t { Null, Bool, Number, String };
    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
};

// Parses a flat JSON object `{"key": value, ...}` (string/number/bool/null values).
// Returns false on syntax error or non-object input.
[[nodiscard]] bool parse_flat_json_object(
    std::string_view text,
    std::unordered_map<std::string, JsonValue>& out
);

// MIME type lookup by file extension.
[[nodiscard]] const char* guess_mime_type(std::string_view path) noexcept;

} // namespace cc
