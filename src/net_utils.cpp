#include "cc/net_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace cc {

namespace {

[[nodiscard]] inline uint32_t rotl32(uint32_t x, unsigned int n) noexcept {
    return (x << n) | (x >> (32U - n));
}

[[nodiscard]] inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline void write_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    p[3] = static_cast<uint8_t>(v & 0xFFU);
}

void sha1_process_block(uint32_t h[5], const uint8_t block[64]) noexcept {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
        w[i] = read_be32(block + i * 4);
    }
    for (int i = 16; i < 80; ++i) {
        w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }

    uint32_t a = h[0];
    uint32_t b = h[1];
    uint32_t c = h[2];
    uint32_t d = h[3];
    uint32_t e = h[4];

    for (int i = 0; i < 80; ++i) {
        uint32_t f = 0;
        uint32_t k = 0;
        if (i < 20) {
            f = (b & c) | ((~b) & d);
            k = 0x5A827999U;
        } else if (i < 40) {
            f = b ^ c ^ d;
            k = 0x6ED9EBA1U;
        } else if (i < 60) {
            f = (b & c) | (b & d) | (c & d);
            k = 0x8F1BBCDCU;
        } else {
            f = b ^ c ^ d;
            k = 0xCA62C1D6U;
        }
        const uint32_t temp = rotl32(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = rotl32(b, 30);
        b = a;
        a = temp;
    }

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
}

[[nodiscard]] std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

[[nodiscard]] int hex_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

[[nodiscard]] std::string url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            out.push_back(' ');
        } else if (s[i] == '%' && i + 2 < s.size()) {
            const int hi = hex_val(s[i + 1]);
            const int lo = hex_val(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
            } else {
                out.push_back(s[i]);
            }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

} // namespace

std::array<uint8_t, 20> sha1_digest(const uint8_t* data, size_t len) noexcept {
    uint32_t h[5] = {
        0x67452301U,
        0xEFCDAB89U,
        0x98BADCFEU,
        0x10325476U,
        0xC3D2E1F0U,
    };

    size_t offset = 0;
    while (offset + 64 <= len) {
        sha1_process_block(h, data + offset);
        offset += 64;
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len - offset;
    if (rem > 0 && data != nullptr) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80U;

    const size_t padded_len = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[padded_len - 8 + static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFULL);
    }

    sha1_process_block(h, tail);
    if (padded_len == 128) {
        sha1_process_block(h, tail + 64);
    }

    std::array<uint8_t, 20> out{};
    for (int i = 0; i < 5; ++i) {
        write_be32(out.data() + i * 4, h[i]);
    }
    return out;
}

std::array<uint8_t, 20> sha1_digest(std::string_view data) noexcept {
    return sha1_digest(reinterpret_cast<const uint8_t*>(data.data()), data.size());
}

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);

    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTable[(v >> 18) & 0x3FU]);
        out.push_back(kTable[(v >> 12) & 0x3FU]);
        out.push_back(kTable[(v >> 6) & 0x3FU]);
        out.push_back(kTable[v & 0x3FU]);
        i += 3;
    }

    const size_t rem = len - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kTable[(v >> 18) & 0x3FU]);
        out.push_back(kTable[(v >> 12) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kTable[(v >> 18) & 0x3FU]);
        out.push_back(kTable[(v >> 12) & 0x3FU]);
        out.push_back(kTable[(v >> 6) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

std::string compute_websocket_accept(std::string_view sec_websocket_key) {
    constexpr std::string_view kGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    std::string combined;
    combined.reserve(sec_websocket_key.size() + kGuid.size());
    combined.append(trim_ascii(sec_websocket_key));
    combined.append(kGuid);
    const auto hash = sha1_digest(combined);
    return base64_encode(hash.data(), hash.size());
}

std::vector<uint8_t> ws_encode_frame(
    WsOpcode opcode,
    const uint8_t* payload,
    size_t len,
    bool mask,
    uint32_t mask_key
) {
    const size_t hdr_len = (len <= 125) ? 2 : ((len <= 65535) ? 4 : 10);
    const size_t mask_len = mask ? 4 : 0;
    std::vector<uint8_t> out(hdr_len + mask_len + len);
    size_t p = 0;

    out[p++] = static_cast<uint8_t>(0x80U | (static_cast<uint8_t>(opcode) & 0x0FU));

    const uint8_t mask_bit = mask ? 0x80U : 0x00U;
    if (len <= 125) {
        out[p++] = static_cast<uint8_t>(mask_bit | static_cast<uint8_t>(len));
    } else if (len <= 65535) {
        out[p++] = static_cast<uint8_t>(mask_bit | 126U);
        out[p++] = static_cast<uint8_t>((len >> 8) & 0xFFU);
        out[p++] = static_cast<uint8_t>(len & 0xFFU);
    } else {
        out[p++] = static_cast<uint8_t>(mask_bit | 127U);
        const uint64_t len64 = static_cast<uint64_t>(len);
        for (int i = 7; i >= 0; --i) {
            out[p++] = static_cast<uint8_t>((len64 >> (i * 8)) & 0xFFULL);
        }
    }

    if (mask) {
        const uint8_t mk[4] = {
            static_cast<uint8_t>((mask_key >> 24) & 0xFFU),
            static_cast<uint8_t>((mask_key >> 16) & 0xFFU),
            static_cast<uint8_t>((mask_key >> 8) & 0xFFU),
            static_cast<uint8_t>(mask_key & 0xFFU),
        };
        std::memcpy(out.data() + p, mk, 4);
        p += 4;
        for (size_t i = 0; i < len; ++i) {
            out[p + i] = static_cast<uint8_t>(payload[i] ^ mk[i & 3U]);
        }
    } else if (len > 0 && payload != nullptr) {
        std::memcpy(out.data() + p, payload, len);
    }

    return out;
}

WsDecodeStatus WsFrameDecoder::feed(
    std::vector<uint8_t>& in_buf,
    std::vector<WsFrame>& out_frames
) {
    size_t pos = 0;
    const size_t avail = in_buf.size();

    while (pos + 2 <= avail) {
        const uint8_t b0 = in_buf[pos];
        const uint8_t b1 = in_buf[pos + 1];

        const bool fin = (b0 & 0x80U) != 0U;
        const uint8_t rsv = b0 & 0x70U;
        const uint8_t raw_op = b0 & 0x0FU;
        const bool masked = (b1 & 0x80U) != 0U;
        uint64_t payload_len = b1 & 0x7FU;

        if (rsv != 0U) {
            return WsDecodeStatus::ProtocolError;
        }
        if (require_masked_ && !masked) {
            return WsDecodeStatus::ProtocolError;
        }

        size_t hdr_len = 2;
        if (payload_len == 126U) {
            if (pos + 4 > avail) {
                break;
            }
            payload_len = (static_cast<uint64_t>(in_buf[pos + 2]) << 8) |
                          static_cast<uint64_t>(in_buf[pos + 3]);
            hdr_len = 4;
        } else if (payload_len == 127U) {
            if (pos + 10 > avail) {
                break;
            }
            if ((in_buf[pos + 2] & 0x80U) != 0U) {
                return WsDecodeStatus::ProtocolError; // MSB must be 0 per RFC 6455
            }
            payload_len = 0;
            for (int i = 0; i < 8; ++i) {
                payload_len = (payload_len << 8) | static_cast<uint64_t>(in_buf[pos + 2 + static_cast<size_t>(i)]);
            }
            hdr_len = 10;
        }

        if (payload_len > max_message_bytes_) {
            return WsDecodeStatus::PayloadTooLarge;
        }

        const size_t mask_len = masked ? 4 : 0;
        const size_t total_frame_len = hdr_len + mask_len + static_cast<size_t>(payload_len);
        if (pos + total_frame_len > avail) {
            break; // Wait for more bytes
        }

        const uint8_t* mask_ptr = masked ? (in_buf.data() + pos + hdr_len) : nullptr;
        const uint8_t* payload_ptr = in_buf.data() + pos + hdr_len + mask_len;
        const size_t plen = static_cast<size_t>(payload_len);

        const bool is_control = (raw_op & 0x08U) != 0U;
        if (is_control) {
            if (!fin || plen > 125U) {
                return WsDecodeStatus::ProtocolError;
            }
            if (raw_op != 0x8U && raw_op != 0x9U && raw_op != 0xAU) {
                return WsDecodeStatus::ProtocolError;
            }
            WsFrame ctrl{};
            ctrl.opcode = static_cast<WsOpcode>(raw_op);
            ctrl.payload.resize(plen);
            for (size_t i = 0; i < plen; ++i) {
                ctrl.payload[i] = masked ? static_cast<uint8_t>(payload_ptr[i] ^ mask_ptr[i & 3U]) : payload_ptr[i];
            }
            out_frames.push_back(std::move(ctrl));
        } else {
            if (raw_op == 0x0U) {
                if (!in_fragment_) {
                    return WsDecodeStatus::ProtocolError;
                }
            } else if (raw_op == 0x1U || raw_op == 0x2U) {
                if (in_fragment_) {
                    return WsDecodeStatus::ProtocolError;
                }
                frag_opcode_ = static_cast<WsOpcode>(raw_op);
                frag_payload_.clear();
                in_fragment_ = true;
            } else {
                return WsDecodeStatus::ProtocolError;
            }

            if (frag_payload_.size() + plen > max_message_bytes_) {
                return WsDecodeStatus::PayloadTooLarge;
            }
            const size_t prev_sz = frag_payload_.size();
            frag_payload_.resize(prev_sz + plen);
            for (size_t i = 0; i < plen; ++i) {
                frag_payload_[prev_sz + i] =
                    masked ? static_cast<uint8_t>(payload_ptr[i] ^ mask_ptr[i & 3U]) : payload_ptr[i];
            }

            if (fin) {
                WsFrame msg{};
                msg.opcode = frag_opcode_;
                msg.payload = std::move(frag_payload_);
                frag_payload_.clear();
                in_fragment_ = false;
                out_frames.push_back(std::move(msg));
            }
        }

        pos += total_frame_len;
    }

    if (pos > 0) {
        in_buf.erase(in_buf.begin(), in_buf.begin() + static_cast<std::ptrdiff_t>(pos));
    }
    return WsDecodeStatus::Ok;
}

std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

bool header_contains_token(std::string_view header_val, std::string_view lower_token) {
    size_t i = 0;
    while (i < header_val.size()) {
        size_t comma = header_val.find(',', i);
        if (comma == std::string_view::npos) {
            comma = header_val.size();
        }
        const std::string tok = ascii_lower(trim_ascii(header_val.substr(i, comma - i)));
        if (tok == lower_token) {
            return true;
        }
        i = comma + 1;
    }
    return false;
}

HttpParseStatus parse_http_request(
    const uint8_t* data,
    size_t len,
    HttpRequest& out,
    size_t& consumed_out,
    size_t max_header_bytes,
    size_t max_body_bytes
) {
    consumed_out = 0;
    const std::string_view view(reinterpret_cast<const char*>(data), len);
    const size_t header_end = view.find("\r\n\r\n");
    if (header_end == std::string_view::npos) {
        if (len > max_header_bytes) {
            return HttpParseStatus::Error;
        }
        return HttpParseStatus::Incomplete;
    }
    if (header_end > max_header_bytes) {
        return HttpParseStatus::Error;
    }

    const size_t first_crlf = view.find("\r\n");
    if (first_crlf == std::string_view::npos || first_crlf == 0) {
        return HttpParseStatus::Error;
    }

    const std::string_view req_line = view.substr(0, first_crlf);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) {
        return HttpParseStatus::Error;
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) {
        return HttpParseStatus::Error;
    }

    HttpRequest req{};
    req.method = std::string(req_line.substr(0, sp1));
    req.raw_target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    const std::string_view version = req_line.substr(sp2 + 1);
    if (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return HttpParseStatus::Error;
    }

    const size_t qpos = req.raw_target.find('?');
    if (qpos == std::string::npos) {
        req.path = req.raw_target;
    } else {
        req.path = req.raw_target.substr(0, qpos);
        req.query = req.raw_target.substr(qpos + 1);
    }

    size_t line_start = first_crlf + 2;
    while (line_start < header_end) {
        size_t line_end = view.find("\r\n", line_start);
        if (line_end == std::string_view::npos || line_end > header_end) {
            line_end = header_end;
        }
        const std::string_view line = view.substr(line_start, line_end - line_start);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            return HttpParseStatus::Error;
        }
        const std::string name = ascii_lower(trim_ascii(line.substr(0, colon)));
        const std::string val = std::string(trim_ascii(line.substr(colon + 1)));
        auto existing = req.headers.find(name);
        if (existing == req.headers.end()) {
            req.headers.emplace(name, val);
        } else if (name == "content-length") {
            if (existing->second != val) {
                return HttpParseStatus::Error;
            }
        } else {
            existing->second += ", ";
            existing->second += val;
        }
        line_start = line_end + 2;
    }

    if (const auto te = req.headers.find("transfer-encoding"); te != req.headers.end()) {
        if (!te->second.empty() && ascii_lower(te->second) != "identity") {
            return HttpParseStatus::Error;
        }
    }

    size_t content_length = 0;
    if (const auto it = req.headers.find("content-length"); it != req.headers.end()) {
        if (it->second.empty() || it->second[0] < '0' || it->second[0] > '9') {
            return HttpParseStatus::Error;
        }
        char* end = nullptr;
        errno = 0;
        const unsigned long long v = std::strtoull(it->second.c_str(), &end, 10);
        if (end == nullptr || *end != '\0') {
            return HttpParseStatus::Error;
        }
        if (errno == ERANGE || v > max_body_bytes) {
            return HttpParseStatus::PayloadTooLarge;
        }
        content_length = static_cast<size_t>(v);
    }

    const size_t body_offset = header_end + 4;
    if (len < body_offset + content_length) {
        return HttpParseStatus::Incomplete;
    }

    if (content_length > 0) {
        req.body.assign(data + body_offset, data + body_offset + content_length);
    }

    out = std::move(req);
    consumed_out = body_offset + content_length;
    return HttpParseStatus::Complete;
}

std::unordered_map<std::string, std::string> parse_query_params(std::string_view query) {
    std::unordered_map<std::string, std::string> params;
    size_t i = 0;
    while (i < query.size()) {
        size_t amp = query.find('&', i);
        if (amp == std::string_view::npos) {
            amp = query.size();
        }
        const std::string_view pair = query.substr(i, amp - i);
        if (!pair.empty()) {
            const size_t eq = pair.find('=');
            if (eq == std::string_view::npos) {
                params[url_decode(pair)] = "";
            } else {
                params[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
            }
        }
        i = amp + 1;
    }
    return params;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20U) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0FU]);
                    out.push_back(kHex[c & 0x0FU]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool parse_flat_json_object(
    std::string_view text,
    std::unordered_map<std::string, JsonValue>& out
) {
    out.clear();
    size_t p = 0;
    const size_t n = text.size();

    auto skip_ws = [&]() {
        while (p < n && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) {
            ++p;
        }
    };

    auto parse_string = [&](std::string& dst) -> bool {
        if (p >= n || text[p] != '"') {
            return false;
        }
        ++p;
        dst.clear();
        while (p < n) {
            const char c = text[p++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (p >= n) return false;
                const char esc = text[p++];
                switch (esc) {
                    case '"': dst.push_back('"'); break;
                    case '\\': dst.push_back('\\'); break;
                    case '/': dst.push_back('/'); break;
                    case 'b': dst.push_back('\b'); break;
                    case 'f': dst.push_back('\f'); break;
                    case 'n': dst.push_back('\n'); break;
                    case 'r': dst.push_back('\r'); break;
                    case 't': dst.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > n) return false;
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const int hv = hex_val(text[p++]);
                            if (hv < 0) return false;
                            cp = (cp << 4) | static_cast<uint32_t>(hv);
                        }
                        if (cp < 0x80U) {
                            dst.push_back(static_cast<char>(cp));
                        } else {
                            dst.push_back('?');
                        }
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                dst.push_back(c);
            }
        }
        return false;
    };

    skip_ws();
    if (p >= n || text[p] != '{') {
        return false;
    }
    ++p;
    skip_ws();
    if (p < n && text[p] == '}') {
        ++p;
        skip_ws();
        return p == n;
    }

    while (p < n) {
        skip_ws();
        std::string key;
        if (!parse_string(key)) {
            return false;
        }
        skip_ws();
        if (p >= n || text[p] != ':') {
            return false;
        }
        ++p;
        skip_ws();
        if (p >= n) {
            return false;
        }

        JsonValue val{};
        if (text[p] == '"') {
            val.type = JsonValue::Type::String;
            if (!parse_string(val.str_val)) {
                return false;
            }
        } else if (text.substr(p, 4) == "true") {
            val.type = JsonValue::Type::Bool;
            val.bool_val = true;
            p += 4;
        } else if (text.substr(p, 5) == "false") {
            val.type = JsonValue::Type::Bool;
            val.bool_val = false;
            p += 5;
        } else if (text.substr(p, 4) == "null") {
            val.type = JsonValue::Type::Null;
            p += 4;
        } else if (text[p] == '-' || (text[p] >= '0' && text[p] <= '9')) {
            const size_t num_start = p;
            while (p < n && (text[p] == '-' || text[p] == '+' || text[p] == '.' ||
                             text[p] == 'e' || text[p] == 'E' ||
                             (text[p] >= '0' && text[p] <= '9'))) {
                ++p;
            }
            const std::string num_str(text.substr(num_start, p - num_start));
            char* end = nullptr;
            const double d = std::strtod(num_str.c_str(), &end);
            if (end == nullptr || *end != '\0' || !std::isfinite(d)) {
                return false;
            }
            val.type = JsonValue::Type::Number;
            val.num_val = d;
        } else {
            return false;
        }

        out[std::move(key)] = std::move(val);
        skip_ws();
        if (p < n && text[p] == ',') {
            ++p;
            continue;
        }
        if (p < n && text[p] == '}') {
            ++p;
            skip_ws();
            return p == n;
        }
        return false;
    }
    return false;
}

const char* guess_mime_type(std::string_view path) noexcept {
    const auto ends_with = [](std::string_view s, std::string_view suffix) noexcept {
        return s.size() >= suffix.size() &&
               s.substr(s.size() - suffix.size()) == suffix;
    };
    if (ends_with(path, ".html") || ends_with(path, ".htm")) return "text/html; charset=utf-8";
    if (ends_with(path, ".js") || ends_with(path, ".mjs")) return "application/javascript; charset=utf-8";
    if (ends_with(path, ".css")) return "text/css; charset=utf-8";
    if (ends_with(path, ".json")) return "application/json; charset=utf-8";
    if (ends_with(path, ".svg")) return "image/svg+xml";
    if (ends_with(path, ".png")) return "image/png";
    if (ends_with(path, ".ico")) return "image/x-icon";
    if (ends_with(path, ".wasm")) return "application/wasm";
    return "application/octet-stream";
}

} // namespace cc
