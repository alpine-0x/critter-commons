#include "test_framework.hpp"

#include "cc/embedded_assets.hpp"
#include "cc/net_utils.hpp"
#include "cc/protocol.hpp"
#include "cc/simulation.hpp"

#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string to_hex(const std::array<uint8_t, 20>& d) {
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (uint8_t b : d) {
        os << std::setw(2) << static_cast<unsigned int>(b);
    }
    return os.str();
}

uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8)
    );
}

uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

float read_f32(const uint8_t* p) {
    const uint32_t bits = read_le32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint64_t read_le64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

void test_sha1_base64_and_ws_accept() {
    // Standard FIPS 180-4 / RFC 3174 SHA-1 test vectors
    CC_CHECK_EQ(to_hex(cc::sha1_digest("")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    CC_CHECK_EQ(to_hex(cc::sha1_digest("abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
    CC_CHECK_EQ(
        to_hex(cc::sha1_digest("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
    );

    // RFC 4648 Base64 vectors
    CC_CHECK_EQ(cc::base64_encode(reinterpret_cast<const uint8_t*>(""), 0), "");
    CC_CHECK_EQ(cc::base64_encode(reinterpret_cast<const uint8_t*>("f"), 1), "Zg==");
    CC_CHECK_EQ(cc::base64_encode(reinterpret_cast<const uint8_t*>("fo"), 2), "Zm8=");
    CC_CHECK_EQ(cc::base64_encode(reinterpret_cast<const uint8_t*>("foo"), 3), "Zm9v");
    CC_CHECK_EQ(cc::base64_encode(reinterpret_cast<const uint8_t*>("foobar"), 6), "Zm9vYmFy");

    // RFC 6455 Section 4.2.2 canonical handshake example
    CC_CHECK_EQ(cc::compute_websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    CC_CHECK_EQ(cc::compute_websocket_accept("  dGhlIHNhbXBsZSBub25jZQ==  "), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
}

void test_ws_frame_codec_and_edge_cases() {
    // Small, medium (16-bit len), and large (64-bit len > 65535) masked frames
    const std::vector<size_t> sizes = {0, 1, 125, 126, 300, 70000};
    cc::WsFrameDecoder dec(1024U * 1024U, true);
    for (size_t sz : sizes) {
        std::vector<uint8_t> payload(sz);
        for (size_t i = 0; i < sz; ++i) {
            payload[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
        }
        auto wire = cc::ws_encode_frame(cc::WsOpcode::Binary, payload.data(), payload.size(), true, 0xCAFEBABEU);
        // Feed in two partial chunks to verify incremental buffering
        const size_t split = wire.size() / 2;
        std::vector<uint8_t> buf(wire.begin(), wire.begin() + static_cast<std::ptrdiff_t>(split));
        std::vector<cc::WsFrame> out;
        CC_CHECK(dec.feed(buf, out) == cc::WsDecodeStatus::Ok);
        if (split < wire.size()) {
            CC_CHECK_EQ(out.size(), 0U);
        }
        buf.insert(buf.end(), wire.begin() + static_cast<std::ptrdiff_t>(split), wire.end());
        CC_CHECK(dec.feed(buf, out) == cc::WsDecodeStatus::Ok);
        CC_CHECK_EQ(buf.size(), 0U);
        CC_CHECK_EQ(out.size(), 1U);
        CC_CHECK(out[0].opcode == cc::WsOpcode::Binary);
        CC_CHECK(out[0].payload == payload);
    }

    // Fragmented message with interleaved Ping control frame
    {
        std::vector<uint8_t> buf;
        // Fragment 1: FIN=0, opcode=Text, masked, "Hello "
        const uint8_t mk[4] = {0x11, 0x22, 0x33, 0x44};
        const std::string p1 = "Hello ";
        buf.push_back(0x01); // FIN=0, Text
        buf.push_back(static_cast<uint8_t>(0x80U | p1.size()));
        buf.insert(buf.end(), mk, mk + 4);
        for (size_t i = 0; i < p1.size(); ++i) buf.push_back(static_cast<uint8_t>(p1[i] ^ mk[i & 3U]));

        // Interleaved Ping: FIN=1, opcode=Ping, masked, "hi"
        auto ping = cc::ws_encode_frame(cc::WsOpcode::Ping, reinterpret_cast<const uint8_t*>("hi"), 2, true, 0x01020304U);
        buf.insert(buf.end(), ping.begin(), ping.end());

        // Fragment 2: FIN=1, opcode=Continuation, masked, "World"
        const std::string p2 = "World";
        buf.push_back(0x80); // FIN=1, Cont
        buf.push_back(static_cast<uint8_t>(0x80U | p2.size()));
        buf.insert(buf.end(), mk, mk + 4);
        for (size_t i = 0; i < p2.size(); ++i) buf.push_back(static_cast<uint8_t>(p2[i] ^ mk[i & 3U]));

        std::vector<cc::WsFrame> out;
        CC_CHECK(dec.feed(buf, out) == cc::WsDecodeStatus::Ok);
        CC_CHECK_EQ(out.size(), 2U);
        CC_CHECK(out[0].opcode == cc::WsOpcode::Ping);
        CC_CHECK_EQ(std::string(out[0].payload.begin(), out[0].payload.end()), "hi");
        CC_CHECK(out[1].opcode == cc::WsOpcode::Text);
        CC_CHECK_EQ(std::string(out[1].payload.begin(), out[1].payload.end()), "Hello World");
    }

    // Unmasked client frame rejected when require_masked=true
    {
        auto unmasked = cc::ws_encode_text("bad", false);
        std::vector<cc::WsFrame> out;
        CC_CHECK(dec.feed(unmasked, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // Oversized frame rejected
    {
        cc::WsFrameDecoder small_dec(64, true);
        std::vector<uint8_t> big(128, 0x55);
        auto wire = cc::ws_encode_frame(cc::WsOpcode::Binary, big.data(), big.size(), true);
        std::vector<cc::WsFrame> out;
        CC_CHECK(small_dec.feed(wire, out) == cc::WsDecodeStatus::PayloadTooLarge);
    }

    // RSV bits != 0 rejected
    for (uint8_t rsv_bit : {uint8_t{0x40U}, uint8_t{0x20U}, uint8_t{0x10U}}) {
        cc::WsFrameDecoder err_dec(1024U, true);
        auto wire = cc::ws_encode_text("hi", true);
        wire[0] = static_cast<uint8_t>(wire[0] | rsv_bit);
        std::vector<cc::WsFrame> out;
        CC_CHECK(err_dec.feed(wire, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // Fragmented control frame (FIN=0, Ping) rejected
    {
        cc::WsFrameDecoder err_dec(1024U, true);
        auto wire = cc::ws_encode_frame(cc::WsOpcode::Ping, reinterpret_cast<const uint8_t*>("p"), 1, true);
        wire[0] = static_cast<uint8_t>(wire[0] & 0x7FU); // clear FIN
        std::vector<cc::WsFrame> out;
        CC_CHECK(err_dec.feed(wire, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // Control frame with payload length > 125 rejected
    {
        cc::WsFrameDecoder err_dec(1024U, true);
        std::vector<uint8_t> big_ping(126, 0x41);
        auto wire = cc::ws_encode_frame(cc::WsOpcode::Ping, big_ping.data(), big_ping.size(), true);
        std::vector<cc::WsFrame> out;
        CC_CHECK(err_dec.feed(wire, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // Unknown opcodes (0x3 non-control, 0xB control) rejected
    for (uint8_t bad_op : {uint8_t{0x3U}, uint8_t{0xBU}}) {
        cc::WsFrameDecoder err_dec(1024U, true);
        auto wire = cc::ws_encode_text("x", true);
        wire[0] = static_cast<uint8_t>(0x80U | bad_op);
        std::vector<cc::WsFrame> out;
        CC_CHECK(err_dec.feed(wire, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // Unexpected Continuation frame when not in a fragmented message rejected
    {
        cc::WsFrameDecoder err_dec(1024U, true);
        auto wire = cc::ws_encode_frame(cc::WsOpcode::Continuation, reinterpret_cast<const uint8_t*>("c"), 1, true);
        std::vector<cc::WsFrame> out;
        CC_CHECK(err_dec.feed(wire, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // New data frame mid-fragment rejected (FIN=0 Text followed by FIN=1 Binary/Text)
    for (cc::WsOpcode next_op : {cc::WsOpcode::Text, cc::WsOpcode::Binary}) {
        cc::WsFrameDecoder err_dec(1024U, true);
        auto frag1 = cc::ws_encode_frame(cc::WsOpcode::Text, reinterpret_cast<const uint8_t*>("part1"), 5, true);
        frag1[0] = static_cast<uint8_t>(frag1[0] & 0x7FU); // FIN=0
        std::vector<cc::WsFrame> out;
        CC_CHECK(err_dec.feed(frag1, out) == cc::WsDecodeStatus::Ok);
        CC_CHECK_EQ(out.size(), 0U);
        auto mid = cc::ws_encode_frame(next_op, reinterpret_cast<const uint8_t*>("part2"), 5, true);
        CC_CHECK(err_dec.feed(mid, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // 64-bit extended payload length with MSB=1 rejected per RFC 6455
    {
        cc::WsFrameDecoder err_dec(1024U * 1024U, true);
        std::vector<uint8_t> wire = {
            0x82U,                   // FIN=1, Binary
            0xFFU,                   // MASK=1, len=127
            0x80U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x01U, // 64-bit len with MSB=1
            0x01U, 0x02U, 0x03U, 0x04U, // mask key
            0xAAU
        };
        std::vector<cc::WsFrame> out;
        CC_CHECK(err_dec.feed(wire, out) == cc::WsDecodeStatus::ProtocolError);
    }

    // reset() discards partial fragment state so a fresh complete message succeeds cleanly
    {
        cc::WsFrameDecoder rdec(1024U, true);
        auto frag1 = cc::ws_encode_frame(cc::WsOpcode::Text, reinterpret_cast<const uint8_t*>("stale"), 5, true);
        frag1[0] = static_cast<uint8_t>(frag1[0] & 0x7FU); // FIN=0
        std::vector<cc::WsFrame> out;
        CC_CHECK(rdec.feed(frag1, out) == cc::WsDecodeStatus::Ok);
        CC_CHECK_EQ(out.size(), 0U);
        rdec.reset();
        auto fresh = cc::ws_encode_text("fresh", true);
        CC_CHECK(rdec.feed(fresh, out) == cc::WsDecodeStatus::Ok);
        CC_CHECK_EQ(out.size(), 1U);
        CC_CHECK(out[0].opcode == cc::WsOpcode::Text);
        CC_CHECK_EQ(std::string(out[0].payload.begin(), out[0].payload.end()), "fresh");
    }

    // require_masked=false accepts both unmasked and masked frames
    {
        cc::WsFrameDecoder udec(1024U, false);
        auto unmasked = cc::ws_encode_text("server_msg", false);
        auto masked = cc::ws_encode_text("client_msg", true);
        std::vector<uint8_t> stream = unmasked;
        stream.insert(stream.end(), masked.begin(), masked.end());
        std::vector<cc::WsFrame> out;
        CC_CHECK(udec.feed(stream, out) == cc::WsDecodeStatus::Ok);
        CC_CHECK_EQ(stream.size(), 0U);
        CC_CHECK_EQ(out.size(), 2U);
        CC_CHECK_EQ(std::string(out[0].payload.begin(), out[0].payload.end()), "server_msg");
        CC_CHECK_EQ(std::string(out[1].payload.begin(), out[1].payload.end()), "client_msg");
    }
}

void test_http_and_json_parsers() {
    const std::string raw =
        "POST /api/genome/import?x=12.5&y=99.25 HTTP/1.1\r\n"
        "Host: localhost:8080\r\n"
        "Content-Length: 4\r\n"
        "Content-Type: application/octet-stream\r\n\r\n"
        "ABCD";

    cc::HttpRequest req{};
    size_t consumed = 0;
    // Partial header => Incomplete
    CC_CHECK(cc::parse_http_request(reinterpret_cast<const uint8_t*>(raw.data()), 15, req, consumed) == cc::HttpParseStatus::Incomplete);
    // Partial body => Incomplete
    CC_CHECK(cc::parse_http_request(reinterpret_cast<const uint8_t*>(raw.data()), raw.size() - 2, req, consumed) == cc::HttpParseStatus::Incomplete);
    // Full => Complete
    CC_CHECK(cc::parse_http_request(reinterpret_cast<const uint8_t*>(raw.data()), raw.size(), req, consumed) == cc::HttpParseStatus::Complete);
    CC_CHECK_EQ(consumed, raw.size());
    CC_CHECK_EQ(req.method, "POST");
    CC_CHECK_EQ(req.path, "/api/genome/import");
    CC_CHECK_EQ(req.header("host"), "localhost:8080");
    CC_CHECK_EQ(req.body.size(), 4U);

    const auto q = cc::parse_query_params(req.query);
    CC_CHECK_EQ(q.at("x"), "12.5");
    CC_CHECK_EQ(q.at("y"), "99.25");

    // Duplicate headers merged (RFC 9110), conflicting Content-Length & chunked TE rejected
    {
        const std::string dup_hdr =
            "GET /ws HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Connection: keep-alive\r\n"
            "Connection: Upgrade\r\n\r\n";
        cc::HttpRequest r2{};
        size_t c2 = 0;
        CC_CHECK(cc::parse_http_request(reinterpret_cast<const uint8_t*>(dup_hdr.data()), dup_hdr.size(), r2, c2) == cc::HttpParseStatus::Complete);
        CC_CHECK(cc::header_contains_token(r2.header("connection"), "upgrade"));
        CC_CHECK(cc::header_contains_token(r2.header("connection"), "keep-alive"));

        const std::string bad_cl =
            "POST /api/world/upload HTTP/1.1\r\n"
            "Content-Length: 4\r\n"
            "Content-Length: 8\r\n\r\nABCD";
        CC_CHECK(cc::parse_http_request(reinterpret_cast<const uint8_t*>(bad_cl.data()), bad_cl.size(), r2, c2) == cc::HttpParseStatus::Error);

        const std::string huge_cl =
            "POST /api/world/upload HTTP/1.1\r\n"
            "Content-Length: 99999999999999999999999999999\r\n\r\n";
        CC_CHECK(cc::parse_http_request(reinterpret_cast<const uint8_t*>(huge_cl.data()), huge_cl.size(), r2, c2) == cc::HttpParseStatus::PayloadTooLarge);

        const std::string chunked =
            "POST /api/world/upload HTTP/1.1\r\n"
            "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        CC_CHECK(cc::parse_http_request(reinterpret_cast<const uint8_t*>(chunked.data()), chunked.size(), r2, c2) == cc::HttpParseStatus::Error);
    }

    // Flat JSON parser valid & malformed edge cases
    std::unordered_map<std::string, cc::JsonValue> obj;
    CC_CHECK(cc::parse_flat_json_object("{\"cmd\":\"brush\",\"x\":12.5,\"paused\":true,\"n\":null}", obj));
    CC_CHECK_EQ(obj["cmd"].str_val, "brush");
    CC_CHECK_NEAR(obj["x"].num_val, 12.5, 1e-6);
    CC_CHECK_EQ(obj["paused"].bool_val, true);
    CC_CHECK(obj["n"].type == cc::JsonValue::Type::Null);

    CC_CHECK(cc::parse_flat_json_object("{}", obj));
    CC_CHECK_EQ(obj.size(), 0U);
    CC_CHECK(!cc::parse_flat_json_object("", obj));
    CC_CHECK(!cc::parse_flat_json_object("{\"a\":}", obj));
    CC_CHECK(!cc::parse_flat_json_object("[1,2,3]", obj));
    CC_CHECK(!cc::parse_flat_json_object("{\"a\":1} trailing", obj));
}

void test_embedded_assets_present() {
    const auto* idx = cc::find_embedded_asset("/");
    CC_CHECK(idx != nullptr);
    CC_CHECK(idx->size > 200U);
    CC_CHECK(std::string(idx->mime_type).find("text/html") != std::string::npos);

    for (const char* path : {
             "/index.html", "/styles.css",
             "/js/math3d.js", "/js/meshes3d.js", "/js/wasm_bridge.js",
             "/js/app.js", "/js/protocol.js", "/js/renderer.js", "/js/inspector.js", "/js/charts.js"
         }) {
        const auto* a = cc::find_embedded_asset(path);
        CC_CHECK(a != nullptr);
        CC_CHECK(a->size > 100U);
    }
    const auto* wasm_a = cc::find_embedded_asset("/wasm/client_core.wasm");
    CC_CHECK(wasm_a != nullptr);
    CC_CHECK(wasm_a->size >= 8U);
    CC_CHECK(std::string(wasm_a->mime_type) == "application/wasm");
    CC_CHECK(cc::find_embedded_asset("/does-not-exist.xyz") == nullptr);
}

void test_binary_delta_protocol_and_trophic_stats() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 60;
    cfg.max_entities = 256;
    cfg.initial_micro_fauna = 48;
    cfg.num_threads = 2;
    cfg.seed = 12345;
    cfg.map_preset = cc::MapPreset::VolcanicAtoll;
    cfg.start_origin = cc::StartOrigin::MultiHabitat;
    cfg.sea_level = 0.44f;
    cfg.terrain_height_scale = 180.0f;

    cc::Simulation sim(cfg);
    const auto st = sim.compute_stats();
    const uint32_t trophic_sum = st.trophic_autotrophs + st.trophic_herbivores + st.trophic_omnivores +
                                 st.trophic_carnivores + st.trophic_parasites + st.trophic_scavengers;
    CC_CHECK_EQ(trophic_sum, st.alive_entities);

    // World init v4 payload exact size & header check (104 + 7 * n)
    const size_t n_cells = 32U * 32U;
    const auto init = cc::encode_world_init(sim, 3);
    CC_CHECK_EQ(init.size(), 104U + n_cells * 7U);
    CC_CHECK_EQ(init[0], static_cast<uint8_t>(cc::WireMsgType::WorldInit));
    CC_CHECK_EQ(init[1], cc::kWireProtocolVersion);
    CC_CHECK_EQ(cc::kWireProtocolVersion, 4U);
    CC_CHECK((init[3] & 4U) != 0U); // enable_social flag bit set
    CC_CHECK_EQ(read_le32(init.data() + 4), 3U);
    CC_CHECK_NEAR(read_f32(init.data() + 32), 0.44f, 1e-5f);
    CC_CHECK_NEAR(read_f32(init.data() + 36), 180.0f, 1e-4f);
    CC_CHECK_EQ(init[40], static_cast<uint8_t>(cc::MapPreset::VolcanicAtoll));
    CC_CHECK_EQ(init[41], static_cast<uint8_t>(cc::StartOrigin::MultiHabitat));
    CC_CHECK_EQ(init[42], static_cast<uint8_t>(cfg.biome_target));
    CC_CHECK_EQ(init[43], static_cast<uint8_t>(static_cast<uint8_t>(cfg.weather_mode) | (cfg.enable_weather ? 0x80U : 0U)));
    CC_CHECK_NEAR(read_f32(init.data() + 100), cfg.weather_intensity, 1e-5f);

    // Verify uint16 heightfield accuracy against FieldGrid::elevation()
    const float h_decoded_0 = (static_cast<float>(read_le16(init.data() + 104)) / 65535.0f) * 180.0f;
    CC_CHECK_NEAR(h_decoded_0, sim.fields().elevation()[0], 0.02f);

    // Field snapshot v4 exact size check (20 + 2*n + 4 + 7*n on <=256x256 grid)
    const uint8_t mask = static_cast<uint8_t>(cc::kFieldLayerPlant | cc::kFieldLayerNutrient | cc::kFieldLayerTerrain);
    const auto fsnap = cc::encode_field_snapshot(sim, mask);
    CC_CHECK_EQ(fsnap.size(), 20U + n_cells * 2U + 4U + n_cells * 7U);
    CC_CHECK_EQ(fsnap[1], cc::kWireProtocolVersion);
    CC_CHECK_EQ(fsnap[3], 1U); // stride == 1 on 32x32

    // Keyframe followed by no-change delta, then movement/death/spawn delta
    cc::DeltaEncoderState enc;
    const auto snap0 = cc::capture_frame_snapshot(sim, 3, false, false, 10, 60.0f, false);
    const auto kf = enc.encode_delta(snap0);
    CC_CHECK_EQ(kf[0], static_cast<uint8_t>(cc::WireMsgType::FrameDelta));
    CC_CHECK_EQ(kf[1], cc::kWireProtocolVersion);
    CC_CHECK((kf[2] & cc::kFrameFlagKeyframe) != 0U); // is_keyframe bit set

    // Validate v4 keyframe structural + slot-kinematic (40 B) + macro (8 B) + world-object layout parses cleanly to exact byte length
    {
        size_t off = cc::kWireFrameDeltaHdrBytes;
        const uint32_t rem = read_le32(kf.data() + off); off += 4 + rem * 4U;
        CC_CHECK_EQ(rem, 0U);
        const uint32_t st_cnt = read_le32(kf.data() + off); off += 4;
        CC_CHECK_EQ(st_cnt, static_cast<uint32_t>(snap0.entities.size()));
        for (uint32_t i = 0; i < st_cnt; ++i) {
            const uint8_t seg_cnt = kf[off + 28];
            CC_CHECK(seg_cnt >= 1U && seg_cnt <= cc::kMaxBodySegments);
            off += cc::kWireStructEntHdrBytes + static_cast<size_t>(seg_cnt) * cc::kWireSegBytes;
        }
        const uint32_t kin_cnt = read_le32(kf.data() + off); off += 4;
        CC_CHECK_EQ(kin_cnt, static_cast<uint32_t>(snap0.entities.size()));
        off += static_cast<size_t>(kin_cnt) * cc::kWireNearKinBytes;
        const uint32_t macro_cnt = read_le32(kf.data() + off); off += 4;
        CC_CHECK_EQ(macro_cnt, 0U);
        off += static_cast<size_t>(macro_cnt) * cc::kWireMacroBytes;
        const uint32_t latch_cnt = read_le32(kf.data() + off); off += 4;
        off += static_cast<size_t>(latch_cnt) * 33U;
        const uint32_t sl_cnt = read_le32(kf.data() + off); off += 4;
        off += static_cast<size_t>(sl_cnt) * 33U;
        const uint32_t mf_cnt = read_le32(kf.data() + off); off += 4;
        CC_CHECK_EQ(mf_cnt, static_cast<uint32_t>(snap0.micro_fauna.size()));
        off += static_cast<size_t>(mf_cnt) * 8U;
        const uint32_t ef_cnt = read_le32(kf.data() + off); off += 4;
        CC_CHECK_EQ(ef_cnt, static_cast<uint32_t>(snap0.world_effects.size()));
        off += static_cast<size_t>(ef_cnt) * 36U;
        const uint32_t wo_cnt = read_le32(kf.data() + off); off += 4;
        CC_CHECK_EQ(wo_cnt, static_cast<uint32_t>(snap0.world_objects.size()));
        off += static_cast<size_t>(wo_cnt) * 32U;
        CC_CHECK_EQ(off, kf.size());
    }

    // Encoding identical snapshot again => 0 removed, 0 struct, 0 kin, 0 macro updates!
    const auto empty_delta = enc.encode_delta(snap0);
    CC_CHECK((empty_delta[2] & cc::kFrameFlagKeyframe) == 0U);
    CC_CHECK_EQ(read_le32(empty_delta.data() + cc::kWireFrameDeltaHdrBytes + 0U), 0U);  // removed_count
    CC_CHECK_EQ(read_le32(empty_delta.data() + cc::kWireFrameDeltaHdrBytes + 4U), 0U);  // struct_count
    CC_CHECK_EQ(read_le32(empty_delta.data() + cc::kWireFrameDeltaHdrBytes + 8U), 0U);  // kin_count
    CC_CHECK_EQ(read_le32(empty_delta.data() + cc::kWireFrameDeltaHdrBytes + 12U), 0U); // macro_count
    CC_CHECK(empty_delta.size() < kf.size() / 4U);

    // Kill one entity, step once, verify removed_count >= 1 with victim's slot
    const uint64_t victim_id = sim.entities().id[0];
    const uint32_t victim_slot = sim.entities().slot_at(0);
    CC_CHECK(sim.kill_entity_by_id(victim_id));
    sim.step();
    const auto snap1 = cc::capture_frame_snapshot(sim, 3, false, false, 10, 60.0f, false);
    const auto d1 = enc.encode_delta(snap1);
    const uint32_t rem_cnt = read_le32(d1.data() + cc::kWireFrameDeltaHdrBytes);
    CC_CHECK(rem_cnt >= 1U);
    bool found_victim = false;
    for (uint32_t i = 0; i < rem_cnt; ++i) {
        if (read_le32(d1.data() + cc::kWireFrameDeltaHdrBytes + 4U + i * 4U) == victim_slot) {
            found_victim = true;
        }
    }
    CC_CHECK(found_victim);

    // Verify dual-tier Camera-AOI split (Near-AOI 40-byte slot entities + 8-byte Section C_Macro impostors + selected override)
    {
        uint64_t far_id = 0ULL;
        for (const auto& se : snap1.entities) {
            const float dx = se.x - 32.0f;
            const float dy = se.y - 32.0f;
            if (dx * dx + dy * dy > 180.0f * 180.0f) {
                far_id = se.id;
                break;
            }
        }
        CC_CHECK(far_id != 0ULL);

        cc::ClientViewState view{};
        view.has_view = true;
        view.cam_x = 32.0f;
        view.cam_y = 32.0f;
        view.aoi_radius = 110.0f;
        view.selected_id = far_id;

        cc::DeltaEncoderState aoi_enc;
        const auto aoi_kf = aoi_enc.encode_delta(snap1, true, view);
        CC_CHECK((aoi_kf[2] & cc::kFrameFlagHasMacro) != 0U);

        size_t off = cc::kWireFrameDeltaHdrBytes;
        const uint32_t rem = read_le32(aoi_kf.data() + off); off += 4 + rem * 4U;
        const uint32_t st_cnt = read_le32(aoi_kf.data() + off); off += 4;
        bool saw_selected_in_near = false;
        for (uint32_t i = 0; i < st_cnt; ++i) {
            if (read_le64(aoi_kf.data() + off + 4) == far_id) {
                saw_selected_in_near = true;
            }
            const uint8_t seg_cnt = aoi_kf[off + 28];
            off += cc::kWireStructEntHdrBytes + static_cast<size_t>(seg_cnt) * cc::kWireSegBytes;
        }
        CC_CHECK(saw_selected_in_near);
        const uint32_t kin_cnt = read_le32(aoi_kf.data() + off); off += 4 + static_cast<size_t>(kin_cnt) * cc::kWireNearKinBytes;
        const uint32_t macro_cnt = read_le32(aoi_kf.data() + off); off += 4 + static_cast<size_t>(macro_cnt) * cc::kWireMacroBytes;
        CC_CHECK(macro_cnt > 0U);
        CC_CHECK_EQ(st_cnt + macro_cnt, static_cast<uint32_t>(snap1.entities.size()));
    }

    // Verify 512x512 dynamic overlay downsampling (512 -> 256, stride 2) + localized MSG_TERRAIN_PATCH (0x04)
    {
        cc::WorldConfig big_cfg{};
        big_cfg.world_width = 4096.0f;
        big_cfg.world_height = 4096.0f;
        big_cfg.grid_width = 512;
        big_cfg.grid_height = 512;
        big_cfg.erosion_droplets = 0;
        big_cfg.initial_entities = 0;
        big_cfg.max_entities = 16;
        big_cfg.enable_micro_fauna = false;
        big_cfg.num_threads = 2;
        cc::Simulation big_sim(big_cfg);

        const uint8_t dyn_mask = static_cast<uint8_t>(cc::kFieldLayerPlant | cc::kFieldLayerNutrient);
        const auto dyn_snap = cc::encode_field_snapshot(big_sim, dyn_mask);
        CC_CHECK_EQ(dyn_snap[0], static_cast<uint8_t>(cc::WireMsgType::FieldSnapshot));
        CC_CHECK_EQ(dyn_snap[3], 2U); // stride == 2
        CC_CHECK_EQ(read_le32(dyn_snap.data() + 4), 256U);
        CC_CHECK_EQ(read_le32(dyn_snap.data() + 8), 256U);
        CC_CHECK_EQ(dyn_snap.size(), 20U + 256U * 256U * 2U);

        CC_CHECK(big_sim.apply_terrain_sculpt_brush(1024.0f, 1024.0f, 48.0f, 20.0f) > 0U);
        cc::TerrainDirtyRect drect{};
        CC_CHECK(big_sim.fields_mut().consume_dirty_rect(drect));
        const auto patch = cc::encode_terrain_patch(big_sim, drect);
        CC_CHECK(patch.size() >= 24U);
        CC_CHECK_EQ(patch[0], static_cast<uint8_t>(cc::WireMsgType::TerrainPatch));
        CC_CHECK_EQ(patch[1], cc::kWireProtocolVersion);
        CC_CHECK_EQ(read_le32(patch.data() + 4), 512U);
        CC_CHECK_EQ(read_le32(patch.data() + 8), 512U);
        const uint16_t rw = read_le16(patch.data() + 16);
        const uint16_t rh = read_le16(patch.data() + 18);
        CC_CHECK(rw > 0U && rw < 32U);
        CC_CHECK_EQ(patch.size(), 24U + static_cast<size_t>(rw) * static_cast<size_t>(rh) * 7U);
    }

    // Inspector JSON v2 contains 3D segment tree, CPG specs, oxygen/hydration, aquatic_terrestrial, and 3D GP registers
    const uint64_t alive_id = sim.entities().id[0];
    const std::string insp = cc::encode_inspector_json(sim, alive_id);
    CC_CHECK(insp.find("\"found\":true") != std::string::npos);
    CC_CHECK(insp.find("\"oxygen\":") != std::string::npos);
    CC_CHECK(insp.find("\"hydration\":") != std::string::npos);
    CC_CHECK(insp.find("\"aquatic_terrestrial\":") != std::string::npos);
    CC_CHECK(insp.find("\"cpg_amp_pitch\":") != std::string::npos);
    CC_CHECK(insp.find("\"cpg_freq\":") != std::string::npos);
    CC_CHECK(insp.find("\"S_OXYGEN\"") != std::string::npos);
    CC_CHECK(insp.find("\"S_WATER_DEPTH\"") != std::string::npos);
    CC_CHECK(insp.find("\"O_GAIT_DRIVE\"") != std::string::npos);
    CC_CHECK(insp.find("\"O_PITCH_JUMP\"") != std::string::npos);
    CC_CHECK(insp.find("\"S_SOCIAL_ANG\"") != std::string::npos);
    CC_CHECK(insp.find("\"O_SOCIAL_COHESION\"") != std::string::npos);
    CC_CHECK(insp.find("\"social\":{") != std::string::npos);
    CC_CHECK(insp.find("\"sociability\":") != std::string::npos);
    CC_CHECK(insp.find("\"altitude\":") != std::string::npos);
    CC_CHECK(insp.find("\"wing_area\":") != std::string::npos);
    CC_CHECK(insp.find("\"S_ALTITUDE\"") != std::string::npos);
    CC_CHECK(insp.find("\"S_UPDRAFT\"") != std::string::npos);
    CC_CHECK(insp.find("\"S_MICRO_DIST\"") != std::string::npos);
    CC_CHECK(insp.find("\"brain\":{") != std::string::npos);
    CC_CHECK(insp.find("\"drives\":[") != std::string::npos);
    CC_CHECK(insp.find("\"synapses\":[") != std::string::npos);
    CC_CHECK(insp.find("\"acoustics\":{") != std::string::npos);
    CC_CHECK(insp.find("\"D_HUNGER\"") != std::string::npos);
    CC_CHECK(insp.find("\"S_THREAT_DIST\"") != std::string::npos);
    CC_CHECK(insp.find("\"S_SOUND_INTENSITY\"") != std::string::npos);

    const std::string anal = cc::encode_analytics_json(st, 60.0f, false, false, 10);
    CC_CHECK(anal.find("\"active_groups\":") != std::string::npos);
    CC_CHECK(anal.find("\"mean_sociability\":") != std::string::npos);
    CC_CHECK(anal.find("\"habitat_aerial\":") != std::string::npos);
    CC_CHECK(anal.find("\"micro_fauna\":") != std::string::npos);
    CC_CHECK(anal.find("\"micro_bio\":") != std::string::npos);

    // 3D ray picking & 3D point picking
    const auto& pool = sim.entities();
    const uint32_t target_idx = 0;
    const cc::Vec3 cpos{pool.x[target_idx], pool.y[target_idx], pool.z[target_idx]};
    const uint32_t picked_pt = sim.pick_entity_at_3d(cpos.x, cpos.y, cpos.z, 24.0f);
    CC_CHECK(picked_pt != cc::EntityHandle::kInvalidSlot);
    const cc::Vec3 ray_origin{cpos.x, cpos.y, cpos.z + 120.0f};
    const cc::Vec3 ray_down{0.0f, 0.0f, -1.0f};
    const uint32_t picked_ray = sim.pick_entity_ray(ray_origin, ray_down, 16.0f);
    CC_CHECK(picked_ray != cc::EntityHandle::kInvalidSlot);
    // Ray pointing away upward should NOT pick anything
    const cc::Vec3 ray_up{0.0f, 0.0f, 1.0f};
    CC_CHECK_EQ(sim.pick_entity_ray({cpos.x, cpos.y, cpos.z + 200.0f}, ray_up, 8.0f), cc::EntityHandle::kInvalidSlot);
}

void test_god_mode_brushes_and_climate() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 40;
    cfg.max_entities = 256;
    cfg.num_threads = 2;
    cfg.rock_threshold = 0.99f; // Start mostly open water
    cc::Simulation sim(cfg);

    const float base_nutr = sim.fields().sample_nutrient(256.0f, 256.0f);
    CC_CHECK(sim.fields_mut().apply_nutrient_brush(256.0f, 256.0f, 48.0f, 3.0f) > 0U);
    CC_CHECK(sim.fields().sample_nutrient(256.0f, 256.0f) > base_nutr + 1.0f);

    const float base_temp = sim.fields().sample_temperature(128.0f, 128.0f);
    CC_CHECK(sim.fields_mut().apply_temperature_brush(128.0f, 128.0f, 40.0f, 10.0f) > 0U);
    CC_CHECK(sim.fields().sample_temperature(128.0f, 128.0f) > base_temp + 4.0f);

    CC_CHECK(sim.fields_mut().apply_pheromone_brush(1, 200.0f, 200.0f, 40.0f, 5.0f) > 0U);
    CC_CHECK(sim.fields().sample_pheromone(1, 200.0f, 200.0f) > 1.0f);

    // Rock brush safety: painting rock on top of a living creature cleanly displaces it out of rock
    {
        const auto h_rock = sim.spawn_archetype_at(1, 256.0f, 256.0f, 77);
        CC_CHECK(h_rock.is_valid());
        const uint32_t d0 = sim.entities().resolve_dense(h_rock);
        CC_CHECK(d0 != cc::EntityHandle::kInvalidSlot);
        const uint64_t eid = sim.entities().id[d0];
        CC_CHECK(sim.apply_rock_brush(256.0f, 256.0f, 40.0f, true) > 0U);
        const uint32_t d1 = sim.find_dense_by_id(eid);
        CC_CHECK(d1 != cc::EntityHandle::kInvalidSlot);
        CC_CHECK(!sim.fields().is_rock_at(sim.entities().x[d1], sim.entities().y[d1]));
    }

    // Rock brush safety: painting giant rock over entire world preserves >= 1 passable cell
    (void)sim.apply_rock_brush(256.0f, 256.0f, 1000.0f, true);
    CC_CHECK(sim.fields().passable_cell_count() >= 1U);
    // Erasing rock restores passable cells
    CC_CHECK(sim.apply_rock_brush(256.0f, 256.0f, 128.0f, false) > 0U);
    CC_CHECK(sim.fields().passable_cell_count() > 10U);

    // Live climate update
    cc::LiveClimateUpdate upd{};
    upd.has_base_temperature = true;
    upd.base_temperature = 30.0f;
    upd.has_abiogenesis_floor = true;
    upd.abiogenesis_floor = 25;
    sim.apply_live_climate(upd);
    CC_CHECK_NEAR(sim.config().base_temperature, 30.0f, 1e-4f);
    CC_CHECK_EQ(sim.config().abiogenesis_floor, 25U);

    // Spawn archetype & mutate & cull fraction
    const auto h = sim.spawn_archetype_at(2, 256.0f, 256.0f, 99);
    CC_CHECK(h.is_valid());
    const uint32_t d = sim.entities().resolve_dense(h);
    CC_CHECK(d != cc::EntityHandle::kInvalidSlot);
    const uint64_t sid = sim.entities().id[d];
    CC_CHECK(sim.mutate_entity_by_id(sid, 2.0f, 7));

    const uint32_t before = sim.entities().count();
    const uint32_t culled = sim.cull_fraction(0.5f, 1);
    CC_CHECK(culled > 0U);
    CC_CHECK_EQ(sim.entities().count(), before - culled);

    // Simulation still steps cleanly after all God-mode edits
    sim.step_n(5);
    CC_CHECK_EQ(sim.tick(), 5ULL);
}

void test_milestone_b_wire_effects_patterns_and_actuators() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 0;
    cfg.max_entities = 32;
    cfg.initial_micro_fauna = 0;
    cfg.enable_ecology = false;
    cfg.sea_level = 0.0f;
    cfg.terrain_height_scale = 2.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 2.0f;
    cfg.num_threads = 1;

    cc::Simulation sim(cfg);
    cc::EntitySpawnDesc d{};
    d.x = 200.0f;
    d.y = 200.0f;
    d.z = 5.0f;
    d.use_blueprint = true;
    d.blueprint = cc::make_abyssal_serpent_blueprint();
    d.traits = cc::make_abyssal_serpent_traits();
    d.traits.pattern_type = static_cast<uint8_t>(cc::SkinPatternType::BiolumBands);
    d.traits.pattern_scale = 0.75f;
    d.traits.pattern_contrast = 0.85f;
    d.initial_energy_ratio = 0.9f;
    d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    const auto h = sim.spawn_entity(d);
    const uint32_t idx = sim.entities().resolve_dense(h);
    auto& pool = sim.entities_mut();
    pool.actuators[idx].ingest = 0.80f;
    pool.actuators[idx].display = 0.90f;
    pool.actuators[idx].shock = 0.95f;
    pool.stun_ticks[idx] = 0U;
    pool.web_ticks[idx] = 25U;

    sim.step(); // Triggers Electrogen pulse -> WorldEffectPool gets ElectricPulse!
    CC_CHECK(sim.world_effects().count() >= 1U);

    const auto snap = cc::capture_frame_snapshot(sim, 1, false, false, 10, 60.0f, false);
    CC_CHECK_EQ(snap.entities.size(), 1U);
    CC_CHECK_EQ(snap.entities[0].pattern_byte, cc::pack_skin_pattern_byte(pool.traits[idx]));
    CC_CHECK(snap.entities[0].ingest_u8 >= 200U);
    CC_CHECK(snap.entities[0].display_u8 >= 220U);
    CC_CHECK((snap.entities[0].effect_flags & 2U) != 0U); // webbed bit
    CC_CHECK(snap.world_effects.size() >= 1U);

    cc::DeltaEncoderState enc;
    const auto pkt = enc.encode_delta(snap, true);

    // Parse full v4 FrameDelta through Section H and verify exact byte parity
    size_t off = cc::kWireFrameDeltaHdrBytes;
    const uint32_t rem = read_le32(pkt.data() + off); off += 4 + rem * 4U;
    const uint32_t st_cnt = read_le32(pkt.data() + off); off += 4;
    CC_CHECK_EQ(st_cnt, 1U);
    const uint8_t seg_cnt = pkt[off + 28];
    const uint8_t wire_pat = pkt[off + 30];
    CC_CHECK_EQ(wire_pat, snap.entities[0].pattern_byte);
    off += cc::kWireStructEntHdrBytes + static_cast<size_t>(seg_cnt) * cc::kWireSegBytes;

    const uint32_t kin_cnt = read_le32(pkt.data() + off); off += 4;
    CC_CHECK_EQ(kin_cnt, 1U);
    const uint8_t glow4_ef4 = pkt[off + 33];
    const uint8_t ingest3_disp3_voc2 = pkt[off + 39];
    CC_CHECK_EQ((glow4_ef4 >> 4) & 0x0FU, snap.entities[0].effect_flags);
    CC_CHECK((ingest3_disp3_voc2 & 0x07U) >= 5U);
    CC_CHECK(((ingest3_disp3_voc2 >> 3) & 0x07U) >= 6U);
    off += cc::kWireNearKinBytes;

    const uint32_t macro_cnt = read_le32(pkt.data() + off); off += 4 + macro_cnt * cc::kWireMacroBytes;
    const uint32_t latch_cnt = read_le32(pkt.data() + off); off += 4 + latch_cnt * 33U;
    const uint32_t sl_cnt = read_le32(pkt.data() + off); off += 4 + sl_cnt * 33U;
    const uint32_t mf_cnt = read_le32(pkt.data() + off); off += 4 + mf_cnt * 8U;
    const uint32_t ef_cnt = read_le32(pkt.data() + off); off += 4;
    CC_CHECK_EQ(ef_cnt, static_cast<uint32_t>(snap.world_effects.size()));
    CC_CHECK(ef_cnt >= 1U);
    CC_CHECK_EQ(pkt[off], static_cast<uint8_t>(cc::WorldEffectKind::ElectricPulse));
    off += static_cast<size_t>(ef_cnt) * 36U;
    const uint32_t wo_cnt = read_le32(pkt.data() + off); off += 4;
    CC_CHECK_EQ(wo_cnt, static_cast<uint32_t>(snap.world_objects.size()));
    off += static_cast<size_t>(wo_cnt) * 32U;
    CC_CHECK_EQ(off, pkt.size());

    // Inspector JSON exposes pattern traits & stun/web status
    const std::string insp = cc::encode_inspector_json(sim, pool.id[idx]);
    CC_CHECK(insp.find("\"pattern_type\":4") != std::string::npos);
    CC_CHECK(insp.find("\"pattern_contrast\":") != std::string::npos);
    CC_CHECK(insp.find("\"stun_ticks\":") != std::string::npos);
    CC_CHECK(insp.find("\"web_ticks\":") != std::string::npos);
    CC_CHECK(insp.find("\"mate_pref_ornament\":") != std::string::npos);
    CC_CHECK(insp.find("\"mate_pref_song\":") != std::string::npos);
    CC_CHECK(insp.find("\"mate_pref_dominance\":") != std::string::npos);
    CC_CHECK(insp.find("\"mate_selectivity\":") != std::string::npos);
    CC_CHECK(insp.find("\"courtship_display_score\":") != std::string::npos);
    CC_CHECK(insp.find("\"courtship_song_score\":") != std::string::npos);
}

void test_milestone_c_world_objects_tides_and_protocol() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 0;
    cfg.max_entities = 32;
    cfg.initial_micro_fauna = 0;
    cfg.enable_ecology = true;
    cfg.enable_world_objects = true;
    cfg.sea_level = 0.42f;
    cfg.terrain_height_scale = 120.0f;
    cfg.tide_amplitude = 5.0f;
    cfg.tide_period_ticks = 40;
    cfg.erosion_droplets = 0;
    cfg.num_threads = 1;

    cc::Simulation sim(cfg);
    // Spawn a Carcass, Egg, and FoodCache directly into WorldObjectPool + a Grip carrier
    cc::WorldObjectDesc carc{};
    carc.kind = cc::ObjectKind::Carcass;
    carc.x = 200.0f;
    carc.y = 200.0f;
    carc.z = sim.fields().sample_height(200.0f, 200.0f) + 2.0f;
    carc.radius = 2.4f;
    carc.biomass = 0.65f;
    carc.color_r = 0.7f; carc.color_g = 0.3f; carc.color_b = 0.2f;
    const auto h_carc = sim.world_objects_mut().spawn(carc);
    CC_CHECK(h_carc.is_valid());

    cc::WorldObjectDesc egg{};
    egg.kind = cc::ObjectKind::Egg;
    egg.x = 240.0f;
    egg.y = 200.0f;
    egg.z = sim.fields().sample_height(240.0f, 200.0f) + 2.0f;
    egg.radius = 2.0f;
    egg.biomass = 0.30f;
    egg.energy = 6.0f;
    const cc::Genome eg = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::SkyGlider));
    const auto h_egg = sim.world_objects_mut().spawn(egg, &eg);
    CC_CHECK(h_egg.is_valid());

    cc::WorldObjectDesc cache{};
    cache.kind = cc::ObjectKind::FoodCache;
    cache.x = 260.0f;
    cache.y = 200.0f;
    cache.z = sim.fields().sample_height(260.0f, 200.0f) + 2.0f;
    cache.radius = 1.8f;
    cache.biomass = 0.40f;
    CC_CHECK(sim.world_objects_mut().spawn(cache).is_valid());
    sim.world_objects_mut().rebuild_spatial_grid(cfg);

    // Step 10 ticks (= quarter tidal period => peak high tide!)
    sim.step_n(10);
    const float expected_high_tide = cfg.sea_level * cfg.terrain_height_scale + cfg.tide_amplitude;
    CC_CHECK_NEAR(sim.fields().effective_sea_level_z(), expected_high_tide, 0.15f);

    const auto snap = cc::capture_frame_snapshot(sim, 1, false, false, 10, 60.0f, false);
    CC_CHECK_NEAR(snap.sea_level_z, expected_high_tide, 0.15f);
    CC_CHECK_EQ(snap.world_objects.size(), 3U);

    cc::DeltaEncoderState enc;
    const auto pkt = enc.encode_delta(snap, true);
    CC_CHECK_NEAR(read_f32(pkt.data() + 44), snap.sea_level_z, 1e-4f);

    // Parse full FrameDelta through Section H and verify all 3 WorldObjects encoded cleanly
    size_t off = cc::kWireFrameDeltaHdrBytes;
    const uint32_t rem = read_le32(pkt.data() + off); off += 4 + rem * 4U;
    const uint32_t st_cnt = read_le32(pkt.data() + off); off += 4;
    for (uint32_t i = 0; i < st_cnt; ++i) {
        off += 32U + static_cast<size_t>(pkt[off + 28]) * 24U;
    }
    const uint32_t kin_cnt = read_le32(pkt.data() + off); off += 4 + kin_cnt * cc::kWireNearKinBytes;
    const uint32_t macro_cnt = read_le32(pkt.data() + off); off += 4 + macro_cnt * cc::kWireMacroBytes;
    const uint32_t latch_cnt = read_le32(pkt.data() + off); off += 4 + latch_cnt * 33U;
    const uint32_t sl_cnt = read_le32(pkt.data() + off); off += 4 + sl_cnt * 33U;
    const uint32_t mf_cnt = read_le32(pkt.data() + off); off += 4 + mf_cnt * 8U;
    const uint32_t ef_cnt = read_le32(pkt.data() + off); off += 4 + ef_cnt * 36U;
    const uint32_t wo_cnt = read_le32(pkt.data() + off); off += 4;
    CC_CHECK_EQ(wo_cnt, 3U);
    uint8_t seen_kinds = 0U;
    for (uint32_t i = 0; i < wo_cnt; ++i) {
        const uint8_t k = pkt[off + 4];
        CC_CHECK(k < cc::kObjectKindCount);
        seen_kinds = static_cast<uint8_t>(seen_kinds | (1U << k));
        off += 32U;
    }
    CC_CHECK_EQ(seen_kinds, 0x07U);
    CC_CHECK_EQ(off, pkt.size());

    const auto st = sim.compute_stats();
    CC_CHECK_EQ(st.world_objects_count, 3U);
    CC_CHECK_EQ(st.carcass_count, 1U);
    CC_CHECK_EQ(st.egg_count, 1U);
    CC_CHECK_EQ(st.food_cache_count, 1U);
    const std::string anal = cc::encode_analytics_json(st, 60.0f, false, false, 10);
    CC_CHECK(anal.find("\"world_objects\":3") != std::string::npos);
    CC_CHECK(anal.find("\"carcasses\":1") != std::string::npos);
    CC_CHECK(anal.find("\"eggs\":1") != std::string::npos);
    CC_CHECK(anal.find("\"food_caches\":1") != std::string::npos);
    CC_CHECK(anal.find("\"sea_z\":") != std::string::npos);
    CC_CHECK(anal.find("\"mean_plastic_delta\":") != std::string::npos);
    CC_CHECK(anal.find("\"active_acoustics\":") != std::string::npos);
    CC_CHECK(anal.find("\"active_effects\":") != std::string::npos);
    CC_CHECK(anal.find("\"courtship_matings\":") != std::string::npos);
    CC_CHECK(anal.find("\"symbiotic_cleanings\":") != std::string::npos);
    CC_CHECK(anal.find("\"cultural_imitations\":") != std::string::npos);
    CC_CHECK(anal.find("\"mean_mate_selectivity\":") != std::string::npos);
    CC_CHECK(anal.find("\"mean_courtship_score\":") != std::string::npos);
}

struct ParsedV4Counts {
    uint8_t flags = 0;
    uint32_t rem_cnt = 0;
    uint32_t st_cnt = 0;
    uint32_t kin_cnt = 0;
    uint32_t macro_cnt = 0;
    uint32_t mf_cnt = 0;
    std::vector<uint64_t> struct_ids;
    std::vector<std::pair<float, float>> macro_xy;
    std::vector<std::pair<float, float>> micro_xy;
};

ParsedV4Counts parse_v4_frame_counts(const std::vector<uint8_t>& pkt, float world_w, float world_h) {
    ParsedV4Counts out{};
    CC_CHECK(pkt.size() >= cc::kWireFrameDeltaHdrBytes);
    CC_CHECK_EQ(pkt[0], static_cast<uint8_t>(cc::WireMsgType::FrameDelta));
    CC_CHECK_EQ(pkt[1], cc::kWireProtocolVersion);
    out.flags = pkt[2];

    size_t off = cc::kWireFrameDeltaHdrBytes;
    out.rem_cnt = read_le32(pkt.data() + off); off += 4U + out.rem_cnt * 4U;
    out.st_cnt = read_le32(pkt.data() + off); off += 4U;
    for (uint32_t i = 0; i < out.st_cnt; ++i) {
        out.struct_ids.push_back(read_le64(pkt.data() + off + 4U));
        const uint8_t seg_cnt = pkt[off + 28U];
        off += cc::kWireStructEntHdrBytes + static_cast<size_t>(seg_cnt) * cc::kWireSegBytes;
    }
    out.kin_cnt = read_le32(pkt.data() + off); off += 4U + out.kin_cnt * cc::kWireNearKinBytes;
    out.macro_cnt = read_le32(pkt.data() + off); off += 4U;
    if ((out.flags & cc::kFrameFlagHasMacro) != 0U) {
        for (uint32_t i = 0; i < out.macro_cnt; ++i) {
            const float mx = (static_cast<float>(read_le16(pkt.data() + off)) / 65535.0f) * world_w;
            const float my = (static_cast<float>(read_le16(pkt.data() + off + 2U)) / 65535.0f) * world_h;
            out.macro_xy.emplace_back(mx, my);
            off += cc::kWireMacroBytes;
        }
    }
    const uint32_t latch_cnt = read_le32(pkt.data() + off); off += 4U + latch_cnt * cc::kWireLatchBytes;
    const uint32_t sl_cnt = read_le32(pkt.data() + off); off += 4U + sl_cnt * cc::kWireSocialLinkBytes;
    out.mf_cnt = read_le32(pkt.data() + off); off += 4U;
    for (uint32_t i = 0; i < out.mf_cnt; ++i) {
        const float fx = (static_cast<float>(read_le16(pkt.data() + off)) / 65535.0f) * world_w;
        const float fy = (static_cast<float>(read_le16(pkt.data() + off + 2U)) / 65535.0f) * world_h;
        out.micro_xy.emplace_back(fx, fy);
        off += cc::kWireMicroFaunaBytes;
    }
    const uint32_t ef_cnt = read_le32(pkt.data() + off); off += 4U + ef_cnt * cc::kWireWorldEffectBytes;
    const uint32_t wo_cnt = read_le32(pkt.data() + off); off += 4U + wo_cnt * cc::kWireWorldObjectBytes;
    CC_CHECK_EQ(off, pkt.size());
    return out;
}

void test_v4_zoom_macro_promotion_and_viewport_aabb_culling() {
    auto make_synth_snap = [](cc::Topology topo) {
        cc::FrameSnapshot snap{};
        snap.tick = 10ULL;
        snap.world_epoch = 1U;
        snap.world_width = 512.0f;
        snap.world_height = 512.0f;
        snap.max_z_wire = 200.0f;
        snap.topology = topo;
        snap.slot_capacity = 64U;

        const std::pair<float, float> ent_coords[] = {
            {150.0f, 150.0f}, // inside Bounded [100..200]
            {180.0f, 120.0f}, // inside Bounded [100..200]
            {256.0f, 256.0f}, // center (outside both Bounded [100..200] and Toroidal seam [490..534])
            {10.0f, 10.0f},   // near (0,0) seam (inside Toroidal [490..534])
            {502.0f, 502.0f}, // near (512,512) seam (inside Toroidal [490..534])
            {420.0f, 150.0f}, // outside
        };
        for (uint32_t i = 0; i < 6U; ++i) {
            cc::SnapshotEntity se{};
            se.slot = i;
            se.id = 100ULL + i;
            se.species_id = 1U;
            se.struct_hash = 1000U + i;
            se.x = ent_coords[i].first;
            se.y = ent_coords[i].second;
            se.z = 20.0f;
            se.grown_count = 1U;
            se.segment_offset = i;
            snap.entities.push_back(se);
            snap.segments.push_back(cc::SnapshotSegment{});
        }

        auto quant = [](float v, float max_v) {
            return static_cast<uint16_t>(std::lround((v / max_v) * 65535.0f));
        };
        for (const auto& mc : ent_coords) {
            cc::SnapshotMicroFauna mf{};
            mf.x_q = quant(mc.first, 512.0f);
            mf.y_q = quant(mc.second, 512.0f);
            mf.z_q = 1000U;
            snap.micro_fauna.push_back(mf);
        }
        return snap;
    };

    // 1. Zoom-out px_per_unit < 0.20f macro promotion (keeping selected_id in Near-AOI)
    {
        const auto snap = make_synth_snap(cc::Topology::Bounded);
        cc::ClientViewState view{};
        view.has_view = true;
        view.cam_x = 150.0f;
        view.cam_y = 150.0f;
        view.aoi_radius = 1000.0f; // Large AOI, overridden by px_per_unit < 0.20f
        view.px_per_unit = 0.15f;
        view.selected_id = 102ULL; // (256, 256)
        view.has_bounds = false;

        cc::DeltaEncoderState enc;
        const auto pkt = enc.encode_delta(snap, true, view);
        const auto p = parse_v4_frame_counts(pkt, 512.0f, 512.0f);
        CC_CHECK((p.flags & cc::kFrameFlagHasMacro) != 0U);
        CC_CHECK_EQ(p.st_cnt, 1U);
        CC_CHECK_EQ(p.kin_cnt, 1U);
        CC_CHECK_EQ(p.struct_ids[0], 102ULL);
        CC_CHECK_EQ(p.macro_cnt, 5U);

        // With no selected_id at px_per_unit = 0.19f => all 6 entities promoted to Macro
        view.selected_id = 0ULL;
        view.px_per_unit = 0.19f;
        const auto pkt2 = enc.encode_delta(snap, true, view);
        const auto p2 = parse_v4_frame_counts(pkt2, 512.0f, 512.0f);
        CC_CHECK_EQ(p2.st_cnt, 0U);
        CC_CHECK_EQ(p2.kin_cnt, 0U);
        CC_CHECK_EQ(p2.macro_cnt, 6U);

        // At px_per_unit = 0.20f (not < 0.20f) => all 6 entities stay in Near-AOI (aoi_radius=1000)
        view.px_per_unit = 0.20f;
        const auto pkt3 = enc.encode_delta(snap, true, view);
        const auto p3 = parse_v4_frame_counts(pkt3, 512.0f, 512.0f);
        CC_CHECK_EQ(p3.st_cnt, 6U);
        CC_CHECK_EQ(p3.macro_cnt, 0U);
    }

    // 2. Bounded viewport-AABB culling for Section C_Macro and Section F
    {
        const auto snap = make_synth_snap(cc::Topology::Bounded);
        cc::ClientViewState view{};
        view.has_view = true;
        view.px_per_unit = 0.10f; // macro zoom
        view.has_bounds = true;
        view.view_min_x = 100.0f;
        view.view_min_y = 100.0f;
        view.view_max_x = 200.0f;
        view.view_max_y = 200.0f;

        cc::DeltaEncoderState enc;
        const auto pkt = enc.encode_delta(snap, true, view);
        const auto p = parse_v4_frame_counts(pkt, 512.0f, 512.0f);
        CC_CHECK_EQ(p.st_cnt, 0U);
        CC_CHECK_EQ(p.macro_cnt, 2U); // Only (150,150) & (180,120)
        CC_CHECK_EQ(p.mf_cnt, 2U);    // Only (150,150) & (180,120)
        for (const auto& xy : p.macro_xy) {
            CC_CHECK(xy.first >= 99.5f && xy.first <= 200.5f);
            CC_CHECK(xy.second >= 99.5f && xy.second <= 200.5f);
        }
        for (const auto& xy : p.micro_xy) {
            CC_CHECK(xy.first >= 99.5f && xy.first <= 200.5f);
            CC_CHECK(xy.second >= 99.5f && xy.second <= 200.5f);
        }
    }

    // 3. Toroidal wrap-around viewport-AABB culling for Section C_Macro and Section F
    {
        const auto snap = make_synth_snap(cc::Topology::Toroidal);
        cc::ClientViewState view{};
        view.has_view = true;
        view.px_per_unit = 0.10f;
        view.has_bounds = true;
        // Straddles 0 / 512 boundary: [490, 534] wraps to [490..512) U [0..22]
        view.view_min_x = 490.0f;
        view.view_min_y = 490.0f;
        view.view_max_x = 534.0f;
        view.view_max_y = 534.0f;

        cc::DeltaEncoderState enc;
        const auto pkt = enc.encode_delta(snap, true, view);
        const auto p = parse_v4_frame_counts(pkt, 512.0f, 512.0f);
        CC_CHECK_EQ(p.st_cnt, 0U);
        CC_CHECK_EQ(p.macro_cnt, 2U); // (10,10) & (502,502)
        CC_CHECK_EQ(p.mf_cnt, 2U);    // (10,10) & (502,502)
        for (const auto& xy : p.macro_xy) {
            const bool wrap_x = (xy.first <= 22.5f || xy.first >= 489.5f);
            const bool wrap_y = (xy.second <= 22.5f || xy.second >= 489.5f);
            CC_CHECK(wrap_x && wrap_y);
        }
        for (const auto& xy : p.micro_xy) {
            const bool wrap_x = (xy.first <= 22.5f || xy.first >= 489.5f);
            const bool wrap_y = (xy.second <= 22.5f || xy.second >= 489.5f);
            CC_CHECK(wrap_x && wrap_y);
        }
    }
}

void test_v4_paused_selected_id_macro_refresh() {
    cc::FrameSnapshot snap{};
    snap.tick = 50ULL;
    snap.world_epoch = 1U;
    snap.paused = true;
    snap.world_width = 512.0f;
    snap.world_height = 512.0f;
    snap.max_z_wire = 200.0f;
    snap.topology = cc::Topology::Bounded;
    snap.slot_capacity = 16U;

    const std::pair<float, float> coords[] = {
        {100.0f, 100.0f}, // id 100: inside AOI
        {400.0f, 400.0f}, // id 101: outside AOI
        {450.0f, 450.0f}, // id 102: outside AOI
    };
    for (uint32_t i = 0; i < 3U; ++i) {
        cc::SnapshotEntity se{};
        se.slot = i;
        se.id = 100ULL + i;
        se.species_id = 1U;
        se.struct_hash = 500U + i;
        se.x = coords[i].first;
        se.y = coords[i].second;
        se.z = 20.0f;
        se.grown_count = 1U;
        se.segment_offset = i;
        snap.entities.push_back(se);
        snap.segments.push_back(cc::SnapshotSegment{});
    }

    cc::ClientViewState view{};
    view.has_view = true;
    view.cam_x = 100.0f;
    view.cam_y = 100.0f;
    view.aoi_radius = 120.0f;
    view.px_per_unit = 0.5f;
    view.has_bounds = false;
    view.selected_id = 101ULL;

    cc::DeltaEncoderState enc;
    // Frame 1 (seq = 1, keyframe): 100 & 101 in Near-AOI, 102 in Macro
    const auto pkt1 = enc.encode_delta(snap, false, view);
    const auto p1 = parse_v4_frame_counts(pkt1, 512.0f, 512.0f);
    CC_CHECK((p1.flags & cc::kFrameFlagHasMacro) != 0U);
    CC_CHECK_EQ(p1.macro_cnt, 1U);
    CC_CHECK_NEAR(p1.macro_xy[0].first, 450.0f, 0.2f);
    CC_CHECK_NEAR(p1.macro_xy[0].second, 450.0f, 0.2f);

    // Frame 2 (seq = 2, EVEN seq, paused, identical camera position/bounds and macro_cnt == 1):
    // Switching selected_id from 101 to 102 MUST still trigger view_changed_for_macro & emit Section C_Macro!
    view.selected_id = 102ULL;
    const auto pkt2 = enc.encode_delta(snap, false, view);
    const uint32_t seq2 = read_le32(pkt2.data() + 12U);
    CC_CHECK_EQ(seq2 % 2U, 0U);
    const auto p2 = parse_v4_frame_counts(pkt2, 512.0f, 512.0f);
    CC_CHECK((p2.flags & cc::kFrameFlagHasMacro) != 0U);
    CC_CHECK_EQ(p2.macro_cnt, 1U);
    CC_CHECK_NEAR(p2.macro_xy[0].first, 400.0f, 0.2f);
    CC_CHECK_NEAR(p2.macro_xy[0].second, 400.0f, 0.2f);
    CC_CHECK_EQ(p2.rem_cnt, 1U);
    CC_CHECK_EQ(p2.st_cnt, 1U);
    CC_CHECK_EQ(p2.struct_ids[0], 102ULL);
}

void test_http_query_json_mime_edge_cases() {
    // 1. parse_http_request edge cases
    {
        cc::HttpRequest req{};
        size_t consumed = 0;

        // HTTP/1.0 accepted
        const std::string h10 = "GET /index.html HTTP/1.0\r\nHost: localhost\r\n\r\n";
        CC_CHECK(cc::parse_http_request(
            reinterpret_cast<const uint8_t*>(h10.data()), h10.size(), req, consumed
        ) == cc::HttpParseStatus::Complete);
        CC_CHECK_EQ(consumed, h10.size());
        CC_CHECK_EQ(req.method, "GET");
        CC_CHECK_EQ(req.path, "/index.html");

        // HTTP/2.0 rejected
        const std::string h20 = "GET / HTTP/2.0\r\nHost: localhost\r\n\r\n";
        CC_CHECK(cc::parse_http_request(
            reinterpret_cast<const uint8_t*>(h20.data()), h20.size(), req, consumed
        ) == cc::HttpParseStatus::Error);

        // Malformed request lines
        for (const std::string& bad_line : {
                 std::string("\r\nHost: a\r\n\r\n"),
                 std::string("GET\r\nHost: a\r\n\r\n"),
                 std::string("GET /\r\nHost: a\r\n\r\n")
             }) {
            CC_CHECK(cc::parse_http_request(
                reinterpret_cast<const uint8_t*>(bad_line.data()), bad_line.size(), req, consumed
            ) == cc::HttpParseStatus::Error);
        }

        // Header missing ':' or empty header name
        const std::string no_colon = "GET / HTTP/1.1\r\nMalformedHeader\r\n\r\n";
        CC_CHECK(cc::parse_http_request(
            reinterpret_cast<const uint8_t*>(no_colon.data()), no_colon.size(), req, consumed
        ) == cc::HttpParseStatus::Error);

        const std::string empty_name = "GET / HTTP/1.1\r\n: value\r\n\r\n";
        CC_CHECK(cc::parse_http_request(
            reinterpret_cast<const uint8_t*>(empty_name.data()), empty_name.size(), req, consumed
        ) == cc::HttpParseStatus::Error);

        // Header > max_header_bytes (both without and with CRLFCRLF)
        const std::string too_big_no_end = "GET / HTTP/1.1\r\nX-Pad: 1234567890";
        CC_CHECK(cc::parse_http_request(
            reinterpret_cast<const uint8_t*>(too_big_no_end.data()), too_big_no_end.size(), req, consumed, 16U
        ) == cc::HttpParseStatus::Error);

        const std::string too_big_with_end = "GET / HTTP/1.1\r\nX-Pad: 1234567890\r\n\r\n";
        CC_CHECK(cc::parse_http_request(
            reinterpret_cast<const uint8_t*>(too_big_with_end.data()), too_big_with_end.size(), req, consumed, 16U
        ) == cc::HttpParseStatus::Error);

        // Invalid Content-Length values (-1, non-numeric, +5, empty)
        for (const std::string& cl_val : {
                 std::string("-1"),
                 std::string("12abc"),
                 std::string("+5"),
                 std::string("")
             }) {
            const std::string bad_cl =
                "POST /api/world/upload HTTP/1.1\r\nContent-Length: " + cl_val + "\r\n\r\n";
            CC_CHECK(cc::parse_http_request(
                reinterpret_cast<const uint8_t*>(bad_cl.data()), bad_cl.size(), req, consumed
            ) == cc::HttpParseStatus::Error);
        }

        // Transfer-Encoding: identity accepted
        const std::string te_id =
            "POST /api/world/upload HTTP/1.1\r\n"
            "Transfer-Encoding: identity\r\n"
            "Content-Length: 3\r\n\r\nXYZ";
        CC_CHECK(cc::parse_http_request(
            reinterpret_cast<const uint8_t*>(te_id.data()), te_id.size(), req, consumed
        ) == cc::HttpParseStatus::Complete);
        CC_CHECK_EQ(std::string(req.body.begin(), req.body.end()), "XYZ");
    }

    // 2. parse_query_params URL decoding
    {
        const auto params = cc::parse_query_params("a=hello+world&b=%2Fpath%20to%2Ffile&bad=%ZZ&trunc=%A&&flag");
        CC_CHECK_EQ(params.at("a"), "hello world");
        CC_CHECK_EQ(params.at("b"), "/path to/file");
        CC_CHECK_EQ(params.at("bad"), "%ZZ");
        CC_CHECK_EQ(params.at("trunc"), "%A");
        CC_CHECK_EQ(params.at("flag"), "");
    }

    // 3. json_escape control characters & quotes
    {
        const std::string input = std::string("a\x01\x1f\b\f\n\r\t\"\\z");
        const std::string escaped = cc::json_escape(input);
        CC_CHECK_EQ(escaped, "a\\u0001\\u001f\\b\\f\\n\\r\\t\\\"\\\\z");
    }

    // 4. parse_flat_json_object unicode escapes, scientific notation, overflow/Inf/NaN, non-flat rejection
    {
        std::unordered_map<std::string, cc::JsonValue> obj;
        CC_CHECK(cc::parse_flat_json_object(
            "{\"s\":\"\\u0041\\u000a\\u00e9\",\"sci1\":1.5e-3,\"sci2\":-2E+4}", obj
        ));
        CC_CHECK_EQ(obj["s"].str_val, "A\n?");
        CC_CHECK_NEAR(obj["sci1"].num_val, 0.0015, 1e-9);
        CC_CHECK_NEAR(obj["sci2"].num_val, -20000.0, 1e-6);

        // Overflow / Inf / NaN / bad escapes / nested objects rejected
        CC_CHECK(!cc::parse_flat_json_object("{\"x\":1e500}", obj));
        CC_CHECK(!cc::parse_flat_json_object("{\"x\":-1e999}", obj));
        CC_CHECK(!cc::parse_flat_json_object("{\"x\":NaN}", obj));
        CC_CHECK(!cc::parse_flat_json_object("{\"x\":Infinity}", obj));
        CC_CHECK(!cc::parse_flat_json_object("{\"x\":\"\\u12XZ\"}", obj));
        CC_CHECK(!cc::parse_flat_json_object("{\"x\":\"\\u12\"}", obj));
        CC_CHECK(!cc::parse_flat_json_object("{\"nested\":{\"a\":1}}", obj));
    }

    // 5. guess_mime_type coverage
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/index.html")), "text/html; charset=utf-8");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/page.htm")), "text/html; charset=utf-8");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/app.js")), "application/javascript; charset=utf-8");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/mod.mjs")), "application/javascript; charset=utf-8");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/styles.css")), "text/css; charset=utf-8");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/data.json")), "application/json; charset=utf-8");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/icon.svg")), "image/svg+xml");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/tex.png")), "image/png");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/favicon.ico")), "image/x-icon");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/client_core.wasm")), "application/wasm");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/readme.txt")), "application/octet-stream");
    CC_CHECK_EQ(std::string(cc::guess_mime_type("/noext")), "application/octet-stream");
}

void test_phylogeny_inspector_and_delta_edge_cases() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 0;
    cfg.max_entities = 64;
    cfg.initial_micro_fauna = 0;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 2.0f;
    cfg.num_threads = 1;

    cc::Simulation sim(cfg);

    // 1. encode_inspector_json on nonexistent entity ID
    {
        const std::string missing = cc::encode_inspector_json(sim, 999999999ULL);
        CC_CHECK(missing.find("\"type\":\"inspector\"") != std::string::npos);
        CC_CHECK(missing.find("\"found\":false") != std::string::npos);
        CC_CHECK(missing.find("\"id\":999999999") != std::string::npos);
    }

    // 2. encode_phylogeny_json structure, sorting (extant alive desc -> extinct peak desc), and max_clades
    {
        const cc::Genome g1 = cc::make_archetype_genome(0U);
        const cc::Genome g2 = cc::make_archetype_genome(1U);
        const cc::Genome g3 = cc::make_archetype_genome(2U);
        const cc::Genome g4 = cc::make_archetype_genome(3U);

        // Species 1: 1 spawned, then killed (extinct, peak=1)
        const auto h1 = sim.spawn_genome_at(g1, 100.0f, 100.0f, 1U, 0U);
        CC_CHECK(h1.is_valid());
        const uint64_t id1 = sim.entities().id[sim.entities().resolve_dense(h1)];

        // Species 2: 3 spawned, then killed (extinct, peak=3)
        std::vector<uint64_t> ids2;
        for (int k = 0; k < 3; ++k) {
            const auto h = sim.spawn_genome_at(g2, 150.0f + static_cast<float>(k) * 15.0f, 150.0f, 2U, 0U);
            CC_CHECK(h.is_valid());
            ids2.push_back(sim.entities().id[sim.entities().resolve_dense(h)]);
        }

        // Species 3: 1 alive
        CC_CHECK(sim.spawn_genome_at(g3, 250.0f, 250.0f, 3U, 0U).is_valid());

        // Species 4: 2 alive
        CC_CHECK(sim.spawn_genome_at(g4, 300.0f, 300.0f, 4U, 0U).is_valid());
        CC_CHECK(sim.spawn_genome_at(g4, 320.0f, 300.0f, 4U, 0U).is_valid());

        CC_CHECK(sim.kill_entity_by_id(id1));
        for (uint64_t eid : ids2) {
            CC_CHECK(sim.kill_entity_by_id(eid));
        }

        const std::string phylo_all = cc::encode_phylogeny_json(sim, 200U);
        CC_CHECK(phylo_all.find("\"type\":\"phylogeny\"") != std::string::npos);
        CC_CHECK(phylo_all.find("\"total\":4") != std::string::npos);
        CC_CHECK(phylo_all.find("\"extant\":2") != std::string::npos);

        // Verify exact sort order: id:4 (alive 2) -> id:3 (alive 1) -> id:2 (extinct peak 3) -> id:1 (extinct peak 1)
        const size_t pos4 = phylo_all.find("\"id\":4");
        const size_t pos3 = phylo_all.find("\"id\":3");
        const size_t pos2 = phylo_all.find("\"id\":2");
        const size_t pos1 = phylo_all.find("\"id\":1");
        CC_CHECK(pos4 != std::string::npos && pos3 != std::string::npos &&
                 pos2 != std::string::npos && pos1 != std::string::npos);
        CC_CHECK(pos4 < pos3 && pos3 < pos2 && pos2 < pos1);

        // max_clades = 2 keeps only top 2 clades (id:4 and id:3) while reporting total:4, extant:2
        const std::string phylo_top2 = cc::encode_phylogeny_json(sim, 2U);
        CC_CHECK(phylo_top2.find("\"total\":4") != std::string::npos);
        CC_CHECK(phylo_top2.find("\"extant\":2") != std::string::npos);
        CC_CHECK(phylo_top2.find("\"id\":4") != std::string::npos);
        CC_CHECK(phylo_top2.find("\"id\":3") != std::string::npos);
        CC_CHECK(phylo_top2.find("\"id\":2") == std::string::npos);
        CC_CHECK(phylo_top2.find("\"id\":1") == std::string::npos);
    }

    // 3. DeltaEncoderState::reset() & epoch-change automatic keyframe
    {
        auto snap = cc::capture_frame_snapshot(sim, 1U, false, false, 10, 60.0f, false);
        cc::DeltaEncoderState enc;
        CC_CHECK(enc.needs_keyframe());
        const auto kf1 = enc.encode_delta(snap, false);
        CC_CHECK((kf1[2] & cc::kFrameFlagKeyframe) != 0U);
        CC_CHECK(!enc.needs_keyframe());

        const auto d_same = enc.encode_delta(snap, false);
        CC_CHECK((d_same[2] & cc::kFrameFlagKeyframe) == 0U);
        const auto p_same = parse_v4_frame_counts(d_same, 512.0f, 512.0f);
        CC_CHECK_EQ(p_same.st_cnt, 0U);
        CC_CHECK_EQ(p_same.kin_cnt, 0U);

        // reset() forces next encode_delta to be a keyframe
        enc.reset();
        CC_CHECK(enc.needs_keyframe());
        const auto kf2 = enc.encode_delta(snap, false);
        CC_CHECK((kf2[2] & cc::kFrameFlagKeyframe) != 0U);
        const auto p_kf2 = parse_v4_frame_counts(kf2, 512.0f, 512.0f);
        CC_CHECK_EQ(p_kf2.st_cnt, static_cast<uint32_t>(snap.entities.size()));

        // World epoch change automatically triggers keyframe even with force_keyframe=false
        snap.world_epoch = 2U;
        const auto kf_epoch = enc.encode_delta(snap, false);
        CC_CHECK((kf_epoch[2] & cc::kFrameFlagKeyframe) != 0U);
        const auto p_ep = parse_v4_frame_counts(kf_epoch, 512.0f, 512.0f);
        CC_CHECK_EQ(p_ep.st_cnt, static_cast<uint32_t>(snap.entities.size()));
    }

    // 4. kMaxNearStreamEntities overflow promotes excess entities to Section C_Macro
    {
        const uint32_t total = cc::kMaxNearStreamEntities + 10U;
        cc::FrameSnapshot big_snap{};
        big_snap.tick = 1ULL;
        big_snap.world_epoch = 1U;
        big_snap.world_width = 512.0f;
        big_snap.world_height = 512.0f;
        big_snap.max_z_wire = 200.0f;
        big_snap.topology = cc::Topology::Bounded;
        big_snap.slot_capacity = total;
        big_snap.entities.resize(total);
        big_snap.segments.resize(total);
        for (uint32_t i = 0U; i < total; ++i) {
            cc::SnapshotEntity& se = big_snap.entities[i];
            se.slot = i;
            se.id = 1000ULL + i;
            se.species_id = 1U;
            se.struct_hash = 77U;
            se.x = 256.0f;
            se.y = 256.0f;
            se.z = 20.0f;
            se.grown_count = 1U;
            se.segment_offset = i;
        }

        cc::ClientViewState view{};
        view.has_view = true;
        view.cam_x = 256.0f;
        view.cam_y = 256.0f;
        view.aoi_radius = 1000.0f;
        view.px_per_unit = 1.0f;
        view.has_bounds = false;

        cc::DeltaEncoderState enc;
        const auto pkt = enc.encode_delta(big_snap, true, view);
        const auto p = parse_v4_frame_counts(pkt, 512.0f, 512.0f);
        CC_CHECK((p.flags & cc::kFrameFlagHasMacro) != 0U);
        CC_CHECK_EQ(p.st_cnt, cc::kMaxNearStreamEntities);
        CC_CHECK_EQ(p.kin_cnt, cc::kMaxNearStreamEntities);
        CC_CHECK_EQ(p.macro_cnt, 10U);
    }

    // 5. in_view_bounds toroidal full-world span & inverted bounds (toroidal + bounded)
    {
        auto make_bounds_snap = [](cc::Topology topo) {
            cc::FrameSnapshot s{};
            s.tick = 1ULL;
            s.world_epoch = 1U;
            s.world_width = 512.0f;
            s.world_height = 512.0f;
            s.max_z_wire = 200.0f;
            s.topology = topo;
            s.slot_capacity = 4U;
            for (uint32_t i = 0U; i < 3U; ++i) {
                cc::SnapshotEntity se{};
                se.slot = i;
                se.id = 10ULL + i;
                se.species_id = 1U;
                se.x = 100.0f + static_cast<float>(i) * 150.0f;
                se.y = 100.0f + static_cast<float>(i) * 150.0f;
                se.z = 20.0f;
                se.grown_count = 1U;
                se.segment_offset = i;
                s.entities.push_back(se);
                s.segments.push_back(cc::SnapshotSegment{});

                cc::SnapshotMicroFauna mf{};
                mf.x_q = static_cast<uint16_t>(std::lround((se.x / 512.0f) * 65535.0f));
                mf.y_q = static_cast<uint16_t>(std::lround((se.y / 512.0f) * 65535.0f));
                s.micro_fauna.push_back(mf);
            }
            return s;
        };

        const auto tor_snap = make_bounds_snap(cc::Topology::Toroidal);
        cc::ClientViewState view{};
        view.has_view = true;
        view.px_per_unit = 0.10f; // All non-selected entities go to Macro tier
        view.has_bounds = true;

        // Toroidal full-world span [0, 512] x [0, 512] -> includes all 3
        view.view_min_x = 0.0f;
        view.view_max_x = 512.0f;
        view.view_min_y = 0.0f;
        view.view_max_y = 512.0f;
        cc::DeltaEncoderState enc;
        const auto p_full = parse_v4_frame_counts(enc.encode_delta(tor_snap, true, view), 512.0f, 512.0f);
        CC_CHECK_EQ(p_full.macro_cnt, 3U);
        CC_CHECK_EQ(p_full.mf_cnt, 3U);

        // Inverted bounds on Toroidal (max < min) -> excludes all
        view.view_min_x = 300.0f;
        view.view_max_x = 200.0f;
        view.view_min_y = 0.0f;
        view.view_max_y = 512.0f;
        const auto p_inv_t = parse_v4_frame_counts(enc.encode_delta(tor_snap, true, view), 512.0f, 512.0f);
        CC_CHECK_EQ(p_inv_t.macro_cnt, 0U);
        CC_CHECK_EQ(p_inv_t.mf_cnt, 0U);

        // Inverted bounds on Bounded -> excludes all
        const auto bnd_snap = make_bounds_snap(cc::Topology::Bounded);
        const auto p_inv_b = parse_v4_frame_counts(enc.encode_delta(bnd_snap, true, view), 512.0f, 512.0f);
        CC_CHECK_EQ(p_inv_b.macro_cnt, 0U);
        CC_CHECK_EQ(p_inv_b.mf_cnt, 0U);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_sha1_base64_and_ws_accept);
    CC_RUN_TEST(test_ws_frame_codec_and_edge_cases);
    CC_RUN_TEST(test_http_and_json_parsers);
    CC_RUN_TEST(test_embedded_assets_present);
    CC_RUN_TEST(test_binary_delta_protocol_and_trophic_stats);
    CC_RUN_TEST(test_god_mode_brushes_and_climate);
    CC_RUN_TEST(test_milestone_b_wire_effects_patterns_and_actuators);
    CC_RUN_TEST(test_milestone_c_world_objects_tides_and_protocol);
    CC_RUN_TEST(test_v4_zoom_macro_promotion_and_viewport_aabb_culling);
    CC_RUN_TEST(test_v4_paused_selected_id_macro_refresh);
    CC_RUN_TEST(test_http_query_json_mime_edge_cases);
    CC_RUN_TEST(test_phylogeny_inspector_and_delta_edge_cases);
    return cc_test::summary("net_and_protocol");
}
