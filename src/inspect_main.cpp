#include "g4/gguf.hpp"
#include "g4/json.hpp"
#include "g4/memory.hpp"
#include <charconv>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string_view>

static std::uint64_t integer(std::string_view s) {
    std::uint64_t n;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || p != s.data() + s.size()) throw std::invalid_argument("invalid integer option");
    return n;
}
int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("usage: g4_inspect MODEL [--sessions N --context N --kv-bytes 2|4 --page-size N --reserve-bytes N --device-bytes N]");
        std::uint64_t sessions = 4, context = 200000, bytes = 2, page = 16, reserve = 1ULL << 30, device = 0;
        for (int i = 2; i < argc; i += 2) {
            if (i + 1 == argc) throw std::invalid_argument("missing option value");
            const std::string_view key = argv[i];
            const auto val = integer(argv[i + 1]);
            if (key == "--sessions") sessions = val;
            else if (key == "--context") context = val;
            else if (key == "--kv-bytes") bytes = val;
            else if (key == "--page-size") page = val;
            else if (key == "--reserve-bytes") reserve = val;
            else if (key == "--device-bytes") device = val;
            else throw std::invalid_argument("unknown option");
        }
        g4::GgufReader r(argv[1]);
        auto b = g4::memory_budget(r, sessions, context, bytes, page, reserve, device);
        auto& o = std::cout;
        o << "{\n\"schema_version\":1,\"model_path\":";
        g4::json_string(o, r.source_path().string());
        o << ",\n\"file_bytes\":" << r.file_byte_size()
          << ",\"tensor_payload_bytes\":" << r.tensor_byte_size()
          << ",\"data_offset\":" << r.data_offset() << ",\"alignment\":" << r.alignment()
          << ",\"tensor_count\":" << r.tensors().size() << ",\n\"tensors\":[";
        bool first = true;
        for (const auto& t : r.tensors()) {
            if (!first) o << ',';
            first = false;
            o << "{\"name\":"; g4::json_string(o, t.name);
            o << ",\"dtype\":"; g4::json_string(o, g4::ggml_type_layout(t.dtype).name);
            o << ",\"type_id\":" << t.dtype << ",\"bytes\":" << t.byte_size << ",\"offset\":" << t.offset << ",\"shape\":[";
            for (std::size_t i = 0; i < t.dimensions.size(); ++i) o << (i ? "," : "") << t.dimensions[i];
            o << "]}";
        }
        o << "],\n\"memory_budget\":{\"status\":\"ESTIMATE_ONLY\",\"kv_format\":\"independent K/V with native windows\","
          << "\"sessions\":" << b.sessions << ",\"context_tokens_per_session\":" << b.context
          << ",\"kv_element_bytes\":" << b.kv_element_bytes << ",\"page_size\":" << b.page_size
          << ",\"weights_bytes\":" << b.weights << ",\"kv_bytes\":" << b.kv
          << ",\"runtime_reserve_bytes\":" << b.runtime_reserve << ",\"planned_total_bytes\":" << b.total
          << ",\"device_total_bytes\":" << b.device_total << ",\"fits_total_memory\":";
        if (!b.device_total) o << "null"; else o << (b.fits() ? "true" : "false");
        o << ",\"layers\":[";
        for (std::size_t i = 0; i < b.layers.size(); ++i) {
            const auto& l = b.layers[i];
            o << (i ? "," : "") << "{\"layer\":" << l.index << ",\"native_window\":" << (l.sliding ? "true" : "false")
              << ",\"kv_heads\":" << l.kv_heads << ",\"key_dim\":" << l.key_dim << ",\"value_dim\":" << l.value_dim
              << ",\"resident_tokens_per_session\":" << l.resident_tokens_per_session << ",\"bytes\":" << l.bytes << '}';
        }
        o << "]}}\n";
        return device && !b.fits() ? 2 : 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
