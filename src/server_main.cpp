#include "engine_entrypoints.hpp"
#include "g4/chat.hpp"
#include "g4/gpu_select.hpp"
#include "g4/image.hpp"
#include "g4/json.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/model_registry.hpp"
#include "g4/models/qwen4_35b.hpp"
#include "g4/tokenizer.hpp"
#include "g4/vision.hpp"

#include <hip/hip_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
static inline void close_socket(SocketHandle s) { if (s != kInvalidSocket) closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
static inline void close_socket(SocketHandle s) { if (s != kInvalidSocket) ::close(s); }
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_shutdown{false};

struct SocketGuard {
    SocketHandle fd;

    explicit SocketGuard(SocketHandle socket) : fd(socket) {}
    SocketGuard(const SocketGuard&) = delete;
    SocketGuard& operator=(const SocketGuard&) = delete;
    ~SocketGuard() { close_socket(fd); }
};

void signal_handler(int) {
    g_shutdown.store(true);
}

#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            g_shutdown.store(true);
            return TRUE;
        default:
            return FALSE;
    }
}
#endif

uint32_t parse_u32(const std::string& s) {
    uint32_t n = 0;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size()) throw std::invalid_argument("invalid integer: " + s);
    return n;
}

uint64_t parse_u64(const std::string& s) {
    uint64_t n = 0;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size()) throw std::invalid_argument("invalid uint64: " + s);
    return n;
}

float parse_f32(const std::string& s) {
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (!end || end != s.c_str() + s.size()) throw std::invalid_argument("invalid float: " + s);
    return v;
}

int64_t request_integer(const g4::JsonValue& value, const char* field,
                        int64_t min = std::numeric_limits<int64_t>::min(),
                        int64_t max = std::numeric_limits<int64_t>::max()) {
    if (value.is_number()) {
        const double number = value.as_double();
        if (value.is_int() || (number >= -0x1p63 && number < 0x1p63 && std::trunc(number) == number)) {
            const int64_t n = value.as_int();
            if (n >= min && n <= max) return n;
        }
    }
    throw std::invalid_argument(std::string(field) + " must be an integer in range");
}

float request_float(const g4::JsonValue& value, const char* field) {
    const double number = value.as_double();
    if (!value.is_number() || !(std::abs(number) <= std::numeric_limits<float>::max())) {
        throw std::invalid_argument(std::string(field) + " must be a finite number in range");
    }
    return static_cast<float>(number);
}

int64_t unix_timestamp() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string basename_of(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

// 128-bit non-reversible digest so raw Authorization headers are never retained in SlotCache.
std::string hash_identity_hex(std::string_view s) {
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 1099511628211ull ^ 0x9e3779b97f4a7c15ull;
    for (unsigned char c : s) {
        h1 ^= c;
        h1 *= 1099511628211ull;
        h2 ^= static_cast<uint64_t>(c) + 0x9e3779b97f4a7c15ull + (h2 << 6) + (h2 >> 2);
        h2 *= 14695981039346656037ull;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        out[15 - i] = kHex[h1 & 0xf];
        h1 >>= 4;
        out[31 - i] = kHex[h2 & 0xf];
        h2 >>= 4;
    }
    return out;
}

bool send_all(SocketHandle fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        const int n = ::send(fd, data + sent, static_cast<int>(len - sent), 0);
#else
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(SocketHandle fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

bool read_http_request(SocketHandle fd, HttpRequest& req, size_t max_body_bytes = 32 * 1024 * 1024) {
    constexpr size_t kMaxHeaderBytes = 64 * 1024;
    const size_t kMaxBodyBytes = max_body_bytes;
    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;
    auto read_more = [&](std::string& data) {
#ifdef _WIN32
        const int n = ::recv(fd, buf, sizeof(buf), 0);
#else
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        data.append(buf, static_cast<size_t>(n));
        return true;
    };

    while (header_end == std::string::npos) {
        if (!read_more(raw)) return false;
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > kMaxHeaderBytes && header_end == std::string::npos) return false;
    }
    if (header_end > kMaxHeaderBytes) return false;

    const std::string header_part = raw.substr(0, header_end);
    std::string body_part = raw.substr(header_end + 4);

    std::istringstream hs(header_part);
    std::string req_line;
    if (!std::getline(hs, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
    {
        std::istringstream ls(req_line);
        std::string version;
        if (!(ls >> req.method >> req.path >> version)) return false;
        const size_t qpos = req.path.find('?');
        if (qpos != std::string::npos) req.path.resize(qpos);
    }

    std::string line;
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower_ascii(line.substr(0, colon));
        std::string v = line.substr(colon + 1);
        const auto first = v.find_first_not_of(" \t");
        if (first == std::string::npos) {
            v.clear();
        } else {
            v.resize(v.find_last_not_of(" \t") + 1);
            v.erase(0, first);
        }
        if ((k == "content-length" || k == "transfer-encoding") && req.headers.contains(k)) return false;
        req.headers[std::move(k)] = std::move(v);
    }

    if (const auto te = req.headers.find("transfer-encoding"); te != req.headers.end()) {
        if (to_lower_ascii(te->second) != "chunked" || req.headers.contains("content-length")) return false;
        size_t trailer_bytes = 0;
        bool reading_trailers = false;
        while (true) {
            size_t crlf = body_part.find("\r\n");
            while (crlf == std::string::npos) {
                if (body_part.size() > kMaxHeaderBytes || !read_more(body_part)) return false;
                crlf = body_part.find("\r\n");
            }
            if (crlf > kMaxHeaderBytes) return false;
            const size_t data_start = crlf + 2;
            if (reading_trailers) {
                if (crlf == 0) return true;
                trailer_bytes += data_start;
                if (trailer_bytes > kMaxHeaderBytes) return false;
                body_part.erase(0, data_start);
                continue;
            }
            auto hex_len = std::string_view(body_part).substr(0, crlf);
            hex_len = hex_len.substr(0, hex_len.find(';'));
            size_t chunk_len = 0;
            const auto [end, error] = std::from_chars(hex_len.data(), hex_len.data() + hex_len.size(), chunk_len, 16);
            if (error != std::errc{} || end != hex_len.data() + hex_len.size() ||
                chunk_len > kMaxBodyBytes - req.body.size()) return false;
            if (chunk_len == 0) {
                reading_trailers = true;
                body_part.erase(0, data_start);
                continue;
            }
            const size_t data_end = data_start + chunk_len;
            while (body_part.size() < data_end + 2) {
                if (!read_more(body_part)) return false;
            }
            if (body_part.compare(data_end, 2, "\r\n") != 0) return false;
            req.body.append(body_part, data_start, chunk_len);
            body_part.erase(0, data_end + 2);
        }
    }

    size_t content_len = 0;
    if (auto cl_it = req.headers.find("content-length"); cl_it != req.headers.end()) {
        const auto& length = cl_it->second;
        const auto [end, error] = std::from_chars(length.data(), length.data() + length.size(), content_len);
        if (error != std::errc{} || end != length.data() + length.size()) return false;
    }
    if (content_len > kMaxBodyBytes) return false;
    while (body_part.size() < content_len) {
        if (!read_more(body_part)) return false;
    }
    req.body = body_part.substr(0, content_len);
    return true;
}

void send_json_response(SocketHandle fd, int status, std::string_view status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    (void)send_str(fd, oss.str());
}

void send_error_json(SocketHandle fd, int status, std::string_view status_text, const std::string& msg) {
    g4::JsonValue::Object err;
    err["message"] = msg;
    err["type"] = "invalid_request_error";
    g4::JsonValue::Object root;
    root["error"] = std::move(err);
    send_json_response(fd, status, status_text, g4::dump_json(g4::JsonValue(std::move(root))));
}

bool send_sse_headers(SocketHandle fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    return send_str(fd, hdr);
}

// Holds back up to (max_stop_len - 1) bytes while streaming content so partial stop
// sequences are never leaked to the client before truncation.
struct StopBuffer {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string pending;
    bool hit = false;

    explicit StopBuffer(std::vector<std::string> s) : stops(std::move(s)) {
        for (const auto& x : stops) {
            if (x.size() > max_len) max_len = x.size();
        }
    }

    std::string push(std::string_view chunk) {
        if (hit || chunk.empty()) return {};
        if (max_len == 0) return std::string(chunk);
        pending.append(chunk);
        size_t earliest = std::string::npos;
        for (const auto& st : stops) {
            if (st.empty()) continue;
            const size_t pos = pending.find(st);
            if (pos != std::string::npos && pos < earliest) earliest = pos;
        }
        if (earliest != std::string::npos) {
            hit = true;
            std::string out = pending.substr(0, utf8_floor(earliest));
            pending.clear();
            return out;
        }
        if (pending.size() >= max_len) {
            // Never cut inside a multi-byte UTF-8 sequence: snap the hold-back
            // boundary backwards to the start of the last complete codepoint.
            const size_t safe = utf8_floor(pending.size() - (max_len - 1));
            if (safe == 0) return {};
            std::string out = pending.substr(0, safe);
            pending.erase(0, safe);
            return out;
        }
        return {};
    }

    std::string flush() {
        if (hit) return {};
        std::string out = std::move(pending);
        pending.clear();
        return out;
    }

private:
    // Largest offset <= pos that is not in the middle of a UTF-8 sequence
    // (continuation bytes are 0x80..0xBF).
    size_t utf8_floor(size_t pos) const {
        while (pos > 0 && pos < pending.size() &&
               (static_cast<unsigned char>(pending[pos]) & 0xc0) == 0x80) --pos;
        return pos;
    }
};

struct StreamEvent {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<g4::ToolCall> tool_calls;
    bool done = false;
    std::string finish_reason; // "stop" | "length" | "tool_calls" | "error"
    std::string error_message;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t reasoning_tokens = 0;
    std::vector<uint32_t> token_ids; // ids consumed since the previous event (opt-in).
};

// llama.cpp-compatible choice-level "token_ids" array for token-per-timestamp tools.
g4::JsonValue token_ids_json(const std::vector<uint32_t>& ids) {
    g4::JsonValue::Array arr;
    arr.reserve(ids.size());
    for (const uint32_t id : ids) arr.push_back(g4::JsonValue(static_cast<int64_t>(id)));
    return g4::JsonValue(std::move(arr));
}

struct CacheScope {
    std::string authorization_digest;
    std::string user;
    std::string prompt_cache_key;
    bool operator==(const CacheScope&) const = default;
};

struct PendingImage {
    g4::ChatImageSpan span{};
    std::vector<uint8_t> encoded_bytes;
};

struct InferenceJob {
    std::string id;
    std::optional<CacheScope> cache_scope;
    bool is_chat = true;
    bool enable_thinking = false;
    bool started_in_thinking = false;
    uint32_t thinking_budget = 0; // 0 = unlimited when thinking enabled.
    uint32_t max_tokens = 4096;
    uint32_t prompt_token_count = 0; // Preserved after prompt_tokens vector is released post-prefill.
    std::vector<uint32_t> prompt_tokens;
    std::vector<g4::CachedImageSpan> cached_image_spans;
    std::vector<PendingImage> pending_images;
    g4::SamplingOptions sampling{};
    std::vector<g4::ToolDefinition> tools;
    std::vector<std::string> stop_strings;
    // llama.cpp-compatible benchmark controls.
    uint32_t min_tokens = 0;      // suppress EOS-based finish until this many tokens generated.
    bool ignore_eos = false;      // keep generating past EOS (its text stays suppressed).
    bool return_token_ids = false; // attach generated token ids to streamed chunks.

    std::mutex mu;
    std::condition_variable cv;
    std::deque<StreamEvent> events;
    std::atomic<bool> cancelled{false};
    const char* terminal_error = nullptr;

    void push_event(StreamEvent ev) {
        {
            std::lock_guard<std::mutex> lk(mu);
            events.push_back(std::move(ev));
        }
        cv.notify_one();
    }

    void fail(const char* message) {
        {
            std::lock_guard<std::mutex> lk(mu);
            terminal_error = message;
        }
        cv.notify_one();
    }

    StreamEvent wait_event() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return terminal_error || !events.empty(); });
        if (terminal_error) {
            StreamEvent ev;
            ev.done = true;
            ev.finish_reason = "error";
            ev.error_message = terminal_error;
            return ev;
        }
        auto ev = std::move(events.front());
        events.pop_front();
        return ev;
    }
};

struct ServerConfig {
    std::string model_path;
    std::string model_name;
    std::string model_dir;
    std::string mtp_model_path;
    g4::MtpOptions mtp_opts{};
    bool mtp_draft_tokens_set = false;
    bool mtp_tree_set = false;
    bool fast_mode = false;
    std::string mmproj_path;
    std::string mmproj_dir;
    std::string vision_arch_name;
    std::optional<g4::ModelRegistry> registry;
    g4::VisionMode vision_mode = g4::VisionMode::resident;
    uint32_t vision_max_tokens = 280;
    bool vision_max_tokens_set = false;
    uint32_t vision_batch_tokens = 0; // 0 = auto (up to 1120 when VRAM headroom permits)
    bool vision_batch_auto = true;
    uint32_t cpu_threads = 0; // 0 = auto (capped at min(hw_concurrency, 8))
    g4::ImageLimits image_limits{};
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    g4::ModelOptions model_opts{};
    bool kv_pool_auto = false;
    g4::gpu::LinearBackend linear_backend = g4::gpu::LinearBackend::packed4;
    bool default_thinking = false;
    bool default_thinking_explicit = false;
    bool temperature_explicit = false;
    bool top_p_explicit = false;
    bool top_k_explicit = false;
    bool presence_penalty_explicit = false;
    uint32_t default_thinking_budget = 0;
    uint32_t default_max_tokens = 32768;
    bool prefix_cache = true;
    bool shared_prefix_cache = false;
};

std::optional<CacheScope> request_cache_scope(const ServerConfig& cfg, const HttpRequest& req,
                                              const g4::JsonValue& body) {
    if (!cfg.prefix_cache) return std::nullopt;
    std::string_view authorization;
    if (const auto it = req.headers.find("authorization"); it != req.headers.end()) {
        authorization = it->second;
        while (!authorization.empty() && (authorization.back() == ' ' || authorization.back() == '\t'))
            authorization.remove_suffix(1);
    }
    // A loopback listener can serve multiple clients through a local proxy.
    if (authorization.empty() && !cfg.shared_prefix_cache) return std::nullopt;
    return CacheScope{authorization.empty() ? std::string{} : hash_identity_hex(authorization),
                      body.string_or("user"), body.string_or("prompt_cache_key")};
}

uint32_t read_model_embedding_length(const g4::GgufReader& r) {
    if (const auto arch = r.get_string("general.architecture"); arch && !arch->empty()) {
        if (const auto v = r.get_uint(std::string(*arch) + ".embedding_length")) {
            return static_cast<uint32_t>(*v);
        }
    }
    if (const auto v = r.get_uint("gemma4.embedding_length")) {
        return static_cast<uint32_t>(*v);
    }
    return 0u;
}

g4::TokenId close_thinking_token(const g4::Tokenizer& tok) {
    return tok.family() == g4::TokenizerFamily::qwen_bpe
        ? tok.special_token("</think>")
        : tok.special_token("<channel|>");
}

class EngineScheduler {
public:
    EngineScheduler(g4::Model& model, const g4::Tokenizer& tok, const ServerConfig& cfg,
                    g4::VisionEncoder* vision = nullptr)
        : model_(model), tok_(tok), cfg_(cfg), vision_(vision),
          append_only_prefix_cache_(model.inspection().architecture == "qwen4exp"),
          id_close_channel_(close_thinking_token(tok)),
          eos_id_(static_cast<uint32_t>(tok.eos_id())) {
        slots_.resize(cfg.model_opts.sessions);
        slot_caches_.resize(cfg.model_opts.sessions);
        int device = 0;
        if (const auto status = hipGetDevice(&device); status != hipSuccess) {
            throw std::runtime_error(hipGetErrorString(status));
        }
        worker_ = std::thread([this, device]() { run_worker(device); });
    }

    ~EngineScheduler() {
        stop();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stopping_ = true;
        }
        q_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    bool enqueue(std::shared_ptr<InferenceJob> job) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (stopping_ || !model_.healthy() || queue_.size() >= 16) return false;
            queue_.push_back(std::move(job));
        }
        q_cv_.notify_one();
        return true;
    }

    struct HealthSnapshot {
        bool model_healthy = true;
        size_t active = 0;
        size_t queued = 0;
        size_t cached_slots = 0;
        uint32_t reclaimable_pages = 0;
        uint64_t cached_tokens_resident = 0;
        uint64_t cache_hits = 0;
        uint64_t cache_misses = 0;
        uint64_t cached_tokens_total = 0;
        g4::Model::PagedKvStats kv{};
        g4::Model::ElasticStats elastic{};
        g4::Model::ExpertCacheStats ec{};
        g4::MtpStats mtp{};
        g4::Model::VisionArenaStats vision_arena{};
        g4::VisionEncoder::DynamicStats vision_dyn{};
    };

    HealthSnapshot health() {
        HealthSnapshot h;
        h.vision_arena = model_.vision_arena_stats();
        if (vision_) h.vision_dyn = vision_->dynamic_stats();
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            h.queued = queue_.size();
        }
        std::lock_guard<std::mutex> lk(stat_mu_);
        h.model_healthy = !stopping_ && model_.healthy();
        h.active = active_count_;
        h.cached_slots = cached_slots_;
        h.reclaimable_pages = reclaimable_pages_;
        h.cached_tokens_resident = cached_tokens_resident_;
        h.cache_hits = cache_hits_;
        h.cache_misses = cache_misses_;
        h.cached_tokens_total = cached_tokens_total_;
        h.kv = last_kv_stats_;
        h.elastic = last_elastic_stats_;
        h.ec = last_ec_stats_;
        h.mtp = last_mtp_stats_;
        return h;
    }

private:
    struct ActiveSlot {
        std::shared_ptr<InferenceJob> job;
        std::unique_ptr<g4::ChatOutputParser> parser;
        std::unique_ptr<StopBuffer> stop_buf;
        uint32_t next_token = 0;
        uint32_t generated = 0;
        uint32_t cached_tokens = 0;
        std::vector<uint32_t> pending_token_ids; // ids not yet delivered on an event.
        bool force_close_pending = false;
        bool budget_closed = false;
        bool saw_tool_call = false;
        bool needs_first_emit = false;
    };

    struct SlotCache {
        std::optional<CacheScope> scope;
        std::vector<uint32_t> tokens; // Exact tokens currently committed in model_ slot [0..position)
        std::vector<g4::CachedImageSpan> image_spans; // Per-image atomic ranges + 128-bit content hashes
        uint32_t prompt_size = 0;
        std::vector<float> prompt_logits;
        uint64_t last_used_seq = 0;
    };

    g4::Model& model_;
    const g4::Tokenizer& tok_;
    const ServerConfig& cfg_;
    g4::VisionEncoder* vision_ = nullptr; // Shared single VisionEncoder, serialized on worker_ thread.
    const bool append_only_prefix_cache_;
    g4::TokenId id_close_channel_ = -1;
    uint32_t eos_id_;

    std::vector<ActiveSlot> slots_;
    std::vector<SlotCache> slot_caches_;
    g4::PackedImageBatch packed_batch_; // Reused packed patch staging buffer on worker_ thread.
    uint64_t lru_clock_ = 0;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<InferenceJob>> queue_;
    std::atomic<bool> stopping_{false};
    std::shared_ptr<InferenceJob> admitting_job_;

    std::mutex stat_mu_;
    size_t active_count_ = 0;
    size_t cached_slots_ = 0;
    uint32_t reclaimable_pages_ = 0;
    uint64_t cached_tokens_resident_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
    uint64_t cached_tokens_total_ = 0;
    uint64_t completed_since_rebalance_ = 0;
    uint64_t rebalance_count_ = 0;
    g4::Model::PagedKvStats last_kv_stats_{};
    g4::Model::ElasticStats last_elastic_stats_{};
    g4::Model::ExpertCacheStats last_ec_stats_{};
    g4::MtpStats last_mtp_stats_{};
    std::thread worker_;

    void run_worker(int device) {
        const char* end_message = "server is shutting down";
        try {
            if (const auto status = hipSetDevice(device); status != hipSuccess) {
                throw std::runtime_error(hipGetErrorString(status));
            }
            run_loop();
        } catch (const std::exception& e) {
            end_message = "inference worker failed";
            std::fprintf(stderr, "failnot-server: inference worker failed: %s\n", e.what());
        } catch (...) {
            end_message = "inference worker failed";
            std::fputs("failnot-server: inference worker failed\n", stderr);
        }
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stopping_ = true;
            for (auto& job : queue_) job->fail(end_message);
            queue_.clear();
        }
        if (admitting_job_) {
            admitting_job_->fail(end_message);
            admitting_job_.reset();
        }
        for (auto& slot : slots_) {
            if (slot.job) slot.job->fail(end_message);
            slot = ActiveSlot{};
        }
        std::lock_guard<std::mutex> lk(stat_mu_);
        active_count_ = 0;
    }

    static uint32_t common_prefix_len(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        const size_t lim = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < lim && a[i] == b[i]) ++i;
        return static_cast<uint32_t>(i);
    }

    bool can_extend_cached_position(uint32_t slot, uint32_t position) const {
        // Admission requires a nonempty suffix and a prompt shorter than context.
        return position + 1u < cfg_.model_opts.context && model_.can_truncate(slot, position);
    }

    uint32_t reusable_prefix(uint32_t slot, const InferenceJob& job) const {
        const auto& cache = slot_caches_[slot];
        if (!job.cache_scope || cache.scope != job.cache_scope || cache.prompt_logits.empty() ||
            cache.tokens.size() != model_.position(slot)) return 0;

        const uint32_t prompt_size = static_cast<uint32_t>(job.prompt_tokens.size());
        if (cache.image_spans.empty() && job.cached_image_spans.empty()) {
            const uint32_t common = common_prefix_len(cache.tokens, job.prompt_tokens);
            if (common == prompt_size && cache.prompt_size == prompt_size &&
                model_.can_truncate(slot, prompt_size)) return prompt_size;

            // Qwen4 recurrent state can continue from the committed position without a rollback.
            if (append_only_prefix_cache_ && common == cache.tokens.size() && common < prompt_size &&
                can_extend_cached_position(slot, common)) return common;

            // Prefill kernels can change with chunk shape. Only reuse full chunks
            // that were nonfinal in both executions, and keep overlapped pairs intact.
            const auto& opts = cfg_.model_opts;
            uint32_t block = opts.prefill_backend == g4::PrefillBackend::sequential ? 1 : opts.prefill_chunk;
            if (model_.inspection().second_lane_bytes && std::max(cache.prompt_size, prompt_size) >= 2 * block)
                block *= 2;
            const uint32_t prefix = std::min({common, cache.prompt_size - 1, prompt_size - 1}) / block * block;
            return prefix && model_.can_truncate(slot, prefix) ? prefix : 0;
        }

        // Multimodal prefix matching: enforce 128-bit image content hash equality, media kind,
        // grid dimensions, and atomic span bounds so two different same-resolution images or
        // mismatched grids never collide, and never truncate inside an image span.
        const uint32_t safe_exact = g4::safe_multimodal_prefix_match(
            cache.tokens, cache.image_spans, job.prompt_tokens, job.cached_image_spans, prompt_size);
        if (safe_exact == prompt_size && cache.prompt_size == prompt_size &&
            model_.can_truncate(slot, prompt_size)) return prompt_size;

        // Qwen4 recurrent state (GDN/PLE) is append-only: reuse ONLY when every cached media
        // span matches strictly and we continue from the exact committed position without rollback.
        if (append_only_prefix_cache_) {
            if (safe_exact == cache.tokens.size() && safe_exact < prompt_size &&
                can_extend_cached_position(slot, safe_exact)) {
                return safe_exact;
            }
            return 0;
        }

        const auto& opts = cfg_.model_opts;
        const uint32_t chunk = opts.prefill_backend == g4::PrefillBackend::sequential ? 1 : opts.prefill_chunk;
        const bool has_second_lane = model_.inspection().second_lane_bytes > 0;
        const uint32_t prefix = g4::safe_multimodal_chunk_aligned_prefix(
            cache.tokens, cache.prompt_size, cache.image_spans,
            job.prompt_tokens, job.cached_image_spans, chunk, has_second_lane,
            model_.multimodal_staging_capacity());
        return prefix && model_.can_truncate(slot, prefix) ? prefix : 0;
    }

    static void reset_slot_cache(SlotCache& sc) noexcept {
        sc.scope.reset();
        std::vector<uint32_t>().swap(sc.tokens);
        std::vector<g4::CachedImageSpan>().swap(sc.image_spans);
        std::vector<float>().swap(sc.prompt_logits);
        sc.prompt_size = 0;
        sc.last_used_seq = 0;
    }

    static void release_job_prompt_buffers(InferenceJob& job) noexcept {
        std::vector<uint32_t>().swap(job.prompt_tokens);
        std::vector<g4::CachedImageSpan>().swap(job.cached_image_spans);
        std::vector<PendingImage>().swap(job.pending_images);
    }

    bool evict_slot(uint32_t idx) {
        bool ok = true;
        try {
            model_.reset(idx);
        } catch (...) {
            ok = false;
        }
        reset_slot_cache(slot_caches_[idx]);
        return ok;
    }

    bool evict_one_idle_slot(int exclude_slot = -1) {
        const auto kv_before = model_.paged_kv_stats();
        std::vector<bool> tried(slots_.size(), false);
        while (true) {
            int victim = -1;
            uint64_t oldest_lru = UINT64_MAX;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (tried[i] || static_cast<int>(i) == exclude_slot || slots_[i].job) continue;
                const bool holds_data = kv_before.enabled
                    ? (i < kv_before.session_pages.size() && kv_before.session_pages[i] > 0)
                    : !slot_caches_[i].tokens.empty();
                if (!holds_data) continue;
                if (victim < 0 || slot_caches_[i].last_used_seq < oldest_lru) {
                    victim = static_cast<int>(i);
                    oldest_lru = slot_caches_[i].last_used_seq;
                }
            }
            if (victim < 0) return false;
            tried[victim] = true;
            const bool ok = evict_slot(static_cast<uint32_t>(victim));
            update_stats();
            if (!ok) continue;
            if (kv_before.enabled) {
                const auto kv_after = model_.paged_kv_stats();
                if (kv_after.free_pages > kv_before.free_pages) return true;
                continue;
            }
            return true;
        }
    }

    void update_stats() {
        size_t act = 0;
        size_t cached_sl = 0;
        uint32_t reclaim_pages = 0;
        uint64_t cached_tok_res = 0;
        auto kv = model_.paged_kv_stats();
        auto el = model_.elastic_stats();
        auto ec = model_.expert_cache_stats();
        auto mtp = model_.mtp_stats();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].job) {
                ++act;
            } else if (!slot_caches_[i].tokens.empty()) {
                ++cached_sl;
                cached_tok_res += slot_caches_[i].tokens.size();
                if (kv.enabled && i < kv.session_pages.size()) {
                    reclaim_pages += kv.session_pages[i];
                }
            }
        }
        std::lock_guard<std::mutex> lk(stat_mu_);
        active_count_ = act;
        cached_slots_ = cached_sl;
        reclaimable_pages_ = reclaim_pages;
        cached_tokens_resident_ = cached_tok_res;
        last_kv_stats_ = std::move(kv);
        last_elastic_stats_ = el;
        last_ec_stats_ = std::move(ec);
        last_mtp_stats_ = mtp;
    }

    void finish_slot(uint32_t idx, const std::string& reason, const std::string& err_msg = "") {
        auto& sl = slots_[idx];
        if (!sl.job) return;
        StreamEvent ev;
        if (sl.parser) {
            auto rem = sl.parser->finish();
            ev.reasoning_delta = std::move(rem.reasoning);
            std::string c = std::move(rem.content);
            if (sl.stop_buf) {
                std::string flushed = sl.stop_buf->push(c);
                flushed += sl.stop_buf->flush();
                ev.content_delta = std::move(flushed);
            } else {
                ev.content_delta = std::move(c);
            }
            if (!rem.tool_calls.empty()) {
                sl.saw_tool_call = true;
                ev.tool_calls = std::move(rem.tool_calls);
            }
            ev.reasoning_tokens = sl.parser->thinking_tokens();
        }
        ev.done = true;
        ev.finish_reason = (reason == "stop" && sl.saw_tool_call) ? "tool_calls" : reason;
        ev.error_message = err_msg;
        ev.prompt_tokens = sl.job->prompt_token_count;
        ev.cached_tokens = sl.cached_tokens;
        ev.completion_tokens = sl.generated;
        ev.token_ids.swap(sl.pending_token_ids);
        sl.job->push_event(std::move(ev));

        auto& cache = slot_caches_[idx];
        const uint32_t position = model_.position(idx);
        if (reason == "error" || !cache.scope || cache.prompt_logits.empty() || cache.tokens.size() != position ||
            (append_only_prefix_cache_ && !model_.can_truncate(idx, cache.prompt_size) &&
             !can_extend_cached_position(idx, position))) {
            (void)evict_slot(idx);
        } else {
            cache.last_used_seq = ++lru_clock_;
        }
        sl = ActiveSlot{};
        ++completed_since_rebalance_;
        update_stats();
    }

    bool is_eos(uint32_t token) const {
        return token == eos_id_ || (tok_.family() == g4::TokenizerFamily::qwen_bpe &&
                                    tok_.is_end_of_generation(static_cast<g4::TokenId>(token)));
    }

    bool should_stop(const ActiveSlot& slot, uint32_t token) const {
        if (is_eos(token)) {
            return !slot.job->ignore_eos && slot.generated >= slot.job->min_tokens;
        }
        return model_.is_stop(token);
    }

    // Processes one generated token for an active slot; returns true if slot finished.
    bool consume_generated_token(uint32_t idx, uint32_t tok_id) {
        auto& sl = slots_[idx];
        auto& job = *sl.job;
        if (job.cancelled.load()) {
            finish_slot(idx, "stop");
            return true;
        }
        if (should_stop(sl, tok_id)) {
            finish_slot(idx, "stop");
            return true;
        }
        ++sl.generated;
        if (job.return_token_ids) sl.pending_token_ids.push_back(tok_id);

        StreamEvent ev;
        if (!is_eos(tok_id)) {
            if (job.is_chat) {
                auto d = sl.parser->push(g4::TokenId(tok_id));
                ev.reasoning_delta = std::move(d.reasoning);
                ev.content_delta = sl.stop_buf->push(d.content);
                if (!d.tool_calls.empty()) {
                    sl.saw_tool_call = true;
                    ev.tool_calls = std::move(d.tool_calls);
                }
            } else {
                auto d = sl.parser->push(g4::TokenId(tok_id));
                ev.content_delta = sl.stop_buf->push(d.content);
            }
        }
        // SSE contract (llama.cpp/benchy): every event that emits text must carry the
        // ids of all consumed-but-unreported tokens. Keep ids pending until text
        // actually surfaces, so a later stop-buffer flush never emits a text chunk
        // whose ids were already consumed by an earlier ids-only event.
        const bool has_text = !ev.reasoning_delta.empty() || !ev.content_delta.empty() ||
                              !ev.tool_calls.empty();
        if (has_text) ev.token_ids.swap(sl.pending_token_ids);

        const bool stop_hit = sl.stop_buf->hit;
        if (has_text) {
            job.push_event(std::move(ev));
        }

        if (stop_hit) {
            finish_slot(idx, "stop");
            return true;
        }
        if (sl.generated >= job.max_tokens || model_.position(idx) + 1 >= cfg_.model_opts.context) {
            finish_slot(idx, "length");
            return true;
        }

        // Check thinking budget: if exceeded while still inside thinking channel, schedule
        // a force-close (<channel|>) right after committing this token.
        if (job.is_chat && job.enable_thinking && job.thinking_budget > 0 && !sl.budget_closed &&
            sl.parser->in_thinking() && sl.parser->thinking_tokens() >= job.thinking_budget) {
            sl.budget_closed = true;
            sl.force_close_pending = true;
        }

        sl.next_token = tok_id;
        return false;
    }

    // Processes a burst of speculative tokens from step_burst() in a single event lock/notify,
    // keeping KV state and prefix cache 100% consistent if stopped early mid-burst.
    bool consume_generated_burst(uint32_t idx, uint32_t input_tok, uint32_t pos0,
                                 std::span<const uint32_t> burst) {
        auto& sl = slots_[idx];
        auto& job = *sl.job;
        auto& sc = slot_caches_[idx];
        const bool track_cache = sc.scope && !sc.prompt_logits.empty();

        StreamEvent ev;
        bool finished = false;
        std::string finish_reason;
        uint32_t consumed_count = 0;

        for (size_t k = 0; k < burst.size(); ++k) {
            const uint32_t tok_id = burst[k];
            const uint32_t kv_in_tok = (k == 0) ? input_tok : burst[k - 1];
            if (track_cache) sc.tokens.push_back(kv_in_tok);
            consumed_count = static_cast<uint32_t>(k + 1);
            const uint32_t logical_pos = pos0 + consumed_count;

            if (job.cancelled.load()) {
                finished = true;
                finish_reason = "stop";
                break;
            }
            if (should_stop(sl, tok_id)) {
                finished = true;
                finish_reason = "stop";
                break;
            }
            ++sl.generated;
            if (job.return_token_ids) sl.pending_token_ids.push_back(tok_id);

            if (!is_eos(tok_id)) {
                auto d = sl.parser->push(g4::TokenId(tok_id));
                if (job.is_chat) {
                    ev.reasoning_delta += d.reasoning;
                    ev.content_delta += sl.stop_buf->push(d.content);
                    if (!d.tool_calls.empty()) {
                        sl.saw_tool_call = true;
                        for (auto& tc : d.tool_calls) ev.tool_calls.push_back(std::move(tc));
                    }
                } else {
                    ev.content_delta += sl.stop_buf->push(d.content);
                }
            }

            if (sl.stop_buf->hit) {
                finished = true;
                finish_reason = "stop";
                break;
            }
            if (sl.generated >= job.max_tokens || logical_pos + 1 >= cfg_.model_opts.context) {
                finished = true;
                finish_reason = "length";
                break;
            }
            if (job.is_chat && job.enable_thinking && job.thinking_budget > 0 && !sl.budget_closed &&
                sl.parser->in_thinking() && sl.parser->thinking_tokens() >= job.thinking_budget) {
                sl.budget_closed = true;
                sl.force_close_pending = true;
                sl.next_token = tok_id;
                break;
            }
            sl.next_token = tok_id;
        }

        // Discard any post-stop buffered tokens from KV so position & prefix cache stay exact.
        if (consumed_count < burst.size()) {
            const uint32_t target_pos = pos0 + consumed_count;
            if (model_.position(idx) > target_pos && model_.can_truncate(idx, target_pos)) {
                model_.truncate(idx, target_pos);
            }
        }

        // SSE contract (llama.cpp/benchy): attach all ids consumed since the previous
        // text-bearing event, and never emit a text chunk without ids.
        const bool has_text = !ev.reasoning_delta.empty() || !ev.content_delta.empty() ||
                              !ev.tool_calls.empty();
        if (has_text) {
            ev.token_ids.swap(sl.pending_token_ids);
            job.push_event(std::move(ev));
        }
        if (finished) {
            finish_slot(idx, finish_reason);
            return true;
        }
        return false;
    }

    void try_admit_queued() {
        while (true) {
            bool has_idle_slot = false;
            for (const auto& s : slots_) {
                if (!s.job) { has_idle_slot = true; break; }
            }
            if (!has_idle_slot) return;

            auto& job = admitting_job_;
            int best_slot = -1;
            uint32_t best_hit = 0;
            uint32_t need_pages = 0;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                while (!queue_.empty() && queue_.front()->cancelled.load()) {
                    release_job_prompt_buffers(*queue_.front());
                    queue_.pop_front();
                }
                if (stopping_ || queue_.empty()) return;

                const auto& front_tokens = queue_.front()->prompt_tokens;
                if (front_tokens.empty() || front_tokens.size() >= cfg_.model_opts.context) {
                    job = std::move(queue_.front());
                    queue_.pop_front();
                    release_job_prompt_buffers(*job);
                    StreamEvent ev;
                    ev.done = true;
                    ev.finish_reason = "error";
                    ev.error_message = "prompt length out of context range";
                    job->push_event(std::move(ev));
                    job.reset();
                    continue;
                }

                // Choose the idle slot with the longest valid prefix cache match within
                // the same tenant cache namespace; on a miss, prefer an empty slot first,
                // then the oldest LRU cached slot.
                bool best_is_empty = false;
                uint64_t best_lru = UINT64_MAX;
                for (size_t i = 0; i < slots_.size(); ++i) {
                    if (slots_[i].job) continue;
                    const uint32_t hit = reusable_prefix(static_cast<uint32_t>(i), *queue_.front());
                    const bool is_empty = slot_caches_[i].tokens.empty();
                    const uint64_t lru = slot_caches_[i].last_used_seq;
                    bool better = false;
                    if (best_slot < 0) {
                        better = true;
                    } else if (hit != best_hit) {
                        better = (hit > best_hit);
                    } else if (hit == 0 && is_empty != best_is_empty) {
                        better = is_empty;
                    } else {
                        better = (lru < best_lru);
                    }
                    if (better) {
                        best_slot = static_cast<int>(i);
                        best_hit = hit;
                        best_is_empty = is_empty;
                        best_lru = lru;
                    }
                }

                // Check paged KV availability including reclaimable idle-slot pages.
                const auto kv = model_.paged_kv_stats();
                if (kv.enabled) {
                    need_pages = g4::kv_pages_for_tokens(static_cast<uint32_t>(front_tokens.size()) + 1);
                    if (need_pages > kv.total_pages) {
                        job = std::move(queue_.front());
                        queue_.pop_front();
                        release_job_prompt_buffers(*job);
                        StreamEvent ev;
                        ev.done = true;
                        ev.finish_reason = "error";
                        ev.error_message = "prompt exceeds total paged KV pool capacity";
                        job->push_event(std::move(ev));
                        job.reset();
                        continue;
                    }
                    uint32_t reclaimable = kv.session_pages[best_slot];
                    for (size_t i = 0; i < slots_.size(); ++i) {
                        if (static_cast<int>(i) == best_slot || slots_[i].job) continue;
                        reclaimable += kv.session_pages[i];
                    }
                    if (need_pages > kv.free_pages + reclaimable) {
                        bool any_active = false;
                        for (const auto& s : slots_) if (s.job) { any_active = true; break; }
                        if (any_active) return; // Wait for an active request to finish and release pages.
                    }
                }
                job = std::move(queue_.front());
                queue_.pop_front();
            }

            const uint32_t sidx = static_cast<uint32_t>(best_slot);
            bool device_encode_pending = false;
            struct AsyncEncodeGuard {
                hipStream_t stream = nullptr;
                bool* pending = nullptr;
                ~AsyncEncodeGuard() {
                    if (pending && *pending) {
                        (void)hipStreamSynchronize(stream);
                        *pending = false;
                    }
                }
            } async_encode_guard{model_.execution_stream(), &device_encode_pending};
            try {
                if (cfg_.model_opts.effective_paged_kv()) {
                    while (true) {
                        const auto kv = model_.paged_kv_stats();
                        if (!kv.enabled || kv.free_pages + kv.session_pages[sidx] >= need_pages) break;
                        if (!evict_one_idle_slot(static_cast<int>(sidx))) break;
                    }
                }

                if (best_hit > 0) {
                    const auto kept = std::span<const uint32_t>(job->prompt_tokens).first(best_hit);
                    model_.truncate(sidx, best_hit, kept);
                    slot_caches_[sidx].tokens.resize(best_hit);
                    auto& kept_imgs = slot_caches_[sidx].image_spans;
                    kept_imgs.erase(
                        std::remove_if(kept_imgs.begin(), kept_imgs.end(),
                                       [best_hit](const g4::CachedImageSpan& sp) { return sp.chunk_end() > best_hit; }),
                        kept_imgs.end());
                    std::lock_guard<std::mutex> lk(stat_mu_);
                    ++cache_hits_;
                    cached_tokens_total_ += best_hit;
                } else {
                    model_.reset(sidx);
                    reset_slot_cache(slot_caches_[sidx]);
                    std::lock_guard<std::mutex> lk(stat_mu_);
                    ++cache_misses_;
                }

                // Encode ONLY images not already covered by the prefix cache hit (soft_end > best_hit).
                // Images covered by best_hit skip BOTH pixel decoding and ViT execution.
                // Uncached images are greedily packed up to (max_patches, max_batch_soft_tokens),
                // decoded in parallel under a 256 MiB in-flight RGB RAM budget, and run through
                // VisionEncoder::encode_images_*(). Earlier batches materialize compact host embeddings;
                // the final batch (including single-image and 1-batch multi-image requests) stays
                // zero-copy device-resident in proj_out_fp32_off until prefill_multimodal() completes.
                std::vector<std::vector<float>> encoded_embeddings;
                std::vector<g4::ImageEmbeddingSpan> suffix_image_spans;
                if (!job->pending_images.empty()) {
                    if (!vision_) throw std::runtime_error("vision encoder not loaded");
                    std::vector<size_t> uncached_indices;
                    uncached_indices.reserve(job->pending_images.size());
                    for (size_t i = 0; i < job->pending_images.size(); ++i) {
                        if (job->pending_images[i].span.soft_end() <= best_hit) {
                            std::vector<uint8_t>().swap(job->pending_images[i].encoded_bytes);
                        } else {
                            uncached_indices.push_back(i);
                        }
                    }

                    if (!uncached_indices.empty()) {
                        g4::ImagePreprocessOptions popts;
                        popts.max_soft_tokens = cfg_.vision_max_tokens;
                        popts.patch_size = vision_->config().patch_size;
                        popts.pooling_kernel = vision_->config().pooling_kernel_size;
                        popts.mean = vision_->config().image_mean;
                        popts.std_dev = vision_->config().image_std;
                        popts.max_threads = cfg_.cpu_threads;
                        const hipStream_t exec_stream = model_.execution_stream();
                        const auto& vinsp = vision_->inspection();
                        const uint32_t pool_area = popts.pooling_kernel * popts.pooling_kernel;
                        const uint32_t patch_dim = 3u * popts.patch_size * popts.patch_size;

                        // Partition uncached images into capacity-filling batches respecting BOTH
                        // max_patches and max_batch_soft_tokens.
                        std::vector<std::pair<size_t, size_t>> batches;
                        for (size_t start = 0; start < uncached_indices.size(); ) {
                            uint64_t sum_patches = 0;
                            uint64_t sum_soft = 0;
                            size_t end = start;
                            while (end < uncached_indices.size()) {
                                const uint32_t soft_i = job->pending_images[uncached_indices[end]].span.soft_token_count;
                                const uint64_t patches_i = uint64_t(soft_i) * pool_area;
                                if (end > start &&
                                    (sum_patches + patches_i > vinsp.max_patches ||
                                     sum_soft + soft_i > vinsp.max_batch_soft_tokens)) {
                                    break;
                                }
                                sum_patches += patches_i;
                                sum_soft += soft_i;
                                ++end;
                            }
                            batches.emplace_back(start, end);
                            start = end;
                        }

                        const bool dyn_vision = vision_->is_dynamic();
                        suffix_image_spans.reserve(uncached_indices.size());
                        if (dyn_vision) {
                            encoded_embeddings.reserve(batches.size());
                        } else if (batches.size() > 1) {
                            encoded_embeddings.reserve(batches.size() - 1);
                        }

                        // Destruction order is critical: v_mount MUST unmount (syncing exec_stream)
                        // BEFORE v_lease unmaps vision_va_ and restores borrowed MoE experts.
                        g4::Model::ScopedVisionArena v_lease;
                        g4::ScopedVisionMount v_mount;

                        for (size_t bi = 0; bi < batches.size(); ++bi) {
                            const size_t b_start = batches[bi].first;
                            const size_t b_end = batches[bi].second;
                            const size_t b_cnt = b_end - b_start;
                            const bool is_last_batch = (bi + 1 == batches.size());

                            std::vector<std::span<const uint8_t>> batch_encoded;
                            batch_encoded.reserve(b_cnt);
                            for (size_t u = b_start; u < b_end; ++u) {
                                batch_encoded.emplace_back(job->pending_images[uncached_indices[u]].encoded_bytes);
                            }

                            if (vision_->config().arch == g4::VisionArch::qwen3vl_merger) {
                                g4::preprocess_qwen4_images_parallel(
                                    batch_encoded, popts, cfg_.image_limits, packed_batch_);
                            } else {
                                g4::preprocess_gemma4_images_parallel(
                                    batch_encoded, popts, cfg_.image_limits, packed_batch_);
                            }
                            for (size_t u = b_start; u < b_end; ++u) {
                                std::vector<uint8_t>().swap(job->pending_images[uncached_indices[u]].encoded_bytes);
                            }

                            std::vector<g4::PatchInput> patch_inputs(b_cnt);
                            for (size_t k = 0; k < b_cnt; ++k) {
                                const auto& pimg = job->pending_images[uncached_indices[b_start + k]];
                                const auto& geom = packed_batch_.geometries[k];
                                if (geom.soft_token_count != pimg.span.soft_token_count) {
                                    throw std::runtime_error("vision preprocess soft token count mismatch");
                                }
                                const uint32_t poff = packed_batch_.patch_offsets[k];
                                patch_inputs[k].patches = packed_batch_.patches.data() + size_t(poff) * patch_dim;
                                patch_inputs[k].pos_x = packed_batch_.pos_x.data() + poff;
                                patch_inputs[k].pos_y = packed_batch_.pos_y.data() + poff;
                                patch_inputs[k].grid_w = geom.grid_w;
                                patch_inputs[k].grid_h = geom.grid_h;
                                patch_inputs[k].patch_count = geom.patch_count;
                            }

                            if (dyn_vision && !v_lease.active()) {
                                v_lease = model_.acquire_vision_arena(vision_->dynamic_arena_bytes(), exec_stream);
                                v_mount = g4::ScopedVisionMount(*vision_, v_lease.device_ptr(), v_lease.bytes(), exec_stream);
                            }

                            std::vector<uint32_t> soft_offs, soft_cnts;
                            if (is_last_batch && !dyn_vision) {
                                const float* dev_base = vision_->encode_images_device(
                                    patch_inputs, exec_stream, soft_offs, soft_cnts);
                                device_encode_pending = true;
                                for (size_t k = 0; k < b_cnt; ++k) {
                                    const auto& pimg = job->pending_images[uncached_indices[b_start + k]];
                                    const auto& geom = packed_batch_.geometries[k];
                                    if (soft_cnts[k] != pimg.span.soft_token_count) {
                                        throw std::runtime_error("vision encode soft token count mismatch");
                                    }
                                    g4::ImageEmbeddingSpan espan;
                                    espan.token_offset = pimg.span.soft_token_offset - best_hit;
                                    espan.token_count = pimg.span.soft_token_count;
                                    espan.embedding_dim = vinsp.projection_dim;
                                    espan.host_embeddings = nullptr;
                                    espan.device_embeddings = dev_base + size_t(soft_offs[k]) * vinsp.projection_dim;
                                    espan.kind = pimg.span.kind;
                                    espan.grid_t = 1u;
                                    espan.grid_h = geom.grid_h / popts.pooling_kernel;
                                    espan.grid_w = geom.grid_w / popts.pooling_kernel;
                                    suffix_image_spans.push_back(espan);
                                }
                            } else {
                                encoded_embeddings.push_back(vision_->encode_images_host(
                                    patch_inputs, exec_stream, &soft_offs, &soft_cnts));
                                const float* host_base = encoded_embeddings.back().data();
                                for (size_t k = 0; k < b_cnt; ++k) {
                                    const auto& pimg = job->pending_images[uncached_indices[b_start + k]];
                                    const auto& geom = packed_batch_.geometries[k];
                                    if (soft_cnts[k] != pimg.span.soft_token_count) {
                                        throw std::runtime_error("vision encode soft token count mismatch");
                                    }
                                    g4::ImageEmbeddingSpan espan;
                                    espan.token_offset = pimg.span.soft_token_offset - best_hit;
                                    espan.token_count = pimg.span.soft_token_count;
                                    espan.embedding_dim = vinsp.projection_dim;
                                    espan.host_embeddings = host_base + size_t(soft_offs[k]) * vinsp.projection_dim;
                                    espan.kind = pimg.span.kind;
                                    espan.grid_t = 1u;
                                    espan.grid_h = geom.grid_h / popts.pooling_kernel;
                                    espan.grid_w = geom.grid_w / popts.pooling_kernel;
                                    suffix_image_spans.push_back(espan);
                                }
                            }
                        }
                        v_mount.reset();
                        v_lease.reset();
                    }
                    std::vector<PendingImage>().swap(job->pending_images);
                }

                model_.set_session_sampling(sidx, job->sampling);
                const auto suffix = std::span<const uint32_t>(job->prompt_tokens).subspan(best_hit);
                auto& cache = slot_caches_[sidx];
                const bool single_token_prompt = job->prompt_tokens.size() == 1;
                const bool keep_prefix_cache = job->cache_scope.has_value() && !single_token_prompt;
                if (keep_prefix_cache) {
                    cache.prompt_logits.resize(tok_.vocab_size());
                } else {
                    std::vector<float>().swap(cache.prompt_logits);
                }
                uint32_t first_tok;
                if (single_token_prompt) {
                    first_tok = model_.step(sidx, suffix.front());
                } else if (suffix.empty()) {
                    first_tok = model_.sample_prefill_logits(sidx, cache.prompt_logits);
                } else if (!suffix_image_spans.empty()) {
                    first_tok = model_.prefill_multimodal(sidx, suffix, suffix_image_spans, cache.prompt_logits);
                    device_encode_pending = false; // prefill_multimodal synchronizes execution_stream before returning.
                } else {
                    first_tok = model_.prefill(sidx, suffix, cache.prompt_logits);
                }
                // Release temporary host vision embeddings immediately after prefill.
                std::vector<std::vector<float>>().swap(encoded_embeddings);

                cache.scope = job->cache_scope;
                cache.prompt_size = job->prompt_token_count;
                if (keep_prefix_cache) {
                    cache.tokens = std::move(job->prompt_tokens);
                    cache.image_spans = std::move(job->cached_image_spans);
                } else {
                    std::vector<uint32_t>().swap(cache.tokens);
                    std::vector<g4::CachedImageSpan>().swap(cache.image_spans);
                }
                // Free job prompt vectors immediately so duplicate 256K-token buffers are never held during decode.
                release_job_prompt_buffers(*job);
                cache.last_used_seq = ++lru_clock_;

                auto& sl = slots_[sidx];
                sl.job = job;
                sl.parser = std::make_unique<g4::ChatOutputParser>(
                    tok_, job->started_in_thinking, std::move(job->tools), job->is_chat, "call_" + job->id + "_");
                sl.stop_buf = std::make_unique<StopBuffer>(std::move(job->stop_strings));
                sl.generated = 0;
                sl.cached_tokens = best_hit;
                sl.force_close_pending = false;
                sl.budget_closed = false;
                sl.saw_tool_call = false;
                update_stats();

                if (job->max_tokens == 0) {
                    finish_slot(sidx, "length");
                } else {
                    (void)consume_generated_token(sidx, first_tok);
                }
            } catch (const std::exception& e) {
                if (device_encode_pending) {
                    (void)hipStreamSynchronize(model_.execution_stream());
                    device_encode_pending = false;
                }
                release_job_prompt_buffers(*job);
                evict_slot(sidx);
                slots_[sidx] = ActiveSlot{};
                StreamEvent ev;
                ev.done = true;
                ev.finish_reason = "error";
                ev.error_message = e.what();
                job->push_event(std::move(ev));
                update_stats();
            }
            job.reset();
        }
    }

    void run_loop() {
        update_stats();
        while (!stopping_) {
            try_admit_queued();
            if (stopping_) break;

            // Check for any force-close thinking budget transitions or cancelled slots.
            std::vector<uint32_t> candidates;
            candidates.reserve(slots_.size());
            for (uint32_t i = 0; i < slots_.size(); ++i) {
                auto& sl = slots_[i];
                if (!sl.job) continue;
                if (sl.job->cancelled.load()) {
                    finish_slot(i, "stop");
                    continue;
                }
                const uint32_t cur_pos = model_.position(i);
                if (cur_pos + 1 >= cfg_.model_opts.context) {
                    finish_slot(i, "length");
                    continue;
                }
                candidates.push_back(i);
            }

            std::vector<g4::DecodeInput> batch;
            std::vector<uint32_t> batch_slots;
            std::vector<bool> is_force_commit;
            std::vector<uint32_t> batch_max_rem;
            uint32_t reserved_pages_in_batch = 0;
            const bool paged_kv_enabled = cfg_.model_opts.effective_paged_kv();
            const bool single_candidate = (candidates.size() == 1);
            const uint32_t max_verify_batch = (model_.hidden_dim() == 2816u) ? 8u : 16u;
            g4::Model::PagedKvStats kv_stats{};
            bool kv_stats_loaded = false;
            auto ensure_kv_stats = [&]() -> const g4::Model::PagedKvStats& {
                if (!kv_stats_loaded) {
                    kv_stats = model_.paged_kv_stats();
                    kv_stats_loaded = true;
                }
                return kv_stats;
            };
            for (const uint32_t i : candidates) {
                auto& sl = slots_[i];
                const auto& job = *sl.job;
                const uint32_t cur_pos = model_.position(i);
                const uint32_t ctx_headroom = cfg_.model_opts.context - cur_pos;
                const uint32_t ctx_rem = (ctx_headroom > 1u) ? (ctx_headroom - 1u) : 1u;
                const uint32_t out_rem = (job.max_tokens > sl.generated)
                    ? (job.max_tokens - sl.generated) : 1u;
                uint32_t step_max_rem = std::min(out_rem, ctx_rem);
                if (job.is_chat && job.enable_thinking && job.thinking_budget > 0 && !sl.budget_closed &&
                    sl.parser && sl.parser->in_thinking()) {
                    const uint32_t think_rem = (job.thinking_budget > sl.parser->thinking_tokens())
                        ? (job.thinking_budget - sl.parser->thinking_tokens()) : 1u;
                    step_max_rem = std::min(step_max_rem, think_rem);
                }
                if (!single_candidate) {
                    // Multi-session ticks execute step_batch (1 token/session); clamping step_max_rem
                    // also keeps single-slot fallback safe if another candidate hits KV OOM below.
                    step_max_rem = 1u;
                }

                if (paged_kv_enabled && ensure_kv_stats().enabled) {
                    const uint32_t cur_pages = kv_stats.session_pages[i];
                    uint32_t max_step_tokens = 1u;
                    if (model_.has_mtp() && !sl.force_close_pending && step_max_rem >= 2u && cur_pos > 0u) {
                        const bool use_tree_path = job.sampling.is_greedy() &&
                                                   cfg_.mtp_opts.use_tree &&
                                                   cfg_.mtp_opts.draft_tokens >= 2u &&
                                                   ctx_headroom >= 3u &&
                                                   step_max_rem >= 3u;
                        if (use_tree_path) {
                            if (cfg_.mtp_opts.min_prob == 0.0f && ctx_headroom >= max_verify_batch) {
                                max_step_tokens = max_verify_batch;
                            } else {
                                max_step_tokens = std::min({cfg_.mtp_opts.draft_tokens + 1u,
                                                            max_verify_batch,
                                                            ctx_headroom});
                            }
                        } else {
                            max_step_tokens = std::min({cfg_.mtp_opts.draft_tokens + 1u,
                                                        max_verify_batch,
                                                        ctx_headroom,
                                                        step_max_rem});
                        }
                    }
                    const uint32_t need_pages = g4::kv_pages_for_tokens(
                        std::min<uint32_t>(cfg_.model_opts.context, cur_pos + max_step_tokens));
                    const uint32_t extra = (need_pages > cur_pages) ? (need_pages - cur_pages) : 0;
                    if (extra > 0) {
                        while (kv_stats.free_pages < reserved_pages_in_batch + extra) {
                            if (!evict_one_idle_slot()) break;
                            kv_stats = model_.paged_kv_stats();
                        }
                        if (kv_stats.free_pages < reserved_pages_in_batch + extra) {
                            if (max_step_tokens > 1u) {
                                // Gracefully downgrade speculative burst to a 1-token target step
                                // before ever terminating early when >= 1 KV slot is available.
                                step_max_rem = 1u;
                                const uint32_t need_pages_1 = g4::kv_pages_for_tokens(
                                    std::min<uint32_t>(cfg_.model_opts.context, cur_pos + 1u));
                                const uint32_t extra_1 = (need_pages_1 > cur_pages) ? (need_pages_1 - cur_pages) : 0;
                                if (kv_stats.free_pages < reserved_pages_in_batch + extra_1) {
                                    finish_slot(i, "length");
                                    kv_stats_loaded = false;
                                    continue;
                                }
                                reserved_pages_in_batch += extra_1;
                            } else {
                                finish_slot(i, "length");
                                kv_stats_loaded = false;
                                continue;
                            }
                        } else {
                            reserved_pages_in_batch += extra;
                        }
                    }
                }
                batch.push_back({i, sl.next_token});
                batch_slots.push_back(i);
                is_force_commit.push_back(sl.force_close_pending);
                batch_max_rem.push_back(step_max_rem);
            }

            if (batch.empty()) {
                // Global quiescent point: all sessions are idle and no GPU kernels are in flight.
                const auto reclaim_deadline = model_.elastic_reclaim_deadline();
                const bool waiting_for_reclaim = reclaim_deadline &&
                    std::chrono::steady_clock::now() < *reclaim_deadline;
                if (reclaim_deadline && !waiting_for_reclaim) {
                    try {
                        if (model_.reclaim_elastic_expert_slabs() > 0) {
                            update_stats();
                        }
                    } catch (const std::exception& e) {
                        std::cerr << "WARNING: failnot-server elastic slab reclamation failed: " << e.what() << "\n";
                    }
                }
                const uint64_t threshold = (rebalance_count_ == 0) ? 1u : 8u;
                if ((model_.inspection().offload_experts_per_layer > 0 || model_.inspection().elastic_active) &&
                    completed_since_rebalance_ >= threshold) {
                    completed_since_rebalance_ = 0;
                    ++rebalance_count_;
                    try {
                        const uint32_t swaps = model_.rebalance_expert_cache();
                        if (swaps > 0) {
                            std::cerr << "failnot-server rebalanced offloaded expert cache (swaps=" << swaps << ")\n";
                        }
                    } catch (const std::exception& e) {
                        std::cerr << "WARNING: failnot-server expert cache rebalance failed: " << e.what() << "\n";
                    }
                }
                std::unique_lock<std::mutex> lk(q_mu_);
                if (waiting_for_reclaim) {
                    q_cv_.wait_until(lk, *reclaim_deadline,
                                   [&]() { return stopping_ || !queue_.empty(); });
                } else {
                    q_cv_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
                }
                if (stopping_) break;
                continue;
            }

            try {
                if (batch.size() == 1 && !is_force_commit[0] && model_.has_mtp()) {
                    const uint32_t sidx = batch_slots[0];
                    const uint32_t pos0 = model_.position(sidx);
                    const uint32_t max_rem = batch_max_rem[0];
                    const auto burst = model_.step_burst(sidx, batch[0].token, max_rem);
                    {
                        const auto ms = model_.mtp_stats();
                        std::lock_guard<std::mutex> lk(stat_mu_);
                        last_mtp_stats_ = ms;
                    }
                    (void)consume_generated_burst(sidx, batch[0].token, pos0, burst);
                } else {
                    const auto nexts = (batch.size() == 1 && is_force_commit[0] && model_.has_mtp())
                        ? model_.step_burst(batch[0].session, batch[0].token, 1u)
                        : model_.step_batch(batch);
                    if (model_.has_mtp()) {
                        const auto ms = model_.mtp_stats();
                        std::lock_guard<std::mutex> lk(stat_mu_);
                        last_mtp_stats_ = ms;
                    }
                    for (size_t b = 0; b < batch.size(); ++b) {
                        auto& sc = slot_caches_[batch_slots[b]];
                        if (sc.scope && !sc.prompt_logits.empty()) {
                            sc.tokens.push_back(batch[b].token);
                        }
                    }
                    for (size_t b = 0; b < batch.size(); ++b) {
                        const uint32_t sidx = batch_slots[b];
                        if (is_force_commit[b]) {
                            // We just committed the last thinking token; now inject <channel|> into KV
                            // and advance to its successor so the model transitions to final content.
                            auto& sl = slots_[sidx];
                            sl.force_close_pending = false;
                            auto close_delta = sl.parser->push(id_close_channel_);
                            if (!close_delta.reasoning.empty()) {
                                StreamEvent ev;
                                ev.reasoning_delta = std::move(close_delta.reasoning);
                                ev.token_ids.swap(sl.pending_token_ids);
                                sl.job->push_event(std::move(ev));
                            }
                            if (model_.position(sidx) + 1 >= cfg_.model_opts.context) {
                                finish_slot(sidx, "length");
                            } else {
                                if (paged_kv_enabled) {
                                    auto kv = model_.paged_kv_stats();
                                    if (kv.enabled) {
                                        const uint32_t cur_pages = kv.session_pages[sidx];
                                        const uint32_t need_pages = g4::kv_pages_for_tokens(model_.position(sidx) + 1);
                                        const uint32_t extra = (need_pages > cur_pages) ? (need_pages - cur_pages) : 0;
                                        if (extra > 0) {
                                            while (kv.free_pages < extra) {
                                                if (!evict_one_idle_slot()) break;
                                                kv = model_.paged_kv_stats();
                                            }
                                            if (kv.free_pages < extra) {
                                                finish_slot(sidx, "length");
                                                continue;
                                            }
                                        }
                                    }
                                }
                                const uint32_t after_close = model_.has_mtp()
                                    ? model_.step_burst(sidx, static_cast<uint32_t>(id_close_channel_), 1u)[0]
                                    : model_.step(sidx, static_cast<uint32_t>(id_close_channel_));
                                if (slot_caches_[sidx].scope && !slot_caches_[sidx].prompt_logits.empty()) {
                                    slot_caches_[sidx].tokens.push_back(static_cast<uint32_t>(id_close_channel_));
                                }
                                (void)consume_generated_token(sidx, after_close);
                            }
                        } else {
                            (void)consume_generated_token(sidx, nexts[b]);
                        }
                    }
                }
            } catch (const std::exception& e) {
                for (uint32_t sidx : batch_slots) {
                    finish_slot(sidx, "error", e.what());
                }
            }
        }
    }
};

std::atomic<uint64_t> g_req_counter{1};

g4::JsonValue tool_calls_to_json(const std::vector<g4::ToolCall>& tcs, bool for_delta, size_t base_index) {
    g4::JsonValue::Array arr;
    for (size_t i = 0; i < tcs.size(); ++i) {
        g4::JsonValue::Object fn;
        fn["name"] = tcs[i].name;
        fn["arguments"] = tcs[i].arguments_json;
        g4::JsonValue::Object item;
        if (for_delta) item["index"] = static_cast<int64_t>(base_index + i);
        item["id"] = tcs[i].id;
        item["type"] = "function";
        item["function"] = std::move(fn);
        arr.push_back(std::move(item));
    }
    return g4::JsonValue(std::move(arr));
}

void handle_client(SocketHandle fd, EngineScheduler& sched, const g4::Tokenizer& tok, const ServerConfig& cfg) {
    HttpRequest req;
    const size_t max_body = cfg.mmproj_path.empty() ? (32ull << 20) : (128ull << 20);
    if (!read_http_request(fd, req, max_body)) return;

    if (req.method == "OPTIONS") {
        const std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        (void)send_str(fd, resp);
        return;
    }

    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
        const auto h = sched.health();
        g4::JsonValue::Object o;
        o["status"] = h.model_healthy ? "ok" : "unavailable";
        o["model"] = cfg.model_name;
        o["sessions"] = static_cast<int64_t>(cfg.model_opts.sessions);
        o["context"] = static_cast<int64_t>(cfg.model_opts.context);
        const bool expose_cache_telemetry = cfg.shared_prefix_cache;
        const std::string pc_mode = !cfg.prefix_cache ? "off"
            : (cfg.shared_prefix_cache ? "shared" : "auth_isolated");
        o["paged_kv"] = h.kv.enabled;
        o["global_kv_pages"] = static_cast<int64_t>(h.kv.total_pages);
        o["free_pages"] = static_cast<int64_t>(h.kv.free_pages);
        o["reclaimable_pages"] = static_cast<int64_t>(h.reclaimable_pages);
        o["elastic_vmm"] = h.elastic.active;
        if (h.elastic.cpu_expert_calls || h.elastic.active)
            o["cpu_expert_calls"] = static_cast<int64_t>(h.elastic.cpu_expert_calls);
        if (h.elastic.active) {
            o["elastic_total_slabs"] = static_cast<int64_t>(h.elastic.total_slabs);
            o["elastic_expert_slabs"] = static_cast<int64_t>(h.elastic.expert_slabs);
            o["elastic_evicted_slabs"] = static_cast<int64_t>(h.elastic.evicted_slabs);
            o["elastic_active_offloaded_experts"] = static_cast<int64_t>(h.elastic.active_offloaded_experts);
            o["elastic_mapped_kv_pages"] = static_cast<int64_t>(h.elastic.mapped_kv_pages);
            o["elastic_evictions"] = static_cast<int64_t>(h.elastic.evictions);
            o["elastic_promotions"] = static_cast<int64_t>(h.elastic.promotions);
        }
        if (h.ec.active) {
            o["ec_placement_gen"] = static_cast<int64_t>(h.ec.placement_gen);
            o["ec_total_swaps"] = static_cast<int64_t>(h.ec.total_swaps);
            o["ec_mirror_verified_swaps"] = static_cast<int64_t>(h.ec.mirror_verified_swaps);
            o["ec_d2h_snapshot_swaps"] = static_cast<int64_t>(h.ec.d2h_snapshot_swaps);
            o["ec_online_committed"] = static_cast<int64_t>(h.ec.online_committed);
            o["ec_online_cancelled"] = static_cast<int64_t>(h.ec.online_cancelled);
            o["ec_vmm_cross_layer_swaps"] = static_cast<int64_t>(h.ec.vmm_cross_layer_swaps);
            o["ec_online_staging_bytes"] = static_cast<int64_t>(h.ec.online_staging_bytes);
            o["ec_decode_gpu_assignments"] = static_cast<int64_t>(h.ec.decode_gpu_assignments);
            o["ec_decode_cpu_assignments"] = static_cast<int64_t>(h.ec.decode_cpu_assignments);
            o["ec_prefill_dma_assignments"] = static_cast<int64_t>(h.ec.prefill_dma_assignments);
        }
        o["vision"] = !cfg.mmproj_path.empty();
        o["vision_arch"] = cfg.vision_arch_name.empty() ? g4::JsonValue(nullptr) : g4::JsonValue(cfg.vision_arch_name);
        o["audio"] = false;
        if (!cfg.mmproj_path.empty()) {
            o["vision_max_tokens"] = static_cast<int64_t>(cfg.vision_max_tokens);
            o["vision_mode"] = (cfg.vision_mode == g4::VisionMode::dynamic) ? "dynamic" : "resident";
            if (cfg.vision_mode == g4::VisionMode::dynamic) {
                o["vision_host_mib"] = static_cast<double>(h.vision_dyn.host_weight_bytes) / double(1ull << 20);
                o["vision_arena_mib"] = static_cast<double>(h.vision_dyn.arena_bytes) / double(1ull << 20);
                o["vision_host_pinned"] = h.vision_dyn.host_pinned;
                o["vision_gpu_mounted"] = h.vision_dyn.gpu_mounted;
                o["vision_dynamic_mounts"] = static_cast<int64_t>(h.vision_dyn.mounts);
                o["vision_last_upload_ms"] = h.vision_dyn.last_upload_ms;
                o["vision_vmm_lender"] = h.vision_arena.vmm_lender_ready;
                o["vision_lender_cap_mib"] = static_cast<double>(h.vision_arena.lender_capacity_bytes) / double(1ull << 20);
                o["vision_dynamic_leases"] = static_cast<int64_t>(h.vision_arena.total_leases);
                o["vision_expert_borrows"] = static_cast<int64_t>(h.vision_arena.expert_borrow_leases);
                o["vision_last_borrowed_mib"] = static_cast<double>(h.vision_arena.last_borrowed_bytes) / double(1ull << 20);
                o["vision_last_evict_ms"] = h.vision_arena.last_evict_ms;
                o["vision_last_restore_ms"] = h.vision_arena.last_restore_ms;
            }
        }
        o["mtp_attached"] = h.mtp.attached;
        o["mtp_draft_tokens"] = static_cast<int64_t>(h.mtp.draft_tokens);
        o["mtp_rounds"] = static_cast<int64_t>(h.mtp.rounds);
        o["mtp_acceptance_rate"] = h.mtp.acceptance_rate;
        o["mtp_avg_tokens_per_round"] = h.mtp.avg_tokens_per_round;
        if (cfg.registry) {
            auto entries_to_json = [](const std::vector<g4::ModelEntry>& entries, bool include_mmproj_caps) {
                g4::JsonValue::Array arr;
                arr.reserve(entries.size());
                for (const auto& entry : entries) {
                    g4::JsonValue::Object item;
                    item["name"] = entry.name;
                    item["stem"] = entry.stem;
                    item["size_bytes"] = static_cast<int64_t>(entry.size_bytes);
                    if (include_mmproj_caps) {
                        const auto caps = g4::peek_mmproj_capabilities(entry.path);
                        item["has_vision"] = caps ? caps->has_vision : false;
                        item["has_audio"] = caps ? caps->has_audio : false;
                        item["vision_projection_dim"] = static_cast<int64_t>(caps ? caps->vision_projection_dim : 0u);
                        item["audio_projection_dim"] = static_cast<int64_t>(caps ? caps->audio_projection_dim : 0u);
                        item["projector_type"] = (caps && !caps->projector_type.empty())
                            ? g4::JsonValue(caps->projector_type)
                            : g4::JsonValue(nullptr);
                    }
                    arr.push_back(std::move(item));
                }
                return g4::JsonValue(std::move(arr));
            };
            o["available_models"] = entries_to_json(cfg.registry->list_models(), false);
            o["available_mmproj"] = entries_to_json(cfg.registry->list_mmprojs(), true);
        }
        o["prefix_cache"] = cfg.prefix_cache;
        o["prefix_cache_mode"] = pc_mode;
        if (expose_cache_telemetry) {
            o["cached_slots"] = static_cast<int64_t>(h.cached_slots);
            o["cached_tokens_resident"] = static_cast<int64_t>(h.cached_tokens_resident);
            o["cache_hits"] = static_cast<int64_t>(h.cache_hits);
            o["cache_misses"] = static_cast<int64_t>(h.cache_misses);
            o["cached_tokens_total"] = static_cast<int64_t>(h.cached_tokens_total);
        }
        o["active_requests"] = static_cast<int64_t>(h.active);
        o["queued_requests"] = static_cast<int64_t>(h.queued);
        send_json_response(fd, h.model_healthy ? 200 : 503,
                           h.model_healthy ? "OK" : "Service Unavailable",
                           g4::dump_json(g4::JsonValue(std::move(o))));
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        g4::JsonValue::Object m;
        m["id"] = cfg.model_name;
        m["object"] = "model";
        m["created"] = unix_timestamp();
        m["owned_by"] = "gemma4-native-hip";
        g4::JsonValue::Array data;
        data.push_back(std::move(m));
        g4::JsonValue::Object o;
        o["object"] = "list";
        o["data"] = std::move(data);
        send_json_response(fd, 200, "OK", g4::dump_json(g4::JsonValue(std::move(o))));
        return;
    }

    const bool is_chat = (req.method == "POST" && req.path == "/v1/chat/completions");
    const bool is_comp = (req.method == "POST" && req.path == "/v1/completions");
    if (!is_chat && !is_comp) {
        send_error_json(fd, 404, "Not Found", "unsupported endpoint: " + req.method + " " + req.path);
        return;
    }

    g4::JsonValue body;
    try {
        body = g4::parse_json(req.body, is_chat && tok.family() == g4::TokenizerFamily::qwen_bpe);
        // Release raw HTTP request body immediately so base64 image payloads are not duplicated in RAM.
        std::string().swap(req.body);
        if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
    } catch (const std::exception& e) {
        std::string().swap(req.body);
        send_error_json(fd, 400, "Bad Request", e.what());
        return;
    }

    auto job = std::make_shared<InferenceJob>();
    const uint64_t req_num = g_req_counter.fetch_add(1);
    job->id = (is_chat ? "chatcmpl-g4-" : "cmpl-g4-") + std::to_string(req_num);
    job->is_chat = is_chat;
    job->sampling = cfg.model_opts.sampling;
    job->sampling.seed = cfg.model_opts.sampling.seed + req_num;
    job->max_tokens = cfg.default_max_tokens;
    job->enable_thinking = cfg.default_thinking;
    job->thinking_budget = cfg.default_thinking_budget;

    job->cache_scope = request_cache_scope(cfg, req, body);
    // cache_prompt=false: opt out of prefix-cache reuse AND retention for this request.
    if (const auto* cp = body.find("cache_prompt"); cp && cp->is_bool() && !cp->as_bool()) {
        job->cache_scope = std::nullopt;
    }

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
    std::optional<bool> include_usage;
    const bool qwen_chat = is_chat && tok.family() == g4::TokenizerFamily::qwen_bpe;

    try {
        auto number_field = [&body](const char* name) -> const g4::JsonValue* {
            const auto* field = body.find(name);
            return field && !field->is_null() ? field : nullptr;
        };
        if (const auto* opts = body.find("stream_options"); opts && opts->is_object()) {
            if (const auto* usage = opts->find("include_usage"); usage && usage->is_bool())
                include_usage = usage->as_bool();
        }
        if (const auto* mt = number_field("max_completion_tokens"); mt) {
            job->max_tokens = static_cast<uint32_t>(request_integer(*mt, "max_completion_tokens", 0, UINT32_MAX));
        } else if (const auto* mt2 = number_field("max_tokens"); mt2) {
            job->max_tokens = static_cast<uint32_t>(request_integer(*mt2, "max_tokens", 0, UINT32_MAX));
        }
        if (const auto* t = number_field("temperature"); t) {
            job->sampling.temperature = request_float(*t, "temperature");
            job->sampling.greedy = (job->sampling.temperature <= 0.f);
        }
        if (const auto* tp = number_field("top_p"); tp) {
            job->sampling.top_p = request_float(*tp, "top_p");
        }
        if (const auto* tk = number_field("top_k"); tk) {
            const int64_t top_k = request_integer(*tk, "top_k");
            if (tok.family() == g4::TokenizerFamily::qwen_bpe && (top_k < 1 || top_k > 128)) {
                throw std::invalid_argument("Qwen4 top_k must be in 1..128");
            }
            job->sampling.top_k = static_cast<int>(std::clamp<int64_t>(top_k, 1, 128));
            if (job->sampling.top_k == 1) job->sampling.greedy = true;
        }
        if (const auto* mp = number_field("min_p"); mp) {
            job->sampling.min_p = request_float(*mp, "min_p");
        }
        const char* penalty_name = "repeat_penalty";
        const auto* penalty = number_field(penalty_name);
        if (!penalty) {
            penalty_name = "repetition_penalty";
            penalty = number_field(penalty_name);
        }
        if (penalty) job->sampling.repeat_penalty = request_float(*penalty, penalty_name);
        if (const auto* pp = number_field("presence_penalty"); pp) {
            job->sampling.presence_penalty = request_float(*pp, "presence_penalty");
        }
        if (const auto* fp = number_field("frequency_penalty"); fp) {
            job->sampling.frequency_penalty = request_float(*fp, "frequency_penalty");
        }
        if (const auto* rln = number_field("repeat_last_n"); rln) {
            job->sampling.repeat_last_n = static_cast<uint32_t>(request_integer(*rln, "repeat_last_n", 0, UINT32_MAX));
        }
        if (const auto* sd = number_field("seed"); sd) {
            job->sampling.seed = static_cast<uint64_t>(request_integer(*sd, "seed"));
        }
        if (const auto* ieg = body.find("ignore_eos"); ieg && ieg->is_bool()) {
            job->ignore_eos = ieg->as_bool();
        }
        if (const auto* mtb = number_field("min_tokens"); mtb) {
            job->min_tokens = static_cast<uint32_t>(request_integer(*mtb, "min_tokens", 0, UINT32_MAX));
        }
        if (const auto* rti = body.find("return_token_ids"); rti && rti->is_bool()) {
            job->return_token_ids = stream && rti->as_bool();
        }
        if (const auto* st = body.find("stop")) {
            if (st->is_string() && !st->as_string().empty()) {
                job->stop_strings.push_back(st->as_string());
            } else if (st->is_array()) {
                for (const auto& s : st->as_array()) {
                    if (s.is_string() && !s.as_string().empty()) job->stop_strings.push_back(s.as_string());
                }
            }
        }

        bool preserve_thinking = (tok.family() == g4::TokenizerFamily::qwen_bpe);
        bool explicit_enable_thinking = false;
        bool budget_disabled_thinking = false;
        std::string reasoning_effort;
        const auto read_thinking = [&](const g4::JsonValue& fields) {
            if (const auto* et = fields.find("enable_thinking")) {
                if (et->is_bool()) {
                    job->enable_thinking = et->as_bool();
                    explicit_enable_thinking = true;
                } else if (et->is_null()) {
                    // Explicit JSON null matches Python None / omitted in encoding_qwen4.py.
                } else if (qwen_chat) {
                    throw std::invalid_argument("enable_thinking must be a boolean");
                }
            }
            if (qwen_chat || &fields != &body) {
                if (const auto* pt = fields.find("preserve_thinking")) {
                    if (pt->is_bool()) preserve_thinking = pt->as_bool();
                    else if (pt->is_null()) {}
                    else if (qwen_chat) throw std::invalid_argument("preserve_thinking must be a boolean");
                }
            }
            if (const auto* re = fields.find("reasoning_effort")) {
                if (re->is_string() && (!qwen_chat || !re->as_string().empty())) {
                    reasoning_effort = re->as_string();
                } else if (re->is_null()) {
                    // Explicit JSON null matches Python None / omitted in encoding_qwen4.py.
                } else if (qwen_chat) {
                    throw std::invalid_argument("reasoning_effort must be a non-empty string");
                }
            }
        };
        if (const auto* kwargs = body.find("chat_template_kwargs")) {
            if (kwargs->is_object()) read_thinking(*kwargs);
            else if (qwen_chat) throw std::invalid_argument("chat_template_kwargs must be an object");
        }
        read_thinking(body);
        // OpenAI compatibility: map reasoning_effort="none" -> official Qwen4 "off".
        if (reasoning_effort == "none") reasoning_effort = "off";
        const char* budget_name = "thinking_budget";
        const auto* budget = number_field(budget_name);
        if (!budget) {
            budget_name = "reasoning_budget";
            budget = number_field(budget_name);
        }
        if (budget) {
            const int64_t v = request_integer(*budget, budget_name, std::numeric_limits<int64_t>::min(), UINT32_MAX);
            const bool budget_enables_thinking = v > 0;
            if (qwen_chat) {
                if (explicit_enable_thinking && job->enable_thinking != budget_enables_thinking) {
                    throw std::invalid_argument(std::string("conflicting thinking settings: enable_thinking and ") + budget_name);
                }
                if (budget_enables_thinking && reasoning_effort == "off") {
                    throw std::invalid_argument(std::string("conflicting thinking settings: reasoning_effort=off and positive ") + budget_name);
                }
            }
            job->enable_thinking = budget_enables_thinking;
            job->thinking_budget = budget_enables_thinking ? static_cast<uint32_t>(v) : 0u;
            budget_disabled_thinking = !budget_enables_thinking;
        }
        if (budget_disabled_thinking) {
            if (!reasoning_effort.empty() && reasoning_effort != "off") {
                throw std::invalid_argument(
                    "conflicting thinking settings: thinking_budget<=0 with reasoning_effort=" + reasoning_effort);
            }
            job->enable_thinking = false;
            job->thinking_budget = 0;
            reasoning_effort = "off";
        } else if (explicit_enable_thinking && !job->enable_thinking) {
            if (!reasoning_effort.empty() && reasoning_effort != "off") {
                throw std::invalid_argument(
                    "conflicting thinking settings: enable_thinking=false with reasoning_effort=" + reasoning_effort);
            }
            job->thinking_budget = 0;
            reasoning_effort = "off";
        } else if (explicit_enable_thinking && job->enable_thinking) {
            if (reasoning_effort == "off") {
                throw std::invalid_argument(
                    "conflicting thinking settings: enable_thinking=true with reasoning_effort=off");
            }
        } else if (!reasoning_effort.empty()) {
            if (reasoning_effort == "off") {
                job->enable_thinking = false;
                job->thinking_budget = 0;
            } else if (reasoning_effort == "low" || reasoning_effort == "high" || reasoning_effort == "xhigh") {
                job->enable_thinking = true;
            }
        }
        if (qwen_chat && !job->enable_thinking) {
            if (!cfg.temperature_explicit && !number_field("temperature")) job->sampling.temperature = 0.7f;
            if (!cfg.top_p_explicit && !number_field("top_p")) job->sampling.top_p = 0.80f;
            if (!cfg.presence_penalty_explicit && !number_field("presence_penalty"))
                job->sampling.presence_penalty = 1.5f;
        }

        std::vector<g4::TokenId> encoded;
        if (is_chat) {
            const auto* msgs_val = body.find("messages");
            if (!msgs_val) throw std::invalid_argument("missing required field: messages");
            const bool allow_images = !cfg.mmproj_path.empty();
            auto messages = g4::parse_openai_messages(
                *msgs_val, allow_images, cfg.vision_max_tokens, cfg.image_limits, /*allow_local_paths=*/false, tok.family());
            g4::ChatTemplateOptions copts;
            copts.enable_thinking = job->enable_thinking;
            copts.enable_thinking_explicit = explicit_enable_thinking;
            copts.preserve_thinking = preserve_thinking;
            copts.reasoning_effort = reasoning_effort;
            if (const auto* tools_val = body.find("tools"); tools_val && tools_val->is_array()) {
                copts.tools = g4::parse_openai_tools(*tools_val);
            }
            if (allow_images) {
                auto mm_enc = g4::encode_chat_multimodal(tok, messages, copts);
                encoded = std::move(mm_enc.tokens);
                job->cached_image_spans.reserve(mm_enc.image_spans.size());
                job->pending_images.reserve(mm_enc.image_spans.size());
                for (const auto& sp : mm_enc.image_spans) {
                    job->cached_image_spans.push_back(g4::CachedImageSpan{
                        sp.atomic_start(), sp.atomic_end(), sp.content_hash,
                        sp.soft_token_offset, sp.soft_end(), sp.kind, sp.grid_h, sp.grid_w});
                    PendingImage pi;
                    pi.span = sp;
                    pi.encoded_bytes = std::move(messages[sp.message_index].images[sp.image_index].encoded_bytes);
                    job->pending_images.push_back(std::move(pi));
                }
            } else {
                encoded = g4::encode_chat(tok, messages, copts);
            }
            // Start parser directly in Thinking state when the rendered generation prompt ends inside
            // an open thinking block (Qwen4 effort != "off", or Gemma 4 tool_response with thinking).
            job->started_in_thinking = g4::chat_starts_in_thinking(tok, copts) ||
                (tok.family() == g4::TokenizerFamily::gemma4 && job->enable_thinking &&
                 !messages.empty() && messages.back().role == "tool");
            if (qwen_chat) job->tools = std::move(copts.tools);
        } else {
            const auto* prompt_val = body.find("prompt");
            if (!prompt_val || !prompt_val->is_string()) {
                throw std::invalid_argument("missing required string field: prompt");
            }
            encoded = tok.encode(prompt_val->as_string(), true);
        }
        job->prompt_tokens.reserve(encoded.size());
        for (auto id : encoded) job->prompt_tokens.push_back(static_cast<uint32_t>(id));
        job->prompt_token_count = static_cast<uint32_t>(job->prompt_tokens.size());
    } catch (const std::exception& e) {
        body = g4::JsonValue{};
        req.headers.clear();
        send_error_json(fd, 400, "Bad Request", e.what());
        return;
    }

    // Release parsed JSON tree and headers (including any base64 image strings) BEFORE
    // blocking on generation so image payloads are never retained in host RAM during decode.
    body = g4::JsonValue{};
    req.headers.clear();

    const int64_t created = unix_timestamp();
    if (!sched.enqueue(job)) {
        send_error_json(fd, 503, "Service Unavailable", "inference scheduler is unavailable or full");
        return;
    }
    struct CancelOnExit {
        InferenceJob& job;
        ~CancelOnExit() { job.cancelled.store(true); }
    } cancel_on_exit{*job};

    if (stream) {
        if (!send_sse_headers(fd)) return;
        bool sent_role = false;
        size_t tc_count = 0;
        while (true) {
            auto ev = job->wait_event();
            if (ev.done && ev.finish_reason == "error") {
                g4::JsonValue::Object err;
                err["error"] = ev.error_message;
                (void)send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(err))) + "\n\n");
                (void)send_str(fd, "data: [DONE]\n\n");
                return;
            }

            if (is_chat) {
                if (!ev.reasoning_delta.empty() || !ev.content_delta.empty() ||
                    !ev.tool_calls.empty()) {
                    g4::JsonValue::Object delta;
                    if (!sent_role) { delta["role"] = "assistant"; sent_role = true; }
                    if (!ev.reasoning_delta.empty()) delta["reasoning_content"] = ev.reasoning_delta;
                    if (!ev.content_delta.empty()) delta["content"] = ev.content_delta;
                    if (!ev.tool_calls.empty()) {
                        delta["tool_calls"] = tool_calls_to_json(ev.tool_calls, true, tc_count);
                        tc_count += ev.tool_calls.size();
                    }
                    g4::JsonValue::Object choice;
                    choice["index"] = 0;
                    choice["delta"] = std::move(delta);
                    choice["finish_reason"] = nullptr;
                    if (job->return_token_ids) {
                        choice["token_ids"] = token_ids_json(ev.token_ids);
                        ev.token_ids.clear();
                    }
                    g4::JsonValue::Array choices;
                    choices.push_back(std::move(choice));
                    g4::JsonValue::Object chunk;
                    chunk["id"] = job->id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = created;
                    chunk["model"] = cfg.model_name;
                    chunk["choices"] = std::move(choices);
                    if (include_usage.value_or(false)) chunk["usage"] = nullptr;
                    if (!send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(chunk))) + "\n\n")) return;
                }
                if (ev.done) {
                    g4::JsonValue::Object choice;
                    choice["index"] = 0;
                    choice["delta"] = g4::JsonValue::Object{};
                    choice["finish_reason"] = ev.finish_reason;
                    if (job->return_token_ids) choice["token_ids"] = token_ids_json(ev.token_ids);
                    g4::JsonValue::Array choices;
                    choices.push_back(std::move(choice));
                    g4::JsonValue::Object usage;
                    usage["prompt_tokens"] = static_cast<int64_t>(ev.prompt_tokens);
                    usage["completion_tokens"] = static_cast<int64_t>(ev.completion_tokens);
                    usage["total_tokens"] = static_cast<int64_t>(ev.prompt_tokens + ev.completion_tokens);
                    g4::JsonValue::Object prompt_details;
                    prompt_details["cached_tokens"] = static_cast<int64_t>(ev.cached_tokens);
                    usage["prompt_tokens_details"] = std::move(prompt_details);
                    g4::JsonValue::Object chunk;
                    chunk["id"] = job->id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = created;
                    chunk["model"] = cfg.model_name;
                    chunk["choices"] = std::move(choices);
                    if (include_usage.value_or(false)) {
                        chunk["usage"] = nullptr;
                        if (!send_str(fd, "data: " + g4::dump_json(g4::JsonValue(chunk)) + "\n\n")) return;
                        chunk["choices"] = g4::JsonValue::Array{};
                    }
                    if (include_usage.value_or(true)) chunk["usage"] = std::move(usage);
                    if (!send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(chunk))) + "\n\n")) return;
                    (void)send_str(fd, "data: [DONE]\n\n");
                    return;
                }
            } else {
                if (!ev.content_delta.empty() || !ev.token_ids.empty() || ev.done) {
                    g4::JsonValue::Object choice;
                    choice["index"] = 0;
                    choice["text"] = ev.content_delta;
                    choice["finish_reason"] = ev.done ? g4::JsonValue(ev.finish_reason) : g4::JsonValue(nullptr);
                    if (job->return_token_ids) choice["token_ids"] = token_ids_json(ev.token_ids);
                    g4::JsonValue::Array choices;
                    choices.push_back(std::move(choice));
                    g4::JsonValue::Object chunk;
                    chunk["id"] = job->id;
                    chunk["object"] = "text_completion";
                    chunk["created"] = created;
                    chunk["model"] = cfg.model_name;
                    chunk["choices"] = std::move(choices);
                    if (!send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(chunk))) + "\n\n")) return;
                    if (ev.done) {
                        (void)send_str(fd, "data: [DONE]\n\n");
                        return;
                    }
                }
            }
        }
    }

    // Non-streaming accumulation.
    std::string full_reasoning, full_content;
    std::vector<g4::ToolCall> full_tools;
    StreamEvent final_ev;
    while (true) {
        auto ev = job->wait_event();
        full_reasoning += ev.reasoning_delta;
        full_content += ev.content_delta;
        for (auto& tc : ev.tool_calls) full_tools.push_back(std::move(tc));
        if (ev.done) {
            final_ev = std::move(ev);
            break;
        }
    }

    if (final_ev.finish_reason == "error") {
        send_error_json(fd, 500, "Internal Server Error", final_ev.error_message);
        return;
    }

    g4::JsonValue::Object usage;
    usage["prompt_tokens"] = static_cast<int64_t>(final_ev.prompt_tokens);
    usage["completion_tokens"] = static_cast<int64_t>(final_ev.completion_tokens);
    usage["total_tokens"] = static_cast<int64_t>(final_ev.prompt_tokens + final_ev.completion_tokens);
    g4::JsonValue::Object prompt_details;
    prompt_details["cached_tokens"] = static_cast<int64_t>(final_ev.cached_tokens);
    usage["prompt_tokens_details"] = std::move(prompt_details);

    if (is_chat) {
        g4::JsonValue::Object msg;
        msg["role"] = "assistant";
        if (!full_reasoning.empty()) msg["reasoning_content"] = full_reasoning;
        if (!full_tools.empty()) {
            msg["content"] = full_content.empty() ? g4::JsonValue(nullptr) : g4::JsonValue(full_content);
            msg["tool_calls"] = tool_calls_to_json(full_tools, false, 0);
        } else {
            msg["content"] = full_content;
        }
        g4::JsonValue::Object choice;
        choice["index"] = 0;
        choice["message"] = std::move(msg);
        choice["finish_reason"] = final_ev.finish_reason;
        g4::JsonValue::Array choices;
        choices.push_back(std::move(choice));
        g4::JsonValue::Object resp;
        resp["id"] = job->id;
        resp["object"] = "chat.completion";
        resp["created"] = created;
        resp["model"] = cfg.model_name;
        resp["choices"] = std::move(choices);
        resp["usage"] = std::move(usage);
        send_json_response(fd, 200, "OK", g4::dump_json(g4::JsonValue(std::move(resp))));
    } else {
        g4::JsonValue::Object choice;
        choice["index"] = 0;
        choice["text"] = full_content;
        choice["finish_reason"] = final_ev.finish_reason;
        g4::JsonValue::Array choices;
        choices.push_back(std::move(choice));
        g4::JsonValue::Object resp;
        resp["id"] = job->id;
        resp["object"] = "text_completion";
        resp["created"] = created;
        resp["model"] = cfg.model_name;
        resp["choices"] = std::move(choices);
        resp["usage"] = std::move(usage);
        send_json_response(fd, 200, "OK", g4::dump_json(g4::JsonValue(std::move(resp))));
    }
}

class ClientConnections {
public:
    ClientConnections(EngineScheduler& scheduler, const g4::Tokenizer& tokenizer, const ServerConfig& cfg)
        : scheduler_(scheduler), tokenizer_(tokenizer), cfg_(cfg) {}

    ~ClientConnections() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (const auto& client : clients_) {
                if (client.fd == kInvalidSocket) continue;
#ifdef _WIN32
                ::shutdown(client.fd, SD_BOTH);
#else
                ::shutdown(client.fd, SHUT_RDWR);
#endif
            }
        }
        scheduler_.stop();
        for (auto& client : clients_) {
            if (client.worker.joinable()) client.worker.join();
        }
    }

    void start(SocketGuard socket) {
        const SocketHandle fd = socket.fd;
#ifdef _WIN32
        const DWORD timeout = 30000;
#else
        const timeval timeout{30, 0};
#endif
        const auto* timeout_data = reinterpret_cast<const char*>(&timeout);
        if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, timeout_data, sizeof(timeout)) != 0 ||
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, timeout_data, sizeof(timeout)) != 0) return;
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (auto& client : clients_) {
                if (client.fd != kInvalidSocket) continue;
                if (client.worker.joinable()) client.worker.join();
                try {
                    client.worker = std::thread([this, &client, fd]() {
                        try {
                            handle_client(fd, scheduler_, tokenizer_, cfg_);
                        } catch (...) {
                            std::fputs("failnot-server: client handler failed\n", stderr);
                        }
                        std::lock_guard<std::mutex> lock(mu_);
                        close_socket(fd);
                        client.fd = kInvalidSocket;
                    });
                    client.fd = fd;
                    socket.fd = kInvalidSocket;
                    return;
                } catch (...) {
                    break;
                }
            }
        }
        (void)send_str(fd, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    }

private:
    struct Client {
        SocketHandle fd = kInvalidSocket;
        std::thread worker;
    };

    EngineScheduler& scheduler_;
    const g4::Tokenizer& tokenizer_;
    const ServerConfig& cfg_;
    std::mutex mu_;
    std::array<Client, 32> clients_;
};

void print_help() {
    std::cout
        << "Usage: failnot-server [--model PATH|NAME|auto] [options]\n"
        << "  --model, -m ARG              Model path, name/stem in model/, or 'auto' (omitted = auto-select unique .gguf)\n"
        << "  --model-dir DIR              Directory for local models (default: ./model or <exe>/model; env: G4_MODEL_DIR)\n"
        << "  --list-models                List discovered models in model/ and projectors in mmproj/ and exit\n"
        << "  --gpu auto|N                 Select AMD GPU by KFD index N or 'auto' (default: auto, skips unsupported iGPUs)\n"
        << "  --devices 0,1,...            Select explicit GPU index list (multi-GPU fails closed with topology summary)\n"
        << "  --list-gpus                  List AMD GPUs via Linux KFD sysfs (no HIP/HSA init) and exit\n"
        << "  --host ADDR                  Bind address (default: 127.0.0.1)\n"
        << "  --port PORT                  Listen port (default: 8080)\n"
        << "  --model-name NAME            Model ID reported by /v1/models (default: filename)\n"
        << "  --sessions 1..4              Concurrent batch slots (default: 4)\n"
        << "  --context N                  Max context per session, 1..262144 (default: 32768)\n"
        << "  --kv-format FMT              K & V KV format: f16|q8_0|q4_0|f32 (default: f16)\n"
        << "  --kv-k-format FMT            Independent Key KV format\n"
        << "  --kv-v-format FMT            Independent Value KV format\n"
        << "  --kv-transform MODE          Opt-in Qwen4 KV transform: none|hadamard|bms|hadamard_bms (default: none; env: G4_KV_TRANSFORM)\n"
        << "  --paged-kv                   Enable 64-token shared paged global KV pool\n"
        << "  --kv-pool-tokens N|auto      Shared global KV pool size (implies --paged-kv)\n"
        << "  --no-keqv-kv                 Disable single-tensor k_eq_v global KV sharing (dual K/V fallback)\n"
        << "  --mtp-model PATH|NAME|auto   Optional Gemma 4 26B/31B MTP assistant GGUF (path, name/stem, or auto)\n"
        << "  --lora PATH                  Optional Qwen4-35B-A3B GGUF LoRA adapter\n"
        << "  --lora-scale F               LoRA scale (default 1)\n"
        << "  --mtp-draft-tokens 1..15     Speculative tokens per MTP round (26B: 1..7 default 4; 31B: 1..15 default 6)\n"
        << "  --mtp-min-prob F             Early-stop MTP drafting below max draft prob F in [0,1] (default: 0.0)\n"
        << "  --no-mtp-graph               Disable HIP Graph capture for MTP draft passes\n"
        << "  --mtp-tree | --no-mtp-tree   Enable/disable 0-sync speculative tree drafting (26B: SpineTree8; 31B: SpineTree16; or G4_MTP_TREE=0|1)\n"
        << "  --fast | --no-fast           Unified fast mode (or G4_FAST=1): ULTRA_FAST prefill + fast_fp16 MTP verify & fastest schedule when --mtp-model is attached\n"
        << "  --thinking | --no-thinking   Default thinking mode (default: off)\n"
        << "  --thinking-budget N          Default max thinking tokens before force-closing (0=unlimited)\n"
        << "  --temp F                     Default temperature (default: 1.0, official Gemma 4)\n"
        << "  --top-k N                    Default top-k (default: 64)\n"
        << "  --top-p F                    Default top-p (default: 0.95)\n"
        << "  --min-p F                    Default min-p (default: 0.0)\n"
        << "  --repeat-penalty F           Default repeat penalty (default: 1.0)\n"
        << "  --max-tokens N               Default max_tokens if omitted by client (default: 32768)\n"
        << "  --prefix-cache | --no-prefix-cache  Reuse warm idle-slot KV prefixes across requests (default: on)\n"
        << "  --shared-prefix-cache        Allow anonymous prefix sharing (trusted clients only)\n"
        << "  --no-decode-graph            Disable HIP decode graph capture\n"
        << "  --prefill-chunk N            WMMA prefill chunk size (default: 1024)\n"
        << "  --mmproj PATH|NAME|auto      Opt-in vision projector GGUF (Gemma 4 / Qwen4; omitted = text-only, +0 B VRAM)\n"
        << "  --mmproj-dir DIR             Directory for local projectors (default: ./mmproj or <exe>/mmproj; env: G4_MMPROJ_DIR)\n"
        << "  --vision resident|dynamic    Vision encoder residency (default: resident; dynamic pins weights in host RAM and borrows up to 1.55 GiB VRAM/expert cache on demand)\n"
        << "  --vision-max-tokens N        Vision soft token budget (Gemma 4: 70|140|280|560|1120 default 280; Qwen4: 16..4096 default 576)\n"
        << "  --vision-batch-tokens auto|N Vision GPU batch scratch token capacity (default: auto)\n"
        << "  --cpu-threads N              CPU thread budget for vision decode & MoE offload (default: auto)\n"
        << "  --auto-offload               Auto-enable CPU-GPU MoE offload if worst-case exceeds VRAM (default: on)\n"
        << "  --no-auto-offload            Strictly fail on VRAM OOM instead of enabling CPU-GPU offload\n"
        << "  --elastic-offload | --no-elastic-offload  Use ROCm VMM shared KV<->Expert slabs on auto-offload (default: on)\n"
        << "  --offload-experts-per-layer N  Manually offload N MoE experts per layer to pinned RAM (0..512; model-capped)\n"
        << "  --ple-cache-mib N            Optional host RAM cache in MiB for Qwen4 Layer-1 PLE table (0=NVMe streaming; env: G4_PLE_CACHE_MIB)\n"
        << "  --vram-budget-mib N          Cap usable VRAM budget in MiB for admission & auto-offload (0=full GPU)\n"
        << "  --vram-reserve-mib N         Extra free VRAM headroom in MiB reserved for desktop/driver (default: 256)\n";
}

} // namespace

extern "C" G4_ENGINE_API int failnot_server_main(int argc, char** argv) {
    try {
        ServerConfig cfg;
        auto env_truthy = [](const char* v) {
            return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
        };
        auto set_env_if_unset = [](const char* name, const char* val) {
            if (const char* cur = std::getenv(name); cur && *cur) return;
#ifdef _WIN32
            _putenv_s(name, val);
#else
            ::setenv(name, val, 0);
#endif
        };
        if (const char* v = std::getenv("G4_MTP_TREE"); v && *v) {
            cfg.mtp_opts.use_tree = env_truthy(v);
            cfg.mtp_tree_set = true;
        }
        if (const char* v = std::getenv("G4_FAST"); v && *v) {
            cfg.fast_mode = env_truthy(v);
        }
        if (const char* v = std::getenv("G4_PLE_CACHE_MIB"); v && *v) {
            cfg.model_opts.ple_cache_mib = parse_u64(v);
        }
        if (const char* v = std::getenv("G4_KV_TRANSFORM"); v && *v) {
            if (!g4::parse_kv_transform(v, cfg.model_opts.kv_transform)) {
                throw std::invalid_argument(std::string("unsupported G4_KV_TRANSFORM: ") + v);
            }
        }
        cfg.model_opts.context = 32768;
        cfg.model_opts.sessions = 4;
        cfg.model_opts.diagnostic_name = "server";
        cfg.model_opts.kv_format = g4::KvFormat::f16;
        cfg.model_opts.prefill_backend = g4::PrefillBackend::wmma;
        cfg.model_opts.prefill_chunk = 1024;
        cfg.model_opts.fast_attention = true;
        cfg.model_opts.tiled_prefill_attention = true;
        cfg.model_opts.decode_graph = true;
        cfg.model_opts.local_attention_splits = 32;
        cfg.model_opts.global_attention_splits = 32;
        // Official Gemma 4 26B-A4B model card defaults.
        cfg.model_opts.sampling.greedy = false;
        cfg.model_opts.sampling.temperature = 1.0f;
        cfg.model_opts.sampling.top_k = 64;
        cfg.model_opts.sampling.top_p = 0.95f;
        cfg.model_opts.sampling.min_p = 0.0f;
        cfg.model_opts.sampling.repeat_penalty = 1.0f;
        cfg.model_opts.sampling.seed = 42;

        bool list_models = false;
        bool list_gpus = false;
        g4::GpuSelectOptions gpu_opts{};
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto value = [&]() {
                if (++i >= argc) throw std::invalid_argument("missing value for " + a);
                return std::string(argv[i]);
            };
            if (a == "--help" || a == "-h") { print_help(); return 0; }
            else if (a == "--gpu") gpu_opts.cli_gpu = value();
            else if (a == "--devices") gpu_opts.cli_devices = value();
            else if (a == "--list-gpus") list_gpus = true;
            else if (a == "--model" || a == "-m") cfg.model_path = value();
            else if (a == "--mtp-model") cfg.mtp_model_path = value();
            else if (a == "--dflash2-model")
                throw std::invalid_argument("DFlash 2 is disabled in failnot-server");
            else if (a == "--lora") {
                cfg.model_opts.lora_path = value();
                if (cfg.model_opts.lora_path.empty()) throw std::invalid_argument("--lora requires a non-empty path");
            } else if (a == "--lora-scale") {
                const auto scale = value();
                if (scale.empty()) throw std::invalid_argument("--lora-scale must be finite");
                cfg.model_opts.lora_scale = parse_f32(scale);
                if (!std::isfinite(cfg.model_opts.lora_scale))
                    throw std::invalid_argument("--lora-scale must be finite");
            } else if (a == "--mtp-draft-tokens") {
                const uint32_t k = parse_u32(value());
                if (k < 1u || k > 15u) throw std::invalid_argument("--mtp-draft-tokens must be 1..15");
                cfg.mtp_opts.draft_tokens = k;
                cfg.mtp_draft_tokens_set = true;
            } else if (a == "--mtp-min-prob") {
                const float p = parse_f32(value());
                if (!std::isfinite(p) || p < 0.0f || p > 1.0f)
                    throw std::invalid_argument("--mtp-min-prob must be in [0, 1]");
                cfg.mtp_opts.min_prob = p;
            } else if (a == "--no-mtp-graph") cfg.mtp_opts.use_graph = false;
            else if (a == "--mtp-graph") cfg.mtp_opts.use_graph = true;
            else if (a == "--mtp-tree") { cfg.mtp_opts.use_tree = true; cfg.mtp_tree_set = true; }
            else if (a == "--no-mtp-tree") { cfg.mtp_opts.use_tree = false; cfg.mtp_tree_set = true; }
            else if (a == "--fast") cfg.fast_mode = true;
            else if (a == "--no-fast") cfg.fast_mode = false;
            else if (a == "--no-keqv-kv") cfg.model_opts.keqv_global_kv = false;
            else if (a == "--keqv-kv") cfg.model_opts.keqv_global_kv = true;
            else if (a == "--model-dir") cfg.model_dir = value();
            else if (a == "--mmproj") cfg.mmproj_path = value();
            else if (a == "--mmproj-dir") cfg.mmproj_dir = value();
            else if (a == "--audio-mmproj") {
                throw std::invalid_argument("--audio-mmproj is not supported in this build (still images only in PR #1)");
            }
            else if (a == "--list-models") list_models = true;
            else if (a == "--vision") {
                const auto m = value();
                if (m == "resident") cfg.vision_mode = g4::VisionMode::resident;
                else if (m == "dynamic") cfg.vision_mode = g4::VisionMode::dynamic;
                else throw std::invalid_argument("--vision must be resident or dynamic (got: " + m + ")");
            } else if (a == "--vision-max-tokens") {
                cfg.vision_max_tokens = parse_u32(value());
                cfg.vision_max_tokens_set = true;
            } else if (a == "--vision-batch-tokens") {
                auto v = value();
                if (v == "auto") {
                    cfg.vision_batch_auto = true;
                    cfg.vision_batch_tokens = 0;
                } else {
                    cfg.vision_batch_auto = false;
                    cfg.vision_batch_tokens = parse_u32(v);
                }
            } else if (a == "--cpu-threads") {
                cfg.cpu_threads = parse_u32(value());
                cfg.model_opts.cpu_threads = cfg.cpu_threads;
            } else if (a == "--auto-offload") {
                cfg.model_opts.auto_offload = true;
            } else if (a == "--no-auto-offload") {
                cfg.model_opts.auto_offload = false;
            } else if (a == "--elastic-offload") {
                cfg.model_opts.elastic_offload = true;
            } else if (a == "--no-elastic-offload") {
                cfg.model_opts.elastic_offload = false;
            } else if (a == "--offload-experts-per-layer") {
                const uint32_t k = parse_u32(value());
                if (k > 512u) throw std::invalid_argument("--offload-experts-per-layer must be 0..512");
                cfg.model_opts.offload_experts_per_layer = k;
            } else if (a == "--ple-cache-mib") {
                cfg.model_opts.ple_cache_mib = parse_u64(value());
            } else if (a == "--vram-budget-mib") {
                const uint64_t mib = parse_u64(value());
                if (mib > (std::numeric_limits<uint64_t>::max() >> 20))
                    throw std::invalid_argument("--vram-budget-mib value out of range");
                cfg.model_opts.vram_budget_bytes = mib << 20;
            } else if (a == "--vram-reserve-mib") {
                const uint64_t mib = parse_u64(value());
                if (mib > (std::numeric_limits<uint64_t>::max() >> 20))
                    throw std::invalid_argument("--vram-reserve-mib value out of range");
                cfg.model_opts.reserve_bytes = mib << 20;
            } else if (a == "--model-name") cfg.model_name = value();
            else if (a == "--host") cfg.host = value();
            else if (a == "--port") {
                const uint32_t p = parse_u32(value());
                if (p == 0 || p > 65535) throw std::invalid_argument("port must be 1..65535");
                cfg.port = static_cast<uint16_t>(p);
            } else if (a == "--sessions" || a == "--parallel") cfg.model_opts.sessions = parse_u32(value());
            else if (a == "--context" || a == "--ctx-size") cfg.model_opts.context = parse_u32(value());
            else if (a == "--kv-format") {
                auto f = value();
                if (!g4::parse_kv_format(f, cfg.model_opts.kv_format))
                    throw std::invalid_argument("unsupported KV format: " + f);
            } else if (a == "--kv-k-format") {
                auto f = value();
                g4::KvFormat fmt{};
                if (!g4::parse_kv_format(f, fmt)) throw std::invalid_argument("unsupported K KV format: " + f);
                cfg.model_opts.kv_k_format = fmt;
            } else if (a == "--kv-v-format") {
                auto f = value();
                g4::KvFormat fmt{};
                if (!g4::parse_kv_format(f, fmt)) throw std::invalid_argument("unsupported V KV format: " + f);
                cfg.model_opts.kv_v_format = fmt;
            } else if (a == "--kv-transform") {
                auto xform = value();
                if (!g4::parse_kv_transform(xform, cfg.model_opts.kv_transform))
                    throw std::invalid_argument("unsupported KV transform: " + xform);
            } else if (a == "--paged-kv") {
                cfg.model_opts.paged_kv = true;
            } else if (a == "--kv-pool-tokens") {
                auto v = value();
                cfg.model_opts.paged_kv = true;
                if (v == "auto") { cfg.kv_pool_auto = true; cfg.model_opts.kv_pool_tokens = 0; }
                else { cfg.kv_pool_auto = false; cfg.model_opts.kv_pool_tokens = parse_u32(v); }
            } else if (a == "--thinking") {
                cfg.default_thinking = true;
                cfg.default_thinking_explicit = true;
            } else if (a == "--no-thinking") {
                cfg.default_thinking = false;
                cfg.default_thinking_explicit = true;
            } else if (a == "--thinking-budget") {
                cfg.default_thinking_budget = parse_u32(value());
                cfg.default_thinking = (cfg.default_thinking_budget > 0);
                cfg.default_thinking_explicit = true;
            } else if (a == "--greedy") {
                cfg.model_opts.sampling.greedy = true;
                cfg.model_opts.sampling.temperature = 0.f;
                cfg.temperature_explicit = true;
            } else if (a == "--temp" || a == "--temperature") {
                cfg.model_opts.sampling.temperature = parse_f32(value());
                cfg.model_opts.sampling.greedy = (cfg.model_opts.sampling.temperature <= 0.f);
                cfg.temperature_explicit = true;
            } else if (a == "--top-k") {
                cfg.model_opts.sampling.top_k = static_cast<int>(parse_u32(value()));
                cfg.top_k_explicit = true;
            } else if (a == "--top-p") {
                cfg.model_opts.sampling.top_p = parse_f32(value());
                cfg.top_p_explicit = true;
            }
            else if (a == "--min-p") cfg.model_opts.sampling.min_p = parse_f32(value());
            else if (a == "--repeat-penalty") cfg.model_opts.sampling.repeat_penalty = parse_f32(value());
            else if (a == "--presence-penalty") {
                cfg.model_opts.sampling.presence_penalty = parse_f32(value());
                cfg.presence_penalty_explicit = true;
            }
            else if (a == "--frequency-penalty") cfg.model_opts.sampling.frequency_penalty = parse_f32(value());
            else if (a == "--repeat-last-n") cfg.model_opts.sampling.repeat_last_n = parse_u32(value());
            else if (a == "--seed") cfg.model_opts.sampling.seed = parse_u64(value());
            else if (a == "--max-tokens") cfg.default_max_tokens = parse_u32(value());
            else if (a == "--prefix-cache") cfg.prefix_cache = true;
            else if (a == "--no-prefix-cache") cfg.prefix_cache = false;
            else if (a == "--shared-prefix-cache") { cfg.prefix_cache = true; cfg.shared_prefix_cache = true; }
            else if (a == "--prefill-chunk") cfg.model_opts.prefill_chunk = parse_u32(value());
            else if (a == "--no-decode-graph") cfg.model_opts.decode_graph = false;
            else if (a == "--decode-graph") cfg.model_opts.decode_graph = true;
            else if (a == "--fast-attention") cfg.model_opts.fast_attention = true;
            else if (a == "--tiled-prefill-attention") cfg.model_opts.tiled_prefill_attention = true;
            else if (a == "--backend") {
                auto b = value();
                if (b == "packed4") cfg.linear_backend = g4::gpu::LinearBackend::packed4;
                else if (b == "wave32") cfg.linear_backend = g4::gpu::LinearBackend::wave32;
                else if (b == "reference") cfg.linear_backend = g4::gpu::LinearBackend::reference;
                else throw std::invalid_argument("unsupported backend: " + b);
            } else if (a == "--prefill-backend") {
                auto b = value();
                if (b == "wmma") cfg.model_opts.prefill_backend = g4::PrefillBackend::wmma;
                else if (b == "rocblas") cfg.model_opts.prefill_backend = g4::PrefillBackend::rocblas;
                else if (b == "sequential") cfg.model_opts.prefill_backend = g4::PrefillBackend::sequential;
                else throw std::invalid_argument("unsupported prefill backend: " + b);
            } else {
                throw std::invalid_argument("unknown option: " + a);
            }
        }

        if (list_gpus) {
            g4::format_gpu_list(std::cout, g4::discover_gpus());
            std::cout << std::flush;
            return 0;
        }

        g4::ModelRegistryConfig registry_cfg;
        registry_cfg.model_dir = cfg.model_dir;
        registry_cfg.mmproj_dir = cfg.mmproj_dir;
        registry_cfg.exe_dir = g4::detect_executable_dir(argc > 0 ? argv[0] : nullptr);
        cfg.registry.emplace(registry_cfg);

        if (list_models) {
            g4::print_discovered_inventory(std::cout, *cfg.registry);
            return 0;
        }

        // Apply sysfs-first GPU selection BEFORE any HIP/ROCm runtime call so unsupported
        // APU iGPUs (e.g. gfx1035/gfx1036) are filtered out before HSA initialization.
        const g4::GpuSelectionResult gpu_sel = g4::apply_pre_hip_gpu_selection(gpu_opts);
        cfg.model_opts.parallel.device_ids = gpu_sel.parallel_device_ids;
        std::cerr << g4::format_startup_gpu_summary(gpu_sel) << std::endl;
        if (gpu_sel.requires_multi_gpu()) {
            throw std::invalid_argument(g4::format_multi_gpu_unsupported_error(gpu_sel));
        }

        if (cfg.vision_mode == g4::VisionMode::dynamic && cfg.mmproj_path.empty()) {
            throw std::invalid_argument("--vision dynamic requires --mmproj PATH|NAME|auto");
        }

        cfg.model_path = cfg.registry->resolve_model(cfg.model_path).string();
        if (cfg.model_name.empty()) cfg.model_name = basename_of(cfg.model_path);

        std::cerr << "[startup] opening GGUF " << cfg.model_path << "..." << std::endl;
        auto reader = std::make_unique<g4::GgufReader>(cfg.model_path);
        const bool is_qwen4 = g4::is_qwen4_35b(*reader);
        if (is_qwen4) {
            cfg.model_opts.prefill_passes = 1;
        }
        if (!cfg.model_opts.lora_path.empty() && !is_qwen4)
            throw std::invalid_argument("--lora is only supported on Qwen4-35B-A3B");
        const uint32_t target_hidden_dim = read_model_embedding_length(*reader);
        if (!cfg.vision_max_tokens_set) {
            cfg.vision_max_tokens = is_qwen4 ? 576u : 280u;
        }
        if (cfg.vision_max_tokens_set || !cfg.mmproj_path.empty()) {
            if (is_qwen4) {
                if (!g4::is_valid_qwen4_vision_max_tokens(cfg.vision_max_tokens)) {
                    throw std::invalid_argument("--vision-max-tokens must be in 16..4096 for Qwen4");
                }
            } else if (!g4::is_valid_vision_max_tokens(cfg.vision_max_tokens)) {
                throw std::invalid_argument("--vision-max-tokens must be one of 70, 140, 280, 560, 1120");
            }
        }
        if (auto resolved_mmproj = cfg.registry->resolve_mmproj(cfg.mmproj_path, target_hidden_dim)) {
            cfg.mmproj_path = resolved_mmproj->string();
        }
        if (cfg.fast_mode && !is_qwen4) {
            set_env_if_unset("G4_ULTRA_FAST", "1");
        }
        std::unique_ptr<g4::GgufReader> mtp_reader;
        uint64_t mtp_reserve_bytes = 0;
        if (!cfg.mtp_model_path.empty()) {
            if (auto resolved_mtp = cfg.registry->resolve_mtp(cfg.mtp_model_path, target_hidden_dim)) {
                cfg.mtp_model_path = resolved_mtp->string();
            }
            mtp_reader = std::make_unique<g4::GgufReader>(cfg.mtp_model_path);
            const auto mtp_plan = g4::inspect_mtp(*mtp_reader);
            if (target_hidden_dim != 0u && mtp_plan.backbone_hidden_dim != target_hidden_dim) {
                throw std::invalid_argument(
                    "MTP checkpoint backbone_hidden_dim (" + std::to_string(mtp_plan.backbone_hidden_dim) +
                    ") does not match target model embedding_length (" + std::to_string(target_hidden_dim) + ")");
            }
            if (cfg.fast_mode) {
                if (mtp_plan.backbone_hidden_dim == 5376u) {
                    set_env_if_unset("G4_31B_VERIFY_FAST", "1");
                    if (!cfg.mtp_tree_set) cfg.mtp_opts.use_tree = true;
                } else if (mtp_plan.backbone_hidden_dim == 2816u) {
                    set_env_if_unset("G4_26B_VERIFY_FAST", "1");
                }
            }
            if (!cfg.mtp_draft_tokens_set && mtp_plan.backbone_hidden_dim == 2816u) {
                cfg.mtp_opts.draft_tokens = 4u;
            }
            mtp_reserve_bytes = g4::estimate_mtp_reserve_bytes(mtp_plan, cfg.model_opts);
        }

        if (cfg.model_opts.parallel.device_ids.size() == 1u) {
            const hipError_t err = hipSetDevice(cfg.model_opts.parallel.device_ids[0]);
            if (err != hipSuccess) {
                throw std::runtime_error(
                    "hipSetDevice(" + std::to_string(cfg.model_opts.parallel.device_ids[0]) +
                    ") failed: " + hipGetErrorString(err));
            }
        }

        // Opt-in vision encoder: validate projector width BEFORE GPU upload, and load BEFORE
        // auto paged-KV sizing so hipMemGetInfo reflects exact remaining VRAM after vision
        // weights + static scratch arena (and unmap mmproj immediately).
        std::unique_ptr<g4::VisionEncoder> vision;
        if (!cfg.mmproj_path.empty()) {
            std::cerr << "[startup] loading vision projector " << cfg.mmproj_path << "..." << std::endl;
            cfg.model_opts.vision_max_tokens = cfg.vision_max_tokens;
            g4::VisionOptions vopts;
            vopts.max_soft_tokens = cfg.vision_max_tokens;
            vopts.mode = cfg.vision_mode;
            if (!cfg.vision_batch_auto) {
                if (cfg.vision_batch_tokens < cfg.vision_max_tokens || cfg.vision_batch_tokens > 4096u) {
                    throw std::invalid_argument("--vision-batch-tokens must be >= --vision-max-tokens and <= 4096");
                }
                vopts.max_batch_soft_tokens = cfg.vision_batch_tokens;
            } else {
                // Keep batch arena at vision_max_tokens in dynamic mode to minimize transient borrow size.
                // In resident mode, auto-expand up to 1120 soft tokens when free VRAM has >= 512 MiB headroom.
                const uint32_t target_batch = std::max<uint32_t>(cfg.vision_max_tokens, 1120u);
                vopts.max_batch_soft_tokens = cfg.vision_max_tokens;
                if (cfg.vision_mode == g4::VisionMode::resident && target_batch > cfg.vision_max_tokens) {
                    g4::VisionOptions cand_vopts = vopts;
                    cand_vopts.max_batch_soft_tokens = target_batch;
                    const auto vplan_cand = g4::inspect_vision(std::filesystem::path(cfg.mmproj_path), cand_vopts);
                    g4::ModelOptions probe_opts = cfg.model_opts;
                    if (cfg.kv_pool_auto) probe_opts.kv_pool_tokens = g4::kKvPageTokens;
                    const auto llm_plan = g4::inspect_model(*reader, probe_opts);
                    size_t free_b = 0, total_b = 0;
                    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
                        uint64_t avail_b = uint64_t(free_b);
                        if (cfg.model_opts.vram_budget_bytes > 0) {
                            avail_b = std::min(avail_b, cfg.model_opts.vram_budget_bytes);
                        }
                        if (avail_b > llm_plan.total_bytes() + vplan_cand.total_bytes() + (512ull << 20)) {
                            vopts.max_batch_soft_tokens = target_batch;
                        }
                    }
                }
            }
            const auto vplan = g4::inspect_vision(std::filesystem::path(cfg.mmproj_path), vopts);
            if (target_hidden_dim != 0u && target_hidden_dim != vplan.projection_dim) {
                throw std::invalid_argument(
                    "mmproj projection_dim (" + std::to_string(vplan.projection_dim) +
                    ") does not match model embedding_length (" + std::to_string(target_hidden_dim) + ")");
            }
            vision = std::make_unique<g4::VisionEncoder>(std::filesystem::path(cfg.mmproj_path), vopts);
            cfg.vision_arch_name = (vision->config().arch == g4::VisionArch::qwen3vl_merger)
                ? "qwen3vl_merger" : "gemma4v";
            if (vision->is_dynamic()) {
                cfg.model_opts.vision_dynamic_borrow_bytes = vision->dynamic_arena_bytes();
            } else if (cfg.model_opts.vram_budget_bytes > 0) {
                const uint64_t vb = vision->inspection().total_bytes();
                cfg.model_opts.vram_budget_bytes = (cfg.model_opts.vram_budget_bytes > vb)
                    ? (cfg.model_opts.vram_budget_bytes - vb) : 1ull;
            }
        }

        std::cerr << "[startup] sizing KV pool / loading model weights to GPU..." << std::endl;
        if (cfg.kv_pool_auto) {
            size_t free_bytes = 0, total_bytes = 0;
            const auto err = hipMemGetInfo(&free_bytes, &total_bytes);
            if (err != hipSuccess) throw std::runtime_error(std::string("hipMemGetInfo failed: ") + hipGetErrorString(err));
            uint64_t avail = uint64_t(free_bytes);
            if (cfg.model_opts.vram_budget_bytes > 0) avail = std::min(avail, cfg.model_opts.vram_budget_bytes);
            avail -= std::min(avail, mtp_reserve_bytes);
            cfg.model_opts.kv_pool_tokens = g4::recommend_paged_kv_pool_tokens(*reader, cfg.model_opts, avail);
        }
        if (mtp_reserve_bytes > 0) {
            size_t free_bytes = 0, total_bytes = 0;
            const auto err = hipMemGetInfo(&free_bytes, &total_bytes);
            if (err != hipSuccess) throw std::runtime_error(std::string("hipMemGetInfo failed: ") + hipGetErrorString(err));
            uint64_t avail = uint64_t(free_bytes);
            if (cfg.model_opts.vram_budget_bytes > 0) avail = std::min(avail, cfg.model_opts.vram_budget_bytes);
            cfg.model_opts.vram_budget_bytes = (avail > mtp_reserve_bytes) ? (avail - mtp_reserve_bytes) : 1ull;
        }

        g4::Tokenizer tokenizer(*reader);
        // Official Qwen4 chat template defaults to thinking ON (effort="high") when CLI omits --thinking/--no-thinking;
        // Gemma 4 preserves its official default (thinking OFF).
        if (tokenizer.family() == g4::TokenizerFamily::qwen_bpe) {
            if (!cfg.default_thinking_explicit) cfg.default_thinking = true;
            if (!cfg.top_k_explicit) cfg.model_opts.sampling.top_k = 20;
        }
        g4::gpu::set_linear_backend(cfg.linear_backend);
        g4::Model model(*reader, cfg.model_opts);
        // Release the GGUF file mapping immediately after Tokenizer and Model
        // construction so mapped pages do not remain pinned in host RAM.
        reader.reset();
        if (mtp_reader) {
            model.attach_mtp(*mtp_reader, cfg.mtp_opts);
            mtp_reader.reset();
        }
        if (vision && vision->inspection().projection_dim != model.hidden_dim()) {
            throw std::invalid_argument(
                "mmproj projection_dim (" + std::to_string(vision->inspection().projection_dim) +
                ") does not match model hidden_dim (" + std::to_string(model.hidden_dim()) + ")");
        }
        const auto plan = model.inspection();
        const auto kv_stats = model.paged_kv_stats();

        std::cerr << "failnot-server loaded model=" << cfg.model_name
                  << " arch=" << plan.size_label
                  << " sessions=" << cfg.model_opts.sessions
                  << " context=" << cfg.model_opts.context
                  << " kv=" << g4::kv_format_name(cfg.model_opts.effective_kv_k_format())
                  << "/" << g4::kv_format_name(cfg.model_opts.effective_kv_v_format())
                  << " kv_transform=" << g4::kv_transform_name(cfg.model_opts.kv_transform)
                  << " keqv_kv=" << (plan.keqv_global_kv ? "on" : "off")
                  << " paged_kv=" << (kv_stats.enabled ? "true" : "false")
                  << " pages=" << kv_stats.total_pages
                  << " required_mib=" << ((plan.total_bytes() + plan.mtp_weight_bytes + plan.mtp_scratch_bytes) >> 20)
                  << " second_lane_mib=" << (plan.second_lane_bytes >> 20)
                  << " prefix_cache=" << (cfg.prefix_cache ? "on" : "off")
                  << " thinking=" << (cfg.default_thinking ? "on" : "off")
                  << " thinking_budget=" << cfg.default_thinking_budget;
        if (model.has_mtp()) {
            const auto ms = model.mtp_stats();
            std::cerr << " mtp=on(K=" << ms.draft_tokens
                      << ",graph=" << (cfg.mtp_opts.use_graph ? "on" : "off")
                      << ",tree=" << (cfg.mtp_opts.use_tree ? "on" : "off")
                      << ",weight_mib=" << (ms.weight_bytes >> 20)
                      << ",scratch_mib=" << (ms.scratch_bytes >> 20) << ")";
        } else {
            std::cerr << " mtp=off";
        }
        if (vision) {
            const auto& vplan = vision->inspection();
            if (vision->is_dynamic()) {
                const auto vd = vision->dynamic_stats();
                const auto va = model.vision_arena_stats();
                std::cerr << " vision=dynamic vision_max_tokens=" << cfg.vision_max_tokens
                          << " vision_batch_tokens=" << vplan.max_batch_soft_tokens
                          << " vision_pinned_host_mib=" << (vd.host_weight_bytes >> 20)
                          << " vision_host_pinned=" << (vd.host_pinned ? "true" : "false")
                          << " vision_arena_mib=" << (vd.arena_bytes >> 20)
                          << " vision_lender_cap_mib=" << (va.lender_capacity_bytes >> 20);
            } else {
                std::cerr << " vision=on vision_max_tokens=" << cfg.vision_max_tokens
                          << " vision_batch_tokens=" << vplan.max_batch_soft_tokens
                          << " vision_weight_mib=" << (vplan.weight_bytes >> 20)
                          << " vision_scratch_mib=" << (vplan.scratch_bytes >> 20);
            }
        } else {
            std::cerr << " vision=off";
        }
        if (plan.elastic_active) {
            std::cerr << " offload=elastic_vmm(init=" << plan.offload_experts_per_layer << "/" << plan.expert_count
                      << ",slabs=" << plan.elastic_total_slabs
                      << ",exp_slabs=" << plan.elastic_expert_slabs
                      << ",init_kv_pages=" << plan.elastic_initial_kv_pages
                      << ",mirror=" << plan.elastic_host_mirror_mode << ")"
                      << " offload_host_mib=" << (plan.offload_host_bytes >> 20)
                      << " cpu_isa=" << plan.cpu_isa
                      << " cpu_threads=" << plan.cpu_threads;
        } else if (plan.offload_experts_per_layer > 0) {
            std::cerr << " offload=" << plan.offload_experts_per_layer << "/" << plan.expert_count
                      << " auto_offload=" << (plan.auto_offload_triggered ? "triggered" : "manual")
                      << " offload_host_mib=" << (plan.offload_host_bytes >> 20)
                      << " cpu_isa=" << plan.cpu_isa
                      << " cpu_threads=" << plan.cpu_threads;
        } else if (plan.expert_count > 0) {
            std::cerr << " offload=0/" << plan.expert_count << "(gpu-resident)";
        } else {
            std::cerr << " offload=none(dense)";
        }
        if (plan.architecture == "qwen4exp" || cfg.model_opts.ple_cache_mib > 0) {
            std::cerr << " ple_cache_mib=" << cfg.model_opts.ple_cache_mib;
        }
        std::cerr << std::endl;

#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
        struct WinsockCleanup {
            ~WinsockCleanup() { WSACleanup(); }
        } winsock_cleanup;
        (void)SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
        std::signal(SIGPIPE, SIG_IGN);
#endif
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);

        SocketGuard listener(::socket(AF_INET, SOCK_STREAM, 0));
        const SocketHandle listen_fd = listener.fd;
        if (listen_fd == kInvalidSocket) throw std::runtime_error("socket() failed");

        int opt = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg.port);
        if (cfg.host == "0.0.0.0" || cfg.host == "*") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
            throw std::invalid_argument("invalid IPv4 bind address: " + cfg.host);
        }

        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("bind() failed on " + cfg.host + ":" + std::to_string(cfg.port));
        }
        if (::listen(listen_fd, 64) != 0) {
            throw std::runtime_error("listen() failed");
        }

        EngineScheduler scheduler(model, tokenizer, cfg, vision.get());
        ClientConnections clients(scheduler, tokenizer, cfg);
        std::cerr << "failnot-server listening on http://" << cfg.host << ":" << cfg.port
                  << " (OpenAI API: /v1/chat/completions, /v1/completions, /v1/models, /health)\n"
                  << std::flush;

        while (!g_shutdown.load()) {
#ifdef _WIN32
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(listen_fd, &rfds);
            timeval tv{};
            tv.tv_sec = 0;
            tv.tv_usec = 250000;
            const int sel = ::select(0, &rfds, nullptr, nullptr, &tv);
#else
            pollfd ready{listen_fd, POLLIN, 0};
            const int sel = ::poll(&ready, 1, 250);
#endif
            if (sel <= 0) continue;
#ifndef _WIN32
            if (!(ready.revents & POLLIN)) break;
#endif
            if (g_shutdown.load()) break;

            sockaddr_in cli_addr{};
            socklen_t cli_len = sizeof(cli_addr);
            SocketHandle cli_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
            if (cli_fd == kInvalidSocket) continue;

            int nodelay = 1;
            ::setsockopt(cli_fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

            clients.start(SocketGuard(cli_fd));
        }

        close_socket(listen_fd);
        listener.fd = kInvalidSocket;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "failnot-server: " << e.what() << "\n";
        return 1;
    }
}
