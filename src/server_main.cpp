#include "g4/chat.hpp"
#include "g4/json.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"

#include <hip/hip_runtime.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline void close_socket(SocketHandle s) { if (s != kInvalidSocket) closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
inline void close_socket(SocketHandle s) { if (s != kInvalidSocket) ::close(s); }
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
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

void signal_handler(int) {
    g_shutdown.store(true);
}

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

bool read_http_request(SocketHandle fd, HttpRequest& req) {
    constexpr size_t kMaxHeaderBytes = 64 * 1024;
    constexpr size_t kMaxBodyBytes = 32 * 1024 * 1024;
    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
#ifdef _WIN32
        const int n = ::recv(fd, buf, sizeof(buf), 0);
#else
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > kMaxHeaderBytes && header_end == std::string::npos) return false;
    }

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
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        req.headers[std::move(k)] = std::move(v);
    }

    const auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        std::string decoded;
        size_t pos = 0;
        while (true) {
            while (body_part.find("\r\n", pos) == std::string::npos) {
#ifdef _WIN32
                const int n = ::recv(fd, buf, sizeof(buf), 0);
#else
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
                if (n <= 0) return false;
                body_part.append(buf, static_cast<size_t>(n));
                if (body_part.size() > kMaxBodyBytes) return false;
            }
            const size_t crlf = body_part.find("\r\n", pos);
            const std::string hex_len = body_part.substr(pos, crlf - pos);
            size_t chunk_len = 0;
            try {
                chunk_len = std::stoull(hex_len, nullptr, 16);
            } catch (...) {
                return false;
            }
            pos = crlf + 2;
            if (chunk_len == 0) break;
            if (decoded.size() + chunk_len > kMaxBodyBytes) return false;
            while (body_part.size() < pos + chunk_len + 2) {
#ifdef _WIN32
                const int n = ::recv(fd, buf, sizeof(buf), 0);
#else
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
                if (n <= 0) return false;
                body_part.append(buf, static_cast<size_t>(n));
            }
            decoded.append(body_part, pos, chunk_len);
            pos += chunk_len + 2;
        }
        req.body = std::move(decoded);
        return true;
    }

    size_t content_len = 0;
    if (auto cl_it = req.headers.find("content-length"); cl_it != req.headers.end()) {
        try {
            content_len = std::stoull(cl_it->second);
        } catch (...) {
            return false;
        }
    }
    if (content_len > kMaxBodyBytes) return false;
    while (body_part.size() < content_len) {
#ifdef _WIN32
        const int n = ::recv(fd, buf, sizeof(buf), 0);
#else
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        body_part.append(buf, static_cast<size_t>(n));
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

void send_sse_headers(SocketHandle fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    (void)send_str(fd, hdr);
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
            std::string out = pending.substr(0, earliest);
            pending.clear();
            return out;
        }
        if (pending.size() >= max_len) {
            const size_t safe = pending.size() - (max_len - 1);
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
};

struct StreamEvent {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<g4::ToolCall> tool_calls;
    bool done = false;
    std::string finish_reason; // "stop" | "length" | "tool_calls" | "error"
    std::string error_message;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t reasoning_tokens = 0;
};

struct InferenceJob {
    std::string id;
    bool is_chat = true;
    bool enable_thinking = false;
    bool started_in_thinking = false;
    uint32_t thinking_budget = 0; // 0 = unlimited when thinking enabled.
    uint32_t max_tokens = 4096;
    std::vector<uint32_t> prompt_tokens;
    g4::SamplingOptions sampling{};
    std::vector<std::string> stop_strings;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<StreamEvent> events;
    std::atomic<bool> cancelled{false};

    void push_event(StreamEvent ev) {
        {
            std::lock_guard<std::mutex> lk(mu);
            events.push_back(std::move(ev));
        }
        cv.notify_one();
    }
};

struct ServerConfig {
    std::string model_path;
    std::string model_name;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    g4::ModelOptions model_opts{};
    bool kv_pool_auto = false;
    g4::gpu::LinearBackend linear_backend = g4::gpu::LinearBackend::packed4;
    bool default_thinking = false;
    uint32_t default_thinking_budget = 0;
    uint32_t default_max_tokens = 32768;
};

class EngineScheduler {
public:
    EngineScheduler(g4::Model& model, const g4::Tokenizer& tok, const ServerConfig& cfg)
        : model_(model), tok_(tok), cfg_(cfg), id_close_channel_(tok.special_token("<channel|>")) {
        slots_.resize(cfg.model_opts.sessions);
        worker_ = std::thread([this]() { run_loop(); });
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

    void enqueue(std::shared_ptr<InferenceJob> job) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            queue_.push_back(std::move(job));
        }
        q_cv_.notify_one();
    }

    struct HealthSnapshot {
        size_t active = 0;
        size_t queued = 0;
        g4::Model::PagedKvStats kv{};
    };

    HealthSnapshot health() {
        HealthSnapshot h;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            h.queued = queue_.size();
        }
        std::lock_guard<std::mutex> lk(stat_mu_);
        h.active = active_count_;
        h.kv = last_kv_stats_;
        return h;
    }

private:
    struct ActiveSlot {
        std::shared_ptr<InferenceJob> job;
        std::unique_ptr<g4::Gemma4OutputParser> parser;
        std::unique_ptr<StopBuffer> stop_buf;
        uint32_t next_token = 0;
        uint32_t generated = 0;
        bool force_close_pending = false;
        bool budget_closed = false;
        bool saw_tool_call = false;
        bool needs_first_emit = false;
    };

    g4::Model& model_;
    const g4::Tokenizer& tok_;
    const ServerConfig& cfg_;
    g4::TokenId id_close_channel_ = -1;

    std::vector<ActiveSlot> slots_;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<InferenceJob>> queue_;
    bool stopping_ = false;

    std::mutex stat_mu_;
    size_t active_count_ = 0;
    g4::Model::PagedKvStats last_kv_stats_{};
    std::thread worker_;

    void update_stats() {
        size_t act = 0;
        for (const auto& s : slots_) if (s.job) ++act;
        auto kv = model_.paged_kv_stats();
        std::lock_guard<std::mutex> lk(stat_mu_);
        active_count_ = act;
        last_kv_stats_ = std::move(kv);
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
        ev.prompt_tokens = static_cast<uint32_t>(sl.job->prompt_tokens.size());
        ev.completion_tokens = sl.generated;
        sl.job->push_event(std::move(ev));

        try {
            model_.reset(idx);
        } catch (...) {
        }
        sl = ActiveSlot{};
        update_stats();
    }

    // Processes one generated token for an active slot; returns true if slot finished.
    bool consume_generated_token(uint32_t idx, uint32_t tok_id) {
        auto& sl = slots_[idx];
        auto& job = *sl.job;
        if (job.cancelled.load()) {
            finish_slot(idx, "stop");
            return true;
        }
        if (model_.is_stop(tok_id)) {
            finish_slot(idx, "stop");
            return true;
        }
        ++sl.generated;

        StreamEvent ev;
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

        const bool stop_hit = sl.stop_buf->hit;
        if (!ev.reasoning_delta.empty() || !ev.content_delta.empty() || !ev.tool_calls.empty()) {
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

    void try_admit_queued() {
        while (true) {
            int free_slot = -1;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (!slots_[i].job) { free_slot = static_cast<int>(i); break; }
            }
            if (free_slot < 0) return;

            std::shared_ptr<InferenceJob> job;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                while (!queue_.empty() && queue_.front()->cancelled.load()) queue_.pop_front();
                if (queue_.empty()) return;
                // Check paged KV availability before dequeuing so a large prompt waits for free pages.
                const auto kv = model_.paged_kv_stats();
                if (kv.enabled) {
                    const uint32_t need_pages = g4::kv_pages_for_tokens(
                        static_cast<uint32_t>(queue_.front()->prompt_tokens.size()) + 1);
                    if (need_pages > kv.total_pages) {
                        job = std::move(queue_.front());
                        queue_.pop_front();
                        StreamEvent ev;
                        ev.done = true;
                        ev.finish_reason = "error";
                        ev.error_message = "prompt exceeds total paged KV pool capacity";
                        job->push_event(std::move(ev));
                        continue;
                    }
                    if (need_pages > kv.free_pages) {
                        bool any_active = false;
                        for (const auto& s : slots_) if (s.job) { any_active = true; break; }
                        if (any_active) return; // Wait for an active request to finish and release pages.
                    }
                }
                job = std::move(queue_.front());
                queue_.pop_front();
            }

            const uint32_t sidx = static_cast<uint32_t>(free_slot);
            if (job->prompt_tokens.empty() || job->prompt_tokens.size() >= cfg_.model_opts.context) {
                StreamEvent ev;
                ev.done = true;
                ev.finish_reason = "error";
                ev.error_message = "prompt length out of context range";
                job->push_event(std::move(ev));
                continue;
            }

            try {
                model_.reset(sidx);
                model_.set_session_sampling(sidx, job->sampling);
                const uint32_t first_tok = model_.prefill(sidx, job->prompt_tokens);

                auto& sl = slots_[sidx];
                sl.job = job;
                sl.parser = std::make_unique<g4::Gemma4OutputParser>(tok_, job->started_in_thinking);
                sl.stop_buf = std::make_unique<StopBuffer>(job->stop_strings);
                sl.generated = 0;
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
                try { model_.reset(sidx); } catch (...) {}
                slots_[sidx] = ActiveSlot{};
                StreamEvent ev;
                ev.done = true;
                ev.finish_reason = "error";
                ev.error_message = e.what();
                job->push_event(std::move(ev));
                update_stats();
            }
        }
    }

    void run_loop() {
        update_stats();
        while (true) {
            try_admit_queued();

            // Check for any force-close thinking budget transitions or cancelled slots.
            std::vector<g4::DecodeInput> batch;
            std::vector<uint32_t> batch_slots;
            std::vector<bool> is_force_commit;
            for (uint32_t i = 0; i < slots_.size(); ++i) {
                auto& sl = slots_[i];
                if (!sl.job) continue;
                if (sl.job->cancelled.load()) {
                    finish_slot(i, "stop");
                    continue;
                }
                if (model_.position(i) + 1 >= cfg_.model_opts.context) {
                    finish_slot(i, "length");
                    continue;
                }
                if (cfg_.model_opts.effective_paged_kv()) {
                    const auto kv = model_.paged_kv_stats();
                    const uint32_t cur_pages = kv.session_pages[i];
                    const uint32_t need_pages = g4::kv_pages_for_tokens(model_.position(i) + 1);
                    if (need_pages > cur_pages && kv.free_pages == 0) {
                        finish_slot(i, "length");
                        continue;
                    }
                }
                batch.push_back({i, sl.next_token});
                batch_slots.push_back(i);
                is_force_commit.push_back(sl.force_close_pending);
            }

            if (batch.empty()) {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) break;
                continue;
            }

            try {
                const auto nexts = model_.step_batch(batch);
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
                            sl.job->push_event(std::move(ev));
                        }
                        if (model_.position(sidx) + 1 >= cfg_.model_opts.context) {
                            finish_slot(sidx, "length");
                        } else {
                            const uint32_t after_close = model_.step(sidx, static_cast<uint32_t>(id_close_channel_));
                            (void)consume_generated_token(sidx, after_close);
                        }
                    } else {
                        (void)consume_generated_token(sidx, nexts[b]);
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
    struct Guard {
        SocketHandle s;
        ~Guard() { close_socket(s); }
    } guard{fd};

    HttpRequest req;
    if (!read_http_request(fd, req)) return;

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
        o["status"] = "ok";
        o["model"] = cfg.model_name;
        o["sessions"] = static_cast<int64_t>(cfg.model_opts.sessions);
        o["context"] = static_cast<int64_t>(cfg.model_opts.context);
        o["paged_kv"] = h.kv.enabled;
        o["global_kv_pages"] = static_cast<int64_t>(h.kv.total_pages);
        o["free_pages"] = static_cast<int64_t>(h.kv.free_pages);
        o["active_requests"] = static_cast<int64_t>(h.active);
        o["queued_requests"] = static_cast<int64_t>(h.queued);
        send_json_response(fd, 200, "OK", g4::dump_json(g4::JsonValue(std::move(o))));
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
        body = g4::parse_json(req.body);
        if (!body.is_object()) throw std::invalid_argument("request body must be a JSON object");
    } catch (const std::exception& e) {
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

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;

    try {
        if (const auto* mt = body.find("max_completion_tokens"); mt && mt->is_number()) {
            job->max_tokens = static_cast<uint32_t>(std::max<int64_t>(0, mt->as_int()));
        } else if (const auto* mt2 = body.find("max_tokens"); mt2 && mt2->is_number()) {
            job->max_tokens = static_cast<uint32_t>(std::max<int64_t>(0, mt2->as_int()));
        }
        if (const auto* t = body.find("temperature"); t && t->is_number()) {
            job->sampling.temperature = static_cast<float>(t->as_double());
            job->sampling.greedy = (job->sampling.temperature <= 0.f);
        }
        if (const auto* tp = body.find("top_p"); tp && tp->is_number()) {
            job->sampling.top_p = static_cast<float>(tp->as_double());
        }
        if (const auto* tk = body.find("top_k"); tk && tk->is_number()) {
            job->sampling.top_k = std::clamp<int>(static_cast<int>(tk->as_int()), 1, 128);
            if (job->sampling.top_k == 1) job->sampling.greedy = true;
        }
        if (const auto* mp = body.find("min_p"); mp && mp->is_number()) {
            job->sampling.min_p = static_cast<float>(mp->as_double());
        }
        if (const auto* rp = body.find("repeat_penalty"); rp && rp->is_number()) {
            job->sampling.repeat_penalty = static_cast<float>(rp->as_double());
        }
        if (const auto* pp = body.find("presence_penalty"); pp && pp->is_number()) {
            job->sampling.presence_penalty = static_cast<float>(pp->as_double());
        }
        if (const auto* fp = body.find("frequency_penalty"); fp && fp->is_number()) {
            job->sampling.frequency_penalty = static_cast<float>(fp->as_double());
        }
        if (const auto* rln = body.find("repeat_last_n"); rln && rln->is_number()) {
            job->sampling.repeat_last_n = static_cast<uint32_t>(std::max<int64_t>(0, rln->as_int()));
        }
        if (const auto* sd = body.find("seed"); sd && sd->is_number()) {
            job->sampling.seed = static_cast<uint64_t>(sd->as_int());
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

        bool preserve_thinking = false;
        if (const auto* kwargs = body.find("chat_template_kwargs"); kwargs && kwargs->is_object()) {
            if (const auto* et = kwargs->find("enable_thinking"); et && et->is_bool())
                job->enable_thinking = et->as_bool();
            if (const auto* pt = kwargs->find("preserve_thinking"); pt && pt->is_bool())
                preserve_thinking = pt->as_bool();
        }
        if (const auto* et = body.find("enable_thinking"); et && et->is_bool()) {
            job->enable_thinking = et->as_bool();
        }
        if (const auto* tb = body.find("thinking_budget"); tb && tb->is_number()) {
            const int64_t v = tb->as_int();
            if (v <= 0) { job->enable_thinking = false; job->thinking_budget = 0; }
            else { job->enable_thinking = true; job->thinking_budget = static_cast<uint32_t>(v); }
        } else if (const auto* rb = body.find("reasoning_budget"); rb && rb->is_number()) {
            const int64_t v = rb->as_int();
            if (v <= 0) { job->enable_thinking = false; job->thinking_budget = 0; }
            else { job->enable_thinking = true; job->thinking_budget = static_cast<uint32_t>(v); }
        }

        std::vector<g4::TokenId> encoded;
        if (is_chat) {
            const auto* msgs_val = body.find("messages");
            if (!msgs_val) throw std::invalid_argument("missing required field: messages");
            auto messages = g4::parse_openai_messages(*msgs_val);
            g4::ChatTemplateOptions copts;
            copts.enable_thinking = job->enable_thinking;
            copts.preserve_thinking = preserve_thinking;
            if (const auto* tools_val = body.find("tools"); tools_val && tools_val->is_array()) {
                copts.tools = g4::parse_openai_tools(*tools_val);
            }
            encoded = g4::encode_gemma4_chat(tok, messages, copts);
            // If prompt ends right after <|channel>thought\n (tool_response continuation with thinking),
            // parser starts directly in Thinking state.
            if (job->enable_thinking && !messages.empty() && messages.back().role == "tool") {
                job->started_in_thinking = true;
            }
        } else {
            const auto* prompt_val = body.find("prompt");
            if (!prompt_val || !prompt_val->is_string()) {
                throw std::invalid_argument("missing required string field: prompt");
            }
            encoded = tok.encode(prompt_val->as_string(), true);
        }
        job->prompt_tokens.reserve(encoded.size());
        for (auto id : encoded) job->prompt_tokens.push_back(static_cast<uint32_t>(id));
    } catch (const std::exception& e) {
        send_error_json(fd, 400, "Bad Request", e.what());
        return;
    }

    const int64_t created = unix_timestamp();
    sched.enqueue(job);

    if (stream) {
        send_sse_headers(fd);
        bool sent_role = false;
        size_t tc_count = 0;
        while (true) {
            StreamEvent ev;
            {
                std::unique_lock<std::mutex> lk(job->mu);
                job->cv.wait(lk, [&]() { return !job->events.empty(); });
                ev = std::move(job->events.front());
                job->events.pop_front();
            }
            if (ev.done && ev.finish_reason == "error") {
                g4::JsonValue::Object err;
                err["error"] = ev.error_message;
                (void)send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(err))) + "\n\n");
                (void)send_str(fd, "data: [DONE]\n\n");
                return;
            }

            if (is_chat) {
                if (!ev.reasoning_delta.empty() || !ev.content_delta.empty() || !ev.tool_calls.empty()) {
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
                    g4::JsonValue::Array choices;
                    choices.push_back(std::move(choice));
                    g4::JsonValue::Object chunk;
                    chunk["id"] = job->id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = created;
                    chunk["model"] = cfg.model_name;
                    chunk["choices"] = std::move(choices);
                    if (!send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(chunk))) + "\n\n")) {
                        job->cancelled.store(true);
                        return;
                    }
                }
                if (ev.done) {
                    g4::JsonValue::Object choice;
                    choice["index"] = 0;
                    choice["delta"] = g4::JsonValue::Object{};
                    choice["finish_reason"] = ev.finish_reason;
                    g4::JsonValue::Array choices;
                    choices.push_back(std::move(choice));
                    g4::JsonValue::Object usage;
                    usage["prompt_tokens"] = static_cast<int64_t>(ev.prompt_tokens);
                    usage["completion_tokens"] = static_cast<int64_t>(ev.completion_tokens);
                    usage["total_tokens"] = static_cast<int64_t>(ev.prompt_tokens + ev.completion_tokens);
                    g4::JsonValue::Object chunk;
                    chunk["id"] = job->id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = created;
                    chunk["model"] = cfg.model_name;
                    chunk["choices"] = std::move(choices);
                    chunk["usage"] = std::move(usage);
                    (void)send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(chunk))) + "\n\n");
                    (void)send_str(fd, "data: [DONE]\n\n");
                    return;
                }
            } else {
                if (!ev.content_delta.empty() || ev.done) {
                    g4::JsonValue::Object choice;
                    choice["index"] = 0;
                    choice["text"] = ev.content_delta;
                    choice["finish_reason"] = ev.done ? g4::JsonValue(ev.finish_reason) : g4::JsonValue(nullptr);
                    g4::JsonValue::Array choices;
                    choices.push_back(std::move(choice));
                    g4::JsonValue::Object chunk;
                    chunk["id"] = job->id;
                    chunk["object"] = "text_completion";
                    chunk["created"] = created;
                    chunk["model"] = cfg.model_name;
                    chunk["choices"] = std::move(choices);
                    if (!send_str(fd, "data: " + g4::dump_json(g4::JsonValue(std::move(chunk))) + "\n\n")) {
                        job->cancelled.store(true);
                        return;
                    }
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
        StreamEvent ev;
        {
            std::unique_lock<std::mutex> lk(job->mu);
            job->cv.wait(lk, [&]() { return !job->events.empty(); });
            ev = std::move(job->events.front());
            job->events.pop_front();
        }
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

void print_help() {
    std::cout
        << "Usage: failnot-server --model PATH [options]\n"
        << "  --host ADDR                  Bind address (default: 127.0.0.1)\n"
        << "  --port PORT                  Listen port (default: 8080)\n"
        << "  --model-name NAME            Model ID reported by /v1/models (default: filename)\n"
        << "  --sessions 1..4              Concurrent batch slots (default: 4)\n"
        << "  --context N                  Max context per session, 1..262144 (default: 32768)\n"
        << "  --kv-format FMT              K & V KV format: f16|q8_0|q4_0|f32 (default: f16)\n"
        << "  --kv-k-format FMT            Independent Key KV format\n"
        << "  --kv-v-format FMT            Independent Value KV format\n"
        << "  --paged-kv                   Enable 64-token shared paged global KV pool\n"
        << "  --kv-pool-tokens N|auto      Shared global KV pool size (implies --paged-kv)\n"
        << "  --thinking | --no-thinking   Default thinking mode (default: off)\n"
        << "  --thinking-budget N          Default max thinking tokens before force-closing (0=unlimited)\n"
        << "  --temp F                     Default temperature (default: 1.0, official Gemma 4)\n"
        << "  --top-k N                    Default top-k (default: 64)\n"
        << "  --top-p F                    Default top-p (default: 0.95)\n"
        << "  --min-p F                    Default min-p (default: 0.0)\n"
        << "  --repeat-penalty F           Default repeat penalty (default: 1.0)\n"
        << "  --max-tokens N               Default max_tokens if omitted by client (default: 32768)\n"
        << "  --no-decode-graph            Disable HIP decode graph capture\n"
        << "  --prefill-chunk N            WMMA prefill chunk size (default: 1024)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        ServerConfig cfg;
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

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto value = [&]() {
                if (++i >= argc) throw std::invalid_argument("missing value for " + a);
                return std::string(argv[i]);
            };
            if (a == "--help" || a == "-h") { print_help(); return 0; }
            else if (a == "--model" || a == "-m") cfg.model_path = value();
            else if (a == "--model-name") cfg.model_name = value();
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
            } else if (a == "--paged-kv") {
                cfg.model_opts.paged_kv = true;
            } else if (a == "--kv-pool-tokens") {
                auto v = value();
                cfg.model_opts.paged_kv = true;
                if (v == "auto") { cfg.kv_pool_auto = true; cfg.model_opts.kv_pool_tokens = 0; }
                else { cfg.kv_pool_auto = false; cfg.model_opts.kv_pool_tokens = parse_u32(v); }
            } else if (a == "--thinking") cfg.default_thinking = true;
            else if (a == "--no-thinking") cfg.default_thinking = false;
            else if (a == "--thinking-budget") {
                cfg.default_thinking_budget = parse_u32(value());
                cfg.default_thinking = (cfg.default_thinking_budget > 0);
            } else if (a == "--greedy") {
                cfg.model_opts.sampling.greedy = true;
                cfg.model_opts.sampling.temperature = 0.f;
            } else if (a == "--temp" || a == "--temperature") {
                cfg.model_opts.sampling.temperature = parse_f32(value());
                cfg.model_opts.sampling.greedy = (cfg.model_opts.sampling.temperature <= 0.f);
            } else if (a == "--top-k") cfg.model_opts.sampling.top_k = static_cast<int>(parse_u32(value()));
            else if (a == "--top-p") cfg.model_opts.sampling.top_p = parse_f32(value());
            else if (a == "--min-p") cfg.model_opts.sampling.min_p = parse_f32(value());
            else if (a == "--repeat-penalty") cfg.model_opts.sampling.repeat_penalty = parse_f32(value());
            else if (a == "--presence-penalty") cfg.model_opts.sampling.presence_penalty = parse_f32(value());
            else if (a == "--frequency-penalty") cfg.model_opts.sampling.frequency_penalty = parse_f32(value());
            else if (a == "--repeat-last-n") cfg.model_opts.sampling.repeat_last_n = parse_u32(value());
            else if (a == "--seed") cfg.model_opts.sampling.seed = parse_u64(value());
            else if (a == "--max-tokens") cfg.default_max_tokens = parse_u32(value());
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

        if (cfg.model_path.empty()) throw std::invalid_argument("--model is required");
        if (cfg.model_name.empty()) cfg.model_name = basename_of(cfg.model_path);

        auto reader = std::make_unique<g4::GgufReader>(cfg.model_path);
        if (cfg.kv_pool_auto) {
            size_t free_bytes = 0, total_bytes = 0;
            const auto err = hipMemGetInfo(&free_bytes, &total_bytes);
            if (err != hipSuccess) throw std::runtime_error(std::string("hipMemGetInfo failed: ") + hipGetErrorString(err));
            cfg.model_opts.kv_pool_tokens = g4::recommend_paged_kv_pool_tokens(*reader, cfg.model_opts, free_bytes);
        }

        g4::Tokenizer tokenizer(*reader);
        g4::gpu::set_linear_backend(cfg.linear_backend);
        g4::Model model(*reader, cfg.model_opts);
        // Release the GGUF file mapping immediately after Tokenizer and Model
        // construction so mapped pages do not remain pinned in host RAM.
        reader.reset();
        const auto plan = model.inspection();
        const auto kv_stats = model.paged_kv_stats();

        std::cerr << "failnot-server loaded model=" << cfg.model_name
                  << " sessions=" << cfg.model_opts.sessions
                  << " context=" << cfg.model_opts.context
                  << " kv=" << g4::kv_format_name(cfg.model_opts.effective_kv_k_format())
                  << "/" << g4::kv_format_name(cfg.model_opts.effective_kv_v_format())
                  << " paged_kv=" << (kv_stats.enabled ? "true" : "false")
                  << " pages=" << kv_stats.total_pages
                  << " required_mib=" << (plan.total_bytes() >> 20)
                  << " thinking=" << (cfg.default_thinking ? "on" : "off")
                  << " thinking_budget=" << cfg.default_thinking_budget << "\n";

#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
#else
        std::signal(SIGPIPE, SIG_IGN);
#endif
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);

        SocketHandle listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd == kInvalidSocket) throw std::runtime_error("socket() failed");

        int opt = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg.port);
        if (cfg.host == "0.0.0.0" || cfg.host == "*") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
            close_socket(listen_fd);
            throw std::invalid_argument("invalid IPv4 bind address: " + cfg.host);
        }

        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close_socket(listen_fd);
            throw std::runtime_error("bind() failed on " + cfg.host + ":" + std::to_string(cfg.port));
        }
        if (::listen(listen_fd, 64) != 0) {
            close_socket(listen_fd);
            throw std::runtime_error("listen() failed");
        }

        EngineScheduler scheduler(model, tokenizer, cfg);
        std::cerr << "failnot-server listening on http://" << cfg.host << ":" << cfg.port
                  << " (OpenAI API: /v1/chat/completions, /v1/completions, /v1/models, /health)\n"
                  << std::flush;

        while (!g_shutdown.load()) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(listen_fd, &rfds);
            timeval tv{};
            tv.tv_sec = 0;
            tv.tv_usec = 250000;
            const int sel = ::select(static_cast<int>(listen_fd + 1), &rfds, nullptr, nullptr, &tv);
            if (sel <= 0) continue;

            sockaddr_in cli_addr{};
            socklen_t cli_len = sizeof(cli_addr);
            SocketHandle cli_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
            if (cli_fd == kInvalidSocket) continue;

            int nodelay = 1;
            ::setsockopt(cli_fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

            std::thread([cli_fd, &scheduler, &tokenizer, &cfg]() {
                handle_client(cli_fd, scheduler, tokenizer, cfg);
            }).detach();
        }

        close_socket(listen_fd);
        scheduler.stop();
#ifdef _WIN32
        WSACleanup();
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "failnot-server: " << e.what() << "\n";
        return 1;
    }
}
