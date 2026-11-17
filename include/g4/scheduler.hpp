#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace g4 {
using Fence = std::uint64_t;
enum class SchedulerError { invalid_config, invalid_request, unsupported_input,
    drafting_forbidden, context_limit, backpressure, exhausted, stale_handle,
    invalid_state, invalid_plan, incomplete_fence, overflow };
class SchedulerException : public std::runtime_error {
public:
    SchedulerException(SchedulerError code, const char* message);
    SchedulerError code() const noexcept { return code_; }
private:
    SchedulerError code_;
};
struct SessionHandle {
    std::size_t slot{};
    std::uint64_t generation{};
    bool operator==(const SessionHandle&) const = default;
};
struct PageHandle {
    std::size_t index{};
    std::uint64_t generation{};
    bool operator==(const PageHandle&) const = default;
};
// Metadata only: the caller must separately provision and validate device storage.
// Single-threaded; fences belong to one monotonically ordered device timeline.
class PagePool {
public:
    explicit PagePool(std::size_t page_count);
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;
    std::vector<PageHandle> allocate(std::size_t count);
    void retire(std::span<const PageHandle> pages, Fence fence);
    void collect(Fence completed);
    std::size_t free_pages() const noexcept;
    Fence completed_fence() const noexcept { return completed_; }
private:
    enum class State { free, live, retired };
    struct Page { State state{State::free}; std::uint64_t generation{}; Fence fence{}; };
    std::vector<Page> pages_;
    Fence completed_{};
};
struct SchedulerConfig {
    std::size_t max_active_sessions{4};
    std::size_t max_queued_sessions{16};
    std::uint64_t context_limit{200000};
    std::uint64_t tokens_per_page{16};
    std::size_t page_count{50000};
    std::uint64_t prefill_chunk_tokens{512};
    std::uint64_t prefill_budget_tokens{2048};
};
struct Request {
    // Counts include all template, history, system and special tokens.
    std::uint64_t prompt_tokens{};
    std::uint64_t max_output_tokens{};
    bool has_images{};
    // Any drafting option, including unknown/future options, must appear here.
    std::vector<std::string> drafting_options;
};
enum class SessionState { queued, prefill, decode };
struct SessionInfo {
    SessionState state;
    std::uint64_t prompt_tokens, prefilled_tokens, generated_tokens, max_output_tokens;
};
enum class WorkKind { decode, prefill };
struct WorkItem {
    SessionHandle session;
    WorkKind kind;
    std::uint64_t tokens;
    bool operator==(const WorkItem&) const = default;
};
struct BatchPlan {
    std::uint64_t id{};
    Fence fence{};
    std::vector<WorkItem> work;
    bool operator==(const BatchPlan&) const = default;
};
// Single-threaded. Handles and plans belong only to their originating instance.
class Scheduler {
public:
    explicit Scheduler(SchedulerConfig config = {});
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;
    SessionHandle submit(const Request& request);
    SessionInfo inspect(SessionHandle session) const;
    std::vector<PageHandle> pages(SessionHandle session) const;
    // One outstanding batch. Fence must strictly exceed every prior plan fence.
    // Planning reserves work but never advances tokens. Cancel still requires its fence.
    // An empty plan has no outstanding work and must not be committed.
    BatchPlan plan(Fence fence);
    // Each item commits its entire planned work, or zero if absent from completed_items.
    // EOS handles must identify a successfully completed decode item in this batch.
    void commit(const BatchPlan& plan, std::span<const SessionHandle> completed_items,
                std::span<const SessionHandle> eos, Fence completed_fence);
    void cancel(SessionHandle session, Fence last_device_use);
    void collect(Fence completed_fence);
    std::size_t active_sessions() const noexcept;
    std::size_t queued_sessions() const noexcept { return queue_.size(); }
    std::size_t free_pages() const noexcept { return pool_.free_pages(); }
private:
    struct Session {
        std::uint64_t generation{};
        bool live{};
        SessionInfo info{};
        std::vector<PageHandle> pages;
        Fence last_use{};
    };
    Session& get(SessionHandle handle);
    const Session& get(SessionHandle handle) const;
    void activate();
    void finish(SessionHandle handle, Fence fence);
    SchedulerConfig config_;
    PagePool pool_;
    std::vector<Session> sessions_;
    std::deque<SessionHandle> queue_;
    std::optional<BatchPlan> pending_;
    std::uint64_t next_plan_{1};
    Fence last_plan_fence_{};
    std::size_t cursor_{};
};
} // namespace g4
