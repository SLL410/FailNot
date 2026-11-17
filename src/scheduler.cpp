#include "g4/scheduler.hpp"
#include <algorithm>
#include <limits>

namespace g4 {
namespace {
[[noreturn]] void fail(SchedulerError code, const char* message) {
    throw SchedulerException(code, message);
}
bool contains(std::span<const SessionHandle> values, SessionHandle h) {
    return std::find(values.begin(), values.end(), h) != values.end();
}
std::size_t page_count(std::uint64_t tokens, std::uint64_t size) {
    const auto count = tokens / size + (tokens % size != 0);
    if (count > std::numeric_limits<std::size_t>::max())
        fail(SchedulerError::overflow, "page count overflow");
    return static_cast<std::size_t>(count);
}
}
SchedulerException::SchedulerException(SchedulerError code, const char* message)
    : std::runtime_error(message), code_(code) {}
PagePool::PagePool(std::size_t count) : pages_(count) {
    if (!count) fail(SchedulerError::invalid_config, "empty page pool");
}
std::size_t PagePool::free_pages() const noexcept {
    return static_cast<std::size_t>(std::count_if(pages_.begin(), pages_.end(),
        [](const Page& p) { return p.state == State::free; }));
}
std::vector<PageHandle> PagePool::allocate(std::size_t count) {
    if (!count) fail(SchedulerError::invalid_request, "zero page allocation");
    if (count > free_pages()) fail(SchedulerError::exhausted, "page metadata exhausted");
    std::vector<PageHandle> result;
    result.reserve(count);
    for (std::size_t i = 0; i < pages_.size() && result.size() < count; ++i) {
        const auto& p = pages_[i];
        if (p.state != State::free) continue;
        if (p.generation == std::numeric_limits<std::uint64_t>::max())
            fail(SchedulerError::overflow, "page generation exhausted");
        result.push_back({i, p.generation + 1});
    }
    for (auto h : result) { auto& p = pages_[h.index]; p.generation = h.generation; p.state = State::live; }
    return result;
}
void PagePool::retire(std::span<const PageHandle> handles, Fence fence) {
    for (std::size_t i = 0; i < handles.size(); ++i) {
        const auto h = handles[i];
        if (h.index >= pages_.size() || pages_[h.index].generation != h.generation)
            fail(SchedulerError::stale_handle, "stale page handle");
        if (pages_[h.index].state != State::live)
            fail(SchedulerError::invalid_state, "page is not live");
        if (std::find(handles.begin(), handles.begin() + i, h) != handles.begin() + i)
            fail(SchedulerError::invalid_request, "duplicate page handle");
    }
    for (auto h : handles) {
        auto& p = pages_[h.index]; p.fence = fence;
        p.state = fence <= completed_ ? State::free : State::retired;
    }
}
void PagePool::collect(Fence completed) {
    if (completed < completed_) fail(SchedulerError::invalid_state, "fence completion regressed");
    completed_ = completed;
    for (auto& p : pages_) if (p.state == State::retired && p.fence <= completed) p.state = State::free;
}
Scheduler::Scheduler(SchedulerConfig config) : config_(config), pool_(config.page_count) {
    if (!config.max_active_sessions || config.max_active_sessions > 4 || !config.context_limit ||
        !config.tokens_per_page || !config.prefill_chunk_tokens || !config.prefill_budget_tokens ||
        config.max_queued_sessions > std::numeric_limits<std::size_t>::max() - config.max_active_sessions)
        fail(SchedulerError::invalid_config, "invalid scheduler configuration");
    sessions_.resize(config.max_active_sessions + config.max_queued_sessions);
}
const Scheduler::Session& Scheduler::get(SessionHandle h) const {
    if (h.slot >= sessions_.size() || !sessions_[h.slot].live || sessions_[h.slot].generation != h.generation)
        fail(SchedulerError::stale_handle, "stale session handle");
    return sessions_[h.slot];
}
Scheduler::Session& Scheduler::get(SessionHandle h) {
    return const_cast<Session&>(static_cast<const Scheduler*>(this)->get(h));
}
std::size_t Scheduler::active_sessions() const noexcept {
    return static_cast<std::size_t>(std::count_if(sessions_.begin(), sessions_.end(),
        [](const Session& s) { return s.live && s.info.state != SessionState::queued; }));
}
void Scheduler::activate() {
    while (!queue_.empty() && active_sessions() < config_.max_active_sessions) {
        auto& s = get(queue_.front());
        const auto count = page_count(s.info.prompt_tokens + s.info.max_output_tokens, config_.tokens_per_page);
        if (count > pool_.free_pages()) break;
        s.pages = pool_.allocate(count);
        s.info.state = SessionState::prefill;
        queue_.pop_front();
    }
}
SessionHandle Scheduler::submit(const Request& r) {
    if (r.has_images) fail(SchedulerError::unsupported_input, "images are unsupported");
    if (!r.drafting_options.empty()) fail(SchedulerError::drafting_forbidden, "all drafting options are forbidden");
    if (!r.prompt_tokens || !r.max_output_tokens) fail(SchedulerError::invalid_request, "token lengths must be positive");
    if (r.prompt_tokens > std::numeric_limits<std::uint64_t>::max() - r.max_output_tokens)
        fail(SchedulerError::overflow, "context reservation overflow");
    const auto total = r.prompt_tokens + r.max_output_tokens;
    if (total > config_.context_limit) fail(SchedulerError::context_limit, "context reservation exceeds limit");
    const auto count = page_count(total, config_.tokens_per_page);
    if (count > config_.page_count) fail(SchedulerError::exhausted, "request exceeds metadata pool");
    const bool immediate = queue_.empty() && active_sessions() < config_.max_active_sessions && count <= pool_.free_pages();
    if (!immediate && queue_.size() >= config_.max_queued_sessions)
        fail(SchedulerError::backpressure, "request queue full");
    auto it = std::find_if(sessions_.begin(), sessions_.end(), [](const Session& s) { return !s.live; });
    if (it == sessions_.end()) fail(SchedulerError::backpressure, "session slots full");
    if (it->generation == std::numeric_limits<std::uint64_t>::max()) fail(SchedulerError::overflow, "session generation exhausted");
    SessionHandle h{static_cast<std::size_t>(it - sessions_.begin()), it->generation + 1};
    // Queue insertion can throw; publish the session only after it succeeds.
    queue_.push_back(h);
    it->generation = h.generation; it->live = true; it->last_use = 0;
    it->info = {SessionState::queued, r.prompt_tokens, 0, 0, r.max_output_tokens};
    activate();
    return h;
}
SessionInfo Scheduler::inspect(SessionHandle h) const { return get(h).info; }
std::vector<PageHandle> Scheduler::pages(SessionHandle h) const { return get(h).pages; }
BatchPlan Scheduler::plan(Fence fence) {
    if (pending_) fail(SchedulerError::invalid_state, "batch already outstanding");
    if (fence <= last_plan_fence_ || fence <= pool_.completed_fence())
        fail(SchedulerError::invalid_request, "plan fence must be fresh");
    if (next_plan_ == std::numeric_limits<std::uint64_t>::max()) fail(SchedulerError::overflow, "plan ids exhausted");
    activate();
    BatchPlan batch{next_plan_, fence, {}};
    auto budget = config_.prefill_budget_tokens;
    // Decode first; independent prefill budget prevents prefill starvation.
    for (auto kind : {WorkKind::decode, WorkKind::prefill}) {
        for (std::size_t n = 0; n < sessions_.size(); ++n) {
            const auto i = (cursor_ + n) % sessions_.size();
            const auto& s = sessions_[i];
            if (!s.live || s.info.state == SessionState::queued) continue;
            if (kind == WorkKind::decode && s.info.state == SessionState::decode)
                batch.work.push_back({{i, s.generation}, kind, 1});
            if (kind == WorkKind::prefill && s.info.state == SessionState::prefill && budget) {
                auto tokens = std::min({budget, config_.prefill_chunk_tokens, s.info.prompt_tokens - s.info.prefilled_tokens});
                batch.work.push_back({{i, s.generation}, kind, tokens}); budget -= tokens;
            }
        }
    }
    if (batch.work.empty()) return batch;
    pending_ = batch;
    for (auto w : batch.work) get(w.session).last_use = fence;
    ++next_plan_; last_plan_fence_ = fence;
    return batch;
}
void Scheduler::finish(SessionHandle h, Fence fence) {
    auto& s = get(h);
    pool_.retire(s.pages, fence);
    s.pages.clear(); s.live = false;
    std::erase(queue_, h);
}
void Scheduler::cancel(SessionHandle h, Fence fence) {
    const auto& s = get(h);
    if (fence < s.last_use) fail(SchedulerError::incomplete_fence, "cancel fence precedes planned use");
    finish(h, fence);
    activate();
}
void Scheduler::collect(Fence fence) { pool_.collect(fence); activate(); }
void Scheduler::commit(const BatchPlan& batch, std::span<const SessionHandle> completed,
                       std::span<const SessionHandle> eos, Fence fence) {
    if (!pending_ || *pending_ != batch) fail(SchedulerError::invalid_plan, "unknown or modified batch");
    if (fence < batch.fence) fail(SchedulerError::incomplete_fence, "batch has not completed");
    if (fence < pool_.completed_fence()) fail(SchedulerError::invalid_state, "fence completion regressed");
    auto validate = [&](std::span<const SessionHandle> list, bool is_eos) {
        for (std::size_t i = 0; i < list.size(); ++i) {
            auto h = list[i];
            auto it = std::find_if(batch.work.begin(), batch.work.end(), [&](auto w) { return w.session == h; });
            if (it == batch.work.end() || (is_eos && (it->kind != WorkKind::decode || !contains(completed, h))) ||
                std::find(list.begin(), list.begin() + i, h) != list.begin() + i)
                fail(SchedulerError::invalid_plan, "invalid completion list");
        }
    };
    validate(completed, false); validate(eos, true);
    pool_.collect(fence);
    for (auto w : batch.work) {
        // Cancellation may have reused this slot. Old completions never touch it.
        auto& s = sessions_[w.session.slot];
        if (!s.live || s.generation != w.session.generation || !contains(completed, w.session)) continue;
        if (w.kind == WorkKind::prefill) {
            s.info.prefilled_tokens += w.tokens;
            if (s.info.prefilled_tokens == s.info.prompt_tokens) s.info.state = SessionState::decode;
        } else {
            ++s.info.generated_tokens;
            if (contains(eos, w.session) || s.info.generated_tokens == s.info.max_output_tokens)
                finish(w.session, std::max(fence, s.last_use));
        }
    }
    // Rotate from the first actual prefill participant, including when budget < chunk.
    auto first = std::find_if(batch.work.begin(), batch.work.end(), [](auto w) { return w.kind == WorkKind::prefill; });
    cursor_ = ((first == batch.work.end() ? cursor_ : first->session.slot) + 1) % sessions_.size();
    pending_.reset();
    activate();
}
} // namespace g4
