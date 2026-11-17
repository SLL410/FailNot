#include "g4/scheduler.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
using namespace g4;
namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void error(SchedulerError code, F fn) {
    try { fn(); } catch (const SchedulerException& e) { check(e.code() == code, "wrong error code"); return; }
    throw std::runtime_error("expected explicit error");
}
void complete(Scheduler& s, const BatchPlan& p) {
    std::vector<SessionHandle> done;
    for (auto w : p.work) done.push_back(w.session);
    s.commit(p, done, {}, p.fence);
}
SchedulerConfig small() {
    SchedulerConfig c;
    c.page_count = 32; c.tokens_per_page = 8; c.context_limit = 64;
    c.prefill_chunk_tokens = 2; c.prefill_budget_tokens = 2;
    return c;
}
void pages_test() {
    PagePool p(2);
    auto a = p.allocate(2);
    auto duplicate = std::vector<PageHandle>{a[0], a[0]};
    error(SchedulerError::invalid_request, [&] { p.retire(duplicate, 5); });
    check(p.free_pages() == 0, "retire validation must be atomic");
    p.retire(a, 5); p.collect(4);
    error(SchedulerError::exhausted, [&] { p.allocate(1); });
    error(SchedulerError::invalid_state, [&] { p.collect(3); });
    p.collect(5); auto b = p.allocate(2);
    check(b[0].generation != a[0].generation, "page generation must change");
    error(SchedulerError::stale_handle, [&] { p.retire(a, 5); });
    check(p.free_pages() == 0, "stale retire freed live page");
    p.retire(b, 5); check(p.free_pages() == 2, "completed fence immediate reclaim");
}
void admission_test() {
    Scheduler s;
    error(SchedulerError::unsupported_input, [&] { s.submit({1,1,true,{}}); });
    for (auto name : {"draft", "speculative", "EAGLE", "Medusa", "MTP", "ngram", "prompt_lookup", "self_speculation", "lookahead", "future_unknown"})
        error(SchedulerError::drafting_forbidden, [&] { s.submit({1,1,false,{name}}); });
    error(SchedulerError::invalid_request, [&] { s.submit({0,1,false,{}}); });
    error(SchedulerError::invalid_request, [&] { s.submit({1,0,false,{}}); });
    error(SchedulerError::overflow, [&] { s.submit({std::numeric_limits<std::uint64_t>::max(),1,false,{}}); });
    error(SchedulerError::context_limit, [&] { s.submit({199489,512,false,{}}); });
    for (int i=0; i<4; ++i) s.submit({199488,512,false,{}});
    check(s.active_sessions()==4 && s.free_pages()==0, "four logical 200k reservations");
    check(s.inspect(s.submit({1,1,false,{}})).state==SessionState::queued, "fifth session queues");
    auto c=small(); c.max_active_sessions=1; c.max_queued_sessions=1;
    Scheduler bounded(c); auto a=bounded.submit({2,2,false,{}}); auto b=bounded.submit({2,2,false,{}});
    error(SchedulerError::backpressure, [&] { bounded.submit({2,2,false,{}}); });
    bounded.cancel(b,0); bounded.cancel(a,0);
    error(SchedulerError::stale_handle, [&] { bounded.inspect(a); });
    c.max_active_sessions=5;
    error(SchedulerError::invalid_config, [&] { Scheduler invalid(c); });
    c=small(); c.max_queued_sessions=0; c.max_active_sessions=1;
    Scheduler no_queue(c); no_queue.submit({2,1,false,{}});
    error(SchedulerError::backpressure,[&] { no_queue.submit({2,1,false,{}}); });
    c=small(); c.page_count=1;
    Scheduler limited(c);
    error(SchedulerError::exhausted,[&] { limited.submit({9,1,false,{}}); });
}
void progress_test() {
    Scheduler s(small()); auto h=s.submit({3,2,false,{}});
    auto p=s.plan(1);
    check(s.inspect(h).prefilled_tokens==0, "planning advanced state");
    error(SchedulerError::invalid_state,[&] { s.plan(2); });
    error(SchedulerError::incomplete_fence,[&] { s.commit(p,{}, {},0); });
    auto forged=p; forged.work[0].tokens++;
    error(SchedulerError::invalid_plan,[&] { s.commit(forged,{}, {},1); });
    std::vector<SessionHandle> twice{h,h};
    error(SchedulerError::invalid_plan,[&] { s.commit(p,twice,{},1); });
    std::vector<SessionHandle> one{h};
    error(SchedulerError::invalid_plan,[&] { s.commit(p,one,one,1); });
    check(s.inspect(h).prefilled_tokens==0, "invalid commit advanced state");
    s.commit(p,{}, {},1);
    check(s.inspect(h).prefilled_tokens==0, "uncompleted work advanced state");
    error(SchedulerError::invalid_plan,[&] { complete(s,p); });
    complete(s,s.plan(2)); complete(s,s.plan(3));
    check(s.inspect(h).state==SessionState::decode, "prefill transition");
    p=s.plan(4); check(p.work.size()==1 && p.work[0].tokens==1, "decode must be one token");
    complete(s,p); check(s.inspect(h).generated_tokens==1, "decode commit");
    complete(s,s.plan(5));
    error(SchedulerError::stale_handle,[&] { s.inspect(h); });
    check(s.free_pages()==32, "completion must reclaim pages");
    h=s.submit({1,10,false,{}}); complete(s,s.plan(6)); p=s.plan(7); one={h};
    s.commit(p,one,one,7);
    check(s.active_sessions()==0, "EOS completion");
    error(SchedulerError::invalid_request,[&] { s.plan(7); });
}
void cancellation_test() {
    auto c=small(); c.max_active_sessions=1; c.page_count=2; c.tokens_per_page=4;
    Scheduler s(c); auto old=s.submit({2,2,false,{}}); auto p=s.plan(10);
    auto old_pages=s.pages(old);
    error(SchedulerError::incomplete_fence,[&] { s.cancel(old,9); });
    s.cancel(old,10); check(s.free_pages()==1,"cancel freed in-flight pages");
    auto replacement=s.submit({2,2,false,{}});
    check(replacement.slot==old.slot && replacement.generation!=old.generation,"slot generation");
    check(s.pages(replacement)[0]!=old_pages[0],"live pages reused before fence");
    error(SchedulerError::stale_handle,[&] { s.cancel(old,100); });
    complete(s,p);
    check(s.inspect(replacement).prefilled_tokens==0 && s.free_pages()==1,"stale batch touched replacement");
    error(SchedulerError::invalid_plan,[&] { complete(s,p); });
    p=s.plan(11); s.cancel(replacement,15); s.commit(p,{}, {},11);
    check(s.free_pages()==1,"later external use fence ignored");
    s.collect(14); check(s.free_pages()==1,"premature retirement");
    s.collect(15); check(s.free_pages()==2,"fence reclamation");
    // A queued request cannot activate until the sole page is safe to reuse.
    c.page_count=1; Scheduler blocked(c); auto a=blocked.submit({2,2,false,{}});
    p=blocked.plan(1); blocked.cancel(a,1); auto b=blocked.submit({2,2,false,{}});
    check(blocked.inspect(b).state==SessionState::queued,"retired capacity reused");
    blocked.commit(p,{}, {},1);
    check(blocked.inspect(b).state==SessionState::prefill,"queue not activated after fence");
}
void fairness_test() {
    auto c=small(); c.prefill_chunk_tokens=4; c.prefill_budget_tokens=1;
    Scheduler s(c); std::vector<SessionHandle> h;
    h.push_back(s.submit({1,20,false,{}})); complete(s,s.plan(1));
    for(int i=0;i<3;++i) h.push_back(s.submit({4,20,false,{}}));
    for(Fence fence=2;fence<=13;++fence) {
        auto p=s.plan(fence);
        check(p.work.front().kind==WorkKind::decode,"decode priority");
        std::uint64_t tokens=0;
        for(auto w:p.work) if(w.kind==WorkKind::prefill) { tokens+=w.tokens; check(w.tokens<=4,"chunk bound"); }
        check(tokens<=1,"prefill budget"); complete(s,p);
    }
    for(std::size_t i=1;i<h.size();++i) check(s.inspect(h[i]).prefilled_tokens==4,"prefill starved under decode");
    check(s.inspect(h[0]).generated_tokens==12,"decode lost progress");
}
}
int main() {
    try { pages_test(); admission_test(); progress_test(); cancellation_test(); fairness_test();
        std::cout << "scheduler tests passed\n"; return EXIT_SUCCESS;
    } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return EXIT_FAILURE; }
}
