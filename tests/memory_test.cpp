#include "g4/memory.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cout << "No local checkpoint supplied; model memory integration not run.\n";
            return 77;
        }
        g4::GgufReader r(argv[1]);
        const auto b = g4::memory_budget(r, 4, 200000, 2, 16, 0, 25753026560ULL);
        if (b.kv != 17222860800ULL || b.weights != 14233222264ULL || b.fits())
            throw std::runtime_error("four-session memory arithmetic mismatch");
        const auto one = g4::memory_budget(r, 1, 200000, 2, 16, 1ULL << 30, 25753026560ULL);
        if (!one.fits() || one.kv != 4305715200ULL) throw std::runtime_error("single-session budget mismatch");
        for (const auto [sessions, context, bytes, page] : {std::array<std::uint64_t,4>{0,200000,2,16}, {5,200000,2,16}, {1,262145,2,16}, {1,200000,1,16}, {1,200000,2,0}, {1,200000,2,UINT64_MAX}}) {
            bool rejected = false;
            try { (void)g4::memory_budget(r,sessions,context,bytes,page,0,UINT64_MAX); }
            catch (const std::exception&) { rejected = true; }
            if (!rejected) throw std::runtime_error("invalid budget accepted");
        }
        std::cout << "Memory budget integration passed.\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
