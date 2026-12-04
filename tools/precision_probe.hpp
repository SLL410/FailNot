#pragma once

#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace precision {
inline constexpr int vocab = 262144;
inline constexpr int context = 1024;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline std::vector<std::vector<uint32_t>> read_corpus(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open token corpus");
    std::vector<std::vector<uint32_t>> prompts;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        std::vector<uint32_t> ids;
        for (uint32_t id; row >> id;) {
            if (id >= vocab) throw std::runtime_error("token ID out of range");
            ids.push_back(id);
        }
        if (!row.eof() || ids.size() < 2 || ids.size() > context)
            throw std::runtime_error("expected 2..1024 token IDs per prompt");
        prompts.push_back(std::move(ids));
    }
    if (!input.eof() || prompts.empty()) throw std::runtime_error("empty or unreadable token corpus");
    return prompts;
}

inline void write_logits(std::ofstream& output, std::span<const float> logits) {
    if (logits.size() != vocab) throw std::runtime_error("wrong logit row width");
    if (!output.write(reinterpret_cast<const char*>(logits.data()), logits.size_bytes()))
        throw std::runtime_error("logit stream write failed");
}
} // namespace precision
