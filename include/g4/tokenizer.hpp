#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace g4 {
class GgufReader;
using TokenId = std::int32_t;
enum class TokenizerFamily { gemma4, qwen_bpe };
enum class InputModality { text, image, audio, video };
enum class DecodePolicy { text, all_special, tool_calls };

// Owns its vocabulary; the source reader may be destroyed after construction.
// Thread-safe const operations. Raw user text never parses special spellings
// unless parse_special=true is explicitly requested.
class Tokenizer {
public:
    explicit Tokenizer(const GgufReader& reader);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    std::vector<TokenId> encode(std::string_view text, bool add_bos = true,
                               InputModality modality = InputModality::text) const;
    // Explicit special-token parsing control. Keep parse_special=false for raw user/tool
    // text (anti-injection); pass parse_special=true only for trusted control strings.
    std::vector<TokenId> encode(std::string_view text, bool add_bos, bool parse_special,
                               InputModality modality = InputModality::text) const;
    // Replaces malformed or truncated UTF-8 with U+FFFD after joining pieces.
    std::string decode(std::span<const TokenId> ids, bool skip_special = true) const;
    std::string decode(std::span<const TokenId> ids, DecodePolicy policy) const;
    // Returns raw bytes, including partial UTF-8 for a single byte-fallback token.
    // Concatenate pieces before decoding UTF-8 in streaming consumers.
    std::string token_piece(TokenId id, bool skip_special = true) const;
    // Only the template renderer should insert these IDs, never raw user text.
    TokenId special_token(std::string_view spelling) const;
    // Opt-in lookup for Gemma 4 image boundary/soft special tokens (<|image>, <|image|>, <image|>).
    // Audio/video and all other media spellings remain rejected.
    TokenId image_special_token(std::string_view spelling) const;
    bool is_special(TokenId id) const;
    bool is_end_of_generation(TokenId id) const;
    TokenizerFamily family() const;
    std::size_t vocab_size() const;
    TokenId bos_id() const;
    TokenId eos_id() const;
    std::string_view chat_template() const;
    // Canonical embedded-template subset: one text user turn, no tools/system,
    // enable_thinking=false, add_generation_prompt=true. Unicode trim matches
    // Jinja/Python str.strip. All content is encoded as literal user text.
    std::vector<TokenId> encode_chat_user(std::string_view text,
                               InputModality modality = InputModality::text) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace g4
