#pragma once

#include "g4/image.hpp"
#include "g4/json.hpp"
#include "g4/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace g4 {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // Always serialized JSON object string, e.g. {"city":"Seoul"}.
};

struct ToolDefinition {
    std::string name;
    std::string description;
    JsonValue parameters; // JSON Schema object (or null if no parameters).
    JsonValue response;   // Optional response schema object (or null).
    JsonValue original;   // Complete normalized OpenAI definition for Qwen4 rendering.
};

struct ChatImagePart {
    std::vector<uint8_t> encoded_bytes; // Raw PNG/JPEG/BMP bytes; cleared immediately after ViT or cache hit.
    ImageInfo info{};                   // Probed width/height/channels + 128-bit content hash.
    ImageGeometry geometry{};           // Resized dims + exact soft_token_count.
};

struct ChatContentPart {
    bool is_image = false;
    std::string text;       // Used when !is_image.
    size_t image_index = 0; // Index into ChatMessage::images when is_image.
};

struct ChatMessage {
    std::string role;              // "system" | "developer" | "user" | "assistant" | "tool"
    std::string content;           // Text content (used when parts is empty).
    std::string reasoning_content; // Optional prior reasoning (OpenAI reasoning / reasoning_content).
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;      // For role == "tool".
    std::string name;              // Optional function name for role == "tool".
    std::vector<ChatImagePart> images{};  // Opt-in image attachments (empty in text-only mode).
    std::vector<ChatContentPart> parts{}; // Ordered interleaved text/image parts when images are present.
};

struct ChatTemplateOptions {
    bool enable_thinking = false;          // Official Gemma 4 template default is false.
    bool enable_thinking_explicit = false; // True when caller explicitly set enable_thinking (enforces Qwen4 effort conflicts).
    bool preserve_thinking = false;        // Preserve prior thinking on assistant turns (Qwen4 server defaults true).
    bool add_generation_prompt = true;
    std::vector<ToolDefinition> tools;
    // Optional Qwen4 reasoning effort: "" (auto: "high" when enable_thinking else "off"),
    // "xhigh", "high", "low", or "off". Ignored by Gemma 4 templates.
    std::string reasoning_effort;
};

struct ChatImageSpan {
    uint32_t boi_token_offset = 0;  // Position of <|image> (255999) or <|vision_start|> (248053)
    uint32_t soft_token_offset = 0; // First <|image|> (258880) or <|image_pad|> (248056) soft token position
    uint32_t soft_token_count = 0;  // Number of soft tokens
    uint32_t eoi_token_offset = 0;  // Position of <image|> (258882) or <|vision_end|> (248054)
    ImageHash content_hash{};       // 128-bit content hash of the source image
    size_t message_index = 0;       // Index into ChatMessage vector
    size_t image_index = 0;         // Index into messages[message_index].images
    MediaKind kind = MediaKind::image;
    uint32_t grid_h = 0;            // Soft-token spatial grid height (ny)
    uint32_t grid_w = 0;            // Soft-token spatial grid width (nx)

    uint32_t atomic_start() const noexcept { return boi_token_offset; }
    uint32_t atomic_end() const noexcept { return eoi_token_offset + 1; }
    uint32_t soft_end() const noexcept { return soft_token_offset + soft_token_count; }
};

struct CachedImageSpan {
    uint32_t atomic_start = 0; // Inclusive start of atomic image span (BOI token)
    uint32_t atomic_end = 0;   // Exclusive end of atomic image span (EOI token + 1)
    ImageHash content_hash{};
    uint32_t soft_start = 0;   // Start of soft image tokens [soft_start, soft_end) in Model::prefill_multimodal
    uint32_t soft_end = 0;     // End of soft image tokens (0 => falls back to atomic_start/atomic_end)
    MediaKind kind = MediaKind::image;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;

    uint32_t chunk_start() const noexcept { return soft_end > soft_start ? soft_start : atomic_start; }
    uint32_t chunk_end() const noexcept { return soft_end > soft_start ? soft_end : atomic_end; }
    bool operator==(const CachedImageSpan&) const noexcept = default;
};
using CachedMediaSpan = CachedImageSpan;

struct EncodedChatPrompt {
    std::vector<TokenId> tokens;
    std::vector<ChatImageSpan> image_spans;
};

// Encodes multi-turn text-only messages using the official Gemma 4 turn/channel/tool chat template.
// Rejects messages containing images (call encode_gemma4_chat_multimodal instead) and malformed roles.
std::vector<TokenId> encode_gemma4_chat(const Tokenizer& tokenizer,
                                        const std::vector<ChatMessage>& messages,
                                        const ChatTemplateOptions& opts = {});

// Encodes multi-turn messages with opt-in Gemma 4 image boundary & soft token spans:
// [<|image> (255999)] + [<|image|> (258880)] * N_soft + [<image|> (258882)].
EncodedChatPrompt encode_gemma4_chat_multimodal(const Tokenizer& tokenizer,
                                                const std::vector<ChatMessage>& messages,
                                                const ChatTemplateOptions& opts = {});

// Computes the longest safe reusable prefix length between cached and incoming prompts.
// Enforces 128-bit image content hash equality on all overlapping image spans and guarantees
// the returned prefix length NEVER falls strictly inside any image span [atomic_start, atomic_end).
uint32_t safe_multimodal_prefix_match(std::span<const uint32_t> cached_tokens,
                                      std::span<const CachedImageSpan> cached_images,
                                      std::span<const uint32_t> new_tokens,
                                      std::span<const CachedImageSpan> new_images,
                                      uint32_t max_reusable) noexcept;

// Computes the longest partial reusable prefix length (< new_tokens.size()) between a cached
// prompt and an incoming prompt that preserves IDENTICAL cold Model::prefill_multimodal()
// chunk shapes (exact coalesced direct/staged chunk boundaries and full nonfinal prefill
// blocks) while enforcing 128-bit image content hashes.
uint32_t safe_multimodal_chunk_aligned_prefix(std::span<const uint32_t> cached_tokens,
                                              uint32_t cached_prompt_size,
                                              std::span<const CachedImageSpan> cached_images,
                                              std::span<const uint32_t> new_tokens,
                                              std::span<const CachedImageSpan> new_images,
                                              uint32_t prefill_chunk,
                                              bool has_second_lane,
                                              uint32_t staging_cap = 0) noexcept;

// Parses OpenAI-style JSON "tools" array into ToolDefinition vector.
std::vector<ToolDefinition> parse_openai_tools(const JsonValue& tools_json);

// Parses OpenAI-style JSON "messages" array into ChatMessage vector.
// When allow_images == false (default), rejects all image/audio/video parts (text-only contract).
// When allow_images == true, parses image_url data URLs (and local paths only if allow_local_paths == true),
// enforces image count/size/dimension/pixel caps, computes 128-bit content hashes, and still rejects audio/video.
std::vector<ChatMessage> parse_openai_messages(const JsonValue& messages_json,
                                               bool allow_images = false,
                                               uint32_t vision_max_tokens = 280,
                                               const ImageLimits& image_limits = {},
                                               bool allow_local_paths = false,
                                               TokenizerFamily family = TokenizerFamily::gemma4);

// Parses a single Gemma 4 tool call body (e.g. call:fn{k:<|"|>v<|"|>,n:42}) into ToolCall.
// Returns std::nullopt if malformed.
std::optional<ToolCall> parse_gemma4_tool_call(std::string_view raw_body, uint64_t call_index = 0);

// Strips <|channel>...<channel|> blocks from prior model text (matches official strip_thinking macro).
std::string strip_gemma4_thinking(std::string_view text);

// Incremental token-by-token (and batch) output parser for Gemma 4 responses.
// Separates <|channel>thought\n...<channel|> into reasoning_content, parses <|tool_call>...<tool_call|>
// into structured ToolCall entries, and flushes valid UTF-8 chunks for SSE streaming.
class Gemma4OutputParser {
public:
    struct Delta {
        std::string reasoning;
        std::string content;
        std::vector<ToolCall> tool_calls;
    };

    explicit Gemma4OutputParser(const Tokenizer& tokenizer, bool started_in_thinking = false);

    // Feed one generated token and return any newly ready UTF-8 deltas / completed tool calls.
    Delta push(TokenId id);

    // Flush any remaining buffered bytes at end-of-generation (replaces truncated UTF-8 with U+FFFD).
    Delta finish();

    bool in_thinking() const noexcept { return state_ == State::Thinking || state_ == State::ChannelHeader; }
    bool saw_thinking() const noexcept { return saw_thinking_; }
    uint32_t thinking_tokens() const noexcept { return thinking_tokens_; }

    const std::string& full_reasoning() const noexcept { return full_reasoning_; }
    const std::string& full_content() const noexcept { return full_content_; }
    const std::vector<ToolCall>& tool_calls() const noexcept { return tool_calls_; }

private:
    enum class State { Content, ChannelHeader, Thinking, ToolCall };

    const Tokenizer& tok_;
    TokenId id_channel_open_ = -1;
    TokenId id_channel_close_ = -1;
    TokenId id_tool_call_open_ = -1;
    TokenId id_tool_call_close_ = -1;
    TokenId id_quote_ = -1;

    State state_ = State::Content;
    bool saw_thinking_ = false;
    uint32_t thinking_tokens_ = 0;
    uint64_t next_call_index_ = 0;

    std::string header_buf_;
    std::string tool_buf_;
    std::string utf8_pending_content_;
    std::string utf8_pending_reasoning_;

    std::string full_reasoning_;
    std::string full_content_;
    std::vector<ToolCall> tool_calls_;

    static std::string flush_complete_utf8(std::string& pending, bool final_flush);
};

// Encodes multi-turn text-only messages using the official Qwen4 ChatML/XML-tool template
// (mandatory opening system effort turn, optional # Tools XML block, tool-result reordering
// by tool_call_id, anti-injection parse_special=false on all message/tool payloads).
// Rejects messages containing images (call encode_qwen_chat_multimodal instead).
std::vector<TokenId> encode_qwen_chat(const Tokenizer& tokenizer,
                                      const std::vector<ChatMessage>& messages,
                                      const ChatTemplateOptions& opts = {});

// Encodes multi-turn Qwen4 messages with opt-in still-image boundary & pad spans:
// [<|vision_start|> (248053)] + [<|image_pad|> (248056)] * N_soft + [<|vision_end|> (248054)].
// All literal text segments are encoded with parse_special=false (anti-injection).
EncodedChatPrompt encode_qwen_chat_multimodal(const Tokenizer& tokenizer,
                                              const std::vector<ChatMessage>& messages,
                                              const ChatTemplateOptions& opts = {});

// Family-dispatched text-only chat encoder selecting encode_gemma4_chat or encode_qwen_chat
// based on tokenizer.family().
std::vector<TokenId> encode_chat(const Tokenizer& tokenizer,
                                 const std::vector<ChatMessage>& messages,
                                 const ChatTemplateOptions& opts = {});

// Family-dispatched multimodal chat encoder selecting encode_gemma4_chat_multimodal or
// encode_qwen_chat_multimodal based on tokenizer.family().
EncodedChatPrompt encode_chat_multimodal(const Tokenizer& tokenizer,
                                         const std::vector<ChatMessage>& messages,
                                         const ChatTemplateOptions& opts = {});

// Returns whether the generation prompt produced by encode_chat() leaves the model
// immediately inside a thinking block (e.g., Qwen4 when reasoning effort != "off").
bool chat_starts_in_thinking(const Tokenizer& tokenizer, const ChatTemplateOptions& opts = {});

// Parses a single Qwen4 XML tool call body:
//   <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
// Also accepts JSON fallback {"name":...,"arguments":{...}}. Returns std::nullopt if malformed.
std::optional<ToolCall> parse_qwen_tool_call(std::string_view raw_body, uint64_t call_index = 0,
                                            std::span<const ToolDefinition> tools = {});

// Strips <think>...</think> blocks from prior Qwen assistant text.
std::string strip_qwen_thinking(std::string_view text);

// Incremental token-by-token output parser for Qwen4 responses.
// Separates <think>...</think> into reasoning, parses XML <tool_call>...</tool_call>
// into structured ToolCall entries, and flushes valid UTF-8 chunks for SSE streaming.
class QwenOutputParser {
public:
    using Delta = Gemma4OutputParser::Delta;

    explicit QwenOutputParser(const Tokenizer& tokenizer, bool started_in_thinking = false,
                              std::vector<ToolDefinition> tools = {}, bool parse_chat = true,
                              std::string tool_id_prefix = "call_q4_");

    // Feed one generated token and return any newly ready UTF-8 deltas / completed tool calls.
    Delta push(TokenId id);

    // Flush any remaining buffered bytes at end-of-generation (replaces truncated UTF-8 with U+FFFD).
    Delta finish();

    bool in_thinking() const noexcept { return state_ == State::Thinking; }
    bool saw_thinking() const noexcept { return saw_thinking_; }
    uint32_t thinking_tokens() const noexcept { return thinking_tokens_; }

    const std::string& full_reasoning() const noexcept { return full_reasoning_; }
    const std::string& full_content() const noexcept { return full_content_; }
    const std::vector<ToolCall>& tool_calls() const noexcept { return tool_calls_; }

private:
    enum class State { Content, Thinking, ToolCall };

    const Tokenizer& tok_;
    TokenId id_think_open_ = -1;
    TokenId id_think_close_ = -1;
    TokenId id_tool_call_open_ = -1;
    TokenId id_tool_call_close_ = -1;

    std::vector<ToolDefinition> tools_;
    std::string tool_id_prefix_;
    bool parse_chat_;
    State state_ = State::Content;
    bool saw_thinking_ = false;
    bool saw_tool_open_ = false;
    uint32_t thinking_tokens_ = 0;
    uint64_t next_call_index_ = 0;

    std::string tool_buf_;
    std::string utf8_pending_content_;
    std::string utf8_pending_reasoning_;

    std::string full_reasoning_;
    std::string full_content_;
    std::vector<ToolCall> tool_calls_;

    static std::string flush_complete_utf8(std::string& pending, bool final_flush);
};

// Family-dispatched streaming output parser facade wrapping Gemma4OutputParser or QwenOutputParser.
class ChatOutputParser {
public:
    using Delta = Gemma4OutputParser::Delta;

    explicit ChatOutputParser(const Tokenizer& tokenizer, bool started_in_thinking = false,
                              std::vector<ToolDefinition> tools = {}, bool parse_chat = true,
                              std::string tool_id_prefix = "call_q4_");

    Delta push(TokenId id);
    Delta finish();

    bool in_thinking() const noexcept;
    bool saw_thinking() const noexcept;
    uint32_t thinking_tokens() const noexcept;

    const std::string& full_reasoning() const noexcept;
    const std::string& full_content() const noexcept;
    const std::vector<ToolCall>& tool_calls() const noexcept;

private:
    std::variant<Gemma4OutputParser, QwenOutputParser> impl_;
};

} // namespace g4
