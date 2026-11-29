#pragma once

#include "g4/json.hpp"
#include "g4/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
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
};

struct ChatMessage {
    std::string role;              // "system" | "developer" | "user" | "assistant" | "tool"
    std::string content;           // Text content (media inputs are rejected by text-only contract).
    std::string reasoning_content; // Optional prior reasoning (OpenAI reasoning / reasoning_content).
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;      // For role == "tool".
    std::string name;              // Optional function name for role == "tool".
};

struct ChatTemplateOptions {
    bool enable_thinking = false;   // Official Gemma 4 template default is false.
    bool preserve_thinking = false; // Preserve prior thinking on assistant turns with tool_calls.
    bool add_generation_prompt = true;
    std::vector<ToolDefinition> tools;
};

// Encodes multi-turn messages using the official Gemma 4 turn/channel/tool chat template.
// Rejects non-text media modalities and malformed roles.
std::vector<TokenId> encode_gemma4_chat(const Tokenizer& tokenizer,
                                        const std::vector<ChatMessage>& messages,
                                        const ChatTemplateOptions& opts = {});

// Parses OpenAI-style JSON "tools" array into ToolDefinition vector.
std::vector<ToolDefinition> parse_openai_tools(const JsonValue& tools_json);

// Parses OpenAI-style JSON "messages" array into ChatMessage vector (rejecting image/audio/video parts).
std::vector<ChatMessage> parse_openai_messages(const JsonValue& messages_json);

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

} // namespace g4
