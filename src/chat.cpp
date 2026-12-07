#include "g4/chat.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace g4 {
namespace {

constexpr char kQuoteSentinel = '\x1e'; // Internal unambiguous placeholder for Gemma 4 <|"|> token.

bool is_unicode_ws(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 ||
           c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
           c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

std::string_view unicode_trim(std::string_view s) {
    size_t first = s.size(), last = 0;
    for (size_t p = 0; p < s.size();) {
        const unsigned char b = static_cast<unsigned char>(s[p]);
        size_t n = b < 0x80 ? 1 : (b >= 0xc2 && b <= 0xdf) ? 2 :
                   (b >= 0xe0 && b <= 0xef) ? 3 : (b >= 0xf0 && b <= 0xf4) ? 4 : 1;
        if (p + n > s.size()) n = 1;
        uint32_t cp = b & (n == 1 ? 0x7fu : n == 2 ? 0x1fu : n == 3 ? 0x0fu : 0x07u);
        for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[p + k]) & 0x3fu);
        if (!is_unicode_ws(cp)) {
            first = std::min(first, p);
            last = p + n;
        }
        p += n;
    }
    return last ? s.substr(first, last - first) : s.substr(0, 0);
}

std::string to_upper_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return out;
}

struct TokenBuilder {
    const Tokenizer& tok;
    std::vector<TokenId> out;
    TokenId id_quote = -1;

    explicit TokenBuilder(const Tokenizer& t) : tok(t) {
        id_quote = tok.special_token("<|\"|>");
    }
    void special(std::string_view s) { out.push_back(tok.special_token(s)); }
    void literal(std::string_view s) {
        if (s.empty()) return;
        auto v = tok.encode(s, false);
        out.insert(out.end(), v.begin(), v.end());
    }
    void quoted(std::string_view s) {
        out.push_back(id_quote);
        literal(s);
        out.push_back(id_quote);
    }

    // Mirrors official Jinja macro format_argument(argument, escape_keys=True).
    void emit_argument(const JsonValue& arg, bool escape_keys) {
        if (arg.is_null()) {
            literal("null");
        } else if (arg.is_string()) {
            quoted(arg.as_string());
        } else if (arg.is_bool()) {
            literal(arg.as_bool() ? "true" : "false");
        } else if (arg.is_int()) {
            literal(std::to_string(arg.as_int()));
        } else if (arg.is_double()) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", arg.as_double());
            literal(buf);
        } else if (arg.is_array()) {
            literal("[");
            const auto& arr = arg.as_array();
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i) literal(",");
                emit_argument(arr[i], escape_keys);
            }
            literal("]");
        } else if (arg.is_object()) {
            literal("{");
            bool first = true;
            for (const auto& [k, v] : arg.as_object()) { // std::map is already dictsort-ordered.
                if (!first) literal(",");
                first = false;
                if (escape_keys) quoted(k);
                else literal(k);
                literal(":");
                emit_argument(v, escape_keys);
            }
            literal("}");
        }
    }

    // Mirrors official Jinja macro format_parameters(properties, required, filter_keys=false).
    void emit_parameters(const JsonValue::Object& props, bool filter_keys = false) {
        auto is_std_key = [](const std::string& k) {
            return k == "description" || k == "type" || k == "properties" || k == "required" || k == "nullable";
        };
        bool found_first = false;
        for (const auto& [key, val] : props) {
            if (filter_keys && is_std_key(key)) continue;
            if (!val.is_object()) continue;
            if (found_first) literal(",");
            found_first = true;
            literal(key);
            literal(":{");
            bool add_comma = false;
            auto sep = [&]() {
                if (add_comma) literal(",");
                else add_comma = true;
            };
            if (const auto* desc = val.find("description"); desc && desc->is_string() && !desc->as_string().empty()) {
                sep();
                literal("description:");
                quoted(desc->as_string());
            }
            const std::string type_upper = to_upper_ascii(val.string_or("type"));
            if (type_upper == "STRING") {
                if (const auto* en = val.find("enum"); en && !en->is_null()) {
                    sep();
                    literal("enum:");
                    emit_argument(*en, true);
                }
            } else if (type_upper == "ARRAY") {
                if (const auto* items = val.find("items"); items && items->is_object() && !items->as_object().empty()) {
                    sep();
                    literal("items:{");
                    bool item_first = false;
                    for (const auto& [ik, iv] : items->as_object()) {
                        if (iv.is_null()) continue;
                        if (item_first) literal(",");
                        item_first = true;
                        if (ik == "properties") {
                            literal("properties:{");
                            if (iv.is_object()) emit_parameters(iv.as_object(), false);
                            literal("}");
                        } else if (ik == "required") {
                            literal("required:[");
                            if (iv.is_array()) {
                                const auto& ra = iv.as_array();
                                for (size_t i = 0; i < ra.size(); ++i) {
                                    if (i) literal(",");
                                    if (ra[i].is_string()) quoted(ra[i].as_string());
                                }
                            }
                            literal("]");
                        } else if (ik == "type") {
                            literal("type:");
                            if (iv.is_string()) {
                                quoted(to_upper_ascii(iv.as_string()));
                            } else if (iv.is_array()) {
                                JsonValue::Array up;
                                for (const auto& e : iv.as_array()) {
                                    up.push_back(e.is_string() ? JsonValue(to_upper_ascii(e.as_string())) : e);
                                }
                                emit_argument(JsonValue(std::move(up)), true);
                            }
                        } else {
                            literal(ik);
                            literal(":");
                            emit_argument(iv, true);
                        }
                    }
                    literal("}");
                }
            }
            if (const auto* nl = val.find("nullable"); nl && nl->as_bool(false)) {
                sep();
                literal("nullable:true");
            }
            if (type_upper == "OBJECT") {
                if (const auto* sub = val.find("properties"); sub && sub->is_object()) {
                    sep();
                    literal("properties:{");
                    emit_parameters(sub->as_object(), false);
                    literal("}");
                } else {
                    sep();
                    literal("properties:{");
                    emit_parameters(val.as_object(), true);
                    literal("}");
                }
                if (const auto* req = val.find("required"); req && req->is_array() && !req->as_array().empty()) {
                    sep();
                    literal("required:[");
                    const auto& ra = req->as_array();
                    for (size_t i = 0; i < ra.size(); ++i) {
                        if (i) literal(",");
                        if (ra[i].is_string()) quoted(ra[i].as_string());
                    }
                    literal("]");
                }
            }
            sep();
            literal("type:");
            quoted(type_upper);
            literal("}");
        }
    }

    // Mirrors official Jinja macro format_function_declaration(tool_data).
    void emit_tool_declaration(const ToolDefinition& td) {
        special("<|tool>");
        literal("declaration:");
        literal(td.name);
        literal("{description:");
        quoted(td.description);
        if (td.parameters.is_object() && !td.parameters.as_object().empty()) {
            literal(",parameters:{");
            if (const auto* props = td.parameters.find("properties"); props && props->is_object() && !props->as_object().empty()) {
                literal("properties:{");
                emit_parameters(props->as_object(), false);
                literal("},");
            }
            if (const auto* req = td.parameters.find("required"); req && req->is_array() && !req->as_array().empty()) {
                literal("required:[");
                const auto& ra = req->as_array();
                for (size_t i = 0; i < ra.size(); ++i) {
                    if (i) literal(",");
                    if (ra[i].is_string()) quoted(ra[i].as_string());
                }
                literal("],");
            }
            if (const auto* tp = td.parameters.find("type"); tp && tp->is_string() && !tp->as_string().empty()) {
                literal("type:");
                quoted(to_upper_ascii(tp->as_string()));
                literal("}");
            } else {
                literal("type:");
                quoted("OBJECT");
                literal("}");
            }
        }
        if (td.response.is_object() && !td.response.as_object().empty()) {
            literal(",response:{");
            if (const auto* d = td.response.find("description"); d && d->is_string() && !d->as_string().empty()) {
                literal("description:");
                quoted(d->as_string());
                literal(",");
            }
            if (to_upper_ascii(td.response.string_or("type")) == "OBJECT") {
                literal("type:");
                quoted("OBJECT");
                literal("}");
            }
        }
        literal("}");
        special("<tool|>");
    }

    void emit_tool_call(const ToolCall& tc) {
        special("<|tool_call>");
        literal("call:");
        literal(tc.name);
        literal("{");
        if (!tc.arguments_json.empty()) {
            try {
                JsonValue parsed = parse_json(tc.arguments_json);
                if (parsed.is_object()) {
                    bool first = true;
                    for (const auto& [k, v] : parsed.as_object()) {
                        if (!first) literal(",");
                        first = false;
                        literal(k);
                        literal(":");
                        emit_argument(v, false);
                    }
                } else {
                    emit_argument(parsed, false);
                }
            } catch (...) {
                // Pre-serialized fallback matching official template behavior.
                std::string_view trimmed = unicode_trim(tc.arguments_json);
                if (trimmed.size() >= 2 && trimmed.front() == '{' && trimmed.back() == '}') {
                    trimmed = trimmed.substr(1, trimmed.size() - 2);
                }
                literal(trimmed);
            }
        }
        literal("}");
        special("<tool_call|>");
    }

    void emit_tool_response(const std::string& tool_name, std::string_view body_str) {
        special("<|tool_response>");
        literal("response:");
        literal(tool_name.empty() ? "unknown" : tool_name);
        literal("{");
        // Try parsing JSON object response; otherwise wrap as {value:<|"|>...<|"|>}.
        bool emitted_obj = false;
        if (!body_str.empty() && unicode_trim(body_str).front() == '{') {
            try {
                JsonValue parsed = parse_json(body_str);
                if (parsed.is_object()) {
                    bool first = true;
                    for (const auto& [k, v] : parsed.as_object()) {
                        if (!first) literal(",");
                        first = false;
                        literal(k);
                        literal(":");
                        emit_argument(v, false);
                    }
                    emitted_obj = true;
                }
            } catch (...) {
                emitted_obj = false;
            }
        }
        if (!emitted_obj) {
            literal("value:");
            quoted(body_str);
        }
        literal("}");
        special("<tool_response|>");
    }
};

// Recursive-descent parser for Gemma 4 tool call DSL arguments:
//   {key:<|"|>string<|"|>,num:42,flag:true,nested:{a:[1,2]}}
struct DslParser {
    std::string_view s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }

    std::string parse_delimited_string() {
        std::string out;
        if (pos < s.size() && s[pos] == kQuoteSentinel) {
            ++pos;
            while (pos < s.size() && s[pos] != kQuoteSentinel) out.push_back(s[pos++]);
            if (pos < s.size() && s[pos] == kQuoteSentinel) ++pos;
            return out;
        }
        if (pos < s.size() && s[pos] == '"') {
            ++pos;
            while (pos < s.size()) {
                char c = s[pos++];
                if (c == '"') return out;
                if (c == '\\' && pos < s.size()) {
                    char e = s[pos++];
                    if (e == 'n') out.push_back('\n');
                    else if (e == 'r') out.push_back('\r');
                    else if (e == 't') out.push_back('\t');
                    else out.push_back(e);
                } else {
                    out.push_back(c);
                }
            }
            return out;
        }
        throw std::runtime_error("expected quoted string in tool call DSL");
    }

    std::string parse_key() {
        skip_ws();
        if (pos >= s.size()) throw std::runtime_error("unexpected end in key");
        if (s[pos] == kQuoteSentinel || s[pos] == '"') return parse_delimited_string();
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ':' && s[pos] != '}' && s[pos] != ',' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\n' && s[pos] != '\r') {
            ++pos;
        }
        if (pos == start) throw std::runtime_error("empty key in tool call DSL");
        return std::string(s.substr(start, pos - start));
    }

    JsonValue parse_value(int depth) {
        if (depth > 64) throw std::runtime_error("DSL nesting too deep");
        skip_ws();
        if (pos >= s.size()) throw std::runtime_error("unexpected end of DSL value");
        const char c = s[pos];
        if (c == kQuoteSentinel || c == '"') return JsonValue(parse_delimited_string());
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') {
            ++pos;
            JsonValue::Array arr;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return JsonValue(std::move(arr)); }
            while (pos < s.size()) {
                arr.push_back(parse_value(depth + 1));
                skip_ws();
                if (pos < s.size() && s[pos] == ']') { ++pos; return JsonValue(std::move(arr)); }
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                break;
            }
            return JsonValue(std::move(arr));
        }
        // Primitive token: true / false / null / number / bare string fallback.
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
        std::string tok(unicode_trim(s.substr(start, pos - start)));
        if (tok == "true") return JsonValue(true);
        if (tok == "false") return JsonValue(false);
        if (tok == "null" || tok == "None") return JsonValue(nullptr);
        if (!tok.empty() && (tok[0] == '-' || (tok[0] >= '0' && tok[0] <= '9'))) {
            if (tok.find('.') == std::string::npos && tok.find('e') == std::string::npos &&
                tok.find('E') == std::string::npos) {
                char* end = nullptr;
                long long iv = std::strtoll(tok.c_str(), &end, 10);
                if (end == tok.c_str() + tok.size()) return JsonValue(static_cast<int64_t>(iv));
            }
            char* end = nullptr;
            double dv = std::strtod(tok.c_str(), &end);
            if (end == tok.c_str() + tok.size() && std::isfinite(dv)) return JsonValue(dv);
        }
        return JsonValue(std::move(tok));
    }

    JsonValue parse_object(int depth) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '{') throw std::runtime_error("expected '{'");
        ++pos;
        JsonValue::Object obj;
        skip_ws();
        if (pos < s.size() && s[pos] == '}') { ++pos; return JsonValue(std::move(obj)); }
        while (pos < s.size()) {
            std::string key = parse_key();
            skip_ws();
            if (pos >= s.size() || s[pos] != ':') throw std::runtime_error("expected ':'");
            ++pos;
            obj[std::move(key)] = parse_value(depth + 1);
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return JsonValue(std::move(obj)); }
            if (pos < s.size() && s[pos] == ',') { ++pos; skip_ws(); continue; }
            break;
        }
        return JsonValue(std::move(obj));
    }
};

std::string replace_quote_spelling_with_sentinel(std::string_view raw) {
    constexpr std::string_view q = "<|\"|>";
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        if (raw.compare(i, q.size(), q) == 0) {
            out.push_back(kQuoteSentinel);
            i += q.size();
        } else {
            out.push_back(raw[i++]);
        }
    }
    return out;
}

} // namespace

std::string strip_gemma4_thinking(std::string_view text) {
    constexpr std::string_view kOpen = "<|channel>";
    constexpr std::string_view kClose = "<channel|>";
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t close_pos = text.find(kClose, pos);
        const std::string_view part = (close_pos == std::string_view::npos)
            ? text.substr(pos)
            : text.substr(pos, close_pos - pos);
        const size_t open_pos = part.find(kOpen);
        if (open_pos != std::string_view::npos) {
            result.append(part.substr(0, open_pos));
        } else {
            result.append(part);
        }
        if (close_pos == std::string_view::npos) break;
        pos = close_pos + kClose.size();
    }
    return std::string(unicode_trim(result));
}

std::vector<TokenId> encode_gemma4_chat(const Tokenizer& tokenizer,
                                        const std::vector<ChatMessage>& messages,
                                        const ChatTemplateOptions& opts) {
    for (const auto& msg : messages) {
        if (!msg.images.empty()) {
            throw std::invalid_argument("unsupported media input; use encode_gemma4_chat_multimodal for image messages");
        }
    }
    return encode_gemma4_chat_multimodal(tokenizer, messages, opts).tokens;
}

EncodedChatPrompt encode_gemma4_chat_multimodal(const Tokenizer& tokenizer,
                                                const std::vector<ChatMessage>& messages,
                                                const ChatTemplateOptions& opts) {
    const std::string_view tmpl = tokenizer.chat_template();
    const bool has_gemma4 =
        tmpl.find("<|turn>") != std::string_view::npos &&
        tmpl.find("<turn|>") != std::string_view::npos &&
        tmpl.find("<|channel>") != std::string_view::npos &&
        tmpl.find("<channel|>") != std::string_view::npos;
    if (!has_gemma4) {
        throw std::runtime_error("Chat: embedded chat template is not a Gemma 4 turn/channel template");
    }

    bool any_images = false;
    for (const auto& msg : messages) {
        if (!msg.images.empty()) {
            any_images = true;
            break;
        }
    }
    TokenId id_boi = -1, id_soft_image = -1, id_eoi = -1;
    if (any_images) {
        id_boi = tokenizer.image_special_token("<|image>");
        id_soft_image = tokenizer.image_special_token("<|image|>");
        id_eoi = tokenizer.image_special_token("<image|>");
    }

    TokenBuilder b(tokenizer);
    b.out.push_back(tokenizer.bos_id());
    std::vector<ChatImageSpan> image_spans;

    auto emit_image = [&](size_t msg_idx, size_t img_idx) {
        if (img_idx >= messages[msg_idx].images.size()) {
            throw std::invalid_argument("Chat: image_index out of range");
        }
        const auto& img = messages[msg_idx].images[img_idx];
        const uint32_t n_soft = img.geometry.soft_token_count;
        if (n_soft == 0) {
            throw std::invalid_argument("Chat: image soft_token_count must be > 0");
        }
        ChatImageSpan span;
        span.boi_token_offset = static_cast<uint32_t>(b.out.size());
        b.out.push_back(id_boi);
        span.soft_token_offset = static_cast<uint32_t>(b.out.size());
        span.soft_token_count = n_soft;
        b.out.insert(b.out.end(), n_soft, id_soft_image);
        span.eoi_token_offset = static_cast<uint32_t>(b.out.size());
        b.out.push_back(id_eoi);
        span.content_hash = img.info.content_hash;
        span.message_index = msg_idx;
        span.image_index = img_idx;
        span.kind = MediaKind::image;
        if (img.geometry.patch_count >= n_soft && (img.geometry.patch_count % n_soft) == 0u) {
            const uint32_t area = img.geometry.patch_count / n_soft;
            const uint32_t k = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(area))));
            if (k > 0u && k * k == area && (img.geometry.grid_w % k) == 0u && (img.geometry.grid_h % k) == 0u) {
                span.grid_w = img.geometry.grid_w / k;
                span.grid_h = img.geometry.grid_h / k;
            }
        }
        image_spans.push_back(span);
    };

    std::string prev_message_type;
    std::string prev_non_tool_role;
    size_t msg_start = 0;

    const bool first_is_system =
        !messages.empty() && (messages[0].role == "system" || messages[0].role == "developer");

    // System / Thinking / Tool Declarations header turn.
    if (opts.enable_thinking || !opts.tools.empty() || first_is_system) {
        b.special("<|turn>");
        b.literal("system\n");
        if (opts.enable_thinking) {
            b.special("<|think|>");
            b.literal("\n");
            prev_message_type = "think";
        }
        if (first_is_system) {
            if (!messages[0].images.empty()) {
                throw std::invalid_argument("Chat: images are only supported in user messages");
            }
            b.literal(unicode_trim(messages[0].content));
            msg_start = 1;
        }
        if (!opts.tools.empty()) {
            for (const auto& td : opts.tools) b.emit_tool_declaration(td);
            prev_message_type = "tool";
        }
        b.special("<turn|>");
        b.literal("\n");
    }

    // Find last user message index for reasoning gate.
    int last_user_idx = -1;
    for (size_t i = msg_start; i < messages.size(); ++i) {
        if (messages[i].role == "user") last_user_idx = static_cast<int>(i);
    }

    for (size_t i = msg_start; i < messages.size(); ++i) {
        const auto& msg = messages[i];
        if (msg.role == "tool") continue; // Handled inline right after its preceding assistant tool_calls.

        prev_message_type.clear();
        const std::string role = (msg.role == "assistant") ? "model" : msg.role;
        const bool continue_same_model_turn = (role == "model" && prev_non_tool_role == "assistant");
        if (!continue_same_model_turn) {
            b.special("<|turn>");
            b.literal(role + "\n");
        }

        // Render reasoning_content if after last user turn, or preserve_thinking && tool_calls.
        const bool thinking_gate =
            (static_cast<int>(i) > last_user_idx) || (opts.preserve_thinking && !msg.tool_calls.empty());
        if (!msg.reasoning_content.empty() && thinking_gate) {
            b.special("<|channel>");
            b.literal("thought\n");
            b.literal(msg.reasoning_content);
            b.literal("\n");
            b.special("<channel|>");
        }

        if (!msg.tool_calls.empty()) {
            for (const auto& tc : msg.tool_calls) b.emit_tool_call(tc);
            prev_message_type = "tool_call";
        }

        // Fold consecutive role=="tool" messages following an assistant tool_calls turn.
        bool emitted_tool_response = false;
        if (!msg.tool_calls.empty()) {
            for (size_t k = i + 1; k < messages.size(); ++k) {
                if (messages[k].role != "tool") break;
                const auto& follow = messages[k];
                std::string tname = follow.name.empty() ? "unknown" : follow.name;
                for (const auto& tc : msg.tool_calls) {
                    if (!follow.tool_call_id.empty() && tc.id == follow.tool_call_id) {
                        tname = tc.name;
                        break;
                    }
                }
                b.emit_tool_response(tname, follow.content);
                emitted_tool_response = true;
                prev_message_type = "tool_response";
            }
        }

        bool has_content = false;
        if (!msg.images.empty()) {
            if (msg.role != "user") {
                throw std::invalid_argument("Chat: images are only supported in user messages");
            }
            if (!msg.parts.empty()) {
                for (const auto& part : msg.parts) {
                    if (part.is_image) {
                        emit_image(i, part.image_index);
                        has_content = true;
                        prev_message_type = "image";
                    } else {
                        const std::string trimmed(unicode_trim(part.text));
                        if (!trimmed.empty()) {
                            b.literal(trimmed);
                            has_content = true;
                        }
                    }
                }
            } else {
                // CLI convenience: images attached without explicit parts precede text.
                for (size_t img_idx = 0; img_idx < msg.images.size(); ++img_idx) {
                    emit_image(i, img_idx);
                    has_content = true;
                    prev_message_type = "image";
                }
                const std::string trimmed(unicode_trim(msg.content));
                if (!trimmed.empty()) {
                    b.literal(trimmed);
                    has_content = true;
                }
            }
        } else {
            const std::string rendered_content =
                (role == "model") ? strip_gemma4_thinking(msg.content) : std::string(unicode_trim(msg.content));
            b.literal(rendered_content);
            has_content = !unicode_trim(rendered_content).empty();
        }

        // Forward-scan next non-tool role.
        std::string next_nt_role;
        bool next_nt_found = false;
        for (size_t j = i + 1; j < messages.size(); ++j) {
            if (messages[j].role != "tool") {
                next_nt_role = messages[j].role;
                next_nt_found = true;
                break;
            }
        }
        const bool continues_into_next =
            (role == "model" && next_nt_role == "assistant" && (msg.tool_calls.empty() || emitted_tool_response));

        if (prev_message_type == "tool_call" && !emitted_tool_response) {
            b.special("<|tool_response>");
        } else if (continues_into_next) {
            // Leave turn open for continuation.
        } else if (!(emitted_tool_response && !has_content && !next_nt_found)) {
            b.special("<turn|>");
            b.literal("\n");
        }

        prev_non_tool_role = msg.role;
    }

    if (opts.add_generation_prompt) {
        if (prev_message_type != "tool_response" && prev_message_type != "tool_call") {
            b.special("<|turn>");
            b.literal("model\n");
            if (!opts.enable_thinking) {
                b.special("<|channel>");
                b.literal("thought\n");
                b.special("<channel|>");
            }
        } else if (prev_message_type == "tool_response" && opts.enable_thinking) {
            b.special("<|channel>");
            b.literal("thought\n");
        }
    }

    return EncodedChatPrompt{std::move(b.out), std::move(image_spans)};
}

uint32_t safe_multimodal_prefix_match(std::span<const uint32_t> cached_tokens,
                                      std::span<const CachedImageSpan> cached_images,
                                      std::span<const uint32_t> new_tokens,
                                      std::span<const CachedImageSpan> new_images,
                                      uint32_t max_reusable) noexcept {
    const size_t lim = std::min<size_t>(std::min(cached_tokens.size(), new_tokens.size()), max_reusable);
    size_t i = 0;
    while (i < lim && cached_tokens[i] == new_tokens[i]) ++i;
    uint32_t hit = static_cast<uint32_t>(i);
    if (hit == 0 || (cached_images.empty() && new_images.empty())) return hit;

    size_t ci = 0;
    size_t ni = 0;
    while (ci < cached_images.size() || ni < new_images.size()) {
        const bool has_c = (ci < cached_images.size() && cached_images[ci].atomic_start < hit);
        const bool has_n = (ni < new_images.size() && new_images[ni].atomic_start < hit);
        if (!has_c && !has_n) break;
        if (has_c && !has_n) {
            hit = std::min(hit, cached_images[ci].atomic_start);
            break;
        }
        if (!has_c && has_n) {
            hit = std::min(hit, new_images[ni].atomic_start);
            break;
        }
        const auto& c = cached_images[ci];
        const auto& n = new_images[ni];
        if (c.atomic_start != n.atomic_start) {
            hit = std::min(hit, std::min(c.atomic_start, n.atomic_start));
            break;
        }
        if (c.atomic_end != n.atomic_end ||
            c.soft_start != n.soft_start ||
            c.soft_end != n.soft_end ||
            c.kind != n.kind ||
            c.grid_h != n.grid_h ||
            c.grid_w != n.grid_w ||
            c.content_hash != n.content_hash) {
            // Different media content, kind, grid, or span bounds: never collide.
            hit = std::min(hit, c.atomic_start);
            break;
        }
        if (hit < c.atomic_end) {
            // Never truncate inside an atomic image span [BOI, EOI+1).
            hit = c.atomic_start;
            break;
        }
        ++ci;
        ++ni;
    }
    return hit;
}

uint32_t safe_multimodal_chunk_aligned_prefix(std::span<const uint32_t> cached_tokens,
                                              uint32_t cached_prompt_size,
                                              std::span<const CachedImageSpan> cached_images,
                                              std::span<const uint32_t> new_tokens,
                                              std::span<const CachedImageSpan> new_images,
                                              uint32_t prefill_chunk,
                                              bool has_second_lane,
                                              uint32_t staging_cap) noexcept {
    const uint32_t new_prompt_size = static_cast<uint32_t>(new_tokens.size());
    if (cached_prompt_size == 0 || new_prompt_size <= 1) return 0;
    const uint32_t lim = std::min<uint32_t>({static_cast<uint32_t>(cached_tokens.size()),
                                             cached_prompt_size, new_prompt_size});
    uint32_t common = 0;
    while (common < lim && cached_tokens[common] == new_tokens[common]) ++common;
    if (common == 0) return 0;

    if (prefill_chunk <= 1) {
        // Sequential backend executes text token-by-token and each image span atomically.
        const uint32_t max_reusable = std::min<uint32_t>({common, cached_prompt_size - 1, new_prompt_size - 1});
        return safe_multimodal_prefix_match(cached_tokens, cached_images, new_tokens, new_images, max_reusable);
    }

    constexpr size_t kMaxChunkImages = 16;
    struct PlannedChunk {
        uint32_t begin = 0;
        uint32_t end = 0;
        bool is_final = false;
        size_t img_begin = 0;
        size_t img_end = 0;
    };
    const uint32_t chunk_limit = prefill_chunk;
    const uint32_t max_subtile = std::min<uint32_t>(prefill_chunk, 512u);

    struct ChunkPlanner {
        uint32_t prompt_size = 0;
        std::span<const CachedImageSpan> imgs;
        uint32_t chunk_limit = 0;
        uint32_t max_subtile = 0;
        bool has_second_lane = false;
        uint32_t staging_cap = 0;
        uint32_t cursor = 0;
        size_t idx = 0;

        bool next(PlannedChunk& out) noexcept {
            if (cursor >= prompt_size) return false;
            const uint32_t text_end = (idx < imgs.size()) ? imgs[idx].chunk_start() : prompt_size;
            if (text_end >= cursor && (text_end - cursor) >= chunk_limit) {
                const uint32_t rem = text_end - cursor;
                const uint32_t step = (has_second_lane && rem >= 2u * chunk_limit)
                    ? (2u * chunk_limit)
                    : chunk_limit;
                const uint32_t e = cursor + step;
                out = {cursor, e, e == prompt_size, idx, idx};
                cursor = e;
                return true;
            }
            if (idx >= imgs.size()) {
                out = {cursor, prompt_size, true, idx, idx};
                cursor = prompt_size;
                return true;
            }
            const uint32_t sp_off = imgs[idx].chunk_start();
            const uint32_t sp_end = imgs[idx].chunk_end();
            const uint32_t sp_len = sp_end > sp_off ? (sp_end - sp_off) : 0u;
            if (sp_len == 0 || sp_off < cursor || sp_end > prompt_size) return false;
            if (sp_len <= max_subtile) {
                if (sp_end - cursor > chunk_limit) {
                    out = {cursor, sp_off, false, idx, idx};
                    cursor = sp_off;
                    return true;
                }
                uint32_t chunk_end = std::min<uint32_t>(prompt_size, cursor + chunk_limit);
                size_t j = idx;
                while (j < imgs.size()) {
                    const uint32_t j_off = imgs[j].chunk_start();
                    const uint32_t j_end = imgs[j].chunk_end();
                    const uint32_t j_len = j_end > j_off ? (j_end - j_off) : 0u;
                    if (j_off >= chunk_end) break;
                    if (j_len > max_subtile || j_end > chunk_end || (j - idx) >= kMaxChunkImages) {
                        chunk_end = j_off;
                        break;
                    }
                    ++j;
                }
                if (chunk_end <= cursor) return false;
                out = {cursor, chunk_end, chunk_end == prompt_size, idx, j};
                cursor = chunk_end;
                idx = j;
                return true;
            }
            const uint32_t max_stage = std::max<uint32_t>(staging_cap, sp_len);
            if (sp_end - cursor > max_stage) {
                out = {cursor, sp_off, false, idx, idx};
                cursor = sp_off;
                return true;
            }
            const uint32_t next_off = (idx + 1 < imgs.size()) ? imgs[idx + 1].chunk_start() : prompt_size;
            const uint32_t stage_limit = (sp_end - cursor <= chunk_limit)
                ? std::min<uint32_t>(max_stage, chunk_limit)
                : max_stage;
            const uint32_t span_end = std::min<uint32_t>(next_off, cursor + stage_limit);
            if (span_end <= cursor) return false;
            out = {cursor, span_end, span_end == prompt_size, idx, idx + 1};
            cursor = span_end;
            ++idx;
            return true;
        }
    };

    ChunkPlanner c_plan{cached_prompt_size, cached_images, chunk_limit, max_subtile, has_second_lane, staging_cap};
    ChunkPlanner n_plan{new_prompt_size, new_images, chunk_limit, max_subtile, has_second_lane, staging_cap};
    uint32_t best = 0;
    PlannedChunk cc{};
    PlannedChunk nc{};
    while (c_plan.next(cc) && n_plan.next(nc)) {
        if (cc.is_final || nc.is_final) break;
        if (cc.begin != nc.begin || cc.end != nc.end) break;
        if (cc.end > common || cc.end >= cached_prompt_size || cc.end >= new_prompt_size) break;
        const size_t c_cnt = cc.img_end - cc.img_begin;
        const size_t n_cnt = nc.img_end - nc.img_begin;
        if (c_cnt != n_cnt) break;
        bool imgs_match = true;
        for (size_t m = 0; m < c_cnt; ++m) {
            const auto& ci = cached_images[cc.img_begin + m];
            const auto& ni = new_images[nc.img_begin + m];
            if (ci.atomic_start != ni.atomic_start ||
                ci.atomic_end != ni.atomic_end ||
                ci.soft_start != ni.soft_start ||
                ci.soft_end != ni.soft_end ||
                ci.chunk_start() != ni.chunk_start() ||
                ci.chunk_end() != ni.chunk_end() ||
                ci.kind != ni.kind ||
                ci.grid_h != ni.grid_h ||
                ci.grid_w != ni.grid_w ||
                ci.content_hash != ni.content_hash) {
                imgs_match = false;
                break;
            }
        }
        if (!imgs_match) break;
        best = cc.end;
    }
    return best;
}

std::vector<ToolDefinition> parse_openai_tools(const JsonValue& tools_json) {
    std::vector<ToolDefinition> out;
    if (!tools_json.is_array()) return out;
    for (const auto& item : tools_json.as_array()) {
        if (!item.is_object()) continue;
        const JsonValue* fn = item.find("function");
        if (!fn || !fn->is_object()) fn = &item;
        ToolDefinition td;
        td.name = fn->string_or("name");
        if (td.name.empty()) throw std::invalid_argument("tool definition missing function.name");
        td.description = fn->string_or("description");
        if (const auto* params = fn->find("parameters")) td.parameters = *params;
        if (const auto* resp = fn->find("response")) td.response = *resp;
        if (item.string_or("type") == "function" && fn != &item) {
            td.original = item;
        } else {
            td.original = JsonValue::Object{{"type", "function"}, {"function", *fn}};
            td.original.object_key_order = {"type", "function"};
        }
        out.push_back(std::move(td));
    }
    return out;
}

static std::string qwen_text_parts(const JsonValue& value) {
    if (value.is_string()) return value.as_string();
    if (value.is_null()) return {};
    if (!value.is_array()) throw std::invalid_argument("Qwen4 message text must be a string, array, or null");
    std::string text;
    for (const auto& part : value.as_array()) {
        if (part.is_string()) {
            text += part.as_string();
        } else if (part.string_or("type") == "text" && part.find("text") && part.find("text")->is_string()) {
            text += part.find("text")->as_string();
        } else {
            throw std::invalid_argument("unsupported Qwen4 content part; text only");
        }
    }
    return text;
}

std::vector<ChatMessage> parse_openai_messages(const JsonValue& messages_json,
                                               bool allow_images,
                                               uint32_t vision_max_tokens,
                                               const ImageLimits& image_limits,
                                               bool allow_local_paths, TokenizerFamily family) {
    if (!messages_json.is_array() || messages_json.as_array().empty()) {
        throw std::invalid_argument("messages must be a non-empty JSON array");
    }
    const bool qwen = family == TokenizerFamily::qwen_bpe;
    if (allow_images) {
        if (qwen) {
            if (!is_valid_qwen4_vision_max_tokens(vision_max_tokens)) {
                throw std::invalid_argument("Qwen4 vision_max_tokens must be in [16, 4096]");
            }
        } else if (!is_valid_vision_max_tokens(vision_max_tokens)) {
            throw std::invalid_argument("vision_max_tokens must be one of 70, 140, 280, 560, 1120");
        }
    }
    uint32_t total_images = 0;
    std::vector<ChatMessage> out;
    auto extract_image_url = [](const JsonValue& part, const std::string& ptype) {
        std::string url;
        if (ptype == "image_url") {
            const JsonValue* iu = part.find("image_url");
            if (iu && iu->is_object()) url = iu->string_or("url");
            else if (iu && iu->is_string()) url = iu->as_string();
        } else {
            url = part.string_or("url");
            if (url.empty()) url = part.string_or("path");
            if (url.empty()) url = part.string_or("image");
            if (url.empty()) {
                if (const JsonValue* iu = part.find("image_url"); iu && iu->is_object()) {
                    url = iu->string_or("url");
                }
            }
        }
        return url;
    };
    for (const auto& item : messages_json.as_array()) {
        if (!item.is_object()) throw std::invalid_argument("each message must be a JSON object");
        ChatMessage m;
        m.role = item.string_or("role");
        if (m.role != "system" && m.role != "developer" && m.role != "user" &&
            m.role != "assistant" && m.role != "tool") {
            throw std::invalid_argument("unsupported message role: " + m.role);
        }
        if (const auto* c = item.find("content")) {
            if (qwen) {
                if (c->is_string()) {
                    m.content = c->as_string();
                } else if (c->is_null()) {
                    m.content.clear();
                } else if (c->is_array()) {
                    std::vector<ChatContentPart> raw_parts;
                    for (const auto& part : c->as_array()) {
                        if (part.is_string()) {
                            const std::string& txt = part.as_string();
                            m.content += txt;
                            raw_parts.push_back(ChatContentPart{false, txt, 0});
                            continue;
                        }
                        if (!part.is_object()) {
                            throw std::invalid_argument("unsupported Qwen4 content part; expected string or object");
                        }
                        const std::string ptype = part.string_or("type");
                        if (ptype == "text") {
                            const auto* tv = part.find("text");
                            if (!tv || (!tv->is_string() && !tv->is_null())) {
                                throw std::invalid_argument("Qwen4 text content part missing string text field");
                            }
                            const std::string txt = tv->is_string() ? tv->as_string() : std::string{};
                            m.content += txt;
                            raw_parts.push_back(ChatContentPart{false, txt, 0});
                        } else if (ptype == "image" || ptype == "image_url") {
                            if (!allow_images) {
                                throw std::invalid_argument("unsupported media input; text only");
                            }
                            if (m.role != "user" && m.role != "tool") {
                                throw std::invalid_argument("Qwen4 image inputs are only supported in user and tool messages");
                            }
                            if (total_images >= image_limits.max_images_per_request) {
                                throw std::invalid_argument("image count exceeds maximum allowed per request");
                            }
                            const std::string url = extract_image_url(part, ptype);
                            if (url.empty()) {
                                throw std::invalid_argument("image_url content part missing url");
                            }
                            std::vector<uint8_t> bytes;
                            if (url.rfind("data:", 0) == 0 || url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
                                bytes = decode_data_url_image(url, image_limits);
                            } else if (allow_local_paths) {
                                bytes = load_image_file_bytes(url, image_limits);
                            } else {
                                throw std::invalid_argument("image_url must be a base64 data:image/... URL");
                            }
                            ChatImagePart img_part;
                            img_part.info = probe_image_bytes(bytes, image_limits);
                            img_part.geometry = compute_qwen4_image_geometry(
                                img_part.info.width, img_part.info.height, vision_max_tokens);
                            img_part.encoded_bytes = std::move(bytes);
                            const size_t img_idx = m.images.size();
                            m.images.push_back(std::move(img_part));
                            raw_parts.push_back(ChatContentPart{true, {}, img_idx});
                            ++total_images;
                        } else if (ptype == "audio" || ptype == "audio_url" || ptype == "input_audio") {
                            throw std::invalid_argument(
                                "unsupported media input; audio content parts are not supported in this build");
                        } else if (ptype == "video" || ptype == "video_url") {
                            throw std::invalid_argument(
                                "unsupported media input; video content parts are not supported in this build");
                        } else {
                            throw std::invalid_argument("unsupported Qwen4 content part type: " + ptype);
                        }
                    }
                    if (!m.images.empty()) {
                        m.parts = std::move(raw_parts);
                    }
                } else {
                    throw std::invalid_argument("Qwen4 message text must be a string, array, or null");
                }
            } else if (c->is_string()) {
                m.content = c->as_string();
            } else if (c->is_array()) {
                std::vector<ChatContentPart> raw_parts;
                for (const auto& part : c->as_array()) {
                    if (!part.is_object()) continue;
                    const std::string ptype = part.string_or("type");
                    if (ptype == "text") {
                        const std::string txt = part.string_or("text");
                        if (!m.content.empty()) m.content.push_back('\n');
                        m.content += txt;
                        raw_parts.push_back(ChatContentPart{false, txt, 0});
                    } else if (ptype == "image" || ptype == "image_url") {
                        if (!allow_images) {
                            throw std::invalid_argument("unsupported media input; text only");
                        }
                        if (m.role != "user") {
                            throw std::invalid_argument("image inputs are only supported in user messages");
                        }
                        if (total_images >= image_limits.max_images_per_request) {
                            throw std::invalid_argument("image count exceeds maximum allowed per request");
                        }
                        const std::string url = extract_image_url(part, ptype);
                        if (url.empty()) {
                            throw std::invalid_argument("image_url content part missing url");
                        }
                        std::vector<uint8_t> bytes;
                        if (url.rfind("data:", 0) == 0 || url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
                            bytes = decode_data_url_image(url, image_limits);
                        } else if (allow_local_paths) {
                            bytes = load_image_file_bytes(url, image_limits);
                        } else {
                            throw std::invalid_argument("image_url must be a base64 data:image/... URL");
                        }
                        ChatImagePart img_part;
                        img_part.info = probe_image_bytes(bytes, image_limits);
                        img_part.geometry = compute_gemma4_image_geometry(
                            img_part.info.width, img_part.info.height, vision_max_tokens);
                        img_part.encoded_bytes = std::move(bytes);
                        const size_t img_idx = m.images.size();
                        m.images.push_back(std::move(img_part));
                        raw_parts.push_back(ChatContentPart{true, {}, img_idx});
                        ++total_images;
                    } else if (ptype == "audio" || ptype == "input_audio" || ptype == "audio_url") {
                        throw std::invalid_argument(allow_images
                            ? "unsupported media input; audio content parts are not supported in this build"
                            : "unsupported media input; text only");
                    } else if (ptype == "video" || ptype == "video_url") {
                        throw std::invalid_argument(allow_images
                            ? "unsupported media input; video content parts are not supported in this build"
                            : "unsupported media input; text only");
                    }
                }
                if (!m.images.empty()) {
                    m.parts = std::move(raw_parts);
                }
            } else if (!c->is_null()) {
                throw std::invalid_argument("message content must be string, array, or null");
            }
        }
        if (qwen) {
            const auto* reasoning = item.find("reasoning_content");
            if (!reasoning) reasoning = item.find("reasoning");
            if (reasoning) m.reasoning_content = qwen_text_parts(*reasoning);
        } else if (const auto* r = item.find("reasoning_content"); r && r->is_string()) {
            m.reasoning_content = r->as_string();
        } else if (const auto* r2 = item.find("reasoning"); r2 && r2->is_string()) {
            m.reasoning_content = r2->as_string();
        }
        if (const auto* tcid = item.find("tool_call_id")) {
            m.tool_call_id = tcid->is_string() ? tcid->as_string() : std::string{};
        } else if (qwen) {
            m.tool_call_id = item.string_or("id");
        }
        m.name = item.string_or("name");
        if (const auto* tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc_val : tcs->as_array()) {
                if (!tc_val.is_object()) continue;
                ToolCall tc;
                tc.id = tc_val.string_or("id");
                const JsonValue* fn = tc_val.find("function");
                if (!fn && qwen) fn = &tc_val;
                if (!fn || !fn->is_object()) continue;
                tc.name = fn->string_or("name");
                if (const auto* args = fn->find("arguments"); args && !args->is_null()) {
                    tc.arguments_json = args->is_string() ? args->as_string() : dump_json(*args, qwen);
                }
                if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
            }
        }
        out.push_back(std::move(m));
    }
    return out;
}

std::optional<ToolCall> parse_gemma4_tool_call(std::string_view raw_body, uint64_t call_index) {
    const std::string normalized = replace_quote_spelling_with_sentinel(unicode_trim(raw_body));
    std::string_view s = normalized;
    constexpr std::string_view kPrefix = "call:";
    if (s.rfind(kPrefix, 0) == 0) s.remove_prefix(kPrefix.size());
    const size_t brace = s.find('{');
    if (brace == std::string_view::npos || brace == 0) return std::nullopt;
    std::string fn_name(unicode_trim(s.substr(0, brace)));
    if (fn_name.empty()) return std::nullopt;

    std::string args_json = "{}";
    try {
        DslParser parser{s.substr(brace), 0};
        JsonValue args = parser.parse_object(0);
        args_json = dump_json(args);
    } catch (...) {
        return std::nullopt;
    }

    ToolCall tc;
    tc.id = "call_g4_" + std::to_string(call_index);
    tc.name = std::move(fn_name);
    tc.arguments_json = std::move(args_json);
    return tc;
}

Gemma4OutputParser::Gemma4OutputParser(const Tokenizer& tokenizer, bool started_in_thinking)
    : tok_(tokenizer), state_(started_in_thinking ? State::Thinking : State::Content),
      saw_thinking_(started_in_thinking) {
    id_channel_open_ = tok_.special_token("<|channel>");
    id_channel_close_ = tok_.special_token("<channel|>");
    id_tool_call_open_ = tok_.special_token("<|tool_call>");
    id_tool_call_close_ = tok_.special_token("<tool_call|>");
    id_quote_ = tok_.special_token("<|\"|>");
}

std::string Gemma4OutputParser::flush_complete_utf8(std::string& pending, bool final_flush) {
    if (pending.empty()) return {};
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        const unsigned char b = static_cast<unsigned char>(pending[i]);
        size_t need = 0;
        if (b < 0x80) need = 1;
        else if (b >= 0xc2 && b <= 0xdf) need = 2;
        else if (b >= 0xe0 && b <= 0xef) need = 3;
        else if (b >= 0xf0 && b <= 0xf4) need = 4;
        else {
            out.append("\xef\xbf\xbd");
            ++i;
            continue;
        }
        if (i + need > pending.size()) {
            if (!final_flush) break; // Wait for next token's bytes.
            out.append("\xef\xbf\xbd");
            ++i;
            continue;
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            const unsigned char c = static_cast<unsigned char>(pending[i + k]);
            if ((c & 0xc0) != 0x80 ||
                (k == 1 && ((b == 0xe0 && c < 0xa0) || (b == 0xed && c > 0x9f) ||
                            (b == 0xf0 && c < 0x90) || (b == 0xf4 && c > 0x8f)))) {
                ok = false;
                break;
            }
        }
        if (ok) {
            out.append(pending, i, need);
            i += need;
        } else {
            out.append("\xef\xbf\xbd");
            ++i;
        }
    }
    pending.erase(0, i);
    return out;
}

Gemma4OutputParser::Delta Gemma4OutputParser::push(TokenId id) {
    Delta delta;
    if (id == id_channel_open_) {
        state_ = State::ChannelHeader;
        header_buf_.clear();
        return delta;
    }
    if (id == id_channel_close_) {
        if (state_ == State::Thinking) {
            delta.reasoning = flush_complete_utf8(utf8_pending_reasoning_, true);
            full_reasoning_ += delta.reasoning;
        }
        state_ = State::Content;
        return delta;
    }
    if (id == id_tool_call_open_) {
        state_ = State::ToolCall;
        tool_buf_.clear();
        return delta;
    }
    if (id == id_tool_call_close_) {
        if (state_ == State::ToolCall) {
            if (auto tc = parse_gemma4_tool_call(tool_buf_, next_call_index_++)) {
                tool_calls_.push_back(*tc);
                delta.tool_calls.push_back(std::move(*tc));
            }
            tool_buf_.clear();
            state_ = State::Content;
        }
        return delta;
    }

    if (state_ == State::ToolCall) {
        if (id == id_quote_) {
            tool_buf_.push_back(kQuoteSentinel);
        } else if (!tok_.is_special(id)) {
            tool_buf_ += tok_.token_piece(id, true);
        }
        return delta;
    }

    if (tok_.is_special(id)) return delta;
    const std::string piece = tok_.token_piece(id, true);

    if (state_ == State::ChannelHeader) {
        header_buf_ += piece;
        const size_t nl = header_buf_.find('\n');
        if (nl != std::string::npos) {
            const std::string chan(unicode_trim(std::string_view(header_buf_).substr(0, nl)));
            const std::string remainder = header_buf_.substr(nl + 1);
            header_buf_.clear();
            if (chan == "thought") {
                state_ = State::Thinking;
                saw_thinking_ = true;
                if (!remainder.empty()) {
                    utf8_pending_reasoning_ += remainder;
                    delta.reasoning = flush_complete_utf8(utf8_pending_reasoning_, false);
                    full_reasoning_ += delta.reasoning;
                }
            } else {
                state_ = State::Content;
                if (!remainder.empty()) {
                    utf8_pending_content_ += remainder;
                    delta.content = flush_complete_utf8(utf8_pending_content_, false);
                    full_content_ += delta.content;
                }
            }
        }
        return delta;
    }

    if (state_ == State::Thinking) {
        ++thinking_tokens_;
        utf8_pending_reasoning_ += piece;
        delta.reasoning = flush_complete_utf8(utf8_pending_reasoning_, false);
        full_reasoning_ += delta.reasoning;
        return delta;
    }

    // State::Content
    utf8_pending_content_ += piece;
    delta.content = flush_complete_utf8(utf8_pending_content_, false);
    full_content_ += delta.content;
    return delta;
}

Gemma4OutputParser::Delta Gemma4OutputParser::finish() {
    Delta delta;
    delta.reasoning = flush_complete_utf8(utf8_pending_reasoning_, true);
    full_reasoning_ += delta.reasoning;
    delta.content = flush_complete_utf8(utf8_pending_content_, true);
    full_content_ += delta.content;
    if (state_ == State::ToolCall && !tool_buf_.empty()) {
        if (auto tc = parse_gemma4_tool_call(tool_buf_, next_call_index_++)) {
            tool_calls_.push_back(*tc);
            delta.tool_calls.push_back(std::move(*tc));
        }
        tool_buf_.clear();
    }
    return delta;
}

namespace {

std::string resolve_qwen_effort(const ChatTemplateOptions& opts) {
    if (opts.reasoning_effort.empty()) {
        return opts.enable_thinking ? "high" : "off";
    }
    if (opts.reasoning_effort == "off") {
        if (opts.enable_thinking) {
            throw std::invalid_argument(
                "Chat: conflicting thinking settings: enable_thinking=true with reasoning_effort=off");
        }
        return "off";
    }
    if (opts.reasoning_effort == "xhigh" || opts.reasoning_effort == "high" || opts.reasoning_effort == "low") {
        if (opts.enable_thinking_explicit && !opts.enable_thinking) {
            throw std::invalid_argument(
                "Chat: conflicting thinking settings: enable_thinking=false with reasoning_effort=" +
                opts.reasoning_effort);
        }
        return opts.reasoning_effort;
    }
    throw std::invalid_argument(
        "Chat: unexpected Qwen4 reasoning_effort '" + opts.reasoning_effort +
        "'; supported values are xhigh, high, low, off");
}

TokenId try_special_token(const Tokenizer& tok, std::string_view spelling) noexcept {
    try {
        return tok.special_token(spelling);
    } catch (...) {
        return -1;
    }
}

std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// Mirrors Qwen/Qwen4-35B-A3B qwen4_detector.py:_schema_type (lines 36-66).
std::string infer_qwen_schema_type(const JsonValue* schema, int depth = 0) {
    if (!schema || !schema->is_object() || depth > 16) return {};
    if (const auto* direct = schema->find("type")) {
        if (direct->is_string()) return ascii_lower(direct->as_string());
        if (direct->is_array()) {
            for (const auto& item : direct->as_array()) {
                if (item.is_string()) {
                    const std::string low = ascii_lower(item.as_string());
                    if (low != "null") return low;
                }
            }
            return "null";
        }
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        if (const auto* choices = schema->find(union_key); choices && choices->is_array()) {
            for (const auto& choice : choices->as_array()) {
                const std::string t = infer_qwen_schema_type(&choice, depth + 1);
                if (!t.empty() && t != "null") return t;
            }
            return {};
        }
    }
    if (schema->find("properties")) return "object";
    if (schema->find("items")) return "array";
    if (const auto* en = schema->find("enum"); en && en->is_array()) {
        std::vector<const JsonValue*> non_null;
        for (const auto& item : en->as_array()) {
            if (!item.is_null()) non_null.push_back(&item);
        }
        if (non_null.empty()) return "null";
        auto all_of = [&](auto pred) {
            return std::all_of(non_null.begin(), non_null.end(),
                               [&](const JsonValue* p) { return pred(*p); });
        };
        if (all_of([](const JsonValue& v) { return v.is_string(); })) return "string";
        if (all_of([](const JsonValue& v) { return v.is_bool(); })) return "boolean";
        if (all_of([](const JsonValue& v) { return v.is_int(); })) return "integer";
        if (all_of([](const JsonValue& v) { return v.is_number(); })) return "number";
    }
    return {};
}

// Mirrors Qwen/Qwen4-35B-A3B qwen4_detector.py:_decode_value (lines 69-94).
JsonValue parse_qwen_param_value(std::string_view raw, const JsonValue* schema) {
    const std::string type = infer_qwen_schema_type(schema);
    if (type == "string") return JsonValue(std::string(raw));
    try {
        auto value = parse_json(raw, /*preserve_order=*/true);
        if (type.empty()) return value;
        if (type == "integer") {
            if (value.is_int()) return value;
            if (value.is_double()) {
                const double d = value.as_double();
                if (std::isfinite(d) && std::trunc(d) == d && d >= -0x1p63 && d < 0x1p63) {
                    return JsonValue(static_cast<int64_t>(d));
                }
            }
            return JsonValue(std::string(raw));
        }
        if ((type == "number" && value.is_number()) ||
            (type == "boolean" && value.is_bool()) ||
            (type == "object" && value.is_object()) ||
            (type == "array" && value.is_array()) ||
            (type == "null" && value.is_null())) {
            return value;
        }
    } catch (const std::runtime_error&) {
        // The model may emit a bare string or a partial JSON value.
    }
    return JsonValue(std::string(raw));
}

bool skip_xml_newline(std::string_view text, size_t& pos) {
    if (text.substr(pos).starts_with("\r\n")) {
        pos += 2;
        return true;
    }
    if (!text.substr(pos).starts_with('\n')) return false;
    ++pos;
    return true;
}

} // namespace

std::string strip_qwen_thinking(std::string_view text) {
    constexpr std::string_view kOpen = "<think>";
    constexpr std::string_view kClose = "</think>";
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t close_pos = text.find(kClose, pos);
        const std::string_view part = (close_pos == std::string_view::npos)
            ? text.substr(pos)
            : text.substr(pos, close_pos - pos);
        const size_t open_pos = part.find(kOpen);
        if (open_pos != std::string_view::npos) {
            result.append(part.substr(0, open_pos));
        } else {
            result.append(part);
        }
        if (close_pos == std::string_view::npos) break;
        pos = close_pos + kClose.size();
    }
    return std::string(unicode_trim(result));
}

std::vector<TokenId> encode_qwen_chat(const Tokenizer& tokenizer,
                                      const std::vector<ChatMessage>& messages,
                                      const ChatTemplateOptions& opts) {
    for (const auto& msg : messages) {
        if (!msg.images.empty()) {
            throw std::invalid_argument("unsupported media input; use encode_qwen_chat_multimodal for image messages");
        }
    }
    return encode_qwen_chat_multimodal(tokenizer, messages, opts).tokens;
}

EncodedChatPrompt encode_qwen_chat_multimodal(const Tokenizer& tokenizer,
                                              const std::vector<ChatMessage>& messages,
                                              const ChatTemplateOptions& opts) {
    if (tokenizer.family() != TokenizerFamily::qwen_bpe) {
        throw std::runtime_error("Chat: encode_qwen_chat requires a Qwen BPE tokenizer");
    }

    bool any_images = false;
    for (const auto& msg : messages) {
        if (!msg.images.empty()) {
            if (msg.role != "user" && msg.role != "tool") {
                throw std::invalid_argument("Chat: Qwen4 images are only supported in user and tool messages");
            }
            any_images = true;
        }
    }

    const std::string effort = resolve_qwen_effort(opts);

    const TokenId id_im_start = tokenizer.special_token("<|im_start|>");
    const TokenId id_im_end = tokenizer.special_token("<|im_end|>");
    const TokenId id_think_open = tokenizer.special_token("<think>");
    const TokenId id_think_close = tokenizer.special_token("</think>");
    const TokenId id_tool_call_open = tokenizer.special_token("<tool_call>");
    const TokenId id_tool_call_close = tokenizer.special_token("</tool_call>");

    TokenId id_vision_start = -1;
    TokenId id_image_pad = -1;
    TokenId id_vision_end = -1;
    if (any_images) {
        id_vision_start = tokenizer.image_special_token("<|vision_start|>");
        id_image_pad = tokenizer.image_special_token("<|image_pad|>");
        id_vision_end = tokenizer.image_special_token("<|vision_end|>");
    }

    std::vector<TokenId> out;
    std::vector<ChatImageSpan> image_spans;
    // Anti-injection: every message/tool payload is tokenized with parse_special=false.
    auto literal = [&](std::string_view s) {
        if (s.empty()) return;
        auto v = tokenizer.encode(s, /*add_bos=*/false, /*parse_special=*/false);
        out.insert(out.end(), v.begin(), v.end());
    };

    auto emit_image = [&](size_t orig_msg_idx, size_t img_idx) {
        if (img_idx >= messages[orig_msg_idx].images.size()) {
            throw std::invalid_argument("Chat: image_index out of range");
        }
        const auto& img = messages[orig_msg_idx].images[img_idx];
        const uint32_t n_soft = img.geometry.soft_token_count;
        if (n_soft == 0u) {
            throw std::invalid_argument("Chat: image soft_token_count must be > 0");
        }
        uint32_t ny = 0u;
        uint32_t nx = 0u;
        if (img.geometry.patch_count >= n_soft && (img.geometry.patch_count % n_soft) == 0u) {
            const uint32_t area = img.geometry.patch_count / n_soft;
            const uint32_t merge = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(area))));
            if (merge > 0u && merge * merge == area &&
                (img.geometry.grid_w % merge) == 0u && (img.geometry.grid_h % merge) == 0u) {
                nx = img.geometry.grid_w / merge;
                ny = img.geometry.grid_h / merge;
            }
        }
        if (nx == 0u || ny == 0u || uint64_t(nx) * uint64_t(ny) != uint64_t(n_soft)) {
            throw std::invalid_argument("Chat: invalid Qwen4 image soft-token grid dimensions");
        }
        ChatImageSpan span;
        span.boi_token_offset = static_cast<uint32_t>(out.size());
        out.push_back(id_vision_start);
        span.soft_token_offset = static_cast<uint32_t>(out.size());
        span.soft_token_count = n_soft;
        out.insert(out.end(), n_soft, id_image_pad);
        span.eoi_token_offset = static_cast<uint32_t>(out.size());
        out.push_back(id_vision_end);
        span.content_hash = img.info.content_hash;
        span.message_index = orig_msg_idx;
        span.image_index = img_idx;
        span.kind = MediaKind::image;
        span.grid_h = ny;
        span.grid_w = nx;
        image_spans.push_back(span);
    };

    auto emit_content = [&](size_t orig_msg_idx, const ChatMessage& msg) {
        if (!msg.images.empty()) {
            if (!msg.parts.empty()) {
                for (const auto& part : msg.parts) {
                    if (part.is_image) {
                        emit_image(orig_msg_idx, part.image_index);
                    } else {
                        literal(part.text);
                    }
                }
            } else {
                // CLI convenience: images attached without explicit parts precede text.
                for (size_t img_idx = 0; img_idx < msg.images.size(); ++img_idx) {
                    emit_image(orig_msg_idx, img_idx);
                }
                literal(msg.content);
            }
        } else {
            literal(msg.content);
        }
    };

    // 1. Mandatory opening system turn (effort declaration + optional # Tools XML block).
    //    Keep protocol scaffolding contiguous up to untrusted tool JSON so boundary merges
    //    (e.g. ".\n\n") match Qwen4's EncodeSegment tokenization while preserving anti-injection.
    out.push_back(id_im_start);
    if (opts.tools.empty()) {
        literal("system\nReasoning effort is set to " + effort + ".");
    } else {
        literal("system\nReasoning effort is set to " + effort +
                ".\n\n# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n");
        std::string tools_payload;
        for (const auto& td : opts.tools) {
            if (!td.original.is_null()) {
                tools_payload += dump_json(td.original, /*preserve_order=*/true);
                tools_payload.push_back('\n');
                continue;
            }
            JsonValue::Object fn_obj;
            fn_obj["name"] = td.name;
            if (!td.description.empty()) fn_obj["description"] = td.description;
            if (!td.parameters.is_null()) fn_obj["parameters"] = td.parameters;
            if (!td.response.is_null()) fn_obj["response"] = td.response;
            JsonValue::Object tool_obj;
            tool_obj["type"] = "function";
            tool_obj["function"] = JsonValue(std::move(fn_obj));
            tools_payload += dump_json(JsonValue(std::move(tool_obj)));
            tools_payload.push_back('\n');
        }
        literal(tools_payload);
        literal("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        out.push_back(id_tool_call_open);
        literal("\n<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n");
        out.push_back(id_tool_call_close);
    }
    out.push_back(id_im_end);
    literal("\n");

    // 2. Reorder contiguous text-only tool-result runs by preceding assistant tool_calls[].id
    //    only when every tool_call_id in the run resolves (matching official Qwen4 template).
    //    Media-bearing tool runs preserve input order.
    struct OrderedMsg {
        size_t orig_idx;
        const ChatMessage* msg;
    };
    std::vector<OrderedMsg> ordered;
    ordered.reserve(messages.size());
    std::vector<std::string> call_ids;
    struct PendingTool {
        size_t position;
        size_t orig_idx;
        const ChatMessage* msg;
    };
    std::vector<PendingTool> pending;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (!unresolved && pending.size() > 1) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const PendingTool& a, const PendingTool& b) {
                                 return a.position < b.position;
                             });
        }
        for (const auto& item : pending) ordered.push_back({item.orig_idx, item.msg});
        pending.clear();
        unresolved = false;
    };

    for (size_t idx_msg = 0; idx_msg < messages.size(); ++idx_msg) {
        const auto& msg = messages[idx_msg];
        if (msg.role != "tool") {
            flush_pending();
            if (msg.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : msg.tool_calls) {
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
                }
            }
            ordered.push_back({idx_msg, &msg});
        } else {
            if (!msg.images.empty()) unresolved = true;
            size_t match_pos = std::string::npos;
            if (!msg.tool_call_id.empty()) {
                for (size_t idx = 0; idx < call_ids.size(); ++idx) {
                    if (call_ids[idx] == msg.tool_call_id) {
                        match_pos = idx;
                        break;
                    }
                }
            }
            if (match_pos == std::string::npos) unresolved = true;
            pending.push_back(PendingTool{match_pos, idx_msg, &msg});
        }
    }
    flush_pending();

    // 3. When preserve_thinking=false, reasoning survives only on and after the last user turn.
    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i].msg->role == "user") last_user = static_cast<int>(i);
        }
    }

    // 4. Render all conversation messages.
    for (size_t i = 0; i < ordered.size(); ++i) {
        const size_t orig_idx = ordered[i].orig_idx;
        const auto& msg = *ordered[i].msg;
        const std::string_view role = (msg.role == "developer") ? std::string_view("system") : std::string_view(msg.role);
        if (role == "system" || role == "user") {
            out.push_back(id_im_start);
            literal(role == "system" ? "system\n" : "user\n");
            emit_content(orig_idx, msg);
            out.push_back(id_im_end);
            literal("\n");
        } else if (role == "assistant") {
            const std::string_view reasoning =
                (!opts.preserve_thinking && static_cast<int>(i) < last_user)
                    ? std::string_view{}
                    : unicode_trim(msg.reasoning_content);
            const std::string_view content = unicode_trim(msg.content);
            out.push_back(id_im_start);
            literal("assistant\n");
            out.push_back(id_think_open);
            literal(reasoning);
            out.push_back(id_think_close);
            literal(content);
            for (const auto& tc : msg.tool_calls) {
                out.push_back(id_tool_call_open);
                // Encode XML body between <tool_call> and </tool_call> as one contiguous
                // parse_special=false segment so BPE boundary merges (e.g. "=name", ">\n")
                // match model generation identically while preserving anti-injection.
                std::string call_body = "\n<function=" + tc.name + ">\n";
                const std::string_view trimmed_args = unicode_trim(tc.arguments_json);
                if (!trimmed_args.empty()) {
                    const JsonValue parsed = parse_json(trimmed_args, /*preserve_order=*/true);
                    const auto append_arg = [&](const std::string& arg_name, const JsonValue& arg_val) {
                        call_body += "<parameter=";
                        call_body += arg_name;
                        call_body += ">\n";
                        if (arg_val.is_string()) {
                            call_body += arg_val.as_string();
                        } else {
                            call_body += dump_json(arg_val, /*preserve_order=*/true);
                        }
                        call_body += "\n</parameter>\n";
                    };
                    const auto append_object = [&](const JsonValue& obj) {
                        if (!obj.is_object()) throw std::invalid_argument("Chat: Qwen4 tool arguments must contain objects");
                        for (const auto& name : obj.object_key_order) append_arg(name, *obj.find(name));
                    };
                    if (parsed.is_array()) {
                        for (const auto& entry : parsed.as_array()) append_object(entry);
                    } else if (!parsed.is_null()) {
                        append_object(parsed);
                    }
                }
                call_body += "</function>\n";
                literal(call_body);
                out.push_back(id_tool_call_close);
            }
            out.push_back(id_im_end);
            literal("\n");
        } else if (role == "tool") {
            out.push_back(id_im_start);
            literal("tool\n");
            emit_content(orig_idx, msg);
            literal("\n");
            out.push_back(id_im_end);
            literal("\n");
        } else {
            throw std::invalid_argument(
                "Chat: unexpected message role '" + msg.role +
                "'; supported roles are system, developer, user, assistant, tool");
        }
    }

    // 5. Generation prompt.
    if (opts.add_generation_prompt) {
        out.push_back(id_im_start);
        literal("assistant\n");
        out.push_back(id_think_open);
        if (effort == "off") {
            out.push_back(id_think_close);
        }
    }

    return EncodedChatPrompt{std::move(out), std::move(image_spans)};
}

std::vector<TokenId> encode_chat(const Tokenizer& tokenizer,
                                 const std::vector<ChatMessage>& messages,
                                 const ChatTemplateOptions& opts) {
    if (tokenizer.family() == TokenizerFamily::qwen_bpe) {
        return encode_qwen_chat(tokenizer, messages, opts);
    }
    return encode_gemma4_chat(tokenizer, messages, opts);
}

EncodedChatPrompt encode_chat_multimodal(const Tokenizer& tokenizer,
                                         const std::vector<ChatMessage>& messages,
                                         const ChatTemplateOptions& opts) {
    if (tokenizer.family() == TokenizerFamily::qwen_bpe) {
        return encode_qwen_chat_multimodal(tokenizer, messages, opts);
    }
    return encode_gemma4_chat_multimodal(tokenizer, messages, opts);
}

bool chat_starts_in_thinking(const Tokenizer& tokenizer, const ChatTemplateOptions& opts) {
    if (tokenizer.family() == TokenizerFamily::qwen_bpe) {
        return opts.add_generation_prompt && (resolve_qwen_effort(opts) != "off");
    }
    return false;
}

std::optional<ToolCall> parse_qwen_tool_call(std::string_view raw_body, uint64_t call_index,
                                            std::span<const ToolDefinition> tools) {
    const std::string_view trimmed = unicode_trim(raw_body);
    if (trimmed.empty()) return std::nullopt;

    constexpr std::string_view kFnOpen = "<function=";
    constexpr std::string_view kFnClose = "</function>";
    constexpr std::string_view kParamOpen = "<parameter=";
    constexpr std::string_view kParamClose = "</parameter>";

    if (trimmed.starts_with(kFnOpen)) {
        const size_t name_start = kFnOpen.size();
        const size_t name_end = trimmed.find('>', name_start);
        if (name_end == std::string_view::npos || !trimmed.ends_with(kFnClose)) return std::nullopt;
        std::string fn_name(unicode_trim(trimmed.substr(name_start, name_end - name_start)));
        if (fn_name.empty() || fn_name.find_first_of("<\r\n") != std::string::npos) return std::nullopt;
        size_t body_start = name_end + 1;
        const size_t fn_close_pos = trimmed.size() - kFnClose.size();
        if (!skip_xml_newline(trimmed, body_start) || body_start > fn_close_pos) return std::nullopt;
        const auto fn_body = trimmed.substr(body_start, fn_close_pos - body_start);
        const auto definition = std::ranges::find(tools, fn_name, &ToolDefinition::name);
        const auto* properties = definition == tools.end() ? nullptr : definition->parameters.find("properties");

        JsonValue::Object args_obj;
        std::vector<std::string> keys;
        size_t cursor = 0;
        while (cursor < fn_body.size()) {
            if (skip_xml_newline(fn_body, cursor)) continue;
            if (!fn_body.substr(cursor).starts_with(kParamOpen)) return std::nullopt;
            const size_t pn_start = cursor + kParamOpen.size();
            const size_t pn_end = fn_body.find('>', pn_start);
            if (pn_end == std::string_view::npos) return std::nullopt;
            std::string param_name(unicode_trim(fn_body.substr(pn_start, pn_end - pn_start)));
            size_t pv_start = pn_end + 1;
            if (param_name.empty() || param_name.find_first_of("<\r\n") != std::string::npos ||
                !skip_xml_newline(fn_body, pv_start)) return std::nullopt;
            size_t p_close = fn_body.find("\n</parameter>", pv_start);
            while (p_close != std::string_view::npos) {
                cursor = p_close + 1 + kParamClose.size();
                if (skip_xml_newline(fn_body, cursor)) break;
                p_close = fn_body.find("\n</parameter>", p_close + 1);
            }
            if (p_close == std::string_view::npos) return std::nullopt;
            const size_t pv_end = p_close > pv_start && fn_body[p_close - 1] == '\r' ? p_close - 1 : p_close;
            const auto* schema = properties ? properties->find(param_name) : nullptr;
            if (!args_obj.contains(param_name)) keys.push_back(param_name);
            args_obj[std::move(param_name)] = parse_qwen_param_value(fn_body.substr(pv_start, pv_end - pv_start), schema);
        }

        ToolCall tc;
        tc.id = "call_q4_" + std::to_string(call_index);
        tc.name = std::move(fn_name);
        JsonValue args(std::move(args_obj));
        args.object_key_order = std::move(keys);
        tc.arguments_json = dump_json(args, /*preserve_order=*/true);
        return tc;
    }

    // Fallback: OpenAI/Qwen2.5 JSON tool_call body {"name": "...", "arguments": {...}}.
    if (trimmed.front() == '{') {
        try {
            const JsonValue obj = parse_json(trimmed);
            if (obj.is_object()) {
                std::string fn_name = obj.string_or("name");
                if (fn_name.empty()) return std::nullopt;
                std::string args_json = "{}";
                if (const auto* args = obj.find("arguments")) {
                    if (args->is_string()) {
                        if (!parse_json(args->as_string()).is_object()) return std::nullopt;
                        args_json = args->as_string();
                    } else if (args->is_object()) {
                        args_json = dump_json(*args);
                    } else if (!args->is_null()) {
                        return std::nullopt;
                    }
                }
                ToolCall tc;
                tc.id = "call_q4_" + std::to_string(call_index);
                tc.name = std::move(fn_name);
                tc.arguments_json = std::move(args_json);
                return tc;
            }
        } catch (...) {
            return std::nullopt;
        }
    }

    return std::nullopt;
}

QwenOutputParser::QwenOutputParser(const Tokenizer& tokenizer, bool started_in_thinking,
                                  std::vector<ToolDefinition> tools, bool parse_chat, std::string tool_id_prefix)
    : tok_(tokenizer),
      tools_(std::move(tools)),
      tool_id_prefix_(std::move(tool_id_prefix)),
      parse_chat_(parse_chat),
      state_(started_in_thinking ? State::Thinking : State::Content),
      saw_thinking_(started_in_thinking) {
    id_think_open_ = try_special_token(tok_, "<think>");
    id_think_close_ = try_special_token(tok_, "</think>");
    id_tool_call_open_ = try_special_token(tok_, "<tool_call>");
    id_tool_call_close_ = try_special_token(tok_, "</tool_call>");
}

std::string QwenOutputParser::flush_complete_utf8(std::string& pending, bool final_flush) {
    if (pending.empty()) return {};
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        const unsigned char b = static_cast<unsigned char>(pending[i]);
        size_t need = 0;
        if (b < 0x80) need = 1;
        else if (b >= 0xc2 && b <= 0xdf) need = 2;
        else if (b >= 0xe0 && b <= 0xef) need = 3;
        else if (b >= 0xf0 && b <= 0xf4) need = 4;
        else {
            out.append("\xef\xbf\xbd");
            ++i;
            continue;
        }
        if (i + need > pending.size()) {
            if (!final_flush) break;
            out.append("\xef\xbf\xbd");
            ++i;
            continue;
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            const unsigned char c = static_cast<unsigned char>(pending[i + k]);
            if ((c & 0xc0) != 0x80 ||
                (k == 1 && ((b == 0xe0 && c < 0xa0) || (b == 0xed && c > 0x9f) ||
                            (b == 0xf0 && c < 0x90) || (b == 0xf4 && c > 0x8f)))) {
                ok = false;
                break;
            }
        }
        if (ok) {
            out.append(pending, i, need);
            i += need;
        } else {
            out.append("\xef\xbf\xbd");
            ++i;
        }
    }
    pending.erase(0, i);
    return out;
}

QwenOutputParser::Delta QwenOutputParser::push(TokenId id) {
    Delta delta;
    if (!parse_chat_) {
        utf8_pending_content_ += tok_.token_piece(id, false);
        delta.content = flush_complete_utf8(utf8_pending_content_, false);
        full_content_ += delta.content;
        return delta;
    }
    if (state_ == State::ToolCall) {
        if (id == id_tool_call_close_) {
            if (auto tc = parse_qwen_tool_call(tool_buf_, next_call_index_, tools_)) {
                tc->id = tool_id_prefix_ + std::to_string(next_call_index_++);
                tool_calls_.push_back(*tc);
                delta.tool_calls.push_back(std::move(*tc));
            }
            tool_buf_.clear();
            state_ = State::Content;
        } else {
            tool_buf_ += tok_.token_piece(id, false);
        }
        return delta;
    }
    if (state_ == State::Thinking && id != id_think_close_) {
        ++thinking_tokens_;
        utf8_pending_reasoning_ += tok_.token_piece(id, false);
        delta.reasoning = flush_complete_utf8(utf8_pending_reasoning_, false);
        full_reasoning_ += delta.reasoning;
        return delta;
    }
    if (saw_tool_open_ && id != id_tool_call_open_) return delta;
    if (id_think_open_ >= 0 && id == id_think_open_) {
        if (state_ == State::Content && !utf8_pending_content_.empty()) {
            delta.content = flush_complete_utf8(utf8_pending_content_, true);
            full_content_ += delta.content;
        }
        state_ = State::Thinking;
        saw_thinking_ = true;
        return delta;
    }
    if (id_think_close_ >= 0 && id == id_think_close_) {
        if (state_ == State::Thinking) {
            delta.reasoning = flush_complete_utf8(utf8_pending_reasoning_, true);
            full_reasoning_ += delta.reasoning;
        }
        state_ = State::Content;
        return delta;
    }
    if (id_tool_call_open_ >= 0 && id == id_tool_call_open_) {
        if (!utf8_pending_content_.empty()) {
            delta.content = flush_complete_utf8(utf8_pending_content_, true);
            full_content_ += delta.content;
        }
        state_ = State::ToolCall;
        saw_tool_open_ = true;
        tool_buf_.clear();
        return delta;
    }

    if (tok_.is_special(id)) return delta;
    const std::string piece = tok_.token_piece(id, true);
    if (piece.empty()) return delta;

    // State::Content
    utf8_pending_content_ += piece;
    delta.content = flush_complete_utf8(utf8_pending_content_, false);
    full_content_ += delta.content;
    return delta;
}

QwenOutputParser::Delta QwenOutputParser::finish() {
    Delta delta;
    delta.reasoning = flush_complete_utf8(utf8_pending_reasoning_, true);
    full_reasoning_ += delta.reasoning;
    delta.content = flush_complete_utf8(utf8_pending_content_, true);
    full_content_ += delta.content;
    tool_buf_.clear();
    return delta;
}

ChatOutputParser::ChatOutputParser(const Tokenizer& tokenizer, bool started_in_thinking,
                                  std::vector<ToolDefinition> tools, bool parse_chat, std::string tool_id_prefix)
    : impl_(tokenizer.family() == TokenizerFamily::qwen_bpe
                ? std::variant<Gemma4OutputParser, QwenOutputParser>(
                      std::in_place_type<QwenOutputParser>, tokenizer, started_in_thinking,
                      std::move(tools), parse_chat, std::move(tool_id_prefix))
                : std::variant<Gemma4OutputParser, QwenOutputParser>(
                      std::in_place_type<Gemma4OutputParser>, tokenizer, started_in_thinking)) {}

ChatOutputParser::Delta ChatOutputParser::push(TokenId id) {
    return std::visit([&](auto& p) { return p.push(id); }, impl_);
}

ChatOutputParser::Delta ChatOutputParser::finish() {
    return std::visit([&](auto& p) { return p.finish(); }, impl_);
}

bool ChatOutputParser::in_thinking() const noexcept {
    return std::visit([](const auto& p) { return p.in_thinking(); }, impl_);
}

bool ChatOutputParser::saw_thinking() const noexcept {
    return std::visit([](const auto& p) { return p.saw_thinking(); }, impl_);
}

uint32_t ChatOutputParser::thinking_tokens() const noexcept {
    return std::visit([](const auto& p) { return p.thinking_tokens(); }, impl_);
}

const std::string& ChatOutputParser::full_reasoning() const noexcept {
    return std::visit([](const auto& p) -> const std::string& { return p.full_reasoning(); }, impl_);
}

const std::string& ChatOutputParser::full_content() const noexcept {
    return std::visit([](const auto& p) -> const std::string& { return p.full_content(); }, impl_);
}

const std::vector<ToolCall>& ChatOutputParser::tool_calls() const noexcept {
    return std::visit([](const auto& p) -> const std::vector<ToolCall>& { return p.tool_calls(); }, impl_);
}

} // namespace g4
