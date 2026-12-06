#include "g4/json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace g4 {
namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0x10ffff) {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.append("\xef\xbf\xbd");
    }
}

struct Parser {
    std::string_view s;
    size_t pos = 0;
    bool preserve_order = false;

    void skip_ws() {
        while (pos < s.size()) {
            const char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }
    [[noreturn]] void error(const std::string& msg) const {
        throw std::runtime_error("JSON parse error at offset " + std::to_string(pos) + ": " + msg);
    }
    uint32_t parse_hex4() {
        if (pos + 4 > s.size()) error("truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else error("invalid hex digit in unicode escape");
        }
        return v;
    }
    std::string parse_string() {
        if (pos >= s.size() || s[pos] != '"') error("expected '\"'");
        ++pos;
        std::string out;
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) error("unescaped control char in string");
            if (c != '\\') { out.push_back(c); continue; }
            if (pos >= s.size()) error("unterminated escape sequence");
            const char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        if (pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xdc00 && lo <= 0xdfff) {
                                cp = 0x10000u + (((cp - 0xd800u) << 10) | (lo - 0xdc00u));
                            } else {
                                append_utf8(out, 0xfffd);
                                cp = lo;
                            }
                        } else {
                            cp = 0xfffd;
                        }
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        cp = 0xfffd;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: error("invalid escape character");
            }
        }
        error("unterminated string");
    }
    JsonValue parse_number() {
        const size_t start = pos;
        bool is_float = false;
        if (pos < s.size() && s[pos] == '-') ++pos;
        if (pos >= s.size()) error("expected digit");
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            error("invalid number");
        }
        if (pos < s.size() && s[pos] == '.') {
            is_float = true;
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') error("expected fraction digit");
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') error("expected exponent digit");
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        const std::string token(s.substr(start, pos - start));
        if (!is_float) {
            char* end = nullptr;
            errno = 0;
            const long long v = std::strtoll(token.c_str(), &end, 10);
            if (errno == 0 && end == token.c_str() + token.size()) {
                return JsonValue(static_cast<int64_t>(v));
            }
        }
        char* end = nullptr;
        const double d = std::strtod(token.c_str(), &end);
        if (!end || end != token.c_str() + token.size() || !std::isfinite(d)) {
            error("invalid numeric literal");
        }
        return JsonValue(d);
    }
    JsonValue parse_value(int depth) {
        if (depth > 128) error("maximum JSON nesting depth exceeded");
        skip_ws();
        if (pos >= s.size()) error("unexpected end of input");
        const char c = s[pos];
        if (c == '"') return JsonValue(parse_string());
        if (c == '{') {
            ++pos;
            JsonValue::Object obj;
            std::vector<std::string> keys;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return JsonValue(std::move(obj)); }
            while (true) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') error("expected ':'");
                ++pos;
                if (preserve_order && !obj.contains(key)) keys.push_back(key);
                obj[std::move(key)] = parse_value(depth + 1);
                skip_ws();
                if (pos >= s.size()) error("unterminated object");
                if (s[pos] == '}') {
                    ++pos;
                    JsonValue value(std::move(obj));
                    value.object_key_order = std::move(keys);
                    return value;
                }
                if (s[pos] != ',') error("expected ',' or '}'");
                ++pos;
            }
        }
        if (c == '[') {
            ++pos;
            JsonValue::Array arr;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return JsonValue(std::move(arr)); }
            while (true) {
                arr.push_back(parse_value(depth + 1));
                skip_ws();
                if (pos >= s.size()) error("unterminated array");
                if (s[pos] == ']') { ++pos; return JsonValue(std::move(arr)); }
                if (s[pos] != ',') error("expected ',' or ']'");
                ++pos;
            }
        }
        if (c == 't' && s.substr(pos, 4) == "true") { pos += 4; return JsonValue(true); }
        if (c == 'f' && s.substr(pos, 5) == "false") { pos += 5; return JsonValue(false); }
        if (c == 'n' && s.substr(pos, 4) == "null") { pos += 4; return JsonValue(nullptr); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        error(std::string("unexpected character '") + c + "'");
    }
};

void dump_into(const JsonValue& val, std::string& out, bool preserve_order) {
    if (val.is_null()) {
        out.append("null");
    } else if (val.is_bool()) {
        out.append(val.as_bool() ? "true" : "false");
    } else if (val.is_int()) {
        out.append(std::to_string(val.as_int()));
    } else if (val.is_double()) {
        const double d = val.as_double();
        if (!std::isfinite(d)) { out.append("null"); return; }
        char buf[64];
        if (preserve_order) {
            const auto [end, error] = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::general);
            if (error == std::errc{}) {
                const std::string_view number(buf, end - buf);
                out.append(number);
                if (number.find_first_of(".eE") == number.npos) out.append(".0");
                return;
            }
        }
        std::snprintf(buf, sizeof(buf), "%.17g", d);
        out.append(buf);
    } else if (val.is_string()) {
        out.append(escape_json_string(val.as_string()));
    } else if (val.is_array()) {
        out.push_back('[');
        const auto& a = val.as_array();
        for (size_t i = 0; i < a.size(); ++i) {
            if (i) out.append(preserve_order ? ", " : ",");
            dump_into(a[i], out, preserve_order);
        }
        out.push_back(']');
    } else if (val.is_object()) {
        out.push_back('{');
        bool first = true;
        const auto append_field = [&](const std::string& k, const JsonValue& v) {
            if (!first) out.append(preserve_order ? ", " : ",");
            first = false;
            out.append(escape_json_string(k));
            out.append(preserve_order ? ": " : ":");
            dump_into(v, out, preserve_order);
        };
        size_t ordered_fields = 0;
        if (preserve_order) {
            for (const auto& k : val.object_key_order) {
                if (const auto* v = val.find(k)) {
                    append_field(k, *v);
                    ++ordered_fields;
                }
            }
        }
        if (ordered_fields != val.as_object().size()) {
            for (const auto& [k, v] : val.as_object()) {
                if (!preserve_order || std::find(val.object_key_order.begin(), val.object_key_order.end(), k) ==
                    val.object_key_order.end()) append_field(k, v);
            }
        }
        out.push_back('}');
    }
}

} // namespace

std::string escape_json_string(std::string_view s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20) {
                    out.append("\\u00");
                    out.push_back(hex[c >> 4]);
                    out.push_back(hex[c & 15]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

JsonValue parse_json(std::string_view input, bool preserve_order) {
    Parser p{input, 0, preserve_order};
    JsonValue val = p.parse_value(0);
    p.skip_ws();
    if (p.pos != input.size()) p.error("trailing characters after JSON value");
    return val;
}

std::string dump_json(const JsonValue& val, bool preserve_order) {
    std::string out;
    dump_into(val, out, preserve_order);
    return out;
}

} // namespace g4
