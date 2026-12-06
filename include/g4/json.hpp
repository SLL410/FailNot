#pragma once

#include <cstdint>
#include <map>
#include <ostream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace g4 {

inline void json_string(std::ostream& out, std::string_view s) {
    out << '"';
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 0x20) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else out << c;
    }
    out << '"';
}

struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>; // Sorted keys (matches Gemma 4 dictsort).
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    Variant v = nullptr;
    std::vector<std::string> object_key_order;

    JsonValue() = default;
    JsonValue(std::nullptr_t) : v(nullptr) {}
    JsonValue(bool b) : v(b) {}
    JsonValue(int i) : v(int64_t(i)) {}
    JsonValue(int64_t i) : v(i) {}
    JsonValue(uint32_t i) : v(int64_t(i)) {}
    JsonValue(uint64_t i) : v(int64_t(i)) {}
    JsonValue(double d) : v(d) {}
    JsonValue(const char* s) : v(std::string(s)) {}
    JsonValue(std::string s) : v(std::move(s)) {}
    JsonValue(std::string_view s) : v(std::string(s)) {}
    JsonValue(Array a) : v(std::move(a)) {}
    JsonValue(Object o) : v(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_int() const { return std::holds_alternative<int64_t>(v); }
    bool is_double() const { return std::holds_alternative<double>(v); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<Array>(v); }
    bool is_object() const { return std::holds_alternative<Object>(v); }

    bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(v) : def; }
    int64_t as_int(int64_t def = 0) const {
        if (is_int()) return std::get<int64_t>(v);
        if (is_double()) {
            const double n = std::get<double>(v);
            if (n >= -0x1p63 && n < 0x1p63) return static_cast<int64_t>(n);
        }
        return def;
    }
    double as_double(double def = 0.0) const {
        if (is_double()) return std::get<double>(v);
        if (is_int()) return static_cast<double>(std::get<int64_t>(v));
        return def;
    }
    const std::string& as_string() const { return std::get<std::string>(v); }
    const Array& as_array() const { return std::get<Array>(v); }
    const Object& as_object() const { return std::get<Object>(v); }
    Array& as_array() { return std::get<Array>(v); }
    Object& as_object() { return std::get<Object>(v); }

    const JsonValue* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& o = std::get<Object>(v);
        auto it = o.find(key);
        return it == o.end() ? nullptr : &it->second;
    }
    std::string string_or(const std::string& key, std::string def = "") const {
        const auto* p = find(key);
        return (p && p->is_string()) ? p->as_string() : std::move(def);
    }
};

JsonValue parse_json(std::string_view input, bool preserve_order = false);
std::string dump_json(const JsonValue& val, bool preserve_order = false);
std::string escape_json_string(std::string_view s);

} // namespace g4
