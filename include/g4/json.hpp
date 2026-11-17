#pragma once
#include <iomanip>
#include <ostream>
#include <string_view>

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
} // namespace g4
