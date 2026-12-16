#include "extensa/core/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace extensa::json {
namespace {

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    bool parse_root(Value& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing bytes after JSON root at offset " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 128;
    static constexpr size_t kMaxJsonNodes = 2000000;

    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(Value& out, std::string& err, int depth) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        if (++node_count_ > kMaxJsonNodes) {
            err = "JSON total node count exceeded limit";
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "unexpected end of JSON";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, err, depth + 1);
        if (c == '[') return parse_array(out, err, depth + 1);
        if (c == '"') {
            std::string str;
            if (!parse_string(str, err)) return false;
            out.data = std::move(str);
            return true;
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.data = true;
            return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.data = false;
            return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.data = nullptr;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        err = std::string("unexpected char '") + c + "' at offset " + std::to_string(pos_);
        return false;
    }

    bool parse_object(Value& out, std::string& err, int depth) {
        ++pos_;  // '{'
        Object obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            out.data = std::move(obj);
            return true;
        }
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') {
                err = "expected object key string at offset " + std::to_string(pos_);
                return false;
            }
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "expected ':' after key at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
            Value val;
            if (!parse_value(val, err, depth)) return false;
            obj.insert_or_assign(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated JSON object";
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                out.data = std::move(obj);
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or '}' in object at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }

    bool parse_array(Value& out, std::string& err, int depth) {
        ++pos_;  // '['
        Array arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            out.data = std::move(arr);
            return true;
        }
        while (true) {
            Value elem;
            if (!parse_value(elem, err, depth)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated JSON array";
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                out.data = std::move(arr);
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or ']' in array at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        ++pos_;  // '"'
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char uc = static_cast<unsigned char>(s_[pos_++]);
            if (uc == '"') return true;
            if (uc < 0x20u) {
                err = "unescaped control character in JSON string at offset " + std::to_string(pos_ - 1);
                return false;
            }
            if (uc != '\\') {
                if (uc < 0x80u) {
                    out.push_back(static_cast<char>(uc));
                } else {
                    // Validate raw UTF-8 multibyte sequence; replace invalid bytes with U+FFFD.
                    size_t seq_len = 0;
                    uint32_t cp = 0;
                    uint32_t min_cp = 0;
                    if ((uc & 0xE0u) == 0xC0u) {
                        seq_len = 2; cp = uc & 0x1Fu; min_cp = 0x80u;
                    } else if ((uc & 0xF0u) == 0xE0u) {
                        seq_len = 3; cp = uc & 0x0Fu; min_cp = 0x800u;
                    } else if ((uc & 0xF8u) == 0xF0u) {
                        seq_len = 4; cp = uc & 0x07u; min_cp = 0x10000u;
                    }
                    bool valid = (seq_len >= 2u && pos_ + (seq_len - 1u) <= s_.size());
                    if (valid) {
                        for (size_t k = 0; k < seq_len - 1u; ++k) {
                            const unsigned char cb = static_cast<unsigned char>(s_[pos_ + k]);
                            if ((cb & 0xC0u) != 0x80u) {
                                valid = false;
                                break;
                            }
                            cp = (cp << 6) | (cb & 0x3Fu);
                        }
                        if (valid && (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))) {
                            valid = false;
                        }
                    }
                    if (valid) {
                        out.push_back(static_cast<char>(uc));
                        for (size_t k = 0; k < seq_len - 1u; ++k) {
                            out.push_back(s_[pos_++]);
                        }
                    } else {
                        append_utf8(out, 0xFFFDu);
                    }
                }
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "unterminated string escape";
                return false;
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) {
                        err = "invalid \\u escape at offset " + std::to_string(pos_);
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        bool paired = false;
                        if (pos_ + 6u <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            const size_t saved = pos_;
                            pos_ += 2;
                            uint32_t low = 0;
                            if (parse_hex4(low) && low >= 0xDC00u && low <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                                paired = true;
                            } else {
                                pos_ = saved;
                            }
                        }
                        if (!paired) {
                            cp = 0xFFFDu;  // Replace lone high surrogate with U+FFFD
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;  // Replace lone low surrogate with U+FFFD
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = std::string("unknown escape \\") + esc;
                    return false;
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(Value& out, std::string& err) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            err = "invalid JSON number at offset " + std::to_string(start);
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                err = "leading zeros not allowed in JSON number at offset " + std::to_string(start);
                return false;
            }
        } else {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "expected digit after decimal point in JSON number at offset " + std::to_string(start);
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "expected digit in exponent of JSON number at offset " + std::to_string(start);
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        const std::string_view tok = s_.substr(start, pos_ - start);
        if (!is_float) {
            int64_t v = 0;
            const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), v);
            if (res.ec == std::errc{} && res.ptr == tok.data() + tok.size()) {
                out.data = v;
                return true;
            }
        }
        std::string tmp(tok);
        char* endp = nullptr;
        const double d = std::strtod(tmp.c_str(), &endp);
        if (endp != tmp.c_str() + tmp.size() || !std::isfinite(d)) {
            err = "invalid JSON number: " + tmp;
            return false;
        }
        out.data = d;
        return true;
    }

    std::string_view s_;
    size_t pos_{0};
    size_t node_count_{0};
};

}  // namespace

ParseResult parse(std::string_view input) {
    ParseResult r;
    Parser p(input);
    r.ok = p.parse_root(r.value, r.error);
    return r;
}

ParseResult parse_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return {false, {}, "failed to open file: " + path};
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse(ss.str());
}

}  // namespace extensa::json
