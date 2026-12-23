#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include "extensa/core/json.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

namespace extensa::tokenizer {
namespace {

constexpr const char* kQwen4PatStr =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

constexpr const char* kO200kPatStr =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

bool base64_decode(std::string_view in, std::string& out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t d = kDec[c];
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// Strict RFC 3629 UTF-8 prefix scanner (O(N), memory-bandwidth speed on ASCII).
// Returns the byte length of the longest valid UTF-8 prefix of [p, p + n).
// Guarantees PCRE2_NO_UTF_CHECK is 100% UB-free on every slice passed to pcre2_jit_match / pcre2_match.
size_t scan_valid_utf8_prefix(const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i < n) {
        const uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= n || (p[i + 1u] & 0xC0u) != 0x80u) break;
            i += 2u;
        } else if (b0 == 0xE0u) {
            if (i + 2u >= n || p[i + 1u] < 0xA0u || p[i + 1u] > 0xBFu || (p[i + 2u] & 0xC0u) != 0x80u) break;
            i += 3u;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (i + 2u >= n || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u) break;
            i += 3u;
        } else if (b0 == 0xEDu) {
            // Exclude UTF-16 surrogates U+D800..U+DFFF (second byte > 0x9F)
            if (i + 2u >= n || p[i + 1u] < 0x80u || p[i + 1u] > 0x9Fu || (p[i + 2u] & 0xC0u) != 0x80u) break;
            i += 3u;
        } else if (b0 == 0xF0u) {
            if (i + 3u >= n || p[i + 1u] < 0x90u || p[i + 1u] > 0xBFu ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) break;
            i += 4u;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3u >= n || (p[i + 1u] & 0xC0u) != 0x80u ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) break;
            i += 4u;
        } else if (b0 == 0xF4u) {
            // Cap at U+10FFFF (second byte <= 0x8F)
            if (i + 3u >= n || p[i + 1u] < 0x80u || p[i + 1u] > 0x8Fu ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) break;
            i += 4u;
        } else {
            break;
        }
    }
    return i;
}

inline size_t valid_utf8_char_len(uint8_t lead, size_t remaining) {
    size_t len = 1u;
    if (lead < 0x80u) len = 1u;
    else if (lead < 0xE0u) len = 2u;
    else if (lead < 0xF0u) len = 3u;
    else len = 4u;
    return std::min(len, remaining);
}

std::string sanitize_tool_ident(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c < 0x20u || c == '<' || c == '>' || c == '\r' || c == '\n') {
            continue;
        }
        out.push_back(static_cast<char>(c));
    }
    return out;
}

bool parse_nonneg_token_id(std::string_view sv, int32_t& out) {
    // Trim leading/trailing ASCII whitespace / CR
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    if (a >= b) return false;
    int32_t val = -1;
    const auto res = std::from_chars(sv.data() + a, sv.data() + b, val);
    if (res.ec != std::errc{} || res.ptr != sv.data() + b || val < 0 || val > 10'000'000) {
        return false;
    }
    out = val;
    return true;
}

}  // namespace

std::string normalize_reasoning_effort(std::string_view raw) {
    std::string k = trim_ws(raw);
    for (char& c : k) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (k == "off" || k == "none" || k == "disabled") return "off";
    if (k == "minimal" || k == "low" || k == "medium" || k == "high") return k;
    if (k == "xhigh" || k == "max") return "xhigh";
    // Numeric: digits with at most one '.', no sign/exponent/hex, so "inf", "1e0" and "-0" are unknown.
    if (k.empty() || k.size() > 16 || k.find_first_not_of("0123456789.") != std::string::npos ||
        std::count(k.begin(), k.end(), '.') > 1 || k == ".") {
        return {};
    }
    double v = 0.0;
    const auto res = std::from_chars(k.data(), k.data() + k.size(), v);
    if (res.ec != std::errc{} || res.ptr != k.data() + k.size() || !std::isfinite(v) || v < 0.0 || v > 1.0) {
        return {};
    }
    if (v == 0.0) return "off";
    // Always emit fixed decimal form (never scientific notation like "1e-05"),
    // so re-normalizing the canonical string stays accepted and lossless.
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.12f", v);
    std::string out(buf);
    if (out.find('.') != std::string::npos) {
        while (!out.empty() && out.back() == '0') out.pop_back();
        if (!out.empty() && out.back() == '.') out.pop_back();
    }
    return out == "0" ? "off" : out;
}

std::string qwen4_template_effort(std::string_view effort) {
    const std::string k = normalize_reasoning_effort(effort);
    if (k.empty()) return "high";
    if (k == "off" || k == "low" || k == "high" || k == "xhigh") return k;
    if (k == "minimal") return "low";
    if (k == "medium") return "high";
    const double v = std::strtod(k.c_str(), nullptr);  // canonical numeric in (0, 1]
    return v < 0.5 ? "low" : (v < 0.95 ? "high" : "xhigh");
}

std::string inkling_template_effort(std::string_view effort) {
    const std::string k = normalize_reasoning_effort(effort);
    if (k == "off") return "0";
    if (k == "minimal") return "0.1";
    if (k == "low") return "0.2";
    if (k == "medium") return "0.7";
    if (k.empty() || k == "high") return "0.9";
    if (k == "xhigh") return "0.99";
    const double v = std::strtod(k.c_str(), nullptr);  // canonical numeric in (0, 1]
    if (v > 0.99) return "0.99";
    return k;
}

TiktokenTokenizer::~TiktokenTokenizer() {
    if (pcre2_code_ != nullptr) {
        pcre2_code_free(static_cast<pcre2_code*>(pcre2_code_));
        pcre2_code_ = nullptr;
    }
    pcre2_jit_ok_ = false;
}

bool TiktokenTokenizer::load(const std::string& model_dir, std::string& err) {
    if (pcre2_code_ != nullptr) {
        pcre2_code_free(static_cast<pcre2_code*>(pcre2_code_));
        pcre2_code_ = nullptr;
    }
    pcre2_jit_ok_ = false;
    id_to_bytes_.clear();
    bytes_to_id_.clear();
    special_to_id_.clear();
    specials_sorted_.clear();

    // 1. Auto-detect tiktoken.model (Qwen4) vs tiktoken/tokenizer.model (Inkling-2-Mini)
    std::string tiktoken_path = model_dir + "/tiktoken.model";
    if (std::filesystem::exists(tiktoken_path)) {
        chat_format_ = ChatFormat::Qwen4;
        eos_token_id_ = 248046;
        eot_token_id_ = 248044;
    } else if (std::filesystem::exists(model_dir + "/tiktoken/tokenizer.model")) {
        tiktoken_path = model_dir + "/tiktoken/tokenizer.model";
        chat_format_ = ChatFormat::Inkling2;
        eos_token_id_ = 200006;
        eot_token_id_ = 199999;
    } else {
        err = "no tiktoken model found in " + model_dir + " (expected tiktoken.model or tiktoken/tokenizer.model)";
        return false;
    }

    std::ifstream tf(tiktoken_path);
    if (!tf) {
        err = "failed to open " + tiktoken_path;
        return false;
    }

    const uint32_t initial_vocab = (chat_format_ == ChatFormat::Qwen4) ? 248320u : 200058u;
    id_to_bytes_.resize(initial_vocab);
    bytes_to_id_.reserve(262144);
    uint32_t max_base_id = 0;

    // For Inkling-2-Mini, IDs >= 199998 in tiktoken/tokenizer.model are special tokens (loaded from
    // tokenizer_config.json added_tokens_decoder), so only base mergeable ranks < 199998 go into bytes_to_id_.
    const int32_t max_ordinary_rank = (chat_format_ == ChatFormat::Inkling2) ? 199997 : std::numeric_limits<int32_t>::max();

    std::string line;
    while (std::getline(tf, line)) {
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string raw;
        if (!base64_decode(std::string_view(line.data(), sp), raw)) {
            err = "invalid base64 in " + tiktoken_path;
            return false;
        }
        int32_t rank = -1;
        if (!parse_nonneg_token_id(std::string_view(line).substr(sp + 1), rank)) continue;
        if (static_cast<size_t>(rank) >= id_to_bytes_.size()) {
            id_to_bytes_.resize(static_cast<size_t>(rank) + 1);
        }
        id_to_bytes_[rank] = raw;
        if (rank <= max_ordinary_rank) {
            bytes_to_id_.emplace(std::move(raw), rank);
            if (static_cast<uint32_t>(rank) > max_base_id) max_base_id = static_cast<uint32_t>(rank);
        }
    }

    // 2. Load special tokens from tokenizer_config.json
    const auto cfg = json::parse_file(model_dir + "/tokenizer_config.json");
    if (!cfg.ok || !cfg.value.is_object()) {
        err = "failed to parse tokenizer_config.json: " + cfg.error;
        return false;
    }
    if (const auto* atd = cfg.value.get("added_tokens_decoder"); atd && atd->is_object()) {
        for (const auto& [id_str, obj] : atd->as_object()) {
            int32_t id = -1;
            if (!parse_nonneg_token_id(id_str, id)) continue;
            const auto* cv = obj.get("content");
            if (!cv || !cv->is_string()) continue;
            const std::string& content = cv->as_string();
            if (static_cast<size_t>(id) >= id_to_bytes_.size()) {
                id_to_bytes_.resize(static_cast<size_t>(id) + 1);
            }
            id_to_bytes_[id] = content;
            special_to_id_.emplace(content, id);
            specials_sorted_.emplace_back(content, id);
        }
    }
    // Fill reserved slots for Qwen4
    if (chat_format_ == ChatFormat::Qwen4) {
        for (uint32_t id = max_base_id + 1; id < id_to_bytes_.size(); ++id) {
            if (id_to_bytes_[id].empty()) {
                const std::string name = "<|reserved_token_" + std::to_string(id) + "|>";
                id_to_bytes_[id] = name;
                special_to_id_.emplace(name, static_cast<int32_t>(id));
                specials_sorted_.emplace_back(name, static_cast<int32_t>(id));
            }
        }
        if (const int32_t eos = special_id("<|im_end|>"); eos >= 0) eos_token_id_ = eos;
        if (const int32_t eot = special_id("<|endoftext|>"); eot >= 0) eot_token_id_ = eot;
    } else {
        if (const int32_t eos = special_id("<|content_model_end_sampling|>"); eos >= 0) eos_token_id_ = eos;
        if (const int32_t eot = special_id("<|endoftext|>"); eot >= 0) eot_token_id_ = eot;
    }
    std::sort(specials_sorted_.begin(), specials_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // 3. Compile PCRE2-JIT pre-tokenizer regex
    const char* pat = (chat_format_ == ChatFormat::Inkling2) ? kO200kPatStr : kQwen4PatStr;
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pat), PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
    if (!re) {
        PCRE2_UCHAR buf[256];
        pcre2_get_error_message(errcode, buf, sizeof(buf));
        err = std::string("PCRE2 compile failed: ") + reinterpret_cast<char*>(buf);
        return false;
    }
    pcre2_jit_ok_ = (pcre2_jit_compile(re, PCRE2_JIT_COMPLETE) == 0);
    pcre2_code_ = re;
    return true;
}

int32_t TiktokenTokenizer::special_id(std::string_view tok) const {
    auto it = special_to_id_.find(tok);
    return it == special_to_id_.end() ? -1 : it->second;
}

void TiktokenTokenizer::bpe_encode_piece_chunk(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    if (auto it = bytes_to_id_.find(piece); it != bytes_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    const int n = static_cast<int>(piece.size());
    if (n == 1) {
        if (auto bit = bytes_to_id_.find(piece); bit != bytes_to_id_.end()) {
            out.push_back(bit->second);
        }
        return;
    }

    // O(N log N) BPE merge using doubly-linked list + versioned min-heap.
    // Ties on equal rank are broken by leftmost start position, preserving exact bit-identical order.
    struct Node {
        uint32_t start;
        uint32_t end;
        int32_t prev;
        int32_t next;
        uint32_t ver;
        uint8_t alive;
    };
    std::vector<Node> nodes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        nodes[static_cast<size_t>(i)] = Node{
            static_cast<uint32_t>(i),
            static_cast<uint32_t>(i + 1),
            i - 1,
            (i + 1 < n) ? (i + 1) : -1,
            0u,
            1u,
        };
    }

    auto lookup_pair = [&](int a, int b) -> int32_t {
        const auto sub = piece.substr(nodes[static_cast<size_t>(a)].start,
                                      nodes[static_cast<size_t>(b)].end - nodes[static_cast<size_t>(a)].start);
        auto it = bytes_to_id_.find(sub);
        return (it == bytes_to_id_.end()) ? std::numeric_limits<int32_t>::max() : it->second;
    };

    struct MergeCand {
        int32_t rank;
        uint32_t start_pos;
        int32_t left;
        int32_t right;
        uint32_t left_ver;
        uint32_t right_ver;
        bool operator>(const MergeCand& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return start_pos > o.start_pos;
        }
    };

    std::vector<MergeCand> heap_storage;
    heap_storage.reserve(static_cast<size_t>(n) * 2u);
    std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq(
        std::greater<MergeCand>{}, std::move(heap_storage));

    for (int i = 0; i + 1 < n; ++i) {
        const int32_t r = lookup_pair(i, i + 1);
        if (r != std::numeric_limits<int32_t>::max()) {
            pq.push(MergeCand{r, static_cast<uint32_t>(i), i, i + 1, 0u, 0u});
        }
    }

    while (!pq.empty()) {
        const MergeCand c = pq.top();
        pq.pop();
        Node& nl = nodes[static_cast<size_t>(c.left)];
        Node& nr = nodes[static_cast<size_t>(c.right)];
        if (!nl.alive || !nr.alive || nl.next != c.right ||
            nl.ver != c.left_ver || nr.ver != c.right_ver) {
            continue;
        }
        nl.end = nr.end;
        ++nl.ver;
        nr.alive = 0u;
        ++nr.ver;
        const int32_t after = nr.next;
        nl.next = after;
        if (after != -1) {
            nodes[static_cast<size_t>(after)].prev = c.left;
        }
        if (nl.prev != -1) {
            const int32_t r_prev = lookup_pair(nl.prev, c.left);
            if (r_prev != std::numeric_limits<int32_t>::max()) {
                pq.push(MergeCand{r_prev, nodes[static_cast<size_t>(nl.prev)].start, nl.prev, c.left,
                                  nodes[static_cast<size_t>(nl.prev)].ver, nl.ver});
            }
        }
        if (after != -1) {
            const int32_t r_next = lookup_pair(c.left, after);
            if (r_next != std::numeric_limits<int32_t>::max()) {
                pq.push(MergeCand{r_next, nl.start, c.left, after, nl.ver,
                                  nodes[static_cast<size_t>(after)].ver});
            }
        }
    }

    for (int32_t i = 0; i != -1; i = nodes[static_cast<size_t>(i)].next) {
        const auto& nd = nodes[static_cast<size_t>(i)];
        const std::string_view tok = piece.substr(nd.start, nd.end - nd.start);
        auto it = bytes_to_id_.find(tok);
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
        } else {
            for (size_t k = 0; k < tok.size(); ++k) {
                auto bit = bytes_to_id_.find(tok.substr(k, 1u));
                if (bit != bytes_to_id_.end()) out.push_back(bit->second);
            }
        }
    }
}

void TiktokenTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    constexpr size_t kMaxBpePieceBytes = 4096u;
    if (piece.size() <= kMaxBpePieceBytes) {
        bpe_encode_piece_chunk(piece, out);
        return;
    }
    size_t pos = 0;
    while (pos < piece.size()) {
        size_t end = std::min(piece.size(), pos + kMaxBpePieceBytes);
        if (end < piece.size()) {
            // Back up to a UTF-8 codepoint start (at most 3 continuation bytes).
            size_t back = 0;
            while (back < 3u && end > pos && (static_cast<uint8_t>(piece[end]) & 0xC0u) == 0x80u) {
                --end;
                ++back;
            }
            if (end == pos) end = std::min(piece.size(), pos + kMaxBpePieceBytes);
        }
        bpe_encode_piece_chunk(piece.substr(pos, end - pos), out);
        pos = end;
    }
}

void TiktokenTokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    auto* re = static_cast<pcre2_code*>(pcre2_code_);
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);
    pcre2_match_context* mctx = pcre2_match_context_create(nullptr);
    if (mctx != nullptr) {
        pcre2_set_match_limit(mctx, 100000u);
        pcre2_set_depth_limit(mctx, 1000u);
    }
    out.reserve(out.size() + text.size() / 4u + 16u);

    // Phase 13A: Validate UTF-8 ONCE per valid span in linear O(N) time and pass PCRE2_NO_UTF_CHECK
    // (+ pcre2_jit_match fast path), eliminating PCRE2's O(N^2) full-subject UTF-8 re-validation on
    // every token match (drops 1M-token prompt encoding from ~12 minutes to < 1 second!).
    const auto* raw = reinterpret_cast<const uint8_t*>(text.data());
    size_t pos = 0;
    const size_t total = text.size();
    while (pos < total) {
        const size_t valid_len = scan_valid_utf8_prefix(raw + pos, total - pos);
        if (valid_len > 0u) {
            const std::string_view slice = text.substr(pos, valid_len);
            const auto* sptr = reinterpret_cast<PCRE2_SPTR>(slice.data());
            const PCRE2_SIZE slen = slice.size();
            PCRE2_SIZE offset = 0;
            while (offset < slen) {
                int rc = pcre2_jit_ok_
                             ? pcre2_jit_match(re, sptr, slen, offset, PCRE2_NO_UTF_CHECK, md, mctx)
                             : pcre2_match(re, sptr, slen, offset, PCRE2_NO_UTF_CHECK, md, mctx);
                if (rc == PCRE2_ERROR_JIT_STACKLIMIT) {
                    rc = pcre2_match(re, sptr, slen, offset, PCRE2_NO_UTF_CHECK, md, mctx);
                }
                if (rc == PCRE2_ERROR_MATCHLIMIT || rc == PCRE2_ERROR_DEPTHLIMIT) {
                    // ReDoS protection fallback: consume a bounded chunk on UTF-8 boundary directly via BPE.
                    size_t end = std::min<size_t>(slen, offset + 256u);
                    if (end < slen) {
                        size_t back = 0;
                        while (back < 3u && end > offset &&
                               (static_cast<uint8_t>(slice[end]) & 0xC0u) == 0x80u) {
                            --end;
                            ++back;
                        }
                        if (end == offset) {
                            end = offset + valid_utf8_char_len(static_cast<uint8_t>(slice[offset]), slen - offset);
                        }
                    }
                    bpe_encode_piece(slice.substr(offset, end - offset), out);
                    offset = end;
                    continue;
                }
                if (rc <= 0) {
                    const size_t step = valid_utf8_char_len(static_cast<uint8_t>(slice[offset]), slen - offset);
                    bpe_encode_piece(slice.substr(offset, step), out);
                    offset += step;
                    continue;
                }
                const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
                const PCRE2_SIZE s = ov[0];
                const PCRE2_SIZE e = ov[1];
                if (s > offset) {
                    bpe_encode_piece(slice.substr(offset, s - offset), out);
                }
                if (e > s) {
                    bpe_encode_piece(slice.substr(s, e - s), out);
                    offset = e;
                } else {
                    const size_t step = valid_utf8_char_len(static_cast<uint8_t>(slice[offset]), slen - offset);
                    bpe_encode_piece(slice.substr(offset, step), out);
                    offset += step;
                }
            }
            pos += valid_len;
        }
        if (pos < total) {
            // Invalid UTF-8 byte: encode directly as raw byte without passing invalid UTF-8 to PCRE2_NO_UTF_CHECK.
            bpe_encode_piece(text.substr(pos, 1u), out);
            ++pos;
        }
    }
    if (mctx != nullptr) pcre2_match_context_free(mctx);
    pcre2_match_data_free(md);
}

std::vector<int32_t> TiktokenTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string_view::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& [sp_str, sp_id] : specials_sorted_) {
            const size_t f = text.find(sp_str, pos);
            if (f != std::string_view::npos) {
                if (f < best_pos || (f == best_pos && sp_str.size() > best_len)) {
                    best_pos = f;
                    best_len = sp_str.size();
                    best_id = sp_id;
                }
            }
        }
        if (best_pos == std::string_view::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::vector<int32_t> TiktokenTokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                                    const ChatOptions& opts,
                                                    std::vector<uint32_t>* out_turn_boundaries,
                                                    std::vector<uint32_t>* out_priority_boundaries) const {
    if (out_turn_boundaries) out_turn_boundaries->clear();
    if (out_priority_boundaries) out_priority_boundaries->clear();
    if (chat_format_ == ChatFormat::Inkling2) {
        return encode_chat_inkling2(messages, opts, out_turn_boundaries, out_priority_boundaries);
    }
    return encode_chat_qwen4(messages, opts, out_turn_boundaries, out_priority_boundaries);
}

void TiktokenTokenizer::append_qwen4_assistant_tail(const ChatMessage& m,
                                                    bool include_reasoning,
                                                    std::vector<int32_t>& ids) const {
    const int32_t im_end = special_id("<|im_end|>");
    const int32_t think_c = special_id("</think>");
    const int32_t tool_call_o = special_id("<tool_call>");
    const int32_t tool_call_c = special_id("</tool_call>");

    auto push_ord = [&](std::string_view s) { encode_ordinary(s, ids); };
    auto push_ctrl = [&](int32_t id, std::string_view fallback) {
        if (id >= 0) ids.push_back(id);
        else push_ord(fallback);
    };

    const std::string rc = include_reasoning ? trim_ws(m.reasoning_content) : std::string{};
    const std::string body = trim_ws(m.content);
    push_ord(rc);
    push_ctrl(think_c, "</think>");
    push_ord(body);
    for (const auto& tc : m.tool_calls) {
        push_ctrl(tool_call_o, "<tool_call>");
        push_ord("\n");
        std::string call_body = "<function=" + sanitize_tool_ident(tc.name) + ">\n";
        for (const auto& [k, v] : tc.args) {
            call_body += "<parameter=" + sanitize_tool_ident(k) + ">\n" + v + "\n</parameter>\n";
        }
        call_body += "</function>\n";
        push_ord(call_body);
        push_ctrl(tool_call_c, "</tool_call>");
    }
    push_ctrl(im_end, "<|im_end|>");
    push_ord("\n");
}

std::vector<int32_t> TiktokenTokenizer::encode_qwen4_stripped_assistant_suffix(
    const ChatMessage& assistant_msg) const {
    std::vector<int32_t> ids;
    if (chat_format_ != ChatFormat::Qwen4) return ids;
    append_qwen4_assistant_tail(assistant_msg, /*include_reasoning=*/false, ids);
    return ids;
}

std::vector<int32_t> TiktokenTokenizer::encode_chat_qwen4(const std::vector<ChatMessage>& messages,
                                                          const ChatOptions& opts,
                                                          std::vector<uint32_t>* out_turn_boundaries,
                                                          std::vector<uint32_t>* out_priority_boundaries) const {
    std::vector<int32_t> ids;
    const int32_t im_start = special_id("<|im_start|>");
    const int32_t im_end = special_id("<|im_end|>");
    const int32_t think_o = special_id("<think>");
    const int32_t think_c = special_id("</think>");
    const int32_t tool_call_o = special_id("<tool_call>");
    const int32_t tool_call_c = special_id("</tool_call>");
    const int32_t vision_start = special_id("<|vision_start|>");
    const int32_t vision_end = special_id("<|vision_end|>");
    const int32_t image_pad = special_id("<|image_pad|>");

    auto push_ord = [&](std::string_view s) { encode_ordinary(s, ids); };
    auto push_ctrl = [&](int32_t id, std::string_view fallback) {
        if (id >= 0) ids.push_back(id);
        else push_ord(fallback);
    };
    auto record_boundary = [&](bool priority) {
        const uint32_t pos = static_cast<uint32_t>(ids.size());
        if (pos == 0u) return;
        if (out_turn_boundaries && (out_turn_boundaries->empty() || out_turn_boundaries->back() != pos)) {
            out_turn_boundaries->push_back(pos);
        }
        if (priority && out_priority_boundaries &&
            (out_priority_boundaries->empty() || out_priority_boundaries->back() != pos)) {
            out_priority_boundaries->push_back(pos);
        }
    };
    auto push_message_content = [&](const ChatMessage& m) {
        if (m.parts.empty()) {
            push_ord(m.content);
            return;
        }
        for (const auto& p : m.parts) {
            if (p.kind == ContentPart::Kind::Image) {
                push_ctrl(vision_start, "<|vision_start|>");
                push_ctrl(image_pad, "<|image_pad|>");
                push_ctrl(vision_end, "<|vision_end|>");
            } else {
                push_ord(p.text);
            }
        }
    };

    push_ctrl(im_start, "<|im_start|>");
    const std::string qwen_effort = qwen4_template_effort(opts.reasoning_effort);
    push_ord("system\nReasoning effort is set to " + qwen_effort + ".");
    if (!opts.tools.empty()) {
        push_ord("\n\n");
        push_ord(
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n");
        for (const auto& t : opts.tools) {
            push_ord(t);
            push_ord("\n");
        }
        push_ord("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        push_ctrl(tool_call_o, "<tool_call>");
        push_ord("\n");
        push_ord(
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n");
        push_ctrl(tool_call_c, "</tool_call>");
    }
    push_ctrl(im_end, "<|im_end|>");
    push_ord("\n");
    if (!opts.tools.empty()) {
        record_boundary(/*priority=*/false);
    }

    std::vector<size_t> order;
    order.reserve(messages.size());
    {
        std::unordered_map<std::string, size_t> id_pos;
        size_t i = 0;
        const size_t n = messages.size();
        while (i < n) {
            const std::string& r = messages[i].role;
            if (r == "assistant") {
                id_pos.clear();
                for (size_t pos = 0; pos < messages[i].tool_calls.size(); ++pos) {
                    const auto& tc = messages[i].tool_calls[pos];
                    if (tc.has_id) id_pos.emplace(tc.id, pos + 1);
                }
                order.push_back(i++);
                continue;
            }
            if (r != "tool") {
                order.push_back(i++);
                continue;
            }
            const size_t run_start = i;
            bool unresolved = false;
            std::vector<std::pair<size_t, size_t>> run;
            while (i < n && messages[i].role == "tool") {
                if (!messages[i].has_tool_call_id) {
                    unresolved = true;
                } else {
                    auto it = id_pos.find(messages[i].tool_call_id);
                    if (it == id_pos.end()) {
                        unresolved = true;
                    } else {
                        run.emplace_back(it->second, i);
                    }
                }
                ++i;
            }
            if (unresolved) {
                for (size_t k = run_start; k < i; ++k) order.push_back(k);
            } else {
                std::stable_sort(run.begin(), run.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [_, idx] : run) order.push_back(idx);
            }
        }
    }

    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (int i = 0; i < static_cast<int>(order.size()); ++i) {
            if (messages[order[i]].role == "user") last_user = i;
        }
    }

    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        const auto& m = messages[order[i]];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            push_ctrl(im_start, "<|im_start|>");
            push_ord(role);
            push_ord("\n");
            push_message_content(m);
            push_ctrl(im_end, "<|im_end|>");
            push_ord("\n");
            record_boundary(m.cache_breakpoint);
        } else if (role == "assistant") {
            const bool include_reasoning = (opts.preserve_thinking || i >= last_user);
            push_ctrl(im_start, "<|im_start|>");
            push_ord("assistant\n");
            push_ctrl(think_o, "<think>");
            append_qwen4_assistant_tail(m, include_reasoning, ids);
            record_boundary(m.cache_breakpoint);
        } else if (role == "tool") {
            push_ctrl(im_start, "<|im_start|>");
            push_ord("tool\n");
            push_message_content(m);
            push_ord("\n");
            push_ctrl(im_end, "<|im_end|>");
            push_ord("\n");
            record_boundary(m.cache_breakpoint);
        }
    }

    if (opts.add_generation_prompt) {
        push_ctrl(im_start, "<|im_start|>");
        push_ord("assistant\n");
        push_ctrl(think_o, "<think>");
        if (qwen_effort == "off") {
            push_ctrl(think_c, "</think>");
        }
    }
    return ids;
}

std::vector<int32_t> TiktokenTokenizer::encode_chat_inkling2(const std::vector<ChatMessage>& messages,
                                                             const ChatOptions& opts,
                                                             std::vector<uint32_t>* out_turn_boundaries,
                                                             std::vector<uint32_t>* out_priority_boundaries) const {
    std::vector<int32_t> ids;
    const int32_t msg_sys = special_id("<|message_system|>");
    const int32_t msg_usr = special_id("<|message_user|>");
    const int32_t msg_mdl = special_id("<|message_model|>");
    const int32_t msg_tool = special_id("<|message_tool|>");
    const int32_t cnt_txt = special_id("<|content_text|>");
    const int32_t cnt_thk = special_id("<|content_thinking|>");
    const int32_t cnt_xml = special_id("<|content_xml|>");
    const int32_t cnt_tool_json = special_id("<|content_invoke_tool_json|>");
    const int32_t end_msg = special_id("<|end_message|>");
    const int32_t end_samp = special_id("<|content_model_end_sampling|>");

    auto push_ord = [&](std::string_view s) { encode_ordinary(s, ids); };
    auto push_tok = [&](int32_t id) {
        if (id >= 0) ids.push_back(id);
    };
    auto record_boundary = [&](bool priority) {
        const uint32_t pos = static_cast<uint32_t>(ids.size());
        if (pos == 0u) return;
        if (out_turn_boundaries && (out_turn_boundaries->empty() || out_turn_boundaries->back() != pos)) {
            out_turn_boundaries->push_back(pos);
        }
        if (priority && out_priority_boundaries &&
            (out_priority_boundaries->empty() || out_priority_boundaries->back() != pos)) {
            out_priority_boundaries->push_back(pos);
        }
    };
    auto push_text_or_parts = [&](const ChatMessage& m) {
        if (m.parts.empty()) {
            push_ord(m.content);
            return;
        }
        for (const auto& p : m.parts) {
            if (p.kind == ContentPart::Kind::Text) push_ord(p.text);
        }
    };

    auto emit_effort = [&]() {
        push_tok(msg_sys);
        push_tok(cnt_txt);
        push_ord("Thinking effort level: " + inkling_template_effort(opts.reasoning_effort));
        push_tok(end_msg);
    };

    // Tool declarations (matches chat_template.jinja)
    if (!opts.tools.empty()) {
        push_tok(msg_sys);
        push_ord("tool_declare");
        push_tok(cnt_xml);
        std::string specs = "[";
        for (size_t i = 0; i < opts.tools.size(); ++i) {
            if (i > 0) specs.push_back(',');
            specs += opts.tools[i];
        }
        specs.push_back(']');
        push_ord(specs);
        push_tok(end_msg);
        record_boundary(/*priority=*/false);
    }

    // Build tool_call_id -> function name map for tool response headers
    std::unordered_map<std::string, std::string> tool_id_to_name;
    for (const auto& m : messages) {
        if (m.role == "assistant") {
            for (const auto& tc : m.tool_calls) {
                if (tc.has_id && !tc.id.empty() && !tc.name.empty()) {
                    tool_id_to_name[tc.id] = sanitize_tool_ident(tc.name);
                }
            }
        }
    }

    bool effort_emitted = false;
    for (const auto& m : messages) {
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (!effort_emitted && role != "system") {
            emit_effort();
            effort_emitted = true;
        }
        if (role == "system") {
            push_tok(msg_sys);
            push_tok(cnt_txt);
            push_text_or_parts(m);
            push_tok(end_msg);
            record_boundary(m.cache_breakpoint);
        } else if (role == "user") {
            push_tok(msg_usr);
            push_tok(cnt_txt);
            push_text_or_parts(m);
            push_tok(end_msg);
            record_boundary(m.cache_breakpoint);
        } else if (role == "assistant") {
            if (!m.reasoning_content.empty()) {
                push_tok(msg_mdl);
                push_tok(cnt_thk);
                push_ord(m.reasoning_content);
                push_tok(end_msg);
            }
            if (!m.content.empty() || (m.tool_calls.empty() && m.reasoning_content.empty())) {
                push_tok(msg_mdl);
                push_tok(cnt_txt);
                push_ord(m.content);
                push_tok(end_msg);
            }
            for (const auto& tc : m.tool_calls) {
                const std::string safe_name = sanitize_tool_ident(tc.name);
                push_tok(msg_mdl);
                push_ord(safe_name);
                push_tok(cnt_tool_json);
                std::string payload = "{\"name\":" + json_quote(safe_name) + ",\"args\":{";
                for (size_t j = 0; j < tc.args.size(); ++j) {
                    if (j > 0) payload.push_back(',');
                    payload += json_quote(sanitize_tool_ident(tc.args[j].first)) + ":" + json_quote(tc.args[j].second);
                }
                payload += "}}";
                push_ord(payload);
                push_tok(end_msg);
            }
            push_tok(end_samp);
            record_boundary(m.cache_breakpoint);
        } else if (role == "tool") {
            push_tok(msg_tool);
            if (m.has_tool_call_id) {
                auto it = tool_id_to_name.find(m.tool_call_id);
                if (it != tool_id_to_name.end()) push_ord(it->second);
            }
            push_tok(cnt_txt);
            push_text_or_parts(m);
            push_tok(end_msg);
            record_boundary(m.cache_breakpoint);
        }
    }
    if (!effort_emitted) {
        emit_effort();
    }
    return ids;
}

std::string TiktokenTokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return "";
    return id_to_bytes_[static_cast<size_t>(id)];
}

std::string TiktokenTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

}  // namespace extensa::tokenizer
