#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::tokenizer {

struct ToolCall {
    std::string name;
    // (key, value text) in call order; strings are unquoted, other values are JSON text.
    std::vector<std::pair<std::string, std::string>> args;
    std::string id{};       // optional call ID for matching tool responses
    bool has_id{false};
};

struct ContentPart {
    enum class Kind : uint8_t { Text = 0, Image = 1 };
    Kind kind{Kind::Text};
    std::string text;
};

struct ChatMessage {
    std::string role;               // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;  // optional assistant thinking
    std::vector<ToolCall> tool_calls{};  // assistant turns only
    std::string tool_call_id{};     // tool turns only: matches assistant tool_calls[].id
    bool has_tool_call_id{false};
    std::vector<ContentPart> parts{};    // optional ordered multimodal parts (overrides `content` when non-empty)
    bool cache_breakpoint{false};   // optional Anthropic cache_control breakpoint hint
};

// The one reasoning-effort table shared by the CLI and both HTTP protocols. Returns the canonical level
// ("off", "minimal", "low", "medium", "high", "xhigh"; case-insensitive, surrounding whitespace ignored,
// aliases none|disabled -> off and max -> xhigh) or a numeric effort in [0, 1] (printed with %.6g;
// 0 -> "off"). Returns "" for an unknown value so callers can reject or fall back.
// Model-specific collapsing happens only where a chat template is emitted (see the helper below).
std::string normalize_reasoning_effort(std::string_view raw);

// Qwen4's template knows four levels: off, low (minimal, numeric < 0.5), high (medium, numeric < 0.95)
// and xhigh. Unknown values render as "high", the ChatOptions default.
std::string qwen4_template_effort(std::string_view effort);

struct ChatOptions {
    // Any spelling normalize_reasoning_effort accepts; the template collapses it to Qwen4's levels.
    std::string reasoning_effort{"high"};
    bool add_generation_prompt{true};
    bool preserve_thinking{true};
    // One JSON object per tool, as {"type": "function", "function": {...}} with Python json.dumps spacing.
    std::vector<std::string> tools;
};

// Native C++20 tiktoken BPE tokenizer with PCRE2-JIT Unicode pre-tokenization.
// Auto-detects the Qwen4 (`tiktoken.model`) checkpoint and renders its exact anti-injection chat protocol.
class TiktokenTokenizer {
public:
    TiktokenTokenizer() = default;
    ~TiktokenTokenizer();

    TiktokenTokenizer(const TiktokenTokenizer&) = delete;
    TiktokenTokenizer& operator=(const TiktokenTokenizer&) = delete;

    bool load(const std::string& model_dir, std::string& err);

    // Encode raw text. When allow_special=false (user/assistant data), special token
    // substrings are tokenized as ordinary bytes (anti-injection!).
    std::vector<int32_t> encode(std::string_view text, bool allow_special = false) const;

    // Exact Qwen4 chat framing.
    // If `out_turn_boundaries` is non-null, appends token offsets after system/tools and each turn in a single O(T) pass.
    // If `out_priority_boundaries` is non-null, appends token offsets for explicit cache_control breakpoints.
    std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                     const ChatOptions& opts = {},
                                     std::vector<uint32_t>* out_turn_boundaries = nullptr,
                                     std::vector<uint32_t>* out_priority_boundaries = nullptr) const;

    // Qwen4-only: encode the post-<think> stripped assistant tail matching encode_chat() Turn-2 format:
    // `</think>` + trimmed content + serialized tool_calls + `<|im_end|>\n`.
    // Concatenating Turn-1's generation prompt (ending in `<|im_start|>assistant\n<think>`) with this
    // suffix is token-for-token identical to Turn-2's assistant message when reasoning is omitted.
    std::vector<int32_t> encode_qwen4_stripped_assistant_suffix(const ChatMessage& assistant_msg) const;

    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_bytes_.size()); }
    int32_t special_id(std::string_view tok) const;
    int32_t eos_token_id() const { return eos_token_id_; }
    int32_t eot_token_id() const { return eot_token_id_; }

private:
    struct TransparentStrHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
        size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    struct TransparentStrEq {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
    };

    void bpe_encode_piece_chunk(std::string_view piece, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
    void append_qwen4_assistant_tail(const ChatMessage& m,
                                     bool include_reasoning,
                                     std::vector<int32_t>& ids) const;
    std::vector<int32_t> encode_chat_qwen4(const std::vector<ChatMessage>& messages,
                                           const ChatOptions& opts,
                                           std::vector<uint32_t>* out_turn_boundaries,
                                           std::vector<uint32_t>* out_priority_boundaries) const;

    int32_t eos_token_id_{248046};
    int32_t eot_token_id_{248044};
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t, TransparentStrHash, TransparentStrEq> bytes_to_id_;
    std::unordered_map<std::string, int32_t, TransparentStrHash, TransparentStrEq> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> specials_sorted_;  // longest-first
    void* pcre2_code_{nullptr};  // pcre2_code* (kept opaque in header)
    bool pcre2_jit_ok_{false};
};

// Source-compatible alias for Qwen4 callers.
using Qwen4Tokenizer = TiktokenTokenizer;

}  // namespace extensa::tokenizer
