// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Preserves existing user settings, writes atomically (temp + rename, 0600 on POSIX),
// and redacts non-default API keys in dry-run previews.

#include "extensa/core/agent_setup.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::setup {

namespace fs = std::filesystem;

namespace {

int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

std::string trim_trailing_slash(std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

std::string ensure_v1_url(std::string url) {
    url = trim_trailing_slash(std::move(url));
    if (url.size() >= 3 && url.compare(url.size() - 3, 3, "/v1") == 0) {
        return url;
    }
    return url + "/v1";
}

std::string strip_v1_url(std::string url) {
    url = trim_trailing_slash(std::move(url));
    if (url.size() >= 3 && url.compare(url.size() - 3, 3, "/v1") == 0) {
        url.resize(url.size() - 3);
    }
    return url;
}

std::string json_escape(std::string_view s) {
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
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

void dump_json_impl(const json::Value& v, int indent, std::string& out) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(v.as_i64());
    } else if (v.is_double()) {
        char buf[64];
        const double d = v.as_f64();
        if (!std::isfinite(d)) {
            out += "null";
        } else {
            std::snprintf(buf, sizeof(buf), "%.15g", d);
            out += buf;
        }
    } else if (v.is_string()) {
        out += json_escape(v.as_string());
    } else if (v.is_array()) {
        const auto& arr = v.as_array();
        if (arr.empty()) {
            out += "[]";
            return;
        }
        out += "[\n";
        for (size_t i = 0; i < arr.size(); ++i) {
            out.append(static_cast<size_t>(indent + 2), ' ');
            dump_json_impl(arr[i], indent + 2, out);
            if (i + 1 < arr.size()) out.push_back(',');
            out.push_back('\n');
        }
        out.append(static_cast<size_t>(indent), ' ');
        out.push_back(']');
    } else if (v.is_object()) {
        const auto& obj = v.as_object();
        if (obj.empty()) {
            out += "{}";
            return;
        }
        out += "{\n";
        size_t idx = 0;
        for (const auto& [k, val] : obj) {
            out.append(static_cast<size_t>(indent + 2), ' ');
            out += json_escape(k);
            out += ": ";
            dump_json_impl(val, indent + 2, out);
            if (++idx < obj.size()) out.push_back(',');
            out.push_back('\n');
        }
        out.append(static_cast<size_t>(indent), ' ');
        out.push_back('}');
    }
}

std::string dump_json(const json::Value& v) {
    std::string out;
    dump_json_impl(v, 0, out);
    out.push_back('\n');
    return out;
}

json::Value make_str(std::string s) {
    json::Value v;
    v.data = std::move(s);
    return v;
}

json::Value make_bool(bool b) {
    json::Value v;
    v.data = b;
    return v;
}

json::Value make_i64(int64_t n) {
    json::Value v;
    v.data = n;
    return v;
}

json::Value make_double(double d) {
    json::Value v;
    v.data = d;
    return v;
}

json::Value make_null() {
    return json::Value{};
}

json::Value make_arr(json::Array a) {
    json::Value v;
    v.data = std::move(a);
    return v;
}

json::Value make_obj(json::Object o) {
    json::Value v;
    v.data = std::move(o);
    return v;
}

json::Object& ensure_object_field(json::Object& parent, const std::string& key) {
    auto it = parent.find(key);
    if (it == parent.end() || !it->second.is_object()) {
        parent[key] = make_obj({});
    }
    return std::get<json::Object>(parent[key].data);
}

bool json_values_equal(const json::Value& a, const json::Value& b) {
    if (a.is_null() && b.is_null()) return true;
    if (a.is_bool() && b.is_bool()) return a.as_bool() == b.as_bool();
    if (a.is_int() && b.is_int()) return a.as_i64() == b.as_i64();
    if ((a.is_int() || a.is_double()) && (b.is_int() || b.is_double())) {
        const double da = a.is_int() ? static_cast<double>(a.as_i64()) : a.as_f64();
        const double db = b.is_int() ? static_cast<double>(b.as_i64()) : b.as_f64();
        return da == db;
    }
    if (a.is_string() && b.is_string()) return a.as_string() == b.as_string();
    if (a.is_array() && b.is_array()) {
        const auto& aa = a.as_array();
        const auto& ba = b.as_array();
        if (aa.size() != ba.size()) return false;
        for (size_t i = 0; i < aa.size(); ++i) {
            if (!json_values_equal(aa[i], ba[i])) return false;
        }
        return true;
    }
    if (a.is_object() && b.is_object()) {
        const auto& ao = a.as_object();
        const auto& bo = b.as_object();
        if (ao.size() != bo.size()) return false;
        for (const auto& [k, v] : ao) {
            const auto it = bo.find(k);
            if (it == bo.end() || !json_values_equal(v, it->second)) return false;
        }
        return true;
    }
    return false;
}

bool has_control_chars(std::string_view s) {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7fu) return true;
    }
    return false;
}

bool read_file_text(const fs::path& p, std::string& out, bool& existed, std::string& err) {
    std::error_code ec;
    existed = fs::exists(p, ec);
    if (ec) {
        err = "failed to stat " + p.string() + ": " + ec.message();
        return false;
    }
    if (!existed) {
        out.clear();
        return true;
    }
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        err = "failed to open " + p.string() + " for reading";
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

// Unique sibling temp name: pid + per-process counter + clock bits, created exclusively (O_EXCL /
// CREATE_NEW) so a stale or concurrent temp is never truncated and a planted symlink is never followed.
fs::path unique_temp_sibling(const fs::path& p, unsigned attempt) {
    static std::atomic<unsigned> counter{0};
    const auto ticks = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return fs::path(p.string() + ".extensa-tmp." + std::to_string(current_pid()) + "." +
                    std::to_string(counter.fetch_add(1u) + 1u) + "." + std::to_string((ticks ^ (ticks >> 20)) & 0xffffffull) +
                    "." + std::to_string(attempt));
}

#ifndef _WIN32
// Directory fsync is best-effort on filesystems that cannot sync a directory; real I/O errors are not.
bool fsync_unsupported(int e) {
    return e == EINVAL || e == ENOTSUP || e == EOPNOTSUPP || e == EBADF || e == EROFS;
}
#endif

// Atomically replaces p with content (0600 on POSIX). Any failure before the rename leaves p untouched
// and removes the temp. A symlinked p (dotfile managers) is resolved first so the link survives and the
// real file is replaced. A failed post-rename directory sync is reported as a warning, not an error: the
// new content is already in place, only its crash durability is uncertain.
bool write_file_atomic(const fs::path& p_in, const std::string& content, std::string& err) {
    std::error_code ec;
    fs::path p = p_in;
    if (fs::is_symlink(fs::symlink_status(p_in, ec))) {
        p = fs::canonical(p_in, ec);
        if (ec) {
            err = "cannot resolve symlinked config " + p_in.string() + ": " + ec.message() +
                  " (fix or remove the dangling link)";
            return false;
        }
    }
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            err = "failed to create directory " + p.parent_path().string() + ": " + ec.message();
            return false;
        }
    }
    fs::path tmp;
    const auto cleanup = [&tmp]() {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
    };
#ifdef _WIN32
    {
        HANDLE h = INVALID_HANDLE_VALUE;
        DWORD code = 0;
        for (unsigned attempt = 0; attempt < 16u && h == INVALID_HANDLE_VALUE; ++attempt) {
            tmp = unique_temp_sibling(p, attempt);
            h = ::CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            code = (h == INVALID_HANDLE_VALUE) ? ::GetLastError() : 0;
            if (code != 0 && code != ERROR_FILE_EXISTS) break;
        }
        if (h == INVALID_HANDLE_VALUE) {
            err = "failed to create temp file " + tmp.string() + " (error " + std::to_string(code) + ")";
            return false;  // not ours to remove: CREATE_NEW failed
        }
        const char* what = nullptr;
        size_t written = 0;
        while (what == nullptr && written < content.size()) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(content.size() - written, size_t{1} << 30));
            DWORD n = 0;
            if (!::WriteFile(h, content.data() + written, chunk, &n, nullptr) || n == 0) {
                code = ::GetLastError();
                what = "write";
            }
            written += n;
        }
        // FlushFileBuffers is the Windows fsync: the data must be on disk before the rename exposes it.
        if (what == nullptr && !::FlushFileBuffers(h)) {
            code = ::GetLastError();
            what = "flush";
        }
        if (!::CloseHandle(h) && what == nullptr) {
            code = ::GetLastError();
            what = "close";
        }
        if (what != nullptr) {
            cleanup();
            err = std::string("failed to ") + what + " temp file " + tmp.string() + " (error " + std::to_string(code) + ")";
            return false;
        }
    }
#else
    {
        int fd = -1;
        for (unsigned attempt = 0; attempt < 16u && fd < 0; ++attempt) {
            tmp = unique_temp_sibling(p, attempt);
            fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, static_cast<mode_t>(0600));
            if (fd < 0 && errno != EEXIST) break;
        }
        if (fd < 0) {
            err = "failed to create temp file " + tmp.string() + ": " + std::strerror(errno);
            return false;  // not ours to remove: O_EXCL failed or nothing was created
        }
        const auto fail_fd = [&](const char* what, int saved) {
            ::close(fd);
            cleanup();
            err = std::string("failed to ") + what + " temp file " + tmp.string() + ": " + std::strerror(saved);
            return false;
        };
        // umask may have narrowed 0600; set it exactly before writing any secret material.
        if (::fchmod(fd, static_cast<mode_t>(0600)) != 0) return fail_fd("chmod 0600", errno);
        size_t written = 0;
        while (written < content.size()) {
            const ssize_t n = ::write(fd, content.data() + written, content.size() - written);
            if (n < 0) {
                if (errno == EINTR) continue;
                return fail_fd("write", errno);
            }
            written += static_cast<size_t>(n);
        }
        // Durability: flush the temp file's data before the rename makes it visible, so a crash
        // cannot leave the agent config replaced by an empty or truncated file.
        int fsync_rc = 0;
        do {
            fsync_rc = ::fsync(fd);
        } while (fsync_rc != 0 && errno == EINTR);
        if (fsync_rc != 0) return fail_fd("fsync", errno);
        if (::close(fd) != 0) {
            const int saved = errno;
            cleanup();
            err = "failed to close temp file " + tmp.string() + ": " + std::strerror(saved);
            return false;
        }
    }
#endif
    fs::rename(tmp, p, ec);
    if (ec) {
        cleanup();
        err = "failed to replace " + p.string() + ": " + ec.message();
        return false;
    }
#ifndef _WIN32
    // Persist the rename itself by syncing the parent directory. Filesystems that cannot sync or open
    // a directory are skipped silently; a real error (EIO, ENOSPC, ...) is a durability warning.
    {
        const fs::path parent = p.has_parent_path() ? p.parent_path() : fs::path(".");
        const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        int derr = 0;
        if (dfd < 0) {
            if (errno != EACCES && !fsync_unsupported(errno)) derr = errno;
        } else {
            int drc = 0;
            do {
                drc = ::fsync(dfd);
            } while (drc != 0 && errno == EINTR);
            if (drc != 0 && !fsync_unsupported(errno)) derr = errno;
            if (::close(dfd) != 0 && derr == 0 && errno != EINTR) derr = errno;
        }
        if (derr != 0) {
            std::fprintf(stderr,
                         "[extensa] WARNING: wrote %s, but syncing its directory failed (%s); the change may not "
                         "survive a crash\n",
                         p.string().c_str(), std::strerror(derr));
        }
    }
#endif
    return true;
}

std::string redact_key_for_preview(const std::string& key) {
    if (key.empty() || key == "local-extensa" || key == "extensa") return key;
    return "<REDACTED>";
}

std::string toml_escape(std::string_view s) {
    return json_escape(s);
}

bool valid_identifier(std::string_view s) {
    if (s.empty() || s.size() > 64) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

json::Value build_pi_provider(const SetupOptions& opts, bool redact_secret) {
    json::Object think_map;
    think_map["off"] = make_str("none");
    think_map["minimal"] = make_null();
    think_map["low"] = make_str("low");
    think_map["medium"] = make_null();
    think_map["high"] = make_str("high");
    think_map["xhigh"] = make_str("xhigh");
    think_map["max"] = make_null();

    json::Object cost;
    cost["input"] = make_i64(0);
    cost["output"] = make_i64(0);
    cost["cacheRead"] = make_i64(0);
    cost["cacheWrite"] = make_i64(0);

    json::Object sampling;
    sampling["temperature"] = make_double(1.0);
    sampling["top_p"] = make_double(0.95);
    sampling["top_k"] = make_i64(20);

    json::Object sampling_off;
    sampling_off["temperature"] = make_double(0.7);
    sampling_off["top_p"] = make_double(0.95);
    sampling_off["top_k"] = make_i64(20);

    json::Object sampling_by_level;
    sampling_by_level["off"] = make_obj(std::move(sampling_off));

    json::Object compat;
    compat["supportsStore"] = make_bool(false);
    compat["supportsDeveloperRole"] = make_bool(true);
    compat["supportsMidConvoSystemMessages"] = make_bool(true);
    compat["supportsReasoningEffort"] = make_bool(true);
    compat["maxTokensField"] = make_str("max_tokens");
    compat["thinkingFormat"] = make_str("openai");

    json::Object model;
    model["id"] = make_str(opts.model_id);
    model["name"] = make_str("Extensa (" + opts.model_id + ")");
    model["reasoning"] = make_bool(true);
    model["thinkingLevelMap"] = make_obj(std::move(think_map));
    model["input"] = make_arr({make_str("text"), make_str("image")});
    model["contextWindow"] = make_i64(static_cast<int64_t>(opts.context_window));
    model["maxTokens"] = make_i64(static_cast<int64_t>(opts.max_tokens));
    model["cost"] = make_obj(std::move(cost));
    model["samplingParams"] = make_obj(std::move(sampling));
    model["samplingParamsByThinkingLevel"] = make_obj(std::move(sampling_by_level));
    model["compat"] = make_obj(std::move(compat));

    json::Object provider;
    provider["baseUrl"] = make_str(ensure_v1_url(opts.base_url));
    provider["api"] = make_str("openai-completions");
    provider["apiKey"] = make_str(redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key);
    provider["models"] = make_arr({make_obj(std::move(model))});
    return make_obj(std::move(provider));
}

json::Value build_opencode_provider(const SetupOptions& opts, bool redact_secret) {
    json::Object options;
    options["baseURL"] = make_str(ensure_v1_url(opts.base_url));
    options["apiKey"] = make_str(redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key);

    json::Object limit;
    limit["context"] = make_i64(static_cast<int64_t>(opts.context_window));
    limit["output"] = make_i64(static_cast<int64_t>(opts.max_tokens));

    json::Object model;
    model["name"] = make_str("Extensa (" + opts.model_id + ")");
    model["limit"] = make_obj(std::move(limit));

    json::Object models;
    models[opts.model_id] = make_obj(std::move(model));

    json::Object provider;
    provider["npm"] = make_str("@ai-sdk/openai-compatible");
    provider["name"] = make_str("Extensa (local)");
    provider["options"] = make_obj(std::move(options));
    provider["models"] = make_obj(std::move(models));
    return make_obj(std::move(provider));
}

std::string_view trim_ascii_ws(std::string_view s);
std::string_view strip_toml_comment(std::string_view line);
bool parse_toml_dotted_keys(std::string_view s, std::vector<std::string>& out);

// Returns index of the first unquoted `=` before any `#` comment on a TOML line, or `npos`.
size_t find_toml_assignment_eq(std::string_view line) {
    bool in_d = false;
    bool in_s = false;
    bool esc = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_d) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_d = false;
        } else if (in_s) {
            if (c == '\'') in_s = false;
        } else if (c == '"') {
            in_d = true;
        } else if (c == '\'') {
            in_s = true;
        } else if (c == '#') {
            return std::string_view::npos;
        } else if (c == '=') {
            return i;
        }
    }
    return std::string_view::npos;
}

// Updates TOML multiline string (`"""` / `'''`) and array bracket depth state across a raw line
// (or RHS slice). Respects quoted strings, comments, and TOML 1.0 4/5-quote multiline closings.
void update_toml_multiline_state(std::string_view s,
                                 bool& in_triple_double,
                                 bool& in_triple_single,
                                 int& bracket_depth) {
    bool in_d = false;
    bool in_s = false;
    bool esc = false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (in_triple_double) {
            if (s[i] == '\\') {
                ++i;
                continue;
            }
            if (i + 2 < s.size() && s[i] == '"' && s[i + 1] == '"' && s[i + 2] == '"') {
                size_t run = 3;
                while (run < 5 && i + run < s.size() && s[i + run] == '"') ++run;
                in_triple_double = false;
                i += run - 1;
            }
            continue;
        }
        if (in_triple_single) {
            if (i + 2 < s.size() && s[i] == '\'' && s[i + 1] == '\'' && s[i + 2] == '\'') {
                size_t run = 3;
                while (run < 5 && i + run < s.size() && s[i + run] == '\'') ++run;
                in_triple_single = false;
                i += run - 1;
            }
            continue;
        }
        const char c = s[i];
        if (in_d) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_d = false;
        } else if (in_s) {
            if (c == '\'') in_s = false;
        } else {
            if (c == '#') break;
            if (i + 2 < s.size() && c == '"' && s[i + 1] == '"' && s[i + 2] == '"') {
                in_triple_double = true;
                i += 2;
            } else if (i + 2 < s.size() && c == '\'' && s[i + 1] == '\'' && s[i + 2] == '\'') {
                in_triple_single = true;
                i += 2;
            } else if (c == '"') {
                in_d = true;
            } else if (c == '\'') {
                in_s = true;
            } else if (c == '[') {
                ++bracket_depth;
            } else if (c == ']' && bracket_depth > 0) {
                --bracket_depth;
            }
        }
    }
}

bool parse_toml_header_segments(std::string_view code,
                                std::vector<std::string>& segs,
                                bool* out_is_array_table = nullptr) {
    if (out_is_array_table) *out_is_array_table = false;
    if (code.size() < 2 || code.front() != '[' || code.back() != ']') return false;
    std::string_view inner;
    if (code.size() >= 4 && code[1] == '[' && code[code.size() - 2] == ']') {
        if (out_is_array_table) *out_is_array_table = true;
        inner = trim_ascii_ws(code.substr(2, code.size() - 4));
    } else {
        inner = trim_ascii_ws(code.substr(1, code.size() - 2));
    }
    return !inner.empty() && parse_toml_dotted_keys(inner, segs);
}

// Extracts normalized `scheme://authority` origin from a URL (lowercased, without path/query/fragment).
// Returns empty string when URL has no scheme://authority.
std::string url_origin(std::string_view url) {
    url = trim_ascii_ws(url);
    const size_t sep = url.find("://");
    if (sep == std::string_view::npos || sep == 0) return {};
    size_t auth_end = url.find_first_of("/?#", sep + 3);
    if (auth_end == std::string_view::npos) auth_end = url.size();
    if (auth_end <= sep + 3) return {};
    std::string out(url.substr(0, auth_end));
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string build_codex_block(const SetupOptions& opts,
                              bool redact_secret,
                              const std::vector<std::string>& extra_subtables = {}) {
    const std::string begin_mark = "# >>> extensa-setup (" + opts.provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + opts.provider_id + ") <<<";
    const bool is_default_key =
        opts.api_key.empty() || opts.api_key == "local-extensa" || opts.api_key == "extensa";
    const std::string key_hint =
        is_default_key ? opts.api_key : (redact_secret ? "<REDACTED>" : "\"<your-api-key>\"");
    std::ostringstream ss;
    ss << begin_mark << "\n"
       << "[model_providers." << opts.provider_id << "]\n"
       << "name = " << toml_escape("Extensa (local)") << "\n"
       << "base_url = " << toml_escape(ensure_v1_url(opts.base_url)) << "\n"
       << "wire_api = \"responses\"\n"
       << "env_key = \"EXTENSA_API_KEY\"\n";
    if (!extra_subtables.empty()) {
        ss << "\n";
        if (!redact_secret) {
            for (const auto& l : extra_subtables) {
                ss << l << "\n";
            }
        } else {
            // Dry-run preview: emit ONLY validated `[model_providers.<id>.*]` headers and
            // redact all body lines (keys, nested arrays, multiline strings, comments) to `# <REDACTED>`.
            bool in_td = false;
            bool in_ts = false;
            int bdepth = 0;
            bool emitted_body_placeholder = false;
            for (const auto& l : extra_subtables) {
                const std::string_view trimmed = trim_ascii_ws(l);
                if (!in_td && !in_ts && bdepth == 0) {
                    const std::string_view code = strip_toml_comment(l);
                    std::vector<std::string> segs;
                    if (parse_toml_header_segments(code, segs) &&
                        segs.size() > 2 && segs[0] == "model_providers" && segs[1] == opts.provider_id) {
                        if (emitted_body_placeholder) ss << "\n";
                        ss << code << "\n";
                        emitted_body_placeholder = false;
                        continue;
                    }
                }
                if (!trimmed.empty() && !emitted_body_placeholder) {
                    ss << "# <REDACTED>\n";
                    emitted_body_placeholder = true;
                }
                if (in_td || in_ts || bdepth > 0) {
                    update_toml_multiline_state(l, in_td, in_ts, bdepth);
                } else {
                    const size_t eq = find_toml_assignment_eq(l);
                    if (eq != std::string_view::npos) {
                        update_toml_multiline_state(std::string_view(l).substr(eq + 1), in_td, in_ts, bdepth);
                    }
                }
            }
        }
    }
    ss << "# Example usage (does not change Codex's default model/provider): "
       << "EXTENSA_API_KEY=" << key_hint
       << " codex -c model_provider=" << opts.provider_id << " -m " << opts.model_id << "\n"
       << end_mark << "\n";
    return ss.str();
}

std::string_view trim_ascii_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    if (text.empty()) return lines;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        std::string line = (nl == std::string::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (nl == std::string::npos) {
            if (!line.empty()) lines.push_back(std::move(line));
            break;
        }
        lines.push_back(std::move(line));
        pos = nl + 1;
        if (pos == text.size()) break;
    }
    return lines;
}

bool parse_toml_string_value(std::string_view raw, std::string& out) {
    raw = trim_ascii_ws(raw);
    if (raw.size() < 2) return false;
    if (raw.front() == '"') {
        size_t i = 1;
        bool esc = false;
        while (i < raw.size()) {
            if (esc) {
                esc = false;
            } else if (raw[i] == '\\') {
                esc = true;
            } else if (raw[i] == '"') {
                // Require complete scalar consumption (nothing left after the closing quote).
                if (!trim_ascii_ws(raw.substr(i + 1)).empty()) return false;
                // Convert TOML 8-hex `\U0000XXXX` escapes into JSON `\uXXXX` before passing to json::parse.
                std::string norm;
                norm.reserve(i + 1);
                for (size_t k = 0; k <= i; ++k) {
                    if (k + 9 <= i && raw[k] == '\\' && raw[k + 1] == 'U' &&
                        raw[k + 2] == '0' && raw[k + 3] == '0' && raw[k + 4] == '0' && raw[k + 5] == '0') {
                        norm += "\\u";
                        norm.append(raw.substr(k + 6, 4));
                        k += 9;
                    } else {
                        norm.push_back(raw[k]);
                    }
                }
                const auto pr = json::parse(norm);
                if (pr.ok && pr.value.is_string()) {
                    out = pr.value.as_string();
                    return true;
                }
                return false;
            }
            ++i;
        }
        return false;
    }
    if (raw.front() == '\'') {
        const size_t close = raw.find('\'', 1);
        if (close == std::string_view::npos) return false;
        if (!trim_ascii_ws(raw.substr(close + 1)).empty()) return false;
        out.assign(raw.substr(1, close - 1));
        return true;
    }
    return false;
}

bool parse_toml_dotted_keys(std::string_view s, std::vector<std::string>& out) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i >= s.size()) return false;
        std::string seg;
        if (s[i] == '"' || s[i] == '\'') {
            const char q = s[i];
            size_t j = i + 1;
            bool esc = false;
            while (j < s.size()) {
                if (q == '"' && esc) {
                    esc = false;
                } else if (q == '"' && s[j] == '\\') {
                    esc = true;
                } else if (s[j] == q) {
                    break;
                }
                ++j;
            }
            if (j >= s.size()) return false;
            if (!parse_toml_string_value(s.substr(i, j - i + 1), seg)) return false;
            i = j + 1;
        } else {
            const size_t start = i;
            while (i < s.size() && s[i] != '.' && s[i] != ' ' && s[i] != '\t') ++i;
            if (i == start) return false;
            seg.assign(s.substr(start, i - start));
        }
        out.push_back(std::move(seg));
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i >= s.size()) break;
        if (s[i] != '.') return false;
        ++i;
        if (i >= s.size()) return false;
    }
    return !out.empty();
}

// Strips trailing TOML `# ...` comment outside quoted strings.
std::string_view strip_toml_comment(std::string_view line) {
    bool in_double = false;
    bool in_single = false;
    bool esc = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_double) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_double = false;
            }
        } else if (in_single) {
            if (c == '\'') in_single = false;
        } else {
            if (c == '"') {
                in_double = true;
            } else if (c == '\'') {
                in_single = true;
            } else if (c == '#') {
                return trim_ascii_ws(line.substr(0, i));
            }
        }
    }
    return trim_ascii_ws(line);
}

enum class TomlProviderConflict : uint8_t {
    None = 0,
    DuplicateProvider,
    InlineModelProviders,
};

void update_toml_bracket_depth(std::string_view code, int& depth) {
    bool in_d = false, in_s = false, esc = false;
    for (char c : code) {
        if (in_d) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_d = false;
        } else if (in_s) {
            if (c == '\'') in_s = false;
        } else if (c == '"') {
            in_d = true;
        } else if (c == '\'') {
            in_s = true;
        } else if (c == '[') {
            ++depth;
        } else if (c == ']' && depth > 0) {
            --depth;
        }
    }
}

// Checks whether TOML content already declares [model_providers.<provider_id>] (table, subtable,
// dotted key) OR a root-level inline `model_providers = { ... }` (which TOML forbids extending
// with any `[model_providers.<name>]` table). Prevents emitting invalid TOML.
TomlProviderConflict check_toml_model_provider_conflict(const std::string& content,
                                                        const std::string& provider_id) {
    std::vector<std::string> current_table;
    bool in_triple_double = false;
    bool in_triple_single = false;
    int bracket_depth = 0;

    std::vector<std::string> lines = split_lines(content);
    if (!lines.empty() && lines[0].size() >= 3 &&
        static_cast<unsigned char>(lines[0][0]) == 0xefu &&
        static_cast<unsigned char>(lines[0][1]) == 0xbbu &&
        static_cast<unsigned char>(lines[0][2]) == 0xbfu) {
        lines[0].erase(0, 3);
    }

    for (const std::string& raw_line : lines) {
        std::string_view line = trim_ascii_ws(raw_line);
        if (in_triple_double) {
            if (line.find("\"\"\"") != std::string_view::npos) in_triple_double = false;
            continue;
        }
        if (in_triple_single) {
            if (line.find("'''") != std::string_view::npos) in_triple_single = false;
            continue;
        }
        if (line.empty() || line.front() == '#') continue;

        const std::string_view code = strip_toml_comment(line);
        if (code.empty()) continue;

        if (bracket_depth > 0) {
            update_toml_bracket_depth(code, bracket_depth);
            continue;
        }

        if (code.front() == '[') {
            std::string_view inner;
            if (code.size() >= 4 && code[1] == '[' && code[code.size() - 1] == ']' && code[code.size() - 2] == ']') {
                inner = trim_ascii_ws(code.substr(2, code.size() - 4));
            } else if (code.size() >= 2 && code.back() == ']') {
                inner = trim_ascii_ws(code.substr(1, code.size() - 2));
            } else {
                continue;
            }
            std::vector<std::string> segs;
            if (parse_toml_dotted_keys(inner, segs)) {
                current_table = segs;
                if (segs.size() >= 2 && segs[0] == "model_providers" && segs[1] == provider_id) {
                    return TomlProviderConflict::DuplicateProvider;
                }
            }
            continue;
        }

        // Find '=' outside quotes to inspect key assignments.
        bool in_d = false, in_s = false, esc = false;
        size_t eq_pos = std::string_view::npos;
        for (size_t i = 0; i < code.size(); ++i) {
            const char c = code[i];
            if (in_d) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_d = false;
            } else if (in_s) {
                if (c == '\'') in_s = false;
            } else if (c == '"') {
                in_d = true;
            } else if (c == '\'') {
                in_s = true;
            } else if (c == '=') {
                eq_pos = i;
                break;
            }
        }
        if (eq_pos != std::string_view::npos) {
            std::vector<std::string> ksegs;
            if (parse_toml_dotted_keys(trim_ascii_ws(code.substr(0, eq_pos)), ksegs)) {
                std::vector<std::string> full = current_table;
                full.insert(full.end(), ksegs.begin(), ksegs.end());
                if (full.size() >= 2 && full[0] == "model_providers" && full[1] == provider_id) {
                    return TomlProviderConflict::DuplicateProvider;
                }
                const std::string_view rhs = trim_ascii_ws(code.substr(eq_pos + 1));
                // P1-2: in TOML, a root-level inline `model_providers = { ... }` (or any non-table
                // assignment to `model_providers`) cannot be extended by `[model_providers.<name>]`.
                if (full.size() == 1 && full[0] == "model_providers") {
                    return TomlProviderConflict::InlineModelProviders;
                }
                if (rhs.rfind("\"\"\"", 0) == 0 && rhs.find("\"\"\"", 3) == std::string_view::npos) {
                    in_triple_double = true;
                } else if (rhs.rfind("'''", 0) == 0 && rhs.find("'''", 3) == std::string_view::npos) {
                    in_triple_single = true;
                } else {
                    update_toml_bracket_depth(rhs, bracket_depth);
                }
            }
        }
    }
    return TomlProviderConflict::None;
}

struct CodexBlockFields {
    bool has_provider_table{false};
    std::string base_url;
    std::string wire_api;
    std::string env_key;
};

CodexBlockFields extract_codex_block_fields(const std::vector<std::string>& lines,
                                            size_t begin_idx,
                                            size_t end_idx,
                                            const std::string& provider_id) {
    CodexBlockFields out;
    bool in_target_table = false;
    bool in_td = false;
    bool in_ts = false;
    int bdepth = 0;
    for (size_t i = begin_idx + 1; i < end_idx; ++i) {
        if (in_td || in_ts || bdepth > 0) {
            update_toml_multiline_state(lines[i], in_td, in_ts, bdepth);
            continue;
        }
        const std::string_view code = strip_toml_comment(lines[i]);
        if (code.empty()) continue;
        if (code.front() == '[') {
            std::vector<std::string> segs;
            bool is_array_table = false;
            if (parse_toml_header_segments(code, segs, &is_array_table) && !is_array_table) {
                in_target_table = (segs.size() == 2 && segs[0] == "model_providers" && segs[1] == provider_id);
                if (in_target_table) out.has_provider_table = true;
            } else {
                in_target_table = false;
            }
            continue;
        }
        const size_t eq = find_toml_assignment_eq(lines[i]);
        if (eq == std::string_view::npos) continue;
        const std::string_view rhs_raw = std::string_view(lines[i]).substr(eq + 1);
        update_toml_multiline_state(rhs_raw, in_td, in_ts, bdepth);
        if (!in_target_table || in_td || in_ts || bdepth > 0) continue;
        const std::string_view k = trim_ascii_ws(std::string_view(lines[i]).substr(0, eq));
        std::string val;
        if (!parse_toml_string_value(strip_toml_comment(rhs_raw), val)) continue;
        if (k == "base_url" || k == "\"base_url\"" || k == "'base_url'") out.base_url = std::move(val);
        else if (k == "wire_api" || k == "\"wire_api\"" || k == "'wire_api'") out.wire_api = std::move(val);
        else if (k == "env_key" || k == "\"env_key\"" || k == "'env_key'") out.env_key = std::move(val);
    }
    return out;
}

bool parse_codex_block(const std::string& existing,
                       const std::string& provider_id,
                       std::string& stripped,
                       std::vector<std::string>& own_subtables,
                       CodexBlockFields& fields,
                       bool& found,
                       std::string& err) {
    const std::string begin_mark = "# >>> extensa-setup (" + provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + provider_id + ") <<<";
    found = false;
    fields = {};
    own_subtables.clear();
    stripped = existing;

    const std::vector<std::string> lines = split_lines(existing);
    constexpr size_t kNpos = static_cast<size_t>(-1);
    size_t begin_idx = kNpos;
    size_t end_idx = kNpos;
    size_t begin_count = 0;
    size_t end_count = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string_view t = trim_ascii_ws(lines[i]);
        if (t == begin_mark) {
            if (begin_idx == kNpos) begin_idx = i;
            ++begin_count;
        } else if (t == end_mark) {
            if (end_idx == kNpos && begin_idx != kNpos) end_idx = i;
            ++end_count;
        }
    }
    if (begin_count == 0 && end_count == 0) return true;
    if (begin_count != 1 || end_count != 1 || end_idx == kNpos || end_idx <= begin_idx) {
        err = "malformed or duplicate Extensa marker block for provider '" + provider_id +
              "' (repair or remove the marker block manually)";
        return false;
    }

    found = true;
    fields = extract_codex_block_fields(lines, begin_idx, end_idx, provider_id);

    // P1-1: preserve foreign tables (e.g. `[mcp_servers.*]` or `[projects.*]`) that Codex
    // inserted before our EOF end marker, while tracking provider subtables
    // (`[model_providers.<id>.*]`) separately so --apply keeps them under the new parent
    // table and --uninstall drops them cleanly without leaving an orphan subtable.
    enum class InsideSec : uint8_t { Pre, OwnParent, OwnSubtable, Foreign };
    std::vector<std::string> foreign_inside;
    InsideSec sec = InsideSec::Pre;
    size_t own_parent_count = 0;
    bool in_triple_double = false;
    bool in_triple_single = false;
    int bracket_depth = 0;
    for (size_t i = begin_idx + 1; i < end_idx; ++i) {
        const std::string_view trimmed = trim_ascii_ws(lines[i]);
        if (in_triple_double || in_triple_single || bracket_depth > 0) {
            if (sec == InsideSec::OwnSubtable) own_subtables.push_back(lines[i]);
            else if (sec == InsideSec::Foreign || sec == InsideSec::Pre) foreign_inside.push_back(lines[i]);
            update_toml_multiline_state(lines[i], in_triple_double, in_triple_single, bracket_depth);
            continue;
        }
        const std::string_view code = strip_toml_comment(lines[i]);
        if (!code.empty() && code.front() == '[') {
            std::vector<std::string> segs;
            bool is_array_table = false;
            if (parse_toml_header_segments(code, segs, &is_array_table) &&
                segs.size() >= 2 && segs[0] == "model_providers" && segs[1] == provider_id) {
                if (segs.size() == 2) {
                    if (is_array_table) {
                        err = "unsupported array-of-tables [[model_providers." + provider_id +
                              "]] inside Extensa marker block (repair or remove it manually)";
                        return false;
                    }
                    if (++own_parent_count > 1) {
                        err = "duplicate [model_providers." + provider_id +
                              "] inside Extensa marker block (repair or remove it manually)";
                        return false;
                    }
                    sec = InsideSec::OwnParent;
                } else {
                    sec = InsideSec::OwnSubtable;
                    if (!own_subtables.empty() && !trim_ascii_ws(own_subtables.back()).empty()) {
                        own_subtables.push_back("");
                    }
                    own_subtables.push_back(lines[i]);
                }
                continue;
            }
            sec = InsideSec::Foreign;
            foreign_inside.push_back(lines[i]);
            continue;
        }
        if (trimmed.rfind("# Example usage", 0) == 0 || trimmed.rfind("# Default model:", 0) == 0) {
            continue;
        }
        if (sec == InsideSec::OwnParent) {
            const size_t eq = find_toml_assignment_eq(lines[i]);
            if (eq != std::string_view::npos) {
                update_toml_multiline_state(std::string_view(lines[i]).substr(eq + 1),
                                            in_triple_double, in_triple_single, bracket_depth);
            }
            continue;
        }
        if (sec == InsideSec::OwnSubtable) {
            own_subtables.push_back(lines[i]);
            const size_t eq = find_toml_assignment_eq(lines[i]);
            if (eq != std::string_view::npos) {
                update_toml_multiline_state(std::string_view(lines[i]).substr(eq + 1),
                                            in_triple_double, in_triple_single, bracket_depth);
            }
            continue;
        }
        if (!trimmed.empty() || !foreign_inside.empty()) {
            foreign_inside.push_back(lines[i]);
            const size_t eq = find_toml_assignment_eq(lines[i]);
            if (eq != std::string_view::npos) {
                update_toml_multiline_state(std::string_view(lines[i]).substr(eq + 1),
                                            in_triple_double, in_triple_single, bracket_depth);
            }
        }
    }
    if (in_triple_double || in_triple_single || bracket_depth > 0) {
        err = "unclosed multiline string or array inside Extensa marker block for provider '" + provider_id +
              "' (repair the TOML block manually)";
        return false;
    }
    while (!foreign_inside.empty() && trim_ascii_ws(foreign_inside.back()).empty()) {
        foreign_inside.pop_back();
    }
    while (!own_subtables.empty() && trim_ascii_ws(own_subtables.back()).empty()) {
        own_subtables.pop_back();
    }

    std::vector<std::string> kept;
    kept.reserve(lines.size());
    size_t cut_start = begin_idx;
    if (foreign_inside.empty() && cut_start > 0 && trim_ascii_ws(lines[cut_start - 1]).empty()) {
        --cut_start;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i == cut_start && !foreign_inside.empty()) {
            kept.insert(kept.end(), foreign_inside.begin(), foreign_inside.end());
        }
        if (i >= cut_start && i <= end_idx) continue;
        kept.push_back(lines[i]);
    }
    stripped.clear();
    for (const auto& l : kept) {
        stripped += l;
        stripped.push_back('\n');
    }
    return true;
}

SetupResult run_codex_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string existing;
    bool existed = false;
    if (!read_file_text(target, existing, existed, res.error)) return res;

    std::string stripped;
    std::vector<std::string> own_subtables;
    CodexBlockFields fields;
    bool found = false;
    std::string block_err;
    if (!parse_codex_block(existing, opts.provider_id, stripped, own_subtables, fields, found, block_err)) {
        res.error = block_err + " in " + res.target_path;
        return res;
    }

    const std::string oai_url = ensure_v1_url(opts.base_url);
    const std::string block_real = build_codex_block(opts, /*redact_secret=*/false, own_subtables);
    const std::string block_prev = build_codex_block(opts, /*redact_secret=*/true, own_subtables);

    if (opts.mode == Mode::Check) {
        res.configured = found && fields.has_provider_table && fields.base_url == oai_url &&
                         fields.wire_api == "responses" && fields.env_key == "EXTENSA_API_KEY";
        res.ok = res.configured;
        res.message = res.configured
            ? ("codex is configured for Extensa at " + oai_url)
            : ("codex is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        if (!found) {
            res.ok = true;
            res.message = "No Extensa block found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!opts.force && !fields.base_url.empty() && fields.base_url != oai_url) {
            res.error = "provider '" + opts.provider_id + "' points to '" + fields.base_url +
                        "' instead of '" + oai_url + "' in " + res.target_path + " (pass --force to remove)";
            return res;
        }
        if (!write_file_atomic(target, stripped, res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa provider block from " + res.target_path;
        return res;
    }

    res.preview = block_prev;
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    // B4a + P1-2: refuse unmanaged [model_providers.<provider>] or root-level inline `model_providers = { ... }`.
    const TomlProviderConflict conflict = check_toml_model_provider_conflict(stripped, opts.provider_id);
    if (conflict == TomlProviderConflict::InlineModelProviders) {
        res.error = "existing inline 'model_providers = { ... }' table in " + res.target_path +
                    " cannot be extended by [model_providers." + opts.provider_id +
                    "] in TOML (convert it to [model_providers.<name>] tables first)";
        return res;
    }
    if (conflict == TomlProviderConflict::DuplicateProvider) {
        res.error = "existing unmanaged [model_providers." + opts.provider_id + "] found in " + res.target_path +
                    " (remove it manually or use --provider <name> to avoid invalid duplicate TOML)";
        return res;
    }
    // B4b: refuse to overwrite a managed block pointing to a different URL unless --force is given.
    if (found && !opts.force && !fields.base_url.empty() && fields.base_url != oai_url) {
        res.error = "provider '" + opts.provider_id + "' already points to '" + fields.base_url +
                    "' in " + res.target_path + " (pass --force to overwrite or use --provider <name>)";
        return res;
    }
    // P1: refuse automatic transfer of saved provider subtables (e.g. `http_headers` with credentials)
    // whenever the saved `base_url` is missing/unparseable or changes origin (even under `--force`).
    if (found && !own_subtables.empty()) {
        const std::string saved_orig = url_origin(fields.base_url);
        const std::string target_orig = url_origin(oai_url);
        if (saved_orig.empty() || target_orig.empty() || saved_orig != target_orig) {
            res.error = "refusing to carry saved [model_providers." + opts.provider_id +
                        ".*] subtables across missing, unparseable, or changed origin ('" +
                        (fields.base_url.empty() ? std::string("<unknown>") : fields.base_url) + "' -> '" +
                        oai_url + "') in " + res.target_path +
                        " (remove the subtable or run --uninstall first)";
            return res;
        }
    }

    std::string next_content = stripped;
    if (!next_content.empty() && next_content.back() != '\n') next_content.push_back('\n');
    if (!next_content.empty()) next_content.push_back('\n');
    next_content += block_real;

    if (!write_file_atomic(target, next_content, res.error)) return res;
    res.ok = true;
    res.configured = true;
    const bool is_default_key =
        opts.api_key.empty() || opts.api_key == "local-extensa" || opts.api_key == "extensa";
    const std::string run_key = is_default_key ? opts.api_key : "\"<your-api-key>\"";
    res.message = "Configured codex provider '" + opts.provider_id + "' in " + res.target_path +
                  " (default model/provider left unchanged).\n"
                  "Run: EXTENSA_API_KEY=" + run_key +
                  " codex -c model_provider=" + opts.provider_id + " -m " + opts.model_id;
    if (!is_default_key) {
        res.message += "\n(Set EXTENSA_API_KEY in your shell to your configured API key; Codex reads it from the environment.)";
    }
    return res;
}

std::string format_yaml_key(std::string_view key) {
    std::string lower(key);
    for (char& c : lower) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    const bool is_keyword =
        lower == "true" || lower == "false" || lower == "yes" || lower == "no" ||
        lower == "on" || lower == "off" || lower == "null" || lower == "~";
    bool all_digits_or_sign = !key.empty();
    for (size_t i = 0; i < key.size(); ++i) {
        const char c = key[i];
        const bool ok = (c >= '0' && c <= '9') || (i == 0 && (c == '-' || c == '+')) || c == '_';
        if (!ok) {
            all_digits_or_sign = false;
            break;
        }
    }
    if (is_keyword || all_digits_or_sign) {
        return json_escape(key);
    }
    return std::string(key);
}

std::string build_omp_yaml_block(const SetupOptions& opts, bool redact_secret, size_t base_indent) {
    const std::string ind(base_indent, ' ');
    const std::string i1 = ind + "  ";
    const std::string i2 = ind + "    ";
    const std::string i3 = ind + "      ";
    const std::string i4 = ind + "        ";
    const std::string i5 = ind + "          ";
    const std::string key_val = redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key;
    std::ostringstream ss;
    ss << ind << "# >>> extensa-setup (" << opts.provider_id << ") >>>\n"
       << ind << format_yaml_key(opts.provider_id) << ":\n"
       << i1 << "baseUrl: " << json_escape(ensure_v1_url(opts.base_url)) << "\n"
       << i1 << "api: \"openai-completions\"\n"
       << i1 << "apiKey: " << json_escape(key_val) << "\n"
       << i1 << "models:\n"
       << i2 << "- id: " << json_escape(opts.model_id) << "\n"
       << i3 << "name: " << json_escape("Extensa (" + opts.model_id + ")") << "\n"
       << i3 << "reasoning: true\n"
       << i3 << "thinkingLevelMap:\n"
       << i4 << "off: \"none\"\n"
       << i4 << "minimal: null\n"
       << i4 << "low: \"low\"\n"
       << i4 << "medium: null\n"
       << i4 << "high: \"high\"\n"
       << i4 << "xhigh: \"xhigh\"\n"
       << i4 << "max: null\n"
       << i3 << "input: [\"text\", \"image\"]\n"
       << i3 << "contextWindow: " << opts.context_window << "\n"
       << i3 << "maxTokens: " << opts.max_tokens << "\n"
       << i3 << "cost:\n"
       << i4 << "input: 0\n"
       << i4 << "output: 0\n"
       << i4 << "cacheRead: 0\n"
       << i4 << "cacheWrite: 0\n"
       << i3 << "samplingParams:\n"
       << i4 << "temperature: 1\n"
       << i4 << "top_p: 0.95\n"
       << i4 << "top_k: 20\n"
       << i3 << "samplingParamsByThinkingLevel:\n"
       << i4 << "off:\n"
       << i5 << "temperature: 0.7\n"
       << i5 << "top_p: 0.95\n"
       << i5 << "top_k: 20\n"
       << i3 << "compat:\n"
       << i4 << "supportsStore: false\n"
       << i4 << "supportsDeveloperRole: true\n"
       << i4 << "supportsReasoningEffort: true\n"
       << i4 << "maxTokensField: \"max_tokens\"\n"
       << i4 << "thinkingFormat: \"openai\"\n"
       << ind << "# <<< extensa-setup (" << opts.provider_id << ") <<<\n";
    return ss.str();
}

size_t count_leading_spaces(std::string_view line) {
    size_t n = 0;
    while (n < line.size() && line[n] == ' ') ++n;
    return n;
}

bool parse_yaml_mapping_line(std::string_view trimmed, std::string& key_out, std::string_view& rest_out) {
    if (trimmed.empty() || trimmed.front() == '#' || trimmed.front() == '-') return false;
    size_t colon = std::string_view::npos;
    if (trimmed.front() == '"') {
        size_t i = 1;
        bool esc = false;
        while (i < trimmed.size()) {
            if (esc) esc = false;
            else if (trimmed[i] == '\\') esc = true;
            else if (trimmed[i] == '"') break;
            ++i;
        }
        if (i >= trimmed.size()) return false;
        std::string k;
        if (!parse_toml_string_value(trimmed.substr(0, i + 1), k)) return false;
        size_t j = i + 1;
        while (j < trimmed.size() && (trimmed[j] == ' ' || trimmed[j] == '\t')) ++j;
        if (j >= trimmed.size() || trimmed[j] != ':') return false;
        if (j + 1 < trimmed.size() && trimmed[j + 1] != ' ' && trimmed[j + 1] != '\t') return false;
        key_out = std::move(k);
        rest_out = trim_ascii_ws(trimmed.substr(j + 1));
        return true;
    }
    if (trimmed.front() == '\'') {
        size_t i = 1;
        std::string k;
        while (i < trimmed.size()) {
            if (trimmed[i] == '\'') {
                if (i + 1 < trimmed.size() && trimmed[i + 1] == '\'') {
                    k.push_back('\'');
                    i += 2;
                    continue;
                }
                break;
            }
            k.push_back(trimmed[i]);
            ++i;
        }
        if (i >= trimmed.size()) return false;
        size_t j = i + 1;
        while (j < trimmed.size() && (trimmed[j] == ' ' || trimmed[j] == '\t')) ++j;
        if (j >= trimmed.size() || trimmed[j] != ':') return false;
        if (j + 1 < trimmed.size() && trimmed[j + 1] != ' ' && trimmed[j + 1] != '\t') return false;
        key_out = std::move(k);
        rest_out = trim_ascii_ws(trimmed.substr(j + 1));
        return true;
    }
    for (size_t i = 0; i < trimmed.size(); ++i) {
        if (trimmed[i] == ':' && (i + 1 == trimmed.size() || trimmed[i + 1] == ' ' || trimmed[i + 1] == '\t')) {
            colon = i;
            break;
        }
    }
    if (colon == std::string_view::npos || colon == 0) return false;
    key_out.assign(trim_ascii_ws(trimmed.substr(0, colon)));
    rest_out = trim_ascii_ws(trimmed.substr(colon + 1));
    return !key_out.empty();
}

std::string parse_yaml_scalar(std::string_view raw) {
    raw = trim_ascii_ws(raw);
    if (raw.empty()) return {};
    if (raw.front() == '"') {
        // Strip optional trailing YAML comment (` #...`) after closing quote, rejecting trailing garbage.
        size_t close = std::string_view::npos;
        bool esc = false;
        for (size_t i = 1; i < raw.size(); ++i) {
            if (esc) esc = false;
            else if (raw[i] == '\\') esc = true;
            else if (raw[i] == '"') {
                close = i;
                break;
            }
        }
        if (close == std::string_view::npos) return {};
        const std::string_view tail = raw.substr(close + 1);
        const std::string_view ttail = trim_ascii_ws(tail);
        if (!ttail.empty() && !(ttail.front() == '#' && !tail.empty() && (tail.front() == ' ' || tail.front() == '\t'))) {
            return {};
        }
        std::string val;
        if (parse_toml_string_value(raw.substr(0, close + 1), val)) return val;
        return {};
    }
    if (raw.front() == '\'') {
        std::string val;
        for (size_t i = 1; i < raw.size(); ++i) {
            if (raw[i] == '\'') {
                if (i + 1 < raw.size() && raw[i + 1] == '\'') {
                    val.push_back('\'');
                    ++i;
                    continue;
                }
                const std::string_view tail = raw.substr(i + 1);
                const std::string_view ttail = trim_ascii_ws(tail);
                if (!ttail.empty() &&
                    !(ttail.front() == '#' && !tail.empty() && (tail.front() == ' ' || tail.front() == '\t'))) {
                    return {};
                }
                return val;
            }
            val.push_back(raw[i]);
        }
        return {};
    }
    // Unquoted scalar: strip trailing ` #...` / `\t#...` comment.
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '#' && (i == 0 || raw[i - 1] == ' ' || raw[i - 1] == '\t')) {
            raw = trim_ascii_ws(raw.substr(0, i));
            break;
        }
    }
    return std::string(raw);
}

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const auto& l : lines) {
        out += l;
        out.push_back('\n');
    }
    return out;
}

SetupResult run_json_agent_setup(const SetupOptions& opts, const fs::path& target);

// B4c: Oh My Pi (omp 19.5+) reads ~/.omp/agent/models.yml. Manage a marked provider block under
// `providers:` while preserving existing providers, comments, and conflict/duplicate protections.
SetupResult run_omp_yaml_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string raw;
    bool existed = false;
    if (!read_file_text(target, raw, existed, res.error)) return res;

    if (raw.size() >= 3 &&
        static_cast<unsigned char>(raw[0]) == 0xefu &&
        static_cast<unsigned char>(raw[1]) == 0xbbu &&
        static_cast<unsigned char>(raw[2]) == 0xbfu) {
        raw.erase(0, 3);
    }

    const std::string_view trimmed_all = trim_ascii_ws(raw);
    if (existed && !trimmed_all.empty() && trimmed_all.front() == '{') {
        // JSON is valid YAML 1.2; preserve JSON structure if the user wrote models.yml as JSON.
        const auto pr = json::parse(raw);
        if (pr.ok && pr.value.is_object()) {
            return run_json_agent_setup(opts, target);
        }
        res.error = "unsupported root flow mapping in " + res.target_path +
                    " (convert it to standard JSON or block YAML)";
        return res;
    }

    std::vector<std::string> lines = split_lines(raw);
    // Reject root flow mapping even when preceded by comments or `---`.
    for (const auto& l : lines) {
        const std::string_view t = trim_ascii_ws(l);
        if (t.empty() || t.front() == '#') continue;
        if (t == "---" || (t.rfind("---", 0) == 0 && (t[3] == ' ' || t[3] == '\t' || t[3] == '#'))) continue;
        if (t.front() == '{' || t.front() == '[') {
            res.error = "unsupported root flow YAML document in " + res.target_path +
                        " (convert it to standard JSON or block YAML)";
            return res;
        }
        break;
    }
    const std::string begin_mark = "# >>> extensa-setup (" + opts.provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + opts.provider_id + ") <<<";

    // P2-1: enforce unique whole-line markers (matching Codex) so orphaned or duplicate markers
    // cannot delete user providers sitting between them.
    constexpr size_t kNpos = static_cast<size_t>(-1);
    size_t begin_idx = kNpos;
    size_t end_idx = kNpos;
    size_t begin_count = 0;
    size_t end_count = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string_view t = trim_ascii_ws(lines[i]);
        if (t == begin_mark) {
            if (begin_idx == kNpos) begin_idx = i;
            ++begin_count;
        } else if (t == end_mark) {
            if (end_idx == kNpos && begin_idx != kNpos) end_idx = i;
            ++end_count;
        }
    }
    if ((begin_count > 0 || end_count > 0) &&
        (begin_count != 1 || end_count != 1 || end_idx == kNpos || end_idx <= begin_idx)) {
        res.error = "malformed or duplicate Extensa marker block for provider '" + opts.provider_id +
                    "' in " + res.target_path + " (repair or remove the marker block manually)";
        return res;
    }
    const bool has_block = (begin_count == 1 && end_count == 1);

    // Locate top-level `providers:` mapping and any trailing YAML document-end marker (`...`).
    size_t providers_line = kNpos;
    size_t doc_end_line = kNpos;
    bool providers_inline_empty = false;
    bool providers_inline_unsupported = false;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string_view t = trim_ascii_ws(lines[i]);
        if (t.empty() || t.front() == '#') continue;
        if (count_leading_spaces(lines[i]) != 0 || lines[i][0] == '\t') continue;
        if (t == "..." || (t.rfind("...", 0) == 0 && (t[3] == ' ' || t[3] == '\t' || t[3] == '#'))) {
            doc_end_line = i;
            break;
        }
        std::string key;
        std::string_view rest;
        if (providers_line == kNpos && parse_yaml_mapping_line(t, key, rest) && key == "providers") {
            providers_line = i;
            const std::string scalar = parse_yaml_scalar(rest);
            if (scalar.empty()) {
                providers_inline_empty = false;
            } else if (scalar == "{}" || scalar == "null" || scalar == "~") {
                providers_inline_empty = true;
            } else {
                providers_inline_unsupported = true;
            }
        }
    }

    size_t providers_end = (doc_end_line != kNpos) ? doc_end_line : lines.size();
    size_t providers_insert_at = providers_end;
    size_t provider_indent = 2;
    bool unmanaged_provider_found = false;
    std::string managed_url;
    std::string managed_api_key;
    std::string last_provider_url;
    std::string last_provider_api;
    bool last_provider_has_model = false;
    bool provider_seen = false;

    if (providers_line != kNpos) {
        const size_t scan_limit = (doc_end_line != kNpos) ? doc_end_line : lines.size();
        providers_end = scan_limit;
        for (size_t i = providers_line + 1; i < scan_limit; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') continue;
            if (count_leading_spaces(lines[i]) == 0 && lines[i][0] != '\t') {
                providers_end = i;
                break;
            }
        }
    }
    // P1: require any existing Extensa marker block to lie strictly inside the top-level `providers:`
    // mapping so marker erasure can never shift `providers_line` or emit duplicate roots.
    if (has_block && (providers_line == kNpos || begin_idx <= providers_line || end_idx >= providers_end)) {
        res.error = "Extensa marker block for provider '" + opts.provider_id + "' in " + res.target_path +
                    " is outside the top-level 'providers:' mapping (repair or remove the markers manually)";
        return res;
    }

    if (providers_line != kNpos) {
        // Insert before any trailing blank lines or top-level comments preceding the next top-level key.
        providers_insert_at = providers_end;
        while (providers_insert_at > providers_line + 1) {
            const std::string_view prev = trim_ascii_ws(lines[providers_insert_at - 1]);
            if (prev.empty() || (prev.front() == '#' && count_leading_spaces(lines[providers_insert_at - 1]) == 0)) {
                --providers_insert_at;
            } else {
                break;
            }
        }

        // Determine provider indentation inside `providers:`.
        size_t min_ind = kNpos;
        for (size_t i = providers_line + 1; i < providers_end; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') continue;
            const size_t ind = count_leading_spaces(lines[i]);
            if (ind > 0 && ind < min_ind) min_ind = ind;
        }
        if (min_ind != kNpos) provider_indent = min_ind;

        // Scan provider entries under `providers:`.
        std::string cur_provider;
        bool cur_in_block = false;
        size_t cur_field_indent = kNpos;
        bool in_models_list = false;
        for (size_t i = providers_line + 1; i < providers_end; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') continue;
            const size_t ind = count_leading_spaces(lines[i]);
            const bool in_blk = has_block && i >= begin_idx && i <= end_idx;
            std::string key;
            std::string_view rest;
            if (ind == provider_indent && parse_yaml_mapping_line(t, key, rest)) {
                cur_provider = key;
                cur_in_block = in_blk;
                cur_field_indent = kNpos;
                in_models_list = false;
                if (cur_provider == opts.provider_id) {
                    provider_seen = true;
                    last_provider_url.clear();
                    last_provider_api.clear();
                    last_provider_has_model = false;
                    if (!in_blk) unmanaged_provider_found = true;
                }
            } else if (ind > provider_indent && cur_provider == opts.provider_id) {
                if (cur_field_indent == kNpos) cur_field_indent = ind;
                if (ind == cur_field_indent && parse_yaml_mapping_line(t, key, rest)) {
                    in_models_list = (key == "models");
                    if (key == "baseUrl") {
                        const std::string u = parse_yaml_scalar(rest);
                        last_provider_url = u;
                        if (cur_in_block) managed_url = u;
                    } else if (key == "api") {
                        last_provider_api = parse_yaml_scalar(rest);
                    } else if (key == "apiKey") {
                        if (cur_in_block) managed_api_key = parse_yaml_scalar(rest);
                    }
                } else if (in_models_list && ind >= cur_field_indent) {
                    std::string_view item = t;
                    if (item.size() >= 2 && item[0] == '-' && (item[1] == ' ' || item[1] == '\t')) {
                        item = trim_ascii_ws(item.substr(1));
                    }
                    // Handle block `- id: foo` and inline flow `- { id: foo, ... }`.
                    if (!item.empty() && item.front() == '{' && item.back() == '}') {
                        const std::string_view inner = trim_ascii_ws(item.substr(1, item.size() - 2));
                        size_t p = 0;
                        while (p < inner.size()) {
                            size_t comma = inner.find(',', p);
                            const std::string_view pair = trim_ascii_ws(
                                comma == std::string_view::npos ? inner.substr(p) : inner.substr(p, comma - p));
                            if (parse_yaml_mapping_line(pair, key, rest) && key == "id" &&
                                parse_yaml_scalar(rest) == opts.model_id) {
                                last_provider_has_model = true;
                            }
                            if (comma == std::string_view::npos) break;
                            p = comma + 1;
                        }
                    } else if (parse_yaml_mapping_line(item, key, rest) && key == "id") {
                        if (parse_yaml_scalar(rest) == opts.model_id) {
                            last_provider_has_model = true;
                        }
                    }
                }
            }
        }
    }

    // P2-1: extract any foreign provider entries accidentally placed inside Extensa's markers.
    auto extract_foreign_inside_omp_block = [&]() -> std::vector<std::string> {
        std::vector<std::string> foreign;
        if (!has_block) return foreign;
        bool in_own_provider = false;
        for (size_t i = begin_idx + 1; i < end_idx; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') {
                if (!in_own_provider && !foreign.empty()) foreign.push_back(lines[i]);
                continue;
            }
            const size_t ind = count_leading_spaces(lines[i]);
            std::string key;
            std::string_view rest;
            if (ind == provider_indent && parse_yaml_mapping_line(t, key, rest)) {
                in_own_provider = (key == opts.provider_id);
                if (!in_own_provider) foreign.push_back(lines[i]);
            } else if (!in_own_provider) {
                foreign.push_back(lines[i]);
            }
        }
        while (!foreign.empty() && trim_ascii_ws(foreign.back()).empty()) foreign.pop_back();
        return foreign;
    };

    const std::string oai_url = ensure_v1_url(opts.base_url);

    if (opts.mode == Mode::Check) {
        res.configured = provider_seen && last_provider_url == oai_url &&
                         last_provider_api == "openai-completions" && last_provider_has_model;
        res.ok = res.configured;
        res.message = res.configured
            ? ("omp is configured for Extensa in " + res.target_path)
            : ("omp is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        if (!has_block) {
            res.ok = true;
            res.message = "No Extensa block found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!opts.force && !managed_url.empty() && managed_url != oai_url) {
            res.error = "provider '" + opts.provider_id + "' points to '" + managed_url +
                        "' instead of '" + oai_url + "' in " + res.target_path + " (pass --force to remove)";
            return res;
        }
        const std::vector<std::string> foreign = extract_foreign_inside_omp_block();
        lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx),
                    lines.begin() + static_cast<std::ptrdiff_t>(end_idx + 1));
        if (!foreign.empty()) {
            lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx), foreign.begin(), foreign.end());
        }
        // If `providers:` now has no entries under it, keep valid YAML (`providers: {}`).
        if (providers_line != kNpos && providers_line < lines.size()) {
            bool any_child = false;
            for (size_t i = providers_line + 1; i < lines.size(); ++i) {
                const std::string_view t = trim_ascii_ws(lines[i]);
                if (t.empty() || t.front() == '#') continue;
                if (count_leading_spaces(lines[i]) == 0 && lines[i][0] != '\t') break;
                any_child = true;
                break;
            }
            if (!any_child) {
                lines[providers_line] = "providers: {}";
            }
        }
        if (!write_file_atomic(target, join_lines(lines), res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa entry from " + res.target_path;
        return res;
    }

    res.preview = "providers:\n" + build_omp_yaml_block(opts, /*redact_secret=*/true, provider_indent);
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    if (providers_inline_unsupported) {
        res.error = "unsupported inline 'providers:' syntax in " + res.target_path +
                    " (convert it to a block mapping or edit manually)";
        return res;
    }
    if (unmanaged_provider_found) {
        res.error = "existing unmanaged provider '" + opts.provider_id + "' found in " + res.target_path +
                    " (remove it manually or use --provider <name>)";
        return res;
    }
    if (has_block && !opts.force && !managed_url.empty() && managed_url != oai_url) {
        res.error = "provider '" + opts.provider_id + "' already points to '" + managed_url +
                    "' in " + res.target_path + " (pass --force to overwrite or use --provider <name>)";
        return res;
    }
    if (has_block && !opts.force && !managed_api_key.empty() && managed_api_key != opts.api_key) {
        res.error = "provider '" + opts.provider_id + "' already sets apiKey in " + res.target_path +
                    " (pass --api-key matching it, or --force to overwrite)";
        return res;
    }

    const std::vector<std::string> block_lines =
        split_lines(build_omp_yaml_block(opts, /*redact_secret=*/false, provider_indent));
    if (has_block) {
        const std::vector<std::string> foreign = extract_foreign_inside_omp_block();
        lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx),
                    lines.begin() + static_cast<std::ptrdiff_t>(end_idx + 1));
        std::vector<std::string> replacement = foreign;
        replacement.insert(replacement.end(), block_lines.begin(), block_lines.end());
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx), replacement.begin(), replacement.end());
    } else if (providers_line != kNpos) {
        if (providers_inline_empty) {
            lines[providers_line] = "providers:";
        }
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(providers_insert_at),
                     block_lines.begin(), block_lines.end());
    } else {
        const size_t insert_pos = (doc_end_line != kNpos) ? doc_end_line : lines.size();
        std::vector<std::string> section;
        if (insert_pos > 0 && !trim_ascii_ws(lines[insert_pos - 1]).empty()) {
            section.push_back("");
        }
        section.push_back("providers:");
        section.insert(section.end(), block_lines.begin(), block_lines.end());
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(insert_pos), section.begin(), section.end());
    }

    if (!write_file_atomic(target, join_lines(lines), res.error)) return res;
    res.ok = true;
    res.configured = true;
    res.message = "Configured omp in " + res.target_path;
    return res;
}

SetupResult run_json_agent_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string raw;
    bool existed = false;
    if (!read_file_text(target, raw, existed, res.error)) return res;

    json::Value root = make_obj({});
    if (existed && !raw.empty()) {
        auto pr = json::parse(raw);
        if (!pr.ok || !pr.value.is_object()) {
            res.error = "existing config " + res.target_path + " is not a valid JSON object: " + pr.error;
            return res;
        }
        root = std::move(pr.value);
    }
    auto& root_obj = std::get<json::Object>(root.data);

    const std::string anth_url = strip_v1_url(opts.base_url);
    const std::string oai_url = ensure_v1_url(opts.base_url);

    if (opts.mode == Mode::Check) {
        bool ok = false;
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    const bool url_ok = p->get("baseUrl") && p->get("baseUrl")->as_string_or("") == oai_url;
                    const bool api_ok = p->get("api") && p->get("api")->as_string_or("") == "openai-completions";
                    bool model_ok = false;
                    if (const auto* mods = p->get("models"); mods && mods->is_array()) {
                        for (const auto& m : mods->as_array()) {
                            if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                                model_ok = true;
                                break;
                            }
                        }
                    }
                    ok = url_ok && api_ok && model_ok;
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object()) {
                const bool url_ok =
                    env->get("ANTHROPIC_BASE_URL") && env->get("ANTHROPIC_BASE_URL")->as_string_or("") == anth_url;
                const bool model_ok =
                    env->get("ANTHROPIC_MODEL") && env->get("ANTHROPIC_MODEL")->as_string_or("") == opts.model_id;
                const std::string cur_tok =
                    env->get("ANTHROPIC_AUTH_TOKEN") ? env->get("ANTHROPIC_AUTH_TOKEN")->as_string_or("") : "";
                const bool token_ok = opts.api_key_explicit ? (cur_tok == opts.api_key) : !cur_tok.empty();
                ok = url_ok && model_ok && token_ok;
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    const bool npm_ok =
                        p->get("npm") && p->get("npm")->as_string_or("") == "@ai-sdk/openai-compatible";
                    const bool url_ok = p->get("options") && p->get("options")->is_object() &&
                                        p->get("options")->get("baseURL") &&
                                        p->get("options")->get("baseURL")->as_string_or("") == oai_url;
                    const bool model_ok = p->get("models") && p->get("models")->is_object() &&
                                          p->get("models")->get(opts.model_id) &&
                                          p->get("models")->get(opts.model_id)->is_object();
                    ok = npm_ok && url_ok && model_ok;
                }
            }
        }
        res.configured = ok;
        res.ok = ok;
        res.message = ok
            ? (opts.agent + " is configured for Extensa in " + res.target_path)
            : (opts.agent + " is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        bool removed = false;
        std::string extra_note;
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (auto it = root_obj.find("providers"); it != root_obj.end() && it->second.is_object()) {
                auto& provs = std::get<json::Object>(it->second.data);
                if (auto pit = provs.find(opts.provider_id); pit != provs.end()) {
                    const std::string existing_url =
                        (pit->second.is_object() && pit->second.get("baseUrl"))
                            ? pit->second.get("baseUrl")->as_string_or("")
                            : "";
                    if (!opts.force && !existing_url.empty() && existing_url != oai_url) {
                        res.error = "provider '" + opts.provider_id + "' points to '" + existing_url +
                                    "' instead of '" + oai_url + "' (pass --force to remove)";
                        return res;
                    }
                    // Preserve sibling models and custom user fields under the same provider unless --force.
                    if (!opts.force && pit->second.is_object()) {
                        auto& pobj = std::get<json::Object>(pit->second.data);
                        bool has_custom_fields = false;
                        for (const auto& [k, _] : pobj) {
                            if (k != "baseUrl" && k != "api" && k != "apiKey" && k != "models") {
                                has_custom_fields = true;
                                break;
                            }
                        }
                        if (auto mit = pobj.find("models"); mit != pobj.end() && mit->second.is_array()) {
                            auto& arr = std::get<json::Array>(mit->second.data);
                            const size_t before = arr.size();
                            arr.erase(std::remove_if(arr.begin(), arr.end(), [&](const json::Value& m) {
                                          return m.is_object() && m.get("id") &&
                                                 m.get("id")->as_string_or("") == opts.model_id;
                                      }),
                                      arr.end());
                            removed = (arr.size() < before);
                            if (arr.empty() && removed && !has_custom_fields) {
                                provs.erase(pit);
                            }
                        } else if (!has_custom_fields) {
                            removed = (provs.erase(opts.provider_id) > 0);
                        } else {
                            // No `models` array, but custom user fields exist: remove only Extensa's
                            // matching fields and preserve the provider shell.
                            removed = (pobj.erase("baseUrl") > 0) || removed;
                            if (const auto ait = pobj.find("api");
                                ait != pobj.end() && ait->second.as_string_or("") == "openai-completions") {
                                pobj.erase(ait);
                                removed = true;
                            }
                            if (const auto kit = pobj.find("apiKey");
                                kit != pobj.end() && kit->second.as_string_or("") == opts.api_key) {
                                pobj.erase(kit);
                                removed = true;
                            }
                        }
                    } else {
                        removed = (provs.erase(opts.provider_id) > 0);
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (auto it = root_obj.find("env"); it != root_obj.end() && it->second.is_object()) {
                auto& env = std::get<json::Object>(it->second.data);
                const auto url_it = env.find("ANTHROPIC_BASE_URL");
                const std::string existing_url =
                    (url_it != env.end()) ? url_it->second.as_string_or("") : "";
                if (!opts.force && existing_url != anth_url) {
                    if (existing_url.empty()) {
                        res.ok = true;
                        res.message = "No Extensa ANTHROPIC_BASE_URL found in " + res.target_path +
                                      " (nothing to remove).";
                        return res;
                    }
                    res.error = "existing ANTHROPIC_BASE_URL ('" + existing_url + "') does not match '" +
                                anth_url + "' (pass --force to remove)";
                    return res;
                }
                removed = (env.erase("ANTHROPIC_BASE_URL") > 0) || removed;
                // B4e + P2-6: only remove ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL if they match Extensa's values
                // (or --force is passed), so pre-existing/customized user values are preserved, and warn when kept.
                std::string preserved;
                if (const auto tok_it = env.find("ANTHROPIC_AUTH_TOKEN"); tok_it != env.end()) {
                    const std::string cur_tok = tok_it->second.as_string_or("");
                    if (opts.force || cur_tok == opts.api_key) {
                        env.erase(tok_it);
                        removed = true;
                    } else if (!cur_tok.empty()) {
                        preserved += "ANTHROPIC_AUTH_TOKEN";
                    }
                }
                if (const auto mod_it = env.find("ANTHROPIC_MODEL"); mod_it != env.end()) {
                    const std::string cur_mod = mod_it->second.as_string_or("");
                    if (opts.force || cur_mod == opts.model_id) {
                        env.erase(mod_it);
                        removed = true;
                    } else if (!cur_mod.empty()) {
                        if (!preserved.empty()) preserved += ", ";
                        preserved += "ANTHROPIC_MODEL";
                    }
                }
                if (!preserved.empty()) {
                    extra_note = " (WARNING: preserved non-matching " + preserved +
                                 "; pass --api-key/--model or --force to remove them too)";
                }
            }
        } else if (opts.agent == "opencode") {
            if (auto it = root_obj.find("provider"); it != root_obj.end() && it->second.is_object()) {
                auto& provs = std::get<json::Object>(it->second.data);
                if (auto pit = provs.find(opts.provider_id); pit != provs.end()) {
                    std::string existing_url;
                    if (pit->second.is_object()) {
                        if (const auto* o = pit->second.get("options"); o && o->is_object() && o->get("baseURL")) {
                            existing_url = o->get("baseURL")->as_string_or("");
                        }
                    }
                    if (!opts.force && !existing_url.empty() && existing_url != oai_url) {
                        res.error = "provider '" + opts.provider_id + "' points to '" + existing_url +
                                    "' instead of '" + oai_url + "' (pass --force to remove)";
                        return res;
                    }
                    // Preserve sibling models and custom user fields/options under the same provider unless --force.
                    if (!opts.force && pit->second.is_object()) {
                        auto& pobj = std::get<json::Object>(pit->second.data);
                        bool has_custom_fields = false;
                        for (const auto& [k, v] : pobj) {
                            if (k != "npm" && k != "name" && k != "options" && k != "models") {
                                has_custom_fields = true;
                                break;
                            }
                            if (k == "options" && v.is_object()) {
                                for (const auto& [ok, _] : v.as_object()) {
                                    if (ok != "baseURL" && ok != "apiKey") {
                                        has_custom_fields = true;
                                        break;
                                    }
                                }
                                if (has_custom_fields) break;
                            }
                        }
                        if (auto mit = pobj.find("models"); mit != pobj.end() && mit->second.is_object()) {
                            auto& mobj = std::get<json::Object>(mit->second.data);
                            removed = (mobj.erase(opts.model_id) > 0);
                            if (mobj.empty() && removed && !has_custom_fields) {
                                provs.erase(pit);
                            }
                        } else if (!has_custom_fields) {
                            removed = (provs.erase(opts.provider_id) > 0);
                        } else {
                            // No `models` object, but custom user fields/options exist: remove only Extensa's
                            // matching fields and preserve the provider shell.
                            if (auto oit = pobj.find("options"); oit != pobj.end() && oit->second.is_object()) {
                                auto& oobj = std::get<json::Object>(oit->second.data);
                                removed = (oobj.erase("baseURL") > 0) || removed;
                                if (const auto kit = oobj.find("apiKey");
                                    kit != oobj.end() && kit->second.as_string_or("") == opts.api_key) {
                                    oobj.erase(kit);
                                    removed = true;
                                }
                            }
                            if (const auto nit = pobj.find("npm");
                                nit != pobj.end() && nit->second.as_string_or("") == "@ai-sdk/openai-compatible") {
                                pobj.erase(nit);
                                removed = true;
                            }
                            if (const auto namit = pobj.find("name");
                                namit != pobj.end() && namit->second.as_string_or("") == "Extensa (local)") {
                                pobj.erase(namit);
                                removed = true;
                            }
                        }
                    } else {
                        removed = (provs.erase(opts.provider_id) > 0);
                    }
                }
            }
        }
        if (!removed) {
            res.ok = true;
            res.message = "No Extensa entry found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!write_file_atomic(target, dump_json(root), res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa entry from " + res.target_path + extra_note;
        return res;
    }

    // P2-2: refuse to silently overwrite wrong-typed JSON containers (e.g. `"providers": [...]`, `"env": "x"`).
    if (opts.mode == Mode::Apply) {
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers")) {
                if (!provs->is_object()) {
                    res.error = "'providers' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                    return res;
                }
                if (const auto* p = provs->get(opts.provider_id)) {
                    if (!p->is_object()) {
                        res.error = "provider '" + opts.provider_id + "' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* mods = p->get("models"); mods && !mods->is_array()) {
                        res.error = "provider '" + opts.provider_id + ".models' in " + res.target_path +
                                    " is not a JSON array (refusing to overwrite)";
                        return res;
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && !env->is_object()) {
                res.error = "'env' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                return res;
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider")) {
                if (!provs->is_object()) {
                    res.error = "'provider' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                    return res;
                }
                if (const auto* p = provs->get(opts.provider_id)) {
                    if (!p->is_object()) {
                        res.error = "provider '" + opts.provider_id + "' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* o = p->get("options"); o && !o->is_object()) {
                        res.error = "provider '" + opts.provider_id + ".options' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* m = p->get("models"); m && !m->is_object()) {
                        res.error = "provider '" + opts.provider_id + ".models' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                }
            }
        }
    }

    // Conflict protection on Apply: refuse to silently overwrite conflicting URLs, API keys,
    // or customized model entries unless --force is given (P1-3, B4e).
    if (opts.mode == Mode::Apply && !opts.force) {
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* u = p->get("baseUrl")) {
                        const std::string cur = u->as_string_or("");
                        if (!cur.empty() && cur != oai_url) {
                            res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                        "' (pass --force to overwrite or use --provider <name>)";
                            return res;
                        }
                    }
                    if (const auto* a = p->get("api")) {
                        const std::string cur = a->as_string_or("");
                        if (!cur.empty() && cur != "openai-completions") {
                            res.error = "provider '" + opts.provider_id + "' already sets api='" + cur +
                                        "' in " + res.target_path + " (pass --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* k = p->get("apiKey")) {
                        const std::string cur = k->as_string_or("");
                        if (!cur.empty() && cur != opts.api_key) {
                            res.error = "provider '" + opts.provider_id + "' already sets apiKey in " +
                                        res.target_path + " (pass --api-key matching it, or --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* mods = p->get("models"); mods && mods->is_array()) {
                        const json::Value fresh_prov = build_pi_provider(opts, /*redact_secret=*/false);
                        const json::Value& expected_model = fresh_prov.get("models")->as_array()[0];
                        for (const auto& m : mods->as_array()) {
                            if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                                if (!json_values_equal(m, expected_model)) {
                                    res.error = "model '" + opts.model_id + "' under provider '" + opts.provider_id +
                                                "' already has custom settings in " + res.target_path +
                                                " (pass --force to overwrite)";
                                    return res;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object()) {
                if (const auto* u = env->get("ANTHROPIC_BASE_URL")) {
                    const std::string cur = u->as_string_or("");
                    if (!cur.empty() && cur != anth_url) {
                        res.error = "ANTHROPIC_BASE_URL is already set to '" + cur +
                                    "' in " + res.target_path + " (pass --force to overwrite)";
                        return res;
                    }
                }
                // B4e: refuse to silently overwrite pre-existing user ANTHROPIC_MODEL or ANTHROPIC_AUTH_TOKEN.
                if (const auto* m = env->get("ANTHROPIC_MODEL")) {
                    const std::string cur = m->as_string_or("");
                    if (!cur.empty() && cur != opts.model_id) {
                        res.error = "ANTHROPIC_MODEL is already set to '" + cur +
                                    "' in " + res.target_path + " (pass --force to overwrite)";
                        return res;
                    }
                }
                if (const auto* t = env->get("ANTHROPIC_AUTH_TOKEN")) {
                    const std::string cur = t->as_string_or("");
                    if (!cur.empty() && cur != opts.api_key) {
                        res.error = "ANTHROPIC_AUTH_TOKEN is already set in " + res.target_path +
                                    " (pass --force to overwrite)";
                        return res;
                    }
                }
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* npm = p->get("npm")) {
                        const std::string cur = npm->as_string_or("");
                        if (!cur.empty() && cur != "@ai-sdk/openai-compatible") {
                            res.error = "provider '" + opts.provider_id + "' already sets npm='" + cur +
                                        "' in " + res.target_path + " (pass --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* o = p->get("options"); o && o->is_object()) {
                        if (const auto* u = o->get("baseURL")) {
                            const std::string cur = u->as_string_or("");
                            if (!cur.empty() && cur != oai_url) {
                                res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                            "' (pass --force to overwrite or use --provider <name>)";
                                return res;
                            }
                        }
                        if (const auto* k = o->get("apiKey")) {
                            const std::string cur = k->as_string_or("");
                            if (!cur.empty() && cur != opts.api_key) {
                                res.error = "provider '" + opts.provider_id + "' already sets options.apiKey in " +
                                            res.target_path + " (pass --api-key matching it, or --force to overwrite)";
                                return res;
                            }
                        }
                    }
                    if (const auto* mods = p->get("models"); mods && mods->is_object()) {
                        if (const auto* existing_m = mods->get(opts.model_id)) {
                            const json::Value fresh_prov = build_opencode_provider(opts, /*redact_secret=*/false);
                            const json::Value* expected_m = fresh_prov.get("models")->get(opts.model_id);
                            if (expected_m && !json_values_equal(*existing_m, *expected_m)) {
                                res.error = "model '" + opts.model_id + "' under provider '" + opts.provider_id +
                                            "' already has custom settings in " + res.target_path +
                                            " (pass --force to overwrite)";
                                return res;
                            }
                        }
                    }
                }
            }
        }
    }

    // Build preview snippet (redacted) and mutated full JSON object, preserving sibling models
    // and custom nested fields on an existing matching provider.
    json::Value preview_snippet = make_obj({});
    if (opts.agent == "pi" || opts.agent == "omp") {
        auto& provs = ensure_object_field(root_obj, "providers");
        json::Value fresh = build_pi_provider(opts, /*redact_secret=*/false);
        auto& fresh_obj = std::get<json::Object>(fresh.data);
        auto& dst = ensure_object_field(provs, opts.provider_id);
        dst["baseUrl"] = std::move(fresh_obj["baseUrl"]);
        dst["api"] = std::move(fresh_obj["api"]);
        dst["apiKey"] = std::move(fresh_obj["apiKey"]);
        json::Value new_model = std::move(std::get<json::Array>(fresh_obj["models"].data)[0]);
        if (auto mit = dst.find("models"); mit != dst.end() && mit->second.is_array()) {
            auto& arr = std::get<json::Array>(mit->second.data);
            bool replaced = false;
            for (auto& m : arr) {
                if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                    m = new_model;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) arr.push_back(std::move(new_model));
        } else {
            dst["models"] = make_arr({std::move(new_model)});
        }
        json::Object pwrap;
        pwrap[opts.provider_id] = build_pi_provider(opts, /*redact_secret=*/true);
        json::Object top;
        top["providers"] = make_obj(std::move(pwrap));
        preview_snippet = make_obj(std::move(top));
    } else if (opts.agent == "claude-code") {
        auto& env = ensure_object_field(root_obj, "env");
        env["ANTHROPIC_BASE_URL"] = make_str(anth_url);
        env["ANTHROPIC_AUTH_TOKEN"] = make_str(opts.api_key);
        env["ANTHROPIC_MODEL"] = make_str(opts.model_id);
        json::Object eprev;
        eprev["ANTHROPIC_BASE_URL"] = make_str(anth_url);
        eprev["ANTHROPIC_AUTH_TOKEN"] = make_str(redact_key_for_preview(opts.api_key));
        eprev["ANTHROPIC_MODEL"] = make_str(opts.model_id);
        json::Object top;
        top["env"] = make_obj(std::move(eprev));
        preview_snippet = make_obj(std::move(top));
    } else if (opts.agent == "opencode") {
        auto& provs = ensure_object_field(root_obj, "provider");
        json::Value fresh = build_opencode_provider(opts, /*redact_secret=*/false);
        auto& fresh_obj = std::get<json::Object>(fresh.data);
        auto& dst = ensure_object_field(provs, opts.provider_id);
        dst["npm"] = std::move(fresh_obj["npm"]);
        dst["name"] = std::move(fresh_obj["name"]);
        auto& dst_opts = ensure_object_field(dst, "options");
        auto& fresh_opts = std::get<json::Object>(fresh_obj["options"].data);
        dst_opts["baseURL"] = std::move(fresh_opts["baseURL"]);
        dst_opts["apiKey"] = std::move(fresh_opts["apiKey"]);
        auto& dst_models = ensure_object_field(dst, "models");
        auto& fresh_models = std::get<json::Object>(fresh_obj["models"].data);
        dst_models[opts.model_id] = std::move(fresh_models[opts.model_id]);
        json::Object pwrap;
        pwrap[opts.provider_id] = build_opencode_provider(opts, /*redact_secret=*/true);
        json::Object top;
        top["provider"] = make_obj(std::move(pwrap));
        preview_snippet = make_obj(std::move(top));
    }

    res.preview = dump_json(preview_snippet);
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    if (!write_file_atomic(target, dump_json(root), res.error)) return res;
    res.ok = true;
    res.configured = true;
    res.message = "Configured " + opts.agent + " in " + res.target_path;
    return res;
}

void print_setup_usage() {
    std::fprintf(stderr,
        "Usage:\n"
        "  extensa setup --list\n"
        "  extensa setup <agent> [options]\n\n"
        "Agents: pi, omp, claude-code, codex, opencode\n\n"
        "Options:\n"
        "  --dry-run            Preview changes without writing (default; mutually exclusive with other mode flags)\n"
        "  --apply              Write config atomically (0600 on POSIX; refuses to overwrite conflicting entries unless --force)\n"
        "  --check              Verify Extensa wiring (exits 0 if configured, 1 otherwise)\n"
        "  --uninstall          Remove only the matching Extensa entry\n"
        "  --force              Allow overwriting or removing conflicting existing entries\n"
        "  --url <URL>          Extensa server URL (default: http://127.0.0.1:8087)\n"
        "  --model <ID>         Model ID advertised by extensa serve (default: qwen4-35b-a3b)\n"
        "  --provider <NAME>    Provider key for pi/omp/codex/opencode (default: extensa)\n"
        "  --api-key <KEY>      API key/token value (default: local-extensa)\n"
        "  --ctx <N>            Advertised context window (default: 131072)\n"
        "  --config-path <PATH> Override target config file path\n");
}

bool has_json_extension(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return ext == ".json";
}

bool parse_positive_u32(std::string_view s, uint32_t& out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto rc = std::from_chars(s.data(), s.data() + s.size(), v);
    if (rc.ec != std::errc{} || rc.ptr != s.data() + s.size() || v == 0 || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

}  // namespace

std::vector<AgentSpec> list_agents() {
    return {
        {"pi",          "Pi Coding Agent",  "OpenAI Chat Completions", ".pi/agent/models.json"},
        {"omp",         "Oh My Pi (omp)",   "OpenAI Chat Completions", ".omp/agent/models.yml"},
        {"claude-code", "Claude Code",      "Anthropic Messages",      ".claude/settings.json"},
        {"codex",       "Codex CLI",        "OpenAI Responses",        ".codex/config.toml"},
        {"opencode",    "OpenCode",         "OpenAI-Compatible",       ".config/opencode/opencode.json"},
    };
}

bool find_agent(std::string_view id, AgentSpec& out) {
    for (const auto& a : list_agents()) {
        if (a.id == id) {
            out = a;
            return true;
        }
    }
    return false;
}

std::string resolve_default_config_path(const AgentSpec& spec, std::string& err) {
    const char* home = std::getenv("HOME");
#ifdef _WIN32
    if (!home || !home[0]) home = std::getenv("USERPROFILE");
#endif
    if (!home || !home[0]) {
        err = "HOME environment variable is not set (use --config-path to specify target file)";
        return {};
    }
    return (fs::path(home) / spec.default_rel_path).string();
}

SetupResult run_agent_setup(const SetupOptions& opts) {
    SetupResult res;
    AgentSpec spec;
    if (!find_agent(opts.agent, spec)) {
        res.usage_error = true;
        res.error = "unknown agent '" + opts.agent + "' (use `extensa setup --list`)";
        return res;
    }
    if (!valid_identifier(opts.provider_id)) {
        res.usage_error = true;
        res.error = "invalid --provider name '" + opts.provider_id + "' (allowed: [A-Za-z0-9_-])";
        return res;
    }
    if (opts.base_url.empty() || has_control_chars(opts.base_url)) {
        res.usage_error = true;
        res.error = "--url must be non-empty and must not contain control characters";
        return res;
    }
    if (opts.model_id.empty() || has_control_chars(opts.model_id)) {
        res.usage_error = true;
        res.error = "--model must be non-empty and must not contain control characters";
        return res;
    }
    if (has_control_chars(opts.api_key)) {
        res.usage_error = true;
        res.error = "--api-key must not contain control characters";
        return res;
    }
    if (has_control_chars(opts.config_path_override)) {
        res.usage_error = true;
        res.error = "--config-path must not contain control characters";
        return res;
    }

    std::string target_str = opts.config_path_override;
    if (target_str.empty()) {
        target_str = resolve_default_config_path(spec, res.error);
        if (target_str.empty()) return res;
        if (opts.agent == "omp") {
            // omp 19.5+ reads models.yml and only migrates legacy models.json when models.yml is absent.
            const fs::path yml_path(target_str);
            const fs::path legacy_json = yml_path.parent_path() / "models.json";
            std::error_code ec1, ec2;
            const auto yml_st = fs::symlink_status(yml_path, ec1);
            const bool yml_present = !ec1 && fs::exists(yml_st);
            const auto json_st = fs::symlink_status(legacy_json, ec2);
            const bool json_present = !ec2 && fs::exists(json_st);
            if (!yml_present && json_present) {
                return run_json_agent_setup(opts, legacy_json);
            }
            return run_omp_yaml_setup(opts, yml_path);
        }
    }

    const fs::path target(target_str);
    if (opts.agent == "codex") {
        return run_codex_setup(opts, target);
    }
    if (opts.agent == "omp" && !has_json_extension(target)) {
        return run_omp_yaml_setup(opts, target);
    }
    return run_json_agent_setup(opts, target);
}

int run_setup_cli(int argc, char** argv) {
    if (argc < 3) {
        print_setup_usage();
        return 2;
    }

    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "-h" || a == "--help") {
            print_setup_usage();
            return 0;
        }
    }

    auto needs_value = [](std::string_view a) {
        return a == "--url" || a == "--model" || a == "--provider" ||
               a == "--api-key" || a == "--ctx" || a == "--config-path";
    };

    SetupOptions opts;
    bool saw_list = false;
    bool mode_set = false;
    std::string mode_flag;
    bool saw_value_opt = false;

    auto set_mode = [&](Mode m, const std::string& flag) -> bool {
        if (mode_set && opts.mode != m) {
            std::fprintf(stderr,
                         "extensa setup: conflicting mode flags '%s' and '%s' (choose only one of "
                         "--dry-run, --apply, --check, --uninstall)\n",
                         mode_flag.c_str(), flag.c_str());
            return false;
        }
        opts.mode = m;
        mode_set = true;
        mode_flag = flag;
        return true;
    };

    auto is_known_flag = [](std::string_view a) {
        return a == "-h" || a == "--help" || a == "--list" || a == "--dry-run" || a == "--apply" ||
               a == "--check" || a == "--uninstall" || a == "--force" || a == "--url" || a == "--model" ||
               a == "--provider" || a == "--api-key" || a == "--ctx" || a == "--config-path";
    };

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (needs_value(arg) &&
            (i + 1 >= argc || (arg != "--api-key" && is_known_flag(argv[i + 1])))) {
            std::fprintf(stderr, "extensa setup: missing value for '%s'\n", arg.c_str());
            print_setup_usage();
            return 2;
        }
        if (arg == "--list") {
            saw_list = true;
        } else if (arg == "--dry-run") {
            if (!set_mode(Mode::DryRun, arg)) return 2;
        } else if (arg == "--apply") {
            if (!set_mode(Mode::Apply, arg)) return 2;
        } else if (arg == "--check") {
            if (!set_mode(Mode::Check, arg)) return 2;
        } else if (arg == "--uninstall") {
            if (!set_mode(Mode::Uninstall, arg)) return 2;
        } else if (arg == "--force") {
            opts.force = true;
        } else if (arg == "--url") {
            opts.base_url = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--model") {
            opts.model_id = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--provider") {
            opts.provider_id = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--api-key") {
            opts.api_key = argv[++i];
            opts.api_key_explicit = true;
            saw_value_opt = true;
        } else if (arg == "--ctx") {
            const char* raw = argv[++i];
            uint32_t v = 0;
            if (!parse_positive_u32(raw, v)) {
                std::fprintf(stderr, "extensa setup: invalid --ctx '%s' (expected positive integer)\n", raw);
                return 2;
            }
            opts.context_window = v;
            saw_value_opt = true;
        } else if (arg == "--config-path") {
            opts.config_path_override = argv[++i];
            if (opts.config_path_override.empty()) {
                std::fprintf(stderr, "extensa setup: --config-path must not be empty\n");
                return 2;
            }
            saw_value_opt = true;
        } else if (!arg.empty() && arg[0] != '-' && opts.agent.empty()) {
            opts.agent = arg;
        } else {
            std::fprintf(stderr, "extensa setup: unknown option '%s'\n", arg.c_str());
            print_setup_usage();
            return 2;
        }
    }

    if (saw_list) {
        if (mode_set || !opts.agent.empty() || opts.force || saw_value_opt) {
            std::fprintf(stderr, "extensa setup: --list cannot be combined with agent or mode options\n");
            return 2;
        }
        std::printf("%-13s %-18s %-25s %s\n", "AGENT", "CLIENT", "PROTOCOL", "DEFAULT CONFIG");
        for (const auto& a : list_agents()) {
            std::printf("%-13s %-18s %-25s ~/%s\n",
                        a.id.c_str(), a.display_name.c_str(),
                        a.protocol.c_str(), a.default_rel_path.c_str());
        }
        return 0;
    }

    if (opts.agent.empty()) {
        std::fprintf(stderr, "extensa setup: missing <agent> name (try `extensa setup --list`)\n");
        return 2;
    }

    const SetupResult res = run_agent_setup(opts);
    if (!res.error.empty()) {
        std::fprintf(stderr, "extensa setup error: %s\n", res.error.c_str());
        return res.usage_error ? 2 : 1;
    }
    if (!res.message.empty()) {
        std::printf("%s\n", res.message.c_str());
    }
    if (!res.preview.empty() && opts.mode == Mode::DryRun) {
        std::printf("\n%s", res.preview.c_str());
    }
    return res.ok ? 0 : 1;
}

}  // namespace extensa::setup
