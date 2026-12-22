// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Preserves existing user settings, writes atomically (temp + rename, 0600 on POSIX),
// and redacts non-default API keys in dry-run previews.

#include "extensa/core/agent_setup.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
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

std::string build_codex_block(const SetupOptions& opts, bool redact_secret) {
    const std::string begin_mark = "# >>> extensa-setup (" + opts.provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + opts.provider_id + ") <<<";
    std::ostringstream ss;
    ss << begin_mark << "\n"
       << "[model_providers." << opts.provider_id << "]\n"
       << "name = " << toml_escape("Extensa (local)") << "\n"
       << "base_url = " << toml_escape(ensure_v1_url(opts.base_url)) << "\n"
       << "wire_api = \"responses\"\n"
       << "env_key = \"EXTENSA_API_KEY\"\n"
       << "# Default model: " << opts.model_id
       << " (run: EXTENSA_API_KEY=" << redact_key_for_preview(opts.api_key)
       << " codex -c model_provider=" << opts.provider_id << " -m " << opts.model_id << ")\n"
       << end_mark << "\n";
    (void) redact_secret;
    return ss.str();
}

std::string strip_codex_block(const std::string& existing, const std::string& provider_id, bool& found) {
    const std::string begin_mark = "# >>> extensa-setup (" + provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + provider_id + ") <<<";
    found = false;
    const size_t pos_b = existing.find(begin_mark);
    if (pos_b == std::string::npos) return existing;
    const size_t pos_e = existing.find(end_mark, pos_b);
    if (pos_e == std::string::npos) return existing;
    found = true;
    size_t cut_end = pos_e + end_mark.size();
    if (cut_end < existing.size() && existing[cut_end] == '\r') ++cut_end;
    if (cut_end < existing.size() && existing[cut_end] == '\n') ++cut_end;
    size_t cut_start = pos_b;
    if (cut_start > 0 && existing[cut_start - 1] == '\n') {
        if (cut_start > 1 && existing[cut_start - 2] == '\n') --cut_start;
    }
    return existing.substr(0, cut_start) + existing.substr(cut_end);
}

SetupResult run_codex_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string existing;
    bool existed = false;
    if (!read_file_text(target, existing, existed, res.error)) return res;

    bool found = false;
    const std::string stripped = strip_codex_block(existing, opts.provider_id, found);
    const std::string block_real = build_codex_block(opts, /*redact_secret=*/false);
    const std::string block_prev = build_codex_block(opts, /*redact_secret=*/true);

    if (opts.mode == Mode::Check) {
        const std::string expected_url = "base_url = " + toml_escape(ensure_v1_url(opts.base_url));
        res.configured = found && existing.find(expected_url) != std::string::npos;
        res.ok = res.configured;
        res.message = res.configured
            ? ("codex is configured for Extensa at " + ensure_v1_url(opts.base_url))
            : ("codex is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        if (!found) {
            res.ok = true;
            res.message = "No Extensa block found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!write_file_atomic(target, stripped, res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa provider block from " + res.target_path;
        return res;
    }

    std::string next_content = stripped;
    if (!next_content.empty() && next_content.back() != '\n') next_content.push_back('\n');
    if (!next_content.empty()) next_content.push_back('\n');
    next_content += block_real;

    res.preview = block_prev;
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }
    if (!write_file_atomic(target, next_content, res.error)) return res;
    res.ok = true;
    res.configured = true;
    res.message = "Configured codex in " + res.target_path + "\n"
                  "Run: EXTENSA_API_KEY=" + redact_key_for_preview(opts.api_key) +
                  " codex -c model_provider=" + opts.provider_id + " -m " + opts.model_id;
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
                    ok = (p->get("baseUrl") && p->get("baseUrl")->as_string_or("") == oai_url);
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object()) {
                ok = (env->get("ANTHROPIC_BASE_URL") && env->get("ANTHROPIC_BASE_URL")->as_string_or("") == anth_url);
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* o = p->get("options"); o && o->is_object()) {
                        ok = (o->get("baseURL") && o->get("baseURL")->as_string_or("") == oai_url);
                    }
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
                    removed = (provs.erase(opts.provider_id) > 0);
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
                removed = (env.erase("ANTHROPIC_AUTH_TOKEN") > 0) || removed;
                removed = (env.erase("ANTHROPIC_MODEL") > 0) || removed;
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
                    removed = (provs.erase(opts.provider_id) > 0);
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
        res.message = "Removed Extensa entry from " + res.target_path;
        return res;
    }

    // Conflict protection on Apply: refuse to silently overwrite an unrelated non-Extensa URL unless --force.
    if (opts.mode == Mode::Apply && !opts.force) {
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object() && p->get("baseUrl")) {
                    const std::string cur = p->get("baseUrl")->as_string_or("");
                    if (!cur.empty() && cur != oai_url) {
                        res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                    "' (pass --force to overwrite or use --provider <name>)";
                        return res;
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object() && env->get("ANTHROPIC_BASE_URL")) {
                const std::string cur = env->get("ANTHROPIC_BASE_URL")->as_string_or("");
                if (!cur.empty() && cur != anth_url) {
                    res.error = "ANTHROPIC_BASE_URL is already set to '" + cur +
                                "' in " + res.target_path + " (pass --force to overwrite)";
                    return res;
                }
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* o = p->get("options"); o && o->is_object() && o->get("baseURL")) {
                        const std::string cur = o->get("baseURL")->as_string_or("");
                        if (!cur.empty() && cur != oai_url) {
                            res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                        "' (pass --force to overwrite or use --provider <name>)";
                            return res;
                        }
                    }
                }
            }
        }
    }

    // Build preview snippet (redacted) and mutated full JSON object.
    json::Value preview_snippet = make_obj({});
    if (opts.agent == "pi" || opts.agent == "omp") {
        auto& provs = ensure_object_field(root_obj, "providers");
        provs[opts.provider_id] = build_pi_provider(opts, /*redact_secret=*/false);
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
        provs[opts.provider_id] = build_opencode_provider(opts, /*redact_secret=*/false);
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
        "  --dry-run            Preview changes without writing (default)\n"
        "  --apply              Write config atomically (0600 on POSIX; refuses to overwrite conflicting URLs unless --force)\n"
        "  --check              Verify Extensa wiring (exits 0 if configured, 1 otherwise)\n"
        "  --uninstall          Remove only the matching Extensa entry\n"
        "  --force              Allow overwriting or removing an existing non-matching URL\n"
        "  --url <URL>          Extensa server URL (default: http://127.0.0.1:8087)\n"
        "  --model <ID>         Model ID advertised by extensa serve (default: qwen4-35b-a3b)\n"
        "  --provider <NAME>    Provider key for pi/omp/codex/opencode (default: extensa)\n"
        "  --api-key <KEY>      API key/token value (default: local-extensa)\n"
        "  --ctx <N>            Advertised context window (default: 131072)\n"
        "  --config-path <PATH> Override target config file path\n");
}

}  // namespace

std::vector<AgentSpec> list_agents() {
    return {
        {"pi",          "Pi Coding Agent",  "OpenAI Chat Completions", ".pi/agent/models.json"},
        {"omp",         "Oh My Pi (omp)",   "OpenAI Chat Completions", ".omp/agent/models.json"},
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
        res.error = "unknown agent '" + opts.agent + "' (use `extensa setup --list`)";
        return res;
    }
    if (!valid_identifier(opts.provider_id)) {
        res.error = "invalid --provider name '" + opts.provider_id + "' (allowed: [A-Za-z0-9_-])";
        return res;
    }
    if (opts.base_url.empty()) {
        res.error = "--url must not be empty";
        return res;
    }
    if (opts.model_id.empty()) {
        res.error = "--model must not be empty";
        return res;
    }

    std::string target_str = opts.config_path_override;
    if (target_str.empty()) {
        target_str = resolve_default_config_path(spec, res.error);
        if (target_str.empty()) return res;
    }

    const fs::path target(target_str);
    if (opts.agent == "codex") {
        return run_codex_setup(opts, target);
    }
    return run_json_agent_setup(opts, target);
}

int run_setup_cli(int argc, char** argv) {
    if (argc < 3) {
        print_setup_usage();
        return 1;
    }

    SetupOptions opts;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_setup_usage();
            return 0;
        } else if (arg == "--list") {
            std::printf("%-13s %-18s %-25s %s\n", "AGENT", "CLIENT", "PROTOCOL", "DEFAULT CONFIG");
            for (const auto& a : list_agents()) {
                std::printf("%-13s %-18s %-25s ~/%s\n",
                            a.id.c_str(), a.display_name.c_str(),
                            a.protocol.c_str(), a.default_rel_path.c_str());
            }
            return 0;
        } else if (arg == "--dry-run") {
            opts.mode = Mode::DryRun;
        } else if (arg == "--apply") {
            opts.mode = Mode::Apply;
        } else if (arg == "--check") {
            opts.mode = Mode::Check;
        } else if (arg == "--uninstall") {
            opts.mode = Mode::Uninstall;
        } else if (arg == "--force") {
            opts.force = true;
        } else if (arg == "--url" && i + 1 < argc) {
            opts.base_url = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            opts.model_id = argv[++i];
        } else if (arg == "--provider" && i + 1 < argc) {
            opts.provider_id = argv[++i];
        } else if (arg == "--api-key" && i + 1 < argc) {
            opts.api_key = argv[++i];
        } else if (arg == "--ctx" && i + 1 < argc) {
            const long v = std::atol(argv[++i]);
            if (v > 0) opts.context_window = static_cast<uint32_t>(v);
        } else if (arg == "--config-path" && i + 1 < argc) {
            opts.config_path_override = argv[++i];
        } else if (!arg.empty() && arg[0] != '-' && opts.agent.empty()) {
            opts.agent = arg;
        } else {
            std::fprintf(stderr, "extensa setup: unknown option '%s'\n", arg.c_str());
            print_setup_usage();
            return 1;
        }
    }

    if (opts.agent.empty()) {
        std::fprintf(stderr, "extensa setup: missing <agent> name (try `extensa setup --list`)\n");
        return 1;
    }

    const SetupResult res = run_agent_setup(opts);
    if (!res.error.empty()) {
        std::fprintf(stderr, "extensa setup error: %s\n", res.error.c_str());
        return 1;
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
