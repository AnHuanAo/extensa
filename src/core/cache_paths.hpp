#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace extensa {

enum class WarmAccess { Read, Write };

struct WarmCacheEnv {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
    const char* local = std::getenv("LOCALAPPDATA");
#else
    const char* home = std::getenv("HOME");
    const char* local = nullptr;
#endif
};

// Shared per-user cache root for every extensa cache (warm profiles, prefix cache, expert store fallback).
// Only absolute roots count: $XDG_CACHE_HOME (any platform), then %LOCALAPPDATA% (Windows), then
// $HOME/.cache or %USERPROFILE%\.cache. Returns an empty path when nothing absolute is configured.
inline std::filesystem::path extensa_cache_root(const WarmCacheEnv& env = {}) {
    namespace fs = std::filesystem;
    if (env.xdg && fs::path(env.xdg).is_absolute()) return env.xdg;
    if (env.local && fs::path(env.local).is_absolute()) return env.local;
    if (env.home && fs::path(env.home).is_absolute()) return fs::path(env.home) / ".cache";
    return {};
}

// create_directories(dir) and restrict every directory it creates at or below `root`/extensa to the
// owner (0700, POSIX). Existing user-managed directories keep their permissions.
inline bool create_private_cache_dirs(const std::filesystem::path& dir, std::error_code& ec) {
    namespace fs = std::filesystem;
    ec.clear();
    fs::path missing;
    for (fs::path p = dir; !p.empty() && !fs::exists(p, ec) && !ec; p = p.parent_path()) {
        missing = p;
        if (p == p.parent_path()) break;
    }
    if (ec) return false;
    fs::create_directories(dir, ec);
    if (ec) return false;
#ifndef _WIN32
    if (!missing.empty()) {
        for (fs::path p = dir;; p = p.parent_path()) {
            std::error_code pec;
            fs::permissions(p, fs::perms::owner_all, fs::perm_options::replace, pec);
            if (p == missing || p == p.parent_path()) break;
        }
    }
#endif
    return true;
}

// Profile key: canonical model dir plus optional LoRA adapter dir. Adapters route experts differently,
// so each (model, adapter) pair keeps its own profile. Empty `lora_dir` keeps the pre-LoRA file name.
inline std::string warm_cache_path(const std::string& model_dir, const std::string& expert_profile,
                                   WarmAccess access, WarmCacheEnv env = {}, const std::string& lora_dir = {}) {
    namespace fs = std::filesystem;
    if (!expert_profile.empty()) return expert_profile;

    const fs::path root = extensa_cache_root(env);
    std::error_code ec;
    const auto model = fs::canonical(model_dir, ec);
    fs::path path;
    if (!root.empty() && !ec) {
        const auto sanitize = [](std::string name, size_t max_len) {
            name = name.substr(0, max_len);
            for (char& c : name) {
                if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') &&
                    !(c >= '0' && c <= '9') && c != '_' && c != '-') c = '-';
            }
            return name;
        };
        std::string key = model.generic_string();
        auto name = sanitize(model.filename().string(), 64);
        if (!lora_dir.empty()) {
            std::error_code lec;
            fs::path lora = fs::canonical(lora_dir, lec);
            if (lec) lora = fs::absolute(lora_dir, lec).lexically_normal();
            key.push_back('\0');
            key += lora.generic_string();
            name += "_" + sanitize(lora.filename().string(), 32);
        }
        // Stable FNV-1a over the full key distinguishes same-named models and unifies aliases.
        uint64_t hash = 14695981039346656037ULL;
        for (unsigned char c : key) hash = (hash ^ c) * 1099511628211ULL;
        char suffix[24];
        std::snprintf(suffix, sizeof(suffix), "-%016llx.bin", static_cast<unsigned long long>(hash));
        path = root / "extensa" / "warm-cache" / (name + suffix);
    }

    const auto legacy = fs::path(model_dir) / ".extensa-warm-cache.bin";
    if (access == WarmAccess::Read) {
        if (path.empty() || (!fs::exists(path, ec) && !ec)) {
            if (fs::is_regular_file(legacy, ec)) {
                std::fprintf(stderr, "[extensa] using legacy warm profile: %s\n", legacy.string().c_str());
                return legacy.string();
            }
        }
    } else if (path.empty()) {
        std::fprintf(stderr, "[extensa] cannot resolve warm cache path, skipping save\n");
    } else {
        if (!create_private_cache_dirs(path.parent_path(), ec)) {
            std::fprintf(stderr, "[extensa] cannot create warm cache directory: %s\n", ec.message().c_str());
            return {};
        }
        // First save after migration: seed the new profile from the legacy one so the merge keeps its
        // hit history instead of restarting decay from zero. The legacy file is left in place.
        if (!fs::exists(path, ec) && !ec && fs::is_regular_file(legacy, ec)) {
            std::error_code cec;
            fs::copy_file(legacy, path, fs::copy_options::skip_existing, cec);
        }
    }
    return path.string();
}

}  // namespace extensa
