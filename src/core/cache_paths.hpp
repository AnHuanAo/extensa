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

inline std::string warm_cache_path(const std::string& model_dir, const std::string& expert_profile,
                                   WarmAccess access, WarmCacheEnv env = {}) {
    namespace fs = std::filesystem;
    if (!expert_profile.empty()) return expert_profile;

    fs::path root;
    if (env.xdg && fs::path(env.xdg).is_absolute()) root = env.xdg;
    else if (env.local && fs::path(env.local).is_absolute()) root = env.local;
    else if (env.home && fs::path(env.home).is_absolute()) root = fs::path(env.home) / ".cache";

    std::error_code ec;
    const auto model = fs::canonical(model_dir, ec);
    fs::path path;
    if (!root.empty() && !ec) {
        // Stable FNV-1a over the full path distinguishes same-named models and unifies aliases.
        uint64_t hash = 14695981039346656037ULL;
        for (unsigned char c : model.generic_string()) hash = (hash ^ c) * 1099511628211ULL;
        char suffix[24];
        std::snprintf(suffix, sizeof(suffix), "-%016llx.bin", static_cast<unsigned long long>(hash));
        auto name = model.filename().string().substr(0, 64);
        for (char& c : name) {
            if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') &&
                !(c >= '0' && c <= '9') && c != '_' && c != '-') c = '-';
        }
        path = root / "extensa" / "warm-cache" / (name + suffix);
    }

    if (access == WarmAccess::Read) {
        if (path.empty() || (!fs::exists(path, ec) && !ec)) {
            const auto legacy = fs::path(model_dir) / ".extensa-warm-cache.bin";
            if (fs::is_regular_file(legacy, ec)) {
                std::fprintf(stderr, "[extensa] using legacy warm profile: %s\n", legacy.string().c_str());
                return legacy.string();
            }
        }
    } else if (path.empty()) {
        std::fprintf(stderr, "[extensa] cannot resolve warm cache path, skipping save\n");
    } else {
        fs::create_directories(path.parent_path(), ec);
        if (ec) {
            std::fprintf(stderr, "[extensa] cannot create warm cache directory: %s\n", ec.message().c_str());
            return {};
        }
    }
    return path.string();
}

}  // namespace extensa
