#pragma once

#include "extensa/core/radix_prefix_cache.hpp"

namespace extensa {

// The latest eligible completed text prompt remains useful even when generation
// has created a deeper checkpoint. Its identity is independent of RAM pins.
void track_disk_prompt(DiskPrefixCache& disk, const std::vector<int32_t>& tokens);
bool flush_disk_prompt(RadixPrefixCache& ram, DiskPrefixCache& disk, std::string& err, bool& saved);

}  // namespace extensa
