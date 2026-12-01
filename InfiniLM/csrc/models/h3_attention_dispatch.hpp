#pragma once

#include <cstdio>
#include <cstdlib>

namespace infinilm::models {

inline bool log_h3_attention_dispatch(const char *component, const char *backend) {
    if (std::getenv("H3_LOG_ATTENTION_DISPATCH")) {
        std::fprintf(stderr, "H3_ATTENTION_DISPATCH %s %s\n", component, backend);
    }
    return true;
}

} // namespace infinilm::models
