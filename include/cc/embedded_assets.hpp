#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cc {

struct EmbeddedAsset {
    const char* path = nullptr;
    const char* mime_type = nullptr;
    const uint8_t* data = nullptr;
    size_t size = 0;
};

// Finds an embedded web asset by normalized URL path (e.g. "/index.html", "/js/app.js").
// Returns nullptr if not found.
[[nodiscard]] const EmbeddedAsset* find_embedded_asset(std::string_view url_path) noexcept;

} // namespace cc
