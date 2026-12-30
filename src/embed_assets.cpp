#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string mime_for_ext(const std::string& ext) {
    if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
    if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".json") return "application/json; charset=utf-8";
    if (ext == ".svg") return "image/svg+xml";
    if (ext == ".png") return "image/png";
    if (ext == ".wasm") return "application/wasm";
    return "application/octet-stream";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <out_cpp> <web_root> [files...]\n";
        return 2;
    }

    const std::filesystem::path out_path = argv[1];
    const std::filesystem::path web_root = argv[2];
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::cerr << "Failed to open output file: " << out_path << "\n";
        return 1;
    }

    out << "#include \"cc/embedded_assets.hpp\"\n\n"
        << "namespace cc {\nnamespace {\n\n";

    struct Entry {
        std::string url_path;
        std::string mime;
        std::string sym;
        size_t size;
    };
    std::vector<Entry> entries;

    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        std::filesystem::path fpath;
        std::string url;
        const size_t eq_pos = arg.find('=');
        if (!arg.empty() && arg[0] == '/' && eq_pos != std::string::npos) {
            if (eq_pos == 0 || eq_pos + 1 >= arg.size()) {
                std::cerr << "Invalid explicit asset mapping: " << arg << "\n";
                return 1;
            }
            url = arg.substr(0, eq_pos);
            fpath = arg.substr(eq_pos + 1);
        } else {
            fpath = arg;
            std::filesystem::path rel = std::filesystem::relative(fpath, web_root);
            url = "/" + rel.generic_string();
        }
        std::ifstream in(fpath, std::ios::binary);
        if (!in) {
            std::cerr << "Failed to read asset: " << fpath << "\n";
            return 1;
        }
        std::vector<uint8_t> bytes(
            (std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>()
        );

        std::string sym = "kAssetData_" + std::to_string(i - 3);
        std::string mime = mime_for_ext(fpath.extension().string());

        out << "alignas(8) const uint8_t " << sym << "[] = {\n";
        for (size_t b = 0; b < bytes.size(); ++b) {
            if (b % 16 == 0) out << "    ";
            out << static_cast<unsigned int>(bytes[b]) << ",";
            if (b % 16 == 15 || b + 1 == bytes.size()) out << "\n";
        }
        if (bytes.empty()) {
            out << "    0\n";
        }
        out << "};\n\n";

        entries.push_back(Entry{url, mime, sym, bytes.size()});
    }

    out << "const EmbeddedAsset kEmbeddedAssets[] = {\n";
    for (const auto& e : entries) {
        out << "    {\"" << e.url_path << "\", \"" << e.mime << "\", "
            << e.sym << ", " << e.size << "U},\n";
    }
    out << "};\n\n} // namespace\n\n"
        << "const EmbeddedAsset* find_embedded_asset(std::string_view url_path) noexcept {\n"
        << "    if (url_path == \"/\") {\n"
        << "        url_path = \"/index.html\";\n"
        << "    }\n"
        << "    for (const auto& a : kEmbeddedAssets) {\n"
        << "        if (url_path == a.path) {\n"
        << "            return &a;\n"
        << "        }\n"
        << "    }\n"
        << "    return nullptr;\n"
        << "}\n\n} // namespace cc\n";

    return out.good() ? 0 : 1;
}
