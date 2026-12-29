#pragma once

#include "cc/genetics.hpp"
#include "cc/simulation.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cc {

constexpr uint32_t kGenomeMagic = 0x4E474343U; // "CCGN" little-endian
constexpr uint32_t kWorldMagic = 0x44574343U;  // "CCWD" little-endian
constexpr uint32_t kGenomeFormatVersion = 2U;
constexpr uint32_t kWorldFormatVersion = 2U;

struct GenomeFileData {
    Genome genome{};
    uint32_t species_id = 0;
    uint32_t generation = 0;
    std::string name;
};

// In-memory binary serialization & deserialization for .ccgenome files.
[[nodiscard]] std::vector<uint8_t> serialize_genome(const GenomeFileData& data);
[[nodiscard]] bool deserialize_genome(
    const uint8_t* bytes,
    size_t size,
    GenomeFileData& out,
    std::string* err = nullptr
);

// File I/O helpers for .ccgenome files.
[[nodiscard]] bool save_genome_file(
    const std::string& path,
    const GenomeFileData& data,
    std::string* err = nullptr
);
[[nodiscard]] bool load_genome_file(
    const std::string& path,
    GenomeFileData& out,
    std::string* err = nullptr
);

// In-memory binary serialization & deserialization for .ccworld full simulation snapshots.
[[nodiscard]] std::vector<uint8_t> serialize_world(const Simulation& sim);
[[nodiscard]] std::unique_ptr<Simulation> deserialize_world(
    const uint8_t* bytes,
    size_t size,
    std::string* err = nullptr,
    std::optional<uint32_t> thread_override = std::nullopt
);

// File I/O helpers for .ccworld snapshots.
[[nodiscard]] bool save_world_file(
    const std::string& path,
    const Simulation& sim,
    std::string* err = nullptr
);
[[nodiscard]] std::unique_ptr<Simulation> load_world_file(
    const std::string& path,
    std::string* err = nullptr,
    std::optional<uint32_t> thread_override = std::nullopt
);

} // namespace cc
