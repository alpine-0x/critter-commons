#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cc {

enum class BiologicalSex : uint8_t {
    Hermaphrodite = 0,
    Male = 1,
    Female = 2,
    Count = 3
};

enum class SocialRole : uint8_t {
    Solitary = 0,
    Follower = 1,
    Juvenile = 2,
    Hunter = 3,
    Alpha = 4,
    Count = 5
};

enum class VisionSocialRelation : uint8_t {
    None = 0,         // Non-creature or neutral
    Kin = 1,          // Same family_id or direct parent/offspring
    Groupmate = 2,    // Same group_id (non-alpha)
    Alpha = 3,        // Group Alpha or high-dominance conspecific rival
    PreyOrThreat = 4, // Non-groupmate target (or active pack target)
};

enum class SocialLinkType : uint8_t {
    FamilyBond = 1,    // Juvenile -> Living Parent
    PackHunt = 2,      // Pack Hunter -> Shared Prey Target
    DominanceSpar = 3, // Active Sparring Rivals
    ParentalFeed = 4,  // Active Parent -> Juvenile Provisioning
};

constexpr uint8_t kSocialActivitySparring = 1U << 0;
constexpr uint8_t kSocialActivityFeeding = 1U << 1;

[[nodiscard]] constexpr bool are_sexes_compatible(BiologicalSex a, BiologicalSex b) noexcept {
    if (a == BiologicalSex::Hermaphrodite || b == BiologicalSex::Hermaphrodite) {
        return true;
    }
    return (a == BiologicalSex::Male && b == BiologicalSex::Female) ||
           (a == BiologicalSex::Female && b == BiologicalSex::Male);
}

[[nodiscard]] inline float compute_intrinsic_dominance(
    float mass,
    float weapon_score,
    float armor_score,
    float hp_frac,
    bool age_mature,
    BiologicalSex sex,
    float dominance_drive,
    float sexual_dimorphism
) noexcept {
    const float safe_mass = (std::isfinite(mass) && mass > 0.0f) ? mass : 1.0f;
    const float safe_wep = (std::isfinite(weapon_score) && weapon_score > 0.0f) ? weapon_score : 0.0f;
    const float safe_arm = (std::isfinite(armor_score) && armor_score > 0.0f) ? armor_score : 0.0f;
    const float safe_hp = std::isfinite(hp_frac) ? std::clamp(hp_frac, 0.0f, 1.0f) : 0.0f;
    const float safe_drive = std::isfinite(dominance_drive) ? std::clamp(dominance_drive, 0.0f, 1.0f) : 0.0f;
    const float safe_dim = std::isfinite(sexual_dimorphism) ? std::clamp(sexual_dimorphism, 0.0f, 1.0f) : 0.0f;

    const float base = std::sqrt(safe_mass) * 1.45f + safe_wep * 1.65f + safe_arm * 0.90f;
    const float health_mult = 0.45f + 0.55f * safe_hp;
    const float maturity_mult = age_mature ? 1.0f : 0.45f;
    const float drive_mult = 0.70f + 0.60f * safe_drive;
    float dim_mult = 1.0f;
    if (sex == BiologicalSex::Male) {
        dim_mult = 1.0f + 0.28f * safe_dim;
    } else if (sex == BiologicalSex::Female) {
        dim_mult = 1.0f - 0.12f * safe_dim;
    }
    const float score = base * health_mult * maturity_mult * drive_mult * dim_mult;
    return std::isfinite(score) ? std::max(0.0f, score) : 0.0f;
}

[[nodiscard]] constexpr const char* sex_name(BiologicalSex s) noexcept {
    switch (s) {
        case BiologicalSex::Hermaphrodite: return "Hermaphrodite";
        case BiologicalSex::Male: return "Male";
        case BiologicalSex::Female: return "Female";
        case BiologicalSex::Count: break;
    }
    return "Hermaphrodite";
}

[[nodiscard]] constexpr const char* social_role_name(SocialRole r) noexcept {
    switch (r) {
        case SocialRole::Solitary: return "Solitary";
        case SocialRole::Follower: return "Follower";
        case SocialRole::Juvenile: return "Juvenile";
        case SocialRole::Hunter: return "Hunter";
        case SocialRole::Alpha: return "Alpha";
        case SocialRole::Count: break;
    }
    return "Solitary";
}

} // namespace cc
