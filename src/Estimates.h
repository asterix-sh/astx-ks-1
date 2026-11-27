#pragma once

#include <array>
#include <cstddef>

namespace astx
{
// The kinds of scale a key can be in. A kind added here gets its name in scaleNames.
enum class Scale
{
    major,
    minor
};

inline constexpr std::array<const char*, 2> scaleNames { "major", "minor" };
static_assert (scaleNames.size() == (size_t) Scale::minor + 1, "every scale has its name");

// How sure an answer is: 0 is no answer at all, 1 is certain.
using Confidence = float;

// What the key finder believes: the key's tonic as a pitch class from C (0 to 11), and its scale.
struct KeyEstimate
{
    int tonic = 0;
    Scale scale = Scale::major;
    Confidence confidence = 0.0f;

    bool heard() const noexcept { return confidence > 0.0f; }
};

// The key with the same notes: A minor for C major, and back.
inline KeyEstimate relativeOf (const KeyEstimate& key) noexcept
{
    const auto minor = key.scale == Scale::minor;
    return { .tonic = (key.tonic + (minor ? 3 : 9)) % 12, .scale = minor ? Scale::major : Scale::minor, .confidence = key.confidence };
}
}
