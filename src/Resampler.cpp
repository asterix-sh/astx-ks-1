#include "Resampler.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace astx
{
void Resampler::prepare (double inputRate, double outputRate, int maxInput)
{
    same = std::abs (inputRate - outputRate) < 1.0e-6;
    step = inputRate / outputRate;
    outputLimit = (int) std::ceil (maxInput / step) + 2;

    // Lowered a little below the slower rate's Nyquist, so the window's skirt stays under it.
    const auto cutoff = 0.95 * std::min (1.0, 1.0 / step);
    span = (int) std::ceil (halfTaps / cutoff);

    table.assign ((size_t) (span * phases + 2), 0.0f);

    for (size_t i = 0; i < table.size(); ++i)
    {
        const auto offset = (double) i / phases;
        const auto x = std::numbers::pi * cutoff * offset;
        const auto sinc = i == 0 ? 1.0 : std::sin (x) / x;
        const auto edge = std::min (1.0, offset / span);
        const auto blackman = 0.42 + 0.5 * std::cos (std::numbers::pi * edge) + 0.08 * std::cos (2.0 * std::numbers::pi * edge);
        table[i] = (float) (cutoff * sinc * blackman);
    }

    history.assign ((size_t) (2 * span + maxInput + 2), 0.0f);
    reset();
}

void Resampler::reset()
{
    std::fill (history.begin(), history.end(), 0.0f);
    filled = span;
    position = span;
}

float Resampler::kernel (double offset) const noexcept
{
    const auto at = std::abs (offset) * phases;
    const auto below = (size_t) at;

    if (below + 1 >= table.size())
        return 0.0f;

    const auto fraction = (float) (at - (double) below);
    return table[below] + fraction * (table[below + 1] - table[below]);
}

int Resampler::process (const float* input, int count, float* output) noexcept
{
    if (same)
    {
        std::copy (input, input + count, output);
        return count;
    }

    std::copy (input, input + count, history.data() + filled);
    filled += count;

    auto made = 0;

    while ((int) position + span < filled)
    {
        const auto centre = (int) position;
        auto sum = 0.0f;

        for (auto k = centre - span + 1; k <= centre + span; ++k)
            sum += history[(size_t) k] * kernel (position - k);

        output[made++] = sum;
        position += step;
    }

    // What no output will reach again goes, so the history never outgrows what prepare gave it.
    if (const auto spent = (int) position - span + 1; spent > 0)
    {
        std::copy (history.begin() + spent, history.begin() + filled, history.begin());
        filled -= spent;
        position -= spent;
    }

    return made;
}
}
