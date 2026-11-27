// A plain radix-2 Fourier transform, with no dependencies.

#include "Transform.h"

#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

namespace astx
{
struct Transform::Engine
{
    explicit Engine (int size) : twiddles ((size_t) size / 2), work ((size_t) size)
    {
        for (size_t k = 0; k < twiddles.size(); ++k)
            twiddles[k] = std::polar (1.0, -2.0 * std::numbers::pi * (double) k / size);
    }

    // In place, e^(-i) forward and e^(+i) backward, unscaled.
    void run (bool backward)
    {
        const auto size = work.size();

        for (size_t i = 1, j = 0; i < size; ++i)
        {
            auto bit = size >> 1;

            for (; j & bit; bit >>= 1)
                j ^= bit;

            j ^= bit;

            if (i < j)
                std::swap (work[i], work[j]);
        }

        for (size_t span = 2; span <= size; span <<= 1)
        {
            const auto step = size / span;

            for (size_t start = 0; start < size; start += span)
            {
                for (size_t k = 0; k < span / 2; ++k)
                {
                    const auto turn = backward ? std::conj (twiddles[k * step]) : twiddles[k * step];
                    const auto low = work[start + k], high = work[start + k + span / 2] * turn;
                    work[start + k] = low + high;
                    work[start + k + span / 2] = low - high;
                }
            }
        }
    }

    std::vector<std::complex<double>> twiddles, work;
};

Transform::Transform (int order) : length (1 << order), engine (std::make_unique<Engine> (1 << order)) {}

Transform::~Transform() = default;

void Transform::forward (float* data) const
{
    for (int i = 0; i < length; ++i)
        engine->work[(size_t) i] = data[i];

    engine->run (false);

    for (int k = 0; k <= length / 2; ++k)
    {
        data[2 * k] = (float) engine->work[(size_t) k].real();
        data[2 * k + 1] = (float) engine->work[(size_t) k].imag();
    }
}

void Transform::inverse (float* data) const
{
    for (int k = 0; k <= length / 2; ++k)
        engine->work[(size_t) k] = { data[2 * k], data[2 * k + 1] };

    for (int k = length / 2 + 1; k < length; ++k)
        engine->work[(size_t) k] = std::conj (engine->work[(size_t) (length - k)]);

    engine->run (true);

    for (int i = 0; i < length; ++i)
        data[i] = (float) (engine->work[(size_t) i].real() / length);
}
}
