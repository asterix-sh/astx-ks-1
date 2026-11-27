#include "ConvStack.h"

#include <algorithm>

namespace astx
{
void ConvStack::build (int inputs, std::span<const Shape> shapes, int numbers, const float* weights)
{
    layers.assign (shapes.size(), {});
    const auto* at = weights;
    auto maps = 1, bands = inputs;

    for (size_t i = 0; i < shapes.size(); ++i)
    {
        auto& layer = layers[i];
        const auto& shape = shapes[i];
        layer.mapsIn = maps;
        layer.mapsOut = shape.maps;
        layer.bands = bands;
        layer.overBands = shape.overBands;
        layer.overFrames = shape.overFrames;
        layer.halve = shape.halve;
        layer.kernels = at;
        at += layer.mapsOut * layer.mapsIn * layer.overFrames * layer.overBands;
        layer.bias = at;
        at += layer.mapsOut;
        layer.held.assign ((size_t) (layer.overFrames * layer.mapsIn * bands), 0.0f);
        layer.made.assign ((size_t) (layer.mapsOut * bands), 0.0f);

        maps = layer.mapsOut;
        bands = shape.halve ? bands / 2 : bands;
    }

    outputs = numbers;
    lastSize = maps * bands;
    lastWeights = at;
    lastBias = at + outputs * lastSize;
}

void ConvStack::reset() noexcept
{
    for (auto& layer : layers)
        layer.newest = layer.count = 0;
}

bool ConvStack::feed (Layer& layer, const float* frame) noexcept
{
    const auto frameSize = layer.mapsIn * layer.bands;
    layer.newest = (layer.newest + 1) % layer.overFrames;
    std::copy (frame, frame + frameSize, layer.held.begin() + layer.newest * frameSize);

    if (++layer.count < layer.overFrames)
        return false;

    const auto bands = layer.bands;
    const auto* kernel = layer.kernels;

    for (int out = 0; out < layer.mapsOut; ++out)
    {
        auto* made = layer.made.data() + out * bands;
        std::fill (made, made + bands, layer.bias[out]);

        for (int in = 0; in < layer.mapsIn; ++in)
        {
            // The kernel's first frame is the oldest held, which is the one after the newest in the ring.
            for (int frameBack = 0; frameBack < layer.overFrames; ++frameBack)
            {
                const auto* from = layer.held.data() + ((layer.newest + 1 + frameBack) % layer.overFrames) * frameSize + in * bands;

                for (int tap = 0; tap < layer.overBands; ++tap)
                {
                    const auto weight = *kernel++;
                    const auto shift = tap - layer.overBands / 2;
                    const auto first = std::max (0, -shift), last = std::min (bands, bands - shift);

                    for (auto band = first; band < last; ++band)
                        made[band] += weight * from[band + shift];
                }
            }
        }

        for (int band = 0; band < bands; ++band)
            made[band] = std::max (0.0f, made[band]);

        if (layer.halve)
            for (int band = 0; band < bands / 2; ++band)
                made[band] = std::max (made[2 * band], made[2 * band + 1]);
    }

    // Halved, each map's bands were packed into the first half of its place: close the gaps between the maps.
    if (layer.halve)
        for (int out = 1; out < layer.mapsOut; ++out)
            std::copy (layer.made.begin() + out * bands, layer.made.begin() + out * bands + bands / 2, layer.made.begin() + out * (bands / 2));

    return true;
}

bool ConvStack::push (const float* frame, float* out) noexcept
{
    for (auto& layer : layers)
    {
        if (! feed (layer, frame))
            return false;

        frame = layer.made.data();
    }

    const auto* weight = lastWeights;

    for (int number = 0; number < outputs; ++number)
    {
        auto sum = lastBias[number];

        for (int i = 0; i < lastSize; ++i)
            sum += *weight++ * frame[i];

        out[number] = sum;
    }

    return true;
}
}
