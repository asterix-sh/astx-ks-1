#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace astx
{
// Layers of convolutions over the bands and frames of a spectrogram, each followed by a floor at zero, then a few
// numbers for each frame made from everything the last layer holds: the part our trained networks share.
//
// Every layer looks a few frames back and none ahead of what it has, so frames go in one at a time and each layer
// keeps only the frames its kernel spans. A frame's numbers come out once the frames after it that they depend on
// have gone in: `context` frames later. Past either end of the bands there is nothing, as in training.
class ConvStack
{
public:
    // A layer: how many maps it makes, its kernel over bands and over frames, and whether the bands are halved
    // after it (the larger of each two kept).
    struct Shape
    {
        int maps, overBands, overFrames;
        bool halve;
    };

    // How many frames must follow a frame before its numbers can be worked out.
    static constexpr int context (std::span<const Shape> shapes)
    {
        auto frames = 0;

        for (const auto& shape : shapes)
            frames += shape.overFrames - 1;

        return frames;
    }

    // How many floats the weights are: each layer's kernels [out][in][frame][band] and biases, then the numbers'
    // [number][map][band] and biases.
    static constexpr size_t weightCount (int inputs, std::span<const Shape> shapes, int outputs)
    {
        size_t count = 0;
        auto maps = 1, bands = inputs;

        for (const auto& shape : shapes)
        {
            count += (size_t) (shape.maps * maps * shape.overFrames * shape.overBands + shape.maps);
            maps = shape.maps;
            bands = shape.halve ? bands / 2 : bands;
        }

        return count + (size_t) (outputs * maps * bands + outputs);
    }

    // `weights` holds weightCount floats, which must stay where they are for as long as the stack is used.
    void build (int inputs, std::span<const Shape> shapes, int outputs, const float* weights);

    // Forgets the frames it has been given.
    void reset() noexcept;

    // One frame of `inputs` numbers. Says yes when that completes a frame's `outputs` numbers, and writes them.
    bool push (const float* frame, float* out) noexcept;

private:
    struct Layer
    {
        int mapsIn = 0, mapsOut = 0, bands = 0, overBands = 0, overFrames = 0;
        bool halve = false;
        const float* kernels = nullptr; // [mapsOut][mapsIn][overFrames][overBands]
        const float* bias = nullptr;    // [mapsOut]

        // The last overFrames frames it was given, each [mapsIn][bands], in a ring; and the frame it makes.
        std::vector<float> held, made;
        int newest = 0, count = 0;
    };

    // Gives a layer a frame. Says yes when it could make one, left in `made`.
    static bool feed (Layer&, const float* frame) noexcept;

    std::vector<Layer> layers;
    const float* lastWeights = nullptr; // [outputs][maps][bands]
    const float* lastBias = nullptr;
    int outputs = 0, lastSize = 0;
};
}
