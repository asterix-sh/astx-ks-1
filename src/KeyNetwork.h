#pragma once

#include "ConvStack.h"
#include "KeyFeatures.h"

#include <array>
#include <cstddef>
#include <vector>

namespace astx
{
// The trained key network: six layers of convolutions over the bands and frames of KeyFeatures, the bands halved
// after every second one, then 24 scores for each frame, one for each major and minor key (C to B major, then C
// to B minor). training/train_key_network.py trains it and packs its weights.
//
// A frame's scores come out once the frames after it that they depend on have gone in: `context` frames later.
class KeyNetwork
{
public:
    static constexpr int keys = 24;
    static constexpr int inputs = KeyFeatures::bands;

    // How many maps the first layer makes: the others make a multiple of it.
    static constexpr int width = 16;

    // training/train_key_network.py has the same table, its maps as multiples of the width.
    static constexpr std::array<ConvStack::Shape, 6> shapes { { { width, 5, 5, false }, { width, 5, 5, true }, { 2 * width, 5, 5, false }, { 2 * width, 5, 5, true }, { 4 * width, 3, 3, false }, { 4 * width, 3, 3, true } } };

    // How many frames must follow a frame before its scores can be worked out.
    static constexpr int context = ConvStack::context (shapes);

    // How many floats a whole set of weights is.
    static constexpr size_t weightCount = ConvStack::weightCount (inputs, shapes, keys);

    // The weights as packed: `bytes` that are not a whole set leave the network unready.
    KeyNetwork (const void* weights, size_t bytes);

    bool ready() const noexcept { return ! parameters.empty(); }

    // Forgets the frames it has been given.
    void reset() noexcept { stack.reset(); }

    // One frame of `inputs` features. Says yes when that completes a frame's scores, and writes `keys` of them.
    bool push (const float* frame, float* scores) noexcept { return stack.push (frame, scores); }

private:
    std::vector<float> parameters;
    ConvStack stack;
};
}
