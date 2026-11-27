#pragma once

#include <memory>

namespace astx
{
// A Fourier transform of real samples, of one size that is a power of two. Making one allocates, so make them
// when preparing. Using one does not.
class Transform
{
public:
    explicit Transform (int order);
    ~Transform();

    int size() const { return length; }

    // `data` holds 2 * size() floats. Going in, the first size() are the samples. Coming out, the bins from 0 to
    // size() / 2 are pairs of real and imaginary parts, with e^(-i) forward, and what lies beyond them is not
    // to be read.
    void forward (float* data) const;

    // The reverse: bins 0 to size() / 2 going in, size() samples coming out, scaled so that forward and then
    // inverse gives back what went in.
    void inverse (float* data) const;

private:
    struct Engine;

    int length = 0;
    std::unique_ptr<Engine> engine;
};
}
