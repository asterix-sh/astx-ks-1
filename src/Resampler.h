#pragma once

#include <vector>

namespace astx
{
// Changes a stream's sample rate with a windowed-sinc filter that also keeps out what the new rate cannot hold.
// Everything is sized in prepare; process allocates nothing. At the same rate in and out it only copies.
class Resampler
{
public:
    // The most samples one call to process may be given.
    void prepare (double inputRate, double outputRate, int maxInput);

    // Forgets the samples heard, so the next one starts a fresh stream.
    void reset();

    // The most samples one call to process can give back.
    int maxOutput() const noexcept { return outputLimit; }

    // Takes up to maxInput samples, writes what can be worked out so far to `output`, and says how many.
    int process (const float* input, int count, float* output) noexcept;

private:
    float kernel (double offset) const noexcept;

    // Taps either side of the centre, in the slower of the two rates, and the kernel's steps between two samples.
    static constexpr int halfTaps = 16;
    static constexpr int phases = 256;

    bool same = true;
    double step = 1.0;
    int span = 0, outputLimit = 0;
    std::vector<float> table, history;
    int filled = 0;
    double position = 0.0;
};
}
