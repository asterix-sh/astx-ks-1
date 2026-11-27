#pragma once

#include "Transform.h"

#include <memory>
#include <vector>

namespace astx
{
// What the key network listens to, 5 frames a second from mono audio at 44.1 kHz: the magnitude spectrum of 8192
// samples centred on the frame, summed into bands a quarter tone apart, six octaves from C1 (32.7 Hz to 2 kHz),
// and log-compressed. A quarter tone is finer than the spectrum low down, where a band is the spectrum read
// between its bins.
//
// Training shifts the pitch by moving the bands, so it asks for spare ones under and over (`margin`); in use
// none are asked for.
class KeyFeatures
{
public:
    static constexpr double sampleRate = 44100.0;
    static constexpr int hop = 8820;
    static constexpr double framesPerSecond = sampleRate / hop;
    static constexpr int bandsPerOctave = 24;
    static constexpr int bands = 6 * bandsPerOctave;

    // The most samples one push may give, and how many spare bands to make under and over.
    void prepare (int maxPush, int margin = 0);
    void reset();

    // How many numbers a frame is: `bands`, and the margin twice.
    int size() const noexcept { return (int) bandStart.size(); }

    void push (const float* samples, int count) noexcept;

    // The next whole frame, when enough has been pushed for it: writes size() numbers and says yes.
    bool next (float* frame) noexcept;

private:
    static constexpr int frameOrder = 13, frameSize = 1 << frameOrder;

    std::unique_ptr<Transform> transform;
    std::vector<float> window, samples, spectrum;

    // Each band's first bin and its weights, which run on from there.
    std::vector<int> bandStart;
    std::vector<std::vector<float>> bandWeights;

    long long firstSample = 0, received = 0, frame = 0;
};
}
