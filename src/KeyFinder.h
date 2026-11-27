#pragma once

#include "Estimates.h"
#include "KeyFeatures.h"
#include "KeyNetwork.h"
#include "Resampler.h"

#include <array>
#include <vector>

namespace astx
{
// Listens to a mono signal and says what key it is in, a block at a time. Nothing is allocated after prepare,
// so it can run live; in a plugin, run it on a thread of its own and not the audio thread.
//
// The audio goes to 44.1 kHz and into the network's features, 5 frames a second. The network scores the 24 keys
// for every frame; the scores are averaged over about the last minute, so a change of key is followed and a
// passing chord is not, and the key with the highest average is the answer.
class KeyFinder
{
public:
    // Why the key is what it is.
    enum class State
    {
        listening, // not yet heard enough
        rateTooLow, // the host's rate is under 11,025 Hz
        noNetwork, // the built-in weights did not load
        quiet, // nothing playing now, or nothing with a key; the answer before stands
        found
    };

    // The network's packed weights (see KeyNetwork).
    KeyFinder (const void* weights, size_t bytes);

    // Before the first push, and whenever the sample rate changes. Everything it needs is sized here.
    void prepare (double sampleRate);

    // Forgets everything heard, as when the user asks it to listen afresh.
    void reset();

    void push (const float* samples, int count);

    // The key as it stands, or one with no confidence until it has an answer.
    KeyEstimate estimate() const { return current; }
    State state() const { return why; }

private:
    void hear (const float* frame);
    void decide();

    static constexpr double lowestRate = 11025.0;
    static constexpr int maxPush = 1024;

    double hostRate = 48000.0;

    Resampler resampler;
    KeyFeatures features;
    KeyNetwork network;
    std::vector<float> resampled, frame;

    // Whether each of the last frames was loud enough to count, newest last: a frame's scores come out
    // `context` frames after it went in, and count only if the middle of what they were worked out from was.
    std::array<bool, KeyNetwork::context + 1> loud {};

    // The scores so far, older ones faded, and how many frames' worth that is.
    std::array<double, KeyNetwork::keys> sum {};
    double weight = 0.0;
    int framesScored = 0, sinceDecided = 0, quietFrames = 0;

    KeyEstimate current;
    State why = State::listening;
};
}
