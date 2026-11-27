#include "KeyFinder.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace astx
{
namespace
{
// A frame whose bands average under this adds nothing: it is silence, or noise about 60 dB down.
constexpr float quietLevel = 0.05f;

// How long what was heard is remembered. Longer is surer, shorter follows a change of key sooner.
constexpr double fadeSeconds = 60.0;

// Frames between decisions, and how many must be scored before the first: a second, and three.
constexpr int decideEvery = 5, firstDecision = 15;

// How much higher another key's average score must be than the shown one's before it is shown instead.
constexpr double switchMargin = 0.2;

// How long it must have listened before it is as sure as the scores say, in frames (about ten seconds).
constexpr int fullFrames = 50;

int tonicOf (int key) { return key % 12; }
bool isMinor (int key) { return key >= 12; }

int relativeOf (int key)
{
    const auto relative = astx::relativeOf ({ .tonic = tonicOf (key), .scale = isMinor (key) ? Scale::minor : Scale::major });
    return relative.tonic + (relative.scale == Scale::minor ? 12 : 0);
}
}

KeyFinder::KeyFinder (const void* weights, size_t bytes) : network (weights, bytes) {}

void KeyFinder::prepare (double rate)
{
    hostRate = rate;
    resampler.prepare (rate, KeyFeatures::sampleRate, maxPush);
    resampled.assign ((size_t) resampler.maxOutput(), 0.0f);
    features.prepare (resampler.maxOutput());
    frame.assign ((size_t) features.size(), 0.0f);
    reset();
}

void KeyFinder::reset()
{
    resampler.reset();
    features.reset();
    network.reset();
    loud.fill (false);
    sum.fill (0.0);
    weight = 0.0;
    framesScored = sinceDecided = quietFrames = 0;
    current = {};
    why = ! network.ready() ? State::noNetwork : hostRate < lowestRate ? State::rateTooLow : State::listening;
}

void KeyFinder::push (const float* input, int count)
{
    if (why == State::noNetwork || why == State::rateTooLow)
        return;

    for (int done = 0; done < count;)
    {
        const auto part = std::min (maxPush, count - done);
        features.push (resampled.data(), resampler.process (input + done, part, resampled.data()));
        done += part;

        while (features.next (frame.data()))
        {
            hear (frame.data());

            if (++sinceDecided >= decideEvery)
            {
                sinceDecided = 0;
                decide();
            }
        }
    }
}

// One frame into the network, and the scores it completes into the average.
void KeyFinder::hear (const float* heard)
{
    std::rotate (loud.begin(), loud.begin() + 1, loud.end());
    loud.back() = std::accumulate (heard, heard + features.size(), 0.0f) > quietLevel * (float) features.size();

    if (! loud.back())
        ++quietFrames;

    std::array<float, KeyNetwork::keys> scores;

    if (! network.push (heard, scores.data()) || ! loud[loud.size() / 2])
        return;

    const auto fade = std::exp (-1.0 / (KeyFeatures::framesPerSecond * fadeSeconds));

    for (size_t key = 0; key < sum.size(); ++key)
        sum[key] = sum[key] * fade + scores[key];

    weight = weight * fade + 1.0;
    ++framesScored;
}

// The key with the highest average score, and how sure the scores are of it.
void KeyFinder::decide()
{
    const auto quietNow = quietFrames * 2 > decideEvery;
    quietFrames = 0;

    if (quietNow || framesScored < firstDecision)
    {
        why = current.heard() ? (quietNow ? State::quiet : State::found) : State::listening;
        return;
    }

    const auto best = (int) (std::max_element (sum.begin(), sum.end()) - sum.begin());
    auto shown = current.heard() ? current.tonic + (current.scale == Scale::minor ? 12 : 0) : best;

    if ((sum[(size_t) best] - sum[(size_t) shown]) / weight > switchMargin)
        shown = best;

    // The scores as chances, as the network was trained to give them. The shown key's chance, with its relative's
    // counted out: the two share their notes, and telling them apart is left to the user.
    auto total = 0.0;

    for (int key = 0; key < KeyNetwork::keys; ++key)
        if (key != relativeOf (shown))
            total += std::exp ((sum[(size_t) key] - sum[(size_t) shown]) / weight);

    const auto confidence = 1.0 / total * std::min (1.0, (double) framesScored / fullFrames);

    current = { .tonic = tonicOf (shown), .scale = isMinor (shown) ? Scale::minor : Scale::major, .confidence = (Confidence) std::max (confidence, 0.001) };
    why = State::found;
}
}
