// astx_ks: the ASTX-KS-1 key and scale model as a command-line program. ffmpeg and ffprobe (on the PATH) read
// the audio; everything else is in this folder.
//
//   astx_ks --key <file>...                    the key found, every ten seconds, as it would be heard live
//   astx_ks --key-features <folder> <file>...  the network's features with training's spare bands, as float32
//                                              rows in <folder>/<name>.f32
//   astx_ks --check                            holds this build's arithmetic to PyTorch's (KeyReference.h)
//
// The weights are weights/key_network.bin, or the file named by the ASTX_KS_WEIGHTS environment variable.

#include "KeyFeatures.h"
#include "KeyFinder.h"
#include "KeyReference.h"
#include "Resampler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace
{
using namespace astx;

constexpr std::array<const char*, 12> noteNames { "c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b" };

std::string words (const KeyEstimate& found)
{
    char text[64];
    std::snprintf (text, sizeof (text), "%s %s, %.2f", noteNames[(size_t) found.tonic], scaleNames[(size_t) found.scale], (double) found.confidence);
    return found.heard() ? text : "nothing";
}

std::string quoted (const std::string& path)
{
    std::string out = "'";

    for (const auto c : path)
        out += c == '\'' ? std::string ("'\\''") : std::string (1, c);

    return out + "'";
}

std::vector<char> bytesOf (const std::string& path)
{
    std::ifstream in (path, std::ios::binary);
    return { std::istreambuf_iterator<char> (in), std::istreambuf_iterator<char>() };
}

struct Audio
{
    double sampleRate = 0.0;
    std::vector<float> mono;
};

// The file's own sample rate, and its channels averaged; no samples if ffprobe or ffmpeg failed on it.
Audio read (const std::string& path)
{
    Audio audio;

    if (auto* probe = popen (("ffprobe -v error -select_streams a:0 -show_entries stream=sample_rate -of csv=p=0 " + quoted (path)).c_str(), "r"))
    {
        char line[64] = {};

        if (fgets (line, sizeof (line), probe) != nullptr)
            audio.sampleRate = std::atof (line);

        if (pclose (probe) != 0)
            audio.sampleRate = 0.0;
    }

    if (audio.sampleRate <= 0.0)
        return audio;

    if (auto* pipe = popen (("ffmpeg -nostdin -v error -i " + quoted (path) + " -ac 1 -f f32le -").c_str(), "r"))
    {
        std::array<float, 65536> block;

        for (size_t got; (got = fread (block.data(), sizeof (float), block.size(), pipe)) > 0;)
            audio.mono.insert (audio.mono.end(), block.begin(), block.begin() + (long) got);

        if (pclose (pipe) != 0)
            audio.mono.clear();
    }

    return audio;
}

// The finder's answer every `every` seconds through each file, heard from its start as it would be live, and once
// more at its end, so that a loop shorter than `every` seconds is answered too. 1 if any file could not be read.
template <typename Finder>
int answers (Finder& finder, int every, int count, char** paths)
{
    auto failed = 0;

    for (int i = 0; i < count; ++i)
    {
        const auto audio = read (paths[i]);

        if (audio.mono.empty())
        {
            std::cerr << paths[i] << ": cannot read it" << std::endl;
            failed = 1;
            continue;
        }

        finder.prepare (audio.sampleRate);
        std::cout << std::filesystem::path (paths[i]).filename().string() << std::endl;
        const auto second = (size_t) audio.sampleRate;

        for (size_t done = 0; done < audio.mono.size(); done += second)
        {
            const auto part = std::min (second, audio.mono.size() - done);

            for (size_t fed = 0; fed < part; fed += 1024)
                finder.push (audio.mono.data() + done + fed, (int) std::min<size_t> (1024, part - fed));

            // A short last part has not reached the mark its start is counted toward.
            const auto mark = part == second && (done / second) % (size_t) every == (size_t) every - 1;
            const auto last = done + part == audio.mono.size();

            if (mark || last)
            {
                char at[32];
                std::snprintf (at, sizeof (at), mark ? "%.0f" : "%.1f", mark ? (double) (done / second + 1) : (double) audio.mono.size() / audio.sampleRate);
                std::cout << "  " << at << " s: " << words (finder.estimate()) << std::endl;
            }
        }
    }

    return failed;
}

// The features of every file, as float32 rows in <folder>/<file's stem>.f32: what training reads. Nothing is
// written if two files share a stem, since one's features would stand under the other's name; 1 if any file could
// not be read or written.
template <typename Features, typename Prepare>
int dump (Prepare&& prepare, const std::filesystem::path& folder, int count, char** paths)
{
    constexpr auto chunk = 1024;
    const auto target = [&] (int i) { return folder / (std::filesystem::path (paths[i]).stem().string() + ".f32"); };

    for (int i = 0; i < count; ++i)
        for (int j = 0; j < i; ++j)
            if (target (i) == target (j))
            {
                std::cerr << paths[j] << " and " << paths[i] << " would both be written to " << target (i).string() << "; nothing written" << std::endl;
                return 1;
            }

    std::error_code error;
    std::filesystem::create_directories (folder, error);

    if (error)
    {
        std::cerr << folder.string() << ": " << error.message() << std::endl;
        return 1;
    }

    auto failed = 0;

    for (int i = 0; i < count; ++i)
    {
        const auto audio = read (paths[i]);

        if (audio.mono.empty())
        {
            std::cerr << paths[i] << ": cannot read it" << std::endl;
            failed = 1;
            continue;
        }

        Resampler resampler;
        resampler.prepare (audio.sampleRate, Features::sampleRate, chunk);
        std::vector<float> resampled ((size_t) resampler.maxOutput());

        Features features;
        std::vector<float> frame ((size_t) prepare (features, resampler.maxOutput()));
        std::ofstream out (target (i), std::ios::binary);

        for (size_t done = 0; out && done < audio.mono.size(); done += chunk)
        {
            features.push (resampled.data(), resampler.process (audio.mono.data() + done, (int) std::min<size_t> (chunk, audio.mono.size() - done), resampled.data()));

            while (features.next (frame.data()))
                out.write ((const char*) frame.data(), (std::streamsize) (frame.size() * sizeof (float)));
        }

        out.close();

        if (! out)
        {
            std::cerr << target (i).string() << ": cannot write it" << std::endl;
            std::filesystem::remove (target (i), error);
            failed = 1;
        }
    }

    return failed;
}

int keyFeatures (KeyFeatures& features, int maxPush)
{
    features.prepare (maxPush, KeyFeatures::bandsPerOctave / 2);
    return features.size();
}

// The made-up input training/train_key_network.py scores (`reference_input`), a frame at a time, and how far
// this build's scores are from PyTorch's.
int check (const std::vector<char>& weights)
{
    KeyNetwork network (weights.data(), weights.size());

    if (! network.ready() || reference::width != KeyNetwork::width)
    {
        std::cout << "the weights are not a whole set for this network" << std::endl;
        return 1;
    }

    std::array<float, KeyNetwork::inputs> row;
    std::array<float, KeyNetwork::keys> scores;
    auto answered = 0;
    auto worst = 0.0f;

    for (int frame = 0; frame < reference::frames; ++frame)
    {
        for (int band = 0; band < KeyNetwork::inputs; ++band)
            row[(size_t) band] = (float) (2.0 + 1.5 * std::sin (0.37 * frame + 0.11 * band) * std::cos (0.013 * frame * band + 0.5) + 0.5 * std::sin (0.9 * band));

        if (! network.push (row.data(), scores.data()))
            continue;

        for (int key = 0; key < KeyNetwork::keys; ++key)
            worst = std::max (worst, std::abs (scores[(size_t) key] - reference::scores[answered][key]));

        ++answered;
    }

    const auto passed = answered == reference::answers && worst < 1.0e-3f;
    std::cout << (passed ? "ok" : "FAILED") << ": " << answered << " frames scored, the furthest from PyTorch by " << worst << std::endl;
    return passed ? 0 : 1;
}
}

int main (int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "";
    const auto* chosen = std::getenv ("ASTX_KS_WEIGHTS");
    const auto weights = bytesOf (chosen != nullptr ? chosen : ASTX_WEIGHTS);

    if (mode == "--key" && argc > 2)
    {
        if (! KeyNetwork (weights.data(), weights.size()).ready())
        {
            std::cerr << "the weights did not load: set ASTX_KS_WEIGHTS or put them in weights/" << std::endl;
            return 1;
        }

        KeyFinder finder (weights.data(), weights.size());
        return answers (finder, 10, argc - 2, argv + 2);
    }

    if (mode == "--key-features" && argc > 3)
        return dump<KeyFeatures> (keyFeatures, argv[2], argc - 3, argv + 3);

    if (mode == "--check")
        return check (weights);

    std::cerr << "astx_ks --key <file>... | --key-features <folder> <file>... | --check" << std::endl;
    return 2;
}
