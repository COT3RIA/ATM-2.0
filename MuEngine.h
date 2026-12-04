#pragma once
// The note engine: MuScriptor (https://github.com/muscriptor/muscriptor, Kyutai / Mirelo) running in the C++ port
// muscriptor.cpp (MIT) on top of ggml. The model weights are CC BY-NC 4.0 (non-commercial), see THIRD_PARTY_NOTICES.md.
//
// This header hides all engine headers, so the plugin code does not need ggml on its include path.

#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "PitchToMidi.h"

namespace mu
{
class Engine
{
public:
    Engine();
    ~Engine();

    // Loads the weights (a .gguf file). Keeps them in memory until another model is loaded.
    bool load (const std::string& ggufPath, std::string& error);
    bool isLoaded (const std::string& ggufPath) const;
    void unload();

    // wav16k: mono audio at 16000 Hz. progress gets 0..1. Returns false when cancelled or on an error
    // (error stays empty when it was cancelled). The notes come out sorted by start time, with the MIDI channel set.
    bool transcribe (const std::vector<float>& wav16k,
                     const std::function<bool()>& cancelled,
                     const std::function<void (double)>& progress,
                     std::vector<a2m::Note>& notes,
                     std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
