#include "MuEngine.h"

#include <algorithm>
#include <exception>
#include <iterator>
#include <map>
#include <optional>

#include "backend.h"
#include "pipeline.h"

namespace mu
{
struct Engine::Impl
{
    std::optional<muscriptor::TranscriptionModel> model;
    std::string path;
    bool backendReady = false;
};

Engine::Engine() : impl (std::make_unique<Impl>()) {}
Engine::~Engine() = default;

bool Engine::isLoaded (const std::string& p) const
{
    return impl->model.has_value() && impl->path == p;
}

void Engine::unload()
{
    impl->model.reset();
    impl->path.clear();
}

bool Engine::load (const std::string& p, std::string& error)
{
    if (isLoaded (p))
        return true;
    try
    {
        unload();
        if (! impl->backendReady)
        {
            muscriptor::backend_init ("ATM");
            impl->backendReady = true;
        }
        impl->model.emplace (muscriptor::TranscriptionModel::load_gguf (p));
        impl->path = p;
        return true;
    }
    catch (const std::exception& e)
    {
        unload();
        error = e.what();
        return false;
    }
    catch (...)
    {
        unload();
        error = "unknown error while loading the model";
        return false;
    }
}

namespace
{
// MIDI channels 1..16 without 10 (the drum channel), in the order they are handed out
constexpr int kPitchedChannels[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16 };
}

bool Engine::transcribe (const std::vector<float>& wav16k,
                         const std::function<bool()>& cancelled,
                         const std::function<void (double)>& progress,
                         std::vector<a2m::Note>& out,
                         std::string& error)
{
    out.clear();
    if (! impl->model.has_value())
    {
        error = "no model loaded";
        return false;
    }

    try
    {
        muscriptor::TranscribeOptions opts;
        opts.max_gen_len = 900;                 // a chunk that never ends (a rare model loop) must not run for minutes
        opts.no_eos_is_ok = true;
        opts.prelude_forcing = false;            // notes of the previous chunk are not handed on: one looping chunk must not spoil the rest
        opts.cancelled = cancelled;
        opts.progress = [&] (int done, int total) { if (progress) progress (total > 0 ? (double) done / (double) total : 0.0); };

        const auto notes = impl->model->transcribe_notes (wav16k, opts);

        // instruments -> MIDI channels: the most used instrument gets channel 1, and so on; drums always go to channel 10
        std::map<int, int> useCount;
        for (const auto& n : notes)
            if (! n.is_drum)
                ++useCount[n.program];
        std::vector<std::pair<int, int>> byUse (useCount.begin(), useCount.end());          // (program, count)
        std::stable_sort (byUse.begin(), byUse.end(), [] (const auto& a, const auto& b) { return a.second > b.second; });
        std::map<int, int> channelOf;
        for (size_t i = 0; i < byUse.size(); ++i)
            channelOf[byUse[i].first] = kPitchedChannels[std::min<size_t> (i, std::size (kPitchedChannels) - 1)];

        out.reserve (notes.size());
        for (const auto& n : notes)
        {
            a2m::Note o;
            o.startSec = n.onset;
            o.endSec = std::max<double> (n.offset, (double) n.onset + 0.02);
            o.pitch = std::clamp (n.pitch, 0, 127);
            o.velocity = 100;
            o.drum = n.is_drum;
            o.program = n.is_drum ? 0 : std::clamp (n.program, 0, 127);
            o.channel = n.is_drum ? 10 : channelOf[n.program];
            out.push_back (o);
        }
        std::stable_sort (out.begin(), out.end(), [] (const a2m::Note& a, const a2m::Note& b) { return a.startSec < b.startSec; });
        return true;
    }
    catch (const muscriptor::Cancelled&)
    {
        return false;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
    catch (...)
    {
        error = "unknown error while transcribing";
        return false;
    }
}
}
