#include "PluginProcessor.h"
#include "MuEngine.h"
#include "Lang.h"
#include <BinaryData.h>
#include "PluginEditor.h"

//==============================================================================
juce::AudioProcessorValueTreeState::ParameterLayout AudioToMidiProcessor::createLayout()
{
    using namespace juce;
    AudioProcessorValueTreeState::ParameterLayout l;

    l.add (std::make_unique<AudioParameterChoice> (ParameterID { ids::model, 1 }, "Model", StringArray { "Small", "Medium" }, 0));
    l.add (std::make_unique<AudioParameterFloat> (ParameterID { ids::minNoteMs, 1 }, "Min note length",
                                                  NormalisableRange<float> (0.0f, 1000.0f, 1.0f), 0.0f));
    l.add (std::make_unique<AudioParameterInt> (ParameterID { ids::velocity, 1 }, "Velocity", 1, 127, 100));
    l.add (std::make_unique<AudioParameterInt> (ParameterID { ids::minPitch, 1 }, "Lowest note", 0, 127, 0));
    l.add (std::make_unique<AudioParameterInt> (ParameterID { ids::maxPitch, 1 }, "Highest note", 0, 127, 127));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { ids::drums, 1 }, "Drums", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { ids::sfx, 1 }, "ATM SFX", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { ids::startZero, 1 }, "Start MIDI at 0", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { ids::split, 1 }, "Split instruments", true));
    return l;
}

//==============================================================================
AudioToMidiProcessor::AudioToMidiProcessor()
    : AudioProcessor (BusesProperties()
                        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
                        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "STATE", createLayout()),
      engine (std::make_unique<mu::Engine>())
{
    loadSfx();

    for (auto* id : { ids::model, ids::minNoteMs, ids::velocity, ids::minPitch, ids::maxPitch, ids::drums, ids::startZero })
        apvts.addParameterListener (id, this);

    midiFolderPath = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
                         .getChildFile ("ATM").getFullPathName();

    startTimerHz (20);
}

void AudioToMidiProcessor::loadSfx()
{
#if ATM_HAS_SFX
    juce::WavAudioFormat wav;
    auto in = std::make_unique<juce::MemoryInputStream> (BinaryData::sfx_money_counter_wav,
                                                         (size_t) BinaryData::sfx_money_counter_wavSize, false);
    if (std::unique_ptr<juce::AudioFormatReader> r { wav.createReaderFor (in.release(), true) })
    {
        sfxBuffer.setSize ((int) r->numChannels, (int) r->lengthInSamples);
        r->read (&sfxBuffer, 0, (int) r->lengthInSamples, 0, true, true);
        sfxBuffer.applyGain (0.5f);                 // the source file is normalised to 0 dB: keep it polite
        sfxRate = r->sampleRate;
    }
#endif
}

AudioToMidiProcessor::~AudioToMidiProcessor()
{
    stopTimer();
    ++generation;                       // cancel running work
    pool.removeAllJobs (true, 30000);   // a running transcription stops at the next token

    for (auto* id : { ids::model, ids::minNoteMs, ids::velocity, ids::minPitch, ids::maxPitch, ids::drums, ids::startZero })
        apvts.removeParameterListener (id, this);
}

bool AudioToMidiProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto out = layouts.getMainOutputChannelSet();
    return (out == juce::AudioChannelSet::stereo() || out == juce::AudioChannelSet::mono())
           && layouts.getMainInputChannelSet() == out;
}

juce::AudioProcessorEditor* AudioToMidiProcessor::createEditor()
{
    return new AudioToMidiEditor (*this);
}

//==============================================================================
// Settings / status helpers
void AudioToMidiProcessor::setStatus (const StatusInfo& s)
{
    const juce::ScopedLock sl (infoLock);
    statusInfo = s;
}

juce::String AudioToMidiProcessor::getStatusText() const
{
    StatusInfo s;
    {
        const juce::ScopedLock sl (infoLock);
        s = statusInfo;
    }
    using lang::tr;
    switch (s.kind)
    {
        case StatusInfo::drop:        return tr ("Drop an audio file (MP3 / WAV / FLAC) onto the window");
        case StatusInfo::loading:     return tr ("Loading ") + s.file + "...";
        case StatusInfo::reanalysing: return tr ("Re-analysing...");
        case StatusInfo::cannotRead:  return tr ("Could not read ") + s.file;
        case StatusInfo::analysing:   return tr ("Analysing ") + s.file + "...";
        case StatusInfo::loadingModel:return tr ("Loading the model...");
        case StatusInfo::transcribing:return tr ("Transcribing ") + s.file + "  " + juce::String (s.percent) + "%";
        case StatusInfo::noModel:     return tr ("Model file not found: ") + s.file;
        case StatusInfo::modelError:  return tr ("Could not run the model: ") + s.file;
        case StatusInfo::tooShort:    return tr ("The audio is too short or silent");
        case StatusInfo::noFile:      return lang::notes (s.count) + " - " + tr ("could not write the MIDI file, check the MIDI folder");
        case StatusInfo::done:
            return lang::notes (s.count) + "  ->  " + s.file + "  |  "
                   + (s.bpm > 0.0 ? juce::String (s.bpm, 1).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + " BPM"
                                  : juce::String ("-- BPM"))
                   + (s.fromZero ? "  |  " + tr ("from 0") : juce::String());
    }
    return {};
}

juce::File AudioToMidiProcessor::getLastMidiFile() const
{
    const juce::ScopedLock sl (infoLock);
    return lastMidiFile;
}

juce::StringArray AudioToMidiProcessor::getDragFiles() const
{
    const juce::ScopedLock sl (infoLock);
    juce::StringArray out;
    const bool split = apvts.getRawParameterValue (ids::split)->load() > 0.5f;
    if (split)
        for (const auto& f : lastInstrumentFiles)
            if (f.existsAsFile())
                out.add (f.getFullPathName());
    if (out.isEmpty() && lastMidiFile.existsAsFile())          // a single instrument, or the option is off
        out.add (lastMidiFile.getFullPathName());
    return out;
}

//==============================================================================
// Model choice (the MODE key)
int AudioToMidiProcessor::getMode() const
{
    return apvts.getRawParameterValue (ids::model)->load() > 0.5f ? modeMedium : modeSmall;
}

void AudioToMidiProcessor::cycleMode()
{
    if (auto* p = apvts.getParameter (ids::model))
    {
        p->beginChangeGesture();
        p->setValueNotifyingHost (getMode() == modeSmall ? 1.0f : 0.0f);
        p->endChangeGesture();
    }
}

//==============================================================================
// Where the model files live: ATM installs them for all users; a copy next to the program or in the user's folder works too.
juce::Array<juce::File> AudioToMidiProcessor::modelSearchFolders()
{
    using juce::File;
    juce::Array<File> dirs;

    if (auto env = juce::SystemStats::getEnvironmentVariable ("ATM_MODEL_DIR", {}); env.isNotEmpty())
        dirs.add (File (env));

    dirs.add (File::getSpecialLocation (File::userApplicationDataDirectory).getChildFile ("COTERIA").getChildFile ("ATM").getChildFile ("models"));
    dirs.add (File::getSpecialLocation (File::commonApplicationDataDirectory).getChildFile ("COTERIA").getChildFile ("ATM").getChildFile ("models"));
    dirs.add (File::getSpecialLocation (File::currentExecutableFile).getSiblingFile ("models"));
    dirs.add (File::getSpecialLocation (File::currentExecutableFile).getParentDirectory().getParentDirectory().getChildFile ("Resources").getChildFile ("models"));
   #if JUCE_LINUX
    dirs.add (File::getSpecialLocation (File::userHomeDirectory).getChildFile (".local/share/COTERIA/ATM/models"));
    dirs.add (File ("/usr/share/COTERIA/ATM/models"));
    dirs.add (File ("/usr/local/share/COTERIA/ATM/models"));
   #endif
    return dirs;
}

juce::File AudioToMidiProcessor::findModelFile (int which) const
{
    const juce::String size = which == modeMedium ? "medium" : "small";
    for (const auto& dir : modelSearchFolders())
    {
        if (! dir.isDirectory())
            continue;
        const auto exact = dir.getChildFile ("muscriptor-" + size + "-F16.gguf");
        if (exact.existsAsFile())
            return exact;
        const auto any = dir.findChildFiles (juce::File::findFiles, false, "muscriptor-" + size + "*.gguf");
        if (any.size() > 0)
            return any.getFirst();
    }
    return {};
}

//==============================================================================
// Update notice
static juce::File settingsFile()
{
    return juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
               .getChildFile ("COTERIA").getChildFile ("ATM.settings");
}

static bool isNewerVersion (const juce::String& remote, const juce::String& local)
{
    auto a = juce::StringArray::fromTokens (remote.trim(), ".", "");
    auto b = juce::StringArray::fromTokens (local.trim(),  ".", "");
    for (int i = 0; i < juce::jmax (a.size(), b.size()); ++i)
    {
        const int x = i < a.size() ? a[i].getIntValue() : 0;
        const int y = i < b.size() ? b[i].getIntValue() : 0;
        if (x != y)
            return x > y;
    }
    return false;
}

bool AudioToMidiProcessor::getCheckUpdates() const
{
    juce::PropertiesFile::Options o;
    juce::PropertiesFile pf (settingsFile(), o);
    return pf.getBoolValue ("checkUpdates", true);
}

void AudioToMidiProcessor::setCheckUpdates (bool on)
{
    settingsFile().getParentDirectory().createDirectory();
    juce::PropertiesFile pf (settingsFile(), juce::PropertiesFile::Options());
    pf.setValue ("checkUpdates", on);
    pf.saveIfNeeded();
    if (! on)
        updateAvailable = false;
    else
        startUpdateCheck();
}

juce::String AudioToMidiProcessor::getLatestVersion() const
{
    const juce::ScopedLock sl (infoLock);
    return latestVersion;
}

void AudioToMidiProcessor::startUpdateCheck()
{
#ifdef ATM_UPDATE_URL
    static std::atomic<bool> running { false };
    if (! getCheckUpdates() || running.exchange (true))
        return;

    netPool.addJob ([this]
    {
        juce::String body;
        {
            auto opts = juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress)
                            .withConnectionTimeoutMs (4000);
            if (auto s = juce::URL (ATM_UPDATE_URL).createInputStream (opts))
                body = s->readEntireStreamAsString();
        }
        const auto json = juce::JSON::parse (body);
        const auto remote = json.getProperty ("version", {}).toString();
        if (remote.isNotEmpty() && isNewerVersion (remote, JucePlugin_VersionString))
        {
            { const juce::ScopedLock sl (infoLock); latestVersion = remote; }
            updateAvailable = true;
        }
        running = false;
    });
#endif
}

juce::File AudioToMidiProcessor::getBackgroundFile() const
{
    juce::PropertiesFile pf (settingsFile(), juce::PropertiesFile::Options());
    const auto p = pf.getValue ("background");
    return p.isEmpty() ? juce::File() : juce::File (p);
}

void AudioToMidiProcessor::setBackgroundFile (const juce::File& f)
{
    settingsFile().getParentDirectory().createDirectory();
    juce::PropertiesFile pf (settingsFile(), juce::PropertiesFile::Options());
    pf.setValue ("background", f.getFullPathName());
    pf.saveIfNeeded();
}

juce::File AudioToMidiProcessor::getMidiFolder() const
{
    const juce::ScopedLock sl (infoLock);
    return juce::File (midiFolderPath);
}

void AudioToMidiProcessor::setMidiFolder (const juce::File& folder)
{
    {
        const juce::ScopedLock sl (infoLock);
        midiFolderPath = folder.getFullPathName();
    }
    apvts.state.setProperty ("midiFolder", folder.getFullPathName(), nullptr);
}

bool AudioToMidiProcessor::hasAudio() const
{
    const juce::ScopedLock sl (dataLock);
    return audio16 != nullptr;
}

std::vector<a2m::Note> AudioToMidiProcessor::getNotesSnapshot() const
{
    const juce::SpinLock::ScopedLockType sl (noteLock);
    return notes;
}

//==============================================================================
// UI state (kept in the plugin state so it survives closing the window and reloading the project)
bool AudioToMidiProcessor::isDarkTheme() const
{
    return (bool) apvts.state.getProperty ("darkTheme", true);
}

void AudioToMidiProcessor::setDarkTheme (bool dark)
{
    apvts.state.setProperty ("darkTheme", dark, nullptr);
}

bool AudioToMidiProcessor::getSignPulse() const
{
    return (bool) apvts.state.getProperty ("signPulse", true);
}

void AudioToMidiProcessor::setSignPulse (bool on)
{
    apvts.state.setProperty ("signPulse", on, nullptr);
}

bool AudioToMidiProcessor::isResultStatus() const
{
    const juce::ScopedLock sl (infoLock);
    return statusInfo.kind == StatusInfo::done;
}

int AudioToMidiProcessor::getEyeStyle() const
{
    return juce::jlimit (0, 1, (int) apvts.state.getProperty ("eyeStyle", 0));
}

void AudioToMidiProcessor::setEyeStyle (int style)
{
    apvts.state.setProperty ("eyeStyle", juce::jlimit (0, 1, style), nullptr);
}

juce::Point<int> AudioToMidiProcessor::getEditorSize() const
{
    return { (int) apvts.state.getProperty ("editorW2", 0), (int) apvts.state.getProperty ("editorH2", 0) };
}

void AudioToMidiProcessor::setEditorSize (int w, int h)
{
    apvts.state.setProperty ("editorW2", w, nullptr);
    apvts.state.setProperty ("editorH2", h, nullptr);
}

//==============================================================================
// Conversion
void AudioToMidiProcessor::loadAudioFile (const juce::File& file)
{
    startJob (file, true);
}

void AudioToMidiProcessor::clearAll()
{
    ++generation;                                // cancels a running conversion
    dirtyCountdown = 0;
    playing = false;
    stopFlush = true;

    {
        const juce::ScopedLock sl (dataLock);
        audio16.reset();
        rawNotes.reset();
        audioFile = juce::File();
    }
    {
        const juce::SpinLock::ScopedLockType sl (noteLock);
        notes.clear();
    }
    {
        const juce::ScopedLock sl (infoLock);
        lastMidiFile = juce::File();
        lastInstrumentFiles.clear();
        keyInfo = {};
        statusInfo = StatusInfo();
    }
    totalSeconds = 0.0;
    detectedBpm = 0.0;
    tempoMode = 0;
    manualBpm = 0.0;
    tempoFromHost = false;
    busy = false;
    ++notesVersion;
}

void AudioToMidiProcessor::cycleTempoMode()
{
    if (detectedBpm.load() < 40.0)
        return;
    tempoMode = (tempoMode.load() + 1) % 3;
    ++notesVersion;                                 // refresh the readout
    if (hasAudio() && ! busy.load())
        requestReconvert();                         // without a DAW tempo the file is written in the track tempo
}

void AudioToMidiProcessor::setManualBpm (double bpm)
{
    manualBpm = (bpm >= 30.0 && bpm <= 300.0) ? bpm : 0.0;
    ++notesVersion;                                 // refresh the readout
    if (hasAudio() && ! busy.load())
        requestReconvert();
}

void AudioToMidiProcessor::requestReconvert()
{
    if (hasAudio())
        startJob ({}, false);
}

void AudioToMidiProcessor::requestRetranscribe()
{
    if (hasAudio())
        startJob ({}, false, true);
}

void AudioToMidiProcessor::startJob (const juce::File& file, bool decode, bool retranscribe)
{
    const int gen = ++generation;                 // cancels whatever is running
    busy = true;
    {
        StatusInfo si;
        si.kind = decode ? StatusInfo::loading : (retranscribe ? StatusInfo::loadingModel : StatusInfo::reanalysing);
        si.file = file.getFileName();
        setStatus (si);
    }

    pool.addJob ([this, file, decode, gen, retranscribe] { runConversion (file, decode, gen, retranscribe); });
}

void AudioToMidiProcessor::parameterChanged (const juce::String& id, float)
{
    if (id == ids::model)
        modelDirty = true;
    dirtyCountdown = 8;     // ~400 ms debounce, handled in timerCallback on the message thread
}

void AudioToMidiProcessor::timerCallback()
{
    int c = dirtyCountdown.load();
    if (c > 0)
    {
        dirtyCountdown = --c;
        if (c == 0)
        {
            if (modelDirty.exchange (false))
                requestRetranscribe();
            else
                requestReconvert();
        }
    }

    // the project tempo became known / changed: rewrite the .mid so it still lines up with the audio
    const double hb = hostBpm.load();
    if (hb >= 20.0 && std::abs (hb - midiBpm.load()) > 0.05 && hasAudio() && ! busy.load() && dirtyCountdown.load() == 0)
        requestReconvert();
}

std::shared_ptr<const AudioToMidiProcessor::AudioData>
AudioToMidiProcessor::decodeFile (const juce::File& file, const std::function<bool()>& cancelled)
{
    juce::AudioFormatManager fm;
    fm.registerBasicFormats();      // WAV, AIFF, FLAC, OGG and MP3 (JUCE_USE_MP3AUDIOFORMAT=1)

    std::unique_ptr<juce::AudioFormatReader> reader (fm.createReaderFor (file));
    if (reader == nullptr || reader->lengthInSamples <= 0 || reader->numChannels == 0)
        return nullptr;

    auto data = std::make_shared<AudioData>();
    data->sampleRate = reader->sampleRate;
    data->mono.resize ((size_t) reader->lengthInSamples);

    constexpr int chunk = 1 << 16;
    const int chans = (int) std::min<unsigned int> (reader->numChannels, 2u);
    juce::AudioBuffer<float> tmp (chans, chunk);

    for (juce::int64 pos = 0; pos < reader->lengthInSamples; pos += chunk)
    {
        if (cancelled())
            return nullptr;

        const int n = (int) std::min<juce::int64> (chunk, reader->lengthInSamples - pos);
        tmp.clear();
        reader->read (&tmp, 0, n, pos, true, chans > 1);

        for (int i = 0; i < n; ++i)
        {
            float v = 0.0f;
            for (int c = 0; c < chans; ++c)
                v += tmp.getSample (c, i);
            data->mono[(size_t) (pos + i)] = v / (float) chans;
        }
    }

    return data;
}

void AudioToMidiProcessor::runConversion (juce::File file, bool decode, int gen, bool retranscribe)
{
    auto cancelled = [this, gen] { return generation.load() != gen; };
    std::shared_ptr<const std::vector<float>> a16;
    std::shared_ptr<const std::vector<a2m::Note>> raw;

    if (decode)
    {
        auto data = decodeFile (file, cancelled);
        if (cancelled())
            return;

        if (data == nullptr)
        {
            { StatusInfo si; si.kind = StatusInfo::cannotRead; si.file = file.getFileName(); setStatus (si); }
            busy = false;
            return;
        }

        const double seconds = (double) data->mono.size() / data->sampleRate;
        { StatusInfo si; si.kind = StatusInfo::analysing; si.file = file.getFileName(); setStatus (si); }

        // the model hears the audio at 16 kHz; the tempo is read from the same audio at 22.05 kHz
        auto resampled = std::make_shared<std::vector<float>> (a2m::detail::resampleTo (data->mono, data->sampleRate, 16000.0));
        if (cancelled())
            return;
        const auto beatEnv = a2m::computeBeatEnvelope (a2m::detail::resampleTo (data->mono, data->sampleRate, (double) a2m::detail::kSampleRate));
        data.reset();                                   // free the raw audio
        if (cancelled())
            return;

        float peak = 0.0f;
        for (float v : *resampled)
            peak = std::max (peak, std::abs (v));
        if (resampled->size() < 16000 || peak < 1.0e-4f)
        {
            { StatusInfo si; si.kind = StatusInfo::tooShort; setStatus (si); }
            busy = false;
            return;
        }

        a16 = resampled;
        detectedBpm = a2m::estimateBpm (beatEnv);
        tempoMode = 0;
        manualBpm = 0.0;
        totalSeconds = seconds;
        const juce::ScopedLock sl (dataLock);
        audio16 = a16;
        rawNotes.reset();
        audioFile = file;
    }
    else
    {
        const juce::ScopedLock sl (dataLock);
        a16 = audio16;
        raw = rawNotes;
        file = audioFile;
    }

    if (a16 == nullptr)
    {
        busy = false;
        return;
    }

    // --- the model ---
    if (decode || retranscribe || raw == nullptr)
    {
        int which = getMode();
        auto modelFile = findModelFile (which);
        if (! modelFile.existsAsFile())
        {
            which = which == modeMedium ? (int) modeSmall : (int) modeMedium;          // the other model is better than none
            modelFile = findModelFile (which);
        }
        if (! modelFile.existsAsFile())
        {
            StatusInfo si;
            si.kind = StatusInfo::noModel;
            si.file = "muscriptor-" + juce::String (getMode() == modeMedium ? "medium" : "small") + "-F16.gguf";
            setStatus (si);
            busy = false;
            return;
        }

        { StatusInfo si; si.kind = StatusInfo::loadingModel; setStatus (si); }
        std::string err;
        if (! engine->load (modelFile.getFullPathName().toStdString(), err))
        {
            if (cancelled())
                return;
            StatusInfo si;
            si.kind = StatusInfo::modelError;
            si.file = juce::String (err);
            setStatus (si);
            busy = false;
            return;
        }
        if (cancelled())
            return;

        const auto shortName = file.getFileName();
        int lastPercent = -1;
        auto progress = [this, &lastPercent, shortName] (double p)
        {
            const int pc = juce::jlimit (0, 100, (int) std::lround (p * 100.0));
            if (pc != lastPercent)
            {
                lastPercent = pc;
                StatusInfo si;
                si.kind = StatusInfo::transcribing;
                si.file = shortName;
                si.percent = pc;
                setStatus (si);
            }
        };
        progress (0.0);

        std::vector<a2m::Note> notesOut;
        if (! engine->transcribe (*a16, cancelled, progress, notesOut, err))
        {
            if (cancelled())
                return;
            StatusInfo si;
            si.kind = StatusInfo::modelError;
            si.file = juce::String (err);
            setStatus (si);
            busy = false;
            return;
        }
        raw = std::make_shared<const std::vector<a2m::Note>> (std::move (notesOut));
        const juce::ScopedLock sl (dataLock);
        rawNotes = raw;
    }

    if (cancelled())
        return;

    // --- filters (fast): drums, length, pitch range, velocity ---
    const double minLen = apvts.getRawParameterValue (ids::minNoteMs)->load() / 1000.0;
    const int vel = juce::jlimit (1, 127, (int) std::lround (apvts.getRawParameterValue (ids::velocity)->load()));
    const int lo = (int) std::lround (apvts.getRawParameterValue (ids::minPitch)->load());
    const int hi = (int) std::lround (apvts.getRawParameterValue (ids::maxPitch)->load());
    const bool withDrums = apvts.getRawParameterValue (ids::drums)->load() > 0.5f;

    std::vector<a2m::Note> result;
    result.reserve (raw->size());
    for (auto n : *raw)
    {
        if (n.drum ? ! withDrums
                   : (n.pitch < lo || n.pitch > hi))
            continue;
        if (n.endSec - n.startSec < minLen)
            continue;
        n.velocity = vel;
        result.push_back (n);
    }

    // optional: the first note starts exactly at the zero of the grid (instead of keeping the position it has in the audio)
    const bool startAtZero = apvts.getRawParameterValue (ids::startZero)->load() > 0.5f;
    if (startAtZero && ! result.empty())
    {
        double first = result.front().startSec;
        for (const auto& n : result)
            first = std::min (first, n.startSec);
        for (auto& n : result)
        {
            n.startSec -= first;
            n.endSec   -= first;
        }
    }

    const auto midiFile = writeMidi (result, file);
    const auto count = result.size();

    std::vector<a2m::Note> pitched;                     // the key comes from the pitched notes only
    for (const auto& n : result)
        if (! n.drum)
            pitched.push_back (n);
    const auto key = a2m::estimateKey (pitched);

    {
        const juce::SpinLock::ScopedLockType sl (noteLock);
        notes.swap (result);
    }
    {
        const juce::ScopedLock sl (infoLock);
        keyInfo = key;
    }
    ++notesVersion;

    {
        const juce::ScopedLock sl (infoLock);
        lastMidiFile = midiFile;
    }

    {
        StatusInfo si;
        si.count = (int) count;
        if (midiFile == juce::File())
            si.kind = StatusInfo::noFile;
        else
        {
            si.kind = StatusInfo::done;
            si.file = midiFile.getFileName();
            si.bpm = getTrackBpm();
            si.hostTempo = true;
            si.fromZero = startAtZero;
        }
        setStatus (si);
    }

    if (decode && apvts.getRawParameterValue (ids::sfx)->load() > 0.5f)
        sfxRequested = true;

    busy = false;
}

// General MIDI instrument names (track names in the MIDI file)
static const char* gmName (int p)
{
    static const char* const names[128] = {
        "Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano", "Honky-tonk Piano", "Electric Piano 1", "Electric Piano 2", "Harpsichord", "Clavinet",
        "Celesta", "Glockenspiel", "Music Box", "Vibraphone", "Marimba", "Xylophone", "Tubular Bells", "Dulcimer",
        "Drawbar Organ", "Percussive Organ", "Rock Organ", "Church Organ", "Reed Organ", "Accordion", "Harmonica", "Tango Accordion",
        "Acoustic Guitar (nylon)", "Acoustic Guitar (steel)", "Electric Guitar (jazz)", "Electric Guitar (clean)", "Electric Guitar (muted)", "Overdriven Guitar", "Distortion Guitar", "Guitar Harmonics",
        "Acoustic Bass", "Electric Bass (finger)", "Electric Bass (pick)", "Fretless Bass", "Slap Bass 1", "Slap Bass 2", "Synth Bass 1", "Synth Bass 2",
        "Violin", "Viola", "Cello", "Contrabass", "Tremolo Strings", "Pizzicato Strings", "Orchestral Harp", "Timpani",
        "String Ensemble 1", "String Ensemble 2", "Synth Strings 1", "Synth Strings 2", "Choir Aahs", "Voice Oohs", "Synth Voice", "Orchestra Hit",
        "Trumpet", "Trombone", "Tuba", "Muted Trumpet", "French Horn", "Brass Section", "Synth Brass 1", "Synth Brass 2",
        "Soprano Sax", "Alto Sax", "Tenor Sax", "Baritone Sax", "Oboe", "English Horn", "Bassoon", "Clarinet",
        "Piccolo", "Flute", "Recorder", "Pan Flute", "Blown Bottle", "Shakuhachi", "Whistle", "Ocarina",
        "Lead 1 (square)", "Lead 2 (sawtooth)", "Lead 3 (calliope)", "Lead 4 (chiff)", "Lead 5 (charang)", "Lead 6 (voice)", "Lead 7 (fifths)", "Lead 8 (bass + lead)",
        "Pad 1 (new age)", "Pad 2 (warm)", "Pad 3 (polysynth)", "Pad 4 (choir)", "Pad 5 (bowed)", "Pad 6 (metallic)", "Pad 7 (halo)", "Pad 8 (sweep)",
        "FX 1 (rain)", "FX 2 (soundtrack)", "FX 3 (crystal)", "FX 4 (atmosphere)", "FX 5 (brightness)", "FX 6 (goblins)", "FX 7 (echoes)", "FX 8 (sci-fi)",
        "Sitar", "Banjo", "Shamisen", "Koto", "Kalimba", "Bagpipe", "Fiddle", "Shanai",
        "Tinkle Bell", "Agogo", "Steel Drums", "Woodblock", "Taiko Drum", "Melodic Tom", "Synth Drum", "Reverse Cymbal",
        "Guitar Fret Noise", "Breath Noise", "Seashore", "Bird Tweet", "Telephone Ring", "Helicopter", "Applause", "Gunshot" };
    return names[juce::jlimit (0, 127, p)];
}

juce::File AudioToMidiProcessor::writeMidi (const std::vector<a2m::Note>& n, const juce::File& sourceAudio)
{
    const auto folder = getMidiFolder();
    if (! folder.createDirectory().wasOk())
        return {};

    const auto out = folder.getChildFile (sourceAudio.getFileNameWithoutExtension() + ".mid");

    // The file is written in the tempo of the DAW project, so that the notes line up with the audio in time:
    // most DAWs place a MIDI file by its beats and ignore the tempo stored in the file.
    // Without a host tempo (standalone, or the host does not tell) the tempo detected in the audio is used.
    const double hb = hostBpm.load(), db = getTrackBpm();
    const bool fromHost = hb >= 20.0 && hb <= 400.0;
    const double bpm = fromHost ? hb : (db >= 40.0 && db <= 240.0 ? db : 120.0);
    tempoFromHost = fromHost;
    midiBpm = bpm;

    constexpr int ticksPerQuarter = 480;
    const double ticksPerSecond = ticksPerQuarter * bpm / 60.0;

    juce::MidiFile mf;
    mf.setTicksPerQuarterNote (ticksPerQuarter);

    juce::MidiMessageSequence conductor;
    conductor.addEvent (juce::MidiMessage::textMetaEvent (3, "ATM"), 0.0);
    conductor.addEvent (juce::MidiMessage::tempoMetaEvent ((int) std::lround (60000000.0 / bpm)), 0.0);
    conductor.addEvent (juce::MidiMessage::timeSignatureMetaEvent (4, 4), 0.0);
    mf.addTrack (conductor);

    // one track per MIDI channel (one instrument each); drums are on channel 10
    for (int ch = 1; ch <= 16; ++ch)
    {
        juce::MidiMessageSequence seq;
        bool any = false;
        int program = 0;
        for (const auto& note : n)
        {
            if (note.channel != ch)
                continue;
            if (! any)
            {
                any = true;
                program = note.program;
                seq.addEvent (juce::MidiMessage::textMetaEvent (3, ch == 10 ? "Drums" : gmName (program)), 0.0);
                if (ch != 10)
                    seq.addEvent (juce::MidiMessage::programChange (ch, program), 0.0);
            }
            const double on  = std::round (note.startSec * ticksPerSecond);
            const double off = std::max (on + 1.0, std::round (note.endSec * ticksPerSecond));
            seq.addEvent (juce::MidiMessage::noteOn (ch, note.pitch, (juce::uint8) note.velocity), on);
            seq.addEvent (juce::MidiMessage::noteOff (ch, note.pitch), off);
        }
        if (any)
        {
            seq.updateMatchedPairs();
            mf.addTrack (seq);
        }
    }

    out.deleteFile();
    juce::FileOutputStream os (out);
    if (! os.openedOk())
        return {};

    mf.writeTo (os);
    os.flush();

    writeInstrumentFiles (n, folder, sourceAudio.getFileNameWithoutExtension(), bpm, ticksPerQuarter);
    return out;
}

// One small .mid per instrument ("song - 1 Distorted Guitar.mid", "song - Drums.mid"), each with the same tempo, in a
// sub-folder (so the history list only shows the combined files). Dragging all of them into a DAW at once puts every
// instrument on its own channel / pattern, whatever the DAW does with a multi-track file.
void AudioToMidiProcessor::writeInstrumentFiles (const std::vector<a2m::Note>& n, const juce::File& folder,
                                                 const juce::String& stem, double bpm, int ticksPerQuarter)
{
    const auto sub = folder.getChildFile (stem + " - instruments");
    sub.deleteRecursively();

    juce::Array<juce::File> made;
    const double ticksPerSecond = ticksPerQuarter * bpm / 60.0;

    if (sub.createDirectory().wasOk())
    {
        int index = 0;
        for (int ch = 1; ch <= 16; ++ch)
        {
            juce::MidiMessageSequence seq;
            bool any = false;
            int program = 0;
            for (const auto& note : n)
            {
                if (note.channel != ch)
                    continue;
                if (! any)
                {
                    any = true;
                    program = note.program;
                    seq.addEvent (juce::MidiMessage::textMetaEvent (3, ch == 10 ? "Drums" : gmName (program)), 0.0);
                    if (ch != 10)
                        seq.addEvent (juce::MidiMessage::programChange (ch, program), 0.0);
                }
                const double on  = std::round (note.startSec * ticksPerSecond);
                const double off = std::max (on + 1.0, std::round (note.endSec * ticksPerSecond));
                seq.addEvent (juce::MidiMessage::noteOn (ch, note.pitch, (juce::uint8) note.velocity), on);
                seq.addEvent (juce::MidiMessage::noteOff (ch, note.pitch), off);
            }
            if (! any)
                continue;
            seq.updateMatchedPairs();

            juce::MidiMessageSequence conductor;
            conductor.addEvent (juce::MidiMessage::tempoMetaEvent ((int) std::lround (60000000.0 / bpm)), 0.0);
            conductor.addEvent (juce::MidiMessage::timeSignatureMetaEvent (4, 4), 0.0);

            juce::MidiFile mf;
            mf.setTicksPerQuarterNote (ticksPerQuarter);
            mf.addTrack (conductor);
            mf.addTrack (seq);

            ++index;
            auto name = juce::File::createLegalFileName (ch == 10 ? juce::String ("Drums") : juce::String (index) + " " + gmName (program));
            const auto file = sub.getChildFile (stem + " - " + name + ".mid");
            juce::FileOutputStream os (file);
            if (os.openedOk())
            {
                mf.writeTo (os);
                os.flush();
                made.add (file);
            }
        }
    }

    const juce::ScopedLock sl (infoLock);
    lastInstrumentFiles = made;
}

//==============================================================================
// Preview playback: a plain synth + MIDI out, so it also drives other instruments in the DAW.
void AudioToMidiProcessor::togglePlay()
{
    if (playing.load())
    {
        playing = false;
        stopFlush = true;
    }
    else
    {
        startRequested = true;
        playing = true;
    }
}

void AudioToMidiProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    // Effect: the channel's audio passes through untouched, the preview is mixed on top of it
    midi.clear();

    if (auto* ph = getPlayHead())
        if (auto pos = ph->getPosition())
            if (auto bpm = pos->getBpm())
                hostBpm = *bpm;

    const int n = buffer.getNumSamples();
    const double sr = getSampleRate();
    if (sr <= 0.0 || n <= 0)
        return;

    const int numCh = buffer.getNumChannels();

    if (startRequested.exchange (false))
        playPos = 0.0;

    if (stopFlush.exchange (false))
        for (int ch = 1; ch <= 16; ++ch)
            midi.addEvent (juce::MidiMessage::allNotesOff (ch), 0);

    if (playing.load())
    {
        const double t0 = playPos;
        const double t1 = t0 + (double) n / sr;

        const juce::SpinLock::ScopedTryLockType lock (noteLock);
        if (lock.isLocked())
        {
            for (const auto& nt : notes)                 // sorted by start time
            {
                if (nt.startSec >= t1)
                    break;
                if (nt.endSec < t0)
                    continue;

                if (nt.startSec >= t0)
                    midi.addEvent (juce::MidiMessage::noteOn (nt.channel, nt.pitch, (juce::uint8) nt.velocity),
                                   juce::jlimit (0, n - 1, (int) ((nt.startSec - t0) * sr)));

                if (nt.endSec >= t0 && nt.endSec < t1)
                    midi.addEvent (juce::MidiMessage::noteOff (nt.channel, nt.pitch),
                                   juce::jlimit (0, n - 1, (int) ((nt.endSec - t0) * sr)));

                if (nt.drum)                              // drums only go out as MIDI, the sine synth would make a tone of them
                    continue;

                const int i0 = std::max (0, (int) std::ceil ((nt.startSec - t0) * sr));
                const int i1 = std::min (n, (int) std::ceil ((nt.endSec - t0) * sr));
                if (i1 <= i0)
                    continue;

                const double freq = 440.0 * std::pow (2.0, (nt.pitch - 69) / 12.0);
                const float amp = 0.07f * (float) nt.velocity / 127.0f;     // headroom for many voices

                for (int i = i0; i < i1; ++i)
                {
                    const double t = t0 + (double) i / sr;
                    const float env = (float) std::min (1.0, (t - nt.startSec) * 200.0)
                                    * (float) std::min (1.0, (nt.endSec - t) * 50.0);
                    const double ph = juce::MathConstants<double>::twoPi * freq * t;
                    const float s = amp * env * (float) (std::sin (ph) + 0.25 * std::sin (2.0 * ph));

                    for (int c = 0; c < numCh; ++c)
                        buffer.getWritePointer (c)[i] += s;
                }
            }
        }

        playPos = t1;
        playPosUi = t1;

        if (t1 > totalSeconds.load() + 0.1)
        {
            playing = false;
            for (int ch = 1; ch <= 16; ++ch)
                midi.addEvent (juce::MidiMessage::allNotesOff (ch), n - 1);
        }
    }

    // --- "ATM SFX": the embedded money-counter sound, played once when a conversion finishes ---
    if (sfxRequested.exchange (false) && sfxBuffer.getNumSamples() > 1)
        sfxPos = 0.0;

    if (sfxPos >= 0.0)
    {
        const double step = sfxRate / sr;
        const int len = sfxBuffer.getNumSamples();
        const int srcCh = sfxBuffer.getNumChannels();
        for (int i = 0; i < n && sfxPos >= 0.0; ++i)
        {
            const int i0 = (int) sfxPos;
            const float fr = (float) (sfxPos - i0);
            const int i1 = std::min (i0 + 1, len - 1);
            for (int c = 0; c < numCh; ++c)
            {
                const auto* src = sfxBuffer.getReadPointer (std::min (c, srcCh - 1));
                buffer.getWritePointer (c)[i] += src[i0] + fr * (src[i1] - src[i0]);
            }
            sfxPos += step;
            if (sfxPos >= (double) (len - 1))
                sfxPos = -1.0;
        }
    }
}

//==============================================================================
void AudioToMidiProcessor::getStateInformation (juce::MemoryBlock& dest)
{
    auto state = apvts.copyState();
    if (auto xml = state.createXml())
        copyXmlToBinary (*xml, dest);
}

void AudioToMidiProcessor::setStateInformation (const void* data, int size)
{
    if (auto xml = getXmlFromBinary (data, size))
    {
        if (xml->hasTagName (apvts.state.getType()))
        {
            apvts.replaceState (juce::ValueTree::fromXml (*xml));

            const auto folder = apvts.state.getProperty ("midiFolder").toString();
            if (folder.isNotEmpty())
            {
                const juce::ScopedLock sl (infoLock);
                midiFolderPath = folder;
            }
        }
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new AudioToMidiProcessor();
}
