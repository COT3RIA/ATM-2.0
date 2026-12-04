# ATM by COTERIA (VST3 effect)

**ATM** is an effect plugin (put it in a mixer insert slot, the channel audio passes through untouched) that converts MP3 / WAV / FLAC audio into a MIDI file you can drag straight into your DAW.
Version 2.0 runs on the **MuScriptor** engine (Kyutai / Mirelo): a transformer that hears several instruments at once and writes **notes and drums** (MIDI channel 10) with the instrument (GM program) of each part. **Non-commercial use only** (see Licensing).

## How it works

1. Drop an audio file onto the window (or press the OPEN key / click the card reader).
2. The plugin analyses it in the background and writes `<name>.mid` into the MIDI folder
   (default: `Documents/ATM`, change it with "Set MIDI folder..." in the settings panel).
3. The piano roll under the settings shows what the audio turned into.
4. Grab the green **MIDI handle** at the bottom and drag it onto a track or timeline in your DAW.
5. Turn the sliders: the notes are recomputed ~0.4 s after you stop moving a slider (the slow
   spectrum analysis runs only once per file). "Play" previews the result.

## Interface

The window is an ATM (silver machine with the COTERIA graffiti panel, `assets/atm_full.png`); every part of it works:

* **Screen**: the piano roll with the notes and the status line. The "ATM" sign above it pulses softly in time
  with the music while it plays.
* **Keys beside the screen** (labels are shown on the screen). Left, top to bottom: OPEN, PLAY/STOP, HISTORY,
  SETTINGS (show / hide the Advanced Settings), (free). Right column, page 1: START ("AUDIO" keeps the notes where they
  are in the audio, "0" moves the first note to the start of the grid), MODEL (SMALL / MEDIUM: Small is lighter and faster, Medium is heavier, slower and usually more careful; switching it re-runs the loaded track), background icon (top right corner of the window: your own background behind the ATM, PNG or JPG 2:3 ideally 1024 x 1536, or back to the built-in graffiti wall), RESET (empties the screen and the MIDI slot and returns the settings to defaults), NEXT, TELEGRAM (opens
  the COTERIA channels). Page 2 (after NEXT): THEME (dark / light panels), left column key 5: SIGN (the "ATM" sign blinks in time with the MIDI: on / off), LANG (English / Russian interface), TEMPO (as detected / x2 / half: for tracks whose detected tempo is twice or half the real one), BACK, TELEGRAM.
  The MIDI folder is set with "Set MIDI folder..." in the settings panel. The "ATM" sign at the top is an invisible link to the same page.
* **Card reader**: insert the audio file here - click it or drop a file on the window. It blinks amber while converting.
* **Receipt printer**: opens the **History** of all MIDI files the plugin has written (drag them into the DAW).
  After every conversion of a new track the printer slot also pushes out a small paper **receipt** (track, BPM, key, notes, length). Click it to open it enlarged inside the plugin window; click the enlarged paper to save it as a PNG into the `Receipts` folder inside your MIDI folder (it is shown in the file manager), click next to it to close. The picture cannot be dragged out on purpose: DAWs such as FL Studio turn a dropped picture into a clip that is hard to remove. RESET removes it.
* **Numeric pad**: ENTER = play / stop, CANCEL = stop, CLEAR = close the history.
* **MIDI slot**: the finished file sticks out like a ticket - drag it into your DAW.
* **Lower cabinet**: the Advanced Settings. They appear only after the first conversion (and disappear again after RESET). Besides the slider, every value can be typed: click the number on the right, enter a value (e.g. 0.6 or 250), press Enter; values outside the range are clamped.
* **Resizable**: drag the bottom-right corner; the whole machine scales and the size is remembered.

## Which model

Start with SMALL. Try MEDIUM when SMALL misses notes, mixes up instruments or loops on a dense passage. The first conversion after
starting the plugin also loads the model (a few seconds); the conversion itself takes a while (the status line shows the progress in %).
The result has one MIDI track per instrument, drums on channel 10, so you can split them in the DAW.

## Tempo

The MIDI file is written in the tempo of your DAW project (read from the host), so the notes line up with the
audio in time; if you change the project tempo, the file is rewritten. When the host gives no tempo (standalone,
some hosts) the tempo is detected from the audio itself (shown in the status line as "BPM auto"; 120 BPM if it
cannot tell, e.g. for files shorter than ~7 s). Note positions in seconds are exact either way; only the bar grid
depends on the tempo.

## Settings

| Setting | What it does |
|---|---|
| Min note length | Notes shorter than this are dropped (Off = keep all) |
| Velocity | The model does not output loudness, every note gets this velocity (1-127, default 100) |
| Lowest / Highest note | Pitch range that ends up in the MIDI (drums are not affected) |
| Drums | Write the drums the model hears (channel 10, General MIDI drum map). Off = notes only |
| ATM SFX | Money-counter sound (assets/sfx_money_counter.wav) played when a conversion finishes |

## How the engine works

The note detection is **MuScriptor** (https://github.com/muscriptor/muscriptor), run by the C++ port
`muscriptor.cpp` (MIT) on top of ggml, on the CPU:

1. The audio is resampled to 16 kHz mono and cut into 5 s chunks.
2. A transformer writes the notes of every chunk token by token (pitch, time, instrument, drums).
3. The notes are collected, filtered with the settings above and written as a multi-track MIDI file.

The model weights are **not** part of the repository (too big for git). They are the files
`muscriptor-small-F16.gguf` (~206 MB) and `muscriptor-medium-F16.gguf` (~614 MB), published as assets of the GitHub release
`models-v1`; the workflow downloads them and puts them into the installers. The plugin looks for them in (in this order):
the folder in `ATM_MODEL_DIR`, `%APPDATA%/COTERIA/ATM/models` (macOS: `~/Library/Application Support/COTERIA/ATM/models`),
`C:\ProgramData\COTERIA\ATM\models` (macOS: `/Library/Application Support/COTERIA/ATM/models`), `models/` next to the plugin.
If one model is missing, the other is used. Tools to make the files from the original weights: `tools/convert_muscriptor.py`.

Limits: the model does not output velocity; a chunk can rarely "loop" (the plugin stops it after 1200 tokens and keeps what it got);
CPU only, so a track takes roughly as long as it lasts or longer on slow computers.

## Installers

The GitHub workflow also produces ready installers (Artifacts: `ATM-Installer-Windows` -> `ATM-Setup-Windows.exe`,
`ATM-Installer-macOS` -> `ATM-Setup-macOS.pkg`). The Windows one (large: it contains both models) copies the plugin to
`C:\Program Files\Common Files\VST3\ATM.vst3`, the models to `C:\ProgramData\COTERIA\ATM\models`, optionally installs the standalone app and removes the old
"Audio To MIDI.vst3". The installers are not code-signed, so Windows SmartScreen / macOS Gatekeeper may warn.

## Build

Requirements: CMake 3.22+, a C++17 compiler (Visual Studio 2022 / Xcode / GCC), internet access on the first
configure (JUCE, ggml and pocketfft are downloaded automatically). The models are separate files (see above).

```
cmake -B build
cmake --build build --config Release
```

The VST3 appears under `build/AudioToMidi_artefacts/Release/VST3/`. Or just push the project to GitHub:
the workflow in `.github/workflows/build.yml` builds Windows, macOS and Linux versions for you
(download them from the "Artifacts" section of the finished run).

`MuEngine.h/.cpp` wrap the engine without JUCE; `PitchToMidi.h` (tempo and key estimation) has no JUCE dependency either.

## Licensing

* The plugin code: JUCE is dual-licensed (AGPLv3 / commercial). Check the terms before distributing the plugin.
* MuScriptor code and the muscriptor.cpp port: MIT. The **MuScriptor weights are CC BY-NC 4.0: non-commercial use only**,
  with attribution (Kyutai, Mirelo). This applies to ATM 2.0 as a whole: do not sell it or use it in a paid product or service.
  Check the weights' terms on their Hugging Face page before publishing the models yourself. See `THIRD_PARTY_NOTICES.md`.

## Updates

The plugin can tell you that a newer version exists. Once per session it reads `latest.json` from the fixed address
`https://raw.githubusercontent.com/COT3RIA/ATM/main/latest.json` (set in `CMakeLists.txt`, the same for every build); if the version there is higher than the installed one, the
TELEGRAM key turns into a lit **UPDATE!** key that opens the COTERIA channel. Nothing is downloaded or installed
automatically. The check can be turned off with "Check updates" in the settings. That repository must stay public.

To publish a new version: raise `project(... VERSION x.y.z)` in `CMakeLists.txt` (and `AppVer` in `ATM.iss`, `--version` of pkgbuild in `build.yml`),
upload the new installer to your channel, then change the number in `latest.json`.

## Tempo and key readout

In the lower right of the settings panel the plugin shows the tempo of the audio track itself (detected from the sound, not the DAW project tempo; the MIDI file is still written in the project tempo) and the musical key
found in the notes (`BPM 100 · KEY C# min`). The bar under it shows how sure the plugin is: one third red = low,
two thirds yellow = medium, full green = high. Click the key to switch to the second most likely one (usually the
relative major / minor). The key is an estimate from the transcribed notes; short or atonal material gives a low confidence.

## Language

The whole interface is available in English and Russian (key LANG on page 2). The default follows the language of the
system; the choice is remembered in `COTERIA/ATM.settings` in the user's application-data folder. All texts are in `Lang.h`.

**Manual tempo:** click the BPM number in the readout (bottom right of the Advanced Settings panel) to type the tempo of the track by hand; "Auto" returns to the detected tempo. The tempo is detected from the audio itself (drums and attacks), and this lets you fix the cases where it is off.
