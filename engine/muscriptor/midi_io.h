#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "vocab.h"

namespace muscriptor {

// Write a type-1 (multi-track) Standard MIDI File to bytes.
std::vector<uint8_t> notes_to_midi_bytes(
    const std::vector<Note>& notes,
    int velocity = 100,
    int tempo_bpm = 120,
    const std::map<int, std::string>* program_names = nullptr);

bool save_midi(
    const std::vector<Note>& notes,
    const std::string& path,
    int velocity = 100,
    int tempo_bpm = 120,
    const std::map<int, std::string>* program_names = nullptr);

}  // namespace muscriptor
