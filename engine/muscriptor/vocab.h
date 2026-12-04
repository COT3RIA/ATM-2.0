#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace muscriptor {

constexpr int DRUM_PROGRAM = 128;
constexpr float MINIMUM_NOTE_DURATION_SEC = 0.01f;

struct Note {
    bool is_drum = false;
    int program = 0;
    float onset = 0.f;
    float offset = 0.f;
    int pitch = 0;
};

struct NoteEvent {
    bool is_drum = false;
    int program = 0;
    float time = 0.f;
    int velocity = 0;
    int pitch = 0;
};

struct TieNoteEvent {
    int program = 0;
    int pitch = 0;
};

struct Event {
    std::string type;
    int value = 0;
};

inline void sort_notes(std::vector<Note>& notes) {
    std::sort(notes.begin(), notes.end(), [](const Note& a, const Note& b) {
        if (a.onset != b.onset) return a.onset < b.onset;
        if (a.is_drum != b.is_drum) return a.is_drum < b.is_drum;
        if (a.program != b.program) return a.program < b.program;
        if (a.pitch != b.pitch) return a.pitch < b.pitch;
        return a.offset < b.offset;
    });
}

inline void sort_note_events(std::vector<NoteEvent>& note_events) {
    std::sort(note_events.begin(), note_events.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.time != b.time) return a.time < b.time;
        if (a.is_drum != b.is_drum) return a.is_drum < b.is_drum;
        if (a.program != b.program) return a.program < b.program;
        if (a.velocity != b.velocity) return a.velocity < b.velocity;
        return a.pitch < b.pitch;
    });
}

inline void sort_tie_note_events(std::vector<TieNoteEvent>& tie_note_events) {
    std::sort(tie_note_events.begin(), tie_note_events.end(),
              [](const TieNoteEvent& a, const TieNoteEvent& b) {
                  if (a.program != b.program) return a.program < b.program;
                  return a.pitch < b.pitch;
              });
}

std::vector<Note> validate_notes(std::vector<Note> notes, float minimum_offset = MINIMUM_NOTE_DURATION_SEC, bool fix = true);
std::vector<Note> trim_overlapping_notes(std::vector<Note> notes, bool sort = true);

std::vector<Event> build_event_vocab(int max_shift_steps);

std::pair<std::vector<Note>, int> note_event2note(
    std::vector<NoteEvent> note_events,
    const std::vector<TieNoteEvent>* tie_note_events = nullptr,
    int shorten_notes_above_n_sec = 10,
    bool fix_broken_notes = true,
    bool trim_overlap = true,
    float force_offset_past_segment_end = -1.f,
    float force_onset_before_segment_start = -1.f);

std::vector<NoteEvent> note2note_event(const std::vector<Note>& notes);

}  // namespace muscriptor
