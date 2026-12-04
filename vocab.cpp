#include "vocab.h"

#include <map>
#include <set>

namespace muscriptor {

std::vector<Note> validate_notes(std::vector<Note> notes, float minimum_offset, bool fix) {
    if (notes.empty()) return notes;
    std::vector<Note> out;
    out.reserve(notes.size());
    for (auto note : notes) {
        if (fix) {
            if (note.onset > note.offset) {
                note.offset = std::max(note.offset, note.onset + minimum_offset);
            } else if (!note.is_drum && note.offset - note.onset < 0.01f) {
                note.offset = note.onset + minimum_offset;
            }
        }
        out.push_back(note);
    }
    return out;
}

std::vector<Note> trim_overlapping_notes(std::vector<Note> notes, bool do_sort) {
    if (notes.size() <= 1) return notes;
    std::vector<Note> trimmed;
    std::set<std::tuple<int, int, bool>> channels;
    for (const auto& n : notes) {
        channels.insert({n.program, n.pitch, n.is_drum});
    }
    for (const auto& [program, pitch, is_drum] : channels) {
        std::vector<Note> channel_notes;
        for (const auto& n : notes) {
            if (n.pitch == pitch && n.program == program && n.is_drum == is_drum) {
                channel_notes.push_back(n);
            }
        }
        std::sort(channel_notes.begin(), channel_notes.end(),
                  [](const Note& a, const Note& b) { return a.onset < b.onset; });
        for (size_t i = 1; i < channel_notes.size(); ++i) {
            if (channel_notes[i - 1].offset > channel_notes[i].onset) {
                channel_notes[i - 1].offset = channel_notes[i].onset;
            }
        }
        for (const auto& n : channel_notes) {
            if (n.onset < n.offset) trimmed.push_back(n);
        }
    }
    if (do_sort) sort_notes(trimmed);
    return trimmed;
}

std::vector<Event> build_event_vocab(int max_shift_steps) {
    struct EventRange {
        const char* type;
        int min_value;
        int max_value;
    };
    std::vector<EventRange> ranges = {
        {"PAD", 0, 0},
        {"EOS", 0, 0},
        {"UNK", 0, 0},
        {"shift", 0, max_shift_steps - 1},
        {"pitch", 0, 127},
        {"velocity", 0, 1},
        {"tie", 0, 0},
        {"program", 0, 129},
        {"drum", 0, 127},
    };
    std::vector<Event> vocab;
    for (const auto& er : ranges) {
        for (int value = er.min_value; value <= er.max_value; ++value) {
            vocab.push_back({er.type, value});
        }
    }
    return vocab;
}

std::pair<std::vector<Note>, int> note_event2note(
    std::vector<NoteEvent> note_events,
    const std::vector<TieNoteEvent>* tie_note_events,
    int shorten_notes_above_n_sec,
    bool fix_broken_notes,
    bool trim_overlap,
    float force_offset_past_segment_end,
    float force_onset_before_segment_start) {
    std::vector<Note> notes;
    std::map<std::pair<int, int>, NoteEvent> active_note_events;
    std::map<std::pair<int, int>, TieNoteEvent> active_ties;
    int err_cnt = 0;

    if (tie_note_events) {
        for (const auto& ne : *tie_note_events) {
            active_ties[{ne.program, ne.pitch}] = ne;
        }
    }

    sort_note_events(note_events);
    for (const auto& ne : note_events) {
        if (ne.is_drum) {
            if (ne.velocity == 1) {
                notes.push_back({true, DRUM_PROGRAM, ne.time, ne.time + MINIMUM_NOTE_DURATION_SEC, ne.pitch});
            }
            continue;
        }
        auto key = std::make_pair(ne.program, ne.pitch);
        bool had_active = false;
        float onset = 0.f;
        int program = ne.program;
        int pitch = ne.pitch;
        if (active_note_events.count(key)) {
            onset = active_note_events[key].time;
            program = active_note_events[key].program;
            pitch = active_note_events[key].pitch;
            active_note_events.erase(key);
            had_active = true;
        } else if (active_ties.count(key)) {
            onset = force_onset_before_segment_start;
            program = active_ties[key].program;
            pitch = active_ties[key].pitch;
            active_ties.erase(key);
            had_active = true;
        }
        if (ne.velocity == 0 && !had_active) {
            ++err_cnt;
            continue;
        }
        if (had_active) {
            notes.push_back({false, program, onset, ne.time, pitch});
        }
        if (ne.velocity == 1) {
            active_note_events[key] = ne;
        }
    }

    for (const auto& [key, ne] : active_note_events) {
        (void)key;
        if (ne.velocity == 1) {
            float offset = force_offset_past_segment_end >= 0.f
                               ? force_offset_past_segment_end
                               : ne.time + MINIMUM_NOTE_DURATION_SEC;
            notes.push_back({false, ne.program, ne.time, offset, ne.pitch});
        }
    }

    if (shorten_notes_above_n_sec > 0) {
        for (auto& n : notes) {
            if (n.offset - n.onset > static_cast<float>(shorten_notes_above_n_sec)) {
                n.offset = n.onset + MINIMUM_NOTE_DURATION_SEC;
                ++err_cnt;
            }
        }
    }
    if (fix_broken_notes) {
        notes = validate_notes(std::move(notes), MINIMUM_NOTE_DURATION_SEC, true);
    }
    if (trim_overlap) {
        notes = trim_overlapping_notes(std::move(notes), true);
    } else {
        sort_notes(notes);
    }
    return {notes, err_cnt};
}

std::vector<NoteEvent> note2note_event(const std::vector<Note>& notes) {
    std::vector<NoteEvent> note_events;
    for (auto note : notes) {
        if (note.program == 1024) note.is_drum = true;
        note_events.push_back({note.is_drum, note.program, note.onset, 1, note.pitch});
        if (!note.is_drum) {
            note_events.push_back({note.is_drum, note.program, note.offset, 0, note.pitch});
        }
    }
    sort_note_events(note_events);
    return note_events;
}

}  // namespace muscriptor
