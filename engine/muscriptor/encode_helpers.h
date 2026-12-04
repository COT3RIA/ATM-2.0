#pragma once

#include <map>
#include <tuple>
#include <vector>

#include "vocab.h"

namespace muscriptor {

std::vector<Event> note_event2event(
    std::vector<NoteEvent> note_events,
    const std::vector<TieNoteEvent>* tie_note_events = nullptr,
    float start_time = 0.f,
    int frame_rate = 100);

std::map<std::pair<std::string, int>, int> encode_index_map(int max_shift_steps);

std::vector<int> encode_note_events(
    const std::vector<NoteEvent>& note_events,
    int max_shift_steps,
    const std::vector<TieNoteEvent>* tie_note_events = nullptr,
    float start_time = 0.f,
    int frame_rate = 100);

struct DecodeTokensResult {
    std::vector<NoteEvent> note_events;
    std::vector<TieNoteEvent> tie_note_events;
    std::vector<std::tuple<int, int>> last_activity;
    int err_cnt = 0;
};

DecodeTokensResult event2note_event(
    const std::vector<Event>& events,
    float start_time = 0.f,
    int frame_rate = 100);

DecodeTokensResult decode_tokens(
    const std::vector<int>& tokens,
    const std::vector<Event>& vocab,
    float start_time = 0.f,
    int frame_rate = 100);

}  // namespace muscriptor
