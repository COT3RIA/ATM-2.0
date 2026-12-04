#pragma once

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "vocab.h"

namespace muscriptor {

struct NoteStartEvent {
    int pitch = 0;
    float start_time = 0.f;
    int index = 0;
    std::string instrument;
};

struct NoteEndEvent {
    float end_time = 0.f;
    NoteStartEvent start_event;
    int start_event_index() const { return start_event.index; }
};

struct ProgressEvent {
    int completed = 0;
    int total = 0;
};

struct ChunkBoundary {
    float seek_time = 0.f;
    std::optional<float> next_seek_time;
};

struct StartNote {
    int program = 0;
    int pitch = 0;
    float time = 0.f;
};

struct EndNote {
    int program = 0;
    int pitch = 0;
    float time = 0.f;
};

struct DrumHit {
    int pitch = 0;
    float time = 0.f;
};

using NoteAction = std::variant<StartNote, EndNote, DrumHit>;
using StreamItem = std::variant<int, ChunkBoundary, ProgressEvent>;
using DecodedEvent = std::variant<NoteStartEvent, NoteEndEvent, ProgressEvent>;

class OpenNoteTracker {
public:
    explicit OpenNoteTracker(const std::vector<Event>& vocab, int frame_rate = 100);

    std::vector<NoteAction> feed(const StreamItem& item);
    std::vector<NoteAction> finish();
    std::vector<std::pair<int, int>> open_keys() const;

private:
    std::vector<NoteAction> end_all(float time);

    const std::vector<Event>& vocab_;
    int frame_rate_;
    // Insertion-ordered open notes: key -> onset time
    std::map<std::pair<int, int>, float> open_;
    std::vector<std::pair<int, int>> open_order_;
    float seek_time_ = 0.f;
    std::optional<float> next_seek_time_;
    int start_tick_ = 0;
    int tick_state_ = 0;
    std::optional<int> program_;
    std::optional<int> velocity_;
    bool in_prologue_ = true;
    bool skip_rest_ = false;
    std::set<std::pair<int, int>> tie_set_;
    bool chunk_started_ = false;
};

std::vector<DecodedEvent> decode_model_tokens(
    const std::vector<StreamItem>& stream,
    const std::vector<Event>& vocab,
    const std::function<std::string(int)>& instrument_for_program,
    int frame_rate = 100);

}  // namespace muscriptor
