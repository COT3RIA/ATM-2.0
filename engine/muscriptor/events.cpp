#include "events.h"

#include <algorithm>
#include <cmath>

namespace muscriptor {

OpenNoteTracker::OpenNoteTracker(const std::vector<Event>& vocab, int frame_rate)
    : vocab_(vocab), frame_rate_(frame_rate) {}

std::vector<NoteAction> OpenNoteTracker::end_all(float time) {
    std::vector<NoteAction> actions;
    for (const auto& key : open_order_) {
        if (open_.count(key)) {
            actions.push_back(EndNote{key.first, key.second, time});
        }
    }
    open_.clear();
    open_order_.clear();
    return actions;
}

std::vector<NoteAction> OpenNoteTracker::feed(const StreamItem& item) {
    if (std::holds_alternative<ChunkBoundary>(item)) {
        const auto& cb = std::get<ChunkBoundary>(item);
        std::vector<NoteAction> actions;
        if (chunk_started_ && in_prologue_) {
            actions = end_all(seek_time_);
        }
        seek_time_ = cb.seek_time;
        next_seek_time_ = cb.next_seek_time;
        start_tick_ = static_cast<int>(std::lround(cb.seek_time * frame_rate_));
        tick_state_ = start_tick_;
        program_.reset();
        velocity_.reset();
        in_prologue_ = true;
        skip_rest_ = false;
        tie_set_.clear();
        chunk_started_ = true;
        return actions;
    }

    if (!std::holds_alternative<int>(item)) {
        return {};
    }

    int token = std::get<int>(item);
    if (token < 0 || token >= static_cast<int>(vocab_.size())) {
        return {};
    }
    const Event& event = vocab_[token];
    const std::string& etype = event.type;

    if (in_prologue_) {
        if (etype == "tie") {
            in_prologue_ = false;
            velocity_.reset();
            std::vector<NoteAction> actions;
            std::vector<std::pair<int, int>> ended;
            for (const auto& [key, onset] : open_) {
                (void)onset;
                if (!tie_set_.count(key)) ended.push_back(key);
            }
            for (const auto& key : ended) {
                open_.erase(key);
                open_order_.erase(std::remove(open_order_.begin(), open_order_.end(), key),
                                  open_order_.end());
                actions.push_back(EndNote{key.first, key.second, seek_time_});
            }
            return actions;
        }
        if (etype == "shift") {
            in_prologue_ = false;
            skip_rest_ = true;
            return end_all(seek_time_);
        }
        if (etype == "program") {
            program_ = event.value;
        } else if (etype == "pitch" && program_.has_value()) {
            tie_set_.insert({*program_, event.value});
        }
        return {};
    }

    if (skip_rest_) return {};

    if (etype == "shift") {
        if (event.value > 0) {
            tick_state_ = start_tick_ + event.value;
        }
    } else if (etype == "program") {
        program_ = event.value;
    } else if (etype == "velocity") {
        velocity_ = event.value;
    } else if (etype == "drum") {
        float time = static_cast<float>(tick_state_) / static_cast<float>(frame_rate_);
        if (!next_seek_time_.has_value() || time < *next_seek_time_) {
            return {DrumHit{event.value, time}};
        }
    } else if (etype == "pitch") {
        if (!program_.has_value() || !velocity_.has_value()) return {};
        float time = static_cast<float>(tick_state_) / static_cast<float>(frame_rate_);
        if (next_seek_time_.has_value() && time >= *next_seek_time_) return {};
        auto key = std::make_pair(*program_, event.value);
        std::vector<NoteAction> actions;
        if (open_.count(key)) {
            open_.erase(key);
            open_order_.erase(std::remove(open_order_.begin(), open_order_.end(), key),
                              open_order_.end());
            actions.push_back(EndNote{key.first, key.second, time});
        }
        if (*velocity_ > 0) {
            open_[key] = time;
            open_order_.push_back(key);
            actions.push_back(StartNote{key.first, key.second, time});
        }
        return actions;
    }
    return {};
}

std::vector<NoteAction> OpenNoteTracker::finish() {
    if (chunk_started_ && in_prologue_) {
        return end_all(seek_time_);
    }
    std::vector<NoteAction> actions;
    for (const auto& key : open_order_) {
        auto it = open_.find(key);
        if (it != open_.end()) {
            actions.push_back(EndNote{key.first, key.second, it->second + MINIMUM_NOTE_DURATION_SEC});
        }
    }
    open_.clear();
    open_order_.clear();
    return actions;
}

std::vector<std::pair<int, int>> OpenNoteTracker::open_keys() const {
    std::vector<std::pair<int, int>> keys;
    keys.reserve(open_.size());
    for (const auto& [key, onset] : open_) {
        (void)onset;
        keys.push_back(key);
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

std::vector<DecodedEvent> decode_model_tokens(
    const std::vector<StreamItem>& stream,
    const std::vector<Event>& vocab,
    const std::function<std::string(int)>& instrument_for_program,
    int frame_rate) {
    OpenNoteTracker tracker(vocab, frame_rate);
    std::map<std::pair<int, int>, NoteStartEvent> open_notes;
    int next_index = 0;
    std::vector<DecodedEvent> out;

    auto mint = [&](int pitch, float start_time, const std::string& instrument) {
        NoteStartEvent ev{pitch, start_time, next_index++, instrument};
        return ev;
    };

    auto events_for = [&](const std::vector<NoteAction>& actions) {
        for (const auto& action : actions) {
            if (std::holds_alternative<EndNote>(action)) {
                const auto& e = std::get<EndNote>(action);
                auto key = std::make_pair(e.program, e.pitch);
                auto start = open_notes.at(key);
                open_notes.erase(key);
                out.push_back(NoteEndEvent{e.time, start});
            } else if (std::holds_alternative<StartNote>(action)) {
                const auto& s = std::get<StartNote>(action);
                auto start = mint(s.pitch, s.time, instrument_for_program(s.program));
                open_notes[{s.program, s.pitch}] = start;
                out.push_back(start);
            } else {
                const auto& d = std::get<DrumHit>(action);
                auto start = mint(d.pitch, d.time, "drums");
                out.push_back(start);
                out.push_back(NoteEndEvent{d.time + MINIMUM_NOTE_DURATION_SEC, start});
            }
        }
    };

    for (const auto& item : stream) {
        if (std::holds_alternative<ProgressEvent>(item)) {
            out.push_back(std::get<ProgressEvent>(item));
            continue;
        }
        events_for(tracker.feed(item));
    }
    events_for(tracker.finish());
    return out;
}

}  // namespace muscriptor
