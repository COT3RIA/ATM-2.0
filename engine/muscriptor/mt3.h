#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "vocab.h"

namespace muscriptor {

std::map<int, std::vector<int>> get_group_program_map_mt3_full_plus(bool include_misc_singletons = true);

extern const std::unordered_map<std::string, int> MT3_FULL_PLUS_GROUP_NAMES;

std::string instrument_group_from_names(const std::vector<std::string>& names);
std::vector<std::string> resolve_instrument_names(const std::vector<std::string>& tokens);
std::vector<std::string> list_instrument_group_names();

class MT3Tokenizer {
public:
    explicit MT3Tokenizer(int max_shift_steps = 1001, int frame_rate = 100);

    int num_tokens() const { return static_cast<int>(vocab_.size()); }
    int eos_id() const { return eos_id_; }
    int frame_rate() const { return frame_rate_; }
    const std::vector<Event>& vocab() const { return vocab_; }
    const std::map<int, std::vector<int>>& group_program_map() const { return group_program_map_; }

    int token_id(const std::string& type, int value) const;

    std::vector<int> tie_section_token_ids(
        const std::vector<std::pair<int, int>>& open_note_keys) const;

    std::vector<int> forbidden_token_ids(const std::vector<std::string>& instruments) const;

    std::string instrument_for_program(int program) const;

private:
    std::vector<Event> vocab_;
    std::map<std::pair<std::string, int>, int> token_index_;
    std::map<int, std::vector<int>> group_program_map_;
    std::map<int, std::string> program_to_name_;
    int frame_rate_ = 100;
    int eos_id_ = 1;
};

}  // namespace muscriptor
