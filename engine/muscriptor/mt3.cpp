#include "mt3.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <sstream>

namespace muscriptor {

const std::unordered_map<std::string, int> MT3_FULL_PLUS_GROUP_NAMES = {
    {"acoustic_piano", 0},
    {"electric_piano", 1},
    {"chromatic_percussion", 2},
    {"organ", 3},
    {"acoustic_guitar", 4},
    {"clean_electric_guitar", 5},
    {"distorted_electric_guitar", 6},
    {"acoustic_bass", 7},
    {"electric_bass", 8},
    {"violin", 9},
    {"viola", 10},
    {"cello", 11},
    {"contrabass", 12},
    {"orchestral_harp", 13},
    {"timpani", 14},
    {"string_ensemble", 15},
    {"synth_strings", 16},
    {"voice", 17},
    {"orchestra_hit", 18},
    {"trumpet", 19},
    {"trombone", 20},
    {"tuba", 21},
    {"french_horn", 22},
    {"brass_section", 23},
    {"soprano_and_alto_sax", 24},
    {"tenor_sax", 25},
    {"baritone_sax", 26},
    {"oboe", 27},
    {"english_horn", 28},
    {"bassoon", 29},
    {"clarinet", 30},
    {"flutes", 31},
    {"synth_lead", 32},
    {"synth_pad", 33},
    {"drums", 36},
};

std::map<int, std::vector<int>> get_group_program_map_mt3_full_plus(bool include_misc_singletons) {
    std::map<int, std::vector<int>> ret = {
        {0, {0, 1, 3, 6, 7}},
        {1, {2, 4, 5}},
        {2, {8, 9, 10, 11, 12, 13, 14, 15}},
        {3, {16, 17, 18, 19, 20, 21, 22, 23}},
        {4, {24, 25}},
        {5, {26, 27, 28}},
        {6, {29, 30, 31}},
        {7, {32, 35}},
        {8, {33, 34, 36, 37, 38, 39}},
        {9, {40}},
        {10, {41}},
        {11, {42}},
        {12, {43}},
        {13, {46}},
        {14, {47}},
        {15, {48, 49, 44, 45}},
        {16, {50, 51}},
        {17, {52, 53, 54}},
        {18, {55}},
        {19, {56, 59}},
        {20, {57}},
        {21, {58}},
        {22, {60}},
        {23, {61, 62, 63}},
        {24, {64, 65}},
        {25, {66}},
        {26, {67}},
        {27, {68}},
        {28, {69}},
        {29, {70}},
        {30, {71}},
        {31, {72, 73, 74, 75, 76, 77, 78, 79}},
        {32, {80, 81, 82, 83, 84, 85, 86, 87}},
        {33, {88, 89, 90, 91, 92, 93, 94, 95}},
        {34, {100}},
        {35, {101}},
    };

    if (include_misc_singletons) {
        std::set<int> assigned;
        for (const auto& [gid, progs] : ret) {
            (void)gid;
            assigned.insert(progs.begin(), progs.end());
        }
        // is_mt3=True uses range(128) for not_assigned in Python
        for (int p = 0; p < 128; ++p) {
            if (!assigned.count(p)) {
                ret[static_cast<int>(ret.size())] = {p};
            }
        }
    }
    return ret;
}

std::string instrument_group_from_names(const std::vector<std::string>& names) {
    std::ostringstream oss;
    for (size_t i = 0; i < names.size(); ++i) {
        auto it = MT3_FULL_PLUS_GROUP_NAMES.find(names[i]);
        if (it == MT3_FULL_PLUS_GROUP_NAMES.end()) {
            throw std::runtime_error("unknown instrument name: " + names[i]);
        }
        if (i) oss << ' ';
        oss << it->second;
    }
    return oss.str();
}

std::vector<std::string> resolve_instrument_names(const std::vector<std::string>& tokens) {
    std::vector<std::string> resolved;
    for (const auto& token : tokens) {
        std::string t = token;
        std::transform(t.begin(), t.end(), t.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        // trim
        while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.erase(t.begin());
        while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();

        if (MT3_FULL_PLUS_GROUP_NAMES.count(t)) {
            resolved.push_back(t);
            continue;
        }
        std::vector<std::string> hits;
        for (const auto& [name, gid] : MT3_FULL_PLUS_GROUP_NAMES) {
            (void)gid;
            if (name.find(t) != std::string::npos) hits.push_back(name);
        }
        if (hits.size() == 1) {
            resolved.push_back(hits[0]);
        } else if (!hits.empty()) {
            throw std::runtime_error("ambiguous instrument name: " + token);
        } else {
            throw std::runtime_error("unknown instrument name: " + token);
        }
    }
    return resolved;
}

std::vector<std::string> list_instrument_group_names() {
    std::vector<std::string> names;
    names.reserve(MT3_FULL_PLUS_GROUP_NAMES.size());
    for (const auto& [name, gid] : MT3_FULL_PLUS_GROUP_NAMES) {
        (void)gid;
        names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    return names;
}

MT3Tokenizer::MT3Tokenizer(int max_shift_steps, int frame_rate)
    : frame_rate_(frame_rate) {
    group_program_map_ = get_group_program_map_mt3_full_plus(true);
    vocab_ = build_event_vocab(max_shift_steps);
    for (int i = 0; i < static_cast<int>(vocab_.size()); ++i) {
        token_index_[{vocab_[i].type, vocab_[i].value}] = i;
    }
    eos_id_ = 1;  // SPECIAL_TOKENS index of EOS

    for (const auto& [name, gid] : MT3_FULL_PLUS_GROUP_NAMES) {
        auto it = group_program_map_.find(gid);
        if (it != group_program_map_.end() && !it->second.empty()) {
            program_to_name_[it->second.front()] = name;
        }
    }
}

int MT3Tokenizer::token_id(const std::string& type, int value) const {
    auto it = token_index_.find({type, value});
    if (it == token_index_.end()) {
        throw std::runtime_error("unknown token: " + type + "/" + std::to_string(value));
    }
    return it->second;
}

std::vector<int> MT3Tokenizer::tie_section_token_ids(
    const std::vector<std::pair<int, int>>& open_note_keys) const {
    std::vector<std::pair<int, int>> keys = open_note_keys;
    std::sort(keys.begin(), keys.end());
    std::vector<int> tokens;
    int program_state = -1;
    for (const auto& [program, pitch] : keys) {
        if (program != program_state) {
            tokens.push_back(token_id("program", program));
            program_state = program;
        }
        tokens.push_back(token_id("pitch", pitch));
    }
    tokens.push_back(token_id("tie", 0));
    return tokens;
}

std::vector<int> MT3Tokenizer::forbidden_token_ids(
    const std::vector<std::string>& instruments) const {
    for (const auto& n : instruments) {
        if (!MT3_FULL_PLUS_GROUP_NAMES.count(n)) {
            throw std::runtime_error("unknown instrument name: " + n);
        }
    }
    bool allow_drums = false;
    std::set<int> allowed_programs;
    for (const auto& name : instruments) {
        if (name == "drums") {
            allow_drums = true;
            continue;
        }
        int gid = MT3_FULL_PLUS_GROUP_NAMES.at(name);
        auto it = group_program_map_.find(gid);
        if (it != group_program_map_.end() && !it->second.empty()) {
            allowed_programs.insert(it->second.front());
        }
    }
    std::vector<int> forbidden;
    for (int token_id = 0; token_id < static_cast<int>(vocab_.size()); ++token_id) {
        const auto& event = vocab_[token_id];
        if (event.type == "program" && !allowed_programs.count(event.value)) {
            forbidden.push_back(token_id);
        } else if (event.type == "drum" && !allow_drums) {
            forbidden.push_back(token_id);
        }
    }
    return forbidden;
}

std::string MT3Tokenizer::instrument_for_program(int program) const {
    if (program == DRUM_PROGRAM) return "drums";
    auto it = program_to_name_.find(program);
    if (it != program_to_name_.end()) return it->second;
    return "program_" + std::to_string(program);
}

}  // namespace muscriptor
