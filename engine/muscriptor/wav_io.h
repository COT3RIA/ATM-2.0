#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace muscriptor {

bool write_wav_f32_mono(const std::string &path,
                        const std::vector<float> &samples,
                        int sample_rate);

std::vector<float> read_wav_f32_mono(const std::string &path, int *sample_rate);

}  // namespace muscriptor
