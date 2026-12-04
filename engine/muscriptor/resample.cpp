#include "resample.h"

#include <algorithm>
#include <cmath>

namespace muscriptor {

std::vector<float> resample_frac(const std::vector<float>& input, int old_sr, int new_sr) {
    if (input.empty() || old_sr <= 0 || new_sr <= 0) return {};
    if (old_sr == new_sr) return input;

    double ratio = static_cast<double>(new_sr) / static_cast<double>(old_sr);
    size_t out_len = static_cast<size_t>(std::llround(input.size() * ratio));
    if (out_len == 0) return {};

    std::vector<float> out(out_len);
    for (size_t i = 0; i < out_len; ++i) {
        double src = static_cast<double>(i) / ratio;
        size_t i0 = static_cast<size_t>(src);
        size_t i1 = std::min(i0 + 1, input.size() - 1);
        double frac = src - static_cast<double>(i0);
        out[i] = static_cast<float>((1.0 - frac) * input[i0] + frac * input[i1]);
    }
    return out;
}

}  // namespace muscriptor
