#pragma once

#include <vector>

namespace muscriptor {

// Julius-style fractional resampling (linear for common ratios).
// For exact training parity we primarily need 48k/44.1k → 16k.
std::vector<float> resample_frac(const std::vector<float>& input,
                                 int old_sr,
                                 int new_sr);

}  // namespace muscriptor
