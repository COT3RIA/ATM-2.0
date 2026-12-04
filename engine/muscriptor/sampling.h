#pragma once

#include <vector>

namespace muscriptor {

// Sample one token from probs [card], optionally filtered by top-p or top-k.
int sample_from_probs(const std::vector<float>& probs, float top_p = 0.f, int top_k = 0);

int sample_top_k(std::vector<float> probs, int k);
int sample_top_p(std::vector<float> probs, float p);

int sample_stratified(
    std::vector<float> probs,
    int special_token,
    float first_temp,
    float second_temp = 1.f,
    float top_p = 0.f,
    int top_k = 0);

}  // namespace muscriptor
