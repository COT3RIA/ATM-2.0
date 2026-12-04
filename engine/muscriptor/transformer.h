#pragma once

#include <cmath>
#include <vector>

namespace muscriptor {

// Sinusoidal PE: positions [T] → emb [T, dim], always fp32.
std::vector<float> create_sin_embedding(const std::vector<int64_t>& positions,
                                        int dim,
                                        float max_period = 10000.f);

struct AttnWeights {
    const float* in_proj = nullptr;   // [3D, D]
    const float* out_proj = nullptr;  // [D, D]
};

struct LayerWeights {
    AttnWeights attn;
    const float* norm1_w = nullptr;
    const float* norm1_b = nullptr;
    const float* norm2_w = nullptr;
    const float* norm2_b = nullptr;
    const float* linear1 = nullptr;  // [4D, D]
    const float* linear2 = nullptr;  // [D, 4D]
};

struct TransformerConfig {
    int dim = 768;
    int num_heads = 12;
    int num_layers = 14;
    int dim_ff = 3072;
    float max_period = 10000.f;
    float ln_eps = 1e-5f;
};

struct KVCache {
    // Per layer: K and V as [seq, heads, head_dim] packed, capacity preallocated
    std::vector<std::vector<float>> k;  // [n_layers][cap * heads * head_dim]
    std::vector<std::vector<float>> v;
    int offset = 0;
    int capacity = 0;
    int n_layers = 0;
    int n_heads = 0;
    int head_dim = 0;

    void init(int layers, int heads, int hd, int cap);
    void reset() { offset = 0; }
};

// Offline or streaming forward.
// x: [T, dim] row-major. For streaming decode T=1 and cache is updated.
// Returns [T, dim].
std::vector<float> transformer_forward(
    const float* x, int T,
    const TransformerConfig& cfg,
    const std::vector<LayerWeights>& layers,
    KVCache* cache,           // nullptr = offline, no cache write
    int position_offset = 0); // added to arange(T) for PE

}  // namespace muscriptor
