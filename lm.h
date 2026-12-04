#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backend.h"
#include "transformer.h"  // TransformerConfig, create_sin_embedding, KVCache (host, tests)

namespace muscriptor {

struct ConditionTensor {
    std::vector<float> data;  // row-major [T, dim]
    int T = 0;
    int dim = 0;
};

struct GenerateConfig {
    int max_gen_len = 256;
    bool use_sampling = false;
    float temp = 1.f;
    int top_k = 0;
    float top_p = 0.f;
    float cfg_coef = 1.f;
    int early_stop_on_token = -1;
    int beam_size = 1;
    float beam_length_score_alpha = 0.75f;
    std::vector<int> forbidden_tokens;
    std::vector<int> prompt;
};

struct LMConfig {
    int card = 1393;
    int dim = 64;
    int num_heads = 4;
    int num_layers = 2;
    int hidden_scale = 4;
    float max_period = 10000.f;
};

class LMModel {
public:
    LMModel();
    ~LMModel();
    LMModel(LMModel&&);
    LMModel& operator=(LMModel&&);
    LMModel(const LMModel&) = delete;
    LMModel& operator=(const LMModel&) = delete;

    // Tiny random LM on the active ggml backend (CPU/Metal/CUDA) for unit tests.
    static LMModel create_random(const LMConfig& cfg, uint32_t seed = 0);

    // Load GGUF weights onto the best available backend (Metal/CUDA/CPU).
    static LMModel load_gguf(const std::string& path);

    int card() const;
    int dim() const;
    int initial_token_id() const;
    const LMConfig& config() const;
    bool on_gpu() const;
    const char* backend_name() const;

    // Forward: sequence tokens; conditions prepended when first_step.
    // host_cache is ignored for device path (kept for API compat with old tests).
    std::vector<float> forward(
        const std::vector<int>& sequence,
        const std::vector<ConditionTensor>& conditions,
        bool first_step,
        KVCache* host_cache = nullptr);

    std::vector<int> generate(
        const std::vector<ConditionTensor>& conditions,
        const GenerateConfig& gen_cfg,
        std::function<void(int token)> on_token = nullptr);

    // Reset device KV cache (call between chunks).
    void reset_cache();

    // Ensure KV capacity for prepend + gen length.
    void ensure_cache(int max_seq);

    TransformerConfig transformer_config() const;

    // Test helper: embedding row count (card+1)
    int emb_rows() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace muscriptor
