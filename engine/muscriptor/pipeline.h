#pragma once

#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "events.h"
#include "lm.h"
#include "mt3.h"
#include "vocab.h"

namespace muscriptor {

// Thrown out of transcribe() when TranscribeOptions::cancelled returns true (ATM addition)
struct Cancelled : std::exception {
    const char* what() const noexcept override { return "cancelled"; }
};

struct TranscribeOptions {
    bool use_sampling = false;
    float temperature = 1.f;
    float cfg_coef = 1.f;
    std::vector<std::string> instruments;  // exact names; empty = unrestricted
    int batch_size = 0;  // 0 = auto
    bool no_eos_is_ok = true;
    int beam_size = 1;
    bool prelude_forcing = true;
    int max_gen_len = 2000;
    // --- ATM additions ---
    std::function<bool()> cancelled;           // polled between tokens; true = stop (throws Cancelled)
    std::function<void(int done, int total)> progress;   // called after every 5 s chunk
};

class TranscriptionModel {
public:
    TranscriptionModel(std::shared_ptr<LMModel> model, MT3Tokenizer tokenizer);

    static TranscriptionModel load_gguf(const std::string& path);

    // Transcribe mono float audio already at 16 kHz.
    std::vector<DecodedEvent> transcribe(const std::vector<float>& wav_16k,
                                         const TranscribeOptions& opts = {});

    std::vector<uint8_t> transcribe_to_midi(const std::vector<float>& wav_16k,
                                            const TranscribeOptions& opts = {});

    // Same decoding, but returns the cleaned-up notes (ATM addition).
    std::vector<Note> transcribe_notes(const std::vector<float>& wav_16k,
                                       const TranscribeOptions& opts = {});

    // Load audio file (WAV), resample to 16 kHz mono, transcribe.
    std::vector<DecodedEvent> transcribe_file(const std::string& path,
                                              const TranscribeOptions& opts = {});

    MT3Tokenizer& tokenizer() { return tokenizer_; }
    LMModel& model() { return *model_; }

    // Exposed for tests
    int resolve_batch_size(int batch_size, bool prelude_forcing) const;

    // Build mel condition from a 5s chunk (uses synthetic hann+fb if no GGUF mel weights).
    ConditionTensor encode_mel_chunk(const float* wav, size_t n_samples);

    // Full condition prefix matching Python: instrument_group, dataset_name, self_wav.
    // When instruments is non-empty, instrument_group uses those class embeddings.
    std::vector<ConditionTensor> build_conditions(
        const float* wav, size_t n_samples,
        const std::vector<std::string>& instruments = {});

    void set_mel_weights(std::vector<float> window, std::vector<float> fb,
                         std::vector<float> proj_w, std::vector<float> proj_b,
                         int n_mels, int dim);

private:
    ConditionTensor embed_instrument_group(const std::vector<std::string>& instruments) const;

    std::shared_ptr<LMModel> model_;
    MT3Tokenizer tokenizer_;

    // Mel conditioner weights (optional; synthetic if empty)
    std::vector<float> mel_window_;
    std::vector<float> mel_fb_;
    std::vector<float> mel_proj_w_;
    std::vector<float> mel_proj_b_;
    int n_mels_ = 512;
    bool has_mel_weights_ = false;

    // ClassConditioner tables: row-major [n_classes, dim].
    // Python uses embed(tokenize(x)+1); null → row 1, group_id g → row g+2.
    std::vector<float> instrument_group_embed_;
    int instrument_group_rows_ = 0;
    ConditionTensor dataset_name_null_;
    bool has_class_conditioners_ = false;

    static constexpr int kSampleRate = 16000;
    static constexpr float kSegmentDuration = 5.f;
};

}  // namespace muscriptor
