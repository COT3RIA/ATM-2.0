#pragma once

#include <cmath>
#include <vector>

namespace muscriptor {

// HTK mel filterbank [n_freqs, n_mels] matching torchaudio mel_scale='htk', norm=None.
std::vector<float> melscale_fbanks(int n_freqs, float f_min, float f_max, int n_mels, int sample_rate);

struct MelSpectrogramConfig {
    int sample_rate = 16000;
    int n_fft = 2048;
    int hop_length = 160;
    int n_mels = 512;
    float power = 1.f;
    bool center = true;
    float eps = 1e-6f;
    bool log_scale = true;
};

// Compute log-mel: input mono wav [T] → output [n_frames, n_mels] row-major.
// Uses provided window [n_fft] and fb [n_freqs * n_mels] (row-major n_freqs major).
std::vector<float> compute_mel_spectrogram(
    const float* wav, size_t n_samples,
    const float* window,  // n_fft
    const float* fb,      // (n_fft/2+1) * n_mels
    const MelSpectrogramConfig& cfg,
    int* out_n_frames = nullptr);

// Project mel frames [n_frames, n_mels] with weight [dim, n_mels] (+ optional bias) → [n_frames, dim]
std::vector<float> mel_project(
    const float* mel, int n_frames, int n_mels,
    const float* weight,  // [dim, n_mels] row-major
    int dim,
    const float* bias = nullptr);

}  // namespace muscriptor
