#pragma once
// Note type, audio helpers (band-limited resampling, tempo from the audio, musical key) shared by the plugin.
//
// The notes themselves come from the MuScriptor model (see MuEngine.h). This file has no JUCE dependency.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace a2m
{
struct Note
{
    double startSec = 0.0;
    double endSec   = 0.0;
    int    pitch    = 60;
    int    velocity = 100;
    bool   drum     = false;      // percussion hit (written to MIDI channel 10)
    int    program  = 0;          // General MIDI program (instrument) of a pitched note
    int    channel  = 1;          // MIDI channel 1..16 the note is sent / written on
};

namespace detail
{
constexpr double kPi = 3.14159265358979323846;
constexpr int    kSampleRate    = 22050;

inline double bessel0 (double x)
{
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 40; ++k)
    {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
    }
    return sum;
}

// Band-limited resampling (windowed sinc, polyphase table with linear interpolation)
inline std::vector<float> resampleTo (const std::vector<float>& in, double sampleRate, double targetRate)
{
    if (std::abs (sampleRate - targetRate) < 0.5)
        return in;

    const double ratio  = targetRate / sampleRate;                // output samples per input sample
    const double cutoff = 0.5 * std::min (1.0, ratio) * 0.96;               // cycles per input sample
    const int half = (int) std::ceil (14.0 / (2.0 * cutoff));               // input samples on each side
    constexpr int sub = 512;
    constexpr double beta = 8.0;

    std::vector<float> table ((size_t) (2 * half) * (sub + 1));
    const double i0beta = bessel0 (beta);
    for (int s = 0; s <= sub; ++s)
    {
        const double frac = (double) s / sub;
        for (int k = 0; k < 2 * half; ++k)
        {
            const double t = (double) (k - half + 1) - frac;                // distance from the output position
            const double x = 2.0 * cutoff * t;
            const double sinc = std::abs (x) < 1.0e-9 ? 1.0 : std::sin (kPi * x) / (kPi * x);
            const double r = t / half;
            const double win = std::abs (r) >= 1.0 ? 0.0 : bessel0 (beta * std::sqrt (1.0 - r * r)) / i0beta;
            table[(size_t) s * (size_t) (2 * half) + (size_t) k] = (float) (2.0 * cutoff * sinc * win);
        }
    }

    const size_t outLen = (size_t) ((double) in.size() * ratio);
    std::vector<float> out (outLen);
    const long n = (long) in.size();

    for (size_t o = 0; o < outLen; ++o)
    {
        const double pos = (double) o / ratio;
        const long i = (long) std::floor (pos);
        const double fpos = (pos - (double) i) * sub;
        const int s0 = (int) fpos;
        const float w1 = (float) (fpos - s0);
        const float* t0 = table.data() + (size_t) s0 * (size_t) (2 * half);
        const float* t1 = t0 + (size_t) (2 * half);

        float acc = 0.0f;
        const long base = i - half + 1;
        for (int k = 0; k < 2 * half; ++k)
        {
            const long idx = base + k;
            if (idx < 0 || idx >= n)
                continue;
            acc += in[(size_t) idx] * (t0[k] + w1 * (t1[k] - t0[k]));
        }
        out[o] = acc;
    }
    return out;
}
}

//==============================================================================
// Onset strength of the audio itself: log-compressed band energies (48 bands, 50 Hz..10 kHz), half-wave rectified
// difference, local level removed. Used only for the tempo: it hears drums and attacks the note model does not.
inline std::vector<float> computeBeatEnvelope (const std::vector<float>& x)
{
    constexpr int N = 1024, H = 256, NB = 48, HALF = N / 2 + 1;
    const long frames = (long) x.size() >= N ? ((long) x.size() - N) / H + 1 : 0;
    if (frames < 8)
        return {};

    std::vector<double> win ((size_t) N), cosT ((size_t) N / 2), sinT ((size_t) N / 2);
    double wsum = 0.0;
    for (int i = 0; i < N; ++i) { win[(size_t) i] = 0.5 - 0.5 * std::cos (2.0 * detail::kPi * i / N); wsum += win[(size_t) i]; }
    for (int i = 0; i < N / 2; ++i) { cosT[(size_t) i] = std::cos (2.0 * detail::kPi * i / N); sinT[(size_t) i] = -std::sin (2.0 * detail::kPi * i / N); }

    int lo[NB + 1];
    for (int b = 0; b <= NB; ++b)
    {
        const double fe = 50.0 * std::pow (10000.0 / 50.0, (double) b / NB);
        lo[b] = (int) std::ceil (fe / ((double) detail::kSampleRate / N) - 1e-9);
    }

    std::vector<double> re ((size_t) N), im ((size_t) N), prev ((size_t) NB, 0.0), cur ((size_t) NB);
    std::vector<float> env ((size_t) frames, 0.0f);
    for (long f = 0; f < frames; ++f)
    {
        for (int i = 0; i < N; ++i) { re[(size_t) i] = x[(size_t) (f * H + i)] * win[(size_t) i]; im[(size_t) i] = 0.0; }
        // radix-2 FFT in place
        for (int i = 1, j = 0; i < N; ++i)
        {
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { std::swap (re[(size_t) i], re[(size_t) j]); std::swap (im[(size_t) i], im[(size_t) j]); }
        }
        for (int len = 2; len <= N; len <<= 1)
        {
            const int step = N / len, halfLen = len / 2;
            for (int i = 0; i < N; i += len)
                for (int k = 0; k < halfLen; ++k)
                {
                    const double wr = cosT[(size_t) (k * step)], wi = sinT[(size_t) (k * step)];
                    const size_t a = (size_t) (i + k), b = a + (size_t) halfLen;
                    const double tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr; im[b] = im[a] - ti;
                    re[a] += tr; im[a] += ti;
                }
        }
        double flux = 0.0;
        for (int b = 0; b < NB; ++b)
        {
            const int a0 = lo[b], a1 = std::max (a0 + 1, std::min (HALF, lo[b + 1]));
            double s = 0.0;
            for (int k = a0; k < a1 && k < HALF; ++k)
                s += std::sqrt (re[(size_t) k] * re[(size_t) k] + im[(size_t) k] * im[(size_t) k]) / wsum;
            cur[(size_t) b] = std::log1p (40.0 * s / std::max (1, std::min (HALF, a1) - a0));
            if (f > 0) flux += std::max (0.0, cur[(size_t) b] - prev[(size_t) b]);
        }
        prev = cur;
        env[(size_t) f] = (float) (flux / NB);
    }

    // remove the slowly varying level (about 1 s window)
    const int w = 43;
    std::vector<double> csum ((size_t) frames + 1, 0.0);
    for (long f = 0; f < frames; ++f) csum[(size_t) f + 1] = csum[(size_t) f] + env[(size_t) f];
    std::vector<float> out ((size_t) frames);
    for (long f = 0; f < frames; ++f)
    {
        const long a = std::max<long> (0, f - w), b = std::min<long> (frames, f + w + 1);
        out[(size_t) f] = (float) std::max (0.0, env[(size_t) f] - (csum[(size_t) b] - csum[(size_t) a]) / (2.0 * w + 1.0));
    }
    return out;
}

// Tempo estimate (BPM) from the note-onset activity of the network output; 0 = not sure.
// Used for the MIDI file's tempo when the DAW does not tell us the project tempo.
inline double estimateBpmFromEnvelope (const std::vector<float>& envIn)
{
    const int F = (int) envIn.size();
    const double fps = (double) detail::kSampleRate / 256.0;
    if (F < 600)
        return 0.0;
    double mean = 0.0;
    for (float v : envIn) mean += v;
    mean /= F;
    std::vector<double> e ((size_t) F);
    for (int f = 0; f < F; ++f) e[(size_t) f] = envIn[(size_t) f] - mean;

    const int maxLag = (int) (4.0 * fps);
    std::vector<double> ac ((size_t) maxLag + 2, 0.0);
    for (int lag = 1; lag <= maxLag + 1; ++lag)
    {
        double s = 0.0;
        for (int f = lag; f < F; ++f) s += e[(size_t) f] * e[(size_t) (f - lag)];
        ac[(size_t) lag] = std::max (0.0, s / (double) (F - lag));
    }
    auto at = [&] (double lag)
    {
        if (lag < 1.0 || lag >= (double) maxLag) return 0.0;
        const int i = (int) lag;
        const double fr = lag - i;
        return ac[(size_t) i] * (1.0 - fr) + ac[(size_t) i + 1] * fr;
    };

    double best = 0.0, bestBpm = 0.0, total = 0.0;
    int count = 0;
    for (double bpm = 55.0; bpm <= 190.0 + 1e-9; bpm += 0.25)
    {
        const double lag = 60.0 / bpm * fps;
        double score = at (lag) + 0.5 * at (2.0 * lag) + 0.5 * at (3.0 * lag) + 0.5 * at (4.0 * lag) + 0.2 * at (0.5 * lag);
        const double oct = std::log2 (bpm / 112.0);
        score *= std::exp (-0.5 * oct * oct / (0.55 * 0.55));
        total += score;
        ++count;
        if (score > best) { best = score; bestBpm = bpm; }
    }
    if (bestBpm <= 0.0 || best < 1.5 * total / (double) std::max (1, count))      // flat: nothing periodic
        return 0.0;
    const double snapped = std::round (bestBpm);
    return std::abs (bestBpm - snapped) < 0.7 ? snapped : std::round (bestBpm * 10.0) / 10.0;
}

inline double estimateBpm (const std::vector<float>& beatEnv)
{
    return beatEnv.empty() ? 0.0 : estimateBpmFromEnvelope (beatEnv);
}

// ---------------------------------------------------------------------------------------------
// Musical key from the transcribed notes: pitch-class profile (weighted by duration and loudness)
// compared with the Krumhansl-Kessler major / minor profiles (Pearson correlation).
struct KeyResult
{
    bool valid = false;
    int  tonic = 0;           // 0 = C ... 11 = B
    bool minor = false;
    int  altTonic = 0;        // the second best key (often the relative major / minor)
    bool altMinor = false;
    int  level = 0;           // confidence: 1 = low, 2 = medium, 3 = high
    float score = 0.0f;       // correlation of the best key
    float gap = 0.0f;         // distance to the second best
};

inline KeyResult estimateKey (const std::vector<Note>& notes)
{
    KeyResult out;
    if (notes.size() < 4)
        return out;

    double chroma[12] = {};
    double total = 0.0;
    for (const auto& n : notes)
    {
        const double d = std::min (2.0, std::max (0.05, n.endSec - n.startSec));
        const double w = std::sqrt (d) * (0.4 + 0.6 * n.velocity / 127.0);
        chroma[((n.pitch % 12) + 12) % 12] += w;
        total += w;
    }
    if (total <= 0.0)
        return out;

    static const double major[12] = { 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88 };
    static const double minor[12] = { 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17 };

    auto corr = [&] (const double* prof, int tonic)
    {
        double mx = 0, my = 0;
        for (int i = 0; i < 12; ++i) { mx += chroma[(i + tonic) % 12]; my += prof[i]; }
        mx /= 12; my /= 12;
        double sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < 12; ++i)
        {
            const double a = chroma[(i + tonic) % 12] - mx, b = prof[i] - my;
            sxy += a * b; sxx += a * a; syy += b * b;
        }
        return sxx > 0 && syy > 0 ? sxy / std::sqrt (sxx * syy) : 0.0;
    };

    struct C { double r; int t; bool m; };
    C best { -2, 0, false }, second { -2, 0, false };
    for (int t = 0; t < 12; ++t)
        for (int m = 0; m < 2; ++m)
        {
            const C c { corr (m ? minor : major, t), t, m == 1 };
            if (c.r > best.r)        { second = best; best = c; }
            else if (c.r > second.r) { second = c; }
        }

    out.valid = true;
    out.tonic = best.t;   out.minor = best.m;
    out.altTonic = second.t;  out.altMinor = second.m;
    out.score = (float) best.r;
    out.gap = (float) (best.r - second.r);

    if (best.r >= 0.78 && out.gap >= 0.05 && notes.size() >= 16)       out.level = 3;
    else if (best.r >= 0.62 && out.gap >= 0.02 && notes.size() >= 8)   out.level = 2;
    else                                                                out.level = 1;
    return out;
}

inline const char* keyName (int tonic)
{
    static const char* n[12] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
    return n[((tonic % 12) + 12) % 12];
}

} // namespace a2m
