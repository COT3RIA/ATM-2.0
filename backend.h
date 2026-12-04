#pragma once

#include <cstdio>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

namespace muscriptor {

struct BackendPair {
    ggml_backend_t backend;
    ggml_backend_t cpu_backend;
    ggml_backend_sched_t sched;
    bool has_gpu;
};

BackendPair backend_init(const char* name);
ggml_backend_sched_t backend_sched_new(const BackendPair& bp, size_t graph_size);
void backend_release(ggml_backend_t backend, ggml_backend_t cpu_backend);
BackendPair& global_backend_pair();

struct WeightCtx {
    struct ggml_context* ctx;
    ggml_backend_buffer_t buffer;

    struct PendingCopy {
        ggml_tensor* tensor;
        const void* src;
        size_t size;
        size_t offset;
    };
    std::vector<PendingCopy> pending;
};

inline bool wctx_init(WeightCtx* wctx, size_t n_tensors) {
    size_t ctx_size = ggml_tensor_overhead() * n_tensors + 1024;
    struct ggml_init_params params = {ctx_size, nullptr, true};
    wctx->ctx = ggml_init(params);
    wctx->buffer = nullptr;
    wctx->pending.clear();
    return wctx->ctx != nullptr;
}

inline bool wctx_alloc(WeightCtx* wctx, ggml_backend_t backend) {
    if (!wctx->ctx) return false;
    wctx->buffer = ggml_backend_alloc_ctx_tensors(wctx->ctx, backend);
    if (!wctx->buffer) return false;
    ggml_backend_buffer_set_usage(wctx->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    size_t total_bytes = 0;
    for (const auto& p : wctx->pending) {
        ggml_backend_tensor_set(p.tensor, p.src, p.offset, p.size);
        total_bytes += p.size;
    }
    std::fprintf(stderr, "[weights] transferred %.1f MB to %s\n",
                 total_bytes / (1024.0 * 1024.0), ggml_backend_name(backend));
    wctx->pending.clear();
    return true;
}

inline void wctx_free(WeightCtx* wctx) {
    if (wctx->buffer) {
        ggml_backend_buffer_free(wctx->buffer);
        wctx->buffer = nullptr;
    }
    if (wctx->ctx) {
        ggml_free(wctx->ctx);
        wctx->ctx = nullptr;
    }
    wctx->pending.clear();
}

}  // namespace muscriptor
