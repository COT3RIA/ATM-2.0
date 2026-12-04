#pragma once

#include <cstdio>
#include <stdexcept>
#include <string>
#include <fstream>
#include <vector>

#include "gguf.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "backend.h"

namespace muscriptor {

class GgufModel {
public:
    explicit GgufModel(const std::string &path) {
        struct gguf_init_params params = {/*.no_alloc =*/ false, /*.ctx =*/ &ctx_};
        gguf_ = gguf_init_from_file(path.c_str(), params);
        if (!gguf_) {
            throw std::runtime_error("failed to load GGUF file: " + path);
        }
    }

    ~GgufModel() {
        if (ctx_) ggml_free(ctx_);
        if (gguf_) gguf_free(gguf_);
    }

    GgufModel(const GgufModel &) = delete;
    GgufModel &operator=(const GgufModel &) = delete;

    struct ggml_context *ctx() const { return ctx_; }

    struct ggml_tensor *tensor(const std::string &name) const {
        struct ggml_tensor *t = ggml_get_tensor(ctx_, name.c_str());
        if (!t) {
            throw std::runtime_error("GGUF file is missing tensor: " + name);
        }
        return t;
    }

    bool has_tensor(const std::string &name) const {
        return ggml_get_tensor(ctx_, name.c_str()) != nullptr;
    }

    bool has_key(const std::string &key) const {
        return gguf_find_key(gguf_, key.c_str()) >= 0;
    }

    int32_t kv_i32(const std::string &key) const {
        int64_t id = find_key(key);
        enum gguf_type t = gguf_get_kv_type(gguf_, id);
        if (t == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(gguf_, id));
        return gguf_get_val_i32(gguf_, id);
    }

    int32_t kv_i32_or(const std::string &key, int32_t def) const {
        int64_t id = gguf_find_key(gguf_, key.c_str());
        if (id < 0) return def;
        enum gguf_type t = gguf_get_kv_type(gguf_, id);
        if (t == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(gguf_, id));
        return gguf_get_val_i32(gguf_, id);
    }

    float kv_f32(const std::string &key) const {
        return gguf_get_val_f32(gguf_, find_key(key));
    }

    float kv_f32_or(const std::string &key, float def) const {
        int64_t id = gguf_find_key(gguf_, key.c_str());
        return id < 0 ? def : gguf_get_val_f32(gguf_, id);
    }

    std::string kv_str(const std::string &key) const {
        return gguf_get_val_str(gguf_, find_key(key));
    }

    struct gguf_context *gguf() const { return gguf_; }

private:
    int64_t find_key(const std::string &key) const {
        int64_t id = gguf_find_key(gguf_, key.c_str());
        if (id < 0) {
            throw std::runtime_error("GGUF file is missing metadata key: " + key);
        }
        return id;
    }

    struct gguf_context *gguf_ = nullptr;
    struct ggml_context *ctx_ = nullptr;
};

class GgufModelGPU {
public:
    explicit GgufModelGPU(const std::string &path, ggml_backend_t backend)
        : path_(path), backend_(backend) {
        struct gguf_init_params params = {/*.no_alloc =*/ true, /*.ctx =*/ &ctx_};
        gguf_ = gguf_init_from_file(path.c_str(), params);
        if (!gguf_) {
            throw std::runtime_error("failed to load GGUF file: " + path);
        }

        // ATM patch: portable file reading (no mmap, so it also builds with MSVC)
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("failed to open GGUF file: " + path);
        }

        data_offset_ = gguf_get_data_offset(gguf_);
        buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
        if (!buffer_) {
            throw std::runtime_error("failed to allocate tensors on backend");
        }
        ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        size_t total_bytes = 0;
        std::vector<unsigned char> tmp;
        int64_t n_tensors = gguf_get_n_tensors(gguf_);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char* name = gguf_get_tensor_name(gguf_, i);
            size_t offset = gguf_get_tensor_offset(gguf_, i);
            size_t size = gguf_get_tensor_size(gguf_, i);
            struct ggml_tensor* t = ggml_get_tensor(ctx_, name);
            if (t) {
                tmp.resize(size);
                in.seekg(static_cast<std::streamoff>(data_offset_ + offset), std::ios::beg);
                in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(size));
                if (!in) {
                    throw std::runtime_error("failed to read GGUF tensor data: " + path);
                }
                ggml_backend_tensor_set(t, tmp.data(), 0, size);
                total_bytes += size;
            }
        }

        std::fprintf(stderr, "[%s] loaded %.1f MB to %s\n",
                     path.c_str(), total_bytes / (1024.0 * 1024.0),
                     ggml_backend_name(backend));
    }

    ~GgufModelGPU() {
        if (buffer_) ggml_backend_buffer_free(buffer_);
        if (ctx_) ggml_free(ctx_);
        if (gguf_) gguf_free(gguf_);
    }

    GgufModelGPU(const GgufModelGPU &) = delete;
    GgufModelGPU &operator=(const GgufModelGPU &) = delete;

    struct ggml_context *ctx() const { return ctx_; }

    struct ggml_tensor *tensor(const std::string &name) const {
        struct ggml_tensor *t = ggml_get_tensor(ctx_, name.c_str());
        if (!t) {
            throw std::runtime_error("GGUF file is missing tensor: " + name);
        }
        return t;
    }

    bool has_tensor(const std::string &name) const {
        return ggml_get_tensor(ctx_, name.c_str()) != nullptr;
    }

    bool has_key(const std::string &key) const {
        return gguf_find_key(gguf_, key.c_str()) >= 0;
    }

    int32_t kv_i32(const std::string &key) const {
        int64_t id = find_key(key);
        enum gguf_type t = gguf_get_kv_type(gguf_, id);
        if (t == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(gguf_, id));
        return gguf_get_val_i32(gguf_, id);
    }

    int32_t kv_i32_or(const std::string &key, int32_t def) const {
        int64_t id = gguf_find_key(gguf_, key.c_str());
        if (id < 0) return def;
        enum gguf_type t = gguf_get_kv_type(gguf_, id);
        if (t == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(gguf_, id));
        return gguf_get_val_i32(gguf_, id);
    }

    float kv_f32(const std::string &key) const {
        return gguf_get_val_f32(gguf_, find_key(key));
    }

    float kv_f32_or(const std::string &key, float def) const {
        int64_t id = gguf_find_key(gguf_, key.c_str());
        return id < 0 ? def : gguf_get_val_f32(gguf_, id);
    }

    std::string kv_str(const std::string &key) const {
        return gguf_get_val_str(gguf_, find_key(key));
    }

    ggml_backend_t backend() const { return backend_; }

private:
    int64_t find_key(const std::string &key) const {
        int64_t id = gguf_find_key(gguf_, key.c_str());
        if (id < 0) {
            throw std::runtime_error("GGUF file is missing metadata key: " + key);
        }
        return id;
    }

    std::string path_;
    ggml_backend_t backend_;
    struct gguf_context *gguf_ = nullptr;
    struct ggml_context *ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    size_t data_offset_ = 0;
};

}  // namespace muscriptor
