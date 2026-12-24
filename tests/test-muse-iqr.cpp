// Standalone IQR smoke test. Compute the expected dot product with a Walsh
// basis vector and a direct wraparound gather, independent of the MM kernel.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool test(ggml_backend_t backend, ggml_type type, int bits) {
    constexpr int n = 256, k = 128, run = 128, column = 7;
    auto * ctx = ggml_init({8*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, type, k, n);
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    auto * y = ggml_mul_mat(ctx, w, a);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    float x[k], out[n];
    for (int j = 0; j < k; ++j) {
        x[j] = ((j ^ (j >> 1) ^ (j >> 2)) & 1) ? -1.f : 1.f;
    }
    auto code = [bits](int i) { return (i*13 + i/7) & ((1 << bits)-1); };
    for (int i = 0; i < n; ++i) {
        uint8_t * p = packed.data() + w->nb[1]*i;
        const float scale = 1.f/k;
        const uint32_t length = run;
        memcpy(p, &scale, 4);
        memcpy(p+4, &length, 4);
        for (int b = 0; b < bits; ++b) {
            int pos = bits*column+b;
            p[8+pos/8] |= ((code(i)>>b)&1) << (pos%8);
        }
    }
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(a, x, 0, sizeof(x));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, out, 0, sizeof(out));
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        unsigned state = 0;
        for (int j = 0; j*bits < 16; ++j) {
            state |= code(i/run*run + (i+run-j)%run) << (j*bits);
        }
        unsigned v = (state & (bits == 2 ? 32767u : 65535u))*0xb5297bu + 0x2545f491u;
        int expected = -126;
        for (int b = 0; b < 4; ++b) {
            expected += (v >> (8*b)) & 63;
        }
        ok &= out[i] == expected;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// A pair of routed experts, one tail-biting and one plain BF16.
// Alternating ids exercise both token and slot strides.
static bool test_bank(ggml_backend_t backend, int bits) {
    constexpr int k = 256, n = 128, experts = 64;
    auto * ctx = ggml_init({8*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, bits == 3 ? GGML_TYPE_IQR3_BANK : GGML_TYPE_IQR4_BANK, k, n, experts);
    auto * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, 2);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
    auto * y = ggml_mul_mat_id(ctx, w, a, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    const uint32_t directory[] = {8*experts, 0, 8*experts + k/32 + n*(4+k*unsigned(bits)/8), 1};
    memcpy(packed.data(), directory, sizeof(directory));
    auto * p = packed.data()+directory[0];
    const float scales[] = {1, 2};
    memcpy(p, scales, sizeof(scales));
    p += sizeof(scales);
    float x[2*k] = {}, out[4*n];
    for (int j = 128; j < k; j++) { x[j] = 1.0f/128; x[k+j] = 2.0f/128; }
    const int order[] = {0,1,1,0};
    for (int i = 0; i < n; ++i) {
        float scale = i+1;
        memcpy(p, &scale, 4);
        p[4+16*bits] = i & ((1<<bits)-1);
        p += 4+k*bits/8;
        const uint16_t one = 0x3f80;
        memcpy(packed.data()+directory[2]+2*(i*k+128), &one, 2);
    }
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(a, x, 0, sizeof(x));
    ggml_backend_tensor_set(ids, order, 0, sizeof(order));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, out, 0, sizeof(out));
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        unsigned state = 0;
        for (int j = 0; j*bits < 16; ++j) {
            state |= ((i+n-j) & ((1<<bits)-1)) << (j*bits);
        }
        unsigned v = (state & 65535u)*0xb5297bu + 0x2545f491u;
        int expected = -126;
        for (int b = 0; b < 4; ++b) { expected += (v >> (8*b)) & 63; }
        expected *= 2*(i+1);
        ok &= out[i] == expected && out[n+i] == 1.0f/128 && out[2*n+i] == 2.0f/128 && out[3*n+i] == 2*expected;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// Check both the QAD4 embedding lookup and the output projection, including
// a second token tile and the low/high nibble order.
static bool test_qad4(ggml_backend_t backend) {
    constexpr int k = 256, rows = 32, tokens = 17;
    auto * ctx = ggml_init({8*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_QAD4, k, rows);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
    auto * x = ggml_get_rows(ctx, w, ids);
    auto * y = ggml_mul_mat(ctx, w, x);
    GGML_ASSERT(ggml_backend_supports_op(backend, x) && ggml_backend_supports_op(backend, y));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    for (int i = 0; i < rows; ++i) {
        uint8_t * p = packed.data() + i*w->nb[1];
        const ggml_fp16_t coeff[] = {ggml_fp32_to_fp16(0.5f), ggml_fp32_to_fp16(-2.f)};
        memcpy(p, coeff, 4);
        memset(p+4, ((i%16) << 4) | 3, k/2);
    }
    int32_t indices[tokens];
    for (int t = 0; t < tokens; ++t) {
        indices[t] = rows-1-t;
    }
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float embeddings[k*tokens], logits[rows*tokens];
    ggml_backend_tensor_get(x, embeddings, 0, sizeof(embeddings));
    ggml_backend_tensor_get(y, logits, 0, sizeof(logits));
    bool ok = true;
    for (int t = 0; t < tokens; ++t) {
        const float hi = (indices[t]%16-2)*0.5f;
        for (int j = 0; j < k; ++j) {
            ok &= embeddings[t*k+j] == (j%2 ? hi : 0.5f);
        }
        for (int i = 0; i < rows; ++i) {
            ok &= logits[t*rows+i] == 128*(0.25f+hi*(i%16-2)*0.5f);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool test_iqr8(ggml_backend_t backend, bool rotate) {
    constexpr int k = 128, n = 128;
    auto * ctx = ggml_init({8*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQR8, k, n);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    auto * y = ggml_mul_mat(ctx, w, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf && ggml_backend_supports_op(backend, y));
    std::vector<uint8_t> packed(ggml_nbytes(w));
    float input[k] = {1.f}, output[n];
    for (int i = 0; i < n; ++i) {
        auto * p = packed.data() + i*w->nb[1];
        const float scale = 0.5f;
        memcpy(p, &scale, 4);
        p[4] = rotate;
        p[8] = i;
        p[9] = uint8_t(-2);
    }
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(x, input, 0, sizeof(input));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, output, 0, sizeof(output));
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        ok &= output[i] == 0.5f*(i-(rotate ? 2 : 0));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    auto backend = ggml_backend_init_by_type(argc > 1 && !strcmp(argv[1], "--gpu") ?
        GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) { return 2; }
    bool ok = test(backend, GGML_TYPE_IQR2, 2) && test(backend, GGML_TYPE_IQR3, 3) && test(backend, GGML_TYPE_IQR5, 5) &&
              test_bank(backend, 3) && test_bank(backend, 4);
    if (argc > 1 && !strcmp(argv[1], "--gpu")) {
        ok = ok && test_qad4(backend) && test_iqr8(backend, false) && test_iqr8(backend, true);
    }
    printf("%s IQR: %s\n", ggml_backend_name(backend), ok ? "pass" : "fail");
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
