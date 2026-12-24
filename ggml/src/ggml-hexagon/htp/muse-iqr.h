#ifndef HTP_MUSE_IQR_H
#define HTP_MUSE_IQR_H

#include "hex-utils.h"
#include "hvx-utils.h"
#include "work-queue.h"

// Muse V4 stores a trellis across rows. Share each decoded block across
// verification tokens and keep only one batch of rotated activations in VTCM.
typedef uint32_t muse_u32 __attribute__((vector_size(128)));
typedef int32_t  muse_i32 __attribute__((vector_size(128)));
typedef float    muse_f32 __attribute__((vector_size(128)));

struct muse_job {
    const struct htp_tensor * w;
    const struct htp_tensor * x;
    const struct htp_tensor * y;
    float * rotated;
    unsigned first, count, run;
    bool gather;
};

static inline void muse_rotate(float * x, unsigned k) {
    for (unsigned h = 1; h < 128; h *= 2) {
        for (unsigned i = 0; i < k; i += 2*h) {
            for (unsigned j = i; j < i+h; ++j) {
                float a = x[j], b = x[j+h];
                x[j] = a+b;
                x[j+h] = a-b;
            }
        }
    }
}

static inline void muse_qad(const struct muse_job * job, unsigned nth, unsigned ith) {
    const unsigned k = job->w->ne[0];
    const unsigned rows = job->w->ne[1];
    const uint8_t * w = (const uint8_t *)(uintptr_t) job->w->data;
    const void * x = (const void *)(uintptr_t) job->x->data;
    float * y = (float *)(uintptr_t) job->y->data;
    const unsigned tasks = job->gather ? job->count : rows;
    for (unsigned r = ith; r < tasks; r += nth) {
        const unsigned row = job->gather ? ((const uint32_t *) x)[r] : r;
        const uint8_t * p = w + row*job->w->nb[1];
        float sums[16] = {0};
        for (unsigned col = 0; col < k; col += 256, p += 132) {
            __fp16 coeff[2];
            memcpy(coeff, p, sizeof(coeff));
            float block[256] __attribute__((aligned(128)));
            for (unsigned j = 0; j < 256; ++j) {
                block[j] = (float) coeff[0] * ((float) coeff[1] + ((p[4+j/2] >> (4*(j%2))) & 15));
            }
            if (job->gather) {
                memcpy(y+r*k+col, block, sizeof(block));
            } else {
                for (unsigned t = 0; t < job->count; ++t) {
                    const float * in = (const float *) x + (job->first+t)*k+col;
                    float dot = 0;
                    for (unsigned j = 0; j < 256; ++j) {
                        dot += in[j]*block[j];
                    }
                    sums[t] += dot;
                }
            }
        }
        if (!job->gather) {
            for (unsigned t = 0; t < job->count; ++t) {
                y[(job->first+t)*rows+r] = sums[t];
            }
        }
    }
}

static void muse_worker(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    (void) th;
    const struct muse_job * job = data;
    const struct htp_tensor * w = job->w;
    if (w->type == HTP_TYPE_QAD4) {
        muse_qad(job, nth, ith);
        return;
    }
    const unsigned bits = w->type == HTP_TYPE_IQR2 ? 2 : w->type == HTP_TYPE_IQR3 ? 3 : 5;
    const unsigned mask = bits == 2 ? 32767 : 65535;
    const unsigned k = w->ne[0], rows = w->ne[1];
    float * y = (float *)(uintptr_t) job->y->data;
    for (unsigned base = 32*ith; base < rows; base += 32*nth) {
        float sums[16][32] = {{0}};
        for (unsigned col = 0; col < k; col += 128) {
            muse_u32 state[4] = {{0}};
            for (int r = -(int)(15/bits); r < 32; ++r) {
                const unsigned row = base + r + (r < 0 && base%job->run == 0 ? job->run : 0);
                const uint8_t * p = (const uint8_t *)(uintptr_t) w->data + row*w->nb[1] + col/128*w->nb[0];
                float scale;
                memcpy(&scale, p, sizeof(scale));
                muse_f32 values[4];
                for (unsigned g = 0; g < 4; ++g) {
                    muse_u32 codes;
                    for (unsigned j = 0; j < 32; ++j) {
                        const unsigned bit = (32*g+j)*bits;
                        unsigned v = p[8+bit/8];
                        if (bit%8+bits > 8) {
                            v |= (unsigned) p[9+bit/8] << 8;
                        }
                        codes[j] = (v >> (bit%8)) & ((1u<<bits)-1);
                    }
                    state[g] = ((state[g] << bits) | codes) & mask;
                    if (r >= 0) {
                        muse_u32 v = (state[g]*0xb5297bu+0x2545f491u) & 0x3f3f3f3fu;
                        v = (v & 0xff00ffu) + ((v >> 8) & 0xff00ffu);
                        muse_i32 z = (muse_i32)((v & 65535u) + (v >> 16)) - 126;
                        values[g] = __builtin_convertvector(z, muse_f32);
                    }
                }
                if (r < 0) {
                    continue;
                }
                for (unsigned t = 0; t < job->count; ++t) {
                    const float * x = job->rotated + t*k+col;
                    muse_f32 dot = {0};
                    for (unsigned g = 0; g < 4; ++g) {
                        muse_f32 a;
                        memcpy(&a, x+32*g, sizeof(a));
                        dot += a*values[g];
                    }
                    muse_f32 reduced = (muse_f32) hvx_vec_reduce_sum_f32((HVX_Vector) dot);
                    sums[t][r] += scale*reduced[0];
                }
            }
        }
        for (unsigned t = 0; t < job->count; ++t) {
            memcpy(y+(job->first+t)*rows+base, sums[t], sizeof(sums[t]));
        }
    }
}

static int muse_execute(struct htp_ops_context * octx, bool gather) {
    const struct htp_tensor * w = octx->src[0], * x = octx->src[1], * y = octx->dst;
    const unsigned k = w->ne[0], rows = w->ne[1], tokens = y->ne[1];
    const bool qad = w->type == HTP_TYPE_QAD4;
    if (!k || !rows || !tokens || k % (qad ? 256 : 128) || y->type != HTP_TYPE_F32 ||
        htp_tensor_is_extended(w) || htp_tensor_is_extended(x) || htp_tensor_is_extended(y) ||
        (w->flags & HTP_TENSOR_TILED) || w->nb[1] != htp_tensor_get_row_size(w->type, k) ||
        (uint64_t) w->nb[1]*rows > w->size || (uint64_t) tokens*y->ne[0]*4 > y->size ||
        (gather ? !qad || x->type != HTP_TYPE_I32 || y->ne[0] != k || (uint64_t) tokens*4 > x->size
                : x->type != HTP_TYPE_F32 || y->ne[0] != rows || (uint64_t) tokens*k*4 > x->size)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    struct muse_job job = { .w = w, .x = x, .y = y, .rotated = (float *) octx->ctx->vtcm_base, .gather = gather };
    unsigned batch = 16;
    if (!qad) {
        memcpy(&job.run, (const uint8_t *)(uintptr_t) w->data+4, 4);
        if (job.run < 128 || job.run > 1024 || (job.run & (job.run-1)) || rows%job.run ||
            w->nb[0] != htp_tensor_get_row_size(w->type, 128)) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        batch = MIN(batch, octx->ctx->vtcm_size / (k*sizeof(float)));
        if (!batch) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
    }
    hex_l2flush((void *)(uintptr_t) x->data, x->size);
    hex_l2flush((void *)(uintptr_t) y->data, y->size);
    if (gather) {
        for (unsigned t = 0; t < tokens; ++t) {
            if (((const uint32_t *)(uintptr_t) x->data)[t] >= rows) {
                return HTP_STATUS_INVAL_PARAMS;
            }
        }
        batch = tokens;
    }
    for (job.first = 0; job.first < tokens; job.first += batch) {
        job.count = MIN(tokens-job.first, batch);
        if (!qad) {
            memcpy(job.rotated, (const float *)(uintptr_t) x->data + job.first*k, job.count*k*sizeof(float));
            for (unsigned t = 0; t < job.count; ++t) {
                muse_rotate(job.rotated+t*k, k);
            }
        }
        work_queue_run(octx->ctx->hvx_queue, muse_worker, &job, octx->ctx->n_hvx);
    }
    hex_l2flush((void *)(uintptr_t) y->data, y->size);
    return HTP_STATUS_OK;
}

#endif
