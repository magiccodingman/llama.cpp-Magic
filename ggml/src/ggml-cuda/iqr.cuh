#pragma once

// One block handles 16 successive rows in the same tail-biting run.
// Rotate the activations in shared memory. No expanded weight buffer.
template<int bits>
static __global__ void iqr_mm_kernel(const uint8_t * w, const float * x, float * y,
                                    int k, int stride, int xs, int ys,
                                    const int * ids = nullptr, int id_stride = 0, int x_slots = 65536,
                                    int xt = 0, int yt = 0, int count = 0, size_t bytes = 0) {
    constexpr int rows = 16;
    constexpr int mask = bits == 2 ? 32767 : 65535;
    const int base = blockIdx.x*rows;
    const int j = threadIdx.x;
    x += (blockIdx.y%x_slots)*xs + blockIdx.z*xt;
    y += blockIdx.y*ys + blockIdx.z*yt + base;
    bool plain = false;
    if (ids) {
        const unsigned id = ids[blockIdx.z*id_stride + blockIdx.y];
        if (id >= (unsigned)count || 8ull*count > bytes) { return; }
        const unsigned off = ((const unsigned *)w)[2*id];
        plain = ((const unsigned *)w)[2*id+1] != 0;
        stride = plain ? k*2 : 4+k*bits/8;
        if (off%4 || off + (size_t)gridDim.x*rows*stride + (plain ? 0 : k/32) > bytes) { return; }
        w += off;
    }
    __shared__ float buf[rows][128];
    float sums[rows] = {};
    const unsigned run = ids || bits == 8 ? 128 : *(const unsigned *)(w+4);
    if (run < 128 || run > 1024 || (run & (run-1)) || gridDim.x*rows%run) {
        return;
    }
    for (int col = 0; col < k; col += 128) {
        float v = x[col+j];
        if (plain) {
            for (int r = 0; r < rows; r++) {
                sums[r] += __uint_as_float((unsigned)((const uint16_t *)w)[(base+r)*k+col+j]<<16)*v;
            }
            continue;
        }
        for (int h = 1; h < 128 && (bits != 8 || w[4]); h *= 2) {
            buf[0][j] = v;
            __syncthreads();
            v = ((j & h) ? -v : v) + buf[0][j ^ h];
            __syncthreads();
        }
        if (bits == 8) {
            for (int r = 0; r < rows; r++) {
                const uint8_t * p = w + (size_t)(base+r)*stride + col/128*136;
                sums[r] += v * (int8_t)p[8+j] * *(const float *)p;
            }
            continue;
        }
        unsigned st = 0;
        const int bit = j*bits;
        #pragma unroll
        for (int r = -(15/bits); r < rows; r++) {
            const int row = base+r+(base%run == 0 && r < 0 ? run : 0);
            const uint8_t * p = w + (size_t)row*stride + (col/128)*(8+16*bits);
            const uint8_t * row_ptr = ids ? w+k/32+(size_t)row*stride : p;
            const uint8_t * codes = ids ? row_ptr+4+col*bits/8 : p+8;
            unsigned code = codes[bit/8];
            if (bit%8+bits > 8) {
                code |= (unsigned)codes[1+bit/8] << 8;
            }
            st = ((st << bits) | ((code >> (bit%8)) & ((1u<<bits)-1))) & mask;
            if (r >= 0) {
                unsigned a = (st*0xb5297bu+0x2545f491u) & 0x3f3f3f3fu;
                a = (a & 0xff00ffu) + (a>>8 & 0xff00ffu);
                const int value = (int)((a & 65535)+(a>>16))-126;
                sums[r] += value*v*(*(const float *)row_ptr)*(ids ? ((const float *)w)[col/128] : 1.0f);
            }
        }
    }
    for (int r = 0; r < rows; r++) {
        buf[r][j] = sums[r];
    }
    __syncthreads();
    // Eight lanes per output row.
    const int row = j/8;
    float sum = 0;
    for (int i = j%8; i < 128; i += 8) {
        sum += buf[row][i];
    }
    __syncthreads();
    buf[row][j%8] = sum;
    __syncthreads();
    if (j < rows) {
        float total = 0;
        for (int i = 0; i < 8; i++) {
            total += buf[j][i];
        }
        y[j] = total;
    }
}

static __global__ void qad4_mm_kernel(const uint8_t * w, const float * x, float * y,
                                     int k, int stride, int xs, int ys) {
    __shared__ float buf[128];
    const int j = threadIdx.x;
    float sum = 0;
    x += blockIdx.y*xs;
    w += (size_t)blockIdx.x*stride;
    for (int i = 0; i < k; i += 256, w += 132) {
        const float scale = __half2float(((const half *)w)[0]);
        const float off = __half2float(((const half *)w)[1]);
        const unsigned q = w[4+j];
        sum += scale*((off+(q&15))*x[i+2*j] + (off+(q>>4))*x[i+2*j+1]);
    }
    buf[j] = sum;
    for (int h = 64; h; h >>= 1) {
        __syncthreads();
        if (j < h) {
            buf[j] += buf[j+h];
        }
    }
    if (!j) {
        y[blockIdx.y*ys+blockIdx.x] = buf[0];
    }
}

static void ggml_cuda_iqr_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (dst->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = dst->src[2];
        const dim3 grid(w->ne[1]/16, ids->ne[0], ids->ne[1]);
#define BANK(bits) iqr_mm_kernel<bits><<<grid,128,0,ctx.stream()>>>((const uint8_t *)w->data, \
        (const float *)x->data, (float *)dst->data, w->ne[0], 0, x->nb[1]/4, dst->nb[1]/4, \
        (const int *)ids->data, ids->nb[1]/4, x->ne[1], x->nb[2]/4, dst->nb[2]/4, w->ne[2], ggml_nbytes(w))
        if (w->type == GGML_TYPE_IQR3_BANK) { BANK(3); } else { BANK(4); }
#undef BANK
        return;
    }
    const dim3 grid(w->ne[1]/(w->type == GGML_TYPE_QAD4 ? 1 : 16), x->ne[1]);
#define LAUNCH_IQR(kernel) kernel<<<grid, 128, 0, ctx.stream()>>>((const uint8_t *)w->data, \
        (const float *)x->data, (float *)dst->data, w->ne[0], w->nb[1], x->nb[1]/4, dst->nb[1]/4)
    switch (w->type) {
        case GGML_TYPE_IQR2: LAUNCH_IQR(iqr_mm_kernel<2>); break;
        case GGML_TYPE_IQR3: LAUNCH_IQR(iqr_mm_kernel<3>); break;
        case GGML_TYPE_IQR8: LAUNCH_IQR(iqr_mm_kernel<8>); break;
        case GGML_TYPE_IQR5: LAUNCH_IQR(iqr_mm_kernel<5>); break;
        case GGML_TYPE_QAD4: LAUNCH_IQR(qad4_mm_kernel); break;
        default: GGML_ABORT("invalid IQR type");
    }
#undef LAUNCH_IQR
}
