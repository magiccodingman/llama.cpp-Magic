// Muse IQR V4. A state carries the last 15/16 bits of one column, wrapping
// within the row run. Rotate the input once instead of rotating every weight.
static void ggml_iqr_mm(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const struct ggml_tensor * ids = dst->src[2];
    GGML_ASSERT((ids || (ggml_is_matrix(w) && ggml_is_matrix(x))) && x->nb[0] == 4);
    GGML_ASSERT(w->ne[1]%32 == 0);
    const int bits = ids ? (w->type == GGML_TYPE_IQR3_BANK ? 3 : 4) :
                     w->type == GGML_TYPE_IQR8 ? 8 : w->type == GGML_TYPE_IQR2 ? 2 : w->type == GGML_TYPE_IQR3 ? 3 : 5;
    const int k = w->ne[0];
    const int mask = bits == 2 ? 32767 : 65535;
    float * rotated = malloc(sizeof(float)*k);
    GGML_ASSERT(rotated);
    const int slots = ids ? ids->ne[0] : x->ne[1];
    for (int idx = 0; idx < slots*(ids ? ids->ne[1] : 1); idx++) {
        const int slot = idx%slots, token = idx/slots;
        const float * in = (const float *) ((const char *) x->data + slot%x->ne[1]*x->nb[1]+token*x->nb[2]);
        float * out = (float *) ((char *) dst->data + slot*dst->nb[1]+token*dst->nb[2]);
        const uint8_t * data = w->data;
        if (ids) {
            int id;
            memcpy(&id, (const char *)ids->data + token*ids->nb[1]+slot*ids->nb[0], 4);
            GGML_ASSERT(id >= 0 && id < w->ne[2] && ggml_nbytes(w) >= 8*(size_t)w->ne[2]);
            uint32_t info[2];
            memcpy(info, data+8*id, 8);
            const size_t len = info[1] ? 2*k*w->ne[1] : k/32+(4+k*bits/8)*w->ne[1];
            GGML_ASSERT(info[0]+len <= ggml_nbytes(w));
            data += info[0];
            if (info[1]) {
                for (int row = params->ith; row < w->ne[1]; row += params->nth) {
                    float sum = 0;
                    for (int j = 0; j < k; j++) {
                        ggml_bf16_t val;
                        memcpy(&val, data+2*(row*k+j), 2);
                        sum += ggml_bf16_to_fp32(val)*in[j];
                    }
                    out[row] = sum;
                }
                continue;
            }
        }
        if (w->type == GGML_TYPE_QAD4) {
            for (int row = params->ith; row < w->ne[1]; row += params->nth) {
                ggml_get_type_traits(w->type)->to_float((const char *) w->data + row*w->nb[1], rotated, k);
                float acc = 0;
                for (int j = 0; j < k; j++) {
                    acc += rotated[j]*in[j];
                }
                out[row] = acc;
            }
            continue;
        }
        memcpy(rotated, in, k*sizeof(float));
        for (int h = 1; h < 128 && (bits != 8 || data[4]); h *= 2) {
            for (int i = 0; i < k; i += 2*h) {
                for (int j = i; j < i+h; j++) {
                    float a = rotated[j], b = rotated[j+h];
                    rotated[j] = a+b;
                    rotated[j+h] = a-b;
                }
            }
        }
        uint32_t run;
        if (ids || bits == 8) { run = 128; } else memcpy(&run, (const char *) w->data + 4, 4);
        GGML_ASSERT(run >= 128 && run <= 1024 && (run & (run-1)) == 0 && w->ne[1]%run == 0);
        for (int base = 32*params->ith; base < w->ne[1]; base += 32*params->nth) {
            float sums[32] = {0};
            for (int col = 0; col < k; col += 128) {
                unsigned state[128] = {0};
                for (int r = -(15/bits); r < 32; r++) {
                    const int row = base+r+(base%run == 0 && r < 0 ? run : 0);
                    const uint8_t * p = ids ? data+k/32+row*(4+k*bits/8) : data+row*w->nb[1]+col/128*w->nb[0];
                    const uint8_t * codes = ids ? p+4+col*bits/8 : p+8;
                    float scale;
                    memcpy(&scale, p, 4);
                    if (ids) {
                        float factor;
                        memcpy(&factor, data+col/32, 4);
                        scale *= factor;
                    }
                    float acc = 0;
                    for (int j = 0; j < 128; j++) {
                        if (bits == 8) {
                            acc += (int8_t)codes[j]*rotated[col+j];
                            continue;
                        }
                        const int bit = j*bits;
                        unsigned code = codes[bit/8];
                        if (bit%8+bits > 8) {
                            code |= (unsigned)codes[1+bit/8] << 8;
                        }
                        code = (code >> (bit%8)) & ((1u<<bits)-1);
                        state[j] = ((state[j]<<bits) | code) & mask;
                        unsigned v = (state[j]*0xb5297bu+0x2545f491u) & 0x3f3f3f3fu;
                        v = (v & 0xff00ffu) + (v>>8 & 0xff00ffu);
                        acc += ((int)((v & 65535)+(v>>16))-126)*rotated[col+j];
                    }
                    if (r >= 0) {
                        sums[r] += scale*acc;
                    }
                }
            }
            memcpy(out+base, sums, sizeof(sums));
        }
    }
    free(rotated);
}
