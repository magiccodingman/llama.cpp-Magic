// Muse IQR V4. A state carries the last 15/16 bits of one column, wrapping
// within the row run. Rotate the input once instead of rotating every weight.
static void ggml_iqr_mm(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_matrix(w) && ggml_is_matrix(x) && x->nb[0] == 4);
    const int bits = w->type == GGML_TYPE_IQR2 ? 2 : w->type == GGML_TYPE_IQR3 ? 3 : 5;
    const int k = w->ne[0];
    const int mask = bits == 2 ? 32767 : 65535;
    float * rotated = malloc(sizeof(float)*k);
    GGML_ASSERT(rotated);
    for (int token = 0; token < x->ne[1]; token++) {
        const float * in = (const float *) ((const char *) x->data + token*x->nb[1]);
        float * out = (float *) ((char *) dst->data + token*dst->nb[1]);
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
        for (int h = 1; h < 128; h *= 2) {
            for (int i = 0; i < k; i += 2*h) {
                for (int j = i; j < i+h; j++) {
                    float a = rotated[j], b = rotated[j+h];
                    rotated[j] = a+b;
                    rotated[j+h] = a-b;
                }
            }
        }
        uint32_t run;
        memcpy(&run, (const char *) w->data + 4, 4);
        GGML_ASSERT(run >= 128 && run <= 1024 && (run & (run-1)) == 0 && w->ne[1]%run == 0);
        for (int base = 32*params->ith; base < w->ne[1]; base += 32*params->nth) {
            float sums[32] = {0};
            for (int col = 0; col < k; col += 128) {
                unsigned state[128] = {0};
                for (int r = -(15/bits); r < 32; r++) {
                    const int row = base+r+(base%run == 0 && r < 0 ? run : 0);
                    const uint8_t * p = (const uint8_t *) w->data + row*w->nb[1] + col/128*w->nb[0];
                    float scale;
                    memcpy(&scale, p, 4);
                    float acc = 0;
                    for (int j = 0; j < 128; j++) {
                        const int bit = j*bits;
                        unsigned code = p[8+bit/8];
                        if (bit%8+bits > 8) {
                            code |= (unsigned)p[9+bit/8] << 8;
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
