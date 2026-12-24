#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// A workgroup transforms one 128-element block. Keep the raw input for
// exceptional BF16 experts, which do not use the Walsh basis.
kernel void iqr_rotate(global const uchar * input, ulong offset, global float * output,
                       uint stride1, uint stride2, uint width, uint slots) {
    local float a[128];
    uint j = get_local_id(0), col = get_group_id(0)*128, t = get_global_id(1);
    float v = ((global const float *)(input+offset+(t%slots)*stride1+(t/slots)*stride2))[col+j];
    for (uint h = 1; h < 128; h <<= 1) {
        a[j] = v;
        barrier(CLK_LOCAL_MEM_FENCE);
        float b = a[j^h];
        barrier(CLK_LOCAL_MEM_FENCE);
        v = (j & h) ? b-v : v+b;
    }
    output[t*width+col+j] = v;
}

inline float qad(global const uchar * p, uint j) {
    p += (j/256)*132;
    return vload_half(0, (global const half *)p) *
        (vload_half(1, (global const half *)p) + ((p[4+(j%256)/2] >> (4*(j%2))) & 15));
}

kernel void iqr_rows(global const uchar * w, ulong wo, global const uchar * ids, ulong io,
                     global uchar * y, ulong yo, uint width, uint rows) {
    uint j = get_global_id(0), t = get_global_id(1);
    uint r = ((global const uint *)(ids+io))[t];
    ((global float *)(y+yo))[t*width+j] = r < rows ? qad(w+wo+r*(width/256)*132,j) : 0;
}

// Each lane follows one column through sixteen rows. Prime the trellis
// from preceding rows, wrapping only within the current run.
#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
__attribute__((qcom_reqd_sub_group_size("full")))
#endif
kernel void iqr_mm(global const uchar * weights, ulong wo, global const uchar * input, ulong xo,
                   global uchar * dest, ulong yo, global const uchar * ids, ulong io,
                   global const float * rotated, uint k, uint n, uint bits, uint experts,
                   uint slots, uint xs, uint stride1, uint stride2, uint idstride, ulong bytes) {
    uint lane = get_local_id(0), base = get_group_id(0)*16;
    uint slot = get_global_id(1), token = get_global_id(2);
    global const uchar * w = weights+wo;
    global const float * x = (global const float *)(input+xo+(slot%xs)*stride1+token*stride2);
    global float * y = (global float *)(dest+yo)+(token*slots+slot)*n+base;
    bool plain = false;
    if (experts) {
        uint id = ((global const uint *)(ids+io+token*idstride))[slot];
        if (id >= experts) return;
        uint2 info = vload2(id,(global const uint *)w);
        plain = info.y != 0;
        ulong len = plain ? 2UL*k*n : k/32+(4UL+k*bits/8)*n;
        if (info.x+len > bytes) return;
        w += info.x;
    }
    uint run = experts || bits == 8 || bits == 0 ? 128 : ((global const uint *)w)[1];
    if (run < 128 || run > 1024 || (run & (run-1)) || (bits && n%run)) return;
    if (!plain && bits && (bits != 8 || w[4])) x = rotated+(token*xs+slot%xs)*k;
    float sums[16] = {0};
    for (uint col = 0; col < k; col += 128) {
        float a = x[col+lane];
        if (plain || !bits) {
            #pragma unroll
            for (uint r = 0; r < 16; ++r) {
                uint j = (base+r)*k+col+lane;
                float v = plain ? as_float(((uint)((global const ushort *)w)[j]) << 16) : qad(w,j);
                sums[r] += a*v;
            }
            continue;
        }
        uint state = 0;
        int start = bits == 8 ? 0 : -(int)(15/bits);
        #pragma unroll
        for (int r = -7; r < 16; ++r) {
            if (r < start) continue;
            uint row = base+r+(base%run == 0 && r < 0 ? run : 0);
            global const uchar * p = experts ? w+k/32+row*(4+k*bits/8) :
                w+(row*(k/128)+col/128)*(8+16*bits);
            global const uchar * codes = experts ? p+4+col*bits/8 : p+8;
            int value;
            if (bits == 8) {
                value = (char)codes[lane];
            } else {
                uint bit = lane*bits, code = codes[bit/8];
                if (bit%8+bits > 8) code |= (uint)codes[1+bit/8]<<8;
                state = ((state<<bits) | ((code>>(bit%8)) & ((1u<<bits)-1))) & (bits == 2 ? 32767u : 65535u);
                if (r < 0) continue;
                uint v = (state*0xb5297bu+0x2545f491u) & 0x3f3f3f3fu;
                v = (v & 0xff00ffu) + ((v>>8) & 0xff00ffu);
                value = (int)((v & 65535)+(v>>16))-126;
            }
            float scale = *(global const float *)p;
            if (experts) scale *= ((global const float *)w)[col/128];
            sums[r] += a*value*scale;
        }
    }
#ifdef cl_qcom_reqd_sub_group_size
    if (get_sub_group_size() == 128) {
        #pragma unroll
        for (uint r=0; r<16; ++r) {
            float sum = sub_group_reduce_add(sums[r]);
            if (lane == r) y[r] = sum;
        }
        return;
    }
#endif
    local float scratch[16][128];
    for (uint r=0; r<16; ++r) scratch[r][lane] = sums[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) {
        float sum = 0;
        for (uint j=0; j<128; ++j) sum += scratch[lane][j];
        y[lane] = sum;
    }
}
