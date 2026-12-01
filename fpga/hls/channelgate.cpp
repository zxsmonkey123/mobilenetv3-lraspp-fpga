#include <ap_int.h>
#include "fixed.h"

typedef ap_uint<32> word;
static unsigned char scale_code(ap_int<23> value, ap_int<32> mul, unsigned shift, unsigned zero) {
#pragma HLS INLINE
    ap_int<55> product=value*mul;
    int32_t code=round_shift_even((int64_t)product,shift)+(int32_t)zero;
    return code<0 ? 0 : code>255 ? 255 : code;
}

void channelgate(const word *input,const word *gates,word *output,unsigned pixels,
                 unsigned words,unsigned pool,unsigned za,unsigned zb,unsigned zo,
                 unsigned mul,unsigned shift) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem depth=200000
#pragma HLS INTERFACE m_axi port=gates offset=slave bundle=gmem depth=72
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem depth=200000
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=gates bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=pixels bundle=control
#pragma HLS INTERFACE s_axilite port=words bundle=control
#pragma HLS INTERFACE s_axilite port=pool bundle=control
#pragma HLS INTERFACE s_axilite port=za bundle=control
#pragma HLS INTERFACE s_axilite port=zb bundle=control
#pragma HLS INTERFACE s_axilite port=zo bundle=control
#pragma HLS INTERFACE s_axilite port=mul bundle=control
#pragma HLS INTERFACE s_axilite port=shift bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (!words || words>72 || !pixels || pixels>11520) return;
    ap_uint<22> sums[4][4*72];
    word gate_codes[72];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1
    unsigned channel_word=0;
    if (pool) {
        pool_clear:
        for (unsigned i=0;i<4*words;++i) {
#pragma HLS PIPELINE II=1
            for (unsigned lane=0;lane<4;++lane) {
#pragma HLS UNROLL
                sums[lane][i]=0;
            }
        }
        ap_uint<2> bank=0;
        pool_accumulate:
        for (unsigned i=0;i<pixels*words;++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=sums inter false
            // Rotate four partial sums per channel. Even for one word per
            // pixel, this address is revisited only after four iterations.
            const unsigned slot=4*channel_word+(unsigned)bank;
            const word src=input[i];
            for (unsigned lane=0;lane<4;++lane) {
#pragma HLS UNROLL
                sums[lane][slot]+=(ap_uint<8>)src.range(8*lane+7,8*lane);
            }
            if (++channel_word==words) {
                channel_word=0;
                ++bank;
            }
        }
        const int32_t center=pixels*za;
        for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
            word dst=0;
            for (unsigned lane=0;lane<4;++lane) {
#pragma HLS UNROLL
                const unsigned slot=4*i;
                const ap_uint<22> total=sums[lane][slot]+sums[lane][slot+1]
                                       +sums[lane][slot+2]+sums[lane][slot+3];
                const ap_int<23> value=(int32_t)total-center;
                dst.range(8*lane+7,8*lane)=scale_code(value,mul,shift,zo);
            }
            output[i]=dst;
        }
    } else {
        for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
            gate_codes[i]=gates[i];
        }
        gate_apply:
        for (unsigned i=0;i<pixels*words;++i) {
#pragma HLS PIPELINE II=1
            const word src=input[i], gate=gate_codes[channel_word];
            word dst=0;
            for (unsigned lane=0;lane<4;++lane) {
#pragma HLS UNROLL
                const ap_int<9> a=(int)(ap_uint<8>)src.range(8*lane+7,8*lane)-(int)za;
                const ap_int<9> b=(int)(ap_uint<8>)gate.range(8*lane+7,8*lane)-(int)zb;
                const ap_int<18> value=a*b;
                dst.range(8*lane+7,8*lane)=scale_code(value,mul,shift,zo);
            }
            output[i]=dst;
            if (++channel_word==words) channel_word=0;
        }
    }
}
