#include <ap_int.h>
#include "fixed.h"

typedef ap_uint<64> word;
#ifndef GATE_LANES
#define GATE_LANES 8
#endif
#if defined(SERIAL_POOL_OUTPUT) && GATE_LANES!=8
#error Serial pool output requires eight gate lanes
#endif
#if defined(GATE_WIDE_BURST) && GATE_LANES!=8
#error The wide burst path requires eight gate lanes
#endif
static const unsigned PARTS=8/GATE_LANES;
template<int Width>
static unsigned char scale_code(ap_int<Width> value, ap_int<32> mul,
                                ap_uint<6> shift, ap_uint<55> half,
                                ap_uint<55> mask, unsigned zero) {
#pragma HLS INLINE
    const ap_int<Width+32> product=value*mul;
    const ap_int<Width+32> quotient=product>>shift;
    const ap_uint<Width+32> remainder=(ap_uint<Width+32>)product & (ap_uint<Width+32>)mask;
    // A signed arithmetic shift gives floor. At the midpoint, increment odd quotients.
    const bool increment=shift!=0 && (remainder>half || (remainder==half && quotient[0]));
    const int32_t rounded=shift>=Width+32 ? 0 : (int32_t)quotient+increment;
    const int32_t code=rounded+(int32_t)zero;
    return code<0 ? 0 : code>255 ? 255 : code;
}

void channelgate(const word *input,const word *gates,word *output,unsigned pixels,
                 unsigned words,unsigned pool,unsigned za,unsigned zb,unsigned zo,
                 unsigned mul,unsigned shift) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem depth=30000
#pragma HLS INTERFACE m_axi port=gates offset=slave bundle=gmem depth=36
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem depth=30000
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
    if (!words || words>36 || !pixels || pixels>11520) return;
    const ap_uint<6> bits=shift;
    const ap_uint<55> half=bits ? ap_uint<55>(1) << (bits-1) : ap_uint<55>(0);
    const ap_uint<55> mask=bits ? ap_uint<55>((half<<1)-1) : ap_uint<55>(0);
    ap_uint<22> sums[GATE_LANES][4*36*PARTS];
    word gate_codes[36];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1
    unsigned channel_word=0;
    if (pool) {
        pool_clear:
        for (unsigned i=0;i<4*words*PARTS;++i) {
#pragma HLS PIPELINE II=1
            for (unsigned lane=0;lane<GATE_LANES;++lane) {
#pragma HLS UNROLL
                sums[lane][i]=0;
            }
        }
        ap_uint<2> bank=0;
        unsigned part=0;
        word src=0;
        pool_accumulate:
        for (unsigned i=0;i<pixels*words*PARTS;++i) {
#pragma HLS PIPELINE II=1
            // Keep the four partial sums and let HLS schedule their memory hazards.
            const unsigned slot=4*(channel_word*PARTS+part)+(unsigned)bank;
            if (part==0) src=input[i/PARTS];
            for (unsigned lane=0;lane<GATE_LANES;++lane) {
#pragma HLS UNROLL
                const unsigned byte=part*GATE_LANES+lane;
                sums[lane][slot]+=(ap_uint<8>)src.range(8*byte+7,8*byte);
            }
            if (++part==PARTS) {
                part=0;
                if (++channel_word!=words) continue;
                channel_word=0;
                ++bank;
            }
        }
        const int32_t center=pixels*za;
        word dst=0;
#ifdef SERIAL_POOL_OUTPUT
        // Quantize the pooled vector with one lane. The feature walk still uses all eight.
        pool_output_serial:
        for (unsigned i=0;i<8*words;++i) {
#pragma HLS PIPELINE II=1
            const unsigned lane=i%8,slot=4*(i/8);
            const ap_uint<22> total=sums[lane][slot]+sums[lane][slot+1]
                                   +sums[lane][slot+2]+sums[lane][slot+3];
            const ap_int<23> value=(int32_t)total-center;
            dst.range(8*lane+7,8*lane)=scale_code(value,(ap_int<32>)mul,bits,half,mask,zo);
            if (lane==7) output[i/8]=dst;
        }
#else
        pool_output:
        for (unsigned i=0;i<words*PARTS;++i) {
#pragma HLS PIPELINE II=1
            for (unsigned lane=0;lane<GATE_LANES;++lane) {
#pragma HLS UNROLL
                const unsigned slot=4*i;
                const ap_uint<22> total=sums[lane][slot]+sums[lane][slot+1]
                                       +sums[lane][slot+2]+sums[lane][slot+3];
                const ap_int<23> value=(int32_t)total-center;
                const unsigned byte=(i%PARTS)*GATE_LANES+lane;
                dst.range(8*byte+7,8*byte)=scale_code(value,(ap_int<32>)mul,bits,half,mask,zo);
            }
            if (i%PARTS==PARTS-1) output[i/PARTS]=dst;
        }
#endif
    } else {
        for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
            gate_codes[i]=gates[i];
        }
#ifdef GATE_WIDE_BURST
        gate_apply:
        for (unsigned i=0;i<pixels*words;++i) {
#pragma HLS PIPELINE II=1
            const word src=input[i],gate=gate_codes[channel_word];
            word dst=0;
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                const ap_int<9> a=(int)(ap_uint<8>)src.range(8*lane+7,8*lane)-(int)za;
                const ap_int<9> b=(int)(ap_uint<8>)gate.range(8*lane+7,8*lane)-(int)zb;
                const ap_int<18> value=a*b;
                dst.range(8*lane+7,8*lane)=scale_code(value,(ap_int<32>)mul,bits,half,mask,zo);
            }
            output[i]=dst;
            if (++channel_word==words) channel_word=0;
        }
#else
        word src=0, gate=0, dst=0;
        unsigned part=0;
        gate_apply:
        for (unsigned i=0;i<pixels*words*PARTS;++i) {
#pragma HLS PIPELINE II=1
            if (part==0) {
                src=input[i/PARTS];
                gate=gate_codes[channel_word];
            }
            for (unsigned lane=0;lane<GATE_LANES;++lane) {
#pragma HLS UNROLL
                const unsigned byte=part*GATE_LANES+lane;
                const ap_int<9> a=(int)(ap_uint<8>)src.range(8*byte+7,8*byte)-(int)za;
                const ap_int<9> b=(int)(ap_uint<8>)gate.range(8*byte+7,8*byte)-(int)zb;
                const ap_int<18> value=a*b;
                dst.range(8*byte+7,8*byte)=scale_code(value,(ap_int<32>)mul,bits,half,mask,zo);
            }
            if (++part==PARTS) {
                output[i/PARTS]=dst;
                part=0;
                if (++channel_word==words) channel_word=0;
            }
        }
#endif
    }
}
