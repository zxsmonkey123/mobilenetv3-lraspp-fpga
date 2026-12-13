#include <ap_int.h>
#include "fixed.h"
#include <hls_stream.h>

typedef ap_uint<64> word;
#ifndef GATE_APPLY_LANES
#define GATE_APPLY_LANES 8
#endif
template<int Width>
static unsigned char scale_product(ap_int<Width> product, ap_uint<6> shift,
                                   ap_uint<55> half, ap_uint<55> mask, unsigned zero) {
#pragma HLS INLINE
    const ap_int<Width> quotient=product>>shift;
    const ap_uint<Width> remainder=(ap_uint<Width>)product & (ap_uint<Width>)mask;
    // A signed arithmetic shift gives floor. At the midpoint, increment odd quotients.
    const bool increment=shift!=0 && (remainder>half || (remainder==half && quotient[0]));
    const int32_t rounded=shift>=Width ? 0 : (int32_t)quotient+increment;
    const int32_t code=rounded+(int32_t)zero;
    return code<0 ? 0 : code>255 ? 255 : code;
}

template<int Width>
static unsigned char scale_code(ap_int<Width> value, ap_int<32> mul,
                                ap_uint<6> shift, ap_uint<55> half,
                                ap_uint<55> mask, unsigned zero) {
#pragma HLS INLINE
    const ap_int<Width+32> product=value*mul;
    return scale_product(product,shift,half,mask,zero);
}

static ap_int<55> pool_product(ap_int<23> value, ap_int<32> mult) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    const ap_int<18> low=(ap_uint<17>)mult.range(16,0);
    const ap_int<15> high=mult.range(31,17);
    const ap_int<40> lower=value*low;
    const ap_int<38> upper=value*high;
    const ap_int<23> carry=lower.range(39,17);
    const ap_int<38> combined=upper+carry;
    ap_int<55> product;
    product.range(54,17)=combined.range(37,0);
    product.range(16,0)=lower.range(16,0);
    return product;
}

#if defined(GATE_WIDE_BURST) && GATE_APPLY_LANES == 8
static word gate_word(word src, word gate, unsigned za, unsigned zb, unsigned zo,
                      unsigned mul, ap_uint<6> bits, ap_uint<55> half, ap_uint<55> mask) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    word dst=0;
    for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
        const ap_int<9> a=(int)(ap_uint<8>)src.range(8*lane+7,8*lane)-(int)za;
        const ap_int<9> b=(int)(ap_uint<8>)gate.range(8*lane+7,8*lane)-(int)zb;
        const ap_int<18> value=a*b;
        dst.range(8*lane+7,8*lane)=scale_code(value,(ap_int<32>)mul,bits,half,mask,zo);
    }
    return dst;
}
#elif defined(GATE_WIDE_BURST)
static void gate_read(const word *input, unsigned count, hls::stream<word>& features) {
#pragma HLS INLINE off
    for (unsigned i=0;i<count;++i) {
#pragma HLS PIPELINE II=1
        features.write(input[i]);
    }
}

static void gate_compute(hls::stream<word>& features, const word gate_codes[36],
                         unsigned count, unsigned words, unsigned za, unsigned zb, unsigned zo,
                         unsigned mul, ap_uint<6> bits, ap_uint<55> half, ap_uint<55> mask,
                         hls::stream<word>& results) {
#pragma HLS INLINE off
    enum { PARTS=3, BITS=24 };
    word src=0,gate=0;
    ap_uint<72> result=0;
    ap_uint<2> part=0;
    unsigned channel_word=0;
    gate_parts:
    for (unsigned i=0;i<count*PARTS;++i) {
#pragma HLS PIPELINE II=1

        if (part==0) {
            src=features.read();
            gate=gate_codes[channel_word];
            if (++channel_word==words) channel_word=0;
        }
        const word a_word=src, b_word=gate;
        src>>=BITS;
        gate>>=BITS;
        ap_uint<BITS> slice=0;
        for (unsigned lane=0;lane<3;++lane) {
#pragma HLS UNROLL
            const ap_int<9> a=(int)(ap_uint<8>)a_word.range(8*lane+7,8*lane)-(int)za;
            const ap_int<9> b=(int)(ap_uint<8>)b_word.range(8*lane+7,8*lane)-(int)zb;
            const ap_int<18> value=a*b;
            slice.range(8*lane+7,8*lane)=scale_code(value,(ap_int<32>)mul,bits,half,mask,zo);
        }
        result=(result>>BITS)|(ap_uint<72>(slice)<<48);
        if(part==2){results.write(word(result));part=0;}
        else ++part;
    }
}

static void gate_write(hls::stream<word>& results, word *output, unsigned count, bool fused,
                       bool mirror, hls::stream<word>& projection) {
#pragma HLS INLINE off
    if(!fused) {
        for(unsigned i=0;i<count;++i) {
#pragma HLS PIPELINE II=1
            output[i]=results.read();
        }
    } else if(!mirror) {
        for(unsigned i=0;i<count;++i) {
#pragma HLS PIPELINE II=1
            projection.write(results.read());
        }
    } else {
        for(unsigned i=0;i<count;++i) {
#pragma HLS PIPELINE II=1
            const word value=results.read();
            projection.write(value);
            output[i]=value;
        }
    }
}

static void gate_apply(const word *input, const word gate_codes[36], word *output, unsigned count,
                       unsigned words, bool fused, bool mirror, unsigned za, unsigned zb, unsigned zo,
                       unsigned mul, ap_uint<6> bits, ap_uint<55> half, ap_uint<55> mask,
                       hls::stream<word>& projection) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<word> features,results;
#pragma HLS STREAM variable=features depth=32
#pragma HLS STREAM variable=results depth=32
    gate_read(input,count,features);
    gate_compute(features,gate_codes,count,words,za,zb,zo,mul,bits,half,mask,results);
    gate_write(results,output,count,fused,mirror,projection);
}
#endif

void channelgate(const word *input,const word *gates,word *output,unsigned pixels,
                 unsigned words,unsigned pool,unsigned za,unsigned zb,unsigned zo,
                 unsigned mul,unsigned shift, hls::stream<word>& projection) {
#if defined(GATE_WIDE_BURST) && GATE_APPLY_LANES == 8
#pragma HLS ALLOCATION instances=gate_word limit=1 function
#endif
#pragma HLS INTERFACE axis port=projection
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
    const ap_uint<20> beats=(ap_uint<14>)pixels*(ap_uint<6>)words;
#pragma HLS RESOURCE variable=beats core=Mul_LUT
    const ap_uint<6> bits=shift;
    const ap_uint<55> half=bits ? ap_uint<55>(1) << (bits-1) : ap_uint<55>(0);
    const ap_uint<55> mask=bits ? ap_uint<55>((half<<1)-1) : ap_uint<55>(0);
    word gate_codes[36];
    unsigned channel_word=0;
    const bool fused=(pool&2U)!=0;
    const bool mirror=(pool&4U)!=0;
    if (fused && (pool&1U)) return;
    if (pool&1U) {
        ap_uint<22> sums[288];
#pragma HLS RESOURCE variable=sums core=RAM_2P_BRAM
        const unsigned channels=words*8;
        pool_clear:
        for (unsigned i=0;i<channels;++i) {
#pragma HLS PIPELINE II=1
            sums[i]=0;
        }
        unsigned channel=0;
        word src=0;
        pool_accumulate:
        for (unsigned i=0;i<(unsigned(beats)<<3);++i) {
#pragma HLS PIPELINE II=1
            const unsigned lane=i&7U;
            if (!lane) src=input[i>>3];
            sums[channel]+=(ap_uint<8>)src.range(8*lane+7,8*lane);
            if (++channel==channels) channel=0;
        }
        const ap_uint<23> center=(ap_uint<14>)pixels*(ap_uint<8>)za;
#pragma HLS RESOURCE variable=center core=Mul_LUT
        word dst=0;
        pool_output_serial:
        for (unsigned i=0;i<channels;++i) {
#pragma HLS PIPELINE II=1
            const unsigned lane=i&7U;
            const ap_int<23> value=(ap_int<23>)(sums[i]-center);
            dst.range(8*lane+7,8*lane)=scale_product(pool_product(value,(ap_int<32>)mul),bits,half,mask,zo);
            if (lane==7) output[i>>3]=dst;
        }
    } else {
        for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
            gate_codes[i]=gates[i];
        }
#if defined(GATE_WIDE_BURST) && GATE_APPLY_LANES < 8
        gate_apply(input,gate_codes,output,beats,words,fused,mirror,za,zb,zo,mul,bits,half,mask,projection);
#elif defined(GATE_WIDE_BURST)
        if (!fused) {
        gate_ddr:
            for (unsigned i=0;i<pixels*words;++i) {
    #pragma HLS PIPELINE II=1
                const word dst=gate_word(input[i],gate_codes[channel_word],za,zb,zo,mul,bits,half,mask);
                output[i]=dst;
                if (++channel_word==words) channel_word=0;
            }
        } else if (!mirror) {
        gate_axis:
            for (unsigned i=0;i<pixels*words;++i) {
    #pragma HLS PIPELINE II=1
                const word dst=gate_word(input[i],gate_codes[channel_word],za,zb,zo,mul,bits,half,mask);
                projection.write(dst);
                if (++channel_word==words) channel_word=0;
            }
        } else {
        gate_mirror:
            for (unsigned i=0;i<pixels*words;++i) {
    #pragma HLS PIPELINE II=1
                const word dst=gate_word(input[i],gate_codes[channel_word],za,zb,zo,mul,bits,half,mask);
                projection.write(dst);
                output[i]=dst;
                if (++channel_word==words) channel_word=0;
            }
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
