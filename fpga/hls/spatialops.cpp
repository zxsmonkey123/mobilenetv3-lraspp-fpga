#include <ap_int.h>
#include <stdint.h>
#include "resize_rom.h"
#define resize_codes resize_codes_1
#include "resize_rom.h"
#undef resize_codes
#define resize_codes resize_codes_2
#include "resize_rom.h"
#undef resize_codes
#define resize_codes resize_codes_3
#include "resize_rom.h"
#undef resize_codes

typedef ap_uint<64> word;

static unsigned char add_code(ap_int<9> a,ap_int<9> b,ap_int<30> ma,ap_int<30> mb,unsigned zo) {
#pragma HLS INLINE
#ifdef SPATIAL_SPLIT_DSP
    const ap_int<39> pa=a*ma;
    const ap_int<25> low_coefficient=(ap_uint<24>)mb.range(23,0);
    const ap_int<6> high_coefficient=mb.range(29,24);
    const ap_int<34> low=b*low_coefficient;
    const ap_int<15> high=b*high_coefficient;
#pragma HLS RESOURCE variable=pa core=Mul_LUT
#pragma HLS RESOURCE variable=low core=MulnS latency=3
#pragma HLS RESOURCE variable=high core=Mul_LUT
    const ap_int<39> pb=((ap_int<39>)high<<24)+low;
#else
    const ap_int<39> pa=a*ma,pb=b*mb;
#ifndef SPATIAL_MIXED_DSP
#pragma HLS RESOURCE variable=pa core=Mul_LUT
#pragma HLS RESOURCE variable=pb core=Mul_LUT
#endif
#endif
    const ap_int<40> total=(ap_int<40>)pa+pb;
    const ap_uint<29> rem=total.range(28,0);
    const int floor=(int)(total>>29);
    const int code=floor+(int)zo+(rem>268435456U || (rem==268435456U && (floor&1)));
    return code<0 ? 0 : code>255 ? 255 : code;
}

void spatialops(const word *a,const word *b,word *out,unsigned resize,
                unsigned count,unsigned za,unsigned zb,unsigned zo,unsigned ma,unsigned mb) {
#pragma HLS INTERFACE m_axi port=a offset=slave bundle=gmem depth=11520
#pragma HLS INTERFACE m_axi port=b offset=slave bundle=gmem depth=8640
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem depth=46080
#pragma HLS INTERFACE s_axilite port=a bundle=control
#pragma HLS INTERFACE s_axilite port=b bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=resize bundle=control
#pragma HLS INTERFACE s_axilite port=count bundle=control
#pragma HLS INTERFACE s_axilite port=za bundle=control
#pragma HLS INTERFACE s_axilite port=zb bundle=control
#pragma HLS INTERFACE s_axilite port=zo bundle=control
#pragma HLS INTERFACE s_axilite port=ma bundle=control
#pragma HLS INTERFACE s_axilite port=mb bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (!resize) {
        word left[256],right[256];
        for (unsigned begin=0;begin<count;begin+=256) {
            const unsigned n=count-begin<256 ? count-begin : 256;
            for (unsigned i=0;i<n;++i) {
#pragma HLS PIPELINE II=1
                left[i]=a[begin+i];
            }
            for (unsigned i=0;i<n;++i) {
#pragma HLS PIPELINE II=1
                right[i]=b[begin+i];
            }
            for (unsigned i=0;i<n;++i) {
#pragma HLS PIPELINE II=1
                word result=0;
                word av=left[i],bv=right[i];
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    const ap_int<9> ca=(int)(ap_uint<8>)av.range(lane*8+7,lane*8)-(int)za;
                    const ap_int<9> cb=(int)(ap_uint<8>)bv.range(lane*8+7,lane*8)-(int)zb;
                    result.range(lane*8+7,lane*8)=add_code(ca,cb,ma,mb,zo);
                }
                out[begin+i]=result;
            }
        }
        return;
    }
    // Frozen LR-ASPP resize: 20x36x128 -> 40x72x128.
    enum { H=20, W=36, C=16, ROW=W*C };
    word top[ROW],bottom[ROW];
#pragma HLS RESOURCE variable=top core=RAM_2P_BRAM
#pragma HLS RESOURCE variable=bottom core=RAM_2P_BRAM
#pragma HLS RESOURCE variable=resize_codes core=ROM_2P_BRAM
#pragma HLS RESOURCE variable=resize_codes_1 core=ROM_2P_BRAM
#pragma HLS RESOURCE variable=resize_codes_2 core=ROM_2P_BRAM
#pragma HLS RESOURCE variable=resize_codes_3 core=ROM_2P_BRAM
    unsigned prev_top=H,prev_bottom=H;
    for (unsigned y=0;y<2*H;++y) {
        const unsigned ny=y ? 2*y-1 : 0;
        const unsigned lo=ny>>2, hi=lo<H-1 ? lo+1 : lo;
        const ap_uint<2> fy=ny&3;
        if (lo!=prev_top) {
            for (unsigned i=0;i<ROW;++i) {
#pragma HLS PIPELINE II=1
                top[i]=a[lo*ROW+i];
            }
            prev_top=lo;
        }
        if (hi!=prev_bottom) {
            for (unsigned i=0;i<ROW;++i) {
#pragma HLS PIPELINE II=1
                bottom[i]=a[hi*ROW+i];
            }
            prev_bottom=hi;
        }
        for (unsigned i=0;i<2*ROW;++i) {
#pragma HLS PIPELINE II=1
            const unsigned x=i>>4, c=i&15;
            const unsigned nx=x ? 2*x-1 : 0;
            const unsigned left=nx>>2, right=left<W-1 ? left+1 : left;
            const ap_uint<2> fx=nx&3;
            const word a0=top[left*C+c],a1=top[right*C+c];
            const word b0=bottom[left*C+c],b1=bottom[right*C+c];
            word result=0;
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                const ap_uint<8> x0=a0.range(lane*8+7,lane*8),x1=a1.range(lane*8+7,lane*8);
                const ap_uint<8> y0=b0.range(lane*8+7,lane*8),y1=b1.range(lane*8+7,lane*8);
                // Only fractions 0, 1 and 3 occur. Use shifts/adds for 4x and 3x.
                const ap_uint<10> p=fx==0 ? 4*(int)x0 : fx==1 ? 3*(int)x0+(int)x1 : (int)x0+3*(int)x1;
                const ap_uint<10> q=fx==0 ? 4*(int)y0 : fx==1 ? 3*(int)y0+(int)y1 : (int)y0+3*(int)y1;
                const ap_uint<12> weighted=fy==0 ? 4*(int)p : fy==1 ? 3*(int)p+(int)q : (int)p+3*(int)q;
                const unsigned bank=lane/2;
                result.range(lane*8+7,lane*8)=bank==0 ? resize_codes[weighted] :
                    bank==1 ? resize_codes_1[weighted] :
                    bank==2 ? resize_codes_2[weighted] : resize_codes_3[weighted];
            }
            out[y*(2*ROW)+i]=result;
        }
    }
}
