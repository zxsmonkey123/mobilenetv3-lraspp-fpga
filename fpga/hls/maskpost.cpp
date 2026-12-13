#include "maskpost.h"

#ifndef MASK_LANES
#define MASK_LANES 4
#endif

namespace {
enum { IH=40, IW=72, OH=320, OW=576, GROUPS=1, CLASSES=4 };
typedef ap_uint<21> Candidate;

static Candidate winner(Candidate a, Candidate b) {
#pragma HLS INLINE
    // Each left entry has a smaller class ID. Preserve the first maximum.
    return a.range(20,5)>=b.range(20,5) ? a : b;
}
static ap_uint<12> interpolate_x(ap_uint<8> a, ap_uint<8> b, ap_uint<4> fraction) {
#pragma HLS INLINE
    const ap_int<9> delta=ap_int<9>(b)-ap_int<9>(a);
    const ap_int<13> correction=delta*ap_int<5>(fraction);
#pragma HLS RESOURCE variable=correction core=Mul_LUT
    return (ap_int<14>(a)<<4)+correction;
}
static ap_uint<16> interpolate_xy(ap_uint<8> a, ap_uint<8> b, ap_uint<8> c,
                                  ap_uint<8> d, ap_uint<4> fx, ap_uint<4> fy) {
#pragma HLS INLINE
    const ap_uint<12> top=interpolate_x(a,b,fx), bottom=interpolate_x(c,d,fx);
    const ap_int<13> delta=ap_int<13>(bottom)-ap_int<13>(top);
    const ap_int<17> correction=delta*ap_int<5>(fy);
#pragma HLS RESOURCE variable=correction core=Mul_LUT
    return (ap_int<18>(top)<<4)+correction;
}
}

void maskpost(const MaskWord *logits, MaskWord *mask) {
#pragma HLS INTERFACE m_axi port=logits offset=slave bundle=gmem depth=2880
#pragma HLS INTERFACE m_axi port=mask offset=slave bundle=gmem depth=23040
#pragma HLS INTERFACE s_axilite port=logits bundle=control
#pragma HLS INTERFACE s_axilite port=mask bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    ap_uint<32> rows[2][GROUPS][IW];
#pragma HLS ARRAY_PARTITION variable=rows complete dim=1
#pragma HLS ARRAY_PARTITION variable=rows complete dim=2
#pragma HLS RESOURCE variable=rows core=RAM_2P_LUTRAM
    ap_uint<8> mask_row[OW];
#pragma HLS ARRAY_PARTITION variable=mask_row cyclic factor=8 dim=1

    int previous_low=-1,previous_high=-1;
    for (unsigned y=0; y<OH; ++y) {
        const unsigned ny=y<4 ? 0 : 2*y-7;
        const unsigned low=ny>>4;
        const unsigned high=low+1<IH ? low+1:low;
        const ap_uint<4> fy=ny;
        if ((int)low!=previous_low) {
            for (unsigned i=0;i<IW*GROUPS;++i) {
#pragma HLS PIPELINE II=1
                rows[0][i%GROUPS][i/GROUPS]=logits[low*IW*GROUPS+i];
            }
            previous_low=low;
        }
        if ((int)high!=previous_high) {
            for (unsigned i=0;i<IW*GROUPS;++i) {
#pragma HLS PIPELINE II=1
                rows[1][i%GROUPS][i/GROUPS]=logits[high*IW*GROUPS+i];
            }
            previous_high=high;
        }
#if MASK_LANES == 4
        ap_uint<10> x=0;
        ap_uint<2> group=0;
        Candidate best=0;
        for (unsigned i=0;i<OW*GROUPS;++i) {
#pragma HLS PIPELINE II=1
            const ap_uint<11> nx=x<4 ? ap_uint<11>(0) : ap_uint<11>((ap_uint<11>(x)<<1)-7);
            const ap_uint<7> left=nx>>4;
            const ap_uint<7> right=left<IW-1 ? ap_uint<7>(left+1):left;
            const ap_uint<4> fx=nx;
            const MaskWord a=rows[0][group][left], b=rows[0][group][right];
            const MaskWord c=rows[1][group][left], d=rows[1][group][right];
            Candidate lanes[4];
#pragma HLS ARRAY_PARTITION variable=lanes complete
            for (unsigned lane=0;lane<4;++lane) {
#pragma HLS UNROLL
                const ap_uint<5> id=(ap_uint<5>(group)<<3)+lane;
                ap_uint<16> score=0;
                if (id<CLASSES)
                    score=interpolate_xy(a.range(lane*8+7,lane*8),b.range(lane*8+7,lane*8),
                                         c.range(lane*8+7,lane*8),d.range(lane*8+7,lane*8),fx,fy);
                lanes[lane].range(20,5)=score;
                lanes[lane].range(4,0)=id;
            }
            const Candidate local=winner(winner(lanes[0],lanes[1]),winner(lanes[2],lanes[3]));
            const Candidate selected=group==0 ? local:winner(best,local);
            best=selected;
            if (group==0) {
                mask_row[x]=selected.range(4,0);
                ++x;
                group=0;
            } else ++group;
        }
#else
        enum { PARTS=CLASSES/MASK_LANES, BITS=8*MASK_LANES };
        Candidate best=0;
        mask_parts:
        for (unsigned i=0;i<OW*PARTS;++i) {
#pragma HLS PIPELINE II=1
            const unsigned x=i/PARTS,part=i%PARTS;
            const unsigned nx=x<4 ? 0 : 2*x-7;
            const unsigned left=nx>>4, right=left<IW-1 ? left+1:left;
            const ap_uint<4> fx=nx;
            const MaskWord a=rows[0][0][left]>>(part*BITS), b=rows[0][0][right]>>(part*BITS);
            const MaskWord c=rows[1][0][left]>>(part*BITS), d=rows[1][0][right]>>(part*BITS);
            Candidate selected=part ? best : Candidate(0);
            for (unsigned lane=0;lane<MASK_LANES;++lane) {
#pragma HLS UNROLL
                Candidate entry;
                entry.range(20,5)=interpolate_xy(a.range(lane*8+7,lane*8),b.range(lane*8+7,lane*8),
                                                  c.range(lane*8+7,lane*8),d.range(lane*8+7,lane*8),fx,fy);
                entry.range(4,0)=part*MASK_LANES+lane;
                selected=winner(selected,entry);
            }
            best=selected;
            if (part==PARTS-1) mask_row[x]=selected.range(4,0);
        }
#endif
        for (unsigned i=0;i<OW/8;++i) {
#pragma HLS PIPELINE II=1
            MaskWord packed=0;
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                packed.range(lane*8+7,lane*8)=mask_row[8*i+lane];
            }
            mask[y*(OW/8)+i]=packed;
        }
    }
}
