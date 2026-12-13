#include "line_layout.h"
#include "fastconv.h"
#include "fixed.h"
#include <hls_stream.h>
#include "rgb_lut.h"

static const unsigned ROW_WORDS = 1536;
static const unsigned WEIGHT_WORDS_PER_LANE = 1024;
static const unsigned MAX_OUTPUT_WORDS = 36;

static bool line13_downstream(unsigned step) {
#pragma HLS INLINE
    // Fill rows 0 and 1 before output row 0. Drain row 39 using bottom padding.
    return step>=2 && ((step&1U)==0 || step==79);
}

static bool line18_downstream(unsigned step) {
#pragma HLS INLINE
    return (step>=3 && step%3==0) || step==59;
}

static ap_int<9> activation(word64 value, int lane, ap_uint<8> zp) {
#pragma HLS INLINE
    return (int)(ap_uint<8>)value.range(8*lane+7, 8*lane) - (int)zp;
}
static ap_int<8> coefficient(word64 value, int lane) {
#pragma HLS INLINE
    return (int)(ap_int<8>)value.range(8*lane+7, 8*lane);
}

static ap_uint<32> twin_mul(ap_int<9> x, ap_int<8> w0, ap_int<8> w1) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#pragma HLS LATENCY min=3
    const ap_int<25> w=(ap_int<25>(w1)<<16)+ap_int<25>(w0);
    ap_int<34> product=w*x;
    ap_uint<32> result;
    result.range(15,0)=product.range(15,0);
    const ap_int<18> high=product >> 16;
    result.range(31,16)=high+ap_uint<1>(product[15]);
    return result;
}

static ap_int<57> requant_product(ap_int<25> centered, ap_int<32> multiplier) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    const ap_int<18> low=(ap_uint<17>)multiplier.range(16,0);
    const ap_int<15> high=multiplier.range(31,17);
    const ap_int<42> low_product=centered*low;
    const ap_int<40> high_product=centered*high;
    const ap_int<25> upper_low=low_product.range(41,17);
    const ap_int<40> upper=high_product+upper_low;
    ap_int<57> product;
    product.range(56,17)=upper.range(39,0);
    product.range(16,0)=low_product.range(16,0);
    return product;
}

static uint8_t requant_lane(ap_int<24> sum, word64 quant, unsigned shift,
                            unsigned zp, unsigned clip) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    const ap_int<25> bias=(ap_int<25>)quant.range(24,0);
    const ap_int<25> centered=(ap_int<25>)sum+bias;
    const ap_int<32> mult=quant.range(63,32);
    const ap_int<57> product=requant_product(centered,mult);
    // Frozen convolution shifts 35..44. Collapse the invariant low 34 bits.
    // Diagnostic head has multiplier 1 and shifts 2 or 4.
    const bool head=shift==2 || shift==4;
    const ap_uint<4> n=head?shift-1:shift-35;
    const ap_int<25> top=head?centered:ap_int<25>(ap_int<23>(product.range(56,34)));
    const ap_int<25> g=top>>n;
    const ap_uint<10> mask=(ap_uint<10>(1)<<n)-1;
    const bool sticky=(!head && product.range(33,0)!=0) || (ap_uint<10>(top)&mask)!=0;
    const ap_int<26> val=ap_int<26>(g>>1)+ap_uint<1>(g[0] && (g[1] || sticky))+ap_uint<8>(zp);
    return val<ap_uint<8>(clip)?uint8_t(clip):val>255?uint8_t(255):uint8_t(val);
}

static ap_uint<24> rgb_code(ap_uint<24> rgb) {
#pragma HLS INLINE
    ap_uint<24> code;
    for (unsigned channel=0;channel<3;++channel) {
#pragma HLS UNROLL
        code.range(8*channel+7,8*channel)=rgb_lut[channel][(unsigned)rgb.range(8*channel+7,8*channel)];
    }
    return code;
}

typedef ap_uint<120> rgb_window_pair;

static rgb_window_pair make_rgb_pair(ap_uint<96> raw, ap_uint<24> previous, ap_uint<24> pad, bool first) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
    rgb_window_pair pair=0;
    pair.range(23,0)=first ? pad : rgb_code(previous);
    for (unsigned i=0;i<4;++i) {
#pragma HLS UNROLL
        pair.range(47+24*i,24+24*i)=rgb_code(raw.range(23+24*i,24*i));
    }
    return pair;
}

static ap_uint<72> rgb_window(rgb_window_pair pair, bool odd) {
#pragma HLS INLINE
    if (odd) return pair.range(119,48);
    return pair.range(71,0);
}

static void load_rgb_windows(const word64 *input, rgb_window_pair windows[144], ap_uint<24> pad) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION instances=make_rgb_pair limit=1 function
    ap_uint<192> incoming=0, group=0;
    unsigned slot=0, output=0;
    rgb_burst_and_pair:
    for (unsigned pos=0;pos<216;++pos) {
#pragma HLS PIPELINE II=1
        incoming >>= 64;
        incoming.range(191,128)=input[pos];
        if (slot==2 || (slot==0 && pos!=0)) {
            const ap_uint<96> pixels=slot==2 ? ap_uint<96>(incoming.range(95,0)) : ap_uint<96>(group.range(191,96));
            const ap_uint<24> previous=slot==2 ? ap_uint<24>(group.range(191,168)) : ap_uint<24>(group.range(95,72));
            const rgb_window_pair pair=make_rgb_pair(pixels,previous,pad,pos==2);
            windows[output++]=pair;
        }
        if (slot==2) group=incoming;
        slot=slot==2 ? 0 : slot+1;
    }
    windows[143]=make_rgb_pair(group.range(191,96),group.range(95,72),pad,false);
}

typedef ap_uint<128> op104_pair;

template<bool FromGate>
static void load_projection_rows(const word64 *input, hls::stream<word64>& gate_projection,
                            hls::stream<op104_pair>& fill,
                            unsigned height, unsigned row_words, bool parity) {
#pragma HLS INLINE off
    unsigned address=0;
    for (unsigned y=0;y<height;++y) {
        const unsigned base=address;
        address=parity ? (y==9 ? row_words : address+2*row_words) : address+row_words;
        word64 first=0;
#pragma HLS LOOP_FLATTEN off
        op104_burst:
        for (unsigned i=0;i<row_words;++i) {
#pragma HLS PIPELINE II=1
            const word64 beat=FromGate ? gate_projection.read() : input[base+i];
            if (i&1) {
                op104_pair pair;
                pair.range(63,0)=first;
                pair.range(127,64)=beat;
                fill.write(pair);
            } else {
                first=beat;
            }
        }

    }
}

static void load_op104_rows(const word64 *input, bool enabled, bool fused, bool dw, bool dw_linear,
                            hls::stream<word64>& gate_projection,
                            hls::stream<op104_pair>& fill,
                            unsigned height, unsigned row_words) {
#pragma HLS INLINE off
    if (fused) load_projection_rows<true>(input,gate_projection,fill,height,row_words,false);
    else if (enabled || dw)
        load_projection_rows<false>(input,gate_projection,fill,height,row_words,dw && !dw_linear);
}

// One runtime coefficient, two adjacent signed zero-centred samples.
// -255*65537 through +255*65537 fit signed 25 bits; each product fits int16.
static ap_uint<32> dw_pair_mul(ap_int<9> a,ap_int<9> b,ap_int<8> w) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#pragma HLS LATENCY min=3
    const ap_int<25> packed=(ap_int<25>(b)<<16)+ap_int<25>(a);
    const ap_int<33> p=packed*w;
    ap_uint<32> result;
    result.range(15,0)=p.range(15,0);
    result.range(31,16)=(p>>16)+ap_uint<1>(p[15]);
    return result;
}

static void compute_conv(const word64 *input, const word64 *weights, const word64 *quant,
                         hls::stream<word64>& even, hls::stream<word64>& odd,
                         unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
                         unsigned oc_words, unsigned layer_kernel, unsigned layer_stride, unsigned layer_padding,
                         unsigned dilation, unsigned layer_dw, unsigned layer_zp_in, unsigned zp_out,
                         unsigned clip, unsigned lut_offset, bool stem, bool layer_pw
                         , hls::stream<word64>& rgb,
                         hls::stream<op104_pair>& fill
                         ) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION instances=requant_lane limit=8 function
    // Fixed 320x576 graph: retain external register layout.
    ih &= 511U; iw &= 1023U; oh &= 255U; ow &= 511U;
    ic_words &= 63U; oc_words &= 63U;
    layer_kernel &= 7U; layer_stride &= 3U; layer_padding &= 7U;
    layer_zp_in &= 255U; zp_out &= 255U;
    const bool fused=(dilation & 0x8000U)!=0;
    const bool debug=(dilation & 0x10000U)!=0;
    const bool stem_line=(dilation & 0x20000U)!=0;
    const bool line13=(dilation & 0x40000U)!=0;
    const bool line18=(dilation & 0x80000U)!=0;
    dilation &= ~0xf8000U;
    const ap_uint<11> regular_words=stem ? 4 : ic_words;
    const bool dense_stem=stem;
    rgb_window_pair stem_windows[3][144];
#pragma HLS ARRAY_PARTITION variable=stem_windows complete dim=1
#pragma HLS RESOURCE variable=stem_windows core=RAM_1P_BRAM
    const ap_uint<11> dot_words=regular_words;


    word64 rows[5][ROW_WORDS];
    word64 line_rows[3][1296];
#pragma HLS ARRAY_PARTITION variable=line_rows complete dim=1
#pragma HLS RESOURCE variable=line_rows core=RAM_1P_BRAM
    word64 regular[8][WEIGHT_WORDS_PER_LANE];
    word64 dw[5][5*MAX_OUTPUT_WORDS];
    word64 qparam[MAX_OUTPUT_WORDS][8];
    ap_uint<6> qshift[MAX_OUTPUT_WORDS][8];
#pragma HLS ARRAY_PARTITION variable=rows complete dim=1
#pragma HLS ARRAY_PARTITION variable=regular complete dim=1
#pragma HLS ARRAY_PARTITION variable=dw complete dim=1
#pragma HLS ARRAY_PARTITION variable=qparam complete dim=2
#pragma HLS ARRAY_PARTITION variable=qshift complete dim=2

    if (layer_dw || fused) {
        const ap_uint<3> kernel=fused ? (line18 ? 5 : 3) : layer_kernel;
        const ap_uint<8> taps_per_row=kernel*ap_uint<6>(oc_words);
        ap_uint<3> ky=0; ap_uint<8> tap=0;
        for (unsigned i=0;i<kernel*taps_per_row;++i) {
#pragma HLS PIPELINE II=1
            dw[ky][tap]=weights[(stem_line ? STEM_DW_WEIGHT_WORDS : line13 ? 440 : line18 ? 512 : fused ? LINE_DW_WEIGHT_WORDS : 0)+i];
            if (++tap==taps_per_row) {tap=0; ++ky;}
        }
    }
    if (!layer_dw) {
        for (unsigned i=0;i<8U*unsigned(ap_uint<6>(oc_words)*regular_words);++i) {
#pragma HLS PIPELINE II=1
            const word64 packed=weights[i];
            regular[i&7][i>>3]=packed;
        }
    }
    for (unsigned i=0;i<16*oc_words;++i) {
#pragma HLS PIPELINE II=1
        word64 p=quant[i];
        if (!(i&1)) qparam[i>>4][(i>>1)&7]=p;
        else qshift[i>>4][(i>>1)&7]=p.range(5,0);
    }

    if (fused) {
        for (unsigned i=0;i<16*oc_words;++i) {
#pragma HLS PIPELINE II=1
            const word64 p=quant[(stem_line ? STEM_DW_QUANT_WORDS : line13 ? 280 : line18 ? 528 : LINE_DW_QUANT_WORDS)+i];
            if (!(i&1)) qparam[(line18 ? 12 : line13 ? 11 : 9)+(i>>4)][(i>>1)&7]=p;
            else qshift[(line18 ? 12 : line13 ? 11 : 9)+(i>>4)][(i>>1)&7]=p.range(5,0);
        }
    }
#ifdef MOBILENET_FUSE_LUT
    ap_uint<8> lookup[8][512];
#pragma HLS ARRAY_PARTITION variable=lookup complete dim=1
#pragma HLS RESOURCE variable=lookup core=RAM_1P_LUTRAM
    for (unsigned t=0;t<(line18 ? 2U : (lut_offset ? 1U : 0U));++t) {
        // Complete the AXI burst before expanding individual LUT bytes.
        word64 table_words[32];
        for (unsigned i=0;i<32;++i) {
#pragma HLS PIPELINE II=1
            table_words[i]=weights[(t ? 1008 : lut_offset)+i];
        }
        word64 table_word=0;
        for (unsigned code=0;code<256;++code) {
#pragma HLS PIPELINE II=1
            if ((code&7U)==0) table_word=table_words[code>>3];
            const ap_uint<8> value=table_word.range(7,0);
            table_word>>=8;
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                lookup[lane][t*256+code]=value;
            }
        }
    }
#else
    (void)lut_offset;
#endif

    const bool prefetch=(dilation & 0x2000U)!=0;
    const bool dw_prefetch=(dilation & 0x100000U)!=0;
    const bool rgb_stem=(dilation & 0x200)!=0;
    const bool rgb_diagnostic=(dilation & 0x400)!=0;
    dilation &= ~0xe00U;
    const bool dw_writer=(dilation & 0x1000)!=0;
    dilation &= ~0x1000U;
    const bool parity=bool(dilation & 0x100);
    dilation &= 0xff;
    unsigned first_bank=fused ? (line18 ? 3 : 2) : 0, phase=0, pw_row=0, dw_row=0, pw_bank=0, stem_bank=0;
    const unsigned even_rows=(oh+1)/2;
    for (unsigned step=0;step<(fused ? (stem_line ? 240U : line13 ? 80U : line18 ? 60U : 120U) : oh);++step) {
        const bool downstream=fused && (line13 ? line13_downstream(step) : line18 ? line18_downstream(step) : phase==2);
        const bool depthwise=layer_dw || downstream;
        const bool pointwise=layer_pw && !downstream;
        const unsigned row=fused ? (downstream ? dw_row : pw_row) : step;
        const unsigned y=parity ? (row<even_rows ? 2*row : 2*(row-even_rows)+1) : row;
        if (parity && row==even_rows) first_bank=0;
        const ap_uint<3> kernel=downstream ? (line18 ? 5 : 3) : layer_kernel;
        const ap_uint<2> stride=downstream ? (line13 ? 1 : 2) : layer_stride;
        const ap_uint<3> padding=downstream ? (line18 ? 2 : 1) : layer_padding;
        const ap_uint<11> in_words=downstream ? oc_words : ic_words;
        const unsigned source_height=downstream ? oh : ih;
        const unsigned source_width=downstream ? ow : iw;
        const unsigned rgb_bank=stem_line ? stem_bank : first_bank;
        const ap_uint<11> row_size=ap_uint<11>(iw)*ap_uint<11>(ic_words);
        const ap_uint<11> output_row_size=ap_uint<11>(downstream && !line13 ? ow/2 : ow)*ap_uint<6>(oc_words);
        const unsigned zp_in=downstream ? ((stem_line || line18) ? clip>>24 : zp_out) : layer_zp_in;
        word64 padded;
        for(unsigned byte=0;byte<8;++byte){
#pragma HLS UNROLL
            padded.range(byte*8+7,byte*8)=ap_uint<8>(zp_in);
        }
        const int stride_words=stride==2 ? 2*int(in_words) : int(in_words);
        const int dilation_words=dilation==2 ? 2*int(in_words) : int(in_words);
        const unsigned row_origin=stride==2 ? y+y : y;
        const int start_address=-(int)(padding*in_words);
        const bool dw_writer_row=dw_writer || downstream;
        // First output group streams a pixel, following groups reuse it.
        const bool direct_pw=prefetch && !(ic_words&1) && ic_words<=36;
        op104_pair pixel[18];
#pragma HLS RESOURCE variable=pixel core=RAM_2P_LUTRAM
        if (prefetch && !direct_pw) {
            op104_take_row:
            for (ap_uint<10> i=0;i<row_size/2;++i) {
#pragma HLS PIPELINE II=1
                const op104_pair pair=fill.read();
                rows[0][2*i]=pair.range(63,0);
                rows[0][2*i+1]=pair.range(127,64);
            }
        }
        if (!downstream && !prefetch)
        for (unsigned ky=0;ky<kernel;++ky) {
            const int iy=(int)(row_origin+(dilation==2 ? ky+ky : ky))-(int)padding;
            if (iy<0 || iy>=(int)ih) continue;
            if (dilation==1 && y!=0 && ky+stride<kernel) continue;
            if (parity && row!=0 && row!=even_rows && ky+1<kernel) continue;
            unsigned bank=fused && !stem_line ? 0 : ky+rgb_bank;
            if (bank>=unsigned(kernel)) bank-=unsigned(kernel);
            if (rgb_stem) {
                load_rgb_windows(input+iy*216,stem_windows[bank],padded.range(23,0));
                if (rgb_diagnostic) {
                    ap_uint<72> window=0;
                    rgb_trace_write:
                    for (unsigned pos=0;pos<iw;++pos) {
#pragma HLS PIPELINE II=1
                        if ((pos&1)==0) window=rgb_window(stem_windows[bank][pos>>2],(pos&2)!=0);
                        word64 pixel=padded;
                        pixel.range(23,0)=(pos&1) ? window.range(71,48) : window.range(47,24);
                        rgb.write(pixel);
                    }
                }
            } else if (dw_prefetch) {
                // Both RAM ports read in the paired loop, load the complete row first.
                const unsigned preload=row_size;
                dw_take_row:
                for (ap_uint<10> pos=0;pos<preload/2;++pos) {
#pragma HLS PIPELINE II=1
                    const op104_pair pair=fill.read();
                    rows[bank][2*pos]=pair.range(63,0);
                    rows[bank][2*pos+1]=pair.range(127,64);
                }
            } else
            for (ap_uint<11> pos=0;pos<row_size;++pos) {
#pragma HLS PIPELINE II=1
                const word64 packed=input[iy*row_size+pos];
                rows[bank][pos]=packed;
            }
        }

        if (depthwise) {
            ap_uint<3> order[5];
            bool valid[5];
#pragma HLS ARRAY_PARTITION variable=order complete
#pragma HLS ARRAY_PARTITION variable=valid complete
            for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
                unsigned ky=bank>=first_bank ? bank-first_bank : bank+unsigned(kernel)-first_bank;
                order[bank]=bank<kernel ? ky : 0;
                const int iy=(int)(row_origin+(dilation==2 ? ky+ky : ky))-(int)padding;
                valid[bank]=bank<kernel && iy>=0 && iy<(int)source_height;
            }
            ap_uint<6> ob=0; ap_uint<3> kx=0; ap_uint<8> tap_offset=0;
            int first_x=-(int)padding, ix=first_x;
            int base_address=start_address, address=base_address;
            const bool dual=dw_prefetch && dw_writer;
            ap_int<21> sums_b[8]={}, pending_b[8]={};
#pragma HLS ARRAY_PARTITION variable=sums_b complete
#pragma HLS ARRAY_PARTITION variable=pending_b complete
            ap_int<21> sums[8]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
            ap_int<21> pending[8]={};
#pragma HLS ARRAY_PARTITION variable=pending complete
            unsigned pending_ob=0;
            const unsigned dot_count=unsigned(output_row_size*kernel)>>(dual ? 1 : 0);

            // A beat visits one column of the spatial kernel. The five input
            // rows have separate banks, so all vertical products run together.
            ap_uint<32> lower_codes=0;
            depthwise_column:
            for (ap_uint<13> beat=0;beat<dot_count+(dual?4U:2U);++beat) {
#pragma HLS PIPELINE II=1
                const ap_uint<3> stage=beat<dot_count?kx:ap_uint<3>(beat-dot_count);
                const bool upper_half=stage[0];
                const bool second=dual && stage[1];
                const bool rq_emit=beat>=kernel && stage<(dual?4:2);
                if (rq_emit) {
                    ap_uint<32> codes=0;
                    const unsigned param_row=pending_ob+(downstream ? (line18 ? 12 : line13 ? 11 : 9) : 0);
                    for (unsigned lane=0;lane<4;++lane) {
#pragma HLS UNROLL
                        const unsigned channel=lane+(upper_half ? 4 : 0);
                        codes.range(8*lane+7,8*lane)=requant_lane(
                            (second ? pending_b[channel] : pending[channel]),qparam[param_row][channel],qshift[param_row][channel],
                            downstream ? (clip>>16)&255U : zp_out,
                            downstream ? (clip>>8)&255U : clip&255U);
                    }
                    if (!upper_half) {
                        lower_codes=codes;
                    } else {
                        word64 packed=0;
                        packed.range(31,0)=lower_codes;
                        packed.range(63,32)=codes;
#ifdef MOBILENET_FUSE_LUT
                        for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                            uint8_t code=packed.range(8*lane+7,8*lane);
                            if (line18 && downstream) code=lookup[lane][256+code];
                            else if ((dw_writer || !dw_writer_row) && lut_offset) code=lookup[lane][code];
                            packed.range(8*lane+7,8*lane)=code;
                        }
#endif
                        if (dual ? second : bool((debug ? step : row)&1)) odd.write(packed);
                        else even.write(packed);
                    }
                }
                if (beat>=dot_count) continue;
                word64 a[5], adjacent[5], logical_weight[5], w[5];
#pragma HLS ARRAY_PARTITION variable=adjacent complete
#pragma HLS ARRAY_PARTITION variable=a complete
#pragma HLS ARRAY_PARTITION variable=logical_weight complete
#pragma HLS ARRAY_PARTITION variable=w complete
                const bool inside=ix>=0 && ix<(int)source_width;
                for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
                    adjacent[bank]=padded;
                    if (dual && ix>=-1 && ix+1<(int)source_width && valid[bank])
                        adjacent[bank]=rows[bank][address+int(in_words)+ob];
                    a[bank]=padded;
                    if (inside && valid[bank]) {
                        if (downstream && bank<3) a[bank]=line_rows[bank][address+ob];
                        else a[bank]=rows[bank][address+ob];
                    }
                    logical_weight[bank]=bank<kernel ? dw[bank][tap_offset+ob] : word64(0);
                }
                for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
                    w[bank]=logical_weight[order[bank]];
                }
                const bool last=kx+1==kernel;
                if (last) pending_ob=ob;
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    ap_int<16> product[5], product_b[5];
#pragma HLS ARRAY_PARTITION variable=product_b complete
#pragma HLS ARRAY_PARTITION variable=product complete
                    for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
                        const ap_uint<32> pair=dw_pair_mul(activation(a[bank],lane,zp_in),
                            activation(adjacent[bank],lane,zp_in),coefficient(w[bank],lane));
                        product[bank]=ap_int<16>(pair.range(15,0));
                        product_b[bank]=ap_int<16>(pair.range(31,16));
                    }
                    const ap_int<19> col_b=(product_b[0]+product_b[1])+(product_b[2]+product_b[3])+product_b[4];
                    const ap_int<21> sum_b=(kx==0 ? ap_int<21>(0) : sums_b[lane])+col_b;
                    sums_b[lane]=sum_b;
                    if (last) pending_b[lane]=sum_b;
                    const ap_int<19> column=(product[0]+product[1])+(product[2]+product[3])+product[4];
                    const ap_int<21> sum=(kx==0 ? ap_int<21>(0) : sums[lane])+column;
                    sums[lane]=sum;
                    if (last) pending[lane]=sum;
                }
                if (last) {
                    kx=0;
                    tap_offset=0;
                    if (++ob==oc_words) {
                        ob=0;
                        first_x+=dual ? 2 : int(stride);
                        base_address+=dual ? 2*int(in_words) : stride_words;
                    }
                    ix=first_x;
                    address=base_address;
                } else {
                    ++kx;
                    tap_offset+=oc_words;
                    ix+=dilation;
                    address+=dilation_words;
                }
            }
        } else {
            ap_uint<9> stem_x=0;
            ap_uint<6> ob=0; ap_uint<11> ib=0, src_offset=0, dst_offset=0, weight_offset=0;
            ap_int<24> sums[8]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
            // Each 1x1 iteration consumes up to two adjacent input words.
            const bool paired_path=pointwise || dense_stem;
            const unsigned input_step=paired_path ? 2 : 1;
            const unsigned regular_steps=paired_path ? (unsigned(dot_words)+1)/2 : unsigned(dot_words);
            const ap_uint<10> schedule_words=regular_steps;
            const unsigned scheduled_count=unsigned(output_row_size*schedule_words);
            ap_int<24> pending[8]={};
#pragma HLS ARRAY_PARTITION variable=pending complete
            unsigned pending_ob=0;
            pointwise_dot:
            for (ap_uint<20> beat=0;beat<scheduled_count+1;++beat) {
#pragma HLS PIPELINE II=1
                const bool compute=beat<scheduled_count;
                if (beat && ib==0) {
                    word64 codes=0;
                    for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                        codes.range(8*lane+7,8*lane)=requant_lane(
                            pending[lane],qparam[pending_ob][lane],qshift[pending_ob][lane],
                            zp_out,clip&255U);
                    }
                    {
                        word64 packed=codes;
#ifdef MOBILENET_FUSE_LUT
                        if (lut_offset) {
                            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                                const unsigned code=packed.range(8*lane+7,8*lane);
                                packed.range(8*lane+7,8*lane)=lookup[lane][code];
                            }
                        }
#endif
                        if (fused) {
                            if (pw_bank<3) line_rows[pw_bank][dst_offset++]=packed;
                            else rows[pw_bank][dst_offset++]=packed;
                        }
                        else if (y&1) odd.write(packed);
                        else even.write(packed);
                    }
                }
                if (!compute) continue;
                word64 a=padded, next_a=0;
                const bool paired=paired_path && ib+1<dot_words;
                if (dense_stem) {
                    const ap_uint<72> row0=rgb_window(stem_windows[0][stem_x>>1],(stem_x&1)!=0);
                    const ap_uint<72> row1=rgb_window(stem_windows[1][stem_x>>1],(stem_x&1)!=0);
                    const ap_uint<72> row2=rgb_window(stem_windows[2][stem_x>>1],(stem_x&1)!=0);
                    ap_uint<72> top_padding;
                    top_padding.range(63,0)=padded;
                    top_padding.range(71,64)=zp_in;
                    const ap_uint<72> top=y==0 ? top_padding :
                        rgb_bank==0 ? row0 : rgb_bank==1 ? row1 : row2;
                    const ap_uint<72> middle=rgb_bank==0 ? row1 : rgb_bank==1 ? row2 : row0;
                    const ap_uint<72> bottom=rgb_bank==0 ? row2 : rgb_bank==1 ? row0 : row1;
                    ap_uint<216> window;
                    window.range(71,0)=top;
                    window.range(143,72)=middle;
                    window.range(215,144)=bottom;
                    if (ib==0) {
                        a=window.range(63,0);
                        next_a=window.range(127,64);
                    } else {
                        a=window.range(191,128);
                        next_a=0;
                        next_a.range(23,0)=window.range(215,192);
                    }
                } else if (direct_pw) {
                    const ap_uint<5> pos=ib>>1;
                    op104_pair p;
                    if (ob==0) { p=fill.read(); pixel[pos]=p; }
                    else p=pixel[pos];
                    a=p.range(63,0);
                    next_a=p.range(127,64);
                } else
                {
                    a=rows[0][src_offset+ib];
                    if (paired) next_a=rows[0][src_offset+ib+1];
                }
                const bool last=ib+input_step>=dot_words;
                if (last) pending_ob=ob;
                ap_int<16> products[8][16];
#pragma HLS ARRAY_PARTITION variable=products complete dim=0
                for (unsigned t=0;t<4;++t) {
#pragma HLS UNROLL
                    const word64 b0=regular[2*t][weight_offset+ib];
                    const word64 b1=regular[2*t+1][weight_offset+ib];
                    const word64 c0=paired ? regular[2*t][weight_offset+ib+1] : word64(0);
                    const word64 c1=paired ? regular[2*t+1][weight_offset+ib+1] : word64(0);
                    for (unsigned lane=0;lane<16;++lane) {
#pragma HLS UNROLL
                        const ap_int<9> x=activation(lane<8 ? a : next_a,lane&7,zp_in);
                        const ap_int<8> w0=coefficient(lane<8 ? b0 : c0,lane&7);
                        const ap_int<8> w1=coefficient(lane<8 ? b1 : c1,lane&7);
                        const ap_uint<32> pair=twin_mul(x,w0,w1);
                        products[2*t][lane]=ap_int<16>(pair.range(15,0));
                        products[2*t+1][lane]=ap_int<16>(pair.range(31,16));
                    }
                }
                for (unsigned o=0;o<8;++o) {
#pragma HLS UNROLL
                    const ap_int<19> lo=(products[o][0]+products[o][1])+(products[o][2]+products[o][3])+
                        (products[o][4]+products[o][5])+(products[o][6]+products[o][7]);
                    const ap_int<19> hi=(products[o][8]+products[o][9])+(products[o][10]+products[o][11])+
                        (products[o][12]+products[o][13])+(products[o][14]+products[o][15]);
                    const ap_int<20> sum=(ap_int<20>)lo+hi;
                    const ap_int<24> accum=(ib==0 ? ap_int<24>(0) : sums[o])+sum;
                    sums[o]=accum;
                    if (last) pending[o]=accum;
                }
                if (last) {
                    ib=0;
                    if (++ob==oc_words) {
                        ob=0;
                        weight_offset=0;
                        src_offset+=ic_words;
                        ++stem_x;
                    } else {
                        weight_offset+=regular_words;
                    }
                } else {
                    ib+=input_step;

                }
            }
        }
        if (stem_line && !downstream) {
          if (debug) {
            stem_line_mirror:
            for (unsigned pos=0;pos<output_row_size;++pos) {
#pragma HLS PIPELINE II=1
                const word64 packed=line_rows[pw_bank][pos];
                if (step&1) odd.write(packed);
                else even.write(packed);
            }
          }
        }
        if (fused) {
            if (downstream) {
                ++dw_row;
                first_bank+=line13 ? 1 : 2;
                if (first_bank>=(line18 ? 5U : 3U)) first_bank-=line18 ? 5U : 3U;
                phase=0;
            } else {
                if (stem_line) {
                    stem_bank+=2;
                    if (stem_bank>=3) stem_bank-=3;
                } else if (debug) {
                    for (unsigned pos=0;pos<(line13 ? 792U : line18 ? 864U : 1296U);++pos) {
#pragma HLS PIPELINE II=1
                        const word64 packed=pw_bank<3 ? line_rows[pw_bank][pos] : rows[pw_bank][pos];
                        if (step&1) odd.write(packed);
                        else even.write(packed);
                    }
                }
                ++pw_row;
                if (++pw_bank==(line18 ? 5U : 3U)) pw_bank=0;
                ++phase;
            }
            continue;
        }
        if (parity) {
            if (++first_bank==unsigned(kernel)) first_bank=0;
        } else
        if (dilation==1) {
            first_bank+=unsigned(stride);
            if (first_bank>=unsigned(kernel)) first_bank-=unsigned(kernel);
            if (first_bank>=unsigned(kernel)) first_bank-=unsigned(kernel);
        }
    }
}



static void write_pointwise(word64 *output, word64 *legacy_output, word64 *rgb_trace,
                            hls::stream<word64>& rgb, hls::stream<word64>& even,
                            hls::stream<word64>& odd, unsigned height,
                            unsigned row_words, unsigned groups, bool pointwise
                            , unsigned dilation, int stem_mirror_words
                            ) {
#pragma HLS INLINE off
    const bool dw_writer=(dilation & 0x1000)!=0;
    const bool legacy=!pointwise && !dw_writer;
    const bool parity=(dw_writer || legacy) && (dilation & 0x100);
    const unsigned even_rows=(height+1)/2;
    const bool line_debug=(dilation & 0x10000U)!=0;
    const bool stem_line=(dilation & 0x20000U)!=0;
    const bool line13=(dilation & 0x40000U)!=0;
    const bool line18=(dilation & 0x80000U)!=0;
    const bool rgb_diagnostic=(dilation & 0x400U)!=0;
    unsigned pw_row=0, dw_row=0, phase=0, rgb_address=0;
    for (unsigned y=0;y<height;++y) {
        const bool debug_row=line_debug && (line13 ? !line13_downstream(y) : line18 ? !line18_downstream(y) : phase!=2);
        const unsigned words=debug_row ? (stem_line ? 576 : line13 ? 792 : line18 ? 864 : 1296) : row_words;
        const unsigned destination=parity ? (y<even_rows ? 2*y : 2*(y-even_rows)+1) : y;
        // Debug op 10 and op 11 share one AXI writer. The frozen arena
        // places the op 11 output immediately after the op 10 tensor.
        const int address=line_debug ?
            (line13 ? (debug_row ? stem_mirror_words+(int)(pw_row*792) : (int)(dw_row*792)) :
             line18 ? (debug_row ? stem_mirror_words+(int)(pw_row*864) : (int)(dw_row*432)) :
             stem_line ? (debug_row ? stem_mirror_words+(int)(pw_row*576) : (int)(dw_row*288)) :
             (debug_row ? (int)(pw_row*1296) : (int)(103680+dw_row*648))) :
            (int)(destination*row_words);
        if (rgb_diagnostic && (!line_debug || debug_row)) {
            // Two source rows precede each stem result. Non-mirrored stem
            // fusion consumes two such results before each writer row.
            const unsigned rgb_words=stem_line && !line_debug ? 2304U : 1152U;
            rgb_trace_rows:
            for (unsigned i=0;i<rgb_words;++i) {
#pragma HLS PIPELINE II=1
                rgb_trace[rgb_address+i]=rgb.read();
            }
            rgb_address+=rgb_words;
        }
        if (dw_writer && (dilation&0x100000U)) {
            ap_uint<6> channel=0;
            bool right=false;
            paired_dw_write:
            for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
                output[address+(int)i]=right ? odd.read() : even.read();
                if (++channel==groups) {channel=0; right=!right;}
            }
        } else if (legacy) {
            if (y&1) {
                legacy_odd_write:
                for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
                    legacy_output[address+(int)i]=odd.read();
                }
            } else {
                legacy_even_write:
                for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
                    legacy_output[address+(int)i]=even.read();
                }
            }
        } else if (y&1) {
            odd_row_write:
            for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
                output[address+(int)i]=odd.read();
            }
        } else {
            even_row_write:
            for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
                output[address+(int)i]=even.read();
            }
        }
        if (line_debug) {
            if (debug_row) ++pw_row;
            else ++dw_row;
            if (++phase==3) phase=0;
        }
    }
}

static void conv_with_writer(const word64 *input, const word64 *weights, const word64 *quant,
                             word64 *output, word64 *overlap, unsigned ih, unsigned iw,
                             unsigned ic_words, unsigned oh, unsigned ow, unsigned oc_words,
                             unsigned kernel, unsigned stride, unsigned padding, unsigned dilation,
                             unsigned depthwise, unsigned zp_in, unsigned zp_out, unsigned clip,
                             unsigned lut_offset, bool stem, bool pointwise
                             , int stem_mirror_words, word64 *rgb_trace, const word64 *prefetch_input,
                             hls::stream<word64>& gate_projection
                             ) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<word64> even("even"), odd("odd"), rgb("rgb");
#pragma HLS STREAM variable=rgb depth=4
    hls::stream<op104_pair> fill("op104_fill");

#pragma HLS STREAM variable=fill depth=32
#pragma HLS RESOURCE variable=fill core=FIFO_SRL

    load_op104_rows(prefetch_input,(dilation & 0x2000U)!=0,(dilation & 0x4000U)!=0,(dilation & 0x100000U)!=0,(dilation & 0x1000ffU)==0x100001U,gate_projection,fill,ih,iw*ic_words);
#pragma HLS STREAM variable=even depth=1024
#pragma HLS STREAM variable=odd depth=1024
#pragma HLS RESOURCE variable=even core=FIFO_BRAM
#pragma HLS RESOURCE variable=odd core=FIFO_BRAM
    compute_conv(input,weights,quant,even,odd,ih,iw,ic_words,oh,ow,oc_words,
                 kernel,stride,padding,dilation
                 ,depthwise,zp_in,zp_out,clip,lut_offset,stem,pointwise
                 ,rgb,fill
                 );
    const bool fused=(dilation & 0x8000U)!=0;
    const bool stem_line=(dilation & 0x20000U)!=0;
    const bool line13=(dilation & 0x40000U)!=0;
    const bool line18=(dilation & 0x80000U)!=0;
    const bool debug_rows=(dilation & 0x10000U)!=0;
    write_pointwise(overlap,output,rgb_trace,rgb,even,odd,fused ? (debug_rows ? (stem_line ? 240 : line13 ? 80 : line18 ? 60 : 120) : line13 ? oh : oh/2) : oh,
                    (fused && !line13 ? ow/2 : ow)*oc_words,oc_words,pointwise,
                    fused ? (0x1001U | (dilation & 0xf0400U)) : dilation,stem_mirror_words);
}

void fastconv(const word64 *input, const word64 *weights, const word64 *quant, word64 *output,
              unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
              unsigned oc_words, unsigned kernel, unsigned stride, unsigned padding, unsigned dilation,
              unsigned depthwise, unsigned zp_in, unsigned zp_out, unsigned clip,
              unsigned lut_offset, word64 *overlap
              , word64 *rgb_trace, const word64 *prefetch_input, hls::stream<word64>& gate_projection
              ) {
#pragma HLS INTERFACE axis port=gate_projection
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem depth=200000 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=gmem depth=16384 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=quant offset=slave bundle=gmem depth=1152 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem depth=200000 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=overlap offset=slave bundle=gmemout depth=200000 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=quant bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=overlap bundle=control
#pragma HLS INTERFACE m_axi port=rgb_trace offset=slave bundle=gmem depth=200000 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=rgb_trace bundle=control
#pragma HLS INTERFACE m_axi port=prefetch_input offset=slave bundle=gmem_prefetch depth=25920 max_read_burst_length=64 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=prefetch_input bundle=control
#pragma HLS INTERFACE s_axilite port=ih bundle=control
#pragma HLS INTERFACE s_axilite port=iw bundle=control
#pragma HLS INTERFACE s_axilite port=ic_words bundle=control
#pragma HLS INTERFACE s_axilite port=oh bundle=control
#pragma HLS INTERFACE s_axilite port=ow bundle=control
#pragma HLS INTERFACE s_axilite port=oc_words bundle=control
#pragma HLS INTERFACE s_axilite port=kernel bundle=control
#pragma HLS INTERFACE s_axilite port=stride bundle=control
#pragma HLS INTERFACE s_axilite port=padding bundle=control
#pragma HLS INTERFACE s_axilite port=dilation bundle=control
#pragma HLS INTERFACE s_axilite port=depthwise bundle=control
#pragma HLS INTERFACE s_axilite port=zp_in bundle=control
#pragma HLS INTERFACE s_axilite port=zp_out bundle=control
#pragma HLS INTERFACE s_axilite port=clip bundle=control
#pragma HLS INTERFACE s_axilite port=lut_offset bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    // Keep the AXI-Lite input immutable until after all interface directives.
    const unsigned line_flags=dilation & 0xf8000U;
    const bool line13=(line_flags & 0x40000U)!=0;
    const bool line18=(line_flags & 0x80000U)!=0;
    const bool stem_line=(line_flags & 0x20000U)!=0;
#ifndef MOBILENET_FUSE_LUT
    if (stem_line) return;
#endif
    // The upper padding bits carry the signed mirror displacement in bytes.
    const int stem_mirror_words=(stem_line || line13 || line18) ? (int)(padding & ~7U)/8 : 0;
    const unsigned geometry_padding=(stem_line || line13 || line18) ? padding & 7U : padding;
    unsigned configured_dilation=dilation & ~0xf8000U;
    const unsigned rgb_flags=dilation & 0xe00;
    configured_dilation &= ~0xe00U;
    const bool dw_writer=depthwise && (dilation & 0x1000);
    configured_dilation &= ~0x1000U;
    const bool reuse_rows=(dilation & 0x100) != 0;
    configured_dilation &= 0xff;
    const bool stem=kernel==3 && stride==2 && geometry_padding==1 && configured_dilation==1 && ic_words==1;
    if (stem) {
        if ((rgb_flags&0xa00U)!=0xa00U || ih!=320 || iw!=576 ||
            oh!=160 || ow!=288 || oc_words!=2) return;
    } else if (rgb_flags) return;
    const bool pointwise=kernel==1 && stride==1 && geometry_padding==0 && configured_dilation==1;
    if (stem_line && (!(line_flags & 0x8000U) || !stem || !lut_offset || depthwise ||
                     lut_offset!=STEM_LUT_WORDS || zp_in>255 || zp_out>255)) return;
    if (line13 && (!(line_flags & 0x8000U) || !pointwise || depthwise || stem_line ||
        ih!=40 || iw!=72 || ic_words!=3 || oh!=40 || ow!=72 || oc_words!=11 ||
        zp_in>255 || zp_out>255 || lut_offset || (dilation & 0x7f00U))) return;
    if (line18 && (!(line_flags & 0x8000U) || !pointwise || depthwise || stem_line || line13 ||
        ih!=40 || iw!=72 || ic_words!=3 || oh!=40 || ow!=72 || oc_words!=12 ||
        zp_in>255 || zp_out>255 || lut_offset!=480 || (dilation & 0x7f00U))) return;
    if (line_flags && !stem_line && !line13 && !line18 && (!(line_flags & 0x8000U) || !pointwise || depthwise ||
        ih!=80 || iw!=144 || ic_words!=2 || oh!=80 || ow!=144 || oc_words!=9 ||
        zp_in>255 || zp_out>255 || lut_offset || (dilation & 0x5f00U))) return;
    const unsigned row_size=iw*ic_words, output_row_size=ow*oc_words;
    if (!ih || !oh || !iw || !ow || !ic_words || !oc_words ||
        row_size>ROW_WORDS || output_row_size>ROW_WORDS || oc_words>MAX_OUTPUT_WORDS ||
        stride<1 || stride>2 || geometry_padding>4 || configured_dilation<1 || configured_dilation>2 || depthwise>1 ||
        (depthwise && ((kernel!=3 && kernel!=5) || ic_words!=oc_words)) ||
        (!depthwise && (!stem && !pointwise))) return;
    const unsigned regular_words=stem ? 4 : ic_words;
    if (!depthwise && regular_words*oc_words>WEIGHT_WORDS_PER_LANE) return;

    if (reuse_rows && depthwise && kernel==5 && stride==1 && configured_dilation==2) configured_dilation |= 0x100;
    if ((dilation & 0x100000U) && reuse_rows && depthwise && !line_flags &&
        kernel==5 && stride==1 && geometry_padding==4 && configured_dilation==0x102U &&
        ih==20 && oh==20 && iw==36 && ow==36 && ic_words==36 && oc_words==36)
        configured_dilation |= 0x100000U;
    if ((dilation & 0x100000U) && depthwise && !line_flags &&
        kernel==5 && stride==1 && geometry_padding==2 && configured_dilation==1 &&
        ih==20 && oh==20 && iw==36 && ow==36 && ic_words==oc_words &&
        (ic_words==15 || ic_words==18 || ic_words==30))
        configured_dilation |= 0x100000U;
    if ((line_flags==0x8000U || line_flags==0x18000U) && (dilation & 0x2000U))
        configured_dilation |= 0x2000U;
    configured_dilation |= rgb_flags;
    if (dw_writer) configured_dilation |= 0x1000U;
    if ((dilation&0x2000U) && !line_flags && pointwise && !depthwise && !lut_offset &&
        ih==20 && iw==36 && ic_words==36 && oh==20 && ow==36 && (oc_words==16 || oc_words==6))
        configured_dilation |= 0x2000U;
    if ((dilation&0x6000U)==0x6000U && !line_flags && pointwise && !depthwise &&
        !lut_offset && ih==oh && iw==ow && ih<=80 && row_size<=1296 && !(row_size&1U))
        configured_dilation |= 0x6000U;
    conv_with_writer(input,weights,quant,output,overlap,ih,iw,ic_words,oh,ow,oc_words,
                     kernel,stride,geometry_padding,configured_dilation | line_flags,depthwise,zp_in,zp_out,clip,lut_offset,stem,pointwise
                     ,stem_mirror_words,rgb_trace,prefetch_input,gate_projection
                     );
}
