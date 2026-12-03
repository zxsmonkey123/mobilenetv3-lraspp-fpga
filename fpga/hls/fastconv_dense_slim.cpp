#include "line_layout.h"
#include "fastconv.h"
#include "fixed.h"
#include <hls_stream.h>
#include "rgb_lut.h"

static const unsigned ROW_WORDS = 1536;
static const unsigned WEIGHT_WORDS_PER_LANE = 2048;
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

static ap_int<17> point_mul(ap_int<9> x, ap_int<8> w) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#ifdef MOBILENET_REGISTER_PRODUCT_OUTPUT
#pragma HLS LATENCY min=2 max=2
#elif defined(MOBILENET_REGISTER_PRODUCT)
#pragma HLS LATENCY min=1 max=1
#endif
    ap_int<17> product=x*w;
#pragma HLS RESOURCE variable=product core=Mul_LUT
    return product;
}


static uint8_t requant_lane(ap_int<24> sum, word64 quant, unsigned shift,
                            unsigned zp, unsigned clip) {
#pragma HLS INLINE
    const int32_t bias=(ap_int<32>)quant.range(31,0);
    const int32_t mult=(ap_int<32>)quant.range(63,32);
    return requant_u8((int32_t)sum+bias,mult,shift,zp,clip);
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

static ap_uint<72> next_rgb_window(ap_uint<192>& group, ap_uint<24>& previous) {
#pragma HLS INLINE
    const ap_uint<24> first=rgb_code(group.range(23,0));
    const ap_uint<24> second=rgb_code(group.range(47,24));
    ap_uint<72> window;
    window.range(23,0)=previous;
    window.range(47,24)=first;
    window.range(71,48)=second;
    previous=second;
    group >>= 48;
    return window;
}

static void load_rgb_windows(const word64 *input, ap_uint<72> windows[288], ap_uint<24> pad) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=rgb_lut complete dim=1
#pragma HLS RESOURCE variable=rgb_lut core=ROM_2P_BRAM
    // Start forming windows after eight read cycles. The producer then stays
    // ahead of the consumer until all 216 contiguous AXI words have arrived.
    ap_uint<192> groups[72];
#pragma HLS RESOURCE variable=groups core=RAM_2P_BRAM
    ap_uint<192> incoming=0, outgoing=0;
    ap_uint<24> previous=pad;
    unsigned slot=0, write_group=0;
    rgb_burst_and_pair:
    for (unsigned pos=0;pos<216;++pos) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=groups inter false
        incoming >>= 64;
        incoming.range(191,128)=input[pos];
        if (++slot==3) {
            groups[write_group++]=incoming;
            slot=0;
        }
        if (pos>=8) {
            const unsigned x=pos-8;
            if ((x&3)==0) outgoing=groups[x>>2];
            windows[x]=next_rgb_window(outgoing,previous);
        }
    }
    rgb_pair_drain:
    for (unsigned x=208;x<288;++x) {
#pragma HLS PIPELINE II=1
        if ((x&3)==0) outgoing=groups[x>>2];
        windows[x]=next_rgb_window(outgoing,previous);
    }
}

static void compute_conv(const word64 *input, const word64 *weights, const word64 *quant,
                         word64 *output, hls::stream<word64>& even, hls::stream<word64>& odd,
                         unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
                         unsigned oc_words, unsigned layer_kernel, unsigned layer_stride, unsigned layer_padding,
                         unsigned dilation, unsigned layer_dw, unsigned layer_zp_in, unsigned zp_out,
                         unsigned clip, unsigned lut_offset, bool stem, bool layer_pw
                         , word64 *rgb_trace
                         ) {
#pragma HLS INLINE off
    const bool fused=(dilation & 0x8000U)!=0;
    const bool debug=(dilation & 0x10000U)!=0;
    const bool stem_line=(dilation & 0x20000U)!=0;
    const bool line13=(dilation & 0x40000U)!=0;
    const bool line18=(dilation & 0x80000U)!=0;
    dilation &= ~0xf8000U;
    const unsigned regular_words=stem ? 4 : ic_words;
    const bool dense_stem=stem;
    ap_uint<72> stem_windows[3][288];
#pragma HLS ARRAY_PARTITION variable=stem_windows complete dim=1
#pragma HLS RESOURCE variable=stem_windows core=RAM_1P_BRAM
    const unsigned dot_words=dense_stem ? 4 : regular_words;


    word64 rows[5][ROW_WORDS], output_row[ROW_WORDS];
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
        const unsigned kernel=fused ? (line18 ? 5 : 3) : layer_kernel;
        const unsigned taps_per_row=kernel*oc_words;
        unsigned ky=0, tap=0;
        for (unsigned i=0;i<kernel*taps_per_row;++i) {
#pragma HLS PIPELINE II=1
            dw[ky][tap]=weights[(stem_line ? STEM_DW_WEIGHT_WORDS : line13 ? 440 : line18 ? 512 : fused ? LINE_DW_WEIGHT_WORDS : 0)+i];
            if (++tap==taps_per_row) {tap=0; ++ky;}
        }
    }
    if (!layer_dw) {
        for (unsigned i=0;i<8*oc_words*regular_words;++i) {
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
        const unsigned kernel=downstream ? (line18 ? 5 : 3) : layer_kernel;
        const unsigned stride=downstream ? (line13 ? 1 : 2) : layer_stride;
        const unsigned padding=downstream ? (line18 ? 2 : 1) : layer_padding;
        const unsigned in_words=downstream ? oc_words : ic_words;
        const unsigned source_height=downstream ? oh : ih;
        const unsigned source_width=downstream ? ow : iw;
        const unsigned rgb_bank=stem_line ? stem_bank : first_bank;
        const unsigned row_size=iw*ic_words;
        const unsigned output_row_size=(downstream && !line13 ? ow/2 : ow)*oc_words;
        const unsigned zp_in=downstream ? ((stem_line || line18) ? clip>>24 : zp_out) : layer_zp_in;
        const word64 padded=(uint64_t)zp_in*0x0101010101010101ULL;
        const int stride_words=stride*in_words, dilation_words=dilation*in_words;
        const int start_address=-(int)(padding*in_words);
        const bool dw_writer_row=dw_writer || downstream;
        if (!downstream)
        for (unsigned ky=0;ky<kernel;++ky) {
            const int iy=(int)(y*stride+ky*dilation)-(int)padding;
            if (iy<0 || iy>=(int)ih) continue;
            if (dilation==1 && y!=0 && ky+stride<kernel) continue;
            if (parity && row!=0 && row!=even_rows && ky+1<kernel) continue;
            unsigned bank=fused && !stem_line ? 0 : ky+rgb_bank;
            if (bank>=kernel) bank-=kernel;
            if (rgb_stem) {
                load_rgb_windows(input+iy*216,stem_windows[bank],padded.range(23,0));
                if (rgb_diagnostic) {
                    ap_uint<72> window=0;
                    rgb_trace_write:
                    for (unsigned pos=0;pos<iw;++pos) {
#pragma HLS PIPELINE II=1
                        if ((pos&1)==0) window=stem_windows[bank][pos>>1];
                        word64 pixel=padded;
                        pixel.range(23,0)=(pos&1) ? window.range(71,48) : window.range(47,24);
                        rgb_trace[iy*iw+pos]=pixel;
                    }
                }
            } else
            for (unsigned pos=0;pos<row_size;++pos) {
#pragma HLS PIPELINE II=1
                const word64 packed=input[iy*row_size+pos];
                rows[bank][pos]=packed;
            }
        }

        if (depthwise) {
            unsigned order[5];
            bool valid[5];
#pragma HLS ARRAY_PARTITION variable=order complete
#pragma HLS ARRAY_PARTITION variable=valid complete
            for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
                unsigned ky=bank>=first_bank ? bank-first_bank : bank+kernel-first_bank;
                order[bank]=bank<kernel ? ky : 0;
                const int iy=(int)(y*stride+ky*dilation)-(int)padding;
                valid[bank]=bank<kernel && iy>=0 && iy<(int)source_height;
            }
            unsigned ob=0, kx=0, tap_offset=0, dst_offset=0;
            int first_x=-(int)padding, ix=first_x;
            int base_address=start_address, address=base_address;
            ap_int<22> sums[8]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
            ap_int<22> pending[8]={};
#pragma HLS ARRAY_PARTITION variable=pending complete
            unsigned pending_ob=0;
            bool pending_valid=false;
            const unsigned dot_count=output_row_size*kernel;

            // A beat visits one column of the spatial kernel. The five input
            // rows have separate banks, so all vertical products run together.
            depthwise_column:
            for (unsigned dot=0;dot<=dot_count;++dot) {
#pragma HLS PIPELINE II=1
                // Requantize a completed dot while the next one is accumulating.
                if (pending_valid) {
                    word64 packed=0;
                    for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                        uint8_t code=requant_lane(pending[lane],qparam[pending_ob+(downstream ? (line18 ? 12 : line13 ? 11 : 9) : 0)][lane],
                                                  qshift[pending_ob+(downstream ? (line18 ? 12 : line13 ? 11 : 9) : 0)][lane],
                                                  downstream ? (clip>>16)&255U : zp_out,
                                                  downstream ? (clip>>8)&255U : clip&255U);
#ifdef MOBILENET_FUSE_LUT
                        if (line18 && downstream) code=lookup[lane][256+code];
                        else if (dw_writer && lut_offset) code=lookup[lane][code];
#endif
                        packed.range(8*lane+7,8*lane)=code;
                    }
                    if (dw_writer_row) {
                        if ((debug ? step : row)&1) odd.write(packed);
                        else even.write(packed);
                    } else {
                        output_row[dst_offset++]=packed;
                    }
                }
                if (dot==dot_count) continue;
                word64 a[5], logical_weight[5], w[5];
#pragma HLS ARRAY_PARTITION variable=a complete
#pragma HLS ARRAY_PARTITION variable=logical_weight complete
#pragma HLS ARRAY_PARTITION variable=w complete
                const bool inside=ix>=0 && ix<(int)source_width;
                for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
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
                pending_valid=last;
                pending_ob=ob;
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    ap_int<17> product[5];
#pragma HLS ARRAY_PARTITION variable=product complete
                    for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
                        product[bank]=activation(a[bank],lane,zp_in)*coefficient(w[bank],lane);
                    }
                    const ap_int<21> column=(product[0]+product[1])+(product[2]+product[3])+product[4];
                    const ap_int<22> sum=(kx==0 ? ap_int<22>(0) : sums[lane])+column;
                    sums[lane]=sum;
                    pending[lane]=sum;
                }
                if (last) {
                    kx=0;
                    tap_offset=0;
                    if (++ob==oc_words) {
                        ob=0;
                        first_x+=stride;
                        base_address+=stride_words;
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
            unsigned stem_x=0;
            unsigned ob=0, ib=0, src_offset=0, dst_offset=0, weight_offset=0;
            ap_int<24> sums[8]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
            // Each 1x1 iteration consumes up to two adjacent input words.
            const bool paired_path=pointwise || dense_stem;
            const unsigned input_step=paired_path ? 2 : 1;
            const unsigned regular_steps=paired_path ? (dot_words+1)/2 : dot_words;
            const unsigned dot_count=output_row_size*regular_steps;
            ap_int<24> pending[8]={};
#pragma HLS ARRAY_PARTITION variable=pending complete
            unsigned pending_ob=0;
            bool pending_valid=false;
            pointwise_dot:
            for (unsigned dot=0;dot<=dot_count;++dot) {
#pragma HLS PIPELINE II=1
                // The completed dot goes through registers before adding bias.
                // Its publication does not extend the accumulator feedback path.
                if (pending_valid) {
                    word64 packed=0;
                    for (unsigned o=0;o<8;++o) {
#pragma HLS UNROLL
                        packed.range(8*o+7,8*o)=requant_lane(
                            pending[o],qparam[pending_ob][o],qshift[pending_ob][o],zp_out,clip&255U);
                    }
                    if (pointwise || stem_line) {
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
                    } else {
                        output_row[dst_offset++]=packed;
                    }
                }
                if (dot==dot_count) continue;
                word64 a=padded, next_a=0;
                const bool paired=paired_path && ib+1<dot_words;
                if (dense_stem) {
                    const ap_uint<72> row0=stem_windows[0][stem_x];
                    const ap_uint<72> row1=stem_windows[1][stem_x];
                    const ap_uint<72> row2=stem_windows[2][stem_x];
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
                } else
                {
                    a=rows[0][src_offset+ib];
                    if (paired) next_a=rows[0][src_offset+ib+1];
                }
                const bool last=ib+input_step>=dot_words;
                pending_valid=last;
                pending_ob=ob;
                for (unsigned o=0;o<8;++o) {
#pragma HLS UNROLL
                    const word64 b=regular[o][weight_offset+ib];
                    const word64 next_b=paired ? regular[o][weight_offset+ib+1] : word64(0);
                    ap_int<17> product[16];
#pragma HLS ARRAY_PARTITION variable=product complete
                    for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                        product[lane]=point_mul(activation(a,lane,zp_in),coefficient(b,lane));
                        product[lane+8]=point_mul(activation(next_a,lane,zp_in),coefficient(next_b,lane));
                    }
                    const ap_int<21> lo=(product[0]+product[1])+(product[2]+product[3])+
                        (product[4]+product[5])+(product[6]+product[7]);
                    const ap_int<21> hi=(product[8]+product[9])+(product[10]+product[11])+
                        (product[12]+product[13])+(product[14]+product[15]);
                    const ap_int<22> sum=(ap_int<22>)lo+hi;
                    const ap_int<24> accum=(ib==0 ? ap_int<24>(0) : sums[o])+sum;
                    sums[o]=accum;
                    pending[o]=accum;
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
        } else
        if (!pointwise
            && !dw_writer_row
            ) {
          legacy_write:
          for (unsigned pos=0;pos<output_row_size;++pos) {
#pragma HLS PIPELINE II=1
            word64 packed=output_row[pos];
#ifdef MOBILENET_FUSE_LUT
            if (lut_offset) {
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    const ap_uint<8> code=packed.range(8*lane+7,8*lane);
                    packed.range(8*lane+7,8*lane)=lookup[lane][code];
                }
            }
#endif
            output[y*output_row_size+pos]=packed;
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
            if (++first_bank==kernel) first_bank=0;
        } else
        if (dilation==1) {
            first_bank+=stride;
            if (first_bank>=kernel) first_bank-=kernel;
            if (first_bank>=kernel) first_bank-=kernel;
        }
    }
}



static void write_pointwise(word64 *output, hls::stream<word64>& even,
                            hls::stream<word64>& odd, unsigned height,
                            unsigned row_words, bool pointwise
                            , unsigned dilation, int stem_mirror_words
                            ) {
#pragma HLS INLINE off
    const bool dw_writer=(dilation & 0x1000)!=0;
    if (!pointwise && !dw_writer) return;
    const bool parity=dw_writer && (dilation & 0x100);
    const unsigned even_rows=(height+1)/2;
    const bool line_debug=(dilation & 0x10000U)!=0;
    const bool stem_line=(dilation & 0x20000U)!=0;
    const bool line13=(dilation & 0x40000U)!=0;
    const bool line18=(dilation & 0x80000U)!=0;
    unsigned pw_row=0, dw_row=0, phase=0;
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
        if (y&1) {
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
                             , int stem_mirror_words, word64 *rgb_trace
                             ) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<word64> even("even"), odd("odd");
#pragma HLS STREAM variable=even depth=1536
#pragma HLS STREAM variable=odd depth=1536
#pragma HLS RESOURCE variable=even core=FIFO_BRAM
#pragma HLS RESOURCE variable=odd core=FIFO_BRAM
    compute_conv(input,weights,quant,output,even,odd,ih,iw,ic_words,oh,ow,oc_words,
                 kernel,stride,padding,dilation
                 ,depthwise,zp_in,zp_out,clip,lut_offset,stem,pointwise
                 ,rgb_trace
                 );
    const bool fused=(dilation & 0x8000U)!=0;
    const bool stem_line=(dilation & 0x20000U)!=0;
    const bool line13=(dilation & 0x40000U)!=0;
    const bool line18=(dilation & 0x80000U)!=0;
    const bool debug_rows=(dilation & 0x10000U)!=0;
    write_pointwise(overlap,even,odd,fused ? (debug_rows ? (stem_line ? 240 : line13 ? 80 : line18 ? 60 : 120) : line13 ? oh : oh/2) : oh,
                    (fused && !line13 ? ow/2 : ow)*oc_words,pointwise,
                    fused ? (0x1001U | (dilation & 0xf0000U)) : dilation,stem_mirror_words);
}

void fastconv(const word64 *input, const word64 *weights, const word64 *quant, word64 *output,
              unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
              unsigned oc_words, unsigned kernel, unsigned stride, unsigned padding, unsigned dilation,
              unsigned depthwise, unsigned zp_in, unsigned zp_out, unsigned clip,
              unsigned lut_offset, word64 *overlap
              , word64 *rgb_trace
              ) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem depth=200000
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=gmem depth=16384
#pragma HLS INTERFACE m_axi port=quant offset=slave bundle=gmem depth=1152
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem depth=200000
#pragma HLS INTERFACE m_axi port=overlap offset=slave bundle=gmemout depth=200000
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=quant bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=overlap bundle=control
#pragma HLS INTERFACE m_axi port=rgb_trace offset=slave bundle=gmem depth=200000
#pragma HLS INTERFACE s_axilite port=rgb_trace bundle=control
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
        zp_in>255 || zp_out>255 || lut_offset || (dilation & 0x7f00U))) return;
    const unsigned row_size=iw*ic_words, output_row_size=ow*oc_words;
    if (!ih || !oh || !iw || !ow || !ic_words || !oc_words ||
        row_size>ROW_WORDS || output_row_size>ROW_WORDS || oc_words>MAX_OUTPUT_WORDS ||
        stride<1 || stride>2 || geometry_padding>4 || configured_dilation<1 || configured_dilation>2 || depthwise>1 ||
        (depthwise && ((kernel!=3 && kernel!=5) || ic_words!=oc_words)) ||
        (!depthwise && (!stem && !pointwise))) return;
    const unsigned regular_words=stem ? 4 : ic_words;
    if (!depthwise && regular_words*oc_words>WEIGHT_WORDS_PER_LANE) return;

    if (reuse_rows && depthwise && kernel==5 && stride==1 && configured_dilation==2) configured_dilation |= 0x100;
    configured_dilation |= rgb_flags;
    if (dw_writer) configured_dilation |= 0x1000U;
    conv_with_writer(input,weights,quant,output,overlap,ih,iw,ic_words,oh,ow,oc_words,
                     kernel,stride,geometry_padding,configured_dilation | line_flags,depthwise,zp_in,zp_out,clip,lut_offset,stem,pointwise
                     ,stem_mirror_words,rgb_trace
                     );
}
