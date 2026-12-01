#include "line_layout.h"
#include "fastconv.h"
#include "fixed.h"
#include <hls_stream.h>
#ifdef MOBILENET_RGB_STEM
#include "rgb_lut.h"
#endif
#ifdef MOBILENET_ROM_LUT
#include "lut_rom_data.h"
#endif

static const unsigned ROW_WORDS = 1536;
static const unsigned WEIGHT_WORDS_PER_LANE = 2048;
static const unsigned MAX_OUTPUT_WORDS = 36;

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
#ifdef OPT13_REGISTER_PRODUCT_OUTPUT
#pragma HLS LATENCY min=2 max=2
#elif defined(MOBILENET_REGISTER_PRODUCT)
#pragma HLS LATENCY min=1 max=1
#endif
    ap_int<17> product=x*w;
#pragma HLS RESOURCE variable=product core=Mul_LUT
    return product;
}

#ifdef MOBILENET_REGISTER_DW_PRODUCT
static ap_int<17> depthwise_mul(ap_int<9> input, ap_int<8> weight) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#pragma HLS LATENCY min=1 max=1
    return input*weight;
}
#endif

static uint8_t requant_lane(ap_int<24> sum, word64 quant, unsigned shift,
                            unsigned zp, unsigned clip) {
#pragma HLS INLINE
    const int32_t bias=(ap_int<32>)quant.range(31,0);
    const int32_t mult=(ap_int<32>)quant.range(63,32);
    return requant_u8((int32_t)sum+bias,mult,shift,zp,clip);
}

static void compute_conv(const word64 *input, const word64 *weights, const word64 *quant,
                         word64 *output, hls::stream<word64>& even, hls::stream<word64>& odd,
                         unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
                         unsigned oc_words, unsigned layer_kernel, unsigned layer_stride, unsigned layer_padding,
                         unsigned dilation, unsigned layer_dw, unsigned layer_zp_in, unsigned zp_out,
                         unsigned clip, unsigned lut_offset, bool stem, bool layer_pw
#ifdef MOBILENET_RGB_STEM
                         , word64 *rgb_trace
#endif
                         ) {
#pragma HLS INLINE off
    const bool fused=(dilation & 0x8000U)!=0;
    const bool debug=(dilation & 0x10000U)!=0;
    dilation &= ~0x18000U;
    #ifdef OPT13_PACKED_STEM
    const unsigned regular_words=stem ? 4 : ic_words;
#else
    const unsigned regular_words=stem ? 9 : ic_words;
#endif
#ifdef MOBILENET_RGB_STEM
    const bool dense_stem=stem;
    ap_uint<72> stem_windows[3][288];
#pragma HLS ARRAY_PARTITION variable=stem_windows complete dim=1
#pragma HLS RESOURCE variable=stem_windows core=RAM_1P_BRAM
#else
    const bool dense_stem=false;
#endif
    const unsigned dot_words=dense_stem ? 4 : regular_words;


    word64 rows[5][ROW_WORDS], output_row[ROW_WORDS];
    word64 line_rows[3][1296];
#pragma HLS ARRAY_PARTITION variable=line_rows complete dim=1
#pragma HLS RESOURCE variable=line_rows core=RAM_1P_BRAM
    word64 regular[8][WEIGHT_WORDS_PER_LANE];
    word64 dw[5][5*MAX_OUTPUT_WORDS];
    word64 qparam[MAX_OUTPUT_WORDS][8];
    ap_uint<6> qshift[MAX_OUTPUT_WORDS][8];
#if defined(MOBILENET_SEPARATE_DW_RQ) && !defined(MOBILENET_DW_PIPELINED_RQ)
    ap_uint<176> depthwise_row[ROW_WORDS];
#pragma HLS RESOURCE variable=depthwise_row core=RAM_1P_BRAM
#endif
#pragma HLS ARRAY_PARTITION variable=rows complete dim=1
#pragma HLS ARRAY_PARTITION variable=regular complete dim=1
#pragma HLS ARRAY_PARTITION variable=dw complete dim=1
#pragma HLS ARRAY_PARTITION variable=qparam complete dim=2
#pragma HLS ARRAY_PARTITION variable=qshift complete dim=2
#ifdef MOBILENET_POINTWISE_THIRD
    // The third word is mirrored into a separate bank to keep both existing read ports.
    const bool wide=(dilation & 0x2000U)!=0;
    word64 third_input[432], third_weight[8][192];
#pragma HLS ARRAY_PARTITION variable=third_weight complete dim=1
#pragma HLS RESOURCE variable=third_input core=RAM_1P_BRAM
#pragma HLS RESOURCE variable=third_weight core=RAM_1P_BRAM
#endif

    if (layer_dw || fused) {
        const unsigned kernel=fused ? 3 : layer_kernel;
        const unsigned taps_per_row=kernel*oc_words;
        unsigned ky=0, tap=0;
        for (unsigned i=0;i<kernel*taps_per_row;++i) {
#pragma HLS PIPELINE II=1
            dw[ky][tap]=weights[(fused ? LINE_DW_WEIGHT_WORDS : 0)+i];
            if (++tap==taps_per_row) {tap=0; ++ky;}
        }
    }
    if (!layer_dw) {
        for (unsigned i=0;i<8*oc_words*regular_words;++i) {
#pragma HLS PIPELINE II=1
            const word64 packed=weights[i];
            regular[i&7][i>>3]=packed;
#ifdef MOBILENET_POINTWISE_THIRD
            if (wide && (i>>3)%3==2) third_weight[i&7][(i>>3)/3]=packed;
#endif
        }
    }
#if defined(MOBILENET_RGB_STEM) && !defined(OPT13_PACKED_STEM)
    if (dense_stem) {
        // Keep the external tap-padded format. Pack only the three real
        // channel coefficients of each tap into four consecutive words.
        for (unsigned group=0;group<2;++group) {
            ap_uint<216> coefficients[8]={};
#pragma HLS ARRAY_PARTITION variable=coefficients complete
            for (unsigned tap=0;tap<9;++tap) {
#pragma HLS PIPELINE II=1
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    const word64 source=regular[lane][9*group+tap];
                    coefficients[lane]>>=24;
                    coefficients[lane].range(215,192)=source.range(23,0);
                }
            }
            for (unsigned word=0;word<4;++word) {
#pragma HLS PIPELINE II=1
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    regular[lane][9*group+word]=coefficients[lane].range(63,0);
                    coefficients[lane]>>=64;
                }
            }
        }
    }
#endif
    for (unsigned i=0;i<16*oc_words;++i) {
#pragma HLS PIPELINE II=1
        word64 p=quant[i];
        if (!(i&1)) qparam[i>>4][(i>>1)&7]=p;
        else qshift[i>>4][(i>>1)&7]=p.range(5,0);
    }

    if (fused) {
        for (unsigned i=0;i<144;++i) {
#pragma HLS PIPELINE II=1
            const word64 p=quant[LINE_DW_QUANT_WORDS+i];
            if (!(i&1)) qparam[9+(i>>4)][(i>>1)&7]=p;
            else qshift[9+(i>>4)][(i>>1)&7]=p.range(5,0);
        }
    }
#ifdef MOBILENET_FUSE_LUT
    ap_uint<8> lookup[8][256];
#pragma HLS ARRAY_PARTITION variable=lookup complete dim=1
#pragma HLS RESOURCE variable=lookup core=RAM_1P_LUTRAM
#ifdef MOBILENET_ROM_LUT
#pragma HLS RESOURCE variable=lut_rom core=ROM_1P_BRAM
    if (lut_offset) {
        const unsigned start=(lut_offset-1)*256;
        for (unsigned code=0;code<256;++code) {
#pragma HLS PIPELINE II=1
            const uint8_t value=lut_rom[start+code];
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                lookup[lane][code]=value;
            }
        }
    }
#else
    if (lut_offset) {
        // Complete the AXI burst before expanding individual LUT bytes.
        word64 table_words[32];
        for (unsigned i=0;i<32;++i) {
#pragma HLS PIPELINE II=1
            table_words[i]=weights[lut_offset+i];
        }
        word64 table_word=0;
        for (unsigned code=0;code<256;++code) {
#pragma HLS PIPELINE II=1
            if ((code&7U)==0) table_word=table_words[code>>3];
            const ap_uint<8> value=table_word.range(7,0);
            table_word>>=8;
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                lookup[lane][code]=value;
            }
        }
    }
#endif
#else
    (void)lut_offset;
#endif

#ifdef MOBILENET_RGB_STEM
    const bool rgb_stem=(dilation & 0x200)!=0;
    const bool rgb_diagnostic=(dilation & 0x400)!=0;
    dilation &= ~0xe00U;
    word64 rgb_row[3][72];
#pragma HLS ARRAY_PARTITION variable=rgb_row complete dim=1
#pragma HLS RESOURCE variable=rgb_row core=RAM_1P_BRAM
#pragma HLS ARRAY_PARTITION variable=rgb_lut complete dim=1
#endif
#ifdef MOBILENET_DW_WRITER
    const bool dw_writer=(dilation & 0x1000)!=0;
    dilation &= ~0x1000U;
#endif
#ifdef MOBILENET_DW_PARITY
    const bool parity=bool(dilation & 0x100);
    dilation &= 0xff;
#endif
    unsigned first_bank=fused ? 2 : 0, phase=0, pw_row=0, dw_row=0, pw_bank=0;
    const unsigned even_rows=(oh+1)/2;
    for (unsigned step=0;step<(fused ? 120U : oh);++step) {
        const bool downstream=fused && phase==2;
        const bool depthwise=layer_dw || downstream;
        const bool pointwise=layer_pw && !downstream;
        const unsigned row=fused ? (downstream ? dw_row : pw_row) : step;
#ifdef MOBILENET_DW_PARITY
        const unsigned y=parity ? (row<even_rows ? 2*row : 2*(row-even_rows)+1) : row;
        if (parity && row==even_rows) first_bank=0;
#else
        const unsigned y=row;
#endif
        const unsigned kernel=downstream ? 3 : layer_kernel;
        const unsigned stride=downstream ? 2 : layer_stride;
        const unsigned padding=downstream ? 1 : layer_padding;
        const unsigned in_words=downstream ? 9 : ic_words;
        const unsigned row_size=iw*ic_words;
        const unsigned output_row_size=(downstream ? 72 : ow)*oc_words;
        const unsigned zp_in=downstream ? zp_out : layer_zp_in;
        const word64 padded=(uint64_t)zp_in*0x0101010101010101ULL;
        const int stride_words=stride*in_words, dilation_words=dilation*in_words;
        const int start_address=-(int)(padding*in_words);
        const bool dw_writer_row=dw_writer || downstream;
        if (!downstream)
        for (unsigned ky=0;ky<kernel;++ky) {
            const int iy=(int)(y*stride+ky*dilation)-(int)padding;
            if (iy<0 || iy>=(int)ih) continue;
            if (dilation==1 && y!=0 && ky+stride<kernel) continue;
#ifdef MOBILENET_DW_PARITY
            if (parity && row!=0 && row!=even_rows && ky+1<kernel) continue;
#endif
            unsigned bank=fused ? 0 : ky+first_bank;
            if (bank>=kernel) bank-=kernel;
#ifdef MOBILENET_RGB_STEM
            if (rgb_stem) {
                const unsigned packed_size=3*iw/8;
                rgb_load:
                for (unsigned pos=0;pos<packed_size;++pos) {
#pragma HLS PIPELINE II=1
                    rgb_row[pos%3][pos/3]=input[iy*packed_size+pos];
                }
                ap_uint<192> rgb_group=0;
                ap_uint<48> previous=padded.range(47,0);
                rgb_expand:
                for (unsigned pos=0;pos<iw;++pos) {
#pragma HLS PIPELINE II=1
                    if ((pos&7)==0) {
                        const unsigned group=pos>>3;
                        rgb_group.range(63,0)=rgb_row[0][group];
                        rgb_group.range(127,64)=rgb_row[1][group];
                        rgb_group.range(191,128)=rgb_row[2][group];
                    }
                    word64 pixel=padded;
                    pixel.range(7,0)=rgb_lut[0][(unsigned)rgb_group.range(7,0)];
                    pixel.range(15,8)=rgb_lut[1][(unsigned)rgb_group.range(15,8)];
                    pixel.range(23,16)=rgb_lut[2][(unsigned)rgb_group.range(23,16)];
                    if (pos&1) {
                        ap_uint<72> window;
                        window.range(47,0)=previous;
                        window.range(71,48)=pixel.range(23,0);
                        stem_windows[bank][pos>>1]=window;
                    }
                    previous.range(23,0)=previous.range(47,24);
                    previous.range(47,24)=pixel.range(23,0);
                    if (rgb_diagnostic) rgb_trace[iy*iw+pos]=pixel;
                    rgb_group >>= 24;
                }
            } else
#endif
            for (unsigned pos=0;pos<row_size;++pos) {
#pragma HLS PIPELINE II=1
                const word64 packed=input[iy*row_size+pos];
                rows[bank][pos]=packed;
#ifdef MOBILENET_POINTWISE_THIRD
                if (wide && pos%3==2) third_input[pos/3]=packed;
#endif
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
                valid[bank]=bank<kernel && iy>=0 && iy<(int)ih;
            }
            unsigned ob=0, kx=0, tap_offset=0, dst_offset=0;
            int first_x=-(int)padding, ix=first_x;
            int base_address=start_address, address=base_address;
            ap_int<22> sums[8]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
#ifdef MOBILENET_DW_PIPELINED_RQ
            ap_int<22> pending[8]={};
#pragma HLS ARRAY_PARTITION variable=pending complete
            unsigned pending_ob=0;
            bool pending_valid=false;
            const unsigned dot_count=output_row_size*kernel;
#endif

            // A beat visits one column of the spatial kernel. The five input
            // rows have separate banks, so all vertical products run together.
            depthwise_column:
#ifdef MOBILENET_DW_PIPELINED_RQ
            for (unsigned dot=0;dot<=dot_count;++dot) {
#else
            for (unsigned dot=0;dot<output_row_size*kernel;++dot) {
#endif
#pragma HLS PIPELINE II=1
#ifdef MOBILENET_DW_PIPELINED_RQ
                // Requantize a completed dot while the next one is accumulating.
                if (pending_valid) {
                    word64 packed=0;
                    for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                        uint8_t code=requant_lane(pending[lane],qparam[pending_ob+(downstream ? 9 : 0)][lane],
                                                  qshift[pending_ob+(downstream ? 9 : 0)][lane],
                                                  downstream ? (clip>>16)&255U : zp_out,
                                                  downstream ? (clip>>8)&255U : clip&255U);
                        if (dw_writer && lut_offset) code=lookup[lane][code];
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
#endif
                word64 a[5], logical_weight[5], w[5];
#pragma HLS ARRAY_PARTITION variable=a complete
#pragma HLS ARRAY_PARTITION variable=logical_weight complete
#pragma HLS ARRAY_PARTITION variable=w complete
                const bool inside=ix>=0 && ix<(int)iw;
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
#ifdef MOBILENET_DW_PIPELINED_RQ
                pending_valid=last;
                pending_ob=ob;
#elif defined(MOBILENET_SEPARATE_DW_RQ)
                ap_uint<176> packed=0;
#else
                word64 packed=0;
#endif
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    ap_int<17> product[5];
#pragma HLS ARRAY_PARTITION variable=product complete
                    for (unsigned bank=0;bank<5;++bank) {
#pragma HLS UNROLL
#ifdef MOBILENET_REGISTER_DW_PRODUCT
                        product[bank]=depthwise_mul(activation(a[bank],lane,zp_in),coefficient(w[bank],lane));
#else
                        product[bank]=activation(a[bank],lane,zp_in)*coefficient(w[bank],lane);
#endif
                    }
                    const ap_int<21> column=(product[0]+product[1])+(product[2]+product[3])+product[4];
                    const ap_int<22> sum=(kx==0 ? ap_int<22>(0) : sums[lane])+column;
                    sums[lane]=sum;
#ifdef MOBILENET_DW_PIPELINED_RQ
                    pending[lane]=sum;
#elif defined(MOBILENET_SEPARATE_DW_RQ)
                    packed.range(22*lane+21,22*lane)=sum;
#else
                    packed.range(8*lane+7,8*lane)=requant_lane(sum,qparam[ob][lane],
                                                              qshift[ob][lane],zp_out,clip);
#endif
                }
                if (last) {
#if !defined(MOBILENET_DW_PIPELINED_RQ)
#ifdef MOBILENET_SEPARATE_DW_RQ
                    depthwise_row[dst_offset++]=packed;
#else
                    output_row[dst_offset++]=packed;
#endif
#endif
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
#if defined(MOBILENET_SEPARATE_DW_RQ) && !defined(MOBILENET_DW_PIPELINED_RQ)
            // Preserve the accumulated integers before adding bias. This
            // boundary separates the DSP/add tree from the Q31 datapath.
            ob=0;
            depthwise_requant:
            for (unsigned pos=0;pos<output_row_size;++pos) {
#pragma HLS PIPELINE II=1
                ap_uint<176> sums=depthwise_row[pos];
                word64 packed=0;
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    ap_int<22> sum=sums.range(22*lane+21,22*lane);
                    packed.range(8*lane+7,8*lane)=requant_lane(sum,qparam[ob][lane],
                                                              qshift[ob][lane],zp_out,clip);
                }
#ifdef MOBILENET_DW_WRITER
                if (dw_writer_row) {
                    if (lut_offset) {
                        for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                            const unsigned code=packed.range(8*lane+7,8*lane);
                            packed.range(8*lane+7,8*lane)=lookup[lane][code];
                        }
                    }
                    if ((debug ? step : row)&1) odd.write(packed);
                    else even.write(packed);
                } else
#endif
                output_row[pos]=packed;
                if (++ob==oc_words) ob=0;
            }
#endif
        } else {
            unsigned stem_x=0;
            unsigned ob=0, ib=0, src_offset=0, dst_offset=0, weight_offset=0;
            ap_int<24> sums[8]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
            // Each 1x1 iteration consumes up to two adjacent input words.
            const bool paired_path=pointwise || dense_stem;
#ifdef MOBILENET_POINTWISE_THIRD
            const unsigned input_step=wide ? 3 : paired_path ? 2 : 1;
            const unsigned regular_steps=wide ? regular_words/3 :
                paired_path ? (dot_words+1)/2 : dot_words;
            unsigned third_pixel=0, third_src=0, third_w=0;
#else
            const unsigned input_step=paired_path ? 2 : 1;
            const unsigned regular_steps=paired_path ? (dot_words+1)/2 : dot_words;
#endif
#ifdef MOBILENET_REGISTER_POINTWISE
            const unsigned dot_count=output_row_size*regular_steps;
            ap_int<24> pending[8]={};
#pragma HLS ARRAY_PARTITION variable=pending complete
            unsigned pending_ob=0;
            bool pending_valid=false;
#endif
            pointwise_dot:
#ifdef MOBILENET_REGISTER_POINTWISE
            for (unsigned dot=0;dot<=dot_count;++dot) {
#else
            for (unsigned dot=0;dot<output_row_size*regular_steps;++dot) {
#endif
#pragma HLS PIPELINE II=1
#ifdef MOBILENET_REGISTER_POINTWISE
                // The completed dot goes through registers before adding bias.
                // Its publication does not extend the accumulator feedback path.
                if (pending_valid) {
                    word64 packed=0;
                    for (unsigned o=0;o<8;++o) {
#pragma HLS UNROLL
                        packed.range(8*o+7,8*o)=requant_lane(
                            pending[o],qparam[pending_ob][o],qshift[pending_ob][o],zp_out,clip&255U);
                    }
                    if (pointwise) {
#ifdef MOBILENET_FUSE_LUT
                        if (lut_offset) {
                            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                                const unsigned code=packed.range(8*lane+7,8*lane);
                                packed.range(8*lane+7,8*lane)=lookup[lane][code];
                            }
                        }
#endif
                        if (fused) line_rows[pw_bank][dst_offset++]=packed;
                        else if (y&1) odd.write(packed);
                        else even.write(packed);
                    } else {
                        output_row[dst_offset++]=packed;
                    }
                }
                if (dot==dot_count) continue;
#endif
                word64 a=padded, next_a=0;
                const bool paired=paired_path && ib+1<dot_words;
#ifdef MOBILENET_RGB_STEM
                if (dense_stem) {
                    const ap_uint<72> row0=stem_windows[0][stem_x];
                    const ap_uint<72> row1=stem_windows[1][stem_x];
                    const ap_uint<72> row2=stem_windows[2][stem_x];
                    ap_uint<72> top_padding;
                    top_padding.range(63,0)=padded;
                    top_padding.range(71,64)=zp_in;
                    const ap_uint<72> top=y==0 ? top_padding :
                        first_bank==0 ? row0 : first_bank==1 ? row1 : row2;
                    const ap_uint<72> middle=first_bank==0 ? row1 : first_bank==1 ? row2 : row0;
                    const ap_uint<72> bottom=first_bank==0 ? row2 : first_bank==1 ? row0 : row1;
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
#endif
                {
                    a=rows[0][src_offset+ib];
                    if (paired) next_a=rows[0][src_offset+ib+1];
                }
#ifdef MOBILENET_POINTWISE_THIRD
                const word64 final_a=wide ? third_input[third_src] : padded;
#endif
                const bool last=ib+input_step>=dot_words;
#ifdef MOBILENET_REGISTER_POINTWISE
                pending_valid=last;
                pending_ob=ob;
#else
                word64 packed=0;
#endif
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
#ifdef MOBILENET_POINTWISE_THIRD
                    const word64 final_b=wide ? third_weight[o][third_w] : word64(0);
                    ap_int<17> tail[8];
#pragma HLS ARRAY_PARTITION variable=tail complete
                    for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                        tail[lane]=point_mul(activation(final_a,lane,zp_in),coefficient(final_b,lane));
                    }
                    const ap_int<21> extra=(tail[0]+tail[1])+(tail[2]+tail[3])+
                        (tail[4]+tail[5])+(tail[6]+tail[7]);
                    const ap_int<22> sum=((ap_int<22>)lo+hi)+extra;
#else
                    const ap_int<22> sum=(ap_int<22>)lo+hi;
#endif
                    const ap_int<24> accum=(ib==0 ? ap_int<24>(0) : sums[o])+sum;
                    sums[o]=accum;
#ifdef MOBILENET_REGISTER_POINTWISE
                    pending[o]=accum;
#else
                    packed.range(8*o+7,8*o)=requant_lane(accum,qparam[ob][o],qshift[ob][o],zp_out,clip);
#endif
                }
                if (last) {
#ifndef MOBILENET_REGISTER_POINTWISE
                    if (pointwise) {
#ifdef MOBILENET_FUSE_LUT
                        if (lut_offset) {
                            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                                const unsigned code=packed.range(8*lane+7,8*lane);
                                packed.range(8*lane+7,8*lane)=lookup[lane][code];
                            }
                        }
#endif
                        if (fused) line_rows[pw_bank][dst_offset++]=packed;
                        else if (y&1) odd.write(packed);
                        else even.write(packed);
                    } else {
                        output_row[dst_offset++]=packed;
                    }
#endif
                    ib=0;
#ifdef MOBILENET_POINTWISE_THIRD
                    third_src=third_pixel;
                    ++third_w;
#endif
                    if (++ob==oc_words) {
                        ob=0;
                        weight_offset=0;
                        src_offset+=ic_words;
                        ++stem_x;
#ifdef MOBILENET_POINTWISE_THIRD
                        third_pixel+=regular_steps;
                        third_src=third_pixel;
                        third_w=0;
#endif
                    } else {
                        weight_offset+=regular_words;
                    }
                } else {
                    ib+=input_step;
#ifdef MOBILENET_POINTWISE_THIRD
                    ++third_src;
                    ++third_w;
#endif

                }
            }
        }
        if (!pointwise
#ifdef MOBILENET_DW_WRITER
            && !dw_writer_row
#endif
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
                first_bank+=2;
                if (first_bank>=3) first_bank-=3;
                phase=0;
            } else {
                if (debug) {
                    for (unsigned pos=0;pos<1296;++pos) {
#pragma HLS PIPELINE II=1
                        const word64 packed=line_rows[pw_bank][pos];
                        if (step&1) odd.write(packed);
                        else even.write(packed);
                    }
                }
                ++pw_row;
                if (++pw_bank==3) pw_bank=0;
                ++phase;
            }
            continue;
        }
#ifdef MOBILENET_DW_PARITY
        if (parity) {
            if (++first_bank==kernel) first_bank=0;
        } else
#endif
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
#ifdef MOBILENET_DW_WRITER
                            , unsigned dilation
#endif
#ifdef MOBILENET_POOL_WRITE
                            , unsigned channel_words, word64 *pool_sums
#endif
                            ) {
#pragma HLS INLINE off
#ifdef MOBILENET_DW_WRITER
    const bool dw_writer=(dilation & 0x1000)!=0;
    if (!pointwise && !dw_writer) return;
    const bool parity=dw_writer && (dilation & 0x100);
    const unsigned even_rows=(height+1)/2;
#else
    if (!pointwise) return;
#endif
#ifdef MOBILENET_POOL_WRITE
    if (dilation & 0x4000U) {
        ap_uint<22> sums[8][MAX_OUTPUT_WORDS];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1
#pragma HLS RESOURCE variable=sums core=RAM_2P_LUTRAM
        for (unsigned group=0;group<channel_words;++group) {
#pragma HLS PIPELINE II=1
            for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                sums[lane][group]=0;
            }
        }
        unsigned group=0;
        for (unsigned y=0;y<height;++y) {
            const unsigned destination=parity ? (y<even_rows ? 2*y : 2*(y-even_rows)+1) : y;
            const unsigned address=destination*row_words;
            pool_row_write:
            for (unsigned i=0;i<row_words;++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=sums inter false
                const word64 pixel=(y&1) ? odd.read() : even.read();
                output[address+i]=pixel;
                for (unsigned lane=0;lane<8;++lane) {
#pragma HLS UNROLL
                    sums[lane][group]+=(ap_uint<8>)pixel.range(8*lane+7,8*lane);
                }
                if (++group==channel_words) group=0;
            }
        }
        for (unsigned group=0;group<channel_words;++group) {
            for (unsigned pair=0;pair<4;++pair) {
#pragma HLS PIPELINE II=1
                word64 packed=0;
                packed.range(31,0)=sums[2*pair][group];
                packed.range(63,32)=sums[2*pair+1][group];
                pool_sums[4*group+pair]=packed;
            }
        }
        return;
    }
#endif
    const bool line_debug=(dilation & 0x10000U)!=0;
    unsigned pw_row=0, dw_row=0, phase=0;
    for (unsigned y=0;y<height;++y) {
        const bool debug_row=line_debug && phase!=2;
        const unsigned words=debug_row ? 1296 : row_words;
#ifdef MOBILENET_DW_WRITER
        const unsigned destination=parity ? (y<even_rows ? 2*y : 2*(y-even_rows)+1) : y;
        // Debug op 10 and op 11 share one AXI writer. The frozen arena
        // places the op 11 output immediately after the op 10 tensor.
        const unsigned address=line_debug ?
            (debug_row ? pw_row*1296 : 103680+dw_row*648) : destination*row_words;
#else
        const unsigned address=y*row_words;
#endif
        if (y&1) {
            odd_row_write:
            for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
                output[address+i]=odd.read();
            }
        } else {
            even_row_write:
            for (unsigned i=0;i<words;++i) {
#pragma HLS PIPELINE II=1
                output[address+i]=even.read();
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
#ifdef MOBILENET_RGB_STEM
                             , word64 *rgb_trace
#endif
#ifdef MOBILENET_POOL_WRITE
                             , word64 *pool_sums
#endif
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
#ifdef MOBILENET_POOL_WRITE
                 & ~0x4000U
#endif
                 ,depthwise,zp_in,zp_out,clip,lut_offset,stem,pointwise
#ifdef MOBILENET_RGB_STEM
                 ,rgb_trace
#endif
                 );
    const bool fused=(dilation & 0x8000U)!=0;
    write_pointwise(overlap,even,odd,fused ? ((dilation & 0x10000U) ? 120 : 40) : oh,(fused ? 72 : ow)*oc_words,pointwise
#ifdef MOBILENET_DW_WRITER
                    ,fused ? (0x1001U | (dilation & 0x10000U)) : dilation
#endif
#ifdef MOBILENET_POOL_WRITE
                    ,oc_words,pool_sums
#endif
                    );
}

void fastconv(const word64 *input, const word64 *weights, const word64 *quant, word64 *output,
              unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
              unsigned oc_words, unsigned kernel, unsigned stride, unsigned padding, unsigned dilation,
              unsigned depthwise, unsigned zp_in, unsigned zp_out, unsigned clip,
              unsigned lut_offset, word64 *overlap
#ifdef MOBILENET_RGB_STEM
              , word64 *rgb_trace
#endif
#ifdef MOBILENET_POOL_WRITE
              , word64 *pool_sums
#endif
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
#ifdef MOBILENET_POOL_WRITE
#pragma HLS INTERFACE m_axi port=pool_sums offset=slave bundle=gmemout depth=144
#pragma HLS INTERFACE s_axilite port=pool_sums bundle=control
#endif
#ifdef MOBILENET_RGB_STEM
#pragma HLS INTERFACE m_axi port=rgb_trace offset=slave bundle=gmem depth=200000
#pragma HLS INTERFACE s_axilite port=rgb_trace bundle=control
#endif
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
    const unsigned line_flags=dilation & 0x18000U;
    unsigned configured_dilation=dilation & ~0x18000U;
#ifdef MOBILENET_POOL_WRITE
    const bool pool=(dilation & 0x4000U)!=0;
    configured_dilation &= ~0x4000U;
#endif
#ifdef MOBILENET_RGB_STEM
    const unsigned rgb_flags=dilation & 0xe00;
    configured_dilation &= ~0xe00U;
#endif
#ifdef MOBILENET_DW_WRITER
    const bool dw_writer=depthwise && (dilation & 0x1000);
    configured_dilation &= ~0x1000U;
#endif
#ifdef MOBILENET_POINTWISE_THIRD
    const bool wide=(dilation & 0x2000U)!=0;
    configured_dilation &= ~0x2000U;
#endif
#ifdef MOBILENET_DW_PARITY
    const bool reuse_rows=(dilation & 0x100) != 0;
    configured_dilation &= 0xff;
#endif
    const bool stem=kernel==3 && stride==2 && padding==1 && configured_dilation==1 && ic_words==1;
#ifdef MOBILENET_RGB_STEM
    if (stem) {
        if ((rgb_flags&0xa00U)!=0xa00U || ih!=320 || iw!=576 ||
            oh!=160 || ow!=288 || oc_words!=2) return;
    } else if (rgb_flags) return;
#endif
    const bool pointwise=kernel==1 && stride==1 && padding==0 && configured_dilation==1;
    if (line_flags && (!(line_flags & 0x8000U) || !pointwise || depthwise ||
        ih!=80 || iw!=144 || ic_words!=2 || oh!=80 || ow!=144 || oc_words!=9 ||
        zp_in>255 || zp_out>255 || lut_offset || (dilation & 0x7f00U))) return;
    const unsigned row_size=iw*ic_words, output_row_size=ow*oc_words;
    if (!ih || !oh || !iw || !ow || !ic_words || !oc_words ||
        row_size>ROW_WORDS || output_row_size>ROW_WORDS || oc_words>MAX_OUTPUT_WORDS ||
        stride<1 || stride>2 || padding>4 || configured_dilation<1 || configured_dilation>2 || depthwise>1 ||
        (depthwise && ((kernel!=3 && kernel!=5) || ic_words!=oc_words)) ||
        (!depthwise && (!stem && !pointwise))) return;
    #ifdef OPT13_PACKED_STEM
    const unsigned regular_words=stem ? 4 : ic_words;
#else
    const unsigned regular_words=stem ? 9 : ic_words;
#endif
    if (!depthwise && regular_words*oc_words>WEIGHT_WORDS_PER_LANE) return;
#ifdef MOBILENET_POOL_WRITE
    if (pool && ((!pointwise && !dw_writer) || oc_words<4 || oh*ow>11520)) return;
    if (pool) configured_dilation |= 0x4000U;
#endif
#ifdef MOBILENET_POINTWISE_THIRD
    if (wide && (!pointwise || depthwise || ic_words%3 || row_size>1296 || ic_words*oc_words>576)) return;
    if (wide) configured_dilation |= 0x2000U;
#endif

#ifdef MOBILENET_ROM_LUT
    if (lut_offset>PL_LUT_COUNT) return;
#endif
#ifdef MOBILENET_DW_PARITY
    if (reuse_rows && depthwise && kernel==5 && stride==1 && configured_dilation==2) configured_dilation |= 0x100;
#endif
#ifdef MOBILENET_RGB_STEM
    configured_dilation |= rgb_flags;
#endif
#ifdef MOBILENET_DW_WRITER
    if (dw_writer) configured_dilation |= 0x1000U;
#endif
    conv_with_writer(input,weights,quant,output,overlap,ih,iw,ic_words,oh,ow,oc_words,
                     kernel,stride,padding,configured_dilation | line_flags,depthwise,zp_in,zp_out,clip,lut_offset,stem,pointwise
#ifdef MOBILENET_RGB_STEM
                     ,rgb_trace
#endif
#ifdef MOBILENET_POOL_WRITE
                     ,pool_sums
#endif
                     );
}
