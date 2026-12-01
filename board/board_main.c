#include "inference.h"
#include "program.h"
#include "runtime_options.h"
#if MOBILENET_ROM_LUT
#include "lut_catalog.h"
#endif
#include "xmaskpost_hw.h"
#include "xchannelgate_hw.h"
#include "xspatialops_hw.h"
#include "xaxidma.h"
#include "xfastconv_hw.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xtime_l.h"
#include <string.h>
#include "../fpga/hls/line_layout.h"
#ifdef MOBILENET_POOL_ONE
#include "fixed.h"
#endif

#define CTRL 0x17000000U
#define WEIGHTS 0x08000000U
#define INPUTS 0x09000000U
#define LOGITS 0x11000000U
#define MASKS 0x13000000U
#define MAGIC 0x4D563334U
#define TRACE 0x15000000U
#define STRESS 0x16000000U
#define IMG_BYTES (IMG_H*IMG_W*3)
#define MASK_BYTES (IMG_H*IMG_W)
#define LOGIT_BYTES (LOGIT_H*LOGIT_W*LOGIT_C)
#define LIMIT 100U

static XAxiDma dma;
static uint8_t staging[IMG_BYTES] __attribute__((aligned(64)));
static unsigned trace_bytes;
#ifdef OPT13_POOL_DIAG
static unsigned pool_diag_frame=LIMIT;
static unsigned pool_diag_bytes;
#endif
static uint32_t crc_table[256];
static XTime layer_time,cache_time,conv_kind_ticks[3];
static int line_debug, line_fused;
static unsigned line_us[2], line_reads[2], line_writes[2], line_cycles[2];
#ifdef MOBILENET_PROFILE_ALL_CONV
static unsigned conv_us[OP_COUNT];
#endif
#ifdef MOBILENET_PROFILE_POOL_WRITER
static unsigned pool_writer_stalls;
static unsigned pool_writer_us;
#endif
#ifdef MOBILENET_PROFILE_DW
static struct { unsigned op, elapsed, beats; } dw_profile[3];
static unsigned dw_count;
static int dw_collect;
#ifdef MOBILENET_PROFILE_DW_PHASES
static struct { unsigned op, beats, elapsed, counter[6]; } dw_phases[OP_COUNT];
static unsigned dw_phase_count;
#endif
#endif
#ifdef MOBILENET_PROFILE_POINTWISE
static XTime pointwise_ticks[OP_COUNT];
static unsigned pointwise_count;
#endif
#ifdef MOBILENET_PROFILE_POINTWISE104
static XTime classifier_ticks;
#endif
#ifdef MOBILENET_PROFILE_CONV_PHASES
static uint32_t phase_data[2][10];
#endif
static volatile uint32_t *const config=(volatile uint32_t *)CTRL;

static XTime ticks(void) {
    XTime now;
    XTime_GetTime(&now);
    return now;
}
static uint32_t us(XTime delta) {
    return (uint32_t)(delta*1000000ULL/COUNTS_PER_SECOND);
}
enum { PADDED_BYTES=LOGIT_H*LOGIT_W*8 };
static uint8_t padded_output[2][PADDED_BYTES] __attribute__((aligned(64)));
typedef struct {
    unsigned sequence,input;
    uint8_t *logits,*mask,*padded;
    XTime start,mask_start,mask_done,overlap_start;
    uint32_t conv_us,cache_us,output_us,wait_us,mask_cache_us;
    uint32_t stages[KIND_COUNT];
} Frame;

typedef struct {
    uint32_t sequence,input,latency_us,interval_us,overlap_us,conv_us,cache_us,
             output_us,wait_us,mask_elapsed_us,mask_cache_us;
} Timing;
_Static_assert(sizeof(Timing)==11*sizeof(uint32_t),"telemetry layout");
_Static_assert(PADDED_BYTES%64==0 && MASK_BYTES%64==0,"cache line slots");
static Frame *pending_mask;
static Frame *deferred_mask;
static int mask_start(Frame *frame);

static void poll_mask(void) {
    if (Xil_In32(XPAR_MASKPOST_0_S_AXI_CONTROL_BASEADDR)&2) {
        pending_mask->mask_done=ticks();
        pending_mask=NULL;
    }
}

#ifdef OPT13_STAGE_DIAG
void opt13_stage_diag(unsigned op,const uint8_t *data,unsigned size,int on_pl) {
    if (pool_diag_frame!=2) return;
    enum { SAMPLES=32 };
    uint32_t *header=(uint32_t *)(TRACE+pool_diag_bytes);
    const unsigned words=size/8;
    const unsigned samples=words<SAMPLES ? words : SAMPLES;
#ifdef OPT13_STEM_DIAG
    if (op==2) {
        header[0]=pool_diag_frame;
        header[1]=op;
        header[2]=0x80000000U | size;
        Xil_DCacheInvalidateRange((INTPTR)data,size);
        memcpy(header+3,data,size);
        pool_diag_bytes+=sizeof(uint32_t)*3+size;
        return;
    }
#endif
    header[0]=pool_diag_frame;
    header[1]=op;
    header[2]=0x80000000U | (samples*8);
    uint8_t *payload=(uint8_t *)(header+3);
    for (unsigned i=0;i<samples;++i) {
        const unsigned offset=8*(samples==1 ? 0 : i*(words-1)/(samples-1));
        if (on_pl) Xil_DCacheInvalidateRange((INTPTR)(data+offset),8);
        memcpy(payload+i*8,data+offset,8);
    }
    pool_diag_bytes+=sizeof(uint32_t)*3+samples*8;
}
#endif

static void init_crc(void) {
    for (unsigned i=0;i<256;++i) {
        uint32_t crc=i;
        for (unsigned b=0;b<8;++b) crc=(crc>>1)^(0xEDB88320U & -(crc&1U));
        crc_table[i]=crc;
    }
}
static uint32_t crc32(const uint8_t *bytes,unsigned size) {
    uint32_t crc=~0U;
    for (unsigned i=0;i<size;++i) crc=(crc>>8)^crc_table[(crc^bytes[i])&255U];
    return ~crc;
}
static void reg(unsigned offset,uint32_t value) {
    Xil_Out32(XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR+offset,value);
}
#ifdef MOBILENET_RGB_STEM
static uint8_t *stem_trace;

void fpga_stem_trace(uint8_t *addr) {
    stem_trace=addr;
}
#endif

#ifdef MOBILENET_POOL_ONE
#ifndef MOBILENET_POOL_TAP
static uint32_t pool_sums[288] __attribute__((aligned(64)));
#endif
static const Op *pool_owner;
static unsigned pool_count, pool_bytes;
#ifdef MOBILENET_POOL_CHECK
static unsigned pool_frame;
static uint8_t pool_comparison[320] __attribute__((aligned(64)));
#endif

static const Op *pool_input(const Op *output, unsigned lut_offset) {
#ifdef MOBILENET_POOL_ALL
    static const unsigned producers[]={3,19,29,40,51,61,72,82,93,102};
    for (unsigned i=0;i<sizeof(producers)/sizeof(producers[0]);++i) {
        const unsigned op=producers[i];
        if (output->data==ops[op].data && (lut_offset!=0)==(op!=3))
            return output+(lut_offset!=0);
    }
    return NULL;
#else
    return lut_offset && output->data==ops[72].data ? output+1 : NULL;
#endif
}

int fpga_finish_pool(const Op *input, const Op *output,
#ifdef MOBILENET_POOL_CHECK
                     const uint8_t *src,
#endif
                     uint8_t *dst) {
    if (pool_owner!=input) return 0;
    pool_owner=NULL;
    const int32_t center=(int32_t)(input->h*input->w*input->zero);
    const unsigned channels=pad8(input->c);
#ifdef MOBILENET_POOL_TAP
    const unsigned base=XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR;
    if (!(Xil_In32(base+0xc0)&0x80000000U)) return -1;
    for (unsigned k=0;k<channels;++k)
        dst[k]=requant_u8((int32_t)Xil_In32(base+0xc4)-center,output->mult,output->shift,output->zero,0);
#else
    handoff_cache((const uint8_t *)pool_sums,channels*sizeof(pool_sums[0]),0);
    for (unsigned k=0;k<channels;++k)
        dst[k]=requant_u8((int32_t)pool_sums[k]-center,output->mult,output->shift,output->zero,0);
#endif
#ifdef MOBILENET_POOL_CHECK
    if (fpga_gate(input,NULL,output,src,NULL,pool_comparison)) return -1;
    handoff_cache(pool_comparison,channels,0);
    for (unsigned k=0;k<channels;++k) {
        if (dst[k]!=pool_comparison[k]) {
            xil_printf("POOL_DIFF,%d,%d,%d,%d,%d\r\n",
                       pool_frame,output->mult,k,dst[k],pool_comparison[k]);
            return -1;
        }
    }
#endif
#ifdef OPT13_POOL_DIAG
    if (pool_diag_frame < 8) {
        uint32_t *header=(uint32_t *)(TRACE+pool_diag_bytes);
        header[0]=pool_diag_frame;
        unsigned id=0;
        while (id<OP_COUNT && (ops[id].kind!=POOL || ops[id].a!=output->a)) ++id;
        header[1]=id;
        header[2]=channels;
        memcpy(header+3,dst,channels);
        pool_diag_bytes+=sizeof(uint32_t)*3+channels;
    }
#endif
    if (config[1]==0) {
        ++pool_count;
        pool_bytes+=input->h*input->w*channels;
    }
    return 1;
}
#endif

#ifdef OPT13_PACKED_STEM
enum { STEM_PACKED_BYTES=2*4*8*8 };
static uint8_t stem_weights[STEM_PACKED_BYTES+256] __attribute__((aligned(64)));

static void prepare_stem_weights(void) {
    const uint8_t *source=(const uint8_t *)(WEIGHTS+ops[1].data);
    for (unsigned group=0;group<2;++group)
        for (unsigned lane=0;lane<8;++lane)
            for (unsigned channel=0;channel<27;++channel)
                stem_weights[((4*group+channel/8)*8+lane)*8+channel%8]=
                    source[(9*group+channel/3)*64+lane*8+channel%3];
    memcpy(stem_weights+STEM_PACKED_BYTES,(const void *)(WEIGHTS+ops[2].data),256);
    Xil_DCacheFlushRange((INTPTR)stem_weights,sizeof(stem_weights));
}
#endif

static int fpga_conv(const Op *in,const Op *out,const uint8_t *src,uint8_t *dst,
                     const uint8_t *weights,const uint8_t *quant,unsigned lut_offset) {
    const int first=out->data==ops[10].data, second=out->data==ops[11].data;
    const int fused=first && line_fused;
    if (second && line_fused) return 0;
    const unsigned slot=second ? 1 : 0;
#ifndef MOBILENET_HANDOFF
    unsigned src_bytes=tensor_bytes(in);
    unsigned dst_bytes=tensor_bytes(out);
    XTime cache_start=ticks();
    Xil_DCacheFlushRange((INTPTR)src,src_bytes);
    Xil_DCacheFlushRange((INTPTR)dst,dst_bytes);
    cache_time+=ticks()-cache_start;
#endif
    const unsigned base=XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR;
    if (!(Xil_In32(base)&4)) return 1;
    reg(XFASTCONV_CONTROL_ADDR_INPUT_V_DATA,(uintptr_t)src);
    reg(XFASTCONV_CONTROL_ADDR_OUTPUT_V_DATA,(uintptr_t)dst);
    if (out->kernel==1
#ifdef MOBILENET_DW_WRITER
        || out->depthwise
#endif
        )
        reg(XFASTCONV_CONTROL_ADDR_OVERLAP_V_DATA,(uintptr_t)(fused && !line_debug ?
            dst+(ops[11].offset-ops[10].offset) : dst));
#ifdef OPT13_PACKED_STEM
    reg(XFASTCONV_CONTROL_ADDR_WEIGHTS_V_DATA,(uintptr_t)(in->kind==INPUT ? stem_weights : weights));
#else
    reg(XFASTCONV_CONTROL_ADDR_WEIGHTS_V_DATA,(uintptr_t)weights);
#endif
    reg(XFASTCONV_CONTROL_ADDR_QUANT_V_DATA,(uintptr_t)quant);
    reg(XFASTCONV_CONTROL_ADDR_IH_DATA,in->h);
    reg(XFASTCONV_CONTROL_ADDR_IW_DATA,in->w);
    reg(XFASTCONV_CONTROL_ADDR_IC_WORDS_DATA,pad8(in->c)/8);
    reg(XFASTCONV_CONTROL_ADDR_OH_DATA,out->h);
    reg(XFASTCONV_CONTROL_ADDR_OW_DATA,out->w);
    reg(XFASTCONV_CONTROL_ADDR_OC_WORDS_DATA,pad8(out->c)/8);
    reg(XFASTCONV_CONTROL_ADDR_KERNEL_DATA,out->kernel);
    reg(XFASTCONV_CONTROL_ADDR_STRIDE_DATA,out->stride);
    reg(XFASTCONV_CONTROL_ADDR_PADDING_DATA,out->padding);
    unsigned dilation=out->dilation;
    if (fused) dilation|=0x8000U | (line_debug ? 0x10000U : 0);
#ifdef MOBILENET_PROFILE_POOL_WRITER
    const int sample_pool_writer=config[1]==0 && out->data==ops[72].data && lut_offset;
    const unsigned writer_start=sample_pool_writer ? Xil_In32(base+0xd8) : 0;
#endif
#ifdef MOBILENET_POOL_ONE
    const Op *pooled=pool_input(out,lut_offset);
    if (pooled) {
#ifdef MOBILENET_POOL_TAP
        const unsigned groups=pad8(out->c)/8;
        reg(0xc0,((out->h*out->w*groups)<<6)|groups);
#else
        dilation|=0x4000U;
        reg(XFASTCONV_CONTROL_ADDR_POOL_SUMS_V_DATA,(uintptr_t)pool_sums);
#endif
        pool_owner=pooled;
    }
#endif
#ifdef MOBILENET_POINTWISE_THIRD
    if (out->kernel==1 && in->h==20 && in->w==36 && in->c==288 && out->c==128)
        dilation|=0x2000U;
#endif
#ifdef MOBILENET_DW_WRITER
    if (out->depthwise) dilation|=0x1000U;
#endif
#ifdef MOBILENET_RGB_STEM
    if (in->kind==INPUT) {
        dilation|=0x200U;
        if (stem_trace) dilation|=0x400U;
#ifdef MOBILENET_RGB_PAIR
        dilation|=0x800U;
#endif
        reg(XFASTCONV_CONTROL_ADDR_RGB_TRACE_V_DATA,(uintptr_t)stem_trace);
    }
#endif
#ifdef MOBILENET_PROFILE_DW
    const int profile_dw=out->depthwise && out->kernel==5 && out->stride==1 && out->dilation==2;
    unsigned read_start=0;
#ifdef MOBILENET_PROFILE_DW_PHASES
    unsigned phase_start[6];
    if (out->depthwise && dw_collect) {
        read_start=Xil_In32(base+0xd4);
        for (unsigned j=0;j<6;++j) phase_start[j]=Xil_In32(base+0xd8+4*j);
    }
#endif
    if (profile_dw && dw_collect) {
        if (Xil_In32(base+0xd0)!=0x44575244U || dw_count>=3) return 4;
        read_start=Xil_In32(base+0xd4);
    }
#ifdef MOBILENET_REUSE_DW_ROWS
    if (profile_dw) dilation|=0x100U;
#endif
#endif
    reg(XFASTCONV_CONTROL_ADDR_DILATION_DATA,dilation);
    reg(XFASTCONV_CONTROL_ADDR_DEPTHWISE_DATA,out->depthwise);
    reg(XFASTCONV_CONTROL_ADDR_ZP_IN_DATA,in->zero);
    reg(XFASTCONV_CONTROL_ADDR_ZP_OUT_DATA,out->zero);
    reg(XFASTCONV_CONTROL_ADDR_CLIP_DATA,out->clip | (fused ?
        ((unsigned)ops[11].clip<<8) | ((unsigned)ops[11].zero<<16) : 0));
#if MOBILENET_ROM_LUT
    unsigned selector=0;
    if (lut_offset) {
        uint32_t offset=(uintptr_t)weights-WEIGHTS+8*lut_offset;
        for (unsigned i=0;i<PL_LUT_COUNT;++i) {
            if (pl_lut_offsets[i]==offset) {
                selector=i+1;
                break;
            }
        }
        if (!selector) {
            xil_printf("LUT_CATALOG_MISS,%x\r\n",offset);
            return 3;
        }
    }
    reg(XFASTCONV_CONTROL_ADDR_LUT_OFFSET_DATA,selector);
#elif defined(MOBILENET_FUSE_LUT)
#ifdef OPT13_PACKED_STEM
    if (in->kind==INPUT && lut_offset) lut_offset=STEM_PACKED_BYTES/8;
#endif
    reg(XFASTCONV_CONTROL_ADDR_LUT_OFFSET_DATA,lut_offset);
#else
    (void)lut_offset;
#endif
    unsigned reads=0, writes=0, cycles=0;
    if (first || second) {
        reads=Xil_In32(base+0xd4);
        writes=Xil_In32(base+0xe0)+Xil_In32(base+0xe4);
        cycles=Xil_In32(base+0xdc);
    }
    XTime start=ticks();
    reg(XFASTCONV_CONTROL_ADDR_AP_CTRL,1);
    unsigned mask_poll=0;
    while (!(Xil_In32(base)&2)) {
        if (pending_mask && !(mask_poll++ & 31U)) poll_mask();
        if (ticks()-start>COUNTS_PER_SECOND*5ULL) {
            xil_printf("CONV_TIMEOUT,%x,%d\r\n",Xil_In32(base),lut_offset);
            return 2;
        }
    }
    XTime elapsed=ticks()-start;
    if (first || second) {
        line_us[slot]=us(elapsed);
        line_reads[slot]=(Xil_In32(base+0xd4)-reads)&0xffffffU;
        line_writes[slot]=(Xil_In32(base+0xe0)+Xil_In32(base+0xe4)-writes)&0xffffffU;
        line_cycles[slot]=(Xil_In32(base+0xdc)-cycles)&0xffffffU;
    }
#ifdef MOBILENET_PROFILE_ALL_CONV
    if (dw_collect) {
        unsigned op=0;
        while (op<OP_COUNT && (ops[op].kind!=CONV || ops[op].data!=out->data)) ++op;
        if (op==OP_COUNT) return 4;
        conv_us[op]=us(elapsed);
    }
#endif
#ifdef MOBILENET_PROFILE_POOL_WRITER
    if (sample_pool_writer) {
        pool_writer_stalls=(Xil_In32(base+0xd8)-writer_start)&0xffffffU;
        pool_writer_us=us(elapsed);
    }
#endif
    layer_time+=elapsed;
#ifdef MOBILENET_PROFILE_DW
    if (dw_collect && out->depthwise) {
        unsigned op=0;
        while (op<OP_COUNT && (ops[op].kind!=CONV || ops[op].data!=out->data)) ++op;
        if (op==OP_COUNT) return 4;
        if (profile_dw) {
            dw_profile[dw_count].op=op;
            dw_profile[dw_count].elapsed=us(elapsed);
            dw_profile[dw_count].beats=(Xil_In32(base+0xd4)-read_start)&0xffffffU;
            ++dw_count;
        }
#ifdef MOBILENET_PROFILE_DW_PHASES
        dw_phases[dw_phase_count].op=op;
        dw_phases[dw_phase_count].elapsed=us(elapsed);
        dw_phases[dw_phase_count].beats=(Xil_In32(base+0xd4)-read_start)&0xffffffU;
        for (unsigned j=0;j<6;++j)
            dw_phases[dw_phase_count].counter[j]=(Xil_In32(base+0xd8+4*j)-phase_start[j])&0xffffffU;
        ++dw_phase_count;
#endif
    }
#endif
#ifdef MOBILENET_PROFILE_CONV_PHASES
    if (out->data==ops[10].data || out->data==ops[104].data) {
        unsigned slot=out->data==ops[10].data ? 0 : 1;
        if (Xil_In32(base+0xd0)!=0x50485732U) return 4;
        for (unsigned field=0;field<9;++field)
            phase_data[slot][field]=Xil_In32(base+0xd4+4*field);
        phase_data[slot][9]=us(elapsed);
    }
#endif
#ifdef MOBILENET_PROFILE_POINTWISE
    if (out->kernel==1 && !out->depthwise) pointwise_ticks[pointwise_count++]=elapsed;
#endif
#ifdef MOBILENET_PROFILE_POINTWISE104
    if (out->data==ops[104].data) classifier_ticks=elapsed;
#endif
    conv_kind_ticks[out->depthwise ? 2 : out->kernel==1 ? 0 : 1]+=elapsed;
#ifndef MOBILENET_HANDOFF
    cache_start=ticks();
    Xil_DCacheInvalidateRange((INTPTR)dst,dst_bytes);
    cache_time+=ticks()-cache_start;
#endif
    if (deferred_mask && in->kind==INPUT) {
        Frame *previous=deferred_mask;
        deferred_mask=NULL;
        if (mask_start(previous)) return 5;
        previous->overlap_start=previous->mask_start;
    }
    return 0;
}

void handoff_cache(const uint8_t *addr,unsigned bytes,int publish) {
    const XTime t=ticks();
    // Arena allocations begin and end on 64-byte boundaries.
    const unsigned aligned=(bytes+63U)&~63U;
    if (publish) Xil_DCacheFlushRange((INTPTR)addr,aligned);
    else Xil_DCacheInvalidateRange((INTPTR)addr,aligned);
    cache_time+=ticks()-t;
}

int fpga_gate(const Op *a,const Op *b,const Op *out,const uint8_t *src,
              const uint8_t *gates,uint8_t *dst) {
#ifndef MOBILENET_HANDOFF
    handoff_cache(src,tensor_bytes(a),1);
    if (b) handoff_cache(gates,tensor_bytes(b),1);
    handoff_cache(dst,tensor_bytes(out),1);
#endif
    const unsigned base=XPAR_CHANNELGATE_0_S_AXI_CONTROL_BASEADDR;
    if (!(Xil_In32(base)&4)) return 1;
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_INPUT_V_DATA,(uintptr_t)src);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_GATES_V_DATA,(uintptr_t)gates);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_OUTPUT_V_DATA,(uintptr_t)dst);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_PIXELS_DATA,a->h*a->w);
#ifdef MOBILENET_GATE64
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_WORDS_DATA,pad8(a->c)/8);
#elif defined(MOBILENET_GATE32)
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_WORDS_DATA,pad8(a->c)/4);
#else
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_WORDS_DATA,pad8(a->c)/2);
#endif
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_POOL_DATA,b==NULL);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_ZA_DATA,a->zero);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_ZB_DATA,b ? b->zero : 0);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_ZO_DATA,out->zero);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_MUL_DATA,out->mult);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_SHIFT_DATA,out->shift);
    const XTime t=ticks();
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_AP_CTRL,1);
    while (!(Xil_In32(base)&2))
        if (ticks()-t>COUNTS_PER_SECOND) return 2;
#ifndef MOBILENET_HANDOFF
    handoff_cache(dst,tensor_bytes(out),0);
#endif
    return 0;
}

int fpga_spatial(const Op *a,const Op *b,const Op *out,const uint8_t *src,
                 const uint8_t *other,uint8_t *dst) {
    const unsigned base=XPAR_SPATIALOPS_0_S_AXI_CONTROL_BASEADDR;
    if (!(Xil_In32(base)&4)) return 1;
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_A_V_DATA,(uintptr_t)src);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_B_V_DATA,(uintptr_t)other);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_OUT_V_DATA,(uintptr_t)dst);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_RESIZE_DATA,b==NULL);
#ifdef MOBILENET_SPATIAL64
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_COUNT_DATA,tensor_bytes(out)/8);
#else
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_COUNT_DATA,tensor_bytes(out)/2);
#endif
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_ZA_DATA,a->zero);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_ZB_DATA,b ? b->zero : 0);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_ZO_DATA,out->zero);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_MA_DATA,out->mult);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_MB_DATA,out->mult_b);
    const XTime start=ticks();
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_AP_CTRL,1);
    while (!(Xil_In32(base)&2))
        if (ticks()-start>COUNTS_PER_SECOND) return 2;
    return 0;
}

static int mask_start(Frame *frame) {
    const unsigned base=XPAR_MASKPOST_0_S_AXI_CONTROL_BASEADDR;
    if (pending_mask || !(Xil_In32(base)&4)) return 1;
    XTime setup=ticks();
    Xil_DCacheFlushRange((INTPTR)frame->mask,MASK_BYTES);
    frame->mask_cache_us=us(ticks()-setup);
    Xil_Out32(base+XMASKPOST_CONTROL_ADDR_LOGITS_V_DATA,(uintptr_t)frame->padded);
    Xil_Out32(base+XMASKPOST_CONTROL_ADDR_MASK_V_DATA,(uintptr_t)frame->mask);
    frame->mask_start=ticks();
    pending_mask=frame;
    Xil_Out32(base+XMASKPOST_CONTROL_ADDR_AP_CTRL,1);
    return 0;
}

static int mask_finish(Frame *frame) {
    const XTime wait=ticks();
    while (!frame->mask_done) {
        poll_mask();
        if (ticks()-frame->mask_start>COUNTS_PER_SECOND) return 1;
    }
    frame->wait_us=us(ticks()-wait);
    return 0;
}

static int dma_copy(const uint8_t *src,uint8_t *dst,unsigned bytes) {
    if (((uintptr_t)src|(uintptr_t)dst|bytes)&7U) return 1;
    Xil_DCacheFlushRange((INTPTR)src,bytes);
    Xil_DCacheFlushRange((INTPTR)dst,bytes);
    if (XAxiDma_SimpleTransfer(&dma,(UINTPTR)dst,bytes,XAXIDMA_DEVICE_TO_DMA)
        || XAxiDma_SimpleTransfer(&dma,(UINTPTR)src,bytes,XAXIDMA_DMA_TO_DEVICE)) return 2;
    XTime start=ticks();
    while (XAxiDma_Busy(&dma,XAXIDMA_DMA_TO_DEVICE) || XAxiDma_Busy(&dma,XAXIDMA_DEVICE_TO_DMA)) {
        u32 tx=XAxiDma_ReadReg(dma.RegBase,XAXIDMA_TX_OFFSET+XAXIDMA_SR_OFFSET);
        u32 rx=XAxiDma_ReadReg(dma.RegBase,XAXIDMA_RX_OFFSET+XAXIDMA_SR_OFFSET);
        if (((tx|rx)&XAXIDMA_ERR_ALL_MASK) || ticks()-start>COUNTS_PER_SECOND*2ULL) return 3;
    }
    Xil_DCacheInvalidateRange((INTPTR)dst,bytes);
    return 0;
}
static void capture(unsigned op, const uint8_t *data, unsigned bytes) {
    uint8_t *dest=(uint8_t *)(TRACE+trace_bytes);
    memcpy(dest,data,bytes);
    trace_bytes+=bytes;
    xil_printf("OP,%d,%d,%x\r\n",op,bytes,crc32(data,bytes));
}

static int compute_frame(Frame *job,unsigned sequence,unsigned input,unsigned result,
                         int profile,Trace trace) {
    memset(job,0,sizeof(*job));
    job->start=ticks();
    job->sequence=sequence;
    job->input=input;
    job->logits=(uint8_t *)(LOGITS+result*LOGIT_BYTES);
    job->mask=(uint8_t *)(MASKS+result*MASK_BYTES);
    job->padded=padded_output[sequence%2];
    const uint8_t *rgb=(const uint8_t *)(INPUTS+input*IMG_BYTES);
#ifdef OPT13_POOL_DIAG
    pool_diag_frame=config[1]==1 && job->logits!=(uint8_t *)(LOGITS+LIMIT*LOGIT_BYTES) ? sequence : LIMIT;
#endif
    if (pending_mask) {
        poll_mask();
        if (pending_mask) pending_mask->overlap_start=job->start;
    }
    layer_time=cache_time=0;
#ifdef MOBILENET_POOL_ONE
    pool_count=pool_bytes=0;
    pool_owner=NULL;
#endif
#ifdef MOBILENET_POOL_CHECK
    pool_frame=job->input;
#endif
#ifdef MOBILENET_PROFILE_DW
    dw_count=0;
    dw_collect=profile && !trace && config[1]==0;
#ifdef MOBILENET_PROFILE_DW_PHASES
    dw_phase_count=0;
#endif
#endif
#ifdef MOBILENET_PROFILE_POINTWISE
    pointwise_count=0;
#endif
    memset(conv_kind_ticks,0,sizeof(conv_kind_ticks));
    line_debug=trace!=NULL;
    int err=inference(rgb,(const uint8_t *)WEIGHTS,fpga_conv,trace,job->logits,job->padded);
    if (err) {xil_printf("FAIL,operator,%d,%d\r\n",input,err);return 1;}
    for (unsigned i=0;i<KIND_COUNT;++i) job->stages[i]=us(stage_ticks[i]);
    job->conv_us=us(layer_time);
    job->cache_us=us(cache_time);
    const XTime output=ticks();
    Xil_DCacheFlushRange((INTPTR)job->logits,LOGIT_BYTES);
    job->output_us=us(ticks()-output);
    return 0;
}

static int retire_frame(Frame *job,int report,Timing *rows,unsigned *completed,XTime *previous) {
    if (mask_finish(job)) {
        xil_printf("FAIL,maskpost_timeout,%d\r\n",job->sequence);
        return 1;
    }
    if (job->sequence!=*completed || (*previous && job->mask_done<=*previous)) {
        xil_printf("FAIL,completion_order,%d,%d\r\n",job->sequence,*completed);
        return 1;
    }
    const uint32_t latency=us(job->mask_done-job->start);
    if (rows) {
        rows[*completed]=(Timing){job->sequence,job->input,latency,
            *previous ? us(job->mask_done-*previous) : 0,
            job->overlap_start ? us(job->mask_done-job->overlap_start) : 0,
            job->conv_us,job->cache_us,job->output_us,job->wait_us,
            us(job->mask_done-job->mask_start),job->mask_cache_us};
    }
    ++*completed;
    *previous=job->mask_done;
    if (report) {
        Xil_DCacheInvalidateRange((INTPTR)job->mask,MASK_BYTES);
        const uint32_t *stage=job->stages;
        xil_printf("FRAME,%d,%d,0,%d,%d,%d,%d,%d,%d,%d,%d,%d,%x,%x\r\n",
            job->input,latency,stage[INPUT],job->conv_us,job->cache_us,
            stage[LUT],stage[POOL],stage[MUL],stage[RESIZE],stage[ADD],
            job->output_us+job->mask_cache_us+us(job->mask_done-job->mask_start),
            crc32(job->logits,LOGIT_BYTES),crc32(job->mask,MASK_BYTES));
    }
    return 0;
}

static int frame(unsigned input,unsigned result,int report,Trace trace) {
    Frame job;
    unsigned completed=0;
    XTime previous=0;
    return compute_frame(&job,0,input,result,report,trace) || mask_start(&job)
        || retire_frame(&job,report,NULL,&completed,&previous);
}

static int measured_run(unsigned mode,unsigned count,unsigned schedule) {
    const int async=schedule!=0;
    const int after_stem=schedule==2;
    Frame jobs[2];
    Timing *rows=mode==2 ? (Timing *)STRESS : NULL;
    unsigned submitted=0,completed=0,max_inflight=0;
    XTime previous=0;
    const XTime start=ticks();
    do {
        if (submitted>=(CTRL-STRESS)/sizeof(Timing)) {xil_printf("FAIL,stress_capacity\r\n");return 1;}
        Frame *job=&jobs[submitted%2];
        const unsigned result=mode==1 ? submitted : LIMIT+submitted%2;
        if (after_stem && submitted!=completed) deferred_mask=&jobs[completed%2];
        if (compute_frame(job,submitted,submitted%count,result,0,NULL)) return 1;
        if (deferred_mask) {xil_printf("FAIL,missing_stem\r\n");return 1;}
        ++submitted;
        if (submitted-completed>max_inflight) max_inflight=submitted-completed;
        if (async && submitted-completed==2 &&
            retire_frame(&jobs[completed%2],mode==1,rows,&completed,&previous)) return 1;
        if (!after_stem && mask_start(job)) {xil_printf("FAIL,maskpost_start,%d\r\n",job->sequence);return 1;}
        if (!async && retire_frame(job,mode==1,rows,&completed,&previous)) return 1;
    } while (mode==1 ? submitted<count : ticks()-start<60ULL*COUNTS_PER_SECOND);
    if (completed<submitted) {
        Frame *last=&jobs[completed%2];
        if (!last->mask_start && mask_start(last)) {
            xil_printf("FAIL,maskpost_drain,%d\r\n",last->sequence);
            return 1;
        }
        if (retire_frame(last,mode==1,rows,&completed,&previous)) return 1;
    }
    const unsigned wall=us(ticks()-start);
    xil_printf("PIPELINE,%d,%d,%d,%d\r\n",submitted,completed,max_inflight,submitted-completed);
    if (mode==1) {
        xil_printf("BATCH,%d,%d\r\n",completed,wall);
    } else {
        const Frame *last=&jobs[(completed-1)%2];
        Xil_DCacheFlushRange(STRESS,completed*sizeof(*rows));
        Xil_DCacheInvalidateRange((INTPTR)last->mask,MASK_BYTES);
        xil_printf("STRESS,%d,%d\r\n",completed,wall);
        xil_printf("STRESS_LAST,%d,%x,%x\r\n",last->input,
                   crc32(last->logits,LOGIT_BYTES),crc32(last->mask,MASK_BYTES));
    }
    return 0;
}

int main(void) {
    const unsigned mode=config[1], count=config[2];
    if (config[0]!=MAGIC || mode>2 || count<1 || count>LIMIT || config[5]>2 || config[8]>1) {
        xil_printf("FAIL,mailbox\r\n");return 1;
    }
    line_fused=config[8] &&
        ops[11].data-ops[10].data==8*LINE_DW_WEIGHT_WORDS &&
        ops[11].quant-ops[10].quant==8*LINE_DW_QUANT_WORDS &&
        ops[11].offset-ops[10].offset==829440 &&
        ops[10].a==9 && ops[11].a==10 && ops[10].kind==CONV && ops[11].kind==CONV &&
        ops[9].h==80 && ops[9].w==144 && ops[9].c==16 &&
        ops[10].h==80 && ops[10].w==144 && ops[10].c==72 &&
        ops[11].h==40 && ops[11].w==72 && ops[11].c==72 &&
        ops[10].kernel==1 && ops[10].stride==1 && !ops[10].padding &&
        ops[10].dilation==1 && !ops[10].depthwise &&
        ops[11].kernel==3 && ops[11].stride==2 && ops[11].padding==1 &&
        ops[11].dilation==1 && ops[11].depthwise;
    xil_printf("LINE_MODE,%d\r\n",line_fused);
    init_crc();
    if (crc32((const uint8_t *)WEIGHTS,WEIGHT_BYTES)!=config[3]) {
        xil_printf("FAIL,weight_crc\r\n");return 1;
    }
    if (config[6] && crc32((const uint8_t *)INPUTS,count*IMG_BYTES)!=config[7]) {
        xil_printf("FAIL,resident_rgb_crc\r\n");return 1;
    }
#ifdef OPT13_PACKED_STEM
    prepare_stem_weights();
#endif
#ifdef MOBILENET_HANDOFF
    inference_publish_arena();
#endif
    XAxiDma_Config *hw=XAxiDma_LookupConfig(XPAR_AXIDMA_0_DEVICE_ID);
    if (!hw || XAxiDma_CfgInitialize(&dma,hw) || XAxiDma_HasSg(&dma)) {
        xil_printf("FAIL,dma_init\r\n");return 1;
    }
    XAxiDma_IntrDisable(&dma,XAXIDMA_IRQ_ALL_MASK,XAXIDMA_DMA_TO_DEVICE);
    XAxiDma_IntrDisable(&dma,XAXIDMA_IRQ_ALL_MASK,XAXIDMA_DEVICE_TO_DMA);
    XTime t=ticks();
    if (dma_copy((const uint8_t *)INPUTS,staging,IMG_BYTES)
        || memcmp((const uint8_t *)INPUTS,staging,IMG_BYTES)) {
        xil_printf("FAIL,DDR_DMA_loopback\r\n");return 1;
    }
    xil_printf("BOOT,%d,%d,%d\r\n",mode,count,us(ticks()-t));
#ifdef MOBILENET_PROFILE_CONV_PHASES
    Xil_Out32(XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR+0xf8,1);
#endif
    if (mode) for (unsigned i=0;i<100;++i) {
        if (frame(i%count,LIMIT,0,NULL)) return 1;
        if ((i+1)%25==0) xil_printf("WARMUP,%d\r\n",i+1);
    }
    if (mode==0) {
        if (frame(0,0,0,capture)) return 1;
        Xil_DCacheFlushRange(TRACE,trace_bytes);
        xil_printf("TRACE,%d\r\n",trace_bytes);
        if (frame(0,0,1,NULL)) return 1;
        xil_printf("CONV_SPLIT,%d,%d,%d\r\n",us(conv_kind_ticks[0]),us(conv_kind_ticks[1]),us(conv_kind_ticks[2]));
#ifdef MOBILENET_PROFILE_ALL_CONV
        for (unsigned op=0;op<OP_COUNT;++op)
            if (ops[op].kind==CONV) xil_printf("CONV_OP,%d,%d\r\n",op,conv_us[op]);
#endif
#ifdef MOBILENET_PROFILE_POOL_WRITER
        xil_printf("POOL_WRITER,72,%d,%d\r\n",pool_writer_us,pool_writer_stalls);
#endif
#ifdef MOBILENET_POOL_ONE
        xil_printf("POOL_FUSED,%d,%d\r\n",pool_count,pool_bytes);
#endif
#ifdef MOBILENET_PROFILE_DW
        for (unsigned i=0;i<dw_count;++i)
            xil_printf("DW_READ,%d,%d,%d\r\n",dw_profile[i].op,dw_profile[i].elapsed,dw_profile[i].beats);
#ifdef MOBILENET_PROFILE_DW_PHASES
        for (unsigned i=0;i<dw_phase_count;++i) {
            const unsigned *p=dw_phases[i].counter;
            xil_printf("DW_PHASE,%d,%d,%d,%d,%d,%d,%d,%d,%d\r\n",dw_phases[i].op,
                       dw_phases[i].elapsed,dw_phases[i].beats,p[0],p[1],p[2],p[3],p[4],p[5]);
        }
#endif
#endif
    } else if (measured_run(mode,count,config[5])) {
        return 1;
    }
#ifdef OPT13_POOL_DIAG
    if (pool_diag_bytes) {
        Xil_DCacheFlushRange(TRACE,pool_diag_bytes);
        xil_printf("TRACE,%d\r\n",pool_diag_bytes);
    }
#endif
    for (unsigned i=0;i<(line_fused ? 1U : 2U);++i)
        xil_printf("LINE,%d,%d,%d,%d,%d\r\n",10+i,line_us[i],line_cycles[i],line_reads[i],line_writes[i]);
    config[4]=MAGIC;
    Xil_DCacheFlushRange((INTPTR)config,64);
    xil_printf("DONE\r\n");
    return 0;
}
