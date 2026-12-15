#define USE_SE 1
#define HEAD 1
#define FAST 1
#include "inference.h"
#include "fixed.h"
#include "runtime_options.h"
#include "xmaskpost_hw.h"
#include "xchannelgate_hw.h"
#include "xspatialops_hw.h"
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

#define PROGRAM 0x07F00000U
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

static uint8_t staging[IMG_BYTES] __attribute__((aligned(64)));
static unsigned trace_bytes;
static int trace_overflow;
static uint32_t crc_table[256];
static XTime layer_time,cache_time,conv_kind_ticks[3];
static const Op *ops;
static XTime fused_gate_started;
static uint8_t gate_fused[MAX_OPS];
static int finish_gate(XTime start);
static unsigned op_count;
static uint8_t resize_lut[4088] __attribute__((aligned(64)));
unsigned pair28_mode;
int pair_enabled(unsigned i) {
    return (i==70 && pair28_mode) || (i==80 && pair28_mode>=3) || (i==91 && pair28_mode>=4) ||
           ((i==27 || i==38) && pair28_mode>=5) || ((i==49 || i==59) && pair28_mode>=6);
}
static int line_debug, line_fused, stem_fused, line13_fused, line18_fused;
static unsigned line18_counters[2][4];
static unsigned line13_counters[2][4];
static unsigned stem_counters[2][4];
static unsigned line_us[2], line_reads[2], line_writes[2], line_cycles[2];
#ifdef MOBILENET_PROFILE_POOL_WRITER
static unsigned pool_writer_stalls;
static unsigned pool_writer_us;
#endif
#ifdef MOBILENET_PROFILE_DW
static struct { unsigned op, elapsed, beats; } dw_profile[3];
static unsigned dw_count;
static int dw_collect;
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
enum { PROFILE_FRAMES=16, PROFILE_MAX=PROFILE_FRAMES*128, PROFILE_MISSING=0xffffffffU };
#define PROFILE_DDR 0x18000000U
typedef struct {
    uint32_t sequence,input,first_op,last_op,kind,setup_ticks,elapsed_ticks,aux_ticks,
             cycles,read_beats,write_gmem_beats,write_gmemout_beats;
} ProfileRow;
_Static_assert(sizeof(ProfileRow)==48,"profile record size");
_Static_assert(PROFILE_DDR+PROFILE_MAX*sizeof(ProfileRow)<=XPAR_PS7_DDR_0_S_AXI_HIGHADDR,"profile DDR bounds");
static unsigned profile_mode, profile_count, profile_sequence, profile_input;
static int profile_active, profile_overflow;
static XTime profile_mask_cache_ticks;
static ProfileRow *const profile_rows=(ProfileRow *)PROFILE_DDR;

static void profile_add(unsigned kind,unsigned first,unsigned last,XTime setup,XTime elapsed,XTime aux,
                        unsigned cycles,unsigned reads,unsigned w0,unsigned w1) {
    if (profile_count>=PROFILE_MAX) {
        profile_overflow=1;
        return;
    }
    profile_rows[profile_count++]=(ProfileRow){profile_sequence,profile_input,first,last,kind,
        setup,elapsed,aux,cycles,reads,w0,w1};
}

static void profile_cpu(unsigned kind,unsigned first,XTime setup,XTime elapsed,XTime aux) {
    profile_add(kind,first,first,setup,elapsed,aux,PROFILE_MISSING,PROFILE_MISSING,
                PROFILE_MISSING,PROFILE_MISSING);
}

static void read_conv_counters(unsigned base,unsigned values[4]) {
    values[0]=Xil_In32(base+0xdc);
    values[1]=Xil_In32(base+0xd4);
    values[2]=Xil_In32(base+0xe0);
    values[3]=Xil_In32(base+0xe4);
}

enum { PADDED_BYTES=LOGIT_H*LOGIT_W*8 };
static uint8_t padded_output[2][PADDED_BYTES] __attribute__((aligned(64)));
typedef struct {
    unsigned sequence,input;
    uint8_t *logits,*mask,*padded;
    XTime start,mask_start,mask_done,overlap_start;
    uint32_t conv_us,cache_us,output_us,wait_us,mask_cache_us;
    uint32_t stages[KIND_COUNT], mask_after_next_start_us;
} Frame;

typedef struct {
    uint32_t sequence,input,latency_us,interval_us,overlap_us,conv_us,cache_us,
             output_us,wait_us,mask_elapsed_us,mask_cache_us,mask_after_next_start_us;
} Timing;
_Static_assert(sizeof(Timing)==12*sizeof(uint32_t),"telemetry layout");
_Static_assert(PADDED_BYTES%64==0 && MASK_BYTES%64==0,"cache line slots");
static Frame *pending_mask;
static Frame *deferred_mask;
static Frame *tail;
static XTime next_start;
static int overlap_output(void);
static void process_boxes(void);
static XTime computing_start;
static int mask_start(Frame *frame);

static void poll_mask(void) {
    if (Xil_In32(XPAR_MASKPOST_0_S_AXI_CONTROL_BASEADDR)&2) {
        pending_mask->mask_done=ticks();
        pending_mask=NULL;
    }
}


static int launch_deferred_mask(void) {
    Frame *previous=deferred_mask;
    deferred_mask=NULL;
    if (mask_start(previous)) return 5;
    previous->overlap_start=previous->mask_start;
    previous->mask_after_next_start_us=us(previous->mask_start-computing_start);
    return 0;
}

static uint32_t slice[3][256];
static void init_crc(void) {
    for (unsigned i=0;i<256;++i) {
        uint32_t crc=i;
        for (unsigned b=0;b<8;++b) crc=(crc>>1)^(0xEDB88320U & -(crc&1U));
        crc_table[i]=crc;
    }
    for (unsigned i=0;i<256;++i) {
        uint32_t c=crc_table[i];
        for (unsigned k=0;k<3;++k) {
            c=(c>>8)^crc_table[c&255U];
            slice[k][i]=c;
        }
    }
}
static uint32_t crc32(const uint8_t *bytes,unsigned size) {
    uint32_t crc=~0U;
    while (size>=4) {
        uint32_t data;
        memcpy(&data,bytes,4);
        data^=crc;
        crc=slice[2][data&255U]^slice[1][(data>>8)&255U]^
            slice[0][(data>>16)&255U]^crc_table[data>>24];
        bytes+=4;
        size-=4;
    }
    for (unsigned i=0;i<size;++i) crc=(crc>>8)^crc_table[(crc^bytes[i])&255U];
    return ~crc;
}
static void reg(unsigned offset,uint32_t value) {
    // Only persistent shape/quantization registers. Never suppress a start or pool event.
    static uint32_t last[15];
    static unsigned valid;
    if (offset>=0x30 && offset<=0xa0 && !(offset&7)) {
        unsigned i=(offset-0x30)/8;
        if ((valid&(1U<<i)) && last[i]==value) return;
        last[i]=value;
        valid|=1U<<i;
    }
    Xil_Out32(XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR+offset,value);
}
#ifdef MOBILENET_RGB_STEM
static uint8_t *stem_trace;

void fpga_stem_trace(uint8_t *addr) {
    stem_trace=addr;
}
#endif

#ifdef MOBILENET_POOL_ONE
static const Op *pool_owner;
static unsigned pool_count, pool_bytes;

static const Op *pool_input(const Op *output, unsigned lut_offset) {
    static const unsigned producers[]={3,19,29,40,51,61,72,82,93,102};
    for (unsigned i=0;i<sizeof(producers)/sizeof(producers[0]);++i) {
        const unsigned op=producers[i];
        if (output==&ops[op] && (lut_offset!=0)==(op!=3))
            return output+(lut_offset!=0);
    }
    return NULL;
}

int fpga_finish_pool(const Op *input, const Op *output,
                     uint8_t *dst) {
    if (pool_owner!=input) return 0;
    pool_owner=NULL;
    const XTime profile_start=profile_active ? ticks() : 0;
    const int32_t center=(int32_t)(input->h*input->w*input->zero);
    const unsigned channels=pad8(input->c);
    const unsigned base=XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR;
    if (!(Xil_In32(base+0xc0)&0x80000000U)) return -1;
    for (unsigned k=0;k<channels;++k)
        dst[k]=requant_u8((int32_t)Xil_In32(base+0xc4)-center,output->mult,output->shift,output->zero,0);
    if (profile_active) profile_cpu(1,output-ops,0,ticks()-profile_start,0);
    if (config[1]==0) {
        ++pool_count;
        pool_bytes+=input->h*input->w*channels;
    }
    return 1;
}
#endif

#include <arm_neon.h>
static unsigned pending_id,owner_seq,owner_input;
static uint8_t *owner_arena;
static XTime pool_ticks,neon_ticks,hidden_ticks,gate_ticks,add_wait,spin_ticks;
static unsigned covered,drained;
static void se_conv(unsigned id,const uint8_t *x,uint8_t *y,const uint8_t *lut) {
    const Op *o=ops+id,*in=ops+o->a;
    const int8_t *w=(const int8_t *)(WEIGHTS+o->data);
    const int32_t *q=(const int32_t *)(WEIGHTS+o->quant);
    unsigned ic=pad8(in->c);
    int16x8_t data[36];
    for(unsigned j=0;j<ic/8;j++)
        data[j]=vreinterpretq_s16_u16(vsubl_u8(vld1_u8(x+8*j),vdup_n_u8(in->zero)));
    for(unsigned i=0;i<pad8(o->c);i+=8) {
        int32x4_t acc[8];
        for(unsigned l=0;l<8;l++) acc[l]=vdupq_n_s32(0);
        for(unsigned j=0;j<ic/8;j++,w+=64) {
            int16x8_t a=data[j];
            for(unsigned l=0;l<8;l++) {
                int16x8_t v=vmovl_s8(vld1_s8(w+8*l));
                acc[l]=vmlal_s16(acc[l],vget_low_s16(a),vget_low_s16(v));
                acc[l]=vmlal_s16(acc[l],vget_high_s16(a),vget_high_s16(v));
            }
        }
        for(unsigned l=0;l<8;l++,q+=4) {
            int32x2_t t=vadd_s32(vget_low_s32(acc[l]),vget_high_s32(acc[l]));
            int sum=q[0]+vget_lane_s32(vpadd_s32(t,t),0);
            uint8_t code=requant_u8(sum,q[1],q[2],o->zero,o->clip);
            y[i+l]=lut?lut[code]:code;
        }
    }
}
// Drain the single monitor before rearming. Its owner keeps the SE work
// until the next FastConv start, in the other frame slot.
static int pool_saved;
static int service_pool(int concurrent) {
    if(!pending_id) return 0;
    unsigned p=pending_id;
    unsigned seq=profile_sequence,input=profile_input;
    profile_sequence=owner_seq; profile_input=owner_input;
    const Op *o=ops+p;
    XTime st=ticks();
    uint8_t *dst=owner_arena+o->offset;
    if(!pool_saved && fpga_finish_pool(ops+o->a,o,dst)!=1) return 1;
    XTime mid=ticks();
    if(!pool_saved) pool_ticks+=mid-st;
    if(concurrent==2) {
        pool_saved=1;
        profile_sequence=seq;profile_input=input;
        return 0;
    }
    pool_saved=0;
    if(USE_SE) {
        uint8_t temp[288] __attribute__((aligned(16)));
        unsigned last=p==105?107:p+3;
        if(p!=105) {
            se_conv(p+1,dst,temp,NULL);
            dst=temp;
        }
        uint8_t *gate=owner_arena+ops[last].offset;
        se_conv(last-1,dst,gate,(const uint8_t *)(WEIGHTS+ops[last].data));
        handoff_cache(gate,tensor_bytes(ops+last),1);
        // Pool storage may alias later PL outputs. Publish before returning ownership.
        handoff_cache(owner_arena+o->offset,tensor_bytes(o),1);
        if(profile_active) profile_add(7,p+1,last,0,ticks()-mid,0,~0U,~0U,~0U,~0U);
    } else handoff_cache(dst,tensor_bytes(o),1);
    XTime end=ticks();
    neon_ticks+=end-mid;
    if(concurrent){hidden_ticks+=end-st;covered++;} else drained++;
    pending_id=0;
    profile_sequence=seq;profile_input=input;
    return 0;
}
int queue_pool(unsigned p,uint8_t *arena) {
    if(pending_id || pool_owner!=ops+ops[p].a) return 1;
    pending_id=p;owner_seq=profile_sequence;owner_input=profile_input;owner_arena=arena;
    return 0;
}

enum { STEM_PACKED_BYTES=2*4*8*8, STEM_DW_BYTES=144, STEM_QUANT_BYTES=256 };
static uint8_t stem_weights[STEM_PACKED_BYTES+256+STEM_DW_BYTES] __attribute__((aligned(64)));
static uint8_t stem_quant[2*STEM_QUANT_BYTES] __attribute__((aligned(64)));

static void prepare_stem_weights(void) {
    const uint8_t *source=(const uint8_t *)(WEIGHTS+ops[1].data);
    for (unsigned group=0;group<2;++group)
        for (unsigned lane=0;lane<8;++lane)
            for (unsigned channel=0;channel<27;++channel)
                stem_weights[((4*group+channel/8)*8+lane)*8+channel%8]=
                    source[(9*group+channel/3)*64+lane*8+channel%3];
    memcpy(stem_weights+STEM_PACKED_BYTES,(const void *)(WEIGHTS+ops[2].data),256);
    if (stem_fused) {
        memcpy(stem_weights+8*STEM_DW_WEIGHT_WORDS,(const void *)(WEIGHTS+ops[3].data),STEM_DW_BYTES);
        memcpy(stem_quant,(const void *)(WEIGHTS+ops[1].quant),STEM_QUANT_BYTES);
        memcpy(stem_quant+8*STEM_DW_QUANT_WORDS,(const void *)(WEIGHTS+ops[3].quant),STEM_QUANT_BYTES);
        Xil_DCacheFlushRange((INTPTR)stem_quant,sizeof(stem_quant));
    }
    Xil_DCacheFlushRange((INTPTR)stem_weights,sizeof(stem_weights));
}

// Pad parameters once, outside the timed runs. The last LUT ends at word 3848.
static uint8_t packed29[8][3848*8] __attribute__((aligned(64)));
static void prepare_pairs29(void) {
    uint8_t *rgb=packed29[7];
    memset(rgb,0,sizeof(packed29[0]));
    for(unsigned group=0;group<2;group++)
        memcpy(rgb+384*group,stem_weights+256*group,256);
    for(unsigned t=0;t<9;t++)
        memcpy(rgb+2336*8+(t/3*5+t%3+6)*288,(const void *)(WEIGHTS+ops[3].data+t*16),16);
    memcpy(rgb+1728*8,(const void *)(WEIGHTS+ops[1].quant),256);
    memcpy(rgb+3240*8,(const void *)(WEIGHTS+ops[3].quant),256);
    memcpy(rgb+2304*8,(const void *)(WEIGHTS+ops[2].data),256);
    for(unsigned j=0;j<256;j++) rgb[3816*8+j]=j;
    Xil_DCacheFlushRange((INTPTR)rgb,sizeof(packed29[0]));
    // Pack the current DDR model once at boot. No baked-in trained values.
    const unsigned ids[]={27,38,49,59,17};
    for(unsigned n=0;n<2;n++) {
        const Op *pw=ops+(n?10:13),*dw=pw+1;
        uint8_t *x=packed29[4+n];
        const unsigned c=pw->c, span=ops[pw->a].c*8;
        memset(x,0,sizeof(packed29[0]));
        for(unsigned b=0;b<c/8;b++)
            memcpy(x+b*384,(const void *)(WEIGHTS+pw->data+b*span),span);
        for(unsigned t=0;t<9;t++)
            memcpy(x+2336*8+((1+t/3)*5+1+t%3)*288,(const void *)(WEIGHTS+dw->data+t*c),c);
        memcpy(x+1728*8,(const void *)(WEIGHTS+pw->quant),16*c);
        memcpy(x+3240*8,(const void *)(WEIGHTS+dw->quant),16*c);
        for(unsigned j=0;j<256;j++) x[2304*8+j]=x[3816*8+j]=j;
        Xil_DCacheFlushRange((INTPTR)x,sizeof(packed29[0]));
    }
    for(unsigned slot=0;slot<5;slot++) {
        const Op *o=&ops[ids[slot]];
        if (slot!=4 && !pair_enabled(ids[slot])) continue;
        uint8_t *dst=packed29[slot==4 ? 6 : slot];
        unsigned c=o->c,ic=ops[o->a].c;
        memset(dst,0,sizeof(packed29[slot]));
        for(unsigned b=0;b<c/8;b++)
            memcpy(dst+b*384,(const void *)(WEIGHTS+o->data+b*ic*8),ic*8);
        for(unsigned k=0;k<25;k++)
            memcpy(dst+2336*8+k*288,(const void *)(WEIGHTS+o[2].data+k*c),c);
        memcpy(dst+1728*8,(const void *)(WEIGHTS+o->quant),16*c);
        memcpy(dst+3240*8,(const void *)(WEIGHTS+o[2].quant),16*c);
        memcpy(dst+2304*8,(const void *)(WEIGHTS+o[1].data),256);
        memcpy(dst+3816*8,(const void *)(WEIGHTS+o[3].data),256);
        Xil_DCacheFlushRange((INTPTR)dst,sizeof(packed29[slot]));
    }
}

static int fpga_conv(const Op *in,const Op *out,const uint8_t *src,uint8_t *dst,
                     const uint8_t *weights,const uint8_t *quant,unsigned lut_offset) {
    const int pair28=!line_debug && lut_offset && pair_enabled(out-ops);
    if(pair28 && out-ops<70)
        weights=packed29[out==ops+27 ? 0 : out==ops+38 ? 1 : out==ops+49 ? 2 : 3];
    const int first=out==&ops[10], second=out==&ops[11];
    const int fused=first && line_fused && !line_debug;
    const int stem_act=out==&ops[1] && lut_offset;
    const int stem_dw=out==&ops[3];
    const int fused_stem=stem_fused && stem_act && !line_debug;
    const int line13_first=out==&ops[13], line13_second=out==&ops[14];
    const int fused13=line13_first && line13_fused && !line_debug;
    const int mid30=fused13;
    if(mid30) {
        weights=packed29[4];
        lut_offset=2304;
    }
    const int line18_first=out==&ops[17] && lut_offset, line18_second=out==&ops[19] && lut_offset;
    const int fused18=line18_first && line18_fused && !line_debug;
    if(fused || fused18) {
        weights=packed29[fused ? 5 : 6];
        lut_offset=2304;
    }
    if (line18_second && line18_fused && !line_debug) return 0;
    if ((second && line_fused && !line_debug) || (stem_dw && stem_fused && !line_debug) ||
        (line13_second && line13_fused && !line_debug)) return 0;
    const unsigned slot=second ? 1 : 0;
    const unsigned base=XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR;
    if (!(Xil_In32(base)&4)) return 1;
    const XTime profile_setup=profile_active ? ticks() : 0;
    reg(XFASTCONV_CONTROL_ADDR_INPUT_V_DATA,(uintptr_t)src);
    reg(XFASTCONV_CONTROL_ADDR_OUTPUT_V_DATA,(uintptr_t)dst);
    if (fused_stem || out->kernel==1
#ifdef MOBILENET_DW_WRITER
        || out->depthwise
#endif
        )
        reg(XFASTCONV_CONTROL_ADDR_OVERLAP_V_DATA,(uintptr_t)(fused_stem ? dst-ops[2].offset+ops[3].offset :
            fused13 ? dst-ops[13].offset+ops[14].offset :
            fused18 ? dst-ops[18].offset+ops[20].offset :
            fused && !line_debug ? dst+(ops[11].offset-ops[10].offset) : dst));
    reg(XFASTCONV_CONTROL_ADDR_WEIGHTS_V_DATA,(uintptr_t)(fused_stem ? packed29[7] : in->kind==INPUT ? stem_weights : weights));
    reg(XFASTCONV_CONTROL_ADDR_QUANT_V_DATA,(uintptr_t)(fused_stem ? stem_quant : quant));
    reg(XFASTCONV_CONTROL_ADDR_IH_DATA,in->h);
    reg(XFASTCONV_CONTROL_ADDR_IW_DATA,in->w);
    reg(XFASTCONV_CONTROL_ADDR_IC_WORDS_DATA,pad8(in->c)/8);
    reg(XFASTCONV_CONTROL_ADDR_OH_DATA,out->h);
    reg(XFASTCONV_CONTROL_ADDR_OW_DATA,out->w);
    reg(XFASTCONV_CONTROL_ADDR_OC_WORDS_DATA,pad8(out->c)/8);
    reg(XFASTCONV_CONTROL_ADDR_KERNEL_DATA,out->kernel);
    reg(XFASTCONV_CONTROL_ADDR_STRIDE_DATA,out->stride);
    reg(XFASTCONV_CONTROL_ADDR_PADDING_DATA,out->padding |
        (fused_stem && line_debug ? (ops[2].offset-ops[3].offset) :
         fused13 && line_debug ? (ops[13].offset-ops[14].offset) :
         fused18 && line_debug ? (ops[18].offset-ops[20].offset) : 0));
    unsigned dilation=out->dilation;
    if (fused || fused18 || mid30) dilation|=0x600000U;
    if (fused_stem) dilation|=0x600000U;
#ifdef MOBILENET_PROFILE_POOL_WRITER
    const int sample_pool_writer=config[1]==0 && out==&ops[72] && lut_offset;
    const unsigned writer_start=sample_pool_writer ? Xil_In32(base+0xd8) : 0;
#endif
#ifdef MOBILENET_POOL_ONE
    const Op *pooled=pair28 ? out+3 : fused_stem ? &ops[3] : fused18 ? &ops[20] : pool_input(out,lut_offset);
    if (pooled) {
        if(service_pool((pair28 || out==ops+102) && owner_seq!=profile_sequence ? 2 : 0)) return 7;
        const unsigned groups=pad8(pooled->c)/8;
        reg(0xc0,((pooled->h*pooled->w*groups)<<6)|groups | (fused_stem && line_debug ? 1U<<25 : 0) |
            (fused18 && line_debug ? 1U<<26 : 0));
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
    if (profile_dw && dw_collect) {
        if (Xil_In32(base+0xd0)!=0x44575244U || dw_count>=3) return 4;
        read_start=Xil_In32(base+0xd4);
    }
#ifdef MOBILENET_REUSE_DW_ROWS
    if (profile_dw) dilation|=0x100U;
#endif
#endif
    const int fused_gate=out->a>=0 && out==&ops[out->a+1] &&
                         fpga_gate_fusion_enabled(out->a);
    // Reuse the existing row FIFO on the verified PW shapes and the two auxiliary heads.
    const int row30=pair28_mode==6 && (out==ops+12 || out==ops+15 ||
        out==ops+102 || out==ops+110 || out==ops+111 ||
        (out->h==40 && out->w==72 && out->kernel==1 && (out->c==16 || out->c==8)));
    if (row30 || fused_gate || (out==&ops[104] && (config[15]&1U)) || (out==&ops[79] && (config[15]&2U))) {
        reg(XFASTCONV_CONTROL_ADDR_PREFETCH_INPUT_V_DATA,(uintptr_t)src);
        dilation|=0x2000U;
        if (fused_gate) dilation|=0x4000U;
    }
    const unsigned dw_prefetch_bit=out==&ops[72] ? 1U : out==&ops[82] ? 2U : out==&ops[93] ? 4U :
                                   out==&ops[29] ? 8U : out==&ops[40] ? 16U :
                                   out==&ops[51] ? 32U : out==&ops[61] ? 64U : 0U;
    if (config[17]&dw_prefetch_bit) {
        reg(XFASTCONV_CONTROL_ADDR_PREFETCH_INPUT_V_DATA,(uintptr_t)src);
        dilation|=0x100000U;
    }
    if (pair28) dilation|=pair28_mode>=2 ? 0x600000U : 0x200000U;
    reg(XFASTCONV_CONTROL_ADDR_DILATION_DATA,dilation);
    reg(XFASTCONV_CONTROL_ADDR_DEPTHWISE_DATA,out->depthwise);
    reg(XFASTCONV_CONTROL_ADDR_ZP_IN_DATA,in->zero);
    reg(XFASTCONV_CONTROL_ADDR_ZP_OUT_DATA,out->zero);
    reg(XFASTCONV_CONTROL_ADDR_CLIP_DATA,(mid30 || fused) ? ((unsigned)out[1].zero<<8)|out->zero : (pair28 || fused18) ? ((unsigned)out[2].zero<<8)|out[1].zero : fused_stem ? ((unsigned)ops[3].zero<<8)|ops[2].zero : out->clip);
#if defined(MOBILENET_FUSE_LUT)
    if (in->kind==INPUT && lut_offset) lut_offset=fused_stem ? 2304 : STEM_PACKED_BYTES/8;
    reg(XFASTCONV_CONTROL_ADDR_LUT_OFFSET_DATA,lut_offset);
#else
    (void)lut_offset;
#endif
    unsigned reads=0, writes=0, cycles=0, output_beats=0;
    if (fused_stem && deferred_mask) output_beats=Xil_In32(base+0xe4);
    if (first || second || stem_act || stem_dw || line13_first || line13_second || line18_first || line18_second) {
        reads=Xil_In32(base+0xd4);
        writes=Xil_In32(base+0xe0)+Xil_In32(base+0xe4);
        cycles=Xil_In32(base+0xdc);
    }
    unsigned before[4];
    XTime configuration=0, deferred_ticks=0, deferred_cache=0;
    if (profile_active) {
        configuration=ticks()-profile_setup;
        read_conv_counters(base,before);
    }
    XTime start=ticks();
    reg(XFASTCONV_CONTROL_ADDR_AP_CTRL,1);
    if(pending_id && (out->h>1 || out==ops+104) && service_pool(1)) return 8;
    if(in->kind==INPUT && tail && overlap_output()) return 9;
    if(out==ops+111 && !line_debug) process_boxes();
    const XTime poll_start=ticks();
    unsigned mask_poll=0,timeout_div=0;
    while (!(Xil_In32(base)&2)) {
        if ((pending_mask || (fused_stem && deferred_mask)) && !(mask_poll++ & 31U)) {
            if (pending_mask) poll_mask();
            // The final DW row can be emitted only after the final stem row.
            if (fused_stem && deferred_mask &&
                ((Xil_In32(base+0xe4)-output_beats)&0xffffffU) >
                (ops[3].h-1)*ops[3].w*(pad8(ops[3].c)/8)) {
                const XTime mask_setup=profile_active ? ticks() : 0;
                if (launch_deferred_mask()) return 5;
                if (profile_active) {
                    deferred_ticks=ticks()-mask_setup;
                    deferred_cache=profile_mask_cache_ticks;
                }
            }
        }
        if (!(++timeout_div&63U) && ticks()-start>COUNTS_PER_SECOND*5ULL) {
            xil_printf("CONV_TIMEOUT,%x,%d\r\n",Xil_In32(base),lut_offset);
            return 2;
        }
    }
    spin_ticks+=ticks()-poll_start;
    XTime elapsed=ticks()-start;
    if (fused_gate && finish_gate(fused_gate_started)) return 6;
    const XTime fused_elapsed=fused_gate && profile_active ? ticks()-fused_gate_started : 0;
    unsigned after[4];
    if (profile_active) read_conv_counters(base,after);
    if (first || second) {
        line_us[slot]=us(elapsed);
        line_reads[slot]=(Xil_In32(base+0xd4)-reads)&0xffffffU;
        line_writes[slot]=(Xil_In32(base+0xe0)+Xil_In32(base+0xe4)-writes)&0xffffffU;
        line_cycles[slot]=(Xil_In32(base+0xdc)-cycles)&0xffffffU;
    }
#ifdef MOBILENET_PROFILE_POOL_WRITER
    if (sample_pool_writer) {
        pool_writer_stalls=(Xil_In32(base+0xd8)-writer_start)&0xffffffU;
        pool_writer_us=us(elapsed);
    }
#endif
    if (stem_act || stem_dw) {
        unsigned *sample=stem_counters[stem_dw];
        sample[0]=us(elapsed);
        sample[1]=(Xil_In32(base+0xdc)-cycles)&0xffffffU;
        sample[2]=(Xil_In32(base+0xd4)-reads)&0xffffffU;
        sample[3]=(Xil_In32(base+0xe0)+Xil_In32(base+0xe4)-writes)&0xffffffU;
    }
    if (line13_first || line13_second) {
        unsigned *sample=line13_counters[line13_second];
        sample[0]=us(elapsed);
        sample[1]=(Xil_In32(base+0xdc)-cycles)&0xffffffU;
        sample[2]=(Xil_In32(base+0xd4)-reads)&0xffffffU;
        sample[3]=(Xil_In32(base+0xe0)+Xil_In32(base+0xe4)-writes)&0xffffffU;
    }
    if (line18_first || line18_second) {
        unsigned *sample=line18_counters[line18_second];
        sample[0]=us(elapsed);
        sample[1]=(Xil_In32(base+0xdc)-cycles)&0xffffffU;
        sample[2]=(Xil_In32(base+0xd4)-reads)&0xffffffU;
        sample[3]=(Xil_In32(base+0xe0)+Xil_In32(base+0xe4)-writes)&0xffffffU;
    }
    layer_time+=elapsed;
#ifdef MOBILENET_PROFILE_DW
    if (dw_collect && out->depthwise) {
        unsigned op=0;
        while (op<op_count && out!=&ops[op]) ++op;
        if (op==op_count) return 4;
        if (profile_dw) {
            dw_profile[dw_count].op=op;
            dw_profile[dw_count].elapsed=us(elapsed);
            dw_profile[dw_count].beats=(Xil_In32(base+0xd4)-read_start)&0xffffffU;
            ++dw_count;
        }
    }
#endif
    conv_kind_ticks[out->depthwise ? 2 : out->kernel==1 ? 0 : 1]+=elapsed;
    if (deferred_mask && in->kind==INPUT) {
        const XTime mask_setup=profile_active ? ticks() : 0;
        if (launch_deferred_mask()) return 5;
        if (profile_active) {
            deferred_ticks=ticks()-mask_setup;
            deferred_cache=profile_mask_cache_ticks;
        }
    }
    if (profile_active) {
        const unsigned first_op=out-ops;
        const unsigned last_op=pair28 ? first_op+3 : fused_stem ? 3 : fused18 ? 20 : fused ? 11 : fused13 ? 14 :
                               first_op+(lut_offset!=0);
        for (unsigned i=0;i<4;++i) after[i]=(after[i]-before[i])&0xffffffU;
        profile_add(0,fused_gate ? last_op-1 : first_op,last_op,fused_gate ? 0 : configuration,
                    fused_gate ? fused_elapsed : elapsed,deferred_ticks,
                    after[0],after[1],after[2],after[3]);
        if (deferred_ticks) profile_cpu(6,first_op,deferred_ticks-deferred_cache,0,deferred_cache);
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

static int start_gate(const Op *a,const Op *b,const Op *out,const uint8_t *src,
                      const uint8_t *gates,uint8_t *dst,unsigned mode) {
    if(mode&1U) return 1; // All ten pools must use the PL tap.
    const unsigned base=XPAR_CHANNELGATE_0_S_AXI_CONTROL_BASEADDR;
    if (!(Xil_In32(base)&4)) return 1;
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_INPUT_V_DATA,(uintptr_t)src);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_GATES_V_DATA,(uintptr_t)gates);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_OUTPUT_V_DATA,(uintptr_t)dst);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_PIXELS_DATA,a->h*a->w);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_WORDS_DATA,pad8(a->c)/8);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_POOL_DATA,mode);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_ZA_DATA,a->zero);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_ZB_DATA,b ? b->zero : 0);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_ZO_DATA,out->zero);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_MUL_DATA,out->mult);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_SHIFT_DATA,out->shift);
    Xil_Out32(base+XCHANNELGATE_CONTROL_ADDR_AP_CTRL,1);
    return 0;
}

static int finish_gate(XTime start) {
    const unsigned base=XPAR_CHANNELGATE_0_S_AXI_CONTROL_BASEADDR;
    while (!(Xil_In32(base)&2))
        if (ticks()-start>COUNTS_PER_SECOND) return 2;
    return 0;
}

int fpga_gate(const Op *a,const Op *b,const Op *out,const uint8_t *src,
              const uint8_t *gates,uint8_t *dst) {
    const XTime t=ticks();
    if (start_gate(a,b,out,src,gates,dst,b==NULL) || finish_gate(t)) return 1;
    if (profile_active) profile_cpu(b ? 3 : 2,out-ops,0,ticks()-t,0);
    return 0;
}

int fpga_gate_fusion_enabled(unsigned gate) {
    return gate_fused[gate];
}

static void configure_gate_fusions(void) {
    static const unsigned ids[]={35,46,25,57,67,8,78,88,99};
    const unsigned requested=config[16];
    xil_printf("EXTRA_FUSION,%d\r\n",requested);
    for (unsigned n=0;n<sizeof(ids)/sizeof(ids[0]);++n) {
        if (!(n<6 ? requested&(1U<<n) : config[15]&(1U<<(n-4)))) continue;
        const unsigned i=ids[n];
        const Op *g=&ops[i], *p=&ops[i+1];
        if (g->kind!=MUL || g->a<0 || g->b<0) continue;
        const Op *a=&ops[g->a], *b=&ops[g->b];
        const unsigned words=g->w*(pad8(g->c)/8);
        if (a->h!=g->h || a->w!=g->w || a->c!=g->c ||
            b->h!=1 || b->w!=1 || b->c!=g->c ||
            !words || words>1296 || (words&1) || g->h>80 || g->shift>63 ||
            p->kind!=CONV || p->a!=(int)i || p->h!=g->h || p->w!=g->w ||
            p->kernel!=1 || p->stride!=1 || p->padding || p->dilation!=1 || p->depthwise) continue;
        unsigned uses=0;
        for (unsigned j=i+1;j<op_count;++j)
            uses+=(ops[j].a==(int)i)+(ops[j].b==(int)i);
        if (uses!=1) continue;
        gate_fused[i]=1;
        xil_printf("GATE_PAIR,%d,%d,%d,%d\r\n",i,i+1,g->h,words);
    }
}
int fpga_gate_fusion_start(const Op *a,const Op *b,const Op *out,const uint8_t *src,
                           const uint8_t *gates,uint8_t *dst,int mirror) {
    fused_gate_started=ticks();
    return start_gate(a,b,out,src,gates,dst,mirror ? 6U : 2U);
}

static int parallel_heads(uint8_t *arena,const uint8_t *weights);
static XTime resize_start;
static int resize_busy;
int join_resize(void) {
    if(!resize_busy) return 0;
    while(!(Xil_In32(XPAR_SPATIALOPS_0_S_AXI_CONTROL_BASEADDR)&2))
        if(ticks()-resize_start>COUNTS_PER_SECOND) return 1;
    if(profile_active) profile_cpu(4,109,0,ticks()-resize_start,0);
    resize_busy=0;
    return 0;
}
unsigned segment_first,segment_end=MAX_OPS,segment_slot;
static int async_add;
static XTime add_start,add_config;
static unsigned add_op,add_seq,add_input;
static int wait_add(void) {
    const unsigned base=XPAR_SPATIALOPS_0_S_AXI_CONTROL_BASEADDR;
        if(async_add) {
            unsigned saved_seq=profile_sequence,saved_input=profile_input;
            XTime wa=ticks();
            while(!(Xil_In32(base)&2)) if(ticks()-add_start>COUNTS_PER_SECOND) return 1;
            add_wait+=ticks()-wa;
            if(profile_active) {
                profile_sequence=add_seq; profile_input=add_input;
                profile_cpu(5,add_op,add_config,ticks()-add_start,0);
            }
            profile_sequence=saved_seq; profile_input=saved_input; async_add=0;
        }
    return 0;
}
static int spatial_run(uint8_t *arena,const uint8_t *weights,const Op *a,const Op *b,const Op *out,const uint8_t *src,
                 const uint8_t *other,uint8_t *dst) {
    const unsigned base=XPAR_SPATIALOPS_0_S_AXI_CONTROL_BASEADDR;
    if(wait_add()) return 1;
    if (!(Xil_In32(base)&4)) return 1;
    const XTime profile_setup=profile_active ? ticks() : 0;
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_A_V_DATA,(uintptr_t)src);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_B_V_DATA,(uintptr_t)(b ? other : resize_lut));
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_OUT_V_DATA,(uintptr_t)dst);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_RESIZE_DATA,b==NULL);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_COUNT_DATA,tensor_bytes(out)/8);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_ZA_DATA,a->zero);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_ZB_DATA,b ? b->zero : 0);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_ZO_DATA,out->zero);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_MA_DATA,out->mult);
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_MB_DATA,out->mult_b);
    const XTime start=ticks();
    Xil_Out32(base+XSPATIALOPS_CONTROL_ADDR_AP_CTRL,1);
    if(b && (segment_end<MAX_OPS || (out==ops+112 && segment_first==111))) {
        async_add=1; add_start=start; add_config=start-profile_setup;
        add_op=out-ops; add_seq=profile_sequence; add_input=profile_input;
        return 0;
    }
    if(segment_end==111 && !b) {
        resize_start=start; resize_busy=1;
        return arena ? parallel_heads(arena,weights) : 0;
    }
    const int err=arena ? parallel_heads(arena,weights) : 0;
    while (!(Xil_In32(base)&2))
        if (ticks()-start>COUNTS_PER_SECOND) return 2;
    if (profile_active) profile_cpu(b ? 5 : 4,out-ops,start-profile_setup,ticks()-start,0);
    return err;
}

int fpga_spatial(const Op *a,const Op *b,const Op *out,const uint8_t *src,
                 const uint8_t *other,uint8_t *dst) {
    return spatial_run(NULL,NULL,a,b,out,src,other,dst);
}

int run_parallel_resize(uint8_t *arena,const uint8_t *weights) {
    return spatial_run(arena,weights,ops+108,NULL,ops+109,arena+ops[108].offset,NULL,arena+ops[109].offset);
}

static int mask_start(Frame *frame) {
    const unsigned base=XPAR_MASKPOST_0_S_AXI_CONTROL_BASEADDR;
    if (pending_mask || !(Xil_In32(base)&4)) return 1;
    XTime setup=ticks();
    // The CPU never writes these two PL output slots after startup.
    if ((uintptr_t)frame->mask < MASKS+LIMIT*MASK_BYTES)
        Xil_DCacheFlushRange((INTPTR)frame->mask,MASK_BYTES);
    const XTime cache_elapsed=ticks()-setup;
    frame->mask_cache_us=us(cache_elapsed);
    if (profile_active) profile_mask_cache_ticks=cache_elapsed;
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

static int startup_ddr_check(const uint8_t *src, unsigned bytes) {
    Xil_DCacheInvalidateRange((INTPTR)src,bytes);
    for (unsigned i=0;i<bytes;++i) staging[i]=(uint8_t)~src[i];
    Xil_DCacheFlushRange((INTPTR)staging,bytes);
    Xil_DCacheInvalidateRange((INTPTR)staging,bytes);
    for (unsigned i=0;i<bytes;++i)
        if ((uint8_t)(staging[i]^src[i])!=0xffU) return 1;
    memcpy(staging,src,bytes);
    Xil_DCacheFlushRange((INTPTR)staging,bytes);
    Xil_DCacheInvalidateRange((INTPTR)staging,bytes);
    return memcmp(src,staging,bytes)!=0;
}
static void capture(unsigned op, const uint8_t *data, unsigned bytes) {
    if (trace_overflow) return;
    if (bytes>STRESS-TRACE-trace_bytes) {
        trace_overflow=1;
        xil_printf("FAIL,trace_capacity,%d\r\n",op);
        return;
    }
    uint8_t *dest=(uint8_t *)(TRACE+trace_bytes);
    memcpy(dest,data,bytes);
    trace_bytes+=bytes;
    xil_printf("OP,%d,%d,%x\r\n",op,bytes,crc32(data,bytes));
}

#include "chain_runtime.inc"
enum { RUN_LIMIT = 4096 };
_Static_assert(RUN_LIMIT <= CHAIN_MAX_FRAMES, "chain capacity");
_Static_assert(STRESS + RUN_LIMIT*sizeof(Timing) <= CHAIN_MAP_BASE, "timing records overlap chain map");
int gate_detect(uint8_t *arena) {
    const Op *g=ops+108;
    XTime st=ticks();
    if(start_gate(ops+104,ops+107,g,arena+ops[104].offset,arena+ops[107].offset,arena+g->offset,0)) return 1;
    if(chain_feature(ops+16,arena+ops[16].offset)) return 1;
    XTime w=ticks();
    if(finish_gate(st)) return 1;
    gate_ticks+=ticks()-w;
    if(profile_active) profile_cpu(3,108,0,ticks()-st,0);
    return 0;
}

static int compute_frame(Frame *job,unsigned sequence,unsigned input,unsigned result,
                         int profile,Trace trace) {
    if(!segment_first) {
    memset(job,0,sizeof(*job));
    job->start=ticks();
    job->sequence=sequence;
    job->input=input;
    job->logits=(uint8_t *)(LOGITS+result*LOGIT_BYTES);
    job->mask=(uint8_t *)(MASKS+result*MASK_BYTES);
    job->padded=padded_output[sequence%2];
    }
    const uint8_t *rgb=(const uint8_t *)(INPUTS+input*IMG_BYTES);
    if (pending_mask) {
        poll_mask();
        if (pending_mask && !pending_mask->overlap_start) pending_mask->overlap_start=job->start;
    }
    layer_time=cache_time=0;
#ifdef MOBILENET_POOL_ONE
    pool_count=pool_bytes=0;
    if(!pending_id) pool_owner=NULL;
#endif
#ifdef MOBILENET_PROFILE_DW
    dw_count=0;
    dw_collect=profile && !trace && config[1]==0;
#endif
    memset(conv_kind_ticks,0,sizeof(conv_kind_ticks));
    computing_start=job->start;
    chain_slot=sequence%2U;
    if(segment_end==111 || (!segment_first && segment_end==MAX_OPS)) {
    chain_prepared[chain_slot]=0;
    chain_valid[chain_slot]=0;
    chain_detect_us[chain_slot]=0;
    }
    line_debug=trace!=NULL;
    int err=inference(ops,op_count,rgb,(const uint8_t *)WEIGHTS,fpga_conv,trace,job->logits,job->padded);
    if (trace_overflow) return 1;
    if (err) {
        if (chain_enabled) {
            chain_history.corridor=-1;
            xil_printf("CHAIN_STOP,%d,%d,%d\r\n",sequence,input,err);
        }
        xil_printf("FAIL,operator,%d,%d\r\n",input,err);
        return 1;
    }
    for (unsigned i=0;i<KIND_COUNT;++i) job->stages[i]+=us(stage_ticks[i]);
    job->conv_us+=us(layer_time);
    job->cache_us+=us(cache_time);
    if(segment_end<MAX_OPS || segment_first==111) return 0;
    const XTime output=ticks();
    Xil_DCacheFlushRange((INTPTR)job->logits,LOGIT_BYTES);
    job->output_us=us(ticks()-output);
    if (chain_enabled) {
        const uint32_t elapsed=us(ticks()-job->start);
        chain_seg_us[chain_slot]=chain_prepared[chain_slot] ? elapsed : elapsed-chain_detect_us[chain_slot];
    }
    return 0;
}

// The final ADD uses PL-owned input and output slots. The next stem reads
// independent RGB. Complete the ADD before returning its slot to the CPU.
static int overlap_output(void) {
    Frame *job=tail;
    if(wait_add()) return 1;
    const XTime start=ticks();
    handoff_cache(job->padded,PADDED_BYTES,0);
    for(unsigned p=0;p<LOGIT_H*LOGIT_W;p++)
        memcpy(job->logits+p*LOGIT_C,job->padded+p*8,LOGIT_C);
    Xil_DCacheFlushRange((INTPTR)job->logits,LOGIT_BYTES);
    job->output_us=us(ticks()-start);
    if(chain_enabled) chain_seg_us[job->sequence%2]=us(ticks()-job->start);
    if(mask_start(job)) return 1;
    if(next_start) {
        job->overlap_start=job->mask_start;
        job->mask_after_next_start_us=us(job->mask_start-next_start);
        next_start=0;
    }
    tail=NULL;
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
            us(job->mask_done-job->mask_start),job->mask_cache_us,job->mask_after_next_start_us};
    }
    if (chain_enabled) chain_retire(job,*completed);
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


    Frame jobs[3];
    Timing *rows=mode==2 ? (Timing *)STRESS : NULL;
    unsigned submitted=0,completed=0,max_inflight=0;
    XTime first_admitted=0;
    XTime previous=0;
    profile_active=profile_mode==2;
    chain_measuring=chain_enabled;
    chain_batch=mode==1;
    chain_history.corridor=-1;
    if(schedule!=2) {xil_printf("FAIL,schedule\r\n");return 1;}
    xil_printf("INTERLEAVE,19,3,SHIFT59,JOIN5\r\n");
    const XTime start=ticks();
    gate_ticks=add_wait=spin_ticks=0;
    pool_ticks=neon_ticks=hidden_ticks=covered=drained=0;
    const unsigned ends[]={USE_SE?8:5,17,USE_SE?25:22,USE_SE?35:32,38,USE_SE?46:43,49,USE_SE?57:54,59,USE_SE?67:64,70,USE_SE?78:75,USE_SE?88:85,91,USE_SE?99:96,102,104,111,113};
    unsigned limit=mode==1 ? count : profile_mode ? PROFILE_FRAMES : RUN_LIMIT;
    unsigned next[2]={0,0};
    // Each slot is reused only after its previous frame left the compute stage.
    for(unsigned t=0;completed<limit;++t) {
        unsigned n;
        if(t<10) n=0;
        else {
            // Run 49..56 underneath ADD101 and 57..66 underneath resize109. Join resize before 111.
            static const unsigned char older[19]={0,0,1,0,1,0,1,0,1,0,1,0,1,0,1,1,0,0,1};
            unsigned u=t-10;
            n=1+u/19-older[u%19];
        }
        if(n>=limit) {
            if(limit==1) n=0;
            else if(next[(limit-1)%2]==19) break;
            else continue;
        }
        unsigned slot=n%2, part=n==submitted ? 0 : next[slot];
        if(n>submitted || part>=19) return 1;
        if(!part) {
            if(submitted>=RUN_LIMIT) return 1;
            ++submitted;
            if(submitted-completed>max_inflight) max_inflight=submitted-completed;
        }
        if(pending_id && owner_seq==n && pending_id!=105 && service_pool(0)) return 1;
        if(async_add && add_seq==n && wait_add()) return 1;
        Frame *job=&jobs[n%3];
        profile_sequence=n; profile_input=n%count;
        segment_first=part ? ends[part-1] : 0; segment_end=ends[part]; segment_slot=slot;
        if(compute_frame(job,n,n%count,mode==1 ? n : LIMIT+slot,0,NULL)) {
            xil_printf("FAIL,chunk,%d,%d\r\n",n,part);return 1;
        }
        next[slot]=part+1;
        if(!part) {
            if(!n) first_admitted=job->start;
            if(mode==2 && !profile_mode && job->start-first_admitted>=60ULL*COUNTS_PER_SECOND) limit=submitted;
        }
        // The previous head slot is not reused before segment 17.
        // Poll asynchronously, retiring at the first safe boundary after
        // segment 2, with a hard join before either slot can be reused.
        if(part>=2 && part<=5 && (part==5 || !pending_mask)) {
            if(n>=2 && completed==n-2 &&
                retire_frame(&jobs[completed%3],mode==1,rows,&completed,&previous)) return 1;
        }
        if(part==18) {
            if(n!=completed) return 1;
            if(tail || !async_add || add_seq!=n) return 1;
            tail=job;
            if(n+2<limit) { next_start=jobs[(n+1)%3].start; continue; }
            if(overlap_output()) return 1;
            if(n+1<submitted) {
                job->overlap_start=job->mask_start;
                job->mask_after_next_start_us=us(job->mask_start-jobs[(n+1)%3].start);
            }
            if(n+2>=limit) {
                if(retire_frame(job,mode==1,rows,&completed,&previous)) return 1;
            }
        }
    }
    if(tail || async_add || completed!=submitted || completed!=limit) return 1;
    const unsigned wall=us(ticks()-start);
    if(pool_saved || pending_id || covered+drained!=10*completed) return 1;
    xil_printf("TASKS,%d,%d,%d,%d,%d,%d,%d,%d\r\n",covered,drained,us(pool_ticks),us(neon_ticks),us(hidden_ticks),us(gate_ticks),us(add_wait),us(spin_ticks));
    profile_active=0;
    if (chain_measuring) chain_finish(completed);
    chain_measuring=0;
    if (profile_overflow) {xil_printf("FAIL,profile_capacity\r\n");return 1;}
    if (profile_mode) {
        if (profile_count) Xil_DCacheFlushRange(PROFILE_DDR,profile_count*sizeof(ProfileRow));
        xil_printf("PROFILE,%d,%d,%d\r\n",profile_mode,profile_count,COUNTS_PER_SECOND);
    }
    xil_printf("PIPELINE,%d,%d,%d,%d\r\n",submitted,completed,max_inflight,submitted-completed);
    if (mode==1) {
        xil_printf("BATCH,%d,%d\r\n",completed,wall);
    } else {
        const Frame *last=&jobs[(completed-1)%3];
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
    if(config[18]>6) {xil_printf("FAIL,pair_config\r\n");return 1;}
    pair28_mode=config[18];
    xil_printf("PAIR28,%d\r\n",pair28_mode);
    if (config[17]>255) {xil_printf("FAIL,dw_prefetch_config\r\n");return 1;}
    xil_printf("STRIDE34,1,10,17\r\n");
    xil_printf("LINE10_PREFETCH,%d\r\n",(config[17]>>7)&1);
    xil_printf("DW_PREFETCH,%d\r\n",config[17]);
    const unsigned dw_linear_ops[4]={29,40,51,61};
    for (unsigned i=0;i<4;++i)
        if (config[17]&(8U<<i)) xil_printf("DW_PREFETCH_LAYER,%d\r\n",dw_linear_ops[i]);
    if (config[16]>63) {xil_printf("FAIL,extra_fusion_config\r\n");return 1;}
    chain_enabled=mode!=0 && config[14]==0;
    chain_init();
    if (config[0]!=MAGIC || mode>2 || count<1 || count>LIMIT || config[5]>2 || config[8]>1 || config[11]>1) {
        xil_printf("FAIL,mailbox\r\n");return 1;
    }
    if (config[15]>31 || ((config[15]&4U) && !(config[15]&2U))) {xil_printf("FAIL,prefetch_config\r\n");return 1;}
    xil_printf("PREFETCH,%d\r\n",config[15]);
    profile_mode=config[14];
    if (profile_mode>2 || (profile_mode && (mode!=2 || count!=100))) {
        xil_printf("FAIL,profile_config\r\n");return 1;
    }
    if (profile_mode==2 && Xil_In32(XPAR_FASTCONV_0_S_AXI_CONTROL_BASEADDR+0xd0)!=0x44575244U) {
        xil_printf("FAIL,profile_counters\r\n");return 1;
    }
    const ProgramHeader *header=(const ProgramHeader *)PROGRAM;
    if (header->magic!=PROGRAM_MAGIC || header->version!=1 || header->op_count!=MAX_OPS ||
        !header->arena_bytes || header->arena_bytes>MAX_ARENA_BYTES ||
        header->weight_bytes<768 || header->weight_bytes>INPUTS-WEIGHTS ||
        config[9]!=sizeof(*header)+header->op_count*sizeof(Op)) {
        xil_printf("FAIL,program_header\r\n");return 1;
    }
    init_crc();
    ops=(const Op *)(header+1);
    op_count=header->op_count;
    if (crc32((const uint8_t *)ops,op_count*sizeof(Op))!=header->ops_crc32 ||
        crc32((const uint8_t *)header,config[9])!=config[10]) {
        xil_printf("FAIL,program_crc\r\n");return 1;
    }
    /* The compiled accelerator expects the exported graph's kinds, edges,
       shapes and convolution geometry. Quantization and DDR offsets can vary. */
    uint8_t topology[MAX_OPS*19];
    unsigned resize_count=0;
    for (unsigned i=0;i<op_count;++i) {
        const Op *out=&ops[i];
        memcpy(topology+19*i,out,14);
        memcpy(topology+19*i+14,&out->kernel,5);
        if (out->kind>=KIND_COUNT || out->a < -1 || out->b < -1 ||
            out->a >= (int)i || out->b >= (int)i || !out->h || !out->w || !out->c ||
            out->h>320 || out->w>576 || out->c>288 || out->zero>255 || out->shift>63 ||
            out->offset>header->arena_bytes || tensor_bytes(out)>header->arena_bytes-out->offset ||
            out->data>=header->weight_bytes || out->quant>=header->weight_bytes ||
            (out->kind!=INPUT && out->a<0) || (out->kind==ADD && (out->b<0 || out->shift!=29))) {
            xil_printf("FAIL,program_op,%d\r\n",i);return 1;
        }
        if (out->kind==RESIZE) {
            const Op *in=&ops[out->a];
            if (++resize_count!=1 || in->h!=20 || in->w!=36 || in->c!=128 ||
                out->h!=40 || out->w!=72 || out->c!=128) {
                xil_printf("FAIL,resize_layout\r\n");return 1;
            }
            for (unsigned n=0;n<=4080;++n)
                resize_lut[n]=requant_u8((int32_t)n-16*(int32_t)in->zero,
                                         out->mult,out->shift,out->zero,0);
        }
    }
    if (crc32(topology,sizeof(topology))!=0x3c0a8c07U) {
        xil_printf("FAIL,program_topology\r\n");return 1;
    }
    if (resize_count!=1) { xil_printf("FAIL,resize_count\r\n");return 1; }
    Xil_DCacheFlushRange((INTPTR)resize_lut,sizeof(resize_lut));
    configure_gate_fusions();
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
    if (crc32((const uint8_t *)WEIGHTS,header->weight_bytes)!=config[3]) {
        xil_printf("FAIL,weight_crc\r\n");return 1;
    }
    if (config[6] && crc32((const uint8_t *)INPUTS,count*IMG_BYTES)!=config[7]) {
        xil_printf("FAIL,resident_rgb_crc\r\n");return 1;
    }
    // Topology was checked above. Staging offsets are independent of model offsets.
    if (ops[1].data>header->weight_bytes-1152 || ops[1].quant>header->weight_bytes-256 ||
        ops[2].data<=ops[1].data || (ops[2].data-ops[1].data)%8 ||
        ops[2].data>header->weight_bytes-256 ||
        ops[3].data>header->weight_bytes-STEM_DW_BYTES || ops[3].quant>header->weight_bytes-256 ||
        ((ops[2].offset|ops[3].offset)&7U)) {
        xil_printf("FAIL,stem_layout\r\n");return 1;
    }
    if (config[12]>1 || (config[12] &&
        (ops[14].data-ops[13].data!=LINE13_DW_WEIGHT_BYTES ||
         ops[14].quant-ops[13].quant!=LINE13_DW_QUANT_BYTES ||
         ((ops[13].offset|ops[14].offset)&7U)))) {
        xil_printf("FAIL,line13_layout\r\n");return 1;
    }
    if (config[13]>1 || (config[13] &&
        (ops[18].data-ops[17].data!=LINE18_PW_WEIGHT_BYTES ||
         ops[19].data-ops[17].data!=LINE18_DW_WEIGHT_BYTES ||
         ops[19].quant-ops[17].quant!=LINE18_DW_QUANT_BYTES ||
         ops[20].data-ops[17].data!=LINE18_DW_LUT_BYTES ||
         ((ops[18].offset|ops[20].offset)&7U)))) {
        xil_printf("FAIL,line18_layout\r\n");return 1;
    }
    line18_fused=config[13];
    xil_printf("LINE18_MODE,%d\r\n",line18_fused);
    if(ops[12].c!=24 || ops[13].c!=88 || ops[14].c!=88 || ops[13].h!=40 ||
       ops[13].w!=72 || ops[3].zero || ops[3].clip || ops[10].zero || ops[11].zero || ops[13].zero || ops[14].zero || ops[14].kernel!=3 ||
       ops[14].stride!=1 || !ops[14].depthwise) return 1;
    line13_fused=config[12];
    xil_printf("LINE13_MODE,%d\r\n",line13_fused);
    stem_fused=config[11];
    xil_printf("STEM_MODE,%d\r\n",stem_fused);
    prepare_stem_weights();
    prepare_pairs29();
    inference_publish_arena();
    if (mode) Xil_DCacheFlushRange(MASKS+LIMIT*MASK_BYTES,2*MASK_BYTES);
    Xil_DCacheFlushRange((INTPTR)padded_output, sizeof(padded_output));
    XTime t=ticks();
    if (startup_ddr_check((const uint8_t *)INPUTS,IMG_BYTES)) {
        xil_printf("FAIL,DDR_PS_copy\r\n");return 1;
    }
    xil_printf("DDR_CHECK,PS_COPY,%d\r\n",IMG_BYTES);
    xil_printf("BOOT,%d,%d,%d\r\n",mode,count,us(ticks()-t));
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
#ifdef MOBILENET_PROFILE_POOL_WRITER
        xil_printf("POOL_WRITER,72,%d,%d\r\n",pool_writer_us,pool_writer_stalls);
#endif
#ifdef MOBILENET_POOL_ONE
        xil_printf("POOL_FUSED,%d,%d\r\n",pool_count,pool_bytes);
#endif
#ifdef MOBILENET_PROFILE_DW
        for (unsigned i=0;i<dw_count;++i)
            xil_printf("DW_READ,%d,%d,%d\r\n",dw_profile[i].op,dw_profile[i].elapsed,dw_profile[i].beats);
#endif
    } else if (measured_run(mode,count,config[5])) {
        xil_printf("FAIL,interleave\r\n");
        return 1;
    }
    for (unsigned i=0;i<(line_fused ? 1U : 2U);++i)
        xil_printf("LINE,%d,%d,%d,%d,%d\r\n",10+i,line_us[i],line_cycles[i],line_reads[i],line_writes[i]);
    for (unsigned i=0;i<(stem_fused ? 1U : 2U);++i)
        xil_printf("STEM,%d,%d,%d,%d,%d\r\n",2+i,stem_counters[i][0],stem_counters[i][1],
                   stem_counters[i][2],stem_counters[i][3]);
    for (unsigned i=0;i<(line13_fused ? 1U : 2U);++i)
        xil_printf("LINE13,%d,%d,%d,%d,%d\r\n",13+i,line13_counters[i][0],line13_counters[i][1],
                   line13_counters[i][2],line13_counters[i][3]);
    for (unsigned i=0;i<(line18_fused ? 1U : 2U);++i)
        xil_printf("LINE18,%d,%d,%d,%d,%d\r\n",i ? 19 : 18,line18_counters[i][0],line18_counters[i][1],
                   line18_counters[i][2],line18_counters[i][3]);
    config[4]=MAGIC;
    Xil_DCacheFlushRange((INTPTR)config,64);
    xil_printf("DONE\r\n");
    return 0;
}
