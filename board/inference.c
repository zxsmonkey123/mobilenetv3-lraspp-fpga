#include "inference.h"
#include "fixed.h"
#include "program.h"

#include <string.h>

#if defined(__arm__)
#include "xtime_l.h"
#include "runtime_options.h"
#ifdef MOBILENET_POOL_ONE
int fpga_finish_pool(const Op *input, const Op *output,
#ifdef MOBILENET_POOL_CHECK
                     const uint8_t *src,
#endif
                     uint8_t *dst);
#endif
uint64_t stage_ticks[KIND_COUNT];

static XTime ticks(void) {
    XTime now;
    XTime_GetTime(&now);
    return now;
}
#endif

static uint8_t arena[ARENA_BYTES] __attribute__((aligned(64)));

#if defined(__arm__) && defined(MOBILENET_HANDOFF)
void inference_publish_arena(void) {
    // Startup clears BSS through the CPU cache before the noncoherent PL owns it.
    handoff_cache(arena,sizeof(arena),1);
}
#endif

typedef struct {
    unsigned lo, hi, fraction;
} Coord;

static Coord coordinate(unsigned index, unsigned source, unsigned factor) {
    unsigned numerator = 2*index+1 > factor ? 2*index+1-factor : 0;
    unsigned lo = numerator/(2*factor);
    Coord coord = {lo, lo+1 < source ? lo+1 : lo, numerator%(2*factor)};
    return coord;
}

static unsigned interpolate(const uint8_t *src, unsigned w, unsigned c, Coord y, Coord x,
                            unsigned channel, unsigned total) {
    unsigned a = src[(y.lo*w+x.lo)*c+channel];
    unsigned b = src[(y.lo*w+x.hi)*c+channel];
    unsigned d = src[(y.hi*w+x.lo)*c+channel];
    unsigned e = src[(y.hi*w+x.hi)*c+channel];
    unsigned top = a*(total-x.fraction)+b*x.fraction;
    unsigned bottom = d*(total-x.fraction)+e*x.fraction;
    return top*(total-y.fraction)+bottom*y.fraction;
}

static uint8_t saturate(int32_t x) {
    if (x < 0) return 0;
    if (x > 255) return 255;
    return (uint8_t)x;
}

#ifndef MOBILENET_RGB_STEM
static void preprocess(const uint8_t *rgb, const uint8_t *lut, uint8_t *dst, uint8_t zp) {
    uint32_t fill = (uint32_t)zp*0x01010101U;
    for (unsigned p=0; p<IMG_H*IMG_W; ++p) {
        uint32_t low = (uint32_t)lut[rgb[0]] | ((uint32_t)lut[256+rgb[1]]<<8)
                      | ((uint32_t)lut[512+rgb[2]]<<16) | (fill & 0xFF000000U);
        memcpy(dst, &low, 4);
        memcpy(dst+4, &fill, 4);
        rgb+=3;
        dst+=8;
    }
}
#endif

#ifndef MOBILENET_PL_GATE
static void pool(const Op *in, const Op *out, const uint8_t *src, uint8_t *dst) {
    int32_t sum[288] = {0};
    unsigned c = pad8(in->c);
    unsigned area = in->h*in->w;
    for (unsigned p=0; p<area; ++p) {
        for (unsigned k=0; k<c; ++k) sum[k] += src[k];
        src += c;
    }
    int32_t center = (int32_t)(area*in->zero);
    for (unsigned k=0; k<c; ++k)
        dst[k] = requant_u8(sum[k]-center, out->mult, out->shift, out->zero, 0);
}

#endif

static void resize(const Op *in, const Op *out, const uint8_t *src, uint8_t *dst) {
    unsigned c = pad8(in->c);
#ifdef MOBILENET_FAST_ARM
    uint8_t codes[4081];
    for (unsigned n=0;n<=4080;++n)
        codes[n]=requant_u8((int32_t)n-16*in->zero,out->mult,out->shift,out->zero,0);
    for (unsigned y=0;y<out->h;++y) {
        Coord cy=coordinate(y,in->h,2);
        const uint8_t *row0=src+cy.lo*in->w*c;
        const uint8_t *row1=src+cy.hi*in->w*c;
        for (unsigned x=0;x<out->w;++x) {
            Coord cx=coordinate(x,in->w,2);
            const uint8_t *a=row0+cx.lo*c, *b=row0+cx.hi*c;
            const uint8_t *d=row1+cx.lo*c, *e=row1+cx.hi*c;
            for (unsigned k=0;k<c;++k) {
                unsigned top=a[k]*(4-cx.fraction)+b[k]*cx.fraction;
                unsigned bottom=d[k]*(4-cx.fraction)+e[k]*cx.fraction;
                dst[k]=codes[top*(4-cy.fraction)+bottom*cy.fraction];
            }
            dst+=c;
        }
    }
#else
    for (unsigned y=0; y<out->h; ++y) {
        const Coord cy = coordinate(y,in->h,2);
        for (unsigned x=0; x<out->w; ++x) {
            const Coord cx = coordinate(x,in->w,2);
            for (unsigned k=0; k<c; ++k) {
                int32_t v = (int32_t)interpolate(src,in->w,c,cy,cx,k,4) - 16*in->zero;
                *dst++ = requant_u8(v,out->mult,out->shift,out->zero,0);
            }
        }
    }
#endif
}

#ifndef MOBILENET_PL_GATE
static void gate(const Op *a, const Op *b, const Op *out, const uint8_t *src,
                 const uint8_t *gates, uint8_t *dst) {
#ifdef MOBILENET_FAST_ARM
    static uint8_t code_lut[256][256];
    uint8_t seen[256]={0};
    const uint8_t *table[288];
    const unsigned c=pad8(out->c);
    for (unsigned k=0;k<c;++k) {
        unsigned code=gates[k];
        table[k]=code_lut[code];
        if (seen[code]) continue;
        seen[code]=1;
        int32_t g=(int32_t)code-b->zero;
        for (unsigned x=0;x<256;++x)
            code_lut[code][x]=requant_u8(((int32_t)x-a->zero)*g,out->mult,out->shift,out->zero,0);
    }
    for (unsigned p=0;p<out->h*out->w;++p) {
        for (unsigned k=0;k<c;++k) dst[k]=table[k][src[k]];
        src+=c;
        dst+=c;
    }
#else
    static uint8_t lut[288][256];
    unsigned c = pad8(out->c);
    for (unsigned k=0; k<c; ++k) {
        int32_t g = gates[k] - b->zero;
        for (unsigned x=0; x<256; ++x)
            lut[k][x] = requant_u8(((int32_t)x-a->zero)*g,out->mult,out->shift,out->zero,0);
    }
    for (unsigned p=0; p<out->h*out->w; ++p) {
        for (unsigned k=0; k<c; ++k) dst[k] = lut[k][src[k]];
        src += c;
        dst += c;
    }
#endif
}

#endif

int inference(const uint8_t *rgb, const uint8_t *weights, Conv conv, Trace trace, uint8_t *logits,
              uint8_t *padded_output) {
#if defined(__arm__)
    memset(stage_ticks,0,sizeof(stage_ticks));
#endif
#ifdef MOBILENET_HANDOFF
    uint8_t pl_pending[OP_COUNT]={0};
#endif
#ifdef OPT13_STAGE_DIAG
    extern void opt13_stage_diag(unsigned,const uint8_t *,unsigned,int);
#endif
    for (unsigned i=0; i<OP_COUNT; ++i) {
        const Op *op = &ops[i];
        uint8_t *dst = i==OP_COUNT-1 && padded_output ? padded_output : arena+op->offset;
        const Op *a = op->a >= 0 ? &ops[op->a] : NULL;
        const Op *b = op->b >= 0 ? &ops[op->b] : NULL;
        const uint8_t *src = a ? arena+a->offset : NULL;
        const uint8_t *other = b ? arena+b->offset : NULL;
        unsigned size = tensor_bytes(op);
#if defined(__arm__)
        const XTime start = ticks();
#endif
#ifdef MOBILENET_HANDOFF
        int pl=op->kind==CONV || op->kind==POOL || op->kind==MUL
#ifdef MOBILENET_PL_RESIZE
                     || op->kind==RESIZE
#endif
#ifdef MOBILENET_PL_ADD
                     || op->kind==ADD
#endif
                     ;
        if (!pl) {
            if (a && pl_pending[op->a]) {
                handoff_cache(src,tensor_bytes(a),0);
                pl_pending[op->a]=0;
            }
            if (b && pl_pending[op->b]) {
                handoff_cache(other,tensor_bytes(b),0);
                pl_pending[op->b]=0;
            }
        }
#endif
        switch (op->kind) {
        case INPUT:
#ifdef MOBILENET_RGB_STEM
            continue; // The stem owns input quantization in this firmware.
#else
            preprocess(rgb,weights+op->data,dst,op->zero);
            break;
#endif
        case CONV:
#ifdef MOBILENET_RGB_STEM
            if (a->kind==INPUT) {
                src=rgb;
                uint8_t *image_trace=arena+a->offset;
                if (trace) handoff_cache(image_trace,tensor_bytes(a),1);
                fpga_stem_trace(trace ? image_trace : NULL);
            }
#endif
#ifdef MOBILENET_FUSE_LUT
            if (i+1<OP_COUNT && ops[i+1].kind==LUT && ops[i+1].a==(int)i) {
                const Op *act=&ops[i+1];
                if (trace) {
                    if (conv(a,op,src,dst,weights+op->data,weights+op->quant,0)) return (int)i;
#ifdef MOBILENET_RGB_STEM
                    if (a->kind==INPUT) {
                        uint8_t *image_trace=arena+a->offset;
                        handoff_cache(image_trace,tensor_bytes(a),0);
                        trace(op->a,image_trace,tensor_bytes(a));
                        fpga_stem_trace(NULL);
                    }
#endif
#ifdef MOBILENET_HANDOFF
                    handoff_cache(dst,size,0);
#endif
                    trace(i,dst,size);
                }
                dst=arena+act->offset;
                unsigned lut_offset=(act->data-op->data)/8;
                if (conv(a,op,src,dst,weights+op->data,weights+op->quant,lut_offset)) return (int)i;
                ++i;
                break;
            }
#endif
            if (conv(a,op,src,dst,weights+op->data,weights+op->quant,0)) return (int)i;
            break;
        case LUT: {
            const uint8_t *lut = weights+op->data;
            for (unsigned n=0; n<size; ++n) dst[n] = lut[src[n]];
            break;
        }
        case POOL:
        case MUL:
#ifdef MOBILENET_PL_GATE
#ifdef MOBILENET_POOL_ONE
            if (op->kind==POOL) {
                const int fused=fpga_finish_pool(a,op,
#ifdef MOBILENET_POOL_CHECK
                                                 src,
#endif
                                                 dst);
                if (fused<0) return (int)i;
                if (fused) {
                    pl=0;
                    break;
                }
            }
#endif
            if (fpga_gate(a,b,op,src,other,dst)) return (int)i;
#else
            if (op->kind==POOL) pool(a,op,src,dst);
            else gate(a,b,op,src,other,dst);
#endif
            break;
        case RESIZE:
#ifdef MOBILENET_PL_RESIZE
            if (fpga_spatial(a,NULL,op,src,NULL,dst)) return (int)i;
#else
            resize(a,op,src,dst);
#endif
            break;
        case ADD:
#ifdef MOBILENET_PL_ADD
            if (fpga_spatial(a,b,op,src,other,dst)) return (int)i;
#else
            for (unsigned n=0; n<size; ++n) {
                int64_t v = (int64_t)(src[n]-a->zero)*op->mult
                          + (int64_t)(other[n]-b->zero)*op->mult_b;
                dst[n] = saturate(round_shift_even(v,op->shift)+op->zero);
            }
#endif
            break;
        default:
            return (int)i;
        }
#if defined(__arm__)
        stage_ticks[op->kind] += ticks()-start;
#endif
#ifdef MOBILENET_HANDOFF
        // Write back ARM outputs once. PL outputs stay in DDR until an ARM
        // consumer needs them, including optional diagnostic trace reads.
        if (!pl) handoff_cache(dst,size,1);
        else if (trace) handoff_cache(dst,size,0);
        else pl_pending[i]=1;
#endif
#ifdef OPT13_STAGE_DIAG
        opt13_stage_diag(i,dst,size,pl);
#endif
        if (trace) trace(i,dst,size);
    }
    const uint8_t *padded = padded_output ? padded_output : arena+ops[OP_COUNT-1].offset;
#ifdef MOBILENET_HANDOFF
    if (pl_pending[OP_COUNT-1]) handoff_cache(padded,tensor_bytes(&ops[OP_COUNT-1]),0);
#endif
    for (unsigned p=0; p<LOGIT_H*LOGIT_W; ++p)
        memcpy(logits+p*LOGIT_C,padded+p*pad8(LOGIT_C),LOGIT_C);
    return 0;
}

void labels_from_logits(const uint8_t *logits, uint8_t *mask) {
    for (unsigned y=0; y<IMG_H; ++y) {
        const Coord cy = coordinate(y,LOGIT_H,8);
        for (unsigned x=0; x<IMG_W; ++x) {
            const Coord cx = coordinate(x,LOGIT_W,8);
            unsigned best = 0, label = 0;
            for (unsigned c=0; c<LOGIT_C; ++c) {
                unsigned score = interpolate(logits,LOGIT_W,LOGIT_C,cy,cx,c,16);
                if (score > best) {
                    best = score;
                    label = c;
                }
            }
            *mask++ = (uint8_t)label;
        }
    }
}
