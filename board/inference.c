#include "inference.h"

#include <string.h>

#include "xtime_l.h"
#include "runtime_options.h"
#ifdef MOBILENET_POOL_ONE
int fpga_finish_pool(const Op *input, const Op *output,
                     uint8_t *dst);
#endif
uint64_t stage_ticks[KIND_COUNT];

static XTime ticks(void) {
    XTime now;
    XTime_GetTime(&now);
    return now;
}

static uint8_t arena[MAX_ARENA_BYTES] __attribute__((aligned(64)));

void inference_publish_arena(void) {
    // Startup clears BSS through the CPU cache before the noncoherent PL owns it.
    handoff_cache(arena,sizeof(arena),1);
}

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

int inference(const Op *ops,unsigned op_count,const uint8_t *rgb, const uint8_t *weights, Conv conv, Trace trace, uint8_t *logits,
              uint8_t *padded_output) {
    memset(stage_ticks,0,sizeof(stage_ticks));
    uint8_t pl_pending[MAX_OPS]={0};
    for (unsigned i=0; i<op_count; ++i) {
        const Op *op = &ops[i];
        uint8_t *dst = i==op_count-1 && padded_output ? padded_output : arena+op->offset;
        const Op *a = op->a >= 0 ? &ops[op->a] : NULL;
        const Op *b = op->b >= 0 ? &ops[op->b] : NULL;
        const uint8_t *src = a ? arena+a->offset : NULL;
        const uint8_t *other = b ? arena+b->offset : NULL;
        unsigned size = tensor_bytes(op);
        const XTime start = ticks();
        int pl=op->kind==CONV || op->kind==POOL || op->kind==MUL
                     || op->kind==RESIZE
                     || op->kind==ADD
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
        switch (op->kind) {
        case INPUT:
            continue; // The stem owns input quantization in this firmware.
        case CONV:
            if (a->kind==INPUT) {
                src=rgb;
                uint8_t *image_trace=arena+a->offset;
                if (trace) handoff_cache(image_trace,tensor_bytes(a),1);
                fpga_stem_trace(trace ? image_trace : NULL);
            }
#ifdef MOBILENET_FUSE_LUT
            if (i+1<op_count && ops[i+1].kind==LUT && ops[i+1].a==(int)i) {
                const Op *act=&ops[i+1];
                if (trace) {
                    if (conv(a,op,src,dst,weights+op->data,weights+op->quant,0)) return (int)i;
                    if (a->kind==INPUT) {
                        uint8_t *image_trace=arena+a->offset;
                        handoff_cache(image_trace,tensor_bytes(a),0);
                        trace(op->a,image_trace,tensor_bytes(a));
                        fpga_stem_trace(NULL);
                    }
                    handoff_cache(dst,size,0);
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
#ifdef MOBILENET_POOL_ONE
            if (op->kind==POOL) {
                const int fused=fpga_finish_pool(a,op,
                                                 dst);
                if (fused<0) return (int)i;
                if (fused) {
                    pl=0;
                    break;
                }
            }
#endif
            if (fpga_gate(a,b,op,src,other,dst)) return (int)i;
            break;
        case RESIZE:
            if (fpga_spatial(a,NULL,op,src,NULL,dst)) return (int)i;
            break;
        case ADD:
            if (fpga_spatial(a,b,op,src,other,dst)) return (int)i;
            break;
        default:
            return (int)i;
        }
        stage_ticks[op->kind] += ticks()-start;
        // Write back ARM outputs once. PL outputs stay in DDR until an ARM
        // consumer needs them, including optional diagnostic trace reads.
        if (!pl) handoff_cache(dst,size,1);
        else if (trace) handoff_cache(dst,size,0);
        else pl_pending[i]=1;
        if (trace) trace(i,dst,size);
    }
    const uint8_t *padded = padded_output ? padded_output : arena+ops[op_count-1].offset;
    if (pl_pending[op_count-1]) handoff_cache(padded,tensor_bytes(&ops[op_count-1]),0);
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
