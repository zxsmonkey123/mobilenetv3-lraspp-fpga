#define USE_SE 1
#define HEAD 1
#define FAST 1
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

static uint8_t arenas[2][MAX_ARENA_BYTES] __attribute__((aligned(64)));

void inference_publish_arena(void) {
    // Startup clears BSS through the CPU cache before the noncoherent PL owns it.
    handoff_cache(&arenas[0][0],sizeof(arenas),1);
}

extern int chain_parallel(void);
extern int run_parallel_resize(uint8_t *arena, const uint8_t *weights);
extern int chain_feature(const Op *,const uint8_t *);

extern int gate_detect(uint8_t *);
extern int join_resize(void);
extern int queue_pool(unsigned,uint8_t *);
extern int pair_enabled(unsigned i);
extern unsigned segment_first,segment_end,segment_slot;
int inference(const Op *ops,unsigned op_count,const uint8_t *rgb, const uint8_t *weights, Conv conv, Trace trace, uint8_t *logits,
              uint8_t *padded_output) {
    uint8_t *arena=arenas[segment_slot];
    memset(stage_ticks,0,sizeof(stage_ticks));
    // op16 remains live through the low classifier. No trace or other graph uses this schedule.
    const int parallel=!trace && op_count==113 && chain_parallel() &&
        ops[109].kind==RESIZE && ops[109].a==108 && ops[110].kind==CONV &&
        ops[110].a==16 && ops[111].kind==CONV && ops[111].a==109 &&
        ops[112].kind==ADD && ops[112].a==110 && ops[112].b==111 &&
        ops[16].offset+tensor_bytes(&ops[16])<=ops[109].offset &&
        ops[110].offset+tensor_bytes(&ops[110])<=ops[109].offset;
    uint8_t pl_pending[MAX_OPS]={0};
    for (unsigned i=segment_first; i<segment_end; ++i) {
        if(segment_first && i==105) { if(USE_SE) i=107; continue; }
        if(i==108 && segment_end==111) {
            if(gate_detect(arena)) return 108;
            continue;
        }
        if(i==111 && join_resize()) return 111;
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
        if(segment_end!=MAX_OPS && op->kind==POOL) {
            if(queue_pool(i,arena)) return i;
            if(USE_SE) i+=i==105 ? 2:3;
            continue;
        }
        switch (op->kind) {
        case INPUT:
            continue; // The stem owns input quantization in this firmware.
        case CONV:
            // The full trace still needs all four nodes. Production emits the last LUT output.
            if (!trace && pair_enabled(i)) {
                if (i+3>=segment_end || i+3>=op_count) return (int)i;
                dst=arena+ops[i+3].offset;
                if (conv(a,op,src,dst,weights+op->data,weights+op->quant,
                         (ops[i+1].data-op->data)/8)) return (int)i;
                i+=3;
                break;
            }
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
            if (fpga_gate_fusion_enabled(i)) {
                const unsigned next=i+1;
                const Op *projection=&ops[next];
                if (fpga_gate_fusion_start(a,b,op,src,other,dst,trace!=NULL)) return (int)i;
                uint8_t *projected=arena+projection->offset;
                if (conv(op,projection,dst,projected,weights+projection->data,weights+projection->quant,0))
                    return (int)next;
                stage_ticks[CONV]+=ticks()-start;
                if (trace) {
                    handoff_cache(dst,size,0);
                    trace(i,dst,size);
                    handoff_cache(projected,tensor_bytes(projection),0);
                    trace(next,projected,tensor_bytes(projection));
                } else pl_pending[next]=1;
                i=next;
                continue;
            }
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
            if(parallel && i==109) {
                if(run_parallel_resize(arena,weights)) return 109;
                pl_pending[i]=pl_pending[i+1]=1;
                ++i;
                stage_ticks[RESIZE]+=ticks()-start;
                continue;
            }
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
        if (!parallel && i==16 && chain_feature(op,dst)) return 16;
    }
    if(segment_end==104 && queue_pool(105,arena)) return 105;
    if(segment_end<op_count || segment_first==111) return 0;
    const uint8_t *padded = padded_output ? padded_output : arena+ops[op_count-1].offset;
    if (pl_pending[op_count-1]) handoff_cache(padded,tensor_bytes(&ops[op_count-1]),0);
    for (unsigned p=0; p<LOGIT_H*LOGIT_W; ++p)
        memcpy(logits+p*LOGIT_C,padded+p*pad8(LOGIT_C),LOGIT_C);
    return 0;
}
