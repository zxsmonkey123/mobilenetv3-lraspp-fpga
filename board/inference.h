#ifndef MOBILENET_INFERENCE_H
#define MOBILENET_INFERENCE_H

#include <stdint.h>
#include <stddef.h>

enum Kind { INPUT, CONV, LUT, POOL, MUL, RESIZE, ADD, KIND_COUNT };

typedef struct {
    enum Kind kind;
    int16_t a, b;
    uint16_t h, w, c, zero;
    uint32_t offset, data, quant;
    int32_t mult, mult_b;
    uint8_t shift, kernel, stride, padding, dilation, depthwise, clip;
} Op;

typedef int (*Conv)(const Op *, const Op *, const uint8_t *, uint8_t *,
                    const uint8_t *, const uint8_t *, unsigned);
typedef void (*Trace)(unsigned, const uint8_t *, unsigned);

static inline unsigned pad8(unsigned n) { return (n + 7U) & ~7U; }
static inline unsigned tensor_bytes(const Op *op) { return op->h * op->w * pad8(op->c); }

int inference(const uint8_t *rgb, const uint8_t *weights, Conv conv, Trace trace, uint8_t *logits,
              uint8_t *padded_output);
void labels_from_logits(const uint8_t *logits, uint8_t *mask);
int cpu_conv(const Op *in, const Op *out, const uint8_t *src, uint8_t *dst,
             const uint8_t *weights, const uint8_t *quant, unsigned lut_offset);

#if defined(__arm__)
extern uint64_t stage_ticks[KIND_COUNT];
void inference_publish_arena(void);
int fpga_gate(const Op *a,const Op *b,const Op *out,const uint8_t *src,
              const uint8_t *gates,uint8_t *dst);
int fpga_spatial(const Op *a,const Op *b,const Op *out,const uint8_t *src,
                 const uint8_t *other,uint8_t *dst);
void handoff_cache(const uint8_t *addr,unsigned bytes,int publish);
void fpga_stem_trace(uint8_t *addr);
#endif
#endif
