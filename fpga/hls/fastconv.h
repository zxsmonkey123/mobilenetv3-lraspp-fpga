#ifndef MOBILENET_FASTCONV_H
#define MOBILENET_FASTCONV_H
#include <stdint.h>
#include <ap_int.h>
typedef ap_uint<64> word64;

void fastconv(const word64 *input, const word64 *weights, const word64 *quant, word64 *output,
              unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
              unsigned oc_words, unsigned kernel, unsigned stride, unsigned padding, unsigned dilation,
              unsigned depthwise, unsigned zp_in, unsigned zp_out, unsigned clip,
              unsigned lut_offset, word64 *overlap
#ifdef MOBILENET_RGB_STEM
              , word64 *rgb_trace = 0
#endif
#ifdef MOBILENET_POOL_WRITE
              , word64 *pool_sums = 0
#endif
              );
#endif
