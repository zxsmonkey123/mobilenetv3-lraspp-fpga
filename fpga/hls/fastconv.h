#ifndef MOBILENET_FASTCONV_H
#define MOBILENET_FASTCONV_H
#include <stdint.h>
#include <ap_int.h>
#include <hls_stream.h>
typedef ap_uint<64> word64;

void fastconv(const word64 *input, const word64 *weights, const word64 *quant, word64 *output,
              unsigned ih, unsigned iw, unsigned ic_words, unsigned oh, unsigned ow,
              unsigned oc_words, unsigned kernel, unsigned stride, unsigned padding, unsigned dilation,
              unsigned depthwise, unsigned zp_in, unsigned zp_out, unsigned clip,
              unsigned lut_offset, word64 *overlap, word64 *rgb_trace, const word64 *prefetch_input, hls::stream<word64>& gate_projection);
#endif
