#include "inference.h"
#include "fixed.h"
#include <string.h>

int cpu_conv(const Op *in, const Op *out, const uint8_t *src, uint8_t *dst,
             const uint8_t *weights, const uint8_t *quant, unsigned lut_offset) {
    const unsigned ic = pad8(in->c), oc = pad8(out->c);
    const int8_t *w = (const int8_t *)weights;
    const unsigned k = out->kernel;
    for (unsigned y=0; y<out->h; ++y) {
        for (unsigned x=0; x<out->w; ++x) {
            for (unsigned block=0; block<oc; block+=8) {
                int32_t sum[8], params[8][4];
                memcpy(params,quant+block*16,sizeof(params));
                for (unsigned lane=0; lane<8; ++lane) sum[lane]=params[lane][0];
                for (unsigned ky=0; ky<k; ++ky) {
                    int iy=(int)(y*out->stride+ky*out->dilation)-out->padding;
                    if (iy<0 || iy>=in->h) continue;
                    for (unsigned kx=0; kx<k; ++kx) {
                        int ix=(int)(x*out->stride+kx*out->dilation)-out->padding;
                        if (ix<0 || ix>=in->w) continue;
                        const uint8_t *a=src+(iy*in->w+ix)*ic;
                        unsigned tap=ky*k+kx;
                        if (out->depthwise) {
                            const int8_t *b=w+tap*oc+block;
                            for (unsigned lane=0; lane<8; ++lane)
                                sum[lane]+=(a[block+lane]-in->zero)*b[lane];
                        } else {
                            const int8_t *b=w+(block*k*k+8*tap)*ic;
                            for (unsigned i=0; i<ic; i+=8,b+=64) {
                                for (unsigned lane=0; lane<8; ++lane) {
                                    for (unsigned j=0; j<8; ++j)
                                        sum[lane]+=(a[i+j]-in->zero)*b[lane*8+j];
                                }
                            }
                        }
                    }
                }
                for (unsigned lane=0; lane<8; ++lane) {
                    uint8_t code=requant_u8(sum[lane],params[lane][1],params[lane][2],out->zero,out->clip);
                    *dst++=lut_offset ? weights[8*lut_offset+code] : code;
                }
            }
        }
    }
    return 0;
}
