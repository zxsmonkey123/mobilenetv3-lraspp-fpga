#ifndef MOBILENET_MASKPOST_H
#define MOBILENET_MASKPOST_H
#include <ap_int.h>
typedef ap_uint<64> MaskWord;
void maskpost(const MaskWord *logits, MaskWord *mask);
#endif
