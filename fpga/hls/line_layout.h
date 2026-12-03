#ifndef MOBILENET_LINE_LAYOUT_H
#define MOBILENET_LINE_LAYOUT_H
// Relative 64-bit word offsets between ops 10 and 11 in the frozen package.
static const unsigned LINE_DW_WEIGHT_WORDS=288;
static const unsigned LINE_DW_QUANT_WORDS=232;
// Shared DDR staging layout for the stem and its depthwise consumer.
static const unsigned STEM_LUT_WORDS=64;
static const unsigned STEM_DW_WEIGHT_WORDS=96;
static const unsigned STEM_DW_QUANT_WORDS=32;
// Relative byte offsets between ops 13 and 14 in the frozen package.
static const unsigned LINE13_DW_WEIGHT_BYTES=3520U;
static const unsigned LINE13_DW_QUANT_BYTES=2240U;
// Relative byte offsets from op 17's matching field in the frozen package.
static const unsigned LINE18_PW_WEIGHT_BYTES=3840U;
static const unsigned LINE18_DW_WEIGHT_BYTES=4096U;
static const unsigned LINE18_DW_QUANT_BYTES=4224U;
static const unsigned LINE18_DW_LUT_BYTES=8064U;
#endif
