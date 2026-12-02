#ifndef MOBILENET_LINE_LAYOUT_H
#define MOBILENET_LINE_LAYOUT_H
// Relative 64-bit word offsets between ops 10 and 11 in the frozen package.
static const unsigned LINE_DW_WEIGHT_WORDS=288;
static const unsigned LINE_DW_QUANT_WORDS=232;
// Shared DDR staging layout for the stem and its depthwise consumer.
static const unsigned STEM_LUT_WORDS=64;
static const unsigned STEM_DW_WEIGHT_WORDS=96;
static const unsigned STEM_DW_QUANT_WORDS=32;
#endif
