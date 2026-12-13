// ==============================================================
// File generated on Sun Nov 29 12:08:25 +0800 2026
// Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2018.3 (64-bit)
// SW Build 2405991 on Thu Dec  6 23:38:27 MST 2018
// IP Build 2404404 on Fri Dec  7 01:43:56 MST 2018
// Copyright 1986-2018 Xilinx, Inc. All Rights Reserved.
// ==============================================================
// control
// 0x00 : Control signals
//        bit 0  - ap_start (Read/Write/COH)
//        bit 1  - ap_done (Read/COR)
//        bit 2  - ap_idle (Read)
//        bit 3  - ap_ready (Read)
//        bit 7  - auto_restart (Read/Write)
//        others - reserved
// 0x04 : Global Interrupt Enable Register
//        bit 0  - Global Interrupt Enable (Read/Write)
//        others - reserved
// 0x08 : IP Interrupt Enable Register (Read/Write)
//        bit 0  - Channel 0 (ap_done)
//        bit 1  - Channel 1 (ap_ready)
//        others - reserved
// 0x0c : IP Interrupt Status Register (Read/TOW)
//        bit 0  - Channel 0 (ap_done)
//        bit 1  - Channel 1 (ap_ready)
//        others - reserved
// 0x10 : Data signal of input_V
//        bit 31~0 - input_V[31:0] (Read/Write)
// 0x14 : reserved
// 0x18 : Data signal of weights_V
//        bit 31~0 - weights_V[31:0] (Read/Write)
// 0x1c : reserved
// 0x20 : Data signal of quant_V
//        bit 31~0 - quant_V[31:0] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of output_V
//        bit 31~0 - output_V[31:0] (Read/Write)
// 0x2c : reserved
// 0x30 : Data signal of ih
//        bit 31~0 - ih[31:0] (Read/Write)
// 0x34 : reserved
// 0x38 : Data signal of iw
//        bit 31~0 - iw[31:0] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of ic_words
//        bit 31~0 - ic_words[31:0] (Read/Write)
// 0x44 : reserved
// 0x48 : Data signal of oh
//        bit 31~0 - oh[31:0] (Read/Write)
// 0x4c : reserved
// 0x50 : Data signal of ow
//        bit 31~0 - ow[31:0] (Read/Write)
// 0x54 : reserved
// 0x58 : Data signal of oc_words
//        bit 31~0 - oc_words[31:0] (Read/Write)
// 0x5c : reserved
// 0x60 : Data signal of kernel
//        bit 31~0 - kernel[31:0] (Read/Write)
// 0x64 : reserved
// 0x68 : Data signal of stride
//        bit 31~0 - stride[31:0] (Read/Write)
// 0x6c : reserved
// 0x70 : Data signal of padding
//        bit 31~0 - padding[31:0] (Read/Write)
// 0x74 : reserved
// 0x78 : Data signal of dilation
//        bit 31~0 - dilation[31:0] (Read/Write)
// 0x7c : reserved
// 0x80 : Data signal of depthwise
//        bit 31~0 - depthwise[31:0] (Read/Write)
// 0x84 : reserved
// 0x88 : Data signal of zp_in
//        bit 31~0 - zp_in[31:0] (Read/Write)
// 0x8c : reserved
// 0x90 : Data signal of zp_out
//        bit 31~0 - zp_out[31:0] (Read/Write)
// 0x94 : reserved
// 0x98 : Data signal of clip
//        bit 31~0 - clip[31:0] (Read/Write)
// 0x9c : reserved
// 0xa0 : Data signal of lut_offset
//        bit 31~0 - lut_offset[31:0] (Read/Write)
// 0xa4 : reserved
// 0xa8 : Data signal of overlap_V
//        bit 31~0 - overlap_V[31:0] (Read/Write)
// 0xac : reserved
// 0xb0 : Data signal of rgb_trace_V
//        bit 31~0 - rgb_trace_V[31:0] (Read/Write)
// 0xb4 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XFASTCONV_CONTROL_ADDR_AP_CTRL               0x00
#define XFASTCONV_CONTROL_ADDR_GIE                   0x04
#define XFASTCONV_CONTROL_ADDR_IER                   0x08
#define XFASTCONV_CONTROL_ADDR_ISR                   0x0c
#define XFASTCONV_CONTROL_ADDR_INPUT_V_DATA          0x10
#define XFASTCONV_CONTROL_BITS_INPUT_V_DATA          32
#define XFASTCONV_CONTROL_ADDR_WEIGHTS_V_DATA        0x18
#define XFASTCONV_CONTROL_BITS_WEIGHTS_V_DATA        32
#define XFASTCONV_CONTROL_ADDR_QUANT_V_DATA          0x20
#define XFASTCONV_CONTROL_BITS_QUANT_V_DATA          32
#define XFASTCONV_CONTROL_ADDR_OUTPUT_V_DATA         0x28
#define XFASTCONV_CONTROL_BITS_OUTPUT_V_DATA         32
#define XFASTCONV_CONTROL_ADDR_IH_DATA               0x30
#define XFASTCONV_CONTROL_BITS_IH_DATA               32
#define XFASTCONV_CONTROL_ADDR_IW_DATA               0x38
#define XFASTCONV_CONTROL_BITS_IW_DATA               32
#define XFASTCONV_CONTROL_ADDR_IC_WORDS_DATA         0x40
#define XFASTCONV_CONTROL_BITS_IC_WORDS_DATA         32
#define XFASTCONV_CONTROL_ADDR_OH_DATA               0x48
#define XFASTCONV_CONTROL_BITS_OH_DATA               32
#define XFASTCONV_CONTROL_ADDR_OW_DATA               0x50
#define XFASTCONV_CONTROL_BITS_OW_DATA               32
#define XFASTCONV_CONTROL_ADDR_OC_WORDS_DATA         0x58
#define XFASTCONV_CONTROL_BITS_OC_WORDS_DATA         32
#define XFASTCONV_CONTROL_ADDR_KERNEL_DATA           0x60
#define XFASTCONV_CONTROL_BITS_KERNEL_DATA           32
#define XFASTCONV_CONTROL_ADDR_STRIDE_DATA           0x68
#define XFASTCONV_CONTROL_BITS_STRIDE_DATA           32
#define XFASTCONV_CONTROL_ADDR_PADDING_DATA          0x70
#define XFASTCONV_CONTROL_BITS_PADDING_DATA          32
#define XFASTCONV_CONTROL_ADDR_DILATION_DATA         0x78
#define XFASTCONV_CONTROL_BITS_DILATION_DATA         32
#define XFASTCONV_CONTROL_ADDR_DEPTHWISE_DATA        0x80
#define XFASTCONV_CONTROL_BITS_DEPTHWISE_DATA        32
#define XFASTCONV_CONTROL_ADDR_ZP_IN_DATA            0x88
#define XFASTCONV_CONTROL_BITS_ZP_IN_DATA            32
#define XFASTCONV_CONTROL_ADDR_ZP_OUT_DATA           0x90
#define XFASTCONV_CONTROL_BITS_ZP_OUT_DATA           32
#define XFASTCONV_CONTROL_ADDR_CLIP_DATA             0x98
#define XFASTCONV_CONTROL_BITS_CLIP_DATA             32
#define XFASTCONV_CONTROL_ADDR_LUT_OFFSET_DATA       0xa0
#define XFASTCONV_CONTROL_BITS_LUT_OFFSET_DATA       32
#define XFASTCONV_CONTROL_ADDR_OVERLAP_V_DATA        0xa8
#define XFASTCONV_CONTROL_BITS_OVERLAP_V_DATA        32
#define XFASTCONV_CONTROL_ADDR_RGB_TRACE_V_DATA      0xb0
#define XFASTCONV_CONTROL_BITS_RGB_TRACE_V_DATA      32
#define XFASTCONV_CONTROL_ADDR_PREFETCH_INPUT_V_DATA 0xb8
#define XFASTCONV_CONTROL_BITS_PREFETCH_INPUT_V_DATA 32
