// ==============================================================
// File generated on Sat Nov 28 22:59:53 +0800 2026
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
// 0x18 : Data signal of gates_V
//        bit 31~0 - gates_V[31:0] (Read/Write)
// 0x1c : reserved
// 0x20 : Data signal of output_V
//        bit 31~0 - output_V[31:0] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of pixels
//        bit 31~0 - pixels[31:0] (Read/Write)
// 0x2c : reserved
// 0x30 : Data signal of words
//        bit 31~0 - words[31:0] (Read/Write)
// 0x34 : reserved
// 0x38 : Data signal of pool
//        bit 31~0 - pool[31:0] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of za
//        bit 31~0 - za[31:0] (Read/Write)
// 0x44 : reserved
// 0x48 : Data signal of zb
//        bit 31~0 - zb[31:0] (Read/Write)
// 0x4c : reserved
// 0x50 : Data signal of zo
//        bit 31~0 - zo[31:0] (Read/Write)
// 0x54 : reserved
// 0x58 : Data signal of mul
//        bit 31~0 - mul[31:0] (Read/Write)
// 0x5c : reserved
// 0x60 : Data signal of shift
//        bit 31~0 - shift[31:0] (Read/Write)
// 0x64 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XCHANNELGATE_CONTROL_ADDR_AP_CTRL       0x00
#define XCHANNELGATE_CONTROL_ADDR_GIE           0x04
#define XCHANNELGATE_CONTROL_ADDR_IER           0x08
#define XCHANNELGATE_CONTROL_ADDR_ISR           0x0c
#define XCHANNELGATE_CONTROL_ADDR_INPUT_V_DATA  0x10
#define XCHANNELGATE_CONTROL_BITS_INPUT_V_DATA  32
#define XCHANNELGATE_CONTROL_ADDR_GATES_V_DATA  0x18
#define XCHANNELGATE_CONTROL_BITS_GATES_V_DATA  32
#define XCHANNELGATE_CONTROL_ADDR_OUTPUT_V_DATA 0x20
#define XCHANNELGATE_CONTROL_BITS_OUTPUT_V_DATA 32
#define XCHANNELGATE_CONTROL_ADDR_PIXELS_DATA   0x28
#define XCHANNELGATE_CONTROL_BITS_PIXELS_DATA   32
#define XCHANNELGATE_CONTROL_ADDR_WORDS_DATA    0x30
#define XCHANNELGATE_CONTROL_BITS_WORDS_DATA    32
#define XCHANNELGATE_CONTROL_ADDR_POOL_DATA     0x38
#define XCHANNELGATE_CONTROL_BITS_POOL_DATA     32
#define XCHANNELGATE_CONTROL_ADDR_ZA_DATA       0x40
#define XCHANNELGATE_CONTROL_BITS_ZA_DATA       32
#define XCHANNELGATE_CONTROL_ADDR_ZB_DATA       0x48
#define XCHANNELGATE_CONTROL_BITS_ZB_DATA       32
#define XCHANNELGATE_CONTROL_ADDR_ZO_DATA       0x50
#define XCHANNELGATE_CONTROL_BITS_ZO_DATA       32
#define XCHANNELGATE_CONTROL_ADDR_MUL_DATA      0x58
#define XCHANNELGATE_CONTROL_BITS_MUL_DATA      32
#define XCHANNELGATE_CONTROL_ADDR_SHIFT_DATA    0x60
#define XCHANNELGATE_CONTROL_BITS_SHIFT_DATA    32

