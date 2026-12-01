// ==============================================================
// File generated on Sun Nov 29 15:56:40 +0800 2026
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
// 0x10 : Data signal of a_V
//        bit 31~0 - a_V[31:0] (Read/Write)
// 0x14 : reserved
// 0x18 : Data signal of b_V
//        bit 31~0 - b_V[31:0] (Read/Write)
// 0x1c : reserved
// 0x20 : Data signal of out_V
//        bit 31~0 - out_V[31:0] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of resize
//        bit 31~0 - resize[31:0] (Read/Write)
// 0x2c : reserved
// 0x30 : Data signal of count
//        bit 31~0 - count[31:0] (Read/Write)
// 0x34 : reserved
// 0x38 : Data signal of za
//        bit 31~0 - za[31:0] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of zb
//        bit 31~0 - zb[31:0] (Read/Write)
// 0x44 : reserved
// 0x48 : Data signal of zo
//        bit 31~0 - zo[31:0] (Read/Write)
// 0x4c : reserved
// 0x50 : Data signal of ma
//        bit 31~0 - ma[31:0] (Read/Write)
// 0x54 : reserved
// 0x58 : Data signal of mb
//        bit 31~0 - mb[31:0] (Read/Write)
// 0x5c : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XSPATIALOPS_CONTROL_ADDR_AP_CTRL     0x00
#define XSPATIALOPS_CONTROL_ADDR_GIE         0x04
#define XSPATIALOPS_CONTROL_ADDR_IER         0x08
#define XSPATIALOPS_CONTROL_ADDR_ISR         0x0c
#define XSPATIALOPS_CONTROL_ADDR_A_V_DATA    0x10
#define XSPATIALOPS_CONTROL_BITS_A_V_DATA    32
#define XSPATIALOPS_CONTROL_ADDR_B_V_DATA    0x18
#define XSPATIALOPS_CONTROL_BITS_B_V_DATA    32
#define XSPATIALOPS_CONTROL_ADDR_OUT_V_DATA  0x20
#define XSPATIALOPS_CONTROL_BITS_OUT_V_DATA  32
#define XSPATIALOPS_CONTROL_ADDR_RESIZE_DATA 0x28
#define XSPATIALOPS_CONTROL_BITS_RESIZE_DATA 32
#define XSPATIALOPS_CONTROL_ADDR_COUNT_DATA  0x30
#define XSPATIALOPS_CONTROL_BITS_COUNT_DATA  32
#define XSPATIALOPS_CONTROL_ADDR_ZA_DATA     0x38
#define XSPATIALOPS_CONTROL_BITS_ZA_DATA     32
#define XSPATIALOPS_CONTROL_ADDR_ZB_DATA     0x40
#define XSPATIALOPS_CONTROL_BITS_ZB_DATA     32
#define XSPATIALOPS_CONTROL_ADDR_ZO_DATA     0x48
#define XSPATIALOPS_CONTROL_BITS_ZO_DATA     32
#define XSPATIALOPS_CONTROL_ADDR_MA_DATA     0x50
#define XSPATIALOPS_CONTROL_BITS_MA_DATA     32
#define XSPATIALOPS_CONTROL_ADDR_MB_DATA     0x58
#define XSPATIALOPS_CONTROL_BITS_MB_DATA     32

