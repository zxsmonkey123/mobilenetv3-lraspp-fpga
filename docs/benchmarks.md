# v1.3 验收数据

## 板端吞吐与延迟

同一套 bitstream 和 ELF 以 125 MHz 运行。两组均启用 op 10→11 融合及异步 maskpost。

| 指标 | op 2→3 开启 | op 2→3 关闭 |
|---|---:|---:|
| 完成帧数 / 墙钟 | 1,600 / 60.017457 s | 1,555 / 60.020038 s |
| 持续吞吐 | **26.659 FPS** | 25.908 FPS |
| 出帧间隔 P50 / P95 | 37.510 / 37.518 ms | 38.597 / 38.602 ms |
| 单帧延迟 P50 / P95 | 44.614 / 44.623 ms | 45.407 / 45.412 ms |

两组均零丢帧、零乱序，末帧 logits 与掩膜的 DDR 回读逐字节一致。开启后每帧减少 1,474,560 B 的 DDR 读写。[开启长测](../evidence/opt18-r4/board/on_long/performance.json) · [关闭长测](../evidence/opt18-r4/board/off_long/performance.json)

## 首图、批测与驻留换模

v1.3 交付包的合成首图通过 113/113 节点及最终 logits、掩膜的逐字节校验。固定 100 张批测的两轮均为 100/100 一致。驻留更换扰动模型及换回冻结模型均通过 113/113 首图校验。[交付包首图](../evidence/opt18-r4/board/release_smoke/performance.json) · [批测一](../evidence/opt18-r4/board/on_batch_01/performance.json) · [批测二](../evidence/opt18-r4/board/on_batch_02/performance.json) · [扰动换模](../evidence/opt18-r4/board/reload_smoke/performance.json) · [换回冻结模型](../evidence/opt18-r4/board/frozen_reload/performance.json)

## BDD100K 分割精度

交付包沿用同一组 INT8 权重。冻结模型的 BDD100K val 1,000 张图中，FP32 mIoU 为 73.996%，C 定点 INT8 mIoU 为 73.801%，INT8 行人 IoU 为 27.283%。[FP32 结果](../evidence/accuracy/fp32_metrics.json) · [INT8 结果](../evidence/accuracy/int8_metrics.json)

## 125 MHz 时序与资源

独立复签 WNS 为 +0.036 ns，WHS 为 +0.042 ns，关键 DRC 为 0。使用 46,567 LUT、38,076 FF、126 BRAM Tile 和 207 DSP。[签核摘要](../evidence/opt18-r4/timing/signoff_pass.txt) · [资源报告](../evidence/opt18-r4/timing/final_utilization.rpt) · [卷积 C/RTL 协同仿真](../evidence/opt18-r4/simulation/stem_cosim_excerpt.log)

## 计时口径

单帧计时从已缩放的 320×576 RGB 在 DDR 中就绪开始，到分割掩膜写回 DDR 为止。JPEG 解码、缩放、JTAG 装载与回读以及 CRC/UART 位于计时区间之外。出帧间隔按相邻掩膜完成时间计算。持续吞吐为长测完成帧数除以墙钟时间，墙钟包含末帧排空。
