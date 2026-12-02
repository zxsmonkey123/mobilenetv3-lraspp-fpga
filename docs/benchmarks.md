# v1.1 验收数据

## 板端吞吐与延迟

- PL 以 125 MHz 运行。长测用时 60.032012 秒，完成 1,557 帧，持续吞吐 25.936 FPS，零丢帧、零乱序。
- 出帧间隔 P50/P95 为 38.555/38.557 ms，单帧延迟 P50/P95 为 45.363/45.365 ms。
- 冻结首图的 113 个节点逐字节一致，长测末帧 DDR 回读一致。

[首图记录](../evidence/board/smoke/performance.json) · [长测记录](../evidence/board/long/performance.json)

## BDD100K 分割精度

BDD100K val 1,000 张图评估中，FP32 mIoU 为 73.996%，C 定点 INT8 mIoU 为 73.801%，下降 0.195 个百分点。INT8 行人 IoU 为 27.283%。

[FP32 结果](../evidence/accuracy/fp32_metrics.json) · [INT8 结果](../evidence/accuracy/int8_metrics.json) · [ARM 定点一致性](../evidence/accuracy/arm_equivalence.json)

## 125 MHz 时序与资源

独立复签 WNS 为 +0.008 ns，WHS 为 +0.041 ns，关键 DRC 为 0。资源占用为 44,768 LUT、37,531 FF、125 BRAM Tile 和 207 DSP。冻结图和扰动参数通过 C/RTL 协同仿真。

[签核结果](../evidence/timing/signoff_pass.txt) · [时序报告](../evidence/timing/final_timing.rpt) · [资源报告](../evidence/timing/final_utilization.rpt) · [协同仿真](../evidence/simulation/fastconv_cosim.rpt)

## 计时口径

单帧计时从已缩放的 320×576 RGB 在板端 DDR 就绪开始，到分割掩膜写回 DDR 为止。JPEG 解码、缩放、JTAG 装载与回读以及 CRC/UART 位于计时区间之外。出帧间隔按相邻掩膜完成时间计算，持续吞吐按长测完成帧数除以墙钟时间计算。
