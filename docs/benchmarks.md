# 验收数据

## v1.1 opt16 本地交付

- 125 MHz 长测 60.032012 秒，完成 1,557 帧，持续 25.936 FPS。出帧间隔 P50/P95 为 38.555/38.557 ms，单帧延迟为 45.363/45.365 ms。
- 冻结首图 113/113 节点逐字节一致。长测零丢帧、零乱序，末帧 DDR 回读一致。
- 独立复签 WNS +0.008 ns、WHS +0.041 ns、关键 DRC 0，使用 207 DSP。冻结图和扰动参数通过同一 RTL 的 C/RTL 协同仿真。

[首图](../evidence/board/opt16_dynamic/smoke/performance.json) · [长测](../evidence/board/opt16_dynamic/long/performance.json) · [签核](../evidence/timing/opt16_dynamic/signoff_pass.txt) · [协同仿真](../evidence/simulation/opt16_dynamic/fastconv_cosim.rpt)

## v1.0 opt15 line_016

- 125 MHz，融合开启持续 25.946 FPS（60.010188 秒、1,557 帧），同套 bitstream 与 ELF 关闭融合为 25.340 FPS。墙钟净省 0.921 ms/帧。
- 出帧间隔 P50/P95 为 38.541/38.546 ms，单帧延迟 P50/P95 为 45.348/45.352 ms。长测零丢帧、零乱序，末帧 DDR 回读逐字节一致。
- 两侧分别通过首图 113 节点和两轮固定 100 张复验。生产模式每帧实测少搬 1,658,880 B。
- 独立复签 WNS +0.010 ns，WHS +0.041 ns，关键 DRC 0，207 DSP、45,540 LUT、37,473 FF、126 BRAM Tile。

[开关实板原始记录](../evidence/board/opt15_line_016) · [复签证据](../evidence/timing/opt15_line_016)

## v1.0.0 opt14 历史基线

- 320×576 RGB 输入，板端从已缩放 RGB 在 DDR 就绪计时到分割掩膜写回。数据预装、JPEG 解码、上游缩放和 UART/JTAG 回读在该计时区间之外。
- 100 帧批测含逐帧 CRC/UART，两轮均为 23.189 FPS，输出每轮 100/100 逐字节匹配。首图 113 个逻辑节点全等。串行对照 100/100。
- 长测 60.019319 秒，完成 1,523 帧，持续 25.375163 FPS。出帧间隔 P95 39.411 ms，单帧延迟 P95 46.207 ms。丢帧和乱序均为 0，末帧 logits 和掩膜回读逐字节匹配。卷积及 AXI/DDR 均值 32.947 ms。
- 125 MHz 独立复签 WNS +0.048 ns，WHS +0.027 ns，关键 DRC 0。使用 44,352 LUT、36,147 FF、114 BRAM Tile、207 DSP。
- BDD100K val 1,000 张使用 C 定点评估。FP32 mIoU 73.996%，INT8 mIoU 73.801%，INT8 行人 IoU 27.283%。分割精度与实板逐字节一致性是两个不同的验收指标。

[板测记录](../evidence/board) · [精度记录](../evidence/accuracy) · [时序报告](../evidence/timing)

## 发布目录复跑

2026-12-01 直接使用发布目录的配套文件，在同一块 AX7021B 完成合成首图 113 节点逐字节对照、固定 100 张全等和约 60 秒长测。长测完成 1,523 帧、25.37495 FPS，末帧逐字节一致，无丢帧、无乱序。

[合成单图](../evidence/board/release_smoke/performance.json) · [100 张批测](../evidence/board/release_batch/performance.json) · [长测](../evidence/board/release_long/performance.json)

## v1.0 交付包上板复验

包内合成图 smoke 通过 113/113 节点及最终 logits、掩膜的逐字节校验。固定 100 张批测 100/100 一致，含 CRC/UART 为 23.664 FPS。异步长测 60.009805 秒，完成 1,557 帧，持续 25.946 FPS，丢帧和乱序均为 0，末帧 DDR 回读逐字节一致。板测记录的 bitstream 和 ELF 哈希均与 v1.0 发布清单一致。

[改名后合成图](../evidence/board/package_v1.0/smoke_v1.0/performance.json) · [固定批测](../evidence/board/package_v1.0/batch/performance.json) · [长测](../evidence/board/package_v1.0/long/performance.json)
