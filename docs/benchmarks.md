# 板端验收数据

## v1.8 验收数据

| 同板长测 | 墙钟 ms/帧 | FPS |
|---|---:|---:|
| [v1.7 前测](../evidence/v1.8/v1.7_before/performance.json) | 35.137 | 28.460 |
| [仅重叠 RGB 读入与组窗](../evidence/v1.8/stem_read_overlap_long/performance.json) | 33.889 | 29.508 |
| [v1.8，另加首层直写行缓冲](../evidence/v1.8/long/performance.json) | **33.131** | **30.183** |
| [v1.7 后测](../evidence/v1.8/v1.7_after/performance.json) | 35.139 | 28.459 |

v1.8 在 60.033805 s 完成 1,812 帧，包含末帧排空，零丢帧、零乱序，末帧 DDR 回读一致。出帧间隔 P50/P95 为 33.130/33.134 ms，单帧延迟 P50/P95 为 38.209/38.213 ms。

125 MHz 独立复签 WNS +0.007 ns、WHS +0.011 ns、关键 DRC 0，使用 47,134 LUT、38,480 FF、214/220 DSP、131.5/140 BRAM Tile 和 13,294/13,300 Slice。首图 113/113 个节点、两轮固定 100 张均逐字节一致。驻留换模及换回冻结模型均通过首图校验。 [签核](../evidence/v1.8/signoff_pass.txt) · [资源](../evidence/v1.8/final_utilization.rpt) · [首图](../evidence/v1.8/smoke/performance.json) · [批测一](../evidence/v1.8/batch_01/performance.json) · [批测二](../evidence/v1.8/batch_02/performance.json) · [换模](../evidence/v1.8/reload_perturbed/performance.json) · [换回](../evidence/v1.8/reload_frozen/performance.json)

v1.8 沿用同一冻结 INT8 模型。BDD100K val 1,000 张上的 C 定点 mIoU 为 76.1048%，行人 IoU 为 34.5810%。 [模型评估](../evidence/v1.4/reference/int8_metrics.json) · [证据索引](../evidence/v1.8/README.md)

## v1.7 验收数据

125 MHz 独立复签 WNS +0.107 ns、WHS +0.034 ns，关键 DRC 为 0。整板使用 47,004 LUT、38,032 FF、131.5 BRAM Tile 和 213/220 DSP。 [独立复签](../evidence/v1.7/signoff_pass.txt) · [资源报告](../evidence/v1.7/final_utilization.rpt) · [签核包清单](../evidence/v1.7/manifest.json) · [卷积 C/RTL 协同仿真](../evidence/v1.7/fusion_cosim_excerpt.log) · [旁路池化仿真](../evidence/v1.7/pool_cosim.log)

以下对照均启用异步掩膜、op 2→3 和 op 10→11，采用相同模型与输入顺序。

| 同板长测 | op 13→14 | op 18→19 | 持续吞吐 |
|---|---|---|---:|
| [v1.6 基线](../evidence/v1.7/baseline_long/performance.json) | — | — | 28.004 FPS |
| [v1.7 两组关闭](../evidence/v1.7/off_long/performance.json) | 关 | 关 | 27.997 FPS |
| [v1.7 仅启用 13→14](../evidence/v1.7/only13_long/performance.json) | 开 | 关 | 28.219 FPS |
| [v1.7 仅启用 18→19](../evidence/v1.7/only18_long/performance.json) | 关 | 开 | 28.234 FPS |
| [v1.7 双融合开启](../evidence/v1.7/both_long/performance.json) | 开 | 开 | **28.459 FPS** |

组合版在 60.016243 s 内完成 1,708 帧，墙钟均值 35.138 ms/帧，比同板 v1.6 基线净省 0.570 ms/帧。出帧间隔 P50/P95 为 35.136/35.144 ms，单帧延迟 P50/P95 为 42.225/42.235 ms。长测含末帧排空，零丢帧、零乱序，末帧 DDR 回读逐字节一致。

首图 113/113 个节点逐字节一致。两轮独立重载的固定 100 张批测中，logits 和掩膜均逐字节一致。驻留换模及换回冻结模型的首图校验均通过。 [首图](../evidence/v1.7/both_smoke/performance.json) · [批测一](../evidence/v1.7/both_batch_01/performance.json) · [批测二](../evidence/v1.7/both_batch_02/performance.json) · [驻留换模](../evidence/v1.7/reload_smoke/performance.json) · [换回冻结模型](../evidence/v1.7/frozen_smoke/performance.json)

## v1.6 验收数据

v1.6 将 SE 门控从 32 位改为 64 位、8 lane 连续 burst。两组融合均开启。125 MHz 独立复签 WNS +0.023 ns、WHS +0.050 ns、关键 DRC 0。整板使用 46,144 LUT、37,667 FF、131.5 BRAM Tile 和 213 DSP。 [独立复签](../evidence/v1.6/signoff_pass.txt) · [资源报告](../evidence/v1.6/final_utilization.rpt) · [门控 C/RTL](../evidence/v1.6/gate_cosim_excerpt.log)

| 同板 A/B | v1.5 | v1.6 |
|---|---:|---:|
| 门控批测均值 | 3.828 ms | 2.024 ms |
| 长测墙钟 / 完成帧 | 60.021436 s / 1,600 | 60.025736 s / 1,681 |
| 持续吞吐 | 26.657 FPS | **28.005 FPS** |
| 墙钟每帧 | 37.513 ms | **35.708 ms** |
| 出帧间隔 P50 / P95 | 37.512 / 37.519 ms | 35.707 / 35.714 ms |
| 单帧延迟 P50 / P95 | 44.615 / 44.625 ms | 42.795 / 42.804 ms |

两组使用相同的模型、输入序列和异步调度。v1.6 首图 113 个节点和两轮独立重载的固定 100 张 logits、掩膜逐字节一致。长测含末帧排空，零丢帧、零乱序，末帧 DDR 回读一致。 [v1.5 对照](../evidence/v1.6/baseline_long/performance.json) · [v1.6 长测](../evidence/v1.6/long/performance.json) · [首图](../evidence/v1.6/smoke/performance.json) · [批测一](../evidence/v1.6/batch_01/performance.json) · [批测二](../evidence/v1.6/batch_02/performance.json)

## v1.5 验收数据

v1.5 更新空间算子复位接线、ARM 算子派发及缓存交接，并保留 v1.4 重训模型。125 MHz 独立复签 WNS +0.126 ns、WHS +0.027 ns、关键 DRC 0、DSP 207/220。发布宏下的 fastconv 源码与已验收卷积 IP 等价。新一轮 fastconv C 仿真长时间未退出，整板重建沿用该 IP。 [复签记录](../evidence/v1.5/signoff_pass.txt) · [IP 等价核对](../evidence/v1.5/ip_equivalence.log)

首图 113/113 节点与固定 100 张 logits 和掩膜逐字节一致。两组融合均开启。异步长测 60.014713 秒完成 1,600 帧，持续 26.660 FPS，零丢帧、零乱序，末帧 DDR 回读一致。出帧间隔 P50/P95 为 37.508/37.516 ms，单帧延迟 P50/P95 为 44.611/44.618 ms。 [首图](../evidence/v1.5/smoke/performance.json) · [批测](../evidence/v1.5/batch/performance.json) · [长测](../evidence/v1.5/long/performance.json)

## v1.4 验收数据

v1.4 发布重训后的 INT8 模型，沿用 v1.3 的 bitstream、ELF 和 125 MHz 时序签核。新权重采用 66K 半监督训练的第 25 轮检查点，经 128 张训练图校准后导出。

## BDD100K 分割精度

两版使用同一份 1,000 张验证集及主机 C 定点引擎。

| 指标 | v1.3 INT8 | v1.4 INT8 | 提升（百分点） |
|---|---:|---:|---:|
| mIoU | 73.8008% | 76.1048% | +2.3039 |
| 行人 IoU | 27.2830% | 34.5810% | +7.2980 |

[v1.4 INT8 评分](../evidence/v1.4/reference/int8_metrics.json) · [v1.3 INT8 评分](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/blob/v1.3/evidence/accuracy/int8_metrics.json)

## 板端吞吐与延迟

125 MHz 下，长测在 60.016258 s 内完成 1,600 帧，持续吞吐 **26.659 FPS**。出帧间隔 P95 为 37.519 ms，单帧延迟 P95 为 44.621 ms。合成首图的 113/113 个节点及最终 logits、掩膜逐字节一致。固定 100 张批测为 100/100 一致。长测零丢帧、零乱序，末帧回读逐字节一致。

[首图](../evidence/v1.4/smoke/performance.json) · [批测](../evidence/v1.4/batch/performance.json) · [长测](../evidence/v1.4/long/performance.json)

## v1.3/v1.4 硬件基线

### 板端吞吐与延迟

同一套 bitstream 和 ELF 以 125 MHz 运行。两组均启用 op 10→11 融合及异步 maskpost。

| 指标 | op 2→3 开启 | op 2→3 关闭 |
|---|---:|---:|
| 完成帧数 / 墙钟 | 1,600 / 60.017457 s | 1,555 / 60.020038 s |
| 持续吞吐 | **26.659 FPS** | 25.908 FPS |
| 出帧间隔 P50 / P95 | 37.510 / 37.518 ms | 38.597 / 38.602 ms |
| 单帧延迟 P50 / P95 | 44.614 / 44.623 ms | 45.407 / 45.412 ms |

两组均零丢帧、零乱序，末帧 logits 与掩膜的 DDR 回读逐字节一致。开启后每帧减少 1,474,560 B 的 DDR 读写。[开启长测](../evidence/hardware/board/on_long/performance.json) · [关闭长测](../evidence/hardware/board/off_long/performance.json)

### 首图、批测与驻留换模

v1.3 交付包的合成首图通过 113/113 节点及最终 logits、掩膜的逐字节校验。固定 100 张批测的两轮均为 100/100 一致。驻留更换扰动模型及换回冻结模型均通过 113/113 首图校验。[交付包首图](../evidence/hardware/board/release_smoke/performance.json) · [批测一](../evidence/hardware/board/on_batch_01/performance.json) · [批测二](../evidence/hardware/board/on_batch_02/performance.json) · [扰动换模](../evidence/hardware/board/reload_smoke/performance.json) · [换回冻结模型](../evidence/hardware/board/frozen_reload/performance.json)

### BDD100K 分割精度

v1.3 交付包使用的冻结模型的 BDD100K val 1,000 张图中，FP32 mIoU 为 73.996%，C 定点 INT8 mIoU 为 73.801%，INT8 行人 IoU 为 27.283%。[FP32 结果](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/blob/v1.3/evidence/accuracy/fp32_metrics.json) · [INT8 结果](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/blob/v1.3/evidence/accuracy/int8_metrics.json)

### 125 MHz 时序与资源

独立复签 WNS 为 +0.036 ns，WHS 为 +0.042 ns，关键 DRC 为 0。使用 46,567 LUT、38,076 FF、126 BRAM Tile 和 207 DSP。[签核摘要](../evidence/hardware/timing/signoff_pass.txt) · [资源报告](../evidence/hardware/timing/final_utilization.rpt) · [卷积 C/RTL 协同仿真](../evidence/hardware/simulation/stem_cosim_excerpt.log)

### 计时口径

单帧计时从已缩放的 320×576 RGB 在 DDR 中就绪开始，到分割掩膜写回 DDR 为止。JPEG 解码、缩放、JTAG 装载与回读以及 CRC/UART 位于计时区间之外。出帧间隔按相邻掩膜完成时间计算。持续吞吐为长测完成帧数除以墙钟时间，墙钟包含末帧排空。
