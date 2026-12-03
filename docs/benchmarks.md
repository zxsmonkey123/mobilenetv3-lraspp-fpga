# 板端验收数据

## v1.8 验收数据

### 运行环境与发布产物

| 项目 | 配置 |
|---|---|
| 板卡与 FPGA | ALINX AX7021B，XC7Z020（Vivado 器件型号为 `xc7z020clg484-2`） |
| FPGA 逻辑时钟 | 125 MHz |
| 模型与数据类型 | MobileNetV3-Small + LR-ASPP，INT8 定点推理 |
| 输入图像 | 320 × 576 × 3，RGB，每通道 8 位 |
| 模型输出 | 40 × 72 × 4，四个类别的量化分数（logits） |
| 最终分割掩膜 | 320 × 576，每像素一个 8 位类别编号 |

尺寸按「高 × 宽 × 通道」书写。首层重叠执行 RGB 读入与双像素组窗，并把卷积激活直接写入下一层的深度卷积行缓冲（op 2→3）。其余融合路径为 op 10→11、13→14 和 18→19。异步掩膜生成与下一帧卷积重叠，长测最多有两帧同时在处理。 [发布清单](../evidence/v1.8/manifest.json) · [长测调度记录](../evidence/v1.8/long/performance.json) · [首层 C/RTL 仿真](../evidence/v1.8/stem_cosim.rpt)

发布 ZIP 内的 bitstream、HDF、DDR 算子程序和权重与实测清单的 SHA-256 一致。发布版 ARM 固件（ELF）移除了调试节，文件哈希随之变化。入口地址、装载段布局及装载内容与实测 ELF 一致。 [GitHub v1.8 发布附件](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.8) · [原实测清单](../evidence/v1.8/board_tested_manifest.json) · [ELF 装载段校验](../evidence/v1.8/firmware_load_equivalence.json)

### 实板速度

P50 是中位数，P95 是 95% 的样本不超过的数值。从原始逐帧记录按最近秩法复算，将耗时从小到大排序后，取第 ⌈样本数 × 百分位⌉ 个值。毫秒保留三位小数，长测总时间以秒表示，保留记录中的微秒精度。 [原始逐帧计时](../evidence/v1.8/long/long_latency_us.bin) · [计时字段及汇总](../evidence/v1.8/long/performance.json)

| 指标 | v1.8 长测 |
|---|---:|
| 持续处理速度 | **30.183 FPS** |
| 长测规模 | 60.033805 秒完成 1,812 帧 |
| 长测平均每帧占用时间 | 33.131 ms |
| 相邻两次出帧间隔（P50 / P95） | 33.130 / 33.134 ms |
| 单张图处理延迟（P50 / P95） | 38.209 / 38.213 ms |
| 相对 30 FPS 目标的余量 | +0.183 FPS（约 +0.61%） |

- **长测平均每帧占用时间**等于长测总时间除以完成帧数，计入最后一帧排空。持续处理速度取其倒数，即完成帧数除以长测总秒数。
- **相邻两次出帧间隔**是相邻两张掩膜写回完成的时间差，首帧没有上一帧，因此共计 1,811 个间隔。
- **单张图处理延迟**是同一张图从已缩放的输入在板端内存（DDR）就绪、开始处理，到掩膜写回 DDR 的时间，共计 1,812 个样本。异步流水能重叠相邻帧的工作，因此单张图延迟与平均每帧占用时间可以不同。

长测先预热 100 帧，再循环处理预先装入板端内存的固定 100 张图像。预热、主机 JPEG 解码和缩放、JTAG 装载和读回，以及计时结束后的 CRC 校验和 UART 串口输出均在长测计时范围外。固定 100 张批测只遍历输入一轮，每张输出都读回并比较。批测总耗时包含板端逐帧 CRC 和 UART 输出，两轮分别为 3.684027 秒和 3.684074 秒。 [长测 UART 记录](../evidence/v1.8/long/uart.log) · [批测一](../evidence/v1.8/batch_01/performance.json) · [批测二](../evidence/v1.8/batch_02/performance.json)

| 同板对照 | 长测规模 | 持续处理速度 | 长测平均每帧占用时间 | 出帧间隔 P50 / P95（ms） | 单张图延迟 P50 / P95（ms） |
|---|---|---:|---:|---:|---:|
| [v1.7 前测](../evidence/v1.8/v1.7_before/performance.json) | 60.013739 秒，1,708 帧 | 28.460 FPS | 35.137 ms | 35.135 / 35.143 | 42.222 / 42.232 |
| [仅重叠 RGB 读入与组窗](../evidence/v1.8/stem_read_overlap_long/performance.json) | 60.017928 秒，1,771 帧 | 29.508 FPS | 33.889 ms | 33.888 / 33.892 | 39.725 / 39.729 |
| [v1.8，增加首层直写行缓冲](../evidence/v1.8/long/performance.json) | 60.033805 秒，1,812 帧 | **30.183 FPS** | **33.131 ms** | 33.130 / 33.134 | 38.209 / 38.213 |
| [v1.7 后测](../evidence/v1.8/v1.7_after/performance.json) | 60.016716 秒，1,708 帧 | 28.459 FPS | 35.139 ms | 35.136 / 35.144 | 42.225 / 42.235 |

### 分割准确度

主机端的 C 定点 INT8 实现在 BDD100K 验证集（val）1,000 张图上评估了发布包使用的同一套权重。每类交并比（IoU）是该类预测像素与标注像素的交集除以并集，忽略标号 255。对四类 IoU 取算术平均得到 mIoU。下表从评估记录的混淆矩阵复算，单位为百分比。 [含模型哈希和混淆矩阵的评估记录](../evidence/v1.4/reference/int8_metrics.json)

| 指标 | C 定点 INT8 |
|---|---:|
| 四类平均交并比（mIoU） | **76.1048%** |
| 其他（Other）IoU | 95.2900% |
| 道路（Road）IoU | 91.2830% |
| 车辆（Vehicle）IoU | 83.2651% |
| 行人（Pedestrian）IoU | 34.5810% |

### 实板结果校验

板测通过 JTAG 将硬件结果从板端内存读回，与对应的 C 定点参考逐字节比较。 [板测复现命令](reproduce.md) · [证据索引](../evidence/v1.8/README.md)

| 验证项目 | 结果 |
|---|---|
| [随包合成首图](../evidence/v1.8/smoke/performance.json) | 113/113 个中间节点逐字节一致，最终类别分数与掩膜也逐字节一致。 |
| [固定批测第一轮](../evidence/v1.8/batch_01/performance.json) · [第二轮](../evidence/v1.8/batch_02/performance.json) | 每轮各 100 张，100/100 张的类别分数和掩膜均与参考逐字节一致。 |
| [持续长测](../evidence/v1.8/long/performance.json) | 提交和完成均为 1,812 帧，零丢帧、零乱序。最后一帧的类别分数和掩膜从板端内存读回后，与参考结果逐字节一致，且与 UART 记录的 CRC 相符。 |
| [换入扰动模型](../evidence/v1.8/reload_perturbed/performance.json) · [换回发布模型](../evidence/v1.8/reload_frozen/performance.json) | 保持硬件配置驻留，两次换模后的首图各有 113/113 个节点逐字节一致，最终类别分数和掩膜也通过对应参考校验。 |

### 时序检查

Vivado 2018.3 在 125 MHz 下完成独立复签。WNS 和 WHS 分别给出建立和保持检查的最小裕量。TNS 和 THS 分别汇总未满足的建立和保持时序。 [独立签核摘要](../evidence/v1.8/signoff_pass.txt) · [Vivado 时序报告](../evidence/v1.8/final_timing.rpt) · [布线报告](../evidence/v1.8/final_route_status.rpt)

| 指标 | 结果 |
|---|---:|
| 建立时间裕量（WNS） | +0.007 ns |
| 保持时间裕量（WHS） | +0.011 ns |
| 建立时间总负裕量（TNS） | 0.000 ns |
| 保持时间总负裕量（THS） | 0.000 ns |
| 关键设计规则问题（DRC） | 0 项 |
| 布线错误 | 0 条网络 |

### FPGA 资源

| 资源 | 已用 | 器件总量 | 占用率 |
|---|---:|---:|---:|
| 查找表（LUT） | 47,134 | 53,200 | 88.60% |
| 触发器（FF） | 38,480 | 106,400 | 36.17% |
| 片上块存储（BRAM Tile） | 131.5 | 140 | 93.93% |
| 专用乘加单元（DSP） | 214 | 220 | 97.27% |
| 逻辑切片（Slice） | 13,294 | 13,300 | 99.95% |

占用率为已用数量除以器件总量，保留两位小数，与 Vivado 报告一致。 [Vivado 资源报告](../evidence/v1.8/final_utilization.rpt)

### 未测与原始数据范围

功耗、能效（每帧能量或 FPS/W）和板卡温度均未测。长测保存逐帧计时和顺序，逐字节回读校验覆盖末帧。长测其余帧的类别分数和掩膜没有全量回读记录。 [逐帧计时文件](../evidence/v1.8/long/long_latency_us.bin) · [末帧回读结果](../evidence/v1.8/long/performance.json)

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
