# v2.2 实板验收

[清单](manifest.json) 给出固件、bitstream、HDF、模型、合成首图和固定百图输入的 SHA-256。各次 performance.json 的运行件摘要可与清单交叉核对。验收使用 125 MHz、预取掩码 31、附加融合掩码 63、depthwise 预取掩码 255 和 `--pair28 6`。

| 输入 | 逐字节检查 | 记录 |
|---|---|---|
| 合成 RGB | 113/113 节点及最终输出 | [首图](smoke/performance.json) |
| 固定百图 | 100/100 帧 logits 和 mask | [批测](batch/performance.json) · [帧明细](batch/frames.json) |
| 循环百图 | 三次均无丢帧、乱序，末帧 logits 和 mask 一致 | [长测一](long1/performance.json) · [长测二](long2/performance.json) · [长测三](long3/performance.json) |

[主机定点精度](reference/int8_metrics.json) 与 [主机等价性](reference/arm_equivalence.json) 分开记录。时序目录保存签核摘要、利用率、时序、约束覆盖与布线状态，报告省略主机名和本机命令路径。原始图像与完整 DDR 转储由读者在本地生成。

[统计方法](../docs/benchmarks.md) · [复现步骤](../docs/reproduce.md)
