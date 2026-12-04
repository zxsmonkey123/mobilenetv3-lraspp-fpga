# 复现板测

从 [v2.0 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v2.0) 下载主交付包 `mobilenetv3-ax7021b-v2.0.zip` 解压到 `release/mobilenetv3-ax7021b`。切换固件或 bitstream 时先运行完整上板流程，再使用驻留换模。用 `--verify-package` 检查清单中的 SHA-256，完全离线。验证、单图、批测和长测从仓库根目录执行。

合成单图使用 [首页上板命令](../README.md#快速上板)。运行器校对板端 logits、掩膜和逐层 trace。合成图检查数据路径和数值一致性。

重建验收按 [README 板测流程](../README.md#4-ax7021b-实板验收) 运行一次 `scripts/test_stem.ps1`。固定批测输入与 C 定点参考须使用相同帧顺序，候选包的权重及 `program.bin` 哈希须与参考匹配。运行目录中的 `release_pass.txt` 表示整轮通过。

异步掩膜和四组融合默认启用。用 `--no-stem-fused`、`--no-line-fused`、`--no-line13-fused` 和 `--no-line18-fused` 分别关闭 op 2→3、10→11、13→14 和 18→19。添加 `--serial` 可执行串行对照。长测先预热 100 张并运行约 60 秒，末帧进行 CRC 和逐字节对照。固定 100 张批测逐张对照。板上运行期间保持 JTAG 和 UART 独占，关闭占用串口的终端。

按 [BDD100K 数据准备步骤](../README.md#获取与整理-bdd100k-数据集) 准备数据，再按 [模型文档](../models/README.md) 生成同规格参考。单图合成验证可直接使用签核包中的输入和参考。

`evidence/` 保存历次硬件基线、融合对照与最新首层流水化的签核与验收证据，最新证据索引见 [验收证据索引](../evidence/v1.8/README.md)。板测口径见 [验收数据](benchmarks.md)。`runs/` 保存新运行结果。`release/` 在 Git 忽略范围内。
