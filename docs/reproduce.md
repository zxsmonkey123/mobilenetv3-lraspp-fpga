# 复现板测

从 [v2.0 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v2.0) 下载主交付包 `mobilenetv3-ax7021b-v2.0.zip` 解压到 `release/mobilenetv3-ax7021b`（如需同板回退对照，另下载同一 Release 中的 `mobilenetv3-ax7021b-baseline.zip` 解压到 `release/mobilenetv3-ax7021b-baseline`）。切换固件或 bitstream 时先运行完整上板流程，再使用驻留换模。用 `--verify-package` 检查清单中的 SHA-256，完全离线。验证、单图、批测和长测从仓库根目录执行。

合成单图使用 [首页上板命令](../README.md#快速上板)。运行器校对板端 logits、掩膜和逐层 trace。合成图检查数据路径和数值一致性。

使用 BDD100K 输入和对应的定点参考时，将 `--baseline` 和 `--reference` 分别指向按模型文档生成的目录。两者须使用相同的帧顺序，且 `--package` 中的模型权重哈希须与 `--reference` 匹配（自训新权重请先按 [构建文档](build.md#ddr-模型程序与权重替换) 运行 `tools/package_release.py pack-model` 装配配套交付包）。

~~~powershell
$python = 'python'
$port = 'COM5'
$package = 'release/mobilenetv3-ax7021b'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
foreach ($mode in 'smoke','batch','long') {
    & $python tools/run_board.py --package $package --port $port --mode $mode --baseline 'C:/path/to/baseline' --reference 'C:/path/to/reference' --out "runs/$($mode)_$stamp"
    if ($LASTEXITCODE) { throw "Board test failed: $mode" }
}
~~~

异步掩膜和四组融合默认启用。用 `--no-stem-fused`、`--no-line-fused`、`--no-line13-fused` 和 `--no-line18-fused` 分别关闭 op 2→3、10→11、13→14 和 18→19。添加 `--serial` 可执行串行对照。长测先预热 100 张并运行约 60 秒，末帧进行 CRC 和逐字节对照。固定 100 张批测逐张对照。板上运行期间保持 JTAG 和 UART 独占，关闭占用串口的终端。

按 [BDD100K 数据准备步骤](../README.md#获取与整理-bdd100k-数据集) 准备数据，再按 [模型文档](../models/README.md) 生成同规格参考。重建候选的同板 A/B 验收使用 `scripts/test_stem_ab.ps1`，参数见 [构建文档](build.md)。单图合成验证可直接使用签核包中的输入和参考。

`evidence/` 保存历次硬件基线、融合对照与最新首层流水化的签核与验收证据，最新证据索引见 [验收证据索引](../evidence/v1.8/README.md)。回退时用 `--package release/mobilenetv3-ax7021b-baseline` 完整加载基线签核包。板测口径见 [验收数据](benchmarks.md)。`runs/` 保存新运行结果。`release/` 在 Git 忽略范围内。
