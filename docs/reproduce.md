# 复现板测

v1.4 交付包沿用 v1.3 的 bitstream、ELF 和 PS7 初始化，搭配通过实板回归的 v1.4 重训模型的 INT8 权重。用 `--verify-package` 检查清单中的 SHA-256，完全离线。验证、单图、批测和长测从仓库根目录执行。

合成单图使用 `README.md` 中的命令。运行器校对板端 logits、掩膜和逐层 trace。合成图检查数据路径和数值一致性。

使用 BDD100K 输入和对应的定点参考时，将 `--baseline` 和 `--reference` 分别指向按模型文档生成的目录。两者须使用相同的帧顺序。

~~~powershell
$python = 'python'
$port = 'COM5'
$package = 'release/mobilenetv3-ax7021b-v1.4'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
foreach ($mode in 'smoke','batch','long') {
    & $python tools/run_board.py --package $package --port $port --mode $mode --baseline 'C:/path/to/baseline' --reference 'C:/path/to/reference' --out "runs/$($mode)_$stamp"
    if ($LASTEXITCODE) { throw "Board test failed: $mode" }
}
~~~

异步掩膜、op 2→3 和 op 10→11 融合默认启用。用 `--no-stem-fused` 单独关闭 op 2→3。用 `--no-line-fused` 单独关闭 op 10→11。添加 `--serial` 可执行串行对照。长测先预热 100 张并运行约 60 秒，末帧进行 CRC 和逐字节对照。固定 100 张批测逐张对照。板上运行期间保持 JTAG 和 UART 独占，关闭占用串口的终端。

外部用户按 BDD100K 的获取方式准备数据，并按模型文档重新生成同规格参考。单图合成验证可直接使用 Release。

`evidence/hardware/` 保存 v1.3/v1.4 硬件基线的签核、仿真和融合对照。板测结果见 [v1.4 验收数据](benchmarks.md)。`runs/` 保存新运行结果。`release/` 在 Git 忽略范围内。

## GitHub 发布

把源码、文档和 evidence 目录提交到 Git 仓库，在对应提交上打与交付包对应的版本标签。将 release 目录中的 ZIP 和同名 .zip.sha256 作为 GitHub Release 附件。发布说明链接本版本的 README 和验收记录。发布前确认源码、板级 IP、模型权重和二进制产物的发布授权。
