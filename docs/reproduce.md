# 复现板测

发布包内的 bitstream、ELF、PS7 初始化和权重来自 opt15 line_016 通过实板回归的同一组合。用 `--verify-package` 检查清单中的 SHA-256，完全离线。验证、单图、批测和长测从仓库根目录执行。

合成单图使用 `README.md` 中的命令。运行器校对板端 logits、掩膜和逐层 trace。合成图检查数据路径和数值一致性。

本地整理版还在 `local_data/` 保存了原来固定顺序的 BDD100K 测试输入与参考，仅供本地复跑。使用原实测输入可复跑首图、两种批测与性能长测。

~~~powershell
$python = 'python'
$port = 'COM5'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
foreach ($mode in 'smoke','batch','long') {
    & $python tools/run_board.py --port $port --mode $mode --baseline local_data/baseline --reference local_data/reference --out "runs/$($mode)_$stamp"
    if ($LASTEXITCODE) { throw "Board test failed: $mode" }
}
~~~

异步掩膜和 op 10→11 融合默认启用。添加 `--no-line-fused` 可做融合关闭对照。添加 `--serial` 可执行串行对照。长测先预热 100 张并运行约 60 秒，末帧进行 CRC 和逐字节对照。固定 100 张批测逐张对照。板上运行期间保持 JTAG 和 UART 独占，关闭占用串口的终端。

外部用户按 BDD100K 的获取方式准备数据，并按模型文档重新生成同规格参考。单图合成验证可直接使用 Release。

`evidence/` 保存历史报告和验收输出。`runs/` 保存新运行结果。`local_data/` 和 `release/` 均在 Git 忽略范围内。

## GitHub 发布

把源码、文档和 evidence 目录提交到 Git 仓库，在对应提交上打 v1.0 标签。将 release 目录中的 ZIP 和同名 .zip.sha256 作为 GitHub Release 附件。发布说明链接本版本的 README 和验收记录。发布前确认 LICENSE.md 中列出的授权事项。
