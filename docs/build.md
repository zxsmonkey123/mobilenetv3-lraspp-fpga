# 从源码重建 v1.7

使用 Windows、Vivado / Vivado HLS / SDK 2018.3 和 Python 3.11。以下命令均从项目根目录运行。

下载 v1.7 交付 ZIP 并解压到仓库的 release/ 目录。HLS 测试使用 `release/mobilenetv3-ax7021b-v1.7` 内的冻结权重和首图参考。全量构建生成卷积、异步掩膜、64 位 SE 门控和 64 位 ADD/动态 Resize 四个 IP。

## 构建 HLS IP 和 bitstream

~~~powershell
& ./scripts/build_hls.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3' -Python 'python'
& ./scripts/build_release_fpga.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3'
~~~

已有兼容的掩膜、门控和空间算子 IP 时，可用 `build_hls.ps1 -FastconvOnly` 仅重建卷积 IP。卷积 HLS 构建先验证 op 13→14 的生产与调试输出，以及 op 18→19 融合时的调试镜像与后续激活输出，再对卷积 IP 重定时、加入 AXI 计数和池化 tap。Vivado 以 `xc7z020clg484-2` 为目标，在 125 MHz 下生成优化后的检查点，按 v1.7 的布局布线参数生成 bitstream 和 `system.hdf`，最后独立复签。输出目录为 `fpga/build/ax7021b_fused_125/`；需要重跑时先归档已有输出。重建 bitstream 上板部署前须完成独立签核和板测。 [已部署 bitstream 的签核记录](../evidence/v1.7/signoff_pass.txt)

空目录重建的四个 HLS IP 与签核构建输入一致，生成时间注释有差异。重建 bitstream 的 PL 配置数据与签核包逐字节一致，独立复签 WNS +0.107 ns、WHS +0.034 ns、关键 DRC 0，DSP 213/220。 [重建复签记录](../evidence/v1.7/rebuild_signoff.txt)

## 构建 ARM 固件

使用 SDK 2018.3 从 Vivado 生成的 `system.hdf` 建立 standalone Cortex-A9（ps7_cortexa9_0）BSP。将包含 include/xparameters.h 和 lib/libxil.a 的目录传给脚本。

~~~powershell
& ./scripts/build_firmware.ps1 -Bsp 'C:/path/to/ax7021b_bsp'
~~~

## DDR 模型程序与权重替换

用 `tools/quantize.py` 导出 `weights.bin`、`graph.json` 和 `program.bin`。已有导出目录可用 `python tools/program_binary.py 'C:/path/to/model'` 补齐 `program.bin`。与 v1.7 冻结拓扑、320×576 RGB 输入预处理表和融合硬件几何兼容的新权重，可复用同一套 v1.7 bitstream 和 ELF。

将模型文件放入独立交付目录的 `model/`，更新 `manifest.json` 中的 `sha256` 字段和 `SHA256SUMS.txt`，并生成匹配的主机参考。先运行 `python tools/run_board.py --package 'C:/path/to/new_package' --verify-package`，再用相同包和对应的 `--baseline`、`--reference` 运行 smoke。固件从 DDR 地址 `0x07F00000` 读取并校验 `program.bin`，随后生成 Resize 查找表。

### 复用板上已装载的 bitstream 和 ELF

完成一次 v1.7 smoke 后，保持板卡供电，使用与上一次相同的首图 RGB、相同 bitstream 和 ELF 的新模型包，运行：

~~~powershell
python tools/run_board.py --package 'C:/path/to/new_package' --baseline 'C:/path/to/baseline' --reference 'C:/path/to/reference' --mode smoke --reload-model --port COM5 --out runs/reload
~~~

此模式在板上已完成的运行之后复位 ARM 核，写入两份 DDR 模型文件及邮箱，随后从驻留 ELF 入口启动。脚本保留 PL 配置和 DDR 中的输入 RGB，固件会核对驻留 RGB 的 CRC。
