# 从源码重建 v1.6

使用 Windows、Vivado / Vivado HLS / SDK 2018.3 和 Python 3.11。以下命令均从仓库根目录运行。

将 v1.6 部署包放在 `release/mobilenetv3-ax7021b-v1.6/`。HLS 构建使用包内模型和参考。使用空的 `fpga/build/` 目录重建全部 IP。

## 构建 HLS IP 和 bitstream

~~~powershell
# 在 PowerShell 中从仓库根目录执行
& ./scripts/build_hls.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3' -Python 'python' -Package release/mobilenetv3-ax7021b-v1.6
& ./scripts/build_release_fpga.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3'
~~~

HLS 构建生成四个 IP，包括 v1.6 的 64 位门控，并在打包卷积 IP 前重定时乘法器、加入 AXI 计数和池化 tap。已有其余三个兼容 IP 时，可以用 `build_hls.ps1 -GateOnly` 生成门控 IP。v1.6 固件按 64 位字计算门控通道数，需与 v1.6 bitstream 配对。v1.5 的 32 位门控构建入口见对应标签。整板目标为 `xc7z020clg484-2`，PL 时钟为 125 MHz。Vivado 将 bitstream、`system.hdf` 和签核输出写入 `fpga/build/ax7021b_gate64_125/`。每次重建的 bitstream 都需独立签核及板测。[v1.6 签核记录](../evidence/v1.6/signoff_pass.txt)

## 构建 ARM 固件

使用 SDK 2018.3 从 Vivado 生成的 `system.hdf` 建立 standalone Cortex-A9（ps7_cortexa9_0）BSP。将包含 include/xparameters.h 和 lib/libxil.a 的目录传给脚本。

~~~powershell
& ./scripts/build_firmware.ps1 -Bsp 'C:/path/to/ax7021b_bsp'
~~~

## DDR 模型程序与权重替换

用 `tools/quantize.py` 导出 `weights.bin`、`graph.json` 和 `program.bin`。已有导出目录可用 `python tools/program_binary.py 'C:/path/to/model'` 补齐 `program.bin`。与 v1.6 冻结拓扑、320×576 RGB 输入预处理表和硬件几何兼容的新权重，可复用同一套 v1.6 bitstream 和 ELF。

将模型文件放入独立交付目录的 `model/`，更新 `manifest.json` 中的 `sha256` 字段和 `SHA256SUMS.txt`，并生成匹配的主机参考。先运行 `python tools/run_board.py --package 'C:/path/to/new_package' --verify-package`，再用相同包和对应的 `--baseline`、`--reference` 运行 smoke。固件从 DDR 地址 `0x07F00000` 读取并校验 `program.bin`，随后生成 Resize 查找表。

### 复用板上已装载的 bitstream 和 ELF

完成一次 v1.6 smoke 后，保持板卡供电，使用与上一次相同的首图 RGB、相同 bitstream 和 ELF 的新模型包，运行：

~~~powershell
python tools/run_board.py --package 'C:/path/to/new_package' --baseline 'C:/path/to/baseline' --reference 'C:/path/to/reference' --mode smoke --reload-model --port COM5 --out runs/reload
~~~

此模式在板上已完成的运行之后复位 ARM 核，写入两份 DDR 模型文件及邮箱，随后从驻留 ELF 入口启动。脚本保留 PL 配置和 DDR 中的输入 RGB，固件会核对驻留 RGB 的 CRC。
