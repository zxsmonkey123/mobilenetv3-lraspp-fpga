# 从源码重建

推荐 Windows、Vivado / Vivado HLS / SDK 2018.3 和 Python 3.11。先把发布包解压到仓库的 `release/` 下。v1.3 的激活表由固件和 PL 从 DDR 加载，HLS 构建沿用固定输入 RGB ROM。v1.4 重训 INT8 模型沿用 v1.3/v1.4 硬件基线。HLS 重建继续使用 v1.3 冻结测试向量，先将 v1.3 交付包也解压到 `release/`。上板验证使用 v1.5 包。v1.5 的独立复签详见[复签记录](../evidence/v1.5/signoff_pass.txt)。[硬件签核](../evidence/hardware/timing/signoff_pass.txt)

~~~powershell
# 在 PowerShell 中从仓库根目录执行
& ./scripts/build_hls.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3' -Python 'python' -Package release/mobilenetv3-ax7021b-v1.3
& ./scripts/build_release_fpga.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3'
~~~

HLS 重建四个 IP。卷积 IP 还会使用已保留的脚本重定时乘法器、加入 AXI 计数和池化 tap，再打包。整板构建目标为 `xc7z020clg484-2`、125 MHz，并执行独立复签。新布线的时序和生成文件须单独验证。Vivado 输出写入 `fpga/build/`，发布包保存已有实板验收记录的 bitstream。空间算子复位接线更新后，需重新生成 bitstream 并完成新一轮 125 MHz 签核与板测。

使用 SDK 2018.3 从 Vivado 生成的 system.hdf 建立 standalone Cortex-A9（ps7_cortexa9_0）BSP。将包含 include/xparameters.h 和 lib/libxil.a 的目录传给脚本。

~~~powershell
& ./scripts/build_firmware.ps1 -Bsp 'C:/path/to/ax7021b_bsp'
~~~

## v1.3 DDR 程序

用 tools/quantize.py 导出 weights.bin、graph.json、program.bin。已有导出包可以运行 python tools/program_binary.py <model目录> 补齐 program.bin。模型的拓扑、320×576 RGB 输入预处理表和硬件几何须与 v1.3 匹配。权重更换采用同一个 v1.3 bitstream 和 ELF。

把三份模型文件放在独立交付目录的 model/ 下，更新 manifest.json 的 sha256 字段和 SHA256SUMS.txt，并为新权重生成主机参考。运行 tools/run_board.py --verify-package 和带 --package、--baseline、--reference 的 smoke。program.bin 通过 DDR 0x07F00000 与邮箱装载，固件在每次启动时校验并生成 Resize 查找表。

### 复用板上已装载的 bitstream 和 ELF

完成一次 v1.5 smoke 后，保持板卡供电，使用与上一次相同的首图 RGB、相同 bitstream 和 ELF 的新模型包，运行：

~~~powershell
python tools/run_board.py --package <新模型包> --baseline <原输入目录> --reference <新模型参考目录> --mode smoke --reload-model --port COM5 --out runs/reload
~~~

此模式在板上已完成的运行之后复位 ARM 核，写入两份 DDR 模型文件及邮箱，随后从驻留 ELF 入口启动。脚本保留 PL 配置和 DDR 中的输入 RGB，固件会核对驻留 RGB 的 CRC。
