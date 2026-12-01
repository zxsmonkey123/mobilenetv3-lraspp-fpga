# 从源码重建

推荐 Windows、Vivado / Vivado HLS / SDK 2018.3 和 Python 3.11。先把发布包解压到仓库的 `release/` 下。HLS 会从包内的 `model/lut_rom_data.h` 读取冻结量化查表。首次只需上板验证时可直接使用发布包。

~~~powershell
# 在 PowerShell 中从仓库根目录执行
& ./scripts/build_hls.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3' -Python 'python'
& ./scripts/build_release_fpga.ps1 -VivadoRoot 'D:/Xilinx/Vivado/2018.3'
~~~

HLS 重建四个 IP。卷积 IP 还会使用已保留的脚本重定时乘法器、加入 AXI 计数和池化 tap，再打包。整板构建目标为 `xc7z020clg484-2`、125 MHz，并执行独立复签。新布线的时序和生成文件须单独验证。Vivado 输出写入 `fpga/build/`，发布包保存已有实板验收记录的 bitstream。

本地版已附历史验收使用的 BSP，可以独立重编修复 ELF。外部使用者可以用 SDK 2018.3 从 Vivado 重建生成的 `system.hdf` 建立 standalone Cortex-A9（`ps7_cortexa9_0`）BSP，将包含 `include/xparameters.h` 与 `lib/libxil.a` 的目录传给脚本。

~~~powershell
& ./scripts/build_firmware.ps1 -Bsp './local_data/ax7021b_bsp'
~~~

当前发布 ELF 的 SHA-256 记录在 v1.0 清单。新生成的 HDF/BSP 用于重新配套测试时需与对应 bitstream 和 PS 初始化文件一起验收。

v1.0 附已验收 bitstream、ELF 及 PS 初始化脚本。重建生成的布线和 bitstream 需单独签核与板测。[line_016 签核](../evidence/timing/opt15_line_016/signoff_pass.txt)
