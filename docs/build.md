# 从源码重建

推荐 Windows、Vivado / Vivado HLS / SDK 2018.3 和 Python 3.11。先把发布包解压到仓库的 `release/` 下。opt16 的激活表由固件和 PL 从 DDR 加载，HLS 构建沿用固定输入 RGB ROM。首次只需上板验证时可直接使用发布包。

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

当前发布 ELF 的 SHA-256 记录在 v1.1 清单。新生成的 HDF/BSP 用于重新配套测试时需与对应 bitstream 和 PS 初始化文件一起验收。

v1.1 附已验收 bitstream、ELF 及 PS 初始化脚本。重建生成的布线和 bitstream 需单独签核与板测。[opt16 签核](../evidence/timing/opt16_dynamic/signoff_pass.txt)

## 重训后换权重

导出匹配的 `weights.bin`、`graph.json` 和 `program.h`，并重新生成主机参考。保留包内 `model/rgb_lut.h`，新权重前 768 字节须与该表一致。拓扑及硬件输入契约相同即可沿用已有 opt16 bitstream。

在独立包目录换入新模型文件。若 `program.h` 发生变化，将新头复制到 `board/program.h` 后使用上面的固件构建脚本，替换交付 ELF。更新包的 manifest 和 SHA-256 清单，再用 `--package`、`--baseline`、`--reference` 指向新包、输入和匹配的参考执行 smoke。若 op 10→11 的布局偏移不匹配，固件自动关闭融合并在运行记录中报告实际状态。
