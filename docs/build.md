# 复现 125 MHz 硬件

Windows 下将仓库放在短英文路径，例如 `C:/ax22`。安装 Vivado、Vivado HLS 和 SDK 2018.3，选择 Zynq-7000 器件支持。默认安装根目录为 `D:/Xilinx`。其他位置分别传入 `-VivadoRoot` 和 `-SdkRoot`，路径包含版本号。先按 [README](../README.md) 第 2 节生成模型和参考。第 3 节用仓库内的合成 PNG 和主机 C 引擎生成合成输入、113 层参考和固定百图的辅助头参考，逐项比对已发布的二进制摘要。

## 从源码构建

在干净目录依次执行 README 第 3 节。HLS 先做 C 仿真，再导出 SpatialOps、ChannelGate、MaskPost 和 FastConv。脚本将配对乘法 RTL、池化监视器及访存计数器装入实现 IP，并核对寄存器头。`scripts/apply_rtl.py` 校验 2018.3 的 Verilog 上下文，应用 `fpga/rtl` 下的计算流水、缓冲及共享 AXI 适配器改动，重新封装 IP。HLS 估算不包含这些 RTL 改动，整板资源以独立复签报告为准。Vivado 从 PS7 和四个 IP 构建互联，ChannelGate 经 AXIS 向 FastConv 传递门控结果。四个控制基址依次为 ChannelGate `0x43C00000`、FastConv `0x43C10000`、MaskPost `0x43C20000`、SpatialOps `0x43C30000`。

`clk_fpga_0` 的周期为 8 ns，setup uncertainty 为 0.05 ns。实现脚本从 opt_design 检查点合并控制集，按行预留 5,300 个 Slice。布局布线时临时将 setup / hold uncertainty 设为 0.200 / 0.055 ns，最终物理优化后恢复为 0.050 / 0.000 ns，再写出检查点。放置使用 ExtraNetDelay_high，随后运行 AggressiveFanoutOpt、Explore 布线与 TNS 清理、默认布线后物理优化。实现阶段上限为 8 线程。独立复签重新打开 system.dcp，检查时钟覆盖、布线、DRC、setup 和 hold。报告在 `fpga/build/release_v22/`。资源分母按整片器件计算，Vivado 的可用 Slice 栏可能已扣除预留区域。

README 的 XSCT 脚本自动生成 BSP。手工操作时，在 SDK 中用该目录的 system.hdf 创建 Hardware Platform，再为 ps7_cortexa9_0 创建 standalone BSP，编译后将含 include/xparameters.h 和 lib/libxil.a 的目录传给 `-Bsp`。只重编发布固件时可使用 ZIP 中的 HDF。固件使用 Cortex-A9 NEON、hard-float 和 O3。

## 打包与回归

签核并生成固件后，在仓库根目录执行以下命令。构建路径、工具补丁和布局可能改变文件哈希与时序，须对实际生成的包重新做首图、批测和长测。

~~~powershell
python tools/package_release.py pack-model --template runs/vectors `
  --model runs/ptq --hardware fpga/build/release_v22 `
  --firmware runs/firmware/mobilenet.elf --out runs/deploy
python tools/run_board.py --package runs/deploy --verify-package
~~~

仅替换同图模型时，用已经签核且包含硬件和固件的完整部署包作为 `--template`，选用新的输出目录，去掉 `--hardware` 和 `--firmware`，将 `--model` 指向 runs/ptq。输入查表、张量布局和算子参数必须满足当前硬件约束，包括 ADD 的移位量 29。模型变化时工具移除冻结参考，首图也要提供新模型生成的 `--baseline runs/fp32 --reference runs/ref`。只在逐字节验收后使用新模型。

## 可选的首层 RTL 仿真

在 HLS 和整板实现完成后执行。测试使用 `runs/vectors` 中的合成 RGB 和 C trace。XSim 对实现 IP 的首层流水做两次连续调用，核对中间值、写回、回压和池化累加，AXI 记录在 `fpga/build/release_v22_stem/solution/sim/verilog/bursts.csv`。此项独立于发布包实板复测。

~~~powershell
& ./scripts/cosim_stem.ps1 -BuildId release_v22
python tools/package_release.py check-build release_v22
~~~

复核构建时应分别检查时序与系统配置。Vivado 的 .bit 头包含日期和时间，独立构建的完整文件哈希可能变化。`graph.json` 中插值函数的文本描述也可能含运行时地址。复现时比较 `weights.bin`、`program.bin`、输入和参考的 SHA-256，再核对本机签核与实板结果。
