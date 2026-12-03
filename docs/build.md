# 从源码重建 v1.8

从仓库根目录运行。使用 Windows、Vivado / Vivado HLS / SDK 2018.3 和 Python 3.11。将 v1.8 交付 ZIP 解压到 `release/`，HLS 从包内读取冻结权重和首图参考。构建脚本的编号格式为 `v18_<名称>`，默认使用 `v18_pipelined_stem`。自定义 `-BuildId` 时，各步骤须使用同一编号。

~~~powershell
& ./scripts/build_hls.ps1 -BuildId v18_pipelined_stem
& ./scripts/build_release_fpga.ps1 -BuildId v18_pipelined_stem
& ./scripts/cosim_stem.ps1 -BuildId v18_pipelined_stem
~~~

以上命令从空的构建目录生成四个 IP。已有兼容的掩膜、64 位门控和空间算子 IP 时，可加 `-FastconvOnly` 只重建卷积 IP。Vivado 输出到 `fpga/build/v18_pipelined_stem/`，包含 bitstream、HDF、独立复签和构建哈希记录。协同仿真核验首层，输出 RTL 与该编号的实现 IP 核对。

验收重建产物前，另将 v1.7 ZIP 解压到 `release/`，供同板前后对照和回退。通过 `-Baseline` 和 `-Reference` 传入冻结批测输入和对应的 C 定点参考。可通过 `-ModelPython` 指定具备模型评估依赖的 Python，用于生成扰动权重与配套参考。

~~~powershell
& ./scripts/test_stem_ab.ps1 -BuildId v18_pipelined_stem -Run v18_stem_board_01 -Baseline 'C:/path/to/baseline' -Reference 'C:/path/to/reference'
~~~

验收脚本核对构建和仿真来源，执行首图、两轮固定 100 张、60 秒长测和驻留换模。任一项失败或持续吞吐低于 30 FPS 会以失败退出。已验收的部署包有独立的 [实板产物清单](../evidence/v1.8/board_tested_manifest.json)。

发布前归档的独立构建记录显示 125 MHz WNS/WHS 为 +0.007/+0.011 ns，关键 DRC 为 0，DSP 为 214/220。首层 C/RTL 协同仿真通过，纳入核对的关键 RTL 与该次实现 IP 一致。独立构建与原实测 bitstream 的 PL 配置区逐字节一致。PL 配置数据 SHA-256 为 `4522776dc1761faaa467da638a5dab97bf09a7d1ce98b60b03113e0b48018b0f`。部署包沿用原实板验收的 bitstream 和模型。发布 ELF 移除了调试节，其入口、装载段布局及内容均与实测 ELF 一致。 [ELF 装载段校验](../evidence/v1.8/firmware_load_equivalence.json) [重建复签](../evidence/v1.8/rebuild_signoff.txt) · [构建记录](../evidence/v1.8/rebuild_artifacts.json) · [首层 C/RTL](../evidence/v1.8/stem_cosim.rpt)

## 时序边界与物理极限说明

签核版使用 99.95% 的 Slice，独立复签 WNS 为 7 ps、WHS 为 11 ps。即使小幅调整源码，或变更 Vivado 小版本、主机环境，原有布局布线策略也可能无法满足 125 MHz 时序。修改逻辑后应重新布局布线，并对选定结果做独立时序签核。

可用 [Optuna 搜索脚本](../scripts/pnr_search/auto_pnr.py) 针对修改后设计的、已链接完整 IP 并带有 125 MHz 约束的 `post_synth.dcp` 搜索布局布线策略。示例先用 [检查点导出脚本](../scripts/pnr_search/export_synth_dcp.tcl) 从候选工程的 `synth_1` 产物生成输入，然后在指定目录保存搜索结果。

~~~powershell
python -m pip install optuna
$vivado = 'D:/Xilinx/Vivado/2018.3/bin/vivado.bat'
& $vivado -mode batch -source scripts/pnr_search/export_synth_dcp.tcl -tclargs fpga/build/v18_pipelined_stem/vivado/system.runs/synth_1/system_wrapper.dcp runs/pnr_v18/post_synth.dcp
python scripts/pnr_search/auto_pnr.py --vivado $vivado --dcp runs/pnr_v18/post_synth.dcp --out runs/pnr_v18 --trials 20
~~~

## 构建 ARM 固件

使用 SDK 2018.3 从 Vivado 生成的 `system.hdf` 建立 standalone Cortex-A9（ps7_cortexa9_0）BSP。将包含 include/xparameters.h 和 lib/libxil.a 的目录传给脚本。

~~~powershell
& ./scripts/build_firmware.ps1 -Bsp 'C:/path/to/ax7021b_bsp'
~~~

## DDR 模型程序与权重替换

用 `tools/quantize.py` 导出 `weights.bin`、`graph.json` 和 `program.bin`。已有导出目录可用 `python tools/program_binary.py 'C:/path/to/model'` 补齐 `program.bin`。与 v1.8 冻结拓扑、320×576 RGB 输入预处理表和融合硬件几何兼容的新权重，可复用同一套 v1.8 bitstream 和 ELF。

将模型文件放入独立交付目录的 `model/`，更新 `manifest.json` 中的 `sha256` 字段和 `SHA256SUMS.txt`，并生成匹配的主机参考。先运行 `python tools/run_board.py --package 'C:/path/to/new_package' --verify-package`，再用相同包和对应的 `--baseline`、`--reference` 运行 smoke。固件从 DDR 地址 `0x07F00000` 读取并校验 `program.bin`，随后生成 Resize 查找表。

### 复用板上已装载的 bitstream 和 ELF

完成一次 v1.8 smoke 后，保持板卡供电，使用与上一次相同的首图 RGB、相同 bitstream 和 ELF 的新模型包，运行：

~~~powershell
python tools/run_board.py --package 'C:/path/to/new_package' --baseline 'C:/path/to/baseline' --reference 'C:/path/to/reference' --mode smoke --reload-model --port COM5 --out runs/reload
~~~

此模式在板上已完成的运行之后复位 ARM 核，写入两份 DDR 模型文件及邮箱，随后从驻留 ELF 入口启动。脚本保留 PL 配置和 DDR 中的输入 RGB，固件会核对驻留 RGB 的 CRC。
