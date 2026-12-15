# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

This project trains, quantizes, and deploys INT8 MobileNetV3-Small + LR-ASPP for four-class BDD100K semantic segmentation on the ALINX AX7021B. The ARM Cortex-A9 and FPGA overlap work across frames and sustain 60.974 FPS at 125 MHz with pre-resized RGB inputs in board DDR. The release package includes the tested bitstream, ARM firmware, frozen model and a synthetic smoke test.

本项目部署在 ALINX AX7021B 上，用 INT8（8 位整数）模型把道路图像分成其他、道路、车辆和行人四类。ARM Cortex-A9 用 NEON 处理部分小型卷积，同时让 FPGA 处理另一帧的卷积。仓库包含从监督训练、66K 半监督蒸馏到 INT8 量化、HLS/Vivado 硬件实现、ARM 固件及板端验收的完整源码。

## 指标速览

下表的 P50 为中位数，P95 为 95% 的样本不超过的数值。图像和张量尺寸按「高 × 宽 × 通道」书写。

| 分类 | 指标 | 实测或配置 |
|---|---|---|
| [运行环境](evidence/manifest.json) | 板卡、FPGA、逻辑时钟 | ALINX AX7021B，XC7Z020（xc7z020clg484-2），125 MHz |
| | 模型、输入与输出 | MobileNetV3-Small + LR-ASPP，INT8。输入 320 × 576 × 3 RGB，输出 40 × 72 × 4 类别分数（logits），最终掩膜为 320 × 576 |
| [实板速度](docs/benchmarks.md) | 持续处理速度 | **60.974 FPS**（帧/秒） |
| | 长测规模 | 3 次长测，每次至少 60 秒，合计 180.125130 秒完成 10,983 帧 |
| | 长测平均每帧占用时间 | 16.400 ms，计入每次长测的末帧排空 |
| | 相邻两次出帧间隔（P50 / P95） | 16.395 / 16.407 ms |
| | 单张图处理延迟（P50 / P95） | 39.590 / 39.600 ms |
| [分割准确度](evidence/reference/int8_metrics.json) | 主机 C 定点 INT8，BDD100K 验证集 1,000 张 | 四类平均交并比（mIoU）**76.1048%** |
| | 各类别交并比（IoU） | 其他 95.2900%，道路 91.2830%，车辆 83.2651%，行人 34.5810% |
| [实板结果校验](evidence/README.md) | 首图与批测 | [首图 113/113 个中间节点](evidence/smoke/performance.json)逐字节一致，[固定 100 张](evidence/batch/performance.json)的类别分数和掩膜均逐字节一致 |
| | 长测 | 三次均零丢帧、零乱序，末帧类别分数和掩膜从板端内存读回后与参考结果逐字节一致。[记录 1](evidence/long1/performance.json) · [记录 2](evidence/long2/performance.json) · [记录 3](evidence/long3/performance.json) |
| [时序检查](evidence/timing/signoff_pass.txt) | 125 MHz 独立复签 | 建立时间裕量（WNS）+0.151 ns，保持时间裕量（WHS）+0.092 ns，关键设计规则问题（DRC）0 项 |
| [FPGA 资源](evidence/timing/final_utilization.rpt) | 查找表（LUT） | 27,560 / 53,200（51.80%） |
| | 触发器（FF） | 21,217 / 106,400（19.94%） |
| | 片上块存储（BRAM Tile） | 94 / 140（67.14%） |
| | 专用乘加单元（DSP） | 135 / 220（61.36%） |
| | 逻辑切片（Slice） | 7,980 / 13,300（60.00%） |

长测计时覆盖已缩放的 RGB 图像在板端内存就绪到掩膜写回，不含摄像头采集和图像缩放。每次预热 100 帧后开始计时，表中分位数由三次逐帧记录合并计算。另计入诊断检测头和规划任务时，三次单帧 P95 延迟的平均值为 39.968 ms。[统计口径](docs/benchmarks.md) · [时序收敛方法](docs/build.md)

## 快速上板

需要 Windows、Python 3.10 或 3.11、Xilinx SDK 2018.3、JTAG 和板端串口。下方第 2–4 步可直接从仓库和 BDD100K 构建并复测，跳过本节即可。快速上板请下载 [v2.2 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v2.2) 中的 `mobilenetv3-ax7021b.zip` 和同名 `.sha256` 校验文件，将 ZIP 解压到仓库的 `release/` 目录（得到 `release/mobilenetv3-ax7021b`），然后在仓库根目录执行。

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --verify-package
python tools/run_board.py --mode smoke --port COM5 --out runs/smoke `
  --prefetch --prefetch-op79 --fuse-op79 --fuse-op89 --fuse-op100 --extra-fusions 63 --dw-prefetch 255 --pair28 6
~~~

首图使用交付包自带的合成 RGB 和参考结果，无需下载 BDD100K。解压前可用 `Get-FileHash .\mobilenetv3-ax7021b.zip -Algorithm SHA256` 对照同名校验文件。按实际连接选择串口，每次运行使用新输出目录。若 SDK 安装在其他位置，用 `--xsct` 指定 `xsct.bat`。

## 获取与整理 BDD100K 数据集

本仓库不包含 BDD100K 原始数据。请先阅读并遵守 [BDD100K 官方许可](http://bdd-data.berkeley.edu/download.html)（教育、科研与非商业用途免费），通过 [BDD100K 官方项目页](https://www.vis.xyz/bdd100k/) 或 [UC Berkeley 下载页](http://bdd-data.berkeley.edu/download.html) 获取以下压缩包（若官方门户临时不可达，也可使用保留原版许可的公开镜像获取同名压缩包）：

- **10K Images（必选）**：`bdd100k_images_10k.zip`（含 `train` 7,000 张、`val` 1,000 张、`test` 2,000 张 `.jpg`）
- **Segmentation（必选）**：`bdd100k_seg_maps.zip`（含对应 `*_train_id.png` 语义分割标注）
- **100K Images（可选，仅重跑 66K 伪标签生成与半监督训练时需要）**：`bdd100k_images_100k.zip`

解压后按如下结构整理到同一个数据集根目录（例如 `dataset/`）：

~~~text
dataset/
├── bdd100k_images_10k/
│   ├── train/   # 7,000 张 *.jpg
│   ├── val/     # 1,000 张 *.jpg
│   └── test/    # 2,000 张 *.jpg（100K 泄漏审计时用于排除）
├── bdd100k_seg_maps/
│   └── labels/
│       ├── train/   # 7,000 张 *_train_id.png
│       └── val/     # 1,000 张 *_train_id.png
└── bdd100k_images_100k/   # 可选，仅半监督伪标签流程需要
    ├── train/
    ├── val/
    └── test/
~~~

> 说明：只需保留官方 19 类 `*_train_id.png` 标注（无需 `*_color.png`，也无需手动转换 4 类标签）；`models/distill/data.py` 与 `training/distill/data.py` 会在加载时通过 `BDD4_LUT` 自动映射为 `Other / Road / Vehicle / Pedestrian`（忽略 `255`）。运行 `tools/baseline.py` 时会自动核验 `val` 集 1,000 张图像的文件列表校验和。

## 复现完整实验流程

### 1. 模型训练与 66K 半监督蒸馏（可选）

模型训练分为三个阶段：**Stage 0 纯监督训练与 Rare Crop / Dice 微调** → **BDD100K 100K 防泄漏审计与 VLTSeg 教师伪标签生成（66,164 张）** → **Stage 1（10K）与 Stage 2（66K）半监督学生训练**。完整训练环境、命令与配置说明见 **[模型训练与 66K 半监督蒸馏指南](training/README.md)**。

复现上表指标从第 2 步开始，使用仓库内的 `training/checkpoints/stage2_semisup_66k/best_recommended.pt` 和 BDD100K 10K。可选的从零蒸馏另需 100K 图像和 VLTSeg 教师权重。

### 2. FP32 评估、INT8 PTQ 量化与 C 定点参考

以下在仓库根目录执行，需 BDD100K 10K、x64 GCC 和支持 CUDA 的 NVIDIA GPU。复现发布权重使用 Python 3.10、Pillow 11.3.0、NumPy 1.26.4 和 PyTorch 2.6.0 + CUDA 12.4。仅用 CPU 复测时请直接用[冻结模型生成 C 参考](docs/reproduce.md)，避免重新量化引入舍入差异。

~~~powershell
python -m pip install -r requirements.txt numpy==1.26.4
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$dataset    = 'dataset'
$bundle     = 'models'
$checkpoint = 'training/checkpoints/stage2_semisup_66k/best_recommended.pt'

# 评估 FP32 mIoU 并冻结 100 张板测 RGB 输入集（sample_rgb.bin）
python tools/baseline.py --bundle $bundle --checkpoint $checkpoint --dataset $dataset --device cuda --out runs/fp32

# 128 张训练集分位数校准，导出 weights.bin、graph.json、program.bin 与 C 头文件
python tools/quantize.py --bundle $bundle --checkpoint $checkpoint --dataset $dataset --tail 0.0002 --device cuda --out runs/ptq

# 编译主机 C 定点引擎，在 1,000 张 val 上复现 INT8 mIoU 并生成板测逐字节参考
python tools/evaluate_int8.py --bundle $bundle --dataset $dataset --package runs/ptq --baseline runs/fp32 --device cuda --out runs/ref

# 在主机核验优化定点路径与标准 C 参考等价
python tools/verify_reference.py --package runs/ptq --reference runs/ref --baseline runs/fp32 --out runs/ref/arm_equivalence.json --arm-opt
~~~

### 3. HLS IP、Vivado 125 MHz 签核、协同仿真与 ARM 固件构建

需 Windows + Vivado / Vivado HLS / SDK 2018.3。以下使用第 2 步的输出，无需下载 Release。建议使用短英文路径和 PowerShell 7。仅复测发布包可跳过本步。安装路径、可选的首层 RTL 仿真及签核说明见[构建说明](docs/build.md)。

~~~powershell
python tools/prepare_vectors.py --model runs/ptq --baseline runs/fp32 --out runs/vectors
& ./scripts/build_hls.ps1 -BuildId release_v22 -Package runs/vectors
& ./scripts/build_release_fpga.ps1 -BuildId release_v22
& 'D:/Xilinx/SDK/2018.3/bin/xsct.bat' scripts/build_bsp.tcl fpga/build/release_v22/system.hdf runs/sdk
& ./scripts/build_firmware.ps1 -Bsp runs/sdk/bsp/ps7_cortexa9_0
python tools/package_release.py pack-model --template runs/vectors --model runs/ptq `
  --hardware fpga/build/release_v22 --firmware runs/firmware/mobilenet.elf --out runs/deploy
python tools/run_board.py --package runs/deploy --verify-package
~~~

### 4. AX7021B 实板批测与 60 秒长测

使用第 2 步冻结的 100 张 RGB 和 C 定点参考。下面的命令使用第 3 步生成的包，先做合成首图和百图逐字节比对，再关闭逐算子采样连续做三次长测。长测复用批测留在 DDR 的同一组 RGB，保持板卡供电和连接。

~~~powershell
$port = 'COM5'
$package = 'runs/deploy'  # 复测预构建包时改为 'release/mobilenetv3-ax7021b'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$out = "runs/board_$stamp"
python tools/run_board.py --package $package --port $port --mode smoke --out "$out/smoke" `
  --prefetch --prefetch-op79 --fuse-op79 --fuse-op89 --fuse-op100 --extra-fusions 63 --dw-prefetch 255 --pair28 6
if ($LASTEXITCODE) { throw 'Smoke test failed' }
foreach ($name in 'batch','long1','long2','long3') {
    $mode = if ($name -eq 'batch') { 'batch' } else { 'long' }
    $reuse = @()
    if ($mode -eq 'long') { $reuse = @('--reload-model') }
    python tools/run_board.py --package $package --port $port --mode $mode `
      --prefetch --prefetch-op79 --fuse-op79 --fuse-op89 --fuse-op100 --extra-fusions 63 --dw-prefetch 255 --pair28 6 `
      --baseline runs/fp32 --reference runs/ref --out "$out/$name" @reuse
    if ($LASTEXITCODE) { throw "Board test failed: $name" }
}
python tools/package_release.py check-board $package $out
~~~

若使用同结构自训权重或自行构建的固件，先按[构建说明](docs/build.md)用 `pack-model` 装配独立交付包，核对模型与 C 参考的哈希，再将上面的 `$package` 改为新包目录。自行生成的 bitstream 需与对应的 HDF、固件及签核记录配套验收。

- [模型训练与 66K 半监督蒸馏](training/README.md)
- [批测与长测](docs/reproduce.md)
- [HLS、Vivado 和固件构建](docs/build.md)
- [板端验收数据与统计口径](docs/benchmarks.md)
- [模型与数据](models/README.md)

本仓库代码采用 [MIT License](LICENSE)，BDD100K 数据集、VLTSeg 教师权重（CC BY-NC 4.0）与上游预训练权重沿用各自原始许可。
