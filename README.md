# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

This project trains, quantizes, and deploys INT8 MobileNetV3-Small + LR-ASPP for four-class BDD100K semantic segmentation on the ALINX AX7021B. The pipelined-stem hardware overlaps RGB reads with stem window assembly and sustains 30.183 FPS at 125 MHz in the board benchmark. The release package includes the tested bitstream, ARM firmware, frozen model and a synthetic smoke test.

本项目部署在 ALINX AX7021B 上，用 INT8（8 位整数）模型把道路图像分成其他、道路、车辆和行人四类。首层一边从板端内存读入 RGB 像素，一边为卷积组窗，卷积结果随后直接送入下一层的行缓冲。仓库包含从监督训练、66K 半监督蒸馏到 INT8 量化、HLS/Vivado 硬件实现、ARM 固件及板端验收的完整源码。

## 指标速览

下表的 P50 为中位数，P95 为 95% 的样本不超过的数值。图像和张量尺寸按「高 × 宽 × 通道」书写。

| 分类 | 指标 | 实测或配置 |
|---|---|---|
| [运行环境](evidence/v1.8/manifest.json) | 板卡、FPGA、逻辑时钟 | ALINX AX7021B，XC7Z020（xc7z020clg484-2），125 MHz |
| | 模型、输入与输出 | MobileNetV3-Small + LR-ASPP，INT8。输入 320 × 576 × 3 RGB，输出 40 × 72 × 4 类别分数（logits），最终掩膜为 320 × 576 |
| [实板速度](evidence/v1.8/long/performance.json) | 持续处理速度 | **30.183 FPS**（帧/秒），比 30 FPS 目标高 **0.183 FPS** |
| | 长测规模 | 60.033805 秒完成 1,812 帧 |
| | 长测平均每帧占用时间 | 33.131 ms，计入最后一帧排空 |
| | 相邻两次出帧间隔（P50 / P95） | 33.130 / 33.134 ms |
| | 单张图处理延迟（P50 / P95） | 38.209 / 38.213 ms |
| [分割准确度](evidence/v1.4/reference/int8_metrics.json) | 主机 C 定点 INT8，BDD100K 验证集 1,000 张 | 四类平均交并比（mIoU）**76.1048%** |
| | 各类别交并比（IoU） | 其他 95.2900%，道路 91.2830%，车辆 83.2651%，行人 34.5810% |
| [实板结果校验](evidence/v1.8/README.md) | 首图与两轮批测 | [首图 113/113 个中间节点](evidence/v1.8/smoke/performance.json)逐字节一致；两轮各 100 张的类别分数和掩膜均逐字节一致。[第一轮](evidence/v1.8/batch_01/performance.json) · [第二轮](evidence/v1.8/batch_02/performance.json) |
| | 长测 | 零丢帧、零乱序；最后一帧的类别分数和掩膜从板端内存读回后，与参考结果逐字节一致。[长测记录](evidence/v1.8/long/performance.json) |
| | 驻留更换模型 | 更换模型和换回发布模型后，首图均通过逐字节校验。[更换记录](evidence/v1.8/reload_perturbed/performance.json) · [换回记录](evidence/v1.8/reload_frozen/performance.json) |
| [时序检查](evidence/v1.8/signoff_pass.txt) | 125 MHz 独立复签 | 建立时间裕量（WNS）+0.007 ns，保持时间裕量（WHS）+0.011 ns，关键设计规则问题（DRC）0 项 |
| [FPGA 资源](evidence/v1.8/final_utilization.rpt) | 查找表（LUT） | 47,134 / 53,200（88.60%） |
| | 触发器（FF） | 38,480 / 106,400（36.17%） |
| | 片上块存储（BRAM Tile） | 131.5 / 140（93.93%） |
| | 专用乘加单元（DSP） | 214 / 220（97.27%） |
| | 逻辑切片（Slice） | 13,294 / 13,300（99.95%） |

长测计时覆盖已缩放的 RGB 图像在板端内存就绪到掩膜写回。当前实现已接近 XC7Z020 的物理上限，适合作为冻结部署方案。修改硬件逻辑后需重新布局布线并签核。 [同板对照与统计口径](docs/benchmarks.md#首层流水化验收数据) · [时序收敛方法](docs/build.md#时序边界与物理极限说明)

## 快速上板

需要 Windows、Python 3.11、Xilinx SDK 2018.3、JTAG 和板端串口。下载 [v2.0 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v2.0) 中的主交付 ZIP 和 SHA-256 校验文件，将 ZIP 解压到仓库的 `release/` 目录（得到 `release/mobilenetv3-ax7021b`），然后在仓库根目录执行。

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --verify-package
python tools/run_board.py --mode smoke --port COM5 --out runs/smoke
~~~

按实际连接选择串口，每次运行使用新输出目录。若 SDK 安装在其他位置，用 `--xsct` 指定 `xsct.bat`。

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

若不需要从头重新训练，可直接使用仓库内预置的 `training/checkpoints/stage2_semisup_66k/best_recommended.pt`（冻结部署源权重）直接进入下一步。

### 2. FP32 评估、INT8 PTQ 量化与 C 定点参考

在仓库根目录执行（需 BDD100K 10K 数据集、PyTorch 与 x64 GCC；自训模型将 `$checkpoint` 替换为你的 `.pt` 路径）：

~~~powershell
$dataset    = 'dataset'
$bundle     = 'models'
$checkpoint = 'training/checkpoints/stage2_semisup_66k/best_recommended.pt'

# 评估 FP32 mIoU 并冻结 100 张板测 RGB 输入集（sample_rgb.bin）
python tools/baseline.py --bundle $bundle --checkpoint $checkpoint --dataset $dataset --device cpu --out runs/fp32

# 128 张训练集分位数校准，导出 weights.bin、graph.json、program.bin 与 C 头文件
python tools/quantize.py --bundle $bundle --checkpoint $checkpoint --dataset $dataset --tail 0.0002 --device cpu --out runs/ptq

# 编译主机 C 定点引擎，在 1,000 张 val 上复现 INT8 mIoU 并生成板测逐字节参考
python tools/evaluate_int8.py --bundle $bundle --dataset $dataset --package runs/ptq --baseline runs/fp32 --device cpu --out runs/ref

# 核验 ARM 优化定点路径与标准 C 参考等价
python tools/verify_reference.py --package runs/ptq --reference runs/ref --baseline runs/fp32 --out runs/ref/arm_equivalence.json --arm-opt
~~~

### 3. HLS IP、Vivado 125 MHz 签核、协同仿真与 ARM 固件构建

需 Windows + Vivado / Vivado HLS / SDK 2018.3，并已从 [v2.0 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v2.0) 将主交付包解压到 `release/mobilenetv3-ax7021b`（同板 A/B 验收另需同一 Release 中的基线对照包 `mobilenetv3-ax7021b-baseline.zip`，解压至 `release/mobilenetv3-ax7021b-baseline`）：

~~~powershell
& ./scripts/build_hls.ps1 -BuildId pipelined_stem
& ./scripts/build_release_fpga.ps1 -BuildId pipelined_stem
& ./scripts/cosim_stem.ps1 -BuildId pipelined_stem
& ./scripts/build_firmware.ps1 -Bsp 'C:/path/to/ax7021b_bsp'
~~~

### 4. AX7021B 实板批测、60 秒长测与同板 A/B 验收

- 若第 2 步使用**预置冻结源权重**，可直接以 `$package = 'release/mobilenetv3-ax7021b'` 上板；
- 若第 2 步使用**自训新权重**（或同时验收第 3 步新编译的 ARM 固件），先执行 `pack-model` 将 `runs/ptq`（及可选 `--firmware runs/firmware/mobilenet.elf`）装入与 `runs/ref` 哈希匹配的交付包，再上板：

~~~powershell
# 在设备管理器的「端口 (COM 和 LPT)」中确认板卡的 USB 串口。
[System.IO.Ports.SerialPort]::GetPortNames()
$port = Read-Host '请输入板卡实际使用的串口（如 COM3）'

# 选项 A：使用预置冻结权重对应的主交付包
$package = 'release/mobilenetv3-ax7021b'

# 选项 B（自训新权重 / 自编译 ELF）：先装配与 runs/ref 配套的交付包，再改为 $package = 'runs/custom_package'
# python tools/package_release.py pack-model --template release/mobilenetv3-ax7021b --model runs/ptq --baseline runs/fp32 --reference runs/ref --out runs/custom_package
# python tools/run_board.py --package runs/custom_package --verify-package

$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
foreach ($mode in 'smoke','batch','long') {
    python tools/run_board.py --package $package --port $port --mode $mode `
      --baseline runs/fp32 --reference runs/ref --out "runs/$($mode)_$stamp"
    if ($LASTEXITCODE) { throw "Board test failed: $mode" }
}

# 使用冻结模型验收自建候选 bitstream（验收新编译 ELF 时追加 -Firmware runs/firmware/mobilenet.elf）
& ./scripts/test_stem_ab.ps1 -BuildId pipelined_stem -Run stem_board_01 `
  -Baseline runs/fp32 -Reference runs/ref -Port $port

# 自训模型的 A/B 使用同一批 RGB，并为两个模型分别生成 C 定点参考
# python tools/evaluate_int8.py --bundle models --dataset dataset --package release/mobilenetv3-ax7021b-baseline/model --baseline runs/fp32 --device cpu --out runs/ref-baseline
# & ./scripts/test_stem_ab.ps1 -Run stem_custom_01 -CandidatePackage runs/custom_package -Baseline runs/fp32 -BaselineReference runs/ref-baseline -Reference runs/ref -Port $port
~~~

- [模型训练与 66K 半监督蒸馏](training/README.md)
- [批测、长测与融合对照](docs/reproduce.md)
- [HLS、Vivado 和固件构建及驻留换模](docs/build.md)
- [板端验收数据与同板对照](docs/benchmarks.md)
- [模型与数据](models/README.md)

本仓库代码采用 [MIT License](LICENSE)，BDD100K 数据集、VLTSeg 教师权重（CC BY-NC 4.0）与上游预训练权重沿用各自原始许可。
