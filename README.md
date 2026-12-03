# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

This project deploys INT8 MobileNetV3-Small + LR-ASPP for four-class BDD100K semantic segmentation on the ALINX AX7021B. The PS schedules the FPGA inference pipeline and loads model weights and operator parameters from DDR. The v1.6 deployment runs at 125 MHz and sustains 28.005 FPS in the board benchmark.

面向 AX7021B（XC7Z020）的四类 BDD100K INT8 语义分割部署工程。v1.6 使用 v1.5 的 INT8 模型，将 SE 门控升级为 64 位、8 lane AXI burst。启用 op 2→3 与 op 10→11 融合，支持从 DDR 加载模型算子参数、权重和激活查找表。

| 指标 | v1.6 |
|---|---:|
| PL 时钟 | 125 MHz |
| 持续吞吐，60.025736 s 完成 1,681 帧 | **28.005 FPS** |
| 出帧间隔 P95 | 35.714 ms |
| 单帧延迟 P95 | 42.804 ms |
| BDD100K val 1,000 张 C 定点 INT8 mIoU | 76.1048% |
| 行人 IoU | 34.5810% |
| 合成首图节点校验 | 113/113 逐字节一致 |
| DSP 用量 | 213 |
| 独立时序复签 WNS / WHS | +0.023 / +0.050 ns |
| 关键 DRC 违规 | 0 |

板端计时从已缩放 RGB 在 DDR 中就绪开始，到掩膜写回 DDR 为止。[v1.6 验收数据与计时口径](docs/benchmarks.md) · [v1.6 时序签核](evidence/v1.6/signoff_pass.txt)

## 快速上板

需要 Windows、Python 3.11、Xilinx SDK 2018.3 的 XSCT、AX7021B、JTAG 和板端串口。下载 ZIP 和 SHA-256 校验文件，将 ZIP 解压到仓库的 `release/` 目录。部署时使用包内配对的 bitstream 和 ELF。[v1.6 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.6)

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --verify-package
python tools/run_board.py --mode smoke --port COM5 --out runs/smoke-v1.6
~~~

将 `COM5` 改为实际串口，并为每次运行选择新的输出目录。若 SDK 安装在其他位置，使用 `--xsct` 指定 `xsct.bat`。脚本通过 JTAG 装载板卡，逐字节比较合成图的逐层 trace、logits 和掩膜。

## 获取与整理 BDD100K 数据集

本仓库不包含 BDD100K 原始数据。请先阅读并遵守 [BDD100K 官方许可](http://bdd-data.berkeley.edu/download.html)（教育、科研与非商业用途免费），通过 [BDD100K 官方项目页](https://www.vis.xyz/bdd100k/) 或 [UC Berkeley 下载页](http://bdd-data.berkeley.edu/download.html) 获取以下两个压缩包（若官方门户临时不可达，也可使用保留原版许可的公开镜像获取同名压缩包）：

- **10K Images**：`bdd100k_images_10k.zip`（含 `train` 7,000 张、`val` 1,000 张 `.jpg`）
- **Segmentation**：`bdd100k_seg_maps.zip`（含对应 `*_train_id.png` 语义分割标注）

解压后按如下结构整理到同一个数据集根目录（例如 `dataset/`）：

~~~text
dataset/
├── bdd100k_images_10k/
│   ├── train/   # 7,000 张 *.jpg
│   └── val/     # 1,000 张 *.jpg
└── bdd100k_seg_maps/
    └── labels/
        ├── train/   # 7,000 张 *_train_id.png
        └── val/     # 1,000 张 *_train_id.png
~~~

> 说明：只需保留官方 19 类 `*_train_id.png` 标注（无需 `*_color.png`，也无需手动转换 4 类标签）；`models/distill/data.py` 会在加载时通过 `BDD4_LUT` 自动映射为 `Other / Road / Vehicle / Pedestrian`（忽略 `255`）。运行 `tools/baseline.py` 时会自动核验 `val` 集 1,000 张图像的文件列表校验和。

- [批测、长测与融合对照](docs/reproduce.md)
- [HLS、Vivado 和固件构建及驻留换模](docs/build.md)
- [模型与数据](models/README.md)

本仓库代码采用 [MIT License](LICENSE)，BDD100K 数据集与上游预训练权重沿用各自原始许可。
