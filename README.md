# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

This project deploys INT8 MobileNetV3-Small + LR-ASPP for four-class BDD100K semantic segmentation on the ALINX AX7021B. Version 1.8 overlaps RGB reads with stem window assembly and sustains 30.183 FPS at 125 MHz in the board benchmark. The release includes the tested bitstream, ARM firmware, frozen model and a synthetic smoke test.

面向 AX7021B（XC7Z020）的四类 BDD100K INT8 语义分割。v1.8 保留 op 2→3、10→11、13→14 和 18→19 四组融合，在首层重叠执行 RGB 读入与双像素组窗，并将激活直接送入深度卷积行缓冲。v1.8 沿用 v1.7 的 ARM 固件、64 位 SE 门控和冻结 INT8 模型，通过异步 maskpost 将掩膜写回与下一帧卷积重叠。

| 指标 | v1.8 |
|---|---:|
| PL 时钟 | 125 MHz |
| 60.033805 s 完成 1,812 帧 | **30.183 FPS** |
| 墙钟每帧 | 33.131 ms |
| 出帧间隔 P95 | 33.134 ms |
| 单帧延迟 P95 | 38.213 ms |
| BDD100K val 1,000 张 C 定点 INT8 mIoU | 76.1048% |
| 行人 IoU | 34.5810% |
| 首图 | 113/113 节点逐字节一致 |
| 独立复签 WNS / WHS | +0.007 / +0.011 ns |
| 关键 DRC | 0 |
| LUT | 47,134 / 53,200 (88.60%) |
| FF | 38,480 / 106,400 (36.17%) |
| BRAM Tile | 131.5 / 140 (93.93%) |
| DSP | 214 / 220 (97.27%) |
| Slice | 13,294 / 13,300 (99.95%) |

v1.8 已接近 XC7Z020 的物理上限。Slice 占用 99.95%，独立复签 WNS 为 +0.007 ns、WHS 为 +0.011 ns，适合作为冻结部署版本。修改硬件逻辑后容易遇到布线拥塞或时序违例，需重新进行布局布线与时序签核。 [资源报告](evidence/v1.8/final_utilization.rpt) · [时序收敛方法](docs/build.md#时序边界与物理极限说明)

计时从已缩放 RGB 在 DDR 就绪到掩膜写回 DDR，含末帧排空。 [板测记录](docs/benchmarks.md) · [签核记录](evidence/v1.8/signoff_pass.txt)

## 快速上板

需要 Windows、Python 3.11、Xilinx SDK 2018.3、JTAG 和板端串口。下载 v1.8 ZIP 和 SHA-256 校验文件，将 ZIP 解压到仓库的 `release/` 目录，然后在仓库根目录执行。 [v1.8 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.8)

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --verify-package
python tools/run_board.py --mode smoke --port COM5 --out runs/smoke-v1.8
~~~

按实际连接选择串口，每次运行使用新输出目录。若 SDK 安装在其他位置，用 `--xsct` 指定 `xsct.bat`。回退时将 v1.7 ZIP 解压到同一目录，通过 JTAG 完整加载。 [v1.7 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.7)

~~~powershell
python tools/run_board.py --package release/mobilenetv3-ax7021b-v1.7 --verify-package
python tools/run_board.py --package release/mobilenetv3-ax7021b-v1.7 --mode smoke --port COM5 --out runs/smoke-v1.7-rollback
~~~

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
