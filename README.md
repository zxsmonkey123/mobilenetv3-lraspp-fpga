# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

This project deploys INT8 MobileNetV3-Small + LR-ASPP for four-class BDD100K semantic segmentation on the ALINX AX7021B. The PS schedules the FPGA inference pipeline and loads model weights and operator parameters from DDR. The v1.5 deployment runs at 125 MHz and sustains 26.660 FPS in the board benchmark.

面向 AX7021B（XC7Z020）的四类 BDD100K INT8 语义分割部署工程。v1.5 沿用 v1.4 的 INT8 权重，更新空间算子复位接线和 ARM 固件，启用 op 2→3 与 op 10→11 融合，支持从 DDR 加载模型算子参数、权重和激活查找表。

| 指标 | v1.5 |
|---|---:|
| PL 时钟 | 125 MHz |
| 持续吞吐，60.014713 s 完成 1,600 帧 | **26.660 FPS** |
| 出帧间隔 P95 | 37.516 ms |
| 单帧延迟 P95 | 44.618 ms |
| BDD100K val 1,000 张 C 定点 INT8 mIoU | 76.1048% |
| 行人 IoU | 34.5810% |
| 合成首图节点校验 | 113/113 逐字节一致 |
| DSP 用量 | 207 |
| 独立时序复签 WNS / WHS | +0.126 / +0.027 ns |
| 关键 DRC 违规 | 0 |

板端计时从已缩放 RGB 在 DDR 中就绪开始，到掩膜写回 DDR 为止。[v1.5 验收数据与计时口径](docs/benchmarks.md) · [v1.5 时序签核](evidence/v1.5/signoff_pass.txt)

## 系统架构

~~~mermaid
flowchart LR
    subgraph PS_SIDE["处理系统（PS）"]
        PS["Cortex-A9 固件"]
        DDR["共享 DDR"]
        PS <--> DDR
    end
    subgraph PL["可编程逻辑（PL）"]
        HP0["AXI HP0"]
        HP1["AXI HP1"]
        CONV["fastconv_0"]
        POOL["pool_tap（旁路池化）"]
        MASK["maskpost_0"]
        GATE["channelgate_0"]
        SPATIAL["spatialops_0"]
        HP0 <--> CONV
        CONV -.->|采集 AXI 写拍| POOL
        HP1 <--> MASK
        HP1 <--> GATE
        HP1 <--> SPATIAL
    end
    DDR <--> HP0
    DDR <--> HP1

    subgraph PIPE["异步帧间流水"]
        LOGITS["帧 N logits 就绪"] --> POST["maskpost 处理帧 N"]
        STEM["帧 N+1 首层输出就绪"] -.->|固件启动后处理| POST
        STEM --> NEXT["继续计算帧 N+1"]
    end
~~~

Cortex-A9 通过 AXI GP0 配置各 IP。卷积和后处理经 HP0、HP1 分别访问 DDR，帧 N 的掩膜生成与帧 N+1 的推理重叠。

## 合成图演示

| 合成图输入 | C 定点参考掩膜 | 板端输出掩膜 |
|---|---|---|
| ![合成 RGB 输入](evidence/demo/synthetic_rgb.png) | ![C 定点参考掩膜](evidence/demo/synthetic_reference_mask.png) | ![板端输出掩膜](evidence/demo/synthetic_board_mask.png) |

## 快速上板

需要 Windows、Python 3.11、Xilinx SDK 2018.3 的 XSCT、AX7021B、JTAG 和板端串口。下载 ZIP 及 SHA-256 校验文件，将 ZIP 解压到仓库的 `release/` 目录，得到 `release/mobilenetv3-ax7021b-v1.5/`。[v1.5 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.5)

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --verify-package
python tools/run_board.py --mode smoke --port COM5 --out runs/smoke-v1.5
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
