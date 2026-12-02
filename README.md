# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

面向 AX7021B（XC7Z020）的四类 BDD100K INT8 语义分割部署工程。v1.4 部署新的 INT8 权重，沿用 v1.3 的 bitstream 和 ELF，启用 op 2→3 与 op 10→11 融合，支持从 DDR 加载模型算子参数、权重和激活查找表。

| 指标 | v1.4 |
|---|---:|
| PL 时钟 | 125 MHz |
| 持续吞吐，60.016258 s 完成 1,600 帧 | **26.659 FPS** |
| 出帧间隔 P95 | 37.519 ms |
| 单帧延迟 P95 | 44.621 ms |
| BDD100K val 1,000 张 C 定点 INT8 mIoU | 76.1048% |
| 行人 IoU | 34.5810% |
| 合成首图节点校验 | 113/113 逐字节一致 |

板端计时从已缩放 RGB 在 DDR 中就绪开始，到掩膜写回 DDR 为止。[v1.4 验收数据与计时口径](docs/benchmarks.md)

## 快速上板

需要 Windows、Python 3.11、Xilinx SDK 2018.3 的 XSCT、AX7021B、JTAG 和板端串口。下载 ZIP 及 SHA-256 校验文件，将 ZIP 解压到仓库的 `release/` 目录，得到 `release/mobilenetv3-ax7021b-v1.4/`。[v1.4 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.4)

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --verify-package
python tools/run_board.py --mode smoke --port COM5 --out runs/smoke-v1.4
~~~

将 `COM5` 改为实际串口，并为每次运行选择新的输出目录。若 SDK 安装在其他位置，使用 `--xsct` 指定 `xsct.bat`。脚本通过 JTAG 装载板卡，逐字节比较合成图的逐层 trace、logits 和掩膜。

- [批测、长测与融合对照](docs/reproduce.md)
- [HLS、Vivado 和固件构建及驻留换模](docs/build.md)
- [模型与数据](models/README.md)

本仓库代码采用 [MIT License](LICENSE)，BDD100K 数据集与上游预训练权重沿用各自原始许可。
