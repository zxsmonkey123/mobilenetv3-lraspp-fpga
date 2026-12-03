# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

This project deploys INT8 MobileNetV3-Small + LR-ASPP for four-class BDD100K semantic segmentation on the ALINX AX7021B. Version 1.8 overlaps RGB reads with stem window assembly and sustains 30.183 FPS at 125 MHz in the board benchmark. The release includes the tested bitstream, ARM firmware, frozen model and a synthetic smoke test.

v1.8 部署在 ALINX AX7021B 上，用 INT8（8 位整数）模型把道路图像分成其他、道路、车辆和行人四类。首层一边从板端内存读入 RGB 像素，一边为卷积组窗，卷积结果随后直接送入下一层的行缓冲。

## v1.8 指标速览

下表的 P50 为中位数，P95 为 95% 的样本不超过的数值。图像和张量尺寸按「高 × 宽 × 通道」书写。

| 分类 | 指标 | v1.8 实测或配置 |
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

长测计时覆盖已缩放的 RGB 图像在板端内存就绪到掩膜写回。v1.8 已接近 XC7Z020 的物理上限，适合作为冻结部署版本。修改硬件逻辑后需重新布局布线并签核。 [同板对照与统计口径](docs/benchmarks.md#v18-验收数据) · [时序收敛方法](docs/build.md#时序边界与物理极限说明)

## 快速上板

需要 Windows、Python 3.11、Xilinx SDK 2018.3、JTAG 和板端串口。下载 v1.8 ZIP 和 SHA-256 校验文件，将 ZIP 解压到仓库的 `release/` 目录，然后在仓库根目录执行。 [v1.8 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.8)

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --verify-package
python tools/run_board.py --mode smoke --port COM5 --out runs/smoke-v1.8
~~~

按实际连接选择串口，每次运行使用新输出目录。若 SDK 安装在其他位置，用 `--xsct` 指定 `xsct.bat`。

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
