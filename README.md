# MobileNetV3-Small + LR-ASPP on ALINX AX7021B

面向 AX7021B（XC7Z020）的四类 BDD100K 语义分割部署工程。当前版本为 v1.2，沿用 v1.1 已签核的硬件与模型。PL 运行在 125 MHz，支持 DDR 动态激活 LUT 与 op 10→11 层间融合。

| 指标 | 结果 |
|---|---:|
| BDD100K val C 定点 INT8 mIoU，1,000 张 | 73.801% |
| C 定点 INT8 行人 IoU | 27.283% |
| 板端持续吞吐，60.032 s 完成 1,557 帧 | 25.936 FPS |
| 出帧间隔 P95 | 38.557 ms |
| 单帧延迟 P95 | 45.365 ms |
| 首图节点校验 | 113/113 逐字节一致 |

板端计时从已缩放 RGB 在 DDR 内就绪开始，到掩膜写回 DDR 为止。详情见 [v1.1 板测与验收口径](docs/benchmarks.md)。

## 快速上板

需要 Windows、Python 3.11、Xilinx SDK 2018.3 的 XSCT、AX7021B、JTAG 和板端串口。在 **PowerShell** 中进入本目录。从 [v1.2 Release](https://github.com/zxsmonkey123/mobilenetv3-lraspp-fpga/releases/tag/v1.2) 下载交付 ZIP 和对应的 SHA-256 校验文件。将 ZIP 解压到 `release/mobilenetv3-ax7021b-v1.2/`。

~~~powershell
python -m pip install -r requirements.txt
python tools/run_board.py --package release/mobilenetv3-ax7021b-v1.2 --verify-package
python tools/run_board.py --package release/mobilenetv3-ax7021b-v1.2 --mode smoke --port COM5 --out runs/smoke-v1.2
~~~

串口号按实际连接填写。XSCT 安装在其他位置时加 `--xsct "实际路径/xsct.bat"`。脚本会复位板卡，通过 JTAG 装载并校验板端输出。每次使用新的输出目录。成功时可查看 `performance.json`、`first_board_mask.png` 和原始日志。快速上板包的输入是合成 RGB 测试图。

- [冻结首图逐层验证](evidence/board/smoke/performance.json)
- [正式板测数据复跑与文件结构](docs/reproduce.md)
- [HLS、Vivado 和固件构建](docs/build.md)
- [模型输入、类别和权重说明](models/README.md)
- [公开发布前的许可说明](LICENSE.md)
