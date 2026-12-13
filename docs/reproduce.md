# 板端复现

先按 [README](../README.md) 运行合成首图。确认 JTAG 和 115200 波特串口可用，关闭占用串口的终端。一次只运行一个板测进程。默认 XSCT 位于 `D:/Xilinx/SDK/2018.3/bin/xsct.bat`。

## 生成固定百图

在 Windows x64、Python 3.10 上安装 requirements.txt、PyTorch 和匹配的 torchvision。主机 C 参考默认使用 Vivado 2018.3 自带的 64 位 GCC，亦可用环境变量 `MOBILENET_HOST_GCC` 指定 gcc.exe。按 README 准备 BDD100K 和运行 baseline.py。固定输入的 samples.json 记录了随机种子、样本顺序与像素摘要。

若只复测已冻结的模型，在仓库根目录使用以下命令生成参考，可以跳过重新量化。不同软件版本可能影响量化舍入，请确认权重、程序和输入的哈希与 [发布清单](../evidence/manifest.json) 一致。

~~~powershell
python -m pip install -r requirements.txt numpy==1.26.4
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python tools/baseline.py --bundle models --dataset dataset --device cpu `
  --checkpoint training/checkpoints/stage2_semisup_66k/best_recommended.pt --out runs/fp32
python tools/evaluate_int8.py --bundle models --dataset dataset `
  --package release/mobilenetv3-ax7021b/model --baseline runs/fp32 --device cpu --out runs/ref
~~~

## 验收

按 README 第 4 节顺序执行。每次指定全新的输出目录。首图比对 113 个节点，批测比对全部 logits 和掩膜，长测检查帧次序、总数、末帧 CRC 和回读字节。以 UART 的 PREFETCH,31、EXTRA_FUSION,63 和 DW_PREFETCH,255 核对配置。固定百图另校验诊断链的输出、帧号和时间戳。

首次必须完整下装。若同一板卡自批测后未重置、bitstream 和输入完全相同，长测可加 `--reload-model` 复用 DDR 内的 RGB。它会重新下载程序、权重和 ELF。换包、换输入或断电后应完整下装。

将五次输出按 smoke、batch、long1、long2、long3 命名并放在同一目录后，可对完整本地记录执行以下检查。仓库 evidence 仅保留便于复查的结果及逐帧记录。

~~~powershell
python tools/package_release.py check-board release/mobilenetv3-ax7021b runs
~~~
