# VLTSeg → DSNet-head64 → 窄版 Fast-SCNN

两级教师推理、蒸馏、量化和 INT8 验证均在电脑或服务器运行。部署候选是输入 `288×512`、融合层 64 通道的 Fast-SCNN。网络计算出 `19×36×64` 的分数图，最终输出可通过上采样和 argmax 变为 `288×512` 的类别掩膜。

## 源码与环境

- 教师复用相邻的 `../VLTSeg` 仓库。教师环境需要完整 MMCV CUDA 算子、MMDetection、MMSegmentation 和 xFormers。参考相邻仓库的环境说明。
- DSNet-head64 来自 [DSNet 官方仓库固定提交](https://github.com/takaniwa/DSNet/tree/1a883fc3a71b63f2b15ac7a0e9bb8b0b190ecb48)，源码和 MIT 许可证在 `vendor/dsnet`。移除了未调用的 THOP 导入。
- 窄版 Fast-SCNN 使用 PyTorch 实现，结构参考 [MMSegmentation v1.2.2](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/_base_/models/fast_scnn.py)。下采样通道为 24、32、48，主干通道为 48、64、96，分割头为 64 通道。学生和 DSNet 训练仅需 Python 3.10+、PyTorch 2.6+、NumPy 和 Pillow。CPU INT8 验证使用 PyTorch 的 FBGEMM 后端。

在本目录执行以下命令。数据默认读 `../../dataset` 下的 BDD100K 10K 图像和 `*_train_id.png` 掩膜。数据位于其他位置时，给所有命令加 `--dataset-root`。默认训练全部 7,000 张，验证 1,000 张。图像、掩膜和软标签共享缩放和翻转，已知竖图只使用图像与掩膜共有的区域。验证只读取人工标注。

## 第一阶段

把 [VLTSeg 的 BDD100K 整网权重](https://zenodo.org/records/14766160) 放到 `../VLTSeg/checkpoints/vltseg_checkpoint_bdd100k_1.pth`。把 [DSNet-head64 的 BDD10K 权重](https://github.com/takaniwa/DSNet#dsnet) 放到 `checkpoints/dsnet_head64_bdd.pth`。

~~~bash
python -m tools.export_teacher --teacher vltseg --checkpoint ../VLTSeg/checkpoints/vltseg_checkpoint_bdd100k_1.pth
python -m tools.train configs/stage1_vltseg_to_dsnet_head64.py --init checkpoints/dsnet_head64_bdd.pth --out work_dirs/stage1 --batch-size 4 --amp
~~~

VLTSeg 在原验证配置的高分辨率滑窗上预测。脚本保存归一化后的 19 类 FP16 概率图，每张缓存为 `19×72×128`，7,000 张约 2.45 GB。再次运行相同命令会跳过已经生成的文件。第一阶段训练 DSNet 的输入为 `512×896`，蒸馏网格为 `64×112`。

## 第二阶段

~~~bash
python -m tools.export_teacher --teacher dsnet --checkpoint work_dirs/stage1/best.pt
python -m tools.train configs/stage2_dsnet_head64_to_fastscnn_narrow.py --out work_dirs/stage2 --batch-size 8 --amp
~~~

两阶段都用人工标注交叉熵和逐像素 KL 损失，默认 KL 权重为 0.25。两个损失均忽略训练标注中的 255 区域。每轮记录总体 mIoU、逐类 IoU、CE、KD、KD 网格统计和 KD 覆盖率，保存 `best.pt` 和可续训的 `last.pt`。输出目录的 `run.json` 记录实际教师缓存路径、`settings.json`（含教师权重 SHA-256）、种子、KD 权重与筛选阈值。续训时使用相同参数、相同输出目录及 `--resume`，省略 `--init`。

做对照时，第二阶段改为 `--supervised` 得到真标签基线，或用 `--soft-cache work_dirs/soft_vltseg` 得到直接蒸馏版本。保持学生结构、训练步数和随机种子一致，每组使用单独的 `--out`。验证时将学生分数上采样到自身输入尺寸并求 argmax，再用最近邻把类别图映射到原始标注尺寸。

### 蒸馏对照开关

- `--soft-cache PATH` 选择教师软标签，例如原始教师 `work_dirs/soft_dsnet` 或 B5 教师 `work_dirs/stage1_frozen_bn_ab.mQXocK/soft_dsnet_b5`。
- `--kd-weight W` 覆盖配置的全局 KL 权重；`0` 等价于纯监督但仍会读取缓存。
- `--kd-selection all|selective`：`all` 是原有的全网格 KD；`selective` 只保留满足条件的网格。
- `--kd-min-confidence 0.60`、`--kd-min-purity 0.75`、`--kd-require-agreement/--no-kd-require-agreement`、`--kd-student-wrong/--no-kd-student-wrong` 调整筛选条件。

选择性 KD 的条件是教师最大类别概率 ≥0.60、真值主类占该网格**有效标注像素**（非 255）的比例 ≥0.75、教师预测等于真值主类，可选再要求学生当前预测不等于真值主类。网格与 255 像素的对应关系由学生输入尺寸和软标签网格的整数倍关系确定，图像、掩膜和软标签在数据集中共享缩放与左右翻转。

覆盖率定义为每轮 `kd_selected_grids / kd_valid_grids`：分子是实际参与 KD 的网格数，分母是至少含一个有效标注像素的网格数；`kd_total_grids` 是全部网格数（含全 255 网格）。纯监督运行记录为 0。某批次没有符合条件的网格时该批次 KD 为零，CE 仍正常更新。

同一输出目录保存全部逐轮记录，不要复用已有 `last.pt` 的目录。五组正式对照与种子示例见 `work_dirs/stage2_ablation/`：纯监督、原始教师 KD 0.25、B5 教师 KD 0.25、B5 教师 KD 0.10、B5 教师选择性 KD 0.10。每次换种子时同时换输出目录，例如 `--seed 1 --out .../b5_kd0.10_seed1`。

损失函数的 CPU 检查：`python -m tests.test_selective_kd`。

## 量化和板端验收

~~~bash
python -m tools.train configs/stage2_dsnet_head64_to_fastscnn_narrow.py --init work_dirs/stage2/best.pt --out work_dirs/stage2_qat --qat --epochs 10 --batch-size 8
python -m tools.export_int8 work_dirs/stage2_qat/best.pt --out work_dirs/int8 --evaluate
~~~

QAT 沿用第二阶段的软标签。导出包括 CPU INT8 TorchScript 参考、卷积 INT8 权重、每通道 INT32 偏置与重标定系数、RGB 输入量化查找表、FX 算子图和验证结果。FBGEMM 的激活以 uint8 及零点表示，参考卷积偏置使用 float32 接口。导出的定点卷积参数按 `acc × requant_multiplier × 2^(-requant_right_shift)` 表示重标定比例，板端再加输出零点、舍入并饱和。板端还需实现池化、双线性插值、残差融合和 argmax，并与 CPU 参考逐层核对定点误差。

验收计时从学生尺寸的 RGB 数据在板载 DDR 就绪到类别图写回 DDR，计入板内传输与后处理。以同一验证集比较 CPU INT8 和板端掩膜，并实测持续吞吐是否达到 30 FPS、P95 是否不超过 33.3 ms。当前导出用于移植和数值比对。

## 小规模运行

教师导出可加 `--limit 4`。训练可加 `--epochs 1 --limit-train 4 --limit-val 4 --batch-size 2`。用独立的输出目录保留正式结果。导出 INT8 时可加 `--evaluate --limit-val 4` 查看小样本能否完成整个流程。
