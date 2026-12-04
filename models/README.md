# 模型和数据

模型为 MobileNetV3-Small + LR-ASPP。输入为 320×576 RGB、HWC、uint8。输出为 40×72×4 量化 logits 和 320×576 uint8 掩膜。类别为 Other、Road、Vehicle、Pedestrian，忽略标号 255。

发布包包含 622,144 字节 INT8 权重、模型图、DDR 算子程序 program.bin 和生成头文件。该模型的工作分支使用 BDD100K 的 128 张训练图做校准，独立 1,000 张验证图评估。完整数据按 [BDD100K 官方项目](https://www.vis.xyz/bdd100k/) 获取，并按训练工程的 BDD4 标注结构准备。

数据根目录下，RGB 图放在 `bdd100k_images_10k/{train,val}/`，对应分割标签放在 `bdd100k_seg_maps/labels/{train,val}/`。软件评估根据同名文件配对。
外部模型 bundle 是训练工程提供的目录，包含与检查点配套的 `distill/` 包。`--bundle` 将该目录加入 Python 导入路径，评估工具从中加载模型与数据预处理。仓内 `models/distill/` 保留部署所需的实现，可用 `--bundle models` 评估与这份实现兼容的单个检查点。历史双检查点评估还需要 `training/reference/fp32_golden.npz`（传入 `--bundle training`）。

软件评估另需 PyTorch、torchvision 和 x64 GCC，`MOBILENET_HOST_GCC` 可指定编译器。以下命令从仓库根目录运行，`$dataset` 指向已有数据集根目录。

~~~powershell
$bundle = 'training'
$ckpt = 'training/checkpoints/stage0_supervised'
$dataset = 'dataset'
python tools/baseline.py --bundle $bundle --checkpoints $ckpt --dataset $dataset --device cpu --out runs/fp32
python tools/quantize.py --bundle $bundle --checkpoint "$ckpt/weighted_epoch3_best.pt" --dataset $dataset --tail 0.0002 --device cpu --out runs/ptq
python tools/evaluate_int8.py --bundle $bundle --dataset $dataset --package runs/ptq --baseline runs/fp32 --device cpu --out runs/ref
python tools/verify_reference.py --package runs/ptq --reference runs/ref --baseline runs/fp32 --out runs/ref/arm_equivalence.json --arm-opt
~~~

上面的双检查点评估会读取历史 FP32 golden，量化示例选用其中的 `weighted_epoch3_best.pt`。当前部署模型使用 66K 半监督重训第 25 轮的 `best_recommended.pt`。复现当前部署权重时，将下面两个命令指向同一份重训检查点，再继续运行上面的定点评估命令。

~~~powershell
$checkpoint = 'training/checkpoints/stage2_semisup_66k/best_recommended.pt'
python tools/baseline.py --bundle models --checkpoint $checkpoint --dataset $dataset --device cpu --out runs/fp32
python tools/quantize.py --bundle models --checkpoint $checkpoint --dataset $dataset --tail 0.0002 --device cpu --out runs/ptq
~~~

单检查点模式评估所选模型并生成相同格式的固定板测输入。历史 golden 对照仅适用于双检查点模式。

以上流程生成软件定点参考。交付包内提供冻结 INT8 权重、DDR 程序和激活 LUT。软件评估读取同一模型的 BDD100K val 精度记录。 [INT8 评估](../evidence/v1.4/reference/int8_metrics.json) 替换权重和算子图前需要重新核对固件头文件、硬件查表和部署 ABI。
