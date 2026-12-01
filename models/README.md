# 模型和数据

模型为 MobileNetV3-Small + LR-ASPP。输入为 320×576 RGB、HWC、uint8。输出为 40×72×4 量化 logits 和 320×576 uint8 掩膜。类别为 Other、Road、Vehicle、Pedestrian，忽略标号 255。

发布包包含 622,144 字节 INT8 权重、模型图和生成头文件。该模型的工作分支使用 BDD100K 的 128 张训练图做校准，独立 1,000 张验证图评估。完整数据按 [BDD100K 官方项目](https://www.vis.xyz/bdd100k/) 获取，并按训练工程的 BDD4 标注结构准备。

数据根目录下，RGB 图放在 `bdd100k_images_10k/{train,val}/`，对应分割标签放在 `bdd100k_seg_maps/labels/{train,val}/`。软件评估根据同名文件配对。
本地整理版中的 `local_data/model_bundle` 包含训练时使用的模型接口与 FP32 golden，`local_data/checkpoints` 保存原始 checkpoint。软件评估另需 PyTorch、torchvision 和 x64 GCC，`MOBILENET_HOST_GCC` 可指定编译器。以下命令从仓库根目录运行，`$dataset` 指向已有数据集根目录。

~~~powershell
$bundle = './local_data/model_bundle'
$ckpt = './local_data/checkpoints'
$dataset = 'C:/path/to/dataset'
python tools/baseline.py --bundle $bundle --checkpoints $ckpt --dataset $dataset --device cpu --out runs/fp32
python tools/quantize.py --bundle $bundle --checkpoint "$ckpt/weighted_epoch3_best.pt" --dataset $dataset --tail 0.0002 --device cpu --out runs/ptq
python tools/evaluate_int8.py --bundle $bundle --dataset $dataset --package runs/ptq --baseline runs/fp32 --device cpu --out runs/ref
python tools/verify_reference.py --package runs/ptq --reference runs/ref --baseline runs/fp32 --out runs/ref/arm_equivalence.json --arm-opt
~~~

以上流程生成软件定点参考。硬件使用的冻结 LUT 包随发布包提供。替换权重和算子图前需要重新核对固件头文件、硬件查表和部署 ABI。

