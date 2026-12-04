# MobileNetV3-Small + LR-ASPP 训练与 66K 半监督蒸馏

本目录包含 BDD100K 四分类语义分割（`Other / Road / Vehicle / Pedestrian`）模型的完整训练代码、配置文件、100K 未标注集防泄漏审计脚本、VLTSeg 教师模型源码，以及各阶段里程碑 FP32 检查点。

## 环境要求

- **学生训练（Stage 0 / Stage 1 / Stage 2）**：推荐 **Linux（或 WSL2）+ CUDA GPU**、Python 3.10+、PyTorch ≥ 2.6，其余依赖见 [requirements_train.txt](requirements_train.txt)。（注：`tools/train_semisup_10k.py` 与 `tools/generate_pseudo_labels.py` 使用了 Linux `fcntl` 文件锁。）
- **教师伪标签生成（可选）**：仅在重新生成 66,164 张伪标签时需要完整 MMCV（CUDA）、MMSegmentation、MMDetection 与 xFormers，见 [VLTSeg/requirements.txt](VLTSeg/requirements.txt)。
- **数据集**：按 [根目录 README](../README.md#获取与整理-bdd100k-数据集) 整理 BDD100K 数据集，默认位于 `../dataset/`（Stage 0 仅需 10K；伪标签与半监督阶段另需 `bdd100k_images_100k`）。

## 预置里程碑检查点

`checkpoints/` 下保留了各阶段产出的 FP32 检查点，如需跳过前置训练直接进入指定阶段或直接开展量化部署，可按需复用：

| 阶段 | 检查点路径 | 说明 |
|---|---|---|
| Stage 0a | `checkpoints/stage0_supervised/original_epoch70_best.pt` | BDD4 纯监督基线（epoch 70） |
| Stage 0b | `checkpoints/stage0_supervised/weighted_epoch3_best.pt` | 1.5× 行人 CE 加权微调（早期基线源权重） |
| Stage 0c | `checkpoints/stage0_supervised/rare_ped_dice/best_pedestrian.pt` | Rare Crop + Weighted CE + Dice + Ped Dice（Stage 1 起点） |
| Stage 1 | `checkpoints/stage1_semisup_10k/best_recommended.pt` | 10K 伪标签半监督第 20 轮（Stage 2 起点） |
| Stage 2 | `checkpoints/stage2_semisup_66k/best_recommended.pt` | 66K 半监督第 25 轮（当前部署冻结源权重） |

---

## 1. Stage 0：纯监督训练与精细微调

以下所有命令均在 `training/` 目录下执行：

~~~bash
# 1) 从零训练 BDD4 MobileNetV3-Small + LR-ASPP 基础模型
python -m tools.train configs/mobilenetv3_small_lraspp_bdd4_320x576.py \
  --dataset-root ../dataset --supervised \
  --batch-size 32 --workers 8 --seed 0 --amp \
  --out work_dirs/bdd4/mobilenetv3_small_lraspp_bdd4_320x576_seed0_b32w8

# 2) 行人 1.5x CE 加权微调（20 epochs）
python -m tools.train configs/mobilenetv3_small_lraspp_bdd4_320x576_ped15.py \
  --dataset-root ../dataset --supervised \
  --init work_dirs/bdd4/mobilenetv3_small_lraspp_bdd4_320x576_seed0_b32w8/best.pt \
  --batch-size 32 --workers 8 --seed 0 --amp \
  --out work_dirs/bdd4/mobilenetv3_small_lraspp_bdd4_320x576_ped15_e20_seed0_b32w8

# 3) 受控监督微调（Rare Crop + Weighted CE + Multiclass/Pedestrian Dice，20 epochs）
python -m tools.train_bdd4 rare_ped_dice \
  --dataset-root ../dataset --out runs/stage0_bdd4/rare_ped_dice
~~~

> 提示：可在 CPU 上运行 `python -m tests.test_rare_crop` 与 `python -m tests.test_selective_kd` 验证数据采样与损失函数逻辑。

---

## 2. 100K 数据防泄漏审计与 VLTSeg 伪标签生成

如需重新生成 66,164 张教师伪标签，先从 [Zenodo Record 14766160](https://zenodo.org/records/14766160) 下载 VLTSeg（EVA02-CLIP-L + Mask2Former）教师权重 `vltseg_checkpoint_bdd100k_1.pth`（CC BY-NC 4.0），放入 `VLTSeg/checkpoints/vltseg_checkpoint_bdd100k_1.pth`。

~~~bash
# 1) 对 100K 未标注集去重并排除与 10K train/val/test 重叠的样本，产出 66,164 张清洁清单
cd BDD100K_Audit
python audit_bdd100k_full.py --dataset-root ../../dataset --out ../runs/bdd100k_audit
cd ..

# 2) 生成 10K Pilot 伪标签、在真值 val 集评估质量并审计
python -m tools.generate_pseudo_labels \
  --config configs/templates/pseudo_label_config.local.yaml \
  --audit-csv runs/bdd100k_audit/data_audit_v2/unlabeled_train_clean.csv \
  --limit 10000 --out runs/pseudo_bdd4/pilot_10000

python -m tools.evaluate_pseudo_labels \
  --config configs/templates/pseudo_label_config.local.yaml \
  --out runs/pseudo_bdd4/evaluation_10000

python -m tools.audit_pseudo_labels \
  --pilot runs/pseudo_bdd4/pilot_10000 \
  --audit-dir runs/bdd100k_audit/data_audit_v2 \
  --out runs/pseudo_label_audit_v2

# 3) 扩展生成剩余 56,164 张伪标签并输出 66,164 全量清单（precheck -> generate -> audit）
for mode in precheck generate audit; do
  python -m tools.generate_pseudo_remaining \
    --mode "$mode" \
    --config configs/templates/pseudo_remaining_56164.local.yaml \
    --out runs/pseudo_bdd4/full_66164
done
~~~

---

## 3. Stage 1（10K）与 Stage 2（66K）半监督学生训练

运行前按实际路径核对 `configs/templates/semisup_vltseg_10k.local.yaml` 与 `configs/templates/semisup_vltseg_66k_30ep.local.yaml`（若使用自训前置权重，需同步更新其中的 `checkpoint` 与 `student_sha256`）。两阶段均要求先跑单 batch `--smoke` 校验，再启动正式训练：

~~~bash
# Stage 1：10K 伪标签 + 7K 真值（20 epochs）
python -m tools.train_semisup_10k \
  --config configs/templates/semisup_vltseg_10k.local.yaml \
  --smoke --out runs/semisup_10k_smoke

python -m tools.train_semisup_10k \
  --config configs/templates/semisup_vltseg_10k.local.yaml \
  --smoke-report runs/semisup_10k_smoke/smoke_report.json \
  --out runs/semisup_10k

python -m tools.evaluate_semisup --out runs/semisup_10k

# Stage 2：66,164 伪标签 + 7K 真值（30 epochs，第 25 轮对应当前部署源权重）
python -m tools.train_semisup_66k \
  --config configs/templates/semisup_vltseg_66k_30ep.local.yaml \
  --smoke --out runs/semisup_66k_smoke

python -m tools.train_semisup_66k \
  --config configs/templates/semisup_vltseg_66k_30ep.local.yaml \
  --smoke-report runs/semisup_66k_smoke/smoke_report.json \
  --out runs/semisup_66k

python -m tools.evaluate_semisup --out runs/semisup_66k
~~~

训练完成后得到候选 FP32 模型 `runs/semisup_66k/checkpoints/best_recommended.pt`，返回仓库根目录按 [README.md](../README.md#复现完整实验流程) 继续执行 INT8 量化、C 定点评估、FPGA 构建与上板验收。

---

## 专题说明

- [10K / 66K 半监督训练细则](README_semisup_10k.md)
- [VLTSeg 教师伪标签生成说明](README_pseudo_labels.md)
- [56,164 剩余样本扩展生成说明](README_pseudo_remaining_56164.md)
- [BDD100K 100K 数据审计说明](BDD100K_Audit/README.md)
- [早期 DSNet / Fast-SCNN 蒸馏说明（历史参考）](README_fastscnn_legacy.md)
