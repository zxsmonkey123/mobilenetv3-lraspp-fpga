# BDD100K Teacher pseudo labels

The available Teacher is the BDD100K VLTSeg EVA02-CLIP-L + Mask2Former model.
The YAML pins the checkpoint SHA-256 and preserves its original resize, RGB
normalization and sliding-window inference. The 19 positive query-mixture
scores are normalized using softmax(log(score)), then summed in FP32 according
to the project's BDD4_LUT. Try multiple coverage thresholds before choosing one.

The audited CSV must contain exactly 66,164 unique passed 100K train paths.
The seed produces nested 2/1,000/10,000/full selections. Use a different output
directory for each stage. Repeat the same invocation to resume or retry;
successfully journaled mask and confidence pairs are skipped. Output masks are
original-size PNGs with classes 0–3 and ignore 255. Confidence is a uint16 PNG,
round(probability times 65535), including pixels ignored in the mask. Read the
manifest, generation configuration, class statistics and failed-file log together.

Complete the 1,000-image run before launching the 10,000-image pilot. Evaluate
the finished pilot with evaluate_pseudo_labels on the frozen 1,000 labeled
validation pairs. Precision is measured on predicted pixels. Recall and IoU
count ignored predictions for the true class as missed pixels. Coverage is
reported separately. Pilot images have no ground truth, so their quality can
be inspected visually without using them to calculate accuracy. Visualizations
show RGB, ground truth and prediction for validation, and RGB and prediction
for the pilot.

A full generation requires explicit user approval. Existing Student weights,
network files, FPGA sources and the original dataset are outside the output path.

The AutoDL MMCV compiled deformable-attention kernel emitted an architecture
error on the RTX 4080 SUPER. The generator uses the equivalent upstream
MMCV PyTorch attention implementation in FP32 on CUDA, while retaining FP16
autocast around the rest of inference. Use separate outputs from the earlier
compatibility probe. A two-image probe is not a throughput benchmark.

The checkpoint was matched to the Zenodo release by MD5
1677b5b60e877ce39c831db8b46f3a61. See https://zenodo.org/records/14766160.
The published checkpoint is licensed CC BY-NC 4.0.
