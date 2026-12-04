# BDD4 semi-supervised Student

Run from the existing AutoDL project as Python modules. Use the YAML paths
as pinned. The preflight verifies the Student SHA-256, epoch and supervised
settings, the audited pseudo selection, its exclusion lists, path pairing,
confidence encoding, and the frozen validation SHA. Smoke mode updates one
mixed batch in memory and saves only a report. Formal mode requires that
report for the exact same experiment configuration.

Ground truth reuses BDDDistillDataset and the historical Rare Crop/flip +
weighted CE/multiclass and pedestrian Dice. The pseudo dataset uses the
already mapped four classes and original confidence divided by 65535.
It applies synchronized flips and nearest-neighbor sampling to aligned
pseudo Mask and confidence pairs. Its CE is normalized by valid pixel
confidence times class weight. The default class weights follow the
historical Student configuration. Only the Student runs during training.

Every epoch uses all 10,000 pseudo images once and shuffled cycling from
the 7,000 GT images, 16+16 per step. The AdamW optimizer is new and uses
the saved supervised LR settings. Resume repeats the formal command with
the same output directory, configuration and smoke report. Epoch states
are atomic. The reported guard band limits Other/Road/Vehicle IoU loss
to 0.5 pp each and pedestrian precision loss to 1.0 pp by default.

Run tools.evaluate_semisup after training to compare the separately saved
best mIoU, best Pedestrian, and qualifying best candidate. The report names
no recommended checkpoint when none passes the configured criteria.
