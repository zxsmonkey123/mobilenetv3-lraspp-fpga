"""Supervised four-class BDD10K baseline for MobileNetV3-Small and LR-ASPP."""

spec = dict(
    model='mobilenetv3_small_lraspp',
    label_set='bdd4',
    size=(320, 576),
    epochs=100,
    lr=0.001,
)
