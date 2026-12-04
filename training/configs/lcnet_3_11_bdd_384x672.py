"""Supervised LCNet-3-11 baseline on the shared BDD100K split."""

spec = dict(
    model='lcnet_3_11',
    size=(384, 672),
    epochs=100,
    lr=0.001,
)
