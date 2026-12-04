"""Supervised FBSNet baseline on the shared BDD100K split."""

spec = dict(
    model='fbsnet',
    size=(384, 672),
    epochs=100,
    lr=0.001,
)
