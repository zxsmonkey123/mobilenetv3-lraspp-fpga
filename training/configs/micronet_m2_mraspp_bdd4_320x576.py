"""Four-class BDD10K MicroNet-M2 + MR-ASPP comparison."""

spec = dict(
    model='micronet_m2_mraspp',
    label_set='bdd4',
    size=(320, 576),
    epochs=100,
    lr=0.001,
)
