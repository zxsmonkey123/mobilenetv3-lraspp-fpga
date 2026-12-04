"""Train the narrow Fast-SCNN on four grouped BDD10K classes."""

spec = dict(
    model='fastscnn_narrow',
    label_set='bdd4',
    size=(384, 672),
    fusion_channels=64,
    epochs=100,
    lr=0.001,
)
