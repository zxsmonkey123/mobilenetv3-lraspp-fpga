spec = dict(
    model='dsnet_head64',
    size=(512, 896),
    epochs=30,
    lr=0.0001,
    kd_weight=0.25,
    cache='work_dirs/soft_vltseg',
)
