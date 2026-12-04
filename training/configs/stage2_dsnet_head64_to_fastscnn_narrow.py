spec = dict(
    model='fastscnn_narrow',
    size=(288, 512),
    fusion_channels=64,
    epochs=100,
    lr=0.001,
    kd_weight=0.25,
    cache='work_dirs/soft_dsnet',
    # KD defaults; override per run with --kd-weight / --kd-selection and
    # --kd-min-confidence / --kd-min-purity / [--no-]kd-require-agreement.
    kd_selection='all',
    kd_min_confidence=0.60,
    kd_min_purity=0.75,
    kd_require_agreement=True,
    kd_student_wrong=False,
)
