"""Selective four-class distillation fine-tuning for MicroNet-M2."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('micronet_m2_mraspp_bdd4_320x576.py')
spec = dict(run_path(str(base_config))['spec'], epochs=20, lr=1e-4,
            kd_weight=0.10, kd_selection='selective',
            kd_min_confidence=0.60, kd_min_purity=0.75,
            kd_require_agreement=True, kd_student_wrong=False)
