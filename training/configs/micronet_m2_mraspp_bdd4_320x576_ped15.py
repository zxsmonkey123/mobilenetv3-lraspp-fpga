"""Fine-tune four-class MicroNet-M2 with a 1.5x Pedestrian CE weight."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('micronet_m2_mraspp_bdd4_320x576.py')
spec = dict(run_path(str(base_config))['spec'], epochs=20, lr=1e-4,
            ce_class_weights=(1.0, 1.0, 1.0, 1.5))
