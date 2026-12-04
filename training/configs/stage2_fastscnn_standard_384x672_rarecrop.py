"""Standard-width Fast-SCNN with supervised class-centered crops."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('stage2_fastscnn_standard_384x672.py')
spec = dict(
    run_path(str(base_config))['spec'],
    rare_crop_prob=0.25,
    rare_crop_classes=('rider', 'bicycle', 'motorcycle', 'train', 'traffic light',
                       'traffic sign', 'pole', 'person', 'wall', 'fence', 'truck', 'bus'),
)
