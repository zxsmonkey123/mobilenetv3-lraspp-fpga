"""Width comparison using the project's Fast-SCNN implementation."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('stage2_dsnet_head64_to_fastscnn_narrow_384x672.py')
spec = dict(run_path(str(base_config))['spec'], width='standard', fusion_channels=128)
