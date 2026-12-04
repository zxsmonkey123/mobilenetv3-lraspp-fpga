"""Supervised four-class MicroNet-M2 narrow/deep comparison."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('micronet_m2_mraspp_bdd4_320x576.py')
spec = dict(run_path(str(base_config))['spec'], model='micronet_m2_narrow_deep')
