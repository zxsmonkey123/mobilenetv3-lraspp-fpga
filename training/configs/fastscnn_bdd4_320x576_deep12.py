"""Train the twelve-block four-class Fast-SCNN branch at 320x576."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('fastscnn_bdd4_320x576_deep.py')
spec = dict(run_path(str(base_config))['spec'], model='fastscnn_narrow_deep12')
