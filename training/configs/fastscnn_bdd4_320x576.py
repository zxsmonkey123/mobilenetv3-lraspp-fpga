"""Match the four-class Fast-SCNN baseline at a lower input resolution."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('fastscnn_bdd4_384x672.py')
spec = dict(run_path(str(base_config))['spec'], size=(320, 576))
