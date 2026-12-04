"""Resolution-only comparison for the narrow Fast-SCNN student."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('stage2_dsnet_head64_to_fastscnn_narrow.py')
spec = dict(run_path(str(base_config))['spec'], size=(320, 576))
