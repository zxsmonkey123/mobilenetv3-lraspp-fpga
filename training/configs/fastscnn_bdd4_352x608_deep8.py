"""Train the eight-block four-class Fast-SCNN at the ten-block convolution budget."""

from pathlib import Path
from runpy import run_path

base_config = Path(__file__).with_name('fastscnn_bdd4_320x576_deep.py')
spec = dict(run_path(str(base_config))['spec'], model='fastscnn_narrow_deep8',
            size=(352, 608), fusion_channels=56)
