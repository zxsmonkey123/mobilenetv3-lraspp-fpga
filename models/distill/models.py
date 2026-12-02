"""MobileNetV3-Small with an LR-ASPP segmentation head."""

import torch

from distill.data import LABEL_SETS


def build_model(spec):
    if spec['model'] == 'mobilenetv3_small_lraspp':
        from distill.mobilenetv3_lraspp import MobileNetV3SmallLRASPP
        classes = LABEL_SETS[spec.get('label_set', 'bdd19')]
        return MobileNetV3SmallLRASPP(len(classes))
    raise ValueError(f"Unknown model: {spec['model']}")


def load_model_weights(model, path, allow_dsnet_aux=False):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    clean = {}
    for key, value in state.items():
        key = key.removeprefix('module.').removeprefix('model.')
        if allow_dsnet_aux and key.startswith(('seghead_p.', 'seghead_d.')):
            continue
        if key in clean:
            raise ValueError(f'Duplicate checkpoint entry: {key}')
        clean[key] = value
    model.load_state_dict(clean, strict=True)
    return checkpoint
