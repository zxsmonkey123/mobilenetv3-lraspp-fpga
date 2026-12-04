"""DSNet-head64 from upstream and fixed-input Fast-SCNN width variants."""

import torch
from torch import nn
from torch.nn import functional as F

from distill.data import CLASSES, LABEL_SETS


def conv_bn(cin, cout, kernel, stride=1, groups=1, relu=True):
    layers = [
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout, momentum=0.01),
    ]
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def separable(cin, cout, stride=1):
    return nn.Sequential(conv_bn(cin, cin, 3, stride, groups=cin, relu=False),
                         conv_bn(cin, cout, 1))


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, *, expansion=6):
        super().__init__()
        expanded = cin * expansion
        self.use_skip = stride == 1 and cin == cout
        self.layers = nn.Sequential(
            conv_bn(cin, expanded, 1),
            conv_bn(expanded, expanded, 3, stride, groups=expanded),
            conv_bn(expanded, cout, 1, relu=False),
        )

    def forward(self, x):
        y = self.layers(x)
        return x + y if self.use_skip else y


class NarrowFastSCNN(nn.Module):
    """Fast-SCNN student with configurable width and stride-8 logits."""

    def __init__(self, size, fusion_channels=64, width='narrow', *, num_classes=len(CLASSES),
                 context_expansion=6, tail_expansion=None, tail_blocks=1,
                 context_depths=(3, 3, 3)):
        super().__init__()
        if width == 'narrow':
            stem_widths, context_widths, decoder_width = (24, 32, 48), (48, 64, 96), 64
        elif width == 'standard':
            stem_widths, context_widths, decoder_width = (32, 48, 64), (64, 96, 128), 128
        else:
            raise ValueError(f'Unknown Fast-SCNN width: {width}')
        early, middle, detail_width = stem_widths
        first, second, last = context_widths
        self.detail_size = (size[0] // 8, size[1] // 8)
        self.context_size = (size[0] // 32, size[1] // 32)
        self.stem = nn.Sequential(conv_bn(3, early, 3, stride=2),
                                  separable(early, middle, stride=2),
                                  separable(middle, detail_width, stride=2))
        blocks = []
        stages = ((detail_width, first, 2), (first, second, 2), (second, last, 1))
        for (cin, cout, stride), depth in zip(stages, context_depths, strict=True):
            blocks.append(InvertedResidual(cin, cout, stride, expansion=context_expansion))
            blocks.extend(InvertedResidual(cout, cout, 1, expansion=context_expansion)
                          for _ in range(depth - 1))
        if tail_expansion is not None:
            blocks.extend(InvertedResidual(last, last, 1, expansion=tail_expansion)
                          for _ in range(tail_blocks))
        self.context = nn.Sequential(*blocks)
        self.pool = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(scale), conv_bn(last, last // 4, 1))
            for scale in (1, 2, 3, 6)
        ])
        self.context_out = conv_bn(last * 2, fusion_channels, 3)
        self.context_projection = nn.Sequential(
            conv_bn(fusion_channels, fusion_channels, 3, groups=fusion_channels),
            conv_bn(fusion_channels, fusion_channels, 1, relu=False),
        )
        self.detail_projection = conv_bn(detail_width, fusion_channels, 1, relu=False)
        self.fusion_relu = nn.ReLU()
        self.decode = nn.Sequential(separable(fusion_channels, decoder_width),
                                    separable(decoder_width, decoder_width),
                                    nn.Dropout2d(0.1), nn.Conv2d(decoder_width, num_classes, 1))

    def forward(self, x):
        detail = self.stem(x)
        context = self.context(detail)
        pyramid = [context]
        for pool in self.pool:
            pyramid.append(F.interpolate(pool(context), size=self.context_size,
                                         mode='bilinear', align_corners=False))
        context = self.context_out(torch.cat(pyramid, dim=1))
        context = F.interpolate(context, size=self.detail_size, mode='bilinear',
                                align_corners=False)
        merged = self.context_projection(context) + self.detail_projection(detail)
        return self.decode(self.fusion_relu(merged))


def build_model(spec):
    if spec['model'] == 'dsnet_head64':
        from vendor.dsnet.dsnet import get_pred_model
        return get_pred_model('dsnet_head64', 19)
    if spec['model'] in ('fastscnn_narrow', 'fastscnn_narrow_deep',
                         'fastscnn_narrow_deep12', 'fastscnn_narrow_deep8'):
        classes = LABEL_SETS[spec.get('label_set', 'bdd19')]
        context = {}
        if spec['model'] != 'fastscnn_narrow':
            context = dict(context_expansion=3, tail_expansion=2,
                           tail_blocks=3 if spec['model'] == 'fastscnn_narrow_deep12' else 1)
        if spec['model'] == 'fastscnn_narrow_deep8':
            context['context_depths'] = (2, 3, 2)
        return NarrowFastSCNN(spec['size'], spec['fusion_channels'], spec.get('width', 'narrow'),
                              num_classes=len(classes), **context)
    if spec['model'] == 'mobilenetv3_small_lraspp':
        from distill.mobilenetv3_lraspp import MobileNetV3SmallLRASPP
        classes = LABEL_SETS[spec.get('label_set', 'bdd19')]
        return MobileNetV3SmallLRASPP(len(classes))
    if spec['model'] == 'micronet_m2_mraspp':
        from distill.micronet_mraspp import MicroNetM2MRASPP
        return MicroNetM2MRASPP(len(LABEL_SETS[spec['label_set']]))
    if spec['model'] == 'micronet_m2_narrow_deep':
        from distill.micronet_mraspp_narrow_deep import MicroNetM2NarrowDeep
        return MicroNetM2NarrowDeep(len(LABEL_SETS[spec['label_set']]))
    if spec['model'] == 'lcnet_3_11':
        from model.LCNet_prelu import LCNet
        return LCNet(classes=19, block_1=3, block_2=11)
    if spec['model'] == 'fbsnet':
        from vendor.fbsnet.FBSNet import FBSNet
        return FBSNet(classes=19)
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
