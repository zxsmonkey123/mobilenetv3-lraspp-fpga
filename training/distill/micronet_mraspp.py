"""BDD4 MR-ASPP adaptation of the public MicroNet-M2 backbone."""

from types import SimpleNamespace

from torch import nn
from torch.nn import functional as F

from vendor.micronet.micronet import ChannelShuffle, DepthSpatialSepConv, MicroNet


def micronet_m2_features():
    # Backbone settings from the author's scripts/eval_micronet_m2.sh.
    backbone = SimpleNamespace(
        NET_CONFIG='msnx_dy9_exp6_12M_221', BLOCK='DYMicroBlock',
        STEM_CH=8, STEM_GROUPS=(4, 2), STEM_DILATION=1, STEM_MODE='spatialsepsf',
        OUT_CH=1024, DROPOUT=0.1, DEPTHSEP=True, POINTWISE='group', SHUFFLE=True,
    )
    activation = SimpleNamespace(
        MODULE='DYShiftMax', ACT_MAX=2., LINEARSE_BIAS=False, INIT_A_BLOCK3=(1., 0.),
        INIT_A=(1., 1.), INIT_B=(0., 0.), REDUCTION=8, ACT='relu',
    )
    settings = SimpleNamespace(MODEL=SimpleNamespace(MICRONETS=backbone, ACTIVATION=activation))
    features = MicroNet(settings).features
    # Stage 7 first downsamples to stride 32 in the classification backbone.
    # Keep that stage at stride 16, with dilation 2 in the tail.
    for block in features[7:]:
        for module in block.modules():
            if isinstance(module, DepthSpatialSepConv):
                for conv in module.conv:
                    if isinstance(conv, nn.Conv2d):
                        conv.stride = (1, 1)
                        conv.dilation = (2, 2)
                        conv.padding = tuple(k - 1 for k in conv.kernel_size)
    return features


def micro_pointwise(cin, hidden, cout, groups, *, bias):
    """Factor a pointwise projection into grouped convolutions and a shuffle."""
    return nn.Sequential(
        nn.Conv2d(cin, hidden, 1, groups=groups, bias=False),
        ChannelShuffle(groups),
        nn.Conv2d(hidden, cout, 1, groups=groups, bias=bias),
    )


class MicroNetM2MRASPP(nn.Module):
    """Stride-8 semantic logits from the stride-8 detail and stride-16 context."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = micronet_m2_features()
        self.context = nn.Sequential(
            micro_pointwise(768, 128, 128, 8, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            micro_pointwise(768, 128, 128, 8, bias=False),
            nn.Sigmoid(),
        )
        self.detail_classifier = micro_pointwise(24, 12, num_classes, 2, bias=True)
        self.context_classifier = micro_pointwise(128, 32, num_classes, 2, bias=True)

    def forward(self, image):
        low = image
        for i in range(4):
            low = self.features[i](low)
        high = low
        for i in range(4, len(self.features)):
            high = self.features[i](high)
        context = self.context(high) * self.gate(high)
        context = F.interpolate(context, size=low.shape[-2:], mode='bilinear',
                                align_corners=False)
        return self.detail_classifier(low) + self.context_classifier(context)
