"""Narrower four-class MicroNet-M2 with score-space upsampling."""

from types import SimpleNamespace

from torch import nn
from torch.nn import functional as F

from distill.micronet_mraspp import micro_pointwise, micronet_m2_features
from vendor.micronet.micronet import DepthSpatialSepConv, DYMicroBlock


def tail_block(out_channels, kernel, expansion, *, projection=False):
    activation = SimpleNamespace(
        MODULE='DYShiftMax', ACT_MAX=2., LINEARSE_BIAS=False, INIT_A_BLOCK3=(1., 0.),
        INIT_A=(1., 1.), INIT_B=(0., 0.), REDUCTION=8, ACT='relu', dy=(2, 2, 1), ratio=2,
    )
    block = DYMicroBlock(
        64, out_channels, kernel_size=kernel, stride=1, ch_exp=(1, expansion),
        ch_per_group=(8, 8), groups_1x1=(out_channels, 8, 0 if projection else 8),
        depthsep=True, shuffle=True, pointwise='group', activation_cfg=activation,
    )
    for module in block.modules():
        if isinstance(module, DepthSpatialSepConv):
            for conv in module.conv:
                if isinstance(conv, nn.Conv2d):
                    conv.dilation = (2, 2)
                    conv.padding = tuple(k - 1 for k in conv.kernel_size)
    return block


class ContextResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 1, groups=4, bias=False),
            nn.BatchNorm2d(64),
        )

    def forward(self, x):
        return x + self.layers(x)


class MicroNetM2NarrowDeep(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = micronet_m2_features()[:7]
        self.tail = nn.Sequential(
            tail_block(64, 5, 3), tail_block(64, 3, 2), ContextResidual(),
            tail_block(192, 3, 3, projection=True),
        )
        self.context = nn.Sequential(
            micro_pointwise(192, 64, 64, 8, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            micro_pointwise(192, 64, 64, 8, bias=False),
            nn.Sigmoid(),
        )
        self.detail_classifier = micro_pointwise(24, 12, num_classes, 2, bias=True)
        self.context_classifier = micro_pointwise(64, 16, num_classes, 2, bias=True)

    def forward(self, image):
        low = image
        for i in range(4):
            low = self.features[i](low)
        high = low
        for i in range(4, len(self.features)):
            high = self.features[i](high)
        high = self.tail(high)
        context_scores = self.context_classifier(self.context(high) * self.gate(high))
        scores = F.interpolate(context_scores, size=low.shape[-2:], mode='bilinear',
                               align_corners=False)
        return self.detail_classifier(low) + scores
