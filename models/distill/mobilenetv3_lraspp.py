"""MobileNetV3-Small with an output-stride-16 backbone and a Lite R-ASPP head."""

from torch import nn
from torchvision.models import mobilenet_v3_small
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation.lraspp import LRASPPHead


class MobileNetV3SmallLRASPP(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        features = mobilenet_v3_small(weights=None, dilated=True, reduced_tail=True).features
        # Fuse the stride-8 detail features with the stride-16 context features.
        self.backbone = IntermediateLayerGetter(features, return_layers={'3': 'low', '12': 'high'})
        self.classifier = LRASPPHead(features[3].out_channels, features[12].out_channels,
                                    num_classes, inter_channels=128)

    def forward(self, image):
        # The project's loss and evaluator resize logits to their required grid.
        return self.classifier(self.backbone(image))
