"""Supervised MobileNetV3 BDD4 experiment settings and transforms."""

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from distill.data import BDD4_LUT
from distill.training import training_loss

HISTORICAL_WEIGHTS = (1.0, 1.0, 1.0, 1.5)
EXPERIMENTS = {
    'baseline': {},
    'aug_geometry': {'augmentation': 'geometry'},
    'aug_color': {'augmentation': 'color'},
    'rare_crop': {'rare_crop': True},
    'rare_weighted': {'rare_crop': True, 'estimate_weights': True},
    'rare_dice': {'rare_crop': True, 'estimate_weights': True, 'dice': 0.25},
    'rare_ped_dice': {'rare_crop': True, 'estimate_weights': True, 'dice': 0.25,
                      'ped_dice': 0.10},
}


class TrainTransform:
    def __init__(self, mode, size):
        self.mode = mode
        self.height, self.width = size
        self.jitter = ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.03)

    def __call__(self, image, mask):
        if self.mode == 'color':
            if torch.rand(()).item() < 0.8:
                image = self.jitter(image)
            if torch.rand(()).item() < 0.15:
                image = TF.gaussian_blur(image, [3, 3], [0.7, 0.7])
            if torch.rand(()).item() < 0.25:
                image = TF.adjust_gamma(image, 0.8 + 0.4 * torch.rand(()).item())
            return image, mask

        scale = 0.75 + 0.5 * torch.rand(()).item()
        width, height = round(self.width * scale), round(self.height * scale)
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        mask = mask.resize((width, height), Image.Resampling.NEAREST)
        pad_x, pad_y = max(self.width - width, 0), max(self.height - height, 0)
        if pad_x or pad_y:
            padding = (pad_x // 2, pad_y // 2, pad_x - pad_x // 2, pad_y - pad_y // 2)
            image = ImageOps.expand(image, padding, fill=(124, 116, 104))
            mask = ImageOps.expand(mask, padding, fill=255)
        left = torch.randint(image.width - self.width + 1, ()).item()
        top = torch.randint(image.height - self.height + 1, ()).item()
        box = (left, top, left + self.width, top + self.height)
        return image.crop(box), mask.crop(box)


def label_weights(pairs):
    """Use valid raw train-mask pixels and cap inverse-square-root weights."""
    counts = np.zeros(4, dtype=np.int64)
    for _, path in pairs:
        with Image.open(path) as mask:
            for count, label in mask.getcolors(256):
                category = BDD4_LUT[label]
                if category != 255:
                    counts[category] += count
    present = counts > 0
    if not present.any():
        raise ValueError('No valid pixels in the supplied training masks')
    weights = np.ones(4)
    weights[present] = np.sqrt(np.median(counts[present]) / counts[present]).clip(0.75, 2.0)
    return weights.tolist(), counts.tolist()


def supervised_loss(logits, labels, weights, dice_factor, pedestrian_factor):
    _, ce, _, _ = training_loss(logits, labels, ce_weights=weights)
    zero = ce.new_zeros(())
    if not (dice_factor or pedestrian_factor):
        return ce, ce, zero, zero

    scores = F.interpolate(logits.float(), size=labels.shape[-2:], mode='bilinear',
                           align_corners=False).softmax(dim=1)
    valid = labels.ne(255)
    targets = F.one_hot(labels.masked_fill(~valid, 0), num_classes=4).movedim(-1, 1)
    targets = targets * valid[:, None]
    reduce = (0, 2, 3)
    target_counts = targets.sum(reduce)
    present = target_counts.gt(0)
    intersection = (scores * targets).sum(reduce)
    denominator = (scores * valid[:, None]).sum(reduce) + target_counts
    per_class = (1 - (2 * intersection + 1e-6) / (denominator + 1e-6)) * present
    dice = per_class.sum() / present.sum().clamp_min(1)
    pedestrian = per_class[3]
    return ce + dice_factor * dice + pedestrian_factor * pedestrian, ce, dice, pedestrian
