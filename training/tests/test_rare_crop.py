"""CPU checks for the supervised class-centered crop data path."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from distill.data import (BDDDistillDataset, CLASSES, RARE_CROP_CLASSES, crop_around_class,
                          image_tensor, rare_crop_index)
from distill.training import training_loss


def test_crop_geometry_and_ignore():
    labels = np.full((20, 32), 255, dtype=np.uint8)
    labels[:6, -6:] = CLASSES.index('rider')
    mask = Image.fromarray(labels)
    image = mask.convert('RGB')
    label = CLASSES.index('rider')
    with patch('distill.data.torch.randint', return_value=torch.tensor(0)), \
            patch('distill.data.torch.rand', return_value=torch.tensor(0.0)):
        cropped_image, cropped_mask = crop_around_class(image, mask, label, (20, 32))
    # The first class pixel is too near two edges to center the window.
    assert cropped_mask.size == (16, 10)
    np.testing.assert_array_equal(np.asarray(cropped_mask), labels[:10, -16:])
    np.testing.assert_array_equal(np.asarray(cropped_image)[..., 0], np.asarray(cropped_mask))

    target = torch.from_numpy(np.array(cropped_mask, dtype=np.int64))[None]
    logits = torch.zeros(1, len(CLASSES), *target.shape[-2:], requires_grad=True)
    loss, ce, kd, _ = training_loss(logits, target)
    torch.testing.assert_close(loss, torch.tensor(len(CLASSES)).float().log())
    assert torch.equal(loss, ce) and kd.item() == 0.0
    loss.backward()
    ignored = target.eq(255).unsqueeze(1).expand_as(logits)
    assert torch.count_nonzero(logits.grad[ignored]) == 0
    assert torch.count_nonzero(logits.grad[~ignored]) > 0


def test_pool_sampling_statistics_and_validation_geometry():
    rider, bus = (CLASSES.index(name) for name in ('rider', 'bus'))
    with TemporaryDirectory() as directory:
        pairs = []
        for index, label in enumerate([rider] + [bus] * 9):
            path = Path(directory) / f'{index}.png'
            mask_path = path.with_name(f'{index}_mask.png')
            arr = np.full((20, 32), 255, dtype=np.uint8)
            arr[:6, -6:] = label
            mask = Image.fromarray(arr)
            mask.convert('RGB').save(path)
            mask.save(mask_path)
            pairs.append((path, mask_path))
        assert rare_crop_index(pairs) == {rider: [0]}
        assert 'bus' not in RARE_CROP_CLASSES
        spec_classes = ('rider', 'bus', 'train')
        assert rare_crop_index(pairs, spec_classes) == {rider: [0], bus: list(range(1, 10))}
        with patch('distill.data.paired_images', return_value=pairs):
            val = BDDDistillDataset(directory, 'val', (10, 16))
            sample = val[0]
            assert set(sample) == {'image', 'labels'} and sample['labels'].shape == (20, 32)
            with Image.open(pairs[0][0]) as image, Image.open(pairs[0][1]) as mask:
                torch.testing.assert_close(sample['image'], image_tensor(image, (10, 16)))
                np.testing.assert_array_equal(sample['labels'].numpy(), np.asarray(mask))
            for probability in (0.25, 0.40, 0.50):
                torch.manual_seed(5)
                train = BDDDistillDataset(directory, 'train', (20, 32),
                                          rare_crop_prob=probability, rare_crop_classes=spec_classes)
                counts = Counter()
                for _ in range(1200):
                    sample = train[0]
                    selected = sample['rare_crop_class']
                    assert sample['rare_crop'] == (selected >= 0)
                    if selected >= 0:
                        assert selected in sample['labels']
                    counts[selected] += 1
                cropped = counts[rider] + counts[bus]
                assert abs(cropped / 1200 - probability) < 0.05, counts
                assert abs(counts[rider] / cropped - 0.5) < 0.09, counts
                print(f'p={probability:.2f}: {cropped}/1200, rider={counts[rider]}, bus={counts[bus]}')


if __name__ == '__main__':
    test_crop_geometry_and_ignore()
    test_pool_sampling_statistics_and_validation_geometry()
    print('2 crop checks passed')
