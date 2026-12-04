"""BDD100K 10K splits and shared teacher/student image geometry."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT.parent.parent / 'dataset'
CACHE_SIZE = (72, 128)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = ('road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
           'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
           'truck', 'bus', 'train', 'motorcycle', 'bicycle')
BDD4_CLASSES = ('Other', 'Road', 'Vehicle', 'Pedestrian')
LABEL_SETS = {'bdd19': CLASSES, 'bdd4': BDD4_CLASSES}

BDD4_LUT = np.full(256, 255, dtype=np.uint8)
BDD4_LUT[:len(CLASSES)] = 0
BDD4_LUT[CLASSES.index('road')] = 1
BDD4_LUT[[CLASSES.index(name) for name in
          ('car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle')]] = 2
BDD4_LUT[[CLASSES.index(name) for name in ('person', 'rider')]] = 3


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def paired_images(root, split, limit=None):
    images = Path(root) / 'bdd100k_images_10k' / split
    masks = Path(root) / 'bdd100k_seg_maps' / 'labels' / split
    pairs = [(image, masks / (image.stem + '_train_id.png'))
             for image in sorted(images.glob('*.jpg'))]
    if not pairs:
        raise ValueError(f'No JPG files in {images}')
    for image, mask in pairs:
        if not mask.is_file():
            raise FileNotFoundError(f'No train-ID mask for {image}: {mask}')
    return pairs[:limit]


def read_pair(pair):
    with Image.open(pair[0]) as source:
        image = source.convert('RGB')
    with Image.open(pair[1]) as source:
        mask = source.copy()
    if image.size != mask.size:
        if (image.size, mask.size) != ((720, 1280), (1280, 720)):
            raise ValueError(f'Image and mask sizes differ: {pair[0]}')
        overlap = (0, 0, 720, 720)
        image, mask = image.crop(overlap), mask.crop(overlap)
    return image, mask


def image_tensor(image, size):
    image = image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    return (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]


def normalized_scores(x):
    x = x.float().clamp_min(1e-8)
    return x / x.sum(dim=-3, keepdim=True)


RARE_CROP_CLASSES = ('rider', 'bicycle', 'motorcycle', 'train', 'traffic light', 'pole')


def rare_crop_index(pairs, classes=RARE_CROP_CLASSES):
    pools = {CLASSES.index(name): [] for name in classes}
    for index, (_, mask_path) in enumerate(pairs):
        with Image.open(mask_path) as mask:
            present = {label for _, label in mask.getcolors(256)}
        for label, candidates in pools.items():
            if label in present:
                candidates.append(index)
    return {label: candidates for label, candidates in pools.items() if candidates}


def crop_around_class(image, mask, label, size):
    pixels = np.flatnonzero(np.asarray(mask) == label)
    if not len(pixels):
        return None
    center_y, center_x = divmod(int(pixels[torch.randint(len(pixels), ()).item()]), mask.width)
    height, width = size
    scale = min(image.height / height, image.width / width) * (0.5 + 0.3 * torch.rand(()).item())
    crop_w, crop_h = max(1, round(width * scale)), max(1, round(height * scale))
    left = min(max(0, center_x - crop_w // 2), image.width - crop_w)
    top = min(max(0, center_y - crop_h // 2), image.height - crop_h)
    box = (left, top, left + crop_w, top + crop_h)
    return image.crop(box), mask.crop(box)


class BDDDistillDataset(Dataset):
    def __init__(self, root, split, size, cache=None, limit=None, *, rare_crop_prob=0.0,
                 rare_crop_classes=RARE_CROP_CLASSES, pseudo_dir=None, label_set='bdd19',
                 train_transform=None):
        if label_set not in LABEL_SETS:
            raise ValueError(f'Unknown label set: {label_set}')
        if label_set != 'bdd19' and cache is not None:
            raise ValueError('Soft-label cache requires the 19-class label set')
        self.label_set = label_set
        self.pseudo_dir = Path(pseudo_dir) if pseudo_dir is not None else None
        if self.pseudo_dir is not None:
            if split != 'train' or cache is not None or rare_crop_prob:
                raise ValueError('Pseudo masks require full-image supervised training')
            manifest = json.loads((self.pseudo_dir / 'manifest.json').read_text(encoding='utf-8'))
            if manifest['settings']['classes'] != list(CLASSES):
                raise ValueError('Pseudo-label class order differs from this project')
            image_dir = Path(root) / 'bdd100k_images_100k' / 'train'
            self.pairs = [(image_dir / name, self.pseudo_dir / f'{Path(name).stem}.png')
                          for name in manifest['images'][:limit]]
            if not self.pairs:
                raise ValueError('No pseudo masks selected')
            for image, mask in self.pairs:
                if not image.is_file() or not mask.is_file():
                    raise FileNotFoundError(f'Missing pseudo training pair: {image}, {mask}')
        else:
            self.pairs = paired_images(root, split, limit)
        self.size = tuple(size)
        self.train = split == 'train'
        if train_transform is not None and (not self.train or cache is not None):
            raise ValueError('Train transforms require uncached training data')
        self.train_transform = train_transform
        self.cache = Path(cache) if cache is not None else None
        if not 0 <= rare_crop_prob <= 1:
            raise ValueError('Rare crop probability must be in [0, 1]')
        if rare_crop_prob and (not self.train or self.cache is not None):
            raise ValueError('Rare crops require supervised training')
        self.rare_crop_prob = rare_crop_prob
        self.rare_crops = rare_crop_index(self.pairs, rare_crop_classes) if rare_crop_prob else {}
        if rare_crop_prob and not self.rare_crops:
            raise ValueError('No rare crop classes found in the training split')
        if self.cache is not None:
            settings = json.loads((self.cache / 'settings.json').read_text(encoding='utf-8'))
            if settings['size'] != list(CACHE_SIZE) or settings['classes'] != list(CLASSES):
                raise ValueError('Soft-label grid or class order differs from this project')
            for image, _ in self.pairs:
                if not (self.cache / f'{image.stem}.npy').is_file():
                    raise FileNotFoundError(f'Soft labels missing for {image.stem} in {self.cache}')

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        cropped = None
        if self.rare_crop_prob and torch.rand(()).item() < self.rare_crop_prob:
            classes = tuple(self.rare_crops)
            label = classes[torch.randint(len(classes), ()).item()]
            candidates = self.rare_crops[label]
            selected = candidates[torch.randint(len(candidates), ()).item()]
            cropped = crop_around_class(*read_pair(self.pairs[selected]), label, self.size)
        if self.pseudo_dir is not None:
            with Image.open(pair[0]) as source:
                image = source.convert('RGB')
            with Image.open(pair[1]) as source:
                mask = source.copy()
        else:
            image, mask = cropped if cropped is not None else read_pair(pair)
        flip = self.train and torch.rand(()).item() < 0.5
        if flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.train_transform is not None:
            image, mask = self.train_transform(image, mask)
        if self.train:
            mask = mask.resize((self.size[1], self.size[0]), Image.Resampling.NEAREST)
        x = image_tensor(image, self.size)
        if self.label_set == 'bdd4':
            mask = BDD4_LUT[np.asarray(mask)]
        labels = torch.from_numpy(np.array(mask, dtype=np.int64))
        item = dict(image=x, labels=labels)
        if self.rare_crop_prob:
            item['rare_crop'] = cropped is not None
            item['rare_crop_class'] = label if cropped is not None else -1
        if self.cache is not None:
            scores = np.load(self.cache / f'{pair[0].stem}.npy', allow_pickle=False)
            if scores.shape != (19, *CACHE_SIZE) or not np.isfinite(scores).all():
                raise ValueError(f'Invalid soft labels for {pair[0].stem}')
            prob = torch.from_numpy(scores).float()
            if flip:
                prob = prob.flip(-1)
            grid = (self.size[0] // 8, self.size[1] // 8)
            item['prob'] = normalized_scores(F.interpolate(prob[None], size=grid, mode='area')[0])
        return item
