"""Loss, validation and checkpoint helpers for the two students."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from distill.data import CLASSES


@dataclass(frozen=True)
class KDSelection:
    """Rules for choosing which student grids contribute to the KL term.

    ``mode='all'`` keeps the original recipe: KD is averaged over every grid
    cell whose nearest-sampled ground-truth pixel is not ignored. ``mode='selective'``
    keeps a grid only when the teacher is confident, the ground-truth majority
    class covers enough of the grid's *valid* pixels, the teacher agrees with
    that majority class, and optionally the student currently predicts it wrong.
    """

    mode: str = 'all'
    min_confidence: float = 0.60
    min_purity: float = 0.75
    require_agreement: bool = True
    student_wrong: bool = False

    def __post_init__(self):
        if self.mode not in ('all', 'selective'):
            raise ValueError(f'Unknown KD selection mode: {self.mode}')
        for name in ('min_confidence', 'min_purity'):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'{name} must be in [0, 1], got {value}')

    def as_dict(self):
        return asdict(self)


def grid_counts(labels, grid, num_classes=len(CLASSES)):
    """Count valid ground-truth classes per student grid cell.

    Returns a float32 tensor of shape ``(batch, classes, *grid)``. Pixels with
    label 255 are excluded from the counts, so a cell with no valid pixel has
    an all-zero count. ``labels`` and ``grid`` must be commensurate after the
    dataset's shared resize and flip, which is what the caller asserts.
    """
    classes = num_classes
    batch, height, width = labels.shape
    rows, cols = grid
    if height % rows or width % cols:
        raise ValueError(f'Labels {tuple(labels.shape[-2:])} do not tile grid {tuple(grid)}')
    factor = (height // rows, width // cols)
    valid = labels.ne(255)
    cell = ((torch.arange(height, device=labels.device) // factor[0])[:, None] * cols
            + torch.arange(width, device=labels.device) // factor[1])
    cells = (torch.arange(batch, device=labels.device)[:, None, None] * (rows * cols)
             + cell[None])
    flat_cells = cells[valid]
    flat = labels.new_zeros(batch * rows * cols * classes, dtype=torch.float32)
    flat.scatter_add_(0, flat_cells * classes + labels[valid],
                      torch.ones_like(flat_cells, dtype=torch.float32))
    return flat.view(batch, rows * cols, classes).permute(0, 2, 1).reshape(
        batch, classes, rows, cols)


def selective_mask(labels, prob, small_logits, selection):
    """Boolean mask over grid cells that may receive a KD gradient.

    Also returns the number of cells with at least one valid label pixel,
    the denominator of the coverage statistic.
    """
    counts = grid_counts(labels, prob.shape[-2:], prob.shape[1])
    total = counts.sum(dim=1)
    purity = counts.max(dim=1).values / total.clamp_min(1)
    dominant = counts.argmax(dim=1)
    valid = total > 0
    confidence, teacher = prob.max(dim=1)
    mask = valid & (confidence >= selection.min_confidence) & (purity >= selection.min_purity)
    if selection.require_agreement:
        mask &= teacher == dominant
    if selection.student_wrong:
        mask &= small_logits.argmax(dim=1) != dominant
    return mask, valid.sum()


def training_loss(logits, labels, prob=None, kd_weight=0.25, selection=None, *,
                  ce_weights=None):
    """CE on every valid pixel plus a KL term on a subset of student grids.

    Returns ``(loss, ce, kd, stats)``. ``stats`` counts grid cells for the
    epoch: ``selected`` contributes to KD, ``valid`` has at least one valid
    label pixel (for ``mode='all'`` it is the mask used by the original
    nearest-sampled recipe), and ``total`` is every cell in the batch.
    """
    logits = logits.float()
    full_logits = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear',
                                align_corners=False)
    labeled = labels.ne(255)
    normalizer = labeled.sum().clamp_min(1)
    if ce_weights is not None:
        normalizer = ce_weights[labels[labeled]].sum().clamp_min(torch.finfo(logits.dtype).tiny)
    ce = F.cross_entropy(full_logits, labels, weight=ce_weights, ignore_index=255,
                         reduction='sum') / normalizer
    if prob is None:
        zero = ce.new_zeros(())
        stats = dict(selected=zero, valid=zero, total=zero)
        return ce, ce, zero, stats
    grid = prob.shape[-2:]
    small = F.interpolate(logits, size=grid, mode='bilinear', align_corners=False)
    if selection is not None and selection.mode == 'selective':
        mask, valid_cells = selective_mask(labels, prob, small, selection)
        mask = mask.to(small.dtype)
    else:
        mask = F.interpolate(labeled[:, None].float(), size=grid, mode='nearest')[:, 0]
        valid_cells = mask.sum()
    per_pixel = F.kl_div(small.log_softmax(dim=1), prob, reduction='none').sum(dim=1)
    selected = mask.sum()
    # An empty batch-wise filter gives a zero numerator, hence kd == 0 with
    # zero gradient; CE still updates the student.
    kd = (per_pixel * mask).sum() / selected.clamp_min(1)
    stats = dict(selected=selected.detach(), valid=valid_cells.to(selected.dtype),
                 total=small.new_tensor(mask.numel()))
    return ce + kd_weight * kd, ce, kd, stats


@torch.inference_mode()
def evaluate(model, loader, device, progress=False, *, classes=CLASSES, detailed=False):
    model.eval()
    num_classes = len(classes)
    confusion = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
    for step, batch in enumerate(loader, 1):
        if progress and (step == 1 or step % 50 == 0 or step == len(loader)):
            print(f'val batch {step}/{len(loader)} ({100 * step / len(loader):.1f}%)',
                  flush=True)
        x, labels = batch['image'].to(device), batch['labels'].to(device)
        logits = model(x).float()
        prediction = F.interpolate(logits, size=x.shape[-2:], mode='bilinear',
                                   align_corners=False).argmax(dim=1)
        prediction = F.interpolate(prediction[:, None].float(), size=labels.shape[-2:],
                                   mode='nearest')[:, 0].long()
        valid = labels.ne(255)
        indices = labels[valid] * num_classes + prediction[valid]
        confusion += torch.bincount(indices, minlength=num_classes ** 2).reshape(
            num_classes, num_classes)
    overlap = confusion.diag()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - overlap
    iou = overlap.double() / union.clamp_min(1)
    present = union > 0
    result = dict(
        mIoU=(iou[present].mean() * 100).item(),
        per_class_iou={name: round(iou[i].item() * 100, 3) if present[i].item() else None
                       for i, name in enumerate(classes)},
    )
    if detailed:
        result.update(
            pixel_accuracy=(100 * overlap.sum() / confusion.sum().clamp_min(1)).item(),
            precision=dict(zip(classes, (100 * overlap / confusion.sum(0).clamp_min(1)).tolist())),
            recall=dict(zip(classes, (100 * overlap / confusion.sum(1).clamp_min(1)).tolist())),
            confusion=confusion.tolist(),
            per_class_iou={name: iou[i].item() * 100 if present[i].item() else None
                           for i, name in enumerate(classes)},
        )
    return result


def save_atomic(state, path):
    path = Path(path)
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(state, temp)
    temp.replace(path)
