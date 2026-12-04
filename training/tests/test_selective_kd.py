"""CPU checks for the selective KD loss and its data geometry.

Run from the project root: ``python -m tests.test_selective_kd``.
"""

import torch
from torch.nn import functional as F

from distill.data import CACHE_SIZE
from distill.training import KDSelection, grid_counts, training_loss


def reference_loss(logits, labels, prob, kd_weight):
    """The pre-change implementation, kept verbatim for regression checks."""
    logits = logits.float()
    full_logits = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear',
                                align_corners=False)
    labeled = labels.ne(255)
    ce = F.cross_entropy(full_logits, labels, ignore_index=255,
                         reduction='sum') / labeled.sum().clamp_min(1)
    if prob is None:
        return ce, ce, ce.new_zeros(())
    grid = prob.shape[-2:]
    small = F.interpolate(logits, size=grid, mode='bilinear', align_corners=False)
    valid = F.interpolate(labeled[:, None].float(), size=grid, mode='nearest')[:, 0]
    per_pixel = F.kl_div(small.log_softmax(dim=1), prob, reduction='none').sum(dim=1)
    kd = (per_pixel * valid).sum() / valid.sum().clamp_min(1)
    return ce + kd_weight * kd, ce, kd


def random_batch(batch=2, height=32, width=48, grid=(4, 6), seed=0):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(batch, 19, *grid, generator=generator)
    labels = torch.randint(0, 19, (batch, height, width), generator=generator)
    labels[torch.rand(batch, height, width, generator=generator) < 0.1] = 255
    prob = torch.softmax(torch.randn(batch, 19, *grid, generator=generator), dim=1)
    return logits, labels, prob


def test_fixed_kd_regression():
    logits, labels, prob = random_batch()
    for weight in (0.0, 0.25, 0.10):
        old = reference_loss(logits, labels, prob, weight)
        new = training_loss(logits, labels, prob, weight)  # selection=None == 'all'
        for a, b in zip(old, new[:3]):
            assert torch.allclose(a, b, atol=0, rtol=0), (weight, a, b)
        stats = new[3]
        assert stats['selected'].item() == stats['valid'].item()
        assert stats['valid'].item() > 0


def test_supervised_regression():
    logits, labels, _ = random_batch()
    logits.requires_grad_(True)
    loss, ce, kd, stats = training_loss(logits, labels, None, 0.25)
    assert torch.equal(loss, ce) and kd.item() == 0.0
    assert stats['selected'].item() == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_grid_counts_ignores_invalid_and_maps_cells():
    labels = torch.full((1, 8, 16), 255, dtype=torch.long)
    labels[0, 1, 2] = 7        # factor 4 -> cell (0, 0)
    labels[0, 5, 13] = 5       # factor 4 -> cell (1, 3)
    counts = grid_counts(labels, (2, 4))
    assert counts.sum().item() == 2
    assert counts[0, 7, 0, 0].item() == 1
    assert counts[0, 5, 1, 3].item() == 1
    assert counts.sum(dim=1).eq(0).sum().item() == 6


def test_purity_uses_valid_pixels_only():
    # Grid 0: four valid pixels of class 2 plus 60 ignored pixels -> purity 1.
    # Grid 1: teacher is unsure -> excluded by confidence.
    labels = torch.full((1, 8, 16), 255, dtype=torch.long)
    labels[0, 0:2, 0:2] = 2
    prob = torch.full((1, 19, 2, 4), 0.001)
    prob[0, 2, 0, 0] = 0.98
    prob[0, 1, 0, 0] = 0.01
    prob[0, :, 0, 1] = 1 / 19
    prob = prob / prob.sum(dim=1, keepdim=True)
    selection = KDSelection(mode='selective', min_confidence=0.60, min_purity=0.75)
    _, _, kd, stats = training_loss(torch.randn(1, 19, 2, 4), labels, prob, 0.25, selection)
    assert stats['selected'].item() == 1
    assert stats['valid'].item() == 1
    assert stats['total'].item() == 8
    assert kd.item() > 0


def test_agreement_and_student_wrong_filters():
    labels = torch.zeros((1, 8, 16), dtype=torch.long)  # all valid class 0
    prob = torch.full((1, 19, 2, 4), 0.001)
    prob[:, 0] = 0.99                                  # teacher agrees, confident
    prob[:, 0, 0, 0] = 0.05
    prob[:, 3, 0, 0] = 0.90                            # one grid predicts class 3
    prob = prob / prob.sum(dim=1, keepdim=True)
    logits = torch.zeros(1, 19, 2, 4)                  # student predicts class 0

    no_agreement = KDSelection(mode='selective', min_confidence=0.6, min_purity=0.75,
                               require_agreement=False)
    _, _, kd, stats = training_loss(logits, labels, prob, 0.25, no_agreement)
    assert stats['selected'].item() == 8 and kd.item() > 0

    with_agreement = KDSelection(mode='selective', min_confidence=0.6, min_purity=0.75,
                                 require_agreement=True)
    _, _, _, stats = training_loss(logits, labels, prob, 0.25, with_agreement)
    assert stats['selected'].item() == 7

    # Student is correct everywhere except grid (0, 1), where it says class 4.
    wrong = logits.clone()
    wrong[:, 0] = 1.0
    wrong[:, 4, 0, 1] = 2.0
    _, _, _, stats = training_loss(
        wrong, labels, prob, 0.25,
        KDSelection(mode='selective', min_confidence=0.6, min_purity=0.75,
                    require_agreement=True, student_wrong=True))
    assert stats['selected'].item() == 1
    _, _, _, stats = training_loss(
        wrong, labels, prob, 0.25,
        KDSelection(mode='selective', min_confidence=0.6, min_purity=0.75,
                    require_agreement=True, student_wrong=False))
    assert stats['selected'].item() == 7


def test_empty_selection_gives_zero_kd_and_nonzero_ce_grad():
    logits, labels, prob = random_batch(seed=3)
    # A teacher that never agrees -> the agreement filter selects nothing.
    prob = torch.ones_like(prob) / 19
    prob[:, 18] = 0.5
    prob = prob / prob.sum(dim=1, keepdim=True)
    selection = KDSelection(mode='selective', min_confidence=0.6, min_purity=0.75,
                            require_agreement=True)
    logits.requires_grad_(True)
    loss, ce, kd, stats = training_loss(logits, labels, prob, 0.25, selection)
    assert stats['selected'].item() == 0
    assert stats['valid'].item() > 0
    assert kd.item() == 0.0 and torch.equal(kd, torch.zeros_like(kd))
    assert torch.allclose(loss, ce, atol=0, rtol=0)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_nonempty_selection_gradient_reaches_selected_cells_only():
    logits, labels, prob = random_batch(batch=1, seed=4)
    selection = KDSelection(mode='selective', min_confidence=0.0, min_purity=0.0,
                            require_agreement=False)
    logits.requires_grad_(True)
    _, _, kd, stats = training_loss(logits, labels, prob, 0.25, selection)
    assert stats['selected'].item() == stats['total'].item()
    kd.backward()
    grad = logits.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0

    # Batches 1..3 get an uninformative teacher -> their KD gradient is zero.
    logits2, labels2, _ = random_batch(batch=8, grid=(4, 6), seed=5)
    generator = torch.Generator().manual_seed(7)
    best = torch.randint(0, 19, (8, 4, 6), generator=generator)
    prob2 = torch.full((8, 19, 4, 6), 0.02 / 19)
    prob2.scatter_(1, best[:, None], 0.98)
    prob2[1:4] = 1 / 19
    selection = KDSelection(mode='selective', min_confidence=0.6, min_purity=0.0,
                            require_agreement=False)
    logits2.requires_grad_(True)
    _, _, kd2, stats2 = training_loss(logits2, labels2, prob2, 0.25, selection)
    assert stats2['selected'].item() == 5 * 24
    kd2.backward()
    assert logits2.grad[:1].abs().sum() > 0
    assert logits2.grad[1:4].abs().sum() == 0
    assert logits2.grad[4:].abs().sum() > 0


def test_flip_alignment_of_cached_probabilities():
    # The dataset flips the 72x128 cache before area-pooling to 36x64; the
    # same result must come from flipping the resulting 36x64 grid, which is
    # what the loss sees next to the flipped labels.
    generator = torch.Generator().manual_seed(6)
    cached = torch.softmax(torch.randn(1, 19, *CACHE_SIZE, generator=generator), dim=1)
    grid = (CACHE_SIZE[0] // 2, CACHE_SIZE[1] // 2)
    direct = F.interpolate(cached, size=grid, mode='area')
    flip_then_pool = F.interpolate(cached.flip(-1), size=grid, mode='area')
    assert torch.allclose(direct.flip(-1), flip_then_pool, atol=1e-6)


def test_selection_validation():
    for bad in (dict(min_confidence=1.5), dict(min_purity=-0.1), dict(mode='x')):
        try:
            KDSelection(mode=bad.pop('mode', 'selective'), **bad)
        except ValueError:
            continue
        raise AssertionError(f'KDSelection accepted {bad}')


def test_ignore_labels_all_invalid_grid():
    labels = torch.full((1, 8, 8), 255, dtype=torch.long)
    prob = torch.full((1, 19, 1, 1), 1 / 19)
    selection = KDSelection(mode='selective', min_confidence=0.0, min_purity=0.0,
                            require_agreement=False)
    logits = torch.randn(1, 19, 1, 1, requires_grad=True)
    loss, ce, kd, stats = training_loss(logits, labels, prob, 0.25, selection)
    assert stats['valid'].item() == 0 and stats['selected'].item() == 0
    assert kd.item() == 0.0
    assert torch.isfinite(loss)
    loss.backward()


if __name__ == '__main__':
    tests = [value for name, value in sorted(globals().items())
             if name.startswith('test_') and callable(value)]
    for test in tests:
        test()
        print(f'PASS {test.__name__}', flush=True)
    print(f'{len(tests)} checks passed')
