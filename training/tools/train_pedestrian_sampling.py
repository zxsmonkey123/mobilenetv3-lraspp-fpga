"""Run an eight-epoch A/B/D trial from the frozen 66K Student checkpoint."""
from pathlib import Path

import torch
from torch.nn import functional as F

from tools import train_semisup_10k as engine, train_semisup_66k as original
from tools.build_pedestrian_sampler import build
from tools.train_bdd4 import load_checkpoint


def preflight(cfg):
    reference_run = Path(cfg['reference_run']).resolve()
    record = engine.read_json(reference_run/'config/run.json')
    reference = record['config']
    fixed_keys = reference.keys() - {'checkpoint', 'student_sha256', 'epochs', 'early_stopping', 'milestones'}
    if (any(cfg.get(key) != reference[key] for key in fixed_keys) or cfg['epochs'] != 8
            or 'early_stopping' in cfg or 'milestones' in cfg
            or Path(cfg['checkpoint']).resolve() != reference_run/'checkpoints/best_recommended.pt'):
        raise ValueError('The pedestrian trial differs from the approved 66K recipe')

    _, _, gt, val, pseudo, historical, digest = original.preflight(reference)
    if (digest != record['manifest_sha256'] or historical != record['historical']
            or engine.VAL_SHA != record['val_sha256']):
        raise ValueError('66K manifest, validation, or original settings differ')
    model, checkpoint = load_checkpoint(Path(cfg['checkpoint']), cfg['student_sha256'])
    comparison = engine.read_json(reference_run/'metrics/comparison.json')
    name = 'best_recommended.pt'
    best = comparison['candidates'][name]
    if (comparison['recommendation'] != name or best['epoch'] != 25 or checkpoint['metrics']['epoch'] != 25
            or any(abs(value) > cfg['baseline_tolerance_pp'] for value in
                   engine.delta(best['metrics'], checkpoint['metrics']).values())):
        raise ValueError('Expected the verified 66K recommendation at epoch 25')
    historical = dict(historical, backbone_lr=cfg['learning_rates']['backbone'],
                      head_lr=cfg['learning_rates']['head'])
    return model, checkpoint, gt, val, pseudo, historical, digest


@torch.inference_mode()
def validation_with_ce(model, loader, historical):
    """Keep the historical evaluator and measure pixel-weighted FP32 CE in the same pass."""
    device = next(model.parameters()).device
    weights = torch.tensor(historical['ce_weights'], device=device)
    numerator = torch.zeros((), device=device, dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    labels = None

    def batches():
        nonlocal labels
        for batch in loader:
            labels = batch['labels'].to(device)
            yield dict(batch, labels=labels)

    def accumulate(_module, _inputs, logits):
        valid = labels != 255
        scores = F.interpolate(logits.float(), size=labels.shape[-2:], mode='bilinear', align_corners=False)
        numerator.add_(F.cross_entropy(scores, labels, weight=weights, ignore_index=255, reduction='sum'))
        denominator.add_((weights[labels.masked_fill(~valid, 0)] * valid).sum())

    hook = model.register_forward_hook(accumulate)
    try:
        result = engine.evaluate(model, batches(), device, classes=engine.BDD4_CLASSES, detailed=True)
    finally:
        hook.remove()
    result['validation_weighted_ce'] = (numerator/denominator.clamp_min(1)).item()
    return result


if __name__ == '__main__':
    engine.main(preflight_fn=preflight, sampler_factory=build, validation_fn=validation_with_ce)
