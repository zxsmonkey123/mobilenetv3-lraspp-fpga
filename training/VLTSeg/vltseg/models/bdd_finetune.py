"""Local BDD100K transforms and a pixel loss for masked pseudo labels."""

import torch
import torch.nn.functional as F
from mmcv.transforms import BaseTransform
from mmseg.registry import MODELS, TRANSFORMS

from .mask2former_head_fixed import Mask2FormerHeadFixed


@TRANSFORMS.register_module()
class AlignLocalBDDMask(BaseTransform):
    def __init__(self, keep_mask_size=False):
        self.keep_mask_size = keep_mask_size

    def transform(self, results):
        image = results['img']
        mask = results['gt_seg_map']
        if image.shape[:2] != mask.shape:
            if (image.shape[:2], mask.shape) != ((1280, 720), (720, 1280)):
                raise ValueError(f"Image and mask dimensions differ: {results['img_path']}")
            # The known portrait BDD images and landscape masks share this region.
            results['img'] = image[:720, :720].copy()
            results['gt_seg_map'] = mask[:720, :720].copy()
            results['img_shape'] = results['ori_shape'] = (720, 720)
        if self.keep_mask_size:
            results['seg_fields'].remove('gt_seg_map')
        return results


@TRANSFORMS.register_module()
class TagBDDPseudoLabel(BaseTransform):
    def transform(self, results):
        results['is_pseudo'] = True
        return results


@MODELS.register_module()
class Mask2FormerBDDSemiHead(Mask2FormerHeadFixed):
    def __init__(self, pseudo_weight=0.25, **kwargs):
        super().__init__(**kwargs)
        self.pseudo_weight = pseudo_weight

    def loss(self, x, batch_data_samples, train_cfg):
        supervised = [i for i, sample in enumerate(batch_data_samples)
                      if not sample.get('is_pseudo', False)]
        pseudo = [i for i, sample in enumerate(batch_data_samples)
                  if sample.get('is_pseudo', False)]
        cls_layers, mask_layers = self(x, batch_data_samples)

        targets, metas = self._seg_data_to_instance_data(
            [batch_data_samples[i] for i in supervised])
        losses = self.loss_by_feat([layer[supervised] for layer in cls_layers],
                                   [layer[supervised] for layer in mask_layers],
                                   targets, metas)
        with torch.autocast(device_type=mask_layers[-1].device.type, enabled=False):
            cls = cls_layers[-1][pseudo].float().softmax(dim=-1)[..., :-1]
            masks = mask_layers[-1][pseudo].float().sigmoid()
            scores = torch.einsum('bqc,bqhw->bchw', cls, masks).clamp_min(1e-8)
            log_probs = scores.log() - scores.sum(dim=1, keepdim=True).log()
            labels = torch.stack([batch_data_samples[i].gt_sem_seg.data for i in pseudo])
            labels = F.interpolate(labels.float(), size=scores.shape[-2:],
                                   mode='nearest')[:, 0].long()
            valid = labels.ne(self.ignore_index).sum().clamp_min(1)
            loss = F.nll_loss(log_probs, labels, ignore_index=self.ignore_index,
                              reduction='sum') / valid
        losses['loss_pseudo'] = loss * self.pseudo_weight
        return losses
