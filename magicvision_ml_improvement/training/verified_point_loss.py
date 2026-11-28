"""Point-sampled semantic supervision from original human pixel labels.

The architecture remains unchanged. This uses the point-supervision principle
employed in PointRend/Mask2Former, with label-stratified sampling and inverse
sampling weights. No teacher predictions or generated masks become targets.
Dice is a sampled approximation; validation always scores full class maps.
"""
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import SemanticSegmentationLoss


def point_logits(logits, flat_indices, height, width):
    y = flat_indices.div(width, rounding_mode='floor')
    x = flat_indices.remainder(width)
    xy = torch.stack(((x.float() + .5) * (2 / width) - 1,
                      (y.float() + .5) * (2 / height) - 1), dim=-1)
    return F.grid_sample(logits.float(), xy[:, :, None], mode='bilinear',
                         padding_mode='border', align_corners=False).squeeze(-1)


def weighted_point_losses(logits, target, importance, class_weights=None):
    target = target.long().masked_fill(importance == 0, 0)
    log_probability = F.log_softmax(logits.float(), dim=1)
    nll = -log_probability.gather(1, target[:, None]).squeeze(1)
    ce_weights = importance if class_weights is None else importance * class_weights[target]
    ce = (nll * ce_weights).sum() / ce_weights.sum().clamp_min(1)
    probability = log_probability.exp()
    nc = logits.shape[1]
    with torch.autocast(device_type=logits.device.type, enabled=False):
        predicted = torch.bmm(probability, importance[:, :, None].float()).sum(0).squeeze(-1)
    # Tile counters remove background contention without allocating a one-hot tensor.
    target_flat = target.reshape(-1)
    count = target_flat.numel()
    tiles = (count + 511) // 512
    index = target_flat + torch.arange(count, device=logits.device).div(512, rounding_mode='floor') * nc
    truth = torch.zeros(tiles * nc, device=logits.device)
    truth.scatter_add_(0, index, importance.reshape(-1))
    truth = truth.reshape(tiles, nc).sum(0)
    positive = probability.gather(1, target[:, None]).squeeze(1) * importance
    intersection = torch.zeros(tiles * nc, device=logits.device)
    intersection.scatter_add_(0, index, positive.reshape(-1))
    intersection = intersection.reshape(tiles, nc).sum(0)
    dice = (1 - (2 * intersection + 1) / (predicted + truth + 1)).mean()
    return ce, dice


class VerifiedPointLoss(SemanticSegmentationLoss):
    def sample(self, masks):
        flat = masks.flatten(1)
        valid = flat != 255
        lut = torch.zeros(256, dtype=torch.long, device=masks.device)
        for cls, group in {12: 1, 138: 2, 53: 3, 59: 3, 14: 4, 58: 4}.items():
            lut[cls] = group
        groups = lut[flat.long()]
        indices, weights = [], []
        for group, budget in enumerate((8192, 1024, 1024, 1024, 1024)):
            selected = valid & (groups == group)
            count = selected.sum(1)
            probability = selected.float()
            probability[:, 0] += (count == 0).float()
            indices.append(torch.multinomial(probability, budget, replacement=True))
            weights.append((count.float() / budget)[:, None].expand(-1, budget))
        indices = torch.cat(indices, dim=1)
        importance = torch.cat(weights, dim=1)
        return indices, flat.gather(1, indices), importance

    def forward(self, preds, batch):
        aux = None
        if isinstance(preds, tuple):
            preds, aux = preds
        masks = batch['semantic_mask'].to(preds.device)
        indices, target, importance = self.sample(masks)
        sampled = point_logits(preds, indices, masks.shape[1], masks.shape[2])
        ce, dice = weighted_point_losses(sampled, target, importance, self.ce.weight)
        aux_loss = torch.tensor(0.0, device=preds.device)
        if aux is not None:
            aux_sampled = point_logits(aux, indices, masks.shape[1], masks.shape[2])
            aux_loss = weighted_point_losses(aux_sampled, target, importance, self.ce.weight)[0] * .4
        return (ce + dice + aux_loss) * preds.shape[0], {
            'ce_loss': ce.detach(), 'dice_loss': dice.detach(), 'aux_loss': aux_loss.detach()}
