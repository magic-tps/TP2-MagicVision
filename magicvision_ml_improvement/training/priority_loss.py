"""Equivalent cross entropy and Dice with efficient dense CUDA reductions.

The upstream small-class semantic Dice loss accumulates millions of pixels into
very few class counters with scatter_add_. Dense class-wise reductions compute
the same intersections/cardinalities with parallel sum kernels instead. Keeping
cross entropy in NCHW avoids millions of short contiguous softmax rows.
"""
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import SemanticSegmentationLoss


class PrioritySemanticLoss(SemanticSegmentationLoss):
    def _ce_loss(self, preds, masks, valid):
        if self.nc == 1:
            return super()._ce_loss(preds, masks, valid)
        # Keep NCHW instead of materializing millions of short contiguous rows.
        # Gather implements weighted NLL without the nll_loss2d CUDA path.
        valid_map = valid.reshape_as(masks)
        target = masks.long().masked_fill(~valid_map, 0)
        negative_log_probability = -F.log_softmax(preds.float(), dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        weights = valid_map.float()
        if self.ce.weight is not None:
            weights = weights * self.ce.weight[target]
        return (negative_log_probability * weights).sum() / weights.sum().clamp_min(1)

    def _dice_loss(self, preds, masks, valid):
        if self.nc == 1:
            return self._binary_dice_loss(preds, masks, valid)
        if self.nc >= 32:
            return self._tiled_dice_loss(preds, masks, valid)
        probabilities = F.softmax(preds, dim=1).float()
        targets = torch.stack([masks == c for c in range(self.nc)], dim=1).float()
        valid_map = valid.reshape_as(masks).unsqueeze(1)
        dimensions = (0, 2, 3)
        intersection = (probabilities * targets).sum(dim=dimensions)
        prediction_sum = (probabilities * valid_map).sum(dim=dimensions)
        target_sum = targets.sum(dim=dimensions)
        return (1.0 - (2.0 * intersection + 1.0) / (prediction_sum + target_sum + 1.0)).mean()

    def _tiled_dice_loss(self, preds, masks, valid):
        # Bound atomic contention to 512 pixels per class counter, then reduce
        # tiles. This avoids allocating a full B*C*H*W one-hot target tensor.
        probabilities = F.softmax(preds, dim=1).float()
        valid_map = valid.reshape_as(masks)
        target = masks.long().masked_fill(~valid_map, 0)
        truth_probability = probabilities.gather(1, target.unsqueeze(1)).squeeze(1).reshape(-1)
        flat_target = target.reshape(-1)
        weights = valid_map.reshape(-1).float()
        count = flat_target.numel()
        tiles = (count + 511) // 512
        index = flat_target + torch.arange(count, device=preds.device).div(512, rounding_mode='floor') * self.nc
        intersection = torch.zeros(tiles * self.nc, dtype=torch.float32, device=preds.device)
        intersection.scatter_add_(0, index, truth_probability * weights)
        intersection = intersection.reshape(tiles, self.nc).sum(0)
        target_sum = torch.zeros(tiles * self.nc, dtype=torch.float32, device=preds.device)
        target_sum.scatter_add_(0, index, weights)
        target_sum = target_sum.reshape(tiles, self.nc).sum(0)
        with torch.autocast(device_type=preds.device.type, enabled=False):
            prediction_sum = torch.bmm(probabilities.reshape(preds.shape[0], self.nc, -1),
                                       valid_map.reshape(preds.shape[0], -1, 1).float()).sum(0).squeeze(-1)
        return (1.0 - (2.0 * intersection + 1.0) / (prediction_sum + target_sum + 1.0)).mean()
