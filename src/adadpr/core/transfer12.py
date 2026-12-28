"""AdaDPR source-derived module. See provenance/source_manifest.json."""
from .model12 import TEMPERATURE
import torch


def except_each(x):
    top, index = x.topk(2, dim=-1)
    position = torch.arange(x.shape[-1], device=x.device)
    return torch.where(position == index[..., :1], top[..., 1:], top[..., :1])


def signed_channels(margin, scores, origin, building=None):
    left, right = ((scores - except_each(scores)) / TEMPERATURE).unbind(0)
    ab = torch.minimum(left, except_each(right))
    ba = torch.minimum(right, except_each(left))
    if building is None:
        semantic = torch.maximum(ab, ba)
        semantic = torch.cat((semantic.amax(-1, keepdim=True), semantic), dim=-1)
    else:
        semantic = torch.where(origin == 0, ab[:, building], ba[:, building])[:, None]
    return torch.minimum(margin[:, None], semantic)


def signed_masks(root_channels, hit):
    return root_channels[:, None, :].masked_fill(~hit[:, :, None], -8.).amax(0)
