"""AdaDPR source-derived module. See provenance/source_manifest.json."""
from torch.nn import functional as F
from torch import nn
import torch


RESIDUAL_LIMIT = 0.5


QUERY_LIMIT = 0.08


TEMPERATURE = 0.04


def prototype_scores(query, bank, labels, vocabulary):
    similarity = query @ bank.T
    return torch.stack([similarity[..., labels == c].amax(-1) for c in vocabulary], dim=-1)


class JointDetector(nn.Module):
    def __init__(self, dim=768, rank=24):
        super().__init__()
        self.project = nn.Linear(dim, rank, bias=False)
        self.change = nn.Linear(2 * rank + 1, 1)
        self.semantic = nn.Linear(rank, dim, bias=False)
        for part in (self.change, self.semantic):
            nn.init.zeros_(part.weight)
        nn.init.zeros_(self.change.bias)

    def comparator(self, features):
        x = F.normalize(features, dim=-1)
        a, b = torch.tanh(4 * self.project(x)).unbind(0)
        cosine = (x[0] * x[1]).sum(-1, keepdim=True)
        relation = torch.cat(((a - b).abs(), a * b, cosine), dim=-1)
        return RESIDUAL_LIMIT * self.change(relation).squeeze(-1).tanh()

    def identifier(self, query, gain):
        embedding = torch.tanh(4 * self.project(query))
        correction = self.semantic(embedding)
        correction = correction / correction.norm(dim=-1, keepdim=True).clamp_min(1)
        return F.normalize(query + gain * QUERY_LIMIT * correction, dim=-1)

    def forward(self, features, query, base_margin, bank, labels, vocabulary, gain=1.0):
        margins = base_margin + gain * self.comparator(features)
        mapped = self.identifier(query, gain)
        return margins, prototype_scores(mapped, bank, labels, vocabulary)


def soft_masks(root_channels, hit):
    """Sample the existing max-union decoder at the source-supervised pixels."""
    if not root_channels.shape[0]:
        return root_channels.new_zeros((hit.shape[1], root_channels.shape[1]))
    return (root_channels[:, None, :] * hit[:, :, None]).amax(0)
