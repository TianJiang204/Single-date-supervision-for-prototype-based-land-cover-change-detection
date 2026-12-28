"""AdaDPR source-derived module. See provenance/source_manifest.json."""
from torch.nn import functional as F
from .model12 import JointDetector
import math
from torch import nn
from .model12 import prototype_scores
import torch


class Query(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(768, 8, bias=False)
        self.up = nn.Linear(8, 768, bias=False)

    def forward(self, feature):
        return F.normalize(feature * (1 + .25 * self.up(self.down(F.normalize(feature, dim=-1))).tanh()), dim=-1)


def geometry_head():
    return nn.Sequential(nn.Linear(1537, 64), nn.GELU(), nn.Linear(64, 1))


def bounded(vector):
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1.)


def valid_pairs(codes, origin, building):
    other = codes[:, None] != codes[None, :]
    if not building:
        return other[None]
    a = codes[None, :, None] == 1
    b = codes[None, None, :] == 1
    return other[None] & torch.where((origin == 0)[:, None, None], a, b)


def score_pairs(scores):
    return scores[0, :, :, None] + scores[1, :, None, :]


def event_margin(scores, codes, origin, building):
    pair = score_pairs(scores)
    allowed = valid_pairs(codes, origin, building)
    high = pair.masked_fill(~allowed, -torch.inf).amax((-2, -1))
    low = pair.masked_fill(allowed, -torch.inf).amax((-2, -1))
    return (high - low) / .04


def distinct_scores(scores, codes):
    pair = score_pairs(scores)
    other = codes[:, None] != codes[None, :]
    return pair.masked_fill(~other, -torch.inf)


def conditional_classes(scores, codes, event_scores):
    """Maximize semantic pair score on changed roots, using the event score to resolve ties."""
    values = distinct_scores(scores, codes).flatten(1)
    priority = score_pairs(event_scores).flatten(1)
    priority = priority.masked_fill(values < values.amax(-1, keepdim=True), -torch.inf)
    index = priority.argmax(-1)
    return torch.stack((codes[index // len(codes)], codes[index % len(codes)]))


def conditional_participation(scores, codes):
    pair = distinct_scores(scores, codes) / .04
    prob = pair.flatten(1).softmax(-1).reshape_as(pair)
    return prob.sum(-1) + prob.sum(-2)


class Unified(nn.Module):
    def __init__(self):
        super().__init__()
        self.regions = JointDetector()
        self.geometry = geometry_head()
        self.large_geometry = geometry_head()
        self.event_backbone = Query()
        self.write_backbone = Query()
        self.event_initial = nn.Linear(24, 768, bias=False)
        self.event_update = nn.Linear(24, 768, bias=False)
        self.event_scalar = nn.Linear(49, 1)
        nn.init.zeros_(self.event_update.weight)
        nn.init.zeros_(self.event_scalar.weight)
        nn.init.zeros_(self.event_scalar.bias)

    def projection(self, x):
        return (4 * self.regions.project(x)).tanh()

    def comparison(self, features, area, angle, building):
        x, y = F.normalize(features, dim=-1).unbind(0)
        cosine = (x * y).sum(-1)
        symmetric = torch.cat(((x - y).abs(), x * y, cosine[:, None]), dim=-1)
        residual = 1.25 * self.geometry(symmetric)[:, 0].tanh()
        if building:
            specialist = self.large_geometry(symmetric)[:, 0]
            residual = torch.where(area > 1024, .5 * (residual + specialist), residual)
        a, b = self.projection(torch.stack((x, y)))
        relation = torch.cat(((a - b).abs(), a * b, cosine[:, None]), -1)
        prior = .125 * self.regions.change(relation)[:, 0].tanh() if building else 0.
        learned = .045 * self.event_scalar(relation)[:, 0].tanh()
        visual = (-cosine - math.cos(math.radians(angle))) / .1 + residual + prior
        return visual, learned

    def evidence(self, q):
        event = self.event_backbone(q)
        write = self.write_backbone(q)
        return event, self.projection(event), self.regions.identifier(write, .25)

    def components(self, x, q, area, angle, bank, labels, codes, building):
        visual, learned = self.comparison(x, area, angle, building)
        event, features, writing = self.evidence(q)
        update = .006 * bounded(self.event_update(features))
        if building:
            update = update + .02 * bounded(self.event_initial(features))
        event = F.normalize(event + update, dim=-1)
        return (visual, learned, prototype_scores(event, bank, labels, codes),
                prototype_scores(writing, bank, labels, codes))

    def acceptance(self, visual, learned, event, codes, origin, building):
        return torch.minimum(visual, event_margin(event, codes, origin, building)) + learned

    def forward(self, x, q, area, origin, angle, bank, labels, codes, building):
        visual, learned, event, writing = self.components(x, q, area, angle, bank, labels, codes, building)
        gate = self.acceptance(visual, learned, event, codes, origin, building)
        # The binary output never consults the category write-out scores.
        return gate, conditional_classes(writing, codes, event)
