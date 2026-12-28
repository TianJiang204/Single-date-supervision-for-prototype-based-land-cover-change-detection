"""AdaDPR source-derived module. See provenance/source_manifest.json."""
from .student12 import Unified
from collections import defaultdict
from .run12 import digest
from .run12 import read
import torch
from .run12 import verify
from .run12 import write


def model_parts(model, inputs):
    x, q, area, origin, angle, bank, labels, codes, building = inputs
    visual, adjustment, event, semantic = model.components(x, q, area, angle, bank, labels, codes, building)
    gate = model.acceptance(visual, adjustment, event, codes, origin, building)
    return gate, visual, adjustment, event, semantic


def save(path, net, metadata, opt=None):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(student=net.state_dict(), optimizer=opt.state_dict() if opt is not None else None), tmp)
    tmp.replace(path)
    write(path.with_suffix('.json'), dict(metadata, weight=digest(path)))


def restore(path, spec):
    meta = read(path.with_suffix('.json'))
    assert meta['fingerprint'] == spec
    state = torch.load(verify(path, meta['weight']), map_location='cpu', weights_only=True)
    model = Unified()
    model.load_state_dict(state['student'])
    return model, state, meta


def sample_objective(probability, label):
    pos, neg = label.sum(0), (1 - label).sum(0)
    miss = (((1 - probability).square() * label).sum(0)) / pos.clamp_min(1)
    extra = ((probability.square() * (1 - label)).sum(0)) / neg.clamp_min(1)
    score = miss + extra
    if score.numel() == 1:
        return score[0]
    active = pos[1:] > 0
    return .5 * score[0] + .5 * (score[1:] * active).sum() / active.sum().clamp_min(1)


def differences(a, b):
    out = defaultdict(float)
    for k, v in a.state_dict().items():
        out[k.split('.')[0]] += float((v - b.state_dict()[k]).square().sum())
    return {k: v ** .5 for k, v in out.items()}


def optim(model):
    fast = {id(p) for module in (model.event_scalar, model.event_update) for p in module.parameters()}
    new = [p for p in model.parameters() if id(p) in fast]
    warm = [p for p in model.parameters() if id(p) not in fast]
    return torch.optim.AdamW([dict(params=warm, lr=2e-6), dict(params=new, lr=5e-5)], weight_decay=0.)
