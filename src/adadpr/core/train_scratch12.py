"""AdaDPR source-derived module. See provenance/source_manifest.json."""
from .scratch_data12 import ARRAYS
from torch.nn import functional as F
from .run12 import OEM
from .scratch_data12 import PARTS
from collections import defaultdict
import numpy as np
from .run12 import pixel_count
from .run12 import supervision
import torch
from .run12 import verify


def split_data(root, split, ledger):
    packets = []
    for row in ledger['records'][split]:
        with np.load(verify(root / 'source' / row['name'], row['data']), allow_pickle=False) as file:
            assert tuple(file.files) == ARRAYS
            packet = {k: file[k] for k in ARRAYS}
        for k in ('x', 'q_raw', 'origin'):
            packet[k] = torch.from_numpy(packet[k])
        family = row['family']
        codes = torch.tensor((0, 1) if family == 'xbd' else OEM)
        p = dict(packet, name=row['name'], family=family, excluded=set(row['groups']),
                 parents=set(row['parents']), codes=codes, area=torch.from_numpy(pixel_count(packet['masks'])),
                 truth=(packet['sem'][0] != packet['sem'][1]) & packet['valid'])
        p['targets'] = {None: supervision(dict(p, support=np.zeros((len(codes), 0))))}
        packets.append(p)
    assert len(packets) == sum(PARTS[split])
    return packets


class Supports:
    def __init__(self, root, fit, record):
        self.xbd = defaultdict(list)
        for p in fit:
            if p['family'] != 'xbd':
                continue
            t = p['targets'][None]
            for label in (0, 1):
                use = t['endpoint'] & (t['classes'] == label)
                if use.any():
                    self.xbd[label].append((p['excluded'], p['q_raw'][use]))
        with np.load(verify(root / 'OEM_SUPPORT.npz', record['data']), allow_pickle=False) as z:
            self.oem = {k: {parent: torch.from_numpy(z['q'][(z['y'] == k) & (z['parent'] == parent)])
                            for parent in np.unique(z['parent'][z['y'] == k])} for k in OEM}
        n = min(len(x) for x in self.xbd.values())
        assert n >= 5 and set(self.xbd) == {0, 1}

    def draw(self, p, codes, rng):
        rows = []
        for code in codes.tolist():
            if p['family'] == 'xbd':
                pool = [v for groups, v in self.xbd[code] if not groups & p['excluded']]
            else:
                pool = [v for parent, v in self.oem[code].items() if parent not in p['excluded']]
            assert len(pool) >= 5, (p['name'], code, len(pool))
            rows.append(torch.stack([pool[i][rng.integers(len(pool[i]))] for i in rng.choice(len(pool), 5, replace=False)]))
        return F.normalize(torch.stack(rows), dim=-1)


def inputs(p, angle, code, support):
    return (p['x'], p['q_raw'], p['area'], p['origin'], angle, support.flatten(0, 1),
            code.repeat_interleave(support.shape[1]), code, p['family'] == 'xbd')


def endpoint(scores, t):
    cross = F.cross_entropy((scores / .07).flatten(0, 1), t['classes'].flatten(), reduction='none')
    weight = t['endpoint'].flatten()
    return (cross * weight).sum() / weight.sum().clamp_min(1)
