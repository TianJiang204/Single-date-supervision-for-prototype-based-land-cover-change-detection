"""AdaDPR source-derived module. See provenance/source_manifest.json."""
from .run12 import ANGLES
from torch.nn import functional as F
from .student12 import Query
from .train_scratch12 import Supports
from .run12 import counts
from collections import defaultdict
from .run12 import digest
from .student12 import geometry_head
from functools import lru_cache
import math
from statistics import mean
from .run12 import micro
import numpy as np
from .run12 import pixel_count
from .run12 import read
from hashlib import sha256
from .train_scratch12 import split_data
import torch
from .run12 import union
from .run12 import verify
from .run12 import write


QUERY_SEEDS = (110201, 110202)


FOOT_SEED = 90203


COMMON_SEED = 111501


MODELS = ('common', 'footprint', *(f'query_{q}' for q in QUERY_SEEDS))


def boundary(root, name, n):
    version = 'warm' if name == 'footprint' else 'warm_v2'
    return root / version / f'{name}_{n:04}.pt'


def save(root, name, n, model, opt, spec, **attributes):
    p = boundary(root, name, n)
    tmp = p.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict() if opt is not None else None), tmp)
    tmp.replace(p)
    write(p.with_suffix('.json'), dict(spec=spec, step=n, stage=name, weight=digest(p), **attributes))


def restore(p, model, opt, spec):
    status = read(p.with_suffix('.json'))
    assert status['spec'] == spec
    state = torch.load(verify(p, status['weight']), map_location='cpu', weights_only=True)
    model.load_state_dict(state['model'])
    if opt is not None:
        opt.load_state_dict(state['optimizer'])
    return status


def start(root, name, marks, model, opt, spec):
    if not boundary(root, name, 0).with_suffix('.json').exists():
        save(root, name, 0, model, None, spec)
    last = max((n for n in marks if boundary(root, name, n).with_suffix('.json').is_file()), default=0)
    if last:
        restore(boundary(root, name, last), model, opt, spec)
    return last


def freeze(root, name, picked, spec, metrics):
    path = boundary(root, name, picked)
    stamp = read(path.with_suffix('.json'))
    verify(path, stamp['weight'])
    out = root / f'{name.upper()}_LOCK.json'
    record = dict(spec=spec, step=picked, weights=stamp['weight'], checkpoint=path.name, metrics=metrics,
                  zero=digest(boundary(root, name, 0)))
    if out.exists():
        assert read(out) == record
    else:
        write(out, record)
    print('LOCK', name, picked, metrics, flush=True)


def update(loss, model, opt, clip=True):
    assert loss.isfinite()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1. if clip else float('inf'))
    assert norm.isfinite() and norm > 0
    opt.step()
    return float(norm)


def geometry(seed):
    torch.manual_seed(seed)
    head = geometry_head()
    torch.nn.init.zeros_(head[-1].weight)
    torch.nn.init.zeros_(head[-1].bias)
    return head


def relation(x):
    a, b = F.normalize(x, dim=-1).unbind(0)
    cosine = (a * b).sum(-1)
    return -cosine, torch.cat(((a - b).abs(), a * b, cosine[:, None]), -1)


def margin(negative_cos, angle):
    return (negative_cos - math.cos(math.radians(angle))) / .1


def masked(values, condition):
    return (values * condition).sum() / condition.sum().clamp_min(1)


def common_loss(model, packet):
    cos, f = relation(packet['features'])
    residual = 1.25 * model(f)[:, 0].tanh()
    earlier = torch.stack([margin(cos, angle) for angle in ANGLES])
    score = earlier + residual
    positive = packet['pos'][None].expand_as(earlier)
    stable_near = packet['stable'][None] & (earlier >= -1.25)
    protected = positive & (earlier > 0)
    return (masked(F.softplus(-score), positive) + masked(F.softplus(score), stable_near)
            + 2. * masked(F.relu(.10 - score), protected)
            + .05 * residual.square().sum() / max(1, residual.numel()))


@torch.inference_mode()
def common_score(model, val):
    tallies = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    retained = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for group, p in val:
        cos, f = relation(p['features'])
        residual = 1.25 * model(f)[:, 0].tanh()
        family = 'xbd' if group == 'xbd' else 'oem'
        for angle in ANGLES:
            before = margin(cos, angle)
            keep = (before + residual > 0) & p['enabled']
            needed = (before > 0) & p['pos']
            retained[angle, family] += [int((keep & needed).sum()), int(needed.sum())]
            pred = union(p['masks'], keep.numpy())
            tallies[angle, group] += counts(pred, p['gt'], p['valid'])
    guard = {f'{a}/{g}': int(hit) / int(total) for (a, g), (hit, total) in retained.items() if total}
    score = mean((micro(c) + c[0] / (c[0] + c[2])) / 2 for c in tallies.values() if c[0] + c[2])
    spill = mean(c[1] / max(1, c[1] + c[3]) for (a, group), c in tallies.items() if group == 'stable')
    return dict(score=float(score - spill), retention=guard, minimum=min(guard.values()),
                passed=min(guard.values()) >= .97, counts={f'{a}/{g}': v.tolist() for (a, g), v in tallies.items()})


def fit_common(root, spec, data, smoke=False):
    model = geometry(COMMON_SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=.00015, weight_decay=.0001)
    marks = (192, 384, 576, 768)
    fit, val = defaultdict(list), []
    for row in data['common']['packets']:
        file = verify(root / 'common' / (row['name'] + '.npz'), row['sha256'])
        with np.load(file, allow_pickle=False) as npz:
            p = dict(npz)
        for k in ('features', 'pos', 'stable', 'enabled'):
            p[k] = torch.from_numpy(p[k])
        (fit[row['group']].append(p) if row['role'] == 'fit' else val.append((row['group'], p)))
    rng = np.random.default_rng(COMMON_SEED)
    cursors = {name: iter(()) for name in fit}

    def sample(group):
        idx = next(cursors[group], None)
        if idx is None:
            cursors[group] = iter(rng.permutation(len(fit[group])))
            idx = next(cursors[group])
        return fit[group][idx]

    plan = [(sample('xbd'), sample(('building', 'tree', 'range', 'stable')[i % 4])) for i in range(marks[-1])]
    if smoke:
        loss = torch.stack([common_loss(model, p) for p in plan[0]]).mean()
        update(loss, model, opt)
        print('SMOKE common', float(loss), flush=True)
        return
    last = start(root, 'common', marks, model, opt, spec)
    for step, batch in enumerate(plan[last:], last + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.stack([common_loss(model, p) for p in batch]).mean()
        norm = update(loss, model, opt)
        if step == 1 or step % 96 == 0:
            print('COMMON', step, float(loss), norm, flush=True)
        if step in marks:
            save(root, 'common', step, model, opt, spec, source=common_score(model, val))
    results = [read(boundary(root, 'common', k).with_suffix('.json')) for k in marks]
    accepted = [v for v in results if v['source']['passed']]
    best = max(accepted or results, key=lambda v: (v['source']['minimum'] if not accepted else 0.,
                                                   v['source']['score'], -v['step']))
    freeze(root, 'common', best['step'], spec, best['source'])


def fit_footprint(root, spec, data, smoke=False):
    ledger = read(root / 'DATA_LOCK.json')
    fits = split_data(root, 'fit', ledger)
    support = Supports(root, fits, ledger['oem_support'])
    codes = torch.tensor((0, 1))
    model = geometry(FOOT_SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, foreach=False)
    marks = tuple(223 * i for i in range(1, 6))
    inventory = data['footprint']

    @lru_cache(maxsize=24)
    def packet(key):
        item = inventory[key]
        with np.load(verify(root / 'footprint' / f'{key}.npz', item['sha']), allow_pickle=False) as f:
            p = dict(f)
        valid = np.unpackbits(p['valid'], axis=-1).astype(bool)
        truth = np.unpackbits(p['truth'], axis=-1).astype(bool)
        assert valid.any()
        area = pixel_count(p['masks'] & p['valid'])
        purity = pixel_count(p['masks'] & p['truth']) / area.clip(min=1)
        usable = torch.from_numpy((2 * area >= pixel_count(p['masks'])) & (area > 0))
        bank = support.draw(dict(family='xbd', excluded=set(item['groups']), name=key),
                            codes, np.random.default_rng(177))
        raw = F.normalize(torch.from_numpy(p['q']), dim=-1)
        label = (raw @ bank.flatten(0, 1).T).argmax(-1) // bank.shape[1]
        source = label[torch.from_numpy(p['origin'].astype(np.int64)), torch.arange(label.shape[1])]
        accept = ((source == 1) & (label[0] != label[1])).numpy() & p['q_ok']
        pixels, region = [], []
        for r in np.flatnonzero(accept):
            ids = np.flatnonzero(np.unpackbits(p['masks'][r], axis=-1) & valid)
            pixels.append(ids)
            region.append(np.full(len(ids), r, dtype=np.int64))
        indices = torch.from_numpy(np.concatenate(pixels)) if pixels else torch.empty(0, dtype=torch.long)
        roots = torch.from_numpy(np.concatenate(region)) if region else torch.empty(0, dtype=torch.long)
        x, sym = relation(torch.from_numpy(p['x']))
        return (sym, margin(x, 145), torch.from_numpy(purity.astype('f')), usable,
                indices, roots, torch.from_numpy(truth.ravel()), int(valid.sum()))

    def loss_for(key):
        sym, base, purity, usable, indices, roots, truth, valid_n = packet(key)
        logits = base + model(sym)[:, 0]
        bce = F.binary_cross_entropy_with_logits(logits[usable], purity[usable]) if usable.any() else logits.sum() * 0.
        if indices.numel():
            probabilities = logits.sigmoid()[roots]
            union_prob = logits.new_zeros(truth.numel()).scatter_reduce(0, indices, probabilities, reduce='amax')
            overlap = union_prob[truth].sum(dtype=torch.float64)
            mass = union_prob.sum(dtype=torch.float64)
            if not truth.any():
                return bce + mass / valid_n
            dice = (2 * overlap + 1e-6) / (mass + truth.sum() + 1e-6)
            return bce + 1 - dice
        return bce + (1. if truth.any() else 0.)

    plan = []
    for epoch in range(5):
        ordered = sorted(inventory, key=lambda k: sha256(f'stage09-03-train|{FOOT_SEED}|{epoch}|{k}'.encode()).hexdigest())
        plan.extend(ordered[i:i + 2] for i in range(0, len(ordered), 2))
    assert len(plan) == 1115 and sum(map(len, plan)) == 2225
    if smoke:
        loss = torch.stack([loss_for(k) for k in plan[0]]).mean()
        update(loss, model, opt, clip=False)
        print('SMOKE footprint', float(loss), flush=True)
        return
    last = start(root, 'footprint', marks, model, opt, spec)
    for step, batch in enumerate(plan[last:], last + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.stack([loss_for(k) for k in batch]).mean()
        norm = update(loss, model, opt, clip=False)
        if step == 1 or step % 48 == 0:
            print('FOOTPRINT', step, float(loss), norm, flush=True)
        if step in marks:
            save(root, 'footprint', step, model, opt, spec, loss=float(loss), visits=step // 223 * 445)
    freeze(root, 'footprint', marks[-1], spec, dict(sample_visits=2225, epochs=5, batch=2, native_gate='xbd_fit_analytic'))


def query_scores(model, vectors, support):
    cosine = model(vectors) @ support.flatten(0, 1).T
    return cosine.reshape(len(vectors), len(support), support.shape[1]).amax(-1)


@torch.inference_mode()
def query_score(model, vectors, gt, banks):
    f1s = []
    for bank in banks:
        pred = query_scores(model, vectors, bank).argmax(-1)
        cm = torch.bincount(len(bank) * gt + pred, minlength=len(bank) ** 2).reshape(len(bank), len(bank)).numpy()
        f1s.append((2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).tolist())
    return dict(macro=float(np.mean(f1s)), per_class=np.mean(f1s, axis=0).tolist())


def fit_query(root, seed, spec, data, smoke=False):
    source = data['episodes']
    classes = np.asarray(source['classes'])
    rows = {}
    for key in ('fit', 'val'):
        with np.load(verify(root / 'query' / f'{key}.npz', source['source'][key + '_sha']), allow_pickle=False) as f:
            rows[key] = dict(f)
    x = torch.from_numpy(rows['fit']['q'])
    v = torch.from_numpy(rows['val']['q'])
    target = torch.from_numpy(np.searchsorted(classes, rows['val']['y']))
    with np.load(verify(root / 'query' / f'{seed}.npz', source['schedules'][str(seed)]['sha256']), allow_pickle=False) as f:
        supports, queries, banks = (f[k].astype(np.int64) for k in ('support', 'query', 'validation_banks'))
    assert np.all(rows['fit']['y'][supports] == classes[None, :, None])
    assert np.all(rows['fit']['y'][queries] == classes[None, :, None])
    assert set(rows['fit']['parent']).isdisjoint(rows['val']['parent'])
    assert all(set(rows['fit']['parent'][b].flatten()).isdisjoint(rows['fit']['parent'][q].flatten())
               for b, q in zip(supports, queries))
    y = torch.arange(len(classes)).repeat_interleave(queries.shape[-1])
    supports, queries, banks = map(torch.from_numpy, (supports, queries, banks))
    torch.manual_seed(seed)
    model = Query()
    torch.nn.init.zeros_(model.up.weight)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    marks = tuple(range(64, 513, 64))
    name = f'query_{seed}'
    if smoke:
        support = F.normalize(x[supports[0]], dim=-1)
        loss = F.cross_entropy(query_scores(model, x[queries[0].flatten()], support) / .07, y)
        update(loss, model, opt)
        print('SMOKE', name, float(loss), flush=True)
        return
    last = start(root, name, marks, model, opt, spec)
    for i in range(last, marks[-1]):
        support = F.normalize(x[supports[i]], dim=-1)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(query_scores(model, x[queries[i].flatten()], support) / .07, y)
        norm = update(loss, model, opt)
        if i == 0 or i + 1 in marks:
            print('QUERY', seed, i + 1, float(loss), norm, flush=True)
        if i + 1 in marks:
            save(root, name, i + 1, model, opt, spec, source=query_score(model, v, target, F.normalize(x[banks], dim=-1)))
    all_scores = [read(boundary(root, name, k).with_suffix('.json')) for k in marks]
    winner = max(all_scores, key=lambda s: (s['source']['macro'], -s['step']))
    freeze(root, name, winner['step'], spec, winner['source'])
