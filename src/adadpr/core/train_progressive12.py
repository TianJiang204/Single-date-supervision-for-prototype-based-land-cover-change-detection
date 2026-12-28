"""AdaDPR source-derived module. See provenance/source_manifest.json."""
from .run12 import ANGLES
from torch.nn import functional as F
from .run12 import OEM
from .progressive_warm12 import QUERY_SEEDS
from .model12 import TEMPERATURE
from .student12 import Unified
from .run12 import calc_source
from .student12 import conditional_participation
import copy
from collections import defaultdict
from .train_student12 import differences
from .run12 import digest
from .train_scratch12 import endpoint
from .train_scratch12 import inputs
import math
from statistics import mean
from .run12 import micro
from .train_student12 import model_parts
import numpy as np
from .train_student12 import optim
from .run12 import read
from .train_student12 import restore
from .train_student12 import sample_objective
from .run12 import sample_pixels
from .train_student12 import save
from hashlib import sha256
from .transfer12 import signed_channels
from .transfer12 import signed_masks
from .run12 import size_qualified
from .run12 import small_hits
from .model12 import soft_masks
from .train_scratch12 import split_data
import torch
from .run12 import verify
from .run12 import write


PROJECTION = (120201, 120202)


VIEWS = tuple(f'{p}_{q}' for p in PROJECTION for q in QUERY_SEEDS)


STEPS = (32, 96)


MIDDLE = (64, 128, 192)


def phase_file(root, name):
    lock = root / f'{name.upper()}_LOCK.json'
    return lock, read(lock)


def warm_path(root, name, entry):
    return root / ('warm' if name == 'footprint' else 'warm_v2') / entry['checkpoint']


def checkpoint(root, arm, view, step):
    return root / f'{arm}_{view}_{step:03}.pt'


def construct(root, view, spec):
    p, q = map(int, view.split('_'))
    torch.manual_seed(p)
    model = Unified()
    # Match the shared projection's independent fresh initialization order.
    torch.manual_seed(p)
    model.regions = type(model.regions)()
    for name, layer in (('footprint', model.large_geometry), ('common', model.geometry),
                        (f'query_{q}', model.event_backbone), (f'query_{q}', model.write_backbone)):
        lock, entry = phase_file(root, name)
        verify(lock, spec['warm'][name])
        path = warm_path(root, name, entry)
        layer.load_state_dict(torch.load(verify(path, entry['weights']), map_location='cpu', weights_only=True)['model'])
    with torch.no_grad():
        model.event_initial.weight.zero_()
    return model


def add_projection(model):
    with torch.no_grad():
        model.event_initial.weight.copy_(model.regions.semantic.weight)


def projection_loss(net, x, q, base, options, t, pixels):
    bank, labels, code, origin, building = options
    m, s = net(x, q, base, bank, labels, code)
    change = F.binary_cross_entropy_with_logits(m, t['changed'], reduction='none')
    region = (change * t['usable']).sum() / t['usable'].sum().clamp_min(1)
    movement = net.comparator(x).square().mean()
    anchor = (net.identifier(q, 1.) - q).square().sum(-1).mean()
    hit, gt = pixels
    pixel = m.sum() * 0
    if len(gt):
        signed = signed_channels(m, s, origin, 1 if building else None)
        pred = (3 * signed_masks(signed, hit)).sigmoid()
        # Recover each window's change/stable mass after stratified pixel sampling.
        pi = int(t['truth'].sum()) / max(1, int(t['valid'].sum()))
        pos = gt[:, 0] > 0
        w = torch.where(pos, pi / pos.sum().clamp_min(1), (1. - pi) / (~pos).sum().clamp_min(1))[:, None]
        hit_mass = (w * pred * gt).sum(0)
        predicted = (w * pred).sum(0)
        expected = (w * gt).sum(0)
        dice = (2 * hit_mass + 1e-6) / (predicted + expected + 1e-6)
        spill = (w * pred * (1 - gt)).sum(0) / (w * (1 - gt)).sum(0).clamp_min(1e-6)
        losses = torch.where(expected > 0, (1. - dice) + .5 * spill, spill)
        pixel = losses[0] if building else .5 * losses[0] + .5 * losses[1:].mean()
    return .6 * region + .4 * endpoint(s, t) + .15 * movement + 2. * anchor + pixel


class Replay:
    def __init__(self, root, data, packets, model, banks):
        self.rows = defaultdict(list)
        self.model = model
        self.banks = banks
        self.model.eval()
        for p in packets:
            if p['family'] != 'oem':
                continue
            target = p['targets'][None]
            for j, code in enumerate(OEM):
                k = target['endpoint'][0] & (target['classes'][0] == j)
                if k.any():
                    self.add(code, p['x'][0, k], p['q_raw'][0, k], p['excluded'])
        water = data['water']
        with np.load(verify(root / 'WATER.npz', water['pool']), allow_pickle=False) as z:
            x, q = torch.from_numpy(z['x']), torch.from_numpy(z['q'])
        start = 0
        for row in water['rows']:
            stop = start + row['count']
            self.add(6, x[start:stop], q[start:stop], {row['parent']})
            start = stop
        assert start == len(q) and all(len(self.rows[c]) >= 2 for c in OEM)

    @torch.no_grad()
    def add(self, code, x, q, names):
        self.rows[code].append((x, self.model.event_backbone(q), names))

    @torch.no_grad()
    def draw(self, rng, step, angle, affinity):
        a = (step // 2) % len(OEM)
        b = a if step % 2 else (a + 1 + int(rng.integers(len(OEM) - 1))) % len(OEM)
        for _ in range(100):
            l = self.rows[OEM[a]][rng.integers(len(self.rows[OEM[a]]))]
            r = self.rows[OEM[b]][rng.integers(len(self.rows[OEM[b]]))]
            if not l[2] & r[2]:
                break
        else:
            raise RuntimeError('No cross-parent OEM replay')
        li, ri = (rng.choice(len(t[0]), 32, replace=len(t[0]) < 32) for t in (l, r))
        cos = F.normalize(l[0][li], dim=-1) @ F.normalize(r[0][ri], dim=-1).T
        pick = (cos.flatten() - affinity).abs().argsort(stable=True)[:24]
        i, j = li[(pick // len(ri)).numpy()], ri[(pick % len(ri)).numpy()]
        x = torch.stack((l[0][i], r[0][j]))
        q = torch.stack((l[1][i], r[1][j]))
        code = torch.as_tensor(OEM)
        bank = self.banks.draw(dict(family='oem', excluded=l[2] | r[2], name='replay'), code, rng)
        base, change = self.model.comparison(x, torch.zeros(len(pick), dtype=torch.long), angle, False)
        assert not change.any()
        y = torch.stack((torch.full((len(pick),), a), torch.full((len(pick),), b)))
        return x, q, base, bank.flatten(0, 1), code.repeat_interleave(bank.shape[1]), code, y


def fit_projection(root, view, spec, data, packets, banks, smoke=False):
    seed = int(view.split('_')[0])
    model = construct(root, view, spec)
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    net = model.regions
    opt = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.01)
    replay = Replay(root, data, packets, anchor, banks)
    bowls = {f: [p for p in packets if p['family'] == f] for f in ('xbd', 'oem')}
    fixed = {}
    with torch.no_grad():
        for p in packets:
            q = anchor.event_backbone(p['q_raw'])
            base = {a: anchor.comparison(p['x'], p['area'], a, p['family'] == 'xbd')[0] for a in ANGLES}
            fixed[p['name']] = q, base
    last = max((n for n in MIDDLE if checkpoint(root, 'project', view, n).with_suffix('.json').exists()), default=0)
    route = bytes(32)
    if last:
        model, state, metadata = restore(checkpoint(root, 'project', view, last), spec)
        net = model.regions
        opt = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.01)
        opt.load_state_dict(state['optimizer'])
        route = bytes.fromhex(metadata['schedule'])
    for step in range(last, 1 if smoke else MIDDLE[-1]):
        opt.zero_grad(set_to_none=True)
        angle = ANGLES[(step // 2) % len(ANGLES)]
        items = []
        rng = np.random.default_rng(np.random.SeedSequence([seed, step, 12]))
        itinerary = sha256(route)
        for group in bowls.values():
            p = group[rng.integers(len(group))]
            t = p['targets'][None]
            code = t['codes']
            support = banks.draw(p, code, rng)
            pixels = sample_pixels(p, t, rng)
            q, base = fixed[p['name']]
            options = (support.flatten(0, 1), code.repeat_interleave(support.shape[1]), code,
                       p['origin'], p['family'] == 'xbd')
            items.append(projection_loss(net, p['x'], q, base[angle], options, t, pixels))
            itinerary.update(p['name'].encode() + support.numpy().tobytes() + pixels[1].numpy().tobytes())
        use = t['endpoint'].all(0)
        v = F.cosine_similarity(p['x'][0], p['x'][1], dim=-1)
        affinity = v[use].median() if use.any() else v.median()
        x, q, base, supports, label, code, y = replay.draw(rng, step, angle, affinity)
        scores, sem = net(x, q, base, supports, label, code)
        replay_loss = .5 * (F.cross_entropy((sem / TEMPERATURE).flatten(0, 1), y.flatten())
                            + F.binary_cross_entropy_with_logits(scores, (y[0] != y[1]).float()))
        loss = torch.stack(items).mean() + .2 * replay_loss
        assert loss.isfinite()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        assert norm.isfinite() and norm > 0
        opt.step()
        route = itinerary.digest()
        n = step + 1
        if n == 1 or n % 32 == 0:
            print('PROJECT', view, n, float(loss), float(norm), flush=True)
        if not smoke and n in MIDDLE:
            save(checkpoint(root, 'project', view, n), model,
                 dict(fingerprint=spec, view=view, step=n, schedule=route.hex(), update=differences(model, anchor)), opt)
    if smoke:
        return
    if not checkpoint(root, 'assemble', view, 0).with_suffix('.json').exists():
        project = checkpoint(root, 'project', view, MIDDLE[-1])
        model, _, _ = restore(project, spec)
        add_projection(model)
        save(checkpoint(root, 'assemble', view, 0), model,
             dict(fingerprint=spec, view=view, step=0, project=digest(project)))


def joint_loss(model, values, t, pixels, noise):
    gate, visual, learned, event, writing = model_parts(model, values)
    origin, code, building = values[3], values[-2], values[-1]
    perturbed = model.acceptance(visual, learned, event + noise, code, origin, building)
    usable = t['usable']
    region = (F.binary_cross_entropy_with_logits(perturbed, t['changed'], reduction='none') * usable).sum()
    region /= usable.sum().clamp_min(1)
    hit, truth = pixels
    channels = perturbed.sigmoid()[:, None]
    if not building:
        channels = torch.cat((channels, channels * conditional_participation(writing, code)), dim=-1)
    pixel = sample_objective(soft_masks(channels, hit), truth) if len(truth) else perturbed.sum() * 0.
    invariant = (perturbed.sigmoid() - gate.sigmoid()).square().mean()
    return .12 * region + .12 * endpoint(writing, t) + .20 * pixel + .20 * invariant


def fit_joint(root, view, spec, packets, banks):
    seed = int(view.split('_')[0])
    zero = checkpoint(root, 'assemble', view, 0)
    model, _, _ = restore(zero, spec)
    start = copy.deepcopy(model).eval().requires_grad_(False)
    last = max((step for step in STEPS if checkpoint(root, 'joint', view, step).with_suffix('.json').exists()), default=0)
    schedule = bytes(32)
    if last:
        model, states, meta = restore(checkpoint(root, 'joint', view, last), spec)
        schedule = bytes.fromhex(meta['schedule'])
    opt = optim(model)
    if last:
        opt.load_state_dict(states['optimizer'])
    model.train()
    bowls = {f: [p for p in packets if p['family'] == f] for f in ('xbd', 'oem')}
    for step in range(last, STEPS[-1]):
        opt.zero_grad(set_to_none=True)
        terms = []
        trace = sha256(schedule)
        for j, cases in enumerate(bowls.values()):
            rng = np.random.default_rng(np.random.SeedSequence([seed, step, j]))
            p = cases[rng.integers(len(cases))]
            t = p['targets'][None]
            code = t['codes']
            support = banks.draw(p, code, rng)
            px = sample_pixels(p, t, rng)
            args = inputs(p, ANGLES[(step // 2 + j) % 2], code, support)
            noise = torch.from_numpy(rng.uniform(-.004, .004, (2, len(p['masks']), len(code))).astype('f'))
            terms.append(joint_loss(model, args, t, px, noise))
            trace.update(p['name'].encode() + px[1].numpy().tobytes() + noise.numpy().tobytes())
        local = sum((v - w).square().sum() / math.sqrt(v.numel()) for v, w in zip(model.parameters(), start.parameters()))
        loss = torch.stack(terms).mean() + .05 * local
        assert loss.isfinite()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        assert norm.isfinite() and norm > 0
        opt.step()
        schedule = trace.digest()
        n = step + 1
        if n == 1 or n % 16 == 0:
            print('JOINT', view, n, float(loss), float(norm), flush=True)
        if n in STEPS:
            diff = differences(model, start)
            assert all(x > 0 for x in diff.values()), (view, diff)
            n_updated = sum(not torch.equal(p, ref) for p, ref in zip(model.parameters(), start.parameters()))
            assert n_updated == len(opt.state) == 20, (view, n_updated)
            save(checkpoint(root, 'joint', view, n), model,
                 dict(fingerprint=spec, view=view, step=n, schedule=schedule.hex(), update=diff,
                      changed=n_updated, optimizer_states=len(opt.state), assembled=digest(zero)), opt)


@torch.inference_mode()
def source_scores(root, spec, data, part, banks, steps):
    matrices = defaultdict(dict)
    models = {(view, step): restore(checkpoint(root, 'joint' if step else 'assemble', view, step), spec)[0].eval()
              for view in VIEWS for step in (0, *steps)}
    packets = split_data(root, part, data)
    for p in packets:
        code = p['codes']
        family = p['family']
        classes = code.tolist() if family == 'oem' else []
        valid = p['targets'][None]['valid']
        truth = p['truth'] & valid
        components = size_qualified(p['masks'], truth)
        positive, v = (np.packbits(x, axis=-1) for x in (truth, valid))
        class_mask = {c: np.packbits(truth & (p['sem'] == c).any(0), axis=-1) for c in classes}
        support = banks.draw(p, code, np.random.default_rng(177))
        for a in ANGLES:
            args = inputs(p, a, code, support)
            for view in VIEWS:
                reference = None
                for step in (0, *steps):
                    gate, categories = models[view, step](*args)
                    pred, tally = calc_source(p['masks'], (gate > 0).numpy(), categories.numpy(),
                                              classes, positive, v, class_mask)
                    hit = small_hits(pred, components)
                    if step == 0:
                        reference = hit
                    out = matrices[f'{view}/{step}'].setdefault(
                        f'{family}/{a}', dict(counts=np.zeros_like(tally), old_small=0, small_kept=0))
                    out['counts'] += tally
                    out['old_small'] += int(reference.sum())
                    out['small_kept'] += int((reference & hit).sum())
    results = {}
    for key, groups in matrices.items():
        results[key] = {}
        for group, row in groups.items():
            c = row['counts']
            value = mean(map(micro, c[1:])) if len(c) > 1 else micro(c[0])
            fpr = int(c[0, 1]) / max(1, int(c[0, 1] + c[0, 3]))
            results[key][group] = dict(row, counts=c.tolist(), F1=value, fpr=fpr)
    return results


def guarded(results, step):
    info = []
    for view in VIEWS:
        for group, old in results[f'{view}/0'].items():
            new = results[f'{view}/{step}'][group]
            keep = new['small_kept'] / max(1, new['old_small']) if new['old_small'] else 1.
            info.append(dict(view=view, group=group, f1=new['F1'] - old['F1'],
                             delta_fpr=new['fpr'] - old['fpr'], small=keep))
    worst = min(x['f1'] for x in info)
    fpr = max(x['delta_fpr'] for x in info)
    small = min(x['small'] for x in info)
    return dict(worst=worst, mean=mean(x['f1'] for x in info), small=small,
                fpr=fpr, passed=small >= .99 and fpr <= .0015,
                deficit=max(0., .99 - small) + max(0., fpr - .0015), views=info)


def select(root, spec, data, banks):
    path = root / 'SOURCE_LOCK.json'
    if not path.exists():
        cal = source_scores(root, spec, data, 'cal', banks, STEPS)
        scores = {n: guarded(cal, n) for n in STEPS}
        step = max(STEPS, key=lambda n: (scores[n]['passed'], -scores[n]['deficit'], scores[n]['worst'],
                                         scores[n]['mean'], -n))
        models = [checkpoint(root, arm, view, n) for view in VIEWS for arm, n in (('assemble', 0), ('joint', step))]
        write(root / 'CAL.json', cal)
        write(path, dict(fingerprint=spec, step=step, arm='joint', candidates=scores, cal=digest(root / 'CAL.json'),
                         weights={p.name: digest(p) for p in models}, target_selection=False))
    fixed = read(path)
    assert fixed['fingerprint'] == spec
    verify(root / 'CAL.json', fixed['cal'])
    for model, sig in fixed['weights'].items():
        verify(root / model, sig)
    n = fixed['step']
    check = source_scores(root, spec, data, 'check', banks, (n,))
    summary = guarded(check, n)
    write(root / 'CHECK.json', check)
    write(root / 'SOURCE_CHECK.json', dict(lock=digest(path), check=digest(root / 'CHECK.json'),
                                          confirmed=True, guard=summary, admitted=summary['passed']))
    print('SOURCE LOCK', n, summary['passed'], summary['small'], summary['fpr'], summary['mean'], flush=True)
