"""AdaDPR source-derived module. See provenance/source_manifest.json."""
import cv2
import json
import numpy as np
import os
from hashlib import sha256
import torch


ANGLES = (125, 145)


OEM = tuple(range(2, 9))


LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=-1).sum(1)


def digest(path):
    with path.open('rb') as stream:
        result = sha256()
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
        return result.hexdigest()


def verify(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Asset fingerprint mismatch: {path}')
    return path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def pixel_count(bits):
    return LUT[bits].sum((-2, -1), dtype=np.int64)


def size_qualified(masks, truth):
    _, ids, stats, _ = cv2.connectedComponentsWithStats(truth.astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    valid = (areas > 0) & (areas <= 1024)
    valid[0] = False
    return ids, areas, valid


def supervision(packet, held=()):
    masks, valid, sem = (packet[k] for k in ('masks', 'valid', 'sem'))
    codes = packet['codes'].numpy()
    use = ~np.isin(codes, held)
    codes = codes[use]
    valid = valid & np.isin(sem, codes).all(0)
    truth = (sem[0] != sem[1]) & valid
    hexvalid = np.packbits(valid, axis=-1)
    area = pixel_count(masks & hexvalid)
    enough = (area > 0) & (2 * area >= pixel_count(masks))
    purity = pixel_count(masks & np.packbits(truth, axis=-1)) / area.clip(min=1)
    root_use = enough & ((purity <= 0.02) | (purity >= 0.5))
    classes = np.stack([pixel_count(masks & np.packbits((sem[t] == c) & valid, axis=-1))
                        for t in range(2) for c in codes]).reshape(2, len(codes), -1)
    endpoint = (classes.max(1) >= .65 * area) & enough
    region = dict(usable=torch.from_numpy(root_use), changed=torch.from_numpy(purity.astype('f')),
                  endpoint=torch.from_numpy(endpoint), classes=torch.from_numpy(classes.argmax(1)))
    return dict(region, support=packet['support'][use], codes=torch.from_numpy(codes),
                valid=valid, truth=truth)


def sample_pixels(packet, target, rng):
    indices = []
    masks = packet['masks']
    for group in (target['truth'], target['valid'] & ~target['truth']):
        choices = np.flatnonzero(group)
        indices.append(rng.choice(choices, min(768, len(choices)), replace=False))
    picked = np.concatenate(indices)
    yy, xx = np.unravel_index(picked, target['truth'].shape)
    hit = ((masks[:, yy, xx // 8] >> (7 - xx % 8)) & 1) != 0
    y = target['truth'][yy, xx]
    if packet['family'] == 'oem':
        sem = packet['sem'][:, yy, xx]
        participation = (sem[:, :, None] == target['codes'].numpy()).any(0) & y[:, None]
        y = np.column_stack((y, participation))
    else:
        y = y[:, None]
    return torch.from_numpy(hit), torch.from_numpy(y.astype(np.float32))


def union(masks, keep):
    return np.bitwise_or.reduce(masks[keep], axis=0, initial=0)


def micro(counts):
    tp, fp, fn, _ = counts
    return 2 * int(tp) / max(2 * int(tp) + int(fp) + int(fn), 1)


def counts(prediction, truth, valid):
    tp = int(pixel_count(prediction & truth))
    fp = int(pixel_count(prediction & ~truth & valid))
    fn = int(pixel_count(~prediction & truth))
    return np.array([tp, fp, fn, int(pixel_count(valid)) - tp - fp - fn])


def small_hits(mask, components):
    ids, areas, small = components
    selected = np.unpackbits(mask, axis=-1).astype(bool)
    return small & (2 * np.bincount(ids[selected], minlength=len(areas)) >= areas)


def calc_source(masks, keep, classes, code, truth, valid, semantic):
    prediction = union(masks, keep)
    binary = counts(prediction, truth, valid)
    perclass = []
    for c in code:
        cls = union(masks, keep & (classes == c).any(0))
        perclass.append(counts(cls, semantic[c], valid))
    return prediction, np.stack([binary, *perclass])
