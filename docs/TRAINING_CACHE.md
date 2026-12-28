# Cached training input contract

The portable trainer reads only the explicitly supplied cache tree below. It does not discover private experiment directories or download assets. **Real-data cache manifests and raw preprocessing scripts are not included.** This document describes the contract consumed by the extracted training functions; the synthetic fixture in `tests/test_cache_workflow.py` is a runnable format example, not a scientific dataset.

```text
training_cache/
  DATA_LOCK.json
  PROGRESSIVE_DATA.json
  OEM_SUPPORT.npz
  WATER.npz
  source/*.npz
  common/*.npz
  footprint/*.npz
  query/fit.npz
  query/val.npz
  query/110201.npz
  query/110202.npz
```

Use NumPy `packbits(..., axis=-1)` with its default big bit order for packed masks. Source canvas widths must be multiples of eight; do not introduce nonzero padding bits. Inference packets instead use unpacked boolean masks.

## `DATA_LOCK.json`

It contains `target_access: false`, `oem_support: {data: SHA256}`, and `records` with `fit`, `cal`, and `check` lists. Each row contains `name` (a filename relative to `source/`), `data` (file SHA-256), `family` (`xbd` or `oem`), `groups` (excluded source/donor parent IDs), and `parents` (parent-source IDs).

The fixed recipe requires xBD/OEM counts 64/64 for FIT, 24/16 for CAL, and 40/16 for CHECK. Each source packet stores the fields below in this exact order:

| Array | Contract |
| --- | --- |
| `masks` | uint8 `[N,H,W/8]` packed proposals |
| `x` | float32 `[2,N,768]` image-view features |
| `q_raw` | float32 `[2,N,768]` query-view features |
| `origin` | int64 `[N]`, proposal source date |
| `sem` | integer `[2,H,W]`, edited endpoint semantic maps |
| `valid` | boolean `[H,W]`, valid labels on both dates |

xBD class IDs are 0/1 for occupancy; OEM training IDs are 2 through 8. Synthetic training change is `(sem[0] != sem[1]) & valid`. A real benchmark may have a different change definition; do not apply this training formula blindly to SECOND.

`OEM_SUPPORT.npz` contains `q: [R,768]`, `y: [R]`, and `parent: [R]` with non-object string IDs. The sampler excludes both edited parents and donors, samples five distinct parent groups per class, then one region per group. Source/donor exclusion IDs must refer to the same namespace as the support parent IDs.

## `PROGRESSIVE_DATA.json`

Required flags are `target_access: false`, `weight_free: true`, and `teacher_free: true`. The data structures below are required:

- `common.packets`: rows `{name, sha256, role, group}`. Files live under `common/<name>.npz`; role is `fit` or `val`. FIT groups are `xbd`, `building`, `tree`, `range`, and `stable`. Files contain `features` `[2,N,768]`, plus `pos`, `stable`, `enabled` boolean `[N]`; validation additionally contains packed `masks` and boolean `gt`, `valid`. The paper uses 445 xBD plus 96 OEM fitting windows. Positive-mask construction follows the overlap/purity rule in the manuscript; this package consumes those flags, not a newly implemented exporter.
- `footprint`: a dictionary keyed by the 445 fitting window names. Each value contains `sha` and excluded `groups`. Each `footprint/<name>.npz` contains `x`, `q`, `origin`, packed `masks`, boolean `q_ok: [N]`, and packed `valid` and `truth` maps. Five passes at batch two yield 1,115 updates and 2,225 sample visits.
- `episodes.classes`: the seven training class IDs. `episodes.source.fit_sha` / `val_sha` bind `query/fit.npz` / `val.npz`, each with `q`, `y`, and `parent`.
- `episodes.schedules.<seed>.sha256` binds `query/<seed>.npz`. It contains integer `support: [512,7,5]`, `query: [512,7,16]`, and `validation_banks: [B,7,5]` indexing the FIT feature pool. FIT and validation parent IDs must be disjoint, as must support and query parents within every episode.
- `water.pool` is the SHA-256 of `WATER.npz` containing `x` and `q` `[R,768]`. `water.rows` contains `parent` and `count` in array concatenation order for the source-only water replay pool. Replay enforces cross-parent pairing; this is not target-domain replay.

The extracted functions check hashes, required fields, source counts, and several parent-exclusion constraints. They cannot establish where an externally supplied cache was collected. Record dataset versions, scene lists, generation seeds and source/donor roles when preparing real caches.

## Selection and data-role boundary

The joint-step rule evaluates source CAL over four crossed models, two sources, and angles 125/145. It requires at least 99% retention of small components detected at assembly and a stable-pixel FPR increase of at most 0.0015 (0.15 percentage points). It ranks by guard pass, deficit, worst F1 delta, mean F1 delta, and earlier step. CHECK is reported after selection and does not choose the joint step.

In the historical recipe, some common-head validation windows overlap later CAL/CHECK windows. CHECK is therefore isolated from joint-step selection, not from every earlier model-selection operation. The five target suites were known public benchmarks; they do not constitute blind geographic deployment.
