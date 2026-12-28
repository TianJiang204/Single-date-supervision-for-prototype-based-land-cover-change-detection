# Release coverage and validation limits

| Component | Included | Validation scope |
| --- | --- | --- |
| Final two-query task architecture | Yes | Source identity, parameter count, synthetic output checks |
| Common comparator, large-mask specialist and query pretraining | Yes | Original function bodies; one-update synthetic-cache smoke |
| Shared projection and joint objectives | Yes | Original function bodies; projection smoke and joint gradient/update check |
| Source CAL/CHECK selection | Yes | Original source functions; formal real-cache selection not rerun |
| Frozen-feature inference and matched Native baseline | Yes | Synthetic packets and checkpoint round-trip |
| Binary and participation pooled metrics | Yes | Integer-count checks; no real benchmark rerun |
| Primary R0 protocol and reference values | Yes | Taken from locked local receipts; not new experimental results |
| Raw-image preprocessing and cache generation | No | Historical exporter has private asset-tree dependencies |
| Exact real-data source/target member lists | No | Still require a standalone export and review |
| SAM/DINOv2 and trained AdaDPR checkpoints | No | No model files in this preparation |
| Every auxiliary ablation/plot/bootstrap launcher | No | Not represented as a complete experiment archive |
| Chosen open-source license | No | Requires an author decision |

The code is a useful source-level release candidate, not yet a turnkey raw-image reproduction package. Do not claim that all reported tables can currently be reproduced using only this archive and public downloads.

Before presenting the repository as a complete reproduction resource, prepare and verify the real-data cache-generation path, publish or provide the exact member/parent manifests, supply the intended checkpoint access mechanism, and choose a license. Those additions must be audited separately; they are not implied by passing synthetic checks.

This is a source-only distribution. Dataset assets, cached features, model weights, private experiment records, and submission files are excluded.
