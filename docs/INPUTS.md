# Frozen-feature inference packets

An input `.npz` is loaded with `allow_pickle=False`. Use numeric arrays only. Here `N` is the retained proposal count, `K` is the total prototype count, and `C` is the runtime vocabulary size.

| Field | Shape | Meaning |
| --- | --- | --- |
| `x` | `[2,N,768]`, float32 | DINOv2 image-view features, pooled over each aligned proposal on the full image canvas |
| `q` | `[2,N,768]`, float32 | DINOv2 query-view features, pooled over feature/mask views resized to 448 by 448 |
| `area` | `[N]` | Proposal pixel counts at evaluation resolution |
| `origin` | `[N]`, integer | Proposal source date, 0 or 1 |
| `bank` | `[K,768]`, float32 | Runtime visual prototype vectors |
| `labels` | `[K]`, integer | Prototype class IDs |
| `codes` | `[C]`, integer | Distinct runtime class IDs, in output-channel order; every class needs prototypes |
| `angle` | scalar | Fixed threshold angle in degrees |
| `building` | scalar boolean | Building-only protocol; uses codes `[0,1]`, building ID 1 |
| `masks` | optional `[N,H,W]`, boolean | Unpacked aligned proposal masks; required for pixel-map rendering |

Features must be finite and nonzero. The wrapper normalizes query and prototype vectors. The original comparison normalizes `x` internally. Empty proposal sets are supported.

The output contains `gate`, `keep`, `classes` (two participating class IDs per proposal), and `codes`. If masks were supplied, it additionally contains the union `binary` map and per-class `participation` maps. Building mode returns an empty participation channel array; evaluate its binary map. On multiclass data, overlapping accepted regions may activate more than two participation channels at a pixel. This is not an ordered transition map.

The 1,024-pixel specialist threshold is measured on the evaluation canvas, not in square metres. Do not silently resize masks or reuse the area value from another resolution.

## Frozen front end

The manuscript uses SAM ViT-H and DINOv2 ViT-B/14. The source protocol is: SAM point grid 32 by 32 (8 by 8 on WHU-CD), batch size 64 points, predicted-IoU threshold 0.5, stability threshold/offset 0.95/0.9, box NMS 0.7, image-area limit 0.8, and cross-date box NMS 0.7. DINOv2 excludes the class token and uses ImageNet RGB normalization without processor resizing or centre cropping. Feature interpolation is bilinear with aligned corners; query masks use nearest-neighbour resizing to 448 by 448. RGB images are not resized merely to create the query view.

These settings document the input contract. This source release does not implement or verify a new raw-image extractor. Feature extraction, proposal filtering, prototype clustering and dataset preprocessing must be prepared and checked separately before claiming a matched reproduction. The WHU prototype recipe uses five prototypes per class, k-means++/Lloyd, one initialization, seed 42.
