# AdaDPR

Reference implementation for **Single-date supervision for prototype-based land-cover change detection**.

AdaDPR adapts a regional comparator and separate event/label prototype queries using single-date supervision, with frozen region proposals, frozen visual features, and runtime visual prototypes. The task modules contain **295,398 parameters in 20 tensors**.

## Scope of this source package

This is a **cached-feature implementation of the primary method**, including the regional model, independent comparator/query pretraining, shared-projection fitting, joint refinement, source-only checkpoint selection, frozen-feature inference, a matched local training-free baseline, and pooled pixel metrics. The core functions are extracted from the manuscript implementation without changing their mathematical bodies. Provenance and extraction hashes are recorded in `provenance/source_manifest.json`.

The portable cache orchestration has a new execution identity. It does not claim byte-identical historical checkpoints or a completed clean reproduction of the reported benchmark scores. The release checks use synthetic tensors and synthetic cache fixtures only. `results/paper_primary.json` contains the previously reported primary-run reference values, not results produced by these tests.

**Not included:** datasets, prepared feature caches, visual supports, pretrained backbone weights, trained task checkpoints, or the complete set of auxiliary experiment/figure scripts. The raw-image-to-cache pipeline and the exact real-data cache manifests are not included in this source-only package. A reader therefore needs separately prepared inputs to execute full training or reproduce the paper table. The original research exporter depends on historical experiment indexes and is not presented as a portable dataset-preparation script.

This repository does not contain or download experimental imagery. Do not use random or synthetic checkpoints as trained manuscript models.

## Installation

Use a separate Python environment. The package requires Python 3.10+; the original experiment interpreter used Python 3.9.23. Install a PyTorch build suitable for your platform, then:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The reference numerical environment is listed in `requirements-paper.txt`. The frozen SAM/DINOv2 front end additionally uses the upstream dependencies; it is outside the cached-feature runtime. Do not replace an existing working environment just to run these commands.

## Inference

Prepare a packet as specified in [docs/INPUTS.md](docs/INPUTS.md), and supply a compatible trained checkpoint:

```bash
python -m adadpr.inference --input data/window.npz --checkpoint checkpoints/model.pt --output runs/window_prediction.npz
```

The CLI supports the original checkpoint dictionary containing `student`, or a plain model state dictionary. It loads tensors with `weights_only=True` and checks all model keys strictly.

For the matched local training-free cosine/prototype baseline:

```bash
python -m adadpr.inference --input data/window.npz --baseline --output runs/window_native.npz
```

This baseline uses the same supplied features, proposals, class prototypes, and angle. It is not a claim that our local protocol matches every setting or result of the original OpenDPR publication.

## Training

The source cache must contain the documented fitting/calibration/check data, pretraining packets, support pool, query episode schedules, and two JSON manifests. See [docs/TRAINING_CACHE.md](docs/TRAINING_CACHE.md). First validate it:

```bash
python -m adadpr.train data/training_cache validate
```

Then run the following phases **sequentially** for a new prepared cache directory. The trainer writes outputs into that directory and resumes checkpoints only when their data/code fingerprints agree:

```bash
python -m adadpr.train data/training_cache footprint
python -m adadpr.train data/training_cache common
python -m adadpr.train data/training_cache query_110201
python -m adadpr.train data/training_cache query_110202
python -m adadpr.train data/training_cache fit --view 120201_110201
python -m adadpr.train data/training_cache fit --view 120201_110202
python -m adadpr.train data/training_cache fit --view 120202_110201
python -m adadpr.train data/training_cache fit --view 120202_110202
python -m adadpr.train data/training_cache select
```

Main training operates on CPU after frozen-feature extraction. `--smoke` performs one update for the selected warm or projection phase and is not a formal experiment. Joint refinement considers steps 32 and 96; the calibration rule chooses the actual step for that run. Step 32 belongs to the primary reported run and must not be forced for every new run.

Do not launch simultaneous writers into the same training directory. The portable orchestrator does not reproduce the internal worker scheduler or its file locks.

## Evaluation

Prepare binary change truth and, for semantic datasets, class-participation truth using the dataset-specific protocol in [docs/PROTOCOL.md](docs/PROTOCOL.md). The evaluator never guesses labels from RGB colors or substitutes endpoint segmentation accuracy for change-participation accuracy.

Create a JSON manifest of windows with `id`, `prediction`, and `truth` paths relative to the manifest, then run:

```bash
python -m adadpr.evaluate data/evaluation_manifest.json --output runs/evaluation.json
```

Counts are pooled over valid pixels before computing F1. Evaluate each trained model separately; the paper averages model F1 values across the four crossed lineages, rather than voting predictions or pooling different models' predictions together. The portable evaluator does not yet calculate the paper's paired bootstrap confidence intervals.

## Provenance and third-party assets

The source-derived modules implement the authors' task adaptation. SAM, DINOv2, SCL, and OpenDPR must be cited where used. No upstream source, raw data, or pretrained weights are redistributed by this package. See [THIRD_PARTY.md](THIRD_PARTY.md) and [docs/RELEASE_STATUS.md](docs/RELEASE_STATUS.md).

An open-source license has not yet been selected. Public visibility alone is not a permissive license grant. See [NOTICE.md](NOTICE.md). Bibliographic metadata is in `CITATION.cff`.
