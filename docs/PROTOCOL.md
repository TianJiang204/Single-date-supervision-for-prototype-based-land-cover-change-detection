# Evaluation protocol

The primary run evaluates 3,357 windows: LEVIR-CD 128, LEVIR-CD+ 348, WHU-CD 744, Hi-UCD 1,544, and SECOND 593. These are the manuscript's local protocols; they are not asserted to be every dataset's canonical split. Exact real-data member lists are not in this initial source package.

WHU uses 256 by 256 crops and angle 125 degrees. The other four suites use angle 145 degrees. Hi-UCD windows derive from 386 parent pairs; ten all-invalid windows count toward the window total but contribute no scored pixels. SECOND uses the 593 pairs in the OpenDPR evaluation list.

## Ground truth

For building datasets, provide a boolean binary change map. For semantic datasets, provide both the benchmark's binary change map and a boolean participation map per runtime class. On Hi-UCD, annotation value C=0 is ignored and C=2 denotes change. On SECOND, pixels labeled at both endpoints are changed and double-white pixels are unchanged, including building-to-building changes as annotated. Verify the endpoint masks and label palette before conversion.

For a changed pixel, activate every evaluated class that appears at either endpoint. The same class appears once even if present at both endpoints. Unchanged pixels activate no participation channels. The participation metric does not measure temporal transition direction.

Truth `.npz` fields:

- `binary`: boolean `[H,W]` benchmark change truth;
- `valid`: boolean `[H,W]` scoring mask;
- `participation`: optional boolean `[C,H,W]`;
- `codes`: integer `[C]`, mandatory alongside participation, matching prediction channel order.

Example evaluation manifest (paths relative to the JSON):

```json
[
  {"id":"window_0001", "prediction":"pred/window_0001.npz", "truth":"truth/window_0001.npz"}
]
```

## Aggregation

The evaluator sums integer TP, FP, FN, TN over all valid pixels and then computes `2TP / (2TP + FP + FN)`; a zero denominator returns zero, consistently with the source implementation. Semantic macro F1 is the unweighted mean of the evaluated classes' pooled F1 values. Do not average per-window F1.

The four R0 lineages cross two projection seeds and two query seeds, sharing the comparator pretraining. Evaluate each lineage separately and then average their F1 values. They are not four independent end-to-end random repetitions. R1 and R2 are separate retraining runs reported in the manuscript; this source package provides the R0 configuration, not all historical run launchers.

Paired confidence intervals in the paper use 2,000 resamples. The main R0 table uses window resampling; additional Hi-UCD analyses and parameter-matched controls group windows by parent pair. These intervals do not represent unseen-geography uncertainty. Bootstrap scripts and original per-window result records are not included in the initial portable evaluator.

`results/paper_primary.json` is a reference transcription from the locked R0 numerical receipt. The scores have not been recomputed from real predictions in this local release validation.
