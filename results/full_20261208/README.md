# Complete experiment archive — December 2026

This archive contains the **corrected and completed** experiment matrix:
27 trained configurations (three models × three training seeds × three
dataset/context settings), plus three unadapted BERTweet controls. Each has
78 evaluation conditions, for **2,340 prediction CSVs and 5,039,580 prediction
rows**. Inputs and labels are paired across conditions; rows are not independent
observations across conditions or seeds.

Read the [result report](../../reports/full_20261208.md) and
[full protocol](../../EXPERIMENTS.md). The separate November pilot retains
the original, flawed Qwen runs for provenance; it is superseded for comparisons.

## Readable results

- `analysis/summary_by_condition.csv`: mean and sample SD across training seeds,
  separately for every dataset, model, context setting, noise condition, and
  correction method.
- `analysis/summary_by_rate.csv`: average the four typo operations within each
  seed, then report mean/SD across seeds. Original input is the 0% control.
- `analysis/all_conditions.csv`: all metrics before averaging across seeds.
- `analysis/paired_bootstrap.csv`: exploratory paired cluster-bootstrap contrasts
  for correction, model size, and context. See `bootstrap_protocol.json` for
  resampling units and limits.
- `analysis/intensity_by_seed.csv`: CSC metrics for each intended-sarcasm rating.
- `analysis/category_validation_by_seed.csv`: iSarcasmEval category diagnostics;
  category labels are unavailable for the supplied test set.
- `analysis/perceived_label_metrics_by_seed.csv`: secondary CSC evaluation
  against evaluator-mean ratings using the same intention-trained checkpoints.
- `analysis/correction_flip_counts.csv`, `classification_error_examples.csv`,
  `correction_audit.csv`, and `correction_examples.csv`: correction effects and
  reproducibly selected examples, including detrimental corrections.
- `analysis/token_lengths.csv`, `loss_regression.json`, and `verification.json`:
  input truncation, the Qwen training fix's regression check, and artifact audit.
- `analysis/robustness_by_rate.png` / `.svg`: shareable result figure.

All scores use label 0 = non-sarcastic, 1 = sarcastic. Macro-F1 is the unweighted
mean of the two class-specific F1 scores. Standard deviations describe three
training seeds; a fixed unadapted baseline has one evaluation, not three
independent training repetitions.

## Reproducibility artifacts

`data/` contains the source hashes and exact split manifests. Original/noisy
CSVs are already in the repository's `train/` and `test/` directories. CSC
grouping and context-disjoint splits can be rebuilt by `scripts/full_data.py`.

`corrections/` contains the exact prompt, generation/dictionary settings,
completion records, and gzip-compressed correction caches for all 61,934 unique
input texts. Both correctors feed all three classifiers and all training seeds.
The Qwen corrector is the general pretrained 4B language model, not a trained
binary classifier.

Each `runs/<configuration>/` directory contains its configuration, environment,
training/selection record, final Trainer history (for trained runs), all condition
metrics, and `predictions.tar.gz`. Each tar file contains 78 CSVs whose filenames
identify split, input condition, and correction method. Probabilities are model
scores; calibration was not evaluated.

The archive preserves original cluster paths in metadata. These paths are
historical provenance, not portable dependencies or download locations. Model
weights and optimizer/RNG checkpoint binaries remain on cluster storage and
are excluded from Git. This archive reproduces evaluation calculations without
model downloads; fresh inference requires the saved weights.

`artifact_manifest.json` hashes every archived artifact except itself and this
README. Compressed files use deterministic gzip timestamps. Verify everything
from the repository root with Python 3.10 or later:

```bash
python3 scripts/verify_full_archive.py
```

The verifier needs only the standard library. It checks hashes and original
experiment source files, regenerates both data splits, restores the compressed
predictions into a temporary directory, checks all paired row IDs/labels,
recomputes metrics, and compares the published summary tables. It does not
rerun GPU inference, the spelling models, or bootstrap sampling.
