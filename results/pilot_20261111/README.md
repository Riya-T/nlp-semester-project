# Archived pilot results: November 11–12, 2026

> Historical archive: superseded by the [completed December experiment](../../reports/full_20261208.md).
> The Qwen training fix, fresh runs, correction methods, and CSC study are complete
> in that newer experiment. Statements below describe the original pilot only.

**These historical Qwen results remain provisional:** this November archive
preserves runs from before the gradient-accumulation normalization fix.
The fix and fresh training are complete; corrected results are in the
[December archive](../full_20261208/README.md) and
[final report](../../reports/full_20261208.md). The
[pilot report](../../reports/pilot_20261111.md) explains the original issue.

The three run directories are `bertweet_clean_seed42`, `qwen17_clean_seed42`, and
`qwen4_clean_seed42`. Each contains verbatim copies of the original lightweight
run artifacts:

- `run_config.json`, `environment.json`, `pretrained_config.json`: model,
  optimization, software, hardware, and original source hashes.
- `split_manifest.json`: source CSV hashes, split IDs, class counts, exclusions.
- `selection.json`, `training_metrics.json`: clean-validation checkpoint
  selection and training-loop statistics.
- `trainer_state_final.json` and `trainer_state_selected.json`: copies of the
  Trainer state at the final and selected checkpoints, including logged history.
- `results.json`, `summary.csv`, `metrics/`: metrics for clean and 12 noisy
  conditions on validation and test, plus majority-class baselines.
- `predictions/`: 26 CSVs with original row ID, true label, predicted label,
  sarcasm probability, and whether text differs from clean. Raw text is already
  available through the corresponding repository CSV and row ID.

`test_summary.csv` combines all 39 model/condition test rows and explicitly
labels provisional Qwen results. It is derived from the run-level JSON files.
`jobs.json` preserves submission metadata. `artifact_manifest.json` records
SHA-256 hashes of copied artifacts and the derived test table, alongside run
status. The manifest does not hash itself or this explanatory README.

Prediction columns:

| Column | Meaning |
| --- | --- |
| `id` | `isarc_train_<row>` for validation or `isarc_test_<row>` for test |
| `row_id` | Zero-based data-row position in the original CSV, excluding header |
| `label` | 0 = non-sarcastic, 1 = sarcastic |
| `prediction` | Argmax binary prediction from the selected checkpoint |
| `p_sarcastic` | Softmax probability assigned to class 1 |
| `changed` | Whether the condition's input text differs from the original |

Probabilities are model scores; calibration was not evaluated. All models share
the same split and paired condition rows. Absolute paths in original metadata
are historical cluster paths, not portable dependencies or download links.

The archive excludes model weights, optimizer/RNG checkpoint binaries, downloaded
base models, caches, and environment packages. These remain on cluster storage;
the archive can reproduce metric calculations but cannot rerun inference alone.

From the repository root:

```bash
python3 scripts/verify_saved_results.py
```
