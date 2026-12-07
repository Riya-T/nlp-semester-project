# Sarcasm detection under synthetic typos

CMSC723 project studying how misspellings affect sarcasm detection, and whether
spelling correction can recover performance.

The first pilot trained **BERTweet, Qwen3-1.7B, and Qwen3-4B on clean iSarcasmEval**,
then evaluated the same held-out examples with insertion, deletion, substitution,
and transposition noise at nominal 5%, 10%, and 20%. All three Scavenger jobs
completed on November 11–12, 2026.

> **Qwen results are provisional.** An audit confirmed a gradient-accumulation
> loss-normalization issue in the Transformers 4.57.1 Qwen classification path.
> The archived scripts and results preserve the original runs. The issue has
> **not been fixed or rerun** in this repository update. See the
> [experiment report](reports/pilot_20261111.md#known-qwen-training-issue)
> before reusing the training setup or making model comparisons.

## Clean test results

All models used the same 1,400 test examples: 1,200 non-sarcastic and 200 sarcastic.
Scores below are on a 0–1 scale; precision, recall, and F1 refer to sarcasm.

| Model | Macro-F1 | Accuracy | Precision | Recall | Sarcasm F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline: always non-sarcastic | 0.4615 | 0.8571 | 0.0000 | 0.0000 | 0.0000 |
| BERTweet, full fine-tuning | 0.6757 | 0.7921 | 0.3740 | 0.6750 | 0.4813 |
| Qwen3-1.7B, LoRA **(provisional)** | 0.6035 | 0.7721 | 0.2927 | 0.4200 | 0.3450 |
| Qwen3-4B, LoRA **(provisional)** | 0.6922 | 0.8100 | 0.4012 | 0.6700 | 0.5019 |

The majority baseline gets high accuracy by missing every sarcastic example.
Macro-F1 gives equal weight to the F1 of each class, making it more informative
for this imbalanced test set. The Qwen training issue, different adaptation
methods, and single training seed prevent a firm conclusion about model size.

## What is included

- [Training protocol and cluster instructions](TRAINING.md).
- [Full experiment report](reports/pilot_20261111.md): split construction,
  training versus testing, all noise conditions, interpretation, and limitations.
- [Archived results](results/pilot_20261111/README.md): 78 prediction CSVs,
  per-condition metrics, split manifests, training histories, and run metadata.
- [Training pipeline](scripts/train_sarcasm.py),
  [data preparation and metrics](scripts/sarcasm_data.py), and
  [Scavenger launcher](scripts/run_scavenger.sbatch).
- [Saved-result validator](scripts/verify_saved_results.py) and
  [data tests](tests/test_sarcasm_data.py).
- Existing clean and noisy CSVs in `train/` and `test/`, plus the original
  `corrupt_datasets.py` generator. The pilot used the existing CSVs unchanged.

Model weights, optimizer checkpoints, environment dependencies, and caches remain
on cluster storage and are excluded from Git. Archived absolute paths record the
original cluster environment; they are not portable download locations.

## Check the results without a GPU

From the repository root, using Python 3.10 or later:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/verify_saved_results.py
```

The validator uses only Python's standard library. It checks artifact hashes,
recreates the data split, verifies paired row IDs and labels, and recomputes
metrics from every archived prediction CSV. It does not rerun model inference.

## Remaining proposal work

Correct and rerun Qwen training before final comparisons. Further experiments
include SymSpellPy and Qwen spelling correction, CSC intensity/context analysis,
multiple training seeds, and an unadapted BERTweet baseline. These experiments
are **not included** in the reported pilot results.
