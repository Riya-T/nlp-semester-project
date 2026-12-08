# Sarcasm detection under synthetic typos

CMSC723 project evaluating sarcasm detection under insertion, deletion,
substitution, and transposition noise, with and without spelling correction.

**The December experiment is complete.** The Qwen training-loss bug is fixed,
both Qwen models were trained afresh, and the complete matrix includes:

- BERTweet, Qwen3-1.7B, and Qwen3-4B; three training seeds each.
- iSarcasmEval and CSC, including response-only and response-plus-context CSC.
- Original text and four error types at nominal 5%, 10%, and 20%.
- No correction, SymSpell, and a fixed Qwen3-4B spelling corrector, including
  correction of original input as a control.
- Majority baselines, unadapted BERTweet controls, CSC intensity analysis,
  validation category diagnostics, paired confidence intervals, and error analysis.

There are **27 trained configurations + 3 unadapted controls**, **2,340
evaluation prediction files**, and **5,039,580 prediction rows**. Every saved
prediction was checked against source IDs/labels and its metrics recomputed.
Experiments ran on the two B300 GPUs in allocation `8676061`.

## Main clean-test results

Macro-F1, mean ± sample SD over training seeds 42, 43, and 44. No correction is
applied in this table; all models train on original input only.

| Test setting | BERTweet | Qwen3-1.7B | Qwen3-4B |
| --- | ---: | ---: | ---: |
| iSarcasmEval | 0.6766 ± 0.0069 | 0.6017 ± 0.0305 | 0.6678 ± 0.0356 |
| CSC: response only | 0.5457 ± 0.0070 | 0.5857 ± 0.0193 | 0.6084 ± 0.0053 |
| CSC: response + context | 0.4096 ± 0.0004 | 0.4964 ± 0.0831 | 0.5478 ± 0.0589 |

Qwen3-4B scores above 1.7B in these clean-test means. BERTweet and Qwen3-4B are
close on iSarcasmEval; their paired clean-test difference interval includes zero.
Spelling correction has small, mixed effects, and adding context reduces the
clean CSC mean in this protocol. BERTweet with context almost always predicts
non-sarcastic, so its flat noise curve reflects majority-like behavior rather
than effective detection. See the report for supports, recall, and uncertainty.

![Robustness across nominal noise rates](results/full_20261208/analysis/robustness_by_rate.png)

## Results and reproducibility

- **[Full report](reports/full_20261208.md)** — training/testing logic, results,
  correction effects, context, intensity, categories, uncertainty, and limitations.
- **[Experiment protocol](EXPERIMENTS.md)** — split policies, hyperparameters,
  loss fix, correction prompts, cluster setup, and reproducible commands.
- **[Complete result archive](results/full_20261208/README.md)** — readable tables,
  compressed predictions/corrections, manifests, training histories, and audits.
- [Condition-level summary](results/full_20261208/analysis/summary_by_condition.csv)
  and [paired confidence intervals](results/full_20261208/analysis/paired_bootstrap.csv).
- [Corrected training/evaluation pipeline](scripts/train_full.py),
  [accumulation-aware loss](scripts/classification_loss.py), and
  [gradient regression check](scripts/check_accumulation.py).

Verify the published results without GPUs, model downloads, or third-party
Python packages, from the repository root using Python 3.10+:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/verify_full_archive.py
```

Weights, optimizer checkpoints, downloaded base models, and package caches stay
on cluster storage. The archive reproduces metric calculations; fresh inference
requires the saved model weights. Cluster paths in metadata record provenance.

## Interpretation limits

CSC labels use the speaker's intended-sarcasm rating (1–3 negative, 4–6 positive),
with context-disjoint splits. Perceived-sarcasm evaluation is a secondary
diagnostic. The supplied iSarcasmEval test CSV lacks category labels, so category
results use validation and are explicitly not an independent category test.
Three training seeds share one fixed split and one noise realization.

## Historical pilot

The [November report](reports/pilot_20261111.md),
[historical protocol](TRAINING.md), and
[pilot archive](results/pilot_20261111/README.md) retain the original results,
including the flawed Qwen runs, for provenance. They are superseded by the
corrected December experiment above. The original `train_sarcasm.py` and
`run_scavenger.sbatch` describe that historical pipeline; use the corrected
pipeline in `EXPERIMENTS.md` for new experiments.
