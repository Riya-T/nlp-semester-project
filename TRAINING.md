# Training and evaluation protocol

> This documents the completed November 2026 pilot. Its Qwen training path has a
> confirmed loss-normalization bug. The original training code is retained to
> match the archived source hashes; it has not been corrected or rerun. Read the
> [known issue](reports/pilot_20261111.md#known-qwen-training-issue) before
> launching further Qwen experiments.

## Data and split

Training uses the existing **clean iSarcasmEval training CSV**, not CSC and not
the synthetically corrupted variants. Here, clean means no added synthetic
noise; naturally occurring spelling mistakes may remain.

The original training file has 3,468 rows. Duplicate detection uses casefolding
and collapsed whitespace **only for matching**, preserving the actual model
input text. Remove one empty row, one row overlapping the test text, 12 rows in
conflicting-label duplicate groups, and four extra same-label duplicates. The
remaining 3,450 rows are split by label with seed 42:

| Split | Non-sarcastic | Sarcastic | Total | Purpose |
| --- | ---: | ---: | ---: | --- |
| Training | 2,070 | 690 | 2,760 | Update model parameters |
| Validation | 518 | 172 | 690 | Select checkpoint using clean macro-F1 |
| Test | 1,200 | 200 | 1,400 | Evaluate selected checkpoint |

Test rows and labels are unchanged. The test text is used only to exclude
training overlap, not to tune the model. Each run's `split_manifest.json` records
original row IDs, excluded IDs, and SHA-256 hashes of all 26 iSarcasmEval CSVs.

## Models and optimization

| Setting | BERTweet | Qwen3-1.7B | Qwen3-4B |
| --- | --- | --- | --- |
| Initial checkpoint | `surrey-nlp/bertweet-base-finetuned-SARC-combined-DS` | `Qwen/Qwen3-1.7B` | `Qwen/Qwen3-4B` |
| Adaptation | Full fine-tuning | LoRA + new binary head | LoRA + new binary head |
| Learning rate | 1e-5 | 1e-4 | 1e-4 |
| Per-device batch | 8 | 4 | 2 |
| Gradient accumulation | 4 | 8 | 16 |
| Effective full batch | 32 | 32 | 32 |
| GPU used | RTX 2080 Ti, 11 GB | RTX A5000, 24 GB | RTX A6000, 48 GB |

All runs use seed 42, three epochs, maximum length 128 tokens, AdamW, weight decay
0.01, a linear learning-rate schedule, and warmup ratio 0.1. The final batch of
an epoch may be smaller than 32. Tokenizers differ, so a common token limit does
not guarantee identical retained text. BERTweet tokenizer normalization is
disabled, matching the initial checkpoint. Qwen uses gradient checkpointing
and bfloat16; BERTweet uses float32 weights with float16 mixed precision on the
2080 Ti.

Qwen uses `AutoModelForSequenceClassification`, not prompted generation. LoRA
has rank 16, alpha 32, dropout 0.05, and targets `q_proj`, `k_proj`, `v_proj`,
`o_proj`, `gate_proj`, `up_proj`, and `down_proj`. The new `score` head is trained
and saved. Trainable parameters: 17,436,672 for 1.7B and 33,035,264 for 4B.

BERTweet already has sarcasm-specific training before this pilot. Consequently,
this comparison mixes prior task adaptation, model family, size, and optimization
method; it cannot isolate a causal effect of parameter count.

## Selection and evaluation

A separate two-update GPU smoke test runs before each full experiment. Full
training reloads the original pretrained checkpoint. Save and evaluate every
40 optimizer updates and at the final update (261). Select the checkpoint with
highest **clean validation macro-F1**. Test results do not select checkpoints or
thresholds. Binary predictions use argmax; the recorded threshold is 0.5.

For both validation and test, evaluate clean input and 12 existing noise
conditions: insertion, deletion, substitution, and transposition, each at 5%,
10%, and 20%. No correction is applied. These are paired examples with unchanged
labels, not 13 independent test datasets. Nominal noise rates are generator
settings, not measured fractions of sentences or characters changed.

Outputs include two-class macro-F1, accuracy, positive precision/recall/F1,
confusion matrices, changes from clean, prediction flips, and fractions of text
rows changed. Category recall is available on validation only: the supplied
test CSV does not contain sarcasm-category annotations.

Scavenger jobs request requeue and can resume from the latest checkpoint that
has weights, optimizer, scheduler, RNG state, and Trainer state. A completed
output directory exits without repeating work. Do not reuse historical output
directories after a code, data, or hyperparameter change; code changes are
recorded but are not automatically rejected by the current resume checks.

## Local checks

```bash
python3 -m unittest discover -s tests -v
python3 scripts/sarcasm_data.py --data-root . --output /tmp/cmsc723-split.json
python3 scripts/verify_saved_results.py
```

The first three commands need only Python 3.10+. The optional tiny CPU model
check requires the packages in `requirements-training.txt`:

```bash
python scripts/check_model_runtime.py
```

The model check verifies LoRA/head gradients and save/reload consistency. It
does **not** check accumulated-loss normalization and did not catch the Qwen
issue. The archived result validator checks saved predictions, not how they
were learned.

## Scavenger environment

The launcher reflects the original cluster layout. Set `CMSC723_ROOT` to a shared
project directory containing `repo/`, `runs/`, `logs/`, `cache/`, and optional
`deps/`. Keep weights and training checkpoints on shared storage. Temporary
compiler caches use node-local `/tmp`.

The historical launcher uses Python at
`/fs/nexus-scratch/jxu0818/venvs/opsd-cu121/bin/python`. For another environment,
edit `python_bin` in a copy of the launcher. Use `requirements-training.txt` as
the record of validated package versions; do not modify a shared environment
in place. `CMSC723_CUDA_HOME` defaults to `/opt/common/cuda/cuda-12.8.1` and must
contain `bin/nvcc`. An installed DeepSpeed integration was imported by Accelerate
and required this toolkit even though training used a single GPU without
DeepSpeed optimization. Initial jobs failed at startup until CUDA_HOME was set.

The launcher enables Hugging Face offline mode. Cache the exact checkpoints
before submission:

| Model | Snapshot revision |
| --- | --- |
| BERTweet | `0f4d23dd18a4bcf06e05d6af6e0ab85d9ce3cd36` |
| Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` |

Put the BERTweet snapshot's absolute path in
`$CMSC723_ROOT/bertweet_snapshot.txt`. Export `CMSC723_QWEN17` and
`CMSC723_QWEN4` as the corresponding snapshot directories. The original model
paths and submission arguments are preserved in the result archive.

Example BERTweet submission after configuring the shared environment:

```bash
export CMSC723_ROOT=/absolute/path/to/project
mkdir -p "$CMSC723_ROOT/logs"
sbatch --job-name=c723-bertweet --gres=gpu:rtx2080ti:1 \
  --chdir="$CMSC723_ROOT/repo" \
  --output="$CMSC723_ROOT/logs/%x-%j.out" \
  --error="$CMSC723_ROOT/logs/%x-%j.err" --open-mode=append \
  "$CMSC723_ROOT/repo/scripts/run_scavenger.sbatch" bertweet
```

Historical Qwen runs used model arguments `qwen17` / `qwen4` and GPU requests
`gpu:rtxa5000:1` / `gpu:rtxa6000:1`. Correct their loss normalization and validate
it before submitting new runs. Give corrected runs new output directories and
record the new implementation/version; do not resume the archived checkpoints.

## Proposal work still outstanding

- Correct Qwen normalization and repeat training/evaluation.
- Run multiple seeds and report uncertainty before ranking configurations.
- Add SymSpellPy and Qwen correction, including clean-input correction controls.
- Add CSC after selecting intended versus perceived sarcasm, aggregating
  repeated annotations, and checking response/context overlap across splits.
- Add an unadapted BERTweet baseline and investigate training with noisy input.
