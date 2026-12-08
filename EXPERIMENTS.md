# Complete experiment protocol

The December 2026 experiment completes the iSarcasmEval correction study and the
CSC intensity/context study. The original November pilot remains archived
separately; its Qwen results used an incorrect training-loss normalization.

## Matrix

- Models: the Surrey sarcasm BERTweet checkpoint, Qwen3-1.7B, Qwen3-4B.
- Training seeds: 42, 43, 44, with one fixed data split (split seed 42).
- Settings: iSarcasmEval text; CSC response only; CSC response plus context.
- Training: clean input only, three epochs, effective batch size 32.
- Evaluation: original text and insertion/deletion/substitution/transposition
  at nominal 5%, 10%, and 20%, each with no correction, SymSpell, or Qwen correction.
- Controls: correct original text too; evaluate the original BERTweet sarcasm
  checkpoint without further training; report a training-majority baseline.

There are 27 trained configurations and three unadapted BERTweet controls.
Each has 78 evaluation conditions: two splits × 13 input conditions × three
correction methods. Test is never used for checkpoint or threshold selection.

## Qwen training fix

`scripts/classification_loss.py` computes summed cross-entropy divided by the
actual number of examples in Trainer's accumulation window. The loss is passed
through `compute_loss_func`, and `model_accepts_loss_kwargs` is set false to
avoid forwarding an unsupported normalization argument into Qwen's classification
forward method. This also handles incomplete final accumulation windows.

`scripts/check_accumulation.py` compares actual Qwen/PEFT Trainer gradients with
a full-batch reference for 8×4, 7×4+1, 16×2, and 2+1 microbatch layouts. The
completed check found maximum absolute differences below 8e-8. B300 training
uses a full microbatch of 32 and accumulation 1; the corrected loss is still
used explicitly. The old scripts remain unchanged for historical provenance.

The new experiment also changes hardware and mixed precision, and uses a larger
microbatch than the historical pilot. Differences between November and December
scores must not be attributed solely to the loss fix.

## Data

iSarcasmEval retains the pilot's leakage-checked split: 2,760 training, 690
validation, and 1,400 test examples. Original training exclusions and all source
hashes are recorded in the manifest. Clean means no added synthetic noise;
original social-media text can already contain misspellings.

CSC annotations are grouped by `(global_context_name, global_speaker)`, after
checking that response text, context text, and speaker rating are identical
within the group. There are 1,920 original training response groups and 5,116
test groups. The primary label is **intended sarcasm**, using the speaker's
1–6 rating: 1–3 non-sarcastic, 4–6 sarcastic. This midpoint threshold is fixed
before model training or test evaluation. The evaluator-rating mean is retained
for a secondary descriptive evaluation, with midpoint threshold 3.5; it does not
select checkpoints.

Six normalized training contexts also occur in test. Remove all training
responses under those contexts, then hold out five of the remaining 26 contexts
for validation using seed 42. The final split is:

| Split | Responses | Non-sarcastic | Sarcastic | Distinct normalized contexts |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,260 | 894 | 366 | 21 |
| Validation | 300 | 206 | 94 | 5 |
| Test | 5,116 | 3,537 | 1,579 | 45 |

This prevents normalized-context overlap across all three CSC splits. Multiple
responses within a test context remain correlated, so bootstrap analysis samples
whole contexts. Existing noisy CSVs contain different corruptions for repeated
annotation rows; select the first annotation row consistently for each response
group, for every noise condition. Do not count repeated annotations as separate
text examples or regenerate the existing noisy files.

Only the response receives noise or correction. Context remains unchanged.
Both CSC input formats begin `Response: ...`; the context condition appends
`\nContext: ...`. All classifiers use a maximum of 128 tokens, with right
truncation, preserving the response before the appended context. Long contexts
may be truncated. Tokenizers differ; equal limits do not imply equal retained
content.

## Optimization and model selection

BERTweet uses full fine-tuning, learning rate 1e-5, and tokenizer normalization
disabled. Qwen uses a new binary head and LoRA, learning rate 1e-4, rank 16,
alpha 32, dropout 0.05, attention and MLP projection targets, and a saved `score`
head. All runs use AdamW, weight decay 0.01, linear decay, warmup ratio 0.1,
three epochs, and bfloat16 mixed precision on B300. Qwen uses gradient
checkpointing. BERTweet has prior sarcasm-specific training; these configurations
do not isolate parameter count across model families.

The unadapted BERTweet control uses class 1 for sarcasm and class 0 for
non-sarcasm, matching the combined-dataset model described in Table 5 of the
[S3D paper](https://aclanthology.org/2022.nlpcss-1.22.pdf). Its checkpoint
configuration itself contains generic `LABEL_0`/`LABEL_1` names.

Evaluate and save every 40 optimizer updates and at the last step. Select the
checkpoint with greatest clean validation macro-F1. Predictions use the larger
of the two logits; no test threshold tuning is performed. Inference on identical
actual input strings is deduplicated and then mapped back to all original rows.

## Corrections

Corrections are independent of class labels and reused across all models, seeds,
and context conditions. The combined validation/test pool contains 61,934 unique
response/text strings. Training input is not corrected in this experiment.

SymSpellPy 6.9.0 uses its packaged English frequency dictionary, maximum edit
distance 2, top suggestion, and casing transfer. Lookup operates on single
alphabetic tokens with at least three letters. URLs, mentions, hashtags,
apostrophe-containing tokens, and all-uppercase tokens are preserved. Known
dictionary words remain unchanged. The exact dictionary hash is recorded.

Qwen correction uses the unadapted **Qwen3-4B language model**, not the fine-tuned
classification head. The prompt requests minimal spelling edits while preserving
meaning and sarcastic cues. Generation is greedy, with thinking disabled and a
JSON-schema output containing one text field. The exact prompt, model snapshot,
output limits, and generation settings are archived. The same fixed corrector
feeds both Qwen classifier sizes and BERTweet, avoiding a different corrector
for each classifier.

Prompt instructions do not guarantee semantic preservation. The saved correction
audit measures input changes and exact matches to original text, and provides
deterministically sampled examples for error analysis. Original text is a
reference, not an oracle of perfect spelling. Invalid/incomplete generations
fall back to their input and are individually recorded and counted.

## Metrics and uncertainty

Primary: two-class macro-F1. Also report accuracy, sarcastic-class precision,
recall/F1, confusion counts, prediction flips, and realized changed-text fractions.
For each correction, compare noisy performance with both uncorrected clean text
and clean text under that same correction. Correcting clean text is a required
control for unnecessary edits.

Report means and sample standard deviations across three training seeds. When
summarizing a nominal rate, first average its four error types within each seed,
then calculate the mean and SD across seeds. Error types are not independent
training repetitions.

Exploratory paired 95% bootstrap intervals use 2,000 draws and seed 20261208.
iSarcasmEval samples normalized clean-text groups, keeping duplicate rows
together. CSC samples normalized contexts, retaining all associated responses.
Compared systems, seeds, and input conditions share each bootstrap draw. These
intervals describe held-out sampling conditional on the fitted models and fixed
noise realization, not all possible training seeds; they are not adjusted for
multiple comparisons.

CSC intensity is evaluated at each speaker rating 1–6, with support, accuracy,
predicted-sarcastic fraction, and mean sarcasm probability. For ratings 4–6,
accuracy equals positive recall; ratings 1–3 are non-sarcastic under the chosen
binary definition. iSarcasmEval category recall is a validation diagnostic only:
the supplied test CSV lacks category labels, and validation also selects
checkpoints. It is not an independent held-out category benchmark.

## Running and resuming

The scripts use the historical project root layout (`repo/`, `deps/`, model
snapshot paths) and separate `full_20261208/` outputs. Model and Python paths in
the launcher are cluster-specific; adapt them for another machine. The training
environment is recorded by each run and uses the original pinned core packages.
Generation uses a separate environment with vLLM 0.18.1 and PyTorch 2.10.0.
CUDA 12.8 is sufficient for training; generation's FlashInfer kernels on B300
use CUDA 12.9. Library and compiler caches are explicitly configured.

```bash
python scripts/full_data.py --repo . --output "$PROJECT/full_20261208/data"
python scripts/check_accumulation.py
python scripts/full_worker.py --project "$PROJECT" --root "$PROJECT/full_20261208" --initialize-only
# Produce SymSpell cache using scripts/correct_texts.py --method symspell.
# Inside a two-GPU allocation, the launcher performs Qwen correction and runs
# two cooperating training/evaluation workers:
bash scripts/run_full_suite.sh "$PROJECT"
python scripts/analyze_full.py --root "$PROJECT/full_20261208"
python scripts/bootstrap_full.py --root "$PROJECT/full_20261208"
python scripts/plot_full.py --root "$PROJECT/full_20261208"
```

Completed tasks are skipped. Incomplete training resumes from complete optimizer
checkpoints; inference and corrections reuse saved inputs. Failed tasks leave
explicit failure records for investigation. A new run directory is required
when the training protocol, data, or training sources change. Do not silently
mix results from changed protocols.
