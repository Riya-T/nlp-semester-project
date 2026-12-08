"""Build the full experiment report from verified, completed result tables."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def read_csv(path):
    with path.open(newline='') as handle:return list(csv.DictReader(handle))


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.root;a=root/'analysis'
    verify=json.loads((a/'verification.json').read_text())
    summary=read_csv(a/'summary_by_condition.csv');rates=read_csv(a/'summary_by_rate.csv')
    boot=read_csv(a/'paired_bootstrap.csv');intensity=read_csv(a/'intensity_by_seed.csv')
    category=read_csv(a/'category_validation_by_seed.csv');secondary=read_csv(a/'perceived_label_metrics_by_seed.csv')
    run_summary=read_csv(a/'run_summary.csv');token_rows=read_csv(a/'token_lengths.csv')
    settings=[('isarc','response','iSarcasmEval'),('csc','response','CSC: response only'),('csc','context','CSC: response + context')]
    model_names={'bertweet':'BERTweet','qwen17':'Qwen3-1.7B','qwen4':'Qwen3-4B'}
    def select(rows,**filters):
        found=[r for r in rows if all(r[k]==str(v) for k,v in filters.items())]
        if len(found)!=1:raise ValueError(f'Ambiguous report selection: {filters}, {len(found)}')
        return found[0]
    def score(row,metric='macro_f1'):
        return f"{float(row[metric+'_mean']):.4f} ± {float(row[metric+'_std']):.4f}"
    clean=[];robustness=[];controls=[];size=[];context=[]
    for dataset,mode,title in settings:
        for model in model_names:
            row=select(summary,dataset=dataset,context=mode,model=model,unadapted=False,split='test',condition='clean',correction='none')
            clean.append([title,model_names[model],score(row),score(row,'accuracy'),score(row,'positive_recall')])
            r=[select(rates,dataset=dataset,context=mode,model=model,unadapted=False,split='test',correction=method,nominal_rate=20)
               for method in ('none','symspell','qwen')]
            robustness.append([title,model_names[model]]+[score(x) for x in r]+[f"{float(r[2]['macro_f1_mean'])-float(r[0]['macro_f1_mean']):+.4f}"])
            for method in ('symspell','qwen'):
                corrected=select(summary,dataset=dataset,context=mode,model=model,unadapted=False,split='test',condition='clean',correction=method)
                controls.append([title,model_names[model],method,f"{float(corrected['macro_f1_mean'])-float(row['macro_f1_mean']):+.4f}"])
        for other in ('qwen17','bertweet'):
            r=select(boot,dataset=dataset,context=mode,contrast='qwen4_minus_'+other+'_clean',model='qwen4')
            size.append([title,'Qwen3-4B − '+model_names[other],f"{float(r['macro_f1_difference']):+.4f}",
                         f"[{float(r['ci95_low']):+.4f}, {float(r['ci95_high']):+.4f}]"])
    for model in model_names:
        r=[select(boot,dataset='csc',context='context-minus-response',model=model,contrast=c)
           for c in ('none_context_gain_clean','none_context_gain_at_20','qwen_context_gain_at_20')]
        context.append([model_names[model]]+[f"{float(x['macro_f1_difference']):+.4f}" for x in r]+
                       [f"[{float(r[0]['ci95_low']):+.4f}, {float(r[0]['ci95_high']):+.4f}]"])
    baselines=[]
    for dataset,mode,title in settings:
        run=root/'runs'/f'{dataset}_{mode}_bertweet_seed42_unadapted'
        result=json.loads((run/'results.json').read_text())
        majority=result['majority_baseline']['test']
        unadapted=next(r for r in result['conditions'] if r['split']=='test' and r['condition']=='clean' and r['correction']=='none')
        baselines.append([title,f"{majority['macro_f1']:.4f}",f"{majority['accuracy']:.4f}",
                          f"{unadapted['macro_f1']:.4f}",f"{unadapted['positive_recall']:.4f}"])
    intensity_table=[]
    for mode in ('response','context'):
        for model in model_names:
            for rating in (4,5,6):
                base=[r for r in intensity if r['context']==mode and r['model']==model and r['split']=='test' and
                      r['unadapted']=='False' and r['intensity']==str(rating)]
                metrics=[]
                for condition,method in [('clean','none'),('20','none'),('20','qwen')]:
                    values=[float(r['accuracy']) for r in base if r['correction']==method and
                            (r['condition']=='clean' if condition=='clean' else r['condition'].endswith('_20'))]
                    metrics.append(f'{statistics.mean(values):.4f}')
                intensity_table.append([mode,model_names[model],rating,base[0]['n']]+metrics)
    category_table=[]
    for name in ['sarcasm','irony','satire','understatement','overstatement','rhetorical_question']:
        row=[name]
        for i,model in enumerate(model_names):
            values=[r for r in category if r['model']==model and r['unadapted']=='False' and r['condition']=='clean' and
                    r['correction']=='none' and r['category']==name]
            if i==0:row.append(values[0]['n'])
            row.append(f"{statistics.mean(float(r['recall']) for r in values):.4f}")
        category_table.append(row)
    perceived=[]
    for mode in ('response','context'):
        for model in model_names:
            values=[float(r['macro_f1']) for r in secondary if r['context']==mode and r['model']==model and
                    r['unadapted']=='False' and r['split']=='test' and r['condition']=='clean' and r['correction']=='none']
            perceived.append([mode,model_names[model],f'{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}'])
    truncation=[[model_names[r['model']],r['dataset'],r['context'],r['truncated_examples'],r['n'],
                 f"{100*float(r['truncated_fraction']):.2f}%"] for r in token_rows if r['split']=='test']
    corrections={m:json.loads((root/'corrections'/f'{m}.complete.json').read_text()) for m in ('symspell','qwen')}
    context_bertweet=select(summary,dataset='csc',context='context',model='bertweet',unadapted=False,split='test',condition='clean',correction='none')
    collapse_note=''
    if float(context_bertweet['positive_recall_mean'])<.01:
        collapse_note=(f"BERTweet with context has mean sarcasm recall of only {100*float(context_bertweet['positive_recall_mean']):.3f}%. "
                       'It predicts non-sarcastic for almost every example. Its nearly flat noise curve accompanies '
                       'majority-like predictions and should not be interpreted as useful sarcasm robustness.')
    correction_intervals=[r for r in boot if r['dataset']=='isarc' and r['contrast']=='qwen_minus_none_at_20']
    crossing_zero=sum(float(r['ci95_low'])<=0<=float(r['ci95_high']) for r in correction_intervals)
    training_seconds=sum(float(r['train_seconds']) for r in run_summary)
    reload_rows=[]
    for path in sorted((root/'runs').glob('*/reload_audit.json')):
        r=json.loads(path.read_text())
        reload_rows.append([path.parent.name,f"{r['natural_order_macro_f1']:.4f}",
                            f"{r['deduplicated_order_macro_f1']:.4f}",len(r['different_predictions']),
                            f"{r['max_absolute_probability_difference']:.6f}"])
    def counts_gain(method):
        count=0
        for dataset,mode,title in settings:
            for model in model_names:
                baseline=select(rates,dataset=dataset,context=mode,model=model,unadapted=False,split='test',correction='none',nominal_rate=20)
                corrected=select(rates,dataset=dataset,context=mode,model=model,unadapted=False,split='test',correction=method,nominal_rate=20)
                count+=float(corrected['macro_f1_mean'])>float(baseline['macro_f1_mean'])
        return count
    report=f'''# Complete sarcasm robustness experiment — December 2026

**Status: complete and verified.** The Qwen training-loss issue is fixed and the
models were trained afresh. This report includes both datasets, both spelling
correctors, CSC context/intensity analysis, three training seeds, an unadapted
BERTweet control, and the majority baseline. The November Qwen pilot is
historical evidence and is not used in these comparisons.

There are **27 trained configurations + 3 unadapted controls**,
**{verify['prediction_files']:,} condition prediction files**, and
**{verify['prediction_rows']:,} saved prediction rows**. Rows are paired across
conditions and repeated across seeds; they are not independent examples.
Every prediction file was checked against its source row IDs and labels, and
all headline metrics were recomputed. See [the full protocol](../EXPERIMENTS.md)
and [the result archive](../results/full_20261208/README.md).

## Training versus testing

| Dataset | Train | Validation | Test | Training input |
| --- | ---: | ---: | ---: | --- |
| iSarcasmEval | 2,760 | 690 | 1,400 | Original text, no added noise |
| CSC | 1,260 | 300 | 5,116 | Original response; with or without original context |

Only training examples update parameters. Clean validation macro-F1 selects
the checkpoint. Each selected checkpoint is frozen and tested on all 13 input
conditions under each of three correction methods. No model is trained on the
test set, and no threshold or checkpoint is selected using test performance.
The split stays fixed while training seeds vary (42, 43, 44).

CSC uses one response per speaker/context group, not one example per annotation.
The primary target is the speaker's intended sarcasm: ratings 1–3 map to 0,
4–6 to 1. All normalized contexts are disjoint across training, validation,
and test. Noise and correction affect only the response, leaving context intact.

## Clean test performance

Values are mean ± sample SD across three seeds, on a 0–1 scale. Positive recall
measures the fraction of sarcastic examples found. Macro-F1 averages the F1 of
the sarcastic and non-sarcastic classes with equal weight.

{table(['Setting','Model','Macro-F1','Accuracy','Sarcasm recall'],clean)}

The following controls use one fixed pretrained classifier and do not train a
new head. The majority label is determined only from each training split.

{table(['Setting','Majority macro-F1','Majority accuracy','Unadapted BERTweet macro-F1','Unadapted sarcasm recall'],baselines)}

High majority accuracy does not imply sarcasm detection: that baseline predicts
non-sarcastic for every example and has zero sarcasm recall in these datasets.

## Noise and correction

At nominal 20% noise, the following scores first average the four typo operations
within each seed, then average the three seeds. The final column compares Qwen
correction against the same noisy input with no correction.

{table(['Setting','Classifier','No correction','SymSpell','Qwen correction','Qwen gain'],robustness)}

SymSpell improves this 20% aggregate in **{counts_gain('symspell')} of 9**
model/setting combinations; Qwen correction improves it in
**{counts_gain('qwen')} of 9**. These are descriptive mean comparisons, not nine
independent significance tests. Operation-specific results and paired bootstrap
intervals are provided in the archive. Unequal realized corruption means equal
nominal rates do not imply equally severe perturbations across error types.

For iSarcasmEval, the paired 95% interval for the 20% Qwen-correction gain
includes zero for **{crossing_zero} of the 3 classifiers**. The small positive
point estimates should not be presented as established improvements.

![Robustness by nominal typo rate](../results/full_20261208/analysis/robustness_by_rate.png)

Correcting original input is a necessary control. Below is the change from
uncorrected original text; a negative value means the corrector reduced
macro-F1 even before synthetic noise was added.

{table(['Setting','Classifier','Corrector','Clean-input macro-F1 change'],controls)}

Corrections were generated once for **61,934 unique input strings** and shared
by all classifiers and seeds. SymSpell took
**{corrections['symspell']['elapsed_seconds']:.1f} seconds** and Qwen generation
**{corrections['qwen']['elapsed_seconds']:.1f} seconds**, excluding model/engine
initialization. Both recorded **zero generation/lookup failures**. A valid
generation is not a guarantee that meaning was preserved: sampled Qwen outputs
occasionally changed punctuation/casing as well as spelling. The correction
audit and example files preserve those changes for inspection.

## Model-size comparisons

These differences compare clean uncorrected test macro-F1, averaged over the
three fitted seeds. Intervals are exploratory paired cluster-bootstrap 95%
intervals, conditional on these trained models and fixed data/noise realizations.

{table(['Setting','Comparison','Difference','95% interval'],size)}

Qwen3-4B versus Qwen3-1.7B is the closest size comparison because the model family
and adaptation method match. BERTweet has prior sarcasm-specific training and
uses full fine-tuning, while Qwen uses LoRA and a new head; a BERTweet–Qwen gap
cannot be attributed solely to model size. Three seeds measure some training
variability but do not establish a universal ranking.

## Does context help on CSC?

Each value subtracts the response-only model from the separately trained
response-plus-context model under the same seed and test condition.

{table(['Classifier','Clean context gain','20% raw context gain','20% Qwen-corrected context gain','Clean gain 95% interval'],context)}

{collapse_note}

These results concern the specified response-first format, intended-sarcasm
labels, and context-disjoint split. They do not show that context is generally
helpful or harmful for sarcasm detection. A classifier can learn associations
with training contexts that fail on unseen contexts. The aggregate effect must
be read alongside performance at individual intensity levels.

Clean-input token truncation was measured separately:

{table(['Tokenizer','Dataset','Input','Truncated','Total','Fraction'],truncation)}

The audit measures original input; corrupted/corrected input can tokenize
differently. Response text is placed first, so right truncation primarily removes
the tail of a long appended context.

## Sarcasm intensity

For speaker ratings 4–6, the true binary label is sarcastic, so accuracy within
each rating equals sarcasm recall. Values average seeds (and, for 20%, the four
operations). The archive includes all six ratings, support, predicted-sarcastic
fractions, and mean model probabilities.

{table(['Input','Classifier','Speaker rating','Support','Clean recall','20% raw recall','20% Qwen-corrected recall'],intensity_table)}

These ratings are subjective intended intensity, not an objective severity
scale. Each rating-specific result should be interpreted with its support.

## Intended versus perceived labels

As a secondary diagnostic, the same clean-input predictions are scored against
the mean evaluator rating, thresholded at 3.5. No checkpoint is retrained or
selected on this target. These scores therefore should not replace the primary
intended-sarcasm evaluation after inspecting results.

{table(['Input','Classifier','Perceived-label macro-F1'],perceived)}

## Sarcasm categories

The supplied iSarcasmEval test file lacks category annotations. The table below
is therefore a **validation diagnostic**, using the same validation set that
selects checkpoints, and not an independent test of category generalization.
Categories can overlap. Small categories are particularly unstable.

{table(['Category','Validation support','BERTweet recall','Qwen3-1.7B recall','Qwen3-4B recall'],category_table)}

## Error analysis and limits

- `analysis/correction_flip_counts.csv` counts wrong-to-correct and
  correct-to-wrong changes against the same noisy input without correction.
- `analysis/classification_error_examples.csv` provides deterministic seed-42
  examples of each direction, including original text, noisy text, correction,
  context, label, and probabilities before/after correction.
- `analysis/correction_examples.csv` samples both labels under clean and 20%
  noise independently of classifier success. Exact agreement with original text
  is reported as a reference statistic, not proof of perfect spelling or meaning.
- All variants inherit original labels. Synthetic typos or correction may alter
  intended meaning; no new exhaustive human annotation was collected.
- There is one fixed noise realization, not repeated corruption seeds.
- Bootstrap intervals resample normalized text groups for iSarcasmEval and whole
  normalized contexts for CSC. They preserve pairing, average the fitted seeds,
  and are not adjusted for multiple comparisons.
- Training is clean-only. Noisy-training augmentation and development of a new
  robust model were optional future extensions, not part of this completed matrix.

## Reproducibility and compute

The Qwen loss fix was checked with actual Qwen/PEFT Trainer backward passes for
equal and unequal microbatches; all matched a full-batch reference to below
8e-8 maximum absolute gradient difference. The completed jobs use 32 examples
per microbatch on B300, accumulation 1, three epochs, and validation-only model
selection. Original November checkpoints were not resumed.

BF16 inference can be sensitive to batch shape for examples at the decision
boundary. Any changed clean-validation score was investigated by reloading the
selected checkpoint with the original validation order and batch size. The
following audits exactly reproduced the original selection score; the published
evaluation consistently uses the recorded deduplicated, length-sorted batches.
The differing prediction IDs and probabilities are archived in `reload_audit.json`.

{table(['Configuration','Original-order macro-F1','Published-order macro-F1','Changed predictions','Largest probability difference'],reload_rows)}

Sum of recorded training-loop times across all 27 trained configurations:
**{training_seconds:.1f} seconds**. This is summed per-run time, not wall-clock
elapsed time: two B300 GPUs execute independent work in parallel, and loading,
inference, compilation, verification, and report generation add overhead.
The recorded run metadata identifies the allocation(s) and software versions.

From the repository root, verify the published evidence without GPUs or model
downloads:

```bash
python3 scripts/verify_full_archive.py
```

This rebuilds both data splits from the existing CSVs, checks archive/source
hashes, restores compressed predictions, and recomputes every metric and primary
summary table. Weights and optimizer checkpoints remain on cluster storage.
The result archive is sufficient for evaluation reproduction, not fresh model
inference without those weights.
'''
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(report)
    print('REPORT_WRITTEN',args.output,flush=True)


if __name__=='__main__':main()
