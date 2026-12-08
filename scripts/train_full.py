"""Corrected training and complete paired evaluation for iSarcasmEval and CSC."""
import argparse
import csv
import gc
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

from full_data import read_jsonl, text_key
from sarcasm_data import CATEGORIES, CONDITIONS, atomic_json, binary_metrics, fingerprint

MODEL_IDS = {'bertweet': 'surrey-nlp/bertweet-base-finetuned-SARC-combined-DS',
             'qwen17': 'Qwen/Qwen3-1.7B', 'qwen4': 'Qwen/Qwen3-4B'}


def input_text(row, response, dataset, context):
    if dataset == 'isarc': return response
    text = 'Response: ' + response
    if context == 'context': text += '\nContext: ' + row['context']
    return text


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--model', choices=MODEL_IDS, required=True)
    p.add_argument('--model-path', required=True)
    p.add_argument('--dataset', choices=['isarc', 'csc'], required=True)
    p.add_argument('--context', choices=['response', 'context'], default='response')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--stage', choices=['train', 'evaluate'], required=True)
    p.add_argument('--unadapted', action='store_true')
    p.add_argument('--eval-batch-size', type=int, default=128)
    p.add_argument('--microbatch', type=int, default=32)
    p.add_argument('--accumulation', type=int, default=1)
    return p.parse_args()


def main():
    args = get_args()
    import numpy as np
    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)
    from classification_loss import classification_loss
    torch.set_num_threads(8)
    set_seed(args.seed)
    if not torch.cuda.is_available(): raise RuntimeError('GPU allocation required')
    if torch.cuda.device_count() != 1: raise RuntimeError('Each worker must see exactly one allocated GPU')
    if args.unadapted and args.model != 'bertweet': raise ValueError('Unadapted baseline is the pretrained sarcasm BERTweet')
    name = f'{args.dataset}_{args.context}_{args.model}_seed{args.seed}' + ('_unadapted' if args.unadapted else '')
    run = args.root / 'runs' / name
    run.mkdir(parents=True, exist_ok=True)
    done = run / ('trained.json' if args.stage == 'train' else 'results.json')
    if done.exists():
        print('ALREADY_COMPLETE', name, args.stage, flush=True)
        return
    data = args.root / 'data' / args.dataset
    train_rows = read_jsonl(data / 'train/clean.jsonl')
    validation_rows = read_jsonl(data / 'validation/clean.jsonl')
    is_qwen = args.model.startswith('qwen')
    learning_rate = 1e-4 if is_qwen else 1e-5
    config = {
        'protocol': 'full_v1_corrected_loss', 'model': args.model, 'model_id': MODEL_IDS[args.model],
        'model_path': args.model_path, 'dataset': args.dataset, 'context': args.context,
        'seed': args.seed, 'split_seed': 42, 'epochs': 3, 'max_length': 128,
        'learning_rate': learning_rate, 'batch_size': args.microbatch,
        'gradient_accumulation': args.accumulation, 'unadapted': args.unadapted,
        'loss': 'sum CE divided by actual examples in the accumulation window',
        'training_input': 'clean only', 'selection': 'clean validation macro-F1 only',
        'source_sha256': {n: fingerprint(Path(__file__).parent / n) for n in
                          ['train_full.py', 'classification_loss.py', 'full_data.py', 'sarcasm_data.py']},
        'data_manifest_sha256': fingerprint(args.root / 'data' / f'{args.dataset}_manifest.json'),
    }
    if (run / 'config.json').exists() and json.loads((run / 'config.json').read_text()) != config:
        raise ValueError(f'Configuration/source changed for {run}; use a new version directory')
    atomic_json(run / 'config.json', config)
    atomic_json(run / 'environment.json', {
        'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda, 'host': platform.node(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'packages': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'peft', 'accelerate', 'numpy']},
    })
    tok_options = {} if is_qwen else {'normalization': False, 'use_fast': False}
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, **tok_options)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, num_labels=2, torch_dtype=torch.bfloat16 if is_qwen else torch.float32,
        attn_implementation='sdpa')
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.config.problem_type = 'single_label_classification'
    model.config.id2label = {0: 'not_sarcastic', 1: 'sarcastic'}
    model.config.label2id = {'not_sarcastic': 0, 'sarcastic': 1}
    if is_qwen:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        if args.stage == 'evaluate':
            model = PeftModel.from_pretrained(model, run / 'best_model')
        else:
            model = get_peft_model(model, LoraConfig(
                task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=.05,
                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
                modules_to_save=['score']))
    elif args.stage == 'evaluate' and not args.unadapted:
        del model
        model = AutoModelForSequenceClassification.from_pretrained(run / 'best_model', attn_implementation='sdpa')
    model.to('cuda')

    class Encoded(Dataset):
        def __init__(self, rows):
            self.rows = rows
            self.encoded = tokenizer([input_text(r, r['text'], args.dataset, args.context) for r in rows],
                                     truncation=True, max_length=128, padding=False)
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return {k: v[i] for k, v in self.encoded.items()} | {'labels': self.rows[i]['label']}

    if args.stage == 'train':
        if args.unadapted:
            atomic_json(done, {'unadapted': True, 'training_performed': False})
            return
        class SaveFinal(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == state.max_steps:
                    control.should_save = control.should_evaluate = True
                return control
        def compute_metrics(output):
            logits = output.predictions[0] if isinstance(output.predictions, tuple) else output.predictions
            return {'macro_f1': binary_metrics(output.label_ids.tolist(), logits.argmax(-1).tolist())['macro_f1']}
        ta = TrainingArguments(
            output_dir=str(run / 'checkpoints'), num_train_epochs=3,
            per_device_train_batch_size=args.microbatch, gradient_accumulation_steps=args.accumulation,
            per_device_eval_batch_size=args.eval_batch_size, learning_rate=learning_rate,
            eval_strategy='steps', save_strategy='steps', eval_steps=40, save_steps=40,
            logging_steps=20, save_total_limit=2, load_best_model_at_end=True,
            metric_for_best_model='macro_f1', greater_is_better=True, weight_decay=.01,
            warmup_ratio=.1, lr_scheduler_type='linear', bf16=True, fp16=False,
            gradient_checkpointing=is_qwen,
            gradient_checkpointing_kwargs={'use_reentrant': False} if is_qwen else None,
            report_to='none', seed=args.seed, data_seed=args.seed, dataloader_num_workers=0,
            optim='adamw_torch', label_names=['labels'], save_safetensors=True, disable_tqdm=True,
        )
        trainer = Trainer(model=model, args=ta, train_dataset=Encoded(train_rows), eval_dataset=Encoded(validation_rows),
                          processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
                          compute_metrics=compute_metrics, compute_loss_func=classification_loss, callbacks=[SaveFinal()])
        # Explicit loss function handles num_items_in_batch; prevent forwarding
        # that unsupported normalization keyword into model internals.
        trainer.model_accepts_loss_kwargs = False
        checkpoints = sorted((run / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
        valid = [p for p in checkpoints if all((p / f).exists() for f in ['trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth'])
                 and any((p / f).exists() for f in ['model.safetensors','adapter_model.safetensors'])]
        result = trainer.train(resume_from_checkpoint=str(valid[-1]) if valid else None)
        trainer.save_model(run / 'best_model')
        tokenizer.save_pretrained(run / 'best_model')
        trainer.state.save_to_json(str(run / 'trainer_state.json'))
        atomic_json(done, {'training_metrics': result.metrics, 'best_checkpoint': trainer.state.best_model_checkpoint,
                          'best_validation_macro_f1': trainer.state.best_metric, 'global_step': trainer.state.global_step,
                          'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)})
        print('TRAIN_COMPLETE', name, flush=True)
        return

    for method in ('symspell', 'qwen'):
        if not (args.root / 'corrections' / f'{method}.complete.json').exists():
            raise RuntimeError(f'{method} corrections are not complete')
    corrections = {method: {r['key']: r['corrected_text'] for r in read_jsonl(args.root / 'corrections' / f'{method}.jsonl')}
                   for method in ('symspell', 'qwen')}
    # Evaluate each unique actual input once, then restore paired rows. This
    # preserves every example while avoiding repeated forward passes for inputs
    # unchanged by noise/correction or repeated CSC utterances.
    grid, unique = [], {}
    for split in ('validation', 'test'):
        for condition, kind, rate in CONDITIONS:
            rows = read_jsonl(data / split / f'{condition}.jsonl')
            for method in ('none', 'symspell', 'qwen'):
                keys = []
                for row in rows:
                    response = row['text'] if method == 'none' else corrections[method][row['text_key']]
                    text = input_text(row, response, args.dataset, args.context)
                    key = text_key(text)
                    unique[key] = text
                    keys.append(key)
                grid.append((split, condition, kind, rate, method, rows, keys))
    print('EVAL_UNIQUE_INPUTS', name, len(unique), flush=True)
    cache_path = run / 'inference_cache.jsonl'
    cache = {r['key']: r for r in read_jsonl(cache_path)} if cache_path.exists() else {}
    missing = [(key, text) for key, text in unique.items() if key not in cache]
    # Similar lengths reduce padding; content order does not affect eval-mode logits.
    missing.sort(key=lambda item: len(item[1]))
    model.eval()
    start = time.monotonic()
    with cache_path.open('a', buffering=1) as handle, torch.inference_mode():
        for offset in range(0, len(missing), args.eval_batch_size):
            batch = missing[offset:offset + args.eval_batch_size]
            encoded = tokenizer([text for key, text in batch], truncation=True, max_length=128,
                                padding=True, pad_to_multiple_of=8, return_tensors='pt').to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(**encoded).logits.float()
            if not torch.isfinite(logits).all(): raise ValueError('Nonfinite inference logits')
            probabilities = logits.softmax(-1)[:, 1].cpu().tolist()
            for (key, text), probability in zip(batch, probabilities):
                record = {'key': key, 'p_sarcastic': probability, 'prediction': int(probability > .5)}
                handle.write(json.dumps(record) + '\n')
                cache[key] = record
            if offset % (args.eval_batch_size * 50) == 0:
                handle.flush()
                print('EVAL_PROGRESS', name, offset + len(batch), '/', len(missing), round(time.monotonic() - start, 1), flush=True)
    clean_predictions = {}
    clean_scores = {}
    records = []
    majority_label = int(sum(r['label'] for r in train_rows) > len(train_rows) / 2)
    majority = {}
    for split, condition, kind, rate, method, rows, keys in grid:
        predicted = [cache[key]['prediction'] for key in keys]
        labels = [r['label'] for r in rows]
        scores = binary_metrics(labels, predicted)
        if condition == 'clean':
            clean_predictions[split, method] = predicted
            clean_scores[split, method] = scores['macro_f1']
            if method == 'none': majority[split] = binary_metrics(labels, [majority_label] * len(rows))
        scores.update(dataset=args.dataset, context=args.context, model=args.model, seed=args.seed,
                      unadapted=args.unadapted, split=split, condition=condition, correction=method,
                      typo_type=kind, nominal_rate=rate,
                      delta_from_uncorrected_clean=scores['macro_f1'] - clean_scores[split, 'none'],
                      delta_from_same_correction_clean=scores['macro_f1'] - clean_scores[split, method],
                      prediction_flip_rate=sum(a != b for a,b in zip(predicted, clean_predictions[split, 'none'])) / len(rows),
                      fraction_noisy_texts_changed=sum(r['changed'] for r in rows) / len(rows))
        if args.dataset == 'csc':
            scores['intensity'] = {}
            for intensity in range(1,7):
                idx = [i for i,r in enumerate(rows) if r['intensity'] == intensity]
                scores['intensity'][str(intensity)] = {
                    'n': len(idx), 'accuracy': sum(predicted[i] == labels[i] for i in idx) / len(idx) if idx else None,
                    'predicted_sarcastic_fraction': sum(predicted[i] for i in idx) / len(idx) if idx else None,
                    'mean_p_sarcastic': sum(cache[keys[i]]['p_sarcastic'] for i in idx) / len(idx) if idx else None}
            perceived = [int(r['perceived_mean'] >= 3.5) for r in rows]
            scores['secondary_perceived_label_metrics'] = binary_metrics(perceived, predicted)
        elif split == 'validation':
            scores['category_recall'] = {}
            for category in CATEGORIES:
                idx = [i for i,r in enumerate(rows) if r['categories'].get(category) == 1]
                scores['category_recall'][category] = {'n': len(idx), 'recall': sum(predicted[i] for i in idx) / len(idx) if idx else None}
        pred_path = run / 'predictions' / f'{split}_{condition}_{method}.csv'
        pred_path.parent.mkdir(exist_ok=True)
        temporary = pred_path.with_suffix('.tmp')
        with temporary.open('w', newline='') as handle:
            fields = ['id','row_id','label','prediction','p_sarcastic','changed','intensity','perceived_mean','context_id']
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            for row, key in zip(rows, keys):
                writer.writerow({k: row.get(k,'') for k in fields} | {
                    'prediction': cache[key]['prediction'], 'p_sarcastic': cache[key]['p_sarcastic']})
        temporary.replace(pred_path)
        records.append(scores)
    atomic_json(done, {'protocol': config['protocol'], 'majority_label': majority_label,
                      'majority_baseline': majority, 'conditions': records,
                      'unique_inputs': len(unique), 'inference_seconds_this_session': time.monotonic() - start,
                      'correction_sha256': {m: fingerprint(args.root / 'corrections' / f'{m}.jsonl') for m in corrections}})
    print('EVALUATION_COMPLETE', name, len(records), flush=True)


if __name__ == '__main__':
    main()
