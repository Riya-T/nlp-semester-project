"""Clean-data fine-tuning and paired clean/typo evaluation; resume-safe on scavenger."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

from sarcasm_data import CATEGORIES, CONDITIONS, atomic_json, binary_metrics, examples, prepare_split


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['bertweet', 'qwen17', 'qwen4'], required=True)
    p.add_argument('--model-path', default=None)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=float, default=3)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--gradient-accumulation', type=int, default=4)
    p.add_argument('--eval-batch-size', type=int, default=32)
    p.add_argument('--learning-rate', type=float, default=None)
    p.add_argument('--max-steps', type=int, default=-1)
    p.add_argument('--smoke', action='store_true')
    return p.parse_args()


def main():
    args = get_args()
    import numpy as np
    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)

    if not torch.cuda.is_available():
        raise RuntimeError('Launch this script inside a Slurm GPU allocation')
    torch.set_num_threads(min(4, int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))))
    set_seed(args.seed)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = prepare_split(args.data_root, args.seed)
    manifest_path = output / 'split_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError('Data or split changed since this run was created')
    atomic_json(manifest_path, manifest)
    model_ids = {
        'bertweet': 'surrey-nlp/bertweet-base-finetuned-SARC-combined-DS',
        'qwen17': 'Qwen/Qwen3-1.7B', 'qwen4': 'Qwen/Qwen3-4B',
    }
    is_qwen = args.model != 'bertweet'
    lr = args.learning_rate or (1e-4 if is_qwen else 1e-5)
    model_path = args.model_path or model_ids[args.model]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model_id=model_ids[args.model], resolved_model_path=model_path,
                  learning_rate=lr, label_mapping={'0': 'not_sarcastic', '1': 'sarcastic'},
                  training_text='clean only', correction='none',
                  lora={'r': 16, 'alpha': 32, 'dropout': 0.05,
                        'modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
                        'modules_to_save': ['score']} if is_qwen else None,
                  tokenizer_normalization=False if not is_qwen else None)
    previous_config = output / 'run_config.json'
    if previous_config.exists() and json.loads(previous_config.read_text()) != config:
        raise ValueError('Run configuration changed; use a new output directory')
    atomic_json(previous_config, config)
    if (output / 'results.json').exists():
        print('Run already complete:', output, flush=True)
        return
    environment = {
        'python': sys.version, 'host': platform.node(),
        'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'packages': {n: importlib.metadata.version(n)
                     for n in ['torch', 'transformers', 'peft', 'accelerate', 'numpy']},
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob('*.py')},
    }
    atomic_json(output / 'environment.json', environment)
    print('CONFIG', json.dumps(config), flush=True)
    print('ENVIRONMENT', json.dumps(environment), flush=True)
    tokenizer_options = {} if is_qwen else {'normalization': False, 'use_fast': False}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_options)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    if not is_qwen and args.max_length > tokenizer.model_max_length:
        raise ValueError('BERTweet maximum length exceeded')
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if use_bf16 else torch.float16) if is_qwen else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=2, torch_dtype=dtype, attn_implementation='sdpa',
    )
    atomic_json(output / 'pretrained_config.json', model.config.to_dict())
    model.config.id2label = {0: 'not_sarcastic', 1: 'sarcastic'}
    model.config.label2id = {'not_sarcastic': 0, 'sarcastic': 1}
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.problem_type = 'single_label_classification'
    model.config.use_cache = False
    if is_qwen:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=config['lora']['modules'], modules_to_save=['score'],
        ))
        model.print_trainable_parameters()
    model.to('cuda')

    class EncodedDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows
            self.encoded = tokenizer([row['text'] for row in rows], truncation=True,
                                     max_length=args.max_length, padding=False)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            result = {key: values[index] for key, values in self.encoded.items()}
            result['labels'] = self.rows[index]['label']
            return result

    train_rows = examples(args.data_root, manifest, 'train')
    val_rows = examples(args.data_root, manifest, 'validation')
    if args.smoke:
        # Include both labels in the smoke test regardless of original CSV ordering.
        train_rows = sum(([r for r in train_rows if r['label'] == c][:32] for c in (0, 1)), [])
        val_rows = sum(([r for r in val_rows if r['label'] == c][:16] for c in (0, 1)), [])

    def compute_metrics(prediction):
        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        scores = binary_metrics(prediction.label_ids.tolist(), np.argmax(logits, axis=-1).tolist())
        return {k: v for k, v in scores.items() if isinstance(v, (float, int))}

    class SaveFinalStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps:
                control.should_save = True
                control.should_evaluate = True
            return control

    training_args = TrainingArguments(
        output_dir=str(output / 'checkpoints'), num_train_epochs=args.epochs,
        max_steps=2 if args.smoke else args.max_steps, learning_rate=lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        per_device_eval_batch_size=args.eval_batch_size,
        eval_strategy='steps', save_strategy='steps', eval_steps=40, save_steps=40,
        logging_steps=1 if args.smoke else 10, save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model='macro_f1', greater_is_better=True,
        weight_decay=0.01, warmup_ratio=0.1, lr_scheduler_type='linear',
        bf16=use_bf16, fp16=not use_bf16,
        gradient_checkpointing=is_qwen,
        gradient_checkpointing_kwargs={'use_reentrant': False} if is_qwen else None,
        report_to='none', seed=args.seed, data_seed=args.seed,
        dataloader_num_workers=0, optim='adamw_torch', label_names=['labels'],
        save_safetensors=True, disable_tqdm=True,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=EncodedDataset(train_rows),
        eval_dataset=EncodedDataset(val_rows), processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        compute_metrics=compute_metrics, callbacks=[SaveFinalStep()],
    )
    checkpoints = sorted((output / 'checkpoints').glob('checkpoint-*'),
                         key=lambda p: int(p.name.split('-')[-1]))
    # Trainer writes trainer_state.json after the weights, optimizer, scheduler and RNG.
    valid = [p for p in checkpoints if all((p / f).is_file()
             for f in ('trainer_state.json', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth'))
             and ((p / 'model.safetensors').is_file() or (p / 'adapter_model.safetensors').is_file())]
    resume = str(valid[-1]) if valid else None
    print('RESUME', resume, flush=True)
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(output / 'best_model'))
    tokenizer.save_pretrained(output / 'best_model')
    atomic_json(output / 'training_metrics.json', result.metrics)
    atomic_json(output / 'selection.json', {
        'best_checkpoint': trainer.state.best_model_checkpoint,
        'best_validation_macro_f1': trainer.state.best_metric,
        'global_step': trainer.state.global_step,
        'selection_data': 'clean validation only', 'threshold': 0.5,
    })
    if args.smoke:
        scores = trainer.evaluate()
        if not np.isfinite(scores['eval_loss']):
            raise RuntimeError('Nonfinite smoke-test loss')
        atomic_json(output / 'results.json', {'smoke': True, 'metrics': scores})
        print('SMOKE_OK', output, flush=True)
        return

    all_results = []
    majority_label = int(sum(r['label'] for r in train_rows) > len(train_rows) / 2)
    majority = {}
    for split in ('validation', 'test'):
        clean_rows = examples(args.data_root, manifest, split)
        majority[split] = binary_metrics([r['label'] for r in clean_rows], [majority_label] * len(clean_rows))
        clean_predictions = None
        clean_f1 = None
        for condition, typo_type, rate in CONDITIONS:
            rows = examples(args.data_root, manifest, split, condition)
            prediction = trainer.predict(EncodedDataset(rows))
            logits = prediction.predictions
            if isinstance(logits, tuple):
                logits = logits[0]
            if not np.isfinite(logits).all():
                raise RuntimeError(f'Nonfinite predictions for {split}/{condition}')
            shifted = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            predicted = np.argmax(logits, axis=-1).tolist()
            labels = [r['label'] for r in rows]
            scores = binary_metrics(labels, predicted)
            if condition == 'clean':
                clean_predictions = predicted
                clean_f1 = scores['macro_f1']
            scores.update(split=split, condition=condition, typo_type=typo_type, nominal_rate=rate,
                          correction='none', macro_f1_delta_from_clean=scores['macro_f1'] - clean_f1,
                          prediction_flip_rate=sum(a != b for a, b in zip(predicted, clean_predictions)) / len(rows),
                          fraction_texts_changed=sum(r['changed'] for r in rows) / len(rows))
            if split == 'validation':
                scores['category_recall'] = {}
                for category in CATEGORIES:
                    ids = [i for i, r in enumerate(rows) if r['categories'].get(category) == 1]
                    scores['category_recall'][category] = {
                        'support': len(ids),
                        'recall': sum(predicted[i] == 1 for i in ids) / len(ids) if ids else None,
                    }
            pred_path = output / 'predictions' / f'{split}_{condition}.csv'
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            with pred_path.with_suffix('.csv.tmp').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['id', 'row_id', 'label', 'prediction', 'p_sarcastic', 'changed'])
                writer.writeheader()
                for row, label, prob in zip(rows, predicted, probabilities[:, 1]):
                    writer.writerow({k: row[k] for k in ('id', 'row_id', 'label', 'changed')} |
                                    {'prediction': label, 'p_sarcastic': float(prob)})
            pred_path.with_suffix('.csv.tmp').replace(pred_path)
            atomic_json(output / 'metrics' / f'{split}_{condition}.json', scores)
            all_results.append(scores)
            print('EVALUATION', json.dumps(scores), flush=True)
    fields = ['split', 'condition', 'correction', 'n', 'accuracy', 'macro_f1', 'positive_precision',
              'positive_recall', 'positive_f1', 'macro_f1_delta_from_clean', 'prediction_flip_rate',
              'fraction_texts_changed']
    with (output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_results)
    atomic_json(output / 'results.json', {'majority_class': majority_label, 'majority_baseline': majority,
                                         'conditions': all_results})
    print('COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
