"""Fixed, leakage-audited data for the complete sarcasm robustness experiment."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sarcasm_data import CONDITIONS, atomic_json, examples, fingerprint, normalized, prepare_split, read_csv


def text_key(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare_csc(repo):
    grouped = {}
    original = {}
    for split in ('train', 'test'):
        original[split] = read_csv(repo / split / f'CSC_{split}.csv')
        groups = defaultdict(list)
        for i, row in enumerate(original[split]):
            groups[(row['global_context_name'], row['global_speaker'])].append((i, row))
        grouped[split] = []
        for (context_id, speaker_id), entries in groups.items():
            unique = {(r['context_text'], r['response_text'], r['sarcasm_score_by_speaker']) for _, r in entries}
            if len(unique) != 1:
                raise ValueError(f'Inconsistent CSC annotation group: {split}/{context_id}/{speaker_id}')
            index, row = entries[0]
            intensity = int(row['sarcasm_score_by_speaker'])
            perceived = [float(r['sarcasm_score_by_evaluator']) for _, r in entries]
            if not 1 <= intensity <= 6 or any(not 1 <= x <= 6 for x in perceived):
                raise ValueError('CSC rating outside 1–6')
            grouped[split].append({
                'id': f'csc_{split}_{context_id}_{speaker_id}', 'row_id': index,
                'annotation_row_ids': [i for i, _ in entries],
                'context_id': context_id, 'speaker_id': speaker_id,
                'context': row['context_text'], 'text': row['response_text'],
                'label': int(intensity >= 4), 'intensity': intensity,
                'perceived_mean': sum(perceived) / len(perceived),
                'annotation_count': len(entries), 'categories': {},
            })
    test_contexts = {normalized(r['context']) for r in grouped['test']}
    excluded = [r['id'] for r in grouped['train'] if normalized(r['context']) in test_contexts]
    eligible = [r for r in grouped['train'] if normalized(r['context']) not in test_contexts]
    contexts = sorted({normalized(r['context']) for r in eligible})
    random.Random(42).shuffle(contexts)
    validation_contexts = set(contexts[:max(1, round(len(contexts) * .2))])
    splits = {
        'train': [r for r in eligible if normalized(r['context']) not in validation_contexts],
        'validation': [r for r in eligible if normalized(r['context']) in validation_contexts],
        'test': grouped['test'],
    }
    context_sets = {name: {normalized(r['context']) for r in rows} for name, rows in splits.items()}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        if context_sets[a] & context_sets[b]:
            raise ValueError('CSC context leakage')
    manifest = {
        'dataset': 'CSC', 'split_seed': 42,
        'annotation_unit': 'one response per original (global_context_name, global_speaker) group',
        'primary_label': 'speaker intended sarcasm: ratings 1–3 -> 0, ratings 4–6 -> 1',
        'secondary_rating': 'mean evaluator perception; retained for descriptive analysis, not model selection',
        'split_policy': 'exclude training contexts whose normalized text occurs in test; reserve 20% of remaining normalized contexts for validation',
        'noise_policy': 'use first annotation-row variant per response group; original existing noise CSVs unchanged',
        'noise_scope': 'response text only; context stays clean',
        'excluded_train_group_ids': excluded,
        'counts': {name: len(rows) for name, rows in splits.items()},
        'context_counts': {name: len(v) for name, v in context_sets.items()},
        'class_counts': {name: dict(Counter(r['label'] for r in rows)) for name, rows in splits.items()},
        'row_ids': {name: [r['row_id'] for r in rows] for name, rows in splits.items()},
        'source_sha256': {str(p.relative_to(repo)): fingerprint(p) for folder in ('train', 'test')
                          for p in sorted((repo / folder).glob('CSC_*.csv'))},
    }
    return splits, manifest, original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    isarc = prepare_split(args.repo, seed=42)
    atomic_json(out / 'isarc_manifest.json', isarc)
    pool = {}
    for split in ('train', 'validation', 'test'):
        for condition, _, _ in CONDITIONS if split != 'train' else CONDITIONS[:1]:
            rows = examples(args.repo, isarc, split, condition)
            for row in rows:
                row['context'] = ''
                row['text_key'] = text_key(row['text'])
                if split != 'train': pool[row['text_key']] = row['text']
            write_jsonl(out / 'isarc' / split / f'{condition}.jsonl', rows)
    splits, csc, originals = prepare_csc(args.repo)
    atomic_json(out / 'csc_manifest.json', csc)
    for split, clean_rows in splits.items():
        folder = 'test' if split == 'test' else 'train'
        for condition, _, _ in CONDITIONS if split != 'train' else CONDITIONS[:1]:
            noisy = originals[folder] if condition == 'clean' else read_csv(args.repo / folder / f'CSC_{folder}_{condition}.csv')
            if len(noisy) != len(originals[folder]): raise ValueError('CSC noisy file length differs')
            rows = []
            for base in clean_rows:
                candidate = noisy[base['row_id']]
                if candidate['global_context_name'] != base['context_id'] or candidate['global_speaker'] != base['speaker_id']:
                    raise ValueError('CSC noise row alignment differs')
                if int(candidate['sarcasm_score_by_speaker']) != base['intensity'] or candidate['context_text'] != base['context']:
                    raise ValueError('CSC noise changed labels or context')
                row = dict(base, text=candidate['response_text'], changed=candidate['response_text'] != base['text'])
                row['text_key'] = text_key(row['text'])
                if split != 'train': pool[row['text_key']] = row['text']
                rows.append(row)
            write_jsonl(out / 'csc' / split / f'{condition}.jsonl', rows)
    write_jsonl(out / 'correction_inputs.jsonl', [{'key': key, 'text': value} for key, value in sorted(pool.items())])
    summary = {'isarc': isarc['counts'], 'csc': csc['counts'], 'csc_contexts': csc['context_counts'],
               'csc_class_counts': csc['class_counts'], 'unique_correction_texts': len(pool)}
    atomic_json(out / 'data_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
