"""Deterministic iSarcasmEval splits and paired robustness evaluation (stdlib only)."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

CATEGORIES = ('sarcasm', 'irony', 'satire', 'understatement', 'overstatement', 'rhetorical_question')
CONDITIONS = [('clean', '', 0)] + [
    (f'{kind}_{rate}', kind, rate)
    for kind in ('insertion', 'deletion', 'substitution', 'transposition')
    for rate in (5, 10, 20)
]


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def normalized(text):
    return ' '.join(text.casefold().split())


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def prepare_split(root, seed=42, val_fraction=0.2):
    root = Path(root)
    train = read_csv(root / 'train/iSarcasmEval_train.csv')
    test = read_csv(root / 'test/iSarcasmEval_test.csv')
    test_texts = {normalized(row['text']) for row in test}
    groups = defaultdict(list)
    for index, row in enumerate(train):
        assert row['sarcastic'] in ('0', '1'), (index, row['sarcastic'])
        groups[normalized(row['tweet'])].append(index)
    excluded = defaultdict(list)
    kept = []
    for text, indices in groups.items():
        labels = {train[i]['sarcastic'] for i in indices}
        if not text:
            excluded['empty_text'].extend(indices)
        elif text in test_texts:
            excluded['text_overlaps_test'].extend(indices)
        elif len(labels) > 1:
            excluded['conflicting_duplicate_labels'].extend(indices)
        else:
            kept.append(indices[0])
            excluded['same_label_duplicates'].extend(indices[1:])
    rng = random.Random(seed)
    train_ids, val_ids = [], []
    for label in (0, 1):
        indices = sorted(i for i in kept if int(train[i]['sarcastic']) == label)
        rng.shuffle(indices)
        size = max(1, round(len(indices) * val_fraction))
        val_ids.extend(indices[:size])
        train_ids.extend(indices[size:])
    train_ids.sort()
    val_ids.sort()
    assert not ({normalized(train[i]['tweet']) for i in train_ids} &
                {normalized(train[i]['tweet']) for i in val_ids})
    manifest = {
        'dataset': 'iSarcasmEval', 'seed': seed, 'validation_fraction': val_fraction,
        'policy': 'Casefold and whitespace normalization for duplicate detection ONLY; '
                  'input text preserved. Drop empty, test-overlapping, conflicting-label '
                  'training groups; retain first same-label duplicate. Test unchanged.',
        'train_row_ids': train_ids, 'validation_row_ids': val_ids,
        'test_row_ids': list(range(len(test))), 'excluded_train_row_ids': dict(excluded),
        'counts': {'train': len(train_ids), 'validation': len(val_ids), 'test': len(test)},
        'class_counts': {
            name: dict(Counter(int(train[i]['sarcastic']) for i in ids))
            for name, ids in [('train', train_ids), ('validation', val_ids)]
        },
        'source_sha256': {str(p.relative_to(root)): fingerprint(p)
                          for folder in ('train', 'test')
                          for p in sorted((root / folder).glob('iSarcasmEval_*.csv'))},
    }
    return manifest


def examples(root, manifest, split, condition='clean'):
    folder = 'test' if split == 'test' else 'train'
    suffix = '' if condition == 'clean' else '_' + condition
    path = Path(root) / folder / f'iSarcasmEval_{folder}{suffix}.csv'
    rows = read_csv(path)
    clean = read_csv(Path(root) / folder / f'iSarcasmEval_{folder}.csv')
    assert len(rows) == len(clean), path
    column = 'text' if folder == 'test' else 'tweet'
    output = []
    for i in manifest[f'{split}_row_ids']:
        row = rows[i]
        assert row['sarcastic'] == clean[i]['sarcastic'], (path, i)
        output.append({
            'id': f'isarc_{folder}_{i}', 'row_id': i, 'text': row[column],
            'label': int(row['sarcastic']), 'changed': row[column] != clean[i][column],
            'categories': {c: int(float(clean[i][c])) for c in CATEGORIES
                           if clean[i].get(c, '') != ''},
        })
    return output


def binary_metrics(labels, predictions):
    if len(labels) != len(predictions) or not labels:
        raise ValueError('Expected nonempty equally sized label and prediction lists')
    confusion = [[0, 0], [0, 0]]
    for truth, prediction in zip(labels, predictions):
        if truth not in (0, 1) or prediction not in (0, 1):
            raise ValueError('Labels must be binary')
        confusion[int(truth)][int(prediction)] += 1
    scores = []
    for label in (0, 1):
        tp = confusion[label][label]
        fp = confusion[1 - label][label]
        fn = confusion[label][1 - label]
        scores.append({
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'support': tp + fn,
        })
    return {
        'n': len(labels), 'accuracy': sum(confusion[i][i] for i in (0, 1)) / len(labels),
        'macro_f1': sum(s['f1'] for s in scores) / 2,
        'positive_precision': scores[1]['precision'], 'positive_recall': scores[1]['recall'],
        'positive_f1': scores[1]['f1'], 'per_class': scores,
        'confusion_matrix_true_rows_predicted_columns': confusion,
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare_split(args.data_root)
    for split in ('train', 'validation', 'test'):
        for condition, _, _ in CONDITIONS:
            examples(args.data_root, manifest, split, condition)
    atomic_json(args.output, manifest)
    print(json.dumps({k: manifest[k] for k in ('counts', 'class_counts')}, indent=2))
