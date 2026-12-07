"""Audit the archived pilot without model downloads, third-party packages, or a GPU."""
import argparse
import csv
import json
import math
from pathlib import Path

from sarcasm_data import CATEGORIES, CONDITIONS, binary_metrics, examples, fingerprint, prepare_split


MODELS = ('bertweet', 'qwen17', 'qwen4')
SUMMARY_FIELDS = (
    'split', 'condition', 'correction', 'n', 'accuracy', 'macro_f1',
    'positive_precision', 'positive_recall', 'positive_f1',
    'macro_f1_delta_from_clean', 'prediction_flip_rate', 'fraction_texts_changed',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def compare(actual, expected, context):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), context + ': keys differ')
        for key in expected:
            compare(actual[key], expected[key], f'{context}.{key}')
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), context + ': lengths differ')
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f'{context}[{i}]')
    elif isinstance(expected, (float, int)):
        require(isinstance(actual, (float, int)) and
                math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                f'{context}: {actual!r} != {expected!r}')
    else:
        require(actual == expected, f'{context}: {actual!r} != {expected!r}')


def compare_csv_row(actual, expected, context):
    require(actual.keys() == expected.keys(), context + ': columns differ')
    for key, value in expected.items():
        compare(float(actual[key]) if isinstance(value, (int, float)) else actual[key],
                value, f'{context}.{key}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument('--data-root', type=Path, default=repo)
    parser.add_argument('--archive', type=Path, default=repo / 'results/pilot_20261111')
    args = parser.parse_args()
    archive = args.archive.resolve()
    inventory = read_json(archive / 'artifact_manifest.json')
    files = inventory['sha256']
    present = {str(p.relative_to(archive)) for p in archive.rglob('*') if p.is_file()}
    require(present == set(files) | {'artifact_manifest.json', 'README.md'},
            'Archive contains missing or unexpected files')
    for relative, digest in files.items():
        path = (archive / relative).resolve()
        require(path.is_relative_to(archive), 'Unsafe archive-relative path')
        require(fingerprint(path) == digest, f'Artifact hash mismatch: {relative}')

    split_manifest = json.loads(json.dumps(prepare_split(args.data_root, seed=42)))
    prediction_files = prediction_rows = 0
    combined_rows = []
    for model in MODELS:
        run = archive / f'{model}_clean_seed42'
        manifest = read_json(run / 'split_manifest.json')
        compare(manifest, split_manifest, model + ': split/data manifest')
        environment = read_json(run / 'environment.json')
        for source, digest in environment['source_sha256'].items():
            require(fingerprint(repo / 'scripts' / source) == digest,
                    f'{model}: original training source changed: {source}')
        result = read_json(run / 'results.json')
        summary = read_csv(run / 'summary.csv')
        require(len(result['conditions']) == len(summary) == 2 * len(CONDITIONS),
                model + ': incomplete condition coverage')
        selection = read_json(run / 'selection.json')
        selected_state = read_json(run / 'trainer_state_selected.json')
        final_state = read_json(run / 'trainer_state_final.json')
        compare(final_state['global_step'], selection['global_step'], model + ': final step')
        compare(selected_state['best_metric'], selection['best_validation_macro_f1'],
                model + ': selected validation metric')
        require(selected_state['global_step'] ==
                int(Path(selection['best_checkpoint']).name.split('-')[-1]),
                model + ': selected checkpoint step')
        majority_label = int(sum(r['label'] for r in examples(args.data_root, manifest, 'train')) >
                             manifest['counts']['train'] / 2)
        compare(result['majority_class'], majority_label, model + ': majority class')
        condition_index = 0
        for split in ('validation', 'test'):
            clean_predictions = None
            clean_macro_f1 = None
            for condition, typo_type, rate in CONDITIONS:
                context = f'{model}/{split}/{condition}'
                rows = examples(args.data_root, manifest, split, condition)
                saved_predictions = read_csv(run / 'predictions' / f'{split}_{condition}.csv')
                require(len(saved_predictions) == len(rows), context + ': prediction count')
                predicted = []
                for p, row in zip(saved_predictions, rows):
                    require(p['id'] == row['id'] and int(p['row_id']) == row['row_id'] and
                            int(p['label']) == row['label'] and p['changed'] == str(row['changed']),
                            context + ': paired row identity/label/text-change mismatch')
                    prediction, probability = int(p['prediction']), float(p['p_sarcastic'])
                    require(math.isfinite(probability) and 0 <= probability <= 1,
                            context + ': invalid probability')
                    require(prediction == int(probability > 0.5), context + ': argmax mismatch')
                    predicted.append(prediction)
                labels = [r['label'] for r in rows]
                scores = binary_metrics(labels, predicted)
                if condition == 'clean':
                    clean_predictions = predicted
                    clean_macro_f1 = scores['macro_f1']
                    compare(result['majority_baseline'][split],
                            binary_metrics(labels, [majority_label] * len(rows)),
                            context + ': majority baseline')
                scores.update(
                    split=split, condition=condition, typo_type=typo_type, nominal_rate=rate,
                    correction='none', macro_f1_delta_from_clean=scores['macro_f1'] - clean_macro_f1,
                    prediction_flip_rate=sum(a != b for a, b in zip(predicted, clean_predictions)) / len(rows),
                    fraction_texts_changed=sum(r['changed'] for r in rows) / len(rows),
                )
                if split == 'validation':
                    scores['category_recall'] = {}
                    for category in CATEGORIES:
                        indices = [i for i, row in enumerate(rows) if row['categories'].get(category) == 1]
                        scores['category_recall'][category] = {
                            'support': len(indices),
                            'recall': sum(predicted[i] == 1 for i in indices) / len(indices) if indices else None,
                        }
                compare(read_json(run / 'metrics' / f'{split}_{condition}.json'), scores, context + ': metrics')
                compare(result['conditions'][condition_index], scores, context + ': results.json')
                summary_row = {key: scores[key] for key in SUMMARY_FIELDS}
                compare_csv_row(summary[condition_index], summary_row, context + ': summary.csv')
                if split == 'test':
                    combined_rows.append({
                        'model': model,
                        'result_status': 'provisional_qwen_loss_normalization' if model.startswith('qwen')
                                         else 'completed_single_seed_pilot',
                        **summary_row,
                    })
                condition_index += 1
                prediction_files += 1
                prediction_rows += len(rows)
    saved_combined = read_csv(archive / 'test_summary.csv')
    require(len(saved_combined) == len(combined_rows), 'Combined test table row count')
    for i, (saved, computed) in enumerate(zip(saved_combined, combined_rows)):
        compare_csv_row(saved, computed, f'test_summary.csv row {i}')
    print(json.dumps({
        'status': 'verified_saved_artifacts', 'artifact_hashes_checked': len(files),
        'models': len(MODELS), 'prediction_files': prediction_files,
        'prediction_rows': prediction_rows, 'test_summary_rows': len(combined_rows),
        'qwen_status': 'provisional; training normalization not fixed or rerun',
    }, indent=2))


if __name__ == '__main__':
    main()
