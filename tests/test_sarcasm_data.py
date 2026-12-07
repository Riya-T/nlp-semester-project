import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sarcasm_data import binary_metrics, examples, normalized, prepare_split


class DataTests(unittest.TestCase):
    def test_majority_metrics_include_both_classes(self):
        scores = binary_metrics([0] * 1200 + [1] * 200, [0] * 1400)
        self.assertAlmostEqual(scores['macro_f1'], 6 / 13)
        self.assertAlmostEqual(scores['accuracy'], 6 / 7)
        self.assertEqual(scores['positive_recall'], 0)

    def test_split_removes_leakage_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ('train', 'test'):
                (root / folder).mkdir()
            rows = [(f'Original text {label} {i}', label) for label in (0, 1) for i in range(20)]
            rows += [('Original text 0 0', 0), ('Conflict', 0), (' CONFLICT ', 1), ('', 0), ('Test overlap', 1)]
            with (root / 'train/iSarcasmEval_train.csv').open('w', newline='') as f:
                writer = csv.writer(f); writer.writerow(['tweet', 'sarcastic']); writer.writerows(rows)
            with (root / 'test/iSarcasmEval_test.csv').open('w', newline='') as f:
                writer = csv.writer(f); writer.writerow(['text', 'sarcastic']); writer.writerow(['test overlap', 0])
            manifest = prepare_split(root)
            self.assertEqual(manifest, prepare_split(root))
            self.assertEqual(manifest['counts'], {'train': 32, 'validation': 8, 'test': 1})
            train = examples(root, manifest, 'train')
            val = examples(root, manifest, 'validation')
            self.assertFalse({normalized(r['text']) for r in train} & {normalized(r['text']) for r in val})
            self.assertTrue(all(r['text'].startswith('Original text') for r in train + val))
            self.assertEqual(manifest['excluded_train_row_ids']['conflicting_duplicate_labels'], [41, 42])


if __name__ == '__main__':
    unittest.main()
