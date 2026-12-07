"""Report checks that do not require model weights or PyTorch."""

import argparse
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from PIL import Image

from task2.errors import add_show_errors_argument, save_errors


class ErrorReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / 'source.png'
        Image.new('RGB', (8, 8), 'white').save(self.image)
        # Deliberately non-consecutive indices and interleaved chips.
        self.records = pd.DataFrame({
            'image_identifier': ['C-01B.png', 'A-02F.png', 'C-01F.png', 'A-02B.png'],
            'chip_id': ['C-01', 'A-02', 'C-01', 'A-02'],
            'true_label': [1, 0, 1, 0], 'path': [self.image] * 4}, index=[7, 9, 11, 13])
        self.results = self.root / 'results'

    def test_pairs_use_same_method_and_keep_only_errors(self):
        before = self.image.read_bytes()
        save_errors(self.records, {'SVM': [0, 0, 1, 0], 'Baseline': [0, 0, 0, 0]}, self.results)
        errors = pd.read_csv(self.results / 'misclassified.csv')
        self.assertEqual(len(errors), 3)
        self.assertEqual(errors.filename.tolist(), ['C-01B.png', 'C-01B.png', 'C-01F.png'])
        self.assertEqual(errors.other_side_filename.tolist(), ['C-01F.png', 'C-01F.png', 'C-01B.png'])
        self.assertEqual(errors.other_side_predicted_label.tolist(), [1, 0, 0])
        html = (self.results / 'misclassified/index.html').read_text()
        self.assertEqual(html.count('<article>'), 3)
        self.assertIn('data:image/png;base64,', html)
        self.assertIn('Actual: 1 (counterfeit)', html)
        self.assertEqual(self.image.read_bytes(), before)

    def test_rerun_replaces_report_including_zero_errors(self):
        save_errors(self.records, {'SVM': [0, 0, 1, 0]}, self.results)
        save_errors(self.records, {'SVM': [1, 1, 1, 0]}, self.results)
        self.assertEqual(pd.read_csv(self.results / 'misclassified.csv').filename.tolist(), ['A-02F.png'])
        html = (self.results / 'misclassified/index.html').read_text()
        self.assertNotIn('C-01B.png', html)
        save_errors(self.records, {'SVM': [1, 0, 1, 0]}, self.results)
        self.assertTrue(pd.read_csv(self.results / 'misclassified.csv').empty)
        self.assertIn('No misclassified images.', (self.results / 'misclassified/index.html').read_text())
        self.assertEqual(sorted(str(p.relative_to(self.results)) for p in self.results.rglob('*') if p.is_file()),
                         ['misclassified.csv', str(Path('misclassified/index.html'))])

    def test_missing_pair_and_html_escaping(self):
        records = self.records.iloc[:1].copy()
        records['image_identifier'] = 'chip<&>.png'
        save_errors(records, {'Model <test>': [0]}, self.results)
        errors = pd.read_csv(self.results / 'misclassified.csv')
        self.assertEqual(errors.other_side_filename.iloc[0], 'Unavailable')
        self.assertTrue(pd.isna(errors.other_side_predicted_label.iloc[0]))
        html = (self.results / 'misclassified/index.html').read_text()
        self.assertIn('chip&lt;&amp;&gt;.png', html)
        self.assertIn('Model &lt;test&gt;', html)

    def test_flag_is_opt_in_and_length_mismatch_fails(self):
        parser = argparse.ArgumentParser()
        add_show_errors_argument(parser)
        self.assertFalse(parser.parse_args([]).show_errors)
        self.assertTrue(parser.parse_args(['--show-errors']).show_errors)
        with self.assertRaisesRegex(ValueError, 'match'):
            save_errors(self.records, {'SVM': [0]}, self.results)
        self.assertFalse(self.results.exists())


if __name__ == '__main__':
    unittest.main()
