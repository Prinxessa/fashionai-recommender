import tempfile
import unittest
from pathlib import Path

from visual_reliability import assess, negative_photos, score_auc


class ReliabilityTests(unittest.TestCase):
    def test_higher_negative_score_does_not_select_a_threshold(self):
        import numpy as np

        class Encoder:
            def open_image(self, path):
                return path.name

            def encode(self, names):
                return np.asarray([{'positive.jpg': [0.7, 0.714],
                                    'negative.jpg': [0.8, 0.6]}[name]
                                   for name in names], dtype='float32')

        positive = Path('/tmp/positive.jpg')
        negative = Path('/tmp/negative.jpg')
        report = assess(['shoe'], np.asarray([[1., 0.]], dtype='float32'),
                        [('positive.jpg', positive, 'shoe')], [negative], Encoder(), 'full')
        self.assertEqual(report['positive_count'], 1)
        self.assertEqual(report['negative_count'], 1)
        self.assertFalse(report['overlapping_score_ranges'])
        self.assertGreater(report['negatives'][0]['top_score'], report['positives'][0]['top_score'])
        self.assertEqual(report['correct_top1_count'], 1)
        self.assertEqual(report['top_score_auc_for_correct_top1'], 0.0)
        self.assertNotIn('threshold', report)

    def test_auc_handles_ties_and_missing_class(self):
        self.assertEqual(score_auc([0.8, 0.5], [0.8, 0.3]), 0.625)
        self.assertIsNone(score_auc([], [0.8]))
        self.assertIsNone(score_auc([0.8], []))

    def test_margin_diagnostic_uses_runner_up_and_correctness(self):
        import numpy as np

        class Encoder:
            def open_image(self, path):
                return path.name

            def encode(self, names):
                return np.asarray([{'correct.jpg': [0.9, 0.2],
                                    'wrong.jpg': [0.4, 0.8],
                                    'absent.jpg': [0.7, 0.6]}[name]
                                   for name in names], dtype='float32')

        pairs = [('correct.jpg', Path('/tmp/correct.jpg'), 'a'),
                 ('wrong.jpg', Path('/tmp/wrong.jpg'), 'a')]
        report = assess(['a', 'b'], np.eye(2, dtype='float32'), pairs,
                        [Path('/tmp/absent.jpg')], Encoder(), 'full')
        self.assertEqual(report['correct_top1_count'], 1)
        self.assertAlmostEqual(report['positives'][0]['top_two_margin'], 0.7, places=5)
        self.assertAlmostEqual(report['positives'][1]['top_two_margin'], 0.4, places=5)
        self.assertAlmostEqual(report['negatives'][0]['top_two_margin'], 0.1, places=5)
        self.assertEqual(report['top_two_margin_auc_for_correct_top1'], 1.0)
        self.assertEqual(report['top_two_margin_auc_vs_wrong_product'], 1.0)
        self.assertEqual(report['top_two_margin_auc_vs_absent_product'], 1.0)
        self.assertNotIn('threshold', report)

    def test_negative_cannot_be_an_existing_product_or_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery = root / 'gallery.jpg'
            positive = root / 'positive.jpg'
            folder = root / 'negative'
            folder.mkdir()
            gallery.write_bytes(b'gallery')
            positive.write_bytes(b'positive')
            negative = folder / 'query.jpg'
            negative.write_bytes(b'gallery')
            with self.assertRaisesRegex(ValueError, 'byte-identical'):
                negative_photos(folder, {'gallery': gallery})
            negative.write_bytes(b'positive')
            with self.assertRaisesRegex(ValueError, 'byte-identical'):
                negative_photos(folder, {'gallery': gallery}, [('positive.jpg', positive, 'gallery')])
            negative.write_bytes(b'new')
            self.assertEqual(negative_photos(folder, {'gallery': gallery}), [negative])


if __name__ == '__main__':
    unittest.main()
