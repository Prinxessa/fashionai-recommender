import json
import tempfile
import unittest
from pathlib import Path

from visual_error_review import render


class ErrorReviewTests(unittest.TestCase):
    def test_only_misses_and_correct_matches_are_shown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gallery, queries = root / 'gallery', root / 'queries'
            gallery.mkdir()
            queries.mkdir()
            for name in ('coat.jpg', 'skirt.jpg'):
                (gallery / name).write_bytes(b'image')
            for name in ('q_coat.jpg', 'q_skirt.jpg'):
                (queries / name).write_bytes(b'image')
            results = root / 'evaluation.json'
            results.write_text(json.dumps({
                'metrics': {'gallery_count': 2},
                'queries': [
                    {'query_file': 'q_coat.jpg', 'article_id': 'coat', 'rank': 1,
                     'top_article_ids': ['coat', 'skirt']},
                    {'query_file': 'q_skirt.jpg', 'article_id': 'skirt', 'rank': 2,
                     'top_article_ids': ['coat', 'skirt']},
                ]}), encoding='utf-8')
            output = root / 'report.html'
            self.assertEqual(render(results, gallery, queries, output), 1)
            report = output.read_text(encoding='utf-8')
            self.assertIn('q_skirt.jpg', report)
            self.assertIn('Correct: skirt', report)
            self.assertNotIn('q_coat.jpg', report)
            self.assertIn('1 rank-one misses out of 2', report)


if __name__ == '__main__':
    unittest.main()
