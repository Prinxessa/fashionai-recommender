import csv
import json
import tempfile
import unittest
from pathlib import Path

from abo_no_match import choose_absent, prepare


class NoMatchTests(unittest.TestCase):
    def test_selects_only_absent_distinct_shoes(self):
        selection = [['old', 'gallery/a.jpg', 'query/a.jpg', 'SHOES']]
        items = {'old': ('x.jpg', 'y.jpg', 'SHOES'),
                 'dresser': ('d.jpg', 'd2.jpg', 'DRESSER'),
                 'shared': ('gallery/a.jpg', 'z.jpg', 'SHOES'),
                 'one': ('one.jpg', 'one-other.jpg', 'SHOES'),
                 'two': ('two.jpg', 'two-other.jpg', 'SHOES')}
        selected = choose_absent(items, selection, 2)
        self.assertEqual({ident for ident, _ in selected}, {'one', 'two'})
        with self.assertRaisesRegex(ValueError, 'Only 2'):
            choose_absent(items, selection, 3)

    def test_prepares_private_labels_and_resumes_without_downloading_again(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = root / 'labels.csv'
            labels.write_text('query_file,article_id\nq_old.jpg,old\nq_dresser.jpg,dresser\n')
            selection = [['old', 'g.jpg', 'q.jpg', 'SHOES'],
                         ['dresser', 'd.jpg', 'dq.jpg', 'DRESSER']]
            chosen = [('new', 'new.jpg')]
            output = root / 'result'
            fetched = []
            def fetch(path):
                fetched.append(path)
                return b'photo'
            self.assertEqual(prepare(selection, chosen, labels, output, fetch), 1)
            self.assertEqual(fetched, ['new.jpg'])
            with (output / 'positive_pairs.csv').open() as stream:
                self.assertEqual(list(csv.DictReader(stream)),
                                 [{'query_file': 'q_old.jpg', 'article_id': 'old'}])
            self.assertEqual(json.loads((output / 'plan.json').read_text())['items'],
                             [['new', 'new.jpg']])
            # Use an actual image for the existing-file validation on resume.
            from PIL import Image
            Image.new('RGB', (2, 2)).save(output / 'negative_queries/new.jpg')
            self.assertEqual(prepare(selection, chosen, labels, output, fetch), 1)
            self.assertEqual(fetched, ['new.jpg'])
            (output / 'negative_queries/unexpected.jpg').write_bytes(b'extra')
            with self.assertRaisesRegex(ValueError, 'unexpected files'):
                prepare(selection, chosen, labels, output, fetch)


if __name__ == '__main__':
    unittest.main()
