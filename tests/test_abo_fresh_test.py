import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from abo_fresh_test import prepare, select


class FreshShoeTest(unittest.TestCase):
    def test_selection_excludes_all_inspected_queries_and_old_absent_shoes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pilot = root / 'pilot'
            old = root / 'no_match'
            (pilot / 'gallery').mkdir(parents=True)
            old.mkdir()
            selection = [[str(i), f'primary{i}', f'alt{i}', 'SHOES'] for i in range(6)]
            selection.append(['dresser', 'primaryD', 'altD', 'DRESSER'])
            for ident, *_ in selection:
                (pilot / 'gallery' / f'{ident}.jpg').write_bytes(b'gallery')
            (pilot / 'plan.json').write_text(json.dumps({'selection': selection, 'query_ids': ['0']}))
            (pilot / 'visual_pairs_holdout.csv').write_text('query_file,article_id\nq_1.jpg,1\n')
            (old / 'plan.json').write_text(json.dumps({'items': [['old', 'old.jpg']]}))
            candidates = {'old': ('old.jpg', 'old_alt.jpg', 'SHOES'),
                          'dresser': ('new_d.jpg', 'new_d2.jpg', 'DRESSER'),
                          'shared': ('alt2', 'another.jpg', 'SHOES'),
                          'new1': ('new1.jpg', 'new1_alt.jpg', 'SHOES'),
                          'new2': ('new2.jpg', 'new2_alt.jpg', 'SHOES')}
            positives, negatives = select(pilot, old, candidates, 3, 2)
            self.assertEqual([ident for ident, _ in positives], ['2', '3', '4'])
            self.assertEqual({ident for ident, _ in negatives}, {'new1', 'new2'})
            with self.assertRaisesRegex(ValueError, 'Only 4 unused'):
                select(pilot, old, candidates, 5, 2)

    def test_resumes_and_rejects_a_different_selection(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / 'fresh'
            data = io.BytesIO()
            Image.new('RGB', (3, 4)).save(data, format='JPEG')
            fetched = []
            def fetch(source):
                fetched.append(source)
                return data.getvalue()
            labels = prepare(root, output, [('shoe', 'alt.jpg')], [('absent', 'absent.jpg')], fetch)
            self.assertEqual(fetched, ['alt.jpg', 'absent.jpg'])
            with labels.open() as stream:
                self.assertEqual(list(csv.DictReader(stream)),
                                 [{'query_file': 'q_shoe.jpg', 'article_id': 'shoe'}])
            prepare(root, output, [('shoe', 'alt.jpg')], [('absent', 'absent.jpg')], fetch)
            self.assertEqual(len(fetched), 2)
            with self.assertRaisesRegex(ValueError, 'another selection'):
                prepare(root, output, [('different', 'alt.jpg')], [('absent', 'absent.jpg')], fetch)
            (output / 'negative_queries' / 'extra.jpg').write_bytes(data.getvalue())
            with self.assertRaisesRegex(ValueError, 'Unexpected files'):
                prepare(root, output, [('shoe', 'alt.jpg')], [('absent', 'absent.jpg')], fetch)


if __name__ == '__main__':
    unittest.main()
