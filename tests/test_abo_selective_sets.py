import json
import tempfile
import unittest
from pathlib import Path

from abo_selective_sets import select


class SelectiveSetTests(unittest.TestCase):
    def test_selection_excludes_every_prior_query_and_is_disjoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pilot, old, fresh = (root / name for name in ('pilot', 'old', 'fresh'))
            for folder in (pilot, old, fresh):
                folder.mkdir()
            (pilot / 'gallery').mkdir()
            selection = [[str(i), f'p{i}', f'a{i}', 'SHOES'] for i in range(7)]
            for ident, *_ in selection:
                (pilot / 'gallery' / f'{ident}.jpg').write_bytes(b'image')
            (pilot / 'plan.json').write_text(json.dumps({'selection': selection,
                                                        'query_ids': ['0']}))
            (pilot / 'visual_pairs_holdout.csv').write_text('query_file,article_id\nq_1.jpg,1\n')
            (old / 'plan.json').write_text(json.dumps({'items': [['old', 'old.jpg']]}))
            (fresh / 'plan.json').write_text(json.dumps({
                'positive_items': [['2', 'a2']],
                'negative_items': [['fresh', 'fresh.jpg']]}))
            items = {'old': ('old.jpg', 'old-alt.jpg', 'SHOES'),
                     'fresh': ('fresh.jpg', 'fresh-alt.jpg', 'SHOES'),
                     'reused': ('a3', 'other.jpg', 'SHOES'),
                     **{f'new{i}': (f'n{i}.jpg', f'x{i}.jpg', 'SHOES')
                        for i in range(5)}}
            development, test = select(pilot, old, fresh, items, 2, 2)
            self.assertEqual({ident for ident, _ in development[0] + test[0]},
                             {'3', '4', '5', '6'})
            self.assertEqual(len({ident for ident, _ in development[1] + test[1]}), 4)
            self.assertFalse({'old', 'fresh', 'reused'} &
                             {ident for ident, _ in development[1] + test[1]})
            with self.assertRaisesRegex(ValueError, 'Only 4 unused'):
                select(pilot, old, fresh, items, 3, 2)


if __name__ == '__main__':
    unittest.main()
