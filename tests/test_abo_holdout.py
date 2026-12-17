import json
import tempfile
import unittest
from pathlib import Path

from abo_holdout import prepare


class HoldoutTests(unittest.TestCase):
    def test_uses_new_items_and_resumes_without_fetching_twice(self):
        from PIL import Image
        import io
        with tempfile.TemporaryDirectory() as directory:
            pilot = Path(directory)
            (pilot / 'gallery').mkdir()
            items = [[str(i), f'primary{i}', f'alternate{i}', 'shoes'] for i in range(4)]
            for ident, *_ in items:
                (pilot / 'gallery' / f'{ident}.jpg').write_bytes(b'gallery')
            (pilot / 'plan.json').write_text(json.dumps({'selection': items, 'query_ids': ['0']}))
            (pilot / 'sample.json').write_text(json.dumps({'selected_item_ids': [x[0] for x in items]}))
            data = io.BytesIO()
            Image.new('RGB', (10, 10)).save(data, format='JPEG')
            calls = []
            def fetch(path):
                calls.append(path)
                return data.getvalue()
            labels = prepare(pilot, 2, fetch)
            self.assertEqual(calls, ['alternate1', 'alternate2'])
            self.assertIn('q_1.jpg,1', labels.read_text())
            self.assertNotIn('q_0.jpg', labels.read_text())
            prepare(pilot, 2, fetch)
            self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
