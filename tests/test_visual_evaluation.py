import csv
import tempfile
import unittest
from pathlib import Path

from visual_evaluation import evaluate, read_pairs
from visual_search import catalogue, save_index


class EvaluationTests(unittest.TestCase):
    def test_independent_queries_and_metrics(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('NumPy is required for the image index')

        class Encoder:
            def open_image(self, path):
                return path.read_bytes()

            def encode(self, items):
                return np.asarray([[1., 0.] if item.startswith(b'coat') else [0., 1.]
                                   for item in items], dtype='float32')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir, queries_dir = root / 'images', root / 'queries'
            images_dir.mkdir()
            queries_dir.mkdir()
            (images_dir / 'coat.jpg').write_bytes(b'coat catalogue')
            (images_dir / 'skirt.jpg').write_bytes(b'skirt catalogue')
            (queries_dir / 'photo1.jpg').write_bytes(b'coat new viewpoint')
            (queries_dir / 'photo2.png').write_bytes(b'skirt new viewpoint')
            labels = root / 'labels.csv'
            with labels.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerows([['query_file', 'article_id'], ['photo1.jpg', 'coat'],
                                  ['photo2.png', 'skirt']])
            images = catalogue(images_dir)
            cache = root / 'index.npz'
            save_index(images, Encoder(), cache, 2)
            pairs = read_pairs(labels, queries_dir, images)
            result = evaluate(images, cache, pairs, Encoder())
            self.assertEqual(result['metrics']['hit_at_1'], 1)
            self.assertEqual(result['metrics']['mrr_at_12'], 1)
            self.assertEqual([row['rank'] for row in result['queries']], [1, 1])

            (queries_dir / 'photo1.jpg').write_bytes((images_dir / 'coat.jpg').read_bytes())
            with self.assertRaisesRegex(ValueError, 'byte-identical'):
                read_pairs(labels, queries_dir, images)

    def test_rejects_missing_labelled_article(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery, queries = root / 'gallery', root / 'queries'
            gallery.mkdir()
            queries.mkdir()
            (gallery / 'coat.jpg').write_bytes(b'gallery')
            (queries / 'query.jpg').write_bytes(b'query')
            labels = root / 'labels.csv'
            labels.write_text('query_file,article_id\nquery.jpg,unknown\n')
            with self.assertRaisesRegex(ValueError, 'absent from the catalogue'):
                read_pairs(labels, queries, catalogue(gallery))

    def test_square_padding_is_applied_to_queries_and_matches_the_index(self):
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest('NumPy and Pillow are required for padded image evaluation')

        class Encoder:
            def open_image(self, path):
                with Image.open(path) as image:
                    return image.convert('RGB')

            def encode(self, items):
                if any(item.size != (224, 224) for item in items):
                    raise ValueError('Query and catalogue need the same square padding.')
                return np.asarray([[1., 0.] if item.getpixel((112, 112))[0] > 100
                                   else [0., 1.] for item in items], dtype='float32')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery, queries = root / 'gallery', root / 'queries'
            gallery.mkdir()
            queries.mkdir()
            Image.new('RGB', (30, 60), (255, 0, 0)).save(gallery / 'red.png')
            Image.new('RGB', (60, 30), (0, 0, 255)).save(gallery / 'blue.png')
            Image.new('RGB', (25, 50), (255, 0, 0)).save(queries / 'red_other_view.png')
            labels = root / 'labels.csv'
            labels.write_text('query_file,article_id\nred_other_view.png,red\n')
            images = catalogue(gallery)
            cache = root / 'padded.npz'
            save_index(images, Encoder(), cache, 2, preprocess='square-pad')
            pairs = read_pairs(labels, queries, images)
            result = evaluate(images, cache, pairs, Encoder(), preprocess='square-pad')
            self.assertEqual(result['preprocess'], 'square-pad')
            self.assertEqual(result['metrics']['hit_at_1'], 1)
            with self.assertRaisesRegex(ValueError, 'index is invalid'):
                evaluate(images, cache, pairs, Encoder(), preprocess='full')


if __name__ == '__main__':
    unittest.main()
