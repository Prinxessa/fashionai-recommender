import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brand_catalogue import FIELDS, read_brand_catalogue
from brand_retrieval_evaluation import evaluate, read_brand_pairs
from visual_search import catalogue, save_index


class BrandRetrievalEvaluationTests(unittest.TestCase):
    def test_category_and_availability_match_the_brand_demo(self):
        class Encoder:
            def open_image(self, source):
                return source.name

            def encode(self, items):
                embeddings = {'shoe.jpg': [1., 0.], 'dress.jpg': [0., 1.],
                              'soldout.jpg': [0.5, 0.5],
                              'q_shoe.jpg': [0.6, 0.8], 'q_dress.jpg': [0., 1.]}
                return np.asarray([embeddings[item] for item in items], dtype='float32')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir, query_dir = root / 'images', root / 'queries'
            images_dir.mkdir()
            query_dir.mkdir()
            for name in ('shoe.jpg', 'dress.jpg', 'soldout.jpg'):
                (images_dir / name).write_bytes(name.encode())
            for name in ('q_shoe.jpg', 'q_dress.jpg'):
                (query_dir / name).write_bytes(name.encode())
            images = catalogue(images_dir)
            cache = root / 'index.npz'
            save_index(images, Encoder(), cache, 3)
            products_path = root / 'products.csv'
            with products_path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                for ident, category, qty in (('shoe', 'Footwear', 2),
                                             ('dress', 'Dresses', 4),
                                             ('soldout', 'Footwear', 0)):
                    writer.writerow((ident, ident, category, 'Black', 'Spring', qty, 80, 'USD'))
            products = read_brand_catalogue(products_path, set(images))
            labels = root / 'labels.csv'

            def write(rows):
                with labels.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('query_file', 'article_id', 'selected_category'))
                    writer.writerows(rows)

            write((('q_shoe.jpg', 'shoe', 'Footwear'),
                   ('q_dress.jpg', 'dress', '')))
            pairs = read_brand_pairs(labels, query_dir, images, products)
            result = evaluate(images, cache, products, pairs, Encoder())
            self.assertEqual(result['metrics']['gallery_count'], 2)
            self.assertEqual(result['metrics']['hit_at_1'], 1.0)
            self.assertEqual(result['queries'][0]['candidate_count'], 1)
            self.assertEqual(result['queries'][0]['top_article_ids'], ['shoe'])
            self.assertEqual(result['queries'][1]['candidate_count'], 2)
            self.assertEqual(result['by_selection']['Footwear']['query_count'], 1)
            self.assertEqual(result['by_selection']['Footwear']['gallery_count'], 1)
            self.assertEqual(result['by_selection']['']['gallery_count'], 2)

            write((('q_shoe.jpg', 'shoe', ''),))
            unfiltered = evaluate(images, cache, products,
                                  read_brand_pairs(labels, query_dir, images, products), Encoder())
            self.assertEqual(unfiltered['metrics']['hit_at_1'], 0.0)
            self.assertEqual(unfiltered['queries'][0]['top_article_ids'], ['dress', 'shoe'])

            write((('q_shoe.jpg', 'soldout', 'Footwear'),))
            with self.assertRaisesRegex(ValueError, 'out of stock'):
                read_brand_pairs(labels, query_dir, images, products)
            write((('q_shoe.jpg', 'shoe', 'Dresses'),))
            with self.assertRaisesRegex(ValueError, 'outside selected category'):
                read_brand_pairs(labels, query_dir, images, products)
            write((('q_shoe.jpg', 'shoe', 'Unknown'),))
            with self.assertRaisesRegex(ValueError, 'Unknown available category'):
                read_brand_pairs(labels, query_dir, images, products)
            labels.write_text('query_file,article_id,selected_category\nq_shoe.jpg,shoe,,extra\n')
            with self.assertRaisesRegex(ValueError, 'changed during validation'):
                read_brand_pairs(labels, query_dir, images, products)


if __name__ == '__main__':
    unittest.main()
