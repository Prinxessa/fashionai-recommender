import csv
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from brand_catalogue import FIELDS, read_brand_catalogue
from visual_search import catalogue, make_server, save_index


class BrandCatalogueTests(unittest.TestCase):
    def test_rejects_incomplete_duplicate_and_invalid_stock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'catalogue.csv'
            row = ['shoe', 'Everyday shoe', 'Footwear', 'Black / 39', 'Spring', '2',
                   '79.90', 'USD']
            def write(rows):
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(FIELDS)
                    writer.writerows(rows)

            write([row])
            with self.assertRaisesRegex(ValueError, 'exactly one row'):
                read_brand_catalogue(path, {'shoe', 'boot'})
            write([row, row])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                read_brand_catalogue(path, {'shoe'})
            write([row[:5] + ['-1'] + row[6:]])
            with self.assertRaisesRegex(ValueError, 'available_qty'):
                read_brand_catalogue(path, {'shoe'})
            write([row[:6] + ['NaN', 'USD']])
            with self.assertRaisesRegex(ValueError, 'price'):
                read_brand_catalogue(path, {'shoe'})
            write([row[:6] + ['79.90', 'usd']])
            with self.assertRaisesRegex(ValueError, 'currency'):
                read_brand_catalogue(path, {'shoe'})

    def test_search_excludes_out_of_stock_and_keeps_metadata(self):
        import numpy as np

        class Encoder:
            def open_image(self, source):
                return source.stem if isinstance(source, Path) else source.read()

            def encode(self, items):
                return np.asarray([[1., 0.] if item in ('shoe', b'query') else [0., 1.]
                                   for item in items], dtype='float32')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery = root / 'gallery'
            gallery.mkdir()
            (gallery / 'shoe.jpg').write_bytes(b'shoe')
            (gallery / 'boot.jpg').write_bytes(b'boot')
            (gallery / 'hat.jpg').write_bytes(b'hat')
            images = catalogue(gallery)
            cache = root / 'index.npz'
            save_index(images, Encoder(), cache, 3)
            products = root / 'products.csv'
            with products.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                writer.writerow(['shoe', 'Shoe', 'Footwear', 'Black / 39', 'Spring',
                                 '0', '80', 'USD'])
                writer.writerow(['boot', 'Boot', 'Footwear', 'Brown / 40', 'Autumn',
                                 '3', '90.50', 'USD'])
                writer.writerow(['hat', 'Hat', 'Accessories', 'Black', 'Autumn',
                                 '5', '20', 'USD'])
            server = make_server(images, cache, {}, 'cpu', 0, Encoder(),
                                 brand_catalogue=products)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}'
                with urllib.request.urlopen(base + '/categories', timeout=5) as response:
                    self.assertEqual(json.load(response),
                                     {'categories': ['Accessories', 'Footwear']})
                request = urllib.request.Request(base + '/search', data=b'query',
                           headers={'Content-Type': 'image/jpeg'}, method='POST')
                with urllib.request.urlopen(request, timeout=5) as response:
                    result = json.load(response)
                self.assertEqual([item['id'] for item in result['results']], ['boot', 'hat'])
                self.assertEqual(result['results'][0]['price'], '90.50')
                request = urllib.request.Request(base + '/search?category=Accessories',
                          data=b'query', headers={'Content-Type': 'image/jpeg'}, method='POST')
                with urllib.request.urlopen(request, timeout=5) as response:
                    self.assertEqual([row['id'] for row in json.load(response)['results']],
                                     ['hat'])
                request = urllib.request.Request(base + '/search?category=Unknown',
                          data=b'query', headers={'Content-Type': 'image/jpeg'}, method='POST')
                with self.assertRaises(urllib.error.HTTPError) as invalid:
                    urllib.request.urlopen(request, timeout=5)
                self.assertEqual(invalid.exception.code, 400)
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(base + '/image/shoe', timeout=5)
                self.assertEqual(caught.exception.code, 404)
                with urllib.request.urlopen(base + '/image/boot', timeout=5) as response:
                    self.assertEqual(response.read(), b'boot')
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            with self.assertRaisesRegex(ValueError, 'fresh evaluation'):
                make_server(images, cache, {}, 'cpu', 0, Encoder(),
                            brand_catalogue=products, policy=root / 'old-policy.json')


if __name__ == '__main__':
    unittest.main()
