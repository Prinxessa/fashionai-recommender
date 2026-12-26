import csv
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from brand_catalogue import FIELDS
from visual_search import catalogue, make_server, save_index


class CatalogueFeedbackTests(unittest.TestCase):
    def test_explicit_requests_aggregate_without_storing_photos(self):
        import numpy as np

        class Encoder:
            def open_image(self, source):
                return source.stem if isinstance(source, Path) else source.read()

            def encode(self, items):
                return np.asarray([[1., 0.] if item == 'shoe' else [0., 1.]
                                   for item in items], dtype='float32')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery = root / 'gallery'
            gallery.mkdir()
            (gallery / 'shoe.jpg').write_bytes(b'private image bytes')
            images = catalogue(gallery)
            cache = root / 'index.npz'
            save_index(images, Encoder(), cache, 1)
            products = root / 'products.csv'
            with products.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                writer.writerow(['shoe', 'Shoe', 'Footwear', 'Black / 39', 'Spring',
                                 '2', '80', 'USD'])
            log = root / 'private' / 'requests.jsonl'
            server = make_server(images, cache, {}, 'cpu', 0, Encoder(),
                                 brand_catalogue=products, feedback_log=log)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with urllib.request.urlopen(base, timeout=5) as response:
                    self.assertIn(b"Couldn't find what you wanted?", response.read())

                def submit(category, description, origin=None):
                    headers = {'Content-Type': 'application/json'}
                    if origin:
                        headers['Origin'] = origin
                    request = urllib.request.Request(base + '/feedback', method='POST',
                        data=json.dumps({'category': category,
                                         'description': description}).encode(),
                        headers=headers)
                    return urllib.request.urlopen(request, timeout=5)

                for description in ('Red wide-leg trousers', 'red  wide-leg  trousers'):
                    with submit('Footwear', description) as response:
                        self.assertTrue(json.load(response)['recorded'])
                with submit('Other / not carried', 'linen dress') as response:
                    self.assertTrue(json.load(response)['recorded'])
                with urllib.request.urlopen(base + '/insights.json', timeout=5) as response:
                    summary = json.load(response)
                self.assertEqual(summary['total'], 3)
                self.assertEqual(summary['requests'][0]['count'], 2)
                self.assertEqual(summary['requests'][0]['description'], 'red wide-leg trousers')
                self.assertNotIn(b'private image bytes', log.read_bytes())
                with urllib.request.urlopen(base + '/insights', timeout=5) as response:
                    self.assertIn(b'not verified demand', response.read())
                for category, description, origin in (
                    ('Other', 'missing hat', None), ('Footwear', 'x', None),
                    ('Footwear', 'missing shoe', 'https://other.example')):
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        submit(category, description, origin)
                    self.assertEqual(caught.exception.code, 400)
                self.assertEqual(len(log.read_text().splitlines()), 3)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            with self.assertRaisesRegex(ValueError, 'requires a brand catalogue'):
                make_server(images, cache, {}, 'cpu', 0, Encoder(), feedback_log=log)


if __name__ == '__main__':
    unittest.main()
