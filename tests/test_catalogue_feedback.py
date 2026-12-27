import csv
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from brand_catalogue import FIELDS
from catalogue_feedback import export_review_csv, summarize_gaps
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
                self.assertEqual(summary['reviewed_groups']['needs_review'], 2)
                self.assertEqual(summary['requests'][0]['count'], 2)
                self.assertEqual(summary['requests'][0]['description'], 'red wide-leg trousers')
                self.assertEqual(summary['requests'][0]['review']['status'], 'needs_review')
                ident = summary['requests'][0]['id']

                def review(request_id, status, article_id='', origin=None):
                    headers = {'Content-Type': 'application/json'}
                    if origin:
                        headers['Origin'] = origin
                    request = urllib.request.Request(base + '/review', method='POST',
                        data=json.dumps({'id': request_id, 'status': status,
                                         'article_id': article_id}).encode(), headers=headers)
                    return urllib.request.urlopen(request, timeout=5)

                with review(ident, 'possible_gap') as response:
                    self.assertTrue(json.load(response)['recorded'])
                with urllib.request.urlopen(base + '/insights.json', timeout=5) as response:
                    self.assertEqual(json.load(response)['requests'][0]['review']['status'],
                                     'possible_gap')
                for request_id, status, article_id, origin in (
                    ('unknown', 'possible_gap', '', None),
                    (ident, 'catalogue_match', 'unknown', None),
                    (ident, 'possible_gap', 'shoe', None),
                    (ident, 'catalogue_match', 'shoe', 'https://other.example')):
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        review(request_id, status, article_id, origin)
                    self.assertEqual(caught.exception.code, 400)
                with review(ident, 'catalogue_match', 'shoe') as response:
                    self.assertTrue(json.load(response)['recorded'])
                with urllib.request.urlopen(base + '/insights.json', timeout=5) as response:
                    reviewed = json.load(response)['requests'][0]['review']
                self.assertEqual((reviewed['status'], reviewed['article_id']),
                                 ('catalogue_match', 'shoe'))
                self.assertTrue(summarize_gaps(log, set())['requests'][0]['review']['stale'])
                self.assertEqual(summarize_gaps(log, set())['reviewed_groups']['needs_review'], 2)
                with urllib.request.urlopen(base + '/insights.csv', timeout=5) as response:
                    self.assertIn('text/csv', response.headers['Content-Type'])
                    exported = list(csv.DictReader(response.read().decode('utf-8-sig').splitlines()))
                self.assertEqual(len(exported), 2)
                self.assertEqual(exported[0]['submission_count'], '2')
                self.assertEqual(exported[0]['manual_status'], 'catalogue_match')
                self.assertEqual(exported[0]['matched_article_id'], 'shoe')
                self.assertEqual(exported[0]['requires_recheck'], 'no')
                self.assertNotIn(b'private image bytes', log.read_bytes())
                with urllib.request.urlopen(base + '/insights', timeout=5) as response:
                    page = response.read()
                    self.assertIn(b'not verified demand', page)
                    self.assertIn(b'Possible assortment gap', page)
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

    def test_review_export_escapes_spreadsheet_formulas(self):
        summary = {'requests': [{'category': '+Footwear', 'description': '=HYPERLINK("x")',
                                 'count': 1, 'review': {'status': 'possible_gap',
                                                        'article_id': ''}}]}
        exported = list(csv.DictReader(export_review_csv(summary).decode('utf-8-sig').splitlines()))
        self.assertEqual(exported[0]['category'], "'+Footwear")
        self.assertEqual(exported[0]['description'], "'=HYPERLINK(\"x\")")


if __name__ == '__main__':
    unittest.main()
