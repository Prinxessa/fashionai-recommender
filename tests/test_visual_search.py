import tempfile
import unittest
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from visual_search import catalogue, manifest, rank, save_index, load_index, make_server


class VisualSearchTests(unittest.TestCase):
    def test_catalogue_rejects_duplicate_ids_and_ignores_non_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'one.jpg').write_bytes(b'first')
            (folder / 'note.txt').write_text('ignored')
            self.assertEqual(set(catalogue(folder)), {'one'})
            (folder / 'sub').mkdir()
            (folder / 'sub/one.png').write_bytes(b'second')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                catalogue(folder)

    def test_manifest_changes_when_image_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'coat.png'
            path.write_bytes(b'first')
            before = manifest(catalogue(Path(tmp)))
            path.write_bytes(b'different bytes')
            self.assertNotEqual(before, manifest(catalogue(Path(tmp))))

    def test_ranking_and_index_invalidation(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('NumPy is required for the image index')
        class Encoder:
            def open_image(self, path):
                return path.stem
            def encode(self, items):
                return np.array([[1., 0.] if item == 'jacket' else [0., 1.]
                                 for item in items], dtype='float32')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'images'
            folder.mkdir()
            (folder / 'jacket.jpg').write_bytes(b'jacket')
            (folder / 'skirt.jpg').write_bytes(b'skirt')
            images = catalogue(folder)
            cache = Path(tmp) / 'index.npz'
            save_index(images, Encoder(), cache, 2)
            ids, vectors = load_index(images, cache)
            self.assertEqual(rank(ids, vectors, [1., 0.])[0][0], 'jacket')
            (folder / 'skirt.jpg').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Image folder changed'):
                load_index(catalogue(folder), cache)

    def test_local_page_upload_and_image_route(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('NumPy is required for the image index')
        class Encoder:
            def open_image(self, source):
                return source.stem if isinstance(source, Path) else source.read()
            def encode(self, items):
                return np.array([[1., 0.] if item in ('jacket', b'query')
                                 else [0., 1.] for item in items], dtype='float32')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'images'
            folder.mkdir()
            (folder / 'jacket.jpg').write_bytes(b'jacket')
            (folder / 'skirt.jpg').write_bytes(b'skirt')
            images = catalogue(folder)
            cache = Path(tmp) / 'index.npz'
            save_index(images, Encoder(), cache, 2)
            server = make_server(images, cache, {'jacket': 'Jacket'}, 'cpu', 0, Encoder())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with urllib.request.urlopen(base + '/', timeout=5) as response:
                    self.assertIn(b'Find the look', response.read())
                request = urllib.request.Request(base + '/search', data=b'query',
                           headers={'Content-Type': 'image/jpeg'}, method='POST')
                with urllib.request.urlopen(request, timeout=5) as response:
                    result = json.load(response)
                self.assertEqual(result['results'][0], {'id': 'jacket', 'name': 'Jacket'})
                with urllib.request.urlopen(base + '/image/jacket', timeout=5) as response:
                    self.assertEqual(response.read(), b'jacket')
                bad = urllib.request.Request(base + '/search', data=b'query',
                           headers={'Content-Type': 'text/plain'}, method='POST')
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(bad, timeout=5)
                self.assertEqual(caught.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
