import tempfile
import unittest
import json
import hashlib
import io
import threading
import urllib.error
import urllib.request
from pathlib import Path

from visual_search import (catalogue, manifest, rank, save_index, load_index,
                           make_server, crop_image, load_selective_policy)


class VisualSearchTests(unittest.TestCase):
    def test_selective_demo_abstains_on_close_scores_and_checks_index(self):
        import numpy as np

        class Encoder:
            def open_image(self, source):
                return source.stem if isinstance(source, Path) else source.read()

            def encode(self, items):
                return np.asarray([[1., 0.] if item in ('shoe', b'clear')
                                   else [0., 1.] if item == 'boot' else [.7, .7]
                                   for item in items], dtype='float32')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery = root / 'gallery'
            gallery.mkdir()
            (gallery / 'shoe.jpg').write_bytes(b'shoe')
            (gallery / 'boot.jpg').write_bytes(b'boot')
            images = catalogue(gallery)
            cache = root / 'index.npz'
            save_index(images, Encoder(), cache, 2)
            policy = root / 'policy.json'
            data = {'cutoff': .1, 'index_sha256': hashlib.sha256(cache.read_bytes()).hexdigest(),
                    'development_sha256': 'a' * 64}
            policy.write_text(json.dumps(data))
            self.assertEqual(load_selective_policy(policy, cache, 2), .1)
            server = make_server(images, cache, {}, 'cpu', 0, Encoder(), policy=policy)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}'
                with urllib.request.urlopen(base, timeout=5) as response:
                    self.assertIn(b'Experimental selective mode', response.read())
                for query, decision, result_count in ((b'clear', 'ranked', 2),
                                                       (b'ambiguous', 'no_clear_match', 0)):
                    request = urllib.request.Request(base + '/search', data=query,
                               headers={'Content-Type': 'image/jpeg'}, method='POST')
                    with urllib.request.urlopen(request, timeout=5) as response:
                        result = json.load(response)
                    self.assertEqual(result['decision'], decision)
                    self.assertEqual(len(result['results']), result_count)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            data['index_sha256'] = 'b' * 64
            policy.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'different image index'):
                make_server(images, cache, {}, 'cpu', 0, Encoder(), policy=policy)

    def test_selected_region_and_invalid_boxes(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('Pillow is required to crop a photo')
        image = Image.new('RGB', (100, 100), 'red')
        image.paste('blue', (50, 0, 100, 100))
        cropped = crop_image(image, '[0.5, 0, 1, 1]')
        self.assertEqual(cropped.size, (50, 100))
        self.assertEqual(cropped.getpixel((25, 50)), (0, 0, 255))
        for box in ('[0,0,0,1]', '[0,0,1,1.1]', '[0,0,0.01,1]',
                    '[0,0,1,"x"]', '[0,0,1,NaN]', '{}'):
            with self.subTest(box=box), self.assertRaisesRegex(ValueError, 'valid area'):
                crop_image(image, box)

    def test_selected_region_changes_search_result(self):
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest('Pillow and NumPy are required for the search test')

        class Encoder:
            def open_image(self, source):
                with Image.open(source) as image:
                    return image.convert('RGB')

            def encode(self, items):
                return np.asarray([[1., 0.] if image.getpixel(
                    (image.width // 2, image.height // 2))[0] > 200 else [0., 1.]
                    for image in items], dtype='float32')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery = root / 'gallery'
            gallery.mkdir()
            Image.new('RGB', (100, 100), 'red').save(gallery / 'red.jpg')
            Image.new('RGB', (100, 100), 'blue').save(gallery / 'blue.jpg')
            upload = Image.new('RGB', (100, 100), 'red')
            upload.paste('blue', (60, 0, 100, 100))
            buffer = io.BytesIO()
            upload.save(buffer, format='PNG')
            images = catalogue(gallery)
            cache = root / 'index.npz'
            save_index(images, Encoder(), cache, 2)
            server = make_server(images, cache, {}, 'cpu', 0, Encoder())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}/search'
                def search(box=None):
                    headers = {'Content-Type': 'image/png'}
                    if box is not None:
                        headers['X-Crop-Box'] = box
                    request = urllib.request.Request(base, data=buffer.getvalue(),
                                                     headers=headers, method='POST')
                    with urllib.request.urlopen(request, timeout=5) as response:
                        return json.load(response)

                self.assertEqual(search()['results'][0]['id'], 'red')
                cropped = search('[0.7,0,1,1]')
                self.assertEqual(cropped['mode'], 'selected')
                self.assertEqual(cropped['results'][0]['id'], 'blue')
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    search('[0.9,0,0.9,1]')
                self.assertEqual(caught.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_padded_index_cannot_be_used_as_full_photo_index(self):
        import numpy as np
        from PIL import Image

        class Encoder:
            def open_image(self, path):
                return Image.open(path).convert('RGB')

            def encode(self, items):
                return np.asarray([[1., 0.] for _ in items], dtype='float32')

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (60, 120), 'blue').save(root / 'item.jpg')
            images = catalogue(root)
            cache = root / 'square.npz'
            save_index(images, Encoder(), cache, 1, 'square-pad')
            self.assertEqual(load_index(images, cache, 'square-pad')[0], ['item'])
            with self.assertRaisesRegex(ValueError, 'index is invalid'):
                load_index(images, cache)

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
