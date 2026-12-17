import csv
import gzip
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from abo_pilot import candidates, choose, image_paths, materialize
from abo_footwear_gallery import prepare as prepare_footwear_gallery
from visual_evaluation import read_pairs
from visual_search import catalogue


class ABOPilotTests(unittest.TestCase):
    def test_interrupted_download_resumes_without_refetching_saved_images(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'pilot'
            selection = [(f'ITEM{i:02d}', f'aa/{i}a.jpg', f'aa/{i}b.jpg', 'DRESS')
                         for i in range(12)]
            calls = []
            failed = False

            def fetch(path):
                nonlocal failed
                calls.append(path)
                if len(calls) == 3 and not failed:
                    failed = True
                    raise TimeoutError('network stalled')
                number = int(Path(path).stem[:-1])
                buffer = io.BytesIO()
                Image.new('RGB', (8, 8), (number * 10, 30 if path.endswith('a.jpg') else 80, 10)).save(buffer, 'JPEG')
                return buffer.getvalue()

            with self.assertRaises(TimeoutError):
                materialize(selection, {'ITEM00', 'ITEM01'}, output, fetch)
            self.assertEqual(len(list((output / 'gallery').glob('*.jpg'))), 1)
            calls.clear()
            self.assertEqual(materialize(selection, {'ITEM00', 'ITEM01'}, output, fetch), 2)
            self.assertEqual(len(calls), 12)
            self.assertEqual(len(read_pairs(output / 'visual_pairs.csv', output / 'queries',
                                            catalogue(output / 'gallery'))), 2)

    def test_metadata_selection_and_separate_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / 'images.csv.gz'
            with gzip.open(metadata, 'wt', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('image_id', 'height', 'width', 'path'))
                for i in range(12):
                    writer.writerow((f'main{i}', 100, 100, f'aa/{i}a.jpg'))
                    writer.writerow((f'other{i}', 100, 100, f'aa/{i}b.jpg'))
            listings = root / 'abo-listings.tar'
            lines = [json.dumps({'item_id': f'DRESS{i:05d}',
                    'product_type': [{'value': 'DRESS'}], 'main_image_id': f'main{i}',
                    'other_image_id': [f'other{i}']}) for i in range(12)]
            lines.append(json.dumps({'item_id': 'CHAIR123', 'product_type': [{'value': 'CHAIR'}],
                                     'main_image_id': 'main0', 'other_image_id': ['other0']}))
            for ident, product_type in [('DRAWER123', 'DRESSER'),
                                        ('CONDIMENT123', 'SALAD_DRESSING'),
                                        ('BANDAGE123', 'WOUND_DRESSING')]:
                lines.append(json.dumps({'item_id': ident,
                    'product_type': [{'value': product_type}], 'main_image_id': 'main0',
                    'other_image_id': ['other0']}))
            contents = gzip.compress(('\n'.join(lines) + '\n').encode())
            with tarfile.open(listings, 'w') as archive:
                info = tarfile.TarInfo('listings/metadata/listings_0.json.gz')
                info.size = len(contents)
                archive.addfile(info, io.BytesIO(contents))
                # The official archive also uses hexadecimal names a through f.
                extra = gzip.compress((json.dumps({'item_id': 'CHAIRABC',
                    'product_type': [{'value': 'CHAIR'}]}) + '\n').encode())
                info = tarfile.TarInfo('listings/metadata/listings_f.json.gz')
                info.size = len(extra)
                archive.addfile(info, io.BytesIO(extra))
            items = candidates(listings, image_paths(metadata))
            self.assertEqual(len(items), 12)
            selection, query_ids = choose(items, 12, 2)

            # Genuine encoded JPEGs, with alternate bytes per item.
            from PIL import Image
            def fake_fetch(path):
                number = int(Path(path).stem[0])
                color = (number * 15, 20 if path.endswith('a.jpg') else 40, 80)
                buffer = io.BytesIO()
                Image.new('RGB', (8, 8), color).save(buffer, format='JPEG')
                return buffer.getvalue()

            output = root / 'pilot'
            self.assertEqual(materialize(selection, query_ids, output, fake_fetch), 2)
            pairs = read_pairs(output / 'visual_pairs.csv', output / 'queries',
                               catalogue(output / 'gallery'))
            self.assertEqual(len(pairs), 2)
            with self.assertRaisesRegex(ValueError, 'already has a completed pilot'):
                materialize(selection, query_ids, output, fake_fetch)

    def test_footwear_gallery_excludes_dresser_without_copying_photos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot = root / 'pilot'
            gallery = pilot / 'gallery'
            gallery.mkdir(parents=True)
            (gallery / 'SHOE1.jpg').write_bytes(b'shoe')
            (gallery / 'DRAWER1.jpg').write_bytes(b'drawer')
            (pilot / 'plan.json').write_text(json.dumps({'selection': [
                ['SHOE1', 'aa/1.jpg', 'aa/2.jpg', 'SHOES'],
                ['DRAWER1', 'aa/3.jpg', 'aa/4.jpg', 'DRESSER']]}))
            output = root / 'footwear'
            self.assertEqual(prepare_footwear_gallery(pilot, output), (1, 1))
            self.assertEqual(set(catalogue(output)), {'SHOE1'})
            self.assertTrue((output / 'SHOE1.jpg').is_symlink())
            self.assertEqual(prepare_footwear_gallery(pilot, output), (1, 1))
            (output / 'unexpected.jpg').write_bytes(b'unexpected')
            with self.assertRaisesRegex(ValueError, 'unexpected files'):
                prepare_footwear_gallery(pilot, output)


if __name__ == '__main__':
    unittest.main()
