import csv
import tempfile
import unittest
from pathlib import Path

from brand_catalogue import FIELDS
from brand_pilot_prepare import LABEL_FIELDS, prepare


class BrandPilotPrepareTests(unittest.TestCase):
    def test_unlabelled_templates_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, queries, output = (root / part for part in ('images', 'queries', 'private'))
            images.mkdir()
            queries.mkdir()
            (images / 'shoe002.jpg').write_bytes(b'gallery 2')
            (images / 'shoe001.png').write_bytes(b'gallery 1')
            (queries / 'side.jpg').write_bytes(b'separate view')
            products, labels = prepare(images, queries, output)
            with products.open(newline='') as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], list(FIELDS))
            self.assertEqual([row[0] for row in rows[1:]], ['shoe001', 'shoe002'])
            self.assertTrue(all(not field for row in rows[1:] for field in row[1:]))
            with labels.open(newline='') as stream:
                self.assertEqual(list(csv.reader(stream)),
                                 [list(LABEL_FIELDS), ['side.jpg', '', '']])
            products.write_text('manually edited')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                prepare(images, queries, output)
            self.assertEqual(products.read_text(), 'manually edited')

    def test_reject_copied_and_nested_queries_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, queries, output = (root / part for part in ('images', 'queries', 'private'))
            images.mkdir()
            queries.mkdir()
            (images / 'shoe.jpg').write_bytes(b'same')
            copied = queries / 'copy.jpg'
            copied.write_bytes(b'same')
            with self.assertRaisesRegex(ValueError, 'copies a catalogue photo'):
                prepare(images, queries, output)
            self.assertFalse(output.exists())
            copied.unlink()
            nested = queries / 'nested'
            nested.mkdir()
            (nested / 'side.jpg').write_bytes(b'new')
            with self.assertRaisesRegex(ValueError, 'directly in the folder'):
                prepare(images, queries, output)
            self.assertFalse(output.exists())

    def test_can_prepare_catalogue_before_queries_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery = root / 'images'
            gallery.mkdir()
            (gallery / 'shoe.jpg').write_bytes(b'photo')
            products, labels = prepare(gallery, None, root / 'private')
            self.assertTrue(products.is_file())
            self.assertIsNone(labels)
            products.write_text('manually edited')
            queries = root / 'queries'
            queries.mkdir()
            (queries / 'side.jpg').write_bytes(b'separate view')
            _, labels = prepare(gallery, queries, root / 'private', labels_only=True)
            self.assertTrue(labels.is_file())
            self.assertEqual(products.read_text(), 'manually edited')


if __name__ == '__main__':
    unittest.main()
