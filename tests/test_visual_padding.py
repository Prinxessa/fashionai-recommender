import unittest

from visual_search import pad_square


class PaddingTests(unittest.TestCase):
    def test_tall_image_keeps_both_ends_and_white_border(self):
        from PIL import Image
        image = Image.new('RGB', (50, 200), 'blue')
        image.paste('red', (0, 0, 50, 20))
        image.paste('green', (0, 180, 50, 200))
        padded = pad_square(image)
        self.assertEqual(padded.size, (224, 224))
        self.assertEqual(padded.getpixel((0, 112)), (255, 255, 255))
        self.assertGreater(padded.getpixel((112, 10))[0], 200)
        self.assertGreater(padded.getpixel((112, 210))[1], 100)


if __name__ == '__main__':
    unittest.main()
