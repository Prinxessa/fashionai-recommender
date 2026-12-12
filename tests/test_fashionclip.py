import unittest

from fashionclip_evaluation import eligible_ids


class FashionCLIPPreparationTests(unittest.TestCase):
    def test_only_prior_window_articles_are_encoded(self):
        rows = [('2020-08-18', 'u', 'too_old'),
                ('2020-08-19', 'u', 'train'),
                ('2020-09-15', 'v', 'train_two'),
                ('2020-09-16', 'u', 'test')]
        self.assertEqual(eligible_ids(rows, ['2020-09-16']), ['train', 'train_two'])


if __name__ == '__main__':
    unittest.main()
