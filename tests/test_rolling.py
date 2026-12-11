import unittest
from rolling_evaluation import RollingModel

class RepeatTests(unittest.TestCase):
    def test_recency_unique_fill_and_future_exclusion(self):
        rows = [('2020-08-20','u','a'), ('2020-08-21','u','b'),
                ('2020-08-22','u','a'), ('2020-08-22','v','c'),
                ('2020-08-26','u','future')]
        model = RollingModel(rows, {}, '2020-08-26')
        self.assertEqual(model.recommend('u','Recent repeats',k=3), ['a','b','c'])
        self.assertNotIn('future',model.counts)
        self.assertEqual(model.recommend('new','Recent repeats'), model.recommend('new','Bestsellers'))

    def test_out_of_order_rows_and_window_boundary(self):
        rows = [('2020-08-24','u','b'), ('2020-07-28','u','old'),
                ('2020-08-23','u','a'), ('2020-08-01','u','b')]
        model = RollingModel(rows, {}, '2020-08-26')
        self.assertEqual(model.recommend('u','Recent repeats'), ['b','a'])

if __name__ == '__main__':
    unittest.main()
