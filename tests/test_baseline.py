import csv
import math
import tempfile
import unittest
from datetime import date
from pathlib import Path
from fashionai import evaluate, metrics, transactions, selected


class BaselineTests(unittest.TestCase):
    def test_hand_calculated_metrics(self):
        recall, ndcg = metrics(['a', 'b'], {'b', 'c'}, 2)
        self.assertEqual(recall, 0.5)
        self.assertAlmostEqual(ndcg, (1 / math.log2(3)) / (1 + 1 / math.log2(3)))

    def test_duplicates_do_not_inflate_scores(self):
        self.assertEqual(metrics(['a', 'a'], {'a'}, 2), (1, 1))

    def test_split_excludes_future_and_retains_unseen_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'transactions.csv'
            rows = [('2020-01-01', 'u', '0001'), ('2020-01-02', 'u', '0001'),
                    ('2020-01-03', 'u', '0001'), ('2020-01-03', 'u', '9999'),
                    ('2020-01-04', 'v', '9999'), ('2020-01-05', 'u', '8888')]
            with path.open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t_dat', 'customer_id', 'article_id'])
                w.writerows(rows)
            result = evaluate(path, date(2020, 1, 3), 2, 2, 1, 100)
            self.assertEqual(result['training_rows'], 2)
            self.assertEqual(result['test_rows'], 3)
            self.assertEqual(result['recommendations'][0]['article_id'], '0001')
            self.assertEqual(result['recall_at_k'], 0.25)
            self.assertAlmostEqual(result['unseen_target_fraction'], 2 / 3)
            self.assertEqual(result['groups']['no_recent_history']['customers'], 1)

    def test_invalid_schema_is_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.csv'
            path.write_text('wrong,column\nx,y\n')
            with self.assertRaisesRegex(ValueError, 'columns'):
                list(transactions(path))

    def test_sampling_is_repeatable(self):
        self.assertEqual(selected('customer-a', 10), selected('customer-a', 10))
        self.assertTrue(selected('customer-a', 100))


if __name__ == '__main__':
    unittest.main()
