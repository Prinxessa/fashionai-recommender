import unittest

from visual_experiment_summary import render


class ExperimentSummaryTests(unittest.TestCase):
    def test_aggregate_summary_excludes_product_details(self):
        retrieval = {
            'preprocess': 'square-pad',
            'metrics': {'query_count': 2, 'gallery_count': 3,
                        'hit_at_1': 0.5, 'hit_at_5': 1.0,
                        'hit_at_12': 1.0, 'mrr_at_12': 0.75},
            'queries': [{'query_file': 'secret_a.jpg', 'article_id': 'private-a', 'rank': 1},
                        {'query_file': 'secret_b.jpg', 'article_id': 'private-b', 'rank': 2}],
        }
        reliability = {
            'gallery_count': 3, 'positive_count': 2, 'negative_count': 1,
            'correct_top1_count': 1, 'overlapping_score_ranges': True,
            'top_score_auc_for_correct_top1': 0.54,
            'top_two_margin_auc_for_correct_top1': 0.68,
            'top_two_margin_auc_vs_wrong_product': 0.75,
            'top_two_margin_auc_vs_absent_product': 0.62,
            'positives': [{'photo': 'secret_a.jpg', 'expected_id': 'private-a', 'rank': 1},
                          {'photo': 'secret_b.jpg', 'expected_id': 'private-b', 'rank': 2}],
            'negatives': [{'photo': 'secret_negative.jpg', 'top_score': 0.8}],
        }
        report = render(retrieval, reliability)
        self.assertIn('50.0%', report)
        self.assertIn('0.540', report)
        self.assertIn('0.680', report)
        self.assertIn('0.750', report)
        self.assertIn('0.620', report)
        self.assertNotIn('private-', report)
        self.assertNotIn('secret_', report)
        reliability['positives'][0]['rank'] = 2
        with self.assertRaisesRegex(ValueError, 'ranks differ'):
            render(retrieval, reliability)
        reliability['positives'][0]['rank'] = 1
        retrieval['metrics']['hit_at_5'] = 0.5
        with self.assertRaisesRegex(ValueError, 'Hit@5'):
            render(retrieval, reliability)


if __name__ == '__main__':
    unittest.main()
