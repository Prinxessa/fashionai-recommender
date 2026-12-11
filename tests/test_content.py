import unittest

from content_evaluation import ContentModel
from neighbor_budget_evaluation import evaluate_budgets


class ContentTests(unittest.TestCase):
    def test_text_suggestion_filters_only_earlier_purchases(self):
        cutoff = '2020-09-16'
        rows = [('2020-09-10', 'u', 'a'),
                ('2020-09-10', 'v', 'b'),
                ('2020-09-10', 'w', 'c')]
        history = {'u': {'a': '2020-09-10', 'b': '2020-09-18'}}
        texts = {'a': 'black wool coat', 'b': 'black wool jacket', 'c': 'blue cotton skirt'}
        model = ContentModel(rows, {}, cutoff, history, texts, candidate_limit=3)
        recommendation = model.recommend_with_sources('u', 12, 3)
        self.assertEqual(recommendation[0], ('b', 'text_similarity'))
        self.assertNotIn('a', [item for item, _ in recommendation])
        self.assertEqual(len(recommendation), len({item for item, _ in recommendation}))
        scores = evaluate_budgets(model, {'u': {'b'}}, history, cutoff,
                                  source_label='text_similarity')
        self.assertEqual(scores['3']['new_hits'], 1)
        self.assertGreater(scores['3']['neighbor_slot_share'], 0)

    def test_cold_start_falls_back_to_popularity(self):
        model = ContentModel([('2020-09-10', 'v', 'b')], {}, '2020-09-16', {},
                             {'b': 'blue skirt'}, candidate_limit=1)
        self.assertEqual(model.recommend_with_sources('new', 12, 12),
                         [('b', 'popular_fallback')])


if __name__ == '__main__':
    unittest.main()
