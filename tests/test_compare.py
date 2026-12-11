import unittest
from compare import Model, truth_for, distance, evaluate

class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.meta={'a':('Dress','Dress','Red'),'b':('Hoodie','Hoodie','Blue'),'c':('Dress 2','Dress','Black')}
        self.rows=[('2020-01-01','alice','a')]*3+[('2020-01-01','bob','b')]*5+[('2020-01-01','alice','c')]+[('2020-01-02','alice','b')]*20
        self.model=Model(self.rows,self.meta,'2020-01-02')
    def test_personalization_changes_top_item(self):
        self.assertEqual(self.model.recommend('alice','Personalized',k=1),['a'])
        self.assertEqual(self.model.recommend('bob','Personalized',k=1),['b'])
    def test_no_future_leakage(self):
        self.assertEqual(self.model.counts['b'],5)
    def test_no_history_falls_back_to_popularity(self):
        self.assertEqual(self.model.recommend('new','Personalized',k=3),self.model.recommend('new','Bestsellers',k=3))
    def test_zero_reranking_matches_personalized(self):
        for kind in ['Attribute diversity','Long-tail exposure','Combined']:
            self.assertEqual(self.model.recommend('alice',kind,0),self.model.recommend('alice','Personalized'))
    def test_distance_and_boundaries(self):
        self.assertEqual(distance(('Dress','Red'),('Dress','Black')),.5)
        self.assertEqual(truth_for(self.rows,'2020-01-02','2020-01-03')['alice'],{'b'})
    def test_unique_candidates_and_bounded_metrics(self):
        rec=self.model.recommend('alice','Combined',.4)
        self.assertEqual(len(rec),len(set(rec)))
        r,_=evaluate(self.model,{'alice':{'a'},'bob':{'b'}},'Combined',.4)
        for metric in ['recall','ndcg','coverage','tail_exposure','attribute_diversity']:
            self.assertTrue(0<=r[metric]<=1)
