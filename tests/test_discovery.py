import unittest
from discovery_evaluation import partition_targets,evaluate_segments
from rolling_evaluation import RollingModel

class DiscoveryTests(unittest.TestCase):
    def test_all_history_and_cutoff(self):
        parts=partition_targets({'old','new'}, {'old':'2019-01-01','new':'2020-09-16'}, '2020-09-16')
        self.assertEqual(parts,{'repeat':{'old'},'new':{'new'}})

    def test_denominators_and_reconciliation(self):
        rows=[('2020-09-01','u','a'),('2020-09-01','v','b')]
        model=RollingModel(rows,{},'2020-09-16')
        truth={'u':{'a','c'},'v':{'b'}}
        history={'u':{'a':'2020-09-01','c':'2020-09-17'},'v':{'b':'2020-09-01'}}
        r,_=evaluate_segments(model,truth,history,'2020-09-16','Bestsellers')
        self.assertEqual(r['segments']['repeat']['macro_recall'],1)
        self.assertEqual(r['segments']['new']['macro_recall'],0)
        self.assertEqual(r['segments']['new']['customers_with_targets'],1)
        self.assertEqual(r['segments']['new']['targets_absent_from_training_catalogue'],1)
        self.assertIsNone(r['segments']['new_no_recent_history']['macro_recall'])
        self.assertAlmostEqual(sum(r['overall_recall_contributions'].values()),r['overall_recall'])
        self.assertAlmostEqual(r['overall_recall'],.75)

if __name__=='__main__':unittest.main()
