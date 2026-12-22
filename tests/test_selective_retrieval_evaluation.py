import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from selective_retrieval_evaluation import evaluate


def report(prefix, margins):
    positives = [{'photo': f'q_{prefix}{i}.jpg', 'expected_id': f'{prefix}{i}',
                  'rank': rank, 'top_two_margin': margin}
                 for i, (rank, margin) in enumerate(margins[:2])]
    negatives = [{'photo': f'{prefix}absent.jpg',
                  'top_two_margin': margins[2][1]}]
    return {'index_sha256': 'same-index', 'gallery_count': 3,
            'positive_count': 2, 'negative_count': 1,
            'positives': positives, 'negatives': negatives}


class SelectiveEvaluationTests(unittest.TestCase):
    def test_threshold_is_selected_on_development_only(self):
        dev = report('dev', [(1, .8), (2, .4), (None, .6)])
        test = report('test', [(1, .7), (2, .5), (None, .9)])
        result = evaluate(dev, test, 0.0)
        self.assertEqual(result['cutoff'], .6)
        self.assertEqual(result['development']['accepted_correct'], 1)
        self.assertEqual(result['development']['accepted_absent'], 0)
        self.assertEqual(result['test']['accepted_correct'], 1)
        self.assertEqual(result['test']['accepted_wrong'], 0)
        self.assertEqual(result['test']['accepted_absent'], 1)
        self.assertEqual(result['test']['coverage'], 2 / 3)
        test['negatives'][0]['top_two_margin'] = .1
        self.assertEqual(evaluate(dev, test, 0.0)['cutoff'], .6)

    def test_reject_all_when_no_safe_development_cutoff(self):
        dev = report('dev', [(1, .5), (2, .9), (None, .8)])
        test = report('test', [(1, .5), (2, .2), (None, .1)])
        result = evaluate(dev, test, 0)
        self.assertEqual(result['cutoff'], .9)
        self.assertEqual(result['development']['accepted_total'], 0)
        self.assertIsNone(result['development']['accepted_precision'])

    def test_rejects_reused_products_and_inconsistent_index(self):
        dev = report('dev', [(1, .8), (2, .4), (None, .6)])
        test = report('test', [(1, .7), (2, .5), (None, .9)])
        bad = copy.deepcopy(test)
        bad['positives'][0]['expected_id'] = 'dev0'
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            evaluate(dev, bad)
        bad = copy.deepcopy(test)
        bad['index_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'same gallery'):
            evaluate(dev, bad)
        with self.assertRaisesRegex(ValueError, 'must be in'):
            evaluate(dev, test, 1.2)

    def test_cli_freezes_policy_before_test_and_rejects_changed_development(self):
        script = Path(__file__).resolve().parents[1] / 'selective_retrieval_evaluation.py'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            development, test, policy, result = (root / name for name in
                                                  ('development.json', 'test.json',
                                                   'policy.json', 'result.json'))
            development.write_text(json.dumps(report('dev', [(1, .8), (2, .4), (None, .6)])))
            test.write_text(json.dumps(report('test', [(1, .7), (2, .5), (None, .9)])))
            fit_run = subprocess.run([sys.executable, str(script), '--development',
                                      str(development), '--output', str(policy),
                                      '--max-error-accept-rate', '0'],
                                     capture_output=True, text=True)
            self.assertEqual(fit_run.returncode, 0, fit_run.stderr)
            self.assertEqual(json.loads(policy.read_text())['cutoff'], .6)
            command = [sys.executable, str(script), '--development', str(development),
                       '--policy', str(policy), '--test', str(test), '--output', str(result)]
            test_run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(test_run.returncode, 0, test_run.stderr)
            self.assertEqual(json.loads(result.read_text())['test']['accepted_absent'], 1)
            development.write_text(development.read_text() + '\n')
            changed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(changed.returncode, 0)
            self.assertIn('does not match', changed.stderr)


if __name__ == '__main__':
    unittest.main()
