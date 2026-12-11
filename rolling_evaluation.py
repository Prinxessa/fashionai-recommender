"""Four-week exploratory robustness check with a recent-repeat baseline."""
import argparse
import hashlib
import html
import json
import platform
from datetime import date, timedelta
from pathlib import Path
from compare import Model, articles, load, truth_for, evaluate, bootstrap_delta

CUTOFFS = ['2020-08-26', '2020-09-02', '2020-09-09', '2020-09-16']
METHODS = ['Bestsellers', 'Recent repeats', 'Personalized']


class RollingModel(Model):
    def __init__(self, rows, metadata, cutoff):
        super().__init__(rows, metadata, cutoff)
        start = (date.fromisoformat(cutoff) - timedelta(days=28)).isoformat()
        self.last_purchase = {}
        for day, user, item in rows:
            if start <= day < cutoff:
                history = self.last_purchase.setdefault(user, {})
                history[item] = max(day, history.get(item, day))

    def recommend(self, user, kind, strength=0, k=12):
        if kind != 'Recent repeats':
            return super().recommend(user, kind, strength, k)
        history = self.last_purchase.get(user, {})
        # Latest purchase first; equal dates use article ID. Never inspect test data.
        recent = sorted(history, key=lambda item: (-date.fromisoformat(history[item]).toordinal(), item))
        result = recent[:k]
        for item in self.ranked:
            if len(result) >= k:
                break
            if item not in result:
                result.append(item)
        return result


def write_report(result, output):
    table = []
    for week in result['weeks']:
        for name, scores in week['methods'].items():
            table.append(f"<tr><td>{week['test_start']}</td><td>{html.escape(name)}</td><td>{scores['customers']:,}</td><td>{scores['recall']:.2%}</td><td>{scores['ndcg']:.4f}</td><td>{scores['coverage']:.2%}</td></tr>")
    content = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FashionAI: four-week evaluation</title><style>body{font:17px system-ui;line-height:1.6;background:#f4f3ee;color:#203b32;margin:0}main{max-width:1050px;margin:auto;padding:36px 20px}section{background:white;padding:24px;border-radius:16px;margin:20px 0}table{border-collapse:collapse;width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}.scroll{overflow:auto}aside{background:#f9e7b7;padding:20px;border-radius:12px}h1{font-size:40px}</style><main><p>FASHIONAI / ROBUSTNESS CHECK</p><h1>Does personalization hold up across weeks?</h1><aside>Exploratory historical results. Some periods were already used in earlier experiments. These are not untouched confirmatory tests and do not demonstrate sales or UX impact.</aside><section><h2>Three methods, four weeks</h2><p>Each week uses the preceding 28 days to form recommendations. The same deterministic 10% customer sample is used throughout. Only customers with a purchase in that test week have measurable recall.</p><p><b>Recent repeats:</b> recommend distinct previously purchased articles, most recent first, then fill remaining positions with bestsellers. Customers with no recent history get bestsellers.</p><div class="scroll"><table><tr><th>Test starts</th><th>Method</th><th>Customers</th><th>Recall@12</th><th>NDCG@12</th><th>Coverage</th></tr>'''
    content += ''.join(table) + '</table></div></section><section><h2>How to interpret this</h2><p>Compare methods within each week before looking across weeks. Recall is the average fraction of each customer’s later unique purchases retrieved. Coverage uses that week’s sampled training catalogue, not actual inventory. Recommendations can include previously bought products.</p><p>The JSON includes customer-history groups and paired customer-bootstrap recall intervals. Those intervals describe uncertainty within a week; they do not establish stability across future weeks. The same people may appear in several weeks, so customer counts cannot be added as unique people.</p><p>No weights were tuned in this run. Personalization retains the original 0.8 type-frequency + 0.2 log-popularity rule. Both its accuracy and repeat baseline may reflect replenishment rather than novel product discovery.</p></section></main></html>'
    (output / 'report.html').write_text(content, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/rolling'))
    args = parser.parse_args()
    metadata = articles(args.data_dir / 'articles.csv')
    rows, source = load(args.data_dir / 'transactions_train.csv', '2020-07-29', '2020-09-23', 10)
    if source['source_min'] > '2020-07-29' or source['source_max'] < '2020-09-22':
        raise ValueError('Data does not span the required windows.')
    result = {'purpose': 'Exploratory robustness check, not a fresh confirmatory holdout',
              'sample_percent': 10, 'k': 12, 'lookback_days': 28, 'source': source,
              'python': platform.python_version(), 'bootstrap': {'seed': 42, 'resamples': 300},
              'code_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ['rolling_evaluation.py', 'compare.py', 'fashionai.py']},
              'articles_sha256': hashlib.sha256((args.data_dir / 'articles.csv').read_bytes()).hexdigest(),
              'weeks': []}
    for cutoff in CUTOFFS:
        end = (date.fromisoformat(cutoff) + timedelta(days=7)).isoformat()
        model = RollingModel(rows, metadata, cutoff)
        truth = truth_for(rows, cutoff, end)
        week = {'test_start': cutoff, 'test_end_exclusive': end,
                'training_start': (date.fromisoformat(cutoff) - timedelta(days=28)).isoformat(),
                'candidate_products': len(model.counts), 'methods': {},
                'unseen_target_fraction': sum(len(v - model.counts.keys()) for v in truth.values()) / sum(map(len, truth.values()))}
        recalls = {}
        for method in METHODS:
            print(f'Evaluating {cutoff}: {method}', flush=True)
            scores, recalls[method] = evaluate(model, truth, method, 0)
            week['methods'][method] = scores
        for comparator in METHODS[:2]:
            week['methods']['Personalized']['recall_delta_vs_' + comparator] = {
                'mean': week['methods']['Personalized']['recall'] - week['methods'][comparator]['recall'],
                'ci95': bootstrap_delta(recalls['Personalized'], recalls[comparator])}
        result['weeks'].append(week)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'results.json').write_text(json.dumps(result, indent=2))
    write_report(result, args.output)
    for week in result['weeks']:
        print(week['test_start'], {k: round(v['recall'], 5) for k, v in week['methods'].items()})
    print('Report:', (args.output / 'report.html').resolve())


if __name__ == '__main__':
    main()
