"""Evaluate item-to-item co-purchase recommendations for new-to-customer articles."""
import argparse
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import combinations, islice
from pathlib import Path

from compare import articles, bootstrap_delta, truth_for
from discovery_evaluation import (
    FULL_CATALOGUE_PERSONALIZED,
    PURCHASE_FILTERED,
    evaluate_segments,
    load_history,
)
from rolling_evaluation import CUTOFFS, RollingModel


COPURCHASE = 'New-item co-purchase CF'
BASELINES = ['Recent repeats', FULL_CATALOGUE_PERSONALIZED, PURCHASE_FILTERED]
K = 12


class CoPurchaseModel(RollingModel):
    """Item-item cosine model trained from same-customer, same-day baskets."""

    def __init__(self, rows, metadata, cutoff, all_history):
        super().__init__(rows, metadata, cutoff)
        self.cutoff = date.fromisoformat(cutoff)
        self.all_history = all_history
        start = (self.cutoff - timedelta(days=28)).isoformat()

        baskets = defaultdict(set)
        for day, user, item in rows:
            if start <= day < cutoff:
                baskets[(day, user)].add(item)

        basket_frequency = Counter()
        cooccurrence = defaultdict(Counter)
        for basket in baskets.values():
            for item in basket:
                basket_frequency[item] += 1
            for left, right in combinations(sorted(basket), 2):
                cooccurrence[left][right] += 1
                cooccurrence[right][left] += 1

        self.neighbors = {}
        for item, related in cooccurrence.items():
            left_count = basket_frequency[item]
            scored = []
            for other, shared_baskets in related.items():
                similarity = shared_baskets / math.sqrt(left_count * basket_frequency[other])
                scored.append((similarity, other))
            self.neighbors[item] = sorted(scored, key=lambda pair: (-pair[0], pair[1]))[:200]

        self.basket_count = len(baskets)
        self.pair_count = sum(len(values) for values in cooccurrence.values()) // 2

    def recommend(self, user, kind, strength=0, k=K):
        if kind != COPURCHASE:
            return super().recommend(user, kind, strength, k)

        return [item for item, source in self.recommend_with_sources(user, k)]

    def recommend_with_sources(self, user, k=K, neighbor_budget=None):
        """Return ranked articles and their origin; cap neighbor slots if requested."""
        if k < 1 or neighbor_budget is not None and not 0 <= neighbor_budget <= k:
            raise ValueError('k must be positive and neighbor_budget must be between 0 and k.')
        budget = k if neighbor_budget is None else neighbor_budget

        previously_bought = self.all_history.get(user, {})
        eligible_history = {
            item: day for item, day in previously_bought.items()
            if day < self.cutoff.isoformat()
        }
        scores = defaultdict(float)
        for item, purchased_on in self.last_purchase.get(user, {}).items():
            age = (self.cutoff - date.fromisoformat(purchased_on)).days
            recency_weight = math.exp(-age / 14.0)
            for similarity, candidate in self.neighbors.get(item, ()):
                if candidate not in eligible_history:
                    scores[candidate] += similarity * recency_weight

        ranked = [(item, 'co_purchase') for item in sorted(scores, key=lambda item: (-scores[item], item))[:budget]]
        if len(ranked) < k:
            selected = {item for item, source in ranked}
            ranked.extend(islice(
                ((item, 'popular_fallback') for item in self.ranked
                 if item not in eligible_history and item not in selected),
                k - len(ranked),
            ))
        return ranked[:k]


def write_report(result, path):
    rows = []
    for week in result['weeks']:
        for method, scores in week['methods'].items():
            rows.append(
                '<tr><td>' + week['test_start'] + '</td><td>' + html.escape(method) + '</td>'
                + ''.join(
                    '<td>' + ('N/A' if value is None else f'{value:.2%}') + '</td>'
                    for value in [
                        scores['overall_recall'],
                        scores['segments']['repeat']['macro_recall'],
                        scores['segments']['new']['macro_recall'],
                        scores['new_recommendation_slot_share'],
                    ]
                ) + '</tr>'
            )
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>FashionAI · Co-purchase baseline</title><style>'
        'body{font:17px system-ui;line-height:1.6;background:#f4f3ee;color:#20372f;margin:0}'
        'main{max-width:1100px;margin:auto;padding:36px 24px}section,aside{background:white;padding:24px;border-radius:16px;margin:20px 0}'
        'aside{background:#f8e7b7}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #ddd}'
        '.scroll{overflow:auto}</style><main><small>FASHIONAI / ALGORITHM MILESTONE</small>'
        '<h1>Can co-purchases suggest new articles?</h1>'
        '<aside>Exploratory offline evaluation on previously inspected dates. “New” means not present in the customer’s observed earlier article history; it does not establish that a recommendation caused discovery.</aside>'
        '<section><h2>Results · Recall@12</h2><p>The co-purchase method uses articles bought together by the same sampled customers on the same day. It ranks related articles, excludes articles already bought by that customer, and fills remaining slots with popular unseen articles. Similarity is cosine-normalized co-purchase frequency; recent purchases receive more weight.</p>'
        '<div class="scroll"><table><tr><th>Test starts</th><th>Method</th><th>Overall recall</th><th>Repeat recall</th><th>New-item recall</th><th>Unpurchased slots</th></tr>'
        + ''.join(rows) + '</table></div></section>'
        '<section><h2>Method and limits</h2><p>For each date, co-purchase pairs are learned only from the previous 28 days. The recent history of the evaluated customer seeds related-item scores. The three comparators are recent repeats, the existing category/popularity ranker, and that same ranker with prior purchases removed.</p>'
        '<p>The co-purchase method has zero repeat-target recall by design because it filters previously bought articles. Historical transactions do not reveal what customers saw, inventory availability, or whether a suggestion caused a purchase. Results are not sales, satisfaction, or causal evidence.</p>'
        '<p>See results.json for sample, source checksum, basket/pair counts, per-week metrics, and paired customer-bootstrap intervals. Dates overlap earlier pilot analyses; this is not a confirmatory holdout.</p></section></main></html>',
        encoding='utf-8',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/copurchase'))
    args = parser.parse_args()

    transactions = args.data_dir / 'transactions_train.csv'
    rows, history, source = load_history(transactions)
    metadata = articles(args.data_dir / 'articles.csv')
    result = {
        'algorithm': 'Item-item cosine similarity from same-customer same-day purchase baskets',
        'sample_percent': 10,
        'k': K,
        'lookback_days': 28,
        'recency_half_life_days_approx': 9.7,
        'source': source,
        'articles_sha256': hashlib.sha256((args.data_dir / 'articles.csv').read_bytes()).hexdigest(),
        'code_sha256': {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ['copurchase_evaluation.py', 'discovery_evaluation.py', 'rolling_evaluation.py', 'compare.py', 'fashionai.py']
        },
        'weeks': [],
    }

    args.output.mkdir(parents=True, exist_ok=True)
    for cutoff in CUTOFFS:
        end = (date.fromisoformat(cutoff) + timedelta(days=7)).isoformat()
        model = CoPurchaseModel(rows, metadata, cutoff, history)
        truth = truth_for(rows, cutoff, end)
        week = {
            'test_start': cutoff,
            'test_end_exclusive': end,
            'training_start': (date.fromisoformat(cutoff) - timedelta(days=28)).isoformat(),
            'training_baskets': model.basket_count,
            'co_purchase_pairs': model.pair_count,
            'methods': {},
            'paired_new_recall_differences': {},
        }
        vectors = {}
        for method in BASELINES + [COPURCHASE]:
            print(f'Evaluating {cutoff}: {method}', flush=True)
            week['methods'][method], vectors[method] = evaluate_segments(
                model, truth, history, cutoff, method
            )
        for comparator in [FULL_CATALOGUE_PERSONALIZED, PURCHASE_FILTERED]:
            a, b = vectors[COPURCHASE]['new'], vectors[comparator]['new']
            week['paired_new_recall_differences'][comparator] = {
                'mean': sum(a) / len(a) - sum(b) / len(b) if a else None,
                'ci95': bootstrap_delta(a, b) if a else None,
                'customers_with_new_targets': len(a),
            }
        result['weeks'].append(week)
        (args.output / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

    write_report(result, args.output / 'report.html')
    for week in result['weeks']:
        print(week['test_start'], {
            name: round(scores['segments']['new']['macro_recall'], 5)
            if scores['segments']['new']['macro_recall'] is not None else None
            for name, scores in week['methods'].items()
        })
    print('Report:', (args.output / 'report.html').resolve())


if __name__ == '__main__':
    main()
