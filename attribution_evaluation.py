"""Audit which co-purchase recommendations came from neighbors or popularity fallback."""
import argparse
import hashlib
import html
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from compare import articles, truth_for
from copurchase_evaluation import CoPurchaseModel
from discovery_evaluation import load_history
from rolling_evaluation import CUTOFFS


SOURCES = ('co_purchase', 'popular_fallback')


def audit_week(model, truth, history, cutoff, k=12):
    """Split macro new-target recall by source, using the same users and denominator."""
    totals = Counter()
    source_hits = Counter()
    source_slots = Counter()
    source_customers = Counter()
    recall_sum = Counter()
    for user, targets in truth.items():
        previously_bought = {
            item for item, day in history[user].items() if day < cutoff
        }
        new_targets = targets - previously_bought
        ranked = model.recommend_with_sources(user, k)
        totals['evaluated_customers'] += 1
        totals['slots'] += len(ranked)
        for source in SOURCES:
            chosen = {item for item, origin in ranked if origin == source}
            source_slots[source] += len(chosen)
            source_customers[source] += bool(chosen)
            source_hits[source] += len(chosen & new_targets)
            if new_targets:
                recall_sum[source] += len(chosen & new_targets) / len(new_targets)
        if new_targets:
            totals['customers_with_new_targets'] += 1
            totals['new_targets'] += len(new_targets)
    n = totals['customers_with_new_targets']
    return {
        'evaluated_customers': totals['evaluated_customers'],
        'customers_with_new_targets': n,
        'new_targets': totals['new_targets'],
        'recommendation_slots': totals['slots'],
        'sources': {
            source: {
                'slots': source_slots[source],
                'slot_share': source_slots[source] / totals['slots'] if totals['slots'] else None,
                'customers_with_at_least_one_slot': source_customers[source],
                'new_target_hits': source_hits[source],
                'macro_new_recall_contribution': recall_sum[source] / n if n else None,
            }
            for source in SOURCES
        },
        'total_new_target_hits': sum(source_hits.values()),
        'macro_new_recall': sum(recall_sum.values()) / n if n else None,
    }


def write_report(result, path):
    rows = []
    for week in result['weeks']:
        metrics = week['metrics']
        for source in SOURCES:
            values = metrics['sources'][source]
            rows.append('<tr><td>' + html.escape(week['test_start']) + '</td><td>'
                        + html.escape(source.replace('_', ' ')) + '</td><td>'
                        + f"{values['slot_share']:.2%}" + '</td><td>'
                        + str(values['new_target_hits']) + '</td><td>'
                        + f"{values['macro_new_recall_contribution']:.2%}" + '</td></tr>')
    path.write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FashionAI · Recommendation origins</title><style>body{font:17px system-ui;line-height:1.6;background:#f4f3ee;color:#20372f;margin:0}main{max-width:1000px;margin:auto;padding:36px 24px}section,aside{background:white;padding:24px;border-radius:16px;margin:20px 0}aside{background:#f8e7b7}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #ddd}</style><main><small>FASHIONAI / MODEL AUDIT</small><h1>Where did recommendations come from?</h1><aside>Exploratory analysis on previously inspected weeks. Attribution is to candidate generation inside this algorithm; it does not establish that recommendations caused purchases.</aside><section><h2>Co-purchase neighbors and popular fallback</h2><table><tr><th>Week starts</th><th>Candidate source</th><th>Share of slots</th><th>New-target hits</th><th>Contribution to new Recall@12</th></tr>''' + ''.join(rows) + '''</table></section><section><h2>How to read this</h2><p>Co-purchase candidates occupy the first available slots; popular unseen articles fill the rest. A hit is assigned to the source that supplied its slot. Both recall contributions use the same per-customer denominator (all first-observed article purchases in the test week) and add up to the total macro new-target recall. Slot shares count every evaluated customer, while recall is averaged only over customers with at least one new target. Source labels are descriptive; they do not isolate causal effects. The customer sample and dates match the prior co-purchase evaluation.</p><p>See results.json for exact values, sample counts and checksums.</p></section></main></html>''', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/attribution'))
    args = parser.parse_args()
    transactions = args.data_dir / 'transactions_train.csv'
    rows, history, source = load_history(transactions)
    metadata = articles(args.data_dir / 'articles.csv')
    result = {
        'method': 'Co-purchase candidate-origin audit; no comparison or causal attribution',
        'source': source,
        'articles_sha256': hashlib.sha256((args.data_dir / 'articles.csv').read_bytes()).hexdigest(),
        'code_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ['attribution_evaluation.py', 'copurchase_evaluation.py']},
        'sample_percent': 10, 'k': 12, 'lookback_days': 28, 'weeks': [],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for cutoff in CUTOFFS:
        print('Auditing', cutoff, flush=True)
        model = CoPurchaseModel(rows, metadata, cutoff, history)
        truth = truth_for(rows, cutoff, (date.fromisoformat(cutoff) + timedelta(days=7)).isoformat())
        result['weeks'].append({'test_start': cutoff, 'metrics': audit_week(model, truth, history, cutoff)})
        (args.output / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    write_report(result, args.output / 'report.html')
    print('Report:', (args.output / 'report.html').resolve())


if __name__ == '__main__':
    main()
