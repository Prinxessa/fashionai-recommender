"""Compare fixed co-purchase slot budgets against popularity-only unseen items."""
import argparse
import hashlib
import html
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from compare import articles, bootstrap_delta, truth_for
from copurchase_evaluation import CoPurchaseModel
from discovery_evaluation import load_history
from rolling_evaluation import CUTOFFS


BUDGETS = (0, 3, 6, 12)
K = 12


def evaluate_budgets(model, truth, history, cutoff, source_label='co_purchase'):
    """Evaluate every fixed policy on exactly the same test customers."""
    stats = {budget: {'total': Counter(), 'coverage': set(), 'new_scores': [], 'overall_scores': []}
             for budget in BUDGETS}
    for user in sorted(truth):
        targets = truth[user]
        old = {item for item, day in history[user].items() if day < cutoff}
        new_targets = targets - old
        for budget in BUDGETS:
            record = stats[budget]
            ranked = model.recommend_with_sources(user, K, budget)
            chosen = {item for item, origin in ranked}
            record['total']['slots'] += len(ranked)
            record['total']['neighbor_slots'] += sum(origin == source_label for item, origin in ranked)
            record['total']['new_hits'] += len(chosen & new_targets)
            record['total']['new_targets'] += len(new_targets)
            record['coverage'].update(chosen)
            record['overall_scores'].append(len(chosen & targets) / len(targets))
            if new_targets:
                record['new_scores'].append(len(chosen & new_targets) / len(new_targets))

    result = {}
    for budget, record in stats.items():
        total = record['total']
        result[str(budget)] = {
            'customers': len(record['overall_scores']),
            'customers_with_new_targets': len(record['new_scores']),
            'new_targets': total['new_targets'],
            'new_hits': total['new_hits'],
            'new_recall_macro': sum(record['new_scores']) / len(record['new_scores']) if record['new_scores'] else None,
            'new_recall_micro': total['new_hits'] / total['new_targets'] if total['new_targets'] else None,
            'overall_recall_macro': sum(record['overall_scores']) / len(record['overall_scores']),
            'neighbor_slot_share': total['neighbor_slots'] / total['slots'] if total['slots'] else None,
            'catalogue_coverage': len(record['coverage']) / len(model.counts),
        }
    base = stats[0]['new_scores']
    for budget in BUDGETS[1:]:
        scores = stats[budget]['new_scores']
        assert len(scores) == len(base), 'Paired sample mismatch.'
        result[str(budget)]['new_recall_delta_vs_popularity'] = {
            'mean': result[str(budget)]['new_recall_macro'] - result['0']['new_recall_macro'],
            'ci95': bootstrap_delta(scores, base) if scores else None,
        }
    return result


def write_report(result, path):
    rows = []
    for week in result['weeks']:
        for budget in BUDGETS:
            scores = week['policies'][str(budget)]
            interval = scores.get('new_recall_delta_vs_popularity')
            ci = 'Baseline' if interval is None else (' to '.join(f'{v:.2%}' for v in interval['ci95']))
            rows.append('<tr><td>' + html.escape(week['test_start']) + '</td><td>'
                        + str(budget) + '</td><td>' + f"{scores['new_recall_macro']:.2%}" + '</td><td>'
                        + f"{scores['overall_recall_macro']:.2%}" + '</td><td>'
                        + f"{scores['neighbor_slot_share']:.2%}" + '</td><td>' + ci + '</td></tr>')
    path.write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FashionAI · Neighbor slot budgets</title><style>body{font:17px system-ui;line-height:1.6;background:#f4f3ee;color:#20372f;margin:0}main{max-width:1120px;margin:auto;padding:36px 24px}section,aside{background:white;padding:24px;border-radius:16px;margin:20px 0}aside{background:#f8e7b7}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style><main><small>FASHIONAI / FIXED-POLICY COMPARISON</small><h1>Do co-purchase slots help?</h1><aside>Exploratory offline results on already inspected adjacent weeks. These policies were specified as fixed comparisons; their scores must not be treated as a new independent holdout or causal effect on customers.</aside><section><p>All policies exclude articles the customer bought before the cutoff and recommend up to 12. A budget of 0 uses only popular unseen articles. Other budgets reserve up to 3, 6 or 12 slots for learned co-purchase neighbors, then fill remaining slots by popularity. An unavailable neighbor leaves its slot to popularity.</p><div class="scroll"><table><tr><th>Week starts</th><th>Maximum neighbor slots</th><th>New-item Recall@12</th><th>Overall Recall@12</th><th>Actual neighbor slots</th><th>95% paired interval: new recall difference vs 0</th></tr>''' + ''.join(rows) + '''</table></div></section><section><h2>Interpretation</h2><p>New recall averages per customer among those with at least one first-observed article purchase in the test week. Overall recall averages over all customers who bought in that week. Both methods use the same customer history and 28-day training period. All policies have zero repeat-target hits by design. Intervals resample customers within a week, not independent weeks; no adjustment for multiple comparisons. Historical purchases do not reveal exposure, satisfaction, inventory, or causal discovery. See results.json for counts and exact values.</p></section></main></html>''', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/neighbor_budget'))
    args = parser.parse_args()
    rows, history, source = load_history(args.data_dir / 'transactions_train.csv')
    metadata = articles(args.data_dir / 'articles.csv')
    result = {
        'protocol': 'Fixed budgets 0,3,6,12 of 12 slots; earlier 28 days; first-observed article targets; exploratory periods already inspected',
        'source': source, 'sample_percent': 10, 'k': K, 'budgets': BUDGETS,
        'articles_sha256': hashlib.sha256((args.data_dir / 'articles.csv').read_bytes()).hexdigest(),
        'code_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ['neighbor_budget_evaluation.py', 'copurchase_evaluation.py']},
        'weeks': [],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for cutoff in CUTOFFS:
        print('Comparing budgets for', cutoff, flush=True)
        model = CoPurchaseModel(rows, metadata, cutoff, history)
        end = (date.fromisoformat(cutoff) + timedelta(days=7)).isoformat()
        result['weeks'].append({'test_start': cutoff, 'test_end_exclusive': end,
                                'policies': evaluate_budgets(model, truth_for(rows, cutoff, end), history, cutoff)})
        (args.output / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    write_report(result, args.output / 'report.html')
    print('Report:', (args.output / 'report.html').resolve())


if __name__ == '__main__':
    main()
