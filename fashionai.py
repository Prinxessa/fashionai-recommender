"""FashionAI milestone 1. Python standard library only; no package installation needed."""
import argparse
import csv
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path


def transactions(path):
    """Stream CSV rows. IDs remain strings, preserving leading zeros."""
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        required = {'t_dat', 'customer_id', 'article_id'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Transactions need t_dat, customer_id and article_id columns.')
        for line, row in enumerate(reader, 2):
            try:
                day = date.fromisoformat(row['t_dat'])
                customer, article = row['customer_id'].strip(), row['article_id'].strip()
                if not customer or not article:
                    raise ValueError('Empty ID')
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f'Invalid transaction at CSV line {line}.') from exc
            yield day, customer, article


def metrics(recommended, relevant, k):
    """Recall and binary NDCG on unique products; all test products in denominator."""
    if not relevant:
        raise ValueError('Evaluation requires at least one relevant product.')
    ranked = list(dict.fromkeys(recommended))[:k]
    recall = len(set(ranked) & relevant) / len(relevant)
    dcg = sum(1 / math.log2(i + 2) for i, item in enumerate(ranked) if item in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return recall, dcg / ideal


def selected(customer, percent):
    """Stable customer sampling without looking at future activity."""
    return int(hashlib.sha256(customer.encode()).hexdigest()[:8], 16) % 100 < percent


def evaluate(path, cutoff, test_days=7, lookback=28, k=12, percent=10):
    if min(test_days, lookback, k) < 1 or not 1 <= percent <= 100:
        raise ValueError('Positive windows/k and a sample percentage from 1 to 100 are required.')
    start, end = cutoff - timedelta(days=lookback), cutoff + timedelta(days=test_days)
    counts = Counter()
    history = Counter()
    truth = defaultdict(set)
    train_rows = test_rows = scanned = 0
    earliest = latest = None
    for day, customer, article in transactions(path):
        scanned += 1
        earliest = day if earliest is None else min(earliest, day)
        latest = day if latest is None else max(latest, day)
        if not selected(customer, percent):
            continue
        if start <= day < cutoff:
            counts[article] += 1
            history[customer] += 1
            train_rows += 1
        elif cutoff <= day < end:
            truth[customer].add(article)
            test_rows += 1
    if not counts or not truth:
        raise ValueError('No training or evaluation rows. Check dates and sample percentage.')
    ranking = sorted(counts, key=lambda item: (-counts[item], item))[:k]
    scores = [metrics(ranking, items, k) for items in truth.values()]
    groups = {}
    for label, predicate in [('no_recent_history', lambda n: n == 0),
                             ('1_to_5_rows', lambda n: 1 <= n <= 5),
                             ('6_plus_rows', lambda n: n >= 6)]:
        group = [metrics(ranking, items, k) for user, items in truth.items() if predicate(history[user])]
        groups[label] = {'customers': len(group), 'recall': sum(x[0] for x in group) / len(group) if group else None}
    unique_targets = sum(len(items) for items in truth.values())
    unseen = sum(len(items - counts.keys()) for items in truth.values())
    return {
        'model': 'recent_popularity', 'k': k, 'sample_percent': percent,
        'train_start_inclusive': start.isoformat(), 'train_end_exclusive': cutoff.isoformat(),
        'test_start_inclusive': cutoff.isoformat(), 'test_end_exclusive': end.isoformat(),
        'source_date_min': earliest.isoformat(), 'source_date_max': latest.isoformat(),
        'test_window_complete': latest >= end - timedelta(days=1),
        'rows_scanned': scanned, 'training_rows': train_rows, 'test_rows': test_rows,
        'evaluated_customers': len(truth), 'candidate_products': len(counts),
        'recall_at_k': sum(x[0] for x in scores) / len(scores),
        'ndcg_at_k': sum(x[1] for x in scores) / len(scores),
        'catalogue_coverage': len(ranking) / len(counts),
        'unseen_target_fraction': unseen / unique_targets,
        'groups': groups,
        'recommendations': [{'article_id': item, 'training_purchases': counts[item]} for item in ranking]
    }


def product_names(path):
    if path is None:
        return {}
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not {'article_id', 'prod_name'}.issubset(reader.fieldnames or []):
            raise ValueError('Articles need article_id and prod_name columns.')
        return {r['article_id']: r['prod_name'] for r in reader}


def write_report(result, output, names):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    maximum = max(r['training_purchases'] for r in result['recommendations'])
    rows = ''
    for item in result['recommendations']:
        ident = item['article_id']
        name = html.escape(names.get(ident, ident))
        count = item['training_purchases']
        rows += f'<tr><td>{name}<small>{html.escape(ident)}</small></td><td><meter min="0" max="{maximum}" value="{count}">{count}</meter> {count}</td></tr>'
    cards = ''.join(f'<article><small>{label}</small><strong>{value}</strong></article>' for label, value in [
        (f'Recall@{result["k"]}', f'{result["recall_at_k"]:.3f}'),
        (f'NDCG@{result["k"]}', f'{result["ndcg_at_k"]:.3f}'),
        ('Catalogue coverage', f'{result["catalogue_coverage"]:.1%}'),
        ('Evaluated customers', result['evaluated_customers'])])
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FashionAI · Baseline report</title><style>
body{margin:0;background:#f4f3ee;color:#23372f;font:17px system-ui;line-height:1.6}main{max-width:1000px;margin:auto;padding:48px 24px}h1{font-size:46px;margin:10px 0}h2{font-size:25px}small{display:block;color:#52665c}aside{padding:18px;background:#f8e7bb;border-radius:12px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin:30px 0}article{background:white;border:1px solid #d9dfd9;border-radius:16px;padding:22px}strong{font-size:30px}table{width:100%;background:white;border-collapse:collapse}th,td{padding:15px;text-align:left;border-bottom:1px solid #ddd}meter{width:65%;accent-color:#55735e}footer{margin-top:30px;font-size:14px}a{color:#205d48}</style><main>
<small>FASHIONAI / RESEARCH PROTOTYPE / MILESTONE 01</small><h1>Start with the baseline.</h1>
<p>Understand what a bestseller recommendation gets right—and what it cannot personalize.</p>'''
    page += '<aside>' + html.escape(result['data_status']) + '</aside>'
    if not result['test_window_complete']:
        page += '<aside>Warning: source data does not reach the last requested test day.</aside>'
    page += f'<section class="cards">{cards}</section><h2>The same list for every customer</h2><p>Ranked by transaction-row count in the training window. Ties are broken by product ID.</p><table><tr><th scope="col">Recommended product</th><th scope="col">Training purchases</th></tr>{rows}</table>'
    page += f'<h2>How to read this</h2><p>Training: {result["train_start_inclusive"]} to before {result["train_end_exclusive"]}. Testing: {result["test_start_inclusive"]} to before {result["test_end_exclusive"]}. Customer sample: {result["sample_percent"]}%.</p>'
    page += '<p>Recall measures the fraction of a customer’s later unique purchases found in the list, averaged across test customers. NDCG also rewards correct products appearing earlier. Coverage is the fraction of the training-window catalogue recommended across all test customers.</p><p>These measures do not establish satisfaction, discovery or sales impact. Products absent from the training catalogue still count as missed targets. A purchase is an observed interaction, not a complete statement of preference.</p><footer>No customer identifiers are exported. See metrics.json for configuration and customer-group results.</footer></main></html>'
    (output / 'report.html').write_text(page, encoding='utf-8')


def make_demo(path):
    """Small fictional fixture for execution checks, never research evidence."""
    with path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.writer(target)
        writer.writerow(['t_dat', 'customer_id', 'article_id'])
        for day in range(21):
            for user in range(18):
                item = (user + day) % 18 if user % 3 else day % 4
                writer.writerow([(date(2026, 1, 1) + timedelta(days=day)).isoformat(), f'demo_{user}', f'{item:010d}'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--transactions', type=Path)
    parser.add_argument('--articles', type=Path)
    parser.add_argument('--cutoff', type=date.fromisoformat)
    parser.add_argument('--test-days', type=int, default=7)
    parser.add_argument('--lookback', type=int, default=28)
    parser.add_argument('--k', type=int, default=12)
    parser.add_argument('--sample-percent', type=int, default=10)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.demo and (args.transactions or args.articles or args.cutoff):
        parser.error('--demo cannot be combined with real-data inputs or cutoff.')
    if not args.demo and (args.transactions is None or args.cutoff is None):
        parser.error('Use --demo, or supply --transactions and --cutoff.')
    output = args.output or Path('reports/demo' if args.demo else 'reports/hm')
    try:
        if args.demo:
            output.mkdir(parents=True, exist_ok=True)
            args.transactions = output / 'fictional_transactions.csv'
            make_demo(args.transactions)
            args.cutoff, args.sample_percent = date(2026, 1, 15), 100
        result = evaluate(args.transactions, args.cutoff, args.test_days, args.lookback, args.k, args.sample_percent)
        result['data_status'] = ('FICTIONAL DEMO — software check only; not H&M results or research evidence.' if args.demo else 'USER-SUPPLIED DATA — exploratory offline baseline; provenance must be confirmed by the researcher.')
        result['source_filename'] = args.transactions.name
        result['source_size_bytes'] = args.transactions.stat().st_size
        write_report(result, output, product_names(args.articles))
    except (ValueError, OSError) as exc:
        parser.exit(2, f'FashionAI: {exc}\n')
    print(result['data_status'])
    print(f'Report: {(output / "report.html").resolve()}')


if __name__ == '__main__':
    main()
