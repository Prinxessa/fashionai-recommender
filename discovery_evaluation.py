"""Separate repeat targets from first-observed customer/article purchases."""
import argparse
import csv
import hashlib
import html
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from fashionai import selected
from compare import articles, truth_for, bootstrap_delta
from rolling_evaluation import RollingModel, CUTOFFS, METHODS


PURCHASE_FILTERED = 'Personalized excluding previous purchases'
FULL_CATALOGUE_PERSONALIZED = 'Personalized full catalogue'


def load_history(path):
    rows = []
    first_seen = defaultdict(dict)
    digest = hashlib.sha256()
    minimum = maximum = None

    with path.open('rb') as file:
        header = file.readline()
        digest.update(header)
        fields = next(csv.reader([header.decode('utf-8-sig')]))
        indices = [fields.index(x) for x in ['t_dat', 'customer_id', 'article_id']]

        for number, raw in enumerate(file, 1):
            digest.update(raw)
            record = next(csv.reader([raw.decode('utf-8')]))
            day, user, item = [record[i] for i in indices]

            minimum = min(minimum, day) if minimum else day
            maximum = max(maximum, day) if maximum else day

            if day < '2020-09-23' and selected(user, 10):
                previous = first_seen[user].get(item)
                if previous is None or day < previous:
                    first_seen[user][item] = day

                if '2020-07-29' <= day:
                    rows.append((day, user, item))

            if number % 5_000_000 == 0:
                print(
                    f'Checked {number:,} rows and earlier purchase history...',
                    flush=True
                )

    if minimum > '2020-07-29' or maximum < '2020-09-22':
        raise ValueError('Source does not cover required dates.')

    return rows, first_seen, {
        'sha256': digest.hexdigest(),
        'rows': number,
        'earliest_observed_date': minimum,
        'latest_observed_date': maximum,
    }


def partition_targets(targets, first_seen, cutoff):
    # A first purchase during the test week is new, even if bought twice that week.
    repeat = {item for item in targets if first_seen[item] < cutoff}
    return {'repeat': repeat, 'new': targets - repeat}


def evaluate_segments(model, truth, history, cutoff, method):
    buckets = defaultdict(list)
    targets_total = defaultdict(int)
    hits_total = defaultdict(int)
    absent_total = defaultdict(int)
    contributions = {'repeat': 0.0, 'new': 0.0}
    new_slots = total_slots = 0

    for user in sorted(truth):
        targets = truth[user]
        old = {
            item for item, day in history[user].items()
            if day < cutoff
        }

        if method in (FULL_CATALOGUE_PERSONALIZED, PURCHASE_FILTERED):
            profile = model.profiles[user]
            profile_total = sum(profile.values())

            def score(item):
                popularity = math.log1p(model.counts[item]) / model.logmax

                if profile_total == 0:
                    return popularity

                category = model.attr(item)[0]
                preference = profile[category] / profile_total
                return 0.8 * preference + 0.2 * popularity

            ranked = sorted(
                model.counts,
                key=lambda item: (-score(item), item)
            )

            if method == PURCHASE_FILTERED:
                ranked = [item for item in ranked if item not in old]

            rec = set(ranked[:12])
        else:
            rec = set(model.recommend(user, method, 0))

        new_slots += len(rec - old)
        total_slots += len(rec)

        segments = partition_targets(targets, history[user], cutoff)
        all_hits = len(rec & targets)
        buckets['overall'].append(all_hits / len(targets))

        for label, segment in segments.items():
            hits = len(rec & segment)
            contributions[label] += hits / len(targets)

            if not segment:
                continue

            keys = [
                label,
                label + (
                    '_recent_history'
                    if model.history[user]
                    else '_no_recent_history'
                ),
            ]

            for key in keys:
                buckets[key].append(hits / len(segment))
                targets_total[key] += len(segment)
                hits_total[key] += hits
                absent_total[key] += len(segment - model.counts.keys())

    result = {
        'overall_recall': sum(buckets['overall']) / len(truth),
        'customers': len(truth),
        'new_recommendation_slot_share': new_slots / total_slots,
        'overall_recall_contributions': {
            key: value / len(truth)
            for key, value in contributions.items()
        },
        'segments': {},
    }

    segment_names = [
        'repeat',
        'new',
        'repeat_recent_history',
        'new_recent_history',
        'repeat_no_recent_history',
        'new_no_recent_history',
    ]

    for key in segment_names:
        values = buckets[key]
        result['segments'][key] = {
            'customers_with_targets': len(values),
            'unique_customer_article_targets': targets_total[key],
            'hits': hits_total[key],
            'macro_recall': sum(values) / len(values) if values else None,
            'micro_recall': (
                hits_total[key] / targets_total[key]
                if targets_total[key]
                else None
            ),
            'targets_absent_from_training_catalogue': absent_total[key],
        }

    return result, buckets


def report(result, output):
    def percent(value):
        return 'N/A' if value is None else f'{value:.2%}'

    rows = []

    for week in result['weeks']:
        for method, scores in week['methods'].items():
            values = [
                scores['overall_recall'],
                scores['segments']['repeat']['macro_recall'],
                scores['segments']['new']['macro_recall'],
                scores['segments']['new_recent_history']['macro_recall'],
            ]
            cells = ''.join(
                '<td>' + percent(value) + '</td>'
                for value in values
            )
            rows.append(
                '<tr><td>' + week['test_start'] + '</td>'
                '<td>' + html.escape(method) + '</td>'
                + cells + '</tr>'
            )

    page = '''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FashionAI: repeats and new purchases</title>
<style>
body{font:17px system-ui;line-height:1.6;background:#f4f3ee;color:#203b32;margin:0}
main{max-width:1150px;margin:auto;padding:36px 20px}
section{background:white;padding:24px;border-radius:16px;margin:20px 0}
.scroll{overflow:auto}
td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}
table{border-collapse:collapse;width:100%}
aside{background:#f9e7b7;padding:20px;border-radius:12px}
</style>
<main>
<p>FASHIONAI / PURCHASE-TYPE ANALYSIS</p>
<h1>Predicting repeats or new purchases?</h1>
<aside>“New” means not purchased by that customer earlier in the supplied transaction history. It does not mean never seen, never bought elsewhere, or discovered because of our recommendations.</aside>
<section>
<h2>Recall@12 by target type</h2>
<p>The original three methods use the same settings as the four-week comparison. The two full-catalogue methods use the same score and catalogue; the filtered method differs only by excluding articles bought before the cutoff. Each segment averages over customers with at least one target of that type.</p>
<p><b>Personalized excluding previous purchases:</b> removes previously bought articles before taking the top 12. Its repeat-target recall is zero by design; compare its new-target recall with Personalized full catalogue.</p>
<div class="scroll">
<table>
<tr><th>Test starts</th><th>Method</th><th>Overall</th><th>Repeat targets</th><th>New targets</th><th>New targets: recent-history customers</th></tr>
''' + ''.join(rows) + '''
</table>
</div>
</section>
<section>
<h2>Definitions and limitations</h2>
<p>Recommendation training uses the previous 28 days. Classification uses all observed purchases before each test cutoff, starting at the dataset’s earliest date. Test purchases never enter ranking or earlier history. Product identity is article ID, so another variant can count as new.</p>
<p>Repeat and new conditional recalls have different customer counts and denominators and cannot be added. The JSON includes additive contributions to overall recall, target counts, hits, micro recall and missing-catalogue counts. The recent-history subgroup has at least one training purchase row; customers without that history use popularity in the personalized method.</p>
<p>Identical customers are used for each method within each segment. Confidence intervals use 300 paired customer bootstrap resamples per week, seed 42; these are exploratory, not adjusted for multiple comparisons. Some periods were already examined. No sales, satisfaction or causal discovery claims are supported.</p>
</section>
</main>
</html>'''

    output.write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('reports/discovery')
    )
    args = parser.parse_args()

    rows, history, source = load_history(
        args.data_dir / 'transactions_train.csv'
    )
    metadata = articles(args.data_dir / 'articles.csv')

    result = {
        'source': source,
        'sample_percent': 10,
        'k': 12,
        'lookback_days': 28,
        'classification': (
            'All observed history strictly before cutoff; '
            'article IDs; first-observed, not causal discovery'
        ),
        'code_sha256': {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in [
                'discovery_evaluation.py',
                'rolling_evaluation.py',
                'compare.py',
                'fashionai.py',
            ]
        },
        'articles_sha256': hashlib.sha256(
            (args.data_dir / 'articles.csv').read_bytes()
        ).hexdigest(),
        'weeks': [],
    }

    prior_path = Path(__file__).parent / 'reports/rolling/results.json'
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    args.output.mkdir(parents=True, exist_ok=True)

    for cutoff in CUTOFFS:
        model = RollingModel(rows, metadata, cutoff)
        end = (
            date.fromisoformat(cutoff) + timedelta(days=7)
        ).isoformat()
        truth = truth_for(rows, cutoff, end)

        week = {
            'test_start': cutoff,
            'test_end_exclusive': end,
            'methods': {},
            'personalized_recall_differences': {},
            'purchase_filter_differences': {},
        }
        vectors = {}

        methods_to_evaluate = (
            METHODS
            + [FULL_CATALOGUE_PERSONALIZED, PURCHASE_FILTERED]
        )

        for method in methods_to_evaluate:
            print(f'Evaluating {cutoff}: {method}', flush=True)
            scores, vectors[method] = evaluate_segments(
                model, truth, history, cutoff, method
            )

            if (
                prior
                and method in METHODS
                and prior['source']['sha256'] == source['sha256']
            ):
                prior_week = next(
                    week_result
                    for week_result in prior['weeks']
                    if week_result['test_start'] == cutoff
                )
                expected = prior_week['methods'][method]['recall']
                assert abs(scores['overall_recall'] - expected) < 1e-12, (
                    'Overall recall changed unexpectedly'
                )

            week['methods'][method] = scores

        for segment in ['repeat', 'new', 'new_recent_history']:
            filtered = vectors[PURCHASE_FILTERED][segment]
            unfiltered = vectors[FULL_CATALOGUE_PERSONALIZED][segment]

            week['purchase_filter_differences'][segment] = {
                'mean_filtered_minus_unfiltered': (
                    sum(filtered) / len(filtered)
                    - sum(unfiltered) / len(unfiltered)
                    if filtered
                    else None
                ),
                'ci95': (
                    bootstrap_delta(filtered, unfiltered)
                    if filtered
                    else None
                ),
            }

        for comparator in METHODS[:2]:
            week['personalized_recall_differences'][comparator] = {}

            for segment in ['repeat', 'new', 'new_recent_history']:
                personalized = vectors['Personalized'][segment]
                baseline = vectors[comparator][segment]

                week['personalized_recall_differences'][comparator][segment] = {
                    'mean': (
                        sum(personalized) / len(personalized)
                        - sum(baseline) / len(baseline)
                        if personalized
                        else None
                    ),
                    'ci95': (
                        bootstrap_delta(personalized, baseline)
                        if personalized
                        else None
                    ),
                }

        result['weeks'].append(week)
        (args.output / 'results.json').write_text(
            json.dumps(result, indent=2)
        )

    report(result, args.output / 'report.html')

    for week in result['weeks']:
        summary = {
            method: {
                segment: round(
                    values['segments'][segment]['macro_recall'], 5
                ) if values['segments'][segment]['macro_recall'] is not None else None
                for segment in ['repeat', 'new', 'new_recent_history']
            }
            for method, values in week['methods'].items()
        }
        print(week['test_start'], summary)

    print('Report:', (args.output / 'report.html').resolve())


if __name__ == '__main__':
    main()
