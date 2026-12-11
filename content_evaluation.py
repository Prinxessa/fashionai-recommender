"""Exploratory text-similarity baseline for new-to-customer H&M recommendations.

This uses TF-IDF, not a pretrained or deep-learning model. It establishes a
content baseline before we compare a pretrained fashion encoder fairly.
"""
import argparse
import csv
import hashlib
import html
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from functools import lru_cache
from itertools import islice
from pathlib import Path

from compare import articles, truth_for
from discovery_evaluation import load_history
from neighbor_budget_evaluation import BUDGETS, K, evaluate_budgets
from rolling_evaluation import CUTOFFS, RollingModel


TOKEN = re.compile(r"[a-z0-9]+")
TEXT_FIELDS = ('prod_name', 'product_type_name', 'colour_group_name', 'detail_desc')
CANDIDATE_LIMIT = 3000
MAX_HISTORY_ITEMS = 10


def read_text(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not {'article_id', *TEXT_FIELDS}.issubset(reader.fieldnames or []):
            raise ValueError('Article text fields are missing.')
        return {row['article_id']: ' '.join(row[field] or '' for field in TEXT_FIELDS)
                for row in reader}


def build_index(candidates, texts):
    """Fit IDF on the training candidate catalogue; build normalized vectors."""
    tokens = {item: Counter(TOKEN.findall(texts.get(item, '').lower()))
              for item in candidates}
    df = Counter(term for counts in tokens.values() for term in counts)
    size = len(candidates)
    idf = {term: math.log((size + 1) / (frequency + 1)) + 1
           for term, frequency in df.items() if frequency <= .75 * size}

    def vector(item):
        counts = tokens.get(item)
        if counts is None:
            counts = Counter(TOKEN.findall(texts.get(item, '').lower()))
        weighted = {term: (1 + math.log(count)) * idf[term]
                    for term, count in counts.items() if term in idf}
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        return {term: value / norm for term, value in weighted.items()} if norm else {}

    postings = defaultdict(list)
    for item in candidates:
        for term, weight in vector(item).items():
            postings[term].append((item, weight))
    return postings, vector


class ContentModel(RollingModel):
    def __init__(self, rows, metadata, cutoff, history, texts, candidate_limit=CANDIDATE_LIMIT):
        super().__init__(rows, metadata, cutoff)
        self.cutoff = cutoff
        self.all_history = history
        self.candidate_limit = candidate_limit
        self.candidate_items = self.ranked[:candidate_limit]
        self.postings, self.vector = build_index(self.candidate_items, texts)
        self.candidates_with_text = sum(bool(self.vector(item)) for item in self.candidate_items)

    @lru_cache(maxsize=20000)
    def content_ranked(self, user):
        recent = sorted(self.last_purchase.get(user, {}).items(),
                        key=lambda pair: (-date.fromisoformat(pair[1]).toordinal(), pair[0]))[:MAX_HISTORY_ITEMS]
        if not recent:
            return ()
        query = defaultdict(float)
        cutoff_date = date.fromisoformat(self.cutoff)
        for item, purchased_on in recent:
            recency = math.exp(-(cutoff_date - date.fromisoformat(purchased_on)).days / 14)
            for term, weight in self.vector(item).items():
                query[term] += recency * weight
        scores = defaultdict(float)
        for term, query_weight in query.items():
            for candidate, weight in self.postings.get(term, ()):
                scores[candidate] += query_weight * weight
        old = {item for item, day in self.all_history.get(user, {}).items() if day < self.cutoff}
        return tuple(sorted((item for item in scores if item not in old and scores[item] > 0),
                            key=lambda item: (-scores[item], item))[:K])

    def recommend_with_sources(self, user, k=K, neighbor_budget=0):
        if k != K or neighbor_budget not in BUDGETS:
            raise ValueError('This experiment uses 12 slots and budgets 0, 3, 6, 12.')
        old = {item for item, day in self.all_history.get(user, {}).items() if day < self.cutoff}
        result = [(item, 'text_similarity') for item in
                  (self.content_ranked(user)[:neighbor_budget] if neighbor_budget else ())]
        selected = {item for item, _ in result}
        result.extend(islice(((item, 'popular_fallback') for item in self.ranked
                             if item not in old and item not in selected), k - len(result)))
        return result


def report(result, path):
    rows = []
    for week in result['weeks']:
        for budget in BUDGETS:
            r = week['policies'][str(budget)]
            rows.append(f"<tr><td>{week['test_start']}</td><td>{budget}</td>"
                        f"<td>{r['new_recall_macro']:.2%}</td>"
                        f"<td>{r['overall_recall_macro']:.2%}</td>"
                        f"<td>{r['neighbor_slot_share']:.2%}</td>"
                        f"<td>{r['catalogue_coverage']:.2%}</td></tr>")
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>FashionAI content pilot</title><style>body{font:17px system-ui;line-height:1.6;'
            'background:#f4f3ee;color:#20372f;margin:0}main{max-width:1000px;margin:auto;padding:30px}'
            'section,aside{background:white;padding:22px;border-radius:16px;margin:20px 0}'
            'aside{background:#f8e7b7}table{border-collapse:collapse;width:100%}'
            'td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}</style><main>'
            '<h1>Does product text help find new options?</h1>'
            '<aside>Exploratory pilot on previously inspected H&M weeks. This is TF-IDF text similarity, '
            'not deep learning. A later purchase is not proof a recommendation caused discovery.</aside>'
            '<section><p>The top 3,000 articles by training purchases form the text candidate pool. '
            'Up to 3, 6, or 12 content positions use similarity to up to 10 recently purchased articles; '
            'popular unseen articles fill the rest. Budget 0 is the popularity-only comparator. '
            'Every method excludes article IDs previously bought by the customer. '
            'A training catalogue may include articles with missing descriptions.</p><div style="overflow:auto">'
            '<table><tr><th>Test starts</th><th>Content limit</th><th>New Recall@12</th>'
            '<th>Overall Recall@12</th><th>Actual content slots</th><th>Coverage</th></tr>'
            + ''.join(rows) + '</table></div></section>'
            '<p>See results.json for the source checksum, target counts and paired bootstrap intervals. '
            'Selection of a better budget on these weeks would be exploratory.</p></main></html>')
    path.write_text(page, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('reports/content'))
    p.add_argument('--weeks', nargs='+', choices=CUTOFFS, default=CUTOFFS)
    p.add_argument('--max-customers', type=int, help='Debug subset; never use for research claims')
    args = p.parse_args()
    if args.max_customers is not None and args.max_customers < 1:
        p.error('--max-customers must be positive')
    transaction_file = args.data_dir / 'transactions_train.csv'
    article_file = args.data_dir / 'articles.csv'
    rows, history, source = load_history(transaction_file)
    metadata, texts = articles(article_file), read_text(article_file)
    result = {'method': 'TF-IDF description similarity; not pretrained or deep learning',
              'sample_percent': 10, 'k': K, 'candidate_limit': CANDIDATE_LIMIT,
              'max_history_items': MAX_HISTORY_ITEMS, 'budgets': BUDGETS,
              'max_customers_debug': args.max_customers, 'source': source,
              'articles_sha256': hashlib.sha256(article_file.read_bytes()).hexdigest(),
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'weeks': []}
    args.output.mkdir(parents=True, exist_ok=True)
    for cutoff in args.weeks:
        model = ContentModel(rows, metadata, cutoff, history, texts)
        end = (date.fromisoformat(cutoff) + timedelta(days=7)).isoformat()
        truth = truth_for(rows, cutoff, end)
        if args.max_customers:
            truth = {user: truth[user] for user in sorted(truth)[:args.max_customers]}
        print(f'Evaluating content for {cutoff}: {len(truth)} customers', flush=True)
        result['weeks'].append({'test_start': cutoff, 'test_end_exclusive': end,
                                'training_candidates': len(model.counts),
                                'content_candidates': len(model.candidate_items),
                                'content_candidates_with_text': model.candidates_with_text,
                                'policies': evaluate_budgets(model, truth, history, cutoff,
                                                             source_label='text_similarity')})
        (args.output / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    report(result, args.output / 'report.html')
    print('Report:', (args.output / 'report.html').resolve())


if __name__ == '__main__':
    main()
