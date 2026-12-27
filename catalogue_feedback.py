"""Private, explicit shopper feedback for a localhost brand catalogue demo."""
import hashlib
import csv
import io
import json
import threading
from collections import Counter


_lock = threading.Lock()
REVIEW_STATES = ('needs_review', 'catalogue_match', 'possible_gap')


def review_path(path):
    return path.with_name(path.stem + '.reviews.jsonl')


def request_id(category, description):
    key = json.dumps([category, description.casefold()], ensure_ascii=False)
    return hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


def record_gap(path, category, description):
    """Record what a shopper says is missing; never store the uploaded image."""
    category = category.strip()
    description = ' '.join(description.strip().split())
    if not 3 <= len(description) <= 120 or any(ord(char) < 32 for char in description):
        raise ValueError('Describe the missing item in 3 to 120 characters.')
    if not category or len(category) > 160:
        raise ValueError('Choose a catalogue category.')
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'category': category, 'description': description},
                                ensure_ascii=False) + '\n')


def summarize_gaps(path, available_ids=None):
    """Count submitted requests; these are opinions, not verified demand or sales."""
    counts = Counter()
    if path.exists():
        with _lock, path.open(encoding='utf-8') as stream:
            for line in stream:
                item = json.loads(line)
                counts[(item['category'], item['description'].casefold())] += 1
    reviews = {}
    path_to_reviews = review_path(path)
    if path_to_reviews.exists():
        with _lock, path_to_reviews.open(encoding='utf-8') as stream:
            for line in stream:
                item = json.loads(line)
                reviews[item['id']] = item
    if available_ids is not None:
        reviews = {ident: (dict(review, stale=True)
                           if review['status'] == 'catalogue_match'
                           and review['article_id'] not in available_ids else review)
                   for ident, review in reviews.items()}
    requests = [{'id': request_id(category, description),
                          'category': category, 'description': description, 'count': count,
                          'review': reviews.get(request_id(category, description),
                                                {'status': 'needs_review', 'article_id': ''})}
                         for (category, description), count in
                         sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))]
    statuses = Counter('needs_review' if item['review'].get('stale') else
                       item['review']['status'] for item in requests)
    return {'total': sum(counts.values()), 'requests': requests,
            'reviewed_groups': {'needs_review': statuses['needs_review'],
                                'catalogue_match': statuses['catalogue_match'],
                                'possible_gap': statuses['possible_gap']}}


def export_review_csv(summary):
    """Downloadable aggregate review; guard spreadsheet cells from formula execution."""
    def safe(value):
        value = str(value)
        return "'" + value if value.lstrip().startswith(('=', '+', '-', '@')) else value

    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(('category', 'description', 'submission_count', 'manual_status',
                     'matched_article_id', 'requires_recheck'))
    for item in summary['requests']:
        review = item['review']
        writer.writerow((safe(item['category']), safe(item['description']), item['count'],
                         review['status'], safe(review['article_id']),
                         'yes' if review.get('stale') else 'no'))
    return output.getvalue().encode('utf-8-sig')


def record_review(path, ident, status, article_id, available_ids):
    """Store a merchant's manual assessment, separate from shopper feedback."""
    if (not isinstance(ident, str) or not isinstance(status, str)
            or not isinstance(article_id, str) or status not in REVIEW_STATES):
        raise ValueError('Choose a valid request and review status.')
    if ident not in {item['id'] for item in summarize_gaps(path)['requests']}:
        raise ValueError('Request no longer exists in the feedback log.')
    if status == 'catalogue_match':
        if article_id not in available_ids:
            raise ValueError('Enter an available catalogue article ID for a match.')
    elif article_id:
        raise ValueError('An article ID is only used for a catalogue match.')
    review = {'id': ident, 'status': status, 'article_id': article_id}
    target = review_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _lock, target.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(review) + '\n')
