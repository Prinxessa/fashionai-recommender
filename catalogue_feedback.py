"""Private, explicit shopper feedback for a localhost brand catalogue demo."""
import json
import threading
from collections import Counter


_lock = threading.Lock()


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


def summarize_gaps(path):
    """Count submitted requests; these are opinions, not verified demand or sales."""
    counts = Counter()
    if path.exists():
        with _lock, path.open(encoding='utf-8') as stream:
            for line in stream:
                item = json.loads(line)
                counts[(item['category'], item['description'].casefold())] += 1
    return {'total': sum(counts.values()),
            'requests': [{'category': category, 'description': description, 'count': count}
                         for (category, description), count in
                         sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))]}
