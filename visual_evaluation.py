"""Evaluate local visual search on separately photographed, labelled queries.

The catalogue index and the query/label files are private local inputs. This
script never fetches photos or claims that a catalogue-image self-match is a
valid test of visual search.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from visual_search import IMAGE_TYPES, ImageEncoder, catalogue, load_index, prepare_image, rank


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.digest()


def read_pairs(labels, queries, images):
    """Validate one known catalogue article for each independent query photo."""
    if not queries.is_dir():
        raise ValueError(f'Query directory does not exist: {queries}')
    if any(path.resolve().is_relative_to(queries.resolve()) for path in images.values()):
        raise ValueError('Query photos must be in a separate folder from catalogue photos.')
    with labels.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'query_file', 'article_id'}.issubset(reader.fieldnames or []):
            raise ValueError('Labels CSV needs query_file,article_id columns.')
        pairs = []
        seen = set()
        for row in reader:
            filename = (row['query_file'] or '').strip()
            ident = (row['article_id'] or '').strip()
            if (not filename or filename != Path(filename).name or filename in {'.', '..'}
                    or Path(filename).suffix.lower() not in IMAGE_TYPES):
                raise ValueError(f'Invalid query filename: {filename!r}')
            if filename in seen:
                raise ValueError(f'Duplicate query filename: {filename}')
            if ident not in images:
                raise ValueError(f'Label article ID {ident!r} is absent from the catalogue.')
            path = queries / filename
            if not path.is_file() or path.is_symlink() or path.resolve().parent != queries.resolve():
                raise ValueError(f'Query photo is missing or outside query folder: {filename}')
            seen.add(filename)
            pairs.append((filename, path, ident))
    if not pairs:
        raise ValueError('Labels CSV contains no query rows.')
    # Exact copies (even if renamed) would make the test trivially optimistic.
    gallery_digests = {digest(path) for path in images.values()}
    for filename, path, _ in pairs:
        if digest(path) in gallery_digests:
            raise ValueError(f'Query {filename} is a byte-identical catalogue image; use a separate photo.')
    return pairs


def summarize(rows, gallery_count):
    count = len(rows)
    return {
        'query_count': count,
        'gallery_count': gallery_count,
        'hit_at_1': sum(row['rank'] is not None and row['rank'] <= 1 for row in rows) / count,
        'hit_at_5': sum(row['rank'] is not None and row['rank'] <= 5 for row in rows) / count,
        'hit_at_12': sum(row['rank'] is not None and row['rank'] <= 12 for row in rows) / count,
        'mrr_at_12': sum(1 / row['rank'] for row in rows if row['rank'] is not None) / count,
    }


def evaluate(images, cache, pairs, encoder, batch_size=16, preprocess='full'):
    ids, vectors = load_index(images, cache, preprocess)
    rows = []
    for offset in range(0, len(pairs), batch_size):
        batch = pairs[offset:offset + batch_size]
        features = encoder.encode([prepare_image(encoder.open_image(path), preprocess)
                                   for _, path, _ in batch])
        for (filename, _, expected), vector in zip(batch, features, strict=True):
            matches = [ident for ident, _ in rank(ids, vectors, vector, min(12, len(ids)))]
            rows.append({'query_file': filename, 'article_id': expected,
                         'rank': matches.index(expected) + 1 if expected in matches else None,
                         'top_article_ids': matches})
    return {'model': 'patrickjohncyh/fashion-clip (frozen image encoder)',
            'task': 'Exact article retrieval from separate labelled query photos',
            'preprocess': preprocess,
            'metrics': summarize(rows, len(ids)), 'queries': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('reports/visual_search/embeddings.npz'))
    parser.add_argument('--output', type=Path, default=Path('reports/visual_evaluation/results.json'))
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    parser.add_argument('--preprocess', choices=('full', 'square-pad'), default='full')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    try:
        images = catalogue(args.images)
        pairs = read_pairs(args.labels, args.queries, images)
        # Check the existing index before loading model weights.
        load_index(images, args.cache, args.preprocess)
        result = evaluate(images, args.cache, pairs, ImageEncoder(args.device),
                          args.batch_size, args.preprocess)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        metrics = result['metrics']
        print(f"{metrics['query_count']} independent queries against {metrics['gallery_count']} catalogue images")
        print(f"Hit@1 {metrics['hit_at_1']:.1%} · Hit@5 {metrics['hit_at_5']:.1%} · "
              f"Hit@12 {metrics['hit_at_12']:.1%} · MRR@12 {metrics['mrr_at_12']:.3f}")
        print(f'Private results: {args.output.resolve()}')
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f'FashionAI visual evaluation: {exc}\n')


if __name__ == '__main__':
    main()
