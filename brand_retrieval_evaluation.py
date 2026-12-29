"""Evaluate exact-item visual retrieval under a local brand snapshot.

Queries are separate labelled photos. This uses the same available-item and
optional shopper-selected category filters as the brand demo. It does not
measure out-of-catalogue detection, purchase intent, or sales impact.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from brand_catalogue import read_brand_catalogue
from visual_evaluation import read_pairs, summarize
from visual_search import ImageEncoder, catalogue, load_index, prepare_image, rank


def read_brand_pairs(labels, queries, images, products):
    """Validate labelled queries and their optional, manually chosen category."""
    pairs = read_pairs(labels, queries, images)
    with labels.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['query_file', 'article_id', 'selected_category']:
            raise ValueError('Brand labels need exactly: query_file,article_id,selected_category')
        rows = list(reader)
    if (len(rows) != len(pairs) or any(None in row or any(value is None for value in row.values())
                                      for row in rows)
            or any((row['query_file'].strip(), row['article_id'].strip()) != (filename, ident)
                   for row, (filename, _, ident) in zip(rows, pairs, strict=True))):
        raise ValueError('Brand labels changed during validation.')
    available_categories = {product['category'] for product in products.values()
                            if product['available_qty'] > 0}
    result = []
    for (filename, path, ident), row in zip(pairs, rows, strict=True):
        selection = row['selected_category']
        if selection and selection not in available_categories:
            raise ValueError(f'Unknown available category for {filename}: {selection!r}')
        if products[ident]['available_qty'] == 0:
            raise ValueError(f'Expected article {ident} is out of stock in this snapshot.')
        if selection and products[ident]['category'] != selection:
            raise ValueError(f'Expected article {ident} is outside selected category {selection!r}.')
        result.append((filename, path, ident, selection))
    return result


def evaluate(images, cache, products, pairs, encoder, preprocess='full', batch_size=16):
    ids, vectors = load_index(images, cache, preprocess)
    active = [i for i, ident in enumerate(ids) if products[ident]['available_qty'] > 0]
    rows = []
    for offset in range(0, len(pairs), batch_size):
        batch = pairs[offset:offset + batch_size]
        features = encoder.encode([prepare_image(encoder.open_image(path), preprocess)
                                   for _, path, _, _ in batch])
        for (filename, _, expected, selection), feature in zip(batch, features, strict=True):
            candidates = [i for i in active if not selection or
                          products[ids[i]]['category'] == selection]
            matches = [ident for ident, _ in rank([ids[i] for i in candidates],
                       vectors[candidates], feature, min(12, len(candidates)))]
            rows.append({'query_file': filename, 'expected_article_id': expected,
                         'selected_category': selection, 'candidate_count': len(candidates),
                         'rank': matches.index(expected) + 1 if expected in matches else None,
                         'top_article_ids': matches})
    groups = sorted({row['selected_category'] for row in rows})
    return {'task': 'Exact article retrieval with availability and shopper-selected category',
            'preprocess': preprocess, 'candidate_filter_sha256': hashlib.sha256(
                b''.join(f'{ident}:{products[ident]["available_qty"]}:{products[ident]["category"]}\n'.encode()
                         for ident in ids)).hexdigest(),
            'index_sha256': hashlib.sha256(cache.read_bytes()).hexdigest(),
            'metrics': summarize(rows, len(active)),
            'by_selection': {group: summarize(
                [row for row in rows if row['selected_category'] == group],
                sum(not group or products[ids[i]]['category'] == group
                    for i in active)) for group in groups},
            'queries': rows,
            'note': ('Only independently photographed, labelled, available products are evaluated. '
                     'The category is supplied by the shopper, not inferred by the model. '
                     'This test does not measure whether a search should say no match.')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--brand-catalogue', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/brand/retrieval.json'))
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    parser.add_argument('--preprocess', choices=('full', 'square-pad'), default='full')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    try:
        images = catalogue(args.images)
        ids, _ = load_index(images, args.cache, args.preprocess)
        products = read_brand_catalogue(args.brand_catalogue, set(ids))
        pairs = read_brand_pairs(args.labels, args.queries, images, products)
        result = evaluate(images, args.cache, products, pairs, ImageEncoder(args.device),
                          args.preprocess, args.batch_size)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        metrics = result['metrics']
        print(f"{metrics['query_count']} known matches among {metrics['gallery_count']} available items")
        print(f"Hit@1 {metrics['hit_at_1']:.1%} · Hit@5 {metrics['hit_at_5']:.1%} · "
              f"Hit@12 {metrics['hit_at_12']:.1%}")
        print('Private results:', args.output.resolve())
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(2, f'FashionAI brand evaluation: {exc}\n')


if __name__ == '__main__':
    main()
