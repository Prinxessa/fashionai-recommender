"""Inspect match and no-match search scores before enabling a rejection rule.

Positive query photos need independent labelled catalogue views. Negative photos
must have no exact product in the indexed gallery. Output remains local/private.
"""
import argparse
import hashlib
import json
from pathlib import Path

from visual_evaluation import digest, read_pairs
from visual_search import (IMAGE_TYPES, ImageEncoder, catalogue, load_index,
                           prepare_image, rank)


def negative_photos(folder, images, positive_pairs=()):
    if not folder.is_dir():
        raise ValueError(f'Negative query folder does not exist: {folder}')
    gallery = {digest(path) for path in images.values()}
    positives = {digest(path) for _, path, _ in positive_pairs}
    paths = sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_TYPES)
    if not paths or any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError('Negative folder needs regular image files.')
    if any(digest(path) in gallery or digest(path) in positives for path in paths):
        raise ValueError('Negative query is byte-identical to a gallery or positive image.')
    return paths


def assess(ids, vectors, positive_pairs, negatives, encoder, preprocess, batch_size=16):
    paths = [path for _, path, _ in positive_pairs] + negatives
    scored = []
    for start in range(0, len(paths), batch_size):
        features = encoder.encode([prepare_image(encoder.open_image(path), preprocess)
                                   for path in paths[start:start + batch_size]])
        for path, feature in zip(paths[start:start + batch_size], features, strict=True):
            nearest = rank(ids, vectors, feature, 12)
            scored.append({'photo': path.name, 'top_id': nearest[0][0],
                           'top_score': nearest[0][1],
                           'top_ids': [ident for ident, _ in nearest]})
    positives = []
    for (name, _, expected), row in zip(positive_pairs, scored[:len(positive_pairs)], strict=True):
        if row['photo'] != name:
            raise ValueError('Positive query order changed.')
        positives.append({**row, 'expected_id': expected,
                          'rank': (row['top_ids'].index(expected) + 1
                                   if expected in row['top_ids'] else None)})
    negative_rows = scored[len(positive_pairs):]
    positive_scores = [row['top_score'] for row in positives]
    negative_scores = [row['top_score'] for row in negative_rows]
    return {'positive_count': len(positives), 'negative_count': len(negative_rows),
            'positive_score_range': [min(positive_scores), max(positive_scores)],
            'negative_score_range': [min(negative_scores), max(negative_scores)],
            'overlapping_score_ranges': (min(positive_scores) <= max(negative_scores)
                                         and min(negative_scores) <= max(positive_scores)),
            'positives': positives, 'negatives': negative_rows,
            'note': 'Top similarity is not a calibrated probability. No acceptance threshold is selected here.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--positive-queries', type=Path, required=True)
    parser.add_argument('--positive-labels', type=Path, required=True)
    parser.add_argument('--negative-queries', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/visual_reliability/results.json'))
    parser.add_argument('--preprocess', choices=('full', 'square-pad'), default='square-pad')
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    args = parser.parse_args()
    try:
        images = catalogue(args.images)
        ids, vectors = load_index(images, args.cache, args.preprocess)
        pairs = read_pairs(args.positive_labels, args.positive_queries, images)
        negatives = negative_photos(args.negative_queries, images, pairs)
        result = assess(ids, vectors, pairs, negatives, ImageEncoder(args.device), args.preprocess)
        result['gallery_count'] = len(images)
        result['index_sha256'] = hashlib.sha256(args.cache.read_bytes()).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(f"{result['positive_count']} known matches; {result['negative_count']} no-match photos")
        print('Positive top-score range:', result['positive_score_range'])
        print('No-match top-score range:', result['negative_score_range'])
        print('Score ranges overlap:', result['overlapping_score_ranges'])
        print('Private diagnostics:', args.output.resolve())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(2, f'FashionAI reliability evaluation: {exc}\n')


if __name__ == '__main__':
    main()
