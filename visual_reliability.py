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


def score_auc(correct_scores, incorrect_scores):
    """Tie-aware diagnostic AUC for whether the top result is the right item."""
    if not correct_scores or not incorrect_scores:
        return None
    wins = sum(1 if good > bad else 0.5 if good == bad else 0
               for good in correct_scores for bad in incorrect_scores)
    return wins / (len(correct_scores) * len(incorrect_scores))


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
                           'top_two_margin': (nearest[0][1] - nearest[1][1]
                                              if len(nearest) > 1 else None),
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
    correct_scores = [row['top_score'] for row in positives if row['rank'] == 1]
    incorrect_scores = ([row['top_score'] for row in positives if row['rank'] != 1]
                        + negative_scores)
    correct_margins = [row['top_two_margin'] for row in positives
                       if row['rank'] == 1 and row['top_two_margin'] is not None]
    wrong_margins = [row['top_two_margin'] for row in positives
                     if row['rank'] != 1 and row['top_two_margin'] is not None]
    absent_margins = [row['top_two_margin'] for row in negative_rows
                      if row['top_two_margin'] is not None]
    return {'positive_count': len(positives), 'negative_count': len(negative_rows),
            'correct_top1_count': len(correct_scores),
            'top_score_auc_for_correct_top1': score_auc(correct_scores, incorrect_scores),
            'top_two_margin_auc_for_correct_top1': score_auc(correct_margins,
                                                             wrong_margins + absent_margins),
            'top_two_margin_auc_vs_wrong_product': score_auc(correct_margins, wrong_margins),
            'top_two_margin_auc_vs_absent_product': score_auc(correct_margins, absent_margins),
            'positive_score_range': [min(positive_scores), max(positive_scores)],
            'negative_score_range': [min(negative_scores), max(negative_scores)],
            'overlapping_score_ranges': (min(positive_scores) <= max(negative_scores)
                                         and min(negative_scores) <= max(positive_scores)),
            'positives': positives, 'negatives': negative_rows,
            'note': ('AUC compares correct top-one results with wrong top-one results '
                     'and absent products on this sample. The top-two margin is the '
                     'difference between the first and second similarity scores. '
                     'Neither signal is a calibrated probability or a verified '
                     'no-match decision. No acceptance threshold is selected here.')}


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
        print('Correct top-one matches:', result['correct_top1_count'], '/', result['positive_count'])
        print('Top-score AUC for correct top-one:', result['top_score_auc_for_correct_top1'])
        print('Top-two margin AUC for correct top-one:',
              result['top_two_margin_auc_for_correct_top1'])
        print('Margin AUC versus wrong catalogue product:',
              result['top_two_margin_auc_vs_wrong_product'])
        print('Margin AUC versus absent product:',
              result['top_two_margin_auc_vs_absent_product'])
        print('Private diagnostics:', args.output.resolve())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(2, f'FashionAI reliability evaluation: {exc}\n')


if __name__ == '__main__':
    main()
