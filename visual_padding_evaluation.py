"""Compare frozen FashionCLIP retrieval with white-square, aspect-preserving images."""
import argparse
import json
from pathlib import Path

import numpy as np

from visual_evaluation import read_pairs, summarize
from visual_search import ImageEncoder, catalogue, load_index, pad_square, rank


def compare(images, cache, pairs, encoder, batch_size=16):
    ids, baseline_vectors = load_index(images, cache)
    padded = []
    for start in range(0, len(ids), batch_size):
        padded.append(encoder.encode([pad_square(encoder.open_image(images[ident]))
                                      for ident in ids[start:start + batch_size]]))
    padded_vectors = np.concatenate(padded)
    baseline_rows, padded_rows, details = [], [], []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        originals = [encoder.open_image(path) for _, path, _ in batch]
        original_features = encoder.encode(originals)
        padded_features = encoder.encode([pad_square(image) for image in originals])
        for (filename, _, target), full, square in zip(batch, original_features, padded_features, strict=True):
            found_full = [ident for ident, _ in rank(ids, baseline_vectors, full)]
            found_padded = [ident for ident, _ in rank(ids, padded_vectors, square)]
            def position(found):
                return found.index(target) + 1 if target in found else None
            full_rank, padded_rank = position(found_full), position(found_padded)
            baseline_rows.append({'rank': full_rank})
            padded_rows.append({'rank': padded_rank})
            details.append({'query_file': filename, 'article_id': target,
                            'full_rank': full_rank, 'padded_rank': padded_rank})
    return {'method': 'Frozen FashionCLIP with both gallery and query padded to 224x224 white squares',
            'full': summarize(baseline_rows, len(ids)),
            'padded': summarize(padded_rows, len(ids)), 'queries': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=Path('data/abo/pilot/gallery'))
    parser.add_argument('--queries', type=Path, default=Path('data/abo/pilot/queries'))
    parser.add_argument('--labels', type=Path, default=Path('data/abo/pilot/visual_pairs.csv'))
    parser.add_argument('--cache', type=Path, default=Path('reports/abo/index.npz'))
    parser.add_argument('--baseline', type=Path, default=Path('reports/abo/evaluation.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/abo/padding_comparison.json'))
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    try:
        images = catalogue(args.images)
        pairs = read_pairs(args.labels, args.queries, images)
        baseline = json.loads(args.baseline.read_text(encoding='utf-8'))
        if (baseline.get('metrics', {}).get('gallery_count') != len(images)
                or [(row['query_file'], row['article_id']) for row in baseline['queries']]
                    != [(name, target) for name, _, target in pairs]):
            raise ValueError('Baseline query set or gallery differs from this run.')
        result = compare(images, args.cache, pairs, ImageEncoder(args.device), args.batch_size)
        if [row['full_rank'] for row in result['queries']] != [row['rank'] for row in baseline['queries']]:
            raise ValueError('Full-photo ranks differ from baseline; verify model and image inputs.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        for name in ('full', 'padded'):
            m = result[name]
            print(f'{name}: Hit@1 {m["hit_at_1"]:.1%}, Hit@5 {m["hit_at_5"]:.1%}, '
                  f'Hit@12 {m["hit_at_12"]:.1%}, MRR@12 {m["mrr_at_12"]:.3f}')
        print('Private comparison:', args.output.resolve())
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(2, f'FashionAI padding evaluation: {exc}\n')


if __name__ == '__main__':
    main()
