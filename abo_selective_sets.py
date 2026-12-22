"""Prepare disjoint development and untouched test queries for selective shoe search.

Only previously unused ABO shoe products are selected. Output and labels remain
private; neither set contains consumer photos.
"""
import argparse
import hashlib
import json
from pathlib import Path

from abo_fresh_test import labelled_ids, prepare
from abo_pilot import candidates, image_paths


def select(pilot, old_negatives, fresh, items, development_count, test_count):
    if min(development_count, test_count) < 1:
        raise ValueError('Both set sizes must be positive.')
    selection = json.loads((pilot / 'plan.json').read_text(encoding='utf-8'))['selection']
    fresh_plan = json.loads((fresh / 'plan.json').read_text(encoding='utf-8'))
    old_plan = json.loads((old_negatives / 'plan.json').read_text(encoding='utf-8'))
    used_positive_ids = (set(json.loads((pilot / 'plan.json').read_text(
        encoding='utf-8'))['query_ids'])
        | labelled_ids(pilot / 'visual_pairs_holdout.csv')
        | {ident for ident, _ in fresh_plan['positive_items']})
    gallery = pilot / 'gallery'
    positive = [(ident, alternate) for ident, primary, alternate, types in selection
                if types.strip().upper() == 'SHOES' and ident not in used_positive_ids
                and (gallery / f'{ident}.jpg').is_file() and primary != alternate]
    need = development_count + test_count
    if len(positive) < need:
        raise ValueError(f'Only {len(positive)} unused gallery shoe views; need {need}.')
    # Hash ordering freezes both sets independently of CSV row order.
    positive.sort(key=lambda row: (hashlib.sha256(row[0].encode()).digest(), row[0]))
    excluded_ids = ({row[0] for row in selection}
                    | {ident for ident, _ in old_plan['items']}
                    | {ident for ident, _ in fresh_plan['negative_items']})
    used_paths = {path for row in selection for path in row[1:3]}
    for ident, path in old_plan['items'] + fresh_plan['negative_items']:
        used_paths.add(path)
        if ident in items:
            used_paths.update(items[ident][:2])
    negative = []
    for ident in sorted(items, key=lambda key: (hashlib.sha256(key.encode()).digest(), key)):
        primary, alternate, types = items[ident]
        if (ident in excluded_ids or types.strip().upper() != 'SHOES'
                or primary == alternate or primary in used_paths or alternate in used_paths):
            continue
        negative.append((ident, primary))
        used_paths.update((primary, alternate))
        if len(negative) == need:
            break
    if len(negative) < need:
        raise ValueError(f'Only {len(negative)} unused absent shoe products; need {need}.')
    return ((positive[:development_count], negative[:development_count]),
            (positive[development_count:need], negative[development_count:need]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--listings', type=Path, default=Path('data/abo/source/abo-listings.tar'))
    parser.add_argument('--image-metadata', type=Path, default=Path('data/abo/source/images.csv.gz'))
    parser.add_argument('--pilot', type=Path, default=Path('data/abo/pilot'))
    parser.add_argument('--old-negatives', type=Path, default=Path('data/abo/no_match'))
    parser.add_argument('--fresh', type=Path, default=Path('data/abo/fresh_test'))
    parser.add_argument('--output', type=Path, default=Path('data/abo/selective'))
    parser.add_argument('--development-count', type=int, default=20)
    parser.add_argument('--test-count', type=int, default=20)
    args = parser.parse_args()
    try:
        items = candidates(args.listings, image_paths(args.image_metadata))
        development, test = select(args.pilot, args.old_negatives, args.fresh,
                                   items, args.development_count, args.test_count)
        # Reuse the resumable downloader. Separate plans make changed selections fail.
        for name, (positive, negative) in (('development', development), ('test', test)):
            prepare(args.pilot, args.output / name, positive, negative)
            print(f'{name}: {len(positive)} known, {len(negative)} absent shoes', flush=True)
        print('Private sets:', args.output.resolve())
    except (OSError, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI selective sets: {exc}\n')


if __name__ == '__main__':
    main()
