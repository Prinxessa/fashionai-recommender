"""Prepare an untouched, shoe-only ABO cross-view and no-match test set.

Uses unused products in the existing pilot gallery for labelled alternate views,
and different shoe IDs outside the gallery for absent-item queries. Keep these
photos and their results private; do not tune on this set and call it a test.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from abo_pilot import candidates, fetch_image, image_paths


def labelled_ids(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'query_file', 'article_id'}.issubset(reader.fieldnames or []):
            raise ValueError(f'Expected query_file,article_id in {path}')
        return {row['article_id'] for row in reader}


def select(pilot, old_negatives, items, positive_count, negative_count):
    if positive_count < 1 or negative_count < 1:
        raise ValueError('Both counts must be positive.')
    plan = json.loads((pilot / 'plan.json').read_text(encoding='utf-8'))
    selection = plan['selection']
    previous = set(plan['query_ids']) | labelled_ids(pilot / 'visual_pairs_holdout.csv')
    gallery = pilot / 'gallery'
    positives = [(ident, alternate) for ident, primary, alternate, types in selection
                 if types.strip().upper() == 'SHOES' and ident not in previous
                 and (gallery / f'{ident}.jpg').is_file()]
    if len(positives) < positive_count:
        raise ValueError(f'Only {len(positives)} unused shoe views; lower --positive-count.')
    positives = positives[:positive_count]

    old_plan = json.loads((old_negatives / 'plan.json').read_text(encoding='utf-8'))
    old_ids = {ident for ident, _ in old_plan['items']}
    gallery_ids = {row[0] for row in selection}
    used_paths = {path for row in selection for path in row[1:3]}
    used_paths.update(path for _, path in old_plan['items'])
    negatives = []
    for ident in sorted(items, key=lambda key: (hashlib.sha256(key.encode()).digest(), key)):
        primary, alternate, types = items[ident]
        if (ident in gallery_ids or ident in old_ids or types.strip().upper() != 'SHOES'
                or primary == alternate or primary in used_paths or alternate in used_paths):
            continue
        negatives.append((ident, primary))
        used_paths.update((primary, alternate))
        if len(negatives) == negative_count:
            break
    if len(negatives) < negative_count:
        raise ValueError(f'Only {len(negatives)} new absent shoes; lower --negative-count.')
    return positives, negatives


def prepare(pilot, output, positives, negatives, fetch=fetch_image):
    """Record the selection before download; safely resume an interrupted run."""
    plan = {'source': 'Amazon Berkeley Objects (ABO), CC BY 4.0',
            'task': 'Untouched catalogue alternate views and absent shoe IDs',
            'positive_items': [list(row) for row in positives],
            'negative_items': [list(row) for row in negatives]}
    plan_file = output / 'plan.json'
    if output.exists() and not output.is_dir():
        raise ValueError('Output must be a directory.')
    if plan_file.exists() and json.loads(plan_file.read_text(encoding='utf-8')) != plan:
        raise ValueError('Existing output has another selection; use a new --output.')
    if output.exists() and not plan_file.exists() and any(output.iterdir()):
        raise ValueError('Nonempty output has no plan; use a new --output.')
    expected = {'positive_queries': {f'q_{ident}.jpg' for ident, _ in positives},
                'negative_queries': {f'{ident}.jpg' for ident, _ in negatives}}
    for folder, filenames in expected.items():
        directory = output / folder
        if directory.exists() and (not directory.is_dir() or
                                   {path.name for path in directory.iterdir()} - filenames
                                   - {name + '.part' for name in filenames}):
            raise ValueError(f'Unexpected files in {directory}.')
    output.mkdir(parents=True, exist_ok=True)
    if not plan_file.exists():
        plan_file.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    for folder, rows, prefix in (('positive_queries', positives, 'q_'),
                                 ('negative_queries', negatives, '')):
        directory = output / folder
        directory.mkdir(exist_ok=True)
        for number, (ident, source) in enumerate(rows, 1):
            destination = directory / f'{prefix}{ident}.jpg'
            if destination.exists():
                if destination.is_symlink():
                    raise ValueError(f'Unexpected symlink: {destination}')
                from PIL import Image
                with Image.open(destination) as image:
                    image.verify()
            else:
                temporary = destination.with_name(destination.name + '.part')
                temporary.write_bytes(fetch(source))
                os.replace(temporary, destination)
            if number % 10 == 0 or number == len(rows):
                print(f'{folder}: {number}/{len(rows)}', flush=True)
    labels = output / 'positive_pairs.csv'
    if labels.exists() and labels.is_symlink():
        raise ValueError(f'Unexpected symlink: {labels}')
    with labels.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('query_file', 'article_id'))
        writer.writerows((f'q_{ident}.jpg', ident) for ident, _ in positives)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--listings', type=Path, default=Path('data/abo/source/abo-listings.tar'))
    parser.add_argument('--image-metadata', type=Path, default=Path('data/abo/source/images.csv.gz'))
    parser.add_argument('--pilot', type=Path, default=Path('data/abo/pilot'))
    parser.add_argument('--old-negatives', type=Path, default=Path('data/abo/no_match'))
    parser.add_argument('--output', type=Path, default=Path('data/abo/fresh_test'))
    parser.add_argument('--positive-count', type=int, default=40)
    parser.add_argument('--negative-count', type=int, default=30)
    args = parser.parse_args()
    try:
        items = candidates(args.listings, image_paths(args.image_metadata))
        positives, negatives = select(args.pilot, args.old_negatives, items,
                                      args.positive_count, args.negative_count)
        labels = prepare(args.pilot, args.output, positives, negatives)
        print(f'Fresh shoe test: {len(positives)} known matches, {len(negatives)} absent shoes')
        print('Private labels:', labels.resolve())
    except (OSError, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI fresh shoe test: {exc}\n')


if __name__ == '__main__':
    main()
