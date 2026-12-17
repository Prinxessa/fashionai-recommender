"""Prepare a small set of ABO shoe photos absent from an existing pilot gallery.

These are known absent product IDs for testing a no-match decision. They are
catalogue photos, not consumer photos, and should not be used to tune and
report a threshold on the same query set.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from abo_pilot import candidates, fetch_image, image_paths


def choose_absent(items, selection, count):
    if count < 1:
        raise ValueError('Count must be positive.')
    existing_ids = {row[0] for row in selection}
    existing_paths = {path for row in selection for path in row[1:3]}
    used_paths = set(existing_paths)
    chosen = []
    for ident in sorted(items, key=lambda key: (hashlib.sha256(key.encode()).digest(), key)):
        primary, alternate, types = items[ident]
        if (ident in existing_ids or types.strip().upper() != 'SHOES'
                or primary in used_paths or alternate in used_paths):
            continue
        chosen.append((ident, primary))
        used_paths.update((primary, alternate))
        if len(chosen) == count:
            return chosen
    raise ValueError(f'Only {len(chosen)} eligible absent shoes; lower --count.')


def prepare(selection, chosen, labels, output, fetch=fetch_image):
    """Download only chosen photos; write shoe-only positive labels separately."""
    shoes = {row[0] for row in selection if row[3].strip().upper() == 'SHOES'}
    with labels.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'query_file', 'article_id'}.issubset(reader.fieldnames or []):
            raise ValueError('Positive labels need query_file,article_id columns.')
        positive = [(row['query_file'], row['article_id']) for row in reader
                    if row['article_id'] in shoes]
    if not positive or len({name for name, _ in positive}) != len(positive):
        raise ValueError('Positive labels contain no unique shoe queries.')
    photos = output / 'negative_queries'
    expected = {f'{ident}.jpg' for ident, _ in chosen}
    if photos.exists() and (not photos.is_dir() or
                            {path.name for path in photos.iterdir()}
                            - expected - {name + '.part' for name in expected}):
        raise ValueError('Negative query folder contains unexpected files.')
    plan = {'source': 'Amazon Berkeley Objects (ABO), CC BY 4.0',
            'task': 'Known absent shoe IDs, photographed as catalogue images',
            'items': [list(item) for item in chosen]}
    plan_file = output / 'plan.json'
    if plan_file.exists() and json.loads(plan_file.read_text(encoding='utf-8')) != plan:
        raise ValueError('Existing output has another selection; choose a new --output.')
    photos.mkdir(parents=True, exist_ok=True)
    if not plan_file.exists():
        plan_file.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    for number, (ident, path) in enumerate(chosen, 1):
        target = photos / f'{ident}.jpg'
        if target.exists():
            if target.is_symlink():
                raise ValueError(f'Unexpected symlink: {target}')
            from PIL import Image
            with Image.open(target) as image:
                image.verify()
        else:
            data = fetch(path)
            temporary = target.with_name(target.name + '.part')
            temporary.write_bytes(data)
            os.replace(temporary, target)
        if number % 10 == 0 or number == len(chosen):
            print(f'Prepared {number}/{len(chosen)} absent shoe photos', flush=True)
    with (output / 'positive_pairs.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('query_file', 'article_id'))
        writer.writerows(positive)
    return len(positive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--listings', type=Path, default=Path('data/abo/source/abo-listings.tar'))
    parser.add_argument('--image-metadata', type=Path, default=Path('data/abo/source/images.csv.gz'))
    parser.add_argument('--pilot', type=Path, default=Path('data/abo/pilot'))
    parser.add_argument('--labels', type=Path, default=Path('data/abo/pilot/visual_pairs_holdout.csv'))
    parser.add_argument('--output', type=Path, default=Path('data/abo/no_match'))
    parser.add_argument('--count', type=int, default=30)
    args = parser.parse_args()
    try:
        selection = json.loads((args.pilot / 'plan.json').read_text(encoding='utf-8'))['selection']
        chosen = choose_absent(candidates(args.listings, image_paths(args.image_metadata)),
                               selection, args.count)
        positives = prepare(selection, chosen, args.labels, args.output)
        print(f'{positives} known shoe matches; {len(chosen)} absent shoes in {args.output}')
    except (OSError, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI ABO no-match sample: {exc}\n')


if __name__ == '__main__':
    main()
