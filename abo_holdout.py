"""Download new ABO alternate-view queries without changing the original gallery."""
import argparse
import csv
import json
import os
from pathlib import Path

from abo_pilot import fetch_image


def prepare(pilot, count=50, fetch=fetch_image):
    plan = json.loads((pilot / 'plan.json').read_text(encoding='utf-8'))
    sample = json.loads((pilot / 'sample.json').read_text(encoding='utf-8'))
    selection = plan['selection']
    gallery = pilot / 'gallery'
    if (count < 1 or count > len(selection) - len(plan['query_ids'])
            or sample['selected_item_ids'] != [item[0] for item in selection]
            or not all((gallery / f'{item[0]}.jpg').is_file() for item in selection)):
        raise ValueError('Original pilot is incomplete or too few unused items remain.')
    previous = set(plan['query_ids'])
    selected = [item for item in selection if item[0] not in previous][:count]
    output = pilot / 'queries_holdout'
    output.mkdir(exist_ok=True)
    expected = {f'q_{item[0]}.jpg' for item in selected}
    if any(path.name not in expected and
           path.name not in {name + '.part' for name in expected} for path in output.iterdir()):
        raise ValueError('Holdout folder contains unexpected files; inspect it before continuing.')
    rows = []
    for number, (ident, _, alternate, _) in enumerate(selected, 1):
        destination = output / f'q_{ident}.jpg'
        if destination.exists():
            from PIL import Image
            with Image.open(destination) as image:
                image.verify()
        else:
            temporary = destination.with_name(destination.name + '.part')
            temporary.write_bytes(fetch(alternate))
            os.replace(temporary, destination)
        rows.append((destination.name, ident))
        if number % 10 == 0 or number == len(selected):
            print(f'Holdout photos {number}/{len(selected)}', flush=True)
    labels = pilot / 'visual_pairs_holdout.csv'
    with labels.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('query_file', 'article_id'))
        writer.writerows(rows)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('data/abo/pilot'))
    parser.add_argument('--count', type=int, default=50)
    args = parser.parse_args()
    try:
        labels = prepare(args.pilot, args.count)
        print('New labelled queries:', labels.resolve())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'FashionAI ABO holdout: {exc}\n')


if __name__ == '__main__':
    main()
