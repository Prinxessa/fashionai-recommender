"""Create a local shoe-only view of an existing ABO pilot without downloading images."""
import argparse
import json
import os
from pathlib import Path

from abo_pilot import ITEM_ID


def prepare(pilot, output):
    selection = json.loads((pilot / 'plan.json').read_text(encoding='utf-8'))['selection']
    shoes = [row[0] for row in selection if row[3].strip().upper() == 'SHOES']
    if not shoes or len(shoes) != len(set(shoes)) or any(not ITEM_ID.fullmatch(ident) for ident in shoes):
        raise ValueError('Invalid or empty shoe selection in pilot plan.')
    sources = [pilot / 'gallery' / f'{ident}.jpg' for ident in shoes]
    if any(not source.is_file() for source in sources):
        raise ValueError('Pilot gallery is incomplete; no new folder was created.')
    if output.exists() or output.is_symlink():
        expected = {source.name: source.resolve() for source in sources}
        if (output.is_symlink() or not output.is_dir()
                or {path.name for path in output.iterdir()} != set(expected)
                or any(not (output / name).is_symlink()
                       or (output / name).resolve() != source
                       for name, source in expected.items())):
            raise ValueError(f'Output folder contains unexpected files: {output}')
        return len(shoes), len(selection) - len(shoes)
    output.mkdir(parents=True, exist_ok=True)
    for source in sources:
        (output / source.name).symlink_to(os.path.relpath(source.resolve(), output.resolve()))
    return len(shoes), len(selection) - len(shoes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('data/abo/pilot'))
    parser.add_argument('--output', type=Path, default=Path('data/abo/footwear_gallery'))
    args = parser.parse_args()
    try:
        kept, excluded = prepare(args.pilot, args.output)
        print(f'Footwear gallery ready: {kept} shoes, {excluded} other items excluded; no images downloaded.')
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.exit(2, f'FashionAI footwear gallery: {exc}\n')


if __name__ == '__main__':
    main()
