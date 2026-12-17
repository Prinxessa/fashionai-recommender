"""Make a small, separate fashion cross-view pilot from official ABO metadata.

Download only selected 256px catalogue images. Read the ABO license and obtain
the listings archive and images.csv.gz from the official dataset page first.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import time
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen


IMAGE_BASE = 'https://amazon-berkeley-objects.s3.amazonaws.com/images/small/'
FASHION_TYPES = frozenset({'SHIRT', 'BLOUSE', 'DRESS', 'JACKET', 'COAT',
                           'SWEATER', 'SKIRT', 'JEANS', 'TROUSERS', 'PANTS',
                           'CARDIGAN', 'HOODIE', 'LEGGINGS', 'VEST', 'SHORTS',
                           'SNEAKERS', 'SHOES', 'BOOTS'})
ITEM_ID = re.compile(r'^[A-Za-z0-9_-]{1,80}$')


def image_paths(metadata):
    paths = {}
    with gzip.open(metadata, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'image_id', 'path'}.issubset(reader.fieldnames or []):
            raise ValueError('ABO image metadata needs image_id and path columns.')
        for row in reader:
            path = row['path']
            parts = PurePosixPath(path).parts
            if (len(parts) < 2 or path.startswith('/') or '..' in parts
                    or PurePosixPath(path).suffix.lower() not in {'.jpg', '.jpeg', '.png'}):
                raise ValueError(f'Unexpected ABO image path: {path}')
            paths[row['image_id']] = path
    return paths


def candidates(archive_path, paths):
    """Stream the listings archive; keep fashion items with two distinct views."""
    found = {}
    with tarfile.open(archive_path, 'r:*') as archive:
        for member in archive:
            if not member.isfile() or not re.fullmatch(r'listings/metadata/listings_[0-9a-f]+\.json\.gz', member.name):
                continue
            fileobj = archive.extractfile(member)
            with gzip.open(fileobj, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    item = json.loads(line)
                    ident = item.get('item_id', '')
                    product_types = [str(part.get('value', '')).strip().upper()
                                     for part in item.get('product_type', [])]
                    types = ' '.join(product_types)
                    if not isinstance(ident, str) or not ITEM_ID.fullmatch(ident) or not FASHION_TYPES.intersection(product_types):
                        continue
                    primary = item.get('main_image_id')
                    alternate = next((image_id for image_id in item.get('other_image_id', [])
                                      if image_id != primary and image_id in paths), None)
                    if primary in paths and alternate and ident not in found:
                        found[ident] = (paths[primary], paths[alternate], types)
    return found


def choose(items, gallery_count, query_count):
    if gallery_count < 12 or not 1 <= query_count <= gallery_count:
        raise ValueError('Use at least 12 gallery items and between 1 and gallery_count queries.')
    # Fixed ordering makes the local subset reproducible regardless of tar order.
    ordered = sorted(items, key=lambda ident: (hashlib.sha256(ident.encode()).digest(), ident))
    selected, used_paths = [], set()
    for ident in ordered:
        primary, alternate, types = items[ident]
        if primary in used_paths or alternate in used_paths or primary == alternate:
            continue
        selected.append((ident, primary, alternate, types))
        used_paths.update((primary, alternate))
        if len(selected) == gallery_count:
            break
    if len(selected) < gallery_count:
        raise ValueError(f'Only {len(selected)} eligible image-distinct fashion items; lower --gallery-count.')
    return selected, {item[0] for item in selected[:query_count]}


def fetch_image(path):
    url = IMAGE_BASE + quote(path, safe='/')
    for attempt in range(5):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read(3_000_001)
            break
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 4:
                raise
        except (TimeoutError, URLError, OSError):
            if attempt == 4:
                raise
        print(f'Retrying slow image request ({attempt + 1}/4): {path}', flush=True)
        time.sleep(min(2 ** attempt, 8))
    if not 0 < len(data) <= 3_000_000:
        raise ValueError(f'ABO image empty or too large: {path}')
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert('RGB')
        output = io.BytesIO()
        rgb.save(output, format='JPEG', quality=90)
    return output.getvalue()


def materialize(selection, query_ids, output, fetch=fetch_image):
    gallery = output / 'gallery'
    queries = output / 'queries'
    labels = output / 'visual_pairs.csv'
    sample = output / 'sample.json'
    plan_path = output / 'plan.json'
    if sample.exists():
        raise ValueError(f'{output} already has a completed pilot; use a new --output.')
    plan = {'selection': [list(item) for item in selection], 'query_ids': sorted(query_ids)}
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf-8')) != plan:
        raise ValueError('Existing partial pilot uses a different selection; choose a new --output.')
    expected_gallery = {f'{ident}.jpg' for ident, *_ in selection}
    expected_queries = {f'q_{ident}.jpg' for ident in query_ids}
    if gallery.exists() and {p.name for p in gallery.iterdir()} - expected_gallery - {n + '.part' for n in expected_gallery}:
        raise ValueError('Unexpected files in partial gallery; choose a new --output.')
    if queries.exists() and {p.name for p in queries.iterdir()} - expected_queries - {n + '.part' for n in expected_queries}:
        raise ValueError('Unexpected files in partial queries; choose a new --output.')
    gallery.mkdir(parents=True, exist_ok=True)
    queries.mkdir(exist_ok=True)
    if not plan_path.exists():
        # An interrupted run from the initial version has no plan yet; its
        # filenames above must match this deterministic selection.
        plan_path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')

    def existing_or_fetch(destination, path):
        if destination.exists():
            from PIL import Image
            with Image.open(destination) as image:
                image.verify()
            return destination.read_bytes()
        data = fetch(path)
        temporary = destination.with_name(destination.name + '.part')
        temporary.write_bytes(data)
        os.replace(temporary, destination)
        return data

    rows = []
    for number, (ident, primary, alternate, _) in enumerate(selection, 1):
        gallery_file = gallery / f'{ident}.jpg'
        gallery_bytes = existing_or_fetch(gallery_file, primary)
        if ident in query_ids:
            filename = f'q_{ident}.jpg'
            query_bytes = existing_or_fetch(queries / filename, alternate)
            if hashlib.sha256(query_bytes).digest() == hashlib.sha256(gallery_bytes).digest():
                raise ValueError(f'ABO item {ident} has identical image bytes in two views.')
            rows.append((filename, ident))
        if number % 25 == 0 or number == len(selection):
            print(f'Downloaded {number}/{len(selection)} gallery items', flush=True)
    with labels.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('query_file', 'article_id'))
        writer.writerows(rows)
    sample.write_text(json.dumps({
        'source': 'Amazon Berkeley Objects (ABO), CC BY 4.0',
        'image_base': IMAGE_BASE, 'task': 'Two catalogue views of the same fashion product',
        'gallery_count': len(selection), 'query_count': len(rows),
        'selected_item_ids': [item[0] for item in selection],
    }, indent=2) + '\n', encoding='utf-8')
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--listings', type=Path, required=True, help='Official abo-listings.tar')
    parser.add_argument('--image-metadata', type=Path, required=True, help='Official images.csv.gz')
    parser.add_argument('--output', type=Path, default=Path('data/abo/pilot'))
    parser.add_argument('--gallery-count', type=int, default=200)
    parser.add_argument('--query-count', type=int, default=50)
    args = parser.parse_args()
    try:
        paths = image_paths(args.image_metadata)
        items = candidates(args.listings, paths)
        selection, query_ids = choose(items, args.gallery_count, args.query_count)
        count = materialize(selection, query_ids, args.output)
        print(f'ABO cross-view pilot ready: {len(selection)} gallery items, {count} queries in {args.output}')
    except (ValueError, OSError, tarfile.TarError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI ABO pilot: {exc}\n')


if __name__ == '__main__':
    main()
