"""Prepare private, unlabelled CSV templates for a small brand pilot.

This reads local product and optional query photo filenames only. A human must
fill product facts, stock, and query labels before the demo or evaluation runs.
"""
import argparse
import csv
from pathlib import Path

from brand_catalogue import FIELDS
from visual_evaluation import digest
from visual_search import IMAGE_TYPES, catalogue


LABEL_FIELDS = ('query_file', 'article_id', 'selected_category')


def query_files(folder, images):
    if not folder.is_dir():
        raise ValueError(f'Query directory does not exist: {folder}')
    if any(path.resolve().is_relative_to(folder.resolve()) for path in images.values()):
        raise ValueError('Query photos must be separate from the product photo folder.')
    paths = sorted(path for path in folder.rglob('*') if path.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise ValueError('Query folder has no JPG, PNG or WebP photos.')
    catalogue_digests = {digest(path) for path in images.values()}
    for path in paths:
        if (not path.is_file() or path.is_symlink()
                or path.parent.resolve() != folder.resolve()):
            raise ValueError(f'Query photo must be a regular file directly in the folder: {path.name}')
        if digest(path) in catalogue_digests:
            raise ValueError(f'Query {path.name} copies a catalogue photo; take a separate view.')
    return paths


def prepare(images_folder, queries_folder, output_dir, labels_only=False):
    if labels_only and queries_folder is None:
        raise ValueError('--labels-only needs --queries.')
    images = catalogue(images_folder)
    if queries_folder is not None:
        queries = query_files(queries_folder, images)
    else:
        queries = None
    products_path = output_dir / 'products.csv'
    labels_path = output_dir / 'labels.csv'
    targets = ([] if labels_only else [products_path]) + ([labels_path] if queries is not None else [])
    if labels_only and not products_path.is_file():
        raise ValueError('Prepare products.csv before using --labels-only.')
    if any(path.exists() for path in targets):
        raise ValueError('A template already exists; move it aside before preparing a new one.')
    output_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of private manual edits.
    if not labels_only:
        with products_path.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for ident in sorted(images):
                writer.writerow((ident, '', '', '', '', '', '', ''))
    if queries is not None:
        with labels_path.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(LABEL_FIELDS)
            for path in queries:
                writer.writerow((path.name, '', ''))
    return products_path, labels_path if queries is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--queries', type=Path,
                        help='Optional separate views; can be prepared later')
    parser.add_argument('--output-dir', type=Path, default=Path('data/brand'))
    parser.add_argument('--labels-only', action='store_true',
                        help='Preserve an existing products.csv and prepare labels later')
    args = parser.parse_args()
    try:
        products, labels = prepare(args.images, args.queries, args.output_dir, args.labels_only)
        if not args.labels_only:
            print('Unfilled private product template:', products.resolve())
        if labels:
            print('Unfilled private query labels:', labels.resolve())
        print('Fill and verify every product row and query label by hand before use.')
    except (ValueError, OSError) as exc:
        parser.exit(2, f'FashionAI brand pilot: {exc}\n')


if __name__ == '__main__':
    main()
