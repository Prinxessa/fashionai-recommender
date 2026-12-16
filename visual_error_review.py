"""Make a private, local photo review of missed visual retrieval queries."""
import argparse
import html
import json
from pathlib import Path

from visual_search import catalogue


def image_tag(path, description):
    return (f'<img src="{html.escape(path.resolve().as_uri(), quote=True)}" '
            f'alt="{html.escape(description, quote=True)}" loading="lazy">')


def render(results, gallery, queries, output):
    data = json.loads(results.read_text(encoding='utf-8'))
    images = catalogue(gallery)
    if not queries.is_dir() or not isinstance(data.get('queries'), list):
        raise ValueError('Expected a query folder and visual_evaluation.py results JSON.')
    if data.get('metrics', {}).get('gallery_count') != len(images):
        raise ValueError('The gallery differs from the one in the evaluation results.')
    misses = [row for row in data['queries'] if row['rank'] != 1]
    cards = []
    for row in misses:
        filename, expected = row['query_file'], row['article_id']
        if filename != Path(filename).name or filename in {'.', '..'} or expected not in images:
            raise ValueError('Invalid query or product ID in evaluation results.')
        query = queries / filename
        if not query.is_file() or query.is_symlink():
            raise ValueError(f'Missing query photo: {filename}')
        matched = row.get('top_article_ids', [])[:5]
        if any(ident not in images for ident in matched):
            raise ValueError('Evaluation results reference a product absent from the gallery.')
        rank = row['rank'] if row['rank'] is not None else 'outside top 12'
        top = ''.join(f'<figure>{image_tag(images[ident], ident)}<figcaption>'
                      f'{html.escape(ident)}</figcaption></figure>' for ident in matched)
        cards.append(f'<section><h2>{html.escape(filename)} · rank {rank}</h2>'
                     f'<div class="photos"><figure>{image_tag(query, "Query photo")}'
                     f'<figcaption>Query photo</figcaption></figure>'
                     f'<figure>{image_tag(images[expected], "Correct product")}'
                     f'<figcaption>Correct: {html.escape(expected)}</figcaption></figure></div>'
                     f'<h3>Top five returned</h3><div class="photos">{top}</div></section>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>Private visual retrieval error review</title>'
            '<style>body{font:16px system-ui;margin:2rem auto;max-width:1100px;color:#20332c}'
            'section{border:1px solid #ccc;border-radius:12px;padding:1rem;margin:1rem 0}'
            '.photos{display:flex;flex-wrap:wrap;gap:1rem}figure{margin:0;width:150px}'
            'img{width:150px;height:150px;object-fit:contain;background:#f4f4f4}'
            'figcaption{overflow-wrap:anywhere;font-size:14px}</style>'
            f'<h1>Visual retrieval error review</h1><p>{len(misses)} rank-one misses '
            f'out of {len(data["queries"])} queries. Catalogue views only; this is '
            'not a shopper-photo test.</p>' + ''.join(cards) + '</html>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    return len(misses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('reports/abo/evaluation.json'))
    parser.add_argument('--gallery', type=Path, default=Path('data/abo/pilot/gallery'))
    parser.add_argument('--queries', type=Path, default=Path('data/abo/pilot/queries'))
    parser.add_argument('--output', type=Path, default=Path('reports/abo/error_review.html'))
    args = parser.parse_args()
    try:
        count = render(args.results, args.gallery, args.queries, args.output)
        print(f'Private review: {count} rank-one misses in {args.output.resolve()}')
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI error review: {exc}\n')


if __name__ == '__main__':
    main()
