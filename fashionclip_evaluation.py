"""Frozen FashionCLIP text embeddings in the existing 12-slot evaluation.

Two steps: encode descriptions into a local, ignored cache; then evaluate the
same 0/3/6/12 slot budgets as content_evaluation.py. No model fine-tuning.
Requires numpy, torch, transformers for encoding; numpy for evaluation.
"""
import argparse
import hashlib
import html
import json
import math
import os
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
from itertools import islice
from pathlib import Path

from compare import articles, truth_for
from content_evaluation import CANDIDATE_LIMIT, MAX_HISTORY_ITEMS, TEXT_FIELDS, read_text
from discovery_evaluation import load_history
from neighbor_budget_evaluation import BUDGETS, K, evaluate_budgets
from rolling_evaluation import CUTOFFS, RollingModel


CHECKPOINT = 'patrickjohncyh/fashion-clip'
ORIGIN = 'fashionclip_text'


def eligible_ids(rows, weeks):
    """Only articles observed in at least one requested 28-day train window."""
    windows = [((date.fromisoformat(c) - timedelta(days=28)).isoformat(), c) for c in weeks]
    return sorted({item for day, _, item in rows
                   if any(start <= day < cutoff for start, cutoff in windows)})


def encode(data_dir, weeks, cache, batch_size, device, max_items=None):
    try:
        import numpy as np
        import torch
        import transformers
        from transformers import AutoTokenizer, CLIPModel
    except ImportError as exc:
        raise SystemExit('Install numpy, torch and transformers in a virtual environment first.') from exc
    if device == 'mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS is unavailable; use --device cpu.')
    article_file = data_dir / 'articles.csv'
    rows, _, source = load_history(data_dir / 'transactions_train.csv')
    ids = eligible_ids(rows, weeks)
    if max_items is not None:
        windows = [((date.fromisoformat(c) - timedelta(days=28)).isoformat(), c)
                   for c in weeks]
        counts = Counter(item for day, _, item in rows
                         if any(start <= day < cutoff for start, cutoff in windows))
        ids = sorted(counts, key=lambda item: (-counts[item], item))[:max_items]
    texts = read_text(article_file)
    if any(not texts.get(item, '').strip() for item in ids):
        raise ValueError('Some eligible articles have no usable text; inspect the metadata.')
    print(f'Encoding {len(ids):,} articles with {CHECKPOINT} on {device}...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, trust_remote_code=False)
    model = CLIPModel.from_pretrained(CHECKPOINT, trust_remote_code=False,
                                      use_safetensors=True)
    model.to(device).eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch = ids[start:start + batch_size]
            inputs = tokenizer([texts[item] for item in batch], padding=True,
                               truncation=True, max_length=77, return_tensors='pt')
            output = model.get_text_features(**{key: value.to(device) for key, value in inputs.items()})
            if isinstance(output, torch.Tensor):
                features = output
            elif getattr(output, 'text_embeds', None) is not None:
                features = output.text_embeds
            elif getattr(output, 'pooler_output', None) is not None:
                features = model.text_projection(output.pooler_output)
            else:
                raise ValueError('Unexpected FashionCLIP text-feature output.')
            features = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
            parts.append(features.cpu().numpy().astype('float32'))
            if start // batch_size % 25 == 0:
                print(f'Encoded {start + len(batch):,}/{len(ids):,}', flush=True)
    vectors = np.concatenate(parts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    metadata = {'model': CHECKPOINT,
                'model_revision': getattr(model.config, '_commit_hash', None),
                'fields': TEXT_FIELDS, 'weeks': weeks, 'sample_percent': 10,
                'max_items_debug': max_items,
                'articles_sha256': hashlib.sha256(article_file.read_bytes()).hexdigest(),
                'transactions_sha256': source['sha256'],
                'torch_version': torch.__version__,
                'transformers_version': transformers.__version__}
    temporary = cache.with_name(cache.name + '.tmp')
    with temporary.open('wb') as file:
        np.savez_compressed(file, ids=np.asarray(ids), vectors=vectors,
                            metadata=np.asarray(json.dumps(metadata)))
    os.replace(temporary, cache)
    print('Saved local embedding cache:', cache.resolve())


def load_cache(cache, article_file, source, weeks):
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit('Install numpy in a virtual environment first.') from exc
    with np.load(cache, allow_pickle=False) as data:
        ids = data['ids'].tolist()
        vectors = data['vectors'].astype('float32')
        metadata = json.loads(data['metadata'].item())
    if (metadata['model'] != CHECKPOINT or
            metadata['articles_sha256'] != hashlib.sha256(article_file.read_bytes()).hexdigest() or
            metadata['transactions_sha256'] != source['sha256'] or
            not set(weeks).issubset(metadata['weeks'])):
        raise ValueError('Embedding cache does not match this dataset or selected weeks. Re-encode.')
    if (len(ids) != len(set(ids)) or vectors.ndim != 2 or
            vectors.shape[0] != len(ids) or vectors.shape[1] < 1 or
            not np.isfinite(vectors).all()):
        raise ValueError('Embedding cache is incomplete or invalid.')
    return {item: vector for item, vector in zip(ids, vectors)}, metadata


class FashionCLIPModel(RollingModel):
    def __init__(self, rows, metadata, cutoff, history, embeddings,
                 candidate_limit=CANDIDATE_LIMIT):
        import numpy as np
        super().__init__(rows, metadata, cutoff)
        self.cutoff = cutoff
        self.all_history = history
        self.embeddings = embeddings
        self.candidates = [item for item in self.ranked[:candidate_limit] if item in embeddings]
        if not self.candidates:
            raise ValueError('No candidate articles in the embedding cache.')
        self.candidate_vectors = np.stack([embeddings[item] for item in self.candidates])

    @lru_cache(maxsize=20000)
    def content_ranked(self, user):
        import numpy as np
        recent = sorted(self.last_purchase.get(user, {}).items(),
                        key=lambda pair: (-date.fromisoformat(pair[1]).toordinal(), pair[0]))[:MAX_HISTORY_ITEMS]
        weighted = []
        cutoff_day = date.fromisoformat(self.cutoff)
        for item, purchased_on in recent:
            if item in self.embeddings:
                age = (cutoff_day - date.fromisoformat(purchased_on)).days
                weighted.append(math.exp(-age / 14) * self.embeddings[item])
        if not weighted:
            return ()
        query = np.sum(weighted, axis=0)
        norm = np.linalg.norm(query)
        if norm == 0:
            return ()
        scores = self.candidate_vectors @ (query / norm)
        old = {item for item, day in self.all_history.get(user, {}).items() if day < self.cutoff}
        eligible = ((item, float(score)) for item, score in zip(self.candidates, scores)
                    if item not in old and score > 0)
        return tuple(item for item, _ in sorted(eligible, key=lambda pair: (-pair[1], pair[0]))[:K])

    def recommend_with_sources(self, user, k=K, neighbor_budget=0):
        if k != K or neighbor_budget not in BUDGETS:
            raise ValueError('This experiment uses 12 slots and budgets 0, 3, 6, 12.')
        old = {item for item, day in self.all_history.get(user, {}).items() if day < self.cutoff}
        chosen = (self.content_ranked(user)[:neighbor_budget] if neighbor_budget else ())
        result = [(item, ORIGIN) for item in chosen]
        used = set(chosen)
        result.extend(islice(((item, 'popular_fallback') for item in self.ranked
                             if item not in old and item not in used), k - len(result)))
        return result


def write_report(result, path):
    table = []
    for week in result['weeks']:
        for budget in BUDGETS:
            p = week['policies'][str(budget)]
            table.append('<tr><td>' + html.escape(week['test_start']) + '</td><td>' + str(budget)
                         + '</td><td>' + f"{p['new_recall_macro']:.2%}" + '</td><td>'
                         + f"{p['overall_recall_macro']:.2%}" + '</td><td>'
                         + f"{p['neighbor_slot_share']:.2%}" + '</td></tr>')
    path.write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<title>FashionAI frozen FashionCLIP pilot</title><style>'
                    'body{font:17px system-ui;line-height:1.6;background:#f4f3ee;color:#20372f;'
                    'margin:0}main{max-width:1000px;margin:auto;padding:30px}'
                    'section,aside{background:white;padding:22px;border-radius:16px;margin:20px 0}'
                    'aside{background:#f8e7b7}table{border-collapse:collapse;width:100%}'
                    'td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}</style><main>'
                    '<h1>Does a pretrained fashion encoder help?</h1>'
                    '<aside>Exploratory offline test on previously inspected weeks. Frozen FashionCLIP '
                    'text features, no fine-tuning or image input. No causal discovery claim.</aside>'
                    '<section><p>Same top-3,000 training candidate limit, recent 10 purchases, '
                    '12 positions, old-article filtering, and popularity fallback as the TF-IDF pilot. '
                    'Actual content slots may be fewer than the maximum.</p><div style="overflow:auto">'
                    '<table><tr><th>Test starts</th><th>Content limit</th><th>New Recall@12</th>'
                    '<th>Overall Recall@12</th><th>Actual content slots</th></tr>'
                    + ''.join(table) + '</table></div></section>'
                    '<p>See results.json for paired customer bootstrap intervals, source checksums '
                    'and checkpoint metadata. This is a research pilot, not a deployed recommender.</p></main></html>',
                    encoding='utf-8')


def evaluate(args):
    article_file = args.data_dir / 'articles.csv'
    rows, history, source = load_history(args.data_dir / 'transactions_train.csv')
    embeddings, cache_meta = load_cache(args.cache, article_file, source, args.weeks)
    if cache_meta.get('max_items_debug') and not args.max_customers:
        raise ValueError('This cache contains a debug item subset. Re-encode without --max-items for a full run.')
    metadata = articles(article_file)
    result = {'method': 'Frozen FashionCLIP text embeddings; no fine-tuning',
              'checkpoint': cache_meta, 'cache_filename': args.cache.name,
              'source': source, 'sample_percent': 10, 'k': K,
              'candidate_limit': CANDIDATE_LIMIT, 'max_history_items': MAX_HISTORY_ITEMS,
              'max_customers_debug': args.max_customers,
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'weeks': []}
    args.output.mkdir(parents=True, exist_ok=True)
    for cutoff in args.weeks:
        model = FashionCLIPModel(rows, metadata, cutoff, history, embeddings)
        end = (date.fromisoformat(cutoff) + timedelta(days=7)).isoformat()
        truth = truth_for(rows, cutoff, end)
        if args.max_customers:
            truth = {user: truth[user] for user in sorted(truth)[:args.max_customers]}
        print(f'Evaluating frozen FashionCLIP {cutoff}: {len(truth)} customers', flush=True)
        result['weeks'].append({'test_start': cutoff,
                                'content_candidates': len(model.candidates),
                                'training_candidates': len(model.counts),
                                'policies': evaluate_budgets(model, truth, history, cutoff,
                                                             source_label=ORIGIN)})
        (args.output / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    write_report(result, args.output / 'report.html')
    print('Report:', (args.output / 'report.html').resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=['encode', 'evaluate'])
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path('reports/fashionclip/embeddings.npz'))
    p.add_argument('--output', type=Path, default=Path('reports/fashionclip'))
    p.add_argument('--weeks', nargs='+', choices=CUTOFFS, default=CUTOFFS)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    p.add_argument('--max-customers', type=int, help='Debug subset; not research evidence')
    p.add_argument('--max-items', type=int, help='Encode only this many articles for a smoke test')
    args = p.parse_args()
    if (args.batch_size < 1 or
            args.max_customers is not None and args.max_customers < 1 or
            args.max_items is not None and args.max_items < 1):
        p.error('batch-size, max-customers and max-items must be positive')
    if args.step == 'encode':
        encode(args.data_dir, args.weeks, args.cache, args.batch_size, args.device, args.max_items)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
