"""Turn private visual-retrieval JSON reports into an aggregate Markdown summary.

The output contains counts and metrics, never query filenames, article IDs or
images. Review the text before sharing; source JSON remains private.
"""
import argparse
import json
from pathlib import Path


def render(retrieval, reliability):
    metrics = retrieval['metrics']
    queries = retrieval['queries']
    positives = reliability['positives']
    negatives = reliability['negatives']
    if (not queries or not negatives or len(queries) != metrics['query_count']
            or len(positives) != reliability['positive_count']
            or len(negatives) != reliability['negative_count']
            or metrics['gallery_count'] != reliability['gallery_count']):
        raise ValueError('Report counts or gallery sizes do not agree.')
    left = {row['query_file']: (row['article_id'], row['rank']) for row in queries}
    right = {row['photo']: (row['expected_id'], row['rank']) for row in positives}
    if (len(left) != len(queries) or len(right) != len(positives)
            or left != right):
        raise ValueError('Positive query IDs or ranks differ between reports.')
    if sum(row['rank'] == 1 for row in queries) != reliability['correct_top1_count']:
        raise ValueError('Correct-top-one count differs between reports.')
    for cutoff in (1, 5, 12):
        observed = sum(row['rank'] is not None and row['rank'] <= cutoff
                       for row in queries) / len(queries)
        if abs(observed - metrics[f'hit_at_{cutoff}']) > 1e-9:
            raise ValueError(f'Hit@{cutoff} differs from the query ranks.')
    if (retrieval.get('preprocess') != 'square-pad'
            or reliability.get('preprocess', 'square-pad') != 'square-pad'):
        raise ValueError('Reports must use the square-padded shoe setup.')
    if (retrieval.get('index_sha256') and reliability.get('index_sha256')
            and retrieval['index_sha256'] != reliability['index_sha256']):
        raise ValueError('Reports used different gallery indexes.')
    auc = reliability['top_score_auc_for_correct_top1']
    if auc is not None and not 0 <= auc <= 1:
        raise ValueError('AUC must be between zero and one.')
    auc_text = 'undefined (one outcome class missing)' if auc is None else f'{auc:.3f}'
    margin_auc = reliability.get('top_two_margin_auc_for_correct_top1')
    if margin_auc is not None and not 0 <= margin_auc <= 1:
        raise ValueError('Margin AUC must be between zero and one.')
    def auc_text_for(key):
        if key not in reliability:
            return 'not measured (rerun reliability evaluation)'
        value = reliability[key]
        if value is None:
            return 'undefined (one outcome class missing)'
        if not 0 <= value <= 1:
            raise ValueError(f'{key} must be between zero and one.')
        return f'{value:.3f}'

    margin_text = auc_text_for('top_two_margin_auc_for_correct_top1')
    wrong_text = auc_text_for('top_two_margin_auc_vs_wrong_product')
    absent_text = auc_text_for('top_two_margin_auc_vs_absent_product')
    overlap = 'yes' if reliability['overlapping_score_ranges'] else 'no'
    return ("# FashionAI shoe retrieval: aggregate local evaluation\n\n"
            "**Task:** retrieve the exact same product from another ABO catalogue view. "
            f"The {metrics['gallery_count']}-item gallery contains shoes only. "
            "These are not shopper photos.\n\n"
            "| Measure | Result |\n| --- | ---: |\n"
            f"| Gallery shoes | {metrics['gallery_count']} |\n"
            f"| Labelled alternate-view queries | {metrics['query_count']} |\n"
            f"| Exact item first (Hit@1) | {reliability['correct_top1_count']}/{metrics['query_count']} "
            f"({metrics['hit_at_1']:.1%}) |\n"
            f"| Exact item in five (Hit@5) | {metrics['hit_at_5']:.1%} |\n"
            f"| Exact item in twelve (Hit@12) | {metrics['hit_at_12']:.1%} |\n"
            f"| MRR@12 | {metrics['mrr_at_12']:.3f} |\n"
            f"| Absent shoe queries | {reliability['negative_count']} |\n"
            f"| Match and no-match top-score ranges overlap | {overlap} |\n"
            f"| Top-score AUC for correct first result | {auc_text} |\n"
            f"| Top-two margin AUC for correct first result | {margin_text} |\n"
            f"| Margin AUC versus wrong catalogue product | {wrong_text} |\n"
            f"| Margin AUC versus absent product | {absent_text} |\n\n"
            "**Interpretation:** AUC describes how often a correct first result has a "
            "higher score than an incorrect or absent-product result in this sample. "
            "The margin compares the first and second scores; its AUC uses the same "
            "outcome labels. The separate AUCs show whether the margin distinguishes "
            "wrong catalogue products and absent products equally well. Comparing "
            "these signals on this evaluated set is "
            "exploratory, not an independent validation of a chosen rule. "
            "It is not a calibrated probability, and no acceptance cutoff was chosen. "
            "The query sets and gallery differ from the earlier inspected pilot, so "
            "their percentages are not a controlled improvement comparison.\n\n"
            "**Limits:** A small catalogue and alternate catalogue views do not establish "
            "performance on consumer photos, other product categories, or a brand's "
            "inventory. Further tuning on these evaluated queries would require a new "
            "untouched test set for a final unbiased estimate.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieval', type=Path, default=Path('reports/abo/fresh_shoe_retrieval.json'))
    parser.add_argument('--reliability', type=Path, default=Path('reports/abo/fresh_shoe_reliability.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/abo/fresh_shoe_summary.md'))
    args = parser.parse_args()
    try:
        retrieval = json.loads(args.retrieval.read_text(encoding='utf-8'))
        reliability = json.loads(args.reliability.read_text(encoding='utf-8'))
        summary = render(retrieval, reliability)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary, encoding='utf-8')
        print('Aggregate summary:', args.output.resolve())
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI visual summary: {exc}\n')


if __name__ == '__main__':
    main()
