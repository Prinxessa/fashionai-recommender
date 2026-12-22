"""Fit a score-gap rejection rule on development queries; evaluate once on test.

Consumes two private visual_reliability.py reports from the same gallery index.
This is an offline experiment, not a calibrated probability or a demo setting.
"""
import argparse
import hashlib
import json
from pathlib import Path


def labelled_rows(report):
    correct = [(row['top_two_margin'], True) for row in report['positives']
               if row['rank'] == 1]
    wrong = [(row['top_two_margin'], False) for row in report['positives']
             if row['rank'] != 1]
    absent = [(row['top_two_margin'], False) for row in report['negatives']]
    if any(margin is None for margin, _ in correct + wrong + absent):
        raise ValueError('A gallery with at least two shoes is required for margins.')
    return correct, wrong, absent


def validate_report(report):
    if (not report.get('index_sha256') or report.get('gallery_count', 0) < 2
            or len(report['positives']) != report['positive_count']
            or len(report['negatives']) != report['negative_count']
            or not report['positives'] or not report['negatives']):
        raise ValueError('Reports need nonempty, consistent labels and an index hash.')
    labelled_rows(report)


def validate(development, test):
    validate_report(development)
    validate_report(test)
    if (development['index_sha256'] != test['index_sha256']
            or development['gallery_count'] != test['gallery_count']):
        raise ValueError('Development and test must use the same gallery index.')
    def identities(report):
        return ({row['expected_id'] for row in report['positives']},
                {Path(row['photo']).stem for row in report['negatives']})
    dev_positive, dev_negative = identities(development)
    test_positive, test_negative = identities(test)
    if (dev_positive & test_positive or dev_negative & test_negative
            or (dev_positive | test_positive) & (dev_negative | test_negative)):
        raise ValueError('Development and test product identities must be disjoint.')


def counts(report, cutoff):
    correct, wrong, absent = labelled_rows(report)
    accepted = lambda rows: sum(margin > cutoff for margin, _ in rows)
    good, bad, missing = map(accepted, (correct, wrong, absent))
    total = len(correct) + len(wrong) + len(absent)
    return {'known_match_count': len(correct) + len(wrong),
            'correct_top1_count': len(correct), 'wrong_top1_count': len(wrong),
            'absent_count': len(absent), 'accepted_correct': good,
            'accepted_wrong': bad, 'accepted_absent': missing,
            'accepted_total': good + bad + missing,
            'coverage': (good + bad + missing) / total,
            'accepted_precision': (good / (good + bad + missing)
                                   if good + bad + missing else None),
            'correct_acceptance_rate': good / len(correct) if correct else None,
            'error_acceptance_rate': ((bad + missing) / (len(wrong) + len(absent))) }


def fit(development, maximum_error_rate=0.1):
    if not 0 <= maximum_error_rate <= 1:
        raise ValueError('Maximum development error acceptance rate must be in [0, 1].')
    validate_report(development)
    correct, wrong, absent = labelled_rows(development)
    margins = sorted({margin for margin, _ in correct + wrong + absent})
    # '>' makes the largest observed margin a valid reject-all cutoff.
    candidates = margins
    feasible = []
    for cutoff in candidates:
        metrics = counts(development, cutoff)
        if metrics['error_acceptance_rate'] <= maximum_error_rate + 1e-12:
            feasible.append((metrics['accepted_correct'],
                             -metrics['accepted_wrong'] - metrics['accepted_absent'],
                             cutoff, metrics))
    _, _, cutoff, development_metrics = max(feasible)
    return cutoff, development_metrics


def evaluate(development, test, maximum_error_rate=0.1):
    validate(development, test)
    cutoff, development_metrics = fit(development, maximum_error_rate)
    return {'decision': 'accept first result only when top-two margin > cutoff',
            'cutoff': cutoff, 'maximum_development_error_acceptance_rate': maximum_error_rate,
            'development': development_metrics, 'test': counts(test, cutoff),
            'index_sha256': development['index_sha256'],
            'note': ('Offline catalogue-view experiment. Threshold selected only on '
                     'development and evaluated on disjoint test identities. The score '
                     'gap is not a calibrated probability; this does not validate '
                     'consumer photos or turn on demo rejection.')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-error-accept-rate', type=float, default=0.1)
    args = parser.parse_args()
    try:
        development_bytes = args.development.read_bytes()
        development = json.loads(development_bytes)
        fingerprint = hashlib.sha256(development_bytes).hexdigest()
        if args.test is None and args.policy is None:
            cutoff, metrics = fit(development, args.max_error_accept_rate)
            result = {'cutoff': cutoff, 'development': metrics,
                      'maximum_development_error_acceptance_rate': args.max_error_accept_rate,
                      'index_sha256': development['index_sha256'],
                      'development_sha256': fingerprint,
                      'note': 'Fixed on development; do not change after inspecting test.'}
            print('Fixed development cutoff:', cutoff)
        elif args.test is not None and args.policy is not None:
            policy = json.loads(args.policy.read_text(encoding='utf-8'))
            test = json.loads(args.test.read_text(encoding='utf-8'))
            validate(development, test)
            if (policy['development_sha256'] != fingerprint
                    or policy['index_sha256'] != development['index_sha256']):
                raise ValueError('Policy does not match the fixed development report.')
            cutoff = policy['cutoff']
            if not isinstance(cutoff, (int, float)) or not -1 <= cutoff <= 1:
                raise ValueError('Policy cutoff is invalid.')
            result = {'decision': 'accept first result only when top-two margin > cutoff',
                      'cutoff': cutoff, 'development': policy['development'],
                      'test': counts(test, cutoff),
                      'index_sha256': development['index_sha256'],
                      'note': ('Offline catalogue-view experiment. The policy was fixed '
                               'on development before test evaluation. This does not '
                               'validate consumer photos or turn on demo rejection.')}
            print('Test accepted correct / wrong / absent:',
                  result['test']['accepted_correct'], result['test']['accepted_wrong'],
                  result['test']['accepted_absent'])
            print('Test coverage:', f"{result['test']['coverage']:.1%}")
        else:
            raise ValueError('Use --development alone to fit, or --development, --policy and --test to evaluate.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print('Private result:', args.output.resolve())
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.exit(2, f'FashionAI selective evaluation: {exc}\n')


if __name__ == '__main__':
    main()
