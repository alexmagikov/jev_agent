"""Standalone first-verdict field audit. Does not use Jev as a ground-truth judge.

Input JSONL: {case_id, document_type, field, expected:{status,value},
 predicted:{status,value}, max_error_probability}. Export prepared fields after Python,
 not raw proposals. Review JSONL: {case_id, field, expected, predicted,
 equivalent:bool, reason:str}. Reviews bind to exact status/value snapshots.
Run from repo root: python -m src.evaluation.semantic rows.jsonl --reviews reviews.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from src.extraction.rules import comparable_value, equivalent_field_values


def snapshot(value):
    if value is None:
        return None
    if not isinstance(value, dict) or not {'status', 'value'} <= value.keys():
        raise ValueError('Expected prepared status/value object')
    return {'status': value['status'], 'value': value['value']}


def _status_equal(a, b):
    return a is not None and b is not None and a['status'] == b['status']


def compare_field(document_type, field, expected, predicted):
    """Return (historical strict, normalized, semantic-or-unreviewed).

    False normalized equality of free text is NOT automatically a semantic error.
    Numeric/status/literal mismatches remain errors. No blanket lemmatization.
    """
    a, b = snapshot(expected), snapshot(predicted)
    if not _status_equal(a, b):
        return False, False, False
    left, right = a['value'], b['value']
    strict = comparable_value(field, left) == comparable_value(field, right)
    normalized = equivalent_field_values(document_type, field, left, right)
    if normalized:
        return strict, True, True
    if left is None or right is None:
        return strict, False, False
    if field in ('recipient_name', 'subject') or field.endswith(('.description', '.unit')):
        return strict, False, None
    if field == 'items' and isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        # Do not let a subjective wording adjudication erase numeric differences.
        numbers = lambda items: Counter((x.get('quantity'), x.get('unit_price_rub')) for x in items)
        if all(isinstance(x, dict) for x in left + right) and numbers(left) == numbers(right):
            return strict, False, None
    return strict, False, False


def _metrics(counts, total):
    tp, fp, fn, tn = (counts[k] for k in ('tp','fp','fn','tn'))
    ratio = lambda a, b: a / b if b else None
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'unreviewed':total-tp-fp-fn-tn,
            'coverage':ratio(tp+fp+fn+tn,total),'precision':ratio(tp,tp+fp),
            'recall':ratio(tp,tp+fn),'fpr':ratio(fp,fp+tn),'f1':ratio(2*tp,2*tp+fp+fn)}


def score_fields(rows, reviews=(), *, threshold=0.8):
    if not 0 < threshold < 1:
        raise ValueError('Invalid threshold')
    rows = list(rows)
    review_map = {}
    for r in reviews:
        key = (r['case_id'],r['field'])
        if key in review_map or type(r['equivalent']) is not bool or not r['reason'].strip():
            raise ValueError(f'Invalid or duplicate independent review: {key}')
        review_map[key] = r
    counters = {k:Counter() for k in ('strict_v7','normalized','semantic_reviewed')}
    pending, seen, used = [], set(), set()
    for row in rows:
        key = (row['case_id'],row['field'])
        if key in seen:
            raise ValueError(f'Duplicate evaluated field: {key}')
        seen.add(key)
        a, b = snapshot(row['expected']), snapshot(row['predicted'])
        strict, normalized, semantic = compare_field(row['document_type'],row['field'],a,b)
        if key in review_map:
            r = review_map[key]
            if snapshot(r['expected']) != a or snapshot(r['predicted']) != b:
                raise ValueError(f'Stale review snapshots: {key}')
            if semantic is not None and semantic != r['equivalent']:
                raise ValueError(f'Review conflicts with deterministic contract: {key}')
            semantic = r['equivalent']
            used.add(key)
        score = float(row['max_error_probability'])
        if not 0 <= score <= 1:
            raise ValueError(f'Invalid error score: {key}')
        flagged = score >= threshold
        if semantic is None:
            pending.append({'case_id':key[0],'field':key[1],'expected':a,'predicted':b,
                            'equivalent':None,'reason':''})
        for mode, correct in zip(counters,(strict,normalized,semantic)):
            if correct is not None:
                outcome = ('fp' if flagged else 'tn') if correct else ('tp' if flagged else 'fn')
                counters[mode][outcome] += 1
    if set(review_map) != used:
        raise ValueError('Review file contains fields outside this audit')
    return {'threshold':threshold,'fields':len(rows),
            **{name:_metrics(count,len(rows)) for name,count in counters.items()},
            'semantic_complete':not pending,'manual_review_required':pending,
            'note':'semantic_reviewed metrics are conditional on reviewed/deterministic fields until semantic_complete=true.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rows',type=Path);p.add_argument('--reviews',type=Path);p.add_argument('--threshold',type=float,default=.8)
    a=p.parse_args()
    load=lambda f:[json.loads(s) for s in f.read_text(encoding='utf-8').splitlines() if s.strip()]
    print(json.dumps(score_fields(load(a.rows),load(a.reviews) if a.reviews else (),threshold=a.threshold),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
