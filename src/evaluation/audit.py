"""First-verdict audit v2. Raw probabilities are interpreted exactly once.
Only comparable fields of the first prepared candidate with a complete answer
are eligible; failed calls, wrong routing and absent candidates are coverage losses.
No model calls and no reference labels in verification prompts.
"""
from collections import Counter
from .semantic import score_fields, compare_field, snapshot
from .metrics import field_matches

from src.verification.scores import NOUL_SEMANTICS, error_probability

AUDIT_METRICS_VERSION = 2


def round_error_scores(round_, fields):
    """Group all checks, including items[i] attributes, by root field."""
    answers = round_.get('answers')
    if not isinstance(answers, dict) or not answers:
        return {}
    questions = round_.get('questions')
    if not isinstance(questions, dict) or set(questions) != set(answers):
        raise ValueError('Incomplete question/answer set')
    semantics = round_.get('noul_semantics')
    scores = {}
    for key, answer in answers.items():
        path, sep, _ = key.partition('::')
        root = path.split('[', 1)[0].split('.', 1)[0]
        if not sep or root not in fields:
            raise ValueError(f'Unexpected check: {key}')
        score = error_probability(answer['noul'], semantics)
        scores.setdefault(root, {})[key] = score
    recorded = round_.get('error_scores')
    if recorded is not None and recorded != {k:v for checks in scores.values() for k,v in checks.items()}:
        raise ValueError('Recorded error scores disagree with raw probability/polarity')
    return scores


def first_verdict_rows(records, labels):
    """Export all scored comparable roots; no later-candidate substitution."""
    targets = {x['case_id']: x for x in labels}
    rows, skipped = [], []
    for record in records:
        cid = record['case_id']; target = targets[cid]
        fields = target['fields']
        if not fields:
            continue
        decision = record.get('decision') or record.get('before') or {}
        if decision.get('document_type') != target['document_type']:
            skipped.append({'case_id':cid,'reason':'wrong_or_absent_routing','fields':len(fields)})
            continue
        candidates = record.get('candidates', [])
        verdicts = [r for r in record.get('jev_rounds', []) if r.get('answers')]
        if not candidates or not verdicts or verdicts[0].get('candidate_index') != 0:
            skipped.append({'case_id':cid,'reason':'no_first_candidate_verdict','fields':len(fields)})
            continue
        first = verdicts[0]
        prepared = candidates[0]['checked_fields']
        scores = round_error_scores(first, prepared)
        threshold = first.get('wrong_threshold')
        if type(threshold) not in (float,int) or not 0 < threshold < 1:
            raise ValueError('Missing or invalid first-verdict threshold')
        for name, expected in fields.items():
            if name not in prepared or not scores.get(name):
                skipped.append({'case_id':cid,'field':name,'reason':'unassessed_field','fields':1})
                continue
            checks = scores[name]
            rows.append({'case_id':cid,'document_type':target['document_type'],'field':name,
                         'expected':snapshot(expected),'predicted':snapshot(prepared[name]),
                         'max_error_probability':max(checks.values()),'threshold':threshold,
                         'flagged_checks':[key for key, score in checks.items() if score >= threshold]})
    return rows, skipped


def calculate_detection_metrics(records, labels, *, reviews=()):
    """Оценить обнаружение ошибок по первому вердикту и независимой разметке."""
    rows, skipped = first_verdict_rows(records, labels)
    thresholds = {r['threshold'] for r in rows}
    if len(thresholds) > 1:
        raise ValueError('Cannot pool verdicts at different operating thresholds')
    threshold = next(iter(thresholds), .8)
    scores = score_fields(rows, reviews, threshold=threshold)
    details = []
    for row in rows:
        _, correct, _ = compare_field(row['document_type'], row['field'],row['expected'],row['predicted'])
        flagged = row['max_error_probability'] >= threshold
        details.append({'case_id':row['case_id'],'field':row['field'],'error_present':not correct,
                        'flagged':flagged,'outcome':('fp' if flagged else 'tn') if correct else ('tp' if flagged else 'fn'),
                        'max_error_probability':row['max_error_probability'],'threshold':threshold,
                        'flagged_checks':row['flagged_checks']})
    total = sum(len(x['fields']) for x in labels)
    return {'version':AUDIT_METRICS_VERSION,'unit':'root_field','ground_truth':'normalized v3.1 status/value',
            'total_cases':len(labels),'evaluated_cases':len({r['case_id'] for r in rows}),
            'total_fields':total,'evaluated_fields':len(rows),'unassessed_fields':total-len(rows),
            'field_coverage':len(rows)/total if total else None, 'threshold':threshold,
            **scores['normalized'], 'details':details,'unassessed':skipped,
            'strict_v7':scores['strict_v7'],'normalized':scores['normalized'],
            'semantic_reviewed':scores['semantic_reviewed'],'semantic_complete':scores['semantic_complete'],
            'manual_review_required':scores['manual_review_required'],
            'note':'First-verdict metrics conditional on comparable, scored fields; strict uses current labels. Semantic metrics conditional on independently adjudicated/deterministic fields.'}


def calculate_field_outcomes(records, labels, *, detection=None):
    """Track normalized first-to-final outcomes. Counters may overlap; rejection is not correction."""
    detection = detection if detection is not None else calculate_detection_metrics(records,labels)
    by_id = {r['case_id']:r for r in records}; targets = {r['case_id']:r for r in labels}
    counters = Counter(); details = []
    keys = ('corrected','detected_and_review','missed','regressed_by_repair','false_review',
            'detected_and_rejected','false_rejection','withheld_fields','other_review','unknown_final')
    for d in detection['details']:
        cid, name = d['case_id'], d['field']; record=by_id[cid]; target=targets[cid]
        after=record.get('after'); initial=d['error_present']; flagged=d['flagged']; outcomes=[]
        final_correct=None; last_correct=None; stages=[]; disposition='unknown'; doc_disposition='unknown'
        if after is not None:
            doc_disposition=(after.get('validation') or {}).get('status','unknown')
            field=after.get('fields',{}).get(name) if after['document_type']==target['document_type'] else None
            final_correct=field_matches(target['document_type'],name,target['fields'][name],field,allow_aliases=True)
            stages=sorted({issue['stage'] for issue in (after.get('validation') or {}).get('issues',[])
                           if issue.get('path','').split('[',1)[0].split('.',1)[0]==name})
            review=bool(field and field.get('validation_status')=='needs_review') or bool(stages)
            disposition='needs_review' if review else ('passed' if doc_disposition=='passed' else 'document_review' if doc_disposition=='needs_review' else 'unknown')
            if initial and final_correct: outcomes.append('corrected')
            if not initial and not final_correct: outcomes.append('regressed_by_repair')
            if initial and not final_correct and review and flagged: outcomes.append('detected_and_review')
            if initial and not final_correct and not flagged and disposition=='passed': outcomes.append('missed')
            if not initial and review and flagged and 'semantic' in stages: outcomes.append('false_review')
            elif review: outcomes.append('other_review')
        elif record.get('status')=='rejected':
            disposition=doc_disposition='rejected'; outcomes.append('withheld_fields')
            if initial and flagged: outcomes.append('detected_and_rejected')
            if not initial and flagged: outcomes.append('false_rejection')
        else: outcomes.append('unknown_final')
        if record.get('candidates'):
            last=record['candidates'][-1]['checked_fields'].get(name)
            last_correct=field_matches(target['document_type'],name,target['fields'][name],last,allow_aliases=True)
        counters.update(outcomes)
        details.append({'case_id':cid,'field':name,'initial_error':initial,'initial_flagged':flagged,
                        'initial_outcome':d['outcome'],'final_correct':final_correct,'last_candidate_correct':last_correct,
                        'final_disposition':disposition,'document_disposition':doc_disposition,
                        'review_origin':'+'.join(stages) or None,'review_stages':stages,'outcomes':outcomes})
    return {'version':2,'unit':'root_field','counters_overlap':True,**{k:counters[k] for k in keys},
            'linked_fields':len(details),'unassessed_fields':detection['unassessed_fields'],'details':details,
            'note':'Normalized v3.1. Rejected fields are withheld, not corrected. False rejection counts initially correct flagged fields in rejected documents, not causal proof.'}


def print_detection_metrics(result):
    print(f"First verdict: {result['evaluated_fields']}/{result['total_fields']} сопоставимых полей")
    for name in ('strict_v7','normalized','semantic_reviewed'):
        m=result[name]; ratio=lambda k: 'н/д' if m[k] is None else f'{m[k]:.2%}'
        print(f"  {name}: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}; recall={ratio('recall')}, precision={ratio('precision')}, FPR={ratio('fpr')}; не размечено={m['unreviewed']}")


def print_field_outcomes(result):
    print(f"После ремонта (normalized): исправлено {result['corrected']}; испорчено {result['regressed_by_repair']}; удержано при отказе {result['withheld_fields']}; неизвестный исход {result['unknown_final']}")


def ranking_metrics(scored):
    """ROC-AUC with half-credit for ties and non-interpolated average precision."""
    groups = {}
    for score, error in scored:
        group = groups.setdefault(score, [0, 0])
        group[0 if error else 1] += 1
    positives = sum(group[0] for group in groups.values())
    negatives = sum(group[1] for group in groups.values())
    tp = fp = area = ap = 0
    for positive, negative in (groups[score] for score in sorted(groups, reverse=True)):
        area += negative * (tp + positive / 2)
        tp += positive
        fp += negative
        ap += positive * tp / (tp + fp)
    return {
        "roc_auc": area / (positives * negatives) if positives and negatives else None,
        "average_precision": ap / positives if positives else None,
    }
