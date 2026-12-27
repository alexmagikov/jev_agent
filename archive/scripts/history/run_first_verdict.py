"""Dev-only, first-verdict comparison of c-split and its first-verdict variants.
Default: local preflight. --live explicitly authorizes one Jev call per draft.
The reference trace must contain the complete c-split first verdicts; no
classification, extraction, repair, automatic retries or test access.
"""
import argparse
import asyncio
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from scripts.shared.paths import ROOT
from scripts.shared.audit_jev import AuditDecisionModel, read_latest, load_initial_seeds, file_sha256
from src.evaluation.audit import calculate_detection_metrics, first_verdict_rows, round_error_scores
from src.providers.jev import decision_sdk_options
from src.extraction.fields import prepare_fields
from src.extraction.rules import CONTRACT_VERSION
from src.main import load_cases, load_labels, estimate_usage_costs
from src.research.journal import load_jsonl
from src.evaluation.semantic import compare_field, score_fields
from src.settings import DecisionModelSettings
from src.verification.checks import (
    NUMERIC_FOCUS_RULE, negative_state_rules, parse_check_key, verify_fields, verifier_noul_semantics,
)
from src.verification.scores import NOUL_SEMANTICS

DATA = ROOT / 'data/v3'
ARCHITECTURES = ('c-split', 'c-split-refined', 'c-split-value-refined', 'c-split-status-refined',
                 'c-split-numeric-focus', 'c-split-negative')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class Capture:
    """The no-client path uses synthetic responses solely for local validation."""
    def __init__(self, client=None, expected=None):
        self.client = client
        self.expected = expected
        self.name = getattr(client, 'name', 'offline-no-api')
        self.entry = None

    async def ainvoke(self, state, questions, response_model):
        require(self.entry is None, 'Unexpected repeated verification call')
        payload = {'state': state.model_dump(mode='json'), 'questions': questions.model_dump(mode='json')}
        if self.expected is not None:
            require(payload == self.expected, 'Live payload differs from preflight')
        self.entry = payload
        if self.client is None:
            return response_model.model_validate({'answers': {key: {'noul': 0.99} for key in questions.root}})
        response = await self.client.ainvoke(state, questions, response_model)
        self.entry['answers'] = response.model_dump(mode='json')['answers']
        return response


def rank_metrics(rows, reviews):
    # Reviews have already been snapshot-validated by score_fields.
    review_map = {(r['case_id'], r['field']): r['equivalent'] for r in reviews}
    groups = {}
    for row in rows:
        key = (row['case_id'], row['field'])
        _, _, correct = compare_field(row['document_type'], row['field'], row['expected'], row['predicted'])
        correct = review_map.get(key, correct)
        if correct is None:
            continue
        score = row['max_error_probability']
        counts = groups.setdefault(score, [0, 0])
        counts[0 if not correct else 1] += 1
    p = sum(x[0] for x in groups.values())
    n = sum(x[1] for x in groups.values())
    tp = fp = ap = auc = 0
    for pos, neg in (groups[s] for s in sorted(groups, reverse=True)):
        tp += pos
        fp += neg
        if p:
            ap += pos / p * tp / (tp + fp)
        auc += pos * (n - fp + neg / 2)
    return {'positives': p, 'negatives': n, 'roc_auc': auc / (p*n) if p and n else None,
            'average_precision': ap if p else None}


def assert_polarity_only(base, negative):
    expected_state = deepcopy(base['state'])
    expected_state['rules'] = negative_state_rules(expected_state['rules'])
    require(expected_state == negative['state'], 'State differs beyond polarity')
    require(list(base['questions']) == list(negative['questions']), 'Question keys/order changed')
    for key in base['questions']:
        a, b = deepcopy(base['questions'][key]), deepcopy(negative['questions'][key])
        require(a['instructions'].pop('question') != b['instructions'].pop('question'), f'{key}: question not inverted')
        criteria = a.pop('criteria')
        require(b.pop('criteria') == {'true': criteria['false'].replace('Never false merely', 'Never true merely'),
                                      'false': criteria['true']}, f'{key}: criteria not inverted')
        require(a == b, f'{key}: non-polarity payload changed')
    return len(base['questions'])


def assert_text_only(base, refined):
    require(list(base) == list(refined), 'Question keys/order changed')
    changed = 0
    for key in base:
        a, b = deepcopy(base[key]), deepcopy(refined[key])
        if 'python_requisite_facts' in a['instructions']['field']:
            require(a == b, f'Literal-specific question changed: {key}')
        changed += a != b
        for q in (a, b):
            q['instructions'].pop('question')
            q.pop('criteria')
        require(a == b, f'Non-text question payload changed: {key}')
    return changed


def assert_numeric_focus_only(base, focused, document_type):
    require(list(base) == list(focused), 'Question keys/order changed')
    changed = 0
    for key, question in base.items():
        path, _ = parse_check_key(key)
        expected = question
        if document_type == 'invoice_draft' and (
            path == 'amount_rub' or path.endswith(('.unit_price_rub', '.quantity'))
        ):
            expected = deepcopy(question)
            expected['instructions']['rules'].append(NUMERIC_FOCUS_RULE)
            changed += 1
        require(expected == focused[key], f'Unexpected numeric focus payload for {key}')
    return changed


async def preflight(args):
    cases = load_cases(args.input, 'dev')
    require(len(cases) == 50, 'Expected exactly 50 v3 dev cases; refusing a different sample')
    labels = load_labels(args.labels, {case.case_id for case in cases})
    reviews = load_jsonl(args.reviews)
    reference = read_latest(args.seed_trace)
    seeds = load_initial_seeds(args.seed_trace, cases)
    records, work, changed_count, question_count = [], [], 0, 0
    for case in cases:
        cid = case.case_id
        old = reference[cid]
        decision, proposal = seeds[cid]
        dt = decision.document_type
        record = {'case_id': cid, 'split': 'dev', 'decision': decision.model_dump(mode='json'),
                  'messages': [m.model_dump(mode='json') for m in case.messages],
                  'candidates': [], 'jev_rounds': [], 'status': 'pending'}
        records.append(record)
        if dt == 'none':
            require(not old.get('candidates'), f'{cid}: unexpected candidate on none route')
            record['status'] = 'no_document'
            continue
        require(proposal is not None and old.get('candidates'), f'{cid}: missing saved candidate')
        fields = prepare_fields(proposal, case.messages, dt)
        serialized = fields.model_dump(mode='json')
        saved = old['candidates'][0]
        require(proposal.model_dump(mode='json') == saved['proposal'], f'{cid}: original proposal changed')
        require(serialized == saved['checked_fields'], f'{cid}: prepared first candidate changed')
        rounds = [r for r in old.get('jev_rounds', []) if r.get('candidate_index') == 0 and r.get('answers')]
        require(bool(rounds), f'{cid}: no complete historical first verdict')
        historical = rounds[0]
        require(historical.get('verifier_architecture') == 'c-split' and historical.get('noul_semantics') == NOUL_SEMANTICS,
                f'{cid}: reference is not positive c-split')
        captures = {}
        for architecture in dict.fromkeys(('c-split', args.architecture)):
            capture = Capture()
            await verify_fields(case.messages, dt, proposal, fields, capture, args.threshold, architecture=architecture)
            captures[architecture] = capture.entry
        base, refined = captures['c-split'], captures[args.architecture]
        require(base['questions'] == historical['questions'], f'{cid}: baseline questions changed from reference')
        if 'state' in historical:
            require(base['state'] == historical['state'], f'{cid}: baseline state changed from reference')
        if args.architecture == 'c-split-negative':
            changed_count += assert_polarity_only(base, refined)
        else:
            require(base['state'] == refined['state'], f'{cid}: state changed by refinement')
            if args.architecture == 'c-split-numeric-focus':
                changed_count += assert_numeric_focus_only(base['questions'], refined['questions'], dt)
            else:
                changed_count += assert_text_only(base['questions'], refined['questions'])
            if args.architecture == 'c-split-value-refined':
                for key, question in refined['questions'].items():
                    if question != base['questions'][key]:
                        path, check = key.split('::')
                        require(check == 'value_wrong' and path != 'items' and not path.startswith('items['),
                                f'{cid}: unexpected change to {key}')
            if args.architecture == 'c-split-status-refined':
                for key, question in refined['questions'].items():
                    if question != base['questions'][key]:
                        require(key.endswith('::status_wrong'), f'{cid}: unexpected change to {key}')
        question_count += len(base['questions'])
        record['candidates'].append({'proposal': saved['proposal'], 'checked_fields': serialized})
        work.append((case, dt, proposal, fields, record, captures[args.architecture]))
    require(len(work) == 46 and question_count == 1004, 'Reference sample differs from expected 46 drafts/1004 questions')
    # Validate semantic review snapshots before authorizing any calls, with dummy
    # scores on a separate local copy. This copy is never written as a result.
    semantics = verifier_noul_semantics(args.architecture)
    mock_score = 0.01 if args.architecture == 'c-split-negative' else 0.99
    validation_records = deepcopy(records)
    for r in validation_records:
        if r['candidates']:
            payload = next(w[-1] for w in work if w[0].case_id == r['case_id'])
            r['jev_rounds'] = [{'candidate_index': 0, 'wrong_threshold': args.threshold,
                               'noul_semantics': semantics, 'questions': payload['questions'],
                               'answers': {key: {'noul': mock_score} for key in payload['questions']}}]
    rows, _ = first_verdict_rows(validation_records, labels)
    require(len(rows) == 454, 'Unexpected number of comparable root fields')
    validation = score_fields(rows, reviews, threshold=args.threshold)
    require(validation['semantic_complete'], 'Independent reviews incomplete')
    semantic = validation['semantic_reviewed']
    require(semantic['tp'] + semantic['fn'] == 4, 'Semantic ground truth differs from reference dev sample')
    print(f'Preflight OK: {len(cases)} cases, {len(work)} drafts, {question_count} questions, '
          f'{len(rows)} roots, {changed_count} question/criteria objects changed. No API calls.', flush=True)
    return records, work, labels, reviews


async def run(args):
    records, work, labels, reviews = await preflight(args)
    if not args.live:
        return 0
    require(args.output_dir is not None, '--live requires a new --output-dir')
    require(args.max_verifier_calls >= len(work), 'API budget insufficient for the complete first-verdict sample')
    settings = DecisionModelSettings()
    require(settings.model == args.expected_model, 'Configured DECISION_MODEL differs from --expected-model')
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    sources = [args.input, args.labels, args.reviews, args.seed_trace, Path(__file__),
               *[ROOT / p for p in ('src/verification/checks.py', 'src/extraction/rules.py', 'src/extraction/fields.py',
                                   'src/verification/scores.py', 'src/evaluation/audit.py', 'src/evaluation/semantic.py',
                                   'src/schemas/document_schemas.py', 'src/schemas/extraction_schemas.py',
                                   'src/providers/jev.py', 'scripts/shared/audit_jev.py', 'src/main.py', 'data/form_templates.json')]]
    config = {'architecture': args.architecture, 'contract_version': CONTRACT_VERSION,
              'model': settings.model, 'threshold': args.threshold,
              'noul_semantics': verifier_noul_semantics(args.architecture), 'api_retries': 0, 'repair': False,
              'classification': False, 'extraction': False, 'max_verifier_calls': args.max_verifier_calls,
              'sha256': {str(p): file_sha256(p) for p in sources}}
    dump_json(directory / 'config.json', config)
    from typesafe_sdk import AsyncTypeSafeClient
    started = perf_counter()
    async with AsyncTypeSafeClient(**decision_sdk_options(settings, max_retries=0)) as sdk:
        client = AuditDecisionModel(sdk)
        client.name = settings.model
        with (directory / 'trace.jsonl').open('x', encoding='utf-8') as stream:
            def emit(record):
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
            for record in records:
                emit(record)
            try:
                for case, dt, proposal, fields, record, expected in work:
                    capture = Capture(client, expected)
                    entry = {'candidate_index': 0, 'retry': 0, 'wrong_threshold': args.threshold,
                             'noul_semantics': verifier_noul_semantics(args.architecture), 'verifier_architecture': args.architecture,
                             **deepcopy(expected)}
                    record['jev_rounds'].append(entry)
                    record['status'] = 'started'
                    emit(record)
                    try:
                        require(client.usage.sdk_calls < args.max_verifier_calls, 'Verifier budget exhausted')
                        remarks = await verify_fields(case.messages, dt, proposal, fields, capture, args.threshold,
                                                      architecture=args.architecture)
                        entry['answers'] = capture.entry['answers']
                        scores = round_error_scores(entry, record['candidates'][0]['checked_fields'])
                        entry['error_scores'] = {key: score for group in scores.values() for key, score in group.items()}
                        require({f'{r.path}::{r.check}' for r in remarks} ==
                                {k for k, v in entry['error_scores'].items() if v >= args.threshold},
                                'Verifier/metric polarity mismatch')
                        record['status'] = 'first_verdict_complete'
                        emit(record)
                        print(f'{case.case_id}: first verdict complete', flush=True)
                    except Exception as exc:
                        entry['error_type'] = type(exc).__name__
                        # A partial/invalid response is not a successful verdict.
                        entry.pop('answers', None)
                        entry.pop('error_scores', None)
                        record['status'] = 'error'
                        emit(record)
                        print(f'{case.case_id}: {type(exc).__name__}; stopping (no retries).', flush=True)
                        break
            finally:
                rows, skipped = first_verdict_rows(records, labels)
                assessed = {(row['case_id'], row['field']) for row in rows}
                applicable = [r for r in reviews if (r['case_id'], r['field']) in assessed]
                metrics = calculate_detection_metrics(records, labels, reviews=applicable)
                report = {'config': config, 'complete': len(rows) == 454,
                          'usage': asdict(client.usage), 'response_models': sorted(client.models),
                          'elapsed_seconds': perf_counter() - started,
                          'cost_estimate': estimate_usage_costs(None, client.usage, decision_settings=settings,
                                                               include_decision=True),
                          'first_verdict': metrics, 'semantic_ranking': rank_metrics(rows, applicable),
                          'note': 'No repair or extraction. Incomplete runs are not directly comparable.'}
                dump_json(directory / 'report.json', report)
                with (directory / 'first_verdict_rows.jsonl').open('x', encoding='utf-8') as output:
                    for row in rows:
                        output.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Report: {directory / "report.json"}', flush=True)
    return 0 if report['complete'] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed-trace', type=Path, required=True)
    p.add_argument('--input', type=Path, default=DATA / 'cases_v3.jsonl')
    p.add_argument('--labels', type=Path, default=DATA / 'labels_v3.jsonl')
    p.add_argument('--reviews', type=Path, default=DATA / 'dev-semantic-reviews.jsonl')
    p.add_argument('--architecture', choices=ARCHITECTURES, default='c-split-refined')
    p.add_argument('--threshold', type=float, default=0.8)
    p.add_argument('--live', action='store_true')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--expected-model', default='typesafe/jev-1.14')
    p.add_argument('--max-verifier-calls', type=int, default=46)
    args = p.parse_args(argv)
    if not 0 < args.threshold < 1:
        p.error('Threshold must be between 0 and 1')
    return asyncio.run(run(args))


if __name__ == '__main__':
    raise SystemExit(main())
