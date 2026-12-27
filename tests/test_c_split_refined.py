"""Text-only ablation invariants. No live API calls."""
import asyncio
from collections import Counter

from archive.scripts.history.run_controlled_probes import DATA, load_jsonl, preflight
from archive.scripts.history.run_first_verdict import Capture, assert_text_only, rank_metrics
from src.evaluation.audit import round_error_scores
from src.verification.checks import VERIFIER_VARIANT, VERIFIER_ARCHITECTURES, verify_fields


def candidates():
    return preflight(*(load_jsonl(DATA / filename) for filename in (
        'cases_v3.jsonl', 'labels_v3.jsonl', 'v3.plan.jsonl', 'jev_probe_pairs_dev.jsonl')))


def test_refined_is_opt_in():
    assert VERIFIER_VARIANT == 'c-split'
    assert 'c-split-refined' in VERIFIER_ARCHITECTURES


async def capture_candidate(c, architecture, client=None):
    capture = client or Capture()
    remarks = await verify_fields(c['messages'], c['document_type'], c['proposal'], c['prepared'],
                                  capture, 0.8, architecture=architecture)
    return capture.entry, remarks


def test_all_controlled_payloads_text_only():
    async def check():
        rows = candidates()
        assert len(rows) == 30
        count = changed = 0
        kinds = Counter()
        for c in rows:
            base, _ = await capture_candidate(c, 'c-split')
            refined, _ = await capture_candidate(c, 'c-split-refined')
            assert base['state'] == refined['state']
            count += len(base['questions'])
            changed += assert_text_only(base['questions'], refined['questions'])
            for k, q in refined['questions'].items():
                if q != base['questions'][k]:
                    path, kind = k.split('::')
                    if path.startswith('items['):
                        kind = 'attribute_' + kind
                    elif path == 'items' and kind == 'value_wrong':
                        kind = 'composition'
                    kinds[kind] += 1
        assert count > changed > 0
        assert set(kinds) == {'status_wrong', 'value_wrong', 'missing_supported', 'composition',
                              'attribute_value_wrong', 'attribute_missing_supported'}
        print(f'{len(rows)} controlled candidates: {count} questions, {changed} changed, all 6 templates exercised')
    asyncio.run(check())


def test_refined_probability_boundary_and_aggregation():
    class SyntheticClient:
        name = 'synthetic-only'
        async def ainvoke(self, state, questions, response_model):
            values = [0.2, 0.21, 0.99]
            self.entry = {'questions': questions.model_dump(mode='json'), 'noul_semantics': 'correctness',
                          'answers': {key: {'noul': values[i % 3]} for i, key in enumerate(questions.root)}}
            return response_model.model_validate({'answers': self.entry['answers']})

    async def check():
        for c in candidates():
            entry, remarks = await capture_candidate(c, 'c-split-refined', SyntheticClient())
            scores = round_error_scores(entry, c['prepared'].model_dump(mode='json'))
            actual = {f'{r.path}::{r.check}': r.score for r in remarks}
            assert actual == {k: v for group in scores.values() for k, v in group.items() if v >= 0.8}
            assert actual and all(v == 0.8 for v in actual.values())
    asyncio.run(check())


def test_ranking_ties():
    # One positive and one negative with tied scores: AUC/AP both 0.5.
    rows = [dict(case_id='example', field='amount_rub', document_type='invoice_draft',
                 expected={'status': 'fillable', 'value': 100},
                 predicted={'status': 'fillable', 'value': value}, max_error_probability=0.5)
            for value in (100, 200)]
    assert rank_metrics(rows, []) == {'positives': 1, 'negatives': 1, 'roc_auc': 0.5, 'average_precision': 0.5}
