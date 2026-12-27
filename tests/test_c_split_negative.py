"""Polarity ablation: local checks only, no API or credentials."""
import asyncio
from types import SimpleNamespace

from archive.scripts.history.run_negative_controlled import evaluate_candidate, summarize, ranking
from archive.scripts.history.run_first_verdict import (
    Capture, DATA, assert_polarity_only, preflight as natural_preflight,
)
from archive.scripts.history.run_controlled_probes import preflight, load_jsonl
from src.evaluation.audit import round_error_scores
from src.verification.checks import (
    verify_fields, VERIFIER_ARCHITECTURES, FIRST_VERDICT_ARCHITECTURES,
    VERIFIER_VARIANT, verifier_noul_semantics,
)


def candidates():
    return preflight(*(load_jsonl(DATA / filename) for filename in (
        'cases_v3.jsonl', 'labels_v3.jsonl', 'v3.plan.jsonl', 'jev_probe_pairs_dev.jsonl')))


def test_negative_opt_in():
    assert VERIFIER_VARIANT == 'c-split'
    assert 'c-split-negative' not in VERIFIER_ARCHITECTURES  # legacy loggers are positive-only
    assert 'c-split-negative' in FIRST_VERDICT_ARCHITECTURES
    assert verifier_noul_semantics('c-split-negative') == 'error'
    assert all(verifier_noul_semantics(a) == 'correctness' for a in VERIFIER_ARCHITECTURES)


class Synthetic:
    name = 'local-synthetic'

    def __init__(self, negative):
        self.negative = negative

    async def ainvoke(self, state, questions, response_model):
        values = [0.8, 0.79, 0.01, 1.0, 0.0] if self.negative else [0.2, 0.21, 0.99, 0.0, 1.0]
        return response_model.model_validate({'answers': {key: {'noul': values[i % len(values)]}
                                                             for i, key in enumerate(questions.root)}})


def test_all_controlled_polarity_and_boundary():
    async def run():
        count = 0
        results = []
        for c in candidates():
            positive = Capture(Synthetic(False))
            negative = Capture(Synthetic(True))
            p = await verify_fields(c['messages'], c['document_type'], c['proposal'], c['prepared'],
                                    positive, 0.8, architecture='c-split')
            n = await verify_fields(c['messages'], c['document_type'], c['proposal'], c['prepared'],
                                    negative, 0.8, architecture='c-split-negative')
            count += assert_polarity_only(
                {k:v for k,v in positive.entry.items() if k != 'answers'},
                {k:v for k,v in negative.entry.items() if k != 'answers'})
            assert {(r.path,r.check,r.score) for r in p} == {(r.path,r.check,r.score) for r in n}
            assert all(r.score >= 0.8 for r in n)
            row = await evaluate_candidate(c, Synthetic(True), 0.8, 'c-split-negative')
            assert row['verdict']['noul_semantics'] == 'error'
            scores = round_error_scores(row['verdict'], row['prepared_fields'])
            assert {k:v for group in scores.values() for k,v in group.items()} == {
                k:v['noul'] for k,v in row['verdict']['answers'].items()}
            results.append(row)
        assert count == 716 and len(results) == 30
        report = summarize(results, 15)
        assert report['complete_pairs'] == 15
        assert report['roots']['evaluated_fields'] == 318
        assert 0 <= report['roots']['roc_auc'] <= 1
    asyncio.run(run())


def test_natural_saved_seeds():
    from archive.scripts.history.run_first_verdict import ROOT
    args = SimpleNamespace(input=DATA/'cases_v3.jsonl', labels=DATA/'labels_v3.jsonl',
                           reviews=DATA/'dev-semantic-reviews.jsonl',
                           seed_trace=ROOT/'experiments/v3-natural-c-split/trace.jsonl',
                           architecture='c-split-negative', threshold=0.8)
    records, work, labels, reviews = asyncio.run(natural_preflight(args))
    assert len(records) == 50 and len(work) == 46
    assert sum(len(w[-1]['questions']) for w in work) == 1004


def test_tied_ranking():
    assert ranking([(0.5, True), (0.5, False)]) == {'roc_auc': 0.5, 'average_precision': 0.5}
