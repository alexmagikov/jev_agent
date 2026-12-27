"""One-template status ablation; no live API calls."""
import asyncio
from test_c_split_refined import candidates, capture_candidate
from archive.scripts.history.run_first_verdict import assert_text_only
from src.verification.checks import VERIFIER_ARCHITECTURES, VERIFIER_VARIANT


def test_status_refined_controlled():
    assert VERIFIER_VARIANT == 'c-split'
    assert 'c-split-status-refined' in VERIFIER_ARCHITECTURES

    async def check():
        rows = candidates()
        assert len(rows) == 30
        total = changed = 0
        for c in rows:
            base, _ = await capture_candidate(c, 'c-split')
            refined, _ = await capture_candidate(c, 'c-split-refined')
            status, _ = await capture_candidate(c, 'c-split-status-refined')
            assert base['state'] == refined['state'] == status['state']
            total += len(base['questions'])
            changed += assert_text_only(base['questions'], status['questions'])
            for key, question in status['questions'].items():
                assert question == (refined if key.endswith('::status_wrong') else base)['questions'][key], key
        assert total == 716 and changed > 0
        print(f'{len(rows)} candidates, {total} questions, {changed} changed')
    asyncio.run(check())
