import asyncio

from archive.scripts.history.run_first_verdict import assert_numeric_focus_only
from test_c_split_refined import candidates, capture_candidate


def test_numeric_focus_preserves_controlled_payloads():
    async def check():
        changed_count = 0
        covered_paths = set()
        for candidate in candidates():
            base, _ = await capture_candidate(candidate, 'c-split')
            focused, _ = await capture_candidate(candidate, 'c-split-numeric-focus')
            assert base['state'] == focused['state']
            changed_count += assert_numeric_focus_only(
                base['questions'], focused['questions'], candidate['document_type'],
            )
            for key, question in focused['questions'].items():
                if question != base['questions'][key]:
                    path = key.split('::')[0]
                    covered_paths.add(path.rsplit('.', 1)[-1])
        assert changed_count > 0
        assert covered_paths == {'amount_rub', 'quantity', 'unit_price_rub'}

    asyncio.run(check())
