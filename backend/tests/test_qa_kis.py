import asyncio
from types import SimpleNamespace

from app.qa_kis import KisFinder


class Planner:
    def __init__(self, fail=False):
        self.fail = fail

    async def plan(self, query, language):
        if self.fail:
            raise RuntimeError('no key')
        return SimpleNamespace(global_query_en='a man carries broccoli', detail_queries_en=['man in a blue shirt'],
                               conditions=[])


class Engine:
    def __init__(self):
        self.calls = []

    async def search_demo(self, query, k, details, mode, conditions, original=''):
        self.calls.append((query, tuple(details), mode))
        self.original = original
        return [{'id': f'13_{i}.jpg'} for i in range(6)], 0, mode, None, None


class Verifier:
    def ready(self):
        return True

    async def verify(self, query, details, conditions, ids, language, limit):
        return {'verdicts': {'13_3.jpg': {'match': 'yes'}, '13_0.jpg': {'match': 'no'},
                             '13_4.jpg': {'match': 'partial'}}, 'metadata_ranked': ['13_5.jpg']}


def test_confirmed_first_rejected_dropped():
    engine = Engine()
    found = asyncio.run(KisFinder(Planner(), engine, Verifier()).find('người áo xanh bê bông cải'))
    assert engine.calls[0] == ('a man carries broccoli', ('man in a blue shirt',), 'clip_region')
    assert engine.original == 'người áo xanh bê bông cải'  # the typed words are blended into the search
    assert found.ordered[:2] == ['13_3.jpg', '13_4.jpg'] and '13_0.jpg' not in found.ordered
    assert found.ordered[2] == '13_5.jpg'  # metadata-ranked frames come before the rest
    assert found.confirmed == {'13_3.jpg'} and found.rejected == {'13_0.jpg'}


def test_planner_failure_searches_the_description():
    engine = Engine()
    found = asyncio.run(KisFinder(Planner(fail=True), engine, None).find('a man carries broccoli'))
    assert engine.calls[0][0] == 'a man carries broccoli' and len(found.ordered) == 6 and not found.confirmed


def test_without_verification_frames_keep_the_search_order():
    class NoCalls(Verifier):
        async def metadata_order(self, *args, **kwargs):
            raise AssertionError('no text reorder: QA reads frames as the KIS tab ranks them')

        async def verify(self, *args, **kwargs):
            raise AssertionError('image checks must be skipped')
    found = asyncio.run(KisFinder(Planner(), Engine(), NoCalls(), verify=False).find('x'))
    assert found.ordered == [f'13_{i}.jpg' for i in range(6)] and not found.confirmed
