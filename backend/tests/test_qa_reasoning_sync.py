"""Exercise orchestration without a network-backed Windows event loop."""
import json
import time
from types import SimpleNamespace

from app.qa_reasoning import ReasoningQA, normalize_observations, Plan, apply_distinct_scope
from app.qa_people import candidate_person_pairs, estimate_distinct_people
from app.qa_client import QATimeoutError
from app.schemas import QARegion, QARequest, QAVersions


class Admission:
    async def acquire(self, timeout):
        pass

    def release(self):
        pass


class Client:
    def __init__(self):
        self.calls = []
        self.corpus_aggregate = False
        self.verified = True
        self.distinct_people = False

    async def structured(self, prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        stage = task['stage']
        self.calls.append((stage, [item.image_id for item in images]))
        if stage == 'planning':
            if self.distinct_people:
                return {'question': task['question'], 'question_type': 'multi_image',
                        'operation': 'count_distinct_people', 'answer_scope': 'corpus',
                        'subject': 'person', 'information_needed': 'distinct people', 'queries': ['people']}
            if self.corpus_aggregate:
                return {'question': task['question'], 'question_type': 'multi_image',
                        'operation': 'describe', 'answer_scope': 'corpus', 'subject': 'person',
                        'information_needed': 'image count', 'queries': ['people'],
                        'processing_steps': [{'operation': 'count'}]}
            return {'question': task['question'], 'question_type': 'multi_image',
                    'operation': 'count_max', 'answer_scope': 'corpus', 'subject': 'person',
                    'information_needed': 'maximum', 'queries': ['people']}
        if stage == 'observing':
            return {'observations': [{'image_id': x.image_id, 'context_match': 'yes',
                      'observation': 'one person', 'count_visibility': 'complete',
                      'regions': [{'label': 'P1', 'box': [.1, .1, .4, .9]}]} for x in images]}
        if stage == 'verifying':
            return {'supported': self.verified, 'conflicts': False}
        if stage == 'synthesizing':
            count = task['aggregation_results'][0]['value']
            return {'status': 'answered', 'answer': f'{count} images',
                    'claims': [{'text': f'{count} images',
                                'evidence_ids': [x['image_id'] for x in task['observations']]}]}
        raise AssertionError(stage)


class Timeout:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


async def inline_thread(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def run_inline(coro):
    try:
        result = coro.send(None)
    except StopIteration as done:
        return done.value
    raise AssertionError(f'unexpected asynchronous suspension: {result!r}')


def make_reasoner(tmp_path, monkeypatch, count, max_images):
    monkeypatch.setattr('app.qa_reasoning.asyncio.to_thread', inline_thread)
    monkeypatch.setattr('app.qa_reasoning.asyncio.timeout', lambda seconds: Timeout())
    ids = [f'{i:02}.jpg' for i in range(count)]
    for image_id in ids:
        (tmp_path / image_id).write_bytes(b'image')
    settings = SimpleNamespace(qa_sequence_path=tmp_path/'missing-sequences.json',
        qa_people_catalog_path=tmp_path/'missing-people.json', qa_cache_size=10,
        qa_cache_ttl_s=60, qa_corpus_max_images=max_images, images_dir=tmp_path)
    engine = SimpleNamespace(vector_index=SimpleNamespace(ids=ids), region_index=None,
                             has_id=lambda x: x in ids, condition_detections={})
    async def detect_candidates(image_ids, labels, deadline):
        return {image_id: [{'label': labels[0], 'score': .9, 'box': [.1, .1, .4, .9]}]
                for image_id in image_ids}
    engine.detect_candidates = detect_candidates
    def load(image_id, *args, **kwargs):
        return SimpleNamespace(items=[SimpleNamespace(image_id=image_id, evidence_id=image_id,
                                                       kind='full_image', box=None)])
    service = SimpleNamespace(settings=settings, search_engine=engine, client=Client(),
                              evidence_loader=SimpleNamespace(load_for_image=load), admission=Admission())
    return ReasoningQA(service), service, ids


def test_scan_more_than_24_and_cache_verified_answer(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 26, 30)
    req = QARequest(question='Which image has the most people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    # Gemini checked the detector proposals and reports complete counts: all 26 images tie at one.
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.reason_code == 'too_many_maximum_images'
    assert response.examined_count == len(ids) and response.status == 'insufficient_evidence'


def test_reuses_interpretation_even_when_answer_cannot_be_cached(tmp_path, monkeypatch):
    from app.query_plan_cache import QueryPlanCache

    reasoner, service, _ = make_reasoner(tmp_path, monkeypatch, 6, 3)
    path = tmp_path / 'plans.sqlite3'
    reasoner.plan_store = QueryPlanCache(path)
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    question = 'Which image has the most people?'
    first = run_inline(reasoner.answer(QARequest(question=question, conversation_id='a'),
                                      'session-1', 'r1', time.monotonic()+30, versions,
                                      plan_owner='account'))
    assert first.status != 'answered'

    # A server restart and a new chat keep the interpretation, even though the answer was incomplete.
    restarted = ReasoningQA(service)
    restarted.plan_store = QueryPlanCache(path)
    run_inline(restarted.answer(QARequest(question=question.replace(' ', '  '), conversation_id='b'),
                                'session-2', 'r2', time.monotonic()+30, versions,
                                plan_owner='account'))
    assert [stage for stage, _ in service.client.calls].count('planning') == 1
    run_inline(restarted.answer(QARequest(question=question, answer_language='en', conversation_id='b'),
                                'session-2', 'r3', time.monotonic()+30, versions,
                                plan_owner='account'))
    assert [stage for stage, _ in service.client.calls].count('planning') == 2


def test_scan_limit_never_claims_full_coverage(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 26, 16)
    req = QARequest(question='Which image has the most people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.reason_code == 'incomplete_corpus_coverage'
    assert response.examined_count == 16 and not response.examined_scope['exhaustive']


def test_verified_result_is_reused_only_for_same_owner(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 3, 16)
    service.client.corpus_aggregate = True
    req = QARequest(question='How many images show people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    first = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    calls = len(service.client.calls)
    second = run_inline(reasoner.answer(req, 'user', 'r2', time.monotonic()+30, versions))
    assert first.status == 'answered' and second.cache_hit and len(service.client.calls) == calls
    third = run_inline(reasoner.answer(req, 'other', 'r3', time.monotonic()+30, versions))
    assert not third.cache_hit and len(service.client.calls) > calls


def test_repeating_a_question_in_chat_keeps_its_plan(tmp_path, monkeypatch):
    reasoner, service, _ = make_reasoner(tmp_path, monkeypatch, 3, 16)
    service.client.corpus_aggregate = True
    req = QARequest(question='How many images show people?', answer_language='en', conversation_id='chat')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    first = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert first.status == 'answered'
    service.client.corpus_aggregate = False
    second = run_inline(reasoner.answer(req, 'user', 'r2', time.monotonic()+30, versions))
    assert second.answer == first.answer
    assert [stage for stage, _ in service.client.calls].count('planning') == 1


def test_corpus_aggregate_is_computed_and_all_images_verified(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 3, 16)
    service.client.corpus_aggregate = True
    req = QARequest(question='How many images show people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.status == 'answered' and response.answer == '3 images'
    assert response.examined_scope['exhaustive']
    checked = [x for stage, batch in service.client.calls if stage == 'verifying' for x in batch]
    assert set(checked) == set(ids)


def test_unverified_corpus_result_is_never_returned_as_answer(tmp_path, monkeypatch):
    reasoner, service, _ = make_reasoner(tmp_path, monkeypatch, 3, 16)
    service.client.verified = False
    req = QARequest(question='Which image has the most people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.status == 'insufficient_evidence' and response.answer is None
    assert not response.examined_scope['exhaustive']
    assert response.examined_scope['coverage']['reviewed_images'] == 0


def test_reviewed_catalog_supports_max_beyond_request_scan_limit(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 26, 8)
    reasoner.people = SimpleNamespace(images={image_id: ([QARegion(label='person', box=[.1, .1, .5, .9])]
                                              if index == 0 else [])
                                              for index, image_id in enumerate(ids)})
    req = QARequest(question='Which image has the most people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.status == 'answered' and ids[0] in response.answer
    assert response.examined_scope['exhaustive']
    assert response.examined_scope['coverage']['reviewed_images'] == len(ids)
    assert [stage for stage, _ in service.client.calls] == ['planning']


def test_invalid_optional_fields_never_become_a_complete_count():
    parsed = normalize_observations({'observations': [{
        'image_id': 'a.jpg', 'context_match': 'yes', 'observation': 'people',
        'state': None, 'checks': None, 'count_visibility': 'complete',
        'regions': [{'label': 'P1', 'box': [.1, .1, .3, .9], 'confidence': .9},
                    {'label': 'P2', 'box': [[1, 2], [3, 4]]}],
        'unused_extra': 'ignore'}]})
    obs = parsed.observations[0]
    assert len(obs.regions) == 1 and obs.count_visibility == 'partial'
    assert obs.image_id == 'a.jpg' and obs.state == 'unknown'


def test_null_regions_cannot_become_exact_zero():
    parsed = normalize_observations({'observations': [{
        'image_id': 'a.jpg', 'context_match': 'yes', 'observation': 'unclear',
        'count_visibility': 'complete', 'regions': None}]})
    assert parsed.observations[0].count_visibility == 'unknown'


def test_total_count_routes_to_distinct_without_forcing_single_image_or_events():
    def plan(subject='person'):
        return Plan(question='q', question_type='scene_search', subject=subject,
                    operation='count_visible', information_needed='count', queries=['kitchen'])
    assert apply_distinct_scope(plan(), QARequest(question='Có tổng cộng bao nhiêu người?')).operation == 'count_distinct_people'
    assert apply_distinct_scope(plan('bottle'), QARequest(question='Tổng cộng có bao nhiêu chai?')).operation == 'count_distinct_objects'
    assert apply_distinct_scope(plan(), QARequest(question='Tổng cộng có bao nhiêu người trong ảnh này?')).operation == 'count_visible'
    assert apply_distinct_scope(plan(), QARequest(question='Tổng cộng có bao nhiêu lượt xuất hiện?')).operation == 'count_visible'
    assert apply_distinct_scope(plan(), QARequest(question='Có tổng cộng bao nhiêu ảnh có người?')).operation == 'count_visible'
    assert apply_distinct_scope(plan(), QARequest(mode='selected_image', question='Có tổng cộng bao nhiêu người?', image_id='a.jpg')).operation == 'count_visible'
    prior = plan().model_copy(update={'context_source': 'previous_evidence'})
    assert apply_distinct_scope(prior, QARequest(question='Có tổng cộng bao nhiêu người?')).context_source == 'new_search'
    prior = plan().model_copy(update={'context_source': 'previous_evidence'})
    assert apply_distinct_scope(prior, QARequest(question='Có tổng cộng bao nhiêu người trong các ảnh đó?')).context_source == 'previous_evidence'


def test_invalid_observation_is_isolated_and_cannot_make_corpus_answer(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 3, 16)
    original = service.client.structured

    async def malformed_first_image(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        if task['stage'] == 'observing' and any(image.image_id == ids[0] for image in images):
            return {'observations': [{'image_id': image.image_id, 'context_match': 'invalid',
                                      'observation': 'unclear'} for image in images]}
        return await original(prompt, images, deadline)

    service.client.structured = malformed_first_image
    req = QARequest(question='Which image has the most people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.status == 'insufficient_evidence' and response.answer is None
    assert response.reason_code == 'incomplete_corpus_coverage'
    assert response.examined_count == 2 and not response.examined_scope['exhaustive']


def test_candidate_pairs_are_cross_image_and_unverified():
    import numpy as np
    boxes = [[.1, .1, .4, .9], [.6, .1, .9, .9], [.1, .1, .4, .9]]
    regions = [QARegion(label='P1', box=boxes[0]), QARegion(label='P2', box=boxes[1])]
    observations = [SimpleNamespace(image_id='a.jpg', context_match='yes', regions=regions),
                    SimpleNamespace(image_id='b.jpg', context_match='yes',
                                    regions=[QARegion(label='P1', box=boxes[2])])]
    index = SimpleNamespace(version='v1', rows_by_image={'a.jpg': [0, 1], 'b.jpg': [2]},
                            records=[{'kind': 'person', 'box': box} for box in boxes],
                            vectors=np.array([[1, 0], [0, 1], [.99, .01]], dtype=np.float32))
    pairs = candidate_person_pairs(observations, index)
    assert len(pairs) == 1 and pairs[0]['status'] == 'unverified'
    assert pairs[0]['first']['image_id'] == 'a.jpg' and pairs[0]['second']['image_id'] == 'b.jpg'
    assert pairs[0]['first']['label'] == 'P1' and pairs[0]['first']['region_id'] == 'v1:0'
    assert candidate_person_pairs(observations, index, limit=0) == []


def test_distinct_threshold_and_same_image_constraint():
    import numpy as np
    box1, box2 = [.1, .1, .4, .9], [.6, .1, .9, .9]
    observations = [
        SimpleNamespace(image_id='a', context_match='yes', regions=[QARegion(label='P1', box=box1), QARegion(label='P2', box=box2)]),
        SimpleNamespace(image_id='b', context_match='yes', regions=[QARegion(label='P1', box=box1)]),
        SimpleNamespace(image_id='c', context_match='yes', regions=[QARegion(label='P1', box=box1)]),
        SimpleNamespace(image_id='missing', context_match='yes', regions=[QARegion(label='P1', box=box1)]),
    ]
    idx = SimpleNamespace(version='v', rows_by_image={'a': [0, 1], 'b': [2], 'c': [3]},
        records=[{'kind': 'person', 'box': x} for x in [box1, box2, box1, box1]],
        vectors=np.array([[1, 0], [1, 0], [.99, .01], [0, 1]], dtype=np.float32))
    estimate = estimate_distinct_people(observations, idx, .85)
    assert estimate['status'] == 'experimental' and estimate['estimated_count'] == 3
    assert estimate['assigned_regions'] == 4 and estimate['unassigned_regions'] == 1
    assert len(estimate['groups'][0]['members']) == 2
    assert {x['image_id'] for x in estimate['groups'][0]['members']} == {'a', 'b'}
    assert len(estimate['groups'][1]['members']) == 1  # same image, even with cosine 1
    first, second = estimate['groups'][0]['members']
    blocked = estimate['groups'][1]['members'][0]
    new = estimate['groups'][2]['members'][0]
    assert first['sequence'] == 1 and first['comparison']['comparisons'] == []
    assert blocked['comparison']['decision'] == 'new_group'
    assert blocked['comparison']['comparisons'][0]['eligible'] is False
    assert blocked['comparison']['comparisons'][0]['similarity'] == 1.0
    assert second['sequence'] == 3 and second['comparison']['decision'] == 'matched'
    assert {item['group_id'] for item in second['comparison']['comparisons']} == {'G1', 'G2'}
    assert all(item['above_threshold'] for item in second['comparison']['comparisons'])
    assert new['comparison']['decision'] == 'new_group'
    assert all(not item['above_threshold'] for item in new['comparison']['comparisons'])
    import json
    json.dumps(estimate)
    assert estimate_distinct_people(observations, idx, .99999)['estimated_count'] == 4


def test_distinct_seeds_richest_frame_independent_of_retrieval_order():
    import numpy as np
    from app.qa_people import prepare_object_crops
    box1, box2 = [.1, .1, .4, .9], [.6, .1, .9, .9]
    sparse = SimpleNamespace(image_id='a', context_match='yes', regions=[QARegion(label='P1', box=box1)])
    rich = SimpleNamespace(image_id='b', context_match='yes', regions=[QARegion(label='P1', box=box1), QARegion(label='P2', box=box2)])
    vectors = {('a', 0): np.array([1., 0.]), ('b', 0): np.array([1., 0.]),
               ('b', 1): np.array([1., 0.])}
    first = estimate_distinct_people([sparse, rich], None, .85, crop_vectors=vectors)
    second = estimate_distinct_people([rich, sparse], None, .85, crop_vectors=vectors)
    assert first == second
    assert first['estimated_count'] == 2
    assert [member['image_id'] for group in first['groups'] for member in group['members']].count('b') == 2
    assert sorted(member['image_id'] for group in first['groups'] for member in group['members'] if member['sequence'] <= 2) == ['b', 'b']
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new('RGB', (10, 10)).save(buf, format='PNG')
    evidence = {key: SimpleNamespace(image_bytes=buf.getvalue()) for key in ('a', 'b')}
    keys, _ = prepare_object_crops([sparse, rich], evidence, max_people=2)
    assert keys == [('b', 0), ('b', 1)]


def test_distinct_candidates_do_not_become_an_exact_total(tmp_path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 3, 16)
    service.client.distinct_people = True
    box = [.1, .1, .4, .9]
    service.search_engine.region_index = SimpleNamespace(
        version='v1', rows_by_image={image_id: [i] for i, image_id in enumerate(ids)},
        records=[{'kind': 'person', 'box': box} for _ in ids],
        vectors=np.array([[1., 0.], [.99, .01], [0., 1.]], dtype=np.float32))

    async def search(query, k, detail=None):
        return ([{'id': image_id, 'matches': []} for image_id in ids], 0)

    service.search_engine.search = search
    async def encode(crops):
        return np.array([[1., 0.], [.99, .01], [0., 1.]], dtype=np.float32)
    async def wait_inline(awaitable, timeout):
        return await awaitable
    monkeypatch.setattr('app.qa_reasoning.asyncio.wait_for', wait_inline)
    service.search_engine.encode_image_crops = encode
    image = io.BytesIO()
    Image.new('RGB', (20, 20)).save(image, format='JPEG')
    service.evidence_loader.load_for_image = lambda image_id, *a, **kw: SimpleNamespace(items=[
        SimpleNamespace(image_id=image_id, evidence_id=image_id, kind='full_image', box=None, image_bytes=image.getvalue())])
    req = QARequest(question='How many different people?', answer_language='en', conversation_id='trace-test')
    versions = QAVersions(model='test', prompt='test', corpus='test', region='v1')
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.status == 'answered' and response.partial
    assert 'Estimated 2' in response.answer and 'unverified' in response.answer
    assert not response.identity_match_candidates
    assert response.distinct_estimate['status'] == 'experimental'
    assert response.distinct_estimate['estimated_count'] == 2
    assert not response.examined_scope['exhaustive']
    progress = reasoner.progress['user', 'trace-test']
    assert progress['plan']['operation'] == 'count_distinct_people'
    assert progress['plan']['subject'] == 'person'
    assert [item['image_id'] for item in progress['observations']] == ids
    assert all('observation' in item and 'regions' in item for item in progress['observations'])
    assert 'planning' in progress['stages'] and 'observing' in progress['stages']


def make_proposal_index(ids, label):
    import numpy as np
    box = [.1, .1, .4, .9]
    return SimpleNamespace(version='v1', rows_by_image={image_id: [i] for i, image_id in enumerate(ids)},
        records=[{'kind': label, 'box': box, 'objects': [{'label': label, 'score': .8}]} for _ in ids],
        vectors=np.array([[1., 0.] for _ in ids], dtype=np.float32))


def test_regionclip_proposals_filter_class_deduplicate_and_have_no_gemini_fallback():
    from app.qa_people import regionclip_object_regions
    index = SimpleNamespace(rows_by_image={'a': [0, 1, 2]}, records=[
        {'box': [.1, .1, .4, .9], 'objects': [{'label': 'person', 'score': .8}]},
        {'box': [.1, .1, .4, .9], 'objects': [{'label': 'person', 'score': .7}]},
        {'box': [.5, .1, .9, .9], 'objects': [{'label': 'chair', 'score': .9}]},
    ])
    regions = regionclip_object_regions(index, 'a', 'person')
    assert len(regions) == 1 and regions[0].label == 'R1'
    assert regions[0].box == [.1, .1, .4, .9]
    assert regionclip_object_regions(index, 'missing', 'person') == []
    assert regionclip_object_regions(None, 'a', 'person') == []


def test_distinct_processes_top_images_in_order_and_encodes_every_crop(tmp_path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 10, 16)
    service.settings.qa_early_stop = False  # Checks that every top image is processed in order.
    service.search_engine.region_index = make_proposal_index(ids, 'person')
    service.client.distinct_people = True
    original_client = service.client.structured
    async def scene_misclassification(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        if task['stage'] == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'count_visible',
                    'answer_scope': 'scene', 'subject': 'person', 'information_needed': 'count', 'queries': ['people']}
        return await original_client(prompt, images, deadline)
    service.client.structured = scene_misclassification
    ranked = list(reversed(ids))
    async def search(query, k, detail=None):
        return ([{'id': image_id, 'matches': []} for image_id in ranked[:k]], 0)
    async def encode(crops):
        return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(crops), 1))
    async def wait_inline(awaitable, timeout):
        return await awaitable
    monkeypatch.setattr('app.qa_reasoning.asyncio.wait_for', wait_inline)
    service.search_engine.search = search
    service.search_engine.encode_image_crops = encode
    img_bytes = io.BytesIO()
    Image.new('RGB', (20, 20)).save(img_bytes, format='JPEG')
    def load(image_id, *args, **kwargs):
        return SimpleNamespace(items=[SimpleNamespace(image_id=image_id, evidence_id=image_id,
            kind='full_image', box=None, image_bytes=img_bytes.getvalue())])
    service.evidence_loader.load_for_image = load
    req = QARequest(question='Có tổng cộng bao nhiêu người?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    seen = [image for stage, batch in service.client.calls if stage == 'observing' for image in batch]
    assert seen == ranked
    assert response.distinct_estimate['assigned_regions'] == 10
    assert response.distinct_estimate['unassigned_regions'] == 0
    assert response.distinct_estimate['estimated_count'] == 1
    assert response.distinct_estimate['embedding_model'] == 'CLIP crop'
    assert response.partial and not response.examined_scope['exhaustive']
    assert response.operation == 'count_distinct_people'


def test_distinct_works_for_a_non_person_category(tmp_path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 2, 16)
    service.search_engine.region_index = make_proposal_index(ids, 'bottle')
    original = service.client.structured
    async def client(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        if task['stage'] == 'planning':
            return {'question': task['question'], 'question_type': 'multi_image',
                    'operation': 'count_distinct_objects', 'answer_scope': 'corpus',
                    'subject': 'bottle', 'information_needed': 'different bottles', 'queries': ['bottle']}
        return await original(prompt, images, deadline)
    async def search(query, k, detail=None):
        return ([{'id': image_id, 'matches': []} for image_id in ids], 0)
    async def encode(crops):
        return np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    async def wait_inline(awaitable, timeout):
        return await awaitable
    monkeypatch.setattr('app.qa_reasoning.asyncio.wait_for', wait_inline)
    service.client.structured = client
    service.search_engine.search, service.search_engine.encode_image_crops = search, encode
    img_bytes = io.BytesIO()
    Image.new('RGB', (20, 20)).save(img_bytes, format='JPEG')
    service.evidence_loader.load_for_image = lambda image_id, *a, **kw: SimpleNamespace(items=[
        SimpleNamespace(image_id=image_id, evidence_id=image_id, kind='full_image', box=None,
                        image_bytes=img_bytes.getvalue())])
    req = QARequest(question='How many distinct bottles?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    result = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert result.distinct_estimate['category'] == 'bottle'
    assert result.distinct_estimate['estimated_count'] == 2
    assert 'Estimated 2' in result.answer and result.partial


def test_distinct_timeout_keeps_examined_regions_and_partial_estimate(tmp_path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 10, 16)
    service.search_engine.region_index = make_proposal_index(ids, 'person')
    service.client.distinct_people = True
    service.search_engine.condition_detections = {ids[0]: [
        {'label': 'person', 'score': .9, 'box': [.6, .1, .9, .9]}]}
    original = service.client.structured
    calls = 0
    async def client(prompt, images, deadline):
        nonlocal calls
        task = json.loads(prompt[prompt.index('{'):])
        if task['stage'] == 'observing':
            calls += 1
            if calls == 2:
                raise QATimeoutError()
        return await original(prompt, images, deadline)
    async def search(query, k, detail=None):
        return ([{'id': image_id, 'matches': []} for image_id in ids], 0)
    async def encode(crops):
        return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(crops), 1))
    async def wait_inline(awaitable, timeout):
        return await awaitable
    monkeypatch.setattr('app.qa_reasoning.asyncio.wait_for', wait_inline)
    service.client.structured = client
    service.search_engine.search, service.search_engine.encode_image_crops = search, encode
    img_bytes = io.BytesIO()
    Image.new('RGB', (20, 20)).save(img_bytes, format='JPEG')
    service.evidence_loader.load_for_image = lambda image_id, *a, **kw: SimpleNamespace(items=[
        SimpleNamespace(image_id=image_id, evidence_id=image_id, kind='full_image', box=None,
                        image_bytes=img_bytes.getvalue())])
    req = QARequest(question='How many distinct people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    result = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert result.status == 'answered' and result.partial
    assert result.distinct_estimate['examined_images'] == 2
    assert result.distinct_estimate['requested_images'] == 10 and result.distinct_estimate['incomplete']
    assert len(result.evidence) == 2 and all(item.regions for item in result.evidence)
    first = next(item for item in result.evidence if item.image_id == ids[0])
    assert not first.unverified_proposals  # Old precomputed detections are not reused.
    assert first.regions[0].label == 'D1'
    assert result.distinct_estimate['assigned_regions'] == 2  # proposals are not silently counted


def test_distinct_verification_timeout_keeps_experimental_groups(tmp_path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 2, 16)
    service.client.distinct_people = True
    original = service.client.structured
    async def client(prompt, images, deadline):
        if json.loads(prompt[prompt.index('{'):])['stage'] == 'verifying':
            raise QATimeoutError()
        return await original(prompt, images, deadline)
    async def search(query, k, detail=None):
        return ([{'id': image_id, 'matches': []} for image_id in ids], 0)
    async def encode(crops):
        return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(crops), 1))
    async def wait_inline(awaitable, timeout):
        return await awaitable
    monkeypatch.setattr('app.qa_reasoning.asyncio.wait_for', wait_inline)
    service.client.structured = client
    service.search_engine.search = search
    service.search_engine.encode_image_crops = encode
    image = io.BytesIO()
    Image.new('RGB', (20, 20)).save(image, format='JPEG')
    service.evidence_loader.load_for_image = lambda image_id, *a, **kw: SimpleNamespace(items=[
        SimpleNamespace(image_id=image_id, evidence_id=image_id, kind='full_image', box=None,
                        image_bytes=image.getvalue())])
    req = QARequest(question='How many distinct people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    result = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert result.status == 'insufficient_evidence' and result.reason_code == 'budget_exceeded'
    assert result.distinct_estimate['estimated_count'] == 1
    assert result.distinct_estimate['status'] == 'experimental' and 'unverified' in result.message


def test_distinct_keeps_completed_crop_batches_on_timeout(tmp_path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 6, 16)
    service.client.distinct_people = True
    service.settings.qa_early_stop = False
    async def search(query, k, detail=None):
        return ([{'id': image_id, 'matches': []} for image_id in ids], 0)
    batches = []
    async def encode(crops):
        batches.append(len(crops))
        if len(batches) > 1:
            raise TimeoutError('budget')
        return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(crops), 1))
    async def wait_inline(awaitable, timeout):
        return await awaitable
    monkeypatch.setattr('app.qa_reasoning.asyncio.wait_for', wait_inline)
    service.search_engine.search = search
    service.search_engine.encode_image_crops = encode
    image = io.BytesIO()
    Image.new('RGB', (20, 20)).save(image, format='JPEG')
    service.evidence_loader.load_for_image = lambda image_id, *a, **kw: SimpleNamespace(items=[
        SimpleNamespace(image_id=image_id, evidence_id=image_id, kind='full_image', box=None,
                        image_bytes=image.getvalue())])
    req = QARequest(question='How many distinct people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    result = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert batches == [4, 2]
    assert result.distinct_estimate['assigned_regions'] == 4
    assert result.distinct_estimate['unassigned_regions'] == 2
    assert result.distinct_estimate['status'] == 'experimental'


def test_repair_box_fixes_only_lossless_format_slips():
    from app.qa_reasoning import repair_box, repair_observation_regions
    assert repair_box([[.1, .2], [.4, .9]]) == [.1, .2, .4, .9]
    assert repair_box(['0.4', '0.9', '0.1', '0.2']) == [.1, .2, .4, .9]
    assert repair_box({'xmin': .1, 'ymin': .2, 'xmax': .4, 'ymax': 1.01}) == [.1, .2, .4, 1.0]
    assert repair_box([100, 200, 300, 400]) is None and repair_box([.1, .2, .3]) is None
    assert repair_box([.1, .2, .1, .5]) is None
    raw = {'observations': [{'image_id': 'a', 'count_visibility': 'complete',
                             'regions': [{'box': [[.1, .1], [.3, .9]]}, {'label': 'P2', 'box': [5, 5, 50, 50]}]}]}
    row = repair_observation_regions(raw)['observations'][0]
    assert row['regions'] == [{'label': 'R1', 'box': [.1, .1, .3, .9]}]
    assert row['count_visibility'] == 'partial'


def test_observation_box_2d_converts_yx_axes_and_marks_invalid_boxes():
    from app.qa_reasoning import repair_observation_regions

    raw = {'observations': [{'count_visibility': 'complete', 'regions': [
        {'label': 'P1', 'box_2d': [180, 475, 940, 650]},
        {'label': 'P2', 'box_2d': [250, 610, 200, 710]},
        {'label': 'P3', 'box': [.18, .475, .94, .65]},
    ]}]}
    row = repair_observation_regions(raw, require_box_2d=True)['observations'][0]
    assert row['regions'] == [{'label': 'P1', 'box': [.475, .18, .65, .94]}]
    assert row['count_visibility'] == 'partial'


def test_metadata_ordered_maximum_reads_crowded_frames_and_answers(tmp_path, monkeypatch):
    """With image metadata, a maximum reads the most crowded frames first and is answered from them
    (verifying only frames that were read: unread frames have no evidence to re-check)."""
    from app.image_metadata import ImageMetadata
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 26, 128)
    crowd = {'17.jpg': 3, '05.jpg': 2}
    records = {x: ImageMetadata.model_validate({'caption': 'kitchen', 'people_count_estimate': crowd.get(x, 1),
                                                'people': [{'description': 'person'}] * crowd.get(x, 1)})
               for x in ids}
    service.search_engine.image_metadata = SimpleNamespace(get=records.get)
    original = service.client.structured

    async def structured(prompt, images, deadline):
        result = await original(prompt, images, deadline)
        if 'observations' in result:
            for item in result['observations']:
                n = crowd.get(item['image_id'], 1)
                item['regions'] = [{'label': f'P{i}', 'box': [.1 + .2 * i, .1, .25 + .2 * i, .9]} for i in range(n)]
        return result
    service.client.structured = structured
    req = QARequest(question='Which image has the most people?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    observed = [image_id for stage, batch in service.client.calls if stage == 'observing' for image_id in batch]
    assert observed[:2] == ['17.jpg', '05.jpg'] and len(set(observed)) <= 16
    assert response.status == 'answered' and response.short_answer == '3'
    assert '17.jpg' in response.answer


def test_scene_count_compares_frames_when_the_true_one_is_left_unclear(tmp_path, monkeypatch):
    """The 13_521 case: the true frame was read with the right count but left 'unclear' (a condition was
    skipped) while a loose frame passed. Frames that disagree are compared side by side and the chosen
    frame's count is the answer."""
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 4, 128)
    service.settings.qa_scene_choice = 'best_match'
    service.search_engine.search = None
    calls = []

    async def search(query, k, detail=None):
        return [{'id': x, 'score': 1.0 - i / 10} for i, x in enumerate(ids)], 0
    service.search_engine.search = search

    async def structured(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        stage = task['stage']
        calls.append(stage)
        if stage == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'count_visible',
                    'answer_scope': 'scene', 'subject': 'person', 'information_needed': 'count',
                    'known_conditions': ['man carrying a pot of broccoli'], 'queries': ['man carrying broccoli']}
        if stage == 'observing':
            out = []
            for item in images:
                if item.image_id == '00.jpg':   # loose frame: passes, 3 people
                    out.append({'image_id': '00.jpg', 'context_match': 'yes', 'observation': 'three men',
                                'checks': [{'condition_id': 1, 'status': 'met'}], 'count_visibility': 'complete',
                                'regions': [{'label': f'P{i}', 'box': [.1 + .2 * i, .1, .2 + .2 * i, .9]} for i in range(3)]})
                elif item.image_id == '01.jpg':  # true frame: right count, condition skipped
                    out.append({'image_id': '01.jpg', 'context_match': 'unclear', 'observation': 'four people',
                                'count_visibility': 'complete',
                                'regions': [{'label': f'P{i}', 'box': [.05 + .2 * i, .1, .15 + .2 * i, .9]} for i in range(4)]})
                else:
                    out.append({'image_id': item.image_id, 'context_match': 'no', 'observation': 'other',
                                'checks': [{'condition_id': 1, 'status': 'violated'}]})
            return {'observations': out}
        if stage == 'choosing':
            assert {f['image_id'] for f in task['frames']} == {'00.jpg', '01.jpg'}
            return {'image_id': '01.jpg'}
        if stage == 'verifying':
            return {'supported': True, 'conflicts': False}
        raise AssertionError(stage)
    service.client.structured = structured
    req = QARequest(question='How many people are there when a man carries broccoli?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert 'choosing' in calls
    assert response.status == 'answered' and response.short_answer == '4 people'
    assert '01.jpg' in response.answer and '00.jpg (3)' in response.answer


def _roster_setup(tmp_path, monkeypatch, people):
    from app.image_metadata import ImageMetadata
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 6, 128)
    service.client.distinct_people = True
    service.settings.qa_people_roster = True
    service.settings.qa_roster_frames = 4
    crowd = {'02.jpg': 3}
    wear = {'00.jpg': 'red plaid shirt', '01.jpg': 'white top', '02.jpg': 'blue shirt', '03.jpg': 'grey sweater',
            '04.jpg': 'red plaid shirt', '05.jpg': 'white top'}
    records = {x: ImageMetadata.model_validate({'caption': 'k', 'people_count_estimate': crowd.get(x, 1),
                'people': [{'description': 'man', 'upper_clothing': wear[x]}] * crowd.get(x, 1)}) for x in ids}
    service.search_engine.image_metadata = SimpleNamespace(get=records.get)

    async def search(query, k, detail=None):  # the older estimate's retrieval, used when the roster is rejected
        return [{'id': x, 'score': 1.0} for x in ids], 0
    service.search_engine.search = search
    original = service.client.structured
    seen = {}

    async def structured(prompt, images, deadline, **options):
        task = json.loads(prompt[prompt.index('{'):])
        if task['stage'] == 'rostering':
            seen.setdefault('calls', []).append(task['frames'])
            seen['options'] = options
            return {'assignments' if 'candidates' in task else 'people': people(task)}
        return await original(prompt, images, deadline)
    service.client.structured = structured
    return reasoner, seen


def test_people_roster_answers_the_session_count(tmp_path, monkeypatch):
    """Anchor = the most crowded frame (3 people); each other frame is compared with it; newcomers seen in
    two frames are merged into one person."""
    def people(task):
        if 'people_noted_in_second_image' in task:  # anchor + one other frame: match every person
            frame = task['frames'][1]
            return ([{'appearance': 'woman in white', 'same_as': 'new'}, {'appearance': 'man', 'same_as': 'P1'}]
                    if frame in ('01.jpg', '05.jpg') else [{'appearance': 'man', 'same_as': 'P2'}])
        if 'candidates' in task:               # newcomers grouped across frames
            return [{'candidate_id': c['id'], 'person': 'N1'} for c in task['candidates']]
        return [{'label': f'P{i}', 'appearance': 'man', 'image_ids': [task['frames'][0]]} for i in range(1, 4)]
    reasoner, seen = _roster_setup(tmp_path, monkeypatch, people)
    req = QARequest(question='How many different people took part?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert seen['calls'][0] == ['02.jpg']                      # anchor first, alone
    assert all(c[0] == '02.jpg' and len(c) == 2 for c in seen['calls'][1:-1])  # pairs with the anchor
    assert seen['options'] == {'max_tokens': 12000}
    assert response.status == 'answered' and response.short_answer == '4'
    assert response.examined_count == 4 and len(response.sub_query_analyses) == 1
    assert response.sub_query_analyses[0]['selected_ids']
    assert all('made_up.jpg' not in c.evidence_ids for c in response.claims)


def test_people_roster_candidates_assigned_to_listed_people_are_not_counted_again(tmp_path, monkeypatch):
    """Candidates assigned to anchor person P1, an unknown id and a repeated id add nobody: 3 + 1 people."""
    def people(task):
        if 'people_noted_in_second_image' in task:
            return [{'appearance': 'woman in white', 'same_as': 'new'}, {'appearance': 'man', 'same_as': 'P1'}]
        if 'candidates' in task:
            assert [c['id'] for c in task['candidates']] == ['C1', 'C2', 'C3']
            return [{'candidate_id': 'C1', 'person': 'N1'}, {'candidate_id': 'C2', 'person': 'P1'},
                    {'candidate_id': 'C3', 'person': 'n1'}, {'candidate_id': 'C9', 'person': 'N2'},
                    {'candidate_id': 'C1', 'person': 'N3'}]
        return [{'label': f'P{i}', 'appearance': 'man', 'image_ids': [task['frames'][0]]} for i in range(1, 4)]
    reasoner, _ = _roster_setup(tmp_path, monkeypatch, people)
    req = QARequest(question='How many different people took part?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.status == 'answered' and response.short_answer == '4'


def test_people_roster_smaller_than_one_crowded_frame_is_not_used(tmp_path, monkeypatch):
    reasoner, seen = _roster_setup(tmp_path, monkeypatch, lambda task: (
        [] if 'people_noted_in_second_image' in task or 'candidates' in task
        else [{'label': 'P1', 'appearance': 'someone', 'image_ids': [task['frames'][0]]}]))
    req = QARequest(question='How many different people took part?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert seen['calls'] and response.short_answer != '1'


def test_observation_box_2d_accepts_normalized_coordinates_without_shrinking():
    from app.qa_reasoning import observation_box_2d
    assert observation_box_2d([0.18, 0.475, 0.94, 0.65]) == [0.475, 0.18, 0.65, 0.94]


def test_empty_regions_cannot_produce_zero_people_in_conditioned_scene(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 2, 16)
    service.search_engine.search = None

    async def search(query, k, detail=None):
        return [{'id': x, 'score': 1.0} for x in ids], 0
    service.search_engine.search = search

    async def structured(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        stage = task['stage']
        if stage == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'count_visible',
                    'answer_scope': 'scene', 'subject': 'person', 'information_needed': 'count',
                    'known_conditions': ['man opening refrigerator'], 'queries': ['man opening refrigerator']}
        if stage == 'observing':
            return {'observations': [
                {'image_id': item.image_id, 'context_match': 'yes', 'observation': 'kitchen',
                 'checks': [{'condition_id': 1, 'status': 'met'}], 'count_visibility': 'complete', 'regions': []}
                for item in images
            ]}
        raise AssertionError(stage)

    service.client.structured = structured
    req = QARequest(question='How many people are in the scene where a man opens a fridge?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.status != 'answered'
    assert response.short_answer != '0'


def test_choose_scene_advances_to_second_batch_and_excludes_none_match_frames(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 6, 128)
    service.settings.qa_scene_choice = 'best_match'
    service.search_engine.search = None

    async def search(query, k, detail=None):
        return [{'id': x, 'score': 1.0 - i / 10} for i, x in enumerate(ids)], 0
    service.search_engine.search = search
    choosing_batches = []

    async def structured(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        stage = task['stage']
        if stage == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'count_visible',
                    'answer_scope': 'scene', 'subject': 'person', 'information_needed': 'count',
                    'known_conditions': ['man in white top'], 'queries': ['man in white top']}
        if stage == 'observing':
            return {'observations': [
                {'image_id': item.image_id, 'context_match': 'yes', 'observation': 'kitchen',
                 'checks': [{'condition_id': 1, 'status': 'met'}], 'count_visibility': 'complete',
                 'regions': [{'label': f'P{k}', 'box': [.1 * k, .1, .1 * k + .05, .9]}
                             for k in range(1, (ids.index(item.image_id) % 5) + 2)]}
                for item in images
            ]}
        if stage == 'choosing':
            batch_ids = [f['image_id'] for f in task['frames']]
            choosing_batches.append(batch_ids)
            if len(choosing_batches) == 1:
                return {'none_match': True, 'reason': 'none of first 4 match'}
            return {'image_id': batch_ids[-1], 'none_match': False}
        if stage == 'verifying':
            return {'supported': True, 'conflicts': False}
        raise AssertionError(stage)

    service.client.structured = structured
    req = QARequest(question='How many people are in the scene with the man in white top?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert len(choosing_batches) == 2
    assert response.status == 'answered'
    assert response.evidence[0].image_id == choosing_batches[1][-1]


def test_multi_subquery_kis_merges_evidence_across_scenes(tmp_path, monkeypatch):
    from app.qa_kis import KisResult

    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 6, 128)
    service.settings.qa_use_kis_search = True
    kis_calls = []

    class MultiKis:
        async def find(self, description, language='vi'):
            kis_calls.append(description)
            ordered = ['00.jpg', '01.jpg'] if 'refrigerator' in description else ['02.jpg', '03.jpg']
            return KisResult(ordered=ordered, confirmed={ordered[0]}, rejected=set(), plan={'query': description})

    service.kis = MultiKis()

    async def structured(prompt, images, deadline, **options):
        task = json.loads(prompt[prompt.index('{'):])
        stage = task['stage']
        if stage == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'describe',
                    'answer_scope': 'scene', 'subject': 'shirt color', 'information_needed': 'both colors',
                    'known_conditions': ['man opens refrigerator', 'woman on sofa'],
                    'queries': ['man opening refrigerator'],
                    'sub_queries': ['man opening refrigerator', 'woman sitting on sofa']}
        if stage == 'observing':
            assert 'sub_queries' in task
            return {'observations': [
                {'image_id': item.image_id, 'context_match': 'yes',
                 'observation': 'white shirt' if item.image_id == '00.jpg' else 'red sweater'}
                for item in images
            ]}
        if stage == 'choosing':
            raise AssertionError('multi-subquery synthesis must not collapse to a single scene')
        if stage == 'synthesizing':
            return {'status': 'answered', 'answer': 'Man wears white; woman wears red.',
                    'short_answer': 'white and red',
                    'claims': [{'text': 'Man in white', 'evidence_ids': ['00.jpg']},
                               {'text': 'Woman in red', 'evidence_ids': ['02.jpg']}]}
        if stage == 'verifying':
            return {'supported': True, 'conflicts': False}
        raise AssertionError(stage)

    service.client.structured = structured
    req = QARequest(question='What color shirt is the man opening the fridge wearing and what is the woman on the sofa wearing?',
                    answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert kis_calls == ['man opening refrigerator', 'woman sitting on sofa']
    assert response.status == 'answered'
    assert {'00.jpg', '02.jpg'} <= {e.image_id for e in response.evidence}
    assert len(response.sub_query_analyses) == 2
    assert response.sub_query_analyses[0]['matched_ids'] == ['00.jpg', '01.jpg']
    assert response.sub_query_analyses[1]['matched_ids'] == ['02.jpg', '03.jpg']


def test_single_image_scene_question_clears_accidental_subqueries(tmp_path, monkeypatch):
    from app.qa_kis import KisResult

    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 4, 128)
    service.settings.qa_use_kis_search = True
    kis_calls = []

    class SingleKis:
        async def find(self, description, language='vi'):
            kis_calls.append(description)
            return KisResult(ordered=['00.jpg', '01.jpg'], confirmed={'00.jpg'}, rejected=set(), plan={'query': description})

    service.kis = SingleKis()

    async def structured(prompt, images, deadline, **options):
        task = json.loads(prompt[prompt.index('{'):])
        stage = task['stage']
        if stage == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'count_visible',
                    'answer_scope': 'scene', 'subject': 'person', 'information_needed': 'count',
                    'known_conditions': ['man opening fridge'], 'queries': ['man opening fridge'],
                    'sub_queries': ['man opening fridge', 'other people in kitchen']}
        if stage == 'observing':
            assert 'sub_queries' not in task
            return {'observations': [
                {'image_id': item.image_id, 'context_match': 'yes', 'observation': 'kitchen',
                 'checks': [{'condition_id': 1, 'status': 'met'}], 'count_visibility': 'complete',
                 'regions': [{'label': 'P1', 'box': [.1, .1, .3, .9]}, {'label': 'P2', 'box': [.5, .1, .7, .9]}]}
                for item in images
            ]}
        if stage == 'verifying':
            return {'supported': True, 'conflicts': False}
        raise AssertionError(stage)

    service.client.structured = structured
    req = QARequest(question='Trong ảnh người đàn ông mở tủ lạnh, có tổng bao nhiêu người trong ảnh đó?',
                    answer_language='vi')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert kis_calls == [req.question]
    assert response.status == 'answered' and '2 người' in response.answer


def test_people_roster_persists_disk_cache_when_first_caller_times_out(tmp_path, monkeypatch):
    import asyncio
    from app.image_metadata import ImageMetadata

    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 4, 128)
    service.client.distinct_people = True
    service.settings.image_metadata_dir = tmp_path / 'image-metadata'
    service.settings.qa_people_roster = True
    service.settings.qa_roster_frames = 4
    service.settings.qa_roster_passes = 1
    crowd = {'01.jpg': 2}
    wear = {'00.jpg': 'red shirt', '01.jpg': 'blue shirt', '02.jpg': 'white top', '03.jpg': 'grey top'}
    records = {x: ImageMetadata.model_validate({'caption': 'k', 'people_count_estimate': crowd.get(x, 1),
                'people': [{'description': 'man', 'upper_clothing': wear[x]}] * crowd.get(x, 1)}) for x in ids}
    service.search_engine.image_metadata = SimpleNamespace(get=records.get)
    original = service.client.structured

    async def structured(prompt, images, deadline, **options):
        task = json.loads(prompt[prompt.index('{'):])
        if task['stage'] == 'rostering':
            await asyncio.sleep(0.6)
            if 'people_noted_in_second_image' in task:
                return {'people': [{'appearance': 'woman in white', 'same_as': 'new'}]}
            if 'candidates' in task:
                return {'assignments': [{'candidate_id': c['id'], 'person': 'N1'} for c in task['candidates']]}
            return {'people': [{'label': f'P{i}', 'appearance': 'man', 'image_ids': [task['frames'][0]]} for i in range(1, 3)]}
        return await original(prompt, images, deadline)

    service.client.structured = structured

    async def scenario():
        req = QARequest(question='How many different people took part?', answer_language='en')
        versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
        first = await reasoner.answer(req, 'user', 'r1', time.monotonic() + 8.5, versions)
        assert first.reason_code == 'roster_pending'
        await asyncio.sleep(1.8)
        cache_path = service.settings.image_metadata_dir.parent / 'qa-people-roster.json'
        assert cache_path.exists()
        second = await reasoner.answer(req, 'user', 'r2', time.monotonic() + 30.0, versions)
        assert second.status == 'answered' and second.short_answer == '3'

    asyncio.run(scenario())


def test_to_box_2d_roundtrip_does_not_swap_axes():
    from app.qa_reasoning import loose_box, to_box_2d
    norm = [0.1, 0.2, 0.4, 0.8]  # [x1, y1, x2, y2]
    b2d = to_box_2d(norm)
    assert b2d == [200, 100, 800, 400]  # [ymin, xmin, ymax, xmax]
    assert loose_box(b2d) == norm


def test_person_crop_cuts_the_box_with_padding(tmp_path):
    from PIL import Image
    from app.qa_reasoning import person_crop
    Image.new('RGB', (1000, 500), 'white').save(tmp_path / 'a.jpg')
    item = person_crop(tmp_path / 'a.jpg', 'a.jpg', [0.2, 0.2, 0.4, 0.8], 'C3')
    assert item.evidence_id == 'C3' and item.kind == 'crop' and item.image_bytes[:2] == b'\xff\xd8'
    assert (item.width, item.height) == (240, 330)   # (0.2 + 2 * 0.02) * 1000 wide, (0.6 + 2 * 0.03) * 500 tall


def test_resolve_candidate_groups_vetoes_contradicting_assignments():
    from app.qa_reasoning import resolve_candidate_groups
    listed = {'P6': 'Một người nữ tóc dài, mặc áo trắng ngắn tay', 'P9': 'Một người nam mặc áo xanh dương dài tay'}
    cands = {'C1': 'Một người nữ tóc dài, mặc áo trắng dài tay',
             'C2': 'Một người nam mặc áo sweater sọc ngang màu trắng kem và nâu đậm',
             'C3': 'Người nam mặc áo len phối màu sọc ngang trắng, nâu',
             'C4': 'Một người nam mặc áo xanh dương dài tay, quần tối màu',
             'C5': 'Một người nữ tóc dài, mặc áo đen'}
    # Gemini: the striped-sweater man and a blue-shirt man to the woman P6; a woman and the man share N1.
    assigned, newcomers = resolve_candidate_groups({'P6': ['C1', 'C2', 'C4'], 'N1': ['C3', 'C5']}, cands, listed)
    assert assigned == {'P6': ['C1'], 'P9': ['C4']}       # C4 rematched to the listed man it matches
    assert newcomers == [['C2', 'C3'], ['C5']]             # the striped sweater once; the woman split off


def test_people_roster_anchor_person_without_box_borrows_a_candidate_box(tmp_path, monkeypatch):
    def people(task):
        if 'people_noted_in_second_image' in task:
            return [{'appearance': 'man', 'same_as': 'new', 'box': [100, 200, 900, 400]}]
        if 'candidates' in task:
            return [{'candidate_id': c['id'], 'person': 'P1'} for c in task['candidates']]
        return [{'label': f'P{i}', 'appearance': 'man', 'image_ids': [task['frames'][0]]} for i in range(1, 4)]
    reasoner, seen = _roster_setup(tmp_path, monkeypatch, people)
    req = QARequest(question='How many different people took part?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert response.short_answer == '3'
    p1 = [(item.image_id, r.box) for item in response.evidence for r in item.regions if r.label == 'P1']
    assert p1 and all(image_id != '02.jpg' for image_id, _ in p1)   # shown in the candidate's frame
    assert p1[0][1] == [0.2, 0.1, 0.4, 0.9]


def test_scene_scoped_count_keeps_described_moment_questions_on_one_frame():
    from app.qa_reasoning import Plan, scene_scoped_count
    def plan():
        return Plan(question='q', question_type='multi_image', subject='people', operation='count_distinct_people',
                    answer_scope='corpus', information_needed='n', queries=['a person holding a laptop'],
                    sub_queries=['a', 'b'])
    scene = ['Trong ảnh có một người cầm máy tính đưa thẳng vào camera, có tổng bao nhiêu người?',
             'Khi một người đàn ông mở tủ lạnh, tổng cộng có bao nhiêu người?',
             'When a man opens the fridge, how many people are there in total?',
             'Một người đàn ông mặc áo thể thao màu xanh dương đang cầm một chiếc thớt màu đỏ ở đảo bếp. '
             'Hỏi tại thời điểm đó có tổng cộng bao nhiêu người trong khung hình']
    session = ['Có bao nhiêu người tham gia buổi thu dữ liệu này?', 'Tổng cộng có bao nhiêu người?',
               'Trong ảnh có người mở tủ lạnh, có bao nhiêu người khác nhau tham gia cả buổi?']
    for q in scene:
        p = scene_scoped_count(plan(), SimpleNamespace(question=q))
        assert (p.operation, p.answer_scope, p.subject, p.sub_queries) == ('count_visible', 'scene', 'person', []), q
    for q in session:
        assert scene_scoped_count(plan(), SimpleNamespace(question=q)).operation == 'count_distinct_people', q


def test_distinct_scope_does_not_override_a_described_scene():
    from app.qa_reasoning import Plan, apply_distinct_scope
    q = SimpleNamespace(question='Một người cầm thớt đỏ ở đảo bếp. Hỏi tại thời điểm đó có tổng cộng bao nhiêu người',
                        image_id=None)
    scene = Plan(question=q.question, question_type='scene_search', subject='person', operation='count_visible',
                 answer_scope='scene', information_needed='n', queries=['a man holding a red cutting board'],
                 known_conditions=['man holding a red cutting board'])
    assert apply_distinct_scope(scene, q).operation == 'count_visible'
    total = SimpleNamespace(question='Tổng cộng có bao nhiêu người?', image_id=None)
    bare = Plan(question=total.question, question_type='scene_search', subject='person', operation='count_visible',
                answer_scope='scene', information_needed='n', queries=['people in the kitchen'])
    assert apply_distinct_scope(bare, total).operation == 'count_distinct_people'


def test_scene_description_is_what_the_kis_tab_would_be_given():
    from app.qa_reasoning import scene_description
    q = ('Một người đàn ông mặc áo thể thao màu xanh dương, đeo camera trên trán, đang cầm một chiếc thớt màu đỏ ở '
         'đảo bếp. Một người đàn ông mặc áo len sọc ngang đứng quay lưng về phía camera. Hỏi tại thời điểm đó có '
         'tổng cộng bao nhiêu người trong khung hình')
    assert scene_description(q) == ('Một người đàn ông mặc áo thể thao màu xanh dương, đeo camera trên trán, đang cầm '
                                    'một chiếc thớt màu đỏ ở đảo bếp. Một người đàn ông mặc áo len sọc ngang đứng '
                                    'quay lưng về phía camera.')
    assert scene_description('Trong ảnh có một người đàn ông mặc áo sơ mi xanh đi ngang qua bếp. '
                             'Có bao nhiêu người đang ở đó?') == 'Một người đàn ông mặc áo sơ mi xanh đi ngang qua bếp.'
    assert scene_description('Trong ảnh có một người phụ nữ áo đen. Người phụ nữ đang ôm con gấu bông màu gì?') \
        == 'Một người phụ nữ áo đen.'
    assert scene_description('A man opens the fridge. How many people are there?') == 'A man opens the fridge.'
    # Nothing to split off: the whole question is searched as before.
    assert scene_description('Có bao nhiêu người tham gia buổi thu dữ liệu này?') is None
    assert scene_description('Một người đàn ông mở tủ lạnh.') is None


def test_scene_count_follows_search_order_by_default(tmp_path, monkeypatch):
    """search_order: the first frame read as the moment answers, as the KIS tab ranks it, with
    no side-by-side choice; a later confirmed frame with another count is named as an alternative."""
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 4, 128)
    calls = []

    async def search(query, k, detail=None):
        return [{'id': x, 'score': 1.0 - i / 10} for i, x in enumerate(ids)], 0
    service.search_engine.search = search

    async def structured(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        calls.append(task['stage'])
        if task['stage'] == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'count_visible',
                    'answer_scope': 'scene', 'subject': 'person', 'information_needed': 'count',
                    'known_conditions': ['man holding a red cutting board'], 'queries': ['man holding a red board']}
        if task['stage'] == 'observing':
            n = {'00.jpg': 3, '01.jpg': 4}
            return {'observations': [
                {'image_id': item.image_id, 'context_match': 'yes' if item.image_id in n else 'no',
                 'observation': 'kitchen', 'count_visibility': 'complete',
                 'checks': [{'condition_id': 1, 'status': 'met' if item.image_id in n else 'violated'}],
                 'regions': [{'label': f'P{k}', 'box': [.1 * k, .1, .1 * k + .05, .9]}
                             for k in range(1, n.get(item.image_id, 0) + 1)]}
                for item in images]}
        if task['stage'] == 'verifying':
            return {'supported': True, 'conflicts': False}
        raise AssertionError(task['stage'])
    service.client.structured = structured
    req = QARequest(question='How many people are there when a man holds a red cutting board?', answer_language='en')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert 'choosing' not in calls
    assert response.short_answer == '3 people' and '00.jpg' in response.answer and '01.jpg (4)' in response.answer


def test_retyped_query_shares_the_plan_cache_key():
    from app.search_plan import plan_text
    a = 'Một người đàn ông mặc áo thể thao màu xanh dương, đeo camera trên trán.'
    assert plan_text(a) == plan_text('một người đàn ông  mặc áo thể thao màu xanh dương đeo camera trên trán')
    assert plan_text(a) != plan_text(a.replace('xanh dương', 'đỏ'))


def test_query_vector_blends_the_typed_words():
    import asyncio
    import numpy as np
    from app.search import SearchEngine
    engine = SearchEngine.__new__(SearchEngine)
    vectors = {'english plan': np.array([[1.0, 0.0]], dtype='float32'), 'câu gốc': np.array([[0.0, 1.0]], dtype='float32')}

    async def encode_text(text):
        return vectors[text]
    engine.encode_text = encode_text
    blended = asyncio.run(engine.query_vector('english plan', 'câu gốc', 1.0))
    assert np.allclose(blended, [[2 ** -0.5, 2 ** -0.5]])
    assert np.allclose(asyncio.run(engine.query_vector('english plan', 'câu gốc', 0.0)), [[1.0, 0.0]])
    assert np.allclose(asyncio.run(engine.query_vector('english plan', '', 0.5)), [[1.0, 0.0]])



def test_yes_no_questions_are_not_counted():
    from app.qa_reasoning import yes_no_question
    yes_no = ['Trong ảnh có một người đàn ông đang nấu ăn. Lúc đó có người nào khác trong bếp không?',
              'Is anyone else in the kitchen?', 'Người đó có đeo kính không', 'Họ đã rửa bát chưa?']
    counts = ['Trong ảnh có một người đàn ông. Có bao nhiêu người không đội mũ?', 'Có mấy người trong bếp?',
              'How many people are there?', 'Người phụ nữ mặc quần màu gì?', 'Is there a list? How many items?']
    assert all(yes_no_question(q) for q in yes_no)
    assert not any(yes_no_question(q) for q in counts)


def test_one_scene_describe_answers_from_the_first_confirmed_frame_in_search_order(tmp_path, monkeypatch):
    reasoner, service, ids = make_reasoner(tmp_path, monkeypatch, 4, 128)
    seen = {}

    async def search(query, k, detail=None):
        return [{'id': x, 'score': 1.0 - i / 10} for i, x in enumerate(ids)], 0
    service.search_engine.search = search

    async def structured(prompt, images, deadline):
        task = json.loads(prompt[prompt.index('{'):])
        stage = task['stage']
        if stage == 'planning':
            return {'question': task['question'], 'question_type': 'scene_search', 'operation': 'describe',
                    'answer_scope': 'scene', 'subject': 'woman', 'information_needed': 'trouser colour',
                    'known_conditions': ['woman cooking at the stove'], 'queries': ['woman cooking at the stove']}
        if stage == 'observing':
            return {'observations': [
                {'image_id': item.image_id, 'context_match': 'yes' if item.image_id in ('00.jpg', '02.jpg') else 'no',
                 'observation': 'brown trousers' if item.image_id == '00.jpg' else 'black trousers',
                 'checks': [{'condition_id': 1, 'status': 'met' if item.image_id in ('00.jpg', '02.jpg') else 'violated'}]}
                for item in images]}
        if stage == 'synthesizing':
            seen['ids'] = [o['image_id'] for o in task['observations']]
            return {'status': 'answered', 'answer': 'Quần màu nâu.', 'short_answer': 'nâu',
                    'claims': [{'text': 'Quần màu nâu', 'evidence_ids': seen['ids']}]}
        if stage == 'verifying':
            return {'supported': True, 'conflicts': False}
        if stage == 'choosing':
            raise AssertionError('search_order needs no side-by-side choice when a frame is confirmed')
        if stage == 'refining':
            return {'queries': []}
        raise AssertionError(stage)
    service.client.structured = structured
    req = QARequest(question='Trong ảnh có một người phụ nữ nấu ăn ở bếp. Người phụ nữ mặc quần màu gì?', answer_language='vi')
    versions = QAVersions(model='test', prompt='test', corpus='test', region=None)
    response = run_inline(reasoner.answer(req, 'user', 'r1', time.monotonic()+30, versions))
    assert seen['ids'] == ['00.jpg'] and response.short_answer == 'nâu'


def test_near_duplicates_inherit_a_match_but_not_a_rejection():
    import numpy as np
    from app.search_verify import inherit_verdicts
    ids = ['17_1001.jpg', '17_1024.jpg', '13_324.jpg', '13_330.jpg', '09_1.jpg']
    v = {'17_1001.jpg': [1.0, 0.0], '17_1024.jpg': [0.99, 0.141], '13_324.jpg': [0.0, 1.0],
         '13_330.jpg': [0.1, 0.995], '09_1.jpg': [0.7, 0.714]}
    engine = SimpleNamespace(_global_vectors=np.array([v[x] for x in ids], dtype='float32'),
                             vector_index=SimpleNamespace(ids=ids))
    verdicts = {'17_1024.jpg': {'match': 'yes', 'reason': 'r', 'zoom': {'status': 'met'}, 'boxes': [{'box': [0, 0, 1, 1]}],
                                'requirements': [{'id': 1, 'status': 'met', 'box': [.1, .1, .2, .2]}]},
                '13_324.jpg': {'match': 'no', 'requirements': []}}
    out = inherit_verdicts(['17_1001.jpg', '13_330.jpg', '09_1.jpg'], verdicts, engine)
    assert set(out) == {'17_1001.jpg'}                       # 13_330 is near a rejection, 09_1 is not near anything
    got = out['17_1001.jpg']
    assert got['match'] == 'yes' and got['inherited_from'] == '17_1024.jpg'
    assert got['boxes'] == [] and got['requirements'][0]['box'] is None and 'zoom' not in got


def test_near_duplicate_means_the_same_moment_not_just_a_similar_frame():
    import numpy as np
    from app.search_verify import inherit_verdicts, pick_diverse, same_moment
    assert same_moment('17_1001.jpg', '17_1024.jpg') and not same_moment('16_2928.jpg', '19_1122.jpg')
    assert not same_moment('17_100.jpg', '17_200.jpg') and same_moment('photo-a.jpg', 'photo-b.jpg')
    ids = ['16_2928.jpg', '19_1122.jpg', '16_2940.jpg']
    vectors = np.array([[1.0, 0.0], [0.995, 0.0999], [0.999, 0.0447]], dtype='float32')  # all cosine > 0.97
    engine = SimpleNamespace(_global_vectors=vectors, vector_index=SimpleNamespace(ids=ids), has_id=lambda x: x in ids)
    chosen, skipped = pick_diverse(ids, engine, 3)
    assert chosen == ['16_2928.jpg', '19_1122.jpg'] and skipped == 1    # only the frame 12 s later is a duplicate
    out = inherit_verdicts(ids, {'16_2928.jpg': {'match': 'yes', 'requirements': []}}, engine)
    assert set(out) == {'16_2940.jpg'}                                  # 19:00 is another moment: no inheritance
