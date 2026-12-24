import asyncio
import json
import time
import pytest
from pydantic import ValidationError
from app.qa_client import QATruncatedOutputError, QAUnavailableError
from app.qa_people import ReviewedPeople
from app.qa_reasoning import Observation, SequenceCatalog
from app.schemas import QARequest, QAScope
from backend.tests.test_qa import _setup_test_app

class Client:
    model_version = 'scripted'
    def __init__(self): self.calls=[]; self.overrides={}
    def is_ready(self): return True
    async def aclose(self): pass
    async def structured(self, prompt, evidence, deadline):
        data=json.loads(prompt[prompt.index('{'):]); stage=data['stage']
        self.calls.append((stage,data,[x.image_id for x in evidence]))
        if stage in self.overrides: return await self.overrides[stage](data,evidence)
        if stage=='planning': return dict(question=data['question'],question_type='multi_image',subject='person',information_needed='objects',queries=['person cooking'])
        if stage=='observing': return dict(observations=[dict(image_id=x.image_id,context_match='yes',observation='cup') for x in evidence])
        if stage=='synthesizing': return dict(status='answered',answer='Có cốc và chai trong các ảnh đã xét.',claims=[dict(text='Đồ vật',evidence_ids=[x['image_id'] for x in data['observations']][:2])])
        if stage=='verifying': return dict(supported=True,conflicts=False)
        raise AssertionError(stage)

def service(tmp_path):
    *_,svc=_setup_test_app(tmp_path,qa_request_timeout_s=5)
    svc.client=Client()
    return svc


def people_boxes(count):
    return [dict(label=f'P{i+1}', box=[i/10, .1, (i+1)/10, .9]) for i in range(count)]


async def test_corpus_max_scans_and_verifies_every_image(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='multi_image', operation='count_max',
                    answer_scope='corpus', subject='person', information_needed='maximum count', queries=['people'])

    async def observe(data, evidence):
        return dict(observations=[dict(image_id=item.image_id, context_match='yes', observation='people',
                    count_visibility='complete', regions=people_boxes(ids.index(item.image_id)+1))
                    for item in evidence])

    svc.client.overrides.update(planning=plan, observing=observe)
    response = await svc.answer(QARequest(question='Which image has the most people?', answer_language='en'), 'A')
    assert response.status == 'answered'
    assert response.answer.endswith(f'images: {ids[-1]}.')
    assert response.examined_scope['exhaustive']
    verified = [image_id for stage, _, batch in svc.client.calls if stage == 'verifying' for image_id in batch]
    assert set(verified) == set(ids)


async def test_corpus_max_refuses_uncertain_count(tmp_path):
    svc = service(tmp_path)

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='multi_image', operation='count_max',
                    answer_scope='corpus', subject='person', information_needed='maximum count', queries=['people'])

    async def observe(data, evidence):
        return dict(observations=[dict(image_id=item.image_id, context_match='yes', observation='people',
                    count_visibility='partial', regions=people_boxes(1)) for item in evidence])

    svc.client.overrides.update(planning=plan, observing=observe)
    response = await svc.answer(QARequest(question='Which image has the most people?', answer_language='en'), 'A')
    assert response.status == 'insufficient_evidence'
    assert response.reason_code == 'incomplete_corpus_counts'
    assert not response.examined_scope['exhaustive']


async def test_other_corpus_aggregate_never_claims_top_k_is_complete(tmp_path):
    svc = service(tmp_path)

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='multi_image', operation='describe',
                    answer_scope='corpus', subject='activity', information_needed='all activities', queries=['kitchen'])

    svc.client.overrides['planning'] = plan
    response = await svc.answer(QARequest(question='List every activity in the dataset', answer_language='en'), 'A')
    assert response.status == 'insufficient_evidence'
    assert response.reason_code == 'unsupported_corpus_operation'
    assert not response.examined_scope['exhaustive']


async def test_invalid_region_boxes_are_discarded_and_count_is_a_lower_bound(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='scene_search',
                    operation='count_visible', subject='person', information_needed='visible people',
                    queries=['people'])

    async def observe(data, evidence):
        return dict(observations=[
            dict(image_id=item.image_id, context_match='yes', observation='people',
                 count_visibility='complete',
                 regions=[*people_boxes(2), dict(label='bad', box=[[100, 200], [300, 400]])])
            for item in evidence
        ])

    svc.client.overrides.update(planning=plan, observing=observe)
    response = await svc.answer(QARequest(question='Có bao nhiêu người?'), 'A')
    assert response.status == 'answered' and response.partial
    assert 'ít nhất 2 người' in response.answer
    assert len(response.evidence[0].regions) == 2
    assert all(len(item.box) == 4 for item in response.evidence[0].regions)


async def test_invalid_observation_image_id_is_never_repaired(tmp_path):
    svc = service(tmp_path)

    async def observe(data, evidence):
        return dict(observations=[dict(image_id='invented.jpg', context_match='yes', observation='people',
                    regions=[dict(label='bad', box=[[1, 2], [3, 4]])])])

    svc.client.overrides['observing'] = observe
    response = await svc.answer(QARequest(question='Có gì?'), 'A')
    assert response.status == 'insufficient_evidence' and response.answer is None
    assert response.reason_code == 'provider_invalid_observation' and response.examined_count == 0
    assert not response.evidence


async def test_observer_splits_truncated_batches_and_preserves_evidence(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='multi_image', operation='count_distinct_people',
                    answer_scope='corpus', subject='person', information_needed='visible participants',
                    queries=['participants in a room'])

    async def observe(data, evidence):
        if len(evidence) > 1 or evidence[0].image_id == ids[0]:
            raise QATruncatedOutputError()
        image_id = evidence[0].image_id
        return dict(observations=[dict(image_id=image_id, context_match='yes', observation='people',
                   regions=people_boxes(ids.index(image_id)+1), count_visibility='complete')])

    svc.client.overrides.update(planning=plan, observing=observe)
    response = await svc.answer(QARequest(question='Có tổng bao nhiêu người tham gia?'), 'A')
    assert response.status == 'answered' and 'Ít nhất 3 người' in response.answer
    assert response.examined_scope['image_ids'] == ids[1:]
    # The largest co-occurrence is cited first; other read images back the distinct estimate.
    assert [e.image_id for e in response.evidence] == [ids[-1], ids[1]]
    observations = [batch for stage, _, batch in svc.client.calls if stage == 'observing']
    assert observations == [ids[:2], ids[:1], ids[1:2], ids[2:]]


async def test_truncated_output_is_reported_when_no_image_can_be_read(tmp_path):
    svc = service(tmp_path)

    async def observe(data, evidence):
        raise QATruncatedOutputError()

    svc.client.overrides['observing'] = observe
    response = await svc.answer(QARequest(question='Có gì trong ảnh?'), 'A')
    assert response.status == 'insufficient_evidence' and response.partial
    assert response.reason_code == 'provider_output_limit'
    assert response.examined_count == 0 and not response.evidence


async def test_conditional_count_rejects_wrong_actor_and_counts_regions(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='temporal', operation='count_visible',
                    subject='person', information_needed='visible people', queries=['open refrigerator'],
                    known_conditions=['The person in blue is opening the refrigerator'])

    async def observe(data, evidence):
        assert data['operation'] == 'count_visible' and data['conditions'][0]['condition_id'] == 1
        return dict(observations=[
            dict(image_id=item.image_id, context_match='yes', observation='kitchen',
                 checks=[dict(condition_id=1, status='met' if item.image_id == ids[1] else 'violated')],
                 count_visibility='complete', regions=people_boxes(3 if item.image_id == ids[1] else 5))
            for item in evidence
        ])

    svc.client.overrides.update(planning=plan, observing=observe)
    response = await svc.answer(QARequest(question='Khi người áo xanh mở tủ lạnh có bao nhiêu người?'), 'A')
    assert response.status == 'answered' and response.question_type == 'scene_search'
    assert '3 người' in response.answer
    assert [item.image_id for item in response.evidence] == [ids[1]]
    assert len(response.evidence[0].regions) == 3


async def test_unresolved_condition_guides_next_retrieval(tmp_path):
    svc = service(tmp_path)
    first, second, *_ = svc.search_engine.vector_index.ids

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='scene_search', operation='count_visible',
                    subject='person', information_needed='visible people', queries=['kitchen'],
                    known_conditions=['A person in blue stands in front of the open fridge'])

    async def observe(data, evidence):
        image_id = evidence[0].image_id
        return dict(observations=[dict(image_id=image_id, context_match='yes', observation='kitchen',
                   checks=[dict(condition_id=1, status='unclear' if image_id == first else 'met')],
                   count_visibility='complete', regions=people_boxes(2))])

    async def refine(data, evidence):
        assert data['observations'][0]['checks'][0]['status'] == 'unclear'
        return dict(queries=['person in blue beside open fridge'])

    async def search(query, k):
        return ([dict(id=first if query == 'kitchen' else second, score=1)], 0)

    svc.client.overrides.update(planning=plan, observing=observe, refining=refine)
    svc.search_engine.search = search
    response = await svc.answer(QARequest(question='Có bao nhiêu người trong cảnh?'), 'A')
    assert response.rounds == 2
    assert response.status == 'answered' and [item.image_id for item in response.evidence] == [second]


async def test_distinct_people_total_stays_bounded_until_scope_is_reviewed(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids
    svc.search_engine.condition_detections = {
        image_id: [dict(label='person', box=row['box'], score=.9) for row in people_boxes(i+1)]
        for i, image_id in enumerate(ids)
    }

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='multi_image', operation='count_distinct_people',
                    answer_scope='corpus', subject='person', information_needed='distinct people', queries=[])

    async def observe(data, evidence):
        return dict(observations=[
            dict(image_id=item.image_id, context_match='yes', observation='people',
                 count_visibility='complete', regions=people_boxes(ids.index(item.image_id)+1))
            for item in evidence
        ])

    svc.client.overrides.update(planning=plan, observing=observe)
    req = QARequest(question='Tổng cộng có bao nhiêu người xuất hiện trong bộ ảnh?')
    response = await svc.answer(req, 'A')
    assert response.status == 'answered' and response.partial
    assert 'Ít nhất 3 người' in response.answer and response.evidence[0].image_id == ids[-1]
    assert not response.examined_scope['exhaustive']
    # The fake engine has no on-demand detector, so Gemini boxes stand in and nothing is indexed.
    assert response.examined_scope['coverage']['indexed_images'] == 0

    path = tmp_path / 'people.json'
    reviewed = {ids[0]: people_boxes(2), ids[1]: people_boxes(3)}
    path.write_text(json.dumps({'images': reviewed}))
    svc.reasoning.people = ReviewedPeople.load(path)
    response = await svc.answer(req, 'B')
    # An incomplete catalog is not used; only the image Gemini re-checked counts as reviewed.
    coverage = response.examined_scope['coverage']
    assert response.partial and coverage['source'] == 'visual_analysis' and coverage['reviewed_images'] < len(ids)

    reviewed[ids[2]] = [dict(label='P4', box=[.1, .1, .2, .9])]
    path.write_text(json.dumps({'images': reviewed}))
    svc.reasoning.people = ReviewedPeople.load(path)
    response = await svc.answer(req, 'C')
    assert response.status == 'answered' and not response.partial
    assert '4 người' in response.answer and response.examined_scope['exhaustive']
    assert response.examined_scope['coverage']['reviewed_images'] == len(ids)
    assert response.api_calls == 1
    assert {box.label for item in response.evidence for box in item.regions} == {'P1', 'P2', 'P3', 'P4'}

async def test_combines_images_with_valid_sources(tmp_path):
    svc=service(tmp_path); svc.settings.qa_scene_choice='best_match'  # these check other behaviour; written for the side-by-side frame choice
    r=await svc.answer(QARequest(question='Có gì?'),'A')
    assert r.status=='answered' and len(r.evidence)==2
    assert r.claims[0].evidence_ids==[x.image_id for x in r.evidence]
    assert r.evidence[0].image_url=='/images/08_1002.jpg'
    # 5 = planning, observing, frame comparison (a one-moment question), synthesizing, verifying
    assert r.api_calls==5 and not r.examined_scope['exhaustive']
    assert r.examined_scope['retrieved_image_ids']==svc.search_engine.vector_index.ids
    assert set(r.examined_scope['image_ids'])==set(r.examined_scope['retrieved_image_ids'])
    assert all(len(images)<=4 for _,_,images in svc.client.calls)

async def test_search_again_for_missing_evidence(tmp_path):
    svc=service(tmp_path); ids=svc.search_engine.vector_index.ids; svc.settings.qa_scene_choice='best_match'  # these check other behaviour; written for the side-by-side frame choice
    async def search(q,k): return ([dict(id=x,score=1) for x in (ids[:1] if q=='person cooking' else ids[1:])],0)
    async def synth(d,e):
        if len(d['observations'])==1: return dict(status='insufficient_evidence',queries=['other scene'])
        return dict(status='answered',answer='Đủ bằng chứng.',claims=[dict(text='Đủ',evidence_ids=[x['image_id'] for x in d['observations']])])
    svc.search_engine.search=search; svc.client.overrides['synthesizing']=synth
    r=await svc.answer(QARequest(question='So sánh'),'A')
    assert r.status=='answered' and r.rounds==2 and r.examined_count==3

@pytest.mark.parametrize('stage',['observing','synthesizing'])
async def test_reject_fabricated_sources(tmp_path,stage):
    svc=service(tmp_path)
    async def bad(d,e):
        if stage=='observing': return dict(observations=[dict(image_id='fake.jpg',context_match='yes',observation='x')])
        return dict(status='answered',answer='x',claims=[dict(text='x',evidence_ids=['fake.jpg'])])
    svc.client.overrides[stage]=bad
    if stage=='observing':
        r=await svc.answer(QARequest(question='Có gì?'),'A')
        assert r.answer is None and r.reason_code=='provider_invalid_observation'
        assert 'fake.jpg' not in [e.image_id for e in r.evidence] and svc.admission.active_count==0
        return
    with pytest.raises(Exception) as exc: await svc.answer(QARequest(question='Có gì?'),'A')
    assert exc.value.code=='qa_invalid_output' and svc.admission.active_count==0

async def test_conflicting_verification_abstains(tmp_path):
    svc=service(tmp_path)
    async def bad(d,e): return dict(supported=False,conflicts=True,queries=['different scene'])
    svc.client.overrides['verifying']=bad
    r=await svc.answer(QARequest(question='Cầm gì?'),'A')
    assert r.status=='ambiguous' and r.answer is None and len(r.evidence)==3

async def test_timeout_drops_unverified_answer(tmp_path):
    svc=service(tmp_path); svc.settings.qa_request_timeout_s=.1; svc.settings.qa_auto_timeout_s=.1
    async def slow(d,e): await asyncio.sleep(.3); return dict(supported=True,conflicts=False)
    svc.client.overrides['verifying']=slow
    r=await svc.answer(QARequest(question='Có gì?'),'A')
    assert r.partial and r.answer is None and r.reason_code=='budget_exceeded'
    assert svc.admission.active_count==0

async def test_provider_error_is_not_insufficient_evidence(tmp_path):
    svc=service(tmp_path)
    async def broken(d,e): raise QAUnavailableError('503')
    svc.client.overrides['planning']=broken
    with pytest.raises(Exception) as exc: await svc.answer(QARequest(question='Có gì?'),'A')
    assert exc.value.status==503 and exc.value.headers['X-QA-Request-ID']

async def test_temporal_requires_verified_catalog(tmp_path):
    svc=service(tmp_path); r=await svc.answer(QARequest(question='Tủ lạnh mở mấy lần?'),'A')
    assert r.reason_code=='unverified_sequence' and r.examined_count==3
    assert r.status=='insufficient_evidence' and r.answer is None and not r.claims
    assert len(r.evidence)==3 and all('Ảnh liên quan' in x.caption for x in r.evidence)
    assert svc.search_engine.search_calls
    assert not any(stage in {'synthesizing','verifying'} for stage,_,_ in svc.client.calls)

async def test_history_three_turns_owner_isolation_expiry(tmp_path):
    svc=service(tmp_path); req=QARequest(question='Có gì?',conversation_id='chat')
    for _ in range(4): await svc.answer(req,'A')
    assert len(svc.reasoning.conversations['A','chat'][1])==3
    await svc.answer(req,'B')
    assert [d for s,d,_ in svc.client.calls if s=='planning'][-1]['history']==[]
    svc.reasoning.conversations['A','chat']=(time.monotonic()-1,[])
    svc.reasoning._clean(); assert ('A','chat') not in svc.reasoning.conversations

def catalog(tmp_path):
    p=tmp_path/'seq.json'
    p.write_text(json.dumps([dict(image_id=f'{i}.jpg',sequence_id='s',order=i,verified=True,contiguous_with_previous=True) for i in range(6)]))
    return SequenceCatalog(p)

def obs(states):
    return [Observation(image_id=f'{i}.jpg',context_match='yes',observation='x',state=s,subject_key='fridge') for i,s in enumerate(states)]

def test_count_transitions_not_frames(tmp_path):
    c=catalog(tmp_path)
    assert c.transitions(obs(['closed','open','open','closed','open','open']))==[['0.jpg','1.jpg'],['3.jpg','4.jpg']]

def test_no_bridging_unknown_missing_or_other_sequence(tmp_path):
    c=catalog(tmp_path); o=obs(['closed','unknown','open','closed','open','open'])
    assert c.transitions(o)==[['3.jpg','4.jpg']]
    assert c.transitions([o[0],o[2]])==[]
    c.records['4.jpg']=c.records['4.jpg'].model_copy(update={'sequence_id':'other'})
    assert c.transitions(o)==[]

def test_no_bridging_explicit_gap_or_different_subject(tmp_path):
    c=catalog(tmp_path); o=obs(['closed','open'])
    c.records['1.jpg']=c.records['1.jpg'].model_copy(update={'contiguous_with_previous':False})
    assert c.transitions(o)==[]
    c.records['1.jpg']=c.records['1.jpg'].model_copy(update={'contiguous_with_previous':True})
    o[1].subject_key='another'; assert c.transitions(o)==[]

def test_scope_and_invalid_catalog(tmp_path):
    with pytest.raises(ValidationError): QAScope(start_order=3,end_order=1)
    c=catalog(tmp_path)
    assert c.allowed('2.jpg',QAScope(sequence_id='s',end_order=3))
    assert not c.allowed('5.jpg',QAScope(end_order=3))
    assert not c.allowed('unknown',QAScope(sequence_id='s'))
    p=tmp_path/'invalid.json'; p.write_text('[{}]'); assert not SequenceCatalog(p).records

async def test_malformed_output(tmp_path):
    svc=service(tmp_path)
    async def bad(d,e): return {'wrong':'schema'}
    svc.client.overrides['planning']=bad
    with pytest.raises(Exception) as exc: await svc.answer(QARequest(question='Có gì?'),'A')
    assert exc.value.code=='qa_invalid_output'

async def test_temporal_end_to_end_uses_both_transition_images(tmp_path):
    svc=service(tmp_path)
    ids=svc.search_engine.vector_index.ids
    path=tmp_path/'ordered.json'
    path.write_text(json.dumps([dict(image_id=x,sequence_id='s',order=i,verified=True,contiguous_with_previous=i>0) for i,x in enumerate(ids)]))
    svc.reasoning.catalog=SequenceCatalog(path)
    async def read(d,e):
        return dict(observations=[dict(image_id=x.image_id,context_match='yes',observation='door',state='closed' if x.image_id==ids[0] else 'open',subject_key='fridge') for x in e])
    svc.client.overrides['observing']=read
    r=await svc.answer(QARequest(question='Tủ lạnh mở mấy lần?'),'A')
    assert r.status=='answered' and 'ít nhất 1 lần' in r.answer
    assert [e.image_id for e in r.evidence]==ids[:2]
    assert not any(stage=='synthesizing' for stage,_,_ in svc.client.calls)

async def test_bad_arithmetic_rejected(tmp_path):
    svc=service(tmp_path)
    async def synth(d,e):
        ids=[x['image_id'] for x in d['observations']][:2]
        return dict(status='answered',answer='3',claims=[dict(text='3',evidence_ids=ids)],calculations=[dict(operation='sum',operands=[1,1],result=3,evidence_ids=ids)])
    svc.client.overrides['synthesizing']=synth
    with pytest.raises(Exception) as exc: await svc.answer(QARequest(question='Tổng số trong các ảnh?'),'A')
    assert exc.value.code=='qa_invalid_output'

async def test_auto_api_and_progress_are_local_without_dres(tmp_path):
    import httpx
    from app.main import app
    svc=service(tmp_path)
    app.state.qa_local_mode=True
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://localhost') as client:
            response=await client.post('/api/qa',json=dict(mode='auto',question='Có gì?',conversation_id='test-chat'))
            assert response.status_code==200 and response.json()['status']=='answered'
            progress=await client.get('/api/qa/progress/test-chat')
            assert progress.json()['stage']=='done'
            assert progress.json()['image_ids']==svc.search_engine.vector_index.ids
            assert progress.json()['examined_ids']==response.json()['examined_scope']['image_ids']
            assert 'auto' in (await client.get('/api/qa/status')).json()['supported_modes']
            assert (await client.post('/api/submit',json={'id':'08_1002.jpg'})).status_code==409
    finally: app.state.qa_local_mode=False

async def test_image_and_round_budgets(tmp_path):
    from backend.tests.test_qa import FakeSearchEngine, _write_test_jpeg
    svc=service(tmp_path)
    ids=[f'test-{i}.jpg' for i in range(30)]
    for x in ids: _write_test_jpeg(svc.settings.images_dir/x)
    svc.search_engine=FakeSearchEngine(ids)
    svc.evidence_loader.has_id_fn=svc.search_engine.has_id
    # Recreate loader so the allowlist uses the expanded fake corpus.
    from app.qa_evidence import EvidenceLoader
    svc.evidence_loader=EvidenceLoader(images_dir=svc.settings.images_dir,has_id_fn=svc.search_engine.has_id,max_side=128,max_crops=0)
    search_round = 0
    async def search(q,k):
        nonlocal search_round
        offset = search_round * 8
        search_round += 1
        return ([dict(id=x,score=1) for x in ids[offset:]+ids[:offset]],0)
    svc.search_engine.search=search
    async def missing(d,e): return dict(status='insufficient_evidence',queries=['keep looking'])
    svc.client.overrides['synthesizing']=missing
    svc.settings.qa_early_stop = False  # This test checks the read budget, not early stopping.
    r=await svc.answer(QARequest(question='Tìm đủ bằng chứng'),'A')
    assert r.rounds==3 and r.examined_count==24 and r.answer is None
    assert all(len(images)<=4 for _,_,images in svc.client.calls)

async def test_verification_with_missing_evidence_does_not_finalize(tmp_path):
    svc=service(tmp_path)
    async def incomplete(d,e): return dict(supported=True, conflicts=False, missing=['second scene'])
    svc.client.overrides['verifying']=incomplete
    r=await svc.answer(QARequest(question='So sánh hai cảnh'),'A')
    assert r.answer is None and r.reason_code=='verification_failed'

async def test_unverified_temporal_no_related_images_does_not_invent_evidence(tmp_path):
    svc=service(tmp_path)
    async def unrelated(d,e):
        return dict(observations=[dict(image_id=x.image_id,context_match='no',observation='unrelated scene') for x in e])
    svc.client.overrides['observing']=unrelated
    r=await svc.answer(QARequest(question='Tủ lạnh mở mấy lần?'),'A')
    assert r.reason_code=='unverified_sequence' and not r.evidence and r.answer is None
    assert 'Chưa tìm được ảnh đủ rõ' in r.message

async def test_followup_reuses_previous_evidence_without_new_search(tmp_path):
    svc=service(tmp_path)
    first=await svc.answer(QARequest(question='Có gì?',conversation_id='followup'),'A')
    searches=len(svc.search_engine.search_calls)
    async def followup(d,e):
        return dict(question='Đếm người trong các ảnh của câu hỏi trước',question_type='single_image',context_source='previous_evidence',subject='people',information_needed='visible count per image',queries=[])
    svc.client.overrides['planning']=followup
    r=await svc.answer(QARequest(question='Có bao nhiêu người?',conversation_id='followup'),'A')
    assert r.status=='answered'
    assert len(svc.search_engine.search_calls)==searches
    assert r.examined_scope['image_ids']==[e.image_id for e in first.evidence]

async def test_ambiguous_count_scope_asks_and_shows_prior_images(tmp_path):
    svc=service(tmp_path)
    first=await svc.answer(QARequest(question='Có gì?',conversation_id='followup'),'A')
    async def unclear(d,e):
        return dict(question=d['question'],question_type='single_image',context_source='previous_evidence',subject='people',information_needed='count',queries=[],clarification='Bạn muốn đếm người trên ảnh nào, hay đếm riêng từng ảnh?')
    svc.client.overrides['planning']=unclear
    r=await svc.answer(QARequest(question='Có tổng cộng bao nhiêu người?',conversation_id='followup'),'A')
    assert r.status=='ambiguous' and r.reason_code=='missing_context'
    assert 'ảnh nào' in r.message
    assert r.examined_count==0 and r.api_calls==1
    assert [e.image_id for e in r.evidence]==[e.image_id for e in first.evidence]

async def test_ambiguous_synthesis_without_message_asks_concrete_question(tmp_path):
    svc=service(tmp_path)
    async def unclear(d,e): return dict(status='ambiguous',queries=[])
    svc.client.overrides['synthesizing']=unclear
    r=await svc.answer(QARequest(question='Có bao nhiêu người?'),'A')
    assert r.status=='ambiguous' and 'một ảnh cụ thể' in r.message and r.evidence
async def test_observing_bad_schema_regenerates_once_with_same_images(tmp_path, caplog):
    svc=service(tmp_path); svc.settings.qa_scene_choice='best_match'  # these check other behaviour; written for the side-by-side frame choice
    attempts=[]
    async def flaky(d,e):
        attempts.append((d,[x.image_id for x in e]))
        if len(attempts)==1:
            return dict(observations=[dict(image_id=x.image_id,context_match='yes',observation='PRIVATE_IMAGE_CONTENT',state=None) for x in e])
        return dict(observations=[dict(image_id=x.image_id,context_match='yes',observation='visible person',state='unknown') for x in e])
    svc.client.overrides['observing']=flaky
    r=await svc.answer(QARequest(question='Người áo xanh mở tủ lạnh, có bao nhiêu người trong phòng?'),'A')
    assert r.status=='answered' and len(attempts)==2 and r.api_calls==6
    assert attempts[0][1]==attempts[1][1]
    assert attempts[1][0]['validation_errors'][0]['path']==['observations',0,'state']
    assert attempts[1][0]['validation_errors'][0]['type']=='literal_error'
    assert 'PRIVATE_IMAGE_CONTENT' not in caplog.text

async def test_schema_repair_exhaustion_is_bounded_and_releases_queue(tmp_path):
    svc=service(tmp_path)
    async def invalid(d,e): return dict(observations='bad')
    svc.client.overrides['observing']=invalid
    r=await svc.answer(QARequest(question='Có gì trong phòng?'),'A')
    assert r.answer is None and r.reason_code=='provider_invalid_observation'
    # Two schema attempts for the batch, then one bounded re-read (two attempts) per image.
    assert len([s for s,_,_ in svc.client.calls if s=='observing'])==2+2*3
    assert svc.admission.active_count==0

async def test_schema_repair_does_not_retry_provider_failures(tmp_path):
    svc=service(tmp_path)
    async def broken(d,e): raise QAUnavailableError('503')
    svc.client.overrides['observing']=broken
    with pytest.raises(Exception) as exc:
        await svc.answer(QARequest(question='Có gì?'),'A')
    assert exc.value.status==503
    assert len([s for s,_,_ in svc.client.calls if s=='observing'])==1


@pytest.mark.parametrize('stage', ['synthesizing', 'verifying'])
async def test_provider_overload_after_reading_keeps_related_images(tmp_path, stage):
    svc = service(tmp_path)

    async def overloaded(data, evidence):
        raise QAUnavailableError('Gemini đang tạm quá tải (503).')

    svc.client.overrides[stage] = overloaded
    response = await svc.answer(QARequest(question='Có những đồ vật nào?'), 'A')
    assert response.status == 'insufficient_evidence' and response.partial
    assert response.reason_code == 'provider_unavailable'
    assert response.evidence and response.examined_count > 0


async def test_provider_overload_on_later_batch_uses_earlier_observations(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids
    detections = {image_id: [dict(label='person', box=row['box'], score=.9) for row in people_boxes(2)]
                  for image_id in ids}

    async def detect_candidates(image_ids, labels, deadline):
        return {image_id: detections[image_id] for image_id in image_ids}

    svc.search_engine.detect_candidates = detect_candidates
    calls = []

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='multi_image', operation='count_visible',
                    answer_scope='per_image', subject='person', information_needed='people', queries=['people'])

    async def observe(data, evidence):
        calls.append([item.image_id for item in evidence])
        if len(calls) > 1:
            raise QAUnavailableError('Gemini đang tạm quá tải (503).')
        return dict(observations=[dict(image_id=item.image_id, context_match='yes', observation='people',
                    count_visibility='complete', regions=people_boxes(2)) for item in evidence])

    svc.client.overrides.update(planning=plan, observing=observe)
    response = await svc.answer(QARequest(question='Mỗi ảnh có bao nhiêu người?'), 'A')
    assert len(calls) >= 2
    assert response.status == 'answered' and response.partial
    assert response.examined_count == len(calls[0])
    assert response.note and 'quá tải' in response.note


def _large_corpus(svc, count=30):
    from backend.tests.test_qa import FakeSearchEngine, _write_test_jpeg
    from app.qa_evidence import EvidenceLoader
    ids = [f'test-{i}.jpg' for i in range(count)]
    for x in ids:
        _write_test_jpeg(svc.settings.images_dir / x)
    svc.search_engine = FakeSearchEngine(ids)
    svc.evidence_loader = EvidenceLoader(images_dir=svc.settings.images_dir, has_id_fn=svc.search_engine.has_id,
                                         max_side=128, max_crops=0)

    async def search(q, k, detail=None):
        return ([dict(id=x, score=1) for x in ids], 0)
    svc.search_engine.search = search
    return ids


async def test_early_stop_answers_after_first_matching_batch(tmp_path):
    svc = service(tmp_path)
    ids = _large_corpus(svc)
    response = await svc.answer(QARequest(question='Có những đồ vật nào?'), 'A')
    observed = [image for stage, _, batch in svc.client.calls if stage == 'observing' for image in batch]
    assert response.status == 'answered'
    assert observed == ids[:4] and response.examined_count == 4
    assert response.examined_scope['stopped_early']


async def test_early_stop_rereads_skipped_images_when_answer_is_not_settled(tmp_path):
    svc = service(tmp_path)
    ids = _large_corpus(svc)
    attempts = []

    async def synthesize(data, evidence):
        attempts.append([o['image_id'] for o in data['observations']])
        if len(attempts) == 1:
            return dict(status='insufficient_evidence', queries=['more'])
        return dict(status='answered', answer='Có cốc.', claims=[dict(text='Cốc', evidence_ids=attempts[-1][:1])])

    svc.client.overrides['synthesizing'] = synthesize
    response = await svc.answer(QARequest(question='Có những đồ vật nào?'), 'A')
    batches = [batch for stage, _, batch in svc.client.calls if stage == 'observing']
    assert batches[0] == ids[:4] and batches[1] == ids[4:8]  # skipped images are read next
    assert response.status == 'answered' and not response.examined_scope['stopped_early']


async def test_early_stop_never_applies_to_exhaustive_corpus_counts(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids

    async def plan(data, evidence):
        return dict(question=data['question'], question_type='multi_image', operation='count_max',
                    answer_scope='corpus', subject='person', information_needed='maximum count', queries=['people'])

    async def observe(data, evidence):
        return dict(observations=[dict(image_id=item.image_id, context_match='yes', observation='people',
                    count_visibility='complete', regions=people_boxes(1)) for item in evidence])

    svc.client.overrides.update(planning=plan, observing=observe)
    response = await svc.answer(QARequest(question='Which image has the most people?', answer_language='en'), 'A')
    assert response.examined_count == len(ids) and not response.examined_scope['stopped_early']


async def test_scene_conditions_use_the_checked_image_search(tmp_path):
    svc = service(tmp_path)
    ids = svc.search_engine.vector_index.ids
    calls = []

    async def plan(data, evidence):
        assert 'detail_queries_en' in data['instructions']  # shared KIS scene rules are in the prompt
        return dict(question=data['question'], question_type='scene_search', operation='count_visible',
                    subject='cup', information_needed='cups', queries=['cups on a kitchen table'],
                    known_conditions=['nobody is in the kitchen'],
                    conditions=[dict(kind='absent', subject='person'),
                                dict(kind='exactly', subject='cup', count=3),   # the asked count: not a filter
                                dict(kind='left_of', subject='cup')])           # malformed: dropped

    async def search_demo(query, k, details, mode, conditions=()):
        calls.append((query, mode, conditions))
        return [dict(id=ids[2], score=1)], 0, mode, 'v', 10

    async def observe(data, evidence):
        return dict(observations=[dict(image_id=item.image_id, context_match='yes', observation='table',
                    checks=[dict(condition_id=1, status='met')], count_visibility='complete',
                    regions=people_boxes(2)) for item in evidence])

    svc.client.overrides.update(planning=plan, observing=observe)
    svc.search_engine.search_demo = search_demo
    response = await svc.answer(QARequest(question='Khi không có ai trong bếp, trên bàn có mấy cái cốc?'), 'A')
    assert calls and all(mode == 'clip_region' for _, mode, _ in calls)
    assert [(c.kind, c.subject) for c in calls[0][2]] == [('absent', 'person')]
    assert [item.image_id for item in response.evidence] == [ids[2]]


def test_kis_and_qa_share_one_scene_rule_text():
    from app.search_plan import INSTRUCTIONS
    from app.understanding import CONDITION_RULES, QA_RULES, valid_conditions
    assert CONDITION_RULES in INSTRUCTIONS and CONDITION_RULES in QA_RULES
    kept = valid_conditions([{'kind': 'absent', 'subject': 'person'}, {'kind': 'near', 'subject': 'cup'},
                             {'kind': 'absent', 'subject': 'person'}, 'junk'])
    assert [(c.kind, c.subject) for c in kept] == [('absent', 'person')]

