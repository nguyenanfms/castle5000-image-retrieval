from app.qa_reasoning import Observation, Plan, scene_evidence_settled, solid_evidence


def plan(operation='describe', scope='scene', conditions=()):
    return Plan(question='q', question_type='scene_search', subject='chair', operation=operation,
                answer_scope=scope, known_conditions=list(conditions), information_needed='x', queries=['q'])


def obs(i, match='yes', checks=(), visibility='unknown', regions=0):
    return Observation(image_id=f'{i}.jpg', context_match=match, observation='o',
                       checks=[dict(condition_id=n, status=s) for n, s in checks], count_visibility=visibility,
                       regions=[dict(box=[0.1 * k, 0.1, 0.1 * k + 0.05, 0.2], label='chair') for k in range(regions)])


def test_weak_single_match_does_not_stop_but_checked_match_does():
    p = plan(conditions=['in the evening'])
    assert not scene_evidence_settled([obs(1, checks=[(1, 'unclear')])], p)
    assert not solid_evidence(obs(1), p)  # condition never checked
    assert scene_evidence_settled([obs(1, checks=[(1, 'met')])], p)
    assert scene_evidence_settled([obs(1), obs(2)], p)  # two agreeing matches


def test_scene_count_needs_a_complete_count():
    p = plan('count_visible')
    assert not scene_evidence_settled([obs(1, visibility='partial', regions=3), obs(2, visibility='partial', regions=3)], p)
    assert scene_evidence_settled([obs(1, visibility='complete', regions=3)], p)
    assert not scene_evidence_settled([obs(1, visibility='complete', regions=3)], plan('count_visible', 'per_image'))


async def test_stable_answer_mode_stops_when_two_batches_agree(tmp_path):
    from backend.tests.test_qa_reasoning import service, _large_corpus
    from app.schemas import QARequest
    svc = service(tmp_path)
    ids = _large_corpus(svc)
    svc.settings.qa_early_stop_mode = 'stable_answer'
    keys = iter(['Two cups.', 'two cups', 'three cups'])

    async def drafting(data, evidence):
        return dict(status='answered', short_answer=next(keys))

    svc.client.overrides['drafting'] = drafting
    response = await svc.answer(QARequest(question='Có những đồ vật nào?'), 'A')
    batches = [batch for stage, _, batch in svc.client.calls if stage == 'observing']
    assert batches == [ids[:2], ids[2:4]]  # 2 images per batch, stop once both drafts agree
    assert response.status == 'answered' and response.examined_scope['stopped_early']


async def test_stable_answer_mode_keeps_reading_while_answer_changes(tmp_path):
    from backend.tests.test_qa_reasoning import service, _large_corpus
    from app.schemas import QARequest
    svc = service(tmp_path)
    ids = _large_corpus(svc)
    svc.settings.qa_early_stop_mode = 'stable_answer'
    keys = iter(['one cup', 'two cups', 'three cups', 'three cups'])

    async def drafting(data, evidence):
        return dict(status='answered', short_answer=next(keys))

    svc.client.overrides['drafting'] = drafting
    await svc.answer(QARequest(question='Có những đồ vật nào?'), 'A')
    batches = [batch for stage, _, batch in svc.client.calls if stage == 'observing']
    assert [x for b in batches for x in b][:8] == ids[:8] and len(batches) == 4
