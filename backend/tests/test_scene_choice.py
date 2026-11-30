from app.qa_reasoning import ConditionCheck, Observation, rank_scene_matches


def obs(image_id, statuses):
    return Observation(image_id=image_id, context_match='yes', observation='',
                       checks=[ConditionCheck(condition_id=i + 1, status=s) for i, s in enumerate(statuses)])


def test_frame_meeting_more_conditions_wins_over_search_rank():
    a = obs('12_1.jpg', ['met', 'unclear'])
    b = obs('12_2.jpg', ['met', 'met'])
    assert rank_scene_matches([a, b], ['12_1.jpg', '12_2.jpg'])[0].image_id == '12_2.jpg'


def test_violations_rank_last_and_search_rank_breaks_ties_before_metadata():
    a = obs('12_1.jpg', ['met', 'violated'])
    b = obs('12_2.jpg', ['met', 'unclear'])
    c = obs('12_3.jpg', ['met', 'unclear'])
    order = ['12_1.jpg', '12_2.jpg', '12_3.jpg']
    ranked = rank_scene_matches([a, b, c], order, {'12_3.jpg': 1.5, '12_2.jpg': 0.2})
    assert [o.image_id for o in ranked] == ['12_2.jpg', '12_3.jpg', '12_1.jpg']


def test_metadata_orders_frames_search_did_not_rank():
    b = obs('12_2.jpg', ['met'])
    c = obs('12_3.jpg', ['met'])
    ranked = rank_scene_matches([b, c], ['12_9.jpg'], {'12_3.jpg': 1.5, '12_2.jpg': 0.2})
    assert [o.image_id for o in ranked] == ['12_3.jpg', '12_2.jpg']


def test_same_event_window():
    from app.qa_reasoning import same_event
    assert same_event('12_100.jpg', '12_107.jpg') and same_event('12_100.jpg', '12_114.jpg')
    assert not same_event('12_100.jpg', '12_121.jpg') and not same_event('12_100.jpg', '13_100.jpg')
    assert not same_event('photo.jpg', '12_100.jpg')


def test_people_subjects():
    from app.qa_reasoning import is_people_subject
    for subject in ('person', 'people in the kitchen', 'participants', 'kitchen occupants', 'người', 'woman'):
        assert is_people_subject(subject), subject
    for subject in ('chair', 'cups', '', 'mainly', 'refrigerator'):
        assert not is_people_subject(subject), subject
