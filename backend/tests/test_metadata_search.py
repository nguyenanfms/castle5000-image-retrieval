import numpy as np

from app.image_metadata import ImageMetadata
from app.metadata_search import MetadataMatcher, document, tokens


class Store:
    def __init__(self, records):
        self.records = records

    def get(self, image_id):
        return self.records.get(image_id)


def meta(caption, people=(), objects=()):
    return ImageMetadata.model_validate({
        'caption': caption, 'people_count_estimate': len(people),
        'people': [{'description': d} for d in people], 'objects': [{'name': n} for n in objects]})


IDS = ['08_1.jpg', '08_2.jpg', '08_3.jpg', '08_4.jpg']
STORE = Store({
    '08_1.jpg': meta('A man cuts a pineapple.', ['man in a striped sweater'], ['pineapple', 'knife']),
    '08_2.jpg': meta('Two women wash dishes at the sink.', ['woman in a white top', 'woman in black'], ['plate']),
    '08_3.jpg': meta('An empty kitchen.'),
})


def test_tokens_meet_singular_and_plural():
    assert tokens('Knives and sweaters') == tokens('knife sweater')
    assert 'glasses' in tokens('a man wearing glasses')


def test_document_has_people_and_objects():
    text = document(STORE.get('08_1.jpg'))
    assert 'striped sweater' in text and 'pineapple' in text


def test_scores_prefer_the_matching_frame_and_skip_missing_metadata():
    matcher = MetadataMatcher(STORE, IDS)
    assert matcher.coverage == 3
    scores = matcher.scores('man in a striped sweater cutting pineapples')
    assert scores.argmax() == 0 and scores[3] == 0
    assert not matcher.scores('xylophone').any()


def test_bonus_keeps_siglip_scale_and_is_never_negative():
    matcher = MetadataMatcher(STORE, IDS)
    clip = np.array([0.10, 0.12, 0.11, 0.13], dtype='float32')
    bonus = matcher.bonus('women washing dishes', clip, 1.0)
    assert bonus.argmax() == 1 and (bonus >= 0).all()
    assert bonus.max() <= 3 * clip.std() + 1e-6
    assert not matcher.bonus('women washing dishes', clip, 0).any()


def test_entity_match_needs_the_words_on_one_person():
    store = Store({
        '08_1.jpg': meta('Two people cook.', ['man in a cream sweater with brown stripes', 'woman in black']),
        '08_2.jpg': meta('Two people cook.', ['man in a cream shirt', 'woman in a sweater with brown stripes']),
    })
    matcher = MetadataMatcher(store, ['08_1.jpg', '08_2.jpg'])
    scores = matcher.entity_scores(['man in a cream sweater with brown stripes'])
    assert scores[0] > scores[1]


def test_stated_head_counts():
    from app.metadata_search import people_count
    assert people_count('Six people in the kitchen: a woman washes up') == (6, True)
    assert people_count('A single man stands at the stove; nobody else in the kitchen') == (1, True)
    assert people_count('Five men around the island chopping food') == (5, False)
    assert people_count('A man in a blue shirt pours from a kettle') is None


def test_count_scores_prefer_the_stated_number():
    store = Store({'08_1.jpg': meta('x', ['a']), '08_2.jpg': meta('x', ['a', 'b', 'c']),
                   '08_3.jpg': meta('x', ['a', 'b', 'c', 'd', 'e', 'f'])})
    matcher = MetadataMatcher(store, ['08_1.jpg', '08_2.jpg', '08_3.jpg', '08_4.jpg'])
    assert list(matcher.count_scores(1, True)) == [2.0, 0.0, 0.0, 0.0]
    assert list(matcher.count_scores(5, False)) == [0.0, 0.0, 2.0, 0.0]


def test_people_groups_and_coverage_frames():
    from app.metadata_people import coverage_frames, max_simultaneous, people_groups

    def m(people):
        return ImageMetadata.model_validate({'caption': 'x', 'people_count_estimate': len(people),
            'people': [{'description': d, 'upper_clothing': u} for d, u in people]})
    store = Store({
        '08_1.jpg': m([('man in a red plaid shirt', 'red plaid shirt'), ('woman in white', 'white top')]),
        '08_2.jpg': m([('man in a red plaid shirt', 'red plaid shirt')]),
        '08_3.jpg': m([('person in white', 'white top'), ('man', 'blue shirt'), ('man', 'grey shirt')]),
    })
    ids = ['08_1.jpg', '08_2.jpg', '08_3.jpg']
    groups = people_groups(store, ids, min_frames=1)
    labels = {g.label for g in groups}
    assert 'man red plaid shirt' in labels and 'woman white top' in labels
    assert not any(label.startswith('person white') for label in labels)  # merged into the woman's group
    assert max_simultaneous(store, ids) == (3, '08_3.jpg')
    frames = coverage_frames(store, ids, limit=3, min_frames=1)
    assert frames[0] == '08_3.jpg' and '08_2.jpg' in frames


def test_select_people_subquery_frames_prefers_time_diverse_subquery_picks():
    from app.metadata_people import select_people_subquery_frames

    def m(people):
        return ImageMetadata.model_validate({'caption': 'x', 'people_count_estimate': len(people),
            'people': [{'description': d, 'upper_clothing': u} for d, u in people]})

    records = {}
    for sec in range(0, 200, 10):
        records[f'08_{sec}.jpg'] = m([('man in a white and brown striped sweater', 'white and brown striped sweater')])
    records['08_1000.jpg'] = m([('man in a blue shirt', 'blue shirt'), ('woman in white', 'white top'),
                                ('man in a grey shirt', 'grey shirt')])
    records['12_500.jpg'] = m([('man in a blue sports jersey and black apron', 'blue sports jersey'),
                               ('man in a white chef coat', 'white chef coat')])
    records['17_600.jpg'] = m([('woman in a black jacket', 'black jacket'),
                               ('man in a cream and brown striped sweater', 'cream and brown striped sweater')])
    records['19_700.jpg'] = m([('man in a white t-shirt and black cap', 'white t-shirt'),
                               ('woman in a white top', 'white top')])
    records['20_800.jpg'] = m([('man sitting on sofa in living room', 'beige sweater')])

    ids = list(records.keys())
    store = Store(records)
    matcher = MetadataMatcher(store, ids)
    frames, sub_plans = select_people_subquery_frames(store, ids, limit=6, matcher=matcher, vi=True)
    assert frames[0] == '08_1000.jpg'
    assert len(frames) == 6
    assert len(sub_plans) == 3
    # Should never pick two frames from the 08_0..08_190 striped-sweater burst (<120s apart)
    burst = [f for f in frames if f.startswith('08_') and int(f[3:-4]) < 200]
    assert len(burst) <= 1
    assert any(f.startswith('12_') for f in frames) and any(f.startswith('17_') for f in frames)


def test_summarize_corpus_signals_finds_uncovered_groups():
    from app.metadata_people import data_driven_people_subqueries, summarize_corpus_signals

    def m(people):
        return ImageMetadata.model_validate({'caption': 'x', 'people_count_estimate': len(people),
            'people': [{'description': d, 'upper_clothing': u, 'position': 'kitchen island'} for d, u in people]})

    store = Store({
        '08_10.jpg': m([('man in blue shirt', 'blue shirt'), ('woman in white top', 'white top')]),
        '12_10.jpg': m([('man in white chef coat', 'white chef coat')]),
        '17_10.jpg': m([('woman in black jacket', 'black jacket')]),
    })
    signals = summarize_corpus_signals(store, ['08_10.jpg', '12_10.jpg', '17_10.jpg'])
    assert signals['anchor_frame'] == '08_10.jpg'
    uncovered_labels = {g['label'] for g in signals['uncovered_groups']}
    assert 'woman black jacket' in uncovered_labels
    specs = data_driven_people_subqueries(signals, vi=True)
    assert len(specs) >= 4 and all(s.get('rationale') for s in specs)
