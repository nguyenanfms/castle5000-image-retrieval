import numpy as np

from app.people_dedupe import attribute_similarity, attributes, suspected_duplicates


def test_attributes_read_vietnamese_and_english():
    a = attributes('Nam mặc áo sơ mi xanh dương, đeo đèn gắn đầu, đeo kính')
    assert a['gender'] == 'M' and a['colours'] == {'blue'} and a['garments'] == {'shirt'}
    assert a['headcam'] and a['glasses'] and not a['cap']
    b = attributes('woman in a white top with a red plaid shirt')
    assert b['gender'] == 'F' and {'white', 'red'} <= b['colours'] and 'plaid' in b['patterns']


def test_different_genders_are_never_the_same_person():
    assert attribute_similarity(attributes('nữ mặc áo trắng'), attributes('nam mặc áo trắng')) == 0.0
    assert attribute_similarity(attributes('nam mặc áo trắng'), attributes('nam mặc áo trắng')) == 1.0


def test_pairs_skip_same_frame_and_rank_by_both_signals():
    entries = [{'label': 'P1', 'image_id': 'a.jpg', 'appearance': 'nam mặc áo sơ mi xanh dương'},
               {'label': 'P2', 'image_id': 'a.jpg', 'appearance': 'nam mặc áo sơ mi xanh dương'},
               {'label': 'P3', 'image_id': 'b.jpg', 'appearance': 'nam mặc áo sơ mi xanh dương dài tay'},
               {'label': 'P4', 'image_id': 'c.jpg', 'appearance': 'nữ mặc áo len đỏ'}]
    v = np.eye(4, dtype='float32')
    v[2] = v[0] * 0.8 + v[3] * 0.6
    pairs = suspected_duplicates(entries, [v[0], v[1], v[2], v[3]], min_score=0.3)
    assert ('P1', 'P2') not in {(p['a'], p['b']) for p in pairs}       # same frame
    assert pairs[0]['a'] == 'P1' and pairs[0]['b'] == 'P3'               # re-ID and attributes both match
    assert all('P4' not in (p['a'], p['b']) for p in pairs)              # woman vs men
