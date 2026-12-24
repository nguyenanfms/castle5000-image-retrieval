from app.image_metadata import frame_time, normalize_metadata


def record(**changes):
    base = {'caption': 'A man wearing a headlamp cuts a pineapple.', 'people_count_estimate': 1,
            'people': [{'description': 'man in a striped sweater with a Headlamp', 'headwear': 'headlamp strap',
                        'holding': ['Knife', 'knife']}],
            'objects': [{'name': 'Pineapples', 'state': 'whole'}, {'name': 'pineapple'},
                        {'name': 'Trash Cans', 'state': 'Turned on'}, {'name': 'chopping board'}, {'name': 'glasses'}],
            'states': [{'thing': 'Pendant lamps', 'state': 'illuminated'}, {'thing': 'stove', 'state': 'pot on burner'},
                       {'thing': 'oven', 'state': 'shut'}, {'thing': 'tap', 'state': 'unclear'},
                       {'thing': 'counter', 'state': 'red tiles'}]}
    base.update(changes)
    return base


def test_one_vocabulary_for_different_wordings():
    m = normalize_metadata(record())
    assert m['caption'] == 'A man wearing a head-mounted camera cuts a pineapple.'
    person = m['people'][0]
    assert person['headwear'] == 'head-mounted camera'
    assert person['description'] == 'man in a striped sweater with a head-mounted camera'
    assert person['holding'] == ['knife']
    assert [o['name'] for o in m['objects']] == ['pineapple', 'trash bin', 'cutting board', 'glasses']
    assert m['objects'][1]['state'] == 'on'
    assert m['states'] == [{'thing': 'pendant lights', 'state': 'on'}, {'thing': 'stove', 'state': 'on'},
                           {'thing': 'oven door', 'state': 'closed'}]


def test_empty_headwear_variants_and_caps():
    for value in ('none', 'Unclear', ':unclear', ''):
        assert normalize_metadata(record(people=[{'description': 'x', 'headwear': value}]))['people'][0]['headwear'] == ''
    m = normalize_metadata(record(people=[{'description': 'x', 'headwear': 'black cap with headlamp'}]))
    assert m['people'][0]['headwear'] == 'cap and head-mounted camera'
    assert normalize_metadata(record(people=[{'description': 'x', 'headwear': 'Dark Cap'}]))['people'][0]['headwear'] == 'dark cap'


def test_normalizing_twice_changes_nothing():
    once = normalize_metadata(record())
    assert normalize_metadata(once) == once


def test_frame_time_from_file_name():
    assert frame_time('20_969.jpg') == {'hour': 20, 'second': 969, 'clock': '20:16:09'}
    assert frame_time('08_6.jpg')['clock'] == '08:00:06'
    assert frame_time('photo.jpg') is None
