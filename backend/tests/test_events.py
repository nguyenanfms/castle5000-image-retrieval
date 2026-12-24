import numpy as np

from app.events import neighbour_lists, one_per_event, smooth

IDS = ['08_100.jpg', '08_107.jpg', '08_114.jpg', '08_200.jpg', '09_100.jpg']


def test_neighbours_stay_in_hour_and_window():
    near = neighbour_lists(IDS, 14)
    assert sorted(near[0].tolist()) == [1, 2] and sorted(near[1].tolist()) == [0, 2]
    assert near[3].size == 0 and near[4].size == 0


def test_smooth_lifts_frames_next_to_a_strong_frame():
    near = neighbour_lists(IDS, 14)
    scores = np.array([0.1, 0.5, 0.1, 0.2, 0.3], dtype='float32')
    out = smooth(scores, near, 0.5)
    assert np.isclose(out[0], 0.3) and np.isclose(out[1], 0.5) and np.isclose(out[3], 0.2)


def test_one_frame_per_event():
    near = neighbour_lists(IDS, 14)
    order = [1, 0, 2, 4, 3]
    assert one_per_event(order, IDS, near, 3) == [1, 4, 3]
