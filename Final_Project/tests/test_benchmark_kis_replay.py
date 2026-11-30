import numpy as np

from scripts.benchmark_kis_replay import budget_view, replay_grids, same_hint


def test_replay_uses_only_current_and_previous_orders_at_fixed_size():
    orders = [list(range(start, start + 200)) for start in (0, 200, 400)]
    first, second, third = list(replay_grids(orders, 24))
    assert first == dict.fromkeys(("current", "pooled", "quota"), list(range(24)))
    assert second["quota"] == orders[1][:18] + orders[0][:6]
    assert third["quota"] == orders[2][:18] + orders[1][:6]
    assert second["pooled"][:4] == [200, 0, 201, 1]
    for stage, grid in enumerate((first, second, third)):
        for policy in grid.values():
            assert len(policy) == len(set(policy)) == 24
            assert max(policy) < (stage + 1) * 200


def test_same_hint_keeps_stable_ties_and_excludes_hidden_rows():
    eligible = np.array([0, 2, 3])
    scores = np.array([0.5, 1.0, 0.5, 0.5])
    pool, methods, _ = same_hint(scores, scores, np.zeros_like(scores), eligible, 0.5)
    assert pool.tolist() == [0, 2, 3]
    assert all(order.tolist() == [0, 2, 3] for order in methods.values())


def test_budget_counts_only_new_images_and_carries_unused_slots():
    seen = set()
    assert budget_view([1, 2], seen, 3) == [1, 2]
    assert budget_view([1, 2, 3, 4, 5, 6], seen, 5) == [3, 4, 5]
    assert budget_view([6], seen, 5) == []
    assert seen == {1, 2, 3, 4, 5}
