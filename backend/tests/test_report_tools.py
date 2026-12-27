"""Regression checks for the report using synthetic submissions and ranks."""
import pytest

from tools.report_kis import lost_at
from tools.report_scores import attempts
from tools.recompute_kis_metrics import scores


def test_wrong_after_success_counts_in_table_8_only():
    def submit(ms, status):
        return {"timestamp": ms, "teamName": "a", "answers": [{"status": status}]}

    run = {"started": 1000, "submissions": [
        submit(4000, "WRONG"), submit(3000, "CORRECT"), submit(2000, "WRONG")
    ]}
    assert attempts(run, "a") == ((2.0, 1), 2)
    assert attempts(run, "b") == (None, 0)


@pytest.mark.parametrize("logged,grouped,stage", [
    (50, 99, "top 50"),
    (None, None, "event grouping"),
    (None, 100, "region checks"),
    (None, 101, "initial ranking"),
])
def test_miss_stage(logged, grouped, stage):
    assert lost_at({"logged": logged, "one_per_event": grouped}) == stage


def test_metrics_for_one_target_at_rank_two():
    ids = list(range(100))
    row = {"ground_truth": [1], "before": {"top100": ids, "top10": ids[:10]}}
    assert scores(row, "before", 1) == (0, 0, 0, 0, 0, 0)
    assert scores(row, "before", 10) == pytest.approx((0.1, 1, 0.5, 0.5, 0.63093, 1))
