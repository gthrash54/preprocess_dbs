"""Crosstalk labels (crosstalk.label_events) on made-up stim tables logged the way the TDT logs the lab's protocol"""
import numpy as np
import pytest

from preprocess_dbs import crosstalk
from preprocess_dbs.epoch import condition_windows
from preprocess_dbs.testing import crosstalk_stim_rows


def _label(rows, counts=True):
    return crosstalk.label_events(rows["time"], rows["voice"], rows["amplitude_ua"],
                                  rows["count"] if counts else None)


def test_the_whole_protocol_is_named_once_per_condition():
    rows = crosstalk_stim_rows(repeats=2)
    out = _label(rows)
    assert len(crosstalk.CONDITIONS) == 63
    assert out["steps"] == {c: 2 for c in crosstalk.CONDITIONS}
    assert out["unnamed"] == [] and out["miscounted"] == []
    #one event per moment: the A and B rows of a moment are merged
    moments = [t for _, step in rows["steps"] for t, _ in step]
    assert np.allclose(out["times"], moments)
    #every event's condition is its step's
    truth = [c for c, step in rows["steps"] for _ in step]
    assert out["conditions"] == truth
    assert out["firing"] == [f for _, step in rows["steps"] for _, f in step]


@pytest.mark.parametrize("condition, labels", [
    ("single_1", ["single_1"]),
    ("single_5", ["single_5"]),
    ("pp17_3", ["paired_pp17v3_1", "paired_pp17v3_2"]),
    ("pp1_4", ["paired_pp1v4_1", "paired_pp1v4_2"]),
    ("pp23_5", ["paired_pp23v5_1", "paired_pp23v5_2"]),
    ("burstlf_2", [f"burstlf_2_{k}" for k in range(1, 11)]),
    ("bursthf_4", [f"bursthf_4_{k}" for k in range(1, 21)]),
])
def test_each_kind_gets_its_epoch_labels(condition, labels):
    out = _label(crosstalk_stim_rows([condition]))
    assert out["labels"] == labels
    assert {crosstalk.condition_name(label) for label in labels} == (
        {condition} if not condition.startswith("burst") else set(labels))


def test_interleaved_burst_fires_in_turns():
    out = _label(crosstalk_stim_rows(["bursthf_3"]))
    assert out["firing"] == ["A", "B"] * 10
    #B comes half a period after A
    assert np.allclose(np.diff(out["times"]) * 1000, 7.69 / 2)


def test_table_order_does_not_matter():
    rows = crosstalk_stim_rows(["pp5_1", "pp5_3", "bursthf_4", "single_2"])
    order = np.argsort(rows["voice"] == b"B", kind="stable") #every A row, then every B row, as a table might list them
    shuffled = {k: (v[order] if isinstance(v, np.ndarray) else v) for k, v in rows.items()}
    assert _label(shuffled)["labels"] == _label(rows)["labels"]


def test_the_labels_window_like_stage_one():
    rows = crosstalk_stim_rows(["single_1", "pp17_3", "single_2"])
    out = _label(rows)
    windows = condition_windows(out["times"], out["labels"])
    #a pair's epoch runs from its first pulse to 0.2 ms before the next step: 4.81 + 50 ms
    assert windows["paired_pp17v3_1"] == pytest.approx((4.81 + 50 - 0.2) / 1000)
    assert windows["single_1"] == pytest.approx((50 - 0.1) / 1000)
    assert "single_2" not in windows #the last event has no next pulse


def test_measured_gaps_off_by_a_little_still_match():
    out = _label(crosstalk_stim_rows(["pp5_1", "bursthf_1"], jitter_ms=-0.03))
    assert out["steps"] == {"pp5_1": 1, "bursthf_1": 1}


def test_a_gap_off_the_table_is_left_unnamed():
    out = _label(crosstalk_stim_rows(["pp5_1", "single_1"], jitter_ms=0.2)) #1.16 ms: no programmed gap
    assert out["steps"] == {"single_1": 1}
    assert len(out["unnamed"]) == 1 and "not a programmed gap" in out["unnamed"][0][1]
    assert out["labels"][:2] == ["", ""]


def test_a_count_that_does_not_fit_is_reported():
    #uh3001's table: the currents don't say which voice fired, so names come out with counts that don't fit them
    rows = crosstalk_stim_rows(["pp17_1", "pp17_3"])
    rows["count"][:] = 1
    out = _label(rows)
    assert {m[1] for m in out["miscounted"]} == {"pp17_1"}
    assert all(m[2:] == (1, 2) for m in out["miscounted"])
    assert _label(rows, counts=False)["miscounted"] == []


def test_a_moment_where_nothing_fires():
    rows = crosstalk_stim_rows(["single_1", "single_2"])
    rows["amplitude_ua"][rows["time"] == rows["time"][0]] = 0
    out = _label(rows)
    assert out["steps"] == {"single_2": 1}
    assert out["unnamed"][0][1] == "no voice fires" and out["labels"][0] == ""


def test_lead_firing():
    assert crosstalk.lead_firing("single_1") == {"lead1": True, "lead2": False}
    assert crosstalk.lead_firing("pp1_2") == {"lead1": False, "lead2": True}
    assert crosstalk.lead_firing("bursthf_4_7") == {"lead1": True, "lead2": True}


def test_expected_counts():
    assert [crosstalk.expected_count(c) for c in ("single_5", "pp1_3", "pp1_5", "burstlf_4")] == [1, 1, 2, 10]


def test_columns_must_line_up():
    rows = crosstalk_stim_rows(["single_1"])
    with pytest.raises(ValueError, match="one each per row"):
        crosstalk.label_events(rows["time"], rows["voice"][:1], rows["amplitude_ua"])
    with pytest.raises(ValueError, match="missing"):
        crosstalk.label_events(rows["time"] * np.nan, rows["voice"], rows["amplitude_ua"])
