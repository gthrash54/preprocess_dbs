"""Crosstalk labels (crosstalk.label_events) on made-up stim tables logged the way the TDT logs the lab's protocol"""
import numpy as np
import pytest

from preprocess_dbs import crosstalk
from preprocess_dbs.epoch import condition_windows
from preprocess_dbs.testing import crosstalk_stim_rows


def _label(rows, counts=True):
    return crosstalk.label_events(rows["time"], rows["voice"], rows["amplitude_ua"],
                                  rows["count"] if counts else None)


def _fits(out):
    return not out["unnamed"] and not out["miscounted"] and not out["off_sequence"]


def _drop(rows, keep):
    #the table without the rows keep is False for
    return {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in rows.items()}


@pytest.fixture(scope="module")
def protocol():
    return crosstalk_stim_rows()


def test_the_sequence_file_holds_the_63_conditions_15_times():
    assert len(crosstalk.SEQUENCE) == 945 and len(crosstalk.CONDITIONS) == 63
    assert sorted(crosstalk.SEQUENCE) == sorted(crosstalk.CONDITIONS * 15)
    #step lengths: 50 ms plus the pair gap (pp1's is 50.35 in the file), bursts 9 periods + 500 ms
    assert crosstalk.STEP_MS["single_1"] == 50 and crosstalk.STEP_MS["pp17_3"] == 54.81
    assert crosstalk.STEP_MS["pp1_1"] == 50.35 and crosstalk.STEP_MS["bursthf_3"] == 569.21


def test_the_whole_protocol_is_named_and_fits(protocol):
    out = _label(protocol)
    assert _fits(out) and out["complete"]
    assert out["steps"] == {c: 15 for c in crosstalk.CONDITIONS}
    #one event per moment: the A and B rows of a moment are merged
    assert np.allclose(out["times"], [t for _, step in protocol["steps"] for t, _ in step])
    assert out["conditions"] == [c for c, step in protocol["steps"] for _ in step]
    assert out["firing"] == [f for _, step in protocol["steps"] for _, f in step]


def test_a_block_that_stops_early_fits_but_is_not_complete(protocol):
    cut = _drop(protocol, protocol["time"] < protocol["steps"][100][1][0][0])
    out = _label(cut)
    assert _fits(out) and not out["complete"] and sum(out["steps"].values()) == 100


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
    assert out["labels"] == labels and not out["unnamed"] and not out["miscounted"]
    assert {crosstalk.condition_name(label) for label in labels} == (
        {condition} if not condition.startswith("burst") else set(labels))


def test_interleaved_burst_fires_in_turns():
    out = _label(crosstalk_stim_rows(["bursthf_3"]))
    assert out["firing"] == ["A", "B"] * 10
    #B comes the programmed delay after A, A the rest of the period after B
    assert np.allclose(np.diff(out["times"])[0::2] * 1000, 3.85)
    assert np.allclose(np.diff(out["times"])[1::2] * 1000, 7.69 - 3.85)


def test_table_order_does_not_matter():
    rows = crosstalk_stim_rows(["pp5_1", "pp5_3", "bursthf_4", "single_2"])
    order = np.argsort(rows["voice"] == b"B", kind="stable") #every A row, then every B row, as a table might list them
    assert _label(_drop(rows, order))["labels"] == _label(rows)["labels"]


def test_the_labels_window_like_stage_one():
    out = _label(crosstalk_stim_rows(["single_1", "pp17_3", "single_2"]))
    with pytest.warns(UserWarning, match="single_2"): #the last event has no next pulse
        windows = condition_windows(out["times"], out["labels"])
    #a pair's epoch runs from its first pulse to 0.2 ms before the next step: its step length, 54.81 ms
    assert windows["paired_pp17v3_1"] == pytest.approx((54.81 - 0.2) / 1000)
    assert windows["single_1"] == pytest.approx((50 - 0.1) / 1000)


def test_the_real_windows_of_the_whole_protocol(protocol):
    out = _label(protocol)
    windows = condition_windows(out["times"], out["labels"])
    #3 singles, 50 pairs (their second pulses have no window), 140 burst pulses; the block's last step is a pair
    #whose condition also runs earlier, so every label gets a window
    assert crosstalk.SEQUENCE[-1].startswith("pp")
    assert len(windows) == 3 + 50 + 140
    assert windows["bursthf_3_1"] == pytest.approx((3.85 - 0.1) / 1000)


def test_measured_gaps_off_by_a_little_still_match():
    out = _label(crosstalk_stim_rows(["pp5_1", "bursthf_1", "burstlf_4"], gap_offset_ms=-0.03))
    assert out["steps"] == {"pp5_1": 1, "bursthf_1": 1, "burstlf_4": 1} and not out["unnamed"]


def test_a_gap_off_the_table_is_left_unnamed():
    out = _label(crosstalk_stim_rows(["pp5_1", "single_1"], gap_offset_ms=0.2)) #1.16 ms: no programmed gap
    assert out["steps"] == {"single_1": 1}
    assert len(out["unnamed"]) == 1 and "not a programmed gap" in out["unnamed"][0][1]
    assert out["labels"][:2] == ["", ""]


#Codex's counterexamples (2026-12-09): each looks like a valid condition on its own; the sequence catches it

def test_a_pair_cut_after_its_first_pulse_is_off_the_sequence(protocol):
    #step 15 of the sequence is a pair whose voices take turns; without its second pulse its first looks like a single
    k = next(i for i, c in enumerate(crosstalk.SEQUENCE) if c.startswith("pp") and c.endswith("_3"))
    second = protocol["steps"][k][1][1][0]
    out = _label(_drop(protocol, protocol["time"] != second))
    assert not out["unnamed"] and not out["miscounted"]
    assert out["off_sequence"] and f"step {k + 1} is single_1" in out["off_sequence"][0][1]


def test_a_pair_stretched_past_the_step_gap_is_off_the_sequence(protocol):
    k = next(i for i, c in enumerate(crosstalk.SEQUENCE) if c == "pp23_3")
    second = protocol["steps"][k][1][1][0]
    #18 ms later: 33.4 ms after the first pulse, so the step splits in two singles with valid counts
    moved = dict(protocol, time=np.where(protocol["time"] == second, second + 0.018, protocol["time"]))
    out = _label(moved)
    assert not out["unnamed"] and not out["miscounted"] and out["off_sequence"]


def test_two_singles_close_together_are_off_the_sequence():
    #an A single then a B single 4.81 ms later reads as pp17_3, with valid counts
    rows = crosstalk_stim_rows(["single_1", "single_2"])
    rows["time"][rows["time"] > rows["time"][0]] -= (50 - 4.81) / 1000
    out = _label(rows)
    assert out["steps"] == {"pp17_3": 1} and out["off_sequence"]


def test_an_interleaved_burst_with_the_wrong_delay_is_unnamed():
    rows = crosstalk_stim_rows(["bursthf_3"])
    b = rows["voice"] == b"B"
    rows["time"][b] -= (3.85 - 1.0) / 1000 #B 1 ms after A, not 3.85
    out = _label(rows)
    assert out["steps"] == {} and "interleaved" in out["unnamed"][0][1]


def test_one_burst_interval_off_is_unnamed():
    rows = crosstalk_stim_rows(["bursthf_1"])
    times = np.unique(rows["time"])
    rows["time"][rows["time"] >= times[9]] += 0.00018 #the last interval 7.87 ms
    assert _label(rows)["steps"] == {}


def test_events_merge_on_their_first_row_not_in_a_chain():
    rows = {"time": np.array([1.0, 1.00004, 1.00008]), "voice": np.array([b"A", b"B", b"A"], dtype=object),
            "amplitude_ua": np.full(3, 3000.0), "count": np.array([1, 1, 1])}
    out = _label(rows)
    assert len(out["times"]) == 2 #0.04 ms joins the first, 0.08 ms starts its own


def test_a_moment_where_nothing_fires_is_reported():
    rows = crosstalk_stim_rows(["single_1", "single_2"])
    rows["amplitude_ua"][rows["time"] == rows["time"][0]] = 0
    out = _label(rows)
    assert out["steps"] == {"single_2": 1}
    assert {w for _, w in out["unnamed"]} == {"no voice fires at this moment",
                                              "a step with a moment where no voice fires"}


def test_a_zero_current_moment_inside_a_pair_leaves_it_unnamed():
    rows = crosstalk_stim_rows(["pp23_1"])
    mid = rows["time"][0] + 0.007
    extra = {"time": np.r_[rows["time"], mid], "voice": np.r_[rows["voice"], np.array([b"A"], dtype=object)],
             "amplitude_ua": np.r_[rows["amplitude_ua"], 0.0], "count": np.r_[rows["count"], 2]}
    out = _label(extra)
    assert out["steps"] == {} and all(label == "" for label in out["labels"])


def test_a_count_that_does_not_fit_is_reported():
    rows = crosstalk_stim_rows(["pp17_1", "pp17_3"])
    rows["count"][:] = 1
    out = _label(rows)
    assert {m[1] for m in out["miscounted"]} == {"pp17_1"}
    assert all(m[2:] == (1, 2) for m in out["miscounted"])
    assert _label(rows, counts=False)["miscounted"] == []


def test_uh3001_logging_is_caught(protocol):
    #uh3001's TDT logged an A and a B row at 3 mA at every moment, the step's count on both, and no row for the
    #second pulse of a pair of one voice. Modelled on the protocol's start
    out = []
    for condition, step in protocol["steps"][:80]:
        kind, variant = condition.split("_")[0], int(condition.split("_")[1])
        moments = step[:1] if kind.startswith("pp") and variant in (1, 2, 5) else step
        count = crosstalk.expected_count(condition)
        out += [(t, v, count) for t, _ in moments for v in ("A", "B")]
    t, v, c = zip(*out)
    rows = {"time": np.array(t), "voice": np.array([x.encode() for x in v], dtype=object),
            "amplitude_ua": np.full(len(t), 3000.0), "count": np.array(c)}
    got = _label(rows)
    assert not _fits(got)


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


def test_a_current_other_than_3_mA_is_unnamed():
    rows = crosstalk_stim_rows(["single_1", "single_2"])
    rows["amplitude_ua"][rows["amplitude_ua"] > 0] = [2000.0, 3000.0]
    out = _label(rows)
    assert not _fits(out) and any("other than 3000" in why for _, why in out["unnamed"])


def test_a_voice_logged_twice_at_one_moment_is_unnamed():
    rows = crosstalk_stim_rows(["single_1"])
    first = rows["voice"] == b"A"
    twice = {k: (np.r_[v, v[first]] if isinstance(v, np.ndarray) else v) for k, v in rows.items()}
    out = _label(twice)
    assert any("logged twice" in why for _, why in out["unnamed"])


def test_an_interleaved_burst_whose_voices_drift_is_unnamed():
    #each gap within 0.1 ms of the delay (3.85) and of period - delay (3.84), but each voice's period 7.87, not 7.69
    a = np.arange(10) * 7.87e-3
    t = np.sort(np.r_[a, a + 3.94e-3]) + 1.0
    rows = {"time": t, "voice": np.array([b"A", b"B"] * 10, dtype=object), "amplitude_ua": np.full(20, 3000.0),
            "count": np.full(20, 10)}
    assert _label(rows)["steps"] == {}
