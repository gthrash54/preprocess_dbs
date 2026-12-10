"""Stage 2 pulse labels (bv.label_bv) on made-up pulse times run as the lab's protocol"""
from collections import Counter

import numpy as np
import pytest

from preprocess_dbs import bv
from preprocess_dbs.testing import bv_stim_times


def _amps(made, value=3000.0):
    a = np.full(len(made["times"]), value)
    a[[i for i, x in enumerate(made["labels"]) if x == "rest"]] = 0.0
    return a


@pytest.mark.parametrize("singles", [True, False], ids=["1921-like", "2376-like"])
def test_the_protocol_is_named_pulse_for_pulse(singles):
    made = bv_stim_times(reps=3, singles=singles)
    out = bv.label_bv(made["times"], _amps(made))
    assert out["labels"] == made["labels"] and out["unnamed"] == []
    c = out["counts"][0]
    assert c["rest"] == 1 and c["single"] == (3 if singles else 0) and c["pair_cond"] == 3 * 28
    assert c["burstNoProbe"] == c["burstwProbe"] == 30 and c["probe"] == 57


def test_six_runs_in_one_file_with_no_amplitude_after_the_first():
    made = bv_stim_times(reps=2, runs=6)
    amps = _amps(made)
    amps[made["runs"] > 0] = np.nan #the stimulator file matched the first run only
    out = bv.label_bv(made["times"], amps)
    assert out["labels"] == made["labels"] and list(np.unique(out["runs"])) == list(range(6))
    assert (out["runs"] == made["runs"]).all()
    assert set(out["polarity"][made["runs"] > 0]) == {"unknown"} and "cathodic" in set(out["polarity"])


def test_the_last_probe_series_of_a_run_is_kept():
    #hers needed a 25 ms gap after probe 19, so a run ending in a probe series lost it
    made = bv_stim_times(reps=1, pair_isis=())
    out = bv.label_bv(made["times"][:-0 or None], _amps(made))
    assert out["labels"][-19:] == [f"probe_{k}" for k in range(1, 20)]


def test_a_single_after_a_single_is_kept_and_zero_is_sham():
    t = 1.0 + np.array([0, 5.0, 5.05, 5.10, 5.15])
    a = np.array([0, 3000, 3000, 0, 3000.0])
    out = bv.label_bv(t, a)
    assert out["labels"] == ["rest", "single", "single", "single_zero", "single"]


def test_timing_off_by_a_little_still_names_and_off_by_more_does_not():
    made = bv_stim_times(reps=1, pair_isis=(2.0,))
    t = made["times"].copy()
    t[1:] += np.arange(len(t) - 1) * 0.00002 #every gap 0.02 ms long
    assert bv.label_bv(t, _amps(made))["labels"] == made["labels"] #the pair's 2.02 ms gap is named 2 ms
    t = made["times"].copy()
    i = made["labels"].index("burstNoProbe_5")
    t[i + 1:] += 0.0002 #one burst gap 0.2 ms long
    out = bv.label_bv(t, _amps(made))
    assert out["unnamed"] and out["labels"][i] == ""


def test_other_amplitudes_are_reported():
    made = bv_stim_times(reps=1)
    a = _amps(made)
    a[5] = -3000.0
    assert len(bv.label_bv(made["times"], a)["other_amplitude"]) == 1


def test_windows_follow_her_rules():
    made = bv_stim_times(reps=1, pair_isis=(2.0,))
    out = bv.label_bv(made["times"], _amps(made))
    w = {(name, round(t1 * 1000, 3)) for _, name, _, t1 in bv.bv_condition_windows(out["times"], out["labels"],
                                                                                    out["runs"])}
    assert ("single", 50.0) in w and ("pair_isi2", 52.0) in w #pair: its ISI + 50 ms, named without _cond
    assert ("burstNoProbe_9", 7.7) in w and ("burstNoProbe_10", 500.0) in w and ("probe_18", 25.0) in w
    names = [name for _, name, _, _ in bv.bv_condition_windows(out["times"], out["labels"], out["runs"])]
    assert "rest" not in names and not any(n.endswith("_test") for n in names)
    assert "probe_19" not in names #the run's last pulse: no next onset in its run
    assert all(t0 == pytest.approx(-0.001) for _, _, t0, _ in bv.bv_condition_windows(out["times"], out["labels"]))


def test_runs_split_at_long_gaps_but_not_at_the_rest():
    made = bv_stim_times(reps=1, runs=3, pair_isis=(1.0,))
    assert Counter(bv.split_runs(made["times"]).tolist()) == Counter(made["runs"].tolist())


def test_isi_names():
    assert [bv.isi_name(x) for x in (0.3, 7.7, 50.0, 12.04, 5.98, 0.30000001)] == \
        ["0dot3", "7dot7", "50", "12dot04", "5dot98", "0dot3"]


def test_a_pair_gap_off_the_list_is_named_as_measured():
    made = bv_stim_times(reps=1, pair_isis=(6.5,))
    out = bv.label_bv(made["times"], _amps(made))
    assert "pair_isi6dot5_cond" in out["labels"] and out["off_list"] == [6.5]
    assert bv.label_bv(bv_stim_times(reps=1)["times"])["off_list"] == []


def test_jittered_pair_gaps_snap_to_the_nearest_protocol_isi():
    assert [bv.protocol_isi(x) for x in (11.98, 16.02, 16.1, 0.33, 6.5)] == [12.04, 16.0, 16.12, 0.3, 6.5]


def test_a_run_with_unnamed_pulses_or_an_off_list_pair_is_not_usable():
    made = bv_stim_times(reps=1, runs=3, pair_isis=(2.0,))
    assert bv.label_bv(made["times"])["usable_runs"] == [0, 1, 2]
    t = made["times"].copy()
    i = made["labels"].index("burstNoProbe_5", int(np.flatnonzero(made["runs"] == 1)[0]))
    t[i + 1:] += 0.0002
    assert bv.label_bv(t)["usable_runs"] == [0, 2]
    odd = bv_stim_times(reps=1, pair_isis=(6.5,))
    assert bv.label_bv(odd["times"])["usable_runs"] == []
