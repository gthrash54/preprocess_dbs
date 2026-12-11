import warnings
import mne
import numpy as np
import pytest
from preprocess_dbs import errors
from preprocess_dbs.testing import make_block, erna
from preprocess_dbs.to_mne import to_mne
from preprocess_dbs.pipeline import (segment_block, drop_absent_lead, preprocess_segment, block_labels,
                                     average_conditions)

mne.set_log_level("ERROR")


def _segment_outputs(path, name="stim2"):
    #one segment of a made-up or real block through the steps before averaging, warnings silenced
    block = segment_block(path, 1)
    segment = block["segments"][name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = drop_absent_lead(to_mne(path, "ecos", segment["t1"], segment["t2"]), block["absent_channels"])
        emg = to_mne(path, "emgg", segment["t1"], segment["t2"])
        outputs = preprocess_segment(raw, segment, block["leads"], emg=emg)
    return segment, outputs


@pytest.fixture(scope="module")
def tdt(tmp_path_factory):
    path = tmp_path_factory.mktemp("tdt") / "block.h5"
    return path, make_block(path)


@pytest.fixture(scope="module")
def stim2(tdt):
    #the made-up block's stim2, preprocessed once for every test here: (segment, outputs, times, labels)
    path, truth = tdt
    segment, outputs = _segment_outputs(path)
    return (segment, outputs) + block_labels(path)


#block_labels

def test_block_labels_are_the_made_up_protocol(tdt):
    path, truth = tdt
    times, labels = block_labels(path)
    assert np.array_equal(times, truth["times"]) and labels == truth["labels"]


def test_block_labels_refuses_markers_only_tables(tmp_path):
    #a BrainVision table has no count or period: no label, and no silent switch to label_by_timing
    path = tmp_path / "bv.h5"
    make_block(path, "brainvision", n_reps=1, n_bursts=0)
    with pytest.warns(UserWarning), pytest.raises(errors.NoPulseLabels, match=r"\[E202\].*5 pulses"):
        block_labels(path)


@pytest.mark.parametrize("profile, labeller", [("stage2", "dat_gaps"), ("cortical", "trains")])
def test_block_labels_refuses_labellers_not_written_yet(tdt, profile, labeller):
    with pytest.raises(errors.WrongProfile, match=rf"\[E105\].*{labeller}"):
        block_labels(tdt[0], profile)


#average_conditions

def test_every_output_and_condition_is_averaged_and_counted(stim2):
    #10 singles, 10 of each pair and 3 bursts in stim2. The last group of the segment is a 2.89 ms pair whose window
    #(to the next group, about 60 ms) runs past the data (last pulse + 50 ms), so 9 of its 10 are averaged, with W401
    segment, outputs, times, labels = stim2
    with pytest.warns(errors.EpochsDropped, match=r"\[W401\].*dbs_bipolar paired_2.89_1 9 of 10"):
        out = average_conditions(outputs, segment, times, labels, "synthetic")
    assert set(out["averages"]) == {"dbs_bipolar", "dbs_commonavg", "ecog_bipolar", "ecog_commonavg", "emg"}
    expected = {"single": (10, 10), "paired_0.45_1": (10, 10), "paired_2.89_1": (10, 9)}
    expected.update({f"burst_{k}": (3, 3) for k in range(1, 11)})
    for name, averages in out["averages"].items():
        assert out["counts"][name] == expected, name #the EMG at 12.2 kHz loses the same epoch
        assert set(averages) == set(expected), name


def test_single_average_holds_the_known_erna(stim2):
    #lead1_c6 - lead1_c5 carries erna / 8 plus 0.1 x the artifact. From 2.5 ms on (artifact gone) the average is
    #erna / 8 less her 2 to 4 ms baseline, to within the detrend's small tilt
    segment, outputs, times, labels = stim2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = average_conditions(outputs, segment, times, labels, "synthetic")
    single = out["averages"]["dbs_bipolar"]["single"].copy().pick(["lead1_c6-lead1_c5"])
    t = single.times
    fs = single.info["sfreq"]
    start, end = int(np.floor(0.004 * fs + 0.5)) - 1, int(np.floor(0.006 * fs + 0.5))
    expected = erna(t) / 8 - np.mean(erna(t[start:end]) / 8)
    keep = t > 0.0025
    assert np.abs(single.data[0][keep] - expected[keep]).max() < 0.01 * 100e-6 / 8


def test_blank_labels_are_counted_and_all_blank_is_an_error(stim2):
    segment, outputs, times, labels = stim2
    rows = segment["pulses"]
    some = list(labels)
    some[rows[0]] = "" #the segment's first pulse loses its label
    with pytest.warns(errors.UnlabelledPulses, match=r"\[W201\] 1 of this segment's 80"):
        out = average_conditions(outputs, segment, times, some, "synthetic")
    assert out["counts"]["dbs_bipolar"]["single"][0] == 9
    none = list(labels)
    for i in rows:
        none[i] = ""
    with pytest.raises(errors.NoPulseLabels, match=r"\[E202\]"):
        average_conditions(outputs, segment, times, none, "synthetic")


def test_doubled_period_patient_pairs_keep_the_fixed_tail(stim2):
    #uh3001: a pair's epoch ends 49.79 ms after its second pulse (conditions.doubled_pair_tail), capped 0.2 ms before
    #the next pulse. The 0.45 ms pair's next group is 60 ms on, so its epoch ends gap - 0.1 + 49.79 ms in, with the
    #shortest gap of the segment's 0.45 ms pairs (pulse times sit on the sample grid, so 21 or 22 samples)
    segment, outputs, times, labels = stim2
    only = {"dbs_bipolar": outputs["dbs_bipolar"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        doubled = average_conditions(only, segment, times, labels, "uh3001")["averages"]["dbs_bipolar"]
        plain = average_conditions(only, segment, times, labels, "uh3021")["averages"]["dbs_bipolar"]
    from preprocess_dbs.conditions import doubled_pair_tail
    rows = [i for i in segment["pulses"] if labels[i] == "paired_0.45_1"]
    gap = min(times[i + 1] - times[i] for i in rows)
    assert doubled["paired_0.45_1"].times[-1] == pytest.approx(gap - 0.0001 + doubled_pair_tail, abs=1 / 48828.125)
    assert plain["paired_0.45_1"].times[-1] > 0.06
    assert doubled["single"].times[-1] == plain["single"].times[-1] #singles are unchanged


def test_missing_outputs_are_skipped(stim2):
    segment, outputs, times, labels = stim2
    outputs = dict(outputs, ecog_bipolar=None, ecog_commonavg=None, emg=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = average_conditions(outputs, segment, times, labels, "synthetic")
    assert set(out["averages"]) == set(out["counts"]) == {"dbs_bipolar", "dbs_commonavg"}
    with pytest.raises(ValueError, match="no signal"):
        average_conditions({"dbs_bipolar": None}, segment, times, labels, "synthetic")


def test_marks_at_other_times_are_refused(stim2):
    #the same number of pulse marks, shifted 1 ms: label_pulses' count check passes, the timing check doesn't
    segment, outputs, times, labels = stim2
    raw = outputs["dbs_bipolar"].copy()
    ann = raw.annotations
    raw.set_annotations(mne.Annotations(ann.onset + 0.001, ann.duration, ann.description))
    with pytest.raises(errors.PulseLabelMismatch, match=r"\[E201\] dbs_bipolar's pulse marks"):
        average_conditions({"dbs_bipolar": raw}, segment, times, labels, "synthetic")


def test_nan_average_is_left_out_with_a_warning(stim2, monkeypatch):
    #an average that comes back NaN (no epochs, or a window too short for the baseline) is dropped and counted as 0
    import preprocess_dbs.pipeline as pipeline
    segment, outputs, times, labels = stim2
    real = pipeline.average_segment

    def with_nan_single(*args, **kwargs):
        out = real(*args, **kwargs)
        out["single"].data[:] = np.nan
        return out
    monkeypatch.setattr(pipeline, "average_segment", with_nan_single)
    with pytest.warns(errors.UnusableAverage, match=r"\[W402\].*dbs_bipolar single"):
        out = average_conditions({"dbs_bipolar": outputs["dbs_bipolar"]}, segment, times, labels, "synthetic")
    assert "single" not in out["averages"]["dbs_bipolar"]
    assert out["counts"]["dbs_bipolar"]["single"] == (10, 0)


def test_uh3021_stim2_epoch_lengths(p1_stim2):
    #the plan's proof on P1: epoch lengths in samples as Sarah's parse.m rule gives them, and her current code's
    #skipped last burst (19 of 20 burst_10). Lengths and counts only, read 2026-12-08
    segment, outputs, times, labels = p1_stim2
    with pytest.warns(errors.EpochsDropped, match=r"burst_10 19 of 20"):
        out = average_conditions({"dbs_bipolar": outputs["dbs_bipolar"]}, segment, times, labels, "uh3021")
    averages = out["averages"]["dbs_bipolar"]
    length = {condition: averages[condition].data.shape[1] for condition in averages}
    assert length["single"] == 4977
    assert length["paired_0.45_1"] == 4984 #her pp1
    assert length["burst_1"] == 469
    assert length["burst_10"] == 12305
    assert [c for c, (n, k) in out["counts"]["dbs_bipolar"].items() if n != k] == ["burst_10"]


#--- G3b: epochs overlapping a saturation stretch ---

def test_epochs_overlapping_saturation_are_counted_and_still_averaged(stim2):
    segment, outputs, times, labels = stim2
    rows = segment["pulses"]
    seg_times = np.asarray(times)[rows]
    singles = [t for t, r in zip(seg_times, rows) if labels[r] == "single"]
    #a stretch 1 ms after the 2nd single: inside that single's epoch only (singles are 100 ms apart or more)
    flagged = dict(segment, saturated=[{"stream": "ecos", "channel": "lead1_c5", "start": singles[1] + 0.001,
                                        "end": singles[1] + 0.002}])
    some = {"dbs_bipolar": outputs["dbs_bipolar"]}
    with pytest.warns(errors.SaturatedEpochs, match=r"\[W403\].*single 1 on \['lead1_c5'\]"):
        out = average_conditions(some, flagged, times, labels, "synthetic")
    assert out["saturated"] == {"single": (1, ["lead1_c5"])}
    #nothing is dropped: the same averages as without the flag
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = average_conditions(some, segment, times, labels, "synthetic")
    assert plain["saturated"] == {}
    assert out["counts"] == plain["counts"]
    assert np.array_equal(out["averages"]["dbs_bipolar"]["single"].data, plain["averages"]["dbs_bipolar"]["single"].data)


def test_a_profile_with_another_epoch_start_stops_averaging(stim2, monkeypatch):
    from preprocess_dbs.pipeline import PROFILES
    segment, outputs, times, labels = stim2
    monkeypatch.setitem(PROFILES["stage1"], "t0_ms", -1.0)
    with pytest.raises(errors.EpochStartMismatch):
        average_conditions(outputs, segment, times, labels, "synthetic")


def test_saturated_epoch_count_skips_epochs_past_the_data_and_allows_a_sample():
    from preprocess_dbs.pipeline import _saturated_epochs
    fs = 48828.125
    times = [1.0, 1.1, 1.4, 1.7, 2.0] #singles: each epoch runs -2 ms to +99.9 ms (the shortest gap less 0.1 ms)
    labels = ["single"] * 5           #the last has no next pulse, so no window
    #the data stop at 1.75 s: the 1.7 s single's epoch (to 1.7999 s) is past it and dropped by MNE
    segment = {"t1": 0.998, "t2": 1.75, "saturated": [
        {"stream": "ecos", "channel": "lead1_c5", "start": 1.76, "end": 1.77}, #only in the dropped epoch
        {"stream": "ecos", "channel": "lead1_c6", "start": 1.30, "end": 1.398 - 0.5 / fs}]} #half a sample before the 1.4 s epoch
    assert _saturated_epochs(segment, times, labels, None, fs) == {"single": (1, ["lead1_c6"])}


def test_a_profile_with_another_baseline_window_stops_averaging(stim2, monkeypatch):
    #average_condition's 4 to 6 ms is written into it: another setting would be a window the code never used
    from preprocess_dbs.pipeline import PROFILES
    segment, outputs, times, labels = stim2
    monkeypatch.setitem(PROFILES["stage1"], "average_baseline_ms", (1.0, 2.0))
    with pytest.raises(errors.WrongProfile, match=r"\[E105\].*average_baseline_ms"):
        average_conditions(outputs, segment, times, labels, "synthetic")
