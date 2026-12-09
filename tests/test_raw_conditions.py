import warnings
import mne
import numpy as np
import pytest
from preprocess_dbs.testing import make_block, artifact, erna, ERNA
from preprocess_dbs.to_mne import to_mne
from preprocess_dbs.deartifact import deartifact_segment
from preprocess_dbs.pipeline import (segment_block, drop_absent_lead, preprocess_segment, block_labels,
                                     average_conditions, pair_gaps, prepare_raw_pair, raw_conditions)

mne.set_log_level("ERROR")
FS = 48828.125
CH = "lead1_c6-lead1_c5" #ERNA weights 6/8 and 5/8, artifact scales 1.6 and 1.5: erna / 8 and 0.1 x artifact


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    #the made-up block's stim2 averaged: (segment, times, labels, averages of dbs_bipolar, truth)
    path = tmp_path_factory.mktemp("tdt") / "block.h5"
    truth = make_block(path)
    block = segment_block(path, 1)
    segment = block["segments"]["stim2"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = drop_absent_lead(to_mne(path, "ecos", segment["t1"], segment["t2"]), block["absent_channels"])
        outputs = preprocess_segment(raw, segment, block["leads"])
        times, labels = block_labels(path)
        out = average_conditions({"dbs_bipolar": outputs["dbs_bipolar"]}, segment, times, labels, "synthetic")
    return segment, times, labels, out["averages"]["dbs_bipolar"], truth


def _blend(made_up, name, response):
    #each pulse time is snapped to the sample grid on its own, so a pair's gap is 21 or 22 samples (0.45 ms is 21.97),
    #as real TDT pairs vary by a sample too. Shifting the average back by the median gap leaves each pair's second
    #pulse off by (its gap - the median): the expected waveform is the response averaged over those offsets
    segment, times, labels, averages, truth = made_up
    #only the pairs that were averaged: the segment's last 2.89 ms pair runs past the data and is dropped (9 of 10)
    rows = [i for i in segment["pulses"] if labels[i] == name][:averages[name].nave]
    offsets = np.array([times[i + 1] - times[i] for i in rows]) - pair_gaps(segment, times, labels)[name]
    t = averages["single"].times
    return t, np.mean([response(t - d) for d in offsets], axis=0)


def test_pair_gaps_are_measured_from_the_times(made_up):
    segment, times, labels, averages, truth = made_up
    gaps = pair_gaps(segment, times, labels)
    assert set(gaps) == {"paired_0.45_1", "paired_2.89_1"}
    #pulse times sit on the sample grid, so each gap is a whole number of samples within a sample of the logged one
    assert gaps["paired_0.45_1"] * FS == pytest.approx(0.45e-3 * FS, abs=1)
    assert gaps["paired_2.89_1"] * FS == pytest.approx(2.89e-3 * FS, abs=1)
    assert gaps["paired_2.89_1"] * FS == pytest.approx(round(gaps["paired_2.89_1"] * FS), abs=1e-6)


def test_pair_gaps_ignore_the_name():
    #a pair named 0.4 ms whose pulses are 0.36 ms apart gets 0.36 ms (20 samples at 50 kHz would be 18)
    labels = ["single", "paired_0.4_1", "paired_0.4_2", "single"]
    times = [0.0, 0.05, 0.05036, 0.1]
    assert pair_gaps({"pulses": np.arange(4)}, times, labels) == {"paired_0.4_1": pytest.approx(0.00036)}
    with pytest.raises(ValueError, match="isn't followed by its second pulse"):
        pair_gaps({"pulses": np.arange(2)}, times[:2], labels[:2])
    with pytest.raises(ValueError, match="another segment"):
        pair_gaps({"pulses": np.arange(2)}, times, labels)


def test_refractory_pair_leaves_the_artifact_alone(made_up):
    #paired_0.45: the second pulse adds an artifact and no ERNA, so (pair - single) shifted back by the gap is the
    #channel's artifact (0.1 x artifact on this pair) plus a constant from the two averages' baselines
    segment, times, labels, averages, truth = made_up
    gaps = pair_gaps(segment, times, labels)
    i = averages["single"].ch_names.index(CH)
    raw = prepare_raw_pair(averages["paired_0.45_1"].data, averages["single"].data, gaps["paired_0.45_1"], FS)
    t, expected = _blend(made_up, "paired_0.45_1", lambda t: 0.1 * artifact(t))
    left = raw[i] - expected[:raw.shape[1]]
    assert np.ptp(left) < 1e-3 * 0.1 * 5e-3
    assert raw.shape[1] == min(averages["single"].data.shape[1], averages["paired_0.45_1"].data.shape[1]) - \
        round(gaps["paired_0.45_1"] * FS)


def test_slow_pair_leaves_a_second_single(made_up):
    #paired_2.89: the second pulse fires its own ERNA, so the shifted difference is the second pulse's artifact and
    #ERNA (0.1 x artifact + erna / 8 on this pair), up to a constant (the baselines) and the segment detrend's tilt
    segment, times, labels, averages, truth = made_up
    gaps = pair_gaps(segment, times, labels)
    i = averages["single"].ch_names.index(CH)
    raw = prepare_raw_pair(averages["paired_2.89_1"].data, averages["single"].data, gaps["paired_2.89_1"], FS)
    t, expected = _blend(made_up, "paired_2.89_1", lambda t: 0.1 * artifact(t) + erna(t) / 8)
    assert np.ptp(raw[i] - expected[:raw.shape[1]]) < 0.01 * ERNA["amplitude_v"] / 8


def test_raw_conditions_peaks_are_deartifact_segments_peaks(made_up):
    #the same finder on the same data before anything moves: every condition's trim peaks match deartifact_segment's
    segment, times, labels, averages, truth = made_up
    conditions, peaks = raw_conditions(averages, pair_gaps(segment, times, labels), FS)
    _, deartifacted_peaks = deartifact_segment(averages, FS, blank=False, gaps=pair_gaps(segment, times, labels))
    assert set(peaks) == set(averages)
    for name in peaks:
        assert np.allclose(peaks[name], deartifacted_peaks[name]), name
    #the finder takes the artifact's first lobe, 0.9 ms after the stim; the window starts 1 sample before the stim
    assert np.median(peaks["single"]) == pytest.approx(0.0009 * FS + 1, abs=1)
    assert conditions["single"].get_channel_types() == ["dbs"] * len(conditions["single"].ch_names)


def test_raw_conditions_refuses_missing_inputs(made_up):
    segment, times, labels, averages, truth = made_up
    gaps = pair_gaps(segment, times, labels)
    no_single = {k: v for k, v in averages.items() if k != "single"}
    with pytest.raises(ValueError, match="no 'single'"):
        raw_conditions(no_single, gaps, FS)
    with pytest.raises(KeyError, match="paired_2.89_1"):
        raw_conditions(averages, {"paired_0.45_1": gaps["paired_0.45_1"]}, FS)
    with pytest.raises(ValueError, match="no conditions"):
        raw_conditions({}, gaps, FS)
    reordered = dict(averages, single=averages["single"].copy().reorder_channels(averages["single"].ch_names[::-1]))
    with pytest.raises(ValueError, match="channels differ"):
        raw_conditions(reordered, gaps, FS)
    single = averages["single"].data
    for bad in (np.nan, 0.0, -0.001, 1.0):
        with pytest.raises(ValueError, match="gap"):
            prepare_raw_pair(averages["paired_2.89_1"].data, single, bad, FS)


def test_uh3021_stim2_raw_pair_lengths(p1_stim2):
    #Sarah's not-de-artifacted pairs are as long as her de-artifacted ones: single length less the gap. Her saved
    #lengths (deartifacted group of her stim2 reference): pp1 4955, pp5 4930, pp10 4883, pp23 4226. Lengths only
    segment, outputs, times, labels = p1_stim2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        averages = average_conditions({"dbs_bipolar": outputs["dbs_bipolar"]}, segment, times, labels,
                                      "uh3021")["averages"]["dbs_bipolar"]
    conditions, peaks = raw_conditions(averages, pair_gaps(segment, times, labels), 48828.125)
    lengths = {name: conditions[name].data.shape[1] for name in
               ("paired_0.45_1", "paired_0.96_1", "paired_1.93_1", "paired_15.38_1")}
    assert lengths == {"paired_0.45_1": 4955, "paired_0.96_1": 4930, "paired_1.93_1": 4883, "paired_15.38_1": 4226}
