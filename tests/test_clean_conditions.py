import warnings
import mne
import numpy as np
import pytest
from preprocess_dbs import errors
from preprocess_dbs.testing import make_block, erna, ERNA, ARTIFACT_V
from preprocess_dbs.to_mne import to_mne
from preprocess_dbs.pipeline import (segment_block, drop_absent_lead, preprocess_segment, block_labels,
                                     average_conditions, pair_gaps, raw_conditions, clean_conditions)

mne.set_log_level("ERROR")
FS = 48828.125
CH = "lead1_c6-lead1_c5" #ERNA weights 6/8 and 5/8: erna / 8, with 0.1 x the artifact
BRANCHES = ("deartifacted", "not_deartifacted")


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    #the made-up block's stim2 averaged: (averages of dbs_bipolar, of ecog_bipolar, gaps)
    path = tmp_path_factory.mktemp("tdt") / "block.h5"
    make_block(path)
    block = segment_block(path, 1)
    segment = block["segments"]["stim2"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = drop_absent_lead(to_mne(path, "ecos", segment["t1"], segment["t2"]), block["absent_channels"])
        outputs = preprocess_segment(raw, segment, block["leads"])
        times, labels = block_labels(path)
        out = average_conditions({k: outputs[k] for k in ("dbs_bipolar", "ecog_bipolar")}, segment, times, labels,
                                 "synthetic")
    return out["averages"]["dbs_bipolar"], out["averages"]["ecog_bipolar"], pair_gaps(segment, times, labels)


@pytest.fixture(scope="module")
def cleaned(made_up):
    averages, _, gaps = made_up
    return clean_conditions(averages, gaps, FS)


def _expected_erna(averages, cleaned, branch, condition):
    #where time 0 of the cleaned condition sits after the pulse: its rounded artifact peak, as an epoch sample.
    #Returns the times, erna / 8 on them, and the samples to compare: 1 to 20 ms (the artifact is over), less 0.2 ms
    #either side of the made-up ERNA's onset, a sharp corner the smoothing rounds off (by up to 5% of its size there)
    i = averages["single"].ch_names.index(CH)
    peak = cleaned["peaks"][branch][condition][i]
    zero = (round(round(0.002 * FS) - 1 + peak) + averages["single"].tmin * FS) / FS
    t = cleaned[branch][condition].times
    onset = ERNA["latency_ms"] / 1000 - zero
    keep = (t > 0.001) & (t < 0.020) & (np.abs(t - onset) > 0.0002)
    return t, erna(t + zero) / 8, keep


#the known answers

@pytest.mark.parametrize("branch", BRANCHES)
def test_single_is_the_known_erna(made_up, cleaned, branch):
    #the single's channel holds erna / 8 and 0.1 x the artifact. From 1 ms after the artifact peak (artifact gone)
    #the finished waveform is erna / 8, less its level (demean and median baseline), smoothed: within 1% of the size
    averages, _, _ = made_up
    t, expected, keep = _expected_erna(averages, cleaned, branch, "single")
    x = cleaned[branch]["single"].copy().pick([CH]).data[0]
    left = (x - expected)[keep]
    assert np.ptp(left) < 0.01 * ERNA["amplitude_v"] / 8
    #the first crest: sin(2 pi f t) exp(-t / tau) peaks where tan(2 pi f t) = 2 pi f tau, 0.763 ms after the latency
    crest = (np.arctan(2 * np.pi * ERNA["freq_hz"] * ERNA["tau_ms"] / 1000) / (2 * np.pi * ERNA["freq_hz"]))
    assert t[keep][np.argmax(x[keep])] == pytest.approx(t[keep][np.argmax(expected[keep])], abs=1 / FS)
    assert t[keep][np.argmax(expected[keep])] == pytest.approx(ERNA["latency_ms"] / 1000 + crest - 0.0009,
                                                               abs=1.5 / FS)


def test_refractory_pair_cleans_to_nothing_after_the_artifact(cleaned):
    #paired_0.45: (pair - single) shifted back is the second pulse's artifact alone, the template's source. The data
    #is moved onto the template by a fraction of a sample (pchip), and on an artifact this steep (0.1 ms wide) that
    #leaves a little of it: under 5% of the channel's artifact (0.1 x ARTIFACT_V here) while the artifact lasts (with
    #her blanking, the default). From 0.7 ms after time 0 (1.6 ms after the stim, the artifact over) nothing is left
    i = cleaned["deartifacted"]["single"].ch_names.index(CH)
    evoked = cleaned["deartifacted"]["paired_0.45_1"]
    x, t = evoked.data[i], evoked.times
    assert np.abs(x).max() < 0.05 * 0.1 * ARTIFACT_V
    assert np.abs(x[t > 0.0007]).max() < 0.01 * ERNA["amplitude_v"] / 8


def test_slow_pair_is_the_second_pulses_erna(made_up, cleaned):
    #paired_2.89: what's left is the second pulse's own ERNA, the same erna / 8 as the single
    averages, _, _ = made_up
    t, expected, keep = _expected_erna(averages, cleaned, "deartifacted", "paired_2.89_1")
    x = cleaned["deartifacted"]["paired_2.89_1"].copy().pick([CH]).data[0]
    assert np.ptp((x - expected)[keep]) < 0.01 * ERNA["amplitude_v"] / 8


#what comes back

def test_every_condition_both_branches_one_time_axis(made_up, cleaned):
    averages, _, _ = made_up
    assert cleaned["status"] == {"deartifacted": "ok", "not_deartifacted": "ok"}
    for branch in BRANCHES:
        assert set(cleaned[branch]) == set(averages), branch
        for condition, evoked in cleaned[branch].items():
            #time 0 is the rounded artifact peak, 98 samples in; names, pulses averaged and rows are the average's
            assert evoked.times[0] == pytest.approx(-98 / FS) and evoked.times[98] == pytest.approx(0, abs=1e-9)
            assert evoked.nave == averages[condition].nave and evoked.comment == condition
            assert evoked.ch_names == averages[condition].ch_names #all dbs rows here
            assert np.isfinite(evoked.data).all()
            assert cleaned["left_out"][branch][condition] == {}


def test_trim_peaks_are_the_singles_or_each_conditions_own(made_up, cleaned):
    #de-artifacted: every condition is trimmed on the single's peaks (one reference per channel); not de-artifacted:
    #each on its own, the peaks raw_conditions measures
    averages, _, gaps = made_up
    _, raw_peaks = raw_conditions(averages, gaps, FS)
    for condition in averages:
        assert np.array_equal(cleaned["peaks"]["deartifacted"][condition], cleaned["peaks"]["deartifacted"]["single"])
        assert np.allclose(cleaned["peaks"]["not_deartifacted"][condition], raw_peaks[condition]), condition


def test_detrend_choices_are_kept(made_up, cleaned):
    averages, ecog, gaps = made_up
    for branch in BRANCHES:
        for condition, choices in cleaned["detrend"][branch].items():
            assert len(choices) == len(averages["single"].ch_names)
            assert set(choices) <= {"none", "linear", "quadratic"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ecog_out = clean_conditions(ecog, gaps, FS)
    #ECoG isn't detrended (her code skips it)
    assert {c for choices in ecog_out["detrend"]["deartifacted"].values() for c in choices} == {"none"}


#refusals and statuses

def test_no_refractory_pair_runs_the_raw_branch_only(made_up):
    averages, _, gaps = made_up
    no_pair = {k: v for k, v in averages.items() if k != "paired_0.45_1"}
    out = clean_conditions(no_pair, gaps, FS)
    assert out["deartifacted"] is None
    assert out["status"]["deartifacted"].startswith("[E501]")
    assert out["status"]["not_deartifacted"] == "ok" and set(out["not_deartifacted"]) == set(no_pair)


@pytest.mark.parametrize("bad, reason", [(np.nan, "NaN"), (0.0, "flat")])
def test_a_bad_channel_is_a_nan_row_with_a_reason(made_up, cleaned, bad, reason):
    #one channel NaN (or flat) in the single: NaN in every condition of both branches, the rest cleaned as before
    averages, _, gaps = made_up
    spoilt = dict(averages, single=averages["single"].copy())
    bad_channel = averages["single"].ch_names[0]
    spoilt["single"].data[0] = bad
    with pytest.warns(errors.ChannelsLeftOut, match=rf"\[W501\] {bad_channel}: single .*{reason}"):
        out = clean_conditions(spoilt, gaps, FS)
    for branch in BRANCHES:
        for condition, evoked in out[branch].items():
            assert np.isnan(evoked.data[0]).all()
            assert reason in out["left_out"][branch][condition][bad_channel]
            assert out["detrend"][branch][condition][0] is None and np.isnan(out["peaks"][branch][condition][0])
            #the other channels are untouched by the bad one (each is aligned and smoothed on its own)
            assert np.allclose(evoked.data[1:], cleaned[branch][condition].data[1:], equal_nan=True), condition


def test_given_peaks_trim_their_condition(made_up, cleaned):
    #Sarah's peaks (her CSV less 1), here the measured ones a sample later: the single starts a sample later, in both
    #branches, and is a sample shorter
    averages, _, gaps = made_up
    later = cleaned["peaks"]["deartifacted"]["single"] + 1
    out = clean_conditions(averages, gaps, FS, peaks={"single": later})
    for branch in BRANCHES:
        assert np.array_equal(out["peaks"][branch]["single"], later)
        assert out[branch]["single"].data.shape[1] == cleaned[branch]["single"].data.shape[1] - 1
    with pytest.raises(ValueError, match="values for"):
        clean_conditions(averages, gaps, FS, peaks={"single": later[:-1]})
    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError, match="NaN or infinite"):
            clean_conditions(averages, gaps, FS, peaks={"single": np.where(np.arange(len(later)) == 2, bad, later)})


def test_deartifacted_trim_is_the_singles_peak_after_its_shift(made_up, monkeypatch):
    #every condition, the single too, is moved onto the template, so the shared point is the single's peak plus its
    #own shift (review 2026-12-10: it was the peak before the shift). A single shift of 1.3 samples, added here, has
    #to reach every de-artifacted condition's trim peak; the not-de-artifacted branch moves nothing and keeps its own
    import preprocess_dbs.pipeline as pipeline
    from preprocess_dbs.deartifact import deartifact_segment
    averages, _, gaps = made_up
    measured = {}

    def moved_single(*args, **kwargs):
        cleaned, peaks, shifts = deartifact_segment(*args, **kwargs)
        shifts["single"] = shifts["single"] + 1.3
        measured.update(peaks=peaks["single"], shifts=shifts["single"])
        return cleaned, peaks, shifts
    monkeypatch.setattr(pipeline, "deartifact_segment", moved_single)
    out = clean_conditions(averages, gaps, FS)
    for condition in out["deartifacted"]:
        assert np.allclose(out["peaks"]["deartifacted"][condition], measured["peaks"] + measured["shifts"])
    _, raw_peaks = raw_conditions(averages, gaps, FS)
    assert np.allclose(out["peaks"]["not_deartifacted"]["single"], raw_peaks["single"])


def test_return_shifts_is_opt_in(made_up):
    from preprocess_dbs.deartifact import deartifact_segment
    averages, _, gaps = made_up
    assert len(deartifact_segment(averages, FS, gaps=gaps)) == 2
    cleaned, peaks, shifts = deartifact_segment(averages, FS, gaps=gaps, return_shifts=True)
    assert set(shifts) == set(peaks) == set(cleaned)
    assert all(len(shifts[c]) == len(peaks[c]) for c in peaks)


def test_each_ecog_strip_is_trimmed_on_its_own(made_up):
    #hers (postprocess.m:424-465) cuts each location's channels to that location's shortest. Strip p trimmed 3
    #samples later than strip a: strip a keeps its full length, strip p is 3 samples shorter and ends in 3 NaN, and
    #each strip's rows are exactly what the strip alone gives (nothing about one strip changes the other)
    _, ecog, gaps = made_up
    names = ecog["single"].ch_names
    strip_p = np.array([name.startswith("ecog_p") for name in names])
    assert strip_p.any() and not strip_p.all()
    peaks = {condition: np.where(strip_p, 23.0, 20.0) for condition in ecog}
    both = clean_conditions(ecog, gaps, FS, peaks=peaks)
    for strip, rows in (("a", ~strip_p), ("p", strip_p)):
        alone_names = [n for n, r in zip(names, rows) if r]
        alone = clean_conditions({c: e.copy().pick(alone_names) for c, e in ecog.items()}, gaps, FS,
                                 peaks={c: v[rows] for c, v in peaks.items()})
        for branch in BRANCHES:
            for condition, evoked in both[branch].items():
                x = evoked.copy().pick(alone_names).data
                y = alone[branch][condition].data
                n = y.shape[1]
                assert np.array_equal(x[:, :n], y), (strip, branch, condition)
                assert np.isnan(x[:, n:]).all()
                assert x.shape[1] - n == (3 if strip == "p" else 0), (strip, branch, condition)


def test_a_row_aligned_to_another_feature_warns(made_up, monkeypatch):
    #W503: a condition whose aligned peak sits more than 2 samples from the single's locked onto another feature
    import preprocess_dbs.pipeline as pipeline
    from preprocess_dbs.deartifact import deartifact_segment
    averages, _, gaps = made_up

    def other_feature(*args, **kwargs):
        cleaned, peaks, shifts = deartifact_segment(*args, **kwargs)
        shifts["paired_2.89_1"] = shifts["paired_2.89_1"] + np.where(np.arange(len(shifts["single"])) == 1, 5.0, 0.0)
        return cleaned, peaks, shifts
    monkeypatch.setattr(pipeline, "deartifact_segment", other_feature)
    name = averages["single"].ch_names[1]
    with pytest.warns(errors.AlignedToOtherFeature, match=rf"\[W503\] paired_2.89_1: {name}\. Next step"):
        clean_conditions(averages, gaps, FS)


def test_a_strip_too_short_to_trim_leaves_the_other(made_up):
    #strip p's trim would start past the end of its epoch: its rows are NaN with the reason, strip a is cleaned
    _, ecog, gaps = made_up
    names = ecog["single"].ch_names
    strip_p = np.array([name.startswith("ecog_p") for name in names])
    n = ecog["single"].data.shape[1]
    peaks = {"single": np.where(strip_p, n + 10.0, 20.0)}
    with pytest.warns(errors.ChannelsLeftOut, match="ecog_p couldn't be trimmed or cropped"):
        out = clean_conditions(ecog, gaps, FS, peaks=peaks)
    for branch in BRANCHES:
        x = out[branch]["single"].data
        assert np.isnan(x[strip_p]).all() and np.isfinite(x[~strip_p]).all()
        assert all("couldn't be trimmed or cropped" in out["left_out"][branch]["single"][name]
                   for name, p in zip(names, strip_p) if p)


def test_location_names():
    from preprocess_dbs.pipeline import _location
    assert [_location(n) for n in ("lead1_c4-lead1_c3", "lead2_c567-lead2_c1", "lead1_c3-avg", "ecog_a2-ecog_a1",
                                   "ecog_p6-avg", "emg1")] == ["lead1", "lead2", "lead1", "ecog_a", "ecog_p", ""]


def test_conditions_that_cant_be_trimmed_or_aligned_are_left_out(made_up):
    averages, _, gaps = made_up
    #a peak past the epoch's end: burst_1 can't keep 2 ms before it
    far = np.full(len(averages["single"].ch_names), 1e6)
    with pytest.warns(errors.ConditionLeftOut) as caught:
        out = clean_conditions(averages, gaps, FS, peaks={"burst_1": far})
    assert {str(w.message).split(":")[0] for w in caught} == {"[W502] deartifacted burst_1",
                                                               "[W502] not_deartifacted burst_1"}
    for branch in BRANCHES:
        assert "burst_1" not in out[branch] and "burst_2" in out[branch]
    #a pair long enough as it comes, too short once shifted back by its gap (141 samples for 2.89 ms)
    cut = dict(averages, **{"paired_2.89_1": averages["paired_2.89_1"].copy().crop(tmax=400 / FS + averages[
        "paired_2.89_1"].tmin)})
    with pytest.warns(errors.ConditionLeftOut, match=r"\[W502\] fewer than 317 samples.*paired_2.89_1"):
        out = clean_conditions(cut, gaps, FS)
    for branch in BRANCHES:
        assert "paired_2.89_1" not in out[branch] and "paired_0.45_1" in out[branch]
    #an average shorter than the alignment window (97 + 220 samples)
    short = dict(averages, burst_1=averages["burst_1"].copy().crop(tmax=0.004))
    with pytest.warns(errors.ConditionLeftOut, match=r"\[W502\] fewer than 317 samples.*burst_1"):
        out = clean_conditions(short, gaps, FS)
    assert "burst_1" not in out["deartifacted"] and "burst_1" not in out["not_deartifacted"]
    with pytest.raises(ValueError, match="single-pulse average has"):
        clean_conditions(dict(averages, single=averages["single"].copy().crop(tmax=0.004)), gaps, FS)


def test_a_left_out_condition_is_listed_as_dropped(made_up, cleaned):
    #the branch stays "ok" (its other conditions are fine), but what it lost is in "dropped", with the reason
    averages, _, gaps = made_up
    assert cleaned["dropped"] == {"deartifacted": {}, "not_deartifacted": {}}
    short = dict(averages, burst_2=averages["burst_2"].copy().crop(tmax=0.004))
    with pytest.warns(errors.ConditionLeftOut):
        out = clean_conditions(short, gaps, FS)
    assert out["status"] == {"deartifacted": "ok", "not_deartifacted": "ok"}
    for branch in BRANCHES:
        assert "burst_2" not in out[branch] and "too short to align" in out["dropped"][branch]["burst_2"]
    later = cleaned["peaks"]["deartifacted"]["single"].copy()
    later[0] = averages["burst_1"].data.shape[1] + 50 #past the end of burst_1: it can't be trimmed
    with pytest.warns(errors.ConditionLeftOut):
        out = clean_conditions(averages, gaps, FS, peaks={"burst_1": later})
    assert all("outside the" in out["dropped"][branch]["burst_1"] for branch in BRANCHES)


def test_the_measured_gap_decides_the_refractory_pair(made_up):
    #the same averages with paired_0.45_1 measured at 0.52 ms (isi 0.42 ms, over her 0.4): no refractory pair, so no
    #de-artifacted branch. Its name still says 0.45
    averages, _, gaps = made_up
    out = clean_conditions(averages, dict(gaps, **{"paired_0.45_1": 0.00052}), FS)
    assert out["deartifacted"] is None and out["status"]["deartifacted"].startswith("[E501]")


def test_nothing_post_processed_is_not_ok(made_up, monkeypatch):
    #every channel refused by the per-channel steps: NaN rows, NaN peaks, and a status that says so
    import preprocess_dbs.pipeline as pipeline
    averages, _, gaps = made_up

    def refuse(*args, **kwargs):
        raise ValueError("refused for the test")
    monkeypatch.setattr(pipeline, "postprocess_channel", refuse)
    with pytest.warns(errors.ChannelsLeftOut):
        out = clean_conditions(averages, gaps, FS)
    for branch in BRANCHES:
        assert out["status"][branch] == "no condition could be post-processed"
        assert np.isnan(out[branch]["single"].data).all() and np.isnan(out["peaks"][branch]["single"]).all()
        assert set(out["left_out"][branch]["single"].values()) == {"refused for the test"}


def test_refuses_profiles_and_inputs_it_cant_run(made_up):
    averages, _, gaps = made_up
    for profile in ("stage2", "cortical"):
        with pytest.raises(errors.WrongProfile, match=r"\[E105\].*artifact"):
            clean_conditions(averages, gaps, FS, profile=profile)
    with pytest.raises(ValueError, match="needs the single-pulse average"):
        clean_conditions({k: v for k, v in averages.items() if k != "single"}, gaps, FS)
    with pytest.raises(KeyError, match="paired_2.89_1"):
        clean_conditions(averages, {"paired_0.45_1": gaps["paired_0.45_1"]}, FS)


def test_uh3021_stim2_lengths(p1_stim2):
    #lengths only. Each is the average's length less the latest channel's trim start and 20 samples. Sarah's saved
    #outputs (postprocessed groups of her stim2 reference) are 13 samples shorter on every condition here (16 on her
    #not-de-artifacted pp1): her artifact peaks sit about 12 samples later in her epochs (her rounded fs, B1), so she
    #trims 12 more off the front. Checkpoint A compares the values with her epoching replicated
    segment, outputs, times, labels = p1_stim2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        averages = average_conditions({"dbs_bipolar": outputs["dbs_bipolar"]}, segment, times, labels,
                                      "uh3021")["averages"]["dbs_bipolar"]
    out = clean_conditions(averages, pair_gaps(segment, times, labels), FS)
    assert out["status"] == {"deartifacted": "ok", "not_deartifacted": "ok"}
    length = {b: {c: e.data.shape[1] for c, e in out[b].items()} for b in BRANCHES}
    expected = {"single": 4918, "burst_1": 410, "burst_10": 12246, "burstprobes_20": 982, "paired_0.45_1": 4896,
                "paired_1.93_1": 4824, "paired_15.38_1": 4167}
    assert {c: length["deartifacted"][c] for c in expected} == expected
    assert length["not_deartifacted"]["paired_0.45_1"] == 4899


#--- G3b: the 2 ms lead-in ---

def _shifted(averages, tmin=-0.001):
    #the same averages, said to start 1 ms before the pulse: every window after averaging would land on the wrong sample
    return {name: mne.EvokedArray(e.data, e.info, tmin=tmin, nave=e.nave, comment=name) for name, e in averages.items()}


def test_an_average_starting_elsewhere_is_e401(made_up):
    averages, _, gaps = made_up
    with pytest.raises(errors.EpochStartMismatch, match=r"\[E401\] clean_conditions .*-98 samples"):
        clean_conditions(_shifted(averages), gaps, FS)
    with pytest.raises(errors.EpochStartMismatch, match="raw_conditions"):
        raw_conditions(_shifted(averages), gaps, FS)
    #an average at another sample rate than the one passed is caught too
    with pytest.raises(errors.EpochStartMismatch, match="48828.1 Hz"):
        clean_conditions(averages, gaps, 50000.0)
    #the same -98 samples, but the averages sampled at another rate than the one passed: the rate check alone catches it
    with pytest.raises(errors.EpochStartMismatch, match="48828.1 Hz"):
        clean_conditions(averages, gaps, FS + 1.0)


def test_a_profile_with_another_epoch_start_is_e401(made_up, monkeypatch):
    from preprocess_dbs.pipeline import PROFILES
    averages, _, gaps = made_up
    monkeypatch.setitem(PROFILES["stage1"], "t0_ms", -1.0)
    with pytest.raises(errors.EpochStartMismatch, match="t0_ms = -1.0"):
        clean_conditions(averages, gaps, FS)


def test_a_gap_under_one_sample_is_e503(made_up):
    averages, _, gaps = made_up
    pair = next(name for name in gaps)
    with pytest.raises(errors.BadPairGap, match=rf"\[E503\] {pair}"):
        clean_conditions(averages, {**gaps, pair: 0.0}, FS)
    with pytest.raises(errors.BadPairGap):
        raw_conditions(averages, {**gaps, pair: float("nan")}, FS)


def test_a_refractory_pair_too_short_to_align_still_counts(made_up):
    #her refractory pairs are found before anything is aligned: a second refractory pair that's too short mustn't
    #leave the other to build the template unnoticed. The not-de-artifacted branch still runs
    averages, _, gaps = made_up
    second = averages["paired_0.45_1"].copy().crop(tmax=0.004)
    with pytest.warns(errors.ConditionLeftOut):
        out = clean_conditions(dict(averages, **{"paired_0.30_1": second}), dict(gaps, **{"paired_0.30_1": 0.0003}),
                               FS)
    assert out["deartifacted"] is None
    assert "paired_0.30_1 is too short to align" in out["status"]["deartifacted"]
    assert out["status"]["not_deartifacted"] == "ok" and "single" in out["not_deartifacted"]


def test_a_condition_that_isnt_a_pair_single_burst_or_probe_is_refused(made_up):
    #a pair is subtracted and shifted, the rest aren't: an unknown name (the lab's "CHECK") can't be cleaned right
    averages, _, gaps = made_up
    with pytest.raises(ValueError, match="CHECK"):
        clean_conditions(dict(averages, CHECK=averages["burst_1"]), gaps, FS)
    #a pair's name needs a number for its gap
    with pytest.raises(ValueError, match="paired_CHECK_1"):
        clean_conditions(dict(averages, paired_CHECK_1=averages["paired_0.45_1"]), dict(gaps, paired_CHECK_1=0.00045),
                         FS)
