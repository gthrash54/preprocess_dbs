import inspect
import re
import h5py
import mne
import numpy as np
import pytest
from preprocess_dbs import errors
from preprocess_dbs.deartifact import deartifact_segment
from preprocess_dbs.pipeline import (PROFILES, PROVISIONAL, BUILT_IN, REQUIRED, setting, impedance_times, block_streams,
                                     drop_absent_lead, segment_block, preprocess_segment)
from preprocess_dbs.epoch import make_epochs
from preprocess_dbs.postprocess import choose_detrend


def _three_runs(start=30.0):
    #3 runs of 5 pulses 0.05 s apart, with a 5 s pause between runs for the cable move:
    #30.00-30.20 (pulses 0-4), 35.20-35.40 (5-9), 40.40-40.60 (10-14)
    run = np.arange(5) * 0.05
    run1 = run + start
    run2 = run + (run1[-1] + 5.0)
    run3 = run + (run2[-1] + 5.0)
    return np.concatenate([run1, run2, run3])


def _fake_block(path, times=None, impedance=None, flags=True, confirmed=None,
                streams=(("ecos", "lfp"), ("emgg", "emg"), ("mic_", "audio")), counts=None):
    #a small file laid out like a clean_dbs output, holding only what segment_block reads: the stim table, the impedance
    #checks ({amplifier: times}) and each stream's type
    times = _three_runs() if times is None else np.asarray(times, dtype=float)
    confirmed = np.ones(len(times), dtype=int) if confirmed is None else np.asarray(confirmed, dtype=int)
    with h5py.File(path, "w") as f:
        s = f.create_group("stim")
        s.create_dataset("time", data=times)
        s.create_dataset("voice", data=np.array(["A"] * len(times), dtype="S1"))
        s.create_dataset("confirmed", data=confirmed)
        #TDT logs a group size per pulse (all singles here, unless counts are given)
        s.create_dataset("count", data=np.ones(len(times), dtype=int) if counts is None else np.asarray(counts, dtype=int))
        if flags:
            fl = f.create_group("flags")
            for amp, checks in (impedance or {}).items():
                fl.create_group(f"impedance_{amp}").create_dataset("time", data=np.asarray(checks, dtype=float))
        if streams is not None:
            st = f.create_group("streams")
            for name, kind in streams:
                g = st.create_group(name)
                g.attrs.update({"type": kind, "fs": 10.0, "start_time": 0.0})
                g.create_dataset("data", data=np.zeros((1, 1000), dtype=np.float32)) #100 s, for recording_span
    return path


def _two_leads(bads=()):
    #a tiny fake recording with both leads' contacts, 1 s at 1 kHz
    names = [f"lead{n}_c{k}" for n in (1, 2) for k in range(1, 9)]
    raw = mne.io.RawArray(np.zeros((16, 1000)), mne.create_info(names, 1000.0, "dbs"), verbose=False)
    raw.info["bads"] = list(bads)
    return raw


LEAD1 = [f"lead1_c{k}" for k in range(1, 9)]
LEAD2 = [f"lead2_c{k}" for k in range(1, 9)]


#PROFILES

#the settings in each profile that are neither provisional nor unset: Sarah's method as her code runs it (stage 1 and
#stage 2), or a fact of how the files are laid out (cortical). A setting added without being sorted fails below
_FIXED = {
    "stage1": {"stream_types", "pulse_rows", "labeller", "block_split", "stim_site", "lead_layout", "pairs", "t0_ms",
               "epoch_end", "average_baseline_ms", "artifact", "short_epochs", "measure_window_ms", "measure_branches",
               "row_keys", "bad_channels"},
    "stage2": {"stream_types", "pulse_rows", "labeller", "stim_site", "lead_layout", "pairs", "t0_ms", "epoch_end",
               "average_baseline_ms", "artifact", "measure_branches", "row_keys", "bad_channels", "measure_window_ms"},
    "cortical": {"stream_types", "stim_site", "bad_channels"},
    "crosstalk": {"stream_types", "pulse_rows", "labeller", "stim_site", "lead_layout", "pairs", "measure_branches",
                  "bad_channels"},
}


def test_every_profile_has_the_same_settings():
    names = set(PROFILES["stage1"])
    assert set(PROFILES) == {"stage1", "stage2", "cortical", "crosstalk"}
    for profile in PROFILES.values():
        assert set(profile) == names


def test_each_provisional_setting_names_its_question():
    #each provisional setting is marked, with the Walker question or the written rule it comes from
    assert set(PROVISIONAL) == set(PROFILES) #every profile has both
    for stage, marks in PROVISIONAL.items():
        for name, question in marks.items():
            assert name in PROFILES[stage], f"{stage}: {name} is marked provisional but isn't a setting"
            assert PROFILES[stage][name] is not REQUIRED and PROFILES[stage][name] is not None, f"{stage}: {name}"
            assert re.search(r"Q\d+|MOTIF rule|crosstalk rule", question), \
                f"{stage}: {name} doesn't say which question it answers"


def test_the_working_answers_so_far_are_all_marked():
    #the stage 1 working answers on 2026-12-03, each with its question (Q7's was set by Claude and is Garrett's to
    #confirm). Taking a mark off fails here
    marked = {name: re.search(r"Q\d+", question).group(0) for name, question in PROVISIONAL["stage1"].items()}
    assert marked == {"blank_template": "Q1", "max_peaks": "Q8", "zscore_pre_ms": "Q4", "zscore_post_ms": "Q4",
                      "zscore_baseline_condition": "Q4"}


def test_a_new_setting_has_to_be_sorted():
    #every setting is provisional, fixed (hers, or a fact of the files), None (the step doesn't happen) or REQUIRED
    for stage, profile in PROFILES.items():
        unset = {name for name, value in profile.items() if value is None or value is REQUIRED}
        assert set(profile) - set(PROVISIONAL[stage]) - unset == _FIXED[stage], stage


def test_unchosen_settings_are_the_ones_nobody_has_answered():
    #what stays REQUIRED: the cortical and crosstalk baseline questions that need a single pulse they don't have.
    #Stage 2's measures and baseline were chosen on 2026-12-15
    required = {stage: {n for n, v in profile.items() if v is REQUIRED} for stage, profile in PROFILES.items()}
    assert required["stage1"] == set()
    assert required["stage2"] == set()
    #Garrett, 2026-12-15: stage 1's measures, z from the stimulated singles' last 5 ms only
    chosen = {n: PROFILES["stage2"][n] for n in ("measure_window_ms", "zscore_pre_ms", "zscore_post_ms",
                                                 "zscore_baseline_condition", "measure_branches", "max_peaks")}
    assert chosen == {"measure_window_ms": (3.0, 20.0), "zscore_pre_ms": (), "zscore_post_ms": 5,
                      "zscore_baseline_condition": "single", "measure_branches": ("deartifacted",), "max_peaks": 8}
    assert required["cortical"] == {"short_epochs", "zscore_pre_ms", "zscore_post_ms", "zscore_baseline_condition"}
    #which single pulse (A, B or both) would give a crosstalk baseline isn't chosen
    assert required["crosstalk"] == {"zscore_pre_ms", "zscore_post_ms", "zscore_baseline_condition"}


def test_setting_returns_a_value_and_refuses_an_unchosen_one():
    assert setting("stage1", "blank_template") is True
    assert setting("stage2", "block_split") is None #no split: a value, not a refusal
    with pytest.raises(errors.SettingNotChosen, match=r"\[E104\].*crosstalk.*zscore_pre_ms"):
        setting("crosstalk", "zscore_pre_ms")
    with pytest.raises(errors.UnknownProfile, match=r"\[E103\].*stage3"):
        setting("stage3", "t0_ms")
    with pytest.raises(errors.UnknownProfile, match=r"\[E103\].*t0"):
        setting("stage1", "t0")
    assert repr(REQUIRED) == "REQUIRED"


def test_built_in_answers_name_their_question_and_are_not_settings():
    assert set(BUILT_IN) == set(PROFILES)
    for stage, answers in BUILT_IN.items():
        for name, answer in answers.items():
            assert name not in PROFILES[stage], f"{stage}: {name} is both a setting and a built-in answer"
            assert re.search(r"Q\d+|Walker notes|crosstalk rule", answer), \
                f"{stage}: {name} doesn't say which question it answers"
    #the open questions with one method in the code, as of 2026-12-03
    assert set(BUILT_IN["stage1"]) == {"detrend_rule", "rms_signal", "zscore_pooling", "peak_polarity_and_duration",
                                       "response_baselines", "eight_extrema_filter", "ring_pair", "extremum_times",
                                       "stim_lead"}


def test_time_axis_starts_at_minus_2_ms_in_stage1_and_minus_1_ms_in_stage2():
    assert PROFILES["stage1"]["t0_ms"] == -2.0
    assert PROFILES["stage2"]["t0_ms"] == -1.0


def test_both_artifact_branches_are_measured():
    assert PROFILES["stage1"]["measure_branches"] == ("deartifacted", "not_deartifacted")


def test_stage1_epoch_and_baseline_settings_match_the_functions():
    #make_epochs starts 2 ms before the pulse. average_condition subtracts the mean over the profile's window, counted
    #from the epoch start: on a ramp (value = sample number) that mean is the window's middle sample
    from preprocess_dbs.epoch import average_condition
    assert PROFILES["stage1"]["t0_ms"] / 1000 == inspect.signature(make_epochs).parameters["tmin"].default
    fs = 48828.125
    ramp = np.arange(1000, dtype=float)
    epochs = mne.EpochsArray(ramp[None, None, :], mne.create_info(["x"], fs, "dbs"), verbose=False)
    low, high = PROFILES["stage1"]["average_baseline_ms"]
    first, last = round(low / 1000 * fs) - 1, round(high / 1000 * fs) - 1 #her 1-based inclusive range, from 0 here
    expected = ramp - ramp.mean() - (np.mean(ramp[first:last + 1]) - ramp.mean())
    assert np.allclose(average_condition(epochs)[0], expected)


def test_stage1_short_epochs_are_the_ones_choose_detrend_treats_as_short():
    #scores 1.0, 0.4, 0.1: a short epoch compares none and linear only (linear halves it), any other takes quadratic
    scores = np.array([1.0, 0.4, 0.1])
    for name in [f"burst_{k}" for k in range(1, 13)] + ["single", "burstprobes_1", "paired_0.45_1"]:
        short = name in PROFILES["stage1"]["short_epochs"]
        assert choose_detrend(scores, name) == ("linear" if short else "quadratic"), name
    assert len(PROFILES["stage1"]["short_epochs"]) == 9


def test_stage1_blanking_is_the_default_of_the_function_it_feeds():
    #a profile setting and the function's own default are the same choice written twice, so they have to agree
    assert PROFILES["stage1"]["blank_template"] is inspect.signature(deartifact_segment).parameters["blank"].default


def test_stage1_measure_settings_are_the_defaults_of_the_functions_they_feed():
    erna = pytest.importorskip("analyze_dbs.erna") #analyze_dbs is a separate toolbox: skipped when it isn't installed
    profile = PROFILES["stage1"]
    default = lambda function, name: inspect.signature(function).parameters[name].default
    assert profile["t0_ms"] == default(erna.time_axis_ms, "t0_ms")
    assert profile["measure_window_ms"] == (default(erna.filtered_erna_window, "t1"),
                                            default(erna.filtered_erna_window, "t2"))
    assert profile["max_peaks"] == default(erna.erna_measures, "max_peaks")
    assert profile["zscore_pre_ms"] == default(erna.zscore_baselines, "pre")
    assert profile["zscore_post_ms"] == default(erna.zscore_baselines, "post_ms")
    assert profile["zscore_baseline_condition"] == default(erna.zscore_baselines, "baseline_condition")


#impedance_times

def test_impedance_times_from_every_amplifier_sorted_without_repeats(tmp_path):
    #each check is logged once per channel, so the same time repeats. The EMG amplifier's checks count too
    path = _fake_block(tmp_path / "b.h5", impedance={"ecos": [10.0, 2.0, 2.0, 10.0], "pz5_p2": [6.0, 12.0]})
    assert list(impedance_times(path)) == [2.0, 6.0, 10.0, 12.0]


def test_impedance_times_drops_missing_and_infinite_times(tmp_path):
    #an infinite time would put the start of rest at infinity and quietly give no rest
    path = _fake_block(tmp_path / "b.h5", impedance={"ecos": [2.0, np.nan, 10.0, np.inf]})
    assert list(impedance_times(path)) == [2.0, 10.0]


def test_no_impedance_check_gives_an_empty_array(tmp_path):
    path = _fake_block(tmp_path / "b.h5") #has /flags, but no impedance groups in it
    assert len(impedance_times(path)) == 0


def test_file_without_flags_raises_instead_of_reading_as_no_checks(tmp_path):
    path = _fake_block(tmp_path / "b.h5", flags=False)
    with pytest.raises(KeyError, match="no /flags group"):
        impedance_times(path)


def test_missing_file_says_so(tmp_path):
    #each function that opens the file names the path, instead of passing on h5py's own error
    for function in (impedance_times, block_streams):
        with pytest.raises(FileNotFoundError, match="no cleaned file"):
            function(tmp_path / "not_there.h5")
    with pytest.raises(FileNotFoundError, match="no cleaned file"):
        segment_block(tmp_path / "not_there.h5", 1)


#block_streams

def test_block_streams_keeps_lfp_and_emg_and_leaves_the_rest(tmp_path):
    path = _fake_block(tmp_path / "b.h5")
    assert block_streams(path) == {"ecos": "lfp", "emgg": "emg"} #mic_ (audio) is left out


def test_block_streams_keeps_every_lfp_stream(tmp_path):
    #the switching headstage saves the leads and the strips as separate stores
    path = _fake_block(tmp_path / "b.h5", streams=(("dbs1", "lfp"), ("dbs2", "lfp"), ("ecog", "lfp"), ("micro", "mer")))
    assert block_streams(path) == {"dbs1": "lfp", "dbs2": "lfp", "ecog": "lfp"}


def test_block_streams_reads_a_type_stored_as_bytes(tmp_path):
    #np.bytes_ makes h5py store, and hand back, bytes (b"lfp"). str(b"lfp") would be "b'lfp'" and match nothing
    path = _fake_block(tmp_path / "b.h5", streams=(("ecos", np.bytes_("lfp")), ("emgg", np.bytes_("emg"))))
    assert block_streams(path) == {"ecos": "lfp", "emgg": "emg"}


def test_block_streams_without_an_emg_stream_is_fine(tmp_path):
    path = _fake_block(tmp_path / "b.h5", streams=(("ecos", "lfp"),))
    assert block_streams(path) == {"ecos": "lfp"}


def test_block_streams_without_an_lfp_stream_raises(tmp_path):
    path = _fake_block(tmp_path / "b.h5", streams=(("emgg", "emg"), ("mic_", "audio")))
    with pytest.raises(ValueError, match="no lfp stream"):
        block_streams(path)


def test_block_streams_without_a_streams_group_raises(tmp_path):
    path = _fake_block(tmp_path / "b.h5", streams=None)
    with pytest.raises(KeyError, match="no /streams group"):
        block_streams(path)


#drop_absent_lead

def test_absent_lead_is_removed_and_the_other_lead_is_untouched():
    raw = drop_absent_lead(_two_leads(), LEAD2)
    assert raw.ch_names == LEAD1
    assert raw.get_data().shape == (8, 1000)


def test_absent_lead_takes_its_bad_marks_with_it():
    raw = drop_absent_lead(_two_leads(bads=["lead1_c5", "lead2_c3"]), LEAD2)
    assert raw.info["bads"] == ["lead1_c5"]


def test_absent_names_not_in_the_recording_are_skipped():
    #an EMG recording has no lead contacts, so there is nothing to remove. It still comes back as a copy
    emg = mne.io.RawArray(np.zeros((2, 100)), mne.create_info(["emgg_1", "emgg_2"], 1000.0, "emg"), verbose=False)
    out = drop_absent_lead(emg, LEAD2)
    assert out.ch_names == ["emgg_1", "emgg_2"]
    assert out is not emg


def test_no_absent_lead_changes_nothing():
    raw = _two_leads(bads=["lead1_c5"])
    out = drop_absent_lead(raw, [])
    assert out.ch_names == LEAD1 + LEAD2
    assert out.info["bads"] == ["lead1_c5"]
    assert out is not raw #a copy, like every other step


def test_drop_absent_lead_leaves_its_input_alone():
    raw = _two_leads()
    drop_absent_lead(raw, LEAD2)
    assert raw.ch_names == LEAD1 + LEAD2


def test_a_recording_holding_only_the_absent_lead_raises():
    #a stream with nothing but lead 2 in it shouldn't be loaded for a first-lead block
    with pytest.raises(ValueError, match="nothing to keep"):
        drop_absent_lead(_two_leads(), LEAD1 + LEAD2)


#segment_block

def test_one_lead_in_place_stimulates_lead1_and_leaves_out_lead2(tmp_path):
    block = segment_block(_fake_block(tmp_path / "b.h5"), 1)
    assert list(block) == ["streams", "dropped_streams", "leads", "stim_lead", "absent_channels", "segments", "rest",
                           "cut_rows"]
    assert block["streams"] == {"ecos": "lfp", "emgg": "emg"}
    assert block["dropped_streams"] == {"mic_": "audio"} #named, so a report can say what wasn't read
    assert block["leads"] == ["lead1"]
    assert block["stim_lead"] == 1
    assert block["absent_channels"] == LEAD2
    assert list(block["segments"]) == ["stim2", "stim3", "stim4"]
    #each window is the run's first pulse - 2 ms to its last pulse + 50 ms
    expected = {"stim2": (30.00 - 0.002, 30.20 + 0.05, [0, 1, 2, 3, 4], "lead1_c2"),
                "stim3": (35.20 - 0.002, 35.40 + 0.05, [5, 6, 7, 8, 9], "lead1_c3"),
                "stim4": (40.40 - 0.002, 40.60 + 0.05, [10, 11, 12, 13, 14], "lead1_c4")}
    for name, (t1, t2, pulses, contact) in expected.items():
        segment = block["segments"][name]
        assert list(segment) == ["name", "t1", "t2", "pulses", "stim_lead", "stim_contact", "saturated", "gaps"]
        assert segment["saturated"] == [] and segment["gaps"] == [] #no flags in this file
        assert segment["name"] == name
        assert segment["t1"] == pytest.approx(t1)
        assert segment["t2"] == pytest.approx(t2)
        assert list(segment["pulses"]) == pulses
        assert segment["stim_lead"] == 1
        assert segment["stim_contact"] == contact
    #no impedance check: rest runs from 1 s in to 0.5 s before the first pulse (30 s)
    assert block["rest"] == pytest.approx((1, 29.5))


def test_two_leads_in_place_stimulates_lead2_and_keeps_both(tmp_path):
    block = segment_block(_fake_block(tmp_path / "b.h5"), 2)
    assert block["leads"] == ["lead1", "lead2"]
    assert block["stim_lead"] == 2
    assert block["absent_channels"] == []
    assert [s["stim_contact"] for s in block["segments"].values()] == ["lead2_c2", "lead2_c3", "lead2_c4"]
    assert [s["stim_lead"] for s in block["segments"].values()] == [2, 2, 2]


#"@pytest.mark.parametrize" runs the test once for each value in the list
@pytest.mark.parametrize("bad", [0, 3, -1, 1.5, "1", "2", None, float("nan")])
def test_leads_in_place_other_than_1_or_2_raises(tmp_path, bad):
    #0 and blank are what the block table holds for blocks with no lead in. "1" is how the csv module reads the cell
    with pytest.raises(ValueError, match="It must be 1 or 2 leads"):
        segment_block(_fake_block(tmp_path / "b.h5"), bad)


def test_bad_leads_in_place_stops_before_the_file_is_read(tmp_path):
    #no file at this path: a FileNotFoundError here would mean the file was opened first
    with pytest.raises(ValueError, match="It must be 1 or 2 leads"):
        segment_block(tmp_path / "not_there.h5", 0)


def test_leads_in_place_read_by_pandas_or_numpy_works(tmp_path):
    #pandas reads the block table's column as 1.0 and 2.0 because some rows are blank. "lead1.0_c2" would be the bug
    path = _fake_block(tmp_path / "b.h5")
    as_float = segment_block(path, 1.0)
    assert as_float["stim_lead"] == 1 and isinstance(as_float["stim_lead"], int)
    assert as_float["segments"]["stim2"]["stim_contact"] == "lead1_c2"
    assert segment_block(path, np.float64(2.0))["segments"]["stim4"]["stim_contact"] == "lead2_c4"
    assert segment_block(path, np.int64(2))["leads"] == ["lead1", "lead2"]


def test_pulses_are_rows_of_the_stim_table_even_with_an_unconfirmed_pulse(tmp_path):
    #pulse 0 is unconfirmed. If it were filtered out before the split, every row number after it would be one too low
    #and stim2 would start at the second pulse (30.05 s)
    confirmed = [0] + [1] * 14
    block = segment_block(_fake_block(tmp_path / "b.h5", confirmed=confirmed), 1)
    assert list(block["segments"]["stim2"]["pulses"]) == [0, 1, 2, 3, 4]
    assert list(block["segments"]["stim3"]["pulses"]) == [5, 6, 7, 8, 9]
    assert block["segments"]["stim2"]["t1"] == pytest.approx(30.00 - 0.002)


def test_lone_first_pulse_is_in_no_segment_but_still_ends_rest(tmp_path):
    #a lone pulse at 10 s, then the 3 runs from 30 s. stim2 starts at row 1, and rest ends 0.5 s before the lone pulse
    times = np.concatenate([[10.0], _three_runs()])
    block = segment_block(_fake_block(tmp_path / "b.h5", times=times), 1)
    assert list(block["segments"]["stim2"]["pulses"]) == [1, 2, 3, 4, 5]
    assert block["segments"]["stim2"]["t1"] == pytest.approx(30.00 - 0.002)
    assert block["rest"] == pytest.approx((1, 9.5))


def test_pulse_at_time_zero_is_taken_out_before_the_split(tmp_path):
    #TDT's fake pulse at exactly 0 s, then the 3 runs from 30 s. Row numbers still count the fake pulse (row 0), so they
    #stay rows of the stim table
    times = np.concatenate([[0.0], _three_runs()])
    block = segment_block(_fake_block(tmp_path / "b.h5", times=times), 1)
    assert list(block["segments"]["stim2"]["pulses"]) == [1, 2, 3, 4, 5]
    assert list(block["segments"]["stim4"]["pulses"]) == [11, 12, 13, 14, 15]
    assert block["segments"]["stim2"]["t1"] == pytest.approx(30.00 - 0.002)
    assert block["rest"] == pytest.approx((1, 29.5))


def test_pulse_at_time_zero_does_not_use_up_the_lone_first_pulse_rule(tmp_path):
    #0 s (fake), a lone pulse at 10 s, then runs at 20, 30 and 40 s. Without taking the fake pulse out first, the pause
    #after the lone pulse would count as a cable move and the 30 and 40 s runs would both land in stim4
    times = [0.0, 10.0, 20.0, 20.1, 30.0, 30.1, 40.0, 40.1]
    block = segment_block(_fake_block(tmp_path / "b.h5", times=times), 1)
    assert [list(s["pulses"]) for s in block["segments"].values()] == [[2, 3], [4, 5], [6, 7]]


def test_her_first_cut_leaves_a_short_run_out(tmp_path):
    #a 3-pulse run at 10 s before the 3 runs from 30 s (her uh3004 and uh3014 cuts): 3 pauses, refused as it is; her
    #cut of the first 3 rows leaves 2 pauses and the rows keep their stim-table numbers
    times = np.concatenate([[10.0, 10.05, 10.1], _three_runs()])
    path = _fake_block(tmp_path / "b.h5", times=times)
    with pytest.raises(ValueError, match="found 3 cable moves"):
        segment_block(path, 1)
    block = segment_block(path, 1, cut={"end": "first", "n": 3, "of": 18})
    assert [list(s["pulses"]) for s in block["segments"].values()] == [[3, 4, 5, 6, 7], [8, 9, 10, 11, 12],
                                                                       [13, 14, 15, 16, 17]]
    assert list(block["cut_rows"]) == [0, 1, 2]
    assert block["rest"] == pytest.approx((1, 9.5)) #rest still ends before the first pulse logged


def test_her_cut_counts_rows_after_the_time_zero_pulse(tmp_path):
    #as hers (preprocess.m:216-221 before 294-304): the t = 0 pulse is out first, so "first 3" are rows 1-3
    times = np.concatenate([[0.0, 10.0, 10.05, 10.1], _three_runs()])
    block = segment_block(_fake_block(tmp_path / "b.h5", times=times), 1, cut={"end": "first", "n": 3, "of": 18})
    assert list(block["cut_rows"]) == [1, 2, 3]
    assert list(block["segments"]["stim2"]["pulses"]) == [4, 5, 6, 7, 8]


def test_her_last_cut_keeps_its_first_pulse_out_of_the_window(tmp_path):
    #2 pulses 49.99 ms after the last kept one (her uh3015 cut): stim4's window stops 0.1 ms before the first of them,
    #not 50 ms after its last pulse
    last = _three_runs()[-1]
    times = np.concatenate([_three_runs(), [last + 0.04999, last + 0.06]])
    block = segment_block(_fake_block(tmp_path / "b.h5", times=times), 1, cut={"end": "last", "n": 2, "of": 17})
    assert list(block["segments"]["stim4"]["pulses"]) == [10, 11, 12, 13, 14]
    assert list(block["cut_rows"]) == [15, 16]
    assert block["segments"]["stim4"]["t2"] == pytest.approx(last + 0.04999 - 0.00001)
    assert block["segments"]["stim3"]["t2"] == pytest.approx(_three_runs()[9] + 0.05)


def test_her_cut_for_a_table_of_another_length_is_refused(tmp_path):
    path = _fake_block(tmp_path / "b.h5", times=np.concatenate([[10.0], _three_runs()]))
    with pytest.raises(errors.HandFixNotBuilt, match="pulse table of 20 rows"):
        segment_block(path, 1, cut={"end": "first", "n": 1, "of": 20})


def test_a_time_zero_pulse_without_a_count_still_splits(tmp_path):
    #uh3001 and uh3006: TDT's t = 0 pulse has no CntA row (count -1 in the cleaned file); every other row has one
    times = np.concatenate([[0.0], _three_runs()])
    counts = [-1] + [1] * 15
    block = segment_block(_fake_block(tmp_path / "b.h5", times=times, counts=counts), 1)
    assert list(block["segments"]["stim2"]["pulses"]) == [1, 2, 3, 4, 5]
    #a -1 anywhere else is still a BrainVision-like table
    counts = [1] * 8 + [-1] + [1] * 7
    with pytest.raises(errors.WrongProfile, match="no group size"):
        segment_block(_fake_block(tmp_path / "c.h5", times=times, counts=counts), 1)


@pytest.mark.parametrize("times, counts, expected", [
    ([0.0, 10.8, 10.83], [-1, 2, 2], True),
    ([10.8, 10.83], [2, 2], True),
    ([0.0, 10.8, 10.83], [-1, -1, -1], False),
    ([10.8, 10.83], [-1, 2], False),
    ([0.0], [-1], False),
    ([], [], False),
    ([10.8, 10.83], [2], False),
])
def test_group_sizes_logged(times, counts, expected):
    from preprocess_dbs.pipeline import group_sizes_logged
    assert group_sizes_logged(times, counts) is expected


def test_rest_starts_9_s_after_the_last_check_on_any_amplifier(tmp_path):
    #last check at 12 s, on the EMG amplifier: rest starts at 21 s and ends 0.5 s before the first pulse (30 s)
    path = _fake_block(tmp_path / "b.h5", impedance={"ecos": [2.0, 10.0], "pz5_p2": [6.0, 12.0]})
    assert segment_block(path, 1)["rest"] == pytest.approx((21.0, 29.5))


def test_check_too_close_to_the_first_pulse_gives_no_rest(tmp_path):
    #check at 20 s: rest could start at 29 s, but the first pulse (30 s) has to come more than 3 s after that
    path = _fake_block(tmp_path / "b.h5", impedance={"ecos": [20.0]})
    assert segment_block(path, 1)["rest"] is None


def test_block_without_two_cable_moves_raises(tmp_path):
    #one run only: no pause over 3 s, so the pulses can't be told apart by contact (split_by_stim_contact's error)
    path = _fake_block(tmp_path / "b.h5", times=30.0 + np.arange(5) * 0.05)
    with pytest.raises(ValueError, match="cable moves"):
        segment_block(path, 1)


@pytest.mark.parametrize("profile", ["stage2", "cortical"])
def test_segment_block_refuses_a_profile_without_cable_moves(tmp_path, profile):
    #the map's worst silent failure: a cortical-stimulation file came back as stim2, stim3, stim4. Refused before the
    #file is read (the path doesn't exist)
    with pytest.raises(errors.WrongProfile, match=rf"\[E105\].*{profile}.*block_split is None"):
        segment_block(tmp_path / "not_there.h5", 1, profile=profile)


def test_segment_block_reads_pulse_rows_from_the_profile(tmp_path, monkeypatch):
    #"audited" (the cortical path's audit only), "confirmed" can't number the stim table's rows: both stop with a code
    path = _fake_block(tmp_path / "b.h5")
    monkeypatch.setitem(PROFILES["stage1"], "pulse_rows", "audited")
    with pytest.raises(errors.SettingNotChosen, match=r"\[E104\].*audit"):
        segment_block(path, 1)
    monkeypatch.setitem(PROFILES["stage1"], "pulse_rows", "confirmed")
    with pytest.raises(errors.WrongProfile, match=r"\[E105\].*confirmed pulses only"):
        segment_block(path, 1)


def test_segment_block_refuses_a_misspelled_pulse_rows(tmp_path, monkeypatch):
    monkeypatch.setitem(PROFILES["stage1"], "pulse_rows", "everything")
    with pytest.raises(errors.UnknownProfile, match=r"\[E103\].*everything"):
        segment_block(_fake_block(tmp_path / "b.h5"), 1)


def test_segment_block_refuses_a_brainvision_file_under_stage1(tmp_path):
    #the default profile on a markers-only table (count -1): refused, even with two pauses over 3 s in it. Built from a
    #TDT-shaped table so the pauses are there, then the counts set to -1 as clean_dbs writes them for BrainVision
    path = _fake_block(tmp_path / "b.h5")
    with h5py.File(path, "r+") as f:
        f["stim"]["count"][...] = -1
    with pytest.raises(errors.WrongProfile, match=r"\[E105\].*no group size \(count\) on 15 of its 15 rows"):
        segment_block(path, 1)


def test_segment_block_refuses_an_unknown_profile(tmp_path):
    with pytest.raises(errors.UnknownProfile, match=r"\[E103\]"):
        segment_block(tmp_path / "not_there.h5", 1, profile="motif")


def test_block_with_no_pulses_raises(tmp_path):
    path = _fake_block(tmp_path / "b.h5", times=[])
    with pytest.raises(ValueError, match=r"0 pulse\(s\): too few to split"):
        segment_block(path, 1)


def test_block_without_an_lfp_stream_raises(tmp_path):
    path = _fake_block(tmp_path / "b.h5", streams=(("emgg", "emg"),))
    with pytest.raises(ValueError, match="no lfp stream"):
        segment_block(path, 1)


def test_uh3021_increment1_depth1_gives_3_segments_with_the_right_stim_contacts(p1_h5):
    #the plan's test line. Expected values read straight from the file's stim table with h5py (2026-12-03): 3060 pulses,
    #pauses over 3 s after rows 1019 (21.2 s) and 2039 (14.1 s), first pulse at 68.32551936 s. Impedance checks at 2 and
    #10 s (ECoG and DBS amplifier) and 6 and 12 s (EMG amplifier), so rest starts at 12 + 9 = 21 s. The contact names
    #assume the cable went to 2, 3, then 4, which is what the block table lists for this block
    block = segment_block(p1_h5, 1)
    assert block["streams"] == {"ecos": "lfp", "emgg": "emg"}
    assert block["stim_lead"] == 1
    assert block["absent_channels"] == LEAD2
    assert [s["stim_contact"] for s in block["segments"].values()] == ["lead1_c2", "lead1_c3", "lead1_c4"]
    expected = {"stim2": (68.32351936, 103.89908288, 0, 1019),
                "stim3": (125.02741696, 160.60298048, 1020, 2039),
                "stim4": (174.69305536, 210.26861888, 2040, 3059)}
    for name, (t1, t2, first, last) in expected.items():
        segment = block["segments"][name]
        assert segment["t1"] == pytest.approx(t1, abs=1e-9)
        assert segment["t2"] == pytest.approx(t2, abs=1e-9)
        assert np.array_equal(segment["pulses"], np.arange(first, last + 1)) #every row from first to last, in order
    assert block["rest"] == pytest.approx((21.0, 67.82551936), abs=1e-9)


#preprocess_segment. Every channel of the made-up segment is a multiple of shape = 1 + 2t + q, where q = tc^2 - mean(tc^2)
#and tc is the time measured from the middle of the segment. On samples spread evenly around the middle, tc^2 is even and
#tc odd, so q has no straight-line part at all, and the linear detrend removes 1 + 2t exactly and leaves q. So any
#difference or average whose contact weights add up to w comes out as exactly w * q
FS = 1000.0
N = 1001 #an odd count, so the samples sit evenly around the middle one
T = np.arange(N) / FS
TC = T - T.mean()
Q = TC**2 - np.mean(TC**2)
SHAPE = 1 + 2 * T + Q


def _segment_raw(leads=("lead1",), bads=("ecog_a4",), noisy=None, ecog=True):
    #lead1_c<k> = k * shape, lead2_c<k> = (k + 10) * shape, ecog_a<k> = k * shape, ecog_p<k> = (k + 6) * shape, and a
    #stim mark at 0.1 s. noisy: one channel replaced by large random noise, a contact that must not reach any output
    names, types, rows = [], [], []
    for n, lead in enumerate(leads):
        for k in range(1, 9):
            names.append(f"{lead}_c{k}")
            types.append("dbs")
            rows.append((k + 10 * n) * SHAPE)
    if ecog:
        for strip, offset in (("a", 0), ("p", 6)):
            for k in range(1, 7):
                names.append(f"ecog_{strip}{k}")
                types.append("ecog")
                rows.append((k + offset) * SHAPE)
    data = np.array(rows)
    if noisy is not None:
        data[names.index(noisy)] = 1e3 * np.random.default_rng(0).standard_normal(N)
    raw = mne.io.RawArray(data, mne.create_info(names, FS, types), verbose=False)
    raw.info["bads"] = list(bads)
    raw.set_annotations(mne.Annotations([0.1], [0.0], ["stim"]))
    return raw


def _emg_raw(fs=FS, n=N, bads=("emgg_3",)):
    t = np.arange(n) / fs
    tc = t - t.mean()
    shape = 1 + 2 * t + tc**2 - np.mean(tc**2)
    names = ["emgg_1", "emgg_2", "emgg_3"]
    raw = mne.io.RawArray(np.array([k * shape for k in (1, 2, 3)]), mne.create_info(names, fs, "emg"), verbose=False)
    raw.info["bads"] = list(bads)
    return raw


def _weights(out):
    #each channel's weight w, read back from the data, which should be exactly w * q
    data = out.get_data()
    w = data @ Q / (Q @ Q)
    assert np.allclose(data, np.outer(w, Q), atol=1e-9) #nothing left but q
    return dict(zip(out.ch_names, w))


STIM2 = {"name": "stim2", "stim_lead": 1}


def test_preprocess_segment_stim2_gives_the_hand_worked_pairs():
    #c2 is the stim contact, so the 4 pairs that use c2 and the 3 that use the c234 ring drop, leaving 14 of the 21.
    #weight of A - B is A - B, and the c567 ring is 6 * shape
    out = preprocess_segment(_segment_raw(noisy="lead1_c2"), STIM2, ["lead1"])
    expected = {"lead1_c4-lead1_c3": 1, "lead1_c6-lead1_c5": 1, "lead1_c7-lead1_c6": 1, "lead1_c5-lead1_c7": -2,
                "lead1_c6-lead1_c3": 3, "lead1_c7-lead1_c4": 3, "lead1_c8-lead1_c567": 2, "lead1_c567-lead1_c1": 5,
                "lead1_c3-lead1_c1": 2, "lead1_c4-lead1_c1": 3, "lead1_c5-lead1_c1": 4, "lead1_c6-lead1_c1": 5,
                "lead1_c7-lead1_c1": 6, "lead1_c8-lead1_c1": 7}
    got = _weights(out["dbs_bipolar"])
    assert got.keys() == expected.keys()
    for name, w in expected.items():
        assert got[name] == pytest.approx(w)


def test_preprocess_segment_keeps_the_stim_contact_out_of_the_common_average():
    #c2 holds noise 1000 times the signal. Usable contacts 1, 3-8 average to 34/7, so c<k>-avg = (k - 34/7) * q.
    #Had c2 gone into the average, every channel would carry its noise and _weights would fail
    out = preprocess_segment(_segment_raw(noisy="lead1_c2"), STIM2, ["lead1"])
    got = _weights(out["dbs_commonavg"])
    assert list(got) == [f"lead1_c{k}-avg" for k in (1, 3, 4, 5, 6, 7, 8)]
    for k in (1, 3, 4, 5, 6, 7, 8):
        assert got[f"lead1_c{k}-avg"] == pytest.approx(k - 34 / 7)


def test_preprocess_segment_ecog_outputs_skip_the_bad_contact():
    #ecog_a4 is do-not-use (as in uh3021): a4-a3 and a5-a4 drop, every other neighbour pair has weight 1. Strip a
    #averages 1, 2, 3, 5, 6 (17/5), strip p averages 7 to 12 (9.5), each strip on its own
    with pytest.warns(UserWarning, match="ecog_a4"):
        out = preprocess_segment(_segment_raw(), STIM2, ["lead1"])
    bipolar = _weights(out["ecog_bipolar"])
    pairs = [("a", 2, 1), ("a", 3, 2), ("a", 6, 5)] + [("p", k + 1, k) for k in range(1, 6)]
    assert sorted(bipolar) == sorted(f"ecog_{s}{a}-ecog_{s}{b}" for s, a, b in pairs)
    assert all(w == pytest.approx(1) for w in bipolar.values())
    average = _weights(out["ecog_commonavg"])
    expected = {f"ecog_a{k}-avg": k - 17 / 5 for k in (1, 2, 3, 5, 6)}
    expected.update({f"ecog_p{k}-avg": k + 6 - 9.5 for k in range(1, 7)})
    assert average.keys() == expected.keys()
    for name, w in expected.items():
        assert average[name] == pytest.approx(w)


def test_preprocess_segment_rest_keeps_every_contact():
    #segment=None is the rest window: no stim contact, so all 21 pairs (c234 ring = 3 * shape) and all 8 averages (4.5)
    out = preprocess_segment(_segment_raw(), None, ["lead1"])
    bipolar = _weights(out["dbs_bipolar"])
    assert len(bipolar) == 21
    assert bipolar["lead1_c234-lead1_c1"] == pytest.approx(2)
    assert bipolar["lead1_c567-lead1_c234"] == pytest.approx(3)
    assert bipolar["lead1_c3-lead1_c2"] == pytest.approx(1)
    average = _weights(out["dbs_commonavg"])
    assert list(average) == [f"lead1_c{k}-avg" for k in range(1, 9)]
    assert average["lead1_c1-avg"] == pytest.approx(1 - 4.5)


def test_preprocess_segment_second_lead_stimulated():
    #two leads in, stim3 on lead 2: lead 1 keeps all 21 pairs and 8 averages, lead 2 loses the 7 pairs with c3 or c234.
    #lead2_c<k> = (k + 10) * shape, usable lead 2 contacts 11, 12, 14-18 average to 103/7. Lead 1 comes first
    out = preprocess_segment(_segment_raw(leads=("lead1", "lead2"), noisy="lead2_c3"), {"name": "stim3", "stim_lead": 2},
                             ["lead1", "lead2"])
    bipolar = _weights(out["dbs_bipolar"])
    assert sum(n.startswith("lead1") for n in bipolar) == 21
    assert sum(n.startswith("lead2") for n in bipolar) == 14
    assert not any("lead2_c3" in n or "lead2_c234" in n for n in bipolar)
    average = _weights(out["dbs_commonavg"])
    assert list(average) == ([f"lead1_c{k}-avg" for k in range(1, 9)]
                             + [f"lead2_c{k}-avg" for k in (1, 2, 4, 5, 6, 7, 8)])
    assert average["lead2_c1-avg"] == pytest.approx(11 - 103 / 7)
    assert average["lead1_c1-avg"] == pytest.approx(1 - 4.5)


def test_preprocess_segment_keeps_stim_marks_and_leaves_the_input_alone():
    raw = _segment_raw()
    out = preprocess_segment(raw, STIM2, ["lead1"])
    assert raw.info["bads"] == ["ecog_a4"] #the stim contact was marked bad on a copy
    assert raw.ch_names == _segment_raw().ch_names #no ring added to the caller's Raw
    for key in ("dbs_bipolar", "dbs_commonavg", "ecog_bipolar", "ecog_commonavg"):
        assert list(out[key].annotations.description) == ["stim"]
        assert out[key].annotations.onset[0] == pytest.approx(0.1)


def test_preprocess_segment_emg_drops_bad_channels_and_detrends():
    #at 1 kHz nothing is resampled. emgg_3 is do-not-use and goes, as in hers (preprocess.m:181). emgg_k = k * shape
    out = preprocess_segment(_segment_raw(), STIM2, ["lead1"], emg=_emg_raw())
    assert out["emg"].info["sfreq"] == FS
    got = _weights(out["emg"])
    assert list(got) == ["emgg_1", "emgg_2"]
    assert got["emgg_1"] == pytest.approx(1)
    assert got["emgg_2"] == pytest.approx(2)
    assert preprocess_segment(_segment_raw(), STIM2, ["lead1"])["emg"] is None #no EMG given, none returned


def test_preprocess_segment_emg_resampled_then_detrended():
    #TDT EMG at 24414.0625 Hz goes to 12.5 kHz first, then the detrend: the result has no straight-line part left
    fs = 50e6 / 2048
    out = preprocess_segment(_segment_raw(), STIM2, ["lead1"], emg=_emg_raw(fs=fs, n=int(fs)))["emg"]
    assert out.info["sfreq"] == 12500
    data = out.get_data()
    t = out.times
    line = np.vstack([np.ones_like(t), t]).T
    coefficients, *_ = np.linalg.lstsq(line, data.T, rcond=None)
    assert np.allclose(coefficients, 0, atol=1e-9)


def test_preprocess_segment_all_emg_bad_gives_no_emg():
    with pytest.warns(errors.NoUsableEmg, match="no usable EMG"):
        out = preprocess_segment(_segment_raw(), STIM2, ["lead1"], emg=_emg_raw(bads=("emgg_1", "emgg_2", "emgg_3")))
    assert out["emg"] is None


def test_preprocess_segment_without_usable_ecog_keeps_the_dbs_outputs():
    #every ECoG contact do-not-use (strip not placed): ECoG outputs are None with a warning, DBS outputs still come back
    bads = [f"ecog_{s}{k}" for s in "ap" for k in range(1, 7)]
    with pytest.warns(errors.NoUsableEcog, match="no ECoG bipolar"):
        out = preprocess_segment(_segment_raw(bads=bads), STIM2, ["lead1"])
    assert out["ecog_bipolar"] is None
    assert out["ecog_commonavg"] is None
    assert len(out["dbs_bipolar"].ch_names) == 14
    #a rig with no ECoG at all is the same
    with pytest.warns(errors.NoUsableEcog, match="no ECoG common average"):
        out = preprocess_segment(_segment_raw(ecog=False, bads=()), STIM2, ["lead1"])
    assert out["ecog_bipolar"] is None and out["ecog_commonavg"] is None


def test_preprocess_segment_refuses_a_missing_stim_contact_and_a_lead_without_contacts():
    raw = _segment_raw()
    with pytest.raises(ValueError, match="no channel lead2_c2"):
        preprocess_segment(raw, {"name": "stim2", "stim_lead": 2}, ["lead1"])
    #all of lead 1 but c1 and c2 do-not-use: with c2 stimulated only c1 is left, so no pair and no average can be made
    bads = [f"lead1_c{k}" for k in range(3, 9)]
    with pytest.raises(ValueError, match="no usable pairs"):
        preprocess_segment(_segment_raw(bads=bads), STIM2, ["lead1"])


def test_uh3021_stim2_preprocess_segment(p1_h5):
    #the first second of stim2 of the real block. Bads from the lab's sheet: ecog_a4 and emgg_3 (test_to_mne)
    from preprocess_dbs.to_mne import to_mne
    block = segment_block(p1_h5, 1)
    segment = block["segments"]["stim2"]
    t1 = segment["t1"]
    raw = drop_absent_lead(to_mne(p1_h5, "ecos", t1, t1 + 1), block["absent_channels"])
    emg = to_mne(p1_h5, "emgg", t1, t1 + 1)
    out = preprocess_segment(raw, segment, block["leads"], emg=emg)
    assert len(out["dbs_bipolar"].ch_names) == 14
    assert out["dbs_commonavg"].ch_names == [f"lead1_c{k}-avg" for k in (1, 3, 4, 5, 6, 7, 8)]
    assert len(out["ecog_bipolar"].ch_names) == 8 #3 on strip a (a4 bad), 5 on strip p
    assert len(out["ecog_commonavg"].ch_names) == 11
    assert out["emg"].ch_names == ["emgg_1", "emgg_2", "emgg_4"]
    assert out["emg"].info["sfreq"] == 12207.03125 #recorded below 15 kHz, so not resampled (hers neither)
    assert all(not name.startswith("lead2") for key in ("dbs_bipolar", "dbs_commonavg") for name in out[key].ch_names)


def test_preprocess_segment_refuses_a_lead_left_out_of_leads():
    #lead 2's contacts are in raw but not in leads: they would come out as single, unreferenced channels
    raw = _segment_raw(leads=("lead1", "lead2"))
    with pytest.raises(errors.LeadNotInLeads, match="lead2"):
        preprocess_segment(raw, STIM2, ["lead1"])


def test_preprocess_segment_refuses_a_lead_with_no_pair():
    #lead 2 keeps only c4 and c5: two contacts make a common average, but none of the 21 pairs. Lead 1 has its pairs, so
    #the pair step alone wouldn't notice that lead 2 has none
    bads = ["ecog_a4"] + [f"lead2_c{k}" for k in (1, 2, 3, 6, 7, 8)]
    with pytest.raises(errors.NoUsablePair, match="lead2 has no usable bipolar pair"):
        preprocess_segment(_segment_raw(leads=("lead1", "lead2"), bads=bads), STIM2, ["lead1", "lead2"])


def test_preprocess_segment_ecog_stops_on_an_unexpected_error(monkeypatch):
    #only "nothing usable" becomes a warning and None. Any other ValueError from the ECoG step still stops the run
    import preprocess_dbs.pipeline as pipeline

    def broken(raw):
        raise ValueError("Channel name ecog_a2-ecog_a1 already exists")
    monkeypatch.setattr(pipeline, "ecog_common_average", broken)
    with pytest.raises(ValueError, match="already exists"):
        preprocess_segment(_segment_raw(), STIM2, ["lead1"])
