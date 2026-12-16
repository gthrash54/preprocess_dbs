import shutil
import warnings

import h5py
import numpy as np
import pandas as pd
import pytest

from preprocess_dbs import check as check_module
from preprocess_dbs.check import check_block, choose_profile, describe, file_kind
from preprocess_dbs.cli import main
from preprocess_dbs.pipeline import check_streams, run_block
from preprocess_dbs.testing import make_block
from test_run_block import _cases


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    folder = tmp_path_factory.mktemp("check")
    path = folder / "block.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        truth = make_block(path)
    return path, truth


def _copy(made_up, tmp_path, change):
    #a copy of the made-up file, changed in place by change(f) on the open file
    path = tmp_path / "copy.h5"
    shutil.copy(made_up[0], path)
    with h5py.File(path, "r+") as f:
        change(f)
    return path


#--- file_kind ---

def test_file_kind_names_each_kind(made_up, tmp_path):
    (tmp_path / "tdt").mkdir()
    (tmp_path / "tdt" / "block.tsq").write_bytes(b"")
    (tmp_path / "empty").mkdir()
    (tmp_path / "run.vhdr").write_text("Brain Vision Data Exchange Header File")
    (tmp_path / "notes.txt").write_text("hello")
    with h5py.File(tmp_path / "plain.h5", "w") as f:
        f.create_dataset("x", data=[1, 2])
    with h5py.File(tmp_path / "old.h5", "w") as f:
        f.attrs["clean_version"] = 6
    #a version 7.3 .mat file is HDF5 inside: the name decides
    with h5py.File(tmp_path / "export.mat", "w") as f:
        f.attrs["clean_version"] = 7
    expected = {"nothing_here.h5": "missing", "tdt": "tdt_folder", "empty": "folder", "run.vhdr": "brainvision",
                "export.mat": "mat", "plain.h5": "other_h5", "old.h5": "cleaned_other", "notes.txt": "unknown"}
    for name, kind in expected.items():
        assert file_kind(tmp_path / name) == kind, name
    assert file_kind(made_up[0]) == "cleaned"


#--- choose_profile ---

_RUNS = pd.DataFrame([{"study_id": "DLPFC1", "run_id": "run-a", "disposition": "candidate stimulation"},
                      {"study_id": "DLPFC1", "run_id": "run-b", "disposition": "candidate baseline"},
                      {"study_id": "MOTIF1", "run_id": "run-c", "disposition": "withheld"},
                      {"study_id": "MOTIF1", "run_id": "run-d", "disposition": "candidate stimulation"},
                      {"study_id": "MOTIF1", "run_id": "run-d", "disposition": "candidate stimulation"}])


@pytest.mark.parametrize("facts, runs, profile", [
    ({"cohort": "uh", "stage": "stage1", "group_sizes": True}, None, "stage1"),
    ({"cohort": "UH", "stage": "stage1", "group_sizes": None}, None, "stage1"), #no pulses: the name check refuses later
    ({"cohort": "uh", "stage": "stage2", "group_sizes": False}, None, "stage2"),
    ({"cohort": "uh", "stage": "stage2", "streams": {"lead": {"device": "brainvision"}}}, None, "stage2"),
    ({"cohort": "synthetic", "stage": "stage1", "group_sizes": True}, None, "stage1"),
    ({"cohort": "dlpfc", "subject": "DLPFC1", "block": "run-a"}, _RUNS, "cortical"),
])
def test_choose_profile_picks(facts, runs, profile):
    assert choose_profile(facts, runs) == profile


@pytest.mark.parametrize("facts, runs, words", [
    ({"cohort": "uh", "stage": "stage1", "group_sizes": False}, None, "no group size"),
    ({"cohort": "uh", "stage": ""}, None, "not stage1 or stage2"),
    ({"cohort": "uh", "stage": "stage2", "streams": {"lead": {"device": "brainvision"}, "ecos": {"device": "ecogdbs"}}},
     None, "weren't recorded on BrainVision"),
    ({"cohort": "dlpfc", "subject": "DLPFC1", "block": "run-a"}, None, "without motif_runs.csv"),
    ({"cohort": "dlpfc", "subject": "DLPFC1", "block": "run-b"}, _RUNS, "'candidate baseline'"),
    ({"cohort": "motif", "subject": "MOTIF1", "block": "run-c"}, _RUNS, "'withheld'"),
    ({"cohort": "motif", "subject": "MOTIF1", "block": "run-d"}, _RUNS, "listed 2 times"),
    ({"cohort": "motif", "subject": "MOTIF1", "block": "run-z"}, _RUNS, "listed 0 times"),
    ({"cohort": "ug", "stage": "stage2"}, _RUNS, "'ug' cohort"),
    ({"cohort": "", "stage": "stage1"}, _RUNS, "'blank' cohort"),
])
def test_choose_profile_refuses(facts, runs, words):
    from preprocess_dbs import errors
    with pytest.raises(errors.NoProfile, match=r"\[E111\]") as caught:
        choose_profile(facts, runs)
    assert words in str(caught.value)


#--- check_block on the made-up block ---

def test_made_up_block_is_ready_with_its_segments(made_up, tmp_path):
    path, truth = made_up
    report = check_block(path, _cases(tmp_path / "cases"))
    assert (report["status"], report["code"], report["profile"], report["kind"]) == ("ready", None, "stage1", "cleaned")
    assert report["block"] == {"study_id": "synthetic", "block": "increment1_depth1", "stage": "stage1",
                               "depth": "depth1", "increment": 1, "stim_lead": "lead1",
                               "lead_model": "medtronic_directional_8"}
    assert report["facts"]["pulses"] == len(truth["times"]) == report["facts"]["confirmed"]
    assert set(report["segments"]) == set(truth["segments"]) == {"stim2", "stim3", "stim4"}
    for name, segment in report["segments"].items():
        rows = truth["segments"][name]
        assert segment["pulses"] == len(rows)
        #every pulse is counted once, under the label the truth gives it
        expected = pd.Series([truth["labels"][r] for r in rows]).value_counts().to_dict()
        assert segment["conditions"] == expected and segment["unlabelled"] == 0
    text = describe(report)
    assert "READY" in text and "stim3" in text and "profile: stage1" in text


def test_no_case_folder_is_refused(made_up):
    report = check_block(made_up[0])
    assert (report["status"], report["code"]) == ("refused", "E106")
    assert "no case-table folder" in report["reason"]


@pytest.mark.parametrize("change, code", [({"status": "conflict"}, "E107"), ({"stim_contacts": "2-4-3"}, "E108"),
                                          ({"block": "increment1_depth2"}, "E106")])
def test_case_table_refusals_match_run_block(made_up, tmp_path, change, code):
    cases = _cases(tmp_path / "cases", **change)
    report = check_block(made_up[0], cases)
    assert (report["status"], report["code"], report["profile"]) == ("refused", code, "stage1")
    assert run_block(made_up[0], cases)["code"] == code


def test_run_block_refuses_what_isnt_a_cleaned_file(tmp_path):
    result = run_block(tmp_path / "nothing.h5", _cases(tmp_path / "cases"))
    assert (result["status"], result["code"]) == ("refused", "E112")


def _blank_segment(made_up, monkeypatch, segment, keep_last_single=False):
    #check_block's labels with every label of one segment blank, or with only its singles blank except the last pulse
    real = check_module.block_labels
    rows = list(made_up[1]["segments"][segment])

    def changed(path, profile, drop_rows=(), doubled=False):
        times, labels = real(path, profile, drop_rows, doubled)
        labels = list(labels)
        for row in rows:
            if not keep_last_single or labels[row] == "single":
                labels[row] = ""
        if keep_last_single:
            labels[rows[-1]] = "single"
        return times, labels
    monkeypatch.setattr(check_module, "block_labels", changed)


def test_a_segment_with_no_label_is_e202_and_describes(made_up, tmp_path, monkeypatch):
    _blank_segment(made_up, monkeypatch, "stim4")
    report = check_block(made_up[0], _cases(tmp_path / "cases"))
    assert (report["status"], report["code"]) == ("refused", "E202")
    text = describe(report)
    assert "stim4" in text and "0 conditions" in text


def test_a_single_only_at_the_end_is_e502(made_up, tmp_path, monkeypatch):
    _blank_segment(made_up, monkeypatch, "stim2", keep_last_single=True)
    report = check_block(made_up[0], _cases(tmp_path / "cases"))
    assert (report["status"], report["code"]) == ("refused", "E502")
    assert "before its last pulse" in report["reason"]


def test_a_segment_without_a_single_is_refused(made_up, tmp_path, monkeypatch):
    real = check_module.block_labels

    def no_single_in_stim3(path, profile, drop_rows=(), doubled=False):
        times, labels = real(path, profile, drop_rows, doubled)
        labels = list(labels)
        for row in made_up[1]["segments"]["stim3"]:
            if labels[row] == "single":
                labels[row] = ""
        return times, labels
    monkeypatch.setattr(check_module, "block_labels", no_single_in_stim3)
    report = check_block(made_up[0], _cases(tmp_path / "cases"))
    assert (report["status"], report["code"]) == ("refused", "E502")
    assert "stim3" in report["reason"] and report["segments"]["stim3"]["unlabelled"] > 0


def test_a_stage2_file_goes_to_the_stage2_front(tmp_path):
    #the stage 2 path is built (E3): a stage 2 file is checked by its front. One blocks.csv doesn't list goes on with a
    #stand-in row from cases.csv, and this made-up recording isn't the stage 2 protocol (E202); with its study missing
    #from cases.csv too, it is refused at the case tables (E106)
    path = tmp_path / "bv.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(path, kind="brainvision")
    report = check_block(path, _cases(tmp_path / "cases"))
    assert (report["status"], report["code"], report["profile"]) == ("refused", "E202", "stage2")
    assert report["segments"] == {} and report["block"]["listed"] is False
    cases = _cases(tmp_path / "cases2")
    (cases / "cases.csv").write_text("study_id,target1,target2,lead_model\n")
    report = check_block(path, cases)
    assert (report["status"], report["code"]) == ("refused", "E106")


def test_not_a_cleaned_file_is_refused(tmp_path):
    report = check_block(tmp_path / "nothing.h5")
    assert (report["status"], report["code"], report["kind"]) == ("refused", "E112", "missing")
    assert report["facts"] == {}
    assert "E112" in describe(report)


#--- check_streams, through check_block and run_block ---

def _set_units(f):
    f["streams"]["ecos"].attrs["units"] = "mV"


def _set_low_fs(f):
    f["streams"]["ecos"].attrs["fs"] = 12000.0


def _set_side_groups(f):
    groups = f["streams"]["ecos"]["channel_group"]
    values = [x.decode() for x in groups[:]]
    del f["streams"]["ecos"]["channel_group"]
    f["streams"]["ecos"]["channel_group"] = np.array([v.replace("lead1", "lead_left").encode() for v in values])


def _set_repeated_contact(f):
    contacts = f["streams"]["ecos"]["channel_contact"]
    values = [x.decode() for x in contacts[:]]
    groups = [x.decode() for x in f["streams"]["ecos"]["channel_group"][:]]
    second = [i for i, g in enumerate(groups) if g == "lead1"][1] #lead1's second contact becomes c1 again
    values[second] = "1"
    del f["streams"]["ecos"]["channel_contact"]
    f["streams"]["ecos"]["channel_contact"] = np.array([v.encode() for v in values])


def _set_inf_fs(f):
    f["streams"]["ecos"].attrs["fs"] = np.inf


def _set_short_names(f):
    names = f["streams"]["ecos"]["channel_names"][:]
    del f["streams"]["ecos"]["channel_names"]
    f["streams"]["ecos"]["channel_names"] = names[:-1]


def _set_no_lead1(f):
    #lead 1's contacts become unnamed misc channels: the lead stream no longer holds the lead in place
    g = f["streams"]["ecos"]
    groups = [x.decode() for x in g["channel_group"][:]]
    names = [x.decode() for x in g["channel_names"][:]]
    for key, values in (("channel_group", ["misc" if v == "lead1" else v for v in groups]),
                        ("channel_names", [f"x{i}" if grp == "lead1" else v for i, (v, grp) in
                                           enumerate(zip(names, groups))])):
        del g[key]
        g[key] = np.array([v.encode() for v in values])


def _set_two_lfp(f):
    #a second lfp stream holding the same channels: the streams can't be read as one recording
    f.copy(f["streams"]["ecos"], f["streams"], "ecos2")


def _set_two_rates(f):
    #a second lfp stream at another rate: can't be read beside the first
    f.copy(f["streams"]["ecos"], f["streams"], "ecos2")
    f["streams"]["ecos2"].attrs["fs"] = 24414.0625


def _set_late_start(f):
    f["streams"]["ecos"].attrs["start_time"] = 5.0


@pytest.mark.parametrize("change, words, code", [
    (_set_units, "'mV'", "E113"), (_set_low_fs, "8000 Hz low-pass", "E113"), (_set_side_groups, "lead_left", "E113"),
    (_set_repeated_contact, "lead1_c1", "E113"), (_set_inf_fs, "no usable sample rate", "E113"),
    (_set_short_names, "names", "E113"), (_set_no_lead1, "lacks lead contacts", "E113"),
    (_set_two_lfp, "both hold", "E113"), (_set_two_rates, "differ in sample rate or start", "E113"), (_set_late_start, "runs outside", "E110"),
])
def test_unusable_streams_are_refused(made_up, tmp_path, change, words, code):
    path = _copy(made_up, tmp_path, change)
    cases = _cases(tmp_path / "cases")
    report = check_block(path, cases)
    assert (report["status"], report["code"]) == ("refused", code)
    assert words in report["reason"]
    #run_block goes through the same front, so it refuses with the same code before loading any signal
    result = run_block(path, cases)
    assert (result["status"], result["code"]) == ("refused", code)


def test_a_brainvision_stream_in_a_stage1_file_has_no_profile(made_up, tmp_path):
    path = _copy(made_up, tmp_path, lambda f: f["streams"]["ecos"].attrs.update(device="brainvision"))
    cases = _cases(tmp_path / "cases")
    assert check_block(path, cases)["code"] == run_block(path, cases)["code"] == "E111"


def test_check_streams_reads_only_the_profiles_streams(tmp_path):
    #stage 2 reads the lead stream only, so an EMG stream in the wrong units doesn't stop it
    path = tmp_path / "bv.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(path, kind="brainvision")
    with h5py.File(path, "r+") as f:
        emg = [n for n, g in f["streams"].items() if g.attrs["type"] == "emg"]
        f["streams"][emg[0]].attrs["units"] = "mV"
        kinds = {n: g.attrs["type"] for n, g in f["streams"].items()}
    assert check_streams(path, "stage2") == {n: k for n, k in kinds.items() if k == "lfp"}


def test_check_streams_returns_the_streams(made_up):
    assert check_streams(made_up[0], "stage1") == {"ecos": "lfp", "emgg": "emg"}


def test_run_block_without_case_folder_is_refused(made_up):
    assert run_block(made_up[0], None)["code"] == "E106"


#--- the erna command ---

def test_erna_check_prints_and_sets_exit_status(made_up, tmp_path, capsys):
    cases = _cases(tmp_path / "cases")
    assert main(["check", str(made_up[0]), "--cases", str(cases)]) == 0
    assert "READY" in capsys.readouterr().out
    assert main(["check", str(made_up[0]), str(tmp_path / "missing.h5"), "--cases", str(cases)]) == 1
    out = capsys.readouterr().out
    assert "READY" in out and "[E112]" in out


#--- G3a guards: lead model, cable moves, impedance times, flags ---

@pytest.mark.parametrize("model, code", [("", "E115"), ("abbott_infinity_8", "E115"), ("boston_cartesia_8", None)])
def test_lead_model_must_have_the_profiles_layout(made_up, tmp_path, model, code):
    cases = _cases(tmp_path / "cases", lead_model=model)
    report = check_block(made_up[0], cases)
    assert report["code"] == code
    if code:
        assert (model or "blank") in report["reason"] and run_block(made_up[0], cases)["code"] == code


def _third_pause(f):
    #the first half of stim2 moved 4 s earlier: a pause inside stim2's run, so 3 pauses over 3 s
    times = f["stim"]["time"][:]
    times[:40] -= 4.0
    f["stim"]["time"][...] = times


def test_three_cable_moves_are_refused_by_both(made_up, tmp_path):
    path = _copy(made_up, tmp_path, _third_pause)
    cases = _cases(tmp_path / "cases")
    report = check_block(path, cases)
    assert (report["code"], report["reason"].split(" (")[0]) == ("E110", "found 3 cable moves")
    assert run_block(path, cases)["code"] == "E110"


def test_impedance_check_outside_the_recording_gives_no_rest(made_up, tmp_path):
    def late_checks(f):
        del f["flags"]["impedance_ecos"]["time"]
        f["flags"]["impedance_ecos"]["time"] = np.array([500.0]) #the recording is about 18 s long
    report = check_block(_copy(made_up, tmp_path, late_checks), _cases(tmp_path / "cases"))
    assert (report["status"], report["rest"]) == ("ready", None) #rest isn't needed for the ERNA, so still ready
    assert any(w.startswith("[W101]") for w in report["warnings"])
    assert "rest: none" in describe(report)


def test_saturation_inside_a_segment_is_reported_except_on_the_absent_lead(made_up, tmp_path):
    t1 = check_block(made_up[0], _cases(tmp_path / "cases"))["segments"]["stim3"]["t1"]
    def rail(f):
        sat = f["flags"]["saturation_ecos"]
        rows = {"channel": [15, 21, 15], "start": [t1 + 0.01, t1 + 0.01, 0.0], "end": [t1 + 0.02, t1 + 0.02, 0.5]}
        for key, values in rows.items(): #lead1_c3 in stim3; lead2_c1 (not in place) in stim3; lead1_c3 before any pulse
            del sat[key]
            sat[key] = np.asarray(values)
    report = check_block(_copy(made_up, tmp_path, rail), _cases(tmp_path / "cases"))
    assert report["status"] == "ready"
    assert report["segments"]["stim3"]["saturated"] == [{"stream": "ecos", "channel": "lead1_c3",
                                                        "start": pytest.approx(t1 + 0.01), "end": pytest.approx(t1 + 0.02)}]
    assert report["segments"]["stim2"]["saturated"] == report["segments"]["stim4"]["saturated"] == []
    assert [w for w in report["warnings"] if w.startswith("[W102]")] and "1 saturated stretch" in describe(report)


def test_block_flags_reads_brainvision_recording_gaps(tmp_path):
    from preprocess_dbs.pipeline import block_flags
    path = tmp_path / "bv.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(path, kind="brainvision")
    with h5py.File(path, "r+") as f:
        ns = f["flags"]["new_segments"]
        for key, values in (("time", [2.0, 7.5]), ("missing", [0.0, 0.4]), ("is_gap", [0, 1])):
            del ns[key]
            ns[key] = np.asarray(values)
    #only the real gap; no rail in the made-up file
    assert block_flags(path, ["lead", "ecog"]) == {"saturation": [], "gaps": [7.5]}


def test_a_recording_gap_inside_a_segment_is_reported(made_up, tmp_path):
    t1 = check_block(made_up[0], _cases(tmp_path / "cases"))["segments"]["stim3"]["t1"]
    def restart(f):
        ns = f["flags"].create_group("new_segments")
        ns["time"], ns["missing"], ns["is_gap"] = np.array([t1 + 0.5, t1 + 0.6]), np.array([0.2, 0.0]), np.array([1, 0])
    report = check_block(_copy(made_up, tmp_path, restart), _cases(tmp_path / "cases"))
    assert report["segments"]["stim3"]["gaps"] == [pytest.approx(t1 + 0.5)] #the jitter row (is_gap 0) isn't a gap
    assert report["segments"]["stim2"]["gaps"] == []
    assert any(w.startswith("[W103]") for w in report["warnings"]) and "1 recording gap" in describe(report)


def test_block_flags_maps_channel_numbers_not_positions(tmp_path):
    #BrainVision channel numbers needn't run 1, 2, 3: the number is looked up in the stream's channels list
    from preprocess_dbs.pipeline import block_flags
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("streams/lead")
        g["data"] = np.zeros((3, 10))
        g["channels"] = np.array([4, 7, 9])
        g["channel_names"] = np.array([b"DBS1", b"DBS2", b"DBS3"])
        g["channel_group"] = np.array([b"lead1"] * 3)
        g["channel_contact"] = np.array([b"1", b"2", b"3"])
        sat = f.create_group("flags/saturation_lead")
        sat["channel"], sat["start"], sat["end"] = np.array([7, 5]), np.array([12.0, 13.0]), np.array([12.5, 13.5])
    hits = block_flags(path, ["lead"])["saturation"]
    assert [h["channel"] for h in hits] == ["lead1_c2", "5"] #5 isn't in the stream: kept as its number


def _drop_column(f):
    del f["flags"]["saturation_ecos"]["end"]


def _uneven(f):
    sat = f["flags"]["saturation_ecos"]
    del sat["start"]
    sat["start"] = np.array([1.0])


@pytest.mark.parametrize("change, words", [(_drop_column, "no ['end'] column"), (_uneven, "different lengths"),
                                           (lambda f: f.__delitem__("flags"), "no /flags group")])
def test_unreadable_flag_tables_are_e116_from_both(made_up, tmp_path, change, words):
    path = _copy(made_up, tmp_path, change)
    cases = _cases(tmp_path / "cases")
    report = check_block(path, cases)
    assert report["code"] == "E116" and words in report["reason"]
    assert run_block(path, cases)["code"] == "E116"


#--- the real block ---

def test_uh3021_increment1_depth1_is_ready(p1_h5, cases_dir):
    report = check_block(p1_h5, cases_dir)
    assert (report["status"], report["profile"]) == ("ready", "stage1"), report["reason"]
    assert set(report["segments"]) == {"stim2", "stim3", "stim4"}
    for segment in report["segments"].values():
        assert segment["conditions"]["single"] > 0 and segment["unlabelled"] == 0
        #its rail stretches are all on lead 2, which isn't in place for a first-lead block
        assert segment["saturated"] == [] and segment["gaps"] == []
    assert report["block"]["lead_model"] == "medtronic_directional_8" and report["dropped_streams"] == {}
    assert report["rest"] is not None



def test_a_stage1_file_with_a_countless_pulse_at_time_zero_is_stage1(tmp_path):
    #uh3001 and uh3006 log TDT's t = 0 pulse with no count (-1): still a stage 1 increment block, not BrainVision
    import h5py
    import numpy as np
    from preprocess_dbs.check import choose_profile, recording_facts
    path = tmp_path / "b.h5"
    make_block(path)
    with h5py.File(path, "a") as f:
        s = f["stim"]
        for key in list(s):
            old = s[key][:]
            first = {"time": 0.0, "count": -1, "period_ms": np.nan}.get(key, old[0])
            del s[key]
            s.create_dataset(key, data=np.r_[np.array([first], dtype=old.dtype), old])
    facts = recording_facts(path)
    assert facts["group_sizes"] is True and choose_profile(facts) == "stage1"
