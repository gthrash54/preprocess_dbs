import os
import warnings
import mne
import numpy as np
import pandas as pd
import pytest
from preprocess_dbs.testing import make_block, ERNA
from preprocess_dbs.pipeline import run_block

mne.set_log_level("ERROR")
PAIRS = ["lead1_c3-lead1_c2", "lead1_c4-lead1_c3", "lead1_c2-lead1_c4", "lead1_c6-lead1_c5", "lead1_c7-lead1_c6",
         "lead1_c5-lead1_c7", "lead1_c8-lead1_c567"]


def _cases(folder, block="increment1_depth1", stim_contacts="2-3-4", status="match", target1="STN",
           lead_model="medtronic_directional_8"):
    #a case-table folder with the made-up block's rows, in clean_dbs's columns
    folder.mkdir(exist_ok=True)
    pd.DataFrame([{"study_id": "synthetic", "block": block, "stage": "stage1", "target": "STN", "leads_in_place": "1",
                   "stim_contacts": stim_contacts, "status": status}]).to_csv(folder / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": "synthetic", "target1": target1, "target2": "",
                   "lead_model": lead_model}]).to_csv(folder / "cases.csv", index=False)
    return folder


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    folder = tmp_path_factory.mktemp("block")
    path = folder / "block.h5"
    make_block(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(folder / "cases"))
    return path, result


def test_the_made_up_block_runs_to_measures(made_up):
    path, result = made_up
    assert (result["status"], result["code"], result["reason"]) == ("done", None, "")
    block = dict(result["block"])
    #the made-up block's ECoG is all zeros, so the suspect-contact diagnostic calls each ECoG channel flat
    assert "ecos/ecog_a1 flat" in block.pop("suspect_contacts")
    assert block == {"study_id": "synthetic", "block": "increment1_depth1", "stage": "stage1",
                     "depth": "depth1", "increment": 1, "stim_lead": "lead1",
                     "lead_model": "medtronic_directional_8", "target1": "STN", "target2": ""}
    assert set(result["segments"]) == {"stim2", "stim3", "stim4"}
    measures = result["measures"]
    #her 7 pairs less the ones that hold the segment's stim contact (dropped), both branches, every condition
    for stim, segment in result["segments"].items():
        contact = stim[-1]
        kept = [p for p in PAIRS if f"_c{contact}" not in p.replace("c567", "")]
        rows = measures[measures["stim_contact"] == stim]
        for branch in ("deartifacted", "not_deartifacted"):
            conditions = set(segment["cleaned"]["dbs_bipolar"][branch])
            got = rows[rows["branch"] == branch]
            #each condition once per kept pair, by name
            assert sorted(zip(got["condition"], got["channel"])) == sorted((c, p) for c in conditions for p in kept), \
                (stim, branch)
    assert set(measures["target"]) == {"stn"} and measures["stimulating"].all()


def test_the_single_pulse_erna_is_300_hz(made_up):
    #the made-up ERNA rings at 300 Hz, weighted by contact (k / 8), so every one of her pairs carries it: each
    #de-artifacted single measures that frequency, in every segment
    path, result = made_up
    m = result["measures"]
    single = m[(m["branch"] == "deartifacted") & (m["condition"] == "single")]
    assert len(single) == 3 * 5 and (single["reason"] == "").all()
    assert np.allclose(single["freq"], ERNA["freq_hz"], rtol=0.03)


@pytest.mark.parametrize("change, code", [
    ({"block": "increment1_depth2"}, "E106"),
    ({"status": "conflict"}, "E107"),
    ({"status": "sheet_only"}, "E107"),
    ({"stim_contacts": "2-4-3"}, "E108"),
    ({"stim_contacts": ""}, "E108"),
    ({"stim_contacts": "2-3-3"}, "E108"),
    ({"stim_contacts": "3+ patch-"}, "E108"),
])
def test_case_table_refusals_are_statuses(made_up, tmp_path, change, code):
    path, _ = made_up
    result = run_block(path, _cases(tmp_path / "cases", **change))
    assert result["status"] == "refused" and result["code"] == code, result["reason"]
    assert result["measures"].empty and result["segments"] == {}


def _with_info(made_up, tmp_path, **attrs):
    #a copy of the made-up file with its info attributes changed (block name, stage)
    import shutil
    import h5py
    path = tmp_path / "copy.h5"
    shutil.copy(made_up[0], path)
    with h5py.File(path, "r+") as f:
        f["info"].attrs.update(attrs)
    return path


@pytest.mark.parametrize("attrs, code", [
    ({"block": "baseline"}, "E109"),
    ({"block": "increment1_depth1_DNU"}, "E109"),
    ({"stage": "stage2"}, "E105"),
])
def test_file_refusals_are_statuses(made_up, tmp_path, attrs, code):
    result = run_block(_with_info(made_up, tmp_path, **attrs), _cases(tmp_path / "cases", block=attrs.get(
        "block", "increment1_depth1")))
    assert (result["status"], result["code"]) == ("refused", code), result["reason"]


def test_a_block_listed_twice_is_refused(made_up, tmp_path):
    folder = _cases(tmp_path / "cases")
    blocks = pd.read_csv(folder / "blocks.csv")
    pd.concat([blocks, blocks]).to_csv(folder / "blocks.csv", index=False)
    assert run_block(made_up[0], folder)["code"] == "E106"


def test_unknown_profile_raises(made_up, tmp_path):
    from preprocess_dbs import errors
    with pytest.raises(errors.UnknownProfile):
        run_block(made_up[0], _cases(tmp_path / "cases"), profile="stage9")


def test_no_single_is_refused_and_no_refractory_pair_is_partial(made_up, tmp_path, monkeypatch):
    import preprocess_dbs.pipeline as pipeline
    real = pipeline.average_conditions

    def without(name):
        def average(*args, **kwargs):
            out = real(*args, **kwargs)
            out["averages"]["dbs_bipolar"].pop(name)
            return out
        return average
    cases = _cases(tmp_path / "cases")
    monkeypatch.setattr(pipeline, "average_conditions", without("single"))
    result = run_block(made_up[0], cases)
    assert (result["status"], result["code"]) == ("refused", "E502")
    monkeypatch.setattr(pipeline, "average_conditions", without("paired_0.45_1"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(made_up[0], cases)
    #the raw branch still measured; the de-artifacted one is missing in every segment, and the reason says why
    assert result["status"] == "partial" and result["reason"].count("[E501]") == 3
    assert set(result["measures"]["branch"]) == {"not_deartifacted"}


def test_blank_target_is_refused(made_up, tmp_path):
    path, _ = made_up
    result = run_block(path, _cases(tmp_path / "cases", target1=""))
    assert (result["status"], result["code"]) == ("refused", "E106")


def test_missing_case_table_raises(made_up, tmp_path):
    path, _ = made_up
    with pytest.raises(FileNotFoundError, match="blocks.csv"):
        run_block(path, tmp_path)


@pytest.mark.skipif(not os.environ.get("ERNA_FULL_BLOCK"), reason="takes about 2 minutes: set ERNA_FULL_BLOCK=1")
def test_uh3021_increment1_depth1_runs(p1_h5):
    #the real block, end to end: done, three segments, measure rows for both branches (41 conditions x 5 of her
    #pairs per segment and branch: the pairs with the stim contact are gone). Counts only
    import pathlib
    cases = pathlib.Path.home() / "Code/erna_data/in/cases"
    if not (cases / "blocks.csv").is_file():
        pytest.skip("no case tables on this machine")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(p1_h5, cases)
    assert result["status"] == "done", result["reason"]
    assert set(result["segments"]) == {"stim2", "stim3", "stim4"}
    assert set(result["measures"]["branch"]) == {"deartifacted", "not_deartifacted"}
    assert len(result["measures"]) == 3 * 2 * 41 * 5


def test_no_erna_pair_left_is_a_partial_status(tmp_path, monkeypatch):
    #select_erna_signals keeps nothing (e.g. every one of her 7 pairs held a stim or do-not-use contact): a status
    #with its reason, not a crash or an empty "done"
    from analyze_dbs import erna
    path = tmp_path / "block.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(path)
        monkeypatch.setattr(erna, "select_erna_signals", lambda table, targets: table.iloc[0:0])
        result = run_block(path, _cases(tmp_path / "cases"))
    assert (result["status"], result["code"]) == ("partial", None)
    assert "none of her 7 ERNA pairs survived" in result["reason"] and result["measures"].empty


def test_a_condition_left_out_of_dbs_bipolar_makes_the_block_partial(made_up, tmp_path, monkeypatch):
    #burst_2 cut too short to align: both branches still run ("ok"), but the block says what it lost
    import preprocess_dbs.pipeline as pipeline
    real = pipeline.average_conditions

    def short_burst(*args, **kwargs):
        out = real(*args, **kwargs)
        averages = out["averages"]["dbs_bipolar"]
        averages["burst_2"] = averages["burst_2"].copy().crop(tmax=0.004)
        return out
    monkeypatch.setattr(pipeline, "average_conditions", short_burst)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(made_up[0], _cases(tmp_path / "cases"))
    assert result["status"] == "partial" and result["code"] is None
    assert result["reason"].count("left out burst_2 (fewer than") == 6 #3 segments x 2 branches
    assert set(result["measures"]["branch"]) == {"deartifacted", "not_deartifacted"}
    assert made_up[1]["status"] == "done" #the same block, nothing cut


@pytest.mark.parametrize("bad, code", [(5, "E303"), (4, None)])
def test_a_stimulated_lead_with_fewer_than_4_contacts_left_is_refused(made_up, tmp_path, bad, code):
    #her preprocess.m:195-201 skips the block when fewer than 4 of the stimulated lead's contacts survive the
    #do-not-use list: 5 marked leaves 3 (refused), 4 marked leaves 4 (runs)
    import shutil
    import h5py
    path = tmp_path / "block.h5"
    shutil.copy(made_up[0], path)
    with h5py.File(path, "r+") as f:
        g = f["streams"]["ecos"]
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in g["channel_names"][:]]
        groups = [x.decode() if isinstance(x, bytes) else str(x) for x in g["channel_group"][:]]
        rows = [i for i, group in enumerate(groups) if group == "lead1"][:bad]
        dnu = g["channel_dnu"][:]
        dnu[rows] = 1
        g["channel_dnu"][...] = dnu
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(tmp_path / "cases"))
    if code:
        assert (result["status"], result["code"]) == ("refused", code) and "3 contact(s) left" in result["reason"]
    else:
        assert result["status"] in ("done", "partial"), result["reason"]


def _hand_fixes(path, fix, segments="", rows=""):
    #a hand-fix table naming the made-up block, in tables/hand_fixes.csv's columns
    pd.DataFrame([{"study_id": "synthetic", "block": "increment1_depth1", "fix": fix, "segments": segments,
                   "rows": rows, "her_lines": "preprocess.m:1-2", "note": "a made-up note"}]).to_csv(path, index=False)
    return path


def _use_table(monkeypatch, table):
    from preprocess_dbs import blocks, pipeline
    monkeypatch.setattr(pipeline, "hand_fix", lambda study_id, block: blocks.hand_fix(study_id, block, path=table))


def test_a_block_she_skips_is_refused(made_up, tmp_path, monkeypatch):
    from preprocess_dbs.check import check_block
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "refuse"))
    path, _ = made_up
    cases = _cases(tmp_path / "cases")
    result = run_block(path, cases)
    assert (result["status"], result["code"], result["segments"]) == ("refused", "E120", {})
    assert result["reason"].startswith("[E120] synthetic increment1_depth1: a made-up note (preprocess.m:1-2). Next "
                                       "step: a block she skips stays refused")
    #check_block asks the same question first, so the two agree
    assert check_block(path, cases)["code"] == "E120"


def test_her_cut_of_the_last_rows_leaves_them_out(made_up, tmp_path, monkeypatch):
    #a cut of the made-up block's last 5 rows (an unfinished stim4 run, say): those rows are in no segment and get no
    #label, stim4 ends before them, the block is done with a W105 warning naming her note
    import h5py
    from preprocess_dbs.check import check_block
    path, _ = made_up
    with h5py.File(path, "r") as f:
        n = len(f["stim/time"])
    whole = pipeline_segment(path, _cases(tmp_path / "cases_whole"), "stim4")
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "cut_rows", rows=f"last 5 of {n}"))
    cases = _cases(tmp_path / "cases")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_block(path, cases)
    assert (result["status"], result["code"]) == ("done", None)
    assert any(getattr(w.category, "code", "") == "W105" and "a made-up note" in str(w.message) for w in caught)
    stim4 = pipeline_segment(path, cases, "stim4")
    assert list(stim4["pulses"]) == list(whole["pulses"][:-5]) and stim4["pulses"][-1] == n - 6
    with h5py.File(path, "r") as f:
        last_kept, first_cut = f["stim/time"][n - 6], f["stim/time"][n - 5]
    assert stim4["t2"] == pytest.approx(min(last_kept + 0.05, first_cut - 0.00001)) and stim4["t2"] < first_cut
    report = check_block(path, cases)
    assert report["segments"]["stim4"]["pulses"] == len(whole["pulses"]) - 5


def test_her_cut_for_another_table_length_is_refused(made_up, tmp_path, monkeypatch):
    #her row numbers are for a table of another length: the block waits (E120), the cut isn't guessed
    path, _ = made_up
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "cut_rows", rows="first 5 of 9999"))
    result = run_block(path, _cases(tmp_path / "cases"))
    assert (result["status"], result["code"]) == ("refused", "E120")
    assert "for a pulse table of 9999 rows" in result["reason"]


def pipeline_segment(path, cases, name):
    #the segment _stage1_front lays out for the made-up block under the case tables given
    from preprocess_dbs.pipeline import _stage1_front
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, _, layout = _stage1_front(path, cases, "stage1", {})
    return layout["segments"][name]


def test_a_segment_she_takes_from_a_retake_is_left_out(made_up, tmp_path, monkeypatch):
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "drop_segments", "stim4"))
    path, _ = made_up
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(tmp_path / "cases"))
    assert (result["status"], result["code"]) == ("partial", None)
    assert result["reason"] == "stim4: left out by hand, as hers: a made-up note (preprocess.m:1-2)"
    assert set(result["segments"]) == {"stim2", "stim3"}
    assert set(result["measures"]["stim_contact"]) == {"stim2", "stim3"}


def test_listed_contacts_that_dont_match_the_pauses_are_refused(made_up, tmp_path):
    #the made-up block has 3 runs; a table that lists 2-3 would leave one run without a contact: E110, never labelled
    #by position
    path, _ = made_up
    result = run_block(path, _cases(tmp_path / "cases", stim_contacts="2-3"))
    assert (result["status"], result["code"]) == ("refused", "E110")
    assert "expected 1 (stim2 to stim3)" in result["reason"]


def test_a_retake_of_contacts_3_and_4_runs_under_their_names(tmp_path):
    #a retake that redid contacts 3 and 4: two runs, named from the table, each with its own stim contact left out
    path = tmp_path / "retake.h5"
    truth = make_block(path, contacts=(3, 4))
    assert truth["stim_contacts"] == {"stim3": "lead1_c3", "stim4": "lead1_c4"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(tmp_path / "cases", stim_contacts="3-4"))
    assert (result["status"], result["code"]) == ("done", None)
    assert set(result["segments"]) == {"stim3", "stim4"}
    measures = result["measures"]
    assert set(measures["stim_contact"]) == {"stim3", "stim4"}
    #the stim contact's pairs are gone from its own segment only
    stim3 = set(measures.loc[measures["stim_contact"] == "stim3", "channel"])
    stim4 = set(measures.loc[measures["stim_contact"] == "stim4", "channel"])
    assert stim3 == set(PAIRS) - {"lead1_c3-lead1_c2", "lead1_c4-lead1_c3"}
    assert stim4 == set(PAIRS) - {"lead1_c4-lead1_c3", "lead1_c2-lead1_c4"}
    #the made-up ERNA sits on every lead 1 contact: each segment measures a first latency on every pair it keeps
    single = measures[measures["condition"] == "single"]
    assert single.groupby("stim_contact")["latencies_1"].apply(lambda s: s.notna().all()).all()


def test_a_retake_of_contact_4_alone_runs_as_one_segment(tmp_path):
    path = tmp_path / "retake.h5"
    make_block(path, contacts=(4,))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(tmp_path / "cases", stim_contacts="4"))
    assert (result["status"], result["code"]) == ("done", None)
    assert set(result["segments"]) == {"stim4"}
    assert set(result["measures"]["channel"]) == set(PAIRS) - {"lead1_c4-lead1_c3", "lead1_c2-lead1_c4"}


@pytest.mark.parametrize("contacts, segments, words", [("2-3", "stim4", "(no stim4)"),
                                                       ("2-3", "stim2;stim3", "leaving none")])
def test_her_dropped_segments_must_match_the_listed_contacts(tmp_path, monkeypatch, contacts, segments, words):
    #her fix names a run the table's contacts don't give, or leaves no run: E120, not a silent no-op
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "drop_segments", segments))
    path = tmp_path / "b.h5"
    make_block(path, contacts=(2, 3))
    result = run_block(path, _cases(tmp_path / "cases", stim_contacts=contacts))
    assert (result["status"], result["code"]) == ("refused", "E120")
    assert words in result["reason"]


def test_a_hand_fix_drops_a_segment_of_a_partial_block(tmp_path, monkeypatch):
    #her stim2-only blocks the table lists as 2-3 (the stim3 run comes from a retake): the row now applies
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "drop_segments", "stim3"))
    path = tmp_path / "b.h5"
    make_block(path, contacts=(2, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(tmp_path / "cases", stim_contacts="2-3"))
    assert (result["status"], result["code"]) == ("partial", None)
    assert set(result["segments"]) == {"stim2"}


def _dnu_table(folder, rows=(("increment1_depth1", "ecog_a4"), ("increment1_depth1", "muscle_3"))):
    #the case folder's dnu_channels.csv in clean_dbs's columns (the default rows are the made-up block's bads)
    pd.DataFrame([{"study_id": "synthetic", "stage": "stage1", "block": b, "channel": c} for b, c in rows],
                 columns=["study_id", "stage", "block", "channel"]).to_csv(folder / "dnu_channels.csv", index=False)
    return folder


@pytest.fixture(scope="module")
def version_6(tmp_path_factory):
    #the made-up block as a clean_dbs version 6 file: the same signal and pulses, no do-not-use flags in the file
    path = tmp_path_factory.mktemp("block6") / "block.h5"
    make_block(path, clean_version=6)
    return path


def _same_waveforms(a, b):
    #two results' cleaned outputs: the same conditions, channels and samples in every segment, output and branch
    assert set(a["segments"]) == set(b["segments"])
    for stim, segment in a["segments"].items():
        other = b["segments"][stim]
        assert segment["counts"] == other["counts"] and set(segment["cleaned"]) == set(other["cleaned"])
        for output, cleaned in segment["cleaned"].items():
            assert cleaned["status"] == other["cleaned"][output]["status"]
            for branch in ("deartifacted", "not_deartifacted"):
                assert list(cleaned[branch]) == list(other["cleaned"][output][branch]), (stim, output, branch)
                for condition, evoked in cleaned[branch].items():
                    twin = other["cleaned"][output][branch][condition]
                    assert evoked.ch_names == twin.ch_names, (stim, output, branch, condition)
                    assert np.array_equal(evoked.data, twin.data, equal_nan=True), (stim, output, branch, condition)


def test_a_version_6_block_gives_what_its_version_7_twin_gives(made_up, version_6, tmp_path):
    #version 6 has no flags in the file. With the same channels in dnu_channels.csv (ecog_a4 and the third EMG input,
    #the version 7 file's own flags) the run is the version 7 run: block record, measures and every waveform
    _, seven = made_up
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        six = run_block(version_6, _dnu_table(_cases(tmp_path / "cases")))
    messages = [str(w.message) for w in caught]
    assert not any("no do-not-use flags" in m or "[W104]" in m for m in messages)
    assert (six["status"], six["reason"]) == ("done", "")
    assert (six["run"]["input_clean_version"], seven["run"]["input_clean_version"]) == (6, 7)
    assert six["block"] == seven["block"] and "ecos/ecog_a4 flat [do not use]" in six["block"]["suspect_contacts"]
    pd.testing.assert_frame_equal(six["measures"], seven["measures"])
    _same_waveforms(six, seven)
    ecog = six["segments"]["stim2"]["cleaned"]["ecog_bipolar"]["deartifacted"]["single"]
    assert not any("ecog_a4" in name for name in ecog.ch_names)


def test_a_version_6_block_without_a_row_warns_and_without_the_table_is_refused(version_6, tmp_path):
    #no row for the block: nothing is known to be bad (W104), so ecog_a4 stays in. No table at all: refused (E106)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_block(version_6, _dnu_table(_cases(tmp_path / "a"), rows=(("increment1_depth2", "ecog_a4"),)))
    messages = [str(w.message) for w in caught]
    assert result["status"] == "done" and sum("[W104]" in m for m in messages) == 1
    assert not any("no do-not-use flags" in m for m in messages)
    ecog = result["segments"]["stim2"]["cleaned"]["ecog_bipolar"]["deartifacted"]["single"]
    assert any("ecog_a4" in name for name in ecog.ch_names)
    assert "ecos/ecog_a4 flat;" in result["block"]["suspect_contacts"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(version_6, _cases(tmp_path / "b"))
    assert (result["status"], result["code"]) == ("refused", "E106") and "dnu_channels.csv" in result["reason"]


@pytest.mark.parametrize("bad, code", [(5, "E303"), (4, None)])
def test_a_version_6_block_counts_its_usable_contacts_from_the_table(version_6, tmp_path, bad, code):
    #her 4-contact rule (preprocess.m:195-201) on a file without flags: the table's rows are the do-not-use contacts
    rows = [("increment1_depth1" if k % 2 else "*", f"lead1_c{k}") for k in range(1, bad + 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(version_6, _dnu_table(_cases(tmp_path / "cases"), rows=rows))
    if code:
        assert (result["status"], result["code"]) == ("refused", code) and "3 contact(s) left" in result["reason"]
    else:
        assert result["status"] in ("done", "partial"), result["reason"]


def test_check_block_reads_a_version_6_block_as_run_block_does(version_6, tmp_path):
    from preprocess_dbs.check import check_block
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ready = check_block(version_6, _dnu_table(_cases(tmp_path / "a")))
        refused = check_block(version_6, _cases(tmp_path / "b"))
    assert (ready["status"], ready["kind"], ready["profile"]) == ("ready", "cleaned_other", "stage1")
    assert [d["channel"] for d in ready["suspect_contacts"] if d["do_not_use"]] == ["ecog_a4"]
    assert (refused["status"], refused["code"]) == ("refused", "E106")


def test_a_version_6_block_marks_the_tables_channels_bad_in_every_segment(made_up, version_6, tmp_path, monkeypatch):
    #what reaches preprocess_segment: each segment's lead/ECoG Raw and EMG Raw carry the same bad channels from the
    #table (version 6) as from the file's own flags (version 7). The EMG isn't in the saved outputs, so only this sees it
    from preprocess_dbs import pipeline
    seen = []
    real = pipeline.preprocess_segment

    def spy(raw, segment, leads, emg=None):
        seen.append((sorted(raw.info["bads"]), sorted(emg.info["bads"]) if emg is not None else None))
        return real(raw, segment, leads, emg=emg)
    monkeypatch.setattr(pipeline, "preprocess_segment", spy)
    cases = _dnu_table(_cases(tmp_path / "cases"))
    by_version = {}
    for name, path in (("seven", made_up[0]), ("six", version_6)):
        seen.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert run_block(path, cases)["status"] == "done"
        by_version[name] = list(seen)
    assert by_version["six"] == by_version["seven"] and len(by_version["six"]) == 3
    assert all("ecog_a4" in lfp and emg == ["emgg_3"] for lfp, emg in by_version["six"])


def test_block_labels_leave_dropped_rows_out(made_up):
    #her cut rows are out of the table before labelling: they get "", rows away from the cut keep their labels
    from preprocess_dbs.pipeline import block_labels
    path, _ = made_up
    _, whole = block_labels(path)
    _, cut = block_labels(path, drop_rows=[0, 1, 2])
    assert cut[:3] == ["", "", ""] and len(cut) == len(whole)
    assert cut[40:] == whole[40:]
    #the second pulse of a pair dropped: the first has no partner left, so it isn't labeled a pair
    first = next(i for i, x in enumerate(whole) if x.startswith("paired_") and x.endswith("_1"))
    _, cut = block_labels(path, drop_rows=[first + 1])
    assert cut[first] == "" and cut[first + 1] == ""


def test_doubled_patients_pairs_and_bursts_are_checked_at_twice_the_logged_period(tmp_path):
    #uh3001 and uh3006 log half the gap they fire: a pair logged 0.25 ms apart fires 0.5 ms apart. Read as logged,
    #nothing but the single checks out; doubled, the pair is named by the gap delivered
    import h5py
    from preprocess_dbs.pipeline import block_labels
    path = tmp_path / "b.h5"
    #a pair, a single, a 2-pulse train logged at 7.68 ms and fired 15.36 ms apart, a single; nothing sits twice a
    #single's logged 49.99 ms from it
    times = np.array([10.0, 10.0005, 10.25, 10.5, 10.5 + 0.01536, 10.75])
    with h5py.File(path, "w") as f:
        s = f.create_group("stim")
        s.create_dataset("time", data=times)
        s.create_dataset("count", data=np.array([2, 2, 1, 2, 2, 1]))
        s.create_dataset("period_ms", data=np.array([0.25, 0.25, 49.99, 7.68, 7.68, 49.99]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, as_logged = block_labels(path)
        _, doubled = block_labels(path, doubled=True)
    assert as_logged[:2] == ["", ""] and as_logged[3:5] == ["", ""]
    assert doubled == ["paired_0.50_1", "paired_0.50_2", "single", "paired_15.36_1", "paired_15.36_2", "single"]



def test_doubled_bursts_and_a_bad_count_inside_one(tmp_path):
    #a burst logged at 7.68 ms fires every 15.36 ms. Doubled, it is a burst; a row inside it with count 1 isn't a
    #single (its neighbours sit one doubled period away), as in an undoubled block
    import h5py
    from preprocess_dbs.pipeline import block_labels
    times = 10.0 + np.arange(10) * 0.01536
    for name, counts, expected in (("good", [10] * 10, [f"burst_{k}" for k in range(1, 11)]),
                                   ("bad", [10] * 4 + [1] + [10] * 5, [""] * 10)):
        path = tmp_path / f"{name}.h5"
        with h5py.File(path, "w") as f: #the t = 0 pulse, the burst, a single well after it
            s = f.create_group("stim")
            s.create_dataset("time", data=np.r_[0.0, times, 12.0])
            s.create_dataset("count", data=np.r_[-1, counts, 1])
            s.create_dataset("period_ms", data=np.r_[np.nan, [7.68] * 10, 49.99])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, labels = block_labels(path, doubled=True)
        assert labels == [""] + expected + ["single"] #the t = 0 pulse is left out


def test_run_and_check_label_a_doubled_study_doubled(made_up, tmp_path, monkeypatch):
    #uh3001 and uh3006 (conditions.is_doubled): run_block and check_block both ask block_labels for doubled periods
    from preprocess_dbs import check, conditions, pipeline
    path, _ = made_up
    asked, real = [], pipeline.block_labels

    def spy(*args, **kwargs):
        asked.append(kwargs.get("doubled"))
        return real(*args, **{**kwargs, "doubled": False}) #the made-up block isn't doubled
    monkeypatch.setattr(conditions, "is_doubled", lambda study_id: True)
    monkeypatch.setattr(pipeline, "block_labels", spy)
    monkeypatch.setattr(check, "block_labels", spy)
    cases = _cases(tmp_path / "cases")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check.check_block(path, cases)
        run_block(path, cases)
    assert asked == [True, True]


def test_her_first_cut_must_end_at_a_pause(made_up, tmp_path, monkeypatch):
    #one row off would leave a stray pulse in or a real one out: a first cut that doesn't end at a pause is refused
    import h5py
    path, _ = made_up
    with h5py.File(path, "r") as f:
        n = len(f["stim/time"])
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "cut_rows", rows=f"first 2 of {n}"))
    result = run_block(path, _cases(tmp_path / "cases"))
    assert (result["status"], result["code"]) == ("refused", "E120") and "pause over 3 s" in result["reason"]



def test_a_switching_headstage_block_runs_from_its_store(tmp_path):
    #uh3002 and uh3003: lead 1 on dbs1 and the strips on a shorter ecog stream, runs 0.5 s apart, the contacts logged
    #in ChnA and none in the block table
    path = tmp_path / "switching.h5"
    make_block(path, switching=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_block(path, _cases(tmp_path / "cases", stim_contacts=""))
    assert (result["status"], result["code"]) == ("done", None)
    assert set(result["segments"]) == {"stim2", "stim3", "stim4"}
    assert "W106" in {getattr(w.category, "code", "") for w in caught}
    #the strips on their own stream are read with the lead
    assert result["segments"]["stim2"]["cleaned"]["ecog_bipolar"]["deartifacted"]
    stim3 = set(result["measures"].loc[result["measures"]["stim_contact"] == "stim3", "channel"])
    assert stim3 == set(PAIRS) - {"lead1_c3-lead1_c2", "lead1_c4-lead1_c3"}


def test_a_switching_block_is_split_by_its_store_and_listed_contacts_must_match_it(tmp_path):
    #the store splits the block whenever it is there: a listed 2-3-4 agrees with it (no W106), a listed 2 alone would
    #have taken all three runs as stim2 (no pause over 3 s to split them) and is refused
    from preprocess_dbs.check import check_block
    path = tmp_path / "switching.h5"
    make_block(path, switching=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = check_block(path, _cases(tmp_path / "cases", stim_contacts="2-3-4"))
    assert result["status"] == "ready" and "W106" not in {getattr(w.category, "code", "") for w in caught}
    result = check_block(path, _cases(tmp_path / "cases2", stim_contacts="2"))
    assert (result["status"], result["code"]) == ("refused", "E110") and "lists 2" in result["reason"]


def test_a_store_that_doesnt_line_up_is_refused(tmp_path):
    #one onset short: E110, not a silent fall back to the pauses or a crash
    import h5py
    from preprocess_dbs.check import check_block
    path = tmp_path / "switching.h5"
    make_block(path, switching=True)
    with h5py.File(path, "r+") as f:
        onset = f["epocs/ChnA/onset"][:]
        del f["epocs/ChnA/onset"]
        f["epocs/ChnA/onset"] = onset[:-1]
    result = check_block(path, _cases(tmp_path / "cases", stim_contacts=""))
    assert (result["status"], result["code"]) == ("refused", "E110") and "line up" in result["reason"]


def test_the_rerun_fingerprint_reads_the_logged_contacts(tmp_path):
    #every table but the signal streams enters it: a changed ChnA store reruns the block
    import h5py
    from preprocess_dbs.run import input_fingerprint
    path = tmp_path / "switching.h5"
    make_block(path, switching=True)
    before = input_fingerprint(path)
    with h5py.File(path, "r+") as f:
        f["epocs/ChnA/data"][0] = 4
    assert input_fingerprint(path) != before
