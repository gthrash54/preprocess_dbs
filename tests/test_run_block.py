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


def _hand_fixes(path, fix, segments=""):
    #a hand-fix table naming the made-up block, in tables/hand_fixes.csv's columns
    pd.DataFrame([{"study_id": "synthetic", "block": "increment1_depth1", "fix": fix, "segments": segments,
                   "her_lines": "preprocess.m:1-2", "note": "a made-up note"}]).to_csv(path, index=False)
    return path


def _use_table(monkeypatch, table):
    from preprocess_dbs import blocks, pipeline
    monkeypatch.setattr(pipeline, "hand_fix", lambda study_id, block: blocks.hand_fix(study_id, block, path=table))


def test_a_block_her_code_cuts_by_row_is_refused(made_up, tmp_path, monkeypatch):
    from preprocess_dbs.check import check_block
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "refuse"))
    path, _ = made_up
    cases = _cases(tmp_path / "cases")
    result = run_block(path, cases)
    assert (result["status"], result["code"], result["segments"]) == ("refused", "E120", {})
    assert result["reason"].startswith("[E120] synthetic increment1_depth1: a made-up note (preprocess.m:1-2). Next "
                                       "step: wait for unit U9")
    #check_block asks the same question first, so the two agree
    assert check_block(path, cases)["code"] == "E120"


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


def test_a_hand_fix_waits_behind_the_stim_contact_refusal(made_up, tmp_path, monkeypatch):
    #rows for blocks not stimulated 2-3-4 (her stim2-only blocks the table lists as 2-3) wait for units U7 and U8
    _use_table(monkeypatch, _hand_fixes(tmp_path / "hand_fixes.csv", "refuse"))
    path, _ = made_up
    assert run_block(path, _cases(tmp_path / "cases", stim_contacts="2-3"))["code"] == "E108"
