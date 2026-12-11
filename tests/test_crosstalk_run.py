"""The crosstalk path end to end (crosstalk.run_crosstalk through pipeline.run_block) on made-up crosstalk blocks"""
import warnings

import mne
import numpy as np
import pandas as pd
import pytest

from preprocess_dbs import crosstalk
from preprocess_dbs.block_file import read_block, write_block
from preprocess_dbs.check import check_block
from preprocess_dbs.pipeline import run_block
from preprocess_dbs.testing import ERNA, make_crosstalk_block

mne.set_log_level("ERROR")
CONDITIONS = ["single_1", "single_2", "single_5", "pp17_1", "pp17_3", "pp1_4", "pp23_5", "bursthf_1", "bursthf_3",
              "burstlf_2"]
REPEATS = 3


def _cases(folder, dnu_rows=(("crosstalk", "ecog_a4"),), stim_contacts=crosstalk.STIM_CONTACTS):
    folder.mkdir(exist_ok=True)
    pd.DataFrame([{"study_id": "synthetic", "block": "crosstalk", "stage": "stage1", "target": "STN+GPi",
                   "leads_in_place": "2", "stim_contacts": stim_contacts, "status": "match"}]
                 ).to_csv(folder / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": "synthetic", "target1": "STN", "target2": "GPi",
                   "lead_model": "medtronic_directional_8"}]).to_csv(folder / "cases.csv", index=False)
    if dnu_rows is not None:
        pd.DataFrame([{"study_id": "synthetic", "stage": "stage1", "block": b, "channel": c} for b, c in dnu_rows],
                     columns=["study_id", "stage", "block", "channel"]).to_csv(folder / "dnu_channels.csv", index=False)
    return folder


@pytest.fixture(scope="module")
def sequence():
    #the made-up block runs CONDITIONS x REPEATS as its sequence
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(crosstalk, "SEQUENCE", CONDITIONS * REPEATS)
        yield


@pytest.fixture(scope="module")
def made_up(tmp_path_factory, sequence):
    folder = tmp_path_factory.mktemp("crosstalk")
    path = folder / "crosstalk.h5"
    truth = make_crosstalk_block(path, CONDITIONS, REPEATS)
    cases = _cases(folder / "cases")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_block(path, cases, profile="crosstalk")
    return path, cases, truth, result, [str(w.message) for w in caught]


def test_the_block_runs_to_measures(made_up):
    _, _, _, result, _ = made_up
    assert (result["status"], result["code"], result["reason"]) == ("done", None, "")
    block = dict(result["block"])
    block.pop("suspect_contacts")
    assert block == {"study_id": "synthetic", "block": "crosstalk", "stage": "stage1",
                     "stim_site": crosstalk.STIM_CONTACTS, "lead_model": "medtronic_directional_8",
                     "target1": "STN", "target2": "GPi"}
    assert list(result["segments"]) == ["crosstalk"] and result["run"]["input_clean_version"] == 7


def test_every_condition_is_averaged_from_its_repeats(made_up):
    _, _, _, result, caught = made_up
    seg = result["segments"]["crosstalk"]
    counts = seg["counts"]["dbs_bipolar"]
    for condition in ("single_1", "single_2", "single_5", "pp17_1", "pp17_3", "pp1_4", "pp23_5"):
        assert counts[condition] == (REPEATS, REPEATS), condition
    assert counts["bursthf_1_10"] == (REPEATS, REPEATS) and counts["burstlf_2_1"] == (REPEATS, REPEATS)
    #an interleaved hf burst's pulses before its last end 3.75 ms later: too short for the average's baseline
    assert "bursthf_3_1" not in counts and counts["bursthf_3_20"] == (REPEATS, REPEATS)
    assert any("[W502]" in w and "bursthf_3_1" in w for w in caught)
    assert seg["pulses"]["steps"] == {c: REPEATS for c in CONDITIONS}


def test_contacts_2_to_4_of_both_leads_are_out(made_up):
    _, _, _, result, _ = made_up
    evoked = result["segments"]["crosstalk"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]["single_1"]
    used = {c for name in evoked.ch_names for c in name.replace("-", "_").split("_") if c.startswith("c")}
    assert used and not used & {"c2", "c3", "c4", "c234"}


def test_measures_say_which_lead_fires(made_up):
    _, _, _, result, _ = made_up
    m = result["measures"]
    assert set(m["channel"]) == {f"lead{lead}_c{a}-lead{lead}_c{b}" for lead in (1, 2)
                                 for a, b in ((6, 5), (7, 6), (5, 7), (8, 567))}
    single_1 = m[m["condition"] == "single_1"].set_index("channel")
    assert single_1.loc["lead1_c6-lead1_c5", "lead_fires"] and not single_1.loc["lead2_c6-lead2_c5", "lead_fires"]
    assert set(m.loc[m["condition"] == "pp17_3", "lead_fires"]) == {True}
    assert set(m["target"]) == {"stn", "gpi"}


def test_the_made_up_erna_is_found_on_the_lead_that_fires(made_up):
    _, _, _, result, _ = made_up
    m = result["measures"].set_index(["condition", "channel"])
    #the made-up ERNA rings at 300 Hz on lead 1 for voice A and on lead 2 for voice B
    for condition, channel in (("single_1", "lead1_c7-lead1_c6"), ("single_2", "lead2_c7-lead2_c6"),
                               ("single_5", "lead1_c8-lead1_c567"), ("single_5", "lead2_c8-lead2_c567")):
        assert m.loc[(condition, channel), "freq"] == pytest.approx(ERNA["freq_hz"], rel=0.1), (condition, channel)


def test_check_block_agrees(made_up):
    path, cases, _, _, _ = made_up
    report = check_block(path, cases)
    assert (report["status"], report["profile"]) == ("ready", "crosstalk")
    assert report["pulses"] == {"events": len(np.unique(made_up[2]["rows"]["time"])), "steps": len(CONDITIONS) * REPEATS,
                                "complete": True}


def test_the_block_file_round_trips(made_up, tmp_path):
    _, _, _, result, _ = made_up
    back = read_block(write_block(result, tmp_path / "b.h5"))
    assert back["provenance"]["profile"] == "crosstalk" and back["status"] == "done"
    assert back["segments"]["crosstalk"]["counts"]["dbs_bipolar"]["pp17_3"] == (REPEATS, REPEATS)


def test_a_table_off_the_sequence_is_refused(made_up, monkeypatch):
    path, cases, _, _, _ = made_up
    monkeypatch.setattr(crosstalk, "SEQUENCE", list(reversed(CONDITIONS * REPEATS)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, cases, profile="crosstalk")
    assert (result["status"], result["code"]) == ("refused", "E119") and "step 1 is" in result["reason"]
    assert check_block(path, cases)["code"] == "E119"


def test_other_stim_contacts_are_refused(made_up, tmp_path):
    path, _, _, _, _ = made_up
    cases = _cases(tmp_path / "cases", stim_contacts="DBS1 234")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert run_block(path, cases, profile="crosstalk")["code"] == "E108"


@pytest.fixture(scope="module")
def version_6(tmp_path_factory, sequence):
    folder = tmp_path_factory.mktemp("crosstalk6")
    path = folder / "crosstalk.h5"
    make_crosstalk_block(path, CONDITIONS[:3], 2, clean_version=6)
    return path, folder


def test_a_version_6_file_takes_its_bad_channels_from_the_table(version_6, monkeypatch):
    path, folder = version_6
    monkeypatch.setattr(crosstalk, "SEQUENCE", CONDITIONS[:3] * 2)
    cases = _cases(folder / "cases", dnu_rows=(("crosstalk", "ecog_a4"), ("*", "muscle_2")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_block(path, cases, profile="crosstalk")
    assert result["status"] == "done" and result["run"]["input_clean_version"] == 6
    assert not any("no do-not-use flags" in str(w.message) for w in caught)
    ecog = result["segments"]["crosstalk"]["cleaned"]["ecog_bipolar"]["not_deartifacted"]["single_1"]
    assert not any("ecog_a4" in name for name in ecog.ch_names)
    assert crosstalk.table_bads(cases, "SYNTHETIC", "stage1", "crosstalk") == ({"ecog_a4"}, {2}, True)


def test_a_version_6_file_without_a_row_warns_and_without_the_table_is_refused(version_6, monkeypatch, tmp_path):
    path, _ = version_6
    monkeypatch.setattr(crosstalk, "SEQUENCE", CONDITIONS[:3] * 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_block(path, _cases(tmp_path / "a", dnu_rows=(("other_block", "ecog_a1"),)), profile="crosstalk")
    assert result["status"] == "done" and any("[W104]" in str(w.message) for w in caught)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(tmp_path / "b", dnu_rows=None), profile="crosstalk")
    assert result["code"] == "E106" and "dnu_channels.csv" in result["reason"]


@pytest.mark.parametrize("version, cohort, stage, block, expected", [
    (6, "uh", "stage1", "crosstalk", True),
    (6, "uh", "stage1", "increment1_depth1", True),
    (6, "UH", "stage2", "contact2", True),
    (6, "synthetic", "stage1", "increment1_depth1", True),
    (6, "uh", "", "increment1_depth1", False),
    (6, "ug", "stage1", "increment1_depth1", False),
    (6, "motif", "stage1", "run-1", False),
    (5, "uh", "stage1", "increment1_depth1", False),
    (8, "uh", "stage1", "increment1_depth1", False),
    (7, "ug", "stage1", "increment1_depth1", True),
])
def test_only_uh_stage_1_and_2_files_may_be_version_6(tmp_path, version, cohort, stage, block, expected):
    #the UH copies on Box are version 6; every other cohort, and every other version than 7, needs cleaning again
    from preprocess_dbs.check import readable
    import h5py
    path = tmp_path / "x.h5"
    with h5py.File(path, "w") as f:
        f.attrs["clean_version"] = version
        info = f.create_group("info")
        for key, value in (("block", block), ("cohort", cohort), ("stage", stage), ("subject", "uh9")):
            info.attrs[key] = value
    assert readable(path) is expected


def test_trim_reference_and_detrend_name():
    assert [crosstalk.trim_reference(x) for x in ("single_5", "pp17_3", "pp17_4", "burstlf_3_2", "bursthf_4_3")] == \
        ["single_5", "single_1", "single_2", "single_2", "single_2"]
    assert [crosstalk.detrend_name(x) for x in ("bursthf_1_9", "bursthf_1_10", "bursthf_3_19", "bursthf_3_20",
                                                "pp1_5")] == ["burst_1", "bursthf_1_10", "burst_1", "bursthf_3_20",
                                                              "pp1_5"]


@pytest.mark.parametrize("table", ["empty", "missing", "nan_time"])
def test_a_stim_table_that_cannot_be_read_is_refused(made_up, tmp_path, table):
    import h5py
    import shutil
    path, cases, _, _, _ = made_up
    copy = tmp_path / "crosstalk.h5"
    shutil.copy(path, copy)
    with h5py.File(copy, "a") as f:
        if table == "missing":
            del f["stim"]["amplitude_ua"]
        elif table == "nan_time":
            time = f["stim"]["time"][:]
            time[3] = np.nan
            f["stim"]["time"][...] = time
        else:
            for name in list(f["stim"]):
                data = f["stim"][name][:0]
                del f["stim"][name]
                f["stim"].create_dataset(name, data=data, maxshape=(None,))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(copy, cases, profile="crosstalk")
    assert (result["status"], result["code"]) == ("refused", "E119"), result["reason"]


def test_the_run_keeps_w104_in_its_report_and_block_file(version_6, monkeypatch, tmp_path):
    #a run hides warnings as it goes: a block whose bad channels aren't known must still say so where it's read later
    from preprocess_dbs.block_file import read_block
    from preprocess_dbs.run import run_one
    path, _ = version_6
    monkeypatch.setattr(crosstalk, "SEQUENCE", CONDITIONS[:3] * 2)
    cases = _cases(tmp_path / "a", dnu_rows=(("other_block", "ecog_a1"),))
    row = run_one(path, cases, tmp_path / "out", code={"commit": "abc123", "release": "preliminary"})
    assert row["status"] == "done" and "W104" in row["warnings"].split("; ")
    assert read_block(row["output"])["provenance"]["warnings"] == row["warnings"]


def _two_lead_single(fs, peak_ms):
    #one single_1 average: two bipolar pairs per lead, an artifact spike at peak_ms[lead] on each, a slow wave after
    names = ["lead1_c6-lead1_c5", "lead1_c7-lead1_c6", "lead2_c6-lead2_c5", "lead2_c7-lead2_c6"]
    times = np.arange(-round(0.002 * fs), round(0.050 * fs)) / fs
    rng = np.random.default_rng(0)
    data = []
    for k, name in enumerate(names):
        at = peak_ms[name[:5]] / 1000
        spike = 2e-3 * np.exp(-0.5 * ((times - at) / 0.00008) ** 2)
        wave = 5e-5 * np.sin(2 * np.pi * 300 * times) * np.exp(-times / 0.01) * (times > 0.002)
        data.append(spike + wave + 2e-6 * rng.standard_normal(len(times)) + 1e-6 * k)
    info = mne.create_info(names, fs, "dbs")
    return {"single_1": mne.EvokedArray(np.array(data), info, tmin=times[0], nave=3, comment="single_1")}


def test_each_lead_is_trimmed_on_its_own():
    #her postprocess.m:424-465 cuts each location to its own shortest: a lead whose artifact peaks later (lead 2 here,
    #not stimulated in single_1) mustn't shorten the other lead
    fs = 24414.0625
    both = crosstalk.clean_crosstalk(_two_lead_single(fs, {"lead1": 0.3, "lead2": 3.0}), fs)
    alone = _two_lead_single(fs, {"lead1": 0.3, "lead2": 3.0})
    alone = {c: e.copy().pick(["lead1_c6-lead1_c5", "lead1_c7-lead1_c6"]) for c, e in alone.items()}
    lead1 = crosstalk.clean_crosstalk(alone, fs)["not_deartifacted"]["single_1"].data
    data = both["not_deartifacted"]["single_1"].data
    finite = np.isfinite(data).sum(axis=1)
    assert finite[0] == finite[1] == lead1.shape[1] > finite[2] == finite[3] #lead 2 ends earlier: a NaN tail
    np.testing.assert_allclose(data[:2, :lead1.shape[1]], lead1)
    assert np.isnan(data[2:, finite[2]:]).all()


def test_a_lead_that_cannot_be_trimmed_is_left_out_alone_with_a_warning(monkeypatch):
    #a lead whose single peaks on the alignment window's first sample would start its trim before the epoch: its rows
    #become NaN with the reason and warning W501, as stage 1; the other lead is kept
    from preprocess_dbs import deartifact, errors
    real = deartifact._measure_shift

    def lead2_on_the_first_sample(x, y, fs):
        r = list(real(x, y, fs))
        if r[1] > 40: #lead 2's peak (3 ms, sample 74 of the window here); lead 1's sits near sample 8
            r[1] = 0.0
        return tuple(r)
    monkeypatch.setattr(deartifact, "_measure_shift", lead2_on_the_first_sample)
    fs = 24414.0625
    with pytest.warns(errors.ChannelsLeftOut, match=r"\[W501\] not_deartifacted single_1: lead2_c6-lead2_c5: its lead2"):
        out = crosstalk.clean_crosstalk(_two_lead_single(fs, {"lead1": 0.3, "lead2": 3.0}), fs)
    data = out["not_deartifacted"]["single_1"].data
    assert np.isfinite(data[:2]).any(axis=1).all() and np.isnan(data[2:]).all()
    assert set(out["left_out"]["not_deartifacted"]["single_1"]) == {"lead2_c6-lead2_c5", "lead2_c7-lead2_c6"}
