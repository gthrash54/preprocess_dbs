"""suspect.suspect_contacts: flat and copied channels on made-up recordings"""
import h5py
import numpy as np

from preprocess_dbs.suspect import flag_text, suspect_contacts
from preprocess_dbs.testing import make_block, make_cortical_block


def _edit(path, stream, change):
    with h5py.File(path, "r+") as f:
        data = f["streams"][stream]["data"]
        x = data[:]
        change(x)
        data[...] = x


def test_a_clean_recording_has_no_flags(tmp_path):
    make_cortical_block(tmp_path / "r.h5", n_trains=1, triplets=4)
    assert suspect_contacts(tmp_path / "r.h5") == []


def test_a_copy_and_a_flat_channel_are_flagged(tmp_path):
    make_cortical_block(tmp_path / "r.h5", n_trains=1, triplets=4)
    rng = np.random.default_rng(1)

    def change(x):
        #dbs6 = dbs5 plus a little noise of its own (a short through some resistance), dbs8 held at zero
        x[5] = x[4] + rng.normal(0, 0.05e-6, x.shape[1])
        x[7] = 0.0
    _edit(tmp_path / "r.h5", "lead", change)
    flags = suspect_contacts(tmp_path / "r.h5")
    by = {(d["stream"], d["channel"]): d for d in flags}
    assert set(by) == {("lead", "dbs5"), ("lead", "dbs6"), ("lead", "dbs8")}
    assert by[("lead", "dbs5")]["flag"] == "copy" and by[("lead", "dbs5")]["with"] == ["dbs6"]
    assert by[("lead", "dbs5")]["ratio"] < 0.15
    assert by[("lead", "dbs8")]["flag"] == "flat" and by[("lead", "dbs8")]["ratio"] is None
    assert flag_text(flags).startswith("lead/dbs5 copy of dbs6 (")


def test_shared_reference_noise_alone_is_not_a_copy(tmp_path):
    #the same large noise on every channel (a noisy reference) makes every pair alike, so none stands out
    make_cortical_block(tmp_path / "r.h5", n_trains=1, triplets=4)

    def change(x):
        x += np.random.default_rng(3).normal(0, 20e-6, x.shape[1])[None, :]
    _edit(tmp_path / "r.h5", "lead", change)
    assert [d for d in suspect_contacts(tmp_path / "r.h5") if d["stream"] == "lead"] == []


def test_the_pulses_are_left_out(tmp_path):
    #make_block's TDT block has no noise: every channel is exact zeros outside its pulses' artifacts, so everything
    #is flat once the pulses are left out (the stim artifact alone would make every pair look alike)
    make_block(tmp_path / "b.h5", "tdt_increment", n_reps=2, n_bursts=1)
    flags = suspect_contacts(tmp_path / "b.h5")
    assert flags and all(d["flag"] == "flat" for d in flags)


def test_run_and_check_carry_the_flags(tmp_path):
    import pandas as pd
    from preprocess_dbs.block_file import read_block, write_block
    from preprocess_dbs.check import check_block, describe
    from preprocess_dbs.pipeline import run_block
    make_cortical_block(tmp_path / "r.h5", n_trains=1, triplets=4)
    _edit(tmp_path / "r.h5", "lead", lambda x: x.__setitem__(7, 0.0))
    cases = tmp_path / "cases"
    cases.mkdir()
    pd.DataFrame([{"study_id": "MOTIF1", "run_id": "run-synthetic", "disposition": "candidate stimulation"}]).to_csv(
        cases / "motif_runs.csv", index=False)
    pd.DataFrame([{"study_id": "MOTIF1", "run_id": "run-synthetic", "stage": "x", "site": "M1",
                   "recording_target": "STN"}]).to_csv(cases / "motif_run_table.csv", index=False)
    report = check_block(tmp_path / "r.h5", cases)
    assert [d["channel"] for d in report["suspect_contacts"]] == ["dbs8"]
    assert "suspect contacts (flags only, nothing dropped): lead/dbs8 flat" in describe(report)
    result = run_block(tmp_path / "r.h5", cases, "cortical")
    assert result["status"] == "done" and result["block"]["suspect_contacts"] == "lead/dbs8 flat"
    assert read_block(write_block(result, tmp_path / "b.h5"))["block"]["suspect_contacts"] == "lead/dbs8 flat"


def test_an_exact_copy_is_found_even_with_two_channels(tmp_path):
    make_cortical_block(tmp_path / "r.h5", n_trains=1, triplets=4)
    with h5py.File(tmp_path / "r.h5", "r+") as f:
        g = f["streams/emg"] #make it an lfp stream of 3 channels, two of them identical
        g.attrs["type"] = "lfp"
        x = g["data"][:]
        x[1] = x[0]
        g["data"][...] = x
    flags = [d for d in suspect_contacts(tmp_path / "r.h5") if d["stream"] == "emg"]
    assert [(d["channel"], d["flag"], d["ratio"]) for d in flags] == [("fdi", "copy", 0.0), ("ta", "copy", 0.0)]


def test_a_nan_channel_is_flagged_not_dropped_silently(tmp_path):
    make_cortical_block(tmp_path / "r.h5", n_trains=1, triplets=4)
    _edit(tmp_path / "r.h5", "lead", lambda x: x.__setitem__((2, 100), np.nan))
    assert [(d["channel"], d["flag"]) for d in suspect_contacts(tmp_path / "r.h5")] == [("dbs3", "not finite")]


def test_ecog_and_lead_in_one_stream_are_judged_apart(tmp_path):
    #a TDT ecos stream: lead channels 20x noisier than the ECoG. Judged together, the ECoG pairs would sit far below
    #the median of all pairs; judged apart, nothing is flagged
    make_block(tmp_path / "b.h5", "tdt_increment", n_reps=2, n_bursts=1, noise_v=1e-6)
    with h5py.File(tmp_path / "b.h5", "r+") as f:
        g = f["streams/ecos"]
        groups = [x.decode() for x in g["channel_group"][:]]
        x = g["data"][:]
        rng = np.random.default_rng(4)
        for k, grp in enumerate(groups):
            if grp.startswith("lead"):
                x[k] += rng.normal(0, 20e-6, x.shape[1]).astype(np.float32)
        g["data"][...] = x
    flags = [d for d in suspect_contacts(tmp_path / "b.h5") if d["flag"] == "copy"]
    #the stim contacts read exact zeros inside their segments only, so nothing here is flat over 20 s either
    assert flags == []


def test_a_failing_check_never_stops_a_run(tmp_path, monkeypatch):
    from preprocess_dbs import suspect

    def boom(path, do_not_use=None):
        raise MemoryError("made up")
    monkeypatch.setattr(suspect, "suspect_contacts", boom)
    assert suspect.safe_flag_text(tmp_path / "x.h5") == "suspect check failed: MemoryError: made up"
    #reading the do-not-use table is part of the diagnostic: its failure is reported too (here: no file to read)
    assert suspect.safe_flag_text(tmp_path / "x.h5", tmp_path).startswith("suspect check failed: ")
