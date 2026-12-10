"""
The cohort sweep (unit M7): for every family of recordings in analyze_dbs.coverage, a made-up file recorded that way,
for each of its cohorts, goes through run_one (check, run, block file) and ends in the outcome the row states: done
for a family with a built profile, refused with the row's code otherwise. test_coverage.py checks the profile choice
alone; this checks the whole path, so the coverage table can't claim a family runs when its run refuses or crashes
"""
import shutil
import warnings

import h5py
import pandas as pd
import pytest

from preprocess_dbs import crosstalk
from preprocess_dbs.block_file import read_block
from preprocess_dbs.check import _NOT_BUILT
from preprocess_dbs.run import run_one
from preprocess_dbs.testing import make_block, make_cortical_block, make_crosstalk_block, make_stage2_block

coverage = pytest.importorskip("analyze_dbs.coverage")
pytest.importorskip("analyze_dbs.erna") #the cortical and crosstalk paths measure with it

CODE = {"commit": "sweep", "release": "preliminary"}
XT_CONDITIONS = ["single_1", "single_2", "single_5", "pp17_3"]
#(family, cohort) cases, each with its own made-up file
CASES = [(row["family"], cohort) for row in coverage.COVERAGE for cohort in row["cohorts"]]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sweep")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(folder / "tdt.h5", n_reps=4, n_bursts=1, noise_v=1e-7)
        make_block(folder / "bv.h5", "brainvision", n_reps=4, n_bursts=1, noise_v=1e-7)
        make_cortical_block(folder / "cortical.h5", triplets=6)
        make_crosstalk_block(folder / "crosstalk.h5", XT_CONDITIONS, repeats=2)
        make_stage2_block(folder / "stage2.h5", reps=1)
    return folder


def _file(made, source, folder, cohort, stage, subject, block):
    #a copy of a made-up file, written as if recorded in another cohort
    path = folder / f"{cohort}_{block}.h5"
    shutil.copy(made / source, path)
    with h5py.File(path, "a") as f:
        f["info"].attrs.update({"cohort": cohort, "stage": stage, "subject": subject, "block": block})
    return path


def _increment_cases(folder, subject, block, stage="stage1", contacts="2-3-4"):
    folder.mkdir(exist_ok=True)
    pd.DataFrame([{"study_id": subject, "block": block, "stage": stage, "target": "STN", "leads_in_place": "1",
                   "stim_contacts": contacts, "status": "match"}]).to_csv(folder / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": subject, "target1": "STN", "target2": "",
                   "lead_model": "medtronic_directional_8"}]).to_csv(folder / "cases.csv", index=False)
    if stage == "stage2": #a version 6 file's do-not-use channels come from this table
        pd.DataFrame(columns=["study_id", "stage", "block", "channel"]).to_csv(folder / "dnu_channels.csv", index=False)
    return folder


def _crosstalk_cases(folder, subject):
    folder.mkdir(exist_ok=True)
    pd.DataFrame([{"study_id": subject, "block": "crosstalk", "stage": "stage1", "target": "STN+GPi",
                   "leads_in_place": "2", "stim_contacts": crosstalk.STIM_CONTACTS, "status": "match"}]
                 ).to_csv(folder / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": subject, "target1": "STN", "target2": "GPi",
                   "lead_model": "medtronic_directional_8"}]).to_csv(folder / "cases.csv", index=False)
    pd.DataFrame(columns=["study_id", "stage", "block", "channel"]).to_csv(folder / "dnu_channels.csv", index=False)
    return folder


def _motif_cases(folder, subject, run_id, disposition):
    folder.mkdir(exist_ok=True)
    pd.DataFrame([{"study_id": subject, "run_id": run_id, "disposition": disposition}]).to_csv(
        folder / "motif_runs.csv", index=False)
    pd.DataFrame([{"study_id": subject, "run_id": run_id, "stage": "stage2", "site": "M1",
                   "recording_target": "STN"}]).to_csv(folder / "motif_run_table.csv", index=False)
    return folder


@pytest.mark.parametrize("family, cohort", CASES, ids=[f"{f}-{c}" for f, c in CASES])
def test_each_family_ends_as_the_table_says(made, tmp_path, monkeypatch, family, cohort):
    row = next(r for r in coverage.COVERAGE if r["family"] == family)
    subject = f"{cohort.upper()}1"
    if row["profile"] == "crosstalk":
        monkeypatch.setattr(crosstalk, "SEQUENCE", XT_CONDITIONS * 2) #the made-up block runs this short sequence
        path = _file(made, "crosstalk.h5", tmp_path, cohort, "stage1", subject, "crosstalk")
        cases = _crosstalk_cases(tmp_path / "cases", subject)
    elif "motif_disposition" in row:
        path = _file(made, "cortical.h5", tmp_path, cohort, "", subject, "run-1")
        cases = _motif_cases(tmp_path / "cases", subject, "run-1", row["motif_disposition"])
    elif row["profile"] == "stage2": #the UH stage 2 protocol, one run on contact 2
        path = _file(made, "stage2.h5", tmp_path, cohort, "stage2", subject, "contact2")
        cases = _increment_cases(tmp_path / "cases", subject, "contact2", stage="stage2", contacts="2")
    elif row["stage"] == "stage1":
        path = _file(made, "tdt.h5", tmp_path, cohort, "stage1", subject, "increment1_depth1")
        cases = _increment_cases(tmp_path / "cases", subject, "increment1_depth1")
    else:
        path = _file(made, "bv.h5", tmp_path, cohort, row["stage"], subject, "contact2")
        cases = _increment_cases(tmp_path / "cases", subject, "contact2")
    result = run_one(path, cases, tmp_path / "out", code=CODE)
    built = row["profile"] is not None and row["profile"] not in _NOT_BUILT
    if built:
        assert (result["status"], result["code"]) == ("done", ""), result["reason"]
        block = read_block(result["output"])
        assert block["segments"] and block["provenance"]["profile"] == row["profile"]
    else:
        assert (result["status"], result["code"]) == ("refused", row["code"]), result["reason"]
