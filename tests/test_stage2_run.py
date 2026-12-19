"""The stage 2 path through run_block (stage2.run_stage2, unit E3) on made-up UH stage 2 recordings"""
import warnings

import numpy as np
import pandas as pd
import pytest

from preprocess_dbs import errors, stage2
from preprocess_dbs.block_file import read_block, write_block
from preprocess_dbs.check import check_block, readable
from preprocess_dbs.pipeline import run_block
from preprocess_dbs.testing import erna, make_stage2_block

pytest.importorskip("analyze_dbs.erna") #run_block's import check


def _cases(folder, subject, block, contacts, leads="1"):
    folder.mkdir(exist_ok=True)
    pd.DataFrame([{"study_id": subject, "block": block, "stage": "stage2", "target": "STN", "leads_in_place": leads,
                   "stim_contacts": contacts, "status": "match"}]).to_csv(folder / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": subject, "target1": "STN", "target2": "GPi" if leads == "2" else "",
                   "lead_model": "medtronic_directional_8"}]).to_csv(folder / "cases.csv", index=False)
    pd.DataFrame([{"study_id": subject, "stage": "stage2", "block": block, "channel": ""}]).to_csv(
        folder / "dnu_channels.csv", index=False)
    return folder


def _run(path, cases):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_block(path, cases, "stage2")


@pytest.fixture(scope="module")
def one_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("s2")
    made = make_stage2_block(folder / "contact2.h5", reps=3)
    cases = _cases(folder / "cases", "SYN2", "contact2", "2")
    return _run(folder / "contact2.h5", cases), made, folder, cases


def test_a_one_run_file_is_averaged_and_de_artifacted(one_run):
    r, _, _, _ = one_run
    assert (r["status"], r["code"]) == ("done", None) and list(r["segments"]) == ["stim2"]
    seg = r["segments"]["stim2"]
    bip = seg["cleaned"]["dbs_bipolar"]
    names = bip["not_deartifacted"]["single"].ch_names
    #contact 2 was stimulated: no pair holds it; her order, her sign
    assert names[:3] == ["lead1_c3-lead1_c4", "lead1_c5-lead1_c6", "lead1_c6-lead1_c7"]
    assert not any("_c2-" in n or n.endswith("_c2") for n in names) and "lead1_c8-lead1_c567" in names
    assert bip["status"] == {"not_deartifacted": "ok", "deartifacted": "ok"}
    assert seg["counts"]["dbs_bipolar"]["single"] == (3, 3) and seg["counts"]["dbs_bipolar"]["probe_19"] == (2, 2)
    #hers leaves the uh3 pairs at 20 and 25 ms out of the de-artifacted output
    assert "pair_isi20" in bip["not_deartifacted"] and "pair_isi20" not in bip["deartifacted"]
    assert set(bip["left_out"]["deartifacted"]) == {"pair_isi20", "pair_isi25"}
    assert r["measures"].empty #the stage 2 measure window isn't chosen
    car = seg["cleaned"]["dbs_commonavg"]["not_deartifacted"]["single"].ch_names
    assert car == [f"lead1_c{k}-avg" for k in (1, 3, 4, 5, 6, 7, 8)]


def test_the_single_average_holds_the_made_up_erna(one_run):
    r, _, _, _ = one_run
    ev = r["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]["single"]
    i = ev.ch_names.index("lead1_c3-lead1_c4")
    t = ev.times
    on = (t > 0.005) & (t < 0.02)
    truth = (3 / 8 - 4 / 8) * erna(t[on])
    got = ev.data[i, on]
    assert got - got.mean() == pytest.approx(truth - truth.mean(), abs=2e-6)


def test_the_block_file_round_trip_and_check_block(one_run, tmp_path):
    r, _, folder, cases = one_run
    from preprocess_dbs.run import WRITTEN_OUTPUTS
    out = write_block(r, tmp_path / "b.h5", outputs=WRITTEN_OUTPUTS["stage2"])
    back = read_block(out)
    assert back["provenance"]["profile"] == "stage2" and back["provenance"]["input_clean_version"] == 6
    assert set(back["segments"]["stim2"]["outputs"]) == {"dbs_bipolar", "dbs_commonavg"}
    assert readable(folder / "contact2.h5") #version 6, UH stage 2
    report = check_block(folder / "contact2.h5", cases)
    assert report["status"] == "ready" and report["pulses"]["usable_runs"] == [1]


def test_six_runs_map_to_the_listed_contacts_in_order(tmp_path):
    make_stage2_block(tmp_path / "stage2_lead1.h5", reps=1, runs=6, block="stage2_lead1")
    r = _run(tmp_path / "stage2_lead1.h5", _cases(tmp_path / "c", "SYN2", "stage2_lead1", "2-3-4-5-6-7"))
    assert r["status"] == "done" and list(r["segments"]) == [f"stim{k}" for k in range(2, 8)]
    assert [s["run"] for s in r["segments"].values()] == [1, 2, 3, 4, 5, 6]
    names = r["segments"]["stim5"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]["single"].ch_names
    assert not any("_c5" in n.replace("_c567", "") for n in names) and "lead1_c2-lead1_c3" in names
    wrong = _run(tmp_path / "stage2_lead1.h5", _cases(tmp_path / "c2", "SYN2", "stage2_lead1", "2-3-4"))
    assert (wrong["status"], wrong["code"]) == ("refused", "E108") and "6 run(s)" in wrong["reason"]


def test_no_single_gives_no_de_artifacted_branch_but_her_uh3002_stand_in_does(tmp_path):
    make_stage2_block(tmp_path / "contact3.h5", reps=2, singles=False, block="contact3", subject="SYN3")
    r = _run(tmp_path / "contact3.h5", _cases(tmp_path / "c", "SYN3", "contact3", "3"))
    assert r["status"] == "partial" and "no single average" in r["reason"]
    assert r["segments"]["stim3"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]
    make_stage2_block(tmp_path / "u.h5", reps=2, singles=False, block="contact3", subject="uh3002")
    r = _run(tmp_path / "u.h5", _cases(tmp_path / "c2", "uh3002", "contact3", "3"))
    assert r["status"] == "done"
    assert r["segments"]["stim3"]["cleaned"]["dbs_bipolar"]["single"] == "probe_19"


@pytest.mark.parametrize("subject", ["uh3013", "uh3014", "uh3017", "uh3021", "UH3024 "])
def test_the_2376_pulse_patients_use_probe_19_as_the_single(tmp_path, subject):
    #Garrett 2026-12-19: the 2376-pulse protocol has no single, so these five get her uh3002 stand-in
    make_stage2_block(tmp_path / "u.h5", reps=2, singles=False, block="contact3", subject=subject)
    r = _run(tmp_path / "u.h5", _cases(tmp_path / "c", subject, "contact3", "3"))
    assert r["status"] == "done"
    assert r["segments"]["stim3"]["cleaned"]["dbs_bipolar"]["single"] == "probe_19"


def test_refusals(tmp_path):
    make_stage2_block(tmp_path / "erp.h5", reps=1, block="erp")
    r = _run(tmp_path / "erp.h5", _cases(tmp_path / "c", "SYN2", "erp", "3+ patch-"))
    assert (r["status"], r["code"]) == ("refused", "E108")
    #a blank: each run's contact from its flat contact, and here none reads flat
    make_stage2_block(tmp_path / "dbs1.h5", reps=1, block="dbs1", leads=2, runs=2)
    r = _run(tmp_path / "dbs1.h5", _cases(tmp_path / "c2", "SYN2", "dbs1", "", leads="2"))
    assert (r["status"], r["code"]) == ("refused", "E108") and "reads flat" in r["reason"]


def test_stim_plan():
    assert stage2.stim_plan("contact4", {"stim_contacts": "4", "leads_in_place": "1"}, 1) == (1, [4])
    assert stage2.stim_plan("dbs2_5", {"stim_contacts": "5", "leads_in_place": "2"}, 1) == (2, [5])
    assert stage2.stim_plan("stage2_lead2", {"stim_contacts": "2-3", "leads_in_place": "2"}, 2) == (2, [2, 3])
    with pytest.raises(errors.StimContactsNotHandled, match="doesn't say"):
        stage2.stim_plan("STN", {"stim_contacts": "2", "leads_in_place": "2"}, 1)


def test_rereference_both_leads_her_sign_and_the_common_average():
    names = [f"lead{lead}_c{k}" for lead in (1, 2) for k in range(1, 9) if (lead, k) != (2, 3)]
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, (len(names), 50))
    row = dict(zip(names, data))
    out = stage2.rereference_stage2(data, names, stim_lead=2)
    bip, bnames = out["dbs_bipolar"]
    #lead 2 (stimulated, contact 3 out) first: no 234 ring there, so no 1_234 or 567_234 pair
    assert bnames[0] == "lead2_c4-lead2_c2" and "lead2_c1-lead2_c234" not in bnames
    assert "lead1_c1-lead1_c234" in bnames and bnames.index("lead1_c2-lead1_c3") > bnames.index("lead2_c8-lead2_c567")
    assert bip[bnames.index("lead1_c2-lead1_c3")] == pytest.approx(row["lead1_c2"] - row["lead1_c3"])
    ring = np.mean([row[f"lead1_c{k}"] for k in (2, 3, 4)], axis=0)
    assert bip[bnames.index("lead1_c1-lead1_c234")] == pytest.approx(row["lead1_c1"] - ring)
    car, cnames = out["dbs_commonavg"]
    assert cnames[0] == "lead2_c1-avg" and len(cnames) == len(names)
    assert car[cnames.index("lead1_c4-avg")] == pytest.approx(row["lead1_c4"] - data.mean(axis=0))
    per_lead = stage2.rereference_stage2(data, names, stim_lead=1, commonavg="lead")["dbs_commonavg"]
    lead1 = np.mean([row[f"lead1_c{k}"] for k in range(1, 9)], axis=0)
    assert per_lead[0][per_lead[1].index("lead1_c4-avg")] == pytest.approx(row["lead1_c4"] - lead1)


def test_done_needs_every_run_and_the_notes_say_what_was_left_out(one_run, tmp_path):
    r, _, _, _ = one_run
    notes = r["block"]["segment_notes"]
    assert notes.startswith("stim2: run 1, single single") and "pair_isi20" in notes
    #a file whose second run is cut short of the protocol: the first is kept, the file is partial
    made = make_stage2_block(tmp_path / "x.h5", reps=1, runs=2, block="stage2_lead1")
    import h5py
    with h5py.File(tmp_path / "x.h5", "a") as f:
        t = f["stim/time"][:]
        keep = np.ones(len(t), bool)
        keep[np.flatnonzero(made["runs"] == 1)[5]] = False #a missing marker in run 2
        for key in list(f["stim"]):
            values = f["stim"][key][:][keep]
            del f["stim"][key]
            f["stim"].create_dataset(key, data=values)
    r = _run(tmp_path / "x.h5", _cases(tmp_path / "c", "SYN2", "stage2_lead1", "2-3"))
    assert r["status"] == "partial" and "run 2 not usable" in r["reason"] and list(r["segments"]) == ["stim2"]


def test_the_loudest_contact():
    data = np.zeros((3, 1000))
    for t in (100, 300, 500):
        data[1, t + 5] = 4.0
        data[2, t + 30] = 9.0 #after 0.5 ms (25 samples at 50 kHz): not the artifact
    assert stage2.loudest_contact(data, ["a", "b", "c"], [100, 300, 500], ["single"] * 3, 50000.0) == ("b", 4.0)
    assert stage2.loudest_contact(data, ["a", "b", "c"], [990], ["single"], 50000.0)[0] == ""
    assert stage2.same_row(2, 4) and stage2.same_row(5, 7) and not stage2.same_row(4, 7) and not stage2.same_row(1, 2)



def test_a_file_blocks_csv_doesnt_list_runs_on_its_flat_contacts(tmp_path):
    #7 UH studies have no stage 2 rows: the lead from the name's target, each run's contact from the one that reads flat
    make_stage2_block(tmp_path / "STN.h5", reps=2, block="STN", leads=2, runs=2, flat=(3, 6), noise_v=1e-9)
    cases = _cases(tmp_path / "c", "SYN2", "other", "2", leads="2")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = run_block(tmp_path / "STN.h5", cases, "stage2")
    assert r["code"] is None and list(r["segments"]) == ["stim3", "stim6"]
    assert r["block"]["stim_lead"] == "lead1" and r["block"]["listed"] is False
    assert sum(getattr(w.category, "code", "") == "W107" for w in caught) == 2
    notes = r["block"]["segment_notes"]
    assert notes.startswith("not in blocks.csv") and notes.count("stim contact read from its signal: c") == 2
    names = r["segments"]["stim3"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]["single"].ch_names
    assert not any("lead1_c3" in n.split("-") for n in names)


def test_flat_contact():
    sizes = {f"lead1_c{k}": v for k, v in zip(range(1, 9), [0.5, 0.01, 0.9, 1.0, 0.3, 0.4, 0.35, 0.2])}
    assert stage2.flat_contact(sizes, 1)[0] == 2
    #a dead or saturated contact that reads flat beside the stim contact: two flat ones, refused, do-not-use or not
    assert stage2.flat_contact({**sizes, "lead1_c8": 0.0}, 1, leave_out={"lead1_c8"})[0] is None
    assert stage2.flat_contact({**sizes, "lead1_c8": 0.0}, 1)[0] is None
    #a do-not-use contact doesn't set the loudest: c1 is 3% of c8 but 6% of the loudest usable contact
    odd = {f"lead1_c{k}": v for k, v in zip(range(1, 9), [0.06, 0.35, 0.4, 0.5, 0.6, 0.7, 1.0, 2.0])}
    assert stage2.flat_contact(odd, 1)[0] == 1
    assert stage2.flat_contact(odd, 1, leave_out={"lead1_c8"})[0] is None
    #a size that isn't a number: refused, whatever the order
    assert stage2.flat_contact({**sizes, "lead1_c7": float("nan")}, 1)[0] is None
    #nothing flat, or two near-flat contacts: refused
    assert stage2.flat_contact({**sizes, "lead1_c2": 0.2}, 1)[0] is None
    assert stage2.flat_contact({**sizes, "lead1_c8": 0.02}, 1)[0] is None
    assert stage2.flat_contact({k: 0.0 for k in sizes}, 1)[0] is None
    #another lead's contacts don't count
    assert stage2.flat_contact({**sizes, "lead2_c1": 0.0}, 1)[0] == 2


def test_stim_plan_reads_a_blank_and_the_targets():
    targets = {1: "STN", 2: "GPi"}
    assert stage2.stim_plan("Gpi", {"stim_contacts": "", "leads_in_place": "2"}, 3, targets) == (2, [None] * 3)
    assert stage2.stim_plan("STN", {"stim_contacts": "", "leads_in_place": "2"}, 1, targets) == (1, [None])
    assert stage2.stim_plan("GPi_DBS2", {"stim_contacts": "", "leads_in_place": "2"}, 1, targets) == (2, [None])
    with pytest.raises(errors.StimContactsNotHandled, match="doesn't say"):
        stage2.stim_plan("lfps", {"stim_contacts": "", "leads_in_place": "2"}, 1, targets)
    #one lead in: lead 1, whatever target the name holds; a name that says lead 2 is refused
    assert stage2.stim_plan("GPi", {"stim_contacts": "", "leads_in_place": "1"}, 1, targets) == (1, [None])
    with pytest.raises(errors.StimContactsNotHandled, match="one lead is in"):
        stage2.stim_plan("dbs2", {"stim_contacts": "", "leads_in_place": "1"}, 1, targets)


def test_artifact_sizes_never_read_sham_pulses():
    #0 uA singles make no artifact: with no stimulated single, the run's other stimulated pulses are read
    data = np.zeros((2, 2000))
    data[0, 100:103] = 1.0 #at the sham singles
    data[1, 1000:1003] = 1.0 #at the pairs
    sizes = stage2.artifact_sizes(data, ["lead1_c1", "lead1_c2"], [100, 1000], ["single_zero", "pp3"], 20000.0)
    assert sizes["lead1_c2"] == 1.0 and sizes["lead1_c1"] == 0.0
