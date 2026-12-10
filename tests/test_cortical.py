"""The cortical-stimulation path (MOTIF and DLPFC) on made-up triplet recordings with a known ERNA and artifact"""
import h5py
import numpy as np
import pandas as pd
import pytest

from preprocess_dbs import cortical, errors
from preprocess_dbs.block_file import read_block, write_block
from preprocess_dbs.check import check_block
from preprocess_dbs.pipeline import run_block
from preprocess_dbs.testing import ERNA, make_cortical_block

pytest.importorskip("analyze_dbs") #run_cortical measures with analyze_dbs.erna


def _cases(folder, study_id="MOTIF1", run_id="run-synthetic", listed=True):
    folder.mkdir(exist_ok=True)
    pd.DataFrame([{"study_id": study_id, "run_id": run_id, "disposition": "candidate stimulation"}]).to_csv(
        folder / "motif_runs.csv", index=False)
    rows = [{"study_id": study_id, "run_id": run_id, "stage": "stage2", "site": "M1", "recording_target": "STN"}]
    pd.DataFrame(rows if listed else [], columns=list(rows[0])).to_csv(folder / "motif_run_table.csv", index=False)
    return folder


@pytest.fixture(scope="module", params=[50000.0, 10000.0], ids=["50kHz", "10kHz"])
def made(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp(f"cortical{int(request.param)}")
    truth = make_cortical_block(folder / "run.h5", fs=request.param)
    cases = _cases(folder / "cases")
    return truth, folder / "run.h5", cases, run_block(folder / "run.h5", cases, "cortical")


def test_probe_rows_keeps_clear_third_pulses_inside_the_recording():
    times = np.array([0.0, 0.02, 0.04, 0.08, 0.1, 0.12, 0.3, 0.32, 0.34, 0.5, 0.52, 0.54])
    labels = ["group3_1", "group3_2", "group3_3"] * 4
    rows, dropped = cortical.probe_rows(times, labels, duration_s=0.58)
    #row 2: next pulse 40 ms later (too soon); row 5: kept; row 8: kept; row 11: epoch runs to 0.54 + 0.051 > 0.58
    assert rows.tolist() == [5, 8]
    assert dropped == {"next pulse too soon": 1, "epoch outside the recording": 1}


def test_probe_windows_split_at_long_pauses_and_stay_inside():
    windows = cortical.probe_windows([0.1, 0.3, 5.0, 5.2], duration_s=5.25)
    assert [(round(a, 3), round(b, 3), part.tolist()) for a, b, part in windows] == [
        (0.0, 0.42, [0, 1]), (4.8, 5.25, [2, 3])]
    assert cortical.probe_windows([], 1.0) == []


def test_check_says_ready_with_the_probes(made):
    truth, path, cases, _ = made
    report = check_block(path, cases)
    assert (report["status"], report["code"], report["profile"]) == ("ready", None, "cortical")
    assert report["pulses"]["markers"] == len(truth["times"]) and report["pulses"]["probes"] == len(truth["probes"])


def test_run_finds_the_artifact_peak_and_averages_every_probe(made):
    truth, _, _, result = made
    assert result["status"] == "done", result["reason"]
    assert result["block"]["stim_site"] == "M1" and result["block"]["target1"] == "STN"
    segment = result["segments"]["M1"]
    #time 0 is the artifact's positive peak, 0.9 ms after the pulse, on a whole sample at both rates
    assert segment["pulses"]["lag_ms"] == pytest.approx(truth["artifact_peak_s"] * 1000)
    assert segment["pulses"]["lag_clear"] and segment["pulses"]["probes"] == len(truth["probes"])
    n = len(truth["probes"])
    assert segment["counts"]["dbs_bipolar"] == {"group3_3": (n, n)}
    evoked = segment["cleaned"]["dbs_bipolar"]["not_deartifacted"]["group3_3"]
    assert evoked.times[0] == pytest.approx(-0.002, abs=1 / truth["fs"]) and np.isfinite(evoked.data).all()
    assert segment["cleaned"]["dbs_bipolar"]["deartifacted"] is None


def test_measures_find_the_made_up_erna(made):
    truth, _, _, result = made
    m = result["measures"].set_index("channel")
    assert len(m) == 21 and (m["condition"] == "group3_3").all()
    w = truth["weights"]
    #the ERNA starts 3 ms after the pulse, so 2.1 ms after time 0; the 3 ms cut drops its first crest, and its first
    #trough (3 / 4 of a 300 Hz cycle in) comes 4.6 ms after time 0
    onset_ms = ERNA["latency_ms"] - truth["artifact_peak_s"] * 1000
    period_ms = 1000 / ERNA["freq_hz"]
    trough_ms, crest_ms = 0.75 * period_ms, 1.25 * period_ms
    decay = np.exp(-trough_ms / ERNA["tau_ms"]) + np.exp(-crest_ms / ERNA["tau_ms"])
    for pair in ("lead1_c3-lead1_c2", "lead1_c5-lead1_c2", "lead1_c8-lead1_c1"):
        a, b = pair.split("-")
        row = m.loc[pair]
        assert row["freq"] == pytest.approx(ERNA["freq_hz"], rel=0.05)
        assert row["latencies_1"] == pytest.approx(onset_ms + trough_ms, abs=0.15)
        assert row["amplitudes_1"] == pytest.approx((w[a] - w[b]) * ERNA["amplitude_v"] * decay, rel=0.08)


def test_the_block_file_round_trip(made, tmp_path):
    _, _, _, result = made
    back = read_block(write_block(result, tmp_path / "b.h5"))
    assert back["status"] == "done" and back["block"]["stim_site"] == "M1"
    condition = back["segments"]["M1"]["outputs"]["dbs_bipolar"]["not_deartifacted"]["conditions"]["group3_3"]
    evoked = result["segments"]["M1"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]["group3_3"]
    assert np.allclose(condition["data"], evoked.data) and list(condition["channels"]) == evoked.ch_names
    analysis = pytest.importorskip("analyze_dbs.blocks")
    assert analysis.read_block(tmp_path / "b.h5")["segments"]["M1"]["counts"]["dbs_bipolar"]["group3_3"] == (20, 20)


def test_an_unmarked_artifact_fails_the_audit(tmp_path):
    make_cortical_block(tmp_path / "run.h5", n_trains=1, triplets=4)
    with h5py.File(tmp_path / "run.h5", "r+") as f:
        keep = np.ones(len(f["stim/time"]), dtype=bool)
        keep[4] = False #a pulse whose marker was lost
        for name in list(f["stim"]):
            data = f["stim"][name][:][keep]
            del f["stim"][name]
            f["stim"].create_dataset(name, data=data)
    cases = _cases(tmp_path / "cases")
    assert check_block(tmp_path / "run.h5", cases)["code"] == "E117"
    result = run_block(tmp_path / "run.h5", cases, "cortical")
    assert (result["status"], result["code"], result["segments"]) == ("refused", "E117", {})


def test_a_run_missing_from_the_run_table_is_refused(tmp_path):
    make_cortical_block(tmp_path / "run.h5", n_trains=1, triplets=4)
    result = run_block(tmp_path / "run.h5", _cases(tmp_path / "cases", listed=False), "cortical")
    assert (result["status"], result["code"]) == ("refused", "E106")
    with pytest.raises(errors.NotInCaseTable, match="listed 0 times"):
        cortical.run_table_row(tmp_path / "cases", "MOTIF1", "run-synthetic")


def test_a_run_with_several_group_rows_reads_as_one(tmp_path):
    rows = [{"study_id": "S1", "run_id": "R1", "site": "M1", "stage": "postDBS", "group_type": g, "probes": p}
            for g, p in (("1 pulse", "5"), ("3 pulses at 20 ms", "96"))]
    pd.DataFrame(rows).to_csv(tmp_path / "motif_run_table.csv", index=False)
    assert cortical.run_table_row(tmp_path, "S1", "R1")["probes"] == "96"
    rows[1]["site"] = "DLPFC"
    pd.DataFrame(rows).to_csv(tmp_path / "motif_run_table.csv", index=False)
    with pytest.raises(errors.NotInCaseTable, match="disagree on site"):
        cortical.run_table_row(tmp_path, "S1", "R1")


def test_probe_rows_edges():
    labels = ["group3_1", "group3_2", "group3_3", "group3_1"]
    #a next pulse exactly 50 ms later passes (0.30 - 0.25 is 49.999... ms in floating point)
    rows, _ = cortical.probe_rows([0.21, 0.23, 0.25, 0.30], labels, duration_s=1.0)
    assert rows.tolist() == [2]
    #an epoch (1 ms lag + 50 ms) ending exactly at the recording's end is dropped: to_mne reads whole samples only
    rows, dropped = cortical.probe_rows([0.21, 0.23, 0.25], labels[:3], duration_s=0.301)
    assert rows.tolist() == [] and dropped == {"epoch outside the recording": 1}
    #the recording's start is the stream's start, not 0
    rows, dropped = cortical.probe_rows([0.21, 0.23, 0.25], labels[:3], duration_s=1.0, start_s=0.249)
    assert rows.tolist() == [] and dropped == {"epoch outside the recording": 1}
    assert cortical.probe_windows([1.0], 2.0, start_s=0.9)[0][0] == 0.9


def test_a_lead_with_no_usable_pair_is_refused_by_check_and_run(tmp_path):
    make_cortical_block(tmp_path / "run.h5", n_trains=1, triplets=4)
    with h5py.File(tmp_path / "run.h5", "r+") as f:
        dnu = f["streams/lead/channel_dnu"]
        dnu[...] = np.ones(dnu.shape, dtype=np.int8)
        dnu[0] = 0
    cases = _cases(tmp_path / "cases")
    assert check_block(tmp_path / "run.h5", cases)["code"] == "E302"
    assert run_block(tmp_path / "run.h5", cases, "cortical")["code"] == "E302"


def test_a_case_rows_table_reaches_the_block_file(tmp_path):
    make_cortical_block(tmp_path / "run.h5", n_trains=1, triplets=4)
    cases = _cases(tmp_path / "cases")
    from pathlib import Path
    table = pd.read_csv(Path(__file__).resolve().parents[1] / "examples" / "case_rows.csv", dtype=str,
                        keep_default_na=False)
    table.loc[0, ["study_id", "run_id"]] = ["MOTIF1", "run-synthetic"]
    table.to_csv(cases / "case_rows.csv", index=False)
    result = run_block(tmp_path / "run.h5", cases, "cortical")
    assert result["status"] == "done" and result["block"]["lead_model"] == "medtronic_sensight_8"
    back = read_block(write_block(result, tmp_path / "b.h5"))
    assert "recording_side=inferred" in back["block"]["case_status"]
    import json
    analysis = pytest.importorskip("analyze_dbs.blocks")
    row = json.loads(analysis.read_block(tmp_path / "b.h5")["block"]["case_row"])
    assert row["recording_side"] == ["right", "inferred"] and row["notes"].startswith("side from")


def test_run_one_keeps_the_ecog_of_a_cortical_run(made, tmp_path):
    #a cortical run's response is read on the ECoG strip too: its block file holds every output
    from preprocess_dbs.run import run_one
    _, path, cases, _ = made
    row = run_one(path, cases, tmp_path / "out", code={"commit": "test", "release": "dev"})
    assert row["status"] == "done", row
    outputs = read_block(row["output"])["segments"]["M1"]["outputs"]
    assert set(outputs) == {"dbs_bipolar", "dbs_commonavg", "ecog_bipolar", "ecog_commonavg"}
    assert outputs["ecog_bipolar"]["not_deartifacted"]["status"] == "ok"


def test_the_outputs_written_enter_the_fingerprint(monkeypatch):
    from preprocess_dbs import run
    facts = {"subject": "MOTIF1", "block": "run-synthetic"}
    before = run.config_hash("cortical", None, None, facts)
    other = run.config_hash("stage1", None, None, facts)
    monkeypatch.setitem(run.WRITTEN_OUTPUTS, "cortical", ("dbs_bipolar",))
    assert run.config_hash("cortical", None, None, facts) != before
    assert run.config_hash("stage1", None, None, facts) == other
