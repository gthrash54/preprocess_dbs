import h5py
import numpy as np
import pytest
from preprocess_dbs import errors
from preprocess_dbs.testing import make_block, erna, artifact, artifact_scale, ERNA, ARTIFACT_V
from preprocess_dbs.to_mne import to_mne
from preprocess_dbs.pulses import stim_times, classify_pulses
from preprocess_dbs.pipeline import segment_block, pair_gaps


@pytest.fixture(scope="module")
def tdt(tmp_path_factory):
    path = tmp_path_factory.mktemp("tdt") / "block.h5"
    return path, make_block(path, "tdt_increment")


@pytest.fixture(scope="module")
def bv(tmp_path_factory):
    path = tmp_path_factory.mktemp("bv") / "block.h5"
    return path, make_block(path, "brainvision")


def test_erna_by_hand():
    #zero before the 3 ms latency; first crest a quarter cycle in (1/1200 s at 300 Hz): 100 uV * exp(-0.8333/4)
    assert erna(np.array([0.0, 0.0029]))[0] == 0 and erna(np.array([0.0029]))[0] == 0
    assert erna(np.array([0.003 + 1 / 1200]))[0] == pytest.approx(100e-6 * np.exp(-(1 / 1.2) / 4))
    assert erna(np.array([0.003 + 0.0401]))[0] == 0 #cut after 40 ms
    assert ERNA == {"amplitude_v": 100e-6, "freq_hz": 300.0, "latency_ms": 3.0, "tau_ms": 4.0}


def test_artifact_by_hand():
    #-u/w * exp(0.5 - u^2 / 2w^2) with u = t - 1 ms and w = 0.1 ms: +ARTIFACT_V at 0.9 ms, 0 at 1 ms, -ARTIFACT_V at
    #1.1 ms; at the pulse itself u = -10 w, so exp(0.5 - 50) * 10, about 3e-21 of ARTIFACT_V
    assert artifact(np.array([0.0009, 0.001, 0.0011])) == pytest.approx([ARTIFACT_V, 0, -ARTIFACT_V])
    assert abs(artifact(np.array([0.0]))[0]) < 1e-18
    assert artifact_scale("lead1_c5") == pytest.approx(1.5)
    assert artifact_scale("ecog_a2") == pytest.approx(0.6)
    assert artifact_scale("ecog_p6") == pytest.approx(0.7)
    assert artifact_scale("emgg_1") == pytest.approx(0.1)


def test_tdt_stim_table_labels_as_built(tdt):
    #classify_pulses reads the made-up table back to the labels it was built with, every pulse
    path, truth = tdt
    with h5py.File(path, "r") as f:
        s = f["stim"]
        counts, periods, voices = s["count"][:], s["period_ms"][:], s["voice"][:]
    times = stim_times(path)
    assert np.array_equal(times, truth["times"])
    #3 stim contacts x (10 singles + 10 pairs x 2 gaps x 2 pulses + 3 bursts x 10)
    assert len(times) == 3 * (10 + 40 + 30)
    assert classify_pulses(counts, periods, times, voices=voices) == truth["labels"]


def test_tdt_segments_stim_contacts_and_rest(tdt):
    path, truth = tdt
    block = segment_block(path, 1)
    assert list(block["segments"]) == ["stim2", "stim3", "stim4"]
    for name, segment in block["segments"].items():
        assert np.array_equal(segment["pulses"], truth["segments"][name])
        assert segment["stim_contact"] == truth["stim_contacts"][name]
    assert block["rest"] == pytest.approx(truth["rest"])
    assert block["streams"] == {"ecos": "lfp", "emgg": "emg"}


def test_tdt_channels_and_bads(tdt):
    path, truth = tdt
    raw = to_mne(path, "ecos", 1, 2)
    assert raw.info["sfreq"] == 48828.125
    assert raw.ch_names[:12] == [f"ecog_{s}{k}" for s in "ap" for k in range(1, 7)]
    assert raw.ch_names[12:] == [f"lead{lead}_c{k}" for lead in (1, 2) for k in range(1, 9)]
    assert raw.get_channel_types() == ["ecog"] * 12 + ["dbs"] * 16
    assert raw.info["bads"] == ["ecog_a4"]
    emg = to_mne(path, "emgg", 1, 2)
    assert emg.info["sfreq"] == 12207.03125 and emg.get_channel_types() == ["emg"] * 4
    assert emg.info["bads"] == ["emgg_3"]
    assert sorted(truth["bads"]) == ["ecog_a4", "emgg_3"]


def _around(path, stream, t_pulse, before=0.001, after=0.045):
    #the samples from before to after a pulse, with each sample's time after the pulse
    raw = to_mne(path, stream, t_pulse - before, t_pulse + after)
    fs = raw.info["sfreq"]
    t0 = int((t_pulse - before) * fs) / fs #to_mne starts on a whole sample
    return raw, t0 + raw.times - t_pulse


def test_tdt_single_is_artifact_plus_weighted_erna(tdt):
    #a single pulse in stim3: lead1_c5 holds 1.5 * artifact + 5/8 * erna, the stim contact c3 reads zero, ECoG and
    #lead 2 hold only their artifact. Stored as float32, so compared to about 1e-7 of the artifact
    path, truth = tdt
    k = truth["labels"].index("single", truth["segments"]["stim3"][0])
    raw, t = _around(path, "ecos", truth["times"][k])
    data = dict(zip(raw.ch_names, raw.get_data()))
    tol = 1e-6 * ARTIFACT_V
    assert np.allclose(data["lead1_c5"], 1.5 * artifact(t) + 5 / 8 * erna(t), atol=tol)
    assert np.allclose(data["lead1_c1"], 1.1 * artifact(t) + 1 / 8 * erna(t), atol=tol)
    assert np.allclose(data["lead1_c3"], 0, atol=tol)
    assert np.allclose(data["ecog_p1"], 0.45 * artifact(t), atol=tol)
    assert np.allclose(data["lead2_c4"], 1.4 * artifact(t), atol=tol)
    assert np.abs(data["lead1_c5"] - 1.5 * artifact(t)).max() > 50e-6 #the ERNA really is there


def test_tdt_refractory_second_pulse_adds_artifact_only(tdt):
    #the 0.45 ms pair: two artifacts, one ERNA (from the first pulse). The 2.89 ms pair: two artifacts, two ERNAs
    path, truth = tdt
    for stem, second_erna in (("paired_0.45", 0), ("paired_2.89", 1)):
        k = truth["labels"].index(f"{stem}_1")
        t1, t2 = truth["times"][k], truth["times"][k + 1]
        raw, t = _around(path, "ecos", t1)
        c6 = raw.get_data(picks="lead1_c6")[0]
        expected = 1.6 * (artifact(t) + artifact(t - (t2 - t1))) + 6 / 8 * (erna(t) + second_erna * erna(t - (t2 - t1)))
        assert np.allclose(c6, expected, atol=1e-6 * ARTIFACT_V), stem


def test_tdt_stim_contact_flat_only_in_its_segment(tdt):
    path, truth = tdt
    first_stim2 = truth["times"][truth["segments"]["stim2"][0]]
    first_stim4 = truth["times"][truth["segments"]["stim4"][0]]
    raw, _ = _around(path, "ecos", first_stim2)
    assert np.all(raw.get_data(picks="lead1_c2") == 0)
    raw, t = _around(path, "ecos", first_stim4)
    assert np.allclose(raw.get_data(picks="lead1_c2")[0], 1.2 * artifact(t) + 2 / 8 * erna(t), atol=1e-6 * ARTIFACT_V)


def test_brainvision_markers_only(bv):
    #one marker per pulse: count -1 and no period, so classify_pulses can't label them (it warns); the truth labels
    #are there for the labeller BrainVision will need. Lead contacts dbs1..8 come out as lead1_c1..8
    path, truth = bv
    with h5py.File(path, "r") as f:
        s = f["stim"]
        assert set(s["count"][:]) == {-1} and np.isnan(s["period_ms"][:]).all()
        counts, periods = s["count"][:], s["period_ms"][:]
    times = stim_times(path)
    assert np.array_equal(times, truth["times"]) and len(times) == 10 + 40 + 30
    with pytest.warns(UserWarning):
        assert set(classify_pulses(counts, periods, times)) == {""}
    raw = to_mne(path, "lead", 1, 2)
    assert raw.info["sfreq"] == 50000.0
    assert raw.ch_names == [f"lead1_c{k}" for k in range(1, 9)]
    k = truth["labels"].index("single")
    raw, t = _around(path, "lead", truth["times"][k])
    assert np.allclose(raw.get_data(picks="lead1_c7")[0], 1.7 * artifact(t) + 7 / 8 * erna(t), atol=1e-6 * ARTIFACT_V)
    assert to_mne(path, "emg", 1, 2).info["bads"] == ["fcu"]


def test_noise_is_seeded(tmp_path):
    a = make_block(tmp_path / "a.h5", "brainvision", n_reps=1, n_bursts=0, noise_v=1e-6, seed=3)
    make_block(tmp_path / "b.h5", "brainvision", n_reps=1, n_bursts=0, noise_v=1e-6, seed=3)
    x = to_mne(tmp_path / "a.h5", "lead", 0.5, 1).get_data()
    y = to_mne(tmp_path / "b.h5", "lead", 0.5, 1).get_data()
    assert np.array_equal(x, y) and x.std() == pytest.approx(1e-6, rel=0.05)
    assert len(a["times"]) == 1 + 4


def test_bad_arguments(tmp_path):
    with pytest.raises(errors.UnknownBlockKind, match=r"\[E102\]"):
        make_block(tmp_path / "x.h5", "neuralynx")
    with pytest.raises(ValueError, match="n_bursts"):
        make_block(tmp_path / "x.h5", n_reps=2, n_bursts=3)


def test_tdt_known_erna_survives_the_existing_steps(tdt):
    #the made-up block through the steps built so far: segment_block, to_mne, drop_absent_lead, preprocess_segment,
    #average_segment, deartifact_segment. On lead1_c6 - lead1_c5 (weights 6/8 and 5/8) the single pulse's response is
    #erna / 8, less her averaging baseline: the mean over epoch samples round(4 ms fs) to round(6 ms fs) counted from 1
    #(about 2 to 4 ms after the pulse, open question Q6), which the ERNA overlaps from 3 ms. The artifacts (1.6 and
    #1.5 x) leave 0.1 x in the pair, which de-artifacting removes. Checked from 2.5 ms to 10 samples before the end
    #(the fractional shift sets the last sample to 0), to 1 % of the ERNA's peak
    import mne
    from preprocess_dbs.pipeline import drop_absent_lead, preprocess_segment
    from preprocess_dbs.epoch import average_segment
    from preprocess_dbs.deartifact import deartifact_segment
    path, truth = tdt
    block = segment_block(path, 1)
    segment = block["segments"]["stim2"]
    raw = drop_absent_lead(to_mne(path, "ecos", segment["t1"], segment["t2"]), block["absent_channels"])
    with pytest.warns(UserWarning):
        out = preprocess_segment(raw, segment, block["leads"])
    pair = out["dbs_bipolar"].pick(["lead1_c6-lead1_c5", "lead1_c7-lead1_c6", "lead1_c4-lead1_c3"])
    rows = segment["pulses"]
    mne.set_log_level("ERROR")
    averages = average_segment(pair, truth["times"][rows] - segment["t1"], [truth["labels"][i] for i in rows])
    gaps = pair_gaps(segment, truth["times"], truth["labels"])
    cleaned, peaks = deartifact_segment(averages, truth["fs"], blank=False, gaps=gaps)
    fs = truth["fs"]
    t_avg = averages["single"].times
    start, end = int(np.floor(0.004 * fs + 0.5)) - 1, int(np.floor(0.006 * fs + 0.5))
    baseline = np.mean(erna(t_avg[start:end]) / 8)
    t = cleaned["single"].times
    keep = (t > 0.0025) & (np.arange(len(t)) < len(t) - 10)
    expected = erna(t[keep]) / 8 - baseline
    assert np.abs(cleaned["single"].data[0][keep] - expected).max() < 0.01 * ERNA["amplitude_v"] / 8 * 0.82
    assert peaks["single"] == pytest.approx([44.65] * 3, abs=0.5) #the artifact, about 1 ms into her window


def test_tdt_erna_tail_is_whole(tdt):
    #each ERNA runs to latency + 40 ms after its pulse; the last millisecond of it must be there too
    path, truth = tdt
    k = truth["labels"].index("single", truth["segments"]["stim3"][0])
    raw, t = _around(path, "ecos", truth["times"][k], after=0.0435)
    late = t > 0.041
    assert np.abs(erna(t[late])).max() > 1e-9
    assert np.allclose(raw.get_data(picks="lead1_c5")[0][late], 5 / 8 * erna(t[late]), atol=1e-11)


def test_pulses_sit_on_the_sample_grid(tdt, bv):
    for path, truth in (tdt, bv):
        samples = truth["times"] * truth["fs"]
        assert np.allclose(samples, np.round(samples), atol=1e-6)


def test_flag_tables_as_clean_dbs_writes_them(tdt, bv):
    #an empty saturation table per stream, BrainVision's empty gap table, and an impedance table with no rows
    with h5py.File(tdt[0], "r") as f:
        assert set(f["flags"]) == {"saturation_ecos", "saturation_emgg", "impedance_ecos"}
        assert len(f["flags/saturation_ecos/start"]) == 0 and len(f["flags/impedance_ecos/time"]) == 0
    with h5py.File(bv[0], "r") as f:
        assert set(f["flags"]) == {"saturation_ecog", "saturation_lead", "saturation_emg", "new_segments",
                                   "impedance_brainvision"}


def test_impedance_check_leaves_no_rest(tmp_path):
    #a check at 0.5 s pushes rest's start to 9.5 s, after the first pulse at 4.6 s: no rest, in the truth and in
    #segment_block
    from preprocess_dbs.pipeline import impedance_times
    path = tmp_path / "b.h5"
    truth = make_block(path, n_reps=1, n_bursts=0, impedance_s=(0.5,))
    assert impedance_times(path).tolist() == [0.5]
    assert truth["rest"] is None and segment_block(path, 1)["rest"] is None


def test_unconfirmed_brainvision_pulses_are_dropped_by_default(tmp_path):
    #MOTIF and DLPFC markers are unconfirmed: the default reader keeps none of them, confirmed_only=False keeps all
    path = tmp_path / "b.h5"
    truth = make_block(path, "brainvision", n_reps=1, n_bursts=0, confirmed=False)
    with pytest.warns(UserWarning):
        assert len(stim_times(path)) == 0
    assert np.array_equal(stim_times(path, confirmed_only=False), truth["times"])
    with pytest.raises(ValueError, match="always confirmed"):
        make_block(tmp_path / "x.h5", confirmed=False)


def test_stim_contact_stays_flat_under_noise(tmp_path):
    path = tmp_path / "b.h5"
    truth = make_block(path, "brainvision", n_reps=2, n_bursts=0, noise_v=1e-6, seed=1)
    first, last = truth["times"][0], truth["times"][-1]
    raw = to_mne(path, "lead", first - 0.0019, last + 0.049)
    assert np.all(raw.get_data(picks="lead1_c2") == 0)
    assert raw.get_data(picks="lead1_c3").std() > 0
