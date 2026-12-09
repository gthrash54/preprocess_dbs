import numpy as np
import pytest

from preprocess_dbs.pulses import artifact_envelope, audit_markers, stim_audit
from preprocess_dbs.testing import make_block

FS = 50000.0


def _recording(marker_s, artifact_s, size=50.0, seconds=2.0, channels=3, seed=0):
    #white noise (sd 1) on every channel, and at each artifact time a biphasic jump of +size then -size (two samples)
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(channels, int(seconds * FS)))
    for t, s in artifact_s:
        k = int(round(t * FS))
        data[:, k] += s * size
        data[:, k + 1] -= s * size
    return data, np.asarray(marker_s, dtype=float)


def _audit(data, markers, **kw):
    envelope, used = artifact_envelope(data)
    return audit_markers(envelope, FS, markers, **kw), used


def test_every_marker_has_its_artifact():
    #artifacts 0.06 ms (3 samples) after each marker: the audit passes and the lag is 3 samples minus the one
    #step before the jump (the step into sample k is step k - 1)
    markers = [0.2, 0.5, 0.8, 1.1]
    data, m = _recording(markers, [(t + 0.00006, 1.0) for t in markers])
    result, used = _audit(data, m)
    assert used == 3
    assert result["passes"] and result["markers"] == 4
    assert len(result["missing"]) == 0 and len(result["unmarked_s"]) == 0
    assert result["lag_ms"] == pytest.approx(0.04, abs=1e-9) #step 2 after the marker sample: 2 / 50 kHz


def test_a_marker_with_no_artifact_is_missing():
    markers = [0.2, 0.5, 0.8, 1.1]
    data, m = _recording(markers, [(t + 0.00006, 1.0) for t in (0.2, 0.5, 1.1)])
    result, _ = _audit(data, m)
    assert not result["passes"]
    assert list(result["missing"]) == [2]
    assert len(result["unmarked_s"]) == 0


def test_an_artifact_with_no_marker_is_unmarked_with_its_size():
    markers = [0.2, 0.5, 0.8]
    data, m = _recording(markers, [(t + 0.00006, 1.0) for t in markers] + [(1.5, 0.5)])
    result, _ = _audit(data, m)
    assert not result["passes"]
    assert result["unmarked_s"] == pytest.approx([1.5 - 1 / FS], abs=1e-12) #its first step is the one into 1.5 s
    assert result["unmarked_size"] == pytest.approx([0.5], rel=0.15)


def test_a_small_transient_is_not_an_artifact():
    #10% of the marked artifacts, under min_size (20%) but well over the noise: not reported
    markers = [0.2, 0.5, 0.8]
    data, m = _recording(markers, [(t + 0.00006, 1.0) for t in markers] + [(1.5, 0.1)], size=400.0)
    result, _ = _audit(data, m)
    assert result["passes"]
    assert result["threshold"] == pytest.approx(0.2 * result["typical"])


def test_steps_within_merge_ms_are_one_artifact():
    #an unmarked artifact with a second jump 0.5 ms later is one artifact, two jumps 3 ms apart are two
    data, m = _recording([], [(1.0, 1.0), (1.0005, 1.0), (1.5, 1.0), (1.503, 1.0)])
    result, _ = _audit(data, m)
    assert len(result["unmarked_s"]) == 3


def test_no_markers_uses_the_noise_floor():
    data, m = _recording([], [])
    result, _ = _audit(data, m)
    assert result["passes"] and result["markers"] == 0
    assert np.isnan(result["typical"]) and result["threshold"] == 100.0 and np.isnan(result["lag_ms"])
    data, m = _recording([], [(1.0, 1.0)], size=200.0)
    result, _ = _audit(data, m)
    assert not result["passes"] and len(result["unmarked_s"]) == 1 and np.isnan(result["unmarked_size"][0])
    assert result["unmarked_noise"][0] > 100
    #a transient of 50 noise steps in a file with no markers is under that floor: not stim
    data, m = _recording([], [(1.0, 1.0)], size=25.0)
    result, _ = _audit(data, m)
    assert result["passes"]


def test_markers_at_the_edges_are_read_inside_the_recording():
    #a marker at the very first sample and one past the end: the first has its artifact, the second has none
    data, _ = _recording([], [(0.00006, 1.0)], seconds=1.0)
    result, _ = _audit(data, np.array([0.0, 2.0]))
    assert list(result["missing"]) == [1]


def test_envelope_skips_flagged_and_flat_channels_and_keeps_one_with_a_gap():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(4, 1000))
    data[1] = 0.0 #flat
    data[2] = np.nan
    data[2, 600:] = rng.normal(size=400) * 1e-3 #a gap, then small noise: kept, its steps beside the gap count 0
    data[2, 800] += 1.0 #a jump of about 1000 noise steps on it
    data[3, 500] += 1e6 #flagged do-not-use: its huge jump must not show
    envelope, used = artifact_envelope(data, dnu=[0, 0, 0, 1])
    assert used == 2 and envelope.dtype == np.float32
    steps = np.abs(np.diff(data[0]))
    assert envelope[:598] == pytest.approx(steps[:598] / np.median(steps), rel=1e-6)
    assert envelope[799] > 300
    envelope, used = artifact_envelope(np.zeros((2, 10)))
    assert used == 0 and not envelope.any()


def test_the_largest_channel_wins():
    rng = np.random.default_rng(2)
    data = rng.normal(size=(2, 1000))
    data[1, 300] += 100.0
    envelope, _ = artifact_envelope(data)
    assert envelope[299] == pytest.approx(np.abs(data[1, 300] - data[1, 299]) / np.median(np.abs(np.diff(data[1]))))


def test_bad_inputs():
    with pytest.raises(ValueError, match="channels x samples"):
        artifact_envelope(np.zeros(10))
    with pytest.raises(ValueError, match="fs"):
        audit_markers(np.zeros(10), 0, [])
    with pytest.raises(ValueError, match="forwards"):
        audit_markers(np.zeros(10), FS, [], window_ms=(1.0, 0.0))
    with pytest.raises(ValueError, match="known"):
        audit_markers(np.zeros(10), FS, [np.nan])


def test_stim_audit_on_a_made_up_brainvision_file(tmp_path):
    #the made-up artifact peaks 1 ms after the pulse, so the window reaches 1.5 ms; every pulse is found
    truth = make_block(tmp_path / "b.h5", kind="brainvision", noise_v=1e-6, confirmed=False)
    result = stim_audit(tmp_path / "b.h5", window_ms=(0.0, 1.5))
    assert result["markers"] == len(truth["times"]) and result["passes"]
    assert result["fs"] == truth["fs"] and result["channels"] > 0
    #the same file with its last marker gone: that artifact is unmarked
    import h5py
    with h5py.File(tmp_path / "b.h5", "r+") as f:
        times = f["stim/time"][:]
        del f["stim/time"]
        f["stim"].create_dataset("time", data=times[:-1])
    result = stim_audit(tmp_path / "b.h5", window_ms=(0.0, 1.5))
    assert not result["passes"] and len(result["unmarked_s"]) == 1
    assert result["unmarked_s"][0] == pytest.approx(times[-1] + 0.0005, abs=0.0006)


def test_stim_audit_refuses_missing_files_and_tables(tmp_path):
    with pytest.raises(FileNotFoundError):
        stim_audit(tmp_path / "none.h5")
    import h5py
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f.create_group("streams")
    with pytest.raises(KeyError, match="stim table"):
        stim_audit(tmp_path / "x.h5")


def test_duplicate_markers_fail_and_markers_outside_are_missing():
    markers = [0.2, 0.5, 0.5, 0.8]
    data, m = _recording(markers, [(t + 0.00006, 1.0) for t in (0.2, 0.5, 0.8)])
    result, _ = _audit(data, m)
    assert list(result["duplicates"]) == [2] and len(result["missing"]) == 0 and not result["passes"]
    #a marker a sample before the start, though its window would reach the first artifact, is outside: missing
    data, _ = _recording([], [(0.00004, 1.0), (0.5, 1.0)], seconds=1.0)
    result, _ = _audit(data, np.array([-1 / FS, 0.5 - 0.00006]))
    assert list(result["missing"]) == [0]


def test_a_missing_value_in_the_envelope_is_refused():
    with pytest.raises(ValueError, match="missing"):
        audit_markers(np.array([1.0, np.nan]), FS, [])


def test_stim_audit_uses_the_stream_start_and_refuses_mixed_axes(tmp_path):
    import h5py
    make_block(tmp_path / "b.h5", kind="brainvision", noise_v=1e-6, confirmed=False)
    with h5py.File(tmp_path / "b.h5", "r+") as f:
        times = f["stim/time"][:]
        for name in ("ecog", "lead"): #the streams start 2 s into the recording: markers move by 2 s too
            f["streams"][name].attrs["start_time"] = 2.0
        del f["stim/time"]
        f["stim"].create_dataset("time", data=times + 2.0)
    result = stim_audit(tmp_path / "b.h5", window_ms=(0.0, 1.5))
    assert result["passes"]
    with h5py.File(tmp_path / "b.h5", "r+") as f:
        f["streams"]["lead"].attrs["start_time"] = 0.0
    with pytest.raises(ValueError, match="one time axis"):
        stim_audit(tmp_path / "b.h5")
