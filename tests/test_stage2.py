"""Stage 2 averaging (stage2.py, her PAR) on made-up signals with known answers"""
import numpy as np
import pytest

from preprocess_dbs import bv, stage2
from preprocess_dbs.testing import bv_stim_times

FS = 50000.0


def test_her_sample_indices_at_50_khz():
    assert stage2.ttl_index(FS) == 50
    #a single's epoch: 1 ms before its TTL to the next onset 50 ms later, both ends included (2551 samples)
    assert stage2.condition_lengths([(0, "single", -0.001, 0.05)], FS) == {"single": 2551}


def test_a_constant_and_its_per_epoch_offsets_are_removed():
    rng = np.random.default_rng(1)
    epochs = np.ones((5, 2, 2551)) * rng.normal(0, 10, (5, 2, 1)) #a different offset per epoch and channel
    out = stage2.average_condition(epochs, FS)
    assert out["data"] == pytest.approx(0, abs=1e-9) and out["nave"] == 5
    assert list(out["detrend_orders"]) == [0, 0] #2551 samples: not detrended


def test_the_end_weighted_demean():
    n = 2551
    x = np.zeros((1, 1, n))
    x[0, 0, n - 201:n - 50] = 4.0 #w2: her end-200 : end-50 (1-based)
    x[0, 0, n - 202] = 100.0 #just outside w2: no effect on the demean
    x[0, 0, n - 40:] = 50.0 #the last 50 samples aren't in w2
    out = stage2.average_condition(x, FS)["data"][0]
    #w1 (first 43 samples) is 0, w2 is 4: (0 + 3*4)/4 = 3 is subtracted
    assert out[100] == pytest.approx(-3.0) and out[n - 100] == pytest.approx(1.0)


def test_w1_is_the_first_0_85_ms():
    n = 2551
    x = np.zeros((1, 1, n))
    x[0, 0, :43] = 8.0 #43 samples = round(0.85 ms * 50 kHz)
    out = stage2.average_condition(x, FS)["data"][0]
    #the pre-TTL mean (first 45 samples) is 8*43/45 and comes off first; then w1 and w2 are of what is left
    pre = 8 * 43 / 45
    w1, w2 = 8 - pre, -pre
    assert out[1000] == pytest.approx(-pre - (w1 + 3 * w2) / 4)


def test_a_long_average_loses_its_trend_but_keeps_the_ttl_window():
    rng = np.random.default_rng(2)
    n = 25051 #burstNoProbe_10: 1 ms + 500 ms + 1 sample
    t = np.arange(n)
    trend = 1e-3 * t + 2e-8 * (t - n / 2) ** 2
    x = np.tile(trend, (3, 1, 1)) + rng.normal(0, 0.01, (3, 1, n))
    x[:, 0, 60:80] += 40.0 #a big artifact inside the 0-0.8 ms window (samples 49-89)
    out = stage2.average_condition(x, FS)
    y = out["data"][0]
    assert out["detrend_orders"][0] >= 2
    assert np.std(y[200:]) < 0.05 #the trend is gone after the window
    #the window holds the average's own values (the artifact), not the fitted trend
    assert y[70] - np.median(y[200:400]) == pytest.approx(40 + 1e-3 * 70 + 2e-8 * (70 - n / 2) ** 2
                                                          - (trend[200:400].mean()), abs=3)


def test_rest_loses_a_quarter_second_at_each_end_and_its_mean():
    n = 5 * 50000
    x = np.ones((1, 2, n)) * 3 + np.linspace(0, 1, n)
    out = stage2.average_condition(x, FS, rest=True)
    assert out["data"].shape == (2, n - 24999) #her 0.25*fs : end - 0.25*fs, 1-based, both ends included
    assert out["data"].mean(axis=1) == pytest.approx(0, abs=1e-9)


def test_epochs_are_cut_to_the_shortest_window_and_never_past_the_data():
    windows = [(0, "single", -0.001, 0.05), (1, "single", -0.001, 0.04998), (2, "single", -0.001, 0.05002)]
    assert stage2.condition_lengths(windows, FS) == {"single": 50 + 2499 + 1}
    data = np.arange(10000.0)[None]
    e = stage2.cut_epochs(data, FS, [30, 100, 9990], 200)
    assert e.shape == (1, 1, 200) and e[0, 0, 50] == 100 #30 starts before the data, 9990 runs past it


def test_a_made_up_run_averages_each_condition_to_its_response():
    made = bv_stim_times(reps=3)
    labels = bv.label_bv(made["times"])
    t0 = made["times"][0] - 0.5
    n = int((made["times"][-1] - t0 + 1) * FS)
    ttl = np.round((labels["times"] - t0) * FS).astype(int)
    rng = np.random.default_rng(3)
    data = rng.normal(0, 1e-3, (2, n))
    response = np.sin(np.arange(400) / 20) * 5 #a 400-sample response after every single
    for i in np.flatnonzero(np.array(labels["labels"]) == "single"):
        data[:, ttl[i] + 10:ttl[i] + 410] += response
    windows = bv.bv_condition_windows(labels["times"], labels["labels"], labels["runs"])
    rest = (ttl[0], ttl[1])
    out = stage2.average_run(data, FS, ttl, windows, rest_samples=rest)
    assert out["single"]["nave"] == 3 and out["single"]["data"].shape == (2, 2551)
    got = out["single"]["data"][0, 60:460]
    assert got - got.mean() == pytest.approx(response - response.mean(), abs=0.05)
    assert out["burstNoProbe_10"]["data"].shape[1] == 25051 and out["burstNoProbe_10"]["detrend_orders"].all()
    assert out["pair_isi0dot3"]["data"].shape[1] == 50 + int(0.0503 * FS) + 1
    assert out["probe_19"]["nave"] == 2 #the run's last pulse has no window
    assert out["rest"]["data"].shape[1] == rest[1] - rest[0] + 1 - 24999


def test_guards_for_rates_windows_and_rest_bounds():
    with pytest.raises(ValueError, match="empty"):
        stage2.average_condition(np.zeros((1, 1, 600)), 10000.0)
    with pytest.raises(ValueError, match="-1 ms"):
        stage2.condition_lengths([(0, "single", -0.002, 0.05)], FS)
    with pytest.raises(ValueError, match="inside the data"):
        stage2.average_run(np.zeros((1, 1000)), FS, [], [], rest_samples=(-5, 900))
    #at 25 kHz a 0.3 ms pair is 7.5 samples: her round(isi * fs) gives 8, so 25 + 8 + 1250 + 1 samples
    assert stage2.condition_lengths([(0, "pair_isi0dot3", -0.001, 0.0503)], 25000.0) == {"pair_isi0dot3": 1284}


def test_npeak_delay_as_matlab_alignsignals():
    #each answer read from MATLAB R2026a alignsignals(x, y, 'MinPeakHeight', 1500, 'MinPeakProm', 750,
    #'Method', 'npeak', 'PeakNum', 1) on the same vectors (2026-12-10)
    def vec(**at):
        v = np.zeros(100)
        for k, value in at.items():
            v[int(k[1:]) - 1] = value #MATLAB's 1-based positions
        return v
    x, y = vec(i10=2000, i30=5000), vec(i15=2000, i40=6000)
    assert stage2.npeak_delay(x, y, 1500, 750) == 5
    assert stage2.npeak_delay(y, x, 1500, 750) == -5
    assert stage2.npeak_delay(vec(i10=1000, i30=1600), y, 1500, 750) == -15 #the first peak is too low
    flat = vec(i1=9000)
    flat[19:22] = 3000 #a flat top at 20-22 counts at 20; a value at the edge isn't a peak
    assert stage2.npeak_delay(flat, y, 1500, 750) == -5
    shoulder = np.full(100, 1600.0)
    shoulder[:5] = shoulder[94:] = 0
    shoulder[19], shoulder[49] = 2000, 3000 #20 is high enough but only 400 above its shoulder
    assert stage2.npeak_delay(shoulder, y, 1500, 750) == -35
    with pytest.raises(stage2.NoArtifactPeak):
        stage2.npeak_delay(np.sin(np.arange(100)) * 0.1, y, 1500, 750)


def _artifact(n, at, amp=5000.0):
    t = np.arange(n) - at
    return amp * np.exp(-0.5 * ((t - 2) / 1.2) ** 2) - 0.6 * amp * np.exp(-0.5 * ((t - 6) / 2) ** 2)


def _response(n, at):
    t = (np.arange(n) - at) / FS * 1000
    return np.where(t > 1.5, 200 * np.sin(2 * np.pi * t / 4) * np.exp(-t / 8), 0)


def test_the_template_is_the_test_pulse_artifact_and_comes_off_a_pair():
    #uV, as hers: a single (artifact + response), a 0.3 ms pair whose test pulse (3 samples late) has no response,
    #a 2 ms pair whose test pulse (2 samples late) has a response
    gains = np.array([[1.0], [-0.7]])
    single = gains * _artifact(2551, 50) + _response(2551, 50)
    p03 = gains * (_artifact(2566, 50) + _artifact(2566, 68)) + _response(2566, 50)
    t = stage2.make_template(single, {0.3: p03}, FS, scale=1.0)
    #the test pulse is 3 samples late, but her 5 kHz low-pass moves the single's first peak (3 samples into her
    #window) and the test pulse's differently, so her npeak delay is 2 (MATLAB gives 2 on these vectors too): the
    #template's artifact sits one sample after the single's
    assert t["delays"] == {0.3: 2} and t["why"] == {}
    tpl = t["template"]
    assert (tpl[:, :50] == 0).all()
    assert tpl[:, 50:60] == pytest.approx(gains * _artifact(2551, 51)[50:60], abs=1e-6)
    p2 = gains * (_artifact(2651, 50) + _artifact(2651, 152)) + _response(2651, 50) + _response(2651, 152)
    out = stage2.deartifact_condition(p2, tpl, FS, single=single, isi_ms=2.0, scale=1.0)
    #the test pulse (sample 152) lands at 152 - 99 (her data(:, isi_frames:end)) - the shift kept
    at = 152 - 99 - out["shift"]
    assert out["shift"] in (1, 2, 3)
    #only 0 to 0.3 ms after the TTL is cleaned: the test pulse's artifact there is gone, its response is left
    y = out["data"]
    assert np.abs(y[:, 50:65]).max() < 0.05 * np.abs(p2[:, 152:167]).max()
    r = _response(y.shape[1], at)
    assert y[0, 200:400] - y[0, 200:400].mean() == pytest.approx(r[200:400] - r[200:400].mean(), abs=1.0)


def test_singles_and_bursts_take_no_npeak_delay_and_no_peak_leaves_the_pair_out():
    single = _artifact(2551, 50)[None] + _response(2551, 50)
    tpl = stage2.make_template(single, {0.3: np.hstack([single, np.zeros((1, 15))]) + _artifact(2566, 66)[None]},
                               FS, scale=1.0)["template"]
    out = stage2.deartifact_condition(single, tpl, FS, scale=1.0)
    assert out["shift"] in (-1, 0, 1) and out["data"].shape == single.shape
    quiet = stage2.make_template(single * 1e-3, {0.3: np.zeros((1, 2566))}, FS, scale=1.0)
    assert quiet["template"] is None and "no peak" in quiet["why"][0.3]
    with pytest.raises(stage2.NoArtifactPeak):
        stage2.deartifact_condition(np.zeros((1, 2651)), tpl, FS, single=single, isi_ms=2.0, scale=1.0)


def test_every_deartifact_step_defaults_to_volts():
    #preprocess_dbs works in volts: deartifact_run defaulted to uV (scale 1.0), so a direct call on volt averages found
    #no 1500 uV peak (Carbon r7#3); run_stage2 passes 1e-6 itself
    import inspect
    defaults = {f.__name__: inspect.signature(f).parameters["scale"].default
                for f in (stage2.deartifact_run, stage2.make_template, stage2.deartifact_condition)}
    assert set(defaults.values()) == {1e-6}, defaults
