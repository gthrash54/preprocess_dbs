"""
The stage 2 path (UH BrainVision recordings from externalized leads): Sarah's stage 2 averaging (PAR,
uh3stage2_parse_avg_erps.m) and artifact removal (DEA, deartifact_each_polarity.m), on the labels of bv.py.
spec_stage2_bv.md sections 1.5 and 2 hold her steps with line references.

Unit E1 (this part): her epoch averaging, on plain arrays (channels x samples, any units):
1. each epoch runs from 1 ms before its pulse (the TTL) to its window's end (bv.bv_condition_windows); all epochs of a
   condition are cut to one length (cut_epochs)
2. each epoch loses the mean of its first n_pre - 5 samples (up to 5 samples before the TTL; PAR:104-105)
3. the epochs are averaged, and the average loses the same pre-TTL mean again (PAR:118, 126-127)
4. an average longer than 5000 samples (burstNoProbe_10, rest) is detrended: 0 to 0.8 ms after the TTL is replaced
   by the mean of the pre-TTL mean and the mean of 51 samples from 0.8 ms, a polynomial of order 1 to 5 is chosen by
   AIC and subtracted, and the original values are put back in that window (PAR:130-172)
5. the average loses (w1 + 3 w2) / 4: w1 the mean of the first 0.85 ms, w2 the mean of the last 4 ms but 50 samples
   (PAR:175-181); rest instead loses 0.25 s at each end and then its own mean (PAR:183-193)
Her sample indices are kept, written for any fs: at 50 kHz the TTL is sample 50 (0-based), the pre-TTL mean takes
samples 0-44, the detrend window 49-89, its "after" mean 89-139, w1 samples 0-42, w2 the samples N-201 to N-51.

Checked against her lines run in MATLAB R2026a on made-up epochs (single, burst length, rest; 2026-12-10): equal to
1e-13, the same detrend orders (scripts in erna_pipeline/run/parity/).

Differences from hers (each in notes_for_walker.md section 1):
- her epochs end at the TTL + the .dat file's nominal ISI (rounded to samples), one length per condition. The
  markers' own gaps jitter by up to 0.06 ms (3 samples), so every epoch of a condition is cut to the shortest of its
  windows. Like hers, an epoch's last sample is the next pulse's onset sample; a pair's end is its protocol ISI + 50 ms,
  which a measured gap shorter than nominal can pass by a sample or two, as hers
- an epoch reaching past either end of the recording is left out; hers checked the right end only and could leave a
  row of zeros in the mean when a skipped epoch came before a kept one
- the last pulse of a run has no next pulse, so no epoch (bv.bv_condition_windows); hers took the .dat stop and kept it
  when the recording ran on: one repeat fewer of that condition
- the rest runs from the rest marker to the first pulse's sample, both included, on the recording as cleaned; hers
  ran on a recording whose first 0.1 s she cropped (spec section 1.1), which moves her frames by a sample
- her windows are written for 50 kHz; at a rate under 12.5 kHz her last-4-ms window is empty (her mean is NaN), so
  average_condition refuses such a rate
"""
import numpy as np

from preprocess_dbs.bv import aic_detrend

LONG_EPOCH_SAMPLES = 5000 #her PAR:139: averages longer than this are detrended
REST_TRIM_S = 0.25 #rest loses this much at each end (PAR:186)


def _mround(x: float) -> int:
    #MATLAB's round (halves away from zero)
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def ttl_index(fs: float) -> int:
    """The TTL's sample in a stage 2 epoch: her epochs start round(-1 ms * fs) samples before it (PAR:59-61)"""
    return _mround(0.001 * fs)


def cut_epochs(data, fs: float, ttl_samples, n_samples: int) -> np.ndarray:
    """
    Epochs of one condition from a continuous signal
    Input: data: channels x samples; ttl_samples: each pulse's sample in data; n_samples: the epoch length (from 1 ms
        before the TTL, ttl_index(fs) samples, to the end)
    Returns: epochs x channels x n_samples. An epoch reaching past either end of data is left out (hers skips an
        epoch past the end, PAR:99-101)
    """
    data = np.asarray(data)
    pre = ttl_index(fs)
    starts = [int(s) - pre for s in ttl_samples if int(s) - pre >= 0 and int(s) - pre + n_samples <= data.shape[1]]
    if not starts:
        return np.zeros((0, data.shape[0], n_samples))
    return np.stack([data[:, s:s + n_samples] for s in starts]).astype(float)


def _pre_mean(x, pre):
    #the mean of the first pre - 5 samples, per channel (her "up to 5 frames prior to ttl")
    return x[..., :pre - 5].mean(axis=-1, keepdims=True)


def _long_detrend(avg, fs, pre):
    #PAR:130-172 on one average (channels x samples)
    a = int(pre - 1)
    b = a + _mround(0.0008 * fs) #her (-offset)*fs : (-offset + 0.0008)*fs, 1-based
    before = avg[:, :pre].mean(axis=1)
    after = avg[:, b:b + 51].mean(axis=1)
    y = avg.copy()
    y[:, a:b + 1] = ((before + after) / 2)[:, None]
    detrended, orders = aic_detrend(y)
    detrended[:, a:b + 1] = avg[:, a:b + 1]
    return detrended, orders


def average_condition(epochs, fs: float, rest: bool = False) -> dict:
    """
    Her stage 2 average of one condition (the module docstring's steps 2-5)
    Input: epochs: epochs x channels x samples, from cut_epochs (rest: its one epoch from the rest marker to the first
        pulse, TTL steps applied as hers applies them); fs in Hz; rest: True for the rest segment
    Returns: {"data": channels x samples (rest: shorter by 0.25 s at each end), "nave", "detrend_orders": the order
        chosen per channel (0 when the average is 5000 samples or shorter)}
    """
    epochs = np.asarray(epochs, float)
    if epochs.ndim != 3 or not len(epochs):
        raise ValueError("average_condition needs at least one epoch (epochs x channels x samples)")
    if _mround(0.004 * fs) <= 50:
        raise ValueError(f"at {fs:g} Hz her last-4-ms window (end - 4 ms to end - 50 samples) is empty")
    pre = ttl_index(fs)
    avg = (epochs - _pre_mean(epochs, pre)).mean(axis=0)
    avg = avg - _pre_mean(avg, pre)
    orders = np.zeros(avg.shape[0], int)
    if avg.shape[1] > LONG_EPOCH_SAMPLES:
        avg, orders = _long_detrend(avg, fs, pre)
    if rest:
        trim = _mround(REST_TRIM_S * fs)
        avg = avg[:, trim - 1:avg.shape[1] - trim] #her 0.25*fs : end - 0.25*fs, 1-based
        avg = avg - avg.mean(axis=1, keepdims=True)
    else:
        n = avg.shape[1]
        w1 = avg[:, :_mround(0.00085 * fs)].mean(axis=1)
        k = _mround(0.004 * fs)
        w2 = avg[:, n - 1 - k:n - 50].mean(axis=1) #her end - 4 ms*fs : end - 50, 1-based
        avg = avg - ((w1 + 3 * w2) / 4)[:, None]
    return {"data": avg, "nave": len(epochs), "detrend_orders": orders}


def condition_lengths(windows, fs: float) -> dict:
    """
    One epoch length (samples) per condition: the shortest of its windows (bv.bv_condition_windows' (index,
    condition, tmin, tmax), in s), counted as hers from 1 ms before the TTL to the window's end sample, both included
    (the end rounded to a sample, as her round(isi * fs)). Raises ValueError for a window not starting 1 ms before its
    pulse: her averaging windows count from there
    """
    out = {}
    for _, condition, tmin, tmax in windows:
        if abs(tmin * 1000 + 1) > 1e-9:
            raise ValueError(f"{condition}: the window starts at {tmin * 1000:g} ms; her averaging needs -1 ms")
        n = ttl_index(fs) + _mround(tmax * fs) + 1
        out[condition] = min(out.get(condition, n), n)
    return out


def average_run(data, fs: float, ttl_samples, windows, rest_samples=None) -> dict:
    """
    Every condition of one run averaged as hers
    Input: data: channels x samples (detrended and re-referenced as REF does it); ttl_samples: each pulse's sample in
        data (indexed like the labels windows came from); windows: bv.bv_condition_windows' list; rest_samples:
        (start, stop) samples of the rest (the rest marker and the first pulse, both included), or None
    Returns: {condition: average_condition's dict, plus "n_samples" and "n_windows" (epochs asked for; nave is the
        number cut, fewer when an epoch leaves the data)}
    """
    lengths = condition_lengths(windows, fs)
    by_condition = {}
    for i, condition, _, _ in windows:
        by_condition.setdefault(condition, []).append(ttl_samples[i])
    out = {}
    for condition, ttls in by_condition.items():
        epochs = cut_epochs(data, fs, ttls, lengths[condition])
        if not len(epochs):
            continue
        out[condition] = {**average_condition(epochs, fs), "n_samples": lengths[condition], "n_windows": len(ttls)}
    if rest_samples is not None:
        start, stop = (int(x) for x in rest_samples)
        if not 0 <= start < stop < data.shape[1]:
            raise ValueError(f"rest samples {start} to {stop} aren't inside the data (0 to {data.shape[1] - 1})")
        if stop - start + 1 > 2 * _mround(REST_TRIM_S * fs):
            rest = np.asarray(data[:, start:stop + 1], float)[None]
            out["rest"] = {**average_condition(rest, fs, rest=True), "n_samples": stop - start + 1, "n_windows": 1}
    return out


#Unit E2: her stage 2 artifact removal (DEA, uh3stage2_deartifact_each_polarity.m), on one run's averages. Her values,
#at 50 kHz: the TTL is sample 50 (0-based), "pre" samples 0-39, "post" samples 274-424 (4.5-7.5 ms after the TTL),
#the alignment window samples 49-149 (to 2 ms after the TTL), its mean over 49-249 (to 4 ms)
ABSREF_MAX_MS = 0.4 #pairs with a shorter ISI make the template (in practice 0.3 ms; DEA:60)
LOWPASS_HZ = 5000.0 #the alignment's temporary low-pass (DEA:284)
PEAK_HEIGHT_UV = 1500.0 #her alignsignals MinPeakHeight, in uV, "amp is always 3 mA" (DEA:275-276)
PEAK_PROM_UV = 750.0 #MinPeakProm = height / 2
ARTIFACT_WINDOW_MS = 0.3 #the template is subtracted from the TTL to this far after it (DEA:568)
SKIPPED_PAIRS_MS = (20.0, 25.0) #uh3 pairs she leaves out of the de-artifacted output (DEA:435-436)
#her stand-ins for a missing single pulse, by subject (DEA:96, 115-132): uh3002 had no singles and used probe 19
SINGLE_STAND_IN = {"uh3002": "probe_19"}


class NoArtifactPeak(ValueError):
    """Her alignsignals finds no peak over the height and prominence (MATLAB stops with an error there)"""


def first_peak(x, height: float, prominence: float):
    """
    The first peak of x as MATLAB's findpeaks finds it with MinPeakHeight and MinPeakProminence (the "npeak" method of
    alignsignals, PeakNum 1): a local maximum above height (strictly), at least prominence above its higher base; a
    flat top is placed at its first sample, as MATLAB does. None when there is none
    """
    from scipy.signal import find_peaks
    x = np.asarray(x, float)
    peaks, props = find_peaks(x, prominence=prominence, plateau_size=1)
    keep = x[peaks] > height
    if not keep.any():
        return None
    return int(props["left_edges"][keep][0])


def npeak_delay(x, y, height: float, prominence: float) -> int:
    """
    MATLAB alignsignals(x, y, 'Method', 'npeak', 'PeakNum', 1) delay: y's first peak minus x's (positive when y is
    later). Raises NoArtifactPeak when either has none (hers stops with an error)
    """
    px, py = first_peak(x, height, prominence), first_peak(y, height, prominence)
    if px is None or py is None:
        raise NoArtifactPeak(f"no peak over {height:g} with prominence {prominence:g} in the "
                             f"{'template' if px is None else 'data'}")
    return py - px


def _lowpass(x, fs):
    #her 4th-order Butterworth at 5 kHz with filtfilt (MATLAB's padding: 3 * (filter order) samples)
    from scipy.signal import butter, filtfilt
    b, a = butter(4, LOWPASS_HZ / (fs / 2), "low")
    return filtfilt(b, a, x, padlen=3 * (max(len(a), len(b)) - 1))


def _windows(fs):
    #her frame numbers (DEA:37-45), as 0-based slices
    pre = ttl_index(fs)
    return {"pre": slice(0, _mround(0.001 * fs - 10)), "post": (_mround(0.0055 * fs) - 1, _mround(0.0085 * fs)),
            "search_end": _mround(0.003 * fs), "demean_end": _mround(0.005 * fs), "ttl": pre}


def make_template(single, absref: dict, fs: float, scale: float = 1e-6) -> dict:
    """
    Her artifact template of one run (DEA:225-369): for each refractory pair (ISI under ABSREF_MAX_MS), the pair cut
    to the single's length minus the single leaves the test pulse's artifact; it is shifted onto the single's
    artifact by her npeak alignment on channel 0 (|5 kHz low-passed| windows from 1 sample before the TTL to 4 ms
    after it) and its pre-TTL samples are set to 0
    Input: single: channels x samples (the single-pulse average, or her stand-in); absref: {isi_ms: pair average};
        fs; scale: data units per uV (1e-6 for volts), for her 1500 uV peak height
    Returns: {"template": channels x samples, or None when no pair could be aligned, "delays": {isi_ms: d},
              "why": {isi_ms: why a pair was left out}}
    Her +-1 sample refinement here (DEA:301-335) is computed and thrown away; it is left out. Several refractory ISIs
    are averaged as a true mean, cut to the shortest (hers: a running (a + b) / 2)
    """
    single = np.asarray(single, float)
    w = _windows(fs)
    a, end = w["ttl"] - 1, w["demean_end"]
    parts, delays, why = [], {}, {}
    for isi_ms, pair in sorted(absref.items()):
        pair = np.asarray(pair, float)
        if pair.shape[1] < single.shape[1]:
            why[isi_ms] = "pair shorter than the single"
            continue
        artifact = pair[:, :single.shape[1]] - single
        isi_frames = _mround(isi_ms / 1000 * fs)
        x = single[0, a:end] - single[0, a:end].mean() #her (-offset*fs):frame_end_demean, 1-based
        y = artifact[0, a + isi_frames:end] - artifact[0, a + isi_frames:end].mean()
        try:
            d = npeak_delay(np.abs(_lowpass(x, fs)), np.abs(_lowpass(y, fs)), PEAK_HEIGHT_UV * scale,
                            PEAK_PROM_UV * scale)
        except NoArtifactPeak as error:
            why[isi_ms] = str(error)
            continue
        if d + isi_frames < 0:
            why[isi_ms] = f"delay {d} puts the template before the epoch"
            continue
        parts.append(artifact[:, d + isi_frames:])
        delays[isi_ms] = d
    if not parts:
        return {"template": None, "delays": delays, "why": why}
    n = min(p.shape[1] for p in parts)
    template = np.mean([p[:, :n] for p in parts], axis=0)
    template[:, :_mround(0.001 * fs)] = 0.0
    return {"template": template, "delays": delays, "why": why}


def _demean(x, fs, post_shift=0):
    #her (2 pre + post) / 3, the post window moved by post_shift samples (pairs: their ISI)
    w = _windows(fs)
    p0, p1 = w["post"]
    pre = x[:, w["pre"]].mean(axis=1)
    post = x[:, p0 + post_shift:p1 + post_shift].mean(axis=1)
    return x - ((2 * pre + post) / 3)[:, None]


def deartifact_condition(data, template, fs: float, single=None, isi_ms=None, scale: float = 1e-6) -> dict:
    """
    Her artifact removal of one average (DEA:446-580)
    Input: data: channels x samples (PAR's average); template: make_template's; single: the single-pulse average (pairs
        only); isi_ms: the pair's protocol ISI (pairs only; None for singles, bursts and probes); scale as make_template
    Steps: demean by (2 pre + post) / 3 (a pair's post window moved by its ISI); a pair is cut to the single's length,
    loses the single and is moved onto its test pulse (her data(:, isi_frames:end), one sample later than the
    template's step) and aligned by her npeak delay d on channel 0; singles, bursts and probes take d = 0. Then d - 1,
    d and d + 1 are tried, keeping the one with the lowest mean over channels of the residual's maximum after the TTL;
    the template is subtracted over the epoch's first round((1 + ARTIFACT_WINDOW_MS) ms * fs) samples only (at 50 kHz
    samples 0-64: to 0.28 ms after the TTL; its pre-TTL part is 0, except that a negative shift trims the template's
    start and so moves its first artifact samples before the TTL, as hers), and the result is demeaned again by
    (2 pre + post) / 3
    The caller routes conditions as hers does (DEA:435-443): rest and zero-amplitude (sham) singles are copied, not
    passed here; uh3 pairs at SKIPPED_PAIRS_MS are left out; a subject in SINGLE_STAND_IN uses that condition as
    the single, for the template and for the pairs
    Returns: {"data": channels x samples (a pair: shorter, time 0 = its test pulse), "shift": the shift kept}
    Raises NoArtifactPeak when a pair can't be aligned (hers stops)
    """
    w = _windows(fs)
    template = np.asarray(template, float)
    if template.shape[1] < w["demean_end"]:
        raise NoArtifactPeak(f"the template ({template.shape[1]} samples) is shorter than her alignment windows")
    template = template - template[:, w["pre"]].mean(axis=1, keepdims=True)
    x = np.asarray(data, float)
    if isi_ms is None:
        x = _demean(x, fs)
        d = 0
    else:
        isi_frames = _mround(isi_ms / 1000 * fs)
        pre = x[:, w["pre"]].mean(axis=1)
        p0, p1 = w["post"] #0-based start, end; hers round(post + isi/1000*fs), 1-based
        post = x[:, _mround(p0 + 1 + isi_ms / 1000 * fs) - 1:_mround(p1 + isi_ms / 1000 * fs)].mean(axis=1)
        x = x - ((2 * pre + post) / 3)[:, None]
        single = np.asarray(single, float)
        if x.shape[1] < single.shape[1]:
            raise NoArtifactPeak("the pair is shorter than the single") #hers stops with an index error
        x = x[:, :single.shape[1]] - single
        x = x[:, isi_frames - 1:] #her tempdata(:, shift_frames:end)
        a, s_end, d_end = w["ttl"] - 1, w["search_end"], w["demean_end"]
        tx = template[0, a:s_end] - template[0, a:d_end].mean()
        ty = x[0, a:s_end] - x[0, a:d_end].mean()
        d = npeak_delay(np.abs(_lowpass(tx, fs)), np.abs(_lowpass(ty, fs)), PEAK_HEIGHT_UV * scale,
                        PEAK_PROM_UV * scale)
    best = None
    for shift in (d - 1, d, d + 1):
        xs, ts = (x[:, shift:], template) if shift > 0 else (x, template[:, -shift:])
        ts = ts[:, :xs.shape[1]] if ts.shape[1] >= xs.shape[1] else \
            np.hstack([ts, np.zeros((ts.shape[0], xs.shape[1] - ts.shape[1]))])
        score = np.mean(np.max((xs - ts)[:, w["ttl"]:], axis=1))
        if best is None or score < best[0]:
            best = (score, shift, xs, ts)
    _, shift, xs, ts = best
    k = _mround(0.001 * fs + ARTIFACT_WINDOW_MS / 1000 * fs)
    out = xs.copy()
    out[:, :k] -= ts[:, :k]
    return {"data": _demean(out, fs), "shift": shift}
