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
import warnings
from pathlib import Path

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
#stand-ins for a missing single pulse, by subject. Hers (DEA:96, 115-132): uh3002 had no singles and used probe 19.
#Not hers (Garrett 2026-12-19): the 2376-pulse protocol has no single either, so those five patients use probe 19 too
SINGLE_STAND_IN = {"uh3002": "probe_19", **{s: "probe_19" for s in ("uh3013", "uh3014", "uh3017", "uh3021", "uh3024")}}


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


#Unit E3: one stage 2 recording through run_block (profile "stage2"). Her REF step (uh3stage2_rereference_filter_erps.m)
#then PAR and DEA above, one run at a time
PROFILE = "stage2"
OUTPUTS = ("dbs_bipolar", "dbs_commonavg")
RUN_PAD_S = (0.01, 0.6) #signal read before a run's rest marker and after its last pulse (a burst's 500 ms tail)


def stim_plan(block_name: str, row: dict, n_runs: int, targets: dict | None = None) -> tuple:
    """
    The stimulated lead and each run's stim contact, from the block's blocks.csv row
    Her REF:57-60 takes the contacts from the digits of the file name's first number; blocks.csv holds the same
    ("contact3" -> 3, "dbs2_5" -> 5) and, for a file of several runs, one contact per run ("2-3-4-5-6-7"), which are
    matched to the runs in time order (PROVISIONAL: the order isn't written down anywhere)
    A blank (and a file blocks.csv doesn't list: stage2_front's stand-in row) gives None for every run: run_stage2 then
    takes each run's contact from its signal (flat_contact), as Garrett chose on 2026-12-15
    Lead: the digit after "dbs" or "lead" in the block name ("dbs2_5", "stage2_lead2"), else lead 1 when one lead is
    in (her stage 2 builds pairs on lead 1 only), else the one target of cases.csv the name holds ("STN", "Gpi":
    targets {1: "STN", 2: "GPi"}). A name that gives lead 2 with one lead in is refused
    Returns: (lead number, [contact per run, or None per run for a blank])
    Raises errors.StimContactsNotHandled (E108) for contacts that aren't one digit per run ("3+ patch-" and the like:
    another protocol), a count that doesn't match the runs, or a lead the name doesn't give with two leads in
    """
    import re
    from preprocess_dbs import errors
    text = str(row.get("stim_contacts", "")).strip()
    if not text:
        return _plan_lead(block_name, row, targets), [None] * n_runs
    if not re.fullmatch(r"\d(-\d)*", text):
        raise errors.StimContactsNotHandled(f"{block_name}: stim contacts {text or 'blank'!r} in blocks.csv aren't one "
                                            "lead contact per run (the stage 2 protocol)")
    contacts = [int(c) for c in text.split("-")]
    if not all(1 <= c <= 8 for c in contacts):
        raise errors.StimContactsNotHandled(f"{block_name}: stim contacts {text} aren't lead contacts 1-8")
    if len(contacts) != n_runs:
        raise errors.StimContactsNotHandled(f"{block_name}: {n_runs} run(s) in the file, {len(contacts)} stim "
                                            f"contact(s) in blocks.csv ({text}), so the runs can't be matched")
    return _plan_lead(block_name, row, targets), contacts


def _plan_lead(block_name: str, row: dict, targets: dict | None) -> int:
    #the stimulated lead, for stim_plan: from "dbs<N>"/"lead<N>" in the name, else lead 1 with one lead in, else the
    #one target the name holds
    import re
    from preprocess_dbs import errors
    m = re.search(r"(?:dbs|lead)(\d)", block_name.lower())
    named = [k for k, t in (targets or {}).items() if str(t).strip() and str(t).strip().lower() in block_name.lower()]
    one_lead = str(row.get("leads_in_place", "")).strip() in ("1", "1.0")
    if m:
        lead = int(m.group(1))
    elif one_lead:
        lead = 1
    elif len(named) == 1:
        lead = named[0]
    else:
        raise errors.StimContactsNotHandled(f"{block_name}: two leads are in and the name doesn't say which was "
                                            "stimulated")
    if lead not in (1, 2):
        raise errors.StimContactsNotHandled(f"{block_name}: lead {lead} in the name")
    if lead == 2 and one_lead:
        raise errors.StimContactsNotHandled(f"{block_name}: the name gives lead 2, and one lead is in")
    return lead


def _times_listed(cases_dir, study_id: str, block: str, stage: str) -> int:
    #how many rows of blocks.csv name this file (0 for a file the lab sheet doesn't list); _case_rows names a missing
    #table
    import pandas as pd
    path = Path(cases_dir) / "blocks.csv"
    if not path.is_file():
        raise FileNotFoundError(f"no blocks.csv in the case-table folder {cases_dir}")
    blocks = pd.read_csv(path, dtype=str, keep_default_na=False)
    #padded cells still count as the file's row (its own checks then read it), so a padded row isn't taken for none
    key = [blocks[c].str.strip() for c in ("study_id", "block", "stage")]
    return int(((key[0] == study_id.strip()) & (key[1] == block.strip()) & (key[2] == stage.strip())).sum())


def _unlisted_row(cases_dir, study_id: str, block: str, stage: str):
    #a stand-in blocks.csv row for a stage 2 file the table doesn't list: status "unlisted", no stim contacts (each
    #run's comes from its signal), the leads in place from the study's targets in cases.csv, and its lead model
    import pandas as pd
    from preprocess_dbs import errors
    path = Path(cases_dir) / "cases.csv"
    if not path.is_file():
        raise FileNotFoundError(f"no cases.csv in the case-table folder {cases_dir}")
    cases = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = cases[cases["study_id"] == study_id]
    if len(rows) != 1:
        raise errors.NotInCaseTable(f"{study_id} {stage} {block} isn't in blocks.csv, and {study_id} is listed "
                                    f"{len(rows)} times in cases.csv, not once")
    case = rows.iloc[0]
    if not case["target1"].strip():
        raise errors.NotInCaseTable(f"{study_id} {stage} {block} isn't in blocks.csv, and {study_id} has no target1 "
                                    "in cases.csv")
    row = {"study_id": study_id, "block": block, "stage": stage, "status": "unlisted", "stim_contacts": "",
           "leads_in_place": "2" if case["target2"].strip() else "1",
           "lead_model": case["lead_model"] if "lead_model" in cases else ""}
    return row, rows[["study_id", "target1", "target2"]]


def stage2_front(h5_path, cases_dir, block: dict) -> dict:
    """
    The checks of a stage 2 recording that need no signal, shared by check_block and run_stage2: a cleaned file (version
    7, or version 6 for UH stage 2: the copies on Box), the stage 2 profile, its blocks.csv row (status match, a 1-3-3-1
    lead), a lead stream, the stage 2 labels (bv.label_bv) with at least one usable run, and each run's stim contact
    Input: as run_block; block is filled in as the facts are read
    A file blocks.csv doesn't list runs on a stand-in row (_unlisted_row): block["listed"] is False and every run's
    contact is None, for run_stage2 to read from the signal
    Returns: {"labels": label_bv's dict, "lead_stream", "fs", "start", "duration", "stim_lead", "contacts" ({run:
        contact, or None when blocks.csv gives none} for every run), "usable" (runs to average), "unusable" ({run: why}), "bads" (table_bads' tuple or None),
        "clean_version"}
    Raises the coded errors run_stage2 lists, FileNotFoundError for a missing case table
    """
    import h5py
    from preprocess_dbs import errors
    from preprocess_dbs.bv import label_bv
    from preprocess_dbs.check import KIND_REASONS, choose_profile, file_kind, read_motif_runs, readable, recording_facts
    from preprocess_dbs.crosstalk import table_bads
    from preprocess_dbs.pipeline import LEAD_LAYOUTS, _case_rows, check_streams, setting
    if not readable(h5_path):
        raise errors.NotACleanedFile(f"{h5_path}: {KIND_REASONS[file_kind(h5_path)]}")
    facts = recording_facts(h5_path)
    study_id, block_name, stage = facts["subject"], facts["block"], facts["stage"]
    block.update(study_id=study_id, block=block_name, stage=stage)
    chosen = choose_profile(facts, read_motif_runs(cases_dir))
    if chosen != PROFILE:
        raise errors.WrongProfile(f"the file fits the {chosen!r} profile, and the block was asked to run as {PROFILE!r}")
    if cases_dir is None:
        raise errors.NotInCaseTable("no case-table folder was given, so the block's row can't be read",
                                    next_step="pass the folder holding blocks.csv and cases.csv (or set ERNA_CASES)")
    #a file blocks.csv doesn't list at all (the lab sheet has no stage 2 rows for 7 UH studies) runs on a stand-in row
    #from cases.csv: its lead from the name, each run's contact from its signal (stim_plan, flat_contact)
    if _times_listed(cases_dir, study_id, block_name, stage) == 0:
        row, targets = _unlisted_row(cases_dir, study_id, block_name, stage)
    else:
        row, targets = _case_rows(cases_dir, study_id, block_name, stage)
        if row["status"] != "match":
            raise errors.CaseNotSettled(f"{study_id} {block_name}: case-table status {row['status'] or 'blank'!r}")
    block["listed"] = row["status"] != "unlisted"
    model = row["lead_model"].strip()
    block.update(lead_model=model, target1=targets.iloc[0]["target1"], target2=targets.iloc[0]["target2"])
    if LEAD_LAYOUTS.get(model) != setting(PROFILE, "lead_layout"):
        raise errors.UnknownLeadModel(f"{study_id}'s lead model in cases.csv is {model or 'blank'!r}; the stage 2 "
                                      f"pairs are for {setting(PROFILE, 'lead_layout')} leads")
    streams = check_streams(h5_path, PROFILE)
    with h5py.File(h5_path, "r") as f:
        version = int(f.attrs["clean_version"])
        leads = [n for n, k in streams.items() if k == "lfp" and "channel_group" in f["streams"][n]
                 and any(g.startswith(b"lead") for g in f["streams"][n]["channel_group"][:])]
        if len(leads) != 1:
            raise errors.UnusableStream(f"{block_name}: {len(leads)} lfp streams hold lead contacts ({leads}); the stage 2 "
                                        "path reads one")
        g = f["streams"][leads[0]]
        if "channel_contact" not in g or not all(c.strip().isdigit() for c in g["channel_contact"].asstr()[:]):
            raise errors.UnusableStream(f"{block_name}: the lead stream {leads[0]} has no contact number per channel")
        fs, start = float(g.attrs["fs"]), float(g.attrs.get("start_time", 0.0))
        duration = start + g["data"].shape[1] / fs
        if "stim" not in f or "time" not in f["stim"]:
            raise errors.NoPulseLabels(f"{block_name} has no stim table")
        times = f["stim/time"][:]
        amps = f["stim/amplitude_ua"][:] if "amplitude_ua" in f["stim"] else None
        confirmed = f["stim/confirmed"][:].astype(bool) if "confirmed" in f["stim"] else np.ones(len(times), bool)
    if (~confirmed).any(): #the profile reads confirmed rows only (pulse_rows "confirmed")
        errors.warn(errors.ChannelsLeftOut, f"{block_name}: {int((~confirmed).sum())} unconfirmed stim row(s) left out")
        times, amps = times[confirmed], (amps[confirmed] if amps is not None else None)
    if not len(times):
        raise errors.NoPulseLabels(f"{block_name} has no pulses (a rest or LFP recording)")
    labels = label_bv(times, amps)
    n_runs = len(np.unique(labels["runs"]))
    lead, contacts = stim_plan(block_name, row, n_runs,
                               targets={1: targets.iloc[0]["target1"], 2: targets.iloc[0]["target2"]})
    block["stim_lead"] = f"lead{lead}"
    if not labels["usable_runs"]:
        raise errors.NoPulseLabels(f"{block_name}: no run is the stage 2 protocol ("
                                   + "; ".join(f"run {r + 1}: {w}" for r, w in labels["unusable"].items()) + ")")
    bads = table_bads(cases_dir, study_id, stage, block_name) if version != 7 else None
    if bads is not None and not bads[2]:
        errors.warn(errors.NoDoNotUseList, f"{study_id} {block_name} isn't in dnu_channels.csv, so its bad channels "
                    "aren't known")
    return {"labels": labels, "lead_stream": leads[0], "fs": fs, "start": start, "duration": duration,
            "stim_lead": lead, "contacts": dict(enumerate(contacts)), "usable": labels["usable_runs"],
            "unusable": labels["unusable"], "bads": bads, "clean_version": version}


def rereference_stage2(data, names, stim_lead: int, commonavg: str = "all") -> dict:
    """
    Her stage 2 re-referencing (GRR:8-89) of the detrended contacts
    Input: data: contacts x samples; names: lead<N>_c<k> per row (bad and stim contacts already removed); stim_lead: its
        pairs come first (her alignment reads the first channel); commonavg: "all" (hers: each contact minus the mean
        of every remaining contact of both leads) or "lead" (each lead's own, as stage 1)
    Returns: {"dbs_bipolar": (data, names), "dbs_commonavg": (data, names)}. Bipolar: bv.STAGE2_PAIRS on each lead,
        "lead1_c2-lead1_c3" = c2 - c3 (her sign), the rings 234 and 567 only when all three segments remain. Her code
        forms pairs on lead 1 only (it reads the contact number from "dbs9".."dbs16" as 9..16); both leads get them here
    """
    from preprocess_dbs.bv import STAGE2_PAIRS
    rows = {n: data[i] for i, n in enumerate(names)}
    order = [stim_lead] + [x for x in (1, 2) if x != stim_lead]
    bip, bip_names = [], []
    for lead in order:
        have = dict(rows)
        for ring in ("234", "567"):
            parts = [f"lead{lead}_c{c}" for c in ring]
            if all(p in have for p in parts):
                have[f"lead{lead}_c{ring}"] = np.mean([have[p] for p in parts], axis=0)
        for a, b in STAGE2_PAIRS:
            na, nb = f"lead{lead}_c{a}", f"lead{lead}_c{b}"
            if na in have and nb in have:
                bip.append(have[na] - have[nb])
                bip_names.append(f"{na}-{nb}")
    if commonavg not in ("all", "lead"):
        raise ValueError(f"commonavg is 'all' or 'lead', not {commonavg!r}")
    ordered = sorted(names, key=lambda n: (order.index(int(n[4])), int(n.split("_c")[1]))) #stim lead first
    groups = [ordered] if commonavg == "all" else [[n for n in ordered if n.startswith(f"lead{x}_")] for x in order]
    car, car_names = [], []
    for group in groups:
        if len(group) < 2:
            continue
        mean = np.mean([rows[n] for n in group], axis=0)
        car += [rows[n] - mean for n in group]
        car_names += [f"{n}-avg" for n in group]
    empty = np.zeros((0, data.shape[1]))
    return {"dbs_bipolar": (np.array(bip) if bip else empty, bip_names),
            "dbs_commonavg": (np.array(car) if car else empty, car_names)}


def _pair_isi(condition: str):
    #a pair condition's protocol ISI in ms from its name (pair_isi0dot3 -> 0.3), None for any other condition
    if not condition.startswith("pair_isi"):
        return None
    return float(condition[len("pair_isi"):].replace("dot", "."))


def deartifact_run(averages: dict, fs: float, study_id: str, scale: float = 1e-6, skip_pairs: bool = True) -> dict:
    """
    Her DEA routing (DEA:66-161, 420-609) over one run's averages of one output: the single (or her stand-in), the
    template from the pairs under ABSREF_MAX_MS, then every condition: rest and sham singles copied, uh3 pairs at
    SKIPPED_PAIRS_MS left out (skip_pairs), the rest de-artifacted
    Input: averages: {condition: channels x samples}; study_id; scale: data units per uV (1e-6 for volts, the
        default, as make_template)
    Returns: {"data": {condition: channels x samples}, "shift": {condition: shift}, "status": "ok" or why there is no
        de-artifacted branch, "left_out": {condition: why}, "single": the condition used as the single, "delays"}
    The run's polarity is one group: 3000 uA cathodic, or unknown where the stimulator file didn't match; zero-amplitude
    singles are their own condition ("single_zero") and copied, as hers
    """
    single_name = SINGLE_STAND_IN.get(str(study_id).strip().lower(), "single")
    out = {"data": {}, "shift": {}, "status": "ok", "left_out": {}, "single": single_name, "delays": {}}
    if single_name not in averages:
        out["status"] = (f"no {single_name} average: her template needs a single pulse (SINGLE_STAND_IN names a "
                         "stand-in by subject)")
        return out
    single = averages[single_name]
    absref = {_pair_isi(c): a for c, a in averages.items() if _pair_isi(c) is not None and _pair_isi(c) < ABSREF_MAX_MS}
    if not absref:
        out["status"] = f"no pair under {ABSREF_MAX_MS:g} ms for the template"
        return out
    made = make_template(single, absref, fs, scale=scale)
    out["delays"] = made["delays"]
    if made["template"] is None:
        out["status"] = "no template: " + "; ".join(f"{k:g} ms pair: {w}" for k, w in made["why"].items())
        return out
    for condition, data in averages.items():
        isi = _pair_isi(condition)
        if condition == "rest" or condition.endswith("_zero"):
            out["data"][condition] = data
            continue
        if skip_pairs and isi is not None and any(abs(isi - s) < 1e-9 for s in SKIPPED_PAIRS_MS):
            out["left_out"][condition] = "uh3 pairs at 20 and 25 ms are left out (hers, DEA:435-436)"
            continue
        try:
            r = deartifact_condition(data, made["template"], fs, single=single if isi is not None else None,
                                     isi_ms=isi, scale=scale)
        except NoArtifactPeak as error:
            out["left_out"][condition] = str(error)
            continue
        out["data"][condition], out["shift"][condition] = r["data"], r["shift"]
    return out


def _evoked(data, names, fs, condition, nave):
    import mne
    info = mne.create_info(list(names), fs, "dbs")
    tmin = 0.0 if condition == "rest" else -ttl_index(fs) / fs
    return mne.EvokedArray(np.asarray(data), info, tmin=tmin, nave=int(nave), comment=condition, verbose=False)


def loudest_contact(data, names, ttl, labels, fs: float, n: int = 20):
    """
    The contact with the largest stim artifact in a run: the median over up to n single pulses (or the run's first
    pulses, when it has no single) of each contact's peak-to-peak from the TTL to 0.5 ms after it. A diagnostic only.
    On the 48 runs of the UH one-run files, whose stim contact is known (2026-12-10), the loudest contact was never the
    stim contact itself but a segment of its own row (2-3-4 or 5-6-7) in 47; so a run whose loudest contact is outside
    its planned stim contact's row may be matched to the wrong contact (same_row; stim_plan's run order)
    Input: data: contacts x samples (before any is dropped); names; ttl: the run's pulse samples; labels: theirs
    Returns: (name, its median peak-to-peak), or ("", nan) when no pulse fits in the data
    """
    sizes = artifact_sizes(data, names, ttl, labels, fs, n)
    if not sizes:
        return "", float("nan")
    name = max(sizes, key=sizes.get)
    return name, sizes[name]


def artifact_sizes(data, names, ttl, labels, fs: float, n: int = 20) -> dict:
    """
    Each contact's stim artifact in a run: the median over up to n single pulses (or the run's first stimulated
    pulses, when it has no single) of its peak-to-peak from the TTL to 0.5 ms after it. Sham pulses at 0 uA
    ("single_zero") make no artifact and are never used
    Input: as loudest_contact
    Returns: {name: median peak-to-peak}, {} when no pulse fits in the data
    """
    pick = [t for t, x in zip(ttl, labels) if x == "single"] or \
        [t for t, x in zip(ttl, labels) if x and x != "rest" and not x.endswith("_zero")]
    span = _mround(0.0005 * fs)
    pick = [t for t in pick if 0 <= t and t + span < data.shape[1]][:n]
    if not pick:
        return {}
    p2p = np.median([np.ptp(data[:, t:t + span + 1], axis=1) for t in pick], axis=0)
    return {name: float(v) for name, v in zip(names, p2p)}


FLAT_RATIO = 0.05 #a stim contact's artifact is at most this share of the loudest (0.012 to 0.023 in 48 known runs)
FLAT_MARGIN = 5.0 #and the next quietest contact's is at least this many times its own (11 to 35 in those runs)


def flat_contact(sizes: dict, lead: int, leave_out=()) -> tuple:
    """
    The stim contact of a run whose blocks.csv row gives none: the stimulated lead's contact that reads flat. In the 48
    runs of the UH stage 2 files whose stim contact blocks.csv gives (2026-12-15), the stim contact was the quietest
    contact of the lead in every one, its artifact 1.2 to 2.3% of the loudest, and the next quietest 11 to 35 times
    larger; the loudest contact was never the stim contact (a segment of its row in 47). The stim contact isn't
    recorded while it stimulates, as in stage 1
    Input: sizes: artifact_sizes' {name: size}; lead: the stimulated lead; leave_out: names that don't set the loudest
        artifact (do-not-use contacts, whose signal can be off). They are still candidates: a dead or saturated contact
        that reads flat beside the stim contact makes two flat contacts, and the run is refused rather than guessed
    Returns: (contact number, how it was chosen) or (None, why not): refused unless the quietest is at most FLAT_RATIO
        of the loudest, and the next quietest is more than FLAT_RATIO of the loudest (it doesn't read flat itself; 16%
        or more in those runs) and at least FLAT_MARGIN times the quietest; refused too when a size isn't a number
    """
    candidates = {int(name.split("_c")[1]): v for name, v in sizes.items() if name.startswith(f"lead{lead}_c")}
    bad = sorted(k for k, v in candidates.items() if not np.isfinite(v))
    if bad:
        return None, f"the artifact of {', '.join(f'c{k}' for k in bad)} can't be measured"
    loudest = max((v for k, v in candidates.items() if f"lead{lead}_c{k}" not in set(leave_out)), default=0.0)
    if len(candidates) < 2 or not loudest > 0:
        return None, f"lead {lead} has {len(candidates)} contact(s), and no usable one with an artifact to compare"
    order = sorted(candidates, key=candidates.get)
    quiet, second = order[0], order[1]
    if not candidates[quiet] <= FLAT_RATIO * loudest:
        return None, (f"no contact reads flat: the quietest, c{quiet}, has {candidates[quiet] / loudest:.1%} of the "
                      f"loudest artifact (at most {FLAT_RATIO:.0%})")
    if not (candidates[second] > FLAT_RATIO * loudest and candidates[second] >= FLAT_MARGIN * candidates[quiet]):
        return None, f"c{quiet} and c{second} both read nearly flat, so the stim contact can't be told"
    return quiet, (f"c{quiet} reads flat ({candidates[quiet] / loudest:.1%} of the loudest artifact; the next quietest, "
                   f"c{second}, {candidates[second] / max(candidates[quiet], 1e-30):.0f} times its size)")


ROWS = ({1}, {2, 3, 4}, {5, 6, 7}, {8}) #the 1-3-3-1 lead's levels


def same_row(contact: int, other: int) -> bool:
    """True when two contacts of a 1-3-3-1 lead are on one level (1; 2-3-4; 5-6-7; 8)"""
    return any(contact in r and other in r for r in ROWS)


def run_stage2(h5_path, cases_dir, crop_ms=None, commonavg: str = "all", skip_pairs: bool = True) -> dict:
    """
    One stage 2 recording (UH BrainVision, externalized leads) from its cleaned file to averaged and de-artifacted
    waveforms, in memory: run_block's result for profile "stage2" (run_block calls this)
    Per usable run (bv.label_bv), one segment named stim<contact> (stim<contact>_run<k> when a contact repeats):
    1. the lead stream from the run's rest marker to 0.6 s after its last pulse; bad contacts (dnu_channels.csv for a
       version 6 file) and the run's stim contact on the stimulated lead removed (her REF:57-90)
    2. each contact detrended by her AIC polynomial (bv.aic_detrend); hers fits the whole recording, here the run's
       stretch, which for a one-run file is nearly the same
    3. re-referenced (rereference_stage2), 4. averaged (average_run), 5. de-artifacted (deartifact_run)
    Returns run_block's dict: "segments" {stim<k>: {"counts", "saturated" ({}), "cleaned": {output: {"not_deartifacted":
    {condition: Evoked}, "deartifacted": {...}, "status", "left_out", "peaks", "detrend"}}, "run" (run number, from 1),
    "detrend_orders"}}; "block" adds stim_lead and "runs_left_out" (text); "measures" is empty: the stage 2 measure
    window isn't chosen (PROFILES["stage2"]["measure_window_ms"] is REQUIRED). Status "partial" when no run's DBS
    bipolar de-artifacted branch was made (no single, no template: reason says why)
    Refused (status "refused", with the code): not a cleaned file (E112), another profile (E105, E111), not in the case
    tables or settled (E106, E107), stim contacts not one per run (E108), not a 1-3-3-1 lead (E115), no usable lead
    stream (E113), no pulses or no usable run (E202)
    crop_ms is accepted for run_block's signature and not used (stage 2 has no post-processing crop)
    """
    import json
    import pandas as pd
    from preprocess_dbs import errors
    from preprocess_dbs.pipeline import PROFILES
    from preprocess_dbs.to_mne import to_mne
    from preprocess_dbs.bv import aic_detrend, bv_condition_windows
    out = {"status": "refused", "code": None, "reason": "", "block": {}, "segments": {}, "measures": pd.DataFrame(),
           "run": {"profile": PROFILE, "crop_ms": crop_ms, "input_file": Path(h5_path).name,
                   "settings": json.dumps(PROFILES[PROFILE], default=str, sort_keys=True), "input_clean_version": None}}
    try:
        front = stage2_front(h5_path, cases_dir, out["block"])
        out["run"]["input_clean_version"] = front["clean_version"]
        lab, fs, start = front["labels"], front["fs"], front["start"]
        out["block"]["runs_left_out"] = "; ".join(f"run {r + 1}: {w}" for r, w in front["unusable"].items())
        bad_names = front["bads"][0] if front["bads"] is not None else set()
        seen, no_contact, read_from_signal = {}, {}, {}
        for run in front["usable"]:
            idx = np.flatnonzero(lab["runs"] == run)
            contact = front["contacts"][run]
            t1 = max(start, lab["times"][idx[0]] - RUN_PAD_S[0])
            t2 = min(front["duration"], lab["times"][idx[-1]] + RUN_PAD_S[1])
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*(do-not-use|older than version 7|clean_dbs version 7).*")
                raw = to_mne(h5_path, front["lead_stream"], t1, t2)
            i0 = int((t1 - start) * fs)
            lead_names = [n for n in raw.ch_names if n.startswith("lead")]
            ttl = np.round((lab["times"][idx] - start) * fs).astype(int) - i0
            sizes = artifact_sizes(raw.get_data(picks=lead_names), lead_names, ttl, [lab["labels"][i] for i in idx], fs)
            loud = max(sizes, key=sizes.get) if sizes else ""
            loud_v = sizes[loud] if sizes else float("nan")
            if contact is None: #blocks.csv gives none: the contact that reads flat (Garrett, 2026-12-15)
                contact, how = flat_contact(sizes, front["stim_lead"],
                                            leave_out=set(bad_names) | set(raw.info["bads"]))
                if contact is None:
                    no_contact[run] = how
                    del raw
                    continue
                read_from_signal[run + 1] = how
                errors.warn(errors.StimContactFromArtifact, f"run {run + 1}: " +
                            ("" if out["block"].get("listed", True) else "the file isn't in blocks.csv; ") +
                            f"stim contact {contact} on lead {front['stim_lead']}: {how}")
            stim = f"lead{front['stim_lead']}_c{contact}"
            keep = [n for n in raw.ch_names if n.startswith("lead") and n != stim and n not in bad_names
                    and n not in raw.info["bads"]]
            if stim not in lead_names:
                raise errors.StimContactsNotHandled(f"run {run + 1}: the stim contact {stim} isn't in the lead stream")
            data, orders = aic_detrend(raw.get_data(picks=keep))
            del raw
            outputs = rereference_stage2(data, keep, front["stim_lead"], commonavg=commonavg)
            del data
            windows = bv_condition_windows(lab["times"][idx], [lab["labels"][i] for i in idx])
            rest = (ttl[0], ttl[1]) if lab["labels"][idx[0]] == "rest" and len(idx) > 1 else None
            name = f"stim{contact}" if contact not in seen else f"stim{contact}_run{run + 1}"
            seen[contact] = True
            segment = {"counts": {}, "saturated": {}, "cleaned": {}, "run": run + 1,
                       "detrend_orders": dict(zip(keep, map(int, orders))), "loudest_contact": loud,
                       "loudest_artifact_v": loud_v}
            if loud and not (loud.startswith(f"lead{front['stim_lead']}_") and
                             same_row(contact, int(loud.split("_c")[1]))):
                errors.warn(errors.ChannelsLeftOut, f"run {run + 1}: the largest artifact is on {loud}, outside the "
                            f"planned stim contact {stim}'s row (check the run order in blocks.csv)")
            for output, (signal, names) in outputs.items():
                if not len(names):
                    continue
                averages = average_run(signal, fs, ttl, windows, rest_samples=rest)
                segment["counts"][output] = {c: (a["n_windows"], a["nave"]) for c, a in averages.items()}
                cleaned = deartifact_run({c: a["data"] for c, a in averages.items()}, fs, out["block"].get("study_id", ""),
                                         scale=1e-6, skip_pairs=skip_pairs)
                nave = {c: a["nave"] for c, a in averages.items()}
                segment["cleaned"][output] = {
                    "not_deartifacted": {c: _evoked(a["data"], names, fs, c, a["nave"]) for c, a in averages.items()},
                    "deartifacted": {c: _evoked(d, names, fs, c, nave[c]) for c, d in cleaned["data"].items()},
                    "status": {"not_deartifacted": "ok",
                               "deartifacted": cleaned["status"] if cleaned["status"] != "ok" or cleaned["data"]
                               else "no condition could be de-artifacted"},
                    "left_out": {"deartifacted": {c: {n: w for n in names} for c, w in cleaned["left_out"].items()}},
                    "left_out_conditions": cleaned["left_out"],
                    "shift": cleaned["shift"], "single": cleaned["single"], "delays": cleaned["delays"]}
            out["segments"][name] = segment
        #done only when every run of the file was usable and every run's DBS bipolar de-artifacted branch was made;
        #the 20 and 25 ms pairs hers leaves out don't count against it
        if no_contact and not out["segments"]:
            raise errors.StimContactsNotHandled("no run's stim contact could be read from its signal: " + "; ".join(
                f"run {r + 1}: {w}" for r, w in no_contact.items()))
        problems = [f"run {r + 1} not usable: {w}" for r, w in front["unusable"].items()]
        problems += [f"run {r + 1} left out: its stim contact can't be read from its signal ({w})"
                     for r, w in no_contact.items()]
        out["block"]["runs_left_out"] = "; ".join(
            [x for x in [out["block"]["runs_left_out"]] if x] +
            [f"run {r + 1}: stim contact not readable from its signal ({w})" for r, w in no_contact.items()])
        notes = [] if out["block"].get("listed", True) else [
            "not in blocks.csv: a stand-in row from cases.csv, the lead from the file name"]
        for name, seg in out["segments"].items():
            bip = seg["cleaned"].get("dbs_bipolar", {})
            status = bip.get("status", {}).get("deartifacted", "no DBS bipolar output")
            if status != "ok":
                problems.append(f"{name}: no de-artifacted branch ({status})")
            failed = {c: w for c, w in bip.get("left_out_conditions", {}).items() if not w.startswith("uh3 pairs")}
            problems += [f"{name} {c}: {w}" for c, w in failed.items()]
            notes.append(f"{name}: run {seg['run']}, single {bip.get('single', '')}, template delays "
                         f"{bip.get('delays', {})}, loudest artifact on {seg['loudest_contact']}, left out "
                         f"{sorted(bip.get('left_out_conditions', {}))}" +
                         (f", stim contact read from its signal: {read_from_signal[seg['run']]}"
                          if seg["run"] in read_from_signal else ""))
        out["block"]["segment_notes"] = "; ".join(notes)
        if problems:
            out.update(status="partial", reason="; ".join(problems))
        else:
            out["status"] = "done"
    except errors.ErnaError as error:
        out["code"], out["reason"], out["segments"] = error.code, str(error), {}
    return out

