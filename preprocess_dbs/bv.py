"""
Stage 2 (BrainVision, externalized leads, UH) pulse labels: Sarah's condition rules
(uh3stage2_create_mat_from_eeg.m:216-321, MAT below; spec_stage2_bv.md section 1.3), read from the pulse times of a
cleaned file instead of her stimulator .dat file matched to the markers by position.

The protocol, as the cleaned files show it (read on all 73 UH stage 2 files on Box): a run starts with a rest marker
(0 uA in the .dat, a 5 or 10 s rest), then singles 50 ms apart, pairs (a conditioning pulse, a test pulse after the
pair's ISI, then 50 ms), bursts of 10 pulses 7.7 ms apart ending in a 500 ms gap ("burstNoProbe"), and bursts of 10
followed by 19 probes 25 ms apart ("burstwProbe" then "probe"). One stim contact per run. Most files hold one run
(1921, 2376 or 2401 pulses); the later recordings hold six runs, one per contact, 10 to 30 s apart, and their
stimulator file matched only the first run's rows (the others have no amplitude). Which contact each run stimulated
isn't in the file: the run number is given, the contact comes from a case table.

Her rules, tested in this order on each pulse m (isi = the gap to the next onset, in ms):
    1. rest: the run's first marker, followed by its rest (a gap of at least REST_MIN_S)
    2. burst without probes: 10 pulses whose 9 gaps are equal, the 10th followed by 500 ms
    3. burst with probes: 10 pulses whose 9 gaps are equal, then 25 ms to the first of 19 probes
    4. probe series: 19 pulses 25 ms apart (a series with no burst before it)
    5. single: followed by 50 ms (amplitude 0: "zero", her sham)
    6. pair: a gap other than 50 ms, then a different gap (the test pulse's 50 ms): conditioning and test
    7. anything else is left unnamed (hers deletes it)
Differences from hers (each in notes_for_walker.md section 1):
    - timing within TOL_MS (0.05 ms) instead of exact equality on the .dat's 0.01 ms values; ISIs are the markers'
      own onset gaps, named to 0.01 ms (her isi_ms, from the .dat)
    - a burst with probes takes its 19 probes with it; hers labels the probes by rule 4, which needs a 25 ms gap after
      the 19th probe, so a run's last series (no next pulse) was deleted and a series could be read as a 25 ms pair
    - a single followed by another single is kept (hers deletes the first, bug 5b.2), and its polarity is written
      (bug 5b.1)
    - runs are split at gaps over RUN_GAP_S, so the rest marker of each run in a six-run file is found
    - a pair needs its test pulse followed by 50 ms, as hers, and a burst without probes its 500 ms tail; at a run's
      end (no next pulse) those checks are waived, and a run's last pulse is a single only when it follows a single
    - a pair is named by the protocol ISI nearest its measured gap (protocol_isi), and its epoch uses that ISI, so
      repeats of one condition are one length
    - usable_runs: a run is kept only if it looks like the protocol as a whole (protocol_problems): a rest marker
      first, every pulse named, bursts 7.7 ms apart, every pair on the list, the 28 pair ISIs each given the same
      number of times. A jittered pair read as its neighbour, a missing or extra marker or another protocol breaks
      that balance. A run cut short (fewer repeats, all balanced) is kept
Polarity (her MAT:229): 3000 uA is "cathodic" as stored (Q9: the sign convention isn't confirmed), 0 is "zero";
no amplitude (a run the stimulator file didn't match) is "unknown"; any other amplitude is refused by the caller
(uh3003 reversal: another protocol).
"""
from collections import Counter

import numpy as np

TOL_MS = 0.05 #timing tolerance; markers sit on a 0.02 ms grid at 50 kHz
SINGLE_MS = 50.0 #a single's gap, and the gap after a pair's test pulse
BURST_TAIL_MS = 500.0 #after the last pulse of a burst without probes
PROBE_MS = 25.0 #between probes, and from a burst with probes to its first probe
BURST_PULSES = 10
PROBES = 19
REST_MIN_S = 1.0 #a run's rest marker is followed by its rest (5 or 10 s)
RUN_GAP_S = 2.0 #runs are 10 to 30 s apart; nothing inside a run is longer than its rest
PROTOCOL_AMPLITUDE_UA = 3000.0
BURST_GAP_MS = 7.7 #between a burst's pulses (130 Hz), on every UH stage 2 file
#the protocol's pair ISIs in ms, onset to onset, read on every UH stage 2 file: 28 per protocol, the 1921-pulse
#version with 16.12 ms, the 1441, 2376 and 2401 versions with 16.0. A pair is named by the nearest one within SNAP_MS
#of its measured gap (markers jitter by up to 0.06 ms: 11.98 for 12.04), so jitter can't split a condition; a gap off
#the list is named as measured and listed in label_bv's "off_list"
PAIR_ISIS_MS = (0.3, 0.4, 0.5, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.5, 4.0, 4.5, 5.0, 5.98,
                7.0, 7.7, 8.0, 10.0, 12.04, 16.0, 16.12, 20.0, 25.0)
SNAP_MS = 0.07


def isi_ms(times) -> np.ndarray:
    """Each pulse's gap to the next onset in ms (onset to onset, her isi_ms); NaN for the last"""
    times = np.asarray(times, float)
    return np.r_[np.diff(times) * 1000, np.nan] if len(times) else np.zeros(0)


def isi_name(gap_ms: float) -> str:
    """Her name for an ISI (PAR:64-75): to 0.01 ms, "." as "dot", trailing zeros dropped: 0.3 -> "0dot3", 7.7 ->
    "7dot7", 50 -> "50"""
    text = f"{round(float(gap_ms), 2):.2f}".rstrip("0").rstrip(".")
    return text.replace(".", "dot")


def protocol_isi(gap_ms: float) -> float:
    """The protocol's pair ISI (PAIR_ISIS_MS) nearest a measured gap, if within SNAP_MS, else the gap itself"""
    near = min(PAIR_ISIS_MS, key=lambda x: abs(x - gap_ms))
    return near if abs(near - gap_ms) <= SNAP_MS else float(gap_ms)


def _on_list(gap_ms: float) -> bool:
    return any(abs(v - gap_ms) <= SNAP_MS for v in PAIR_ISIS_MS)


def split_runs(times, gap_s: float = RUN_GAP_S) -> np.ndarray:
    """The run number (0, 1, ...) of each pulse: a new run after a gap over gap_s"""
    times = np.asarray(times, float)
    if len(times) == 0:
        return np.zeros(0, int)
    gaps = np.r_[0.0, np.diff(times)]
    #a run's rest is a long gap after its first marker, not a run break: a break is a gap over gap_s that doesn't
    #come right after a rest marker
    breaks = np.zeros(len(times), bool)
    for k in np.flatnonzero(gaps > gap_s):
        rest_marker = k == 1 or (k >= 2 and gaps[k - 1] > gap_s)
        breaks[k] = not rest_marker
    return np.cumsum(breaks)


def _eq(a, b, tol=TOL_MS) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol)


def _label_run(isi: np.ndarray, amps: np.ndarray) -> list:
    """Her rules on one run's gaps and amplitudes; "" for a pulse no rule names"""
    n = len(isi)
    lab = [""] * n
    m = 0
    if n and np.isfinite(isi[0]) and isi[0] >= REST_MIN_S * 1000:
        lab[0] = "rest"
        m = 1
    while m < n:
        even = m + BURST_PULSES - 1 < n and all(_eq(isi[k], isi[m]) for k in range(m, m + BURST_PULSES - 1))
        last = m + BURST_PULSES - 1
        if even and isi[m] < PROBE_MS - TOL_MS and (_eq(isi[last], BURST_TAIL_MS) or last == n - 1):
            for k in range(BURST_PULSES):
                lab[m + k] = f"burstNoProbe_{k + 1}"
            m += BURST_PULSES
            continue
        if (even and isi[m] < PROBE_MS - TOL_MS and _eq(isi[last], PROBE_MS) and last + PROBES < n
                and all(_eq(isi[k], PROBE_MS) for k in range(last + 1, last + PROBES))):
            for k in range(BURST_PULSES):
                lab[m + k] = f"burstwProbe_{k + 1}"
            for k in range(PROBES):
                lab[last + 1 + k] = f"probe_{k + 1}"
            m = last + 1 + PROBES
            continue
        if m + PROBES <= n and all(_eq(isi[k], PROBE_MS) for k in range(m, m + PROBES - 1)) and \
                (m + PROBES == n or isi[m + PROBES - 1] >= PROBE_MS - TOL_MS):
            for k in range(PROBES):
                lab[m + k] = f"probe_{k + 1}"
            m += PROBES
            continue
        if _eq(isi[m], SINGLE_MS) or (m == n - 1 and m > 0 and lab[m - 1] in ("single", "single_zero")):
            lab[m] = "single_zero" if amps[m] == 0 else "single"
            m += 1
            continue
        if m + 1 < n and np.isfinite(isi[m]) and not _eq(isi[m], isi[m + 1]) and \
                (_eq(isi[m + 1], SINGLE_MS) or m + 1 == n - 1):
            name = f"pair_isi{isi_name(protocol_isi(isi[m]))}"
            lab[m], lab[m + 1] = f"{name}_cond", f"{name}_test"
            m += 2
            continue
        m += 1
    return lab


def polarity(amplitudes) -> np.ndarray:
    """Her polarity per pulse (MAT:229): "cathodic" for 3000 uA as stored, "zero" for 0, "unknown" for no amplitude,
    "other" for any other value (not her protocol)"""
    a = np.asarray(amplitudes, float)
    out = np.full(len(a), "other", dtype=object)
    out[a == PROTOCOL_AMPLITUDE_UA] = "cathodic"
    out[a == 0] = "zero"
    out[np.isnan(a)] = "unknown"
    return out


def label_bv(times, amplitudes=None) -> dict:
    """
    Stage 2 labels for a recording's pulses (the module docstring has the rules)
    Input: times: pulse onsets in s (the stim table's time, any order); amplitudes: uA per pulse (NaN where the
        stimulator file didn't match), or None for none known
    Returns: {"times" (sorted), "labels" (one per pulse, "" when no rule names it), "runs" (run number per pulse),
              "isi_ms", "polarity", "counts": {run: Counter of labels}, "unnamed": [(time s, why)], "off_list": pair
              gaps (ms) not within SNAP_MS of PAIR_ISIS_MS, "usable_runs": the runs whose every pulse is named, every
              pair on the list and every amplitude 3000 uA, 0 or unknown,
              "other_amplitude": rows whose amplitude is neither 3000 uA, 0 nor missing,
              "unusable": {run: why} for each run not in usable_runs}
    A rest marker is labelled "rest"; it starts the rest, it isn't a pulse to average
    """
    order = np.argsort(np.asarray(times, float), kind="stable")
    times = np.asarray(times, float)[order]
    amps = (np.full(len(times), np.nan) if amplitudes is None else np.asarray(amplitudes, float)[order])
    runs = split_runs(times)
    gaps = isi_ms(times)
    labels = [""] * len(times)
    counts = {}
    for run in np.unique(runs):
        idx = np.flatnonzero(runs == run)
        run_gaps = gaps[idx].copy()
        run_gaps[-1] = np.nan #the gap to the next run isn't part of this run's protocol
        for i, name in zip(idx, _label_run(run_gaps, amps[idx])):
            labels[i] = name
        counts[int(run)] = Counter(_family(labels[i]) for i in idx)
    unnamed = [(float(times[i]), "no stage 2 rule names this pulse") for i, x in enumerate(labels) if not x]
    off_list = sorted({round(float(gaps[i]), 2) for i, x in enumerate(labels) if x.endswith("_cond")
                       and not _on_list(gaps[i])})
    pol = polarity(amps)
    #a run broken off and restarted (uh3017) or another protocol (uh3005's TDT runs) leaves pulses misread as pairs
    usable, unusable = [], {}
    for run in np.unique(runs):
        idx = np.flatnonzero(runs == run)
        why = protocol_problems([labels[i] for i in idx], gaps[idx], pol[idx])
        if why:
            unusable[int(run)] = "; ".join(why)
        else:
            usable.append(int(run))
    return {"times": times, "labels": labels, "runs": runs, "isi_ms": gaps, "polarity": pol, "counts": counts,
            "unnamed": unnamed, "off_list": off_list, "usable_runs": usable, "unusable": unusable,
            "other_amplitude": [float(times[i]) for i in np.flatnonzero(pol == "other")]}


def protocol_problems(labels, gaps, pol) -> list:
    """
    Why one run's labels don't look like the stage 2 protocol as a whole ([] when they do)
    Input: the run's labels, gaps to the next onset (ms) and polarities, in time order
    Checks: a rest marker first; every pulse named; bursts BURST_GAP_MS apart; every pair ISI on PAIR_ISIS_MS;
    len(PAIR_ISIS_MS) - 1 distinct pair conditions (28: the list holds 16.0 and 16.12, one per protocol version), each
    given the same number n of times; no singles or n of them; n or n - 1 bursts of each kind (a run cut short loses
    its last burst); no amplitude off the protocol. Every UH stage 2 run that is the protocol passes (read 2026-12-10)
    """
    why = []
    if not labels or labels[0] != "rest":
        why.append("no rest marker first")
    if not all(labels):
        why.append(f"{sum(not x for x in labels)} pulse(s) no rule names")
    burst = [g for x, g in zip(labels, gaps) if x.startswith("burst") and not x.endswith("_10")]
    if not all(_eq(g, BURST_GAP_MS) for g in burst):
        why.append("burst gaps not 7.7 ms")
    cond = [(x[:-5], g) for x, g in zip(labels, gaps) if x.endswith("_cond")]
    if not all(_on_list(g) for _, g in cond):
        why.append("pair ISI off the protocol list")
    reps = Counter(name for name, _ in cond)
    if len(reps) != len(PAIR_ISIS_MS) - 1 or len(set(reps.values())) > 1:
        why.append(f"{len(reps)} pair conditions, repeats {sorted(set(reps.values()))}")
    elif reps:
        n = next(iter(reps.values()))
        singles = sum(x in ("single", "single_zero") for x in labels)
        if singles not in (0, n):
            why.append(f"{singles} singles for {n} repeats")
        for family in ("burstNoProbe", "burstwProbe"):
            k = sum(x == f"{family}_1" for x in labels)
            if k not in (n, n - 1): #a run cut short loses at most its last burst
                why.append(f"{k} {family} bursts for {n} repeats")
    if (np.asarray(pol) == "other").any():
        why.append("amplitude neither 3000 uA nor 0")
    return why


def _family(label: str) -> str:
    #a label's family for counting: burstNoProbe_3 -> burstNoProbe, pair_isi0dot3_cond -> pair_cond
    if not label:
        return "unnamed"
    if label.startswith("pair_"):
        return "pair_" + label.rsplit("_", 1)[1]
    return label.split("_")[0] if label[-1].isdigit() else label


def bv_condition_windows(times, labels, runs=None, t0_ms: float = -1.0, pair_tail_ms: float = SINGLE_MS,
                         guard_ms: float = 0.0) -> list:
    """
    Her stage 2 epoch windows (PAR:56-84, spec section 1.6), one per labelled pulse to average, in s relative to the
    pulse: (index, condition, tmin, tmax)
    - single, burst pulse, probe: t0_ms to the next onset (hers: exactly at it, bug 5b.12 lists the missing guard;
      guard_ms ends it that much earlier)
    - a pair's conditioning pulse: t0_ms to its ISI + pair_tail_ms (fixed, whatever comes next), named without
      "_cond"; its test pulse gets no epoch of its own. The ISI is the protocol's (protocol_isi of the measured gap),
      as hers takes it from the .dat, so every repeat is one length
    - rest markers and unnamed pulses: none
    - the last pulse of a run (runs: split_runs' numbers; None = one run) has no next onset in its run, so no window,
      unless it is a pair's conditioning pulse (fixed length). Hers took a .dat ISI there and kept the epoch when
      the recording ran long enough, so a run's last pulse (one repeat of one condition) is an epoch fewer here
    """
    times = np.asarray(times, float)
    runs = np.zeros(len(times), int) if runs is None else np.asarray(runs)
    out = []
    for i, label in enumerate(labels):
        if not label or label == "rest" or label.endswith("_test"):
            continue
        if label.endswith("_cond"):
            if i + 1 >= len(times) or runs[i + 1] != runs[i]:
                continue
            gap = protocol_isi((times[i + 1] - times[i]) * 1000)
            out.append((i, label[:-5], t0_ms / 1000, (gap + pair_tail_ms) / 1000))
            continue
        if i + 1 >= len(times) or runs[i + 1] != runs[i]:
            continue
        out.append((i, label, t0_ms / 1000, (times[i + 1] - times[i]) - guard_ms / 1000))
    return out


#her stage 2 bipolar pairs (get_rereference.m in BV analyses, GRR:36-89), (A, B) = A - B as rereference.py takes
#them: her label 2_3 is d2 - d3, the opposite sign of stage 1's (3, 2) for the same contacts. 234 and 567 are virtual
#rings (rereference.add_virtual_rings: only when all three segments survive)
STAGE2_PAIRS = [(2, 3), (3, 4), (4, 2), (5, 6), (6, 7), (7, 5), (2, 5), (3, 6), (4, 7), (1, 234), (567, 234),
                (8, 567)]
MAX_DETREND_ORDER = 5 #REF:118-184: orders 1 to 5
_CHUNK = 1 << 20 #samples per chunk: the fit holds a 6 x 6 matrix, never the recording's design matrix


def _legendre(n: int, start: int, stop: int, order: int) -> np.ndarray:
    #Legendre polynomials 0..order at samples start..stop-1 of n, time scaled to [-1, 1]: well conditioned at any n
    t = 2.0 * np.arange(start, stop) / max(n - 1, 1) - 1.0
    return np.polynomial.legendre.legvander(t, order)


def aic_detrend(data, max_order: int = MAX_DETREND_ORDER) -> tuple:
    """
    Her whole-recording polynomial detrend (REF:118-184), per channel: fit polynomials of order 1 to max_order by
    least squares, score each by AIC = 2 (order + 1) + N log(RSS / N), and subtract the one with the lowest score.
    She fits the standardized channel ((x - mean) / sd); that scales every RSS by the same factor, so the order chosen
    and the trend removed are the same as fitting x itself, which this does. The fit runs in chunks on Legendre
    polynomials of time scaled to [-1, 1] (the same polynomials as her polyfit, better conditioned), so a recording of
    millions of samples needs no design matrix in memory
    Input: data: channels x samples (any units); max_order: the highest order tried
    Returns: (detrended copy, the order chosen per channel)
    A channel with a NaN is left as it is, with order 0
    """
    x = np.atleast_2d(np.asarray(data, float))
    n = x.shape[1]
    out = x.copy()
    orders = np.zeros(x.shape[0], int)
    if n <= max_order + 1:
        return out, orders
    k = max_order + 1
    gram = np.zeros((k, k))
    rhs = np.zeros((x.shape[0], k))
    sq = np.zeros(x.shape[0])
    for start in range(0, n, _CHUNK):
        stop = min(n, start + _CHUNK)
        v = _legendre(n, start, stop, max_order)
        gram += v.T @ v
        rhs += x[:, start:stop] @ v
        sq += np.einsum("ij,ij->i", x[:, start:stop], x[:, start:stop])
    coefs = {}
    for ch in range(x.shape[0]):
        if not np.isfinite(sq[ch]):
            continue
        best = None
        fits = {order: np.linalg.solve(gram[:order + 1, :order + 1], rhs[ch, :order + 1])
                for order in range(1, max_order + 1)}
        #each order's RSS summed from its residuals, as hers (sum(detrended.^2)), not from the normal equations,
        #whose subtraction loses digits when the fit is close
        rss = dict.fromkeys(fits, 0.0)
        for start in range(0, n, _CHUNK):
            stop = min(n, start + _CHUNK)
            v = _legendre(n, start, stop, max_order)
            for order, c in fits.items():
                r = x[ch, start:stop] - v[:, :order + 1] @ c
                rss[order] += r @ r
        for order, c in fits.items():
            aic = 2 * (order + 1) + n * np.log(max(rss[order], np.finfo(float).tiny) / n)
            if best is None or aic < best[0]:
                best = (aic, order, c)
        orders[ch] = best[1]
        coefs[ch] = np.r_[best[2], np.zeros(max_order - best[1])]
    for start in range(0, n, _CHUNK):
        stop = min(n, start + _CHUNK)
        v = _legendre(n, start, stop, max_order)
        for ch, c in coefs.items():
            out[ch, start:stop] -= v @ c
    return out, orders
