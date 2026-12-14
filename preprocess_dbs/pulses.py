import h5py
import warnings
import collections
import numpy as np
from pathlib import Path


def stim_times(h5_path, voice=None, confirmed_only=True):
    """
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    voice: which stimulator output to keep ("A", "B", ...), None keeps every voice. TDT only: BrainVision files have no voices
    confirmed_only: True keeps only the pulses clean_dbs is sure are real stim (confirmed = 1). TDT pulses always are;
        BrainVision pulses only when a stimulator file backs them up, so some BrainVision blocks need False
    Returns: the pulse times as a numpy array, in seconds from the start of the recording (empty if the block had no stim)
    """
    if not Path(h5_path).is_file():
        raise FileNotFoundError(f"no cleaned file at {h5_path}")
    with h5py.File(h5_path, "r") as f:
        if "stim" not in f:
            raise KeyError(f"{h5_path} has no stim table (cleaned with an old clean_dbs version?)")
        stim = f["stim"]
        times = stim["time"][:]
        keep = np.ones(len(times), dtype=bool) #start with every pulse kept
        if confirmed_only:
            keep &= stim["confirmed"][:] == 1 #&= means "and also": drop any pulse that isn't confirmed
            if len(times) and not keep.any():
                warnings.warn(f"all {len(times)} pulses in {Path(h5_path).name} are unconfirmed, none kept; "
                              "use confirmed_only=False if you trust them")
            elif not keep.all():
                warnings.warn(f"{(~keep).sum()} of {len(times)} pulses in {Path(h5_path).name} are unconfirmed and were dropped")
        if voice is not None:
            keep &= stim["voice"][:] == voice.encode() #the file stores voices as bytes (b"A")
    return times[keep]


_EDGE_S = 1e-9 #slack in s when a time is tested against the end of a tolerance window: far under a sample, over float noise


def classify_pulses(counts, periods, times, voices=None, tol_ms=0.05):
    """
    Gives each pulse its condition label from the stim table: single, paired with its gap, or its position in a burst
    Input:
    counts: the stim table's "count" column, how many pulses are in the group each pulse belongs to
        (1 = single, 2 = paired, 10 = burst). Both pulses of a pair say 2, and the 10 probes after a burst also say 10.
        -1 means unknown, which is every BrainVision file so far (its pulses come from markers)
    periods: the stim table's "period_ms" column, the gap in ms the stimulator puts between pulses of a group.
        For a pair this is its interpulse interval
    times: the stim table's "time" column in seconds. Every group is checked against it (see below). Raises if a time
        is missing or the times are out of order. Two pulses at the same moment are allowed (two voices firing
        together), but on one voice they aren't checked here: condition_windows refuses them
    voices: the stim table's "voice" column, or None (default) for one voice. Each voice is labeled on its own: a table
        with several voices interleaves their pulses (crosstalk blocks fire A and B at the same moments)
    tol_ms: how far apart two periods, or a period and a measured gap, can be and still match (default 0.05 ms, about
        2.4 samples at TDT's 48.8 kHz)
    Returns: a list of labels, one per pulse in the same order as the stim table: "single", "paired_<gap in ms>_<1 or 2>"
        (e.g. "paired_2.89_1" and "paired_2.89_2", first and second pulse of a pair), "burst_1" to "burst_10",
        "burstprobes_1" to "burstprobes_20" (a burst, then 10 slower probes right after it), or "" for a pulse it can't
        label. Warns with how many pulses were left unlabeled and why
    A group only counts when it checks out against the times as well as the counts: its pulses all say that count and
    the same period, they really are one period apart, and nothing (on any voice) comes one period after its last
    pulse or one period before its first, which would mean the train has more pulses than its count or another voice
    pairs with it. A pulse whose group doesn't check out is left unlabeled and the walk moves on one row. Rows past the
    end of the table don't count against a group, so one cut off at the end is labeled as far as it goes, as long as at
    least two of its pulses are there to check. Burst + probes needs the next rows to be a group of 10 at a slower
    rate, starting within 1.5 probe periods of the burst's last pulse. A single is checked against its logged period,
    which for a single is a leftover setting (49.99 ms in uh3021), with one difference: a pulse one such period away
    doesn't count against it when that pulse is the edge of a neighbouring group of the same voice that checks out
    itself, the first pulse of a pair or burst on the next row or the last pulse of the pair or burst labeled just
    before. The older uh increment blocks need this: each of their groups starts 50 ms after the last pulse of the one
    before, so every single has another group's pulse one logged period after it. Singles delivered exactly one such
    period apart still look like a train and are left unlabeled (256 in uh3005's crosstalk assays), as is a single
    whose neighbour one period away is a row that doesn't check out, has an unknown count or is on another voice, or
    that sits one period from any pulse by that pulse's own logged period (a pulse of that row's train or pair with
    the wrong count). So are pairs and bursts that follow each other with a gap equal to their own period: the timing
    can't tell those apart from one longer train.
    Pair names round the gap to 2 decimals, so gaps that round to the same value share a name
    Works on TDT stim tables whose count and period describe each voice's groups (the uh increment blocks). With more
    than one voice it warns, because the labels are per voice: a crosstalk condition depends on both voices (which
    carry current, whether one follows the other), so crosstalk blocks have their own labeller
    (crosstalk.label_events). Left unlabeled, with a warning:
        - BrainVision tables (count -1): their groups have to come from somewhere else first (a sidecar condition
          column, a TTL code or the pulse timing), not built yet
        - the first pulse of a pair split across voices (crosstalk: an A pulse, then a B pulse one gap later). The
          second one usually logs an unrelated period and still comes out "single"
        - tables whose count and period don't match the pulse times (uh3001's crosstalk blocks)
    Not the same as the lab's MATLAB code (parse.m), so its labels won't line up one to one with the lab's output:
        - pairs are named by the stimulator's own gap ("paired_0.45"), not by the lab's lookup names (pp1, pp5 ... pp23),
          which come from the measured gap minus 0.1 ms. Any gap works, with no lookup table and no "CHECK"
        - the lab labels each stim-contact segment on its own; this labels the whole table. Same labels as long as no
          group runs from one segment into the next, as in uh3021
        - the lab's preprocess.m stops at 2601 pulses, so in uh3021 depth1 (3060 pulses) it never labels the last 459.
          This labels them all
        - the lab's loop stops one short, so a group that starts on the last pulse of a segment (e.g. a single) goes
          unlabeled there. This labels it
        - the lab takes a group's count on trust and never looks at the times, so one odd row shifts every label after
          it. Unknown counts are skipped where the lab's loop hangs, and a burst cut off by the end of the table is
          labeled as far as it goes where the lab's code errors
        - the lab calls any 10 count-10 rows after a burst probes, so two bursts in a row become burst + probes there
    """
    counts = np.asarray(counts, dtype=float)
    periods = np.asarray(periods, dtype=float)
    times = np.asarray(times, dtype=float)
    if not (len(counts) == len(periods) == len(times)):
        raise ValueError(f"{len(counts)} counts, {len(periods)} periods and {len(times)} times: all three have to be "
                         "columns of the same stim table")
    if not (np.isfinite(tol_ms) and tol_ms > 0):
        raise ValueError(f"tol_ms has to be a positive number of ms, not {tol_ms}")
    if not np.all(np.isfinite(times)):
        raise ValueError("times has missing or infinite values, so the groups can't be checked")
    if np.any(np.diff(times) < 0):
        raise ValueError("times are out of order: use the stim table's own order, earliest pulse first")
    if voices is None:
        voices = [""] * len(counts) #every pulse is the same voice
    voices = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in voices]) #the file stores voices as bytes (b"A")
    if len(voices) != len(counts):
        raise ValueError(f"{len(voices)} voices but {len(counts)} counts: both have to be columns of the same stim table")
    every_pulse = np.sort(times[np.isfinite(times)]) #all voices, for "nothing comes one period after the group"
    every_period = periods #the same rows as every_pulse: the times were checked above, all known and in order
    labels = [""] * len(counts)
    for voice in dict.fromkeys(voices.tolist()): #each voice on its own, in the order they first appear
        rows = np.flatnonzero(voices == voice) #this voice's rows, in table order
        voice_labels = _label_one_voice(counts[rows], periods[rows], times[rows], every_pulse, every_period, tol_ms)
        for row, label in zip(rows, voice_labels):
            labels[row] = label #back to the row it came from
    if len(set(voices.tolist())) > 1:
        warnings.warn(f"{len(set(voices.tolist()))} voices, labeled one at a time: conditions that involve more than one "
                      "voice (pulses on both at once, one voice's pulse followed by the other's) aren't in these labels")
    unlabeled = np.array([label == "" for label in labels], dtype=bool)
    if unlabeled.any(): #say how many and why, so an empty result is never silent
        no_count = unlabeled & ((counts == -1) | ~np.isfinite(counts))
        no_rule = unlabeled & ~no_count & ~np.isin(counts, [1, 2, 10])
        odd = unlabeled & ~no_count & ~no_rule
        why = []
        if no_count.any():
            why.append(f"{no_count.sum()} have no count (-1, e.g. BrainVision markers): their groups have to come from elsewhere")
        if no_rule.any():
            why.append(f"{no_rule.sum()} have a count with no rule yet ({', '.join(f'{c:g}' for c in sorted(set(counts[no_rule])))})")
        if odd.any():
            why.append(f"{odd.sum()} belong to a group that doesn't check out (its count or period disagrees with its "
                       "neighbors or with the pulse times, e.g. a pair split across voices)")
        warnings.warn(f"{unlabeled.sum()} of {len(labels)} pulses left unlabeled: " + "; ".join(why))
    return labels


def _label_one_voice(counts, periods, times, every_pulse, every_period, tol_ms):
    #the walk through one voice's pulses: m is always the first row of the next group
    labels = [""] *len(counts)
    m = 0
    while m < len(counts):
        if counts[m] == 1 and _is_single(counts, periods, times, every_pulse, every_period, m, tol_ms, labels):
            labels[m] = "single" 
            m += 1 
        elif counts[m] == 2 and _is_group(counts, periods, times, every_pulse, m, 2, tol_ms):
            for p in range(min(2,len(counts)-m)):
                labels[m+p] = f"paired_{periods[m]:.2f}_{p+1}"
            m += 2
        elif counts[m] == 10 and _is_group(counts, periods, times, every_pulse, m, 10, tol_ms):
            if _probes_follow(counts, periods, times, every_pulse, m, tol_ms):
                for k in range(min(20,len(counts) - m)):
                    labels[m+k] = f"burstprobes_{k+1}"
                m += 20
            else:
                for k in range(min(10, len(counts) - m)): #a burst cut off by the end of the table: label only the pulses that are there
                    labels[m+k] = f"burst_{k+1}"
                m += 10
        else:
            m += 1 #an unknown count, or a group that doesn't check out: left unlabeled, and the next row gets its own chance
    return labels


def _is_group(counts, periods, times, every_pulse, m, n, tol_ms, check_before=True):
    #True when rows m to m+n-1 (the ones inside the table) are one real group of n: they all say count n and one known
    #period, they sit one period apart, and nothing on any voice comes one period after the last of them or one period
    #before the first (a train with more pulses than its count, or another voice pairing with it). check_before=False
    #leaves out the look before the first (_probes_follow: a burst comes just before its probes). A single has its
    #own test, _is_single
    if m >= len(counts) or not (np.isfinite(periods[m]) and periods[m] > 0):
        return False
    rows = slice(m, min(m + n, len(counts)))
    if n > 1 and rows.stop - m < 2: #a group cut off after its first pulse: nothing to check it against
        return False
    period = periods[m]
    if not (np.all(counts[rows] == n) and np.all(np.abs(periods[rows] - period) <= tol_ms)):
        return False
    if not np.all(np.abs(np.diff(times[rows]) * 1000 - period) <= tol_ms): #the group's own gaps, in ms
        return False
    places = [times[rows][-1] + period / 1000] #where the next pulse would be if the train went on
    if check_before:
        places.append(times[m] - period / 1000) #and where the one before would be
    for at in places:
        first, last = np.searchsorted(every_pulse, [at - tol_ms / 1000, at + tol_ms / 1000])
        if first != last: #a pulse there
            return False
    return True


def _is_single(counts, periods, times, every_pulse, every_period, m, tol_ms, labels):
    #True when row m (count 1) can be named a single. It logs a known period, and then one of two things holds:
    #1. no pulse on any voice sits one logged period after it or before it (the same test as for a pair or a burst)
    #2. a pulse does, and it is the edge of a neighbouring group of this voice that checks out itself: after the
    #   single, the first pulse of a pair or burst that starts on the next row (_is_group, as the walk will test it);
    #   before it, the last pulse of the pair, burst or burst + probes the walk has just labeled (labels, the walk's
    #   labels so far). Everything is looked at again here with both ends of each window counted in (_EDGE_S of
    #   slack), on both sides, so a pulse right on an end isn't missed. Anything else there counts against the single:
    #   another single, a row whose group doesn't check out, an unknown count, two pulses at once, a pulse on another
    #   voice. So does a pulse at the single's own moment, and so does any pulse, on any voice, that has the single one
    #   of its own logged periods away (within twice the tolerance, because a row's period can sit one tolerance from
    #   its group's): the single would be a pulse of that row's train or pair with the wrong count
    #every_period: the logged period of each pulse of every_pulse
    if not (np.isfinite(periods[m]) and periods[m] > 0):
        return False
    tol = tol_ms / 1000
    places = {1: times[m] + periods[m] / 1000, -1: times[m] - periods[m] / 1000} #where a train's next and previous pulse would be
    if all(np.diff(np.searchsorted(every_pulse, [at - tol, at + tol]))[0] == 0 for at in places.values()):
        return True #1: nothing there

    def near(t): #how many pulses, on all voices, are within the tolerance of time t, and the window's two ends
        low, high = t - tol - _EDGE_S, t + tol + _EDGE_S
        return np.searchsorted(every_pulse, high, side="right") - np.searchsorted(every_pulse, low, side="left"), low, high

    if near(times[m])[0] != 1: #another pulse at the single's own moment
        return False
    for step, at in places.items():
        there, low, high = near(at)
        if there == 0:
            continue
        row = m + step #it has to be one pulse, this voice's neighbouring row
        if not (there == 1 and 0 <= row < len(times) and low <= times[row] <= high):
            return False
        if step == 1 and not (counts[row] in (2, 10)
                              and _is_group(counts, periods, times, every_pulse, row, int(counts[row]), tol_ms)):
            return False
        if step == -1 and labels[row] in ("", "single"):
            return False
    gaps_ms = np.abs(every_pulse - times[m]) * 1000 #from the single to every pulse (itself: 0)
    one_period_away = (gaps_ms > 0) & (np.abs(gaps_ms - every_period) <= 2 * tol_ms + _EDGE_S * 1000)
    return not bool(np.any(one_period_away))


def _probes_follow(counts, periods, times, every_pulse, m, tol_ms):
    #True when the 10 rows after the burst starting at row m are its probes: a real group of 10 at a slower rate that
    #starts right after the burst (within 1.5 probe periods), not a second burst after a pause
    p = m + 10
    if not _is_group(counts, periods, times, every_pulse, p, 10, tol_ms, check_before=False) or periods[p] <= periods[m] + tol_ms:
        return False
    return bool((times[p] - times[p - 1]) * 1000 <= 1.5 * periods[p])


def _pair_position(label):
    #1 or 2 for the first or second pulse of a pair label ("paired_2.89_1", "sham_paired_0.3_2"), otherwise None
    parts = label.split("_")
    if len(parts) >= 3 and parts[-3] == "paired" and parts[-1] in ("1", "2") and parts[:-3] in ([], ["sham"]):
        return int(parts[-1])
    return None


def group_by_gaps(times, max_gap_ms=40.0):
    """
    Splits pulses into groups by the gaps between them: a long gap starts a new group
    Input:
    times: pulse times in seconds, in table order. For BrainVision use the stim table's "time_clock" column, not "time":
        BrainVision glues the data together after a recording dropout, so on "time" a gap across a dropout looks too short
    max_gap_ms: a gap longer than this starts a new group (default 40 ms, which suits UG: its longest common gap inside a
        group is 33.5 ms and its trial clock is 50 ms; only garbled stretches near dropouts have gaps in between)
    Returns: a list of group numbers, one per pulse, counting up from 0
    """
    if not (np.isfinite(max_gap_ms) and max_gap_ms > 0):
        raise ValueError(f"max_gap_ms has to be a positive number of ms, not {max_gap_ms}")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("times have to be known and in order, earliest pulse first")
    groups = [0] * len(times)
    group = 0
    for k in range(1, len(times)):
        gap_ms = (times[k]-times[k-1])*1000
        if gap_ms > max_gap_ms:
            group += 1
        groups[k] = group
    return groups


def label_by_timing(times, clock_times=None, gap_times=(), amplitudes=None, max_gap_ms=40.0, near_gap_s=1.0, burst_tol_ms=0.15,
                    min_groups=5):
    """
    Labels each pulse's condition from the timing alone, for stim tables with no stimulator count (BrainVision, e.g. UG)
    Input:
    times: the stim table's "time" column in seconds (the recording's own time axis, the one epochs are cut on)
    clock_times: the stim table's "time_clock" column (BrainVision). Groups are found on it, because on "time" a gap
        across a recording dropout looks too short (see group_by_gaps). None (default): use times
    gap_times: when the real recording dropouts happen, on the "time" axis: flags/new_segments/time where is_gap is 1
    amplitudes: each pulse's current (uA, or mV where that's all a file has), NaN where unknown, or None. A group whose
        pulses all carry zero current is a sham trial
    max_gap_ms: a longer gap starts a new group (default 40 ms, see group_by_gaps)
    near_gap_s: a group with a pulse this close to a recording dropout is left unlabeled (default 1 s): around a dropout
        the markers come out garbled, as merged or cut-off groups
    burst_tol_ms: how far a burst's gaps can stray from their middle value and still count as even (default 0.15 ms,
        about one sample at UG's 10 kHz)
    min_groups: a condition with fewer groups than this, counted after the other rules, is left unlabeled as a likely
        glitch (default 5: UG's designed conditions repeat 41 times or more, while a few one-off "pairs" at 7.2, 29.7 and
        38.8 ms sit in garbled stretches)
    Returns: a list of labels, one per pulse in the same order: "single", "paired_<gap in ms, to 0.1 ms>_<1 or 2>" (e.g.
        "paired_0.3_1"), "burst_1" to "burst_10", any of these with "sham_" in front when the whole group carries zero
        current, or "" for a pulse it can't label. Warns with how many pulses were left unlabeled and why, and when there
        are no amplitudes (then sham trials can't be told apart from real ones)
    A burst is any 10 evenly spaced pulses inside one group: there's no check of the rate itself (UG's are 7.7 ms).
    Left unlabeled: groups of any other size, 10-pulse groups whose gaps aren't even, groups with two pulses at the same
    moment, groups near a recording dropout,
    the first and last group of the table (the recording may have cut them off), groups that mix zero and nonzero
    current (or zero and unknown), and conditions seen in fewer than min_groups groups
    Built for UG's ERP blocks. Check max_gap_ms on any other block type first (UG's sdcurve and lfp blocks are built
    differently), and filter out marker codes that aren't stim pulses before calling it
    """
    times = np.asarray(times, dtype=float)
    clock = times if clock_times is None else np.asarray(clock_times, dtype=float)
    if len(clock) != len(times) or (amplitudes is not None and len(amplitudes) != len(times)):
        raise ValueError("times, clock_times and amplitudes have to be columns of the same stim table (same length)")
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(clock))):
        raise ValueError("times or clock_times has missing or infinite values, so the gaps can't be measured")
    if np.any(np.diff(clock) < 0) or np.any(np.diff(times) < 0):
        raise ValueError("times are out of order: use the stim table's own order, earliest pulse first")
    for name, value in (("near_gap_s", near_gap_s), ("burst_tol_ms", burst_tol_ms)):
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(f"{name} has to be a number of 0 or more, not {value}")
    if not (isinstance(min_groups, (int, np.integer)) and min_groups >= 1):
        raise ValueError(f"min_groups has to be a whole number of 1 or more, not {min_groups}")
    if not np.all(np.isfinite(np.asarray(gap_times, dtype=float))):
        raise ValueError("gap_times has missing values (NaN)")
    if len(times) == 0:
        return []
    current = np.full(len(times), np.nan) if amplitudes is None else np.asarray(amplitudes, dtype=float)
    dropouts = np.sort(np.asarray(gap_times, dtype=float))
    groups = np.asarray(group_by_gaps(clock, max_gap_ms))
    near_split = np.abs(np.diff(clock) * 1000 - max_gap_ms) <= 0.125 * max_gap_ms #gaps within 12.5% of the split (35-45 ms)
    if near_split.any():
        warnings.warn(f"{near_split.sum()} gaps fall close to max_gap_ms ({max_gap_ms:g} ms), so the split between groups may "
                      "not be clean in this file: check them (in UG they sit in garbled stretches near dropouts)")
    starts = np.flatnonzero(np.r_[True, np.diff(groups) != 0]) #first row of each group
    ends = np.r_[starts[1:], len(times)] #one past its last row
    labels = [""] * len(times)
    why = collections.Counter()
    for i, (a, b) in enumerate(zip(starts, ends)):
        size = b - a
        if i == 0 or i == len(starts) - 1:
            why["are in the first or last group of the table (may be cut off)"] += size
            continue
        lo, hi = np.searchsorted(dropouts, [times[a] - near_gap_s, times[b - 1] + near_gap_s]) #dropouts near the group
        if hi > lo:
            why[f"are within {near_gap_s:g} s of a recording dropout"] += size
            continue
        gaps = np.diff(clock[a:b]) * 1000 #the group's own gaps, in ms
        if np.any(gaps < 0.05): #two pulses at the same moment (a marker logged twice?), not a pair
            why["are in a group with two pulses at the same moment"] += size
            continue
        if size == 1:
            names = ["single"]
        elif size == 2:
            names = [f"paired_{gaps[0]:.1f}_1", f"paired_{gaps[0]:.1f}_2"]
        elif size == 10 and np.all(np.abs(gaps - np.median(gaps)) <= burst_tol_ms):
            names = [f"burst_{k}" for k in range(1, 11)]
        else:
            why["are in a group that isn't a single, a pair or an even 10-pulse burst"] += size
            continue
        if np.all(current[a:b] == 0): #no current in the whole group: a sham trial
            names = ["sham_" + name for name in names]
        elif np.any(current[a:b] == 0):
            why["are in a group that mixes zero and nonzero current"] += size
            continue
        labels[a:b] = names
    groups_seen = collections.Counter() #how many groups each condition has
    for label in labels:
        if label in ("single", "sham_single"):
            groups_seen[label] += 1
        elif label.endswith("_1"): #a pair or burst, counted once by its first pulse ("burst_10" ends in "_10")
            groups_seen[label.rsplit("_", 1)[0]] += 1
    for k, label in enumerate(labels):
        condition = label if label in ("single", "sham_single") else label.rsplit("_", 1)[0]
        if label and groups_seen[condition] < min_groups:
            labels[k] = ""
            why[f"are in a condition seen in fewer than {min_groups} groups (likely a glitch)"] += 1
    if why:
        warnings.warn(f"{sum(why.values())} of {len(labels)} pulses left unlabeled: " +
                      "; ".join(f"{n} {reason}" for reason, n in why.most_common()))
    if np.all(np.isnan(current)):
        warnings.warn("no amplitudes, so sham (zero-current) trials can't be told apart from real ones")
    elif np.any(np.isnan(current)):
        unknown = sum(1 for k, label in enumerate(labels) if label and np.isnan(current[k]))
        if unknown:
            warnings.warn(f"{unknown} labeled pulses have no amplitude, so they could be sham trials labeled as real ones")
    return labels


def artifact_envelope(data, dnu=None):
    """
    How sharp each moment of a recording is, in units of each channel's own noise: for every channel, the absolute
    step from one sample to the next divided by that channel's median absolute step, then the largest over channels.
    A stim artifact is a jump of many noise steps on most channels at once; the noise sits near 1
    Input:
    data: channels x samples, one stream (volts or any unit: each channel is scaled by its own noise); an array or an
        h5py dataset
    dnu: optional do-not-use flags, one per channel; flagged channels are left out
    Returns: the envelope (float32), one value per step (samples - 1 long), and the number of channels used. Flat
        channels (median step 0) and channels with no known step are left out. A step touching a missing sample counts
        as 0, so one gap doesn't remove the channel. All zeros when no channel is usable
    """
    if not hasattr(data, "ndim"): #an h5py dataset stays on disk and is read one channel at a time
        data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"data has to be channels x samples, not shape {data.shape}")
    envelope = np.zeros(max(data.shape[1] - 1, 0), dtype=np.float32) #float32: an hour at 50 kHz is 0.7 GB
    used = 0
    for c in range(data.shape[0]):
        if dnu is not None and dnu[c]:
            continue
        steps = np.abs(np.diff(np.asarray(data[c], dtype=np.float64)))
        known = np.isfinite(steps)
        if not known.any():
            continue
        noise = np.median(steps[known])
        if noise <= 0:
            continue
        steps[~known] = 0.0
        np.maximum(envelope, (steps / noise).astype(np.float32), out=envelope)
        used += 1
    return envelope, used


def audit_markers(envelope, fs, marker_times, window_ms=(-0.1, 1.0), min_size=0.2, min_noise=20.0,
                  min_noise_no_markers=100.0, merge_ms=1.0):
    """
    Checks a pulse table against the recording: does every marker have an artifact, and is there an artifact with no
    marker. The core of stim_audit, on an envelope from artifact_envelope
    Input:
    envelope: artifact_envelope's output; step k is the jump from sample k to sample k + 1
    fs: sample rate in Hz
    marker_times: the pulse table's times in seconds on the recording's own axis (the stim table's "time")
    window_ms: where a marker's artifact may sit, from window_ms[0] to window_ms[1] ms after the marker (the
        artifact starts about 0.06 ms after a BrainVision marker and is over by 0.3 ms)
    min_size: an artifact is at least this fraction of the typical marked artifact (the median of the largest step
        near each marker)
    min_noise: and at least this many noise steps, whatever the markers say. Below the weakest typical artifact in
        the MOTIF and DLPFC files (about 44 noise steps, 2 mA), above most of their noise
    min_noise_no_markers: the threshold when there are no markers, so nothing to measure an artifact against. Higher,
        because the rest files hold bursts of 20 to 50 noise steps a few ms apart (movement, EMG) that are not stim.
        It can miss unmarked stimulation as weak as the 2 mA files'
    merge_ms: steps above the threshold closer than this belong to one artifact
    Limits: one artifact can answer two markers whose windows overlap (a TDT pair 0.45 ms apart has two artifacts
    that merge into one; telling them apart needs the protocol). Markers on the same sample are duplicates and fail
    the audit. An extra transient within merge_ms of a marked artifact joins it and isn't reported. The threshold is
    one per file, so in a file whose artifacts vary a lot a pulse under min_size of the typical one reads as missing
    (marked) or isn't reported (unmarked). A transient on one channel counts
    Returns: a dict
        markers: how many markers
        missing: positions (in marker_times) of the markers with no artifact in their window, markers outside the
            recording included
        duplicates: positions of markers on the same sample as an earlier marker
        unmarked_s: start time (s) of each artifact with no marker in its window, unmarked_size its size as a
            fraction of the typical marked artifact (NaN when there are no markers), unmarked_noise its size in noise
            steps
        typical: the typical marked artifact in noise steps (NaN with no markers), threshold: the size used
        lag_ms: median time from marker to the artifact's first step above the threshold (NaN when none)
        passes: True when every marker has an artifact, no marker is a duplicate and no artifact lacks a marker
    """
    envelope = np.asarray(envelope)
    marker_times = np.asarray(marker_times, dtype=np.float64)
    if not np.isfinite(envelope).all():
        raise ValueError("the envelope has missing values (artifact_envelope never makes them)")
    if not (np.isfinite(fs) and fs > 0):
        raise ValueError(f"fs has to be a positive number, not {fs}")
    if window_ms[0] >= window_ms[1]:
        raise ValueError(f"window_ms has to run forwards, not {window_ms}")
    if not np.isfinite(marker_times).all():
        raise ValueError("marker times have to be known")
    n = len(envelope)
    lo = int(np.floor(window_ms[0] * fs / 1000))
    hi = int(np.ceil(window_ms[1] * fs / 1000))
    centres = np.round(marker_times * fs).astype(np.int64)
    inside = (centres >= 0) & (centres <= n) #a marker on a sample of the recording (n steps = n + 1 samples)
    starts = np.where(inside, np.clip(centres + lo, 0, n), 0)
    stops = np.where(inside, np.clip(centres + hi + 1, 0, n), 0)
    peaks = np.array([float(envelope[a:b].max()) if b > a else 0.0 for a, b in zip(starts, stops)])
    order = np.argsort(centres, kind="stable")
    duplicates = np.sort(order[1:][np.diff(centres[order]) == 0])
    typical = float(np.median(peaks[inside])) if inside.any() else np.nan
    threshold = max(min_noise, min_size * typical) if np.isfinite(typical) else float(min_noise_no_markers)
    has = peaks >= threshold
    lags = []
    for a, b, centre, ok in zip(starts, stops, centres, has):
        if ok:
            first = a + int(np.flatnonzero(envelope[a:b] >= threshold)[0])
            lags.append((first - centre) * 1000 / fs)
    #every run of steps above the threshold, runs closer than merge_ms joined into one artifact
    above = np.flatnonzero(envelope >= threshold)
    gap = max(int(round(merge_ms * fs / 1000)), 1)
    if len(above):
        first_of_run = np.r_[True, np.diff(above) > gap]
        run_start = above[first_of_run]
        run_id = np.cumsum(first_of_run) - 1
        run_peak = np.zeros(len(run_start))
        np.maximum.at(run_peak, run_id, envelope[above])
    else:
        run_start, run_id, run_peak = above, above, np.zeros(0)
    #an artifact is marked when any of its steps falls in some marker's window
    in_window = np.zeros(n + 1, dtype=np.int32)
    np.add.at(in_window, starts, 1)
    np.add.at(in_window, stops, -1)
    covered = np.cumsum(in_window)[:n] > 0
    marked = np.zeros(len(run_start), dtype=bool)
    if len(above):
        np.logical_or.at(marked, run_id, covered[above])
    unmarked = ~marked
    return {"markers": len(marker_times), "missing": np.flatnonzero(~has), "duplicates": duplicates,
            "unmarked_s": run_start[unmarked] / fs,
            "unmarked_size": run_peak[unmarked] / typical if np.isfinite(typical) and typical > 0
            else np.full(unmarked.sum(), np.nan),
            "unmarked_noise": run_peak[unmarked],
            "typical": typical, "threshold": threshold,
            "lag_ms": float(np.median(lags)) if lags else np.nan,
            "passes": bool(has.all() and not len(duplicates) and not unmarked.any())}


def stim_audit(h5_path, stream_type="lfp", **settings):
    """
    Checks a cleaned file's pulse table against its signals: does every marker have a stim artifact, and is there a
    stim artifact with no marker. BrainVision files mark each pulse with a marker that clean_dbs can confirm only
    when a stimulator file lines up, so most cortical-stimulation (MOTIF, DLPFC) pulses are unconfirmed. A profile may
    use unconfirmed pulses only when this audit passes
    Input:
    h5_path: a cleaned file (clean_dbs v7)
    stream_type: which streams to look in (streams whose "type" attribute is this; "lfp" = the lead and ECoG). They
        must share one time axis (rate, start_time and length), or the audit refuses (ValueError)
    settings: passed to audit_markers (window_ms, min_size, min_noise, min_noise_no_markers, merge_ms)
    Returns: audit_markers' dict plus "channels" (how many channels the envelope used) and "fs". Every pulse table row
        counts, confirmed or not
    Run on real data (2026-12-09, the 93 MOTIF and DLPFC files and uh3021 increment1 depth1):
    - 58 of the 76 files with markers pass; the artifact's first big step comes 0.00 to 0.06 ms after the marker
      (median 0.04), at 50 and 10 kHz. uh3021 (TDT): every marker has its artifact, 0.66 ms after it; 4 unmarked
      transients (two before the first pulse)
    - The 18 that fail: a weaker unmarked transient 160 ms after the last pulse of most blocks (where the next triplet
      would start) in 9 files; in two of those (DLPFC), also two unmarked transients 231.6 ms apart inside most
      blocks; 44 markers with no artifact in one file; an unmarked block in one 10 kHz file; in one 4 mA file a run
      of unmarked transients mostly about 16.6 ms apart, before the marked block; single strays in 5; events near
      the floor in the two weakest (2 mA) files. Table: Claude-workspace run/reports/m1_audit_all.csv
    - 16 of the 17 files with no markers pass; one holds 9 irregular transients
    """
    if not Path(h5_path).is_file():
        raise FileNotFoundError(f"no cleaned file at {h5_path}")
    with h5py.File(h5_path, "r") as f:
        if "stim" not in f:
            raise KeyError(f"{Path(h5_path).name} has no stim table (cleaned with an old clean_dbs version?)")
        markers = f["stim"]["time"][:]
        envelope, used, layout = None, 0, set()
        for name in f["streams"]:
            g = f["streams"][name]
            if g.attrs.get("type") != stream_type:
                continue
            #every stream checked must share one time axis: the same rate, start and length (the lead and ECoG of a
            #BrainVision file do). Otherwise an artifact could shift in or out of a window, or a stream's tail go unread
            layout.add((float(g.attrs["fs"]), float(g.attrs.get("start_time", 0.0)), g["data"].shape[1]))
            if len(layout) > 1:
                raise ValueError(f"the {stream_type} streams in {Path(h5_path).name} don't share one time axis "
                                 f"(rate, start, samples: {sorted(layout)}); audit them one at a time")
            dnu = g["channel_dnu"][:] if "channel_dnu" in g else None
            part, n_used = artifact_envelope(g["data"], dnu)
            envelope = part if envelope is None else np.maximum(envelope, part)
            used += n_used
    if envelope is None:
        raise ValueError(f"{Path(h5_path).name} has no {stream_type} stream to audit")
    if used == 0:
        raise ValueError(f"{Path(h5_path).name} has no usable {stream_type} channel to audit")
    fs, start, _ = layout.pop()
    #marker times are on the recording's axis; the envelope counts from the stream's first sample
    result = audit_markers(envelope, fs, markers - start, **settings)
    result["unmarked_s"] = result["unmarked_s"] + start #back on the recording's axis
    result.update(channels=used, fs=fs)
    return result


def label_trains(times, clock_times=None, size=3, group_gap_ms=40.0, train_gap_s=0.5, even_tol_ms=0.15, gap_times=(),
                 near_gap_s=1.0):
    """
    Names each pulse by its place in an evenly spaced group of a set size, for stimulation given as repeated groups:
    theta-burst triplets (MOTIF and DLPFC: three pulses 20 ms apart every 200 ms, in 5 s blocks of 25 triplets or
    trains of 10 every 10 s). BrainVision markers carry no count, so the groups come from the gaps
    Input:
    times: the stim table's "time" column in seconds (the axis epochs are cut on), earliest first
    clock_times: the stim table's "time_clock" column; groups and trains are found on it, because on "time" a gap
        across a recording dropout looks too short (see group_by_gaps). None (default): use times
    size: pulses in a whole group (3 for triplets)
    group_gap_ms: a longer gap starts a new group (40 ms: triplets are 20 ms inside, 160 ms between)
    train_gap_s: a longer gap starts a new train (0.5 s: inside a train the triplets leave 160 ms gaps, and the
        pauses between blocks in the MOTIF and DLPFC files are 0.6 s or more. Garrett's search rule used 1 s, which
        joins blocks 0.6 to 0.99 s apart). Must be longer than group_gap_ms, so a group never spans two trains
    even_tol_ms: how far a group's gaps may stray from their middle value and still count as even (0.15 ms, about a
        sample at 10 kHz)
    gap_times: recording dropouts on the "time" axis (flags/new_segments/time where is_gap is 1)
    near_gap_s: a group with a pulse this close to a dropout is left out (markers come out garbled there)
    Returns: a dict of arrays, one value per pulse in table order:
        label: "group<size>_<place>" (e.g. "group3_3", the third pulse of a triplet, the probe), or "" when left out
        reason: why a pulse is left out ("" when labelled): "not <size> pulses", "uneven gaps", "two pulses at once",
            "near a dropout"
        group: the pulse's group, counting from 0 over every group in the table
        train: its train (groups between gaps over train_gap_s), counting from 0
        place_in_train: its group's place among the whole groups of its train, from 1 (0 when left out)
    A group that is not a whole group of size (a block cut short) is counted and left out, never renamed. The rate
    is not checked, only that the gaps inside a group are even. Warns with how many pulses were left out and why.
    A whole group at the very end of a recording is labelled; whether its epoch fits is the epoch step's question
    Run on real data (2026-12-09, the 74 triplet recordings of MOTIF and DLPFC, against the run table): whole
    triplets equal the table's probes in 72; in the other 2 the last triplet ends within 30 ms of the recording's
    end, which the table doesn't count. 438 of the 453 trains hold exactly 25 triplets (a block) or 10 (a DLPFC
    train); 14 hold fewer and one holds 50 with no pause over 0.5 s inside it. The table's train count differs in 4
    recordings, where it joins trains 0.6 to 0.95 s apart that each hold 25 triplets
    Raises ValueError for times and clock_times of different lengths, missing values, times out of order, size under
    1, a train gap not longer than the group gap, or a group_gap_ms, train_gap_s, even_tol_ms or near_gap_s that isn't a number >= 0 (gaps > 0)
    """
    times = np.asarray(times, dtype=float)
    clock = times if clock_times is None else np.asarray(clock_times, dtype=float)
    if len(clock) != len(times):
        raise ValueError("times and clock_times have to be columns of the same stim table (same length)")
    if not (np.isfinite(times).all() and np.isfinite(clock).all()):
        raise ValueError("times or clock_times has missing or infinite values, so the gaps can't be measured")
    if np.any(np.diff(times) < 0) or np.any(np.diff(clock) < 0):
        raise ValueError("times are out of order: use the stim table's own order, earliest pulse first")
    if not (isinstance(size, (int, np.integer)) and size >= 1):
        raise ValueError(f"size has to be a whole number of 1 or more, not {size}")
    if np.isfinite(train_gap_s) and np.isfinite(group_gap_ms) and train_gap_s * 1000 <= group_gap_ms:
        raise ValueError(f"train_gap_s ({train_gap_s} s) has to be longer than group_gap_ms ({group_gap_ms} ms), or a "
                         "group could span two trains")
    for name, value, low in (("group_gap_ms", group_gap_ms, 0), ("train_gap_s", train_gap_s, 0),
                             ("even_tol_ms", even_tol_ms, None), ("near_gap_s", near_gap_s, None)):
        if not np.isfinite(value) or (value <= 0 if low == 0 else value < 0):
            raise ValueError(f"{name} has to be a number {'over' if low == 0 else 'of'} 0{'' if low == 0 else ' or more'}, "
                             f"not {value}")
    gap_times = np.asarray(gap_times, dtype=float)
    if not np.isfinite(gap_times).all():
        raise ValueError("gap_times has missing or infinite values")
    n = len(times)
    group = np.asarray(group_by_gaps(clock, max_gap_ms=group_gap_ms), dtype=np.int64) if n else np.zeros(0, np.int64)
    train = np.zeros(n, dtype=np.int64)
    if n:
        train[1:] = np.cumsum(np.diff(clock) > train_gap_s)
    label = np.full(n, "", dtype=object)
    reason = np.full(n, "", dtype=object)
    place = np.zeros(n, dtype=np.int64)
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        steps_ms = np.diff(clock[rows]) * 1000
        if len(rows) != size:
            why = f"not {size} pulses"
        elif np.any(steps_ms <= 0):
            why = "two pulses at once"
        elif len(steps_ms) and np.max(np.abs(steps_ms - np.median(steps_ms))) > even_tol_ms:
            why = "uneven gaps"
        elif len(gap_times) and np.min(np.abs(times[rows][:, None] - gap_times[None, :])) <= near_gap_s:
            why = "near a dropout"
        else:
            why = ""
        if why:
            reason[rows] = why
        else:
            label[rows] = [f"group{size}_{k}" for k in range(1, size + 1)]
    #each whole group's place among the whole groups of its train
    for t in np.unique(train):
        whole = [g for g in np.unique(group[train == t]) if label[np.flatnonzero(group == g)[0]] != ""]
        for k, g in enumerate(whole, start=1):
            place[group == g] = k
    if (reason != "").any():
        counts = collections.Counter(reason[reason != ""])
        warnings.warn(f"{(reason != '').sum()} of {n} pulses left out: "
                      + ", ".join(f"{c} {why}" for why, c in sorted(counts.items())))
    return {"label": label, "reason": reason, "group": group, "train": train, "place_in_train": place}
