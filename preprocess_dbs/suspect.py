"""
Suspect contacts: a contact that is flat (unplugged, or held at zero), or a copy of another channel of its stream
(shorted, bridged, or wired to the same input). A flag changes no number: the pipeline keeps every channel it would
keep without it, and whether to drop flagged contacts is Garrett's call.

    flags = suspect_contacts(h5_path)

How a copy is told apart from two channels that just share their reference: at 50 kHz most of a channel's sample-to-
sample step is the amplifier's own noise, which two independent inputs don't share, so the step of their difference is
about as large as their own steps. Two channels on one input share even that noise, and the step of their difference
is far smaller. Reference noise common to the whole stream makes every pair smaller, so each pair is compared with the
median pair of its stream's channels of the same kind (ECoG with ECoG, lead with lead):
    ratio(a, b) = median |step(a - b)| / min(median |step(a)|, median |step(b)|)
    copy when ratio(a, b) < COPY_RATIO * that median ratio, or when the steps are identical (ratio 0)
Steps within 2 ms before to 20 ms after a pulse are left out (the artifact is common to every channel).

Run on real data (2026-12-09, the first 20 s of every lfp stream of the 92 MOTIF/DLPFC files and uh3021, about
1.5 s per file): no flat channel. Pair ratios fall into two groups, most at 0.24 or more of their stream's median and a
set of groups at 0.003 to 0.13; COPY_RATIO = 0.15 sits between them. Flagged: ECoG copies in 78 files (groups of 2 to
5 contacts, 7 and 10 in three files, often the same contacts across one study's runs) and lead copies in 10
MOTIF/DLPFC files (2 to 4 contacts). uh3021: none. What the groups are (contacts off the brain, a shared input, a
short) isn't known: no recording here has a contact known to be shorted, so the flags are for Garrett to judge.
"""
import h5py
import numpy as np

WINDOW_S = 20.0 #how much of each stream is read, from its start
COPY_RATIO = 0.15
FLAT_ZERO_FRACTION = 0.5 #flat: more than half of the steps outside pulses are exactly zero, or the median step is 0
_PULSE_SPAN_S = (0.002, 0.020)


def _names(g):
    if "channel_names" in g:
        return [x.decode() if isinstance(x, bytes) else str(x) for x in g["channel_names"][:]]
    return [f"ch{k + 1}" for k in range(g["data"].shape[0])]


def _families(g, n):
    #channels compared with each other: ECoG with ECoG and lead with lead (TDT's ecos stream holds both, with
    #different noise levels, which would set one median for two kinds of channel); a stream without groups is one
    if "channel_group" not in g:
        return np.zeros(n, dtype=int)
    groups = [x.decode() if isinstance(x, bytes) else str(x) for x in g["channel_group"][:]]
    kinds = ["ecog" if x.startswith("ecog") else "lead" if x.startswith("lead") else x for x in groups]
    order = sorted(set(kinds))
    return np.array([order.index(k) for k in kinds])


def listed_bads(h5_path, cases_dir):
    """
    The do-not-use lfp channels of a cleaned file that carries no flags of its own (clean_dbs version 6), from the case
    folder's dnu_channels.csv (crosstalk.table_bads), for suspect_contacts' do_not_use
    Input: h5_path: a cleaned clean_dbs file; cases_dir: the case-table folder, or None
    Returns: a set of channel names as to_mne gives them (e.g. {"ecog_a4", "lead1_c3"}), or None for a version 7 file
        (its own flags are read) or when no case folder was given
    Raises errors.NotInCaseTable (E106) when the folder has no dnu_channels.csv
    """
    if cases_dir is None:
        return None
    #lazy: check imports this module
    from preprocess_dbs.check import CLEAN_VERSION, recording_facts
    from preprocess_dbs.crosstalk import table_bads
    facts = recording_facts(h5_path)
    if facts["clean_version"] == CLEAN_VERSION:
        return None
    return table_bads(cases_dir, facts["subject"], facts["stage"], facts["block"])[0]


def suspect_contacts(h5_path, window_s=WINDOW_S, copy_ratio=COPY_RATIO, flat_zero_fraction=FLAT_ZERO_FRACTION,
                     do_not_use=None) -> list:
    """
    The suspect channels of every lfp stream of a cleaned file
    Input:
    h5_path: a cleaned clean_dbs file
    window_s: seconds read from each stream's start (the whole stream if shorter)
    copy_ratio, flat_zero_fraction: the thresholds in the module docstring
    do_not_use: channel names as to_mne gives them (listed_bads), read for a stream with no do-not-use flags of its
        own (a version 6 file); None: such a stream marks none. A stream with flags keeps its own
    Returns: one dict per flagged channel, sorted by stream and channel: {"stream", "channel" (the stored name),
        "flag", "with" (the channels it copies, a list; [] otherwise), "ratio" (its smallest pair ratio over the
        median of its family's pairs; 0 for an exact copy; None otherwise), "do_not_use" (already flagged by clean_dbs)}
        flag is one of:
            "flat": more than flat_zero_fraction of its steps outside pulses are exactly 0, or its median step is 0
            "copy": a pair ratio under copy_ratio times the median of its family's pairs (ECoG and lead channels form
                separate families), or steps identical to another channel's (always, however few the channels)
            "not finite": a NaN or infinite sample in the window, so it can't be judged
    Limits: a family of 2 channels has no median to compare with, so only an exact copy is found there; a family whose
    channels are mostly copies of one another sets a low median and can hide them; a copy at a different gain or
    polarity, or across streams, isn't looked for
    """
    out = []
    with h5py.File(h5_path, "r") as f:
        pulses = f["stim/time"][:] if "stim" in f and "time" in f["stim"] else np.zeros(0)
        for stream, g in f["streams"].items():
            kind = g.attrs.get("type", "")
            if (kind.decode() if isinstance(kind, bytes) else str(kind)) != "lfp":
                continue
            fs, start = float(g.attrs["fs"]), float(g.attrs.get("start_time", 0.0))
            n = min(g["data"].shape[1], int(window_s * fs))
            if n < 4:
                continue
            #step j joins samples j and j+1: a step is left out if either of its samples is inside a pulse's span
            keep = np.ones(n - 1, dtype=bool)
            pre, post = int(np.ceil(_PULSE_SPAN_S[0] * fs)), int(np.ceil(_PULSE_SPAN_S[1] * fs))
            near = (pulses >= start - _PULSE_SPAN_S[1]) & (pulses < start + n / fs + _PULSE_SPAN_S[0])
            for t in pulses[near]:
                k = int(np.floor((t - start) * fs))
                keep[max(0, k - pre - 1):max(0, k + post + 1)] = False
            names = _names(g)
            dnu = g["channel_dnu"][:] if "channel_dnu" in g else np.zeros(len(names), dtype=int)
            if "channel_dnu" not in g and do_not_use:
                #lazy: pipeline imports this module
                from preprocess_dbs.pipeline import _stream_names
                dnu = np.array([int(name in do_not_use) for name in _stream_names(g, stream)[0]])
            #float32 as stored, one channel at a time: a 28-channel TDT stream is about 110 MB of steps
            steps = np.empty((len(names), int(keep.sum())), dtype=np.float32)
            for k in range(len(names)):
                steps[k] = np.diff(g["data"][k, :n])[keep]
            if steps.shape[1] < 3:
                continue
            finite = np.isfinite(steps).all(axis=1)
            for k in np.flatnonzero(~finite):
                out.append({"stream": stream, "channel": names[k], "flag": "not finite", "with": [], "ratio": None,
                            "do_not_use": bool(dnu[k])})
            own = np.full(len(names), np.nan)
            own[finite] = np.median(np.abs(steps[finite]), axis=1)
            flat = finite & ((own == 0) | ((steps == 0).mean(axis=1) > flat_zero_fraction))
            for k in np.flatnonzero(flat):
                out.append({"stream": stream, "channel": names[k], "flag": "flat", "with": [], "ratio": None,
                            "do_not_use": bool(dnu[k])})
            family = _families(g, len(names))
            partners, best = {}, {}
            for fam in np.unique(family):
                live = np.flatnonzero(finite & ~flat & (family == fam))
                ratios = {}
                for i, a in enumerate(live):
                    for b in live[i + 1:]:
                        ratios[(a, b)] = float(np.median(np.abs(steps[a] - steps[b]))) / min(own[a], own[b])
                median = float(np.median(list(ratios.values()))) if len(ratios) >= 3 else np.nan
                for (a, b), r in ratios.items():
                    rel = 0.0 if r == 0 else r / median if median > 0 else np.nan
                    if rel < copy_ratio: #NaN (no median) never passes; an exact copy (0) always does
                        for p, q in ((a, b), (b, a)):
                            partners.setdefault(p, []).append(names[q])
                            best[p] = min(best.get(p, np.inf), rel)
            for k in sorted(partners):
                out.append({"stream": stream, "channel": names[k], "flag": "copy", "with": sorted(partners[k]),
                            "ratio": round(float(best[k]), 4), "do_not_use": bool(dnu[k])})
    return sorted(out, key=lambda d: (d["stream"], d["channel"]))


def flag_text(flags: list) -> str:
    """suspect_contacts' list as one line for a block file, e.g. "lead/dbs5 copy of dbs6 (0.006); ecog/a1 flat" ("" for
    none)"""
    parts = []
    for d in flags:
        what = f"copy of {', '.join(d['with'])} ({d['ratio']:g})" if d["flag"] == "copy" else d["flag"]
        parts.append(f"{d['stream']}/{d['channel']} {what}" + (" [do not use]" if d["do_not_use"] else ""))
    return "; ".join(parts)


def safe_flag_text(h5_path, cases_dir=None) -> str:
    """flag_text(suspect_contacts(h5_path)), or "suspect check failed: <error>" if the check itself fails, so a
    diagnostic never stops a run. With a case folder, a version 6 file's [do not use] marks come from its
    dnu_channels.csv (listed_bads)"""
    try:
        return flag_text(suspect_contacts(h5_path, do_not_use=listed_bads(h5_path, cases_dir)))
    except Exception as error: #noqa: BLE001 - a diagnostic: any failure is reported, never raised
        return f"suspect check failed: {type(error).__name__}: {error}"
