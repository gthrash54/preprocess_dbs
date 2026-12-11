"""
The cortical-stimulation path (MOTIF and DLPFC): theta-burst triplets given on an ECoG strip, the response read on
the STN lead (and the ECoG). Sarah never ran these recordings, so there is no method of hers to copy: every choice
here is Garrett's written MOTIF rule (2026-12-01, RULE in his erna_search.py), marked PROVISIONAL in
pipeline.PROFILES["cortical"].

    result = run_cortical(h5_path, cases_dir)

The steps, in order:
1. the pulse audit (pulses.stim_audit): the markers are unconfirmed, so the recording runs only if every marker has
   its artifact and no artifact lacks a marker (E117 otherwise)
2. the train labels (pulses.label_trains): each triplet's third pulse is the probe ("group3_3")
3. probes: a probe whose next pulse comes under 50 ms later, or whose epoch leaves the recording, is dropped
4. time 0: the artifact peak, 0 to 1 ms after the marker, one lag per recording from the average of up to 200
   probes on the lead (artifact_lag)
5. per run of probes (a window around probes no more than 2 s apart, so a long recording is never loaded whole): the
   lead and ECoG streams joined, re-referenced and linearly detrended (pipeline.preprocess_segment, no stim contact:
   the lead isn't stimulated, so no lead contact is dropped), each probe cut from -2 to +50 ms
6. every probe of the recording averaged together (epoch.average_condition: each epoch's own mean off, then the
   average's 4 to 6 ms mean off)
7. the not-de-artifacted post-processing (no template: there is no single pulse and no refractory pair), trimmed on
   time 0, as stage 1's not_deartifacted branch

Pulses 1 and 2 of each triplet (19.9 ms epochs) aren't averaged: their short-epoch detrend rule isn't chosen
(PROFILES["cortical"]["short_epochs"] is REQUIRED). Nor are the z-scores (no single pulse to take a baseline from).
"""
import json
import warnings
from collections import Counter
from pathlib import Path

import h5py
import mne
import numpy as np

from preprocess_dbs import errors
from preprocess_dbs.epoch import average_condition, make_epochs
from preprocess_dbs.pulses import label_trains, stim_audit
from preprocess_dbs.to_mne import to_mne

PROFILE = "cortical"
PROBE = "group3_3" #the third pulse of a triplet
CLEAR_MS = 50.0 #a probe's next pulse must come at least this late (his probe_clear_ms)
EPOCH_S = (-0.002, 0.05) #his epoch_s
LAG_SEARCH_MS = (0.0, 1.0) #where the artifact peak is looked for after the marker
WINDOW_GAP_S = 2.0 #probes closer than this share one loaded window
WINDOW_PAD_S = (0.2, 0.12) #signal kept before the first and after the last probe of a window
EDGE_MARGIN_S = 0.002 #a probe's epoch must end this far inside the recording: to_mne reads whole samples only
#the columns of motif_run_table.csv that describe the whole run, so every row of one run must agree on them
RUN_COLUMNS = ("stage", "site", "stim_hemisphere", "stim_contacts", "recording_target", "recording_hemisphere")


def probe_rows(times, labels, duration_s, clear_ms=CLEAR_MS, epoch_s=EPOCH_S, lag_max_ms=LAG_SEARCH_MS[1],
               start_s=0.0):
    """
    Which pulses are probes: each whole triplet's third pulse, if the next pulse comes at least clear_ms later (to
    within 1 ns, so a gap of exactly 50 ms passes) and its epoch (moved up to lag_max_ms later to the artifact peak)
    lies at least EDGE_MARGIN_S inside the recording
    Input:
    times: the stim table's times (s), labels: label_trains' labels, duration_s: the recording's end (s),
    start_s: its first sample's time (s)
    Returns: (the probes' rows in the table, a Counter of why the other third pulses were dropped)
    """
    times = np.asarray(times, dtype=float)
    rows, dropped = [], Counter()
    for k, label in enumerate(labels):
        if label != PROBE:
            continue
        following = times[k + 1] if k + 1 < len(times) else np.inf
        if following - times[k] < clear_ms / 1000 - 1e-9:
            dropped["next pulse too soon"] += 1
        elif (times[k] + epoch_s[0] - EDGE_MARGIN_S < start_s
              or times[k] + lag_max_ms / 1000 + epoch_s[1] + EDGE_MARGIN_S > duration_s):
            dropped["epoch outside the recording"] += 1
        else:
            rows.append(k)
    return np.asarray(rows, dtype=np.int64), dropped


def artifact_lag(h5_path, stream, probe_times, max_probes=200, search_ms=LAG_SEARCH_MS):
    """
    How long after its marker the artifact peaks, in samples: the largest point, search_ms[0] to search_ms[1] ms after
    the marker, of the mean absolute average over the usable lead channels of up to max_probes probes, each demeaned
    on its first 1.5 ms (his measure_lag)
    Returns: (lag in samples, clear: True when that peak is over 5 times the largest value of the first 1.5 ms)
    """
    with h5py.File(h5_path, "r") as f:
        g = f["streams"][stream]
        fs, start = float(g.attrs["fs"]), float(g.attrs.get("start_time", 0.0))
        rows = np.flatnonzero(g["channel_dnu"][:] == 0) if "channel_dnu" in g else np.arange(g["data"].shape[0])
        pre, post, quiet = round(0.002 * fs), round(0.003 * fs), round(0.0015 * fs)
        total, n = None, 0
        for t in np.asarray(probe_times)[:max_probes]:
            s = int(round((t - start) * fs))
            if s - pre < 0 or s + post > g["data"].shape[1]:
                continue
            x = g["data"][:, s - pre:s + post][rows].astype(np.float64)
            x -= x[:, :quiet].mean(axis=1, keepdims=True)
            total = x if total is None else total + x
            n += 1
    if n == 0 or len(rows) == 0:
        raise errors.NoPulseLabels(f"no probe of {Path(h5_path).name} has room for the artifact search")
    level = np.abs(total / n).mean(axis=0)
    a, b = pre + round(search_ms[0] / 1000 * fs), pre + round(search_ms[1] / 1000 * fs)
    peak = a + int(np.argmax(level[a:b + 1]))
    return peak - pre, bool(level[peak] > 5 * level[:quiet].max())


def probe_windows(probe_times, duration_s, gap_s=WINDOW_GAP_S, pad_s=WINDOW_PAD_S, start_s=0.0):
    """Runs of probes no more than gap_s apart, each as (t1, t2, positions in probe_times), padded and kept inside
    the recording (start_s to duration_s)"""
    probe_times = np.asarray(probe_times, dtype=float)
    if not len(probe_times):
        return []
    breaks = np.flatnonzero(np.diff(probe_times) > gap_s) + 1
    out = []
    for part in np.split(np.arange(len(probe_times)), breaks):
        out.append((max(start_s, probe_times[part[0]] - pad_s[0]), min(duration_s, probe_times[part[-1]] + pad_s[1]),
                    part))
    return out


def probe_averages(h5_path, streams, probe_times, lag, leads=("lead1",)):
    """
    Every probe's epoch (-2 to +50 ms around the artifact peak) in every output preprocess_segment makes, one window
    of probes at a time, then all of them averaged together
    Input:
    streams: {name: type} of the streams to read ("lfp" ones joined into one Raw, the first "emg" one as the EMG)
    probe_times: the probes' marker times (s), lag: artifact_lag's samples
    Returns: ({output: Evoked}, {output: (probes, averaged)})
    """
    from preprocess_dbs.pipeline import preprocess_segment #lazy: pipeline imports this module
    lfp = [name for name, kind in streams.items() if kind == "lfp"]
    emg_streams = [name for name, kind in streams.items() if kind == "emg"]
    with h5py.File(h5_path, "r") as f:
        g = f["streams"][lfp[0]]
        fs, start = float(g.attrs["fs"]), float(g.attrs.get("start_time", 0.0))
        duration = start + g["data"].shape[1] / fs
        if emg_streams: #the audit checks the lfp streams' time axis only: an EMG stream not covering it is left out
            e = f["streams"][emg_streams[0]]
            emg_fs, emg_start = float(e.attrs["fs"]), float(e.attrs.get("start_time", 0.0))
            if emg_start > start or emg_start + e["data"].shape[1] / emg_fs < duration:
                errors.warn(errors.ChannelsLeftOut, f"EMG stream {emg_streams[0]} doesn't cover the lfp streams' "
                            "time, so no EMG average is made")
                emg_streams = []
    epochs = {}
    for t1, t2, part in probe_windows(probe_times, duration, start_s=start):
        with warnings.catch_warnings():
            #every marker here is unconfirmed (the audit vouched for them), so to_mne's note about them is noise
            warnings.filterwarnings("ignore", message=".*unconfirmed.*")
            raws = [to_mne(h5_path, name, t1, t2, confirmed_only=False) for name in lfp]
            emg = to_mne(h5_path, emg_streams[0], t1, t2, confirmed_only=False) if emg_streams else None
        raw = raws[0].add_channels(raws[1:], force_update_info=True) if len(raws) > 1 else raws[0]
        #the probes alone, each moved to its artifact peak, in seconds from the Raw's first sample (to_mne's t0: t1
        #rounded down to a whole sample)
        t0 = start + int((t1 - start) * fs) / fs
        onsets = np.asarray(probe_times)[part] + lag / fs - t0
        raw.set_annotations(mne.Annotations(onset=onsets, duration=0.0, description="stim"))
        outputs = preprocess_segment(raw, None, list(leads), emg=emg)
        for output, signal in outputs.items():
            if signal is None:
                continue
            if output == "emg": #the same probes, from the EMG stream's own first sample
                emg_t0 = emg_start + int((t1 - emg_start) * emg_fs) / emg_fs
                emg_onsets = np.asarray(probe_times)[part] + lag / fs - emg_t0
                signal = signal.copy().set_annotations(mne.Annotations(onset=emg_onsets, duration=0.0,
                                                                       description="stim"))
            epochs.setdefault(output, []).append(make_epochs(signal, tmin=EPOCH_S[0], tmax=EPOCH_S[1], event="stim"))
    averages, counts = {}, {}
    for output, parts in epochs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore") #"annotations will be dropped": they aren't used after epoching
            joined = mne.concatenate_epochs(parts, verbose=False) if len(parts) > 1 else parts[0]
        if len(joined) != len(probe_times): #probe_rows keeps every epoch EDGE_MARGIN_S inside: a drop is a bug
            raise RuntimeError(f"{output}: {len(joined)} of {len(probe_times)} probe epochs made")
        averages[output] = mne.EvokedArray(average_condition(joined), joined.info, tmin=joined.tmin, nave=len(joined),
                                           comment=PROBE)
        counts[output] = {PROBE: (len(probe_times), len(joined))}
    return averages, counts


def clean_probe(evoked, fs, crop_ms=None):
    """
    The not-de-artifacted post-processing of the probe average (stage 1's not_deartifacted branch, without the pair
    subtraction): trimmed on time 0 (already the artifact peak), cropped, demeaned, detrended (DBS), smoothed and
    baselined, one channel at a time. Returns clean_conditions' dict, with "deartifacted": None
    """
    from preprocess_dbs.pipeline import _finish_condition, _left_out_rows, _location #lazy: pipeline imports this
    picks = mne.pick_types(evoked.info, dbs=True, ecog=True, exclude=[])
    names = [evoked.ch_names[i] for i in picks]
    types = evoked.get_channel_types(picks=picks)
    info = mne.pick_info(evoked.info, picks)
    branch = "not_deartifacted"
    out = {"deartifacted": None, branch: {}, "peaks": {branch: {}}, "detrend": {branch: {}},
           "left_out": {branch: {}}, "status": {"deartifacted": "no template in the cortical profile (no single pulse, "
                                                                  "no refractory pair)"}}
    averages = {PROBE: evoked.copy().pick(names)}
    left_out = _left_out_rows(averages, names)
    keep = [i for i, name in enumerate(names) if name not in left_out]
    if not keep:
        out["status"][branch] = "no usable channel"
        out["left_out"][branch] = {PROBE: dict(left_out)}
        return out
    data = averages[PROBE].data[keep]
    #time 0 is sample round(2 ms * fs) of the epoch; trim_to_artifact counts peaks from 1 sample before that
    trim = np.ones(len(keep))
    #each lead or strip on its own, as stage 1 (every row trims at the same sample here, so the lengths agree)
    finished, choices, reasons = _finish_condition(data, trim, fs, PROBE, [types[i] for i in keep], False, crop_ms,
                                                   groups=[_location(names[i]) for i in keep])
    full = np.full((len(names), finished.shape[1]), np.nan)
    full[keep] = finished
    peaks = np.full(len(names), np.nan)
    peaks[keep] = trim
    full_choices = [None] * len(names)
    why = dict(left_out)
    for k, i in enumerate(keep):
        full_choices[i] = choices[k]
        if k in reasons:
            why[names[i]] = reasons[k]
            peaks[i] = np.nan
    if why:
        errors.warn(errors.ChannelsLeftOut, f"{branch} {PROBE}: " + "; ".join(f"{n}: {r}" for n, r in why.items()))
    out[branch] = {PROBE: mne.EvokedArray(full, info, tmin=-round(0.002 * fs) / fs, nave=evoked.nave, comment=PROBE)}
    out["peaks"][branch][PROBE] = peaks
    out["detrend"][branch][PROBE] = full_choices
    out["left_out"][branch][PROBE] = why
    out["status"][branch] = "ok" if np.isfinite(full).any() else "no condition could be post-processed"
    return out


def _saturated(h5_path, streams, probe_times, lag_s):
    #epochs overlapping a saturation flag, as average_conditions reports them: {PROBE: (epochs, channel names)}
    from preprocess_dbs.pipeline import block_flags
    stretches = block_flags(h5_path, list(streams))["saturation"]
    hit, channels = 0, set()
    for t in np.asarray(probe_times) + lag_s:
        inside = [s for s in stretches if s["start"] < t + EPOCH_S[1] and s["end"] > t + EPOCH_S[0]]
        if inside:
            hit += 1
            channels.update(str(s["channel"]) for s in inside)
    return {PROBE: (hit, sorted(channels))} if hit else {}


def run_table_row(cases_dir, study_id, run_id):
    """
    The recording's facts from the case tables' motif_run_table.csv: {stage, site, recording_target, ...}, or E106.
    The table has one row per kind of pulse group in a run (a run with stray singles or pairs besides its triplets has
    two or three), so the rows are taken together: the run-level columns (RUN_COLUMNS) must agree, and the row returned
    is the triplet row ("3 pulses" in group_type) if there is one, otherwise the first
    Raises errors.NotInCaseTable (E106) when the table is missing, the run isn't in it, or its rows disagree on a
        run-level column
    """
    import pandas as pd
    path = Path(cases_dir) / "motif_run_table.csv" if cases_dir is not None else None
    if path is None or not path.is_file():
        raise errors.NotInCaseTable("no motif_run_table.csv in the case-table folder, so the stim site isn't known",
                                    next_step="pass the case-table folder holding motif_run_table.csv")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = table[(table["study_id"] == study_id) & (table["run_id"] == run_id)]
    if not len(rows):
        raise errors.NotInCaseTable(f"{study_id} {run_id} is listed 0 times in motif_run_table.csv")
    for column in RUN_COLUMNS:
        if column in rows and rows[column].nunique() > 1:
            raise errors.NotInCaseTable(f"{study_id} {run_id}'s rows in motif_run_table.csv disagree on {column}: "
                                        f"{sorted(rows[column].unique())}")
    triplet = rows[rows.get("group_type", pd.Series("", index=rows.index)).str.startswith("3 pulses")]
    return (triplet if len(triplet) else rows).iloc[0].to_dict()


def recording_row(cases_dir, study_id, run_id) -> dict:
    """
    The recording's case facts: from case_rows.csv (case_rows.py's format, every value with its status) when the
    case-table folder has one, otherwise from motif_run_table.csv (run_table_row: values with no status)
    Returns {"stage", "site", "recording_target", "recording_side", "lead_model", "case_status", "case_row"}: values ""
        when not documented, case_status as case_rows.status_text ("source=motif_run_table" when it came from the run
        table), case_row every value of the row as JSON (case_rows.row_text, or the run table's row)
    Raises errors.CaseRowsBroken (E118) for a case_rows.csv that breaks its format, errors.NotInCaseTable (E106) when
        the recording isn't in the table read
    """
    from preprocess_dbs import case_rows
    path = Path(cases_dir) / "case_rows.csv" if cases_dir is not None else None
    if path is not None and path.is_file():
        row = case_rows.case_row(case_rows.read_case_rows(path), study_id, run_id)
        return {k: row[k] for k in ("stage", "site", "recording_target", "recording_side", "lead_model")} | {
            "case_status": case_rows.status_text(row), "case_row": case_rows.row_text(row)}
    row = run_table_row(cases_dir, study_id, run_id)
    return {"stage": row.get("stage", ""), "site": row.get("site", ""),
            "recording_target": row.get("recording_target", ""),
            "recording_side": row.get("recording_hemisphere", ""), "lead_model": "",
            "case_status": "source=motif_run_table", "case_row": json.dumps(row)}


def cortical_front(h5_path, cases_dir, block: dict) -> dict:
    """
    The checks of a cortical-stimulation recording before its signal is averaged, shared by check.check_block and
    run_cortical: a cleaned file the cortical profile fits, usable streams, its case row (recording_row), the pulse
    audit, the train labels and the probes
    Input: as run_cortical; block is filled in as the facts are read (study_id, block, stage, stim_site, target1,
        lead_model, case_status, case_row), so a refusal still reports what was found
    Returns: {"streams", "lead" (the lead stream's name), "site", "audit" (stim_audit's dict), "times", "labels",
        "probes" (rows of the probes), "dropped" (Counter), "duration" (s), "label_warnings" (text)}
    Raises the coded errors run_cortical lists
    """
    from preprocess_dbs.check import KIND_REASONS, choose_profile, file_kind, read_motif_runs, recording_facts
    from preprocess_dbs.pipeline import block_flags, check_streams
    kind = file_kind(h5_path)
    if kind != "cleaned":
        raise errors.NotACleanedFile(f"{Path(h5_path).name}: {KIND_REASONS[kind]}")
    facts = recording_facts(h5_path)
    block.update(study_id=facts["subject"], block=facts["block"])
    chosen = choose_profile(facts, read_motif_runs(cases_dir))
    if chosen != PROFILE:
        raise errors.WrongProfile(f"the file fits the {chosen!r} profile, not {PROFILE!r}")
    streams = check_streams(h5_path, PROFILE)
    lfp = [name for name, k in streams.items() if k == "lfp"]
    lead = [name for name in lfp if "lead" in name] or lfp
    row = recording_row(cases_dir, facts["subject"], facts["block"])
    site = row["site"].strip() or "unknown"
    block.update(stage=row["stage"], stim_site=site, target1=row["recording_target"], lead_model=row["lead_model"],
                 case_status=row["case_status"], case_row=row["case_row"])
    if "/" in site: #it names the block file's segment
        raise errors.NotInCaseTable(f"the stim site {site!r} holds '/', which can't name a segment")
    audit = stim_audit(h5_path)
    if not audit["passes"]:
        raise errors.PulseAuditFailed(f"{len(audit['missing'])} marker(s) with no artifact, {len(audit['duplicates'])} "
                                      f"duplicate(s), {len(audit['unmarked_s'])} artifact(s) with no marker")
    with h5py.File(h5_path, "r") as f:
        times, clock = f["stim/time"][:], f["stim/time_clock"][:]
        g = f["streams"][lead[0]]
        start = float(g.attrs.get("start_time", 0.0))
        duration = start + g["data"].shape[1] / float(g.attrs["fs"])
        usable = int((g["channel_dnu"][:] == 0).sum()) if "channel_dnu" in g else g["data"].shape[0]
    if usable < 2: #artifact_lag reads the lead, and a pair needs two contacts
        raise errors.NoUsablePair(f"the lead stream {lead[0]} has {usable} usable contact(s)")
    gaps = block_flags(h5_path, list(streams))["gaps"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        labels = label_trains(times, clock_times=clock, gap_times=gaps)["label"]
    rows, dropped = probe_rows(times, labels, duration, start_s=start)
    if not len(rows):
        raise errors.NoPulseLabels(f"no probe ({PROBE} with the next pulse {CLEAR_MS:g} ms or more later) in "
                                   f"{Path(h5_path).name}")
    return {"streams": streams, "lead": lead[0], "site": site, "audit": audit, "times": times, "labels": labels,
            "probes": rows, "dropped": dropped, "duration": duration,
            "label_warnings": [str(w.message) for w in caught]}


def run_cortical(h5_path, cases_dir, crop_ms=None) -> dict:
    """
    One cortical-stimulation recording (MOTIF or DLPFC) from its cleaned file to ERNA measures, in memory: run_block's
    result for profile "cortical" (run_block calls this). The module docstring lists the steps
    Returns run_block's dict. "block" holds study_id, block (the run ID), stage, stim_site, target1 (the recording
    target), lead_model ("" when not documented) and case_status, from recording_row; "segments" one segment named
    after the stim site, with "counts", "saturated", "cleaned" ({output: clean_probe's dict}) and "pulses" (the audit's and the
    labels' tallies, the lag); "measures" one row per DBS bipolar pair of the probe average
    Refused (status "refused", with the code): not a cleaned file (E112), no profile or another profile fits (E111,
    E105), unusable streams (E113), not in case_rows.csv or motif_run_table.csv (E106), a broken case_rows.csv
    (E118), a failed pulse audit (E117), no probe (E202), a lead with fewer than 2 usable contacts (E302, also from
    check_block) or no usable pair (E302), a broken flag table (E116)
    """
    import pandas as pd
    from analyze_dbs import erna
    from preprocess_dbs.check import CLEAN_VERSION
    from preprocess_dbs.pipeline import PROFILES, setting
    out = {"status": "refused", "code": None, "reason": "", "block": {}, "segments": {}, "measures": pd.DataFrame(),
           "run": {"profile": PROFILE, "crop_ms": crop_ms, "input_file": Path(h5_path).name,
                   "settings": json.dumps(PROFILES[PROFILE], default=str, sort_keys=True), "input_clean_version": None}}
    try:
        front = cortical_front(h5_path, cases_dir, out["block"])
        out["run"]["input_clean_version"] = CLEAN_VERSION
        audit, times, rows, site = front["audit"], front["times"], front["probes"], front["site"]
        fs = audit["fs"]
        lag, clear = artifact_lag(h5_path, front["lead"], times[rows])
        if not clear:
            errors.warn(errors.ArtifactLagUnclear, f"the artifact peak isn't clear on the lead; time 0 is the audit's "
                        f"first artifact step, {audit['lag_ms']:.3f} ms after the marker")
            lag = int(round(audit["lag_ms"] / 1000 * fs))
        averages, counts = probe_averages(h5_path, front["streams"], times[rows], lag)
        cleaned = {output: clean_probe(averages[output], fs, crop_ms)
                   for output in ("dbs_bipolar", "dbs_commonavg", "ecog_bipolar", "ecog_commonavg") if output in averages}
        out["segments"][site] = {
            "counts": counts, "saturated": _saturated(h5_path, front["streams"], times[rows], lag / fs),
            "cleaned": cleaned,
            "pulses": {"markers": audit["markers"], "labelled": int(sum(1 for x in front["labels"] if x)),
                       "probes": int(len(rows)), "dropped": dict(front["dropped"]), "lag_ms": lag / fs * 1000,
                       "lag_clear": clear, "label_warnings": front["label_warnings"]}}
        if "dbs_bipolar" not in cleaned or cleaned["dbs_bipolar"]["status"]["not_deartifacted"] != "ok":
            out.update(status="partial", reason="no DBS bipolar probe average could be post-processed")
            return out
        evoked = cleaned["dbs_bipolar"]["not_deartifacted"][PROBE]
        measured = []
        for channel, signal in zip(evoked.ch_names, evoked.data):
            m = erna.erna_measures(signal, evoked.times * 1000, fs, max_peaks=setting(PROFILE, "max_peaks"))
            measured.append({"study_id": out["block"]["study_id"], "block": out["block"]["block"], "stim_site": site,
                             "branch": "not_deartifacted", "condition": PROBE, "channel": channel, **m})
        out.update(status="done", measures=pd.DataFrame(measured))
    except errors.ErnaError as error:
        out["code"], out["reason"], out["segments"] = error.code, str(error), {}
    return out
