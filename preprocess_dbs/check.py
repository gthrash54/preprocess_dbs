"""Says what a recording is and whether the pipeline can run it, before any signal is loaded (erna check <file>).

    report = check_block("uh3021/stage1/increment1_depth1.h5", "path/to/cases")
    print(describe(report))

The questions, in order: is this a cleaned clean_dbs version 7 file (or a raw TDT folder, a BrainVision or .mat file,
an older cleaned file)? Which profile fits it (cohort, stage, pulse table)? Can its streams be used as stored? For a
stage 1 increment block: is it in the case tables and settled there, can it be split at its cable moves, does every
segment have its pulses labelled and a single pulse? Each "no" is a coded status, the same code run_block would give.
"""
import warnings
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from preprocess_dbs import conditions, errors
from preprocess_dbs.pipeline import _stage1_front, _text, block_labels, check_streams, group_sizes_logged

#the clean_dbs file version this toolbox reads (clean_dbs version.py CLEAN_VERSION). Version 7 brought the channel
#do-not-use flags and the case status
CLEAN_VERSION = 7

#the profiles whose path isn't written yet, and what each still needs (run/PIPELINE.md)
_NOT_BUILT = {}


def file_kind(path) -> str:
    """
    What kind of file or folder a path is, from its name and its HDF5 attributes only (no signal is read)
    Input:
    path: any path
    Returns: one of
        "missing"        nothing there
        "tdt_folder"     a folder holding a TDT block (.tsq or .tev files): raw, clean it first
        "folder"         any other folder
        "brainvision"    a .vhdr, .vmrk or .eeg file: raw, clean it first
        "mat"            a .mat file (a TDT export, or one of Sarah's outputs). Checked before HDF5: a version 7.3 .mat
                         is an HDF5 file too
        "cleaned"        an HDF5 file with clean_version == CLEAN_VERSION
        "cleaned_other"  an HDF5 file from another clean_dbs version
        "other_h5"       an HDF5 file with no clean_version: not from clean_dbs (the older DBS Derivatives files built
                         from TDT .mat exports have none, nor do Sarah's reference files)
        "unknown"        anything else
    """
    p = Path(path)
    if not p.exists():
        return "missing"
    if p.is_dir():
        #any() stops at the first match, so a big folder isn't listed in full
        return "tdt_folder" if any(p.glob("*.tsq")) or any(p.glob("*.tev")) else "folder"
    suffix = p.suffix.lower()
    if suffix in (".vhdr", ".vmrk", ".eeg"):
        return "brainvision"
    if suffix == ".mat":
        return "mat"
    if h5py.is_hdf5(p):
        with h5py.File(p, "r") as f:
            version = f.attrs.get("clean_version")
        if version is None:
            return "other_h5"
        return "cleaned" if int(version) == CLEAN_VERSION else "cleaned_other"
    return "unknown"


#the one older clean_dbs version read too, for the UH cohort's stage 1 and stage 2 files: their cleaned copies on Box
#are version 6. 6 to 7 changed no signal and no pulse table; 7 added channel_dnu, built from _cases/dnu_channels.csv,
#which each UH path applies itself from the case folder's copy of that table (crosstalk.table_bads)
OLDER_VERSION = 6


def readable(path) -> bool:
    """
    True for a cleaned file this toolbox reads: clean_dbs version CLEAN_VERSION, or a version 6 UH stage 1 or stage 2
    file (OLDER_VERSION: the UH copies on Box are version 6; an increment block, a crosstalk block or a stage 2
    recording then takes its do-not-use channels from dnu_channels.csv). Everything else needs cleaning again
    (file_kind says what it is)
    """
    kind = file_kind(path)
    if kind == "cleaned":
        return True
    if kind != "cleaned_other":
        return False
    with h5py.File(path, "r") as f:
        version = int(f.attrs["clean_version"])
    if version != OLDER_VERSION:
        return False
    facts = recording_facts(path)
    if str(facts.get("cohort", "")).lower() not in ("uh", "synthetic"):
        return False
    return facts.get("stage") in ("stage1", "stage2")


def recording_facts(h5_path) -> dict:
    """
    The facts choose_profile and describe read from a cleaned file: its info attributes, its streams and its pulse table
    Input:
    h5_path: a cleaned clean_dbs file
    Returns: {"clean_version", "subject", "block", "stage", "cohort", "case_status" (clean_dbs's own cross-check),
        "streams": {name: {"type", "device", "fs", "units", "channels"}},
        "pulses": rows in the stim table (0 without one), "confirmed": how many clean_dbs is sure of,
        "group_sizes": True if every row has a group size (count >= 1, as TDT logs; a pulse at exactly t = 0 may have
            none, pipeline.group_sizes_logged), False if any other row hasn't (the BrainVision tables have -1), None
            with no pulses}
    """
    with h5py.File(h5_path, "r") as f:
        info = {k: _text(v) for k, v in f["info"].attrs.items()} if "info" in f else {}
        facts = {"clean_version": int(f.attrs.get("clean_version", -1))}
        for key in ("subject", "block", "stage", "cohort", "case_status"):
            facts[key] = info.get(key, "")
        facts["streams"] = {}
        for name, g in (f["streams"].items() if "streams" in f else []):
            facts["streams"][name] = {"type": _text(g.attrs.get("type", "")), "device": _text(g.attrs.get("device", "")),
                                      "fs": float(g.attrs.get("fs", np.nan)), "units": _text(g.attrs.get("units", "")),
                                      "channels": int(g["data"].shape[0]) if "data" in g else 0}
        stim = f["stim"] if "stim" in f else None
        n = int(stim["time"].shape[0]) if stim is not None and "time" in stim else 0
        facts["pulses"] = n
        facts["confirmed"] = int(np.sum(stim["confirmed"][:])) if n and "confirmed" in stim else 0
        if n == 0:
            facts["group_sizes"] = None
        else:
            counts = stim["count"][:] if "count" in stim else np.array([])
            facts["group_sizes"] = group_sizes_logged(stim["time"][:], counts)
    return facts


def choose_profile(facts: dict, motif_runs=None) -> str:
    """
    The profile a recording runs under, from its cohort, its stage and its pulse table
    Input:
    facts: recording_facts' dict (cohort, stage, subject, block, group_sizes and the streams' devices are read)
    motif_runs: the case tables' motif_runs.csv as a pandas table (study_id, run_id, disposition), or None. Needed for
        the MOTIF and DLPFC cohorts, whose files don't say which protocol they hold
    Returns: "stage1", "stage2", "cortical" or "crosstalk" (a uh stage 1 block whose name holds "crosstalk":
        crosstalk.is_crosstalk_block)
    Raises errors.NoProfile (E111) when:
        - a uh file's stage is neither stage1 nor stage2, or a stage1 file's pulse table has no group size on some row
          (a BrainVision table: the stage 1 labeller and the cable-move split read the group size), or one of its
          streams was recorded on BrainVision (stage 1 is the TDT rig)
        - a uh stage2 file with a stream recorded on another device than BrainVision (a stage 2 block on the TDT rig)
        - a MOTIF or DLPFC run isn't listed once in motif_runs.csv, or is listed as something other than "candidate
          stimulation" (a baseline or a withheld run), or motif_runs.csv wasn't given
        - any other cohort: UG, BPP, PP and the rest have no profile yet
    The cohort "synthetic" is testing.make_block's and goes by its stage, as uh does
    """
    cohort, stage = facts.get("cohort", "").lower(), facts.get("stage", "")
    where = f"{facts.get('subject', '?')} {facts.get('block', '?')}"
    if cohort in ("uh", "synthetic"):
        if stage == "stage1":
            if facts.get("group_sizes") is False:
                raise errors.NoProfile(f"{where} says stage1, but its pulse table has no group size (count) on every "
                                       "row, as a BrainVision table hasn't: the stage 1 steps can't read it")
            brainvision = sorted(n for n, s in facts.get("streams", {}).items() if s.get("device") == "brainvision")
            if brainvision:
                raise errors.NoProfile(f"{where} says stage1, but stream(s) {brainvision} were recorded on "
                                       "BrainVision: the stage 1 steps are for the TDT rig")
            from preprocess_dbs.crosstalk import is_crosstalk_block
            return "crosstalk" if is_crosstalk_block(facts.get("block", "")) else "stage1"
        if stage == "stage2":
            #stage 2 is the externalized leads on BrainVision; a stage 2 block taken on the TDT rig (streams on its
            #ecogdbs and emg devices) has no path yet. "synthetic" is testing.make_block's device
            other = sorted(n for n, s in facts.get("streams", {}).items()
                           if s.get("device", "") not in ("brainvision", "synthetic", ""))
            if other:
                raise errors.NoProfile(f"{where} says stage2, but stream(s) {other} weren't recorded on BrainVision: "
                                       "the stage 2 steps are for the BrainVision recordings of the externalized leads")
            return "stage2"
        raise errors.NoProfile(f"{where}: a {cohort} file with stage {stage or 'blank'!r}, not stage1 or stage2")
    if cohort in ("motif", "dlpfc"):
        if motif_runs is None:
            raise errors.NoProfile(f"{where}: a {cohort} file, and without motif_runs.csv its protocol can't be told",
                                   next_step="pass the case-table folder holding motif_runs.csv")
        rows = motif_runs[(motif_runs["study_id"] == facts.get("subject")) & (motif_runs["run_id"] == facts.get("block"))]
        if len(rows) != 1:
            raise errors.NoProfile(f"{where} is listed {len(rows)} times in motif_runs.csv, not once (only the "
                                   "MOTIF runs are)")
        disposition = rows.iloc[0]["disposition"]
        if disposition != "candidate stimulation":
            raise errors.NoProfile(f"{where} is a {disposition!r} run in motif_runs.csv, not a stimulation run")
        return "cortical"
    raise errors.NoProfile(f"{where}: no profile for the {cohort or 'blank'!r} cohort yet")


def read_motif_runs(cases_dir):
    #motif_runs.csv from the case-table folder, or None if there's no folder or no such table
    if cases_dir is None or not (Path(cases_dir) / "motif_runs.csv").is_file():
        return None
    import pandas as pd
    return pd.read_csv(Path(cases_dir) / "motif_runs.csv", dtype=str, keep_default_na=False)


KIND_REASONS = {
    "missing": "there is nothing at this path",
    "tdt_folder": "a raw TDT block folder",
    "folder": "a folder, not a file",
    "brainvision": "a raw BrainVision file",
    "mat": "a .mat file (a TDT export or a saved output), not a cleaned file",
    "cleaned_other": "a cleaned file from another clean_dbs version",
    "other_h5": "an HDF5 file with no clean_dbs version (the older DBS Derivatives format, or a saved output)",
    "unknown": "not a file type the pipeline knows",
}


def check_block(path, cases_dir=None) -> dict:
    """
    Says what a recording is, which profile fits it, and whether run_block can run it, without loading the signal
    Input:
    path: a cleaned file, or anything else (a raw folder, a .vhdr ...): it says what that is
    cases_dir: the case-table folder (blocks.csv, cases.csv, motif_runs.csv), or None. Without it a stage 1 block is
        refused E106 and a MOTIF or DLPFC run E111, since neither can be placed
    Returns: {
        "path": the path as text, "kind": file_kind's answer,
        "status": "ready" (run_block will run it), "waiting" (a profile fits, but its path isn't written: E114) or
            "refused",
        "code", "reason", "next_step": None and "" when ready; otherwise the error's code, message and next step,
        "profile": the chosen profile or None,
        "facts": recording_facts' dict (empty if the file couldn't be read),
        "block": {study_id, block, stage, depth, increment, lead_model, stim_lead} as far as a stage 1 block was read,
        "segments": stage 1 only, {"stim2": {"t1", "t2", "pulses", "conditions": {label: pulses}, "unlabelled",
            "saturated" and "gaps" (segment_block's flags inside the window)}, ...},
        "dropped_streams": {name: type} of the streams the steps don't read (stage 1 only),
        "rest": the rest window (t1, t2) or None (stage 1 only),
        "warnings": the text of every warning the checks raised (unnamed pulse groups, odd pauses ...),
        "suspect_contacts": suspect.suspect_contacts' list, for a recording found ready (absent otherwise; if the
            check itself fails, "warnings_suspect" says why and the verdict stands)
    }
    The checks for a stage 1 block are run_block's own (pipeline._stage1_front), then the labels: a segment with no
    label is refused E202 and one with no single before its last pulse E502 here, before any signal is read, where
    run_block finds them while averaging. Not predicted here: a lead left with no usable pair once the do-not-use
    contacts and the stim contact are out (run_block refuses it E302), and pulse times that break the epoch windows
    Raises nothing for a recording's problems; a bug or an unreadable case table (FileNotFoundError) still raises
    """
    report = {"path": str(path), "kind": None, "status": "refused", "code": None, "reason": "", "next_step": "",
              "profile": None, "facts": {}, "block": {}, "segments": {}, "dropped_streams": {}, "rest": None,
              "warnings": []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            report["kind"] = kind = file_kind(path)
            if not readable(path):
                raise errors.NotACleanedFile(f"{Path(path).name}: {KIND_REASONS[kind]}")
            facts = report["facts"] = recording_facts(path)
            profile = report["profile"] = choose_profile(facts, read_motif_runs(cases_dir))
            if profile == "cortical": #MOTIF and DLPFC: the same front checks as cortical.run_cortical
                from preprocess_dbs.cortical import cortical_front
                front = cortical_front(path, cases_dir, report["block"])
                audit = front["audit"]
                report["pulses"] = {"markers": audit["markers"], "probes": int(len(front["probes"])),
                                    "dropped": dict(front["dropped"]), "audit_lag_ms": audit["lag_ms"]}
            elif profile == "stage2": #UH stage 2: the same front checks as stage2.run_stage2
                from preprocess_dbs.stage2 import stage2_front
                front = stage2_front(path, cases_dir, report["block"])
                report["pulses"] = {"pulses": int(len(front["labels"]["times"])),
                                    "runs": int(len(np.unique(front["labels"]["runs"]))),
                                    "usable_runs": [r + 1 for r in front["usable"]]}
            elif profile == "crosstalk": #UH stage 1 crosstalk: the same front checks as crosstalk.run_crosstalk
                from preprocess_dbs.crosstalk import crosstalk_front
                front = crosstalk_front(path, cases_dir, report["block"])
                report["pulses"] = {"events": int(len(front["events"]["times"])),
                                    "steps": int(sum(front["events"]["steps"].values())),
                                    "complete": bool(front["events"]["complete"])}
            elif profile != "stage1":
                check_streams(path, profile)
                raise errors.ProfileNotBuilt(f"the {profile} profile fits, but {_NOT_BUILT[profile]}")
            else:
                _check_stage1(path, cases_dir, profile, report)
            from preprocess_dbs.suspect import listed_bads, suspect_contacts
            try: #flags only: they change nothing run_block does, and a failing check never changes the verdict
                report["suspect_contacts"] = suspect_contacts(path, do_not_use=listed_bads(path, cases_dir))
            except Exception as error: #noqa: BLE001
                report["warnings_suspect"] = f"suspect check failed: {type(error).__name__}: {error}"
            report.update(status="ready")
        except errors.ErnaError as error:
            report.update(status="waiting" if isinstance(error, errors.ProfileNotBuilt) else "refused",
                          code=error.code, reason=error.message, next_step=error.next_step)
        except Exception as error:
            #a crash: the warnings so far go with it, so run.run_one can still report them
            error.check_warnings = [str(w.message) for w in caught]
            raise
    report["warnings"] = [str(w.message) for w in caught]
    return report


def _check_stage1(path, cases_dir, profile, report):
    #check_block's stage 1 questions: run_block's own front checks, then each segment's labels
    _, _, _, layout = _stage1_front(path, cases_dir, profile, report["block"])
    report.update(dropped_streams=layout["dropped_streams"], rest=layout["rest"])
    _, labels = block_labels(path, profile, drop_rows=layout["cut_rows"],
                             doubled=conditions.is_doubled(report["block"]["study_id"]))
    labels = np.asarray(labels, dtype=object)
    for name, segment in layout["segments"].items():
        seg_labels = labels[segment["pulses"]]
        named = Counter(label for label in seg_labels if label)
        report["segments"][name] = {"t1": segment["t1"], "t2": segment["t2"], "pulses": len(seg_labels),
                                    "conditions": dict(sorted(named.items())),
                                    "unlabelled": int(sum(1 for label in seg_labels if not label)),
                                    "saturated": segment["saturated"], "gaps": segment["gaps"]}
        #as average_conditions: a segment with no label at all is E202
        if not named:
            raise errors.NoPulseLabels(f"none of {name}'s {len(seg_labels)} pulses has a label")
        #a segment's last pulse has no next pulse to end its epoch, so a single there can't set the singles' window:
        #one has to come before it
        if "single" not in set(seg_labels[:-1]):
            raise errors.NoSinglePulse(f"{name} has no single pulse before its last pulse, among its "
                                       f"{len(seg_labels)} pulses")


def describe(report: dict) -> str:
    """check_block's report as text for a person: what was found, the verdict, and what to do next"""
    facts, block = report["facts"], report["block"]
    lines = [f"{report['path']}", f"  file: {report['kind']}"]
    if facts:
        lines.append(f"  cohort {facts['cohort'] or '?'}, study {facts['subject'] or '?'}, block {facts['block'] or '?'}, "
                     f"stage {facts['stage'] or '?'}, clean_dbs version {facts['clean_version']}")
        for name, s in facts["streams"].items():
            lines.append(f"  stream {name}: {s['type']}, {s['channels']} channels, {s['fs']:g} Hz, {s['units']}")
        lines.append(f"  pulses: {facts['pulses']} ({facts['confirmed']} confirmed)")
    if report["profile"]:
        lines.append(f"  profile: {report['profile']}")
    if block.get("depth"):
        lines.append(f"  {block['depth']}, increment {block['increment']}, stimulated {block.get('stim_lead', '?')}, "
                     f"lead model {block.get('lead_model') or '?'}")
    if report["dropped_streams"]:
        lines.append(f"  not read: {', '.join(f'{n} ({k})' for n, k in report['dropped_streams'].items())}")
    for name, s in report["segments"].items():
        #one entry per family (single, paired, burst, burstprobes): how many conditions, and the pulses per condition
        families = Counter(k.split("_")[0] for k in s["conditions"])
        per = sorted(set(s["conditions"].values())) or [0]
        each = f"{per[0]}" if len(per) == 1 else f"{per[0]} to {per[-1]}"
        lines.append(f"  {name}: {s['t1']:.2f}-{s['t2']:.2f} s, {s['pulses']} pulses in {len(s['conditions'])} "
                     f"conditions ({', '.join(f'{k} {v}' for k, v in families.items())}), {each} pulses each"
                     + (f"; {s['unlabelled']} unlabelled" if s["unlabelled"] else "")
                     + (f"; {len(s['saturated'])} saturated stretch(es)" if s["saturated"] else "")
                     + (f"; {len(s['gaps'])} recording gap(s)" if s["gaps"] else ""))
    if report["segments"]:
        rest = report["rest"]
        lines.append(f"  rest: {rest[0]:.2f}-{rest[1]:.2f} s" if rest else "  rest: none")
    if report.get("suspect_contacts"):
        from preprocess_dbs.suspect import flag_text
        lines.append(f"  suspect contacts (flags only, nothing dropped): {flag_text(report['suspect_contacts'])}")
    if report.get("warnings_suspect"):
        lines.append(f"  {report['warnings_suspect']}")
    if report["status"] == "ready":
        lines.append("  READY: run_block can run it")
    else:
        lines.append(f"  {report['status'].upper()} [{report['code']}] {report['reason']}")
        lines.append(f"  next step: {report['next_step']}")
    for text in report["warnings"]:
        lines.append(f"  warning: {text}")
    return "\n".join(lines)
