"""
The block file: one HDF5 file per block, what run_block found, written by write_block and read back by read_block.

This layout is a contract. analyze_dbs reads these files with its own reader (analyze_dbs.blocks), so neither package
imports the other for files; a contract test in each repo guards drift. Any change to the layout bumps
BLOCK_FILE_VERSION, and readers refuse a version they don't know.

Version 2 layout (every text value is UTF-8; every time is in s; every signal is in volts, unscaled). Version 2 added
config_hash, commit and release to the root attributes (version 1 had none; no version 1 file was ever used):

    /                       attrs  block_file_version (2), pipeline ("preprocess_dbs"), pipeline_version,
                                   commit (the code's git commit, "" unknown), release ("final": a clean tagged
                                   checkout; "preliminary": clean, untagged; "dirty": uncommitted changes;
                                   "unknown"), config_hash (run.config_hash: what decides the output apart from the
                                   recording; run.is_complete compares it),
                                   profile, settings (the profile's settings as JSON, as the run started: tuples
                                   become lists, unchosen values the text "REQUIRED"), crop_ms (NaN = her current
                                   rule), input_file (the cleaned file's name, no folder), input_clean_version (-1
                                   when the run stopped before the file was checked),
                                   status ("done", "partial", "refused"), code ("" or e.g. "E108"), reason
    /block                  attrs  study_id, block, stage, depth, increment, stim_lead, lead_model, target1, target2,
                                   stim_site (as far as read; a refused block can stop before some are known: missing
                                   ones are absent). target1/target2 are cases.csv's targets of lead 1 and lead 2.
                                   Cortical stimulation (MOTIF, DLPFC): block is the run ID, stim_site the stimulated
                                   strip's site and target1 the recording target, from case_rows.csv (or
                                   motif_run_table.csv without one); case_status says which of the row's values were
                                   documented, inferred or not documented (case_rows.status_text), case_row
                                   every value of the row with its status and the notes, as JSON.
                                   suspect_contacts: suspect.flag_text's line (flat or copied channels; "" for
                                   none), written for a run that wasn't refused; it changes no number
    /segments/<stim>        one group per stim contact segment ("stim2", "stim3", "stim4"; cortical stimulation: one,
                            named after the stim site); none when refused, even if some segments ran before the
                            refusal
        counts/<output>     datasets condition (text), labelled (int), averaged (int): average_conditions' counts
        saturated           datasets condition (text), epochs (int), channels (text, ";"-joined): epochs that overlap
                            a saturation flag (empty datasets when none)
        <output>/<branch>   attrs  status ("ok", or why the branch didn't run or gave nothing)
                            output e.g. "dbs_bipolar" (never "counts" or "saturated"); branch "deartifacted" or
                            "not_deartifacted"
            <condition>     attrs  tmin (s, time of column 0: the rounded artifact peak is time 0), fs (Hz), nave
                            datasets data (channels x samples, float64, gzip, NaN rows for channels left out),
                                     channels (text), peaks (float, the trim peak per row, NaN when left out),
                                     detrend (text per row: none, linear, quadratic, "" for a NaN row),
                                     left_out (text per row: why the row is NaN, "" when kept)

No recording date or time is written anywhere, and nothing from the cleaned file's /info but what /block lists.
Conditions have their own lengths. The ERNA measures aren't stored: analyze_dbs computes them from these waveforms, so
a question about the measures reruns the merge, not the blocks.
"""
import json
import math
import os
import uuid
from importlib import metadata
from pathlib import Path

import h5py
import numpy as np

#bump on any change to the layout above. Readers refuse a version they don't know
BLOCK_FILE_VERSION = 2
#the outputs written by default: the ERNA is measured on the DBS bipolar pairs. Others can be asked for
DEFAULT_OUTPUTS = ("dbs_bipolar",)
_BLOCK_KEYS = ("study_id", "block", "stage", "depth", "increment", "stim_lead", "lead_model", "target1", "target2",
               "stim_site", "case_status", "case_row", "suspect_contacts", "runs_left_out", "segment_notes")
_TEXT = h5py.string_dtype("utf-8")


def _texts(values):
    return np.array([str(v) for v in values], dtype=object)


def _checkout_version(pyproject: Path):
    #the version in a checkout's pyproject.toml when its [project] name is preprocess_dbs, else None. tomllib where it
    #exists (3.11+); on 3.10 a regex on the first version line under [project]
    try:
        text = pyproject.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        import tomllib
    except ImportError:
        import re
        project = re.search(r"^[ \t]*\[project\][ \t]*(?:#[^\n]*)?$(.*?)(?=^[ \t]*\[|\Z)", text, re.M | re.S)
        if not project or not re.search(r"^\s*name\s*=\s*[\"']preprocess_dbs[\"']", project.group(1), re.M):
            return None
        found = re.search(r"^\s*version\s*=\s*[\"']([^\"']+)[\"']", project.group(1), re.M)
        return found.group(1) if found else None
    try:
        project = tomllib.loads(text).get("project", {})
    except tomllib.TOMLDecodeError:
        return None
    return str(project["version"]) if project.get("name") == "preprocess_dbs" and "version" in project else None


def _pipeline_version() -> str:
    #the checkout's pyproject.toml first (the lab machines run the checkout, and an old install's metadata could
    #otherwise mask a bump), then the installed version, then "unknown"
    found = _checkout_version(Path(__file__).resolve().parents[1] / "pyproject.toml")
    if found:
        return found
    try:
        return metadata.version("preprocess_dbs")
    except metadata.PackageNotFoundError:
        return "unknown"


def write_block(result: dict, path, outputs=DEFAULT_OUTPUTS) -> Path:
    """
    Writes run_block's result as a block file (layout in this module's docstring)
    Input:
    result: run_block's dict (status, code, reason, block, segments, run)
    path: where to write, e.g. out/uh3021/stage1/increment1_depth1.h5. Its folder is made if missing
    outputs: which outputs' cleaned waveforms to write (default DBS bipolar only); one the block lacks is skipped
    Returns: the path written
    The file is written under a temporary name (<name>.<random>.partial) in the same folder and renamed when
    complete, so a stopped run leaves no half-written file under the real name and two writers never share a
    temporary file; an error while writing deletes the temporary file (a killed process can still leave one, which can
    be deleted). An existing file under the real name is replaced. A refused result is written without segments
    Raises ValueError for a result without "status" or "run" (not run_block's), a status other than done, partial
        or refused, a segment, output or condition name that is empty or holds "/", an output named "counts" or
        "saturated", or a saturated channel name holding ";"
    """
    if "status" not in result or "run" not in result:
        raise ValueError("write_block takes run_block's result (status, run, block, segments ...)")
    if result["status"] not in ("done", "partial", "refused"):
        raise ValueError(f"unknown block status {result['status']!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.partial") #unique even across cluster nodes
    run = result["run"]
    #a refusal keeps no partial output, whatever ran before it
    segments = {} if result["status"] == "refused" else result.get("segments", {})
    #a "/" in a name would make HDF5 nest groups, and the file would read back with other names
    names = list(segments) + [o for seg in segments.values() for o in seg.get("cleaned", {}) if o in outputs]
    names += [c for seg in segments.values() for o, cleaned in seg.get("cleaned", {}).items()
              if o in outputs for b in ("deartifacted", "not_deartifacted") for c in (cleaned.get(b) or {})]
    bad = sorted({n for n in names if "/" in n or not n})
    bad += sorted({o for seg in segments.values() for o in seg.get("cleaned", {}) if o in ("counts", "saturated")})
    bad += sorted({ch for seg in segments.values() for _, chans in seg.get("saturated", {}).values() for ch in chans
                   if ";" in ch})
    if bad:
        raise ValueError(f"names the layout can't hold (empty, with '/', a reserved output name, or a saturated "
                         f"channel with ';'): {bad}")
    try:
        _write(result, segments, temp, run, outputs)
    except BaseException:
        temp.unlink(missing_ok=True) #no half-written file left behind, under either name
        raise
    os.replace(temp, path) #atomic on one file system: the real name appears only once the file is whole
    return path


def _write(result, segments_in, temp, run, outputs):
    with h5py.File(temp, "w") as f:
        f.attrs.update({
            "block_file_version": BLOCK_FILE_VERSION, "pipeline": "preprocess_dbs",
            "pipeline_version": _pipeline_version(), "commit": str(run.get("commit", "")),
            "release": str(run.get("release", "unknown")), "config_hash": str(run.get("config_hash", "")),
            "profile": run["profile"],
            "settings": str(run.get("settings", "{}")),
            "crop_ms": float("nan") if run.get("crop_ms") is None else float(run["crop_ms"]),
            "input_file": str(run.get("input_file", "")),
            "input_clean_version": -1 if run.get("input_clean_version") is None else int(run["input_clean_version"]),
            "status": result["status"], "code": result.get("code") or "", "reason": result.get("reason", ""),
            "warnings": str(run.get("warnings", "")),
        })
        block = f.create_group("block")
        for key in _BLOCK_KEYS:
            if key in result.get("block", {}):
                value = result["block"][key]
                block.attrs[key] = int(value) if key == "increment" else str(value)
        segments = f.create_group("segments")
        for seg_name, seg in segments_in.items():
            g = segments.create_group(seg_name)
            counts = g.create_group("counts")
            for output, by_condition in seg.get("counts", {}).items():
                c = counts.create_group(output)
                names = sorted(by_condition)
                c.create_dataset("condition", data=_texts(names), dtype=_TEXT)
                c.create_dataset("labelled", data=np.array([by_condition[n][0] for n in names], dtype=np.int64))
                c.create_dataset("averaged", data=np.array([by_condition[n][1] for n in names], dtype=np.int64))
            sat = g.create_group("saturated")
            hits = seg.get("saturated", {})
            names = sorted(hits)
            sat.create_dataset("condition", data=_texts(names), dtype=_TEXT)
            sat.create_dataset("epochs", data=np.array([hits[n][0] for n in names], dtype=np.int64))
            sat.create_dataset("channels", data=_texts(";".join(hits[n][1]) for n in names), dtype=_TEXT)
            for output, cleaned in seg.get("cleaned", {}).items():
                if output not in outputs:
                    continue
                for branch in ("deartifacted", "not_deartifacted"):
                    b = g.create_group(f"{output}/{branch}")
                    b.attrs["status"] = cleaned["status"].get(branch, "")
                    for condition, evoked in (cleaned.get(branch) or {}).items():
                        _write_condition(b.create_group(condition), evoked, cleaned, branch, condition)


def _write_condition(g, evoked, cleaned, branch, condition):
    channels = list(evoked.ch_names)
    g.attrs.update({"tmin": float(evoked.tmin), "fs": float(evoked.info["sfreq"]), "nave": int(evoked.nave)})
    #gzip with shuffle: lossless, readers need nothing extra. Saves only about 12% (uh3021 increment1 depth1: 57.6 to
    #50.4 MB), since the noise in float64 barely compresses; float32 would halve it but no longer round-trip exactly
    g.create_dataset("data", data=np.asarray(evoked.data, dtype=np.float64), compression="gzip", compression_opts=4,
                     shuffle=True)
    g.create_dataset("channels", data=_texts(channels), dtype=_TEXT)
    peaks = cleaned.get("peaks", {}).get(branch, {}).get(condition)
    g.create_dataset("peaks", data=np.full(len(channels), np.nan) if peaks is None
                     else np.asarray(peaks, dtype=np.float64))
    detrend = cleaned.get("detrend", {}).get(branch, {}).get(condition) or [None] * len(channels)
    g.create_dataset("detrend", data=_texts("" if d is None else d for d in detrend), dtype=_TEXT)
    reasons = cleaned.get("left_out", {}).get(branch, {}).get(condition, {})
    g.create_dataset("left_out", data=_texts(reasons.get(ch, "") for ch in channels), dtype=_TEXT)


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _texts_back(dataset) -> list:
    return [_text(v) for v in dataset[:]]


def read_block(path) -> dict:
    """
    Reads a block file back (layout in this module's docstring)
    Input: path: a file write_block wrote
    Returns: {
        "version": 2, "status", "code" ("" when none), "reason",
        "provenance": {pipeline, pipeline_version, commit, release, config_hash, profile, settings (dict),
                       crop_ms (None = her current rule),
                       input_file, input_clean_version, warnings (run.warning_codes: "W104; W201 x3", "" when none
                       or written before warnings were kept)},
        "block": {study_id, block, stage, depth, increment, stim_lead, lead_model} (the ones written),
        "segments": {stim: {"counts": {output: {condition: (labelled, averaged)}},
                            "saturated": {condition: (epochs, [channels])},
                            "outputs": {output: {branch: {"status": str,
                                                          "conditions": {condition: {"data", "channels", "times",
                                                                                     "tmin", "fs", "nave", "peaks",
                                                                                     "detrend", "left_out"}}}}}}}
    }
    "times" is tmin + sample / fs, in s. Every array is numpy; nothing needs MNE
    Raises FileNotFoundError for a missing file, ValueError for a file whose block_file_version isn't
        BLOCK_FILE_VERSION (or that has none: not a block file)
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no block file at {path}")
    with h5py.File(path, "r") as f:
        version = f.attrs.get("block_file_version")
        #exactly the integer this reader knows (1.9 isn't 1)
        if version is None or float(version) != BLOCK_FILE_VERSION:
            raise ValueError(f"{path.name} has block_file_version {version!r}; this reader knows "
                             f"{BLOCK_FILE_VERSION} only")
        a = f.attrs
        crop = float(a["crop_ms"])
        out = {"version": int(version), "status": _text(a["status"]), "code": _text(a["code"]),
               "reason": _text(a["reason"]),
               "provenance": {"pipeline": _text(a["pipeline"]), "pipeline_version": _text(a["pipeline_version"]),
                              "commit": _text(a["commit"]), "release": _text(a["release"]),
                              "config_hash": _text(a["config_hash"]),
                              "profile": _text(a["profile"]), "settings": json.loads(_text(a["settings"])),
                              "crop_ms": None if math.isnan(crop) else crop, "input_file": _text(a["input_file"]),
                              "input_clean_version": int(a["input_clean_version"]),
                              "warnings": _text(a.get("warnings", ""))},
               "block": {k: (int(v) if k == "increment" else _text(v)) for k, v in f["block"].attrs.items()},
               "segments": {}}
        for seg_name, g in f["segments"].items():
            seg = {"counts": {}, "saturated": {}, "outputs": {}}
            for output, c in g["counts"].items():
                seg["counts"][output] = {n: (int(lab), int(avg)) for n, lab, avg in
                                         zip(_texts_back(c["condition"]), c["labelled"][:], c["averaged"][:])}
            s = g["saturated"]
            seg["saturated"] = {n: (int(e), [x for x in ch.split(";") if x]) for n, e, ch in
                                zip(_texts_back(s["condition"]), s["epochs"][:], _texts_back(s["channels"]))}
            for output in g:
                if output in ("counts", "saturated"):
                    continue
                seg["outputs"][output] = {}
                for branch, b in g[output].items():
                    conditions = {}
                    for condition, cg in b.items():
                        data = cg["data"][:]
                        tmin, fs = float(cg.attrs["tmin"]), float(cg.attrs["fs"])
                        conditions[condition] = {
                            "data": data, "channels": _texts_back(cg["channels"]),
                            "times": tmin + np.arange(data.shape[1]) / fs, "tmin": tmin, "fs": fs,
                            "nave": int(cg.attrs["nave"]), "peaks": cg["peaks"][:],
                            "detrend": _texts_back(cg["detrend"]), "left_out": _texts_back(cg["left_out"])}
                    seg["outputs"][output][branch] = {"status": _text(b.attrs["status"]), "conditions": conditions}
            out["segments"][seg_name] = seg
    return out
