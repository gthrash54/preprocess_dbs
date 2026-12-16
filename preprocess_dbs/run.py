"""
Runs blocks from cleaned file to block file: the engine of `erna run` (cli.py) and of the cluster job
(scripts/erna_slurm.sh).

For each cleaned file:
    1. check.check_block says whether run_block can run it. A block it can't run (refused, or a profile that isn't
       built yet) is written as a refused block file with its code and reason: an expected answer, not a failure.
    2. A block whose file is already complete for the same configuration (is_complete) is skipped.
    3. Otherwise run_block runs it and block_file.write_block writes it.
    4. Anything else that goes wrong (a bug, a path with no file, an HDF5 file that fails while it is read, two
       inputs that would write one block file) is a crash: reported, no block file is written (so the next run
       tries again), and the run's exit status is 1. A file that isn't a cleaned recording at all is refused (E112).

The configuration fingerprint (config_hash) covers the cleaned file's pulses, flags and channels, the case-table rows,
the check's verdict and the commit, so a resumed cohort run picks up a re-clean, a case-table edit or new code without
--force. Only a re-clean that changes signal samples and nothing else needs --force.

Statuses (U10): a block is "done", "partial" or "refused" (in its file, with a code for refused and partial), or
"skipped" (already complete) or "crashed" (no file) in the run's report. Per segment and condition the block file
keeps each branch's status and each row's left-out reason.
"""
import hashlib
import json
import re
import subprocess
import time
import traceback
import warnings
from pathlib import Path

import h5py
import pandas as pd

from preprocess_dbs.block_file import BLOCK_FILE_VERSION, DEFAULT_OUTPUTS, write_block
from preprocess_dbs.check import CLEAN_VERSION, check_block
from preprocess_dbs.pipeline import PROFILES, run_block

#the columns of a run's report, one row per block
REPORT_COLUMNS = ["input", "output", "status", "code", "reason", "warnings", "seconds"]


def warning_codes(caught) -> str:
    """
    The coded warnings a block raised, for its report row and block file: "W104; W201 x3", each code once in the order
    first raised, with its count past one. A run hides warnings as it goes; this keeps what they said happened (W104,
    a block whose bad channels aren't known, would otherwise leave no trace). Uncoded warnings (MNE's ...) aren't kept
    Input: caught: warnings from warnings.catch_warnings(record=True), or their texts (check_block's "warnings", which
        start "[W104] ...")
    """
    counts = {}
    for w in caught:
        if isinstance(w, str):
            found = re.match(r"\[([EW]\d+)\]", w)
            code = found.group(1) if found else None
        else:
            code = getattr(w.category, "code", None)
        if code:
            counts[code] = counts.get(code, 0) + 1
    return "; ".join(code if n == 1 else f"{code} x{n}" for code, n in counts.items())
#outputs written to the block file, by profile (block_file.DEFAULT_OUTPUTS, DBS bipolar only, for the others): a
#cortical run has one average, and its response is read on the ECoG strip as well as the lead
WRITTEN_OUTPUTS = {"cortical": ("dbs_bipolar", "dbs_commonavg", "ecog_bipolar", "ecog_commonavg"),
                   "stage2": ("dbs_bipolar", "dbs_commonavg")}


def code_state(repo=None) -> dict:
    """
    Which code is running, for the block files' provenance
    Input: repo: the git checkout to ask (default: the one this package is installed from)
    Returns: {"commit": the commit's hash or "", "release": one of
        "final"        a clean checkout of a tagged commit: outputs that can be cited
        "preliminary"  a clean checkout of an untagged commit
        "dirty"        tracked files changed since the commit: outputs that can't be traced to a commit
        "unknown"      not the package's own git checkout (an installed copy), or git failed}
    Untracked files don't count as changes
    """
    repo = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30)
    try:
        #the checkout must be the package's own folder: an installed copy inside some other checkout (a .venv in a
        #repo) would otherwise report that checkout's commit
        top = git("rev-parse", "--show-toplevel")
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != repo.resolve():
            return {"commit": "", "release": "unknown"}
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"commit": "", "release": "unknown"}
        commit = head.stdout.strip()
        status = git("status", "--porcelain", "--untracked-files=no")
        if status.returncode != 0:
            return {"commit": commit, "release": "unknown"}
        if status.stdout.strip():
            return {"commit": commit, "release": "dirty"}
        tagged = git("describe", "--exact-match", "--tags", "HEAD").returncode == 0
        return {"commit": commit, "release": "final" if tagged else "preliminary"}
    except (OSError, subprocess.SubprocessError):
        return {"commit": "", "release": "unknown"}


def _case_row_text(cases_dir, facts: dict) -> str:
    #the block's rows of the case tables, as text, so a change to them changes the configuration
    if cases_dir is None or not facts:
        return ""
    rows = {}
    for name, keys in (("blocks.csv", ("subject", "block", "stage")), ("cases.csv", ("subject",)),
                       ("motif_runs.csv", ("subject", "block")), ("motif_run_table.csv", ("subject", "block")),
                       ("case_rows.csv", ("subject", "block")), ("dnu_channels.csv", ("subject",))):
        if name in ("motif_run_table.csv", "case_rows.csv") and \
                str(facts.get("cohort", "")).lower() not in ("motif", "dlpfc"):
            continue #read only for cortical-stimulation runs, so other blocks' fingerprints don't depend on it
        if name == "dnu_channels.csv" and "crosstalk" not in str(facts.get("block", "")).lower() \
                and facts.get("stage") != "stage2" and facts.get("clean_version") == CLEAN_VERSION:
            continue #read only for version 6 files, which have no do-not-use flags (always for the crosstalk and
                     #stage 2 paths, as before, so their fingerprints stay)
        path = Path(cases_dir) / name
        if not path.is_file():
            rows[name] = "missing"
            continue
        try:
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
            rows[name] = "unreadable" #the step that reads it refuses the block with its own code
            continue
        columns = {"subject": "study_id", "block": "run_id" if name.startswith(("motif_run", "case_rows")) else "block",
                   "stage": "stage"}
        mask = pd.Series(True, index=table.index)
        if name == "dnu_channels.csv" and "study_id" in table: #matched without case, as crosstalk.table_bads does
            mask &= table["study_id"].str.strip().str.lower() == str(facts.get("subject", "")).strip().lower()
            keys = ()
        for key in keys:
            if columns[key] in table:
                #stripped as read_case_rows strips them, so a padded key still finds its row
                mask &= table[columns[key]].str.strip() == str(facts.get(key, "")).strip()
        rows[name] = table[mask].to_csv(index=False)
    return json.dumps(rows, sort_keys=True)


def input_fingerprint(input_path) -> str:
    """
    A fingerprint of a cleaned file's contents that decide a block apart from the signal samples: its version and
    info attributes, the pulse table, the flags, and every stream's attributes, shape, channels and do-not-use flags.
    Cheap (no signal is read) and the same for a copy of the file, so it changes when the file is cleaned again with
    other pulses, flags or channels, not when it is copied. "" when the file can't be read
    """
    digest = hashlib.sha256()
    try:
        with h5py.File(input_path, "r") as f:
            def take(name, obj):
                digest.update(name.encode())
                digest.update(json.dumps({k: str(v) for k, v in sorted(obj.attrs.items())}).encode())
                if isinstance(obj, h5py.Dataset):
                    digest.update(str(obj.shape).encode())
                    #the signal samples are left out (too big to read here); every other table, the logged
                    #contacts of /epocs/ChnA/data too, enters
                    if not (name.startswith("streams/") and name.endswith("/data")):
                        digest.update(obj[()].tobytes() if obj.dtype.kind != "O" else
                                      "|".join(map(str, obj[()])).encode())
            digest.update(json.dumps({k: str(v) for k, v in sorted(f.attrs.items())}).encode())
            f.visititems(take)
    except (OSError, KeyError, ValueError):
        return ""
    return digest.hexdigest()[:16]


def config_hash(profile: str | None, crop_ms, cases_dir, facts: dict, input_path=None, verdict=None,
                commit: str = "") -> str:
    """
    A short fingerprint of everything that decides a block's output: the profile's settings, crop_ms, the pipeline's
    version and commit, the block file version, the clean_dbs version read, the block's rows in blocks.csv, cases.csv
    motif_runs.csv and motif_run_table.csv, the cleaned file's own fingerprint (input_fingerprint), check_block's verdict
    and, for a profile in WRITTEN_OUTPUTS, the outputs written. A block file
    stamped with another fingerprint is out of date (is_complete). Not covered: a re-clean that changes only the
    signal samples at the same clean_dbs version (use --force)
    Input: profile (None when none fits), crop_ms, cases_dir (or None), facts: check.recording_facts' dict ({} when
        the file couldn't be read), input_path, verdict: (status, code) from check_block, commit: code_state's
    Returns: 16 hex characters
    """
    from preprocess_dbs.block_file import _pipeline_version
    parts = {"settings": json.dumps(PROFILES.get(profile, {}), default=str, sort_keys=True), "profile": profile,
             "crop_ms": crop_ms, "pipeline_version": _pipeline_version(), "block_file_version": BLOCK_FILE_VERSION,
             "clean_version": CLEAN_VERSION, "case_rows": _case_row_text(cases_dir, facts), "commit": commit,
             "input": input_fingerprint(input_path) if input_path is not None else "", "verdict": verdict}
    if profile in WRITTEN_OUTPUTS: #only where the outputs aren't the default, so other block files keep their hashes
        parts["outputs"] = WRITTEN_OUTPUTS[profile]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def output_path(input_path, facts: dict, out_dir) -> Path:
    """
    Where a block's file goes: <out>/<study>/<stage>/<block>.h5 from the cleaned file's own info (not its folder
    names). A file whose info couldn't be read goes to <out>/_unread/<its name>_<8 characters of its full path's
    hash>.h5, so two unread files with one name don't share an output
    """
    out_dir = Path(out_dir)
    if facts and facts.get("subject") and facts.get("block"):
        return out_dir / facts["subject"] / (facts.get("stage") or "_nostage") / f"{facts['block']}.h5"
    tag = hashlib.sha1(str(Path(input_path).resolve()).encode()).hexdigest()[:8]
    return out_dir / "_unread" / f"{Path(input_path).stem}_{tag}.h5"


def is_complete(path, config: str) -> bool:
    """
    True when path is a whole block file of this layout version, stamped with this configuration fingerprint.
    False for a missing, half-written or unreadable file, another version or another fingerprint (run it again)
    """
    try:
        with h5py.File(path, "r") as f:
            return (f.attrs.get("block_file_version") == BLOCK_FILE_VERSION
                    and str(f.attrs.get("config_hash", "")) == config and "segments" in f and "block" in f
                    and str(f.attrs.get("status", "")) in ("done", "partial", "refused"))
    except (OSError, KeyError, ValueError):
        return False


def run_one(input_path, cases_dir, out_dir, crop_ms=None, force=False, code=None) -> dict:
    """
    One cleaned file through check, run and write (the steps in this module's docstring)
    Input: input_path, cases_dir (or None), out_dir, crop_ms (None: her current rule), force (run even if complete),
        code: code_state()'s dict (asked once per run by run_many)
    Returns: a report row {input, output, status, code, reason, warnings, seconds}. status is done, partial, refused,
        skipped or crashed. A path with no file is a crash (a wrong path in a list), not a refusal. warnings: the
        coded warnings of the check and the run (warning_codes), also written to the block file
    """
    start = time.time()
    code = code or code_state()
    out_dir = Path(out_dir).resolve() #the report's output is absolute, so it can be found from any folder
    row = {"input": str(input_path), "output": "", "status": "crashed", "code": "", "reason": "", "warnings": "",
           "seconds": 0.0}
    raised = [] #the warnings so far, kept for the row even if a step crashes
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always") #check_block keeps its own; the warnings of a run aren't printed per block
            report = check_block(input_path, cases_dir)
        #check_block records its own warnings as text; with the few it doesn't, they stand until the run starts
        raised = list(report.get("warnings", [])) + list(caught)
        if report["kind"] == "missing": #no file at that path: a wrong path in the list, not an answer about a block
            raise FileNotFoundError(f"no file at {input_path}")
        facts = report["facts"]
        profile = report["profile"]
        config = config_hash(profile, crop_ms, cases_dir, facts, input_path, (report["status"], report["code"]),
                             code.get("commit", ""))
        out = output_path(input_path, facts, out_dir)
        row["output"] = str(out)
        if out.resolve() == Path(input_path).resolve():
            raise ValueError(f"the block file would replace its own input {input_path}: choose another --out")
        if not force and is_complete(out, config):
            #the file's own warnings: the run that wrote it raised them
            with h5py.File(out, "r") as f:
                kept = f.attrs.get("warnings", "")
            row.update(status="skipped", reason="complete for this configuration",
                       warnings=kept.decode() if isinstance(kept, bytes) else str(kept))
            return row
        run = {"profile": profile or "", "crop_ms": crop_ms, "input_file": Path(input_path).name,
               "settings": json.dumps(PROFILES.get(profile, {}), default=str, sort_keys=True),
               #facts are read only from a file check.readable passed: version 7, or a UH version 6 one
               "input_clean_version": facts.get("clean_version") if facts else None,
               "config_hash": config, **code}
        if report["status"] == "ready":
            #the run repeats the check's steps, and their warnings: the run's alone, so none counts twice
            with warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always")
                result = run_block(input_path, cases_dir, profile, crop_ms=crop_ms)
            result["run"].update(config_hash=config, **code)
        else:
            #not runnable: its answer is written down, so the next run skips it until the configuration changes
            result = {"status": "refused", "code": report["code"], "reason": report["reason"],
                      "block": report["block"], "segments": {}, "run": run}
        row["warnings"] = result["run"]["warnings"] = warning_codes(raised)
        write_block(result, out, outputs=WRITTEN_OUTPUTS.get(profile, DEFAULT_OUTPUTS))
        row.update(status=result["status"], code=result["code"] or "", reason=result["reason"])
    except Exception as error: #a crash: reported with where it happened, no file, the run goes on
        where = traceback.extract_tb(error.__traceback__)[-1]
        row.update(status="crashed", code=type(error).__name__,
                   reason=f"{error} ({Path(where.filename).name}:{where.lineno})",
                   warnings=warning_codes(getattr(error, "check_warnings", []) + list(raised)))
    finally:
        row["seconds"] = round(time.time() - start, 1)
    return row


def colliding_outputs(paths, out_dir, others=()) -> dict:
    """
    The paths whose block file would be another input's too (the same study, stage and block, or the same file twice)
    Input: paths: the inputs to run; others: every input of the whole run, paths included (a manifest's "path"
        column), or () when paths is the whole run. A file listed twice collides with itself
    Returns: {path as text: (the shared output, [the other inputs])} for each of paths that collides; none of them
        is run, so neither overwrites the other (rename or drop one in the list)
    """
    from preprocess_dbs.check import recording_facts, readable
    out_dir = Path(out_dir).resolve() #as run_one, so the collision rows name the same absolute outputs
    where = {}
    pool = [str(p) for p in others] or [str(p) for p in paths]
    pool += [str(p) for p in paths if str(p) not in set(pool)] #paths missing from others still count
    for path in pool:
        facts = recording_facts(path) if readable(path) else {}
        where.setdefault(str(output_path(path, facts, out_dir)), []).append(str(path))
    clash = {}
    for out, inputs in where.items():
        if len(inputs) > 1:
            for i, path in enumerate(inputs):
                clash[path] = (out, inputs[:i] + inputs[i + 1:])
    return {str(p): clash[str(p)] for p in paths if str(p) in clash}


def run_many(paths, cases_dir, out_dir, crop_ms=None, force=False, code=None, echo=print,
             others=()) -> pd.DataFrame:
    """
    run_one for each path, one line printed per block as it finishes. Paths whose block file would be the same as
    another's (in paths or in others, e.g. the rest of a manifest) aren't run: each is a crashed row (OutputCollision)
    Returns: the report, one row per path (REPORT_COLUMNS)
    """
    import mne
    code = code or code_state()
    rows = []
    taken = colliding_outputs(paths, out_dir, others)
    for path in paths:
        if str(path) in taken:
            row = {"input": str(path), "output": taken[str(path)][0], "status": "crashed", "code": "OutputCollision",
                   "reason": f"its block file would be the same as {', '.join(taken[str(path)][1])}'s", "warnings": "",
                   "seconds": 0.0}
            rows.append(row)
            if echo:
                echo(f"crashed  {row['code']} {row['input']}\n         {row['reason']}")
            continue
        #MNE's own progress lines ("Creating RawArray ...") would bury the one line per block
        with mne.utils.use_log_level("error"):
            row = run_one(path, cases_dir, out_dir, crop_ms=crop_ms, force=force, code=code)
        rows.append(row)
        if echo:
            echo(f"{row['status']:8} {row['code'] or '-':6} {row['seconds']:7.1f} s  {row['input']}"
                 + (f"\n         {row['reason']}" if row["reason"] and row["status"] != "skipped" else ""))
    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def summary(report: pd.DataFrame, out_dir) -> str:
    """The end of a run in words: how many blocks of each status, the refusal codes, and where the files are"""
    counts = report["status"].value_counts()
    lines = [f"{len(report)} block(s): " + ", ".join(f"{n} {status}" for status, n in counts.items())]
    refused = report[report["status"].isin(["refused", "partial"])]
    if len(refused):
        lines.append("codes: " + ", ".join(f"{c} x{n}" for c, n in refused["code"].value_counts().items()))
    crashed = report[report["status"] == "crashed"]
    for _, r in crashed.iterrows():
        lines.append(f"CRASHED {r['input']}: {r['code']}: {r['reason']}")
    lines.append(f"block files under {Path(out_dir)}")
    return "\n".join(lines)
