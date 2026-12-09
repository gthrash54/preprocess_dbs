"""
The case-row format for recordings with no lab sheet (MOTIF, DLPFC, and any cohort like them): one row per recording,
each value with its status, so a block can say which of its facts were written down, which were worked out, and
which nobody recorded.

    table = read_case_rows("cases/case_rows.csv")
    row = case_row(table, "MOTIF900", "run-01")

Columns: study_id, run_id (the cleaned file's subject and block), then for every field in FIELDS the value and
<field>_status, then notes. A status is one of STATUSES:
    documented: written in a record made at the time (an operative note, a stimulation log, a file header)
    inferred: worked out from other facts (a side from the stimulated hemisphere, a lead model from a model number).
        The row's notes must say how
    not documented: no record; the value is blank
The rules read_case_rows enforces are in its docstring. examples/case_rows.csv is a made-up example. The real table
stays out of the repository, with the other case tables.
"""
import csv
import math
import json
from pathlib import Path

from preprocess_dbs import errors

KEYS = ("study_id", "run_id")
#field: what it holds
FIELDS = {
    "stage": "when in surgery: preDBS, postDBS ... (as the cohort's run map spells it)",
    "site": "the stimulated cortical site: M1, DLPFC ...",
    "stim_contacts": "the strip contacts stimulated, e.g. posterior 5-6",
    "current_ma": "the stimulation current, mA (a number)",
    "recording_target": "the nucleus the lead records from: STN, GPi ...",
    "recording_side": "the recording lead's hemisphere: left or right",
    "lead_model": "the lead model, as pipeline.LEAD_LAYOUTS names it",
    "reference": "the acquisition reference: left mastoid, REF ...",
}
STATUSES = ("documented", "inferred", "not documented")
COLUMNS = list(KEYS) + [c for f in FIELDS for c in (f, f"{f}_status")] + ["notes"]
SIDES = ("left", "right")


def read_case_rows(path):
    """
    Reads a case-row table and checks its format
    Input: path: a CSV in the format above (every column text; blank cells stay "")
    Returns: a pandas table, one row per recording
    Raises errors.CaseRowsBroken (E118), listing every problem found, when:
        - the file can't be parsed as a CSV, or a column name appears twice
        - a column of COLUMNS is missing (extra columns are allowed and kept)
        - study_id or run_id is blank, or a recording is listed more than once
        - a status isn't one of STATUSES
        - a value is blank and its status isn't "not documented", or a value is given with "not documented"
        - site holds "/", current_ma isn't a finite number above 0, recording_side isn't left or right, or lead_model isn't a key of
          pipeline.LEAD_LAYOUTS
        - a row has an inferred value and no notes
    FileNotFoundError for a missing file
    """
    import pandas as pd
    from preprocess_dbs.pipeline import LEAD_LAYOUTS
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no case-row table at {path}")
    #utf-8-sig: a table saved from Excel starts with a byte-order mark, which would otherwise rename study_id.
    #index_col=False: a row with a surplus cell doesn't turn the first column into the index
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", index_col=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise errors.CaseRowsBroken(f"{path.name} can't be read as a CSV table: {error}") from error
    twice = sorted({h for h in header if header.count(h) > 1}) #pandas would rename the second one site.1
    if twice:
        raise errors.CaseRowsBroken(f"{path.name} has the column(s) {twice} more than once")
    table = table.apply(lambda column: column.str.strip())
    missing = [c for c in COLUMNS if c not in table]
    if missing:
        raise errors.CaseRowsBroken(f"{path.name} lacks the column(s) {missing}")
    problems = []
    for i, row in table.iterrows():
        where = f"row {i + 2} ({row['study_id'] or '?'} {row['run_id'] or '?'})" #+2: the header and 1-based lines
        if not row["study_id"] or not row["run_id"]:
            problems.append(f"{where}: study_id and run_id must both be given")
        for field in FIELDS:
            value, status = row[field], row[f"{field}_status"]
            if status not in STATUSES:
                problems.append(f"{where}: {field}_status {status!r} isn't one of {list(STATUSES)}")
            elif (value == "") != (status == "not documented"):
                problems.append(f"{where}: {field} is {value!r} with status {status!r} (blank exactly when "
                                "not documented)")
            if not value:
                continue
            if field == "current_ma":
                try:
                    ok = math.isfinite(float(value)) and float(value) > 0
                except ValueError:
                    ok = False
                if not ok:
                    problems.append(f"{where}: current_ma {value!r} isn't a number above 0")
            elif field == "recording_side" and value not in SIDES:
                problems.append(f"{where}: recording_side {value!r} isn't left or right")
            elif field == "site" and "/" in value:
                problems.append(f"{where}: site {value!r} holds '/' (it names the block file's segment)")
            elif field == "lead_model" and value not in LEAD_LAYOUTS:
                problems.append(f"{where}: lead_model {value!r} isn't one of {sorted(LEAD_LAYOUTS)}")
        if not row["notes"] and any(row[f"{f}_status"] == "inferred" for f in FIELDS):
            problems.append(f"{where}: an inferred value needs notes saying how it was worked out")
    twice = table[table.duplicated(list(KEYS), keep=False) & (table["study_id"] != "")]
    for (study, run), _ in twice.groupby(list(KEYS)):
        problems.append(f"{study} {run} is listed {len(_)} times")
    if problems:
        raise errors.CaseRowsBroken(f"{path.name}: " + "; ".join(problems))
    return table


def case_row(table, study_id, run_id) -> dict:
    """
    One recording's row of read_case_rows' table, as {field: value, f"{field}_status": status, ..., "notes"}
    Raises errors.NotInCaseTable (E106) if the recording isn't in the table
    """
    rows = table[(table["study_id"] == study_id) & (table["run_id"] == run_id)]
    if len(rows) != 1: #read_case_rows refuses duplicates, so this is 0
        raise errors.NotInCaseTable(f"{study_id} {run_id} is listed {len(rows)} times in the case-row table",
                                    next_step="add the recording's row to case_rows.csv (format: case_rows.py)")
    return rows.iloc[0].to_dict()


def status_text(row: dict) -> str:
    """The statuses of a case row as one line, "site=documented;stage=inferred;...", in FIELDS order ("" for a field
    whose status isn't in the row: a table without statuses)"""
    return ";".join(f"{f}={row.get(f'{f}_status', '')}" for f in FIELDS)


def row_text(row: dict) -> str:
    """Every field of a case row with its status, and the notes, as one JSON line for the block file:
    {"site": ["M1", "documented"], ..., "notes": "..."} (a field missing from the row: ["", ""])"""
    out = {f: [row.get(f, ""), row.get(f"{f}_status", "")] for f in FIELDS}
    out["notes"] = row.get("notes", "")
    return json.dumps(out, sort_keys=False)
