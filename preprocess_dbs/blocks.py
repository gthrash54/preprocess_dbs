"""Reads what a stage 1 block's name says: which lead's increment run, which depth, a retake, a do-not-use mark; and
Sarah's hand-coded choices for single blocks (tables/hand_fixes.csv)."""
import csv
import re
from pathlib import Path
from preprocess_dbs import errors

#increment<k>, an optional "_", depth<n>, then anything after a "_". re.IGNORECASE: the table has both "_DNU" and
#"_dnu". The (?:...) group is a group that isn't captured; "?" after it makes the whole tail optional
_INCREMENT = re.compile(r"increment(\d+)_?depth(\d+)(?:_(.+))?", re.IGNORECASE)
_RETAKE = re.compile(r"v?\d+", re.IGNORECASE) #"2", "v2", "V3": a second (or later) recording at the same depth


def parse_block_name(name: str) -> dict | None:
    """
    Reads an increment block's name. The block table has 211 increment rows (all UH; UG has none) with 28 spellings
    besides the plain
    increment<k>_depth<n>: no underscore (increment1depth1), a retake (increment2_depth1_2, _v2, _v3, _1), a do-not-use
    mark (_DNU, _dnu) and free notes (_c4, _moveDBS_target), sometimes several (increment2_depth1_v2_DNU).
    Input:
    name: the block's name, e.g. "increment1_depth1" (the TDT folder name, as in the block table's block column)
    Returns: None when the name isn't an increment block (baseline, crosstalk, erpstim1 ...). Otherwise a dict:
        "increment": the increment run, 1 or 2 (which lead's run; 2 is the second lead's)
        "depth": the depth number, e.g. 1
        "depth_label": Sarah's label, "depth<n>", the one her file names and tables use
        "retake": the first retake mark after the depth ("2", "v2" ...), or None
        "dnu": True when the name carries a do-not-use mark (any case)
        "note": what is left after the depth once the retake and the mark are taken out, joined by "_" ("c4",
            "moveDBS_target"), or None
        "name": the name as given
    Raises errors.BlockNameUnreadable (E101) when a name says "increment" but has no readable depth, e.g. "increment_x",
        "increment1_depthA": a block that looks like one of the runs but can't be placed
    Differences from Sarah's code: she takes the depth as the second "_" field (parse.m:120-123, postprocess.m:186-188),
        so increment1depth1 has no second field and stops her code, and the retakes increment1_depth1_v1 and _v2 both
        become depth1 with nothing to tell them apart. Here the depth is read the same way for every spelling and the
        retake is kept. Which retake to use stays a case-table decision, as do her name-based choices this doesn't make:
        - she drops any name containing "dnu" anywhere and keeps names containing increment1 (or increment2) per run
          (erp_analysis_dashboard_TDT.m:76-78, 123-125). Here only a whole "dnu" part sets dnu
        - for uh3019 she labels the final-target block (increment1_depth5_moveDBS_target) "depth5_finalTarget" in
          deartifact.m:125-126, but postprocess.m:189 tests the name parts without any(), which MATLAB reads as false,
          so her post-processed files keep "depth5" (the two spellings don't match: her artifactPeakTimes lookup bug).
          Here its depth_label is "depth5" and the note keeps "moveDBS_target"; the case tables say which block is
          the final target
        - crosstalk blocks get lead and depth "crosstalk" in hers (parse.m:124-126). Here any name without "increment"
          gives None; crosstalk needs its own step
    Example: parse_block_name("increment2_depth1_v2_DNU") gives increment 2, depth 1, retake "v2", dnu True, note None
    Run on real data: every increment name in the block table (UH and UG stage 1 TDT folder names). BrainVision runs
        (MOTIF, DLPFC) are named by run ID and aren't parsed here
    """
    if "increment" not in name.lower():
        return None
    match = _INCREMENT.fullmatch(name)
    if match is None:
        raise errors.BlockNameUnreadable(f"block {name!r} says increment but has no readable increment<k>_depth<n>")
    increment, depth, tail = int(match.group(1)), int(match.group(2)), match.group(3)
    retake, dnu, note = None, False, []
    for part in (tail.split("_") if tail else []):
        if part.lower() == "dnu":
            dnu = True
        elif retake is None and _RETAKE.fullmatch(part):
            retake = part
        else:
            note.append(part)
    return {"increment": increment, "depth": depth, "depth_label": f"depth{depth}", "retake": retake, "dnu": dnu,
            "note": "_".join(note) or None, "name": name}


HAND_FIXES = Path(__file__).parent / "tables" / "hand_fixes.csv"
_FIX_COLUMNS = ["study_id", "block", "fix", "segments", "rows", "her_lines", "note"]
_SEGMENTS = {"stim2", "stim3", "stim4"}
#a cut_rows row's rows: which end of the pulse table her code cuts, how many rows, and the table's length (after a
#pulse at exactly t = 0 is taken out, as hers) that her row numbers are for, e.g. "first 25 of 2626"
_CUT = re.compile(r"(first|last) ([1-9][0-9]*) of ([1-9][0-9]*)")


def hand_fix(study_id: str, block: str, path=HAND_FIXES) -> dict | None:
    """
    Sarah's hand-coded choice for one stage 1 increment block, from tables/hand_fixes.csv, or None when the table has
    no row for it (it lists only the blocks her code treats by hand in a way run_block wouldn't on its own).
    Her code picks these blocks by their position in the folder listing (preprocess.m:13-66 and 255-357, the index e;
    parse.m:169-172 for uh3006); the table names them by block, read from her listing rule: the subject's folders
    whose names contain increment1 (or increment2) and not dnu, in name order (erp_analysis_dashboard_TDT.m:73-78,
    120-125). Her own notes confirm the order where they name the block (uh3014's e==6 is depth4_v2, uh3015's e==7 is
    depth6).
    Input:
    study_id, block: as in the block table, e.g. "uh3004", "increment1_depth6"
    path: the table (the package's by default)
    Returns: None, or {"study_id", "block", "fix", "segments", "rows", "her_lines", "note"} with "segments" a list
        and "rows" None or {"end": "first" or "last", "n": rows cut, "of": the table's length her rows are for}:
        fix "refuse": she skips the block. run_block refuses it (E120). segments is [], rows None
        fix "cut_rows": her code cuts n events off one end of the block's pulse table by row number
            (preprocess.m:255-357). segment_block cuts the same rows, counted after a pulse at exactly t = 0 is taken
            out (as hers), and only when the table has the length her rows are for; each cut was checked against the
            block's pulse table (the cut rows are one short run before or after a pause over 3 s, or an unfinished
            burst train at the end). segments is []
        fix "drop_segments": she keeps only some of the block's stim contacts (the others come from a retake block, or,
            for uh3004 increment1_depth4, weren't recorded by her note).
            run_block leaves the listed segments ("stim3", "stim4") out and reports the block partial with the note.
            A block the table lists with fewer contacts (her stim2-only blocks listed 2-3) is split by its listed
            contacts first, then the segment is left out
    Raises ValueError for a broken table (a missing column, an unknown fix, a refuse row with segments, a
        drop_segments row without them or with a segment other than stim2/3/4, a row with no note or her_lines, a
        block listed twice): the table ships with the package, so that's a bug, not a refusal
    Example: hand_fix("uh3004", "increment1_depth6") gives fix "drop_segments", segments ["stim4"] (Synapse crashed
        midway through stim4; her stim4 comes from increment1_depth6_v2)
    Not run on real data: the copies here hold none of these blocks (only uh3021's increment run)
    """
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != _FIX_COLUMNS:
            raise ValueError(f"{path} has columns {reader.fieldnames}, not {_FIX_COLUMNS}")
        rows = list(reader)
    seen, found = set(), None
    for row in rows:
        #a row with a field too many (an unquoted comma) or too few breaks the format
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"{path}: a row has {len(row) - (None in row) + len(row.get(None) or [])} fields, not "
                             f"{len(_FIX_COLUMNS)} (an unquoted comma?): {row}")
        row = {k: v.strip() for k, v in row.items()}
        key = (row["study_id"], row["block"])
        if key in seen:
            raise ValueError(f"{path} lists {key[0]} {key[1]} twice")
        seen.add(key)
        segments = [s for s in row["segments"].split(";") if s]
        cut = _CUT.fullmatch(row["rows"].strip())
        if row["fix"] == "refuse":
            ok = not segments and not row["rows"].strip()
        elif row["fix"] == "drop_segments":
            ok = (bool(segments) and set(segments) <= _SEGMENTS and len(set(segments)) == len(segments)
                  and not row["rows"].strip())
        elif row["fix"] == "cut_rows":
            ok = not segments and cut is not None and int(cut.group(2)) < int(cut.group(3))
        else:
            ok = False
        if not ok or not row["note"].strip() or not row["her_lines"].strip():
            raise ValueError(f"{path}: the row for {key[0]} {key[1]} breaks the format (fix {row['fix']!r}, segments "
                             f"{row['segments']!r}, rows {row['rows']!r}, a note and her_lines are needed)")
        if key == (study_id, block):
            found = dict(row, segments=segments,
                         rows=None if cut is None else {"end": cut.group(1), "n": int(cut.group(2)),
                                                        "of": int(cut.group(3))})
    return found
