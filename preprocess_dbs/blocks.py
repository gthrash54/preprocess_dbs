"""Reads what a stage 1 block's name says: which lead's increment run, which depth, a retake, a do-not-use mark."""
import re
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
