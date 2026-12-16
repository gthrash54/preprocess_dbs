import pytest
from preprocess_dbs import errors
from preprocess_dbs.blocks import parse_block_name


def _short(name):
    parsed = parse_block_name(name)
    return (parsed["increment"], parsed["depth"], parsed["retake"], parsed["dnu"], parsed["note"])


@pytest.mark.parametrize("name, expected", [
    #(increment, depth, retake, dnu, note), worked out by reading each name
    ("increment1_depth1", (1, 1, None, False, None)),
    ("increment2_depth12", (2, 12, None, False, None)),       #a two-digit depth, not depth1 (her impedance bug B14)
    ("increment1depth1", (1, 1, None, False, None)),          #no underscore
    ("increment1depth2_dnu", (1, 2, None, True, None)),
    ("increment1_depth1_DNU", (1, 1, None, True, None)),
    ("increment2_depth1_2", (2, 1, "2", False, None)),
    ("increment2_depth5_1", (2, 5, "1", False, None)),
    ("increment1_depth1_v1", (1, 1, "v1", False, None)),
    ("increment2_depth1_v3", (2, 1, "v3", False, None)),
    ("increment1_depth1_2_DNU", (1, 1, "2", True, None)),
    ("increment2_depth1_v2_DNU", (2, 1, "v2", True, None)),
    ("increment1_depth3_c4", (1, 3, None, False, "c4")),      #a contact note, not a retake
    ("increment1_depth5_moveDBS_target", (1, 5, None, False, "moveDBS_target")),
    ("Increment1_Depth4_V2", (1, 4, "V2", False, None)),      #any case
])
def test_increment_names(name, expected):
    assert _short(name) == expected


def test_depth_label_is_hers_and_the_name_is_kept():
    parsed = parse_block_name("increment1depth3_dnu")
    assert parsed["depth_label"] == "depth3"
    assert parsed["name"] == "increment1depth3_dnu"


@pytest.mark.parametrize("name", ["baseline", "crosstalk2", "erpstim1", "dbs1_2", "contact3", "LFP_PRE", ""])
def test_other_blocks_are_not_increments(name):
    assert parse_block_name(name) is None


@pytest.mark.parametrize("name", ["increment_x", "increment1_depthA", "increment1", "xincrement1_depth1",
                                  "increment1__depth1"])
def test_an_unreadable_increment_name_is_an_error(name):
    with pytest.raises(errors.BlockNameUnreadable, match=r"\[E101\]"):
        parse_block_name(name)


def test_every_increment_row_in_the_block_table(cases_dir):
    #every block-table row whose name contains "increment" parses; its increment number equals the table's own
    #leads_in_place (the first lead's run has 1 lead in, the second lead's 2), and the plain spelling round-trips.
    #Every other row gives None
    import pandas as pd
    table = pd.read_csv(cases_dir / "blocks.csv").dropna(subset=["block"])
    increments = 0
    for _, row in table.iterrows():
        parsed = parse_block_name(row["block"])
        if "increment" not in row["block"].lower():
            assert parsed is None, row["block"]
            continue
        increments += 1
        assert parsed["increment"] == row["leads_in_place"], row["block"]
        if parsed["retake"] is None and not parsed["dnu"] and parsed["note"] is None:
            assert row["block"].lower().replace("_", "") == f"increment{parsed['increment']}depth{parsed['depth']}"
    assert increments > 0


#--- her hand-coded block choices (blocks.hand_fix, tables/hand_fixes.csv) ---

import csv
from preprocess_dbs.blocks import hand_fix, HAND_FIXES

_FIX_HEADER = ["study_id", "block", "fix", "segments", "rows", "her_lines", "note"]


def _fix_table(path, rows):
    #rows of 6 values leave the rows column blank; rows of 7 give it
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_FIX_HEADER)
        writer.writerows(r[:4] + [""] + r[4:] if len(r) == 6 else r for r in rows)
    return path


def test_the_shipped_hand_fix_table_reads():
    with open(HAND_FIXES, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 17
    for row in rows:
        #every row is an increment block name without a do-not-use mark: her listing drops names containing dnu
        parsed = parse_block_name(row["block"])
        assert parsed is not None and not parsed["dnu"], row["block"]
        assert hand_fix(row["study_id"], row["block"]) is not None
    fix = hand_fix("uh3004", "increment1_depth6")
    assert (fix["fix"], fix["segments"], fix["her_lines"]) == ("drop_segments", ["stim4"], "preprocess.m:268-270")
    fix = hand_fix("uh3015", "increment1_depth6")
    assert (fix["fix"], fix["segments"], fix["rows"]) == ("cut_rows", [], {"end": "last", "n": 16, "of": 2480})
    assert hand_fix("uh3014", "increment1_depth3")["rows"] == {"end": "first", "n": 47, "of": 2648}
    assert hand_fix("uh3004", "increment1_depth6")["rows"] is None
    #her uh3006 pulse-walk stop isn't copied (see the table's history in CHANGELOG.md): no uh3006 row
    assert all(row["study_id"] != "uh3006" for row in rows)
    assert hand_fix("uh3021", "increment1_depth1") is None
    #a study's other blocks aren't caught by a listed one: the match is on the whole name
    assert hand_fix("uh3004", "increment1_depth6_v2") is None


def test_hand_fix_reads_a_given_table(tmp_path):
    table = _fix_table(tmp_path / "t.csv", [["s1", "increment1_depth2", "drop_segments", "stim3;stim4", "x.m:1", "n"]])
    assert hand_fix("s1", "increment1_depth2", path=table)["segments"] == ["stim3", "stim4"]
    assert hand_fix("s1", "increment1_depth1", path=table) is None


@pytest.mark.parametrize("rows, words", [
    ([["s1", "increment1_depth1", "trim", "", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "refuse", "stim4", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "drop_segments", "", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "drop_segments", "stim5", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "refuse", "", "", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "refuse", "", "x.m:1", " "]], "breaks the format"),
    ([["s1", "increment1_depth1", "refuse", "", "x.m:1", "n"], ["s1", "increment1_depth1", "refuse", "", "x.m:2", "m"]],
     "twice"),
    ([["s1", "increment1_depth1", "cut_rows", "", "", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "cut_rows", "", "first 25", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "cut_rows", "", "first 0 of 10", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "cut_rows", "", "last 10 of 10", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "cut_rows", "stim4", "last 2 of 10", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "refuse", "", "first 2 of 10", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "drop_segments", "stim4", "first 2 of 10", "x.m:1", "n"]], "breaks the format"),
    ([["s1", "increment1_depth1", "drop_segments", "stim4;stim4", "x.m:1", "n"]], "breaks the format"),
])
def test_a_broken_hand_fix_table_raises(tmp_path, rows, words):
    #a broken row anywhere stops every lookup, not just the broken block's
    table = _fix_table(tmp_path / "t.csv", rows)
    with pytest.raises(ValueError, match=words):
        hand_fix("someone_else", "increment1_depth9", path=table)


@pytest.mark.parametrize("line", ["s1,increment1_depth1,refuse,,,x.m:35,36,she skips",
                                  "s1,increment1_depth1,refuse,,,x.m:35"])
def test_a_hand_fix_row_with_a_field_too_many_or_few_raises(tmp_path, line):
    table = tmp_path / "t.csv"
    table.write_text("study_id,block,fix,segments,rows,her_lines,note\n" + line + "\n")
    with pytest.raises(ValueError, match="fields"):
        hand_fix("s1", "increment1_depth1", path=table)


def test_padded_hand_fix_cells_still_match(tmp_path):
    table = tmp_path / "t.csv"
    table.write_text("study_id,block,fix,segments,rows,her_lines,note\nuh3014 , increment1_depth4_v2,refuse,,,x.m:1,n\n")
    assert hand_fix("uh3014", "increment1_depth4_v2", path=table)["fix"] == "refuse"


def test_a_cut_rows_row_reads(tmp_path):
    table = _fix_table(tmp_path / "t.csv", [["s1", "increment1_depth2", "cut_rows", "", "first 25 of 2626", "x.m:1", "n"]])
    assert hand_fix("s1", "increment1_depth2", path=table)["rows"] == {"end": "first", "n": 25, "of": 2626}


def test_a_hand_fix_table_with_other_columns_raises(tmp_path):
    table = tmp_path / "t.csv"
    table.write_text("study_id,block,fix\ns1,increment1_depth1,refuse\n")
    with pytest.raises(ValueError, match="columns"):
        hand_fix("s1", "increment1_depth1", path=table)


def test_every_hand_fix_block_is_in_the_block_table(cases_dir):
    #the names were translated from her folder index e; each has to be a block the lab's table lists
    with open(cases_dir / "blocks.csv", newline="") as f:
        listed = {(r["study_id"], r["block"]) for r in csv.DictReader(f)}
    with open(HAND_FIXES, newline="") as f:
        missing = [(r["study_id"], r["block"]) for r in csv.DictReader(f) if (r["study_id"], r["block"]) not in listed]
    assert missing == []
