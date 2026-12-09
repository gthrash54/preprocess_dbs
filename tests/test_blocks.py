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
