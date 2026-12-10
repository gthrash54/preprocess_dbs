"""analyze_dbs.coverage states what the code does: each row's profile and outcome code is what choose_profile and
check_block give for the files the row covers"""
import pandas as pd
import pytest

from preprocess_dbs import errors
from preprocess_dbs.check import _NOT_BUILT, choose_profile

coverage = pytest.importorskip("analyze_dbs.coverage")


def _motif_runs(disposition):
    return pd.DataFrame([{"study_id": "S1", "run_id": "R1", "disposition": disposition}])


@pytest.mark.parametrize("row", coverage.COVERAGE, ids=[r["family"] for r in coverage.COVERAGE])
def test_each_row_says_what_choose_profile_does(row):
    for cohort in row["cohorts"]:
        facts = {"cohort": cohort, "stage": row["stage"], "subject": "S1", "block": row.get("block", "R1"),
                 "group_sizes": True, "streams": {}}
        runs = _motif_runs(row["motif_disposition"]) if "motif_disposition" in row else None
        if row["profile"] is None:
            with pytest.raises(errors.NoProfile):
                choose_profile(facts, runs)
            assert row["code"] == "E111"
        else:
            assert choose_profile(facts, runs) == row["profile"]
            #a profile whose path isn't written gives E114 (waiting); a built one gives no code of its own
            assert row["code"] == ("E114" if row["profile"] in _NOT_BUILT else "")


def test_the_table_and_its_markdown():
    table = coverage.coverage_table()
    assert list(table.columns) == coverage.COLUMNS and len(table) == len(coverage.COVERAGE)
    assert table["family"].is_unique and (table["outcome"] != "").all() and (table["planned"] != "").all()
    text = coverage.cohorts_markdown()
    assert text.count("\n") == len(coverage.COVERAGE) + 1 and all(r["family"] in text for r in coverage.COVERAGE)
