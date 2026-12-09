"""case_rows: the case-row format for recordings with no lab sheet, and the cortical path reading it"""
from pathlib import Path

import pandas as pd
import pytest

from preprocess_dbs import case_rows, errors

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "case_rows.csv"


def test_the_example_follows_the_format():
    table = case_rows.read_case_rows(EXAMPLE)
    assert list(table.columns) == case_rows.COLUMNS and len(table) == 3
    row = case_rows.case_row(table, "MOTIF900", "run-02")
    assert (row["lead_model"], row["lead_model_status"]) == ("", "not documented")
    assert case_rows.status_text(row) == ("stage=documented;site=documented;stim_contacts=documented;"
                                          "current_ma=documented;recording_target=documented;recording_side=inferred;"
                                          "lead_model=not documented;reference=documented")
    with pytest.raises(errors.NotInCaseTable, match=r"\[E106\].*listed 0 times"):
        case_rows.case_row(table, "MOTIF900", "run-99")


def _broken(tmp_path, change):
    table = pd.read_csv(EXAMPLE, dtype=str, keep_default_na=False)
    change(table)
    table.to_csv(tmp_path / "case_rows.csv", index=False)
    with pytest.raises(errors.CaseRowsBroken, match=r"\[E118\]") as caught:
        case_rows.read_case_rows(tmp_path / "case_rows.csv")
    return str(caught.value)


@pytest.mark.parametrize("change, words", [
    (lambda t: t.drop(columns="site_status", inplace=True), "lacks the column(s) ['site_status']"),
    (lambda t: t.loc.__setitem__((0, "site_status"), "probably"), "site_status 'probably' isn't one of"),
    (lambda t: t.loc.__setitem__((0, "site"), ""), "site is '' with status 'documented'"),
    (lambda t: t.loc.__setitem__((1, "lead_model"), "boston_cartesia_8"), "with status 'not documented'"),
    (lambda t: t.loc.__setitem__((0, "current_ma"), "-2"), "current_ma '-2' isn't a number above 0"),
    (lambda t: t.loc.__setitem__((0, "current_ma"), "inf"), "current_ma 'inf' isn't a number above 0"),
    (lambda t: t.loc.__setitem__((0, "recording_side"), "L"), "recording_side 'L' isn't left or right"),
    (lambda t: t.loc.__setitem__((0, "lead_model"), "sensight"), "lead_model 'sensight' isn't one of"),
    (lambda t: t.loc.__setitem__((0, "notes"), ""), "an inferred value needs notes"),
    (lambda t: t.loc.__setitem__((1, "run_id"), "run-01"), "MOTIF900 run-01 is listed 2 times"),
    (lambda t: t.loc.__setitem__((2, "study_id"), ""), "study_id and run_id must both be given"),
])
def test_each_rule_refuses(tmp_path, change, words):
    assert words in _broken(tmp_path, change)


def test_every_problem_is_listed_at_once(tmp_path):
    def two(t):
        t.loc[0, "site_status"] = "maybe"
        t.loc[2, "recording_side"] = "up"
    text = _broken(tmp_path, two)
    assert "row 2 (MOTIF900 run-01)" in text and "row 4 (DLPFC900 run-01)" in text


def test_the_cortical_path_prefers_case_rows(tmp_path):
    from preprocess_dbs.cortical import recording_row
    rows = [{"study_id": "S1", "run_id": "R1", "stage": "x", "site": "from-run-table", "recording_target": "GPi"}]
    pd.DataFrame(rows).to_csv(tmp_path / "motif_run_table.csv", index=False)
    old = recording_row(tmp_path, "S1", "R1")
    assert (old["site"], old["case_status"], old["lead_model"]) == ("from-run-table", "source=motif_run_table", "")
    table = pd.read_csv(EXAMPLE, dtype=str, keep_default_na=False)
    table.loc[0, ["study_id", "run_id"]] = ["S1", "R1"]
    table.to_csv(tmp_path / "case_rows.csv", index=False)
    new = recording_row(tmp_path, "S1", "R1")
    assert (new["site"], new["recording_target"], new["lead_model"]) == ("M1", "STN", "medtronic_sensight_8")
    assert "lead_model=inferred" in new["case_status"]


def test_a_table_saved_from_excel_reads(tmp_path):
    #a byte-order mark and Windows line endings
    text = EXAMPLE.read_text().replace("\n", "\r\n")
    (tmp_path / "case_rows.csv").write_bytes(b"\xef\xbb\xbf" + text.encode())
    assert len(case_rows.read_case_rows(tmp_path / "case_rows.csv")) == 3


@pytest.mark.parametrize("text, words", [
    ("", "can't be read as a CSV"),
    ('study_id,run_id\n"S1,R1\n', "can't be read as a CSV"),
    (",".join(case_rows.COLUMNS + ["site"]) + "\n", "['site'] more than once"),
])
def test_a_file_that_isnt_a_table_is_e118(tmp_path, text, words):
    (tmp_path / "case_rows.csv").write_text(text)
    with pytest.raises(errors.CaseRowsBroken, match=r"\[E118\]") as caught:
        case_rows.read_case_rows(tmp_path / "case_rows.csv")
    assert words in str(caught.value)


def test_a_site_with_a_slash_is_refused(tmp_path):
    assert "holds '/'" in _broken(tmp_path, lambda t: t.loc.__setitem__((0, "site"), "M1/S1"))


def test_a_padded_key_still_enters_the_rerun_fingerprint(tmp_path):
    from preprocess_dbs.run import _case_row_text
    table = pd.read_csv(EXAMPLE, dtype=str, keep_default_na=False)
    table.loc[0, "study_id"] = " MOTIF900 "
    table.to_csv(tmp_path / "case_rows.csv", index=False)
    facts = {"cohort": "motif", "subject": "MOTIF900", "block": "run-01", "stage": ""}
    before = _case_row_text(tmp_path, facts)
    table.loc[0, "site"] = "S1"
    table.to_csv(tmp_path / "case_rows.csv", index=False)
    assert _case_row_text(tmp_path, facts) != before
    #a UH block's fingerprint doesn't read the table
    uh = {"cohort": "uh", "subject": "MOTIF900", "block": "run-01", "stage": "stage1"}
    assert "case_rows.csv" not in _case_row_text(tmp_path, uh)
