import shutil
import subprocess
import warnings
from pathlib import Path

import h5py
import pandas as pd
import pytest

from preprocess_dbs import run as run_module
from preprocess_dbs.block_file import read_block
from preprocess_dbs.cli import main
from preprocess_dbs.run import code_state, is_complete, run_many, run_one
from preprocess_dbs.testing import make_block
from test_run_block import _cases

CODE = {"commit": "abc123", "release": "preliminary"}


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    path = tmp_path_factory.mktemp("in") / "block.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(path)
    return path


def test_a_block_runs_then_is_skipped_until_its_configuration_changes(block, tmp_path):
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    first = run_one(block, cases, out, code=CODE)
    target = out / "synthetic" / "stage1" / "increment1_depth1.h5"
    assert (first["status"], first["output"]) == ("done", str(target))
    back = read_block(target)
    assert back["status"] == "done" and back["provenance"]["commit"] == "abc123"
    assert back["provenance"]["release"] == "preliminary" and len(back["provenance"]["config_hash"]) == 16
    #the same configuration again: skipped, the file untouched
    stamp = target.stat().st_mtime_ns
    assert run_one(block, cases, out, code=CODE)["status"] == "skipped" and target.stat().st_mtime_ns == stamp
    #--force runs it anyway
    assert run_one(block, cases, out, force=True, code=CODE)["status"] == "done"
    #another crop window is another configuration
    assert run_one(block, cases, out, crop_ms=45.0, code=CODE)["status"] == "done"
    #a change to the block's case row too: here a lead model with no layout, so it is refused and written as such
    _cases(tmp_path / "cases", lead_model="")
    changed = run_one(block, cases, out, crop_ms=45.0, code=CODE)
    assert (changed["status"], changed["code"]) == ("refused", "E115")
    assert read_block(target)["code"] == "E115" and read_block(target)["segments"] == {}


def test_refusals_are_written_where_they_can_be_found(block, tmp_path):
    out = tmp_path / "out"
    no_cases = run_one(block, None, out, code=CODE)
    assert (no_cases["status"], no_cases["code"]) == ("refused", "E106")
    assert read_block(out / "synthetic" / "stage1" / "increment1_depth1.h5")["code"] == "E106"
    #a file that isn't a cleaned recording: refused, under _unread with a name that carries its path's hash
    junk = tmp_path / "junk.h5"
    junk.write_bytes(b"not hdf5")
    unread = run_one(junk, None, out, code=CODE)
    assert (unread["status"], unread["code"]) == ("refused", "E112")
    target = Path(unread["output"])
    assert target.parent == out / "_unread" and target.name.startswith("junk_") and len(target.stem) == len("junk_") + 8
    assert read_block(target)["provenance"]["input_clean_version"] == -1


def test_a_missing_input_is_a_crash_not_a_refusal(tmp_path):
    row = run_one(tmp_path / "gone.h5", None, tmp_path / "out", code=CODE)
    assert (row["status"], row["code"]) == ("crashed", "FileNotFoundError")
    assert not (tmp_path / "out").exists()


def test_a_waiting_block_is_written_as_refused(block, tmp_path, monkeypatch):
    real = run_module.check_block

    def waiting(*args, **kwargs):
        report = real(*args, **kwargs)
        report.update(status="waiting", code="E114", reason="its profile's path isn't written yet")
        return report
    monkeypatch.setattr(run_module, "check_block", waiting)
    row = run_one(block, _cases(tmp_path / "cases"), tmp_path / "out", code=CODE)
    assert (row["status"], row["code"]) == ("refused", "E114")
    back = read_block(row["output"])
    assert back["code"] == "E114" and back["segments"] == {}


def test_a_crash_inside_the_check_is_reported(block, tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise KeyError("period_ms")
    monkeypatch.setattr(run_module, "check_block", boom)
    row = run_one(block, None, tmp_path / "out", code=CODE)
    assert (row["status"], row["code"], row["output"]) == ("crashed", "KeyError", "")
    assert not (tmp_path / "out").exists()


def test_a_recleaned_input_runs_again(block, tmp_path):
    copy = tmp_path / "copy.h5"
    shutil.copy(block, copy)
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    assert run_one(copy, cases, out, code=CODE)["status"] == "done"
    assert run_one(copy, cases, out, code=CODE)["status"] == "skipped"
    #the same clean_dbs version, but another stim table or flag: the fingerprint changes, so the block runs again
    with h5py.File(copy, "r+") as f:
        f.attrs["recleaned"] = "yes"
    assert run_one(copy, cases, out, code=CODE)["status"] == "done"
    #and so does another commit
    assert run_one(copy, cases, out, code={"commit": "def456", "release": "preliminary"})["status"] == "done"


def test_two_inputs_with_one_output_are_not_run(block, tmp_path):
    twin = tmp_path / "twin.h5"
    shutil.copy(block, twin) #the same study, stage and block: one block file for two inputs
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    report = run_many([block, twin], cases, out, code=CODE, echo=None)
    assert list(report["status"]) == ["crashed", "crashed"] and set(report["code"]) == {"OutputCollision"}
    assert list(report["warnings"]) == ["", ""] #a collision row has the column too
    assert not (out / "synthetic").exists()
    #run alone, each is fine; with the rest of a manifest as others, the clash is still found
    assert list(run_many([twin], cases, out, code=CODE, echo=None)["status"]) == ["done"]
    shared = run_many([block], cases, out, code=CODE, echo=None, others=[str(block), str(twin)])
    assert list(shared["code"]) == ["OutputCollision"]
    #a file listed twice collides with itself
    twice = run_many([block], cases, out, code=CODE, echo=None, others=[str(block), str(block)])
    assert list(twice["code"]) == ["OutputCollision"]


def test_an_output_cannot_replace_its_input(tmp_path):
    out = tmp_path / "out"
    inside = out / "synthetic" / "stage1" / "increment1_depth1.h5"
    inside.parent.mkdir(parents=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(inside)
    row = run_one(inside, _cases(tmp_path / "cases"), out, code=CODE)
    assert (row["status"], row["code"]) == ("crashed", "ValueError") and "its own input" in row["reason"]


def test_a_crash_writes_no_file_and_the_command_exits_1(block, tmp_path, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError("a bug")
    monkeypatch.setattr(run_module, "run_block", boom)
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    row = run_one(block, cases, out, code=CODE)
    assert (row["status"], row["code"]) == ("crashed", "RuntimeError") and "a bug (test_run.py:" in row["reason"]
    assert not (out / "synthetic" / "stage1" / "increment1_depth1.h5").exists()
    assert main(["run", str(block), "--out", str(out), "--cases", str(cases)]) == 1
    assert "CRASHED" in capsys.readouterr().out


def test_is_complete_refuses_half_files_and_other_versions(block, tmp_path):
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    row = run_one(block, cases, out, code=CODE)
    target = out / "synthetic" / "stage1" / "increment1_depth1.h5"
    with h5py.File(target, "r") as f:
        config = f.attrs["config_hash"]
    assert is_complete(target, config) and not is_complete(target, "0" * 16)
    assert not is_complete(tmp_path / "missing.h5", config)
    (tmp_path / "junk.h5").write_bytes(b"not hdf5")
    assert not is_complete(tmp_path / "junk.h5", config)
    with h5py.File(target, "r+") as f:
        del f["block"]
    assert not is_complete(target, config) #no /block: half a file
    with h5py.File(target, "r+") as f:
        f.attrs["block_file_version"] = 1
    assert not is_complete(target, config)
    assert row["status"] == "done"


def test_run_many_and_the_summary(block, tmp_path):
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    lines = []
    junk = tmp_path / "junk.h5"
    junk.write_bytes(b"not hdf5")
    report = run_many([block, junk], cases, out, code=CODE, echo=lines.append)
    assert list(report["status"]) == ["done", "refused"] and len(lines) == 2
    text = run_module.summary(report, out)
    assert "2 block(s): 1 done, 1 refused" in text and "E112 x1" in text


def test_manifest_task_writes_its_report(block, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_module, "code_state", lambda: CODE)
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame({"path": [str(tmp_path / "gone.h5"), str(block)]}).to_csv(manifest, index=False)
    #task 1 with chunk 1 is the second row only
    assert main(["run", "--manifest", str(manifest), "--task", "1", "--out", str(out), "--cases", str(cases)]) == 0
    reports = list((out / "_reports").glob("erna_manifest_*_chunk1_task1.csv"))
    assert len(reports) == 1 and list(pd.read_csv(reports[0])["status"]) == ["done"]
    assert "1 block(s): 1 done" in capsys.readouterr().out
    #the task number from SLURM; one past the end runs nothing; a task that isn't a number is an argument error
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "5")
    assert main(["run", "--manifest", str(manifest), "--out", str(out), "--cases", str(cases)]) == 0
    assert list((out / "_reports").glob("erna_manifest_*_chunk1_task5.csv"))
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "x")
    with pytest.raises(SystemExit) as stop:
        main(["run", "--manifest", str(manifest), "--out", str(out), "--cases", str(cases)])
    assert stop.value.code == 2


def test_a_manifest_run_refuses_a_dirty_checkout(block, tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "code_state", lambda: {"commit": "abc", "release": "dirty"})
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame({"path": [str(block)]}).to_csv(manifest, index=False)
    with pytest.raises(SystemExit) as stop:
        main(["run", "--manifest", str(manifest), "--task", "0", "--out", str(tmp_path / "out")])
    assert stop.value.code == 2
    #--allow-dirty lets it through, stamped dirty
    assert main(["run", "--manifest", str(manifest), "--task", "0", "--out", str(tmp_path / "out"), "--cases",
                 str(_cases(tmp_path / "cases")), "--allow-dirty"]) == 0
    assert read_block(tmp_path / "out" / "synthetic" / "stage1" / "increment1_depth1.h5")["provenance"]["release"] == "dirty"


def test_reports_name_absolute_outputs(block, tmp_path, monkeypatch):
    #a relative --out still gives an absolute output in the report, so collecting it works from any folder
    monkeypatch.chdir(tmp_path)
    row = run_one(block, _cases(tmp_path / "cases"), "out", code=CODE)
    assert row["output"] == str(tmp_path / "out" / "synthetic" / "stage1" / "increment1_depth1.h5")


def test_run_needs_files_or_a_manifest(tmp_path):
    with pytest.raises(SystemExit):
        main(["run", "--out", str(tmp_path)])


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(repo), "PATH": "/usr/bin:/bin"})


def test_code_state_reads_the_checkout(tmp_path):
    assert code_state(tmp_path) == {"commit": "", "release": "unknown"} #not a checkout
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "commit", "-q", "-m", "one")
    state = code_state(tmp_path)
    assert state["release"] == "preliminary" and len(state["commit"]) == 40
    _git(tmp_path, "tag", "v1")
    assert code_state(tmp_path)["release"] == "final"
    (tmp_path / "new.txt").write_text("untracked files don't make it dirty\n")
    assert code_state(tmp_path)["release"] == "final"
    (tmp_path / "a.py").write_text("x = 2\n")
    assert code_state(tmp_path)["release"] == "dirty"
    #a folder inside some other checkout (an installed copy in a .venv) isn't the package's own checkout
    (tmp_path / "inner").mkdir()
    assert code_state(tmp_path / "inner") == {"commit": "", "release": "unknown"}


def test_warning_codes_count_each_code_once_in_order():
    from preprocess_dbs import errors
    from preprocess_dbs.run import warning_codes
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        errors.warn(errors.NoDoNotUseList, "a")
        errors.warn(errors.UnlabelledPulses, "b")
        errors.warn(errors.UnlabelledPulses, "c")
        warnings.warn("an uncoded warning is left out")
    assert warning_codes(caught) == "W104; W201 x2"
    #check_block's texts carry their code in front
    assert warning_codes(["[W104] x. Next step: y", "no code"]) == "W104"
    assert warning_codes([]) == ""


def test_a_refused_block_keeps_its_checks_warnings(block, tmp_path, monkeypatch):
    #check_block records its warnings as text: a refusal's row and file carry their codes
    real = run_module.check_block

    def refused(*args, **kwargs):
        report = real(*args, **kwargs)
        report.update(status="refused", code="E202", reason="no labelled pulse",
                      warnings=["[W104] no do-not-use row. Next step: add it", "[W501] unconfirmed rows"])
        return report
    monkeypatch.setattr(run_module, "check_block", refused)
    row = run_one(block, _cases(tmp_path / "cases"), tmp_path / "out", code=CODE)
    assert (row["status"], row["warnings"]) == ("refused", "W104; W501")
    assert read_block(row["output"])["provenance"]["warnings"] == "W104; W501"


def test_a_skipped_block_reports_its_files_warnings(block, tmp_path):
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"
    first = run_one(block, cases, out, code=CODE)
    again = run_one(block, cases, out, code=CODE)
    assert again["status"] == "skipped" and again["warnings"] == first["warnings"] != ""


def test_a_crash_keeps_the_warnings_raised_before_it(block, tmp_path, monkeypatch):
    from preprocess_dbs import errors
    cases, out = _cases(tmp_path / "cases"), tmp_path / "out"

    def crashes(*args, **kwargs):
        errors.warn(errors.NoDoNotUseList, "made up")
        raise RuntimeError("made-up crash")
    monkeypatch.setattr(run_module, "run_block", crashes)
    row = run_one(block, cases, out, force=True, code=CODE)
    assert (row["status"], row["warnings"]) == ("crashed", "W104")

    #a crash inside the check: its warnings so far come with the error
    real = run_module.check_block

    def check_crashes(*args, **kwargs):
        def boom(*a, **k):
            errors.warn(errors.NoDoNotUseList, "made up, in the check")
            raise RuntimeError("made-up crash in the check")
        monkeypatch.setattr(check_module, "_check_stage1", boom)
        return real(*args, **kwargs)
    from preprocess_dbs import check as check_module
    monkeypatch.setattr(run_module, "check_block", check_crashes)
    row = run_one(block, cases, out, force=True, code=CODE)
    assert (row["status"], row["warnings"]) == ("crashed", "W104")


def test_a_version_6_block_reruns_when_its_do_not_use_rows_change(block, tmp_path):
    #a version 6 file takes its do-not-use channels from dnu_channels.csv, so its study's rows are part of the
    #configuration. A version 7 block has its own flags and never reads the table: its fingerprint doesn't move
    from test_run_block import _dnu_table
    six = tmp_path / "six.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(six, clean_version=6)
    cases = _dnu_table(_cases(tmp_path / "cases"))
    first = run_one(six, cases, tmp_path / "out6", code=CODE)
    target = tmp_path / "out6" / "synthetic" / "stage1" / "increment1_depth1.h5"
    back = read_block(target)
    assert first["status"] == "done" and "W104" not in first["warnings"]
    assert back["provenance"]["input_clean_version"] == 6
    assert run_one(six, cases, tmp_path / "out6", code=CODE)["status"] == "skipped"
    assert run_one(block, cases, tmp_path / "out7", code=CODE)["status"] == "done"
    #another channel for the block: the version 6 block runs again; the version 7 one is kept
    _dnu_table(cases, rows=(("increment1_depth1", "ecog_a4"), ("increment1_depth1", "ecog_a5")))
    again = run_one(six, cases, tmp_path / "out6", code=CODE)
    assert again["status"] == "done" and run_one(block, cases, tmp_path / "out7", code=CODE)["status"] == "skipped"
    #no row left for it: the run says so (W104) in the report and in the file
    _dnu_table(cases, rows=(("increment1_depth2", "ecog_a4"),))
    unlisted = run_one(six, cases, tmp_path / "out6", code=CODE)
    assert unlisted["status"] == "done" and "W104" in unlisted["warnings"].split("; ")
    assert "W104" in read_block(target)["provenance"]["warnings"]
    #a refusal keeps the input's version too: here no table at all (E106)
    (cases / "dnu_channels.csv").unlink()
    refused = run_one(six, cases, tmp_path / "out6", code=CODE)
    assert (refused["status"], refused["code"]) == ("refused", "E106")
    assert read_block(target)["provenance"]["input_clean_version"] == 6
