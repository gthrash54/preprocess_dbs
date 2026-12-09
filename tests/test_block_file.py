import h5py
import numpy as np
import pytest

from preprocess_dbs.block_file import BLOCK_FILE_VERSION, read_block, write_block
from preprocess_dbs.pipeline import run_block
from test_run_block import _cases, made_up  # noqa: F401  (made_up is a fixture: run_block on the made-up block)


@pytest.fixture(scope="module")
def written(made_up, tmp_path_factory):  # noqa: F811
    path, result = made_up
    out = tmp_path_factory.mktemp("out") / "synthetic" / "stage1" / "increment1_depth1.h5"
    write_block(result, out)
    return result, out, read_block(out)


def test_the_file_reads_back_as_written(written):
    result, out, back = written
    assert out.is_file() and not out.with_name(out.name + ".partial").exists()
    assert (back["version"], back["status"], back["code"], back["reason"]) == (BLOCK_FILE_VERSION, "done", "", "")
    assert back["block"] == result["block"]
    assert back["provenance"]["profile"] == "stage1" and back["provenance"]["crop_ms"] is None
    assert back["provenance"]["input_file"] == "block.h5" and back["provenance"]["input_clean_version"] == 7
    assert back["provenance"]["settings"]["t0_ms"] == -2.0 and back["block"]["target1"] == "STN"
    assert set(back["segments"]) == set(result["segments"])
    for stim, seg in result["segments"].items():
        got = back["segments"][stim]
        assert got["counts"] == seg["counts"]
        assert got["saturated"] == {}
        #only the DBS bipolar output by default, both branches, every condition, to the bit
        assert set(got["outputs"]) == {"dbs_bipolar"}
        cleaned = seg["cleaned"]["dbs_bipolar"]
        for branch in ("deartifacted", "not_deartifacted"):
            b = got["outputs"]["dbs_bipolar"][branch]
            assert b["status"] == cleaned["status"][branch]
            assert set(b["conditions"]) == set(cleaned[branch])
            for condition, evoked in cleaned[branch].items():
                c = b["conditions"][condition]
                assert np.array_equal(c["data"], evoked.data, equal_nan=True)
                assert c["channels"] == evoked.ch_names
                assert np.allclose(c["times"], evoked.times)
                assert c["nave"] == evoked.nave and c["fs"] == evoked.info["sfreq"]
                assert np.array_equal(c["peaks"], cleaned["peaks"][branch][condition], equal_nan=True)
                assert c["detrend"] == ["" if d is None else d for d in cleaned["detrend"][branch][condition]]
                assert c["left_out"] == [cleaned["left_out"][branch].get(condition, {}).get(ch, "")
                                         for ch in evoked.ch_names]


def test_no_recording_date_in_the_file(written):
    #the made-up cleaned file's /info start is 2000-01-01; nothing of it may reach the block file
    _, out, _ = written
    texts = []
    with h5py.File(out, "r") as f:
        def collect(name, obj):
            texts.extend(str(v) for v in obj.attrs.values())
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind == "O":
                texts.extend(str(v) for v in obj[:])
        texts.extend(str(v) for v in f.attrs.values())
        f.visititems(collect)
    assert not any("2000-01-01" in t or "start_time" in t for t in texts)


def test_other_outputs_on_request(made_up, tmp_path):  # noqa: F811
    _, result = made_up
    back = read_block(write_block(result, tmp_path / "b.h5", outputs=("dbs_bipolar", "dbs_commonavg")))
    assert set(back["segments"]["stim2"]["outputs"]) == {"dbs_bipolar", "dbs_commonavg"}


def test_a_refused_block_is_written_with_its_reason(tmp_path):
    result = run_block(tmp_path / "missing.h5", _cases(tmp_path / "cases"))
    back = read_block(write_block(result, tmp_path / "refused.h5"))
    assert (back["status"], back["code"]) == ("refused", "E112")
    assert back["segments"] == {} and back["reason"]
    assert back["provenance"]["input_clean_version"] == -1 #the file was never read


def test_a_late_refusal_writes_no_segments(made_up, tmp_path):  # noqa: F811
    #a refusal after stim2 had run (e.g. E502 at stim3) leaves no waveforms in the file, even if the result has some
    _, result = made_up
    late = {**result, "status": "refused", "code": "E502", "reason": "stim3 has no single-pulse average"}
    back = read_block(write_block(late, tmp_path / "late.h5"))
    assert back["segments"] == {} and back["code"] == "E502"


def test_run_block_drops_segments_on_a_late_refusal(tmp_path, monkeypatch):
    #stim2 runs, then stim3 is refused: run_block's result keeps no segment
    import warnings
    from preprocess_dbs import errors, pipeline
    from preprocess_dbs.testing import make_block
    path = tmp_path / "block.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_block(path)
    real = pipeline.average_conditions

    def refuse_stim3(outputs, segment, *args, **kwargs):
        if segment["name"] == "stim3":
            raise errors.NoSinglePulse("stim3 has no single-pulse average")
        return real(outputs, segment, *args, **kwargs)
    monkeypatch.setattr(pipeline, "average_conditions", refuse_stim3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(path, _cases(tmp_path / "cases"))
    assert (result["status"], result["code"], result["segments"]) == ("refused", "E502", {})


def test_a_stopped_write_leaves_no_file_under_the_real_name(made_up, tmp_path, monkeypatch):  # noqa: F811
    _, result = made_up
    import preprocess_dbs.block_file as block_file

    def stop(*args, **kwargs):
        raise RuntimeError("stopped")
    monkeypatch.setattr(block_file, "_write_condition", stop)
    with pytest.raises(RuntimeError):
        write_block(result, tmp_path / "b.h5")
    assert not (tmp_path / "b.h5").exists() and not list(tmp_path.glob("*.partial"))


def test_reserved_output_names_and_semicolons_are_refused(made_up, tmp_path):  # noqa: F811
    _, result = made_up
    seg = result["segments"]["stim2"]
    odd = {**result, "segments": {"stim2": {**seg, "cleaned": {"counts": seg["cleaned"]["dbs_bipolar"]}}}}
    with pytest.raises(ValueError, match="counts"):
        write_block(odd, tmp_path / "b.h5", outputs=("counts",))
    odd = {**result, "segments": {"stim2": {**seg, "saturated": {"single": (1, ["a;b"])}}}}
    with pytest.raises(ValueError, match="a;b"):
        write_block(odd, tmp_path / "b.h5")


def test_a_name_with_a_slash_is_refused(made_up, tmp_path):  # noqa: F811
    _, result = made_up
    cleaned = dict(result["segments"]["stim2"]["cleaned"]["dbs_bipolar"])
    cleaned["not_deartifacted"] = {"odd/name": cleaned["not_deartifacted"]["single"]}
    bad = {**result, "segments": {"stim2": {**result["segments"]["stim2"], "cleaned": {"dbs_bipolar": cleaned}}}}
    with pytest.raises(ValueError, match="odd/name"):
        write_block(bad, tmp_path / "b.h5")


def test_reader_refuses_another_version_and_other_files(written, tmp_path):
    _, out, _ = written
    other = tmp_path / "v2.h5"
    other.write_bytes(out.read_bytes())
    with h5py.File(other, "r+") as f:
        f.attrs["block_file_version"] = BLOCK_FILE_VERSION + 1
    with pytest.raises(ValueError, match="knows 2 only"):
        read_block(other)
    with h5py.File(other, "r+") as f:
        f.attrs["block_file_version"] = 2.9 #not 2
    with pytest.raises(ValueError, match="knows 2 only"):
        read_block(other)
    with h5py.File(tmp_path / "plain.h5", "w"):
        pass
    with pytest.raises(ValueError, match="None"):
        read_block(tmp_path / "plain.h5")
    with pytest.raises(FileNotFoundError):
        read_block(tmp_path / "nothing.h5")


def test_write_block_refuses_what_isnt_run_blocks_result(tmp_path):
    with pytest.raises(ValueError, match="run_block's result"):
        write_block({"status": "done"}, tmp_path / "x.h5")
    with pytest.raises(ValueError, match="unknown block status"):
        write_block({"status": "odd", "run": {"profile": "stage1"}}, tmp_path / "x.h5")


def test_analyze_dbs_reads_it_the_same_way(written):
    #the contract test, from this side: analyze_dbs's own reader gives the same answer on the made-up block's file
    blocks = pytest.importorskip("analyze_dbs.blocks")
    _, out, back = written
    assert blocks.BLOCK_FILE_VERSION == BLOCK_FILE_VERSION

    def same(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, np.ndarray):
            return isinstance(b, np.ndarray) and np.array_equal(a, b, equal_nan=True)
        if isinstance(a, (list, tuple)):
            return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return a == b
    assert same(blocks.read_block(out), back)


def test_pipeline_version_falls_back_to_the_checkout(monkeypatch):
    #not installed (the lab machines run the checkout): the version comes from pyproject.toml, never "unknown"
    import re
    from pathlib import Path
    from importlib import metadata
    from preprocess_dbs import block_file

    def missing(name):
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(block_file.metadata, "version", missing)
    text = (Path(block_file.__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert block_file._pipeline_version() == re.search(r'^version = "([^"]+)"', text, re.M).group(1)


@pytest.mark.parametrize("no_tomllib", [False, True])
def test_checkout_version_reads_only_its_own_project(tmp_path, monkeypatch, no_tomllib):
    #the checkout wins over installed metadata (an old install must not mask a bump); another project's file, a
    #missing file or unreadable bytes give None; the Python 3.10 regex path reads the same answers
    import sys
    from importlib import metadata
    from preprocess_dbs import block_file as module
    if no_tomllib:
        monkeypatch.setitem(sys.modules, "tomllib", None)
    toml = tmp_path / "pyproject.toml"
    toml.write_text("[build-system]\nrequires = ['x']\n\n[project]  # here\nname = 'preprocess_dbs'\nversion = '3.4.5'\n"
                    "\n  [tool.other]\nversion = \"9.9.9\"\n")
    assert module._checkout_version(toml) == "3.4.5"
    toml.write_text("[project]\nname = \"other\"\nversion = \"1.0\"\n")
    assert module._checkout_version(toml) is None
    assert module._checkout_version(tmp_path / "missing.toml") is None
    toml.write_bytes(b"\xff\xfe[project]")
    assert module._checkout_version(toml) is None
    monkeypatch.setattr(metadata, "version", lambda name: "0.0.1") #a stale install
    assert module._pipeline_version() != "0.0.1"
