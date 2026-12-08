"""Shared test settings.

The real-data tests read one cleaned block, uh3021 stage 1 increment1 depth1 (clean_dbs version 7). Its path comes
from one setting, the ERNA_P1_H5 environment variable, so every machine can point at its own copy:

    ERNA_P1_H5=/path/to/increment1_depth1.h5 python -m pytest

Without the variable the path is the desktop's clean_dbs output folder. A test that needs the file is skipped when
the file isn't there.

Sarah's saved outputs for that block (her stim2 parsed, de-artifacted and post-processed averages, and her artifact
peak times) come the same way from ERNA_UH3021_REF, a folder holding increment1_depth1_stim2_reference.h5 and
increment1_depth1_artifactPeakTimes.csv.

The lab's case tables (blocks.csv and the others; they list study IDs, so they aren't in this repo) come from ERNA_CASES.
"""
import os
from pathlib import Path

import pytest

DEFAULT_P1_H5 = Path.home() / "Code/clean_dbs/clean_dbs_final/out_v7/uh3021/stage1/increment1_depth1.h5"


@pytest.fixture(scope="session")
def p1_h5():
    """Path to the uh3021 increment1 depth1 cleaned file; skips the test if it isn't on this machine."""
    path = Path(os.environ.get("ERNA_P1_H5", DEFAULT_P1_H5)).expanduser()
    if not path.is_file():
        pytest.skip(f"uh3021 increment1_depth1 cleaned file not found at {path} (set ERNA_P1_H5)")
    return path


DEFAULT_UH3021_REF = Path.home() / "Code/erna_data/in/reference/uh3021"


@pytest.fixture(scope="session")
def uh3021_reference():
    """Folder of Sarah's uh3021 increment1 depth1 outputs; skips the test if it isn't on this machine."""
    folder = Path(os.environ.get("ERNA_UH3021_REF", DEFAULT_UH3021_REF)).expanduser()
    if not (folder / "increment1_depth1_stim2_reference.h5").is_file():
        pytest.skip(f"Sarah's uh3021 reference outputs not found in {folder} (set ERNA_UH3021_REF)")
    return folder


DEFAULT_CASES = Path.home() / "Code/erna_data/in/cases"


@pytest.fixture(scope="session")
def cases_dir():
    """Folder of the lab's case tables (blocks.csv and the rest, ERNA_CASES); skips the test if it isn't here."""
    folder = Path(os.environ.get("ERNA_CASES", DEFAULT_CASES)).expanduser()
    if not (folder / "blocks.csv").is_file():
        pytest.skip(f"case tables not found in {folder} (set ERNA_CASES)")
    return folder


@pytest.fixture(scope="session")
def p1_stim2(p1_h5):
    """uh3021 increment1 depth1 stim2 through the steps before averaging, DBS outputs only, computed once per run (it
    takes about 15 s): (segment, outputs, times, labels)"""
    import warnings
    from preprocess_dbs.pipeline import segment_block, drop_absent_lead, preprocess_segment, block_labels
    from preprocess_dbs.to_mne import to_mne
    block = segment_block(p1_h5, 1)
    segment = block["segments"]["stim2"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = drop_absent_lead(to_mne(p1_h5, "ecos", segment["t1"], segment["t2"]), block["absent_channels"])
        outputs = preprocess_segment(raw, segment, block["leads"])
        times, labels = block_labels(p1_h5)
    outputs = {name: outputs[name] for name in ("dbs_bipolar", "dbs_commonavg")}
    return segment, outputs, times, labels
