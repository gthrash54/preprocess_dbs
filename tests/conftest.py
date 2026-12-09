"""Shared test settings.

The real-data tests read one cleaned block, uh3021 stage 1 increment1 depth1 (clean_dbs version 7). Its path comes
from one setting, the ERNA_P1_H5 environment variable, so every machine can point at its own copy:

    ERNA_P1_H5=/path/to/increment1_depth1.h5 python -m pytest

Without the variable the path is the desktop's clean_dbs output folder. A test that needs the file is skipped when
the file isn't there.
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
