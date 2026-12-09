"""The erna command. Today one subcommand:

    erna check <file> [--cases <case-table folder>]

says what a recording is and whether the pipeline can run it (check.check_block). The case-table folder defaults to
the ERNA_CASES environment variable. The exit status is 0 when the block is ready, 1 otherwise, so a shell loop can
count them. `erna run` comes with the block writer (unit U13).
"""
import argparse
import os
import sys

from preprocess_dbs.check import check_block, describe


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="erna", description="ERNA pipeline for cleaned DBS recordings")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="say what a recording is and whether the pipeline can run it")
    check.add_argument("paths", nargs="+", help="cleaned .h5 files (or anything else: it says what it is)")
    check.add_argument("--cases", default=os.environ.get("ERNA_CASES"),
                       help="folder with blocks.csv, cases.csv and motif_runs.csv (default: $ERNA_CASES)")
    args = parser.parse_args(argv)
    ready = True
    for path in args.paths:
        report = check_block(path, args.cases)
        print(describe(report))
        ready = ready and report["status"] == "ready"
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
