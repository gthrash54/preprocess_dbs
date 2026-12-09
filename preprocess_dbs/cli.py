"""The erna command:

    erna check <file> ... [--cases <case-table folder>]
        says what a recording is and whether the pipeline can run it (check.check_block). Exit status 0 when every
        block is ready, 1 otherwise, so a shell loop can count them.

    erna run <file> ... --out <folder> [--cases <folder>] [--crop-ms 45] [--force]
    erna run --manifest <manifest.csv> [--task N] [--chunk K] --out <folder> [--cases <folder>] [--allow-dirty]
        runs blocks to block files (run.run_many): <out>/<study>/<stage>/<block>.h5. A block that can't run is written
        as a refused file with its code; a block already complete for this configuration is skipped. Prints one line
        per block and a summary. With --manifest, a cluster array task runs rows task*chunk to task*chunk+chunk-1 of
        the manifest's "path" column (task defaults to $SLURM_ARRAY_TASK_ID) and writes its report to
        <out>/_reports/. Rows whose block file another row would also write aren't run. Exit status 1 only when a
        block crashed (a bug, a missing or unreadable file, an output collision: no block file, so the next run tries
        it again); refusals are answers, exit 0.

The case-table folder defaults to the ERNA_CASES environment variable.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import pandas as pd

from preprocess_dbs.check import check_block, describe


def _check(args) -> int:
    ready = True
    for path in args.paths:
        report = check_block(path, args.cases)
        print(describe(report))
        ready = ready and report["status"] == "ready"
    return 0 if ready else 1


def _manifest_rows(args, parser):
    manifest = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    if "path" not in manifest:
        parser.error(f"{args.manifest} has no 'path' column (the cleaned files to run)")
    every = list(manifest["path"])
    if args.chunk < 1:
        parser.error("--chunk must be 1 or more")
    task = args.task if args.task is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is None:
        return every, every, "all"
    try:
        task = int(task)
    except ValueError:
        parser.error(f"the task number {task!r} isn't a whole number")
    if task < 0:
        parser.error("the task number must be 0 or more")
    return every[task * args.chunk:(task + 1) * args.chunk], every, str(task)


def _run(args, parser) -> int:
    from preprocess_dbs.run import code_state, run_many, summary
    if bool(args.paths) == bool(args.manifest):
        parser.error("give cleaned files or --manifest, not both or neither")
    code = code_state()
    if args.manifest:
        #a cohort run's files must trace to a commit
        if code["release"] == "dirty" and not args.allow_dirty:
            parser.error("the preprocess_dbs checkout has uncommitted changes, so the block files couldn't be traced "
                         "to a commit: commit them, or pass --allow-dirty")
        paths, every, task = _manifest_rows(args, parser)
    else:
        paths, every, task = args.paths, (), None
    print(f"code: {code['commit'][:10] or 'unknown'} ({code['release']})")
    #a row whose block file another row of the manifest would also write isn't run (OutputCollision)
    report = run_many(paths, args.cases, args.out, crop_ms=args.crop_ms, force=args.force, code=code, others=every)
    if args.manifest:
        #one report per task, named after the manifest's contents so reports of another manifest never mix in
        tag = hashlib.sha1(Path(args.manifest).read_bytes()).hexdigest()[:8]
        folder = Path(args.out) / "_reports"
        folder.mkdir(parents=True, exist_ok=True)
        report.to_csv(folder / f"erna_{Path(args.manifest).stem}_{tag}_chunk{args.chunk}_task{task}.csv", index=False)
    print(summary(report, args.out))
    return 1 if (report["status"] == "crashed").any() else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="erna", description="ERNA pipeline for cleaned DBS recordings")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="say what a recording is and whether the pipeline can run it")
    check.add_argument("paths", nargs="+", help="cleaned .h5 files (or anything else: it says what it is)")
    check.add_argument("--cases", default=os.environ.get("ERNA_CASES"),
                       help="folder with blocks.csv, cases.csv and motif_runs.csv (default: $ERNA_CASES)")
    run = commands.add_parser("run", help="run blocks to block files")
    run.add_argument("paths", nargs="*", help="cleaned .h5 files (or use --manifest)")
    run.add_argument("--out", required=True, help="folder for the block files")
    run.add_argument("--cases", default=os.environ.get("ERNA_CASES"),
                     help="folder with blocks.csv, cases.csv and motif_runs.csv (default: $ERNA_CASES)")
    run.add_argument("--manifest", help="csv with a 'path' column of cleaned files (cluster runs)")
    run.add_argument("--task", type=int, help="array task number (default: $SLURM_ARRAY_TASK_ID; none: every row)")
    run.add_argument("--chunk", type=int, default=1, help="manifest rows per task (default 1)")
    run.add_argument("--crop-ms", type=float, default=None,
                     help="crop each waveform to this many ms after the artifact (her June rule: 45); default: her "
                          "current rule, to 0.4 ms before the epoch's end")
    run.add_argument("--force", action="store_true", help="run blocks again even when their file is complete")
    run.add_argument("--allow-dirty", action="store_true",
                     help="let --manifest run on a checkout with uncommitted changes (files stamped 'dirty')")
    args = parser.parse_args(argv)
    if args.command == "check":
        return _check(args)
    return _run(args, parser)


if __name__ == "__main__":
    sys.exit(main())
