# Changelog

## Unreleased

- Cortical-stimulation path (MOTIF, DLPFC; PROVISIONAL): `pulses.stim_audit` (markers vs artifacts),
  `pulses.label_trains` (triplets and trains), `cortical.run_cortical` through `run_block` and `check_block`. New
  codes E117 (pulse audit failed) and W601 (artifact peak unclear). Block files carry `stim_site`
- `testing.make_cortical_block`: a made-up triplet recording with a known ERNA and artifact
- `case_rows`: the case-row format for recordings with no lab sheet (each value documented, inferred or not
  documented; E118 for a broken table), with a made-up example in `examples/case_rows.csv`. The cortical path reads
  `case_rows.csv` before `motif_run_table.csv`, and block files carry `case_status`

## 0.2.0 (stage 1)

UH stage 1 increment blocks run end to end, from a cleaned clean_dbs v7 file to one block file per block.

- `erna check` and `erna run` (command line), manifest runs, resumable, SLURM array tasks (one block per task by
  default)
- Block file layout version 2: per stim contact and artifact branch, the post-processed waveform of each condition
  that could be made (skipped conditions and failed branches are recorded with their reason), with provenance (commit, release stamp, config hash, profile, settings, crop, input file and clean version)
- Profiles per recording family; recordings without a built profile are refused with a coded reason
- Input and epoch guards: cable moves, rest window, lead model, do-not-use flags, measured gaps; saturated epochs
  are flagged and counted
- Wiring: `preprocess_segment`, `average_conditions`, `prepare_raw_pair`, `raw_conditions`, `clean_conditions`,
  `run_block`
- `postprocess.filter_rest`: the rest window's filters (second-order sections, MATLAB `filtfilt` padding), as a
  function; filtered rest is not in block files yet
- The block file records the checkout's version (pyproject.toml) before any installed one. The version is part of
  the rerun hash, so blocks made before this version run again once

Deliberate differences from the lab's MATLAB code (each in its function's docstring): true sample rate, artifact
peak at exactly time 0, her current post-stimulus window (45 ms crop kept as an argument), and the fixes to her
listed bugs.

## 0.1.0

Building blocks: loading, re-referencing, pulse labels, epoch windows, artifact template and alignment,
post-processing steps.
