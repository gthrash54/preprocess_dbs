# Changelog

## Unreleased

- Stage 2: uh3013, uh3014, uh3017, uh3021 and uh3024 (the 2376-pulse protocol, no single pulse) use probe 19 as
  the single, as her code does for uh3002 (`stage2.SINGLE_STAND_IN`, Garrett 2026-12-19). A run can now get a
  de-artifacted branch, where her template finds its peak. Not hers: her code names only uh3002. Probe 19 is
  about 25 ms long, and a pair is cut to the template's length, so de-artifacted pairs from the 5.98 ms gap up end
  before 20 ms and have no 3-20 ms measure (as uh3002 already). No z baseline: there is still no single

Stage 2 measure settings (G5, 2026-12-15; Garrett: "same as stage 1", z from the last 5 ms):
- `PROFILES["stage2"]`: measure window 3-20 ms, z baseline from the stimulated single pulses, the last 5 ms only
  (`zscore_pre_ms` is (): the epochs start at -1 ms). The z settings are marked PROVISIONAL with Q4, as stage 1's.
  No stage 2 setting is REQUIRED any more; analyze_dbs.stage2 measures the waveforms

The switching headstage of uh3002 and uh3003 (G4, 2026-12-15):
- A block with a ChnA store, which logs the contact with every pulse, is split by it (`pipeline.stim_store`,
  `segment.split_by_store`), as her code does for these two studies (preprocess.m:246-251). Each run is named by its
  logged contact. Contacts the block table lists must be the store's (a listed "2" can't take three runs as one); a
  blank takes the store's and reports W106. A store that doesn't line up with the pulse table, a value that isn't a
  contact number, a contact logged in two runs, a run of one pulse, or runs 2 ms apart or less are refused (E110). A
  blank with no store is still E108. The rerun fingerprint now reads every table but the signal streams, ChnA too
- Stage 2: a run whose stim contact blocks.csv doesn't give (a blank, or a file it doesn't list: the lab sheet has no
  stage 2 rows for 7 UH studies, 17 files) takes the stimulated lead's contact that reads flat
  (`stage2.flat_contact`): in the 48 known runs the stim contact was the quietest every time (1.2 to 2.3% of the
  loudest artifact, the next quietest 11 to 35 times larger), and the loudest never was. Refused for the run unless
  the quietest is at most 5% of the loudest and the next at least 5 times it. Do-not-use contacts don't set the
  loudest but stay candidates, so a dead or saturated contact reading flat beside the stim contact refuses the run;
  a size that isn't a number refuses it too. Sham (0 uA) pulses are never read. W107 names the contact and the
  margins; the segment notes keep them, and runs refused go into runs_left_out. On the real files the rule gives the
  listed contact in all 48 known runs and refuses 4 of the unlisted runs. An unlisted file runs on a stand-in row from
  cases.csv (status "unlisted"); its lead comes from "dbs<N>" in the name, else lead 1 with one lead in, else the one
  target the name holds; a name giving lead 2 with one lead in is refused
- Stage 1 reads several lfp streams as one when they share a rate and start and hold no channel twice: the lead on
  dbs1 and the strips on ecog. Windows must lie inside the shortest (four uh3003 ecog streams end 4096 samples early)

Her hand cuts, the older pulse tables and uh3006 (G2, 2026-12-15):
- `tables/hand_fixes.csv` has a `rows` column and a `cut_rows` fix: her cuts of a block's events by row number
  (preprocess.m:255-357) are copied, each checked against the block's pulse table first. uh3004 increment2_depth6
  (first 25: a 25-pulse run before a 5.0 s pause), uh3014 increment1_depth3 (first 47: before an 8.2 s pause), uh3015
  increment1_depth6 (last 16: one burst-with-probes train with 6 of its 10 probes) and uh3001 increment2_depth6 (her
  end at pulse 2601: a 47-pulse run after a 7.7 s pause). Rows count after a pulse at t = 0 is taken out, as hers,
  and a cut runs only on a table of the length her rows are for (E120 otherwise). The cut rows are in no segment and
  get no label (`block_labels(drop_rows=)`); a segment bordering cut rows stops 10 us short of them, so no cut pulse
  is in its window and its last epoch still fits. A first cut must end at a pause over 3 s, as both of hers do.
  The block reports W105 (`HandCutApplied`) with her note
- A count of -1 on TDT's pulse at exactly t = 0 no longer makes a stage 1 file look like BrainVision
  (`group_sizes_logged`): the uh3001 and uh3006 files have no CntA row for that pulse, which Sarah drops, and their
  8 increment blocks were refused (E111)
- Her uh3006 pulse-walk stop (parse.m:169-172: rows 466 and 520 of two segments, every uh3006 block) isn't copied:
  the three runs of each block log the same counts and periods there, the stop rows are ordinary burst starts, and
  the labels here come from each row's count and period, not her walk. The six uh3006 rows are out of the table, so
  those blocks run whole. Listed in notes_for_walker.md
- uh3001 and uh3006 get their pairs and bursts labeled. Their stimulator logs half the gap it fires (a pair logged
  0.25 ms apart fires 0.49 ms apart), so no pair or burst checked out against the pulse times and only singles were
  averaged; the de-artifacted branch failed for want of a refractory pair (E501). `block_labels(doubled=)` doubles
  every row's logged period first for `conditions.is_doubled` studies, as her separate pair table for them does
  (parse.m:244-320); on their 19 blocks every pulse is then labeled. The t = 0 pulse is left out of the labelling. Pairs are named by the gap fired (`paired_0.50`, `paired_30.76`)
- Checked on the cleaned copies: 14 of the 15 blocks refused E111 or E120 now lay out (`erna check`); uh3014
  increment1_depth1_v2 stays refused (she skips it)

Blocks of some contacts (G1, 2026-12-15):
- A stage 1 increment block now runs under the stim contacts the block table lists, in rising order, one run per
  contact between pauses over 3 s: a retake of contact 4 alone is one segment `stim4`, a retake of 3 and 4 is `stim3`
  and `stim4`, 1-2-3-4 is four segments. Before, only 2-3-4 ran and the rest were refused (E108)
- The pauses must give exactly one run per listed contact, or the block is refused (E110); runs are never named by
  position. E108 is now for stim contacts the table doesn't give as digits in rising order (blank, text, "2-4-3")
- Her hand fixes that keep stim2 of a block listed 2-3 (the stim3 run comes from a retake) now apply. A fix that
  names a run the listed contacts don't give, or would leave no run, refuses the block (E120) instead of doing
  nothing; a run of fewer than 2 pulses refuses it too (E110)
- Checked on the cleaned copies: 14 of the 17 increment blocks listed with other contacts now lay out (`erna check`),
  1 is refused by her 4-contact skip (E303), 2 by her block skips (E120); the 15 with blank contacts stay E108

Single pulses on a 50 ms clock (F4, 2026-12-14):
- `pulses.classify_pulses` now labels a single that has a neighbouring group's pulse one logged period away. That
  pulse doesn't count against the single when it is the edge of a group of the same voice that checks out itself:
  the first pulse of a pair or burst on the next row, or the last pulse of the pair or burst labeled just before.
  Anything else one period away still does: another single, a row whose group doesn't check out, an unknown count,
  two pulses at once, a pulse on another voice. A single let through this way also can't share its moment with
  another pulse, or sit one period from any pulse, on any voice, by that pulse's own logged period (a pulse of that
  row's train or pair with the wrong count); these looks count both ends of each tolerance window in. The older UH
  increment blocks start each group 50 ms after the last pulse of the one before and a single logs a 49.99 ms
  period, so every single of those blocks was left unlabeled and the block refused (E502, no single pulse)
- Every label the rule before gave is kept: the only change is an unlabeled count-1 pulse becoming `single`
  (`test_classify_singles_only_adds_labels`)
- Checked on the pulse tables of the cleaned copies: the only labels that change are unlabeled pulses that become
  `single`, in 138 of the 200 UH increment tables (the older studies). No label changes in the crosstalk tables,
  and the other profiles don't use this labeller. Against the lab's rule (a count of 1 is a single) the increment
  tables differ in one table, where four singles sit next to a group with a count that has no rule

Version 6 increment blocks (F3, 2026-12-11):
- `check.readable` and the stage 1 path (`run_block`, `check_block`) read a clean_dbs version 6 UH stage 1 increment
  block, as the crosstalk and stage 2 paths already did (the cleaned UH copies on Box are version 6; 6 to 7 changed no
  signal and no pulse table). A version 6 file has no do-not-use flags, so the block's rows of the case folder's
  `dnu_channels.csv` give them (`crosstalk.table_bads`): for the bad channels of every segment, and for her
  fewer-than-4-contacts skip (E303). No `dnu_channels.csv`: refused E106. No row for the block: warning W104.
  A version 7 file is read as before, from its own flags
- The run's fingerprint takes the study's `dnu_channels.csv` rows for a version 6 increment block (a change to them
  runs the block again); a version 7 increment block's fingerprint doesn't read the table, as before
- `suspect.suspect_contacts(do_not_use=...)` and `suspect.listed_bads`: a version 6 file's suspect contacts carry the
  `[do not use]` mark from the table, in `run_block` and `check_block`, for every UH profile
- A refused version 6 block's file keeps its input version (`provenance.input_clean_version` 6; it was -1, for
  crosstalk and stage 2 refusals too)
- `check.CROSSTALK_OLDER_VERSION` is now `check.OLDER_VERSION`; `testing.make_block(clean_version=6)` writes the
  made-up increment block without flags
- Checked on uh3021 increment1_depth1, version 6 copy against version 7 copy: every dataset the two files share is
  identical, the version 7 file's flags are the table's rows, and the two block files hold the same numbers

Accuracy review (F2, 2026-12-10):
- `clean_conditions`: de-artifacted conditions are trimmed on the single's peak after its own alignment shift (it was
  the peak before the shift); `deartifact_segment(return_shifts=True)` gives the shifts. Warning W503 for a row that
  locked onto another template feature than the single
- Each lead and ECoG strip is trimmed and cropped on its own, as her postprocess.m:424-465 (a shorter lead's rows end
  in NaN); a location too short to trim is left out alone. Crosstalk (`crosstalk.clean_crosstalk`) too since
  2026-12-11: it still cut both leads to one length, and its measures now skip a lead's NaN tail. Cortical passes its
  locations as well (no change: every row trims at the same sample)
- Guards from Carbon r7 (no current block affected): `epoch.condition_windows` drops a doubled-period pair
  (uh3001, uh3006) whose next pulse is under 0.2 ms away, as for everyone else (its window came out negative);
  `stage2.deartifact_run` defaults to volts (scale 1e-6), as `make_template` and `deartifact_condition`
- `clean_conditions` lists the conditions each branch left out (`"dropped"`); `run_block` reports a measured
  branch's dropped dbs_bipolar conditions, so that block is "partial" with the reason, not "done"
- `postprocess.state_window`: every Savitzky-Golay window is odd (her order + 2 minimum could leave 4 at 10-25 kHz,
  half a sample early in scipy)
- A pair's gap rounds to samples as MATLAB's round (`deartifact.gap_samples`; a median gap can land on half a
  sample). A refractory pair too short to align still counts toward her one refractory pair, so the de-artifacted
  branch stops rather than build its template from another (`deartifact.is_refractory`). `clean_conditions` refuses
  a condition name that isn't single, burst, probe or pair; `deartifact_segment` refuses a condition whose channels
  aren't the single's in the same order; integer input keeps its fractional shifts. `average_conditions` refuses a
  profile whose `average_baseline_ms` isn't the 4 to 6 ms `epoch.average_condition` uses (E105)
- The run keeps each block's coded warnings (`run.warning_codes`, e.g. "W104; W201 x3") in its report row and block
  file (`provenance.warnings`); before, they were hidden, so a block whose bad channels aren't known (W104) left no trace.
  A crash keeps the warnings raised before it; a skipped block reports its file's
- Her skip of a stage 1 block whose stimulated lead has fewer than 4 contacts left after the do-not-use ones
  (preprocess.m:195-201) is now in `run_block`'s front: refused E303 (`errors.TooFewLeadContacts`). Hers counts any 4
- Her hand-coded choices for single stage 1 blocks are a table, `tables/hand_fixes.csv`, read by `blocks.hand_fix`
  (her code picks them by folder position; the table names each block). A block whose events she cuts by row number,
  or that she skips, is refused E120 (`errors.HandFixNotBuilt`) until her rows are checked on the real block (unit U9).
  Before, these blocks ran unpatched. A block whose stim4 (or stim3) she takes from a retake runs without that
  segment and comes back "partial"
- A uh stage 2 file recorded on the TDT rig (a stream not on BrainVision) is refused E111 by `choose_profile`; before,
  it went to the BrainVision stage 2 steps and was refused there for its pulses or name
- `epoch.average_condition` returns all NaN when the epochs end inside the 4-6 ms baseline window, so the condition is
  left out (W402), as the pipeline's comment already assumed; before, a 4-6 ms epoch took part of the window

## 0.3.0 (crosstalk, cortical, stage 2)

- Stage 2 path (UH BrainVision, externalized leads): `stage2.run_stage2` through `run_block` and `check_block`,
  profile "stage2" (no longer refused E114). Per usable run: the lead stream, stim and do-not-use contacts out, her
  AIC detrend, her 12 pairs on both leads plus her common average (`rereference_stage2`), her averaging and her
  artifact removal routed as hers (`deartifact_run`: rest and sham singles copied, uh3 pairs at 20 and 25 ms left
  out, uh3002's probe 19 as its single). Run-to-contact matching from blocks.csv (`stim_plan`, PROVISIONAL). Version
  6 cleaned files are read for UH stage 2 as for crosstalk. No measures until the stage 2 window is chosen
- `testing.make_stage2_block`: a made-up UH stage 2 recording; block files keep `runs_left_out`
- `stage2`: her stage 2 averaging (`average_condition`, `average_run`, `cut_epochs`, `condition_lengths`: per-epoch
  and pre-TTL demeans, AIC detrend of averages over 5000 samples with the TTL window restored, (w1 + 3 w2) / 4, rest
  trimmed 0.25 s) and artifact removal (`make_template`, `deartifact_condition`, `npeak_delay` as MATLAB alignsignals
  npeak). Both checked against her lines run in MATLAB on made-up data (equal to 1e-13). Not yet wired to run_block
- `bv.aic_detrend` sums each order's RSS from its residuals (as hers), not from the normal equations
- `bv`: stage 2 (BrainVision) pulse labels from the pulse times (`label_bv`: rest, single, pairs by protocol ISI,
  bursts with and without probes, probes; runs split at 2 s; usable runs), her epoch windows (`bv_condition_windows`)
- `testing.bv_stim_times`: a made-up stage 2 protocol run
- `bv.aic_detrend`: her whole-recording polynomial detrend (order 1-5 by AIC), fitted in chunks; `bv.STAGE2_PAIRS`:
  her 12 stage 2 bipolar pairs with her sign (2_3 = c2 - c3)
- `run.WRITTEN_OUTPUTS`: a cortical run's block file holds every output (DBS and ECoG, bipolar and common average),
  not only DBS bipolar: its response is read on the ECoG strip too
- Crosstalk path (UH stage 1, PROVISIONAL): `crosstalk.label_events` (events named from the lab's
  uh3_crosstalk_noSwitch sequence, shipped in `tables/`, checked step for step), `crosstalk.run_crosstalk` through
  `run_block` and `check_block`, profile "crosstalk". New codes E119 (not the crosstalk protocol) and W104 (a version
  6 crosstalk file with no do-not-use row). Version 6 cleaned files are read for crosstalk blocks only
  (`check.readable`), with the do-not-use contacts from `dnu_channels.csv`, which enters their rerun hash (study matched without case). The labeller also refuses a firing current other than
  3000 uA, a voice logged twice at one moment, an interleaved burst whose voices' own periods drift, and an empty or
  unreadable stim table. Crosstalk needs an LFP above 16 kHz; an EMG stream whose marks don't line up is left out
  with a warning; left-out pairs (NaN rows) aren't measured
- `testing.crosstalk_stim_rows` and `testing.make_crosstalk_block`: the protocol's stim table and a made-up block
- `suspect.suspect_contacts`: flat or copied channels, reported in block files and check reports (changes no number)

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
