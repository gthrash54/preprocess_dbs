"""
Crosstalk blocks (UH stage 1, TDT): both leads in, each stimulated through its 2-3-4 contacts, voice A on lead 1 and
voice B on lead 2, alone, one after the other, or together. This module names each event of the protocol so the stage 1
averaging (epoch.condition_windows, pipeline.average_conditions) can run on it.

The protocol is the lab's uh3_crosstalk_noSwitch parameter and sequence files (par.csv / seq.csv, the ones Sarah's
make_crosstalk_events_cheatSheet.m reads). Each sequence step is one condition, 15 steps per condition, 63 conditions:
    - single_1 (A alone), single_2 (B alone), single_5 (A and B together)
    - ppN_1 to ppN_5 for N in 1, 5, 10, 14, 16, 17, 18, 19, 20, 23 (PAIR_GAPS_MS): _1 two A pulses, _2 two B pulses,
      _3 A then B, _4 B then A, _5 two pulses of A and B together, the gap apart
    - bursthf_1 to _5 (10 pulses 7.69 ms apart) and burstlf_1 to _5 (23.07 ms apart): _1 A, _2 B, _5 both together,
      _3 A with B half a period later (20 pulses, alternating), _4 B with A half a period later
3 mA on the voice that fires, 0 on the other. A step lasts 50 ms plus its pair gap (pp1 50.35), a burst 9 periods
plus 500 ms, start to next start (STEP_MS, the sequence file's Time-1).

A block must run the sequence file step for step (tables/uh3_crosstalk_noSwitch.seq.csv, the lab's, copied
unchanged): each step's condition in order and its length within 0.1 ms. That is what catches a step cut short, split
or merged, which can look like another condition on its own. A block that stops early runs the start of the sequence
and comes out partial.

How the TDT logs it (read on the 8 blocks below, not in the lab's code): one stim row per voice per pulse. A step
where one voice fires alone or both together (_1, _2, _5) logs both voices' rows at each pulse, 0 uA on a voice that
doesn't fire; a step where the voices take turns (_3, _4) logs only the voice that fires. So the voices that fire at a moment are the rows there with a current above 0.

Read on real data (2026-12-09): uh3008, uh3009, uh3012, uh3013, uh3015, uh3017, uh3021 and uh3024 ("crosstalk") each
give 945 steps, the 63 conditions x 15, nothing unnamed. Their artifacts are larger on lead 1 for every A-only event and
on lead 2 for every B-only event (the 75 per voice that aren't are the _3/_4 pairs under 4 ms, where the other voice's
pulse falls in the same 4 ms), so A = lead 1 and B = lead 2 in all 8.
Not covered, refused by run_crosstalk (E119) because label_events finds unnamed steps, miscounted rows or steps off
the sequence (checked on these files, 2026-12-09):
    - uh3001 crosstalk1 and crosstalk2: the TDT logged one A row and one B row at every event, both often at 3 mA, and
      no row for the second pulse of a same-voice pair. Which voice fired can't be read from the table (the artifacts
      show the same protocol order: A pair, B pair, A then B, B then A, both). Needs its own rule from the sequence
      order or the artifacts, and its doubled periods
    - uh3004 dbs_crosstalk, uh3005 dbs_crosstalk_ppBurstAssay and _v2: another protocol (pair gaps up to 50 ms, probes
      after bursts), whose parameter file isn't in the lab's folder
Sarah's own crosstalk code (current preprocess.m:427-560, parse.m:333 and 503+, read but not run) takes the events
from a cheat sheet her make_crosstalk_events_cheatSheet.m builds from the par and seq files (the scheduled onsets,
aligned to the first pulse), epochs the singles and pairs, and doesn't epoch the bursts of this protocol; deartifact.m
says "not set up for crosstalk". So she has no finished method here: every choice below is provisional and listed in
notes_for_walker.md.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

#ppN: the gap between the pair's two pulses in ms, as programmed (uh3_crosstalk_noSwitch.par.csv: PeriodA of _1, _3
#and _5, PeriodB of _2, the delay of _3 and _4). The par file also has pp24 (23.07) and pp25 (80.76), which the
#sequence never runs; they are left out
PAIR_GAPS_MS = {1: 0.25, 5: 0.96, 10: 1.92, 14: 2.88, 16: 3.85, 17: 4.81, 18: 5.77, 19: 6.73, 20: 7.69, 23: 15.38}
#the two burst rates: the period between one voice's pulses, in ms (par.csv, bursthf_* and burstlf_*), and in an
#interleaved burst (_3, _4) the delay of the second voice after the first (DelayB of _3, DelayA of _4)
BURST_PERIODS_MS = {"hf": 7.69, "lf": 23.07}
BURST_DELAYS_MS = {"hf": 3.85, "lf": 11.54}
BURST_PULSES = 10 #pulses per voice in a burst (CountA, CountB)
AMPLITUDE_UA = 3000.0 #the current of a firing voice in every condition (AmpA, AmpB); 0 on the other
#the suffix of a condition's name from which voices fire in which order
VARIANTS = {("A",): 1, ("B",): 2, ("A", "B"): 3, ("B", "A"): 4, ("AB",): 5}
#rows within this of an event's first row are that event (the A and B rows of a moment are logged 0 ms apart)
EVENT_TOL_MS = 0.05
#a gap longer than this starts a new step: the longest inside a step is 23.07 ms (burstlf), the shortest between two
#steps about 46 ms (an interleaved lf burst's tail; 50 ms after a single or pair); 49.97 and 23.06 ms measured on the 8
#standard blocks
STEP_GAP_MS = 30.0
#every measured gap, period, delay and step length must sit within this of the programmed one. Measured on the 8
#standard blocks: gaps within 0.03 ms (0.94 for 0.96, 15.36 for 15.38), step lengths within 0.018 ms. The closest two
#programmed gaps are 0.71 ms apart
MATCH_TOL_MS = 0.1
#the sequence the 8 standard blocks run, step for step: the lab's uh3_crosstalk_noSwitch.seq.csv, copied into
#tables/ unchanged (columns: row, Seq-1 the condition, Time-1 the step's length in ms, start to next start)
SEQUENCE_FILE = Path(__file__).parent / "tables" / "uh3_crosstalk_noSwitch.seq.csv"


def _read_sequence():
    with open(SEQUENCE_FILE, newline="") as f:
        rows = list(csv.reader(f))[1:]
    return [r[1] for r in rows], {r[1]: float(r[2]) for r in rows}


SEQUENCE, STEP_MS = _read_sequence()
#the 63 conditions, in the order of kinds (single, pairs by gap, bursts), each run 15 times in SEQUENCE
CONDITIONS = ([f"single_{v}" for v in (1, 2, 5)] +
              [f"pp{n}_{v}" for n in PAIR_GAPS_MS for v in range(1, 6)] +
              [f"burst{rate}_{v}" for rate in BURST_PERIODS_MS for v in range(1, 6)])


def _nearest(value_ms, table):
    #the key of table whose value is within MATCH_TOL_MS of value_ms, or None
    key, best = min(table.items(), key=lambda item: abs(item[1] - value_ms))
    return key if abs(best - value_ms) <= MATCH_TOL_MS else None


def _events(times, voices, amplitudes):
    """
    Merges the stim rows into events: a row within EVENT_TOL_MS of the current event's first row joins it (anchored on
    the first row, so a chain of rows can't stretch one event)
    Returns: (order, event, event_times, firing)
        order: the rows in time order (a stable sort, so rows at one moment keep their table order)
        event: for each row in that order, its event number from 0
        event_times: each event's time in s, its first row's
        firing: each event's voices with a current above 0, as one string in letter order ("A", "B", "AB" or "")
    """
    order = np.argsort(times, kind="stable")
    t = times[order]
    event = np.zeros(len(t), dtype=int)
    first = t[0] if len(t) else 0.0
    for i in range(1, len(t)):
        if (t[i] - first) * 1000 > EVENT_TOL_MS:
            event[i], first = event[i - 1] + 1, t[i]
        else:
            event[i] = event[i - 1]
    n = int(event[-1]) + 1 if len(t) else 0
    event_times = np.array([t[event == k][0] for k in range(n)])
    firing = ["".join(sorted({voices[i] for i in order[event == k] if amplitudes[i] > 0})) for k in range(n)]
    return order, event, event_times, firing


def _within(measured_ms, programmed_ms) -> bool:
    #every measured value within MATCH_TOL_MS of the programmed one
    return bool(np.all(np.abs(np.asarray(measured_ms) - programmed_ms) <= MATCH_TOL_MS))


def _name_step(step_times, step_firing):
    """
    The condition of one step from its events, all of which fire
    Input: the times (s) and firing voices of the step's events, in time order
    Returns: (condition, kind) with kind "single", "pair" or "burst"; or (None, why) when it doesn't fit the protocol
    """
    n = len(step_times)
    gaps = np.diff(step_times) * 1000
    together = set(step_firing) == {"AB"}
    alone = len(set(step_firing)) == 1 and step_firing[0] in ("A", "B")
    if n == 1:
        return f"single_{VARIANTS[(step_firing[0],)]}", "single"
    if n == 2:
        gap = _nearest(gaps[0], PAIR_GAPS_MS)
        if gap is None:
            return None, f"a pair {gaps[0]:.2f} ms apart, not a programmed gap"
        if together or alone:
            return f"pp{gap}_{VARIANTS[(step_firing[0],)]}", "pair"
        if tuple(step_firing) in VARIANTS:
            return f"pp{gap}_{VARIANTS[tuple(step_firing)]}", "pair"
        return None, f"a pair firing {'-'.join(step_firing)}"
    if n == BURST_PULSES and (together or alone):
        rate = _nearest(float(np.median(gaps)), BURST_PERIODS_MS)
        if rate is None or not _within(gaps, BURST_PERIODS_MS[rate]):
            return None, f"{n} pulses {np.min(gaps):.2f} to {np.max(gaps):.2f} ms apart, not a programmed burst"
        return f"burst{rate}_{VARIANTS[(step_firing[0],)]}", "burst"
    if n == 2 * BURST_PULSES:
        first, second = step_firing[0], step_firing[1]
        turns = {first, second} == {"A", "B"} and all(f == (first, second)[k % 2] for k, f in enumerate(step_firing))
        rate = _nearest(float(np.median(np.diff(step_times[::2]) * 1000)), BURST_PERIODS_MS)
        #the second voice comes the delay after the first, the first again the period after its last
        if (turns and rate is not None and _within(gaps[0::2], BURST_DELAYS_MS[rate])
                and _within(gaps[1::2], BURST_PERIODS_MS[rate] - BURST_DELAYS_MS[rate])
                and _within(np.diff(step_times[0::2]) * 1000, BURST_PERIODS_MS[rate])
                and _within(np.diff(step_times[1::2]) * 1000, BURST_PERIODS_MS[rate])):
            return f"burst{rate}_{VARIANTS[(first, second)]}", "burst"
        return None, f"{n} pulses that aren't an interleaved burst ({gaps.min():.2f} to {gaps.max():.2f} ms apart)"
    return None, f"{n} pulses, no programmed step has that many"


def expected_count(condition: str) -> int:
    """
    The count the TDT logs on each firing row of a condition (the par file's CountA/CountB): 1 for a single and for a
    pair whose voices take turns (_3, _4: each voice fires once), 2 for a pair of one voice or both together, 10 for a
    burst
    """
    kind, variant = condition.split("_")[0], int(condition.split("_")[1])
    if kind == "single":
        return 1
    if kind.startswith("pp"):
        return 1 if variant in (3, 4) else 2
    return BURST_PULSES


def label_events(times, voices, amplitudes, counts=None):
    """
    Names every event of a crosstalk block with its condition and the label its epochs are cut by, and checks the block
    against the protocol
    Input:
    times: the stim table's "time" column in s, every row (A and B)
    voices: its "voice" column ("A" or "B", bytes or str)
    amplitudes: its "amplitude_ua" column (0 for the voice that doesn't fire)
    counts: its "count" column, or None. Given, every firing row's count is checked against its condition's
        (expected_count)
    Steps:
    1. rows within EVENT_TOL_MS of an event's first row are that event; the voices firing at it are those with a current
       above 0. An event where nothing fires is reported (unnamed), as no step of the protocol has one
    2. a gap over STEP_GAP_MS starts a new step
    3. each step is named from how many events it has, which voices fire in which order, and its gaps, period and delay,
       each within MATCH_TOL_MS of the programmed (_name_step)
    4. the named steps are compared with SEQUENCE, step for step: the same condition in the same place, and each step
       starting STEP_MS of the one before after it (within MATCH_TOL_MS). This is what catches a step cut short, split
       or merged with the next, which can look like another condition on its own
    Returns: a dict
        "times": one time per event in s, in order (the first row's time at that moment)
        "firing": per event, "A", "B", "AB", or "" when nothing fires there
        "conditions": per event, its step's condition ("pp17_3"), or "" for an event outside a named step
        "labels": per event, the label for epoch.condition_windows and pipeline.average_conditions:
            single_<v>; paired_pp<N>v<v>_1 and _2 for the two pulses of a pair (one epoch holds both, to 0.2 ms before
            the next step); burst<hf|lf>_<v>_<k> for the k-th pulse of a burst (its own epoch, to the next pulse);
            "" for an event in an unnamed step
        "steps": Counter {condition: number of named steps}
        "unnamed": [(time in s, why)]: events where nothing fires, and steps that don't fit any condition
        "miscounted": [(time in s, condition, logged count, expected count)]: firing rows whose count doesn't fit
            their condition (empty when counts is None)
        "off_sequence": [(time in s, why)]: the first place the named steps leave SEQUENCE (a different condition, or a
            step of the wrong length), and a block longer than SEQUENCE. Empty for a block that runs SEQUENCE or its
            start
        "complete": True when the block runs the whole of SEQUENCE
    A block fits the protocol when unnamed, miscounted and off_sequence are all empty; run_crosstalk refuses the others
    Raises ValueError if the columns differ in length or a time is missing or infinite
    The labels' second part (pp17v3) holds no underscore, so condition_windows reads paired_pp17v3_1 as a pair's first
    pulse; condition_name turns a label back into the lab's name
    """
    times = np.asarray(times, dtype=float)
    voices = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in voices])
    amplitudes = np.asarray(amplitudes, dtype=float)
    if not (len(times) == len(voices) == len(amplitudes)) or (counts is not None and len(counts) != len(times)):
        raise ValueError(f"{len(times)} times, {len(voices)} voices, {len(amplitudes)} amplitudes"
                         + ("" if counts is None else f" and {len(counts)} counts") + ": one each per row")
    if not np.all(np.isfinite(times)):
        raise ValueError("the stim times have missing or infinite values")
    order, event, event_times, firing = _events(times, voices, amplitudes)
    n = len(event_times)
    conditions, labels = [""] * n, [""] * n
    steps, unnamed, named = Counter(), [], []
    unnamed += [(float(event_times[k]), "no voice fires at this moment") for k in range(n) if not firing[k]]
    #each voice is logged once per moment, and fires at the programmed current
    for k in range(n):
        rows_k = order[event == k]
        logged = [voices[i] for i in rows_k]
        if len(logged) != len(set(logged)):
            unnamed.append((float(event_times[k]), "a voice logged twice at one moment"))
        if any(amplitudes[i] > 0 and amplitudes[i] != AMPLITUDE_UA for i in rows_k):
            unnamed.append((float(event_times[k]), f"a current other than {AMPLITUDE_UA:.0f} uA"))
    step = np.concatenate([[0], np.cumsum(np.diff(event_times) * 1000 > STEP_GAP_MS)]).astype(int) if n else []
    for s in range(int(step[-1]) + 1 if n else 0):
        members = np.flatnonzero(step == s)
        if not all(firing[k] for k in members):
            unnamed.append((float(event_times[members[0]]), "a step with a moment where no voice fires"))
            continue
        condition, kind = _name_step(event_times[members], [firing[k] for k in members])
        if condition is None:
            unnamed.append((float(event_times[members[0]]), kind))
            continue
        steps[condition] += 1
        named.append((float(event_times[members[0]]), condition))
        for position, k in enumerate(members, start=1):
            conditions[k] = condition
            if kind == "single":
                labels[k] = condition
            elif kind == "pair":
                gap, variant = condition[2:].split("_")
                labels[k] = f"paired_pp{gap}v{variant}_{position}"
            else:
                labels[k] = f"{condition}_{position}"
    #the sequence, step for step (only meaningful when every step was named)
    off = []
    if not unnamed:
        if len(named) > len(SEQUENCE):
            off.append((named[len(SEQUENCE)][0], f"{len(named)} steps, more than the sequence's {len(SEQUENCE)}"))
        for k, (t, condition) in enumerate(named[:len(SEQUENCE)]):
            if condition != SEQUENCE[k]:
                off.append((t, f"step {k + 1} is {condition}, the sequence's is {SEQUENCE[k]}"))
                break
            if k + 1 < len(named):
                length = (named[k + 1][0] - t) * 1000
                if abs(length - STEP_MS[condition]) > MATCH_TOL_MS:
                    off.append((t, f"step {k + 1} ({condition}) lasts {length:.3f} ms, the sequence's "
                                   f"{STEP_MS[condition]:.2f}"))
                    break
    miscounted = []
    if counts is not None:
        counts = np.asarray(counts)
        for row, k in zip(order, event):
            if conditions[k] and amplitudes[row] > 0 and counts[row] != expected_count(conditions[k]):
                miscounted.append((float(times[row]), conditions[k], int(counts[row]), expected_count(conditions[k])))
    return {"times": event_times, "firing": firing, "conditions": conditions, "labels": labels, "steps": steps,
            "unnamed": unnamed, "miscounted": miscounted, "off_sequence": off,
            "complete": not unnamed and not off and len(named) == len(SEQUENCE)}


def condition_name(label: str) -> str:
    """
    The lab's name for an epoch label of label_events: paired_pp17v3_1 -> pp17_3; single_1 and bursthf_3_7 stay as
    they are (a burst keeps its pulse number: each pulse is averaged on its own)
    """
    parts = label.split("_")
    if len(parts) == 3 and parts[0] == "paired" and parts[1].startswith("pp") and "v" in parts[1]:
        gap, variant = parts[1][2:].split("v")
        return f"pp{gap}_{variant}"
    return label


def lead_firing(condition: str) -> dict:
    """
    Which lead's voice fires in a condition: {"lead1": True/False, "lead2": True/False}, voice A = lead 1 and B = lead 2
    (read on the 8 blocks, module docstring). single_1 -> lead1 only; pp17_3 -> both (A then B); bursthf_5 -> both
    """
    variant = int(condition.split("_")[1])
    return {"lead1": variant in (1, 3, 4, 5), "lead2": variant in (2, 3, 4, 5)}


#the profile this module runs, and the name of its one segment
PROFILE = "crosstalk"
SEGMENT = "crosstalk"
#the block table's stim contacts for these blocks: 2-3-4 of both leads
STIM_CONTACTS = "DBS1 234; DBS2 234"
#the contacts stimulated, left out of every pair and average on both leads (she keeps [1, 5:8], preprocess.m:427-560)
STIMULATED = tuple(f"lead{lead}_c{k}" for lead in (1, 2) for k in (2, 3, 4))
#the segment runs from 2 ms before the first event to 50 ms after the last, as stage 1's (and hers)
_LEAD_IN_S, _TAIL_S = 0.002, 0.050


def is_crosstalk_block(block_name: str) -> bool:
    """True for a UH stage 1 block the crosstalk profile takes: its name holds "crosstalk" (crosstalk, crosstalk1,
    dbs_crosstalk, dbs_crosstalk_ppBurstAssay ...)"""
    return "crosstalk" in str(block_name).lower()


def block_events(h5_path) -> dict:
    """label_events on a cleaned file's stim table, counts checked. Raises KeyError for a file with no stim table"""
    import h5py
    with h5py.File(h5_path, "r") as f:
        if "stim" not in f:
            raise KeyError(f"{h5_path} has no stim table")
        s = f["stim"]
        return label_events(s["time"][:], s["voice"][:], s["amplitude_ua"][:], s["count"][:])


def table_bads(cases_dir, study_id: str, stage: str, block: str) -> tuple:
    """
    The block's do-not-use channels from the case folder's dnu_channels.csv, matched as clean_dbs matches them when it
    writes channel_dnu (clean_dbs dnu.py): study ID without case, the block or "*" (a session-wide row), the stage or a
    blank one. Used for version 6 files, which have no channel_dnu (check.OLDER_VERSION). Two things it forgives that
    clean_dbs doesn't: spaces around a channel name, and a muscle number with leading zeros (muscle_03 is input 3).
    clean_dbs writes neither (dnu.dnu_rows), so on its own table the two rules flag the same channels
    Returns: (lfp channel names, e.g. {"ecog_a1", "lead1_c3"}; EMG inputs, e.g. {4} for muscle_4; listed: True when
        the block has any row, even one naming no channel)
    Raises errors.NotInCaseTable (E106) when the folder has no dnu_channels.csv
    """
    import pandas as pd
    from pathlib import Path
    from preprocess_dbs import errors
    path = Path(cases_dir) / "dnu_channels.csv"
    if not path.is_file():
        raise errors.NotInCaseTable(f"no dnu_channels.csv in {cases_dir}: a version 6 file has no do-not-use flags, "
                                    "so they come from that table")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = table[(table["study_id"].str.strip().str.lower() == str(study_id).strip().lower())
                 & table["block"].isin([block, "*"])]
    row_stage = rows["stage"].str.replace(" ", "").str.lower()
    rows = rows[(row_stage == str(stage).replace(" ", "").lower()) | (row_stage == "")]
    names = set(rows["channel"].str.strip()) - {""}
    emg = {int(n.split("_")[1]) for n in names if n.startswith("muscle_") and n.split("_")[1].isdigit()}
    return {n for n in names if not n.startswith("muscle_")}, emg, not rows.empty


def _mark_bads(raw, names, kind: str) -> None:
    #adds the table's do-not-use channels that raw holds to raw.info["bads"]; kind "lfp" (names) or "emg" (inputs)
    if kind == "emg":
        names = {ch for ch in raw.ch_names if ch.rsplit("_", 1)[-1].isdigit() and int(ch.rsplit("_", 1)[-1]) in names}
    raw.info["bads"] = sorted(set(raw.info["bads"]) | (set(names) & set(raw.ch_names)))


def crosstalk_front(h5_path, cases_dir, block: dict) -> dict:
    """
    The checks of a crosstalk block that need no signal, shared by check_block and run_crosstalk: a cleaned file, the
    crosstalk profile, the case tables (status match, both leads in, stim contacts "DBS1 234; DBS2 234", a lead model
    with the 1-3-3-1 layout), the streams, the protocol (label_events), and the segment inside the lead stream
    Input: as run_block; block is a dict filled in as the facts are read, so a refusal still reports what was found
    Returns: {"events": label_events' dict, "streams": {name: kind}, "lfp": stream name, "emg": stream name or None,
        "segment": {"name", "t1", "t2", "pulses", "saturated", "gaps"}, "targets": cases.csv's row as a table}
    Raises the coded errors run_crosstalk lists, FileNotFoundError for a missing case table
    """
    import h5py
    from preprocess_dbs import errors
    from preprocess_dbs.check import file_kind, readable, recording_facts, choose_profile, read_motif_runs, KIND_REASONS
    from preprocess_dbs.pipeline import (LEAD_LAYOUTS, _case_rows, _stream_names, block_flags, check_streams,
                                         setting)
    if not readable(h5_path):
        raise errors.NotACleanedFile(f"{h5_path}: {KIND_REASONS[file_kind(h5_path)]}")
    facts = recording_facts(h5_path)
    study_id, block_name, stage = facts["subject"], facts["block"], facts["stage"]
    block.update(study_id=study_id, block=block_name, stage=stage, stim_site=STIM_CONTACTS)
    with h5py.File(h5_path, "r") as f:
        version = int(f.attrs["clean_version"])
    chosen = choose_profile(facts, read_motif_runs(cases_dir))
    if chosen != PROFILE:
        raise errors.WrongProfile(f"the file fits the {chosen!r} profile, and the block was asked to run as {PROFILE!r}")
    if cases_dir is None:
        raise errors.NotInCaseTable("no case-table folder was given, so the block's row can't be read",
                                    next_step="pass the folder holding blocks.csv and cases.csv (or set ERNA_CASES)")
    row, targets = _case_rows(cases_dir, study_id, block_name, stage)
    if row["status"] != "match":
        raise errors.CaseNotSettled(f"{study_id} {block_name}: case-table status {row['status'] or 'blank'!r}")
    if row["leads_in_place"] != "2":
        raise errors.NotInCaseTable(f"{study_id} {block_name}: a crosstalk block needs both leads in, and blocks.csv "
                                    f"says {row['leads_in_place']!r}")
    if row["stim_contacts"].strip() != STIM_CONTACTS:
        raise errors.StimContactsNotHandled(f"{study_id} {block_name}: stim contacts "
                                            f"{row['stim_contacts'] or 'blank'!r}, not {STIM_CONTACTS!r}")
    model = row["lead_model"].strip()
    block["lead_model"] = model
    block.update(target1=targets.iloc[0]["target1"], target2=targets.iloc[0]["target2"])
    wanted = setting(PROFILE, "lead_layout")
    if LEAD_LAYOUTS.get(model) != wanted:
        raise errors.UnknownLeadModel(f"{study_id}'s lead model in cases.csv is {model or 'blank'!r}; the crosstalk "
                                      f"profile's pairs are for {wanted} leads")
    streams = check_streams(h5_path, PROFILE)
    lfp = [n for n, k in streams.items() if k == "lfp"]
    if len(lfp) != 1:
        raise errors.UnusableStream(f"{block_name} has {len(lfp)} lfp streams ({lfp}); the crosstalk path reads one "
                                    "stream holding both leads")
    emg = [n for n, k in streams.items() if k == "emg"]
    #the protocol: every step named, every firing row's count fitting its condition
    try:
        events = block_events(h5_path)
    except (KeyError, ValueError) as error: #no stim table, a missing column, a missing time
        raise errors.NotCrosstalkProtocol(f"{block_name}: its stim table can't be read as the protocol's ({error})")
    if len(events["times"]) == 0:
        raise errors.NotCrosstalkProtocol(f"{block_name}: its stim table has no pulse")
    if events["unnamed"] or events["miscounted"] or events["off_sequence"]:
        why = Counter(w for _, w in events["unnamed"])
        raise errors.NotCrosstalkProtocol(
            f"{block_name}: {len(events['unnamed'])} step(s) or moment(s) don't fit the uh3_crosstalk_noSwitch protocol"
            + (f" ({'; '.join(f'{n} x {w}' for w, n in why.most_common(3))})" if why else "")
            + f"; {len(events['miscounted'])} firing row(s) have a count that doesn't fit their condition"
            + (f"; {events['off_sequence'][0][1]}" if events["off_sequence"] else ""))
    times = events["times"]
    t1, t2 = float(times[0]) - _LEAD_IN_S, float(times[-1]) + _TAIL_S
    with h5py.File(h5_path, "r") as f:
        g = f["streams"][lfp[0]]
        standard, _ = _stream_names(g, lfp[0])
        start, fs, n = float(g.attrs.get("start_time", 0.0)), float(g.attrs["fs"]), g["data"].shape[1]
    missing = [f"lead{lead}_c{k}" for lead in (1, 2) for k in range(1, 9) if f"lead{lead}_c{k}" not in standard]
    if missing:
        raise errors.UnusableStream(f"stream {lfp[0]} lacks lead contacts {missing}")
    if t1 < start or t2 > start + n / fs:
        raise errors.BlockNotLaidOut(f"the crosstalk window {t1:.3f}-{t2:.3f} s runs outside stream {lfp[0]} "
                                     f"({start:.3f}-{start + n / fs:.3f} s)")
    flags = block_flags(h5_path, streams)
    saturated = [hit for hit in flags["saturation"] if hit["start"] < t2 and hit["end"] > t1]
    gaps = [t for t in flags["gaps"] if t1 < t < t2]
    if saturated:
        errors.warn(errors.SaturatedChannels, f"{len(saturated)} flat stretch(es) flagged as saturated on "
                    f"{sorted({hit['channel'] for hit in saturated})}")
    if gaps:
        errors.warn(errors.RecordingGap, "the recording restarted after missing data at "
                    f"{', '.join(f'{t:.3f}' for t in gaps)} s, inside the segment")
    segment = {"name": SEGMENT, "t1": t1, "t2": t2, "pulses": np.arange(len(times)), "saturated": saturated,
               "gaps": gaps}
    #a version 6 file has no do-not-use flags: the block's rows of dnu_channels.csv give them (a version 7 file's own
    #flags came from the same table)
    bads = table_bads(cases_dir, study_id, stage, block_name) if version != 7 else None
    if bads is not None and not bads[2]:
        errors.warn(errors.NoDoNotUseList, f"{study_id} {block_name} isn't in dnu_channels.csv, so its bad channels "
                    "aren't known")
    return {"events": events, "streams": streams, "lfp": lfp[0], "emg": emg[0] if emg else None, "segment": segment,
            "targets": targets, "clean_version": version, "bads": bads}


def blank_short(times, labels, profile: str = PROFILE) -> tuple:
    """
    Leaves out the labels whose epochs can't hold the average's baseline window: stage 1's average subtracts the mean
    of samples 4 to 6 ms from the epoch start (2 to 4 ms after the event), so an epoch that ends sooner would be
    baselined on a shorter slice without a word (epoch.average_condition). In this protocol those are the pulses of an
    interleaved hf burst before its last (3.75 ms to the other voice's pulse)
    Returns: (labels with those set to "", sorted list of the labels left out)
    """
    from preprocess_dbs.epoch import condition_windows
    from preprocess_dbs.pipeline import setting
    windows = condition_windows(times, labels)
    need = (setting(profile, "average_baseline_ms")[1] + setting(profile, "t0_ms")) / 1000
    short = sorted(label for label, end in windows.items() if end < need)
    return [("" if label in short else label) for label in labels], short


def one_mark_per_event(raw, n_events: int, event: str = "stim"):
    """
    to_mne marks every stim row; at a moment where both voices are logged that is two marks. This keeps the first mark
    of each moment (marks within EVENT_TOL_MS of the one kept before), so the marks are label_events' events
    Returns raw, changed in place. Raises errors.PulseLabelMismatch (E201) if the count left isn't n_events
    """
    import mne
    from preprocess_dbs import errors
    ann = raw.annotations
    is_mark = np.asarray(ann.description) == event
    onsets = np.asarray(ann.onset)[is_mark]
    keep = np.ones(len(onsets), dtype=bool)
    last = -np.inf
    for i, t in enumerate(onsets): #onsets are in time order (MNE sorts annotations)
        if (t - last) * 1000 <= EVENT_TOL_MS:
            keep[i] = False
        else:
            last = t
    if keep.sum() != n_events:
        raise errors.PulseLabelMismatch(f"{keep.sum()} stim moments in the signal, {n_events} events in the labels")
    drop = np.flatnonzero(is_mark)[~keep]
    raw.set_annotations(mne.Annotations(onset=np.delete(ann.onset, drop), duration=np.delete(ann.duration, drop),
                                        description=np.delete(ann.description, drop), orig_time=ann.orig_time,
                                        ch_names=[c for i, c in enumerate(ann.ch_names) if i not in set(drop)]))
    return raw


def _base(label: str) -> tuple:
    #(the lab condition, the burst pulse's number or None) of an epoch label: bursthf_3_7 -> ("bursthf_3", 7)
    name = condition_name(label)
    parts = name.split("_")
    if parts[0].startswith("burst"):
        return f"{parts[0]}_{parts[1]}", int(parts[2])
    return name, None


def trim_reference(label: str) -> str:
    """
    The single pulse whose artifact peaks trim an epoch label's average: the single of the voice firing at the epoch's
    start. single_v itself; a pair's or burst's _1 and _3 -> single_1 (A first), _2 and _4 -> single_2, _5 -> single_5;
    in an interleaved burst (_3, _4) the even pulses are the other voice's
    """
    base, pulse = _base(label)
    variant = int(base.split("_")[1])
    if base.startswith("single"):
        return base
    first = {1: "A", 2: "B", 3: "A", 4: "B", 5: "AB"}[variant]
    if pulse is not None and variant in (3, 4) and pulse % 2 == 0:
        first = "B" if first == "A" else "A"
    return {"A": "single_1", "B": "single_2", "AB": "single_5"}[first]


def detrend_name(label: str) -> str:
    """
    The name postprocess.choose_detrend is given for a label: "burst_1" (its short-epoch rule, as stage 1's burst_1..9)
    for a burst pulse before the last of its step, otherwise the label itself (the full rule)
    """
    base, pulse = _base(label)
    if pulse is None:
        return label
    last = 2 * BURST_PULSES if int(base.split("_")[1]) in (3, 4) else BURST_PULSES
    return "burst_1" if pulse < last else label


def clean_crosstalk(averages: dict, fs: float, crop_ms=None) -> dict:
    """
    The not-de-artifacted post-processing of one output's crosstalk averages, one condition at a time: trimmed on the
    artifact peaks of its trim_reference single (per channel, measured as stage 1 measures them, deartifact's
    _measure_shift), cropped, demeaned, detrended (DBS; detrend_name), smoothed and baselined
    (pipeline._finish_condition). Each lead (and ECoG strip) is trimmed and cropped on its own, as her postprocess.m
    :424-465 and stage 1: a lead that ends earlier than the other carries a NaN tail. Pairs keep both pulses: no
    single is subtracted, as her crosstalk postprocess
    Input: averages: {lab condition: Evoked} of one output, starting 2 ms before the event; fs: Hz; crop_ms as stage 1
    Returns clean_conditions' dict, with "deartifacted": None. A condition whose single is missing, or that is too
        short to trim and crop, is left out with errors.ConditionLeftOut (W502)
    """
    import mne
    from preprocess_dbs import errors
    from preprocess_dbs.deartifact import _measure_shift
    from preprocess_dbs.pipeline import _finish_condition, _left_out_rows, _location
    branch = "not_deartifacted"
    out = {"deartifacted": None, branch: {}, "peaks": {branch: {}}, "detrend": {branch: {}}, "left_out": {branch: {}},
           "status": {"deartifacted": "no template in the crosstalk profile (her deartifact.m isn't set up for it)"}}
    if not averages:
        out["status"][branch] = "no condition to post-process"
        return out
    first = next(iter(averages.values()))
    picks = mne.pick_types(first.info, dbs=True, ecog=True, exclude=[])
    names = [first.ch_names[i] for i in picks]
    types = first.get_channel_types(picks=picks)
    info = mne.pick_info(first.info, picks)
    kept_averages = {c: e.copy().pick(names) for c, e in averages.items()}
    left_out = _left_out_rows(kept_averages, names)
    keep = [i for i, name in enumerate(names) if name not in left_out]
    if left_out:
        errors.warn(errors.ChannelsLeftOut, "; ".join(f"{n}: {why}" for n, why in left_out.items()))
    if not keep:
        out["status"][branch] = "no usable channel"
        out["left_out"][branch] = {c: dict(left_out) for c in averages}
        return out
    #each single's own peaks, once
    singles = {}
    for single in ("single_1", "single_2", "single_5"):
        if single in kept_averages:
            data = kept_averages[single].data[keep]
            singles[single] = np.array([_measure_shift(row, row, fs)[1] for row in data])
    skipped = []
    for condition, evoked in kept_averages.items():
        reference = trim_reference(condition)
        if reference not in singles:
            skipped.append(f"{condition} (no {reference} average to trim on)")
            continue
        trim = singles[reference]
        try:
            finished, choices, reasons = _finish_condition(evoked.data[keep], trim, fs, detrend_name(condition),
                                                           [types[i] for i in keep], False, crop_ms,
                                                           groups=[_location(names[i]) for i in keep])
        except ValueError as error:
            skipped.append(f"{condition} ({error})")
            continue
        full = np.full((len(names), finished.shape[1]), np.nan)
        full[keep] = finished
        peaks = np.full(len(names), np.nan)
        peaks[keep] = trim
        full_choices = [None] * len(names)
        why = dict(left_out)
        for k, i in enumerate(keep):
            full_choices[i] = choices[k]
            if k in reasons:
                why[names[i]] = reasons[k]
                peaks[i] = np.nan
        if len(why) > len(left_out): #e.g. one lead too short to trim, left out alone (as stage 1 warns)
            errors.warn(errors.ChannelsLeftOut, f"{branch} {condition}: " +
                        "; ".join(f"{name}: {r}" for name, r in why.items() if name not in left_out))
        out[branch][condition] = mne.EvokedArray(full, info, tmin=-round(0.002 * fs) / fs, nave=evoked.nave,
                                                 comment=condition)
        out["peaks"][branch][condition] = peaks
        out["detrend"][branch][condition] = full_choices
        out["left_out"][branch][condition] = why
    if skipped:
        errors.warn(errors.ConditionLeftOut, f"{branch}: " + "; ".join(skipped))
    out["status"][branch] = ("ok" if any(np.isfinite(e.data).any() for e in out[branch].values())
                             else "no condition could be post-processed")
    return out


def run_crosstalk(h5_path, cases_dir, crop_ms=None) -> dict:
    """
    One crosstalk block from its cleaned file to ERNA measures, in memory: run_block's result for profile "crosstalk"
    (run_block calls this)
    Steps: crosstalk_front's checks; the lead stream and EMG over one segment (first event - 2 ms to last + 50 ms),
    one stim mark per event; contacts 2, 3 and 4 of both leads marked bad (stimulated); pipeline.preprocess_segment
    (her pairs and averages without them, linear detrend); pipeline.average_conditions on label_events' labels, less
    the ones too short for the average's baseline (blank_short) (stage 1's epochs and averaging), renamed to the lab's names (condition_name); clean_crosstalk on each output; the
    ERNA measures on every DBS bipolar pair of her 7 that survives (6_5, 7_6, 5_7, 8_567 per lead)
    Returns run_block's dict. "block" holds study_id, block, stage, stim_site ("DBS1 234; DBS2 234"), lead_model,
    target1, target2; "segments" one segment "crosstalk" with "counts", "saturated", "cleaned" and "pulses" (events,
    steps per condition); "measures" one row per (condition, ERNA pair): study_id, block, branch, condition, channel,
    lead, target, lead_fires (True when that lead's voice fires anywhere in the condition, crosstalk.lead_firing: in
    bursthf_3_20 both leads' voices fire, though the pulse it is cut at is B's), then
    erna_measures' columns. Volts
    Refused (status "refused", with the code): not a cleaned file (E112), another profile fits (E105) or none (E111),
    not in the case tables or not both leads (E106), status not match (E107), other stim contacts (E108), the window
    outside the stream (E110), unusable streams (E113), unknown lead model (E115), a broken flag table (E116), a table
    that doesn't fit the protocol (E119), stim marks that don't match the events (E201), a lead with no usable pair
    (E302)
    """
    import json
    import warnings
    from pathlib import Path
    import pandas as pd
    from analyze_dbs import erna
    from preprocess_dbs import errors
    from preprocess_dbs.pipeline import PROFILES, _without_nan_tail, average_conditions, preprocess_segment, setting
    from preprocess_dbs.to_mne import to_mne
    out = {"status": "refused", "code": None, "reason": "", "block": {}, "segments": {}, "measures": pd.DataFrame(),
           "run": {"profile": PROFILE, "crop_ms": crop_ms, "input_file": Path(h5_path).name,
                   "settings": json.dumps(PROFILES[PROFILE], default=str, sort_keys=True), "input_clean_version": None}}
    try:
        front = crosstalk_front(h5_path, cases_dir, out["block"])
        out["run"]["input_clean_version"] = front["clean_version"]
        events, segment, bads = front["events"], front["segment"], front["bads"]
        n = len(events["times"])
        with warnings.catch_warnings():
            #a version 6 file: to_mne's "no do-not-use flags" warning is answered by the table (table_bads)
            if bads is not None:
                warnings.filterwarnings("ignore", message=".*no do-not-use flags.*")
            raw = one_mark_per_event(to_mne(h5_path, front["lfp"], segment["t1"], segment["t2"],
                                            confirmed_only=False), n)
            if bads is not None:
                _mark_bads(raw, bads[0], "lfp")
            raw.info["bads"] = sorted(set(raw.info["bads"]) | set(STIMULATED))
            emg = None
            if front["emg"]:
                try:
                    emg = one_mark_per_event(to_mne(h5_path, front["emg"], segment["t1"], segment["t2"],
                                                    confirmed_only=False), n)
                    if bads is not None:
                        _mark_bads(emg, bads[1], "emg")
                except (ValueError, errors.PulseLabelMismatch) as error: #EMG isn't measured: it mustn't stop the DBS
                    emg = None
                    errors.warn(errors.NoUsableEmg, str(error))
        outputs = preprocess_segment(raw, None, ["lead1", "lead2"], emg=emg)
        labels, short = blank_short(events["times"], events["labels"])
        if short:
            errors.warn(errors.ConditionLeftOut, f"{len(short)} burst pulse(s) whose epoch ends before the average's "
                        f"baseline window, not averaged: {', '.join(short[:3])}{' ...' if len(short) > 3 else ''}")
        averaged = average_conditions(outputs, segment, events["times"], labels, out["block"]["study_id"], PROFILE)
        averages = {output: {condition_name(c): e for c, e in by.items()} for output, by in averaged["averages"].items()}
        counts = {output: {condition_name(c): v for c, v in by.items()} for output, by in averaged["counts"].items()}
        fs = raw.info["sfreq"]
        cleaned = {output: clean_crosstalk(averages[output], fs, crop_ms)
                   for output in ("dbs_bipolar", "dbs_commonavg", "ecog_bipolar", "ecog_commonavg")
                   if output in averages}
        out["segments"][SEGMENT] = {
            "counts": counts, "saturated": {condition_name(c): v for c, v in averaged["saturated"].items()},
            "cleaned": cleaned, "pulses": {"events": n, "steps": dict(events["steps"])}}
        if "dbs_bipolar" not in cleaned or cleaned["dbs_bipolar"]["status"]["not_deartifacted"] != "ok":
            out.update(status="partial", reason="no DBS bipolar condition could be post-processed")
            return out
        targets = front["targets"].iloc[0]
        wanted = {f"lead{lead}_c{a}-lead{lead}_c{b}" for lead in (1, 2) for a, b in erna.ERNA_PAIRS}
        rows = []
        for condition, evoked in cleaned["dbs_bipolar"]["not_deartifacted"].items():
            fires = lead_firing(condition)
            for channel, signal in zip(evoked.ch_names, evoked.data):
                if channel not in wanted or not np.isfinite(signal).any(): #a pair left out is a NaN row
                    continue
                lead = channel.split("_")[0]
                signal, times_ms = _without_nan_tail(signal, evoked.times * 1000) #a lead that ends earlier
                m = erna.erna_measures(signal, times_ms, fs, max_peaks=setting(PROFILE, "max_peaks"))
                rows.append({"study_id": out["block"]["study_id"], "block": out["block"]["block"],
                             "branch": "not_deartifacted", "condition": condition, "channel": channel, "lead": lead,
                             "target": str(targets["target1" if lead == "lead1" else "target2"]).lower(),
                             "lead_fires": fires[lead], "nave": evoked.nave, **m})
        table = pd.DataFrame(rows)
        problems = [] if events["complete"] else [f"the block stops after {sum(events['steps'].values())} of the "
                                                  f"sequence's {len(SEQUENCE)} steps"]
        if table.empty:
            problems.append("no ERNA pair survived")
        out.update(status="partial" if problems else "done", reason="; ".join(problems), measures=table)
    except errors.ErnaError as error:
        out["code"], out["reason"], out["segments"] = error.code, str(error), {}
    return out
