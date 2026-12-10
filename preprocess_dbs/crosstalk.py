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
3 mA on the voice that fires, 0 on the other. Every step ends 50 ms after its last pulse (bursts 500 ms).

How the TDT logs it (read on the 8 blocks below): one stim row per voice per pulse. A step where one voice fires alone
(_1, _2) also logs the other voice's rows at the same times with 0 uA; a step where the voices take turns (_3, _4) logs
only the voice that fires. So the voices that fire at a moment are the rows there with a current above 0.

Read on real data (2026-12-09): uh3008, uh3009, uh3012, uh3013, uh3015, uh3017, uh3021 and uh3024 ("crosstalk") each
give 945 steps, the 63 conditions x 15, nothing unnamed. Their artifacts are larger on lead 1 for every A-only event and
on lead 2 for every B-only event (the 75 per voice that aren't are the _3/_4 pairs under 4 ms, where the other voice's
pulse falls in the same 4 ms), so A = lead 1 and B = lead 2 in all 8.
Not covered, and refused by label_events (unnamed steps):
    - uh3001 crosstalk1 and crosstalk2: the TDT logged one A row and one B row at every event, both often at 3 mA, and
      no row for the second pulse of a same-voice pair. Which voice fired can't be read from the table (the artifacts
      show the same protocol order: A pair, B pair, A then B, B then A, both). Needs its own rule from the sequence
      order or the artifacts, and its doubled periods
    - uh3004 dbs_crosstalk, uh3005 dbs_crosstalk_ppBurstAssay and _v2: another protocol (pair gaps up to 50 ms, probes
      after bursts), whose parameter file isn't in the lab's folder
Sarah's own crosstalk code (current preprocess.m:427-560, parse.m:333 and 503+) reads the events from her cheat sheet,
aligned to the first pulse, epochs the singles and pairs, and doesn't epoch the bursts of this protocol; deartifact.m
says "not set up for crosstalk". So she has no finished method here: every choice below is provisional and listed in
notes_for_walker.md.
"""
from collections import Counter

import numpy as np

#ppN: the gap between the pair's two pulses in ms, as programmed (uh3_crosstalk_noSwitch.par.csv, column PeriodA). The
#par file also has pp24 (23.07) and pp25 (80.76), which the sequence never runs; they are left out, as a pp25 pair would
#be split by the step rule (STEP_GAP_MS)
PAIR_GAPS_MS = {1: 0.25, 5: 0.96, 10: 1.92, 14: 2.88, 16: 3.85, 17: 4.81, 18: 5.77, 19: 6.73, 20: 7.69, 23: 15.38}
#the two burst rates: the period between one voice's pulses, in ms (par.csv, bursthf_* and burstlf_*)
BURST_PERIODS_MS = {"hf": 7.69, "lf": 23.07}
BURST_PULSES = 10 #pulses per voice in a burst (CountA, CountB)
#the suffix of a condition's name from which voices fire in which order
VARIANTS = {("A",): 1, ("B",): 2, ("A", "B"): 3, ("B", "A"): 4, ("AB",): 5}
#rows closer than this are one event (the A and B rows of a moment are logged at the same time, 0 ms apart)
EVENT_TOL_MS = 0.05
#a gap longer than this starts a new step: the longest inside a step is 23.07 ms (burstlf), the shortest between two
#steps 50 ms (each step ends 50 ms after its last pulse); 49.97 to 23.06 ms measured on the 8 blocks
STEP_GAP_MS = 30.0
#a measured gap or period is matched to the programmed one within this: measured gaps sit within 0.03 ms of theirs
#(0.94 for 0.96, 15.36 for 15.38), and the closest two programmed values are 0.71 ms apart
MATCH_TOL_MS = 0.1
#the 63 conditions of the sequence, in its order of kinds
CONDITIONS = ([f"single_{v}" for v in (1, 2, 5)] +
              [f"pp{n}_{v}" for n in PAIR_GAPS_MS for v in range(1, 6)] +
              [f"burst{rate}_{v}" for rate in BURST_PERIODS_MS for v in range(1, 6)])


def _nearest(value_ms, table):
    #the key of table whose value is within MATCH_TOL_MS of value_ms, or None
    key, best = min(table.items(), key=lambda item: abs(item[1] - value_ms))
    return key if abs(best - value_ms) <= MATCH_TOL_MS else None


def _events(times, voices, amplitudes):
    """
    Merges the stim rows into events: rows within EVENT_TOL_MS of the one before are one moment
    Returns: (order, event, event_times, firing)
        order: the rows in time order (a stable sort, so rows at one moment keep their table order)
        event: for each row in that order, its event number from 0
        event_times: each event's time in s, its first row's
        firing: each event's voices with a current above 0, as one string in letter order ("A", "B", "AB" or "")
    """
    order = np.argsort(times, kind="stable")
    t = times[order]
    event = np.concatenate([[0], np.cumsum(np.diff(t) * 1000 > EVENT_TOL_MS)]).astype(int)
    n = int(event[-1]) + 1 if len(t) else 0
    event_times = np.array([t[event == k][0] for k in range(n)])
    firing = ["".join(sorted({voices[i] for i in order[event == k] if amplitudes[i] > 0})) for k in range(n)]
    return order, event, event_times, firing


def _name_step(step_times, step_firing):
    """
    The condition of one step from the moments in it that fire
    Input: the times (s) and firing voices of the step's events that fire, in time order
    Returns: (condition, kind) with kind "single", "pair" or "burst"; or (None, why) when it doesn't fit the protocol
    """
    n = len(step_times)
    gaps = np.diff(step_times) * 1000
    together = set(step_firing) == {"AB"}
    alone = len(set(step_firing)) == 1 and step_firing[0] in ("A", "B")
    if n == 1 and step_firing[0] in ("A", "B", "AB"):
        return f"single_{VARIANTS[(step_firing[0],)]}", "single"
    if n == 2:
        gap = _nearest(gaps[0], PAIR_GAPS_MS)
        if gap is None:
            return None, f"a pair {gaps[0]:.2f} ms apart, not a programmed gap"
        if together or alone:
            return f"pp{gap}_{VARIANTS[(step_firing[0],)]}", "pair"
        if tuple(step_firing) in VARIANTS:
            return f"pp{gap}_{VARIANTS[tuple(step_firing)]}", "pair"
        return None, f"a pair firing {step_firing}"
    if n == BURST_PULSES and (together or alone):
        rate = _nearest(float(np.median(gaps)), BURST_PERIODS_MS)
        if rate is None or np.ptp(gaps) > 2 * MATCH_TOL_MS:
            return None, f"{n} pulses {np.median(gaps):.2f} ms apart, not a programmed burst"
        return f"burst{rate}_{VARIANTS[(step_firing[0],)]}", "burst"
    if n == 2 * BURST_PULSES:
        first, second = step_firing[0], step_firing[1]
        turns = {first, second} == {"A", "B"} and all(f == (first, second)[k % 2] for k, f in enumerate(step_firing))
        if turns:
            #each voice's own pulses: every other event
            own = np.diff(step_times[::2]) * 1000
            rate = _nearest(float(np.median(own)), BURST_PERIODS_MS)
            if rate is not None and np.ptp(own) <= 2 * MATCH_TOL_MS:
                return f"burst{rate}_{VARIANTS[(first, second)]}", "burst"
        return None, f"{n} pulses firing {''.join(f[0] for f in step_firing[:4])}..., not an interleaved burst"
    return None, f"{n} firing moments ({''.join(f[0] if f else '-' for f in step_firing[:6])}...)"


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
    Names every event of a crosstalk block with its condition and the label its epochs are cut by
    Input:
    times: the stim table's "time" column in s, every row (A and B)
    voices: its "voice" column ("A" or "B", bytes or str)
    amplitudes: its "amplitude_ua" column (0 for the voice that doesn't fire)
    counts: its "count" column, or None. Given, every firing row's count is checked against its condition's
        (expected_count): the check that catches a table whose currents don't say which voice fired (uh3001)
    Steps:
    1. rows within EVENT_TOL_MS are one event; the voices firing at it are those with a current above 0
    2. a gap over STEP_GAP_MS starts a new step of the sequence
    3. each step is named from how many of its events fire, in which voices and how far apart (_name_step)
    Returns: a dict
        "times": one time per event in s, in order (the first row's time at that moment)
        "firing": per event, "A", "B", "AB", or "" when nothing fires there
        "conditions": per event, its step's condition ("pp17_3"), or "" for an event outside a named step
        "labels": per event, the label for epoch.condition_windows and pipeline.average_conditions:
            single_<v>; paired_pp<N>v<v>_1 and _2 for the two pulses of a pair (one epoch holds both, to 0.2 ms before
            the next step); burst<hf|lf>_<v>_<k> for the k-th pulse of a burst (its own epoch, to the next pulse);
            "" for an event that doesn't fire or sits in an unnamed step (left out, as stage 1 leaves out its blanks)
        "steps": Counter {condition: number of steps}
        "unnamed": [(step's first time in s, why)] for the steps that don't fit the protocol
        "miscounted": [(time in s, condition, logged count, expected count)] for firing rows whose count doesn't fit
            their condition (empty when counts is None)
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
    steps, unnamed = Counter(), []
    step = np.concatenate([[0], np.cumsum(np.diff(event_times) * 1000 > STEP_GAP_MS)]).astype(int) if n else []
    for s in range(int(step[-1]) + 1 if n else 0):
        members = np.flatnonzero(step == s)
        fire = [k for k in members if firing[k]]
        if not fire: #a step where nothing fires: no condition, nothing to average
            unnamed.append((float(event_times[members[0]]), "no voice fires"))
            continue
        condition, kind = _name_step(event_times[fire], [firing[k] for k in fire])
        if condition is None:
            unnamed.append((float(event_times[members[0]]), kind))
            continue
        steps[condition] += 1
        for position, k in enumerate(fire, start=1):
            conditions[k] = condition
            if kind == "single":
                labels[k] = condition
            elif kind == "pair":
                gap, variant = condition[2:].split("_")
                labels[k] = f"paired_pp{gap}v{variant}_{position}"
            else:
                labels[k] = f"{condition}_{position}"
    miscounted = []
    if counts is not None:
        counts = np.asarray(counts)
        for row, k in zip(order, event):
            if conditions[k] and amplitudes[row] > 0 and counts[row] != expected_count(conditions[k]):
                miscounted.append((float(times[row]), conditions[k], int(counts[row]), expected_count(conditions[k])))
    return {"times": event_times, "firing": firing, "conditions": conditions, "labels": labels, "steps": steps,
            "unnamed": unnamed, "miscounted": miscounted}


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
