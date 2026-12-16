import warnings # python's built-in way to print a warning without stopping the program
import numpy as np # numpy = arrays and math on whole arrays at once; "np" is the usual short name
import scipy.signal # scipy.signal = signal processing tools (filters, detrend, resample)
from preprocess_dbs import errors


#"gap_s = 3.0" is a default argument: if the caller doesn't pass gap_s, it is 3.0
#why a pause: the operator moves the stim cable to the next contact by hand between runs, which stops the pulses for a
#few seconds; 3 s is the lab's cutoff for calling a pause a move (diff(PeA_.onset) > 3, preprocess.m:248)
def split_by_stim_contact(times, gap_s = 3.0, contacts = (2, 3, 4)):
    """
    Input:
    times: pulse onsets in s from the start of the recording (from stim_times)
    gap_s: a pause longer than this means the operator moved the stim cable to a new contact
    contacts: the stim contacts in the order they were stimulated, from the block table's stim_contacts (2-3-4 for
        most blocks; a retake that redid only some contacts lists those, e.g. (4,), (3, 4) or (1, 2, 3, 4))
    Returns:
    {"stim2": (t1, t2, idx), "stim3": ..., "stim4": ...}, one entry per contact, named f"stim{contact}" in the
        contacts' order. stimN = the contact the cable was on; t1, t2 = the segment's data window in s; idx = that
        contact's pulse rows
    Raises ValueError when the block's pauses don't give one run per listed contact, a run has fewer than 2 pulses,
        or contacts isn't a list of distinct contact numbers 1 to 8
    Difference from Sarah's code: hers always calls the runs stim2, stim3 and stim4, and treats a block with other
    contacts by hand by its folder position (preprocess.m:255-357: "Only stim4", "Only stim 3 & 4" ...). Here the block
    table's contacts name the runs, and their count must match the pauses. A retake listed 1-2-3-4 (four runs) would
    come out of hers as stim2 = contact 1, stim3 = contact 2, stim4 = contacts 3 and 4 together
    """
    contacts = tuple(int(c) for c in contacts)
    if not contacts or len(set(contacts)) != len(contacts) or not all(1 <= c <= 8 for c in contacts):
        raise ValueError(f"contacts {contacts} must be distinct contact numbers 1 to 8, at least one")
    #np.asarray turns a list (or anything list-like) into a numpy array, so the array math below works
    times = np.asarray(times)
    if len(times) < 2:
        raise ValueError(f"{len(times)} pulse(s): too few to split by stim contact")
    #np.diff gives each value minus the one before it: [1, 3, 10] -> [2, 7]. One shorter than times;
    #gaps[i] = times[i+1] - times[i]
    gaps = np.diff(times) # the pause after each pulse
    #gaps > gap_s is a True/False array; np.flatnonzero returns the positions (indices) where it is True
    moves = np.flatnonzero(gaps > gap_s) # pulses followed by a cable move based on gap_s
    #indexing an array with a True/False array keeps only the entries where it is True
    moves = moves[moves > 0] # ignore a pause right after the first pulse (the lab's idx(idx > 1); numpy counts from 0)
    #n contacts means n - 1 moves between them (3 contacts: 2 moves); with fewer we can't split
    expected = len(contacts) - 1
    order = " to ".join(f"stim{c}" for c in contacts)
    if len(moves) < expected:
        #raise stops the function with an error. f"..." is an f-string: {expression} inside it is replaced by its value
        #two strings side by side ("..." "...") are joined into one
        raise ValueError(f"found {len(moves)} cable moves (pauses > {gap_s} s), expected {expected} ({order}); "
                         "can't tell which pulses belong to which contact")
    #more than expected: the lab uses the first 2 and calls everything after the second stim4 (preprocess.m:361). An
    #extra pause means a pause inside a run, or another contact, and either way the later runs would get the wrong
    #contact. Deliberate difference: refuse, so the block waits for an override instead of being measured under a
    #wrong label
    if len(moves) > expected:
        raise ValueError(f"found {len(moves)} cable moves (pauses > {gap_s} s, after pulses "
                         f"{', '.join(str(int(m)) for m in moves)}), expected {expected} ({order}); the lab would call "
                         "everything after the second stim4 (preprocess.m:361), which mislabels the later runs if a "
                         "pause fell inside one")
    #np.arange(n) = 0, 1, ..., n-1
    rows = np.arange(len(times)) # pulse numbers 0, 1, 2 ...
    #the lab keeps a lone first pulse in stim2 (start_pts(1) = first pulse, preprocess.m:361); we drop it, because
    #a pulse seconds away from the rest isn't part of the stim2 run (a test pulse or TDT's t=0 pulse?)
    #"a if cond else b" is a one-line if: start is 1 when the first gap is long, otherwise 0
    start = 1 if gaps[0] > gap_s else 0
    #{key: value, ...} is a dict (a lookup table from names to values). rows[a:b] is a slice: entries a up to b-1 (the end is
    #excluded), so +1 makes the pulse before each move the last one in its run. rows[b:] = from b to the end
    #run k runs from just after move k-1 (or from start) to the pulse before move k (or to the last pulse)
    bounds = [start] + [int(m) + 1 for m in moves] + [len(times)]
    groups = {f"stim{c}": rows[bounds[k]:bounds[k + 1]] for k, c in enumerate(contacts)}
    #each contact gets the same protocol, so the runs should be about the same size. A much smaller run usually means
    #a cable move was missed (under gap_s) and another long pause was taken for it
    #a dict comprehension: builds a dict in one line, one entry per (name, idx) in groups. .items() gives (key, value) pairs
    sizes = {name: len(idx) for name, idx in groups.items()}
    #.values() = just the dict's values (here the 3 run sizes)
    if len(sizes) > 1 and min(sizes.values()) < 0.5 * max(sizes.values()):
        warnings.warn(f"runs are uneven ({sizes} pulses); a cable move may have been missed or a pause inside a run "
                      f"taken for one, check the split")
    #a run of one pulse isn't a stim contact's run (each has hundreds): two pulses with a long pause between, say
    if min(sizes.values()) < 2:
        raise ValueError(f"runs of {sizes} pulses: a run of fewer than 2 pulses isn't a stim contact's run")
    out = {} # an empty dict, filled in the loop
    #"for name, idx in ..." unpacks each (key, value) pair into two variables
    for name, idx in groups.items():
        #idx[0] = first entry, idx[-1] = last entry (negative indices count from the end)
        #2 ms before the first pulse leaves a little pre-stim baseline; 50 ms after the last lets its response finish
        t1 = times[idx[0]] - 0.002 # from sarah: first pulse - 2ms
        t2 = times[idx[-1]] + 0.050 # last pulse + 50 ms
        out[name] = (t1, t2, idx) # (a, b, c) is a tuple: a fixed group of values stored together
    return out


def split_by_store(times, store, contacts=None):
    """
    Splits a block's pulses by the stim contact the recording logged with each pulse: the switching headstage of
    uh3002 and uh3003 logs it in the ChnA store, one value per pulse, and switches contacts without a cable pause
    Input:
    times: pulse onsets in s (from stim_times), in table order
    store: the contact logged with each pulse, the same length and order as times (2, 2, ..., 3, ..., 4, ...)
    contacts: the contacts the block table lists, in order, or None when it lists none. When given, the store's runs
        must be those contacts in that order
    Returns: as split_by_stim_contact, {"stim2": (t1, t2, idx), ...}: one entry per run of one logged contact, named
        f"stim{contact}" in the order stimulated. t1 = first pulse - 2 ms, t2 = last pulse + 50 ms (her windows), but
        never at or past the next run's first pulse (0.1 ms before it)
    Raises ValueError when the store and times differ in length, a logged value isn't a contact number 1 to 8, a
        contact comes back after another (two runs of it), a run has fewer than 2 pulses, two runs are 2 ms apart
        or less, or the runs aren't the listed contacts
    Same as Sarah's code for her switching-headstage blocks (preprocess.m:246-251: find(diff(ChnA.data)==1), then her
    usual windows), except: hers names the runs stim2, stim3, stim4 by position and splits only where the value goes
    up by one; here each run is named by its own logged contact, and a contact logged in two runs is refused
    """
    times = np.asarray(times, dtype=float)
    store = np.asarray(store)
    if len(store) != len(times):
        raise ValueError(f"{len(store)} logged contacts for {len(times)} pulses: the store doesn't line up with the "
                         "pulse table")
    if len(times) < 2:
        raise ValueError(f"{len(times)} pulse(s): too few to split by stim contact")
    if not np.all(np.isfinite(store.astype(float))) or not np.all(np.isin(store, np.arange(1, 9))):
        raise ValueError(f"logged contacts {sorted(set(store.tolist()))} aren't all contact numbers 1 to 8")
    store = store.astype(int)
    #where the logged contact changes: each run is one contact
    changes = np.flatnonzero(np.diff(store) != 0) + 1
    bounds = [0] + changes.tolist() + [len(times)]
    order = [int(store[b]) for b in bounds[:-1]]
    if len(set(order)) != len(order):
        raise ValueError(f"the logged contact goes {' to '.join(map(str, order))}: a contact comes back after another, "
                         "so its pulses aren't one run")
    if contacts is not None and tuple(int(c) for c in contacts) != tuple(order):
        raise ValueError(f"the store logs contacts {'-'.join(map(str, order))} and the block table lists "
                         f"{'-'.join(str(c) for c in contacts)}")
    rows = np.arange(len(times))
    groups = {f"stim{c}": rows[bounds[k]:bounds[k + 1]] for k, c in enumerate(order)}
    sizes = {name: len(idx) for name, idx in groups.items()}
    if min(sizes.values()) < 2:
        raise ValueError(f"runs of {sizes} pulses: a run of fewer than 2 pulses isn't a stim contact's run")
    if len(sizes) > 1 and min(sizes.values()) < 0.5 * max(sizes.values()):
        warnings.warn(f"runs are uneven ({sizes} pulses); check the logged contacts")
    #a run's window starts 2 ms before its first pulse: the run before must have ended by then
    for k in range(1, len(order)):
        gap = times[bounds[k]] - times[bounds[k] - 1]
        if not gap > 0.002:
            raise ValueError(f"contacts {order[k - 1]} and {order[k]} switch {gap * 1000:.2f} ms apart: under her 2 ms "
                             "pre-pulse window, so the runs can't be windowed apart")
    out = {}
    for k, (name, idx) in enumerate(groups.items()):
        t1 = times[idx[0]] - 0.002
        t2 = times[idx[-1]] + 0.050
        if k + 1 < len(order): #the next run starts within 50 ms: stop before its first pulse
            t2 = min(t2, times[bounds[k + 1]] - 0.0001)
        out[name] = (t1, t2, idx)
    return out


#impedance_times=() defaults to an empty tuple, meaning "no impedance checks"
def rest_window(times, impedance_times=(), recording=None):
    """
    Input:
    times: pulse onsets in s (from stim_times)
    impedance_times: when impedance checks happened in this block, in s (empty if none)
    recording: optional (start, end) of the recording in s, end being start + samples / fs (just past the last
        sample). When given, rest without a check starts 1 s after the recording's start, not 1 s after 0, and an
        impedance check logged before the start or at or after the end gives no rest and a RestNotUsable warning
        (W101): its time is on another clock, so where its after-effect ends isn't known. Without the check, a check
        logged after the end silently pushes rest past the first pulse (None), and one logged before the start lets
        rest begin where the check may still be running
    Returns: (t1, t2) of the rest window in s, or None if there isn't enough time before the first pulse
    Difference from Sarah's code: she has no such check (her impedance table is matched by block name)
    """
    #0 an impedance check the recording doesn't contain: no rest, said out loud
    checks = np.asarray(impedance_times, dtype=float)
    if recording is not None and len(checks):
        outside = checks[(checks < recording[0]) | (checks >= recording[1])]
        if len(outside):
            errors.warn(errors.RestNotUsable, f"{len(outside)} of {len(checks)} impedance check times lie outside the "
                        f"recording ({recording[0]:.3f}-{recording[1]:.3f} s), e.g. {outside[0]:.3f} s, so no rest window")
            return None
    #1 where rest starts: 1s in or 9s after the last impedance check
    #lab: preprocess.m:364-390, only the else branch ever runs (its comments describe the dead branch)
    #(an impedance check passes a small test current through the contacts, so the signal right after it isn't clean rest;
    #the lab's code doesn't say why it chose 1 s and 9 s)
    if len(impedance_times) == 0:
        #1 second in: on TDT the recording starts at 0, so this is her rule; a recording that starts later counts from there
        start = 1 + (recording[0] if recording is not None else 0)
    else:
        start = max(impedance_times) + 9 # 9 seconds after the last impedance check

    #2 too little time before first pulse? no rest
    #TDT logs a fake pulse at exactly t=0 that the lab drops (preprocess.m:217) and clean_dbs keeps, so skip it
    times = np.asarray(times)
    real = times[times > 0] # True/False indexing again: keep only pulses after t=0
    if len(real) == 0:
        raise ValueError("no pulses after t=0, so there's no first pulse to end rest at")
    first = real[0]
    #the first pulse must come more than 3 s after start (the lab's start_pts(1) > 3 + remove)
    if first <= start + 3:
        #an early return: the function stops here. None is python's "no value"; the caller checks for it
        return None

    #3 rest ends half a second before the first pulse
    #(start, first - 0.5) is a tuple; the caller can unpack it with t1, t2 = rest_window(...)
    return(start, first - 0.5)


def stim_contact(segment, stim_lead):
    """
    Input:
    segment: "stim2", "stim3", or "stim4" (from split_by_stim_contact)
    stim_lead: the lead being stimulated, 1 or 2 (from the block's stim contacts, not from experiment name)
    Returns:
    the stimulated contact's channel name (e.g. lead1_c2)
    """
    #slicing works on text too: "stim2"[4:] = everything from character 4 (counting from 0) on = "2"
    contact = segment[4:]
    name = f"lead{stim_lead}_c{contact}"
    return name


def mark_bad_stim_contact(raw, segment, stim_lead):
    """
    Marks the stimulated contact bad in raw. Sarah dropped it by row position (preprocess.m:228-243): if a lower contact
    was do-not-use, the rows shift and she drops the wrong one. This function finds it by name instead
    """
    #why drop it at all: on these TDT noSwitch rigs the stim contact is unplugged from the amplifier while it stimulates,
    #so it reads nearly flat, and any pair or average using it would be wrong
    #raw.copy() makes an independent copy; changing the copy leaves the caller's raw as it was ("in place" would change it)
    raw = raw.copy() #like the other steps, don't change the caller's raw (marking stim2 then stim3 would leave both bad)
    name = stim_contact(segment, stim_lead) # get the name from stim_contact, e.g. lead1_c2
    #raw.ch_names = the list of channel names in this Raw; "x not in list" is True when x isn't one of them
    if name not in raw.ch_names: # channel not found in the recording at all
        raise ValueError(f"no channel {name} in the recording; is stim_lead={stim_lead} correct and was lead {stim_lead} working/loaded?")
    #raw.info["bads"] = MNE's list of bad channel names. The data stays, but MNE's tools (and ours) skip these channels
    if name not in raw.info["bads"]:
        raw.info["bads"].append(name) # .append adds one item to the end of a list
    return raw


def detrend_segment(raw):
    """
    Fits and removes a straight line from each channel over one whole segment, to remove electrode drift (voltage creep
    from electrode polarization and amplifier offset). The lab's detrend(x, 1), preprocess.m:828-846
    Input:
    raw: one segment's MNE Raw (e.g. stim2), after rereferencing, or its EMG Raw after resampling
    Returns:
    a copy of raw with each channel's best-fit straight line removed
    """
    raw = raw.copy()
    #lambda x: ... is a tiny unnamed function: takes x, returns the detrended x
    #raw.apply_function runs that function on the data and stores the result back into raw (in place, which is why we copied
    #first). By default it's channel_wise=True: called once per channel, x = one channel's samples, so each channel gets its
    #own line. picks="all" detrends every channel, as she does for every stream (preprocess.m:828-846). Without it MNE
    #takes only its "data" channel types, which leave out EMG, so an EMG Raw stopped with "yielded no channels"
    raw.apply_function(lambda x: scipy.signal.detrend(x, type="linear"), picks="all")
    return raw
