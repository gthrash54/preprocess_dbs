"""Puts the stage 1 steps in order for one block, and holds the settings each stage runs with (PROFILES)."""
import h5py # reads the cleaned .h5 files from clean_dbs
import mne
import numpy as np
from pathlib import Path # Path objects handle file paths (check they exist, get the file name, ...)
from preprocess_dbs.pulses import stim_times
from preprocess_dbs.segment import split_by_stim_contact
from preprocess_dbs.segment import rest_window
from preprocess_dbs.segment import stim_contact
from preprocess_dbs.segment import mark_bad_stim_contact
from preprocess_dbs.segment import detrend_segment
from preprocess_dbs.rereference import add_virtual_rings
from preprocess_dbs.rereference import dbs_rereference
from preprocess_dbs.rereference import common_average
from preprocess_dbs.rereference import ecog_rereference
from preprocess_dbs.rereference import ecog_common_average
from preprocess_dbs.emg import downsample_emg
from preprocess_dbs import errors


#PROFILES holds the settings each stage runs with. A profile is a dict, and a step reads its setting by name, e.g.
#deartifact_segment(averages, fs, blank=profile["blank_template"])
#What goes in a profile: a setting that differs between the stages, or one that answers an open question for Walker.
#Sarah's other numbers (the 3 s cable-move pause, the pair lists, the 3 to 20 ms ERNA window ...) stay where they are,
#as the default arguments of the functions that use them, each with her file and line. Writing them here too would
#give two places to change
#There is no profile that reproduces her bugs. The toolbox runs the fixed version only, and the comparison with her
#saved outputs recomputes her version outside the toolbox (decided 2026-11-25)
PROFILES = {
    #stage 1: TDT recordings in surgery (the increment blocks)
    "stage1": {
        #where a post-processed waveform's time axis starts, in ms, with 0 at the artifact peak (erna.time_axis_ms' t0_ms).
        #Nominal: her waveforms keep 98 samples before the peak, which is 2.007 ms at 48828.125 Hz
        "t0_ms": -2.0,
        "blank_template": True, #flatten the start of the artifact template (deartifact_segment's blank). PROVISIONAL
        "measure_branches": ("deartifacted", "not_deartifacted"), #which post-processed waveforms get ERNA measures. PROVISIONAL
        "max_peaks": 8, #peaks stored per waveform (erna.erna_measures). PROVISIONAL
        "zscore_pre_ms": (-2, -1), #z-score baseline window before time 0 (erna.zscore_baselines' pre). PROVISIONAL
        "zscore_post_ms": 5, #z-score baseline window at the end: the last 5 ms (zscore_baselines' post_ms). PROVISIONAL
        "zscore_baseline_condition": "single", #the condition the baseline is measured on (zscore_baselines). PROVISIONAL
    },
    #stage 2: BrainVision recordings from externalized leads. The epoch start is the only stage 2 value set here so far.
    #The stage 2 answers (z-score baseline, measure windows, polarity) aren't decided yet and get added as bv.py is
    #written. Don't fill the gaps from stage 1: its -2 to -1 ms baseline window has no samples on an axis that starts at -1 ms
    "stage2": {
        "t0_ms": -1.0, #her stage 2 epochs start 1 ms before the pulse (her dashboard's offset(1) = -1 ms)
    },
}

#PROVISIONAL marks every setting above that is a working answer to an open question, with the question it answers.
#Walker reviews these with the release. A setting that isn't listed here is Sarah's method as her code runs it
#The questions are written out in the toolboxes CLAUDE.md (Q1 to Q10) and in the notes for Walker
PROVISIONAL = {
    "stage1": {
        "blank_template": "Q1: is flattening the start of the template (about 0.5 to 0.7 ms) deliberate? Kept as hers (True) for now",
        "measure_branches": "Q7: should the not-de-artifacted waveforms get ERNA measures too? She measures only the "
                            "de-artifacted ones. Set to both for now, so nothing is lost whichever way he answers",
        "max_peaks": "Why only 4 peaks? (Walker notes, tied to Q8): she stores 4 latencies, 4 amplitudes and 3 intervals "
                     "per waveform. Up to 8, 8 and 7 are stored, and the first 4, 4 and 3 slots are the ones she stores",
        "zscore_pre_ms": "Q4: is her 1 ms window (-2 to -1 ms, ends not included) long enough to estimate noise? Kept",
        "zscore_post_ms": "Q4: is the last 5 ms truly free of response? Her window, kept",
        "zscore_baseline_condition": "Q4: the baseline comes from single pulses only and is used for every condition. "
                                     "She computes one for each condition",
    },
    "stage2": {}, #nothing decided yet
}

#BUILT_IN lists the open questions whose working answer is built into a function, with no setting to change. They are
#here so the release's method decisions can list every working answer from one place. Changing the text below changes
#nothing in the code: when Walker changes an answer, that function gets an option and the answer moves into PROFILES
#Q9 (the stage 2 polarity sign) isn't decided yet
BUILT_IN = {
    "stage1": {
        "detrend_rule": "Q2: Sarah's scoring rule as her code runs it (postprocess.choose_detrend)",
        "rms_signal": "Q3: RMS of the 600 Hz low-passed signal, as hers (erna.erna_rms)",
        "zscore_pooling": "Q4: option B. Each channel subtracts its own baseline mean, and each subject and depth gets "
                          "one SD pooled within channels (erna.zscore_baselines)",
        "peak_polarity_and_duration": "Q5: as hers. Latencies are trough times when a trough comes first, and duration "
                                      "is the last latency counted from time 0 (erna.wave_parameters)",
        "response_baselines": "Q6: as hers. The average's mean about 2 to 4 ms after the pulse and the median from about "
                              "1 ms after the artifact are subtracted, though both overlap the response "
                              "(epoch.average_condition, postprocess.subtract_median_baseline)",
        "eight_extrema_filter": "Q8: not applied. It is in her R code, which this release doesn't port, and no row is "
                                "dropped for blank peak slots",
        "ring_pair": "Walker notes, does the 8 vs 5-6-7 pair stay? Kept in the ERNA pairs, as hers "
                     "(rereference.erna_pairs, erna.ERNA_PAIRS)",
        "extremum_times": "Walker notes, true sample times or her rounded ones? True sample times (erna.find_extrema)",
        "stim_lead": "Walker notes, do any second-lead blocks stimulate the first lead? The newest lead in place is "
                     "taken as the stimulated one (pipeline.segment_block)",
    },
    "stage2": {}, #nothing built yet
}


def impedance_times(h5_path):
    """
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    Returns: every time an impedance check ran in this block, in s from the start of the recording, sorted, no repeats
        (empty if there was no check)
    Raises FileNotFoundError if there is no file at h5_path, KeyError if the file has no /flags group at all
    Differences from Sarah's code:
        - her times come from a table of every check logged for the experiment, matched by a piece of the block's name
          (preprocess.m:9-11), so increment1_depth1 also picks up depth10's checks (her bug B14). Here they come from
          this block's own file
        - a check on any amplifier counts. Which amplifiers her table covers hasn't been checked against her
          impedance_metadata.mat, so her rest window can start earlier than ours where the last check was on the EMG
          amplifier (uh3021 increment1 depth1: last check on the ECoG and DBS amplifier at 10 s, on the EMG one at 12 s)
    """
    #fail early with a clear message rather than a confusing h5py error
    if not Path(h5_path).is_file():
        raise FileNotFoundError(f"no cleaned file at {h5_path}")
    #clean_dbs saves each amplifier's checks under /flags/impedance_<amp> (ecos = ECoG and DBS, pz5_p2 = EMG on uh3021)
    with h5py.File(h5_path, "r") as f:
        #fails loudly: no /flags at all means an old or broken file, not "no checks". Treating it as no checks would
        #start rest at 1 s, possibly on top of a check
        if "flags" not in f:
            raise KeyError(f"{h5_path} has no /flags group (cleaned with an old clean_dbs version?)")
        flags = f["flags"]
        #one array per amplifier. A check on any of them pushes the start of rest back, since rest keeps every channel
        per_amp = [flags[name]["time"][:] for name in flags if name.startswith("impedance_")]
    if not per_amp:
        return np.array([])
    #np.concatenate joins the arrays end to end. np.unique sorts and drops repeats (each check has one row per channel)
    times = np.unique(np.concatenate(per_amp))
    #np.isfinite is False for NaN and for infinity. Sarah drops NaN times too (preprocess.m:11). An infinite time would
    #put the start of rest at infinity and quietly give no rest
    return times[np.isfinite(times)]


def block_streams(h5_path):
    """
    Picks the streams the ERNA steps read
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    Returns: {stream name: type}, e.g. {"ecos": "lfp", "emgg": "emg"} for a TDT increment block. "lfp" streams hold the
        ECoG strips and the DBS leads, "emg" streams the muscles. Every other stream (microphone, microelectrode
        recordings ...) is left out. Load each one with to_mne(h5_path, stream name, t1, t2). A block doesn't need an
        emg stream (hers stops with an error without one, preprocess.m:120)
    Raises FileNotFoundError if there is no file at h5_path, KeyError if the file has no /streams group, ValueError if
        none of its streams is lfp
    Sarah names the stores she reads (ecos and the EMG store, or dbs1, dbs2 and ecog on the switching headstage of
    uh3002 and uh3003, preprocess.m:79-103). Here they are found by the type clean_dbs gave each stream, so both rigs
    go through the same line. The type is all that is checked: an lfp stream holding only ECoG would pass
    """
    if not Path(h5_path).is_file():
        raise FileNotFoundError(f"no cleaned file at {h5_path}")
    kinds = {}
    with h5py.File(h5_path, "r") as f:
        if "streams" not in f:
            raise KeyError(f"{h5_path} has no /streams group (not a cleaned file from clean_dbs?)")
        for name, g in f["streams"].items():
            #.attrs holds small labelled values stored with each stream. clean_dbs writes "type" there: lfp, emg, audio, mer ...
            kind = g.attrs.get("type", "")
            #h5py can hand text back as bytes (b"lfp"), depending on how it was written. .decode() turns bytes into text
            kinds[name] = kind.decode() if isinstance(kind, bytes) else str(kind)
    #a dict comprehension with an if: keeps only the entries whose type is one of the two we use
    streams = {name: kind for name, kind in kinds.items() if kind in ("lfp", "emg")}
    #fails loudly: without an lfp stream there are no lead contacts to measure ERNA on
    if "lfp" not in streams.values():
        raise ValueError(f"{h5_path} has no lfp stream (its streams: {kinds}), so there are no lead contacts to read")
    return streams


def drop_absent_lead(raw, absent_channels):
    """
    Removes the channels of a lead that isn't in the brain yet. The amplifier records lead 2's inputs during a
    first-lead block even though nothing is in the brain (uh3021 increment1 depth1: over the rest window lead 2's
    contacts have a standard deviation of 37 to 156 uV, against 24 to 65 uV on lead 1). clean_dbs flags a lead that was
    never implanted, but not one that goes in later.
    Same result as Sarah's code, which never builds lead 2 for a first-lead block (preprocess.m:79-98).
    Why remove them and not mark them bad, like do-not-use channels: the pairs and common averages skip a bad channel,
    but epochs, averages and the de-artifacting step keep it, so a bad lead 2 would be carried into the saved waveforms.
    Input:
    raw: MNE Raw from to_mne
    absent_channels: segment_block's "absent_channels", e.g. ["lead2_c1", ..., "lead2_c8"] (an empty list changes nothing)
    Returns: a copy of raw without those channels. A name that isn't in this Raw is skipped (the EMG stream, or a rig
        that never recorded lead 2)
    Raises ValueError if that would leave no channels (a stream that holds only the absent lead: don't load it)
    """
    present = [name for name in absent_channels if name in raw.ch_names]
    #fails loudly: MNE can't hold a recording with no channels, and its own error doesn't say why
    if present and len(present) == len(raw.ch_names):
        raise ValueError(f"every channel of this Raw belongs to a lead that isn't in place ({present}): nothing to keep")
    #raw.copy() first, because drop_channels works in place and the caller's raw should stay as it was
    return raw.copy().drop_channels(present)


def segment_block(h5_path, leads_in_place):
    """
    Lays out one stage 1 increment block before any signal is loaded: which streams to read, which lead is stimulated,
    the three stim-contact segments, the rest window, and the channels to leave out. Sarah's preprocess.m up to where
    she cuts the data (preprocess.m:79-98 which leads exist, 228-243 which lead is stimulated, 248-249 and 361 the
    segments, 364-390 rest).
    It trusts the caller on what kind of block this is. It assumes the cable went to contact 2, then 3, then 4 of the
    stimulated lead, and it can't tell when that isn't so: any block with two pauses over 3 s (not counting one right
    after the first pulse) comes back as stim2, stim3, stim4. Pass only increment blocks whose stim contacts in the
    block table are 2-3-4, until the overrides for the other blocks are written.
    A pulse logged at exactly t = 0 is taken out before the split, as she does (preprocess.m:216-221): TDT sometimes
    logs one there that isn't real.
    Input:
    h5_path: a cleaned h5 file from clean_dbs (stage 1, TDT)
    leads_in_place: how many DBS leads were in the brain during this block, 1 or 2. It comes from the clean_dbs block
        table (blocks.csv, column leads_in_place). The caller reads it and passes it in as a number, so this toolbox
        doesn't need clean_dbs
    Returns: a dict with
        "streams": {stream name: type} from block_streams, e.g. {"ecos": "lfp", "emgg": "emg"}
        "leads": the leads in place, written the way the rereference functions take them: ["lead1"] or ["lead1", "lead2"]
        "stim_lead": the lead being stimulated, as the number 1 or 2 (what mark_bad_stim_contact takes). The measures
            table wants it as text: f"lead{stim_lead}" gives the "lead1" or "lead2" that erna.select_erna_signals reads
        "absent_channels": the channel names of a lead that isn't in the brain yet: lead2_c1 to lead2_c8 with one lead
            in place, an empty list with two. Give them to drop_absent_lead once the signal is loaded
        "segments": {"stim2": {...}, "stim3": {...}, "stim4": {...}}, one dict per stim contact, with
            "name": "stim2", "stim3" or "stim4"
            "t1", "t2": the segment's data window in s (first pulse - 2 ms to last pulse + 50 ms)
            "pulses": that contact's rows in the file's stim table (/stim), counted from 0. The same rows pick its
                pulses out of the table's time, count, period_ms and voice columns, and out of the labels
                classify_pulses makes from those columns. Unconfirmed pulses are counted too. TDT has none, and if a
                block did, to_mne would leave them out of its "stim" marks and label_pulses would stop with a count error
            "stim_lead": the same number as above, so one segment carries what mark_bad_stim_contact needs:
                mark_bad_stim_contact(raw, segment["name"], segment["stim_lead"]), on the lfp Raw of a stim segment
            "stim_contact": the stimulated contact's channel name, e.g. "lead1_c2"
        "rest": (t1, t2) of the rest window in s, or None if there isn't enough time before the first pulse
    Raises ValueError if leads_in_place isn't 1 or 2. The errors of stim_times, split_by_stim_contact, rest_window,
        impedance_times and block_streams come through unchanged (no cleaned file, fewer than 2 cable moves, no lfp stream ...)
    Differences from Sarah's code:
        - which leads are kept comes from leads_in_place. She goes by the experiment's name: lead 2 exists only when
          the name contains increment2, crosstalk or a localization word (preprocess.m:79-98). The two rules agree on
          all 212 stage 1 increment rows of the block table (147 first-lead rows with 1 lead in, 65 second-lead rows
          with 2). Block names vary too much to read (increment1_depth1, increment1depth1 ...)
        - the stimulated lead is the newest one in place (lead 1 with one lead in, lead 2 with two). She also goes by
          the name (increment1 or increment2, preprocess.m:228-243). PROVISIONAL, on the list for Walker: the block
          table's stim contacts give contact numbers only, so it can't confirm that every second-lead block
          stimulates lead 2. A block that stimulated lead 1 with both leads in would get the wrong stim contact here
        - the impedance times come from this block's own file (see impedance_times)
        - a lone first pulse is left out of stim2 (see split_by_stim_contact). Rest still ends 0.5 s before that pulse
        - every pulse stays in its segment. Her code stops at row 2601 of the pulse table (preprocess.m:395-396), so
          the pulses after it, all in stim4, drop out of hers (459 of uh3021 increment1 depth1's 3060), though her
          data window still runs to the last pulse
        - more than 2 pauses, or runs of very different size, give a warning (split_by_stim_contact). Hers says nothing
    Not done here: her skip of a block with fewer than 4 lead contacts left (preprocess.m:195-201), the switching
    headstage of uh3002 and uh3003 (its contact changes are on the ChnA store, not in pauses), blocks split across
    files, and her hand fixes inside a file (for example the first 47 events of one uh3014 block, the first 25 of one
    uh3004 block and the last 16 of one uh3015 block).
    Those need the signal or the case tables and come with run_block and the overrides
    Run on real data: uh3021 increment1 depth1 only (the one cleaned file on the laptop). Not run on a second-lead
    block, a switching-headstage block or a split block. UG has no increment blocks. Stage 2 (BrainVision) doesn't use
    this function: its leads are externalized, with no cable moves to split on. Crosstalk and the other protocols
    aren't covered either, and nothing here stops one being passed in
    """
    #1 which leads are in, and which one is stimulated
    #fails loudly: the block table has 0 or a blank for blocks with no lead in (microelectrode recording, baseline ...),
    #and those have no stim contacts to split by. Checked first, so a bad value stops before the file is read
    if leads_in_place not in (1, 2):
        raise ValueError(f"leads_in_place has {leads_in_place!r} leads, which does not match our protocol. "
                         "It must be 1 or 2 leads")
    #pandas reads the block table's column as 1.0 and 2.0 (some rows are blank), and f"lead{1.0}" would give "lead1.0"
    leads_in_place = int(leads_in_place)
    stim_lead = leads_in_place #the lead that just went in is the one being stimulated
    #"a if cond else b" picks one of two values in one line
    leads = ["lead1"] if leads_in_place == 1 else ["lead1", "lead2"]
    #a list comprehension: one name per contact number. range(1, 9) counts 1 to 8 (the end is left out)
    absent_channels = [f"lead2_c{contact}" for contact in range(1, 9)] if leads_in_place == 1 else []

    #2 pulse times, split into one run per stim contact
    #confirmed_only=False keeps every row of the stim table, so the row numbers in each segment are rows of that table
    #and line up with its other columns. TDT pulses are all confirmed anyway, and Sarah uses every pulse too
    times = stim_times(h5_path, confirmed_only=False)
    #TDT sometimes logs a pulse at exactly t = 0 that isn't real. Sarah removes it before she looks for pauses
    #(preprocess.m:216-221). skip is 1 when there is one, otherwise 0, and times[skip:] is the table without it
    skip = 1 if len(times) > 0 and times[0] == 0 else 0
    runs = split_by_stim_contact(times[skip:])

    #3 rest window: starts 9 s after the last impedance check (or 1 s in), ends 0.5 s before the first pulse
    rest = rest_window(times, impedance_times(h5_path))

    #4 which streams the next steps load (the lfp one holds the leads and the ECoG strips)
    streams = block_streams(h5_path)

    #5 one dict per segment, so the next steps read each value by name and not by its position in a tuple
    segments = {}
    #"for name, (t1, t2, idx) in ..." unpacks the key and the 3 values of the tuple in one go
    for name, (t1, t2, idx) in runs.items():
        #idx + skip: the split counted its rows without the t = 0 pulse, so add it back to get rows of the stim table
        segments[name] = {"name": name, "t1": t1, "t2": t2, "pulses": idx + skip, "stim_lead": stim_lead,
                          "stim_contact": stim_contact(name, stim_lead)}

    return {"streams": streams, "leads": leads, "stim_lead": stim_lead, "absent_channels": absent_channels,
            "segments": segments, "rest": rest}


#the starts of the two "nothing usable" errors: rereference._bipolar's and ecog_common_average's
_NO_USABLE_ECOG = ("no usable pairs", "no ECoG strip has 2 usable contacts")


def _ecog_or_none(make, raw: mne.io.BaseRaw, what: str) -> mne.io.BaseRaw | None:
    #runs one ECoG rereference. The ECoG functions raise ValueError when no pair or strip is usable (every contact
    #do-not-use, or no strip at all). ECoG isn't used for the ERNA measures, so that costs the ECoG output only, with a
    #warning, and the block's DBS outputs still come back. Any other error, even another ValueError, still stops the run
    try:
        return make(raw)
    except ValueError as error:
        #str.startswith takes a tuple and is True if the text starts with any of them. "raise" with nothing after it
        #passes the same error on unchanged
        if not str(error).startswith(_NO_USABLE_ECOG):
            raise
        errors.warn(errors.NoUsableEcog, f"no {what} for this segment: {error}")
        return None


def _usable_emg(emg: mne.io.BaseRaw) -> mne.io.BaseRaw | None:
    #her code removes do-not-use EMG channels before anything else (preprocess.m:181-192). With none left there is no EMG
    #output, with a warning, as for ECoG: the ERNA measures don't use EMG
    usable = [name for name in emg.ch_names if name not in emg.info["bads"]]
    if not usable:
        errors.warn(errors.NoUsableEmg, f"no usable EMG for this segment: every channel is do-not-use ({emg.ch_names})")
        return None
    return emg.copy().pick(usable)


def preprocess_segment(raw: mne.io.BaseRaw, segment: dict | None, leads: list[str],
                       emg: mne.io.BaseRaw | None = None) -> dict:
    """
    Turns one segment's signal into the versions Sarah saves, each detrended: DBS bipolar pairs, DBS common average,
    ECoG bipolar pairs, ECoG common average and EMG. The steps of her preprocess.m after the cut, in her order: drop the
    stim contact (preprocess.m:228-243), rereference (get_rereference.m, called from preprocess.m:650-718), resample the
    EMG to 12.5 kHz if it is above 15 kHz (preprocess.m:786-823), then a linear detrend of each whole segment and
    stream (preprocess.m:828-846).
    Input:
    raw: the segment's lfp Raw (the "ecos" stream for TDT), loaded with to_mne over (segment["t1"], segment["t2"]),
        with the absent lead already removed by drop_absent_lead and do-not-use contacts in raw.info["bads"]
    segment: one segment dict from segment_block, e.g. block["segments"]["stim2"]. Its stim contact is marked bad first.
        None for the rest window: rest has no stim contact and keeps every contact, as hers does
    leads: the leads in place, block["leads"] from segment_block, e.g. ["lead1"]
    emg: the same window's EMG Raw (the "emgg" stream for TDT) from to_mne, do-not-use channels in its info["bads"].
        Optional: None gives no EMG output
    Returns: a dict of five Raws, each with the segment's "stim" marks and each linearly detrended:
        "dbs_bipolar": the usable pairs of her 21 (rereference.all_pairs), lead<N>_cA-lead<N>_cB = A - B. A pair with
            a bad contact is skipped with a warning, so stim2 on one lead gives 14 (the 7 using c2 or the c234 ring drop)
        "dbs_commonavg": lead<N>_c<k>-avg for every usable contact, one lead after the other
        "ecog_bipolar": neighbouring usable contacts on each strip, ecog_a2-ecog_a1 and so on, or None
        "ecog_commonavg": ecog_<strip><k>-avg per usable contact, averaged within its strip, or None
        "emg": the usable EMG channels (do-not-use ones removed, as hers does at preprocess.m:181-192), not rereferenced,
            resampled to 12.5 kHz when recorded above 15 kHz (downsample_emg), or None
        The ECoG entries are None, with warning W301, when no ECoG pair or strip is usable (a strip not placed, a rig
        without ECoG). The EMG entry is None, with warning W302, when every EMG channel is do-not-use. Neither is used for
        the ERNA measures, so the DBS outputs still come back
    Raises errors.LeadNotInLeads (E301) if raw holds lead contacts of a lead not in leads (they would pass through
        unreferenced), errors.NoUsablePair (E302) if a lead has no usable pair, or ValueError (from the functions it calls) if the segment's stim contact isn't in raw or a lead
        has fewer than 2 usable contacts. These stop the block, because the ERNA measures need the DBS outputs
    Differences from Sarah's code:
        - the stim contact is found by name, not by row position (see mark_bad_stim_contact)
        - the ECoG common average is computed. Hers never is: the check at preprocess.m:693 is always false (bug B6)
        - an ECoG pair across a bad middle contact is skipped. Hers pairs the neighbours on either side (see
          ecog_rereference)
        - with no usable ECoG pair on a strip, she removes that strip's empty output, but for the posterior strip she
          writes the posterior fields over the anterior ones (preprocess.m:689, "ecog.anterior =
          rmfield(ecog.posterior, 'bipolar')"; the same slip at 702 sits in the common average that never runs). Here
          each output keeps every strip that worked
        - EMG above 15 kHz is resampled from its true rate by MNE's polyphase method. Hers resamples from the rate
          rounded to a whole number (preprocess.m:118, 811) with MATLAB's resample, so the samples differ slightly. No
          UH stage 1 EMG seen so far is above 15 kHz (uh3021: 12207.03 Hz), so none is resampled there
    Run on real data: uh3021 increment1 depth1, stim2, stim3, stim4 and rest (UH stage 1, TDT, one lead in). Not run
    on a block with two leads in (tested on made-up data only) or on any other cohort. Stage 2 (BrainVision: UG,
    MOTIF, DLPFC) doesn't use it: no ECoG, no cable moves, and its own rereference (bv_rereference)
    """
    #0 every lead contact in raw must belong to a lead in leads: one that doesn't would come out of the pair step as a
    #single, unreferenced channel. A set comprehension collects each such contact's lead once ("lead2" from "lead2_c3")
    others = {name.split("_")[0] for name, kind in zip(raw.ch_names, raw.get_channel_types())
              if kind == "dbs" and not name.startswith(tuple(f"{lead}_c" for lead in leads))}
    if others:
        raise errors.LeadNotInLeads(f"raw holds contacts of {sorted(others)}, which isn't in leads={leads}")

    #1 the stim contact is unplugged from the amplifier while it stimulates, so it reads nearly flat. Marking it bad keeps
    #it out of every pair, ring and average below. "is not None" is the way to test for None (rest has no stim contact)
    if segment is not None:
        raw = mark_bad_stim_contact(raw, segment["name"], segment["stim_lead"])
    #the rings (c234, c567: mean of the 3 segments at one level) are made only when all 3 are usable, so in a stim
    #segment c234 is never made. Every function here returns a copy, so the result is saved back into raw each time
    raw = add_virtual_rings(raw, leads)

    #2 DBS. dbs_rereference leaves the ECoG contacts in as single channels, so .pick("dbs") keeps only the DBS pairs
    dbs_bipolar = dbs_rereference(raw, leads).pick("dbs")
    #dbs_rereference stops only when no lead has a pair. With two leads, one can still have none (only c4 and c5 usable
    #make no pair of the 21), so check each lead
    for lead in leads:
        if not any(name.startswith(f"{lead}_c") for name in dbs_bipolar.ch_names):
            raise errors.NoUsablePair(f"{lead} has no usable bipolar pair: too many of its contacts are do-not-use "
                                      "or stimulated")
    #common_average does one lead at a time. With two leads, add_channels puts the second lead's channels after the
    #first's (it changes averages[0] in place and also returns it)
    averages = [common_average(raw, lead) for lead in leads]
    dbs_commonavg = averages[0].add_channels(averages[1:]) if len(averages) > 1 else averages[0]

    #3 ECoG, the same way. lambda r: ... is a tiny unnamed function, so _ecog_or_none can call the step itself
    ecog_bipolar = _ecog_or_none(lambda r: ecog_rereference(r).pick("ecog"), raw, "ECoG bipolar")
    ecog_commonavg = _ecog_or_none(ecog_common_average, raw, "ECoG common average")

    #4 EMG: no rereference. Do-not-use channels out, then down to 12.5 kHz if it was recorded above 15 kHz, in her order
    #(resample, then detrend)
    emg_out = None
    if emg is not None:
        emg_out = _usable_emg(emg)
        if emg_out is not None:
            emg_out = downsample_emg(emg_out)

    #5 detrend each output on its own, as she does after rereferencing. A dict comprehension builds the result in one
    #line: the same key, and the detrended Raw (or None if there was none)
    outputs = {"dbs_bipolar": dbs_bipolar, "dbs_commonavg": dbs_commonavg,
               "ecog_bipolar": ecog_bipolar, "ecog_commonavg": ecog_commonavg, "emg": emg_out}
    return {key: (None if out is None else detrend_segment(out)) for key, out in outputs.items()}
