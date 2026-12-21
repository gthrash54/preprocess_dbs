"""Puts the stage 1 steps in order for one block, and holds the settings each stage runs with (PROFILES)."""
import json
import re
import warnings
from collections import Counter
import h5py # reads the cleaned .h5 files from clean_dbs
import mne
import numpy as np
from pathlib import Path # Path objects handle file paths (check they exist, get the file name, ...)
from preprocess_dbs.pulses import stim_times
from preprocess_dbs.pulses import classify_pulses
from preprocess_dbs.pulses import _pair_position
from preprocess_dbs.epoch import average_segment, check_lead_in, condition_windows, LEAD_IN_S
from preprocess_dbs.deartifact import raw_template
from preprocess_dbs.deartifact import _measure_shift
from preprocess_dbs.deartifact import deartifact_segment, check_gap, gap_samples, is_refractory
from preprocess_dbs.postprocess import trim_to_artifact, crop_and_demean, postprocess_channel
from preprocess_dbs import conditions
from preprocess_dbs.segment import split_by_stim_contact, split_by_store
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
from preprocess_dbs.blocks import parse_block_name, hand_fix
from preprocess_dbs.to_mne import to_mne


#PROFILES holds the settings each stage runs with, one profile per family of recordings that is processed the same way.
#A step reads its setting by name through setting(), e.g. deartifact_segment(averages, fs, blank=setting("stage1",
#"blank_template")). setting() refuses a value that is REQUIRED, so a run stops instead of guessing
#What goes in a profile: a setting that differs between the families, or one that answers an open question for Walker.
#Sarah's other numbers (the 3 s cable-move pause, the 0.4 ms refractory isi, the smoothing windows ...) stay where they
#are, as the default arguments of the functions that use them, each with her file and line. Writing them here too would
#give two places to change. Where a profile value is also a function's default, a test checks that the two agree
#There is no profile that reproduces her bugs. The toolbox runs the fixed version only, and the comparison with her
#saved outputs recomputes her version outside the toolbox (decided 2026-11-25)
#Every profile has the same settings (a test checks it). Three kinds of value:
#   - a value: Sarah's method as her current code runs it, or a working answer listed in PROVISIONAL
#   - None: this step doesn't happen in this family (no cable moves to split on, no template to blank)
#   - REQUIRED: nobody has chosen this yet and there is no convention to fall back on. setting() raises
#     errors.SettingNotChosen with what has to be decided


class _Required:
    #a marker value, like None, that means "not chosen yet". Its own class, so no real setting can ever be equal to it
    def __repr__(self):
        return "REQUIRED"


REQUIRED = _Required()

PROFILES = {
    #UH stage 1: TDT increment blocks in surgery. A pulse table with a count and a period per pulse, the cable moved by
    #hand from contact 2 to 3 to 4 of the newest lead. Sarah's whole pipeline (preprocess, parse, deartifact,
    #postprocess, her parameter script)
    "stage1": {
        "stream_types": ("lfp", "emg"), #the stream types read (block_streams): one lfp stream with both leads and both strips (ecos), and the EMG
        "pulse_rows": "all", #which rows of the pulse table count: "all", "confirmed" (clean_dbs is sure) or "audited" (checked against the artifacts)
        "labeller": "count_period", #names the pulses from each row's count and period (pulses.classify_pulses)
        "block_split": "cable_moves", #pauses over 3 s split the block into stim2, stim3 and stim4 (segment.split_by_stim_contact)
        "stim_site": "lead_contact", #contact 2, 3 or 4 of the newest lead, one per segment, dropped from the signal
        "lead_layout": "1-3-3-1", #8 contacts: ring, 3 segments, 3 segments, ring
        "pairs": "all_pairs", #her 21 bipolar pairs with the virtual rings, label A_B = A - B (rereference.all_pairs)
        "t0_ms": -2.0, #where an epoch and a post-processed waveform start, in ms from the pulse (time 0 is the artifact peak after trimming)
        "epoch_end": "next_pulse", #an epoch runs to 0.1 ms before the next pulse, a pair's to 0.2 ms before the pulse after it (epoch.condition_windows)
        "average_baseline_ms": (4.0, 6.0), #the mean subtracted from each average, in ms from the epoch start (epoch.average_condition)
        "artifact": "refractory_template", #Nakhmani's template from the single pulse and the refractory pair (deartifact.deartifact_segment)
        "blank_template": True, #flatten the start of the artifact template (deartifact_segment's blank). PROVISIONAL
        "short_epochs": tuple(f"burst_{k}" for k in range(1, 10)), #conditions too short for her quadratic detrend (postprocess.choose_detrend)
        "measure_window_ms": (3.0, 20.0), #where the ERNA is measured, in ms after time 0 (analyze_dbs.erna)
        "measure_branches": ("deartifacted", "not_deartifacted"), #which post-processed waveforms get ERNA measures: both, as her current parameter script loops over (Q7, answered by her current code; June measured the de-artifacted only)
        "max_peaks": 8, #peaks stored per waveform (erna.erna_measures). PROVISIONAL
        "zscore_pre_ms": (-2, -1), #z-score baseline window before time 0 (erna.zscore_baselines' pre). PROVISIONAL
        "zscore_post_ms": 5, #z-score baseline window at the end: the last 5 ms (zscore_baselines' post_ms). PROVISIONAL
        "zscore_baseline_condition": "single", #the condition the baseline is measured on (zscore_baselines). PROVISIONAL
        "row_keys": ("study_id", "depth", "stim_contact", "condition", "channel"), #what one row of the measure tables is keyed on (erna's column names)
        "bad_channels": "lab_sheet", #do-not-use contacts from the lab's sheet, carried by clean_dbs as channel_dnu
    },
    #stage 2: UH BrainVision recordings from externalized leads. One marker per pulse and nothing else. Her June stage 2
    #code is the only reference, and it crashes (spec_stage2_bv.md, "MAT", "REF", "PAR" below are its files). Her
    #labelling runs only on uh3 files (MAT:216): the UG ERP assay, BPP and the other BrainVision cohorts need their own
    #rules. Her methods are named here even where the code isn't written yet; a step refuses a value it can't run.
    #The measures are stage 1's (Garrett, 2026-12-15); the z baseline has no pre window, as stage 1's -2 to -1 ms has
    #no samples on an axis that starts at -1 ms
    "stage2": {
        "stream_types": ("lfp",), #the lead stream only
        "pulse_rows": "confirmed", #UH and UG stage 2 pulses are confirmed by clean_dbs's rule for their sync code
        "labeller": "dat_gaps", #her pattern rules (MAT:216-321) on the markers' own gaps: bv.label_bv
        "block_split": None, #one stim contact per recording, nothing to split
        "stim_site": "file_name", #hers: the digits of the file name's first number (REF:57-60); here blocks.csv's stim_contacts, one per run (stage2.stim_plan)
        "lead_layout": "1-3-3-1",
        "pairs": "stage2_pairs", #her 12 pairs with the opposite sign (2_3 = c2 - c3) plus a common average (GRR:8-89): stage2.rereference_stage2
        "t0_ms": -1.0, #her stage 2 epochs start 1 ms before the pulse (her dashboard's offset(1) = -1 ms)
        "epoch_end": "next_onset_pairs_plus_50_ms", #to the next onset with no guard; a pair runs its gap + 50 ms whatever comes next (PAR:59-84)
        "average_baseline_ms": "stage2_demean", #not a window: each epoch and the average lose their pre-TTL mean, then (pre-TTL mean + 3 x mean near the end) / 4 (PAR:104-127, 175-181)
        "artifact": "pair_minus_single", #the pair with isi under 0.4 ms (0.3 ms) minus single, per polarity and amplitude, whole samples, subtracted over 0 to 0.3 ms only
        "blank_template": None, #no stage 1 flattening (her stage 2 zeroes the template before the TTL instead)
        "short_epochs": None, #stage 2 detrends only epochs over 5000 samples, by AIC (PAR:130-172), not stage 1's short-epoch list
        "measure_window_ms": (3.0, 20.0), #as stage 1 (Garrett, 2026-12-15); her peak script (2.8 ms to the epoch end) crashes
        "measure_branches": ("deartifacted",), #her peak script reads the de-artifacted averages
        "max_peaks": 8, #PROVISIONAL, as stage 1
        "zscore_pre_ms": (), #no pre window: the epochs start at -1 ms (Garrett, 2026-12-15). PROVISIONAL
        "zscore_post_ms": 5, #the last 5 ms, as stage 1. PROVISIONAL
        "zscore_baseline_condition": "single", #the stimulated single pulses, as stage 1 (not single_zero). PROVISIONAL
        "row_keys": ("study_id", "recording", "stim_contact", "polarity", "amplitude", "condition", "channel"),
        "bad_channels": "lab_sheet",
    },
    #cortical stimulation on an ECoG strip, recorded on the STN lead (MOTIF and DLPFC). BrainVision with separate lead,
    #ecog and emg streams. Theta-burst triplets: three pulses 20 ms apart every 200 ms, no single pulse, no pair.
    #Sarah never ran these. The values are Garrett's written MOTIF rule (12-01, the RULE in his erna_search.py), each
    #listed in PROVISIONAL, and REQUIRED where he has no rule
    "cortical": {
        "stream_types": ("lfp", "emg"), #separate lead and ecog streams (both lfp) and the EMG
        "pulse_rows": "audited", #75 of 76 MOTIF files have only unconfirmed pulses. PROVISIONAL
        "labeller": "trains", #a pulse's place in its group (groups split at 40 ms gaps, trains at 0.5 s (his rule said 1 s, which joins two blocks in two files); the probe is the last pulse; the next at least 50 ms later is the epoch step's rule, not the labeller's). PROVISIONAL
        "block_split": None, #the 8 s pauses are gaps between trains, not cable moves
        "stim_site": "case_row", #from the case row for recordings with no lab sheet (unit M4). Today only his run table has it, read from file names; no lead contact dropped
        "lead_layout": "1-3-3-1", #PROVISIONAL: not confirmed for these leads
        "pairs": "all_pairs", #PROVISIONAL
        "t0_ms": -2.0, #PROVISIONAL
        "epoch_end": "fixed_50_ms", #the probe (third pulse) from -2 to +50 ms. PROVISIONAL
        "average_baseline_ms": (4.0, 6.0), #PROVISIONAL: average_condition's, as his search ran it
        "artifact": "none", #no single and no refractory pair, so no template. Time 0 is the artifact peak 0 to 1 ms after the marker. PROVISIONAL
        "blank_template": None,
        "short_epochs": REQUIRED, #pulses 1 and 2 of a triplet (19.9 ms); their condition names come with the train labeller
        "measure_window_ms": (3.0, 20.0), #PROVISIONAL
        "measure_branches": ("not_deartifacted",),
        "max_peaks": 8, #PROVISIONAL, as stage 1
        "zscore_pre_ms": REQUIRED, #no single pulse to take a baseline from
        "zscore_post_ms": REQUIRED,
        "zscore_baseline_condition": REQUIRED,
        "row_keys": ("study_id", "stage", "stim_site", "condition", "channel"), #PROVISIONAL
        "bad_channels": "case_row", #dnu_list is "none" on all 93 files and there is no lab sheet: from the case row (unit M4), not written
    },
    #UH stage 1 crosstalk blocks (crosstalk.py): both leads in, voice A on lead 1's contacts 2-3-4 and voice B on lead
    #2's, the lab's uh3_crosstalk_noSwitch protocol (63 conditions x 15). Sarah has no finished method: her preprocess
    #and parse handle these blocks, her deartifact.m says "not set up for crosstalk". The values follow stage 1 where
    #it applies, each choice listed in PROVISIONAL
    "crosstalk": {
        "stream_types": ("lfp", "emg"),
        "pulse_rows": "all",
        "labeller": "crosstalk_protocol", #each event named from its step of the protocol (crosstalk.label_events)
        "block_split": None, #one segment, first pulse - 2 ms to last + 50 ms, as hers (preprocess.m:427-560)
        "stim_site": "both_leads_234", #2, 3 and 4 of both leads, dropped from the signal on both, as hers keeps [1, 5:8]
        "lead_layout": "1-3-3-1",
        "pairs": "all_pairs", #the pairs left without contacts 2-4: 6_5, 7_6, 5_7, 8_567, 567_1, 5_1 ... 8_1
        "t0_ms": -2.0, #epochs from 2 ms before each event, as stage 1. PROVISIONAL
        "epoch_end": "next_pulse", #as stage 1: to 0.1 ms before the next event, a pair's to 0.2 ms before the next step. PROVISIONAL
        "average_baseline_ms": (4.0, 6.0), #as stage 1 (Q6). PROVISIONAL
        "artifact": "none", #no template: her deartifact.m isn't set up for crosstalk, and her postprocess keeps both pulses. PROVISIONAL
        "blank_template": None,
        "short_epochs": "burst_pulses_before_last", #every burst pulse but its step's last gets the short detrend rule, as burst_1..9 in stage 1. PROVISIONAL
        "measure_window_ms": (3.0, 20.0), #as stage 1, from the first pulse's artifact peak. PROVISIONAL
        "measure_branches": ("not_deartifacted",),
        "max_peaks": 8, #PROVISIONAL, as stage 1
        "zscore_pre_ms": REQUIRED, #which single pulse (A, B or both) gives the baseline isn't chosen
        "zscore_post_ms": REQUIRED,
        "zscore_baseline_condition": REQUIRED,
        "row_keys": ("study_id", "block", "condition", "channel"), #PROVISIONAL
        "bad_channels": "lab_sheet",
    },
}

#PROVISIONAL marks every setting above that is a working answer to an open question, with the question it answers.
#Walker reviews these with the release. In stage 1 and stage 2 a setting that isn't listed here, and isn't None or
#REQUIRED, is Sarah's method as her code runs it. In the cortical profile Sarah has no method: every value is Garrett's
#MOTIF rule or a fact of how those files are laid out
#The questions are written out in the toolboxes CLAUDE.md (Q1 to Q10) and in the notes for Walker
_MOTIF_RULE = "Garrett's MOTIF rule (2026-12-01, RULE in his erna_search.py)"
_XT_RULE = "crosstalk rule (2026-12-09, provisional: Sarah has no finished crosstalk method)"
PROVISIONAL = {
    "stage1": {
        "blank_template": "Q1: is flattening the start of the template (about 0.5 to 0.7 ms) deliberate? Kept as hers (True) for now",
        "max_peaks": "Why only 4 peaks? (Walker notes, tied to Q8): she stores 4 latencies, 4 amplitudes and 3 intervals "
                     "per waveform. Up to 8, 8 and 7 are stored, and the first 4, 4 and 3 slots are the ones she stores",
        "zscore_pre_ms": "Q4: is her 1 ms window (-2 to -1 ms, ends not included) long enough to estimate noise? Kept",
        "zscore_post_ms": "Q4: is the last 5 ms truly free of response? Her window, kept",
        "zscore_baseline_condition": "Q4: the baseline comes from single pulses only and is used for every condition. "
                                     "She computes one for each condition",
    },
    "stage2": {
        "max_peaks": "Q8: 8 stored, as stage 1. Her stage 2 peak script writes extrema as rows and crashes, so it "
                     "sets no count",
        "zscore_pre_ms": "Q4: none. Garrett, 2026-12-15: the last 5 ms of the single pulses only, per recording and "
                         "stim contact, as stage 1's -2 to -1 ms has no samples on an axis that starts at -1 ms",
        "zscore_post_ms": "Q4: the last 5 ms, as stage 1 (Garrett, 2026-12-15)",
        "zscore_baseline_condition": "Q4: the stimulated single pulses, as stage 1 (Garrett, 2026-12-15)",
    },
    "cortical": {
        "pulse_rows": f"{_MOTIF_RULE} accepts the unconfirmed markers. Here they must pass the pulse audit first (unit "
                      "M1), which isn't written, so a run on this profile stops at the pulses",
        "labeller": f"{_MOTIF_RULE}: the probe is the last pulse of a group, the next pulse at least 50 ms later. The "
                    "train labeller (unit M2) isn't written, so a run stops at the labels",
        "lead_layout": f"{_MOTIF_RULE} assumes 1-3-3-1. Not confirmed for these leads",
        "pairs": f"{_MOTIF_RULE}: the lab's 21 pairs",
        "t0_ms": f"{_MOTIF_RULE}: epochs from -2 ms",
        "epoch_end": f"{_MOTIF_RULE}: epochs to +50 ms",
        "average_baseline_ms": f"{_MOTIF_RULE}: average_condition's baseline, as his search ran it (Q6 applies too)",
        "artifact": f"{_MOTIF_RULE}: no template (no single, no refractory pair). Time 0 is the artifact peak 0 to 1 ms "
                    "after the marker",
        "measure_window_ms": f"{_MOTIF_RULE}: Sarah's 3 to 20 ms, after the probe only",
        "measure_branches": f"{_MOTIF_RULE}: postprocess_condition with deartifacted=False",
        "max_peaks": "Q8: as stage 1 (8 stored, her 4 are the first slots)",
        "row_keys": f"{_MOTIF_RULE} groups by participant, operative stage, site, signal family and pulse-group type",
    },
    "crosstalk": {
        "t0_ms": f"{_XT_RULE}: epochs from -2 ms, as stage 1",
        "epoch_end": f"{_XT_RULE}: to the next event, as stage 1; a pair's epoch holds both pulses",
        "average_baseline_ms": f"{_XT_RULE}: stage 1's 4 to 6 ms from the epoch start (Q6 applies, and the artifact "
                               "peaks about 1.4 ms after the logged pulse at 24 kHz, so the window is 0.5 to 2.5 ms "
                               "after it)",
        "artifact": f"{_XT_RULE}: not de-artifacted, as her postprocess keeps crosstalk's artifacts and both pulses",
        "short_epochs": f"{_XT_RULE}: burst pulses before the last of their step use the short detrend rule, as "
                        "stage 1's burst_1..9",
        "measure_window_ms": f"{_XT_RULE}: 3 to 20 ms from the first pulse's artifact peak, as stage 1. A pair's or "
                             "burst's later pulses fall inside it",
        "max_peaks": "Q8: as stage 1 (8 stored, her 4 are the first slots)",
        "row_keys": f"{_XT_RULE}: one row per condition and channel of a block",
    },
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
    "stage2": {
        "run_contacts": "Walker notes: a file of several runs is matched to blocks.csv's contacts in time order "
                        "(stage2.stim_plan). Not written down anywhere",
        "both_leads_paired": "Walker notes (stage 2 run): her stage 2 forms bipolar pairs on lead 1 only, because it reads dbs9-dbs16 as contacts "
                             "9-16; both leads get her 12 pairs here (stage2.rereference_stage2)",
        "common_average": "Walker notes (stage 2 questions): as hers, each contact minus the mean of every remaining contact of both leads "
                          "(rereference_stage2 commonavg='all'; 'lead' gives stage 1's per-lead average)",
        "alignment_channel": "Walker notes (stage 2 questions): as hers, the first channel; with the stimulated lead's pairs put first, that is its "
                             "first pair (her files had only lead 1's pairs)",
        "detrend_span": "Walker notes (stage 2 run): her whole-recording AIC detrend runs on each run's stretch (a file of several runs has "
                        "no single recording to fit)",
        "no_single": "Walker notes (section 1): uh3002 uses probe 19 as the single, as hers. The 2376-pulse protocol has no single, so "
                     "uh3013, uh3014, uh3017, uh3021 and uh3024 use probe 19 too (Garrett, 2026-12-19). Others without one get no "
                     "de-artifacted branch",
    },
    "cortical": {}, #nothing built yet
    "crosstalk": {
        "voice_to_lead": f"{_XT_RULE}: voice A is lead 1 and B is lead 2, read from the artifact sizes on the 8 "
                         "standard blocks (crosstalk.py)",
        "trim_reference": f"{_XT_RULE}: each event is trimmed on the artifact peaks of the single pulse of the voice "
                          "firing at its start (single_1, single_2 or single_5), per channel (crosstalk.clean_crosstalk)",
        "pair_kept_whole": f"{_XT_RULE}: a pair's waveform keeps both pulses; no single is subtracted (her crosstalk "
                           "postprocess)",
    },
}


def setting(profile: str, name: str):
    """
    One setting of one profile, for a step to run with: setting("stage1", "blank_template") gives True
    Input:
    profile: a key of PROFILES ("stage1", "stage2" or "cortical")
    name: the setting, e.g. "t0_ms"
    Returns: the value. None means the step doesn't happen in this family (no block split in stage 2)
    Raises errors.UnknownProfile (E103) for a profile or setting that doesn't exist, errors.SettingNotChosen (E104) if
        the value is REQUIRED: nobody has chosen it, and a run stops rather than invent one
    """
    if profile not in PROFILES:
        raise errors.UnknownProfile(f"no profile named {profile!r} (the profiles: {', '.join(PROFILES)})")
    if name not in PROFILES[profile]:
        raise errors.UnknownProfile(f"the {profile} profile has no setting {name!r}")
    value = PROFILES[profile][name]
    #"is", not "==": REQUIRED is one object, and only that object means "not chosen"
    if value is REQUIRED:
        raise errors.SettingNotChosen(f"the {profile} profile's {name} hasn't been chosen yet")
    return value


def _confirmed_only(profile: str) -> bool:
    #what the profile's pulse_rows means for stim_times and to_mne. "audited" is read only by the cortical path
    #(cortical.cortical_front runs pulses.stim_audit and refuses a file that fails it, then reads every row); a path
    #that reaches here doesn't run the audit, so it stops
    rows = setting(profile, "pulse_rows")
    #fails loudly on a typo: any other word read as "all" would let unconfirmed pulses in
    if rows not in ("all", "confirmed", "audited"):
        raise errors.UnknownProfile(f"the {profile} profile's pulse_rows is {rows!r}: it must be 'all', 'confirmed' "
                                    "or 'audited'")
    if rows == "audited":
        raise errors.SettingNotChosen(f"the {profile} profile takes audited pulses, and only the cortical path runs "
                                      "the pulse audit, so its unconfirmed pulses can't be checked here",
                                      next_step="run it through the cortical path, or on confirmed pulses only")
    return rows == "confirmed"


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


def stream_types(h5_path) -> dict:
    """
    Every stream in a cleaned file, with the type clean_dbs gave it
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    Returns: {stream name: type}, e.g. {"ecos": "lfp", "emgg": "emg", "mic": "audio"}. block_streams keeps the lfp and
        emg ones; segment_block reports the rest as "dropped_streams", so a block's report names what wasn't read
    Raises FileNotFoundError if there is no file at h5_path, KeyError if the file has no /streams group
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
    return kinds


def recording_span(h5_path, streams) -> tuple:
    """
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    streams: the stream names to cover (e.g. the lfp ones)
    Returns: (start, end) in s on the file's time axis, the stretch every one of those streams covers: the latest
        start_time and the earliest start_time + samples/fs (end is just past the last sample)
    """
    starts, ends = [], []
    with h5py.File(h5_path, "r") as f:
        for name in streams:
            g = f["streams"][name]
            start = float(g.attrs.get("start_time", 0.0))
            starts.append(start)
            ends.append(start + g["data"].shape[1] / float(g.attrs["fs"]))
    return max(starts), min(ends)


def block_flags(h5_path, streams) -> dict:
    """
    Reads what clean_dbs flagged in the recording, without changing anything
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    streams: the stream names whose saturation tables to read (block_streams' keys)
    Returns: {"saturation": a list of {"stream", "channel" (its name as to_mne gives it), "start", "end"} (s), one per
                 stretch where a channel sat flat at the amplifier's rail (flags/saturation_<stream>),
              "gaps": the times (s) where a BrainVision recording restarted after missing data (flags/new_segments rows
                 with is_gap 1; TDT files have none)}
    A stream without a saturation table gives no entries. A channel number that isn't in the stream keeps its number
    Raises errors.FlagTableUnreadable (E116) if the file has no /flags group, or a table lacks a column or has columns
        of different lengths (a broken file would otherwise stop with a bare h5py error, or lose rows quietly)
    """
    out = {"saturation": [], "gaps": []}

    def columns(table, key, names):
        #every column present and the same length, or E116
        missing = [c for c in names if c not in table]
        if missing:
            raise errors.FlagTableUnreadable(f"flags/{key} has no {missing} column(s)")
        values = [table[c][:] for c in names]
        if len({len(v) for v in values}) > 1:
            raise errors.FlagTableUnreadable(f"flags/{key}'s columns {names} have different lengths "
                                             f"{[len(v) for v in values]}")
        return values

    with h5py.File(h5_path, "r") as f:
        if "flags" not in f:
            raise errors.FlagTableUnreadable(f"{Path(h5_path).name} has no /flags group (cleaned before version 7?)")
        flags = f["flags"]
        for name in streams:
            key = f"saturation_{name}"
            if key not in flags:
                continue
            channel_col, start_col, end_col = columns(flags[key], key, ["channel", "start", "end"])
            g = f["streams"][name]
            standard, _ = _stream_names(g, name)
            #clean_dbs stores the channel's number from the stream's "channels" list (1, 2, ... on TDT)
            numbers = list(g["channels"][:]) if "channels" in g else list(range(1, len(standard) + 1))
            for channel, start, end in zip(channel_col, start_col, end_col):
                label = standard[numbers.index(channel)] if channel in numbers else str(int(channel))
                out["saturation"].append({"stream": name, "channel": label, "start": float(start), "end": float(end)})
        if "new_segments" in flags:
            times, is_gap = columns(flags["new_segments"], "new_segments", ["time", "is_gap"])
            out["gaps"] = [float(t) for t, gap in zip(times, is_gap) if gap == 1]
    return out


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
    kinds = stream_types(h5_path)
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


def group_sizes_logged(times, counts) -> bool:
    """
    True when a pulse table logs a group size (count >= 1) on every row, as TDT's CntA store does, leaving out a row at
    exactly t = 0: TDT sometimes logs a pulse there that isn't real, which Sarah drops (preprocess.m:216-221), and the
    older UH blocks (uh3001, uh3006) have no CntA row for it (count -1 in the cleaned file). A BrainVision table has
    -1 on every row. False for an empty table, or counts that don't line up with the times
    Example: times [0, 10.80, 10.83], counts [-1, 2, 2] gives True; counts [-1, -1, -1] gives False
    """
    times, counts = np.asarray(times), np.asarray(counts)
    if len(times) == 0 or len(counts) != len(times):
        return False
    rows = counts[1:] if times[0] == 0 else counts
    return bool(len(rows) and np.all(rows >= 1))


def segment_block(h5_path, leads_in_place, profile="stage1", contacts=(2, 3, 4), cut=None):
    """
    Lays out one stage 1 increment block before any signal is loaded: which streams to read, which lead is stimulated,
    the three stim-contact segments, the rest window, and the channels to leave out. Sarah's preprocess.m up to where
    she cuts the data (preprocess.m:79-98 which leads exist, 228-243 which lead is stimulated, 248-249 and 361 the
    segments, 364-390 rest).
    It refuses a profile with no cable moves and a pulse table without a group size per pulse (BrainVision), but
    otherwise trusts the caller on what kind of block this is. It assumes the cable went to contact 2, then 3, then 4 of
    the stimulated lead in the order contacts gives (2, then 3, then 4 by default), and it can't tell when that isn't
    so: any TDT block with one pause over 3 s fewer than it has contacts (not counting one right after the first pulse)
    comes back as one segment per contact. run_block passes the block table's stim_contacts.
    A pulse logged at exactly t = 0 is taken out before the split, as she does (preprocess.m:216-221): TDT sometimes
    logs one there that isn't real.
    Input:
    h5_path: a cleaned h5 file from clean_dbs (stage 1, TDT)
    leads_in_place: how many DBS leads were in the brain during this block, 1 or 2. It comes from the clean_dbs block
        table (blocks.csv, column leads_in_place). The caller reads it and passes it in as a number, so this toolbox
        doesn't need clean_dbs
    profile: the PROFILES entry this block runs under (default "stage1"). Its block_split must be "cable_moves", and
        its pulse_rows says which rows of the stim table count ("all" for stage 1, as she uses every pulse)
    contacts: the stimulated contacts in the order they were stimulated, from the block table's stim_contacts (default
        (2, 3, 4); a retake that redid some contacts lists those, e.g. (4,) or (3, 4)). Passed to split_by_stim_contact.
        None: the table lists none. A file with a ChnA store (stim_store; the switching headstage of uh3002 and
        uh3003, which switches without a cable pause) is split by it (split_by_store), as hers, and contacts listed
        must be the store's; a file without one needs contacts
    cut: None, or her hand cut from blocks.hand_fix's "rows": {"end": "first" or "last", "n", "of"}. The n rows at that
        end of the pulse table, counted after a pulse at exactly t = 0 is taken out (as hers), go before the split and
        into no segment; the table must have "of" rows then, the length her row numbers are for, and a first cut must
        end at a pause over 3 s (both of hers do: a short run before the cable move). A segment that borders cut rows
        stops 10 us before the first of them, or starts 10 us after the last, so no cut pulse is inside its data window
        and its own last epoch (to 0.1 ms before the next pulse) still fits
    Returns: a dict with
        "streams": {stream name: type} from block_streams, e.g. {"ecos": "lfp", "emgg": "emg"}
        "leads": the leads in place, written the way the rereference functions take them: ["lead1"] or ["lead1", "lead2"]
        "stim_lead": the lead being stimulated, as the number 1 or 2 (what mark_bad_stim_contact takes). The measures
            table wants it as text: f"lead{stim_lead}" gives the "lead1" or "lead2" that erna.select_erna_signals reads
        "absent_channels": the channel names of a lead that isn't in the brain yet: lead2_c1 to lead2_c8 with one lead
            in place, an empty list with two. Give them to drop_absent_lead once the signal is loaded
        "segments": {"stim2": {...}, "stim3": {...}, "stim4": {...}}, one dict per stim contact (one per entry of
            contacts, named f"stim{contact}"), with
            "name": "stim2", "stim3" or "stim4" (or "stim1" ... for other contacts)
            "t1", "t2": the segment's data window in s (first pulse - 2 ms to last pulse + 50 ms)
            "pulses": that contact's rows in the file's stim table (/stim), counted from 0. The same rows pick its
                pulses out of the table's time, count, period_ms and voice columns, and out of the labels
                classify_pulses makes from those columns. Unconfirmed pulses are counted too. TDT has none, and if a
                block did, to_mne would leave them out of its "stim" marks and label_pulses would stop with a count error
            "stim_lead": the same number as above, so one segment carries what mark_bad_stim_contact needs:
                mark_bad_stim_contact(raw, segment["name"], segment["stim_lead"]), on the lfp Raw of a stim segment
            "stim_contact": the stimulated contact's channel name, e.g. "lead1_c2"
            "saturated": clean_dbs's saturation stretches overlapping the window (block_flags), on channels of the leads in
                place and the other streams read; each also gives a SaturatedChannels warning (W102)
            "gaps": recording restarts inside the window (BrainVision only), each also a RecordingGap warning (W103)
        "dropped_streams": {stream name: type} of the streams block_streams leaves out (audio, microelectrode ...)
        "rest": (t1, t2) of the rest window in s, or None if there isn't enough time before the first pulse, or an
            impedance check is logged outside the lead recording (with a RestNotUsable warning, W101). It ends before
            the first pulse logged, cut or not
        "cut_rows": the stim-table rows the cut left out (counted from 0, as "pulses"), empty without a cut
    Raises errors.HandFixNotBuilt (E120) when a cut is given and the pulse table hasn't the length her rows are for,
        errors.WrongProfile (E105) for a profile whose block_split isn't "cable_moves" (stage 2 and cortical
        stimulation have no cable moves to split on) and for a pulse table without a group size on every row (a
        BrainVision file passed as stage 1), errors.UnknownProfile or SettingNotChosen from setting(),
        errors.FlagTableUnreadable (E116) from block_flags, ValueError if leads_in_place isn't 1 or 2. The errors of stim_times, split_by_stim_contact, rest_window,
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
        - more pauses than contacts - 1 is an error here (E110 through run_block); she uses the first 2 and calls the
          rest stim4 (preprocess.m:361).
        - the block table's contacts name the segments; hers are always stim2, stim3 and stim4, with blocks that
          stimulated other contacts handled by hand (preprocess.m:255-357; see split_by_stim_contact)
        - runs of very different size give a warning (split_by_stim_contact). Hers says nothing
        - rest is skipped, with a warning, when an impedance check is logged outside the recording. Hers has no check
    Not done here: her skip of a block with fewer than 4 lead contacts left (preprocess.m:195-201; run_block's front
    does it, E303), the switching
    headstage of uh3002 and uh3003 (its contact changes are on the ChnA store, not in pauses), blocks split across
    files, and her hand fixes inside a file (for example the first 47 events of one uh3014 block, the first 25 of one
    uh3004 block and the last 16 of one uh3015 block).
    Those need the signal or the case tables and come with run_block and the overrides
    Run on real data: uh3021 increment1 depth1 only (the one cleaned file on the laptop). Not run on a second-lead
    block, a switching-headstage block or a split block. UG has no increment blocks. Stage 2 (BrainVision) doesn't use
    this function: its leads are externalized, with no cable moves to split on. Crosstalk and the other protocols
    aren't covered either, and nothing here stops one being passed in
    """
    #0 the profile: only a family whose stim cable moves between contacts can be split this way. Checked first, so a
    #cortical-stimulation recording can't come back as stim2, stim3 and stim4
    split = setting(profile, "block_split")
    if split != "cable_moves":
        raise errors.WrongProfile(f"segment_block splits a block at cable moves, and the {profile} profile's block_split "
                                  f"is {split!r}")
    confirmed_only = _confirmed_only(profile)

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
    #the profile's pulse_rows: stage 1 takes "all", which keeps every row of the stim table, so the row numbers in each
    #segment are rows of that table and line up with its other columns. TDT pulses are all confirmed anyway, and Sarah
    #uses every pulse too. A profile that takes only confirmed rows would need those rows mapped back (not needed yet)
    if confirmed_only:
        raise errors.WrongProfile(f"the {profile} profile keeps confirmed pulses only, and segment_block needs every "
                                  "row of the stim table to number its segments")
    times = stim_times(h5_path, confirmed_only=False)
    #the cable-move split is for TDT increment blocks, whose pulse table logs each pulse's group size (count). A
    #BrainVision table has count -1 on every row: a cortical-stimulation file with two long pauses between trains would
    #otherwise come back as stim2, stim3 and stim4
    with h5py.File(h5_path, "r") as f:
        counts = f["stim"]["count"][:] if "count" in f["stim"] else np.array([])
    if len(times) and not group_sizes_logged(times, counts):
        raise errors.WrongProfile(f"{Path(h5_path).name}'s pulse table has no group size (count) on "
                                  f"{int(np.sum(counts < 1)) if len(counts) == len(times) else len(times)} of its "
                                  f"{len(times)} rows, as a BrainVision recording's doesn't: it can't be split as a "
                                  f"{profile} increment block")
    #TDT sometimes logs a pulse at exactly t = 0 that isn't real. Sarah removes it before she looks for pauses
    #(preprocess.m:216-221). skip is 1 when there is one, otherwise 0, and times[skip:] is the table without it
    skip = 1 if len(times) > 0 and times[0] == 0 else 0
    #her hand cut (blocks.hand_fix): n rows off one end, counted as hers after the t = 0 pulse is out. first = where
    #the split's rows start in the stim table, kept = how many rows it sees
    first, kept, cut_rows = skip, len(times) - skip, np.zeros(0, dtype=int)
    if cut is not None:
        if kept != cut["of"]:
            raise errors.HandFixNotBuilt(f"{Path(h5_path).name}: her cut of the {cut['end']} {cut['n']} rows is for a "
                                         f"pulse table of {cut['of']} rows (without a pulse at t = 0), and this one "
                                         f"has {kept}", next_step="check the cut against this file's pulse table "
                                         "before running it (tables/hand_fixes.csv)")
        if cut["end"] == "first":
            cut_rows = np.arange(skip, skip + cut["n"])
            first = skip + cut["n"]
            #her first cuts take off a short run before a cable pause (uh3004, uh3014): one row too few or too many
            #would leave a stray pulse in, or a real one out, without the split noticing
            if first < len(times) and not times[first] - times[first - 1] > 3.0:
                raise errors.HandFixNotBuilt(f"{Path(h5_path).name}: her cut of the first {cut['n']} rows doesn't end "
                                             f"at a pause over 3 s (the pulses on either side are "
                                             f"{(times[first] - times[first - 1]) * 1000:.2f} ms apart)",
                                             next_step="check the cut against this file's pulse table before "
                                             "running it (tables/hand_fixes.csv)")
        else:
            cut_rows = np.arange(len(times) - cut["n"], len(times))
        kept -= cut["n"]
    store = stim_store(h5_path)
    if store is not None: #the contact logged with each pulse splits the block; listed contacts must match it
        runs = split_by_store(times[first:first + kept], store[first:first + kept], contacts=contacts)
    elif contacts is None:
        raise ValueError(f"{Path(h5_path).name}: no stim contacts were given and the file has no ChnA store")
    else:
        runs = split_by_stim_contact(times[first:first + kept], contacts=contacts)

    #3 which streams the next steps load (the lfp one holds the leads and the ECoG strips), and the ones left out
    streams = block_streams(h5_path)
    dropped = {name: kind for name, kind in stream_types(h5_path).items() if name not in streams}

    #4 rest window: starts 9 s after the last impedance check (or 1 s in), ends 0.5 s before the first pulse. An
    #impedance time outside the lead recording gives no rest and a W101 warning (rest_window)
    #(the flags are read first: a file without /flags stops here with E116, not in impedance_times with a KeyError)
    flags = block_flags(h5_path, streams)
    span = recording_span(h5_path, [name for name, kind in streams.items() if kind == "lfp"])
    rest = rest_window(times, impedance_times(h5_path), recording=span)

    #5 one dict per segment, so the next steps read each value by name and not by its position in a tuple
    segments = {}
    #"for name, (t1, t2, idx) in ..." unpacks the key and the 3 values of the tuple in one go
    for name, (t1, t2, idx) in runs.items():
        #idx + first: the split counted its rows without the t = 0 pulse and the first cut rows, so add them back to
        #get rows of the stim table
        rows = idx + first
        #a cut pulse right after the segment's last one stays out of its window (uh3015 increment1_depth6's first cut
        #pulse comes 49.99 ms after its last kept one, inside the 50 ms tail)
        #10 us: before the cut pulse's sample, and after the end of the last kept pulse's epoch (0.1 ms before it)
        after = cut_rows[cut_rows > rows[-1]]
        if len(after):
            t2 = min(t2, times[after[0]] - 0.00001)
        before = cut_rows[cut_rows < rows[0]]
        if len(before):
            t1 = max(t1, times[before[-1]] + 0.00001)
        segments[name] = {"name": name, "t1": t1, "t2": t2, "pulses": rows, "stim_lead": stim_lead,
                          "stim_contact": stim_contact(name, stim_lead)}
        #clean_dbs's flags inside the window: reported, the signal is kept. A lead that isn't in place is left out
        saturated = [hit for hit in flags["saturation"]
                     if hit["start"] < t2 and hit["end"] > t1 and hit["channel"] not in absent_channels]
        gaps = [t for t in flags["gaps"] if t1 < t < t2]
        segments[name].update(saturated=saturated, gaps=gaps)
        if saturated:
            channels = sorted({hit["channel"] for hit in saturated})
            errors.warn(errors.SaturatedChannels, f"{name}: {len(saturated)} flat stretch(es) flagged as saturated "
                        f"on {channels}")
        if gaps:
            errors.warn(errors.RecordingGap, f"{name}: the recording restarted after missing data at "
                        f"{', '.join(f'{t:.3f}' for t in gaps)} s, inside the segment")

    return {"streams": streams, "dropped_streams": dropped, "leads": leads, "stim_lead": stim_lead,
            "absent_channels": absent_channels, "segments": segments, "rest": rest, "cut_rows": cut_rows}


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
    try:
        dbs_bipolar = dbs_rereference(raw, leads).pick("dbs")
    except ValueError as error: #no lead has a single usable pair
        raise errors.NoUsablePair(str(error)) from error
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


def block_labels(h5_path, profile="stage1", drop_rows=(), doubled=False):
    """
    Names every pulse of a block's stim table with its condition, with the labeller the profile names
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    profile: the PROFILES entry the block runs under (default "stage1", whose labeller is "count_period":
        pulses.classify_pulses on each row's count and period)
    drop_rows: stim-table rows to leave out before labelling (segment_block's "cut_rows": her hand cut takes them out
        of her table before her pulse walk, so they don't border the rows that stay); they get ""
    doubled: True for the patients whose stimulator periods were doubled (conditions.is_doubled: uh3001, uh3006). Their
        stimulator logged half the real gap of each pair and burst: a pair logged 0.25 ms apart fires 0.49 ms apart,
        a burst logged at 7.68 ms fires every 15.36 ms. Her code reads those gaps from the pulse times with a table of
        its own (parse.m:244-320: pp1_2 = 0.392 ms + 0.1, bursthf_2 = 15.360). Here every row's logged period is
        doubled before labelling, so the groups check out against the times and are named by the gap delivered
        ("paired_0.50_1", "paired_30.76_1"). Without it every pair and burst of these patients is left unlabeled and
        only their singles are averaged. On the 19 uh3001 and uh3006 increment blocks, doubling the singles' periods
        too changes no label (every pulse is labeled), and it lets a single be checked against the gap it fires at
    A pulse at exactly t = 0 is left out ("" label), as segment_block leaves it out of every segment
    Returns: (times, labels): the stim table's time column in s and one label per row ("single", "paired_0.45_1",
        "burst_3", ... or "" for a pulse it can't name or a dropped row). Every row, confirmed or not, so the rows line up with
        segment_block's segment["pulses"]
    Raises errors.WrongProfile (E105) for a labeller that isn't written yet (stage 2's "dat_gaps", the cortical
        "trains"), errors.SettingNotChosen (E104) for one nobody has chosen, errors.NoPulseLabels (E202) if no pulse gets
        a label (a BrainVision table passed as stage 1, for example), KeyError if the file has no stim table
    Never falls back to another labeller (pulses.label_by_timing): which one runs is the profile's choice
    classify_pulses warns about each group it can't name; those warnings come through, and average_conditions counts
    the blank labels in each segment
    """
    labeller = setting(profile, "labeller")
    if labeller != "count_period":
        raise errors.WrongProfile(f"the {profile} profile's labeller is {labeller!r}, which isn't written yet")
    with h5py.File(h5_path, "r") as f:
        if "stim" not in f:
            raise KeyError(f"{h5_path} has no stim table (cleaned with an old clean_dbs version?)")
        s = f["stim"]
        times, counts, periods = s["time"][:], s["count"][:], s["period_ms"][:]
        voices = s["voice"][:] if "voice" in s else None
    if doubled:
        periods = periods * 2
    keep = np.ones(len(times), dtype=bool)
    keep[np.asarray(drop_rows, dtype=int)] = False
    #TDT's pulse at exactly t = 0 isn't real: Sarah removes it (preprocess.m:216-221), and segment_block puts it in no
    #segment. Out before labelling too, so it can't border a real pulse
    if len(times) and times[0] == 0:
        keep[0] = False
    kept = classify_pulses(counts[keep], periods[keep], times[keep], voices=None if voices is None else voices[keep])
    labels = [""] * len(times)
    for row, label in zip(np.flatnonzero(keep), kept):
        labels[row] = label
    if len(labels) and not any(labels):
        raise errors.NoPulseLabels(f"none of the {len(labels)} pulses in {Path(h5_path).name} could be named from "
                                   "its count and period")
    return times, labels


def _check_profile_lead_in(profile: str) -> None:
    #the profile's epoch start must be the one the steps are written for (epoch.LEAD_IN_S): t0_ms is where the
    #setting lives, and the steps can't run another start yet
    t0_ms = setting(profile, "t0_ms")
    if not (isinstance(t0_ms, (int, float)) and abs(t0_ms + LEAD_IN_S * 1000) < 1e-9):
        raise errors.EpochStartMismatch(f"the {profile} profile starts its epochs at t0_ms = {t0_ms!r}; averaging, "
                                        f"de-artifacting and post-processing are written for {-LEAD_IN_S * 1000:g} ms")


def _saturated_epochs(segment: dict, seg_times, seg_labels, pair_tail, fs: float) -> dict:
    #{condition: (epochs overlapping a saturation stretch, their channels)} for the conditions with any. An epoch
    #runs from LEAD_IN_S before its pulse to its condition's window end, on the same time axis as the flags. Only
    #epochs inside the segment's data window count (MNE drops the others, so they aren't in the average), and the
    #overlap test is one sample wider each side, as MNE rounds the epoch's ends to samples
    stretches = segment.get("saturated", [])
    if not stretches:
        return {}
    with warnings.catch_warnings(): #condition_windows' own warnings already came from average_segment
        warnings.simplefilter("ignore")
        windows = condition_windows(seg_times, seg_labels, pair_tail=pair_tail)
    hits = {}
    for t, label in zip(seg_times, seg_labels):
        if label not in windows:
            continue
        start, end = t - LEAD_IN_S, t + windows[label]
        if start < segment["t1"] - 1 / fs or end > segment["t2"] + 1 / fs:
            continue #past the data: dropped from the average
        channels = {s["channel"] for s in stretches if s["start"] < end + 1 / fs and s["end"] > start - 1 / fs}
        if channels:
            n, seen = hits.get(label, (0, set()))
            hits[label] = (n + 1, seen | channels)
    return {label: (n, sorted(channels)) for label, (n, channels) in sorted(hits.items())}


def average_conditions(outputs: dict, segment: dict, times, labels, study_id: str, profile: str = "stage1") -> dict:
    """
    Averages every condition of one segment, in every signal version preprocess_segment made: Sarah's parse.m for one
    stim contact (parse.m:242-430 in her current copy). The epochs run from 2 ms before each pulse to just before the
    next (epoch.condition_windows); each epoch loses its own mean, then the average loses its mean about 2 to 4 ms after
    the pulse (epoch.average_condition, open question Q6)
    Input:
    outputs: preprocess_segment's dict, {"dbs_bipolar": Raw, "dbs_commonavg": Raw, ..., "emg": Raw or None}. A None
        output (no usable ECoG or EMG) is skipped
    segment: segment_block's dict for this segment (its "pulses" rows are used)
    times, labels: block_labels' result for the whole block
    study_id: e.g. "uh3021". uh3001 and uh3006 had doubled stimulator periods, so their pairs keep a fixed tail after the
        second pulse (conditions.is_doubled, conditions.doubled_pair_tail)
    profile: the PROFILES entry; its t0_ms must be -2 (epoch.LEAD_IN_S), the start every later step counts from
    Returns: {"averages": {output name: {condition: MNE Evoked}}, "counts": {output name: {condition: (labelled,
        averaged)}}, "saturated": {condition: (epochs overlapping a stretch in segment["saturated"], their channels)},
        empty when segment_block found no saturation in the window (or the segment has no "saturated" entry)}
        "counts" has every condition named in the segment (second pulses of pairs aside, as they sit in the first
        pulse's epoch), per output: how many of the segment's pulses carry its label and how many were averaged.
        Fewer are averaged when an epoch runs past the end of the output's data, none when a condition gets no window
        (its pulses all come last or before a pause) or its average can't be used (then it isn't in "averages")
    Warns errors.SaturatedEpochs (W403) for conditions with epochs overlapping a saturation stretch (still averaged),
        errors.UnlabelledPulses (W201) with the number of the segment's pulses that have no label (left out),
        errors.EpochsDropped (W401) naming each output and condition that averaged fewer pulses than it labels (MNE's
        own "too close to the edge" warnings are replaced by that one), errors.UnusableAverage (W402) for an average
        with no epochs or with NaN in it, which is left out
    Raises errors.EpochStartMismatch (E401) for a profile whose t0_ms isn't -2,
        errors.NoPulseLabels (E202) if none of the segment's pulses has a label, errors.PulseLabelMismatch (E201)
        if an output's pulse marks aren't the segment's pulses (a different count, from label_pulses, or the same
        count at different times), ValueError if outputs holds no signal at all
    Differences from Sarah's code:
        - she gives a pair or burst that ends a segment a fixed length (249.98 ms after a burst, 49.89 ms after a
          pair's second pulse, current parse.m:196-199, 259-263) and always skips the last pulse of the segment's last
          plain burst (parse.m:391-392), even when data follows it. Here a condition's window comes from its next
          pulse, and an epoch that runs past the output's data is dropped by MNE and counted. The two agree on uh3021
          (its last burst_10 is the segment's last group, and its 250 ms window runs past the last pulse + 50 ms), but
          a segment whose last burst isn't its last group keeps that burst_10 here. Garrett chose this over her rule on
          2026-12-08
        - each condition's epochs share its shortest window (see epoch.condition_windows)
    Run on real data: uh3021 increment1 depth1 stim2 (lengths in the test), and through run_block on the 200 UH
    increment blocks and uh3001 increment1 depth1 (doubled periods, 2026-12-15). Stage 2 and cortical stimulation stop
    earlier, at block_labels
    """
    _check_profile_lead_in(profile)
    #epoch.average_condition's baseline is her 4 to 6 ms from the epoch start, written into it: a profile can't set
    #another yet, and a setting the code doesn't follow would put the wrong window in the block's provenance
    baseline_ms = setting(profile, "average_baseline_ms")
    if not (isinstance(baseline_ms, (tuple, list)) and tuple(baseline_ms) == (4.0, 6.0)):
        raise errors.WrongProfile(f"profile {profile!r} sets average_baseline_ms = {baseline_ms!r}; "
                                  "epoch.average_condition subtracts the "
                                  "mean of 4 to 6 ms from the epoch start, and that window isn't an argument yet")
    if not any(raw is not None for raw in outputs.values()):
        raise ValueError("outputs holds no signal (every entry is None): nothing to average")
    rows = np.asarray(segment["pulses"])
    seg_times = np.asarray(times, dtype=float)[rows]
    seg_labels = [labels[i] for i in rows]
    #fails loudly: nothing to average. Checked here too, as a segment can be all blank in a block that isn't
    if not any(seg_labels):
        raise errors.NoPulseLabels(f"none of this segment's {len(seg_labels)} pulses has a label")
    blank = sum(1 for label in seg_labels if label == "")
    if blank:
        errors.warn(errors.UnlabelledPulses, f"{blank} of this segment's {len(seg_labels)} pulses have no label and "
                                             "are left out of the averages")
    pair_tail = conditions.doubled_pair_tail if conditions.is_doubled(study_id) else None

    averages = {}
    for name, raw in outputs.items():
        if raw is None:
            continue
        #label_pulses checks the count of pulse marks. Check their times too, so the same number of different pulses
        #(another voice, or rows from another segment) can't take these labels. Marks count from the Raw's first sample,
        #which to_mne puts at most one sample before the segment's t1
        marks = np.asarray(raw.annotations.onset)[np.asarray(raw.annotations.description) == "stim"]
        if len(marks) == len(seg_times):
            off = np.abs((marks - marks[0]) - (seg_times - seg_times[0])).max() if len(marks) else 0.0
            start = abs(marks[0] - (seg_times[0] - segment["t1"])) if len(marks) else 0.0
            sample = 1 / raw.info["sfreq"]
            if off > sample or start > 2 * sample:
                raise errors.PulseLabelMismatch(f"{name}'s pulse marks aren't at this segment's pulse times (up to "
                                                f"{max(off, start) * 1000:.3f} ms apart), so the labels would land on "
                                                "the wrong pulses")
        #MNE drops an epoch that runs past the data, and make_epochs warns once per condition. Those are counted below
        #instead, once for the segment
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*too close to the edge of the Raw.*")
            averages[name] = average_segment(raw, seg_times, seg_labels, pair_tail=pair_tail)

    #an average with no epochs, or a window too short for the 4-6 ms baseline, comes back as NaN: left out, with W402
    unusable = []
    for name, by_condition in averages.items():
        for condition in list(by_condition):
            evoked = by_condition[condition]
            if evoked.nave == 0 or not np.all(np.isfinite(evoked.data)):
                unusable.append(f"{name} {condition}")
                del by_condition[condition]
    if unusable:
        errors.warn(errors.UnusableAverage, f"left out, no epochs or NaN in the average: {', '.join(unusable)}")

    #Counter counts how many times each label appears. A pair's second pulse is averaged inside its first's epoch
    labelled = Counter(label for label in seg_labels if label and _pair_position(label) != 2)
    counts = {name: {condition: (n, by_condition[condition].nave if condition in by_condition else 0)
                     for condition, n in labelled.items()}
              for name, by_condition in averages.items()}
    short = [f"{name} {condition} {c[1]} of {c[0]}" for name, by_condition in counts.items()
             for condition, c in sorted(by_condition.items()) if c[1] < c[0]]
    if short:
        errors.warn(errors.EpochsDropped, f"averaged fewer pulses than labelled: {'; '.join(short)}")
    #epochs that overlap clean_dbs's saturation flags: counted and reported, still averaged
    fs = next(raw for raw in outputs.values() if raw is not None).info["sfreq"]
    saturated = _saturated_epochs(segment, seg_times, seg_labels, pair_tail, fs)
    if saturated:
        errors.warn(errors.SaturatedEpochs, "epochs overlapping a saturated stretch: " + "; ".join(
            f"{condition} {n} on {channels}" for condition, (n, channels) in saturated.items()))
    return {"averages": averages, "counts": counts, "saturated": saturated}


def pair_gaps(segment: dict, times, labels) -> dict:
    """
    Each pair condition's gap, measured from the pulse times, not read from its name
    Input:
    segment: segment_block's dict for one segment (its "pulses" rows are used)
    times, labels: block_labels' result for the whole block
    Returns: {pair condition: gap in s}, e.g. {"paired_0.45_1": 0.00045056, ...}: the median, over the segment's pairs
        of that condition, of second pulse - first pulse. The name holds the logged period rounded to 0.01 ms, which
        at 50 kHz can be a sample off (a 0.36 ms pair named paired_0.4 is 20 samples, not 18)
    Raises ValueError if a pair's first pulse isn't followed by its second in the table (label_pulses and
        condition_windows refuse that too), or if the second pulse isn't in this segment
    Sarah's code uses the parsed isi (gap - 0.1 ms) of the condition's first pair (parse.m:251), rounded to a sample on
    her rounded sample rate (postprocess.m:316-317). The median counts every labelled pair, including one whose epoch
    was dropped at the segment's edge
    """
    times = np.asarray(times, dtype=float)
    found = {}
    in_segment = set(np.asarray(segment["pulses"]).tolist())
    for i in np.asarray(segment["pulses"]):
        label = labels[i]
        if label and _pair_position(label) == 1:
            if i + 1 >= len(labels) or labels[i + 1] != label[:-1] + "2":
                raise ValueError(f"row {i} ({label}) isn't followed by its second pulse in the stim table")
            if i + 1 not in in_segment:
                raise ValueError(f"row {i} ({label}) has its second pulse in another segment")
            found.setdefault(label, []).append(times[i + 1] - times[i])
    return {label: float(np.median(gaps)) for label, gaps in found.items()}


def prepare_raw_pair(pair, single, gap_s: float, fs: float):
    """
    The not-de-artifacted version of one pair condition: the single-pulse average subtracted, then shifted back by the
    pair's gap, so what's left is the second pulse's artifact and response, starting at its stim like every other
    condition. Sarah's postprocess.m:316-358 (current copy), which feeds her not-de-artifacted branch. The same
    arithmetic as deartifact.raw_template, which builds the template from the refractory pair this way
    Input:
    pair: the pair's average, channels x time (e.g. average_conditions' ["paired_2.89_1"].data)
    single: the single-pulse average, same channels in the same order
    gap_s: the pair's gap, onset to onset, in s (pair_gaps)
    fs: sampling rate in Hz
    Returns: channels x (the shorter input's length - deartifact.gap_samples(gap_s, fs), MATLAB's round) samples
    Raises ValueError if gap_s isn't a positive number or leaves no samples
    Differences from Sarah's code:
        - the shift is round(gap * fs) samples. With r = round(isi * fs) and isi = gap - 0.1 ms (about 4.9 samples),
          she starts at MATLAB sample r + 6 when r >= 10 and r - 6 below that (postprocess.m:349-353), so she drops
          r + 5 or r - 7 samples. r + 5 is the gap on uh3021's pairs (22, 47, 94 and 751 samples). For the patients
          before uh3005, whose shortest pair has isi 0.146 ms (r = 7), she drops 0 samples where the gap is 12 (her
          bug), and r <= 6 would be an invalid index in hers
        - her crosstalk lines (postprocess.m:354-355) can't run (they sit under the increment test), and ordinary
          crosstalk blocks skip her pair subtraction. Crosstalk blocks are refused before this here
    """
    #fails loudly: a NaN or zero gap would round to nonsense, and a gap as long as the epoch leaves nothing to keep
    if not (np.isfinite(gap_s) and gap_s > 0):
        raise ValueError(f"the pair's gap must be a positive number of seconds, not {gap_s}")
    if gap_samples(gap_s, fs) >= min(pair.shape[1], single.shape[1]):
        raise ValueError(f"a {gap_s * 1000:.2f} ms gap is as long as the averages ({min(pair.shape[1], single.shape[1])} "
                         "samples): nothing is left after the shift")
    return raw_template(single, pair, gap_s, fs)


def raw_conditions(averages: dict, gaps: dict, fs: float):
    """
    One output's conditions as Sarah's not-de-artifacted branch takes them, with each condition's own artifact peaks
    for trimming. Singles, bursts and probes are used as they are; pairs go through prepare_raw_pair. Only DBS and ECoG
    rows, as in deartifact_segment: a shifted pair's time axis can't hold an unshifted EMG row (her code skips EMG pairs
    here too, postprocess.m:318)
    Input:
    averages: one output's {condition: MNE Evoked} from average_conditions (it needs "single" if it holds any pair)
    gaps: pair_gaps' result for the segment
    fs: sampling rate in Hz
    Returns: (conditions, peaks)
        conditions: {condition: MNE Evoked}, DBS and ECoG rows, starting 2 ms before the stim (pairs: the second
            pulse's stim)
        peaks: {condition: one peak per channel}, where each channel's artifact peak sits in Sarah's alignment window,
            measured the way deartifact_segment measures the data's peak before it moves it (samples from the window
            start, counted from 0). Give these to postprocess.trim_to_artifact: nothing in this branch is moved, so
            each condition is trimmed on its own peak, as Sarah does
    Raises errors.EpochStartMismatch (E401) if an average doesn't start 2 ms before its pulse at fs, KeyError naming
        a pair with no gap in gaps, ValueError if averages is empty, if a pair is present but
        "single" isn't, or if the conditions don't share one channel list (rows are matched by position)
    Differences from Sarah's code: her not-de-artifacted branch also carries EMG singles and bursts through, trimmed at
    the stim (postprocess.m:443-444). EMG isn't measured, so here it stays in average_conditions' output unchanged
    """
    if not averages:
        raise ValueError("no conditions to prepare")
    #the peaks and the trim count samples from a start 2 ms before the stim
    check_lead_in(averages, fs, "raw_conditions")
    channel_list = next(iter(averages.values())).ch_names
    for name, evoked in averages.items():
        if evoked.ch_names != channel_list:
            raise ValueError(f"{name}'s channels differ from the first condition's: the pair and single rows would "
                             "be subtracted out of step")
    if any(name.startswith("paired_") for name in averages) and "single" not in averages:
        raise ValueError("pairs need the single-pulse average to subtract, and this output has no 'single'")
    picks = mne.pick_types(next(iter(averages.values())).info, dbs=True, ecog=True, exclude=[])
    info = mne.pick_info(next(iter(averages.values())).info, picks)
    single = averages["single"].data[picks] if "single" in averages else None
    conditions, peaks = {}, {}
    for name, evoked in averages.items():
        data = evoked.data[picks]
        if name.startswith("paired_"):
            if name not in gaps:
                raise KeyError(f"no measured gap for {name}: pass pair_gaps for this segment")
            data = prepare_raw_pair(data, single, check_gap(name, gaps[name], fs), fs)
        conditions[name] = mne.EvokedArray(data, info, tmin=evoked.tmin, nave=evoked.nave, comment=name)
        #_measure_shift(x, x) returns x's own peak with the same smoothing, window and finder deartifact uses
        peaks[name] = np.array([_measure_shift(row, row, fs)[1] for row in data])
    return conditions, peaks



#the short epochs postprocess.choose_detrend gives her simpler detrend rule (it holds the list itself)
_CHOOSE_DETREND_SHORT = tuple(f"burst_{k}" for k in range(1, 10))


def _left_out_rows(averages: dict, names: list) -> dict:
    """{channel: reason} for the DBS and ECoG rows that are NaN, infinite or flat in any condition's average"""
    reasons = {}
    for condition, evoked in averages.items():
        data = evoked.copy().pick(names).data
        for row, channel in zip(data, names):
            if not np.all(np.isfinite(row)):
                reasons.setdefault(channel, []).append(f"{condition} has NaN or infinite values")
            elif np.ptp(row) == 0:
                reasons.setdefault(channel, []).append(f"{condition} is flat")
    return {channel: "; ".join(why) for channel, why in reasons.items()}


def _location(channel: str) -> str:
    """
    The lead or ECoG strip a channel comes from, read from its name: "lead1" for lead1_c4-lead1_c3 or lead1_c3-avg,
    "ecog_a" for ecog_a2-ecog_a1 or ecog_a2-avg. "" for a name of neither kind (those rows stay one group)
    """
    match = re.match(r"(lead\d+)_|(ecog_[a-z]+?)\d", channel)
    return (match.group(1) or match.group(2)) if match else ""


def _without_nan_tail(signal, times):
    """
    One row without the NaN tail _finish_condition gives a lead or strip that ends earlier than another, so it is
    measured over its own samples, as hers. A row that is NaN throughout (left out, with its reason) stays as it is
    """
    kept = np.flatnonzero(~np.isnan(signal)) #NaN only: an infinite value is a fault the measures refuse, not padding
    if len(kept) == 0:
        return signal, times
    return signal[:kept[-1] + 1], times[:kept[-1] + 1]


def _finish_condition(data, peaks, fs, condition, types, deartifacted, crop_ms, groups=None):
    """
    postprocess.postprocess_condition, one channel at a time inside a guard: a channel postprocess_channel refuses
    (e.g. flat after the trim) becomes a NaN row with its reason instead of stopping the condition.
    groups: one label per row (e.g. _location's lead or strip), or None for one group. Each group is trimmed and cropped
        on its own, as Sarah's postprocess.m:424-465 cuts each location's channels (one lead, one ECoG strip, one
        reference scheme) to that location's shortest, and her crop counts back from that location's end. Rows of a
        group that comes out shorter than the longest end in NaN (a NaN tail). A group that can't be trimmed or
        cropped (too short) becomes NaN rows with the reason, as long as another group could be
    Returns: finished (channels x samples), choices (one per row, None for a NaN row), reasons {row index: reason}
    Raises ValueError from trim_to_artifact or crop_and_demean when no group can be trimmed and cropped
    """
    peaks = np.asarray(peaks, dtype=float)
    groups = [""] * len(data) if groups is None else list(groups)
    pieces, failed = [], []
    for group in dict.fromkeys(groups): #each group once, in order of first appearance
        rows = [i for i, g in enumerate(groups) if g == group]
        try:
            pieces.append((rows, crop_and_demean(trim_to_artifact(data[rows], peaks[rows], fs), fs, crop_ms)))
        except ValueError as error:
            failed.append((rows, error))
    if not pieces:
        raise failed[0][1]
    finished = np.full((len(data), max(piece.shape[1] for _, piece in pieces)), np.nan)
    choices, reasons = [None] * len(data), {}
    for rows, error in failed:
        for row in rows:
            reasons[row] = f"its {groups[row] or 'rows'} couldn't be trimmed or cropped: {error}"
    for rows, piece in pieces:
        for k, row in enumerate(rows):
            try:
                finished[row, :piece.shape[1]], choices[row] = postprocess_channel(piece[k], fs, condition,
                                                                                   types[row], deartifacted)
            except ValueError as error:
                reasons[row] = str(error)
    return finished, choices, reasons


def clean_conditions(averages: dict, gaps: dict, fs: float, profile: str = "stage1", peaks: dict | None = None,
                     crop_ms: float | None = None) -> dict:
    """
    Sarah's deartifact.m and postprocess.m for one segment's averages from one output (e.g. dbs_bipolar): both of her
    branches, each trimmed, cropped, demeaned, detrended (DBS), smoothed and baselined.
    - deartifacted: deartifact.deartifact_segment (the refractory template subtracted from every condition), then every
      condition is trimmed on the single pulse's artifact peaks (one trim reference per channel, notes_for_walker.md)
    - not_deartifacted: raw_conditions (pairs minus the single, shifted back by their gap), each condition trimmed on
      its own artifact peaks, with the raw branch's ARTIFACT window (postprocess.state_window)

    Input:
    averages: {condition: Evoked} for one output of one segment, from average_conditions(...)["averages"][output].
        Only its DBS and ECoG rows are cleaned. EMG rows are left out (they stay in average_conditions' output)
    gaps: {pair: gap in s} from pair_gaps for the same segment. Both branches use these measured gaps (the refractory
        test, the template and every pair's shift), as Sarah uses each pair's measured isi
    fs: sampling freq in Hz
    profile: a PROFILES name. Its "artifact" must be "refractory_template" (stage 1) and its "short_epochs" the list
        postprocess.choose_detrend holds; its "blank_template" is passed to deartifact_segment
    peaks: None (default) for the peaks measured here. For a comparison with Sarah's saved files, {condition: one peak
        per DBS/ECoG row, in averages' row order, counted from 0}, used to trim that condition in both branches as she
        does (her artifactPeakTimes.csv counts from 1: subtract 1). Conditions missing from it use the measured peaks
    crop_ms: passed to crop_and_demean. None: her current rule (to 0.4 ms before the end); 45: her June rule
    Returns: {
        "deartifacted": {condition: Evoked}, or None when the branch couldn't run,
        "not_deartifacted": {condition: Evoked},
            each Evoked holds every DBS and ECoG row of averages (left-out rows are NaN), time 0 at the rounded
            artifact peak (tmin = -round(2 ms), -98 samples), nave and comment as the average's. Each lead and each
            ECoG strip is trimmed and cropped on its own (hers, postprocess.m:424-465), so the rows of one that ends
            earlier than another end in NaN,
        "peaks": {branch: {condition: one peak per row}}, the trim peaks used (NaN for a left-out row). De-artifacted:
            the single's peak after its alignment shift, for every condition,
        "detrend": {branch: {condition: [choice per row]}}: "none", "linear", "quadratic", or None for a NaN row,
        "left_out": {branch: {condition: {channel: reason}}}, every NaN row and why,
        "dropped": {branch: {condition: reason}}, the conditions of averages a branch that ran left out (too short to
            align, trim or crop), so a branch can be "ok" and still have lost conditions (run_block reports them). A
            branch that didn't run at all (e.g. no refractory pair) says so in "status" instead,
        "status": {branch: "ok", or why the branch didn't run or gave nothing (every condition or row left out)}
    }
    Warns ChannelsLeftOut (W501) for NaN rows (a lead or strip too short to trim or crop is NaN rows too, when another
    could be), ConditionLeftOut (W502) for a condition that can't be aligned (shorter than the 2 ms + 4.5 ms alignment
    window), trimmed or cropped, and AlignedToOtherFeature (W503) for a de-artifacted row that locked onto another
    template feature than the single's (more than 2 samples away), so its time 0 is off its own feature. A segment
    without exactly one refractory pair (RefractoryPairCount, E501; a refractory pair too short to align still counts,
    and stops the branch) gives "deartifacted": None and the error's message as its status; the not-de-artifacted
    branch still runs.
    Raises ValueError if averages has no "single", a condition's name isn't single, burst_N, burstprobes_N or a pair's
    paired_<gap in ms, e.g. 0.45>_1, the single is too short to align, or a peaks entry has the wrong length or a NaN/infinite value on
    a usable row (a peak outside the alignment window isn't refused: the argument is for her saved peaks, which sit
    inside it); KeyError for a pair with no gap; WrongProfile (E105) for a profile
    this can't run; EpochStartMismatch (E401) for a profile whose t0_ms isn't -2 or an average that doesn't start
    2 ms before its pulse at fs
    Differences from Sarah's code:
        - a channel that is NaN or flat in any condition is a NaN row in every condition, with its reason. Hers has no
          check: NaN spreads or the run stops. Only the conditions long enough to align are read for this: a very
          short average (a few samples) would make every channel look flat
        - de-artifacted conditions are trimmed on the single pulse's peaks after the single was moved onto the
          template (hers: each condition's own, measured before it was moved; notes_for_walker.md, post-processing)
    """
    if setting(profile, "artifact") != "refractory_template":
        raise errors.WrongProfile(f"clean_conditions runs the refractory template only, and profile {profile!r} sets "
                                  f"artifact = {setting(profile, 'artifact')!r}")
    if tuple(setting(profile, "short_epochs")) != _CHOOSE_DETREND_SHORT:
        raise errors.WrongProfile(f"profile {profile!r}'s short_epochs differ from the list postprocess.choose_detrend "
                                  "holds; that list isn't an argument yet")
    _check_profile_lead_in(profile)
    if "single" not in averages:
        raise ValueError("clean_conditions needs the single-pulse average: both branches subtract or align to it")
    #a pair is subtracted and shifted, everything else isn't: a name of neither kind can't be cleaned right
    #(classify_pulses makes only these; the lab's "CHECK" pairs come out unlabelled)
    unknown = [name for name in averages if not re.fullmatch(r"single|burst_\d+|burstprobes_\d+|paired_\d+(\.\d+)?_1", name)]
    if unknown:
        raise ValueError(f"conditions clean_conditions can't tell a pair from a single by: {', '.join(unknown)}")
    #de-artifacting and post-processing count their windows from a start 2 ms before the stim
    check_lead_in(averages, fs, "clean_conditions")
    for name in averages:
        if name.startswith("paired_"):
            if name not in gaps:
                raise KeyError(f"no measured gap for {name}: pass pair_gaps for this segment")
            check_gap(name, gaps[name], fs) #E503 before any rounding below
    #the alignment reads 4.5 ms from 1 sample before the stim (deartifact._measure_shift): a shorter condition can't
    #be aligned or trimmed, and would stop the whole segment there. A pair is as long as the shorter of it and the
    #single, less its gap, once the single is subtracted and it is shifted back
    shortest = round(0.002 * fs) - 1 + round(0.0045 * fs)

    def usable_length(name):
        n = averages[name].data.shape[1]
        if name.startswith("paired_"):
            n = min(n, averages["single"].data.shape[1]) - gap_samples(gaps[name], fs)
        return n
    too_short = [name for name in averages if usable_length(name) < shortest]
    if "single" in too_short:
        raise ValueError(f"the single-pulse average has {averages['single'].data.shape[1]} samples, fewer than the "
                         f"{shortest} the alignment window needs")
    if too_short:
        errors.warn(errors.ConditionLeftOut, f"fewer than {shortest} samples (pairs: after the shift), too short to "
                    f"align: {', '.join(too_short)}")
        averages = {name: evoked for name, evoked in averages.items() if name not in too_short}
    single = averages["single"]
    picks = mne.pick_types(single.info, dbs=True, ecog=True, exclude=[])
    names = [single.ch_names[i] for i in picks]
    types = single.get_channel_types(picks=picks)
    info = mne.pick_info(single.info, picks)
    tmin = -round(0.002 * fs) / fs
    #her refractory pairs are found before anything is aligned (deartifact.m:145-155): a refractory pair too short to
    #align still counts, so the template can't come silently from another one (Codex r2#7)
    short_refractory = [name for name in too_short if name.startswith("paired_") and is_refractory(gaps[name])]
    out = {"deartifacted": None, "not_deartifacted": {}, "peaks": {}, "detrend": {}, "left_out": {}, "status": {},
           "dropped": {branch: {name: f"fewer than {shortest} samples (pairs: after the shift), too short to align"
                                for name in too_short} for branch in ("deartifacted", "not_deartifacted")}}

    #rows that can't be aligned or smoothed: NaN rows in every condition, with a reason
    left_out = _left_out_rows(averages, names)
    keep = [i for i, name in enumerate(names) if name not in left_out]
    if left_out:
        errors.warn(errors.ChannelsLeftOut, "; ".join(f"{name}: {why}" for name, why in left_out.items()))
    if not keep:
        out["status"] = {branch: "no usable channel" for branch in ("deartifacted", "not_deartifacted")}
        out["left_out"] = {branch: {name: dict(left_out) for name in averages}
                           for branch in ("deartifacted", "not_deartifacted")}
        return out
    kept = {condition: evoked.copy().pick([names[i] for i in keep]) for condition, evoked in averages.items()}

    #each branch's cleaned rows and their own peaks; a missing refractory pair stops only the de-artifacted branch
    branches = {}
    try:
        if short_refractory:
            raise errors.RefractoryPairCount(f"the refractory pair {', '.join(short_refractory)} is too short to align, "
                                             "so the template can't be built from the one refractory pair")
        templated, measured, shifts = deartifact_segment(kept, fs, blank=setting(profile, "blank_template"),
                                                         gaps=gaps, return_shifts=True)
        #every condition was moved onto the template, the single too (by its own small shift, more with her blanking,
        #which can move the template's peak). So the point they all share is the single's peak after its shift
        aligned = {condition: measured[condition] + shifts[condition] for condition in measured}
        branches["deartifacted"] = (templated, {"single": aligned["single"]})
        #a condition that locked onto another feature of the template than the single did isn't at time 0 after the
        #single's trim (the alignment picks the feature by the condition's own polarity, as hers)
        off = {condition: [names[keep[i]] for i in np.flatnonzero(np.abs(a - aligned["single"]) > 2)]
               for condition, a in aligned.items()}
        if any(off.values()):
            errors.warn(errors.AlignedToOtherFeature, "; ".join(f"{condition}: {', '.join(rows)}"
                                                                for condition, rows in off.items() if rows))
    except errors.RefractoryPairCount as error:
        out["status"]["deartifacted"] = str(error)
    branches["not_deartifacted"] = raw_conditions(kept, gaps, fs)

    for branch, (cleaned, measured) in branches.items():
        deartifacted = branch == "deartifacted"
        out["status"][branch] = "ok"
        finished_all, out["peaks"][branch], out["detrend"][branch], out["left_out"][branch] = {}, {}, {}, {}
        for condition, evoked in cleaned.items():
            if peaks is not None and condition in peaks:
                trim = np.asarray(peaks[condition], dtype=float)
                if trim.shape != (len(names),):
                    raise ValueError(f"peaks[{condition!r}] has {trim.shape} values for {len(names)} DBS/ECoG rows")
                trim = trim[keep]
                if not np.isfinite(trim).all():
                    raise ValueError(f"peaks[{condition!r}] has a NaN or infinite peak on a usable row")
            else:
                #de-artifacted: every condition on the single's peaks; not de-artifacted: each on its own
                trim = measured["single" if deartifacted else condition]
            try:
                finished, choices, reasons = _finish_condition(evoked.data, trim, fs, condition,
                                                               [types[i] for i in keep], deartifacted, crop_ms,
                                                               groups=[_location(names[i]) for i in keep])
            except ValueError as error:
                errors.warn(errors.ConditionLeftOut, f"{branch} {condition}: {error}")
                out["dropped"][branch][condition] = str(error)
                continue
            #back to every DBS/ECoG row: left-out rows NaN, each with its reason
            full = np.full((len(names), finished.shape[1]), np.nan)
            full[keep] = finished
            full_peaks = np.full(len(names), np.nan)
            full_peaks[keep] = trim
            full_choices = [None] * len(names)
            why = dict(left_out)
            for k, i in enumerate(keep):
                full_choices[i] = choices[k]
                if k in reasons:
                    why[names[i]] = reasons[k]
                    full_peaks[i] = np.nan #a NaN row has no peak, like the rows left out before
            if len(why) > len(left_out):
                errors.warn(errors.ChannelsLeftOut, f"{branch} {condition}: " +
                            "; ".join(f"{name}: {r}" for name, r in why.items() if name not in left_out))
            finished_all[condition] = mne.EvokedArray(full, info, tmin=tmin, nave=evoked.nave, comment=condition)
            out["peaks"][branch][condition] = full_peaks
            out["detrend"][branch][condition] = full_choices
            out["left_out"][branch][condition] = why
        out[branch] = finished_all
        #"ok" only if something came out with at least one channel in it
        if not any(np.isfinite(evoked.data).any() for evoked in finished_all.values()):
            out["status"][branch] = "no condition could be post-processed"
    return out


#the outputs clean_conditions runs on, in average_conditions' names. EMG isn't de-artifacted or measured
_CLEANED_OUTPUTS = ("dbs_bipolar", "dbs_commonavg", "ecog_bipolar", "ecog_commonavg")


def _case_rows(cases_dir, study_id: str, block: str, stage: str):
    """
    The block's row of the case tables' blocks.csv and its study's targets from cases.csv, read with pandas.
    Returns (the block row as a dict, with the study's lead_model from cases.csv added ("" without that column), a
        targets table with study_id, target1, target2 for select_erna_signals)
    Raises FileNotFoundError naming a missing table, errors.NotInCaseTable (E106) if the block or study isn't listed
    or is listed twice
    """
    import pandas as pd
    cases_dir = Path(cases_dir)
    tables = {}
    for name in ("blocks.csv", "cases.csv"):
        path = cases_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"no {name} in the case-table folder {cases_dir}")
        tables[name] = pd.read_csv(path, dtype=str, keep_default_na=False)
    blocks = tables["blocks.csv"]
    rows = blocks[(blocks["study_id"] == study_id) & (blocks["block"] == block) & (blocks["stage"] == stage)]
    if len(rows) != 1:
        raise errors.NotInCaseTable(f"{study_id} {stage} {block} is listed {len(rows)} times in blocks.csv, not once")
    targets = tables["cases.csv"]
    targets = targets[targets["study_id"] == study_id][["study_id", "target1", "target2"]]
    if len(targets) != 1:
        raise errors.NotInCaseTable(f"{study_id} is listed {len(targets)} times in cases.csv, not once")
    row = rows.iloc[0].to_dict()
    #the study's lead model rides along with the block row (blocks.csv has no lead_model column of its own)
    row["lead_model"] = tables["cases.csv"].loc[tables["cases.csv"]["study_id"] == study_id, "lead_model"].iloc[0] \
        if "lead_model" in tables["cases.csv"] else ""
    #a target for each lead in place, so select_erna_signals can label every ERNA row
    in_place = row["leads_in_place"]
    if in_place not in ("1", "2"):
        raise errors.NotInCaseTable(f"{study_id} {block}: leads_in_place is {in_place or 'blank'!r}, not 1 or 2")
    for k in range(1, int(in_place) + 1):
        if not targets.iloc[0][f"target{k}"].strip():
            raise errors.NotInCaseTable(f"{study_id} has no target{k} in cases.csv, with {in_place} lead(s) in place")
    return row, targets


#contact layout of each lead model clean_dbs's cases.csv names (column lead_model). All three are 8-contact directional
#leads, numbered here c1 ventral ring, c2-c4 lower segments, c5-c7 upper segments, c8 dorsal ring, the layout her pairs
#assume. The layout is the manufacturer's; that the lab wired each model to c1-c8 in this order is assumed, as she does
LEAD_LAYOUTS = {"medtronic_directional_8": "1-3-3-1", "medtronic_sensight_8": "1-3-3-1", "boston_cartesia_8": "1-3-3-1"}

#align.py low-passes at 8 kHz before it looks for the artifact peak: a lead stream sampled at 16 kHz or less can't
#hold that filter (the cutoff must sit below half the sample rate)
_ALIGN_LOWPASS_HZ = 8000
#postprocess.crop_and_demean needs whole samples in its 1 ms windows
_MIN_FS_HZ = 1000


def _text(value) -> str:
    #h5py hands text attributes back as str or bytes, depending on how they were written
    return value.decode() if isinstance(value, bytes) else str(value)


def _stream_names(g, name: str):
    #a stream's channel names as to_mne gives them (lead contacts as lead<N>_c<k>) and their groups. Raises
    #errors.UnusableStream if the stream's name, group and contact lists don't all have one entry per channel
    from preprocess_dbs.to_mne import standard_name
    n = g["data"].shape[0]
    if "channel_names" in g:
        names = [_text(x) for x in g["channel_names"][:]]
    else:
        names = [f"{name}_{k}" for k in (g["channels"][:] if "channels" in g else range(1, n + 1))]
    groups = [_text(x) for x in g["channel_group"][:]] if "channel_group" in g else [""] * n
    contacts = [_text(x) for x in g["channel_contact"][:]] if "channel_contact" in g else [""] * n
    if not len(names) == len(groups) == len(contacts) == n:
        raise errors.UnusableStream(f"stream {name} has {n} channels but {len(names)} names, {len(groups)} groups and "
                                    f"{len(contacts)} contacts")
    return [standard_name(a, grp, c) for a, grp, c in zip(names, groups, contacts)], groups


def check_streams(h5_path, profile: str) -> dict:
    """
    Checks the streams a profile reads before any signal is loaded, so a stream that can't be used stops with a coded
    error instead of a bare h5py, scipy or MNE message partway through a block
    Input:
    h5_path: a cleaned h5 file from clean_dbs
    profile: the PROFILES entry the recording runs under. Only the stream types in its stream_types are checked and
        returned (stage 2 reads no EMG, so a broken EMG stream doesn't stop it)
    Returns: {stream name: type} for the streams the profile reads, e.g. {"ecos": "lfp", "emgg": "emg"}
    Raises errors.UnusableStream (E113) when:
        - the file has no /streams group or no lfp stream (block_streams' KeyError and ValueError)
        - a stream's units aren't "V": every threshold in the steps is in volts
        - a stream's sample rate is missing or not finite, an lfp stream is sampled below 1 kHz (the post-processing
          windows), or at 16 kHz or less under a profile that aligns its artifacts (refractory_template: align.py's
          8 kHz low-pass needs more than 16 kHz)
        - a stream's channel names, groups and contacts don't line up one per channel
        - a lead contact's group isn't lead1 or lead2 (lead_left, lead_right ...): to_mne names contacts from the
          group's first word, so lead_left_c3 and lead_right_c3 would both become lead_c3. Fixed in clean_dbs, not
          renamed here
        - two channels of a stream would get the same name (MNE can't hold them)
    FileNotFoundError comes through from block_streams
    """
    try:
        streams = block_streams(h5_path)
    except (KeyError, ValueError) as error:
        raise errors.UnusableStream(str(error).strip("'\"")) from error
    wanted = setting(profile, "stream_types")
    streams = {name: kind for name, kind in streams.items() if kind in wanted}
    #the refractory template aligns its artifacts; the crosstalk path finds its trim peaks the same way (8 kHz low-pass)
    aligns = setting(profile, "artifact") == "refractory_template" or profile == "crosstalk"
    with h5py.File(h5_path, "r") as f:
        for name, kind in streams.items():
            g = f["streams"][name]
            units = _text(g.attrs.get("units", ""))
            if units != "V":
                raise errors.UnusableStream(f"stream {name} is stored in {units or 'no units'!r}, not volts (V)")
            fs = float(g.attrs.get("fs", np.nan))
            if not np.isfinite(fs) or fs <= 0:
                raise errors.UnusableStream(f"stream {name} has no usable sample rate ({fs})")
            if kind == "lfp" and fs < _MIN_FS_HZ:
                raise errors.UnusableStream(f"stream {name} is sampled at {fs} Hz, under {_MIN_FS_HZ} Hz")
            if kind == "lfp" and aligns and not fs > 2 * _ALIGN_LOWPASS_HZ:
                raise errors.UnusableStream(f"stream {name} is sampled at {fs} Hz: the {profile} profile aligns its "
                                            f"artifacts after an {_ALIGN_LOWPASS_HZ} Hz low-pass, which needs more "
                                            f"than {2 * _ALIGN_LOWPASS_HZ} Hz")
            standard, groups = _stream_names(g, name)
            odd = sorted({grp for grp in groups if grp.startswith("lead") and not re.fullmatch(r"lead[12](_.+)?", grp)})
            if odd:
                raise errors.UnusableStream(f"stream {name} has lead contacts in group(s) {odd}: the steps know "
                                            "lead1 and lead2 only")
            repeated = sorted({x for x in standard if standard.count(x) > 1})
            if repeated:
                raise errors.UnusableStream(f"stream {name} would hold {repeated} more than once")
    return streams


_STIM_CONTACTS = re.compile(r"[1-8](-[1-8])*")


def stim_store(h5_path):
    """
    The stim contact the recording logged with each pulse, from the ChnA store of a switching-headstage file (uh3002,
    uh3003), or None when the file has none that lines up with its pulse table
    Input: a cleaned .h5 file
    Returns: the logged values as floats, one per row of /stim (split_by_store checks they are contact numbers), or
        None when the file has no /epocs/ChnA store
    Raises ValueError when the store is there and its rows don't match the pulse table's (another length of data or
        onsets, or an onset more than 1 us from the pulse's time)
    """
    with h5py.File(h5_path, "r") as f:
        if "epocs" not in f or "ChnA" not in f["epocs"]:
            return None
        g = f["epocs"]["ChnA"]
        if "data" not in g or "onset" not in g or "stim" not in f:
            raise ValueError(f"{Path(h5_path).name}: the ChnA store has no data or onsets, or the file no pulse table")
        data, onset, times = g["data"][:], g["onset"][:], f["stim"]["time"][:]
    if not len(data) == len(onset) == len(times) or not np.allclose(onset, times, rtol=0, atol=1e-6):
        raise ValueError(f"{Path(h5_path).name}: the ChnA store ({len(data)} values, {len(onset)} onsets) doesn't line "
                         f"up with the pulse table ({len(times)} rows)")
    return np.asarray(data, dtype=float)


def stim_contact_list(text) -> tuple | None:
    """
    The block table's stim_contacts as contact numbers in the order they were stimulated, or None when it can't say.
    Input: the stim_contacts text, e.g. "2-3-4", "4", "3-4", "1-2-3-4"
    Returns: a tuple of ints, e.g. (2, 3, 4), or None for a blank, anything that isn't single contact digits 1 to 8
        joined by "-", or contacts not in rising order. The lab stimulates up the lead (2, then 3, then 4), and the
        table gives no other order, so "2-4-3" is taken for a typo rather than an order to trust
    Example: stim_contact_list("3-4") gives (3, 4); stim_contact_list(""), stim_contact_list("2-4-3") and
        stim_contact_list("3+ patch-") give None
    """
    text = text.strip() if isinstance(text, str) else ""
    if not _STIM_CONTACTS.fullmatch(text):
        return None
    contacts = tuple(int(c) for c in text.split("-"))
    return contacts if list(contacts) == sorted(set(contacts)) else None


def _stage1_front(h5_path, cases_dir, profile: str, block: dict):
    """
    The checks of a stage 1 increment block that need no signal, shared by check_block and run_block: the file's stage
    against the profile, the block name, the case tables, the streams, and segment_block's layout
    Input: as run_block; block is a dict filled in as the facts are read (study_id, block, stage, depth, increment,
        stim_lead), so a refusal still reports what was found
    Returns: (the parsed block name, the block's case row, the targets table, segment_block's layout). The layout gets
        "hand_dropped": {segment name: why}, the segments left out by hand as hers (blocks.hand_fix), {} for most blocks
        "clean_version": the cleaned file's clean_dbs version (7, or 6: check.readable)
        "bads": None for a version 7 file (its do-not-use flags are in the file); for a version 6 file, which has
            none, crosstalk.table_bads' tuple from the case folder's dnu_channels.csv (lfp names, EMG inputs, listed)
    Raises the coded errors run_block lists (E105 to E120), FileNotFoundError for a missing case table
    Warns NoDoNotUseList (W104) for a version 6 block with no row in dnu_channels.csv: its bad channels aren't known
    """
    #the same questions check_block asks first: a cleaned file, and the profile its cohort, stage and pulses choose
    from preprocess_dbs.check import (CLEAN_VERSION, file_kind, readable, recording_facts, choose_profile,
                                      read_motif_runs, KIND_REASONS)
    if not readable(h5_path):
        raise errors.NotACleanedFile(f"{Path(h5_path).name}: {KIND_REASONS[file_kind(h5_path)]}")
    facts = recording_facts(h5_path)
    study_id, block_name, stage = facts["subject"], facts["block"], facts["stage"]
    block.update(study_id=study_id, block=block_name, stage=stage)
    chosen = choose_profile(facts, read_motif_runs(cases_dir))
    if chosen != profile:
        raise errors.WrongProfile(f"the file fits the {chosen!r} profile, and the block was asked to run as {profile!r}")
    name = parse_block_name(block_name)
    if name is None or name["dnu"]:
        raise errors.NotAnIncrementRun(f"{block_name} " + ("isn't an increment run" if name is None
                                                           else "carries a do-not-use mark"))
    block.update(depth=name["depth_label"], increment=name["increment"])
    if cases_dir is None:
        raise errors.NotInCaseTable("no case-table folder was given, so the block's row can't be read",
                                    next_step="pass the folder holding blocks.csv and cases.csv (or set ERNA_CASES)")
    row, targets = _case_rows(cases_dir, study_id, block_name, stage)
    if row["status"] != "match":
        raise errors.CaseNotSettled(f"{study_id} {block_name}: case-table status {row['status'] or 'blank'!r}")
    contacts = stim_contact_list(row["stim_contacts"])
    try:
        store = stim_store(h5_path)
    except ValueError as error:
        raise errors.BlockNotLaidOut(str(error)) from error
    from_store = contacts is None and not str(row["stim_contacts"]).strip() and store is not None
    if contacts is None and not from_store:
        raise errors.StimContactsNotHandled(f"{study_id} {block_name}: stim contacts "
                                            f"{row['stim_contacts'] or 'blank'!r} in the block table")
    #her hand-coded choices for this block (blocks.hand_fix): a block she skips is refused; her cut by row number goes
    #to segment_block (which refuses it on a table of another length); stim contacts she takes from a retake are
    #dropped once the block is laid out
    fix = hand_fix(study_id, block_name)
    if fix is not None and fix["fix"] == "refuse":
        raise errors.HandFixNotBuilt(f"{study_id} {block_name}: {fix['note']} ({fix['her_lines']})")
    cut = fix["rows"] if fix is not None and fix["fix"] == "cut_rows" else None
    #the pairs are written for one contact layout; the study's lead model must have it
    model = row["lead_model"].strip()
    block["lead_model"] = model
    wanted = setting(profile, "lead_layout")
    if LEAD_LAYOUTS.get(model) != wanted:
        raise errors.UnknownLeadModel(f"{study_id}'s lead model in cases.csv is {model or 'blank'!r}, " +
                                      (f"whose layout is {LEAD_LAYOUTS[model]}" if model in LEAD_LAYOUTS
                                       else "which has no known contact layout") +
                                      f"; the {profile} profile's pairs are for {wanted} leads")
    check_streams(h5_path, profile)
    try:
        layout = segment_block(h5_path, int(row["leads_in_place"]), profile, contacts=contacts, cut=cut)
    except errors.ErnaError:
        raise
    except ValueError as error: #the block's own data: too few cable moves, no pulse table ...
        raise errors.BlockNotLaidOut(str(error)) from error
    block["stim_lead"] = f"lead{layout['stim_lead']}"
    layout["hand_dropped"] = {}
    if from_store:
        errors.warn(errors.StimContactsFromStore, f"{study_id} {block_name}: the block table lists no stim contacts; "
                    f"the ChnA store gives {', '.join(layout['segments'])}")
    if cut is not None:
        errors.warn(errors.HandCutApplied, f"{study_id} {block_name}: the {cut['end']} {cut['n']} of {cut['of']} pulse "
                    f"rows left out, as hers: {fix['note']} ({fix['her_lines']})")
    #a version 6 file has no do-not-use flags: the block's rows of dnu_channels.csv give them (a version 7 file's own
    #flags came from the same table, by the same match: clean_dbs dnu.py)
    layout["clean_version"], layout["bads"] = facts["clean_version"], None
    if facts["clean_version"] != CLEAN_VERSION:
        #lazy: crosstalk imports this module
        from preprocess_dbs.crosstalk import table_bads
        layout["bads"] = table_bads(cases_dir, study_id, stage, block_name)
        if not layout["bads"][2]:
            errors.warn(errors.NoDoNotUseList, f"{study_id} {block_name} isn't in dnu_channels.csv, so its bad channels "
                        "aren't known")
    #before the window check, and no signal is read for a dropped segment. segment_block has already split the whole
    #block, and block_labels labels every pulse, so a problem in a dropped segment's pulses can still refuse the block
    #her row names a segment this block's listed contacts don't give, or leaves none: the table and her fix disagree,
    #so the block waits instead of keeping a run she left out
    if fix is not None and fix["fix"] == "drop_segments":
        missing = [s for s in fix["segments"] if s not in layout["segments"]]
        if missing or set(fix["segments"]) >= set(layout["segments"]):
            raise errors.HandFixNotBuilt(f"{study_id} {block_name}: her fix leaves out {', '.join(fix['segments'])}, "
                                         f"and the block's listed contacts give {', '.join(layout['segments'])}"
                                         + (f" (no {', '.join(missing)})" if missing else ", leaving none"),
                                         next_step="check the block table's stim_contacts against her fix "
                                         "(tables/hand_fixes.csv)")
        for seg_name in fix["segments"]:
            layout["segments"].pop(seg_name)
            layout["hand_dropped"][seg_name] = f"{fix['note']} ({fix['her_lines']})"
    #run_block loads the lfp streams together: most blocks have one (ecos) holding both leads and both strips; the
    #switching headstage of uh3002 and uh3003 has the lead on dbs1 and the strips on ecog. Together they must hold
    #every contact of the leads in place, at one rate and start, with no channel twice, and every segment's window
    #must lie inside all of them
    lfp = [n for n, k in layout["streams"].items() if k == "lfp"]
    standard, dnu, spans, rates = [], [], [], set()
    with h5py.File(h5_path, "r") as f:
        for stream in lfp:
            g = f["streams"][stream]
            names, _ = _stream_names(g, stream)
            flags = g["channel_dnu"][:] if "channel_dnu" in g else np.zeros(len(names), dtype=np.int8)
            if len(flags) != len(names):
                raise errors.UnusableStream(f"stream {stream} has {len(names)} channels but {len(flags)} do-not-use "
                                            "flags")
            standard += names
            dnu += list(flags)
            start, fs, n = float(g.attrs.get("start_time", 0.0)), float(g.attrs["fs"]), g["data"].shape[1]
            spans.append((start, start + n / fs))
            rates.add((fs, start))
    if len(rates) != 1:
        raise errors.UnusableStream(f"the lfp streams {lfp} differ in sample rate or start ({sorted(rates)}), so they "
                                    "can't be read as one recording")
    twice = sorted({name for name in standard if standard.count(name) > 1})
    if twice:
        raise errors.UnusableStream(f"the lfp streams {lfp} both hold {twice}")
    dnu = np.array(dnu, dtype=np.int8)
    if layout["bads"] is not None: #version 6: the table's names are to_mne's, as standard is
        dnu = np.array([1 if name in layout["bads"][0] else 0 for name in standard], dtype=np.int8)
    missing = [f"{lead}_c{k}" for lead in layout["leads"] for k in range(1, 9) if f"{lead}_c{k}" not in standard]
    if missing:
        raise errors.UnusableStream(f"stream{'s' if len(lfp) > 1 else ''} {', '.join(lfp)} lack{'' if len(lfp) > 1 else 's'} "
                                    f"lead contacts {missing}")
    #her preprocess.m:195-201: a block whose stimulated lead has fewer than 4 contacts left once the do-not-use ones are
    #out is skipped ("if contacts 2-3-4 aren't in the brain, then we aren't stimulating the brain"). Hers counts any 4
    #of the lead's 8, as here; whether it should ask for 2, 3 and 4 themselves is open (notes_for_walker.md)
    stim = f"lead{layout['stim_lead']}"
    contacts = {f"{stim}_c{k}" for k in range(1, 9)}
    usable = [name for name, bad in zip(standard, dnu) if name in contacts and not bad]
    if len(usable) < 4:
        raise errors.TooFewLeadContacts(f"{stim}, the stimulated lead, has {len(usable)} contact(s) left once the "
                                        f"do-not-use ones are out ({', '.join(usable) or 'none'}); her code skips a "
                                        "block with fewer than 4")
    start, end = max(s for s, _ in spans), min(e for _, e in spans)
    for seg_name, segment in layout["segments"].items():
        if segment["t1"] < start or segment["t2"] > end:
            raise errors.BlockNotLaidOut(f"{seg_name}'s window {segment['t1']:.3f}-{segment['t2']:.3f} s runs outside "
                                         f"stream{'s' if len(lfp) > 1 else ''} {', '.join(lfp)} "
                                         f"({start:.3f}-{end:.3f} s)")
    return name, row, targets, layout


def run_block(h5_path, cases_dir, profile: str = "stage1", crop_ms: float | None = None) -> dict:
    """
    One recording from its cleaned file to ERNA measures, in memory, under its profile (_run_block, or
    cortical.run_cortical for "cortical", crosstalk.run_crosstalk for "crosstalk"), then the suspect-contact flags
    (suspect.suspect_contacts) as one line in result["block"]["suspect_contacts"] for a run that wasn't refused. The
    flags change no number
    """
    from preprocess_dbs.suspect import safe_flag_text
    result = _run_block(h5_path, cases_dir, profile, crop_ms)
    if result["status"] != "refused": #a failing check is reported in the text, never raised
        result["block"]["suspect_contacts"] = safe_flag_text(h5_path, cases_dir)
    return result


def _run_block(h5_path, cases_dir, profile: str = "stage1", crop_ms: float | None = None) -> dict:
    """
    One stage 1 increment block from its cleaned file to ERNA measures, in memory: Sarah's preprocess, parse,
    deartifact and postprocess for each of its three stim contacts, then her ERNA parameters for her 7 pairs. Nothing
    is written (write_block comes later). Volts throughout: the measure table's RMS and amplitudes are in V, hers in mV.
    A block this can't run comes back refused, with the error's code and message, instead of raising, so a cohort run
    goes on to the next block. These are refused:
        - a block missing from the case tables, or listed twice, or a study without a target for a lead in place (E106)
        - a block whose case-table status isn't "match" (E107): "sheet_only" and "conflict" rows wait for a rule
        - stim contacts the block table doesn't give as contact digits in rising order (blank, text, "2-4-3": E108)
        - a block her code skips (E120, tables/hand_fixes.csv), or whose cut by row number (fix "cut_rows") is for a
          pulse table of another length (E120). A cut that fits runs, with a W105 warning; a block whose stim contacts
          she takes partly from a retake (fix "drop_segments") runs without those segments and comes back partial
        - a block name that isn't an increment run, or carries a do-not-use mark (E109)
        - a block segment_block can't lay out from its own data, e.g. not one run per listed stim contact (E110)
        - a segment with no single-pulse average (E502), or a lead with no usable pair (E302)
        - a path that isn't a cleaned clean_dbs version 7 file (or a UH version 6 one: check.readable), missing
          included (E112)
        - a version 6 file when the case folder has no dnu_channels.csv (E106): its do-not-use channels come from
          that table (crosstalk.table_bads), with warning W104 if the block has no row there
        - a file no profile fits (E111), or that fits another profile than the one asked for (E105)
        - a stream that can't be used as stored: not in volts, too low a sample rate, odd lead groups, a lead stream
          missing contacts of a lead in place, more than one lead stream (E113)
        - a study whose lead model in cases.csv is blank or hasn't the profile's contact layout (E115)
        - a file without /flags, or with a broken flag table (E116)
        - any other coded error on the way (ErnaError: a wrong profile, no pulse labels, too few cable moves ...)
    Anything else (a missing case table, a bug) raises.

    Input:
    h5_path: a cleaned stage 1 file from clean_dbs (version 7, or 6 as the UH copies on Box are), e.g.
        .../uh3021/stage1/increment1_depth1.h5. Its info attributes give the study (subject), block and stage
    cases_dir: the folder holding the case tables blocks.csv (study_id, block, stage, leads_in_place, stim_contacts,
        status) and cases.csv (study_id, target1, target2), as clean_dbs writes them
    profile: a PROFILES name; "stage1" runs here, "cortical" in cortical.run_cortical, "crosstalk" in
        crosstalk.run_crosstalk and "stage2" in stage2.run_stage2 (each the same result dict)
    crop_ms: passed to clean_conditions. None: her current end rule; 45: her June rule
    Returns: {
        "status": "done", "partial" (it ran, but a branch the profile measures didn't run for some segment, e.g. no
            refractory pair, or left a condition out of dbs_bipolar (too short to align, trim or crop), or no ERNA
            pair survived: "reason" says which) or "refused",
        "code": None, or the refusal's code (e.g. "E108"),
        "reason": "" or why it was refused or partial,
        "block": {"study_id", "block", "stage", "depth", "increment", "lead_model", "stim_lead", "target1",
            "target2"} (as far as it was read),
        "segments": (empty when refused) {"stim2": {"counts": average_conditions' counts, "saturated": its saturated epochs,
                               "cleaned": {output: clean_conditions' result}}, ...},
        "run": {"profile", "crop_ms", "input_file" (the cleaned file's name, no folder), "settings" (the profile's
            settings as JSON, taken when the run started), "input_clean_version" (None until the file was checked)}:
            what block_file.write_block stamps into the block file,
        "measures": a pandas DataFrame, one row per (stim contact, branch, condition, ERNA pair): study_id, block,
            depth, stim_contact ("stim2" ...), stim_lead, branch, condition, channel, lead, target, stimulating, then
            erna_measures' columns (rms, reason, n_peaks, freq, duration, latencies_*, amplitudes_*, intervals_*).
            Empty when refused
    }
    Raises ImportError with an install hint if analyze_dbs isn't installed, and UnknownProfile (E103) for a profile
    that doesn't exist (both stop every block, so they aren't statuses)
    The measures cover every condition that came out of clean_conditions, under this pipeline's names (paired_0.45_1,
    burst_3 ...), and both leads' pairs when two are in place (stimulating says which lead was stimulated). Her
    parameter script keeps a mapped subset of conditions, in mV, with 4 peak slots; that subset and the conversion
    belong to the cohort tables. The stimulated lead is segment_block's guess (the newest lead in place), on Walker's
    list
    Not done here: the rest window and its filters, the z-scores and coastline index (they need several blocks), her
    hand exclusions, the switching-headstage split of uh3002 and uh3003, writing files
    """
    import pandas as pd
    #a caller's mistake, not the block's: an unknown profile raises here instead of becoming a refusal
    setting(profile, "block_split")
    if profile == "cortical": #MOTIF and DLPFC: its own path (cortical.py), the same result dict
        from preprocess_dbs.cortical import run_cortical
        return run_cortical(h5_path, cases_dir, crop_ms=crop_ms)
    if profile == "crosstalk": #UH stage 1 crosstalk blocks: its own path (crosstalk.py), the same result dict
        from preprocess_dbs.crosstalk import run_crosstalk
        return run_crosstalk(h5_path, cases_dir, crop_ms=crop_ms)
    if profile == "stage2": #UH BrainVision stage 2: its own path (stage2.py), the same result dict
        from preprocess_dbs.stage2 import run_stage2
        return run_stage2(h5_path, cases_dir, crop_ms=crop_ms)
    try:
        from analyze_dbs import erna
    except ImportError as error:
        raise ImportError("run_block measures the ERNA with analyze_dbs: install it in this environment "
                          "(pip install -e path/to/analyze_dbs)") from error
    out = {"status": "refused", "code": None, "reason": "", "block": {}, "segments": {}, "measures": pd.DataFrame(),
           "run": {"profile": profile, "crop_ms": crop_ms, "input_file": Path(h5_path).name,
                   "settings": json.dumps(PROFILES[profile], default=str, sort_keys=True), "input_clean_version": None}}
    try:
        name, row, targets, layout = _stage1_front(h5_path, cases_dir, profile, out["block"])
        #the targets ride along, so the merge can label each lead's rows without the case tables
        out["block"].update(target1=targets.iloc[0]["target1"], target2=targets.iloc[0]["target2"])
        from preprocess_dbs.crosstalk import _mark_bads #lazy: crosstalk imports this module
        out["run"]["input_clean_version"], bads = layout["clean_version"], layout["bads"] #_stage1_front read them
        study_id, block_name, stim_lead = out["block"]["study_id"], out["block"]["block"], out["block"]["stim_lead"]
        times, labels = block_labels(h5_path, profile, drop_rows=layout["cut_rows"],
                                     doubled=conditions.is_doubled(study_id))
        lfp = [s for s, kind in layout["streams"].items() if kind == "lfp"]
        emg_streams = [s for s, kind in layout["streams"].items() if kind == "emg"]
        confirmed_only = _confirmed_only(profile) #the same pulse rows as segment_block and block_labels count
        signal_rows, problems = [], []
        for segment_name, why in layout["hand_dropped"].items(): #a hand-coded choice of hers: the block is partial
            problems.append(f"{segment_name}: left out by hand, as hers: {why}")
        for segment_name, segment in layout["segments"].items():
            with warnings.catch_warnings():
                #a version 6 file: to_mne's "no do-not-use flags" warning is answered by the table (table_bads)
                if bads is not None:
                    warnings.filterwarnings("ignore", message=".*no do-not-use flags.*")
                raw = to_mne(h5_path, lfp[0], segment["t1"], segment["t2"], confirmed_only=confirmed_only)
                #a second lfp stream (the switching headstage's ecog beside dbs1): same rate, start and window, so the
                #same samples; _stage1_front checked the rates, starts and windows
                for stream in lfp[1:]:
                    raw.add_channels([to_mne(h5_path, stream, segment["t1"], segment["t2"],
                                             confirmed_only=confirmed_only)], force_update_info=True)
                if bads is not None:
                    _mark_bads(raw, bads[0], "lfp")
                raw = drop_absent_lead(raw, layout["absent_channels"])
                emg = None
                if emg_streams:
                    try:
                        emg = to_mne(h5_path, emg_streams[0], segment["t1"], segment["t2"],
                                     confirmed_only=confirmed_only)
                        if bads is not None:
                            _mark_bads(emg, bads[1], "emg")
                    except ValueError as error: #EMG isn't measured: a short EMG stream mustn't stop the DBS
                        errors.warn(errors.NoUsableEmg, f"{segment_name}: {error}")
            outputs = preprocess_segment(raw, segment, layout["leads"], emg=emg)
            averaged = average_conditions(outputs, segment, times, labels, study_id, profile)
            if "single" not in averaged["averages"]["dbs_bipolar"]:
                raise errors.NoSinglePulse(f"{segment_name} has no single-pulse average")
            gaps = pair_gaps(segment, times, labels)
            cleaned = {output: clean_conditions(averaged["averages"][output], gaps, raw.info["sfreq"], profile,
                                                crop_ms=crop_ms)
                       for output in _CLEANED_OUTPUTS if output in averaged["averages"]}
            out["segments"][segment_name] = {"counts": averaged["counts"], "saturated": averaged["saturated"],
                                             "cleaned": cleaned}
            #the ERNA is measured on the DBS bipolar pairs, for each branch the profile measures
            for branch in setting(profile, "measure_branches"):
                if cleaned["dbs_bipolar"]["status"][branch] != "ok":
                    problems.append(f"{segment_name} {branch}: {cleaned['dbs_bipolar']['status'][branch]}")
                if cleaned["dbs_bipolar"]["dropped"].get(branch): #also when the branch failed: says why each went
                    problems.append(f"{segment_name} {branch}: left out " + "; ".join(
                        f"{c} ({why})" for c, why in sorted(cleaned["dbs_bipolar"]["dropped"][branch].items())))
                for condition, evoked in (cleaned["dbs_bipolar"][branch] or {}).items():
                    for channel, signal in zip(evoked.ch_names, evoked.data):
                        signal, times_ms = _without_nan_tail(signal, evoked.times * 1000)
                        signal_rows.append({"study_id": study_id, "block": block_name, "depth": name["depth_label"],
                                            "stim_contact": segment_name, "stim_lead": stim_lead, "branch": branch,
                                            "condition": condition, "channel": channel, "_signal": signal,
                                            "_times_ms": times_ms, "_fs": evoked.info["sfreq"]})
    except errors.ErnaError as error:
        #a refusal keeps no partial output: segments done before the refusal are dropped with the rest
        out["code"], out["reason"], out["segments"] = error.code, str(error), {}
        return out
    #her 7 pairs, with lead, target and stimulating; then each one's measures
    columns = ["study_id", "block", "depth", "stim_contact", "stim_lead", "branch", "condition", "channel", "_signal",
               "_times_ms", "_fs"]
    table = erna.select_erna_signals(pd.DataFrame(signal_rows, columns=columns), targets)
    measures = [erna.erna_measures(r["_signal"], r["_times_ms"], r["_fs"], max_peaks=setting(profile, "max_peaks"))
                for _, r in table.iterrows()]
    table = pd.concat([table.drop(columns=["_signal", "_times_ms", "_fs"]).reset_index(drop=True),
                       pd.DataFrame(measures, index=range(len(measures)))], axis=1)
    if table.empty:
        problems.append("none of her 7 ERNA pairs survived")
    #done: every segment gave every branch the profile measures, with every condition, and there are ERNA rows.
    #Otherwise partial, with why
    out.update(status="partial" if problems else "done", reason="; ".join(problems), measures=table)
    return out
