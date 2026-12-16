"""Error and warning types with a code, a plain message and a next step.

A problem the toolbox reports to a person gets a code, so a summary, a log or a status table can count and look it up,
and a next step, so the reader knows what to do. A code is fixed once given out: a code that changes meaning would make
old logs lie. New problems get a code when they are written; older plain messages are converted as the units that use
them are touched.

    raise NoUsablePair("lead2 has no usable bipolar pair")
    -> NoUsablePair: [E302] lead2 has no usable bipolar pair. Next step: check this lead's do-not-use contacts ...

The errors are also ValueErrors and the warnings also UserWarnings, so code that already catches those keeps working.

Codes by stage:
    E1xx/W1xx  input files, streams, channels
    E2xx/W2xx  pulses and labels
    E3xx/W3xx  segments and rereferencing
    E4xx/W4xx  epochs and averages
    E5xx/W5xx  de-artifacting
    E6xx/W6xx  post-processing
    E7xx/W7xx  ERNA measures
"""
import re
import warnings

#every code given out, code -> the class that owns it. Filled in as each class below is defined
CODES = {}


def _register(cls):
    #called for every subclass (see __init_subclass__ below). Fails loudly on a missing, badly shaped or reused code,
    #so two problems can never share one code
    code = cls.__dict__.get("code")
    if code is None:
        #a class without its own code is fine only as a base (ErnaError, ErnaWarning). One that would inherit a parent's
        #code would report two different problems under one code
        if getattr(cls, "code", None) is not None:
            raise TypeError(f"{cls.__name__} inherits code {cls.code}: give it its own code")
        return
    prefix = "E" if issubclass(cls, ErnaError) else "W"
    #[0-9] and not \d or str.isdigit, which also accept other digits such as superscripts
    if not (isinstance(code, str) and re.fullmatch(f"{prefix}[0-9]{{3}}", code)):
        raise TypeError(f"{cls.__name__}.code must look like {prefix}123, got {code!r}")
    if code in CODES:
        raise TypeError(f"code {code} is already used by {CODES[code].__name__}")
    next_step = cls.__dict__.get("next_step")
    if not (isinstance(next_step, str) and next_step.strip()):
        raise TypeError(f"{cls.__name__} needs a next_step")
    CODES[code] = cls


class ErnaError(ValueError):
    """
    Base of the toolbox's errors. A subclass sets code ("E301") and next_step (what the reader should do), and is
    raised with a plain message saying what is wrong in this case
    Input:
    message: what went wrong, in words a person can act on, e.g. "lead2 has no usable bipolar pair"
    next_step: overrides the class's next step when this case needs a more specific one
    The text shown is "[E301] <message>. Next step: <next step>"
    """
    code = None
    next_step = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _register(cls)

    def __init__(self, message: str, next_step: str | None = None):
        self.message = message.rstrip(".")
        if next_step is not None:
            self.next_step = next_step
        super().__init__(f"[{self.code}] {self.message}. Next step: {self.next_step}")

    def __reduce__(self):
        #pickle (used to pass errors between processes, e.g. a pool of workers) rebuilds an exception from its args,
        #which hold the finished text, so the code and next step would be added a second time. Rebuild it from the
        #message and next step instead
        return (self.__class__, (self.message, self.next_step))


class ErnaWarning(UserWarning):
    """
    Base of the toolbox's warnings: a code ("W301") and a next step, like ErnaError. Raise one with warn() below
    """
    code = None
    next_step = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _register(cls)


def warn(kind: type[ErnaWarning], message: str, next_step: str | None = None, stacklevel: int = 2) -> None:
    """
    Issues a coded warning: "[W301] <message>. Next step: <next step>"
    Input:
    kind: an ErnaWarning subclass, e.g. NoUsableEcog
    message: what happened in this case
    next_step: overrides the class's next step
    stacklevel: as in warnings.warn; 2 points the warning at the caller of the function that calls warn
    """
    if not (isinstance(kind, type) and issubclass(kind, ErnaWarning) and CODES.get(kind.code) is kind):
        raise TypeError(f"warn takes an ErnaWarning subclass with a code, got {kind!r}")
    step = next_step if next_step is not None else kind.next_step
    warnings.warn(f"[{kind.code}] {message.rstrip('.')}. Next step: {step}", kind, stacklevel=stacklevel + 1)


#--- input files, streams, channels (E1xx) ---

class BlockNameUnreadable(ErnaError):
    """A block name says increment but has no readable increment<k>_depth<n> (blocks.parse_block_name)."""
    code = "E101"
    next_step = ("check the block's name in the block table. If the folder is named oddly, give its increment and "
                 "depth in the case tables")


class UnknownBlockKind(ErnaError):
    """testing.make_block was asked for a kind of made-up block it doesn't make."""
    code = "E102"
    next_step = "use kind='tdt_increment' or kind='brainvision'"


class UnknownProfile(ErnaError):
    """A profile or a setting asked for isn't in pipeline.PROFILES (pipeline.setting)."""
    code = "E103"
    next_step = "use one of the profiles and setting names in pipeline.PROFILES"


class SettingNotChosen(ErnaError):
    """A setting the run needs is REQUIRED in its profile: nobody has chosen it yet (pipeline.setting)."""
    code = "E104"
    next_step = ("choose the value with Garrett (and Walker, if it is a method question), write it into "
                 "pipeline.PROFILES and mark it in PROVISIONAL")


class WrongProfile(ErnaError):
    """A step was asked to run on a profile it can't serve (pipeline.segment_block on a profile with no cable moves)."""
    code = "E105"
    next_step = "use the step that fits this profile's block_split, or check which profile this recording belongs to"


class NotInCaseTable(ErnaError):
    """The block isn't listed once in the case tables' blocks.csv, or its study isn't listed once with a target for
    each lead in place in cases.csv (pipeline.run_block)."""
    code = "E106"
    next_step = "add or fix the block's row in blocks.csv and its study's row in cases.csv (clean_dbs case tables)"


class CaseNotSettled(ErnaError):
    """The block's case-table status isn't "match": the lab sheet and the recording disagree ("conflict") or only the
    sheet lists it ("sheet_only") (pipeline.run_block)."""
    code = "E107"
    next_step = "settle the row in the case tables; a rule for sheet_only and conflict rows is on Garrett's list"


class StimContactsNotHandled(ErnaError):
    """The block table's stim contacts don't name the contacts in rising order (blank, text, "2-4-3"), so segment_block
    can't name the block's runs (pipeline.run_block). Stage 2: contacts that aren't one digit per run."""
    code = "E108"
    next_step = ("fill the block's stim_contacts in blocks.csv (contact digits in the order stimulated, e.g. 2-3-4 or "
                 "3-4); a blank is read from the file's ChnA store when it has one (the switching headstage of uh3002 "
                 "and uh3003)")


class NotAnIncrementRun(ErnaError):
    """The block's name isn't an increment run, or carries a do-not-use mark (pipeline.run_block)."""
    code = "E109"
    next_step = "run_block takes stage 1 increment blocks only; other protocols need their own path"


class BlockNotLaidOut(ErnaError):
    """segment_block couldn't lay the block out: fewer than 2 cable moves, no pulse table, no lfp stream, a broken
    impedance or flag table (pipeline.run_block, from segment_block's ValueError)."""
    code = "E110"
    next_step = ("read the message: check the block's pulse table and pauses (is it really a 2-3-4 increment run?) "
                 "and its streams in the cleaned file")


class NoProfile(ErnaError):
    """No profile fits the recording: a cohort or stage no profile covers, a pulse table that contradicts the stage,
    or a cortical-stimulation run that isn't listed as a stimulation run in motif_runs.csv (check.choose_profile)."""
    code = "E111"
    next_step = ("check the file's cohort and stage (info attributes) and, for MOTIF and DLPFC runs, its row in "
                 "motif_runs.csv. A cohort with no profile needs one written in pipeline.PROFILES first")


class NotACleanedFile(ErnaError):
    """The path isn't a cleaned clean_dbs version 7 file (or a UH version 6 one: check.readable): missing, a raw TDT
    folder, a BrainVision or .mat file, an HDF5 file without clean_dbs's version, or a cleaned file from another
    version (check.check_block)."""
    code = "E112"
    next_step = "clean the recording with clean_dbs version 7 and pass its .h5 file"


class UnusableStream(ErnaError):
    """A stream the profile reads can't be used as stored: no lfp stream, units other than volts, a sample rate too
    low for the steps, or lead contacts that aren't lead1 and lead2 (pipeline.check_streams)."""
    code = "E113"
    next_step = ("check the stream's attributes and channel groups in the cleaned file; a fix belongs in clean_dbs, "
                 "not in a rename here")


class ProfileNotBuilt(ErnaError):
    """A profile fits the recording, but its path through the pipeline isn't written yet (check.check_block): stage 2
    today."""
    code = "E114"
    next_step = "wait for that profile's units (stage 2, Phase D/E), or run it by hand"


class UnknownLeadModel(ErnaError):
    """The study's lead model in cases.csv is blank, or isn't one whose contact layout the profile's pairs fit
    (pipeline.LEAD_LAYOUTS)."""
    code = "E115"
    next_step = ("fill in lead_model for the study in cases.csv. A new model needs its contact layout added to "
                 "pipeline.LEAD_LAYOUTS, and a layout other than 1-3-3-1 needs its own pairs first")


class FlagTableUnreadable(ErnaError):
    """The cleaned file's /flags group is missing, or a flag table (saturation_<stream>, new_segments) lacks a column
    or has columns of different lengths (pipeline.block_flags)."""
    code = "E116"
    next_step = "re-clean the recording with clean_dbs version 7, which writes every flag table whole"


class CaseRowsBroken(ErnaError):
    """A case-row table for recordings with no lab sheet (case_rows.read_case_rows) breaks its format: a column
    missing, a status other than documented, inferred or not documented, a value and its status that don't fit, an
    unknown lead model, a recording listed twice, or an inferred value with no note saying how."""
    code = "E118"
    next_step = "fix the rows the message lists (the format is in case_rows.py and examples/case_rows.csv)"


class PulseAuditFailed(ErnaError):
    """A profile that may use unconfirmed pulses only after the pulse audit (pulses.stim_audit) found a marker with
    no artifact, a duplicate marker, or an artifact with no marker."""
    code = "E117"
    next_step = ("look at the audit's missing and unmarked lists; a rule for running such a recording anyway (drop the "
                 "affected groups) is Garrett's call")


class NotCrosstalkProtocol(ErnaError):
    """A crosstalk block whose stim table doesn't fit the lab's uh3_crosstalk_noSwitch protocol as the TDT logs it
    (crosstalk.label_events): a step that can't be named, or firing rows whose count doesn't fit their condition (uh3001,
    whose currents don't say which voice fired; the burst-assay blocks of uh3004 and uh3005, another protocol)."""
    code = "E119"
    next_step = ("a rule for this block's protocol or logging: uh3001 from the sequence order or the artifacts, the "
                 "burst-assay blocks from their own parameter file")


class HandFixNotBuilt(ErnaError):
    """Sarah's code skips this block (tables/hand_fixes.csv, fix "refuse"), or cuts its events by row numbers made for
    a pulse table of another length (fix "cut_rows"): run as it is, it would keep pulses, or a block, she left out
    (pipeline._stage1_front, segment_block)."""
    code = "E120"
    next_step = ("a block she skips stays refused (the reason names her lines and note); for a cut, check her rows "
                 "against this file's pulse table (tables/hand_fixes.csv)")


class HandCutApplied(ErnaWarning):
    """Sarah's hand cut of this block's pulse table was applied: rows at one end, by her row numbers, go into no
    segment (tables/hand_fixes.csv, fix "cut_rows"; pipeline.segment_block)."""
    code = "W105"
    next_step = "nothing: the cut is hers and was checked against the block's pulse table; the reason names her note"


class StimContactsFromStore(ErnaWarning):
    """The block table lists no stim contacts, and the file's ChnA store, which logs the contact with every pulse,
    gave them (the switching headstage of uh3002 and uh3003; pipeline.segment_block, segment.split_by_store)."""
    code = "W106"
    next_step = "nothing: her code splits these blocks by the same store (preprocess.m:246-251); the reason names the runs"


class StimContactFromArtifact(ErnaWarning):
    """A stage 2 run's stim contact was read from its signal: the contact that reads flat while the others carry the
    artifact, because blocks.csv gives none (a blank, or a file it doesn't list) (stage2.flat_contact)."""
    code = "W107"
    next_step = ("nothing, unless the lab's notes say otherwise: in the 48 known runs the flat contact was the stim "
                 "contact every time; the reason gives the margins")


class RestNotUsable(ErnaWarning):
    """The block's rest window can't be placed: an impedance check logged outside the recording, so where its after
    effect ends isn't known (segment.rest_window)."""
    code = "W101"
    next_step = ("nothing for the ERNA measures, which don't use rest. If rest is needed, check the impedance table "
                 "in the cleaned file against the recording's clock")


class SaturatedChannels(ErnaWarning):
    """clean_dbs's saturation flags fall inside a segment's window: a channel sat flat at its own maximum or minimum
    for 1 ms or more, the sign of the amplifier hitting its ceiling, though only a channel flat for the whole block is
    checked against the rail (pipeline.segment_block). The signal is kept; whether to drop the epochs that overlap is
    a later choice."""
    code = "W102"
    next_step = ("look at those channels over the flagged times. If a channel of a pair the ERNA uses was clipped, "
                 "the averages of epochs overlapping it are suspect")


class NoDoNotUseList(ErnaWarning):
    """A UH block cleaned with clean_dbs version 6 (no do-not-use flags in the file: an increment or crosstalk block,
    or a stage 2 recording) that has no row in the case folder's dnu_channels.csv: no channel is marked bad, because
    none is known, which isn't the same as none bad (crosstalk.table_bads)."""
    code = "W104"
    next_step = "check the lab's do-not-use sheet for this block, and add its row (even one naming no channel)"


class RecordingGap(ErnaWarning):
    """A BrainVision recording restarted after missing data inside a segment's window (clean_dbs's flags/new_segments,
    pipeline.segment_block). Epochs across the restart span missing time."""
    code = "W103"
    next_step = ("check the epochs around the restart; an epoch that spans it holds samples that weren't recorded "
                 "next to each other")


#--- pulses and labels (E2xx) ---

class PulseLabelMismatch(ErnaError):
    """The labels don't line up one to one with the pulses marked in the signal (epoch.label_pulses)."""
    code = "E201"
    next_step = ("label the pulses from the same stim table to_mne read, with the same voice and confirmed_only "
                 "setting, and the same segment rows")


class NoPulseLabels(ErnaError):
    """None of the pulses (of a block or a segment) could be named with a condition (pipeline.block_labels,
    pipeline.average_conditions)."""
    code = "E202"
    next_step = ("check that the block's profile fits its pulse table: classify_pulses needs a count and a period per "
                 "pulse (TDT). A BrainVision table needs its own labeller")


class UnlabelledPulses(ErnaWarning):
    """Some of a segment's pulses have no condition and are left out of the averages (pipeline.average_conditions)."""
    code = "W201"
    next_step = ("nothing if these are the leftover pulses classify_pulses warned about. If many are missing, check the "
                 "block's pulse table and its stim protocol")


#--- segments and rereferencing (E3xx, W3xx) ---

class LeadNotInLeads(ErnaError):
    """The signal holds contacts of a lead that isn't in the leads list (pipeline.preprocess_segment)."""
    code = "E301"
    next_step = "remove a lead that isn't in place with drop_absent_lead, or add it to leads"


class NoUsablePair(ErnaError):
    """A lead has no bipolar pair left once do-not-use and stimulated contacts are out (pipeline.preprocess_segment)."""
    code = "E302"
    next_step = ("check this lead's do-not-use contacts in the lab's sheet. If they are right, this block gives no "
                 "bipolar signal for this lead")


class TooFewLeadContacts(ErnaError):
    """The stimulated lead has fewer than 4 contacts left once the do-not-use ones are out, so the block is skipped, as
    Sarah's preprocess.m:195-201 ("if contacts 2-3-4 aren't in the brain, then we aren't stimulating the brain").
    Hers counts any 4 of the lead's contacts (pipeline._stage1_front)."""
    code = "E303"
    next_step = ("check this lead's do-not-use contacts in the lab's sheet (cannula contacts are listed there). If they "
                 "are right, the lead wasn't stimulating the brain in this block")


class NoUsableEcog(ErnaWarning):
    """No ECoG pair or strip is usable, so the segment has no ECoG output (pipeline.preprocess_segment)."""
    code = "W301"
    next_step = ("nothing, if no strip was placed: the ERNA measures use DBS only. If a strip was placed, check its "
                 "do-not-use contacts")


class NoUsableEmg(ErnaWarning):
    """Every EMG channel is do-not-use, so the segment has no EMG output (pipeline.preprocess_segment)."""
    code = "W302"
    next_step = "nothing for the ERNA measures, which don't use EMG. Check the do-not-use sheet if EMG was expected"


#--- epochs and averages (E4xx, W4xx) ---

class EpochsDropped(ErnaWarning):
    """A condition averaged fewer pulses than carry its label, because an epoch ran past the segment's data
    (pipeline.average_conditions)."""
    code = "W401"
    next_step = ("expected for the last burst_10 of a segment, which Sarah's code skips too (current parse.m:391-392). "
                 "For any other condition, check the segment's data window against its last pulses, and the "
                 "condition_windows warnings for a condition that got no window at all")


class UnusableAverage(ErnaWarning):
    """A condition's average has no epochs or holds NaN (a window too short for the baseline), so it is left out
    (pipeline.average_conditions)."""
    code = "W402"
    next_step = ("check the condition's window (condition_windows) and how many of its epochs survived. Its waveform "
                 "can't be used for de-artifacting or measures")


class SaturatedEpochs(ErnaWarning):
    """Some of a condition's epochs overlap a stretch clean_dbs flagged as saturated (pipeline.average_conditions).
    They are averaged like the rest; dropping them is a later choice."""
    code = "W403"
    next_step = ("look at the flagged channels in those epochs. If a channel of an ERNA pair was clipped, the "
                 "condition's average on that channel is suspect")


class EpochStartMismatch(ErnaError):
    """An average doesn't start where the de-artifacting and post-processing steps assume (2 ms before the pulse, -98
    samples at 48.8 kHz), or the profile asks for another start (epoch.check_lead_in)."""
    code = "E401"
    next_step = ("average with epoch.average_segment's default start (-2 ms). Another start needs the de-artifacting "
                 "and post-processing windows rewritten for it first")


#--- de-artifacting (E5xx) ---

class NoSinglePulse(ErnaError):
    """A segment has no single-pulse average, which both artifact branches subtract or align to (pipeline.run_block)."""
    code = "E502"
    next_step = ("check the segment's pulse labels (block_labels) and the W401/W402 warnings: the singles may be "
                 "unlabelled, or their average dropped")


class RefractoryPairCount(ErnaError):
    """De-artifacting needs exactly one refractory pair (gap minus 0.1 ms under 0.4 ms, her isi) for its template."""
    code = "E501"
    next_step = ("check this segment's pair conditions. With no refractory pair, only the not-de-artifacted branch can "
                 "run; with more than one, say which pair builds the template")


class BadPairGap(ErnaError):
    """A pair's measured gap (pipeline.pair_gaps) isn't a finite time of at least one sample, so the pair can't be
    shifted back by it (deartifact.check_gap)."""
    code = "E503"
    next_step = ("check the pair's pulse times in the stim table: its two pulses are at the same time, out of order, "
                 "or not recorded")


class ChannelsLeftOut(ErnaWarning):
    """Channels that are NaN or flat in a condition's average can't be aligned, trimmed or smoothed, so they are left
    as NaN rows, each with a reason (pipeline.clean_conditions)."""
    code = "W501"
    next_step = ("check the channel's contacts in the raw data (a saturated, disconnected or shorted contact). The "
                 "other channels are cleaned as usual")


class ConditionLeftOut(ErnaWarning):
    """A condition couldn't be post-processed as a whole (too short to trim or crop), so it is left out
    (pipeline.clean_conditions)."""
    code = "W502"
    next_step = ("check the condition's epoch length (condition_windows) against the alignment window, the 2 ms trim "
                 "and the demean windows, and any artifact peaks passed in for the trim")


class AlignedToOtherFeature(ErnaWarning):
    """A de-artifacted condition locked onto a different feature of the template than the single pulse did (its
    aligned peak sits more than 2 samples from the single's), e.g. a trough where the single locked onto a peak. Every
    condition is trimmed on the single's aligned peak, so that row's time 0 is off its own matched feature, and its
    template subtraction may be off too (pipeline.clean_conditions). Hers selects features the same way, silently."""
    code = "W503"
    next_step = ("look at the row's de-artifacted and not-de-artifacted waveforms for that condition; leave its "
                 "latencies out if the artifact wasn't removed")


class ArtifactLagUnclear(ErnaWarning):
    """The cortical path couldn't find a clear artifact peak 0 to 1 ms after the markers on the lead (its peak isn't
    5 times the quiet stretch before the marker), so time 0 falls back on the pulse audit's first artifact step."""
    code = "W601"
    next_step = "check the lead's probe average by eye; the epochs may sit up to a few tenths of a ms off the peak"
