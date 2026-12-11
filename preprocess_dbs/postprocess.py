"""Sarah's postprocess.m: the cleanup after de-artifacting (trim to the artifact peak, crop and demean, detrend choice,
adaptive Savitzky-Golay smoothing, baseline)."""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def trim_to_artifact(data,peaks,fs):
    """
    Cuts every channel so it starts 2 ms before its artifact peak, so all channels and conditions line up on the
    artifact. Sarah's postprocess.m:399-470.
    Each channel's peak is given as a position inside Sarah's alignment window, which starts at epoch sample
    round(0.002*fs) - 1 = 97; so the peak sits at epoch sample 97 + peak. The new start is round(that) - round(2 ms)
    (98 samples at 48.8 kHz, 2.007 ms), so the ROUNDED peak lands at sample 98 of the trimmed signal, which is time 0 on
    Sarah's time axis (it starts at -98 samples, postprocess.m:552). A fractional peak sits within half a sample
    (0.01 ms) of time 0. Channels can start at different samples, so all are cut to the shortest. Sarah cuts each
location (one lead, one ECoG strip) to its own shortest (postprocess.m:424-465): pipeline._finish_condition passes
one location's channels at a time.

    Two deliberate differences from Sarah (see notes_for_walker.md):
    - Callers pass the SINGLE pulse's peaks after its alignment shift (deartifact_segment's peaks["single"] +
      shifts["single"]) for every condition: one reference per channel. The template was aligned onto the single
      pulse and every condition, the single too, was then moved onto the template, so the single's peak after its
      shift is the point they all share. The single's shift is small (under 0.1 sample without her blanking, up to
      about 1.2 samples with it on uh3021). Sarah trims each condition on its own peak measured before it was moved,
      so each is off by its own alignment shift. This function doesn't enforce that; the caller passes the peaks.
    - The rounded peak sits at time 0. Sarah's start, round(peak) counted from 1, is one sample later, so her peak sits
      about 0.02 ms before time 0. This moves more than the time axis: every later window (the demean, the drift fit,
      the median baseline) counts samples from the start, so they all sit one sample earlier than hers, which changes
      some waveforms by a few percent and can tip a detrend choice across her thresholds. Garrett chose this on
      2026-12-08 over copying her start.
    Python's round sends exact halves to the even number (MATLAB rounds them away from zero); a refined peak landing
    exactly on .5 is practically impossible, so this is noted, not handled.

    Input:
    data: one condition's cleaned average, channels x time (the stim at 2 ms), e.g. deartifact_segment's
        cleaned["single"].data
    peaks: one per channel, the artifact peak's position in Sarah's alignment window (samples from the window start,
        counted from 0; can be a fraction), e.g. deartifact_segment's peaks["single"] + shifts["single"]
    fs: sampling freq, usually 48.8 kHz
    Returns: a new array, channels x (the shortest channel's length), each channel starting 98 samples before its
        (rounded) artifact peak. The input isn't changed
    """
    window_start = round(0.002*fs)-1 #Sarah's alignment window starts here (97), so the peaks count from here
    two_ms_in_samples = 0.002*fs #97.66, rounded to 98 below
    trimmed_channels = []
    for ch in range(data.shape[0]):
        peak_position = window_start + peaks[ch] #the peak's position in the whole epoch
        new_start = round(peak_position)-round(two_ms_in_samples) #98 samples before the rounded peak
        #fail loudly: a negative start would silently count from the END (data[ch, -1:] keeps only the last sample),
        #and a start past the end would leave nothing, cutting every channel to length 0
        if new_start < 0 or new_start >= data.shape[1]:
            raise ValueError(f"channel {ch}: artifact peak {peaks[ch]} gives a trim start of {new_start}, outside the "
                             f"{data.shape[1]}-sample epoch; can't keep 2 ms before it")
        trimmed_channels.append(data[ch,new_start:])
    #channels can start at different samples, so their pieces differ in length: cut all to the shortest
    shortest = min(len(piece) for piece in trimmed_channels)
    output = np.zeros((data.shape[0],shortest))
    for ch in range(data.shape[0]):
        output[ch] = trimmed_channels[ch][:shortest]
    return output

def crop_and_demean(data, fs, crop_ms=None):
    """
    Cuts the end off each channel, then subtracts each channel's level, the average of a pre-artifact mean (m1, -2 to
    -1 ms) and a post-artifact mean (m2, about +1 ms to the end; with her indexing it starts at +0.96 ms). Sarah's
    postprocess.m:573-579 (current copy).
    Where the signal ends (Garrett's choice, 2026-12-06): her current code keeps the whole response up to
    round(0.4 ms * fs) samples (20 at 48.8 kHz) before the end of the trimmed epoch (current postprocess.m:573,
    "trim 0.4ms off end (next pulse?)"). The epoch already stops 0.1 ms before the next pulse (0.2 ms for a pair), so
    the signal ends about 0.5 ms (0.6 ms) before it. Her June copy cut at 45 ms after the artifact peak instead (June postprocess.m:571-574); crop_ms=45
    gives that, to compare with her older files. Her saved uh3021 outputs came from the current rule (each of her DBS
    bipolar outputs is 72 samples shorter than its de-artifacted average: her trim start, 52, then these 20).
    Sample counts are rounded MATLAB's way, halves away from zero (at 6.25 kHz 0.4 ms is 2.5 samples: 3 are dropped).
    m2 and the later steps' windows (the drift fit, the median baseline) run to the signal's own end, so they lengthen
    with it: m2 covers the whole late response, not just the first 45 ms (Q6).
    Both windows skip the artifact itself but the artifact stays in the signal.
    The post-artifact window has ERNA in it because ERNA swings up and down, it mostly averages out to around zero.
    But its first, biggest swings don't fully cancel, so a big response nudges the level. Using only a late window
    (e.g. 25-45 ms, after the ERNA has died out) could increase rigor (open question Q6, in notes_for_walker.md).
    Sarah's comment calls this a "general/dirty demean" on purpose; the final median baseline (postprocess's last
    step) sets the level again.
    Input:
    data: the output of trim_to_artifact, channels x time, the artifact peak at sample 98 (time 0)
    fs: sampling freq in hz
    crop_ms: None (the default) for her current rule, the last round(0.4 ms * fs) samples dropped. A number keeps -2 ms
        to +crop_ms ms around the artifact peak (98 + round(crop_ms * fs / 1000) samples: 2295 for 45 at 48.8 kHz), or
        all of the signal if it is shorter
    Return:
    demeaned: a new array, channels x the kept samples, each channel centered on its level. The input isn't changed
    Raises ValueError if crop_ms isn't positive, if fs is below 1 kHz (m1's 1 ms would hold no whole sample), or if the
    kept signal is too short for m2 (145 samples or fewer at 48.8 kHz, e.g. 165 or fewer in with the default rule),
    which would otherwise turn every value into NaN.
    """
    #fail loudly: below 1 kHz, 1 ms rounds to 0 samples and m1 would be empty (NaN), and m2's start could count from
    #the end. No recording in the lab's cohorts is that slow
    if fs < 1000:
        raise ValueError(f"fs = {fs} Hz is too low: the demean windows need at least 1 sample per ms")
    #her MATLAB round (halves away from zero) for every sample count here, so a rate where a count lands on .5 still
    #matches hers
    before = _round_half_up(0.002*fs) #98 samples before the artifact peak
    if crop_ms is None:
        #her current rule: up to 0.4 ms before the end. max(..., 0): with fewer samples than that, keep none (a negative
        #end would count from the end and keep almost everything); the length check below then stops it
        end = max(data.shape[1] - _round_half_up(0.0004*fs), 0)
    else:
        #fail loudly: 0 or a negative crop_ms would keep only the 2 ms before the peak, or less
        if crop_ms <= 0:
            raise ValueError(f"crop_ms must be a positive number of ms after the artifact peak, got {crop_ms}")
        end = _round_half_up(crop_ms/1000*fs) + before #her June rule with crop_ms=45: 2197 + 98 = 2295 samples
    crop = data[:,:end]
    #fail loudly: with 145 samples or fewer, m2's window (from sample 145) is empty, its mean is NaN, and so is every
    #output value
    m2_start = _round_half_up(0.003*fs)-1 #her sample round(3 ms * fs), counted from 1
    if crop.shape[1] <= m2_start:
        raise ValueError(f"only {crop.shape[1]} samples: too short for the post-artifact window (sample "
                         f"{m2_start} on)")
    m1 = np.mean(crop[:,:_round_half_up(0.001*fs)], axis=1, keepdims=True) # the first 1ms slice(prestim baseline, -2->-1ms) because it is relatively quiet to demean
    m2 = np.mean(crop[:,m2_start:],axis=1, keepdims=True) # 1ms after artifact peak through the end
    demeaned = crop - ((m1+m2)/2)
    return demeaned


def fit_drifts(signal,fs):
    """
    Fits both a line and a parabola to the slow drift that runs through each recording, mostly from the amplifier and
    electrode recovering after the pulse. The drift is slow compared to ERNA, but ERNA inside the window can still pull
    on the fit a little. Part 1 of Sarah's detrend choice (postprocess.m:583-600).
    The window is every sample after 3 ms (about 1 ms after the artifact peak) and before the last sample's time minus
    0.5 ms. That keeps the artifact and the edge out of the fit. We fit on that window (a mask and np.polyfit), then
    evaluate the curves over the entire signal, since they get subtracted from all of it.
    Input:
    signal: one channel (1-D) from crop_and_demean, the artifact peak at about 2 ms
    fs: sampling freq in Hz
    Returns:
    linear_drift: the fitted line, evaluated at every sample
    quadratic_drift: the fitted parabola, evaluated at every sample. Outside the window it's extrapolated and can bend
        away sharply. The longest stretch it's extrapolated over is the first 3 ms, where the artifact is anyway
        (Sarah's method; see Q2)
    mask: True for the samples the fits used
    Raises ValueError if fewer than 3 samples are in the window, since a parabola needs at least 3 points.
    """
    time_axis = ((np.arange(len(signal)))/fs*1000) #array the length of the signal in ms
    mask = (time_axis > 3) & (time_axis < (time_axis[-1]-0.5)) #window to fit the drift on: after 3 ms to avoid the artifact, until 0.5 ms before the end to avoid edge effects
    #fail loudly: a parabola needs at least 3 points (a short signal from crop_and_demean can leave fewer)
    if mask.sum() < 3:
        raise ValueError(f"only {mask.sum()} samples in the drift window: too few to fit a parabola")
    line_fit = np.polyfit(time_axis[mask], signal[mask], deg=1)
    parabola_fit = np.polyfit(time_axis[mask],signal[mask],deg=2) #deg 2 is quadratic fit
    linear_drift = np.polyval(line_fit,time_axis)
    quadratic_drift = np.polyval(parabola_fit,time_axis) #when extrapolating a parabola, it can bend away sharply from the data but this is most prominent where artifact is anyway.
    return linear_drift, quadratic_drift, mask


def score_drifts(signal, linear_drift, quadratic_drift, mask):
    """
    Scores the drift window for three versions of one channel: as it is, minus the linear drift, and minus the
    quadratic drift. A smaller score means the window is smaller compared to that version's own largest value, which
    usually means more drift was removed (it can't tell drift from response, though). Part 2 of Sarah's detrend choice
    (postprocess.m:601-610).
    Each version is scaled by its own largest absolute value, then scored as the mean absolute value inside the window.
    In real data the largest value is usually the artifact, so the three end up on about the same scale, but that's an
    assumption, not a guarantee. Sarah calls these scores "rms", but they're mean absolute values (open question Q2 in
    notes_for_walker.md). A version that's all zeros gives 0/0, so its score is NaN.
    Input:
    signal: one channel (1-D) from crop_and_demean
    linear_drift, quadratic_drift, mask: from fit_drifts on that same signal
    Returns: a list of three scores, in the order none, linear, quadratic
    """
    signals = [signal,(signal-linear_drift),(signal-quadratic_drift)] #the three versions to compare
    scores = []
    for x in signals:
        scaled = x/(np.max(np.abs(x))) #its biggest point becomes +-1
        score = np.mean(np.abs(scaled[mask])) #how far from flat it is, inside the drift window only
        scores.append(score)
    return scores


def choose_detrend(scores,condition):
    """
    Picks which detrend to use for one DBS channel (none, linear or quadratic) from its three scores, using Sarah's
    rule. Part 3 of her detrend choice (postprocess.m:612-655).
    Branch A, bursts 1-9: their epochs are too short for a quadratic, so only none and linear are compared. The two
    scores are normalized by the larger one, and linear wins if it at least halves the score.
    Branch B, everything else (single, pairs, probes, burst_10): all three scores are normalized by the largest, then
    checked in order, and the first rule that matches wins:
    1. quadratic, if it cuts the score by at least 35% (q <= 0.65 n) and is at least 0.10 lower than linear (an
       absolute difference in normalized scores, not 10% of linear's)
    2. linear, if the quadratic cuts it by 35% but isn't 0.10 lower than linear (not worth the extra bend)
    3. linear, if the quadratic doesn't cut it by 35% but linear's normalized score is at most 0.85
    4. none otherwise
    Rule 3's comment in her code says "linear provides 25% reduction", but the code only requires linear's score to be
    at most 85% of the LARGEST score. That needn't be an improvement over no detrending at all: scores 0.2, 0.4, 1.0
    pick linear even though linear doubles the score (open question Q2 in notes_for_walker.md). Copied as her code runs.
    Input:
    scores: the three scores from score_drifts, in the order none, linear, quadratic
    condition: the condition's name, e.g. "single", "burst_3", "paired_0.96_1"
    Returns: "none", "linear" or "quadratic"
    """
    scores = scores.copy()
    #branch A: Sarah's nine short-burst names exactly (an allow-list), so burst_10, burstprobes_ and anything new go to B
    short_bursts = [f"burst_{x}" for x in range(1,10)]
    if condition in short_bursts:
        burst_scores = np.array(scores[0:2]) #none and linear only
        none_burst_normalized, linear_burst_normalized = burst_scores/np.max(burst_scores)
        if linear_burst_normalized <= none_burst_normalized/2: #linear at least halves the score
            return "linear"
        else:
            return "none"
    #branch B: all three, normalized by the largest, checked in order (the first match wins)
    else:
        n, l, q = np.array(scores)/np.max(scores)
        if q <= 0.65*n and q - l <= -0.10: #rule 1: quadratic cuts 35% and beats linear by 0.10
            return "quadratic"
        elif q <= 0.65*n and q-l > -0.10: #rule 2: quadratic helps, but not enough beyond linear
            return "linear"
        elif q > 0.65*n and l <= 0.85: #rule 3: quadratic doesn't help much, linear does a little
            return "linear"
        else: #rule 4: neither helps enough
            return "none"


def detrend_channel(signal,fs,condition,channel_type):
    """
    Detrends one channel the way Sarah does (postprocess.m:583-655): DBS channels get the drift picked by her rule taken
    off; ECoG channels are left as they are (her code skips them). Any other type (EMG, misc) raises an error: her code
    leaves EMG out of this step (postprocess.m:548), so getting one here means the caller made a mistake.
    For DBS this chains the three parts: fit_drifts (a line and a parabola), score_drifts (scores the drift window for
    each option), choose_detrend (her rule), then subtracts the chosen drift from the whole signal ("none" subtracts
    nothing).
    Input:
    signal: one channel (1-D) from crop_and_demean
    fs: sampling freq in Hz
    condition: the condition's name, e.g. "single", "burst_3" (bursts 1-9 use her simpler rule)
    channel_type: the channel's MNE type as to_mne sets it, "dbs" or "ecog" (her code checks whether the type contains
        "ecog"; to_mne's types are exact)
    Returns: the detrended signal (a new array, the input isn't changed) and the choice: "none", "linear" or "quadratic"
    Raises ValueError for any channel_type other than "dbs" or "ecog".
    """
    #fail loudly: only DBS and ECoG belong here (an allow-list, like the short bursts in choose_detrend)
    if channel_type not in ("dbs", "ecog"):
        raise ValueError(f"detrend_channel takes 'dbs' or 'ecog' channels, got {channel_type!r}")
    if channel_type == "ecog":
        return signal.copy(), "none" #ECoG skips detrending (a copy, so changing the result can't change the input)
    else:
        linear_drift, quadratic_drift, mask = fit_drifts(signal,fs)
        scores = score_drifts(signal,linear_drift,quadratic_drift,mask)
        choice = choose_detrend(scores,condition)
        #the choice word picks the drift to take off
        chosen_drift = {"none":np.zeros(len(signal)), "linear":linear_drift, "quadratic":quadratic_drift}[choice]
        detrended_signal = signal - chosen_drift
        return detrended_signal, choice



def moving_mean(x,window):
    """
    Averages each sample with its neighbors, the way MATLAB's movmean does (Sarah uses it for the smoothing features,
    postprocess.m:682-690). The window is centered on each sample, with (window-1)/2 samples on each side.
    Near the edges there aren't enough neighbors, so the window shrinks and averages only the samples that exist, like
    movmean. With a 5-sample window, the first sample is the mean of samples 0-2.
    Input:
    x: a 1-D signal with no NaN or Inf
    window: how many samples to average, a positive odd number
    Returns: the smoothed signal, the same length as x
    Raises ValueError for an even or non-positive window. An even window has no middle sample, and MATLAB's rule for
    placing it (one extra sample before) isn't copied here.
    Raises ValueError if x has NaN or Inf. pandas quietly leaves them out of the average, while movmean spreads a NaN to
    every window it touches, so the two would differ without any warning.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"Window must be a positive odd number, got {window}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x has NaN or Inf values")
    smoothed = pd.Series(x).rolling(window, center=True, min_periods=1).mean().to_numpy()
    return smoothed


def _round_half_up(x):
    """
    Rounds a positive number like MATLAB's round: halves go up (2.5 -> 3). Python's round sends halves to the even
    number (2.5 -> 2), which can change a window or guard length at some sampling rates (e.g. LONG at 27.5 kHz).
    """
    return int(np.floor(x + 0.5))


def _odd_window(seconds,fs):
    """
    Turns a window length in seconds into a whole, odd number of samples, so the window has a middle sample. Same as
    Sarah's round(seconds*fs), plus 1 if even (postprocess.m:678-681, 688-689).
    Python rounds exact halves to the even number, and MATLAB rounds them away from zero. That never changes the result
    here: of the two candidates one is even, and adding 1 to it lands on the same odd number. (Neither of her windows
    lands on a half at 48828.125 Hz anyway.)
    """
    window = round(seconds*fs)
    if window % 2 == 0:
        window += 1
    return window


def smoothing_features(signal,fs):
    """
    Computes the two features Sarah's adaptive Savitzky-Golay uses to pick a smoothing state at each sample
    (postprocess.m:674-691). Both are built from moving RMS values (square, average over a window, square root).
    - activity: how fast the signal is changing. The moving RMS of the slope plus half the moving RMS of the bend
      (second derivative), over a 0.1 ms window (5 samples at 48.8 kHz). It spikes at the artifact. Sarah's
      activity_fast.
    - envelope: how big the signal is. The moving RMS of the signal itself over a 1.5 ms window (73 samples at
      48.8 kHz), so it changes slowly. It stays high through the response and falls as the response fades. Sarah's
      energy_slow.
    Each is divided by its own max, so both stay between 0 and 1 with a max of exactly 1, and her state thresholds
    (0.4, 0.2, 0.25) apply.
    The slope is per second and the bend per second squared, so they aren't on the same scale. For a wave at frequency
    f, the bend is about 2*pi*f times the slope (about 1,900 times for a 300 Hz ERNA, far more at the artifact), so
    activity is really just the scaled moving RMS of the bend; the slope only matters for content slower than about
    0.3 Hz. Copied as her code runs; see notes_for_walker.md.
    Input:
    signal: one channel (1-D) from detrend_channel
    fs: sampling freq in Hz
    Returns: activity, envelope (each the same length as signal, between 0 and 1)
    Raises ValueError for a flat signal. Its max is 0, so scaling would divide by 0 and quietly give NaN (Sarah's code
    doesn't check).
    """
    #slope and bend, per second like Sarah's (diff is one sample shorter, so a 0 in front keeps the length)
    dx = np.concat(([0.0],np.diff(signal)))*fs
    ddx = np.concat(([0.0],np.diff(dx)))*fs
    feature_window = _odd_window(0.0001,fs) #0.1 ms: 5 samples at 48.8 kHz
    envelope_window = _odd_window(0.0015,fs) #1.5 ms: 73 samples
    dx_rms = np.sqrt(moving_mean(dx**2, feature_window))
    ddx_rms = np.sqrt(moving_mean(ddx**2, feature_window))
    combined_rms = dx_rms + ddx_rms/2 #her weights: the bend counts half as much as the slope (but see the docstring)
    signal_rms = np.sqrt(moving_mean(signal**2, envelope_window))
    #fail loudly: a flat signal has nothing to scale (a constant has no slope; all zeros has no size either)
    if np.max(combined_rms) == 0 or np.max(signal_rms) == 0:
        raise ValueError("signal is flat, so its features can't be scaled to 0-1")
    activity = combined_rms/np.max(combined_rms) #0 to 1
    envelope = signal_rms/np.max(signal_rms) #0 to 1
    return activity,envelope

#The three smoothing states, adopted from Sarah's STATE, postprocess.m:668-670. Each one gets its own smoothing window:
#LONG (heavy) for flat stretches, ARTIFACT (very light) for the spike, SHORT (medium) for the ERNA ringing.
LONG = 1
ARTIFACT = 2
SHORT = 3


def smoothing_states(activity,envelope):
    """
    Labels every sample with a smoothing state, using Sarah's state machine (postprocess.m:694-716). The states follow
    what happens after each pulse:
    - LONG -> ARTIFACT when activity is above 0.4 (the spike has started)
    - ARTIFACT -> SHORT when activity is below 0.2 (the spike is over, the ERNA is ringing)
    - SHORT -> LONG when envelope is below 0.25, a quarter of its max (the response has faded)
    Each sample can only move one step, chosen by the state of the sample before it, so the order is always
    LONG -> ARTIFACT -> SHORT -> LONG. This memory is what tells the flat stretch before the pulse apart from the ERNA
    after it: both have low activity, but only one comes after an ARTIFACT.
    Entering ARTIFACT takes 0.4 and leaving it takes 0.2. The gap (hysteresis) keeps a value hovering near one threshold
    from flipping the state back and forth. Landing exactly on a threshold doesn't switch (strict > and <, like hers).
    Input:
    activity, envelope: the two features from smoothing_features (each 0 to 1, the same length)
    Returns: the states, one whole number per sample (LONG, ARTIFACT or SHORT). The first sample is always LONG, whatever
    its features say, like Sarah's state(1) = LONG.
    """

    states = np.zeros(len(activity), dtype=int) #integers that label each smoothing state
    states[0] = LONG #assumes the waveform starts on the flat stretch before the pulse (its features aren't checked)
    for n in range(1,len(states)):
        states[n] = states[n-1] #by default, stay in the same state
        #only the rule for the state we were in gets checked, so a sample moves at most one step
        if states[n-1] == LONG and activity[n] > 0.4: #the spike starts
            states[n] = ARTIFACT
        elif  states[n-1] == ARTIFACT and activity[n] < 0.2: #the spike is over
            states[n] = SHORT
        elif states[n-1] == SHORT and envelope[n] < 0.25: #the response has faded
            states[n] = LONG
    return states


def guard_artifact_onset(states,fs):
    """
    Marks about 0.2 ms before the first artifact as SHORT, as Sarah does (postprocess.m:717-724). It's meant to keep the
    LONG window just before the spike from reaching into the spike and smearing it. Her comment: "so s-g doesnt detect
    sudden spike with long w and high p".
    Only the first ARTIFACT stretch gets a guard (her loop stops at the first one). Like hers, the stretch runs through
    the first ARTIFACT sample itself, so that sample becomes SHORT too (her n0:n includes both ends).
    The guard is round(0.2 ms * fs) samples before the artifact: 10 at 48.8 kHz, so 11 samples become SHORT counting
    the first ARTIFACT sample. It stops at sample 0 if the artifact is closer to the start. The rounding is MATLAB's
    (halves go up): Python's round sends 2.5 to 2, which would differ from hers at some sampling rates (e.g. 12.5 kHz).
    Input:
    states: from smoothing_states
    fs: sampling freq in Hz
    Returns: a new array with the guard applied (the input isn't changed). If there's no ARTIFACT, an unchanged copy.
    """
    states_copy = states.copy() #work on a copy so the caller's array stays the same
    guard = _round_half_up(0.0002*fs) #0.2 ms: 10 samples at 48.8 kHz (MATLAB-style rounding, halves go up)
    mask = states == ARTIFACT
    artifact_idx = np.flatnonzero(mask) #positions of every ARTIFACT sample
    if len(artifact_idx) == 0: #no artifact, nothing to guard
        return states_copy
    #count back from the FIRST artifact sample, but not past sample 0 (a negative start would count from the end)
    start = max(0,artifact_idx[0] - guard)
    states_copy[start:artifact_idx[0]+1] = SHORT #+1 so the first artifact sample is included, like her n0:n
    return states_copy


def state_window(state, activity_value, fs, deartifacted=True):
    """
    The Savitzky-Golay window (samples) and polynomial order for one smoothing state, Sarah's postprocess.m:728-772.
    - LONG (flat stretches): 0.6 ms (29 samples at 48.8 kHz), order 3. Shrinks by up to 30% when activity is high
      ("if signal suddenly gets sharper, reduce smoothing"); activity_value is the activity at the stretch's first sample,
      as she sizes each stretch from its first sample (line 767).
    - SHORT (the response right after the artifact; her comment says R1): 0.3 ms (15 samples), order 2.
    - ARTIFACT: 0.2 ms (11 samples after making it odd) for de-artifacted data, 0.1 ms (5 samples) otherwise, order 2.
    Then, like hers, the window is rounded, made odd (Savitzky-Golay needs a middle sample) and made at least order + 2
    (Sarah's minimum; more points than the fitted curve has coefficients). All rounding is MATLAB's (halves go up), so
    the windows match hers at any rate; with Python's round, LONG's first rounding would differ at e.g. 27.5 kHz.
    At our rate the filter keeps more than 99.9% of a 300 Hz wave in the middle of a stretch (cutoffs 1.8-4.8 kHz for
    the de-artifacted settings, about 11.6 kHz for the 5-sample window), so it mostly removes fuzz above a few kHz;
    the ends of each stretch can differ a little (see notes_for_walker.md).
    Input:
    state: LONG, SHORT or ARTIFACT
    activity_value: activity (0 to 1) at the stretch's first sample; only LONG uses it
    fs: sampling freq in Hz
    deartifacted: True for de-artifacted data (Sarah's longer ARTIFACT window), False for the not-de-artifacted branch
    Returns: window (a whole number of samples, always odd), order. Where her order + 2 minimum lands on an even
    number (4 for order 2: SHORT and ARTIFACT at 10 kHz, the not-de-artifacted ARTIFACT at 20-25 kHz), the window is
    5. Her order of steps would leave 4: MATLAB's sgolayfilt refuses an even window (she only ran 48.8 kHz, where it
    can't happen), and scipy's runs it but fits around the point half a sample after the one it writes, so inside
    that stretch the signal would come out 0.5 samples early (review 2026-12-10; the cortical 10 kHz and crosstalk
    24 kHz recordings). A stretch of exactly 4 samples, filtered before, is now shorter than the window and left as
    it is, like every shorter stretch.
    Raises ValueError for any other state.
    """
    #the starting window and order for each state (her w_long, w_short, w_artifact and p_*)
    if state == LONG:
        window = _round_half_up(0.0006*fs)*(1-0.3*activity_value) #29 samples, up to 30% shorter when the signal is sharp
        order = 3
    elif state == SHORT:
        window = _round_half_up(0.0003*fs) #15 samples
        order = 2
    elif state == ARTIFACT:
        if deartifacted==True:
            window = _round_half_up(0.0002*fs) #10 samples, 11 once made odd
        else:
            window = _round_half_up(0.0001*fs) #5 samples
        order = 2
    else: #fail loudly: without this, an unknown state would crash below with a confusing "window not defined" error
        raise ValueError(f"state must be LONG, SHORT or ARTIFACT, got {state!r}")
    #tidy the window the same way for every state (her lines 767-772)
    window = _round_half_up(window) #LONG's multiply can leave a decimal
    if window%2 == 0: #odd, so the window has a middle sample
        window += 1
    window = max(window,order+2) #enough points for the fit
    if window%2 == 0: #order + 2 can be even (4 for order 2): an even window would move the stretch half a sample early
        window += 1
    return window, order


def find_stretches(states):
    """
    Finds the stretches of the same state, as fenceposts: where each stretch starts, plus the end of the last one
    (Sarah's change_points, postprocess.m:755). Stretch k is states[fenceposts[k]:fenceposts[k+1]].
    For example [1, 1, 2, 2, 2, 3, 1] gives [0, 2, 5, 6, 7]: stretches 0-2, 2-5, 5-6 and 6-7.
    Her version, [1; find(diff(state) ~= 0) + 1; N+1], counts from 1 and ends at N+1; Python's slices stop one short,
    so 0 and the length do the same job here.
    Input:
    states: from smoothing_states (after guard_artifact_onset)
    Returns: the fenceposts, from 0 to len(states), one more than the number of stretches
    """
    mask = np.diff(states) != 0 #True where a sample's state differs from the next one
    state_change_idx = np.flatnonzero(mask)
    state_change_idx += 1 #diff position i sits between samples i and i+1, so the new stretch starts at i+1
    fenceposts = np.concat(([0],state_change_idx,[len(states)])) #add the start of the first and the end of the last
    return fenceposts


def smooth_by_state(signal, states, activity, fs, deartifacted=True):
    """
    Smooths each stretch of the same state with its own Savitzky-Golay window and order, Sarah's segment-wise filtering
    (postprocess.m:757-792).
    - Each stretch is filtered on its own, so it never sees samples from its neighbors and nothing is blended at the
      boundaries (her blending code is commented out, lines 781-789; see notes_for_walker.md).
    - The window and order come from state_window, using the state and activity at the stretch's first sample (her
      w_use(idx(1)), line 767).
    - A stretch shorter than its window is left as it is (her lines 773-775). With the default settings that includes
      the guard stretch before the artifact when it stands alone (11 samples, SHORT window 15).
    - savgol_filter(..., mode='interp') matches MATLAB's sgolayfilt for odd windows (Codex checked the edges against
      her documented method: equal to about 1e-14). Note the argument order: scipy takes (x, window, order),
      MATLAB sgolayfilt(x, order, window).
    Input:
    signal: one channel (1-D), the detrended signal
    states: from smoothing_states, after guard_artifact_onset
    activity: from smoothing_features (only its value at each stretch's first sample is used)
    fs: sampling freq in Hz
    deartifacted: True for de-artifacted data, False for the not-de-artifacted branch (the ARTIFACT window, 11 vs 5)
    Returns: the smoothed signal, a new array the same length as signal (the input isn't changed)
    """
    smoothed = signal.astype(float) #a float copy: skipped stretches keep their raw values, and smoothed values aren't
                                    #cut to whole numbers if the input happens to be integers
    fenceposts = find_stretches(states)
    for k in range(len(fenceposts)-1):
        start = fenceposts[k]
        stop = fenceposts[k+1]
        length = stop-start
        window, order = state_window(states[start],activity[start],fs=fs, deartifacted=deartifacted)
        if (length) < window:
            continue
        smoothed[start:stop] = savgol_filter(signal[start:stop], window, order, mode='interp')
    return smoothed


def subtract_median_baseline(signal, fs):
    """
    Subtracts the median from about 3 ms after the trimmed start to the end, Sarah's last post-processing step
    (postprocess.m:802-804, "subtract erna-era median").
    Her start is round(3 ms * fs) = 146 counted from 1 at 48.8 kHz, so sample 145 here (2.97 ms from the trimmed
    start). The trimmed start is 2 ms before the artifact peak (sample 98), so this window begins about 1 ms after the
    artifact and includes the response from there on (Q6 in notes_for_walker.md). Copied as her code runs.
    Input:
    signal: one channel (1-D), from smooth_by_state
    fs: sampling freq in Hz
    Returns: the signal minus that median, a new array (the input isn't changed)
    """
    start = _round_half_up(0.003*fs)-1 #her round(3 ms * fs) counts from 1; Python counts from 0
    median = np.median(signal[start:]) #from about 1 ms after the artifact to the end
    demedianed_signal = signal-median #subtracted from the whole signal; makes a new array
    return demedianed_signal


def adaptive_smooth(signal, fs, deartifacted=True):
    """
    Sarah's adaptive Savitzky-Golay smoothing for one channel (postprocess.m:663-792), chaining the four pieces in her
    order: the features (activity, envelope), the states, the guard before the artifact, then each stretch smoothed with
    its state's window. Every piece is tested on its own; this only wires them together.
    The median baseline (subtract_median_baseline) is a separate step that comes after.
    Input:
    signal: one channel (1-D), from detrend_channel
    fs: sampling freq in Hz
    deartifacted: True for de-artifacted data, False for the not-de-artifacted branch (the ARTIFACT window)
    Returns: the smoothed signal, a new array (the input isn't changed)
    """
    activity, envelope = smoothing_features(signal,fs) #how fast it changes, and how big it is
    states = smoothing_states(activity,envelope) #LONG, ARTIFACT or SHORT for every sample
    guarded_states = guard_artifact_onset(states,fs) #SHORT for 0.2 ms before the first artifact, and its first sample
    smoothed = smooth_by_state(signal, guarded_states, activity, fs, deartifacted=deartifacted)
    return smoothed


def postprocess_channel(signal, fs, condition, channel_type, deartifacted=True):
    """
    The per-channel steps of Sarah's post-processing for one cropped, demeaned channel (postprocess.m:583-806):
    detrend (DBS only, her choice rule), adaptive Savitzky-Golay smoothing, then the median baseline.
    Input:
    signal: one channel (1-D) from crop_and_demean
    fs: sampling freq in Hz
    condition: the condition's name, e.g. "single", "burst_3" (bursts 1-9 use her simpler detrend rule)
    channel_type: "dbs" or "ecog" (ECoG skips the detrend, as hers does)
    deartifacted: True for de-artifacted data, False for the not-de-artifacted branch (the ARTIFACT window)
    Returns: the finished signal (a new array) and the detrend choice ("none", "linear" or "quadratic"). The choice is
    kept so it can be compared across conditions later (Q2 in notes_for_walker.md).
    """
    detrended, choice = detrend_channel(signal, fs, condition, channel_type) #ECoG comes back unchanged, "none"
    smoothed = adaptive_smooth(detrended, fs, deartifacted=deartifacted)
    finished = subtract_median_baseline(smoothed, fs)
    return finished, choice


def postprocess_condition(data, peaks, fs, condition, channel_types, deartifacted=True, crop_ms=None):
    """
    Sarah's per-condition post-processing for the DBS and ECoG rows of one condition's cleaned average
    (postprocess.m:399-806): trim every channel to 2 ms before its artifact peak, drop the last 0.4 ms (or crop to
    crop_ms after the peak) and demean,
    then for each channel detrend, smooth and subtract the median baseline (postprocess_channel).
    Not included here (callers or later steps handle them): EMG (pass DBS and ECoG rows only; an EMG row raises in
    detrend_channel), the rest data and its filtering, preparing not-de-artifacted pairs (Sarah subtracts the single
    and slices to the test pulse first, postprocess.m:312-357), time axes and saving.
    Input:
    data: one condition's average, channels x time (the stim at 2 ms), all rows at the same sampling rate, e.g.
        deartifact_segment's cleaned[condition].data
    peaks: one artifact peak per channel, positions in Sarah's alignment window. For de-artifacted data pass the SINGLE
        pulse's peaks for every condition (one trim reference per channel, see trim_to_artifact); the
        not-de-artifacted branch keeps its own unmoved peaks
    fs: sampling freq in Hz
    condition: the condition's name, e.g. "single", "burst_3"
    channel_types: "dbs" or "ecog" for each row of data, in the same order
    deartifacted: True for de-artifacted data, False for the not-de-artifacted branch
    crop_ms: where the signal ends, passed to crop_and_demean. None (default): her current rule, up to 0.4 ms before
        the end. 45: her June rule, 45 ms after the artifact peak
    Returns: the finished data (channels x the kept samples, the rounded artifact peak at sample 98 = time 0; e.g. 4906
    for uh3021's single pulse, 2295 with crop_ms=45) and the detrend choice for each channel, in row order
    Raises ValueError if channel_types doesn't have one entry per row. That checks the count only; the caller has to
    keep the types in the same order as the rows.
    """
    #fail loudly: one type per row (a short list would otherwise fail midway, a long one would go unnoticed)
    if len(channel_types) != data.shape[0]:
        raise ValueError(f"{len(channel_types)} channel types for {data.shape[0]} channels")
    trimmed = trim_to_artifact(data, peaks, fs) #all channels at once: each starts 2 ms before its artifact peak
    cropped = crop_and_demean(trimmed, fs, crop_ms) #all channels at once: the end dropped, demeaned
    finished = np.zeros_like(cropped)
    choices = []
    for ch in range(cropped.shape[0]): #then one channel at a time
        finished[ch], choice = postprocess_channel(cropped[ch], fs, condition, channel_types[ch], deartifacted)
        choices.append(choice)
    return finished, choices


#her rest filters (postprocess.m:482-491, current Box copy): 2nd-order Butterworth low-pass then high-pass, in Hz
REST_FILTERS = {"dbs": (1250.0, 0.5), "ecog": (1250.0, 0.1), "emg": (100.0, 0.5)}


def filter_rest(data, fs, channel_type):
    """
    Filters the rest window the way Sarah's postprocess.m does (current Box copy, lines 478-524; she filters rest only
    in the not-de-artifacted branch, since rest has no stim to de-artifact).
    Per channel: mirror-pad by the whole signal on both sides (the signal reversed, before and after), then a
    2nd-order Butterworth low-pass and then high-pass (REST_FILTERS), each applied forward and back, then the padding
    taken off.
    Her filters come from designfilt, which keeps them as second-order sections, and filtfilt pads a one-section
    filter with 6 reflected samples (3 x the order, odd extension); sosfiltfilt with padlen=6 copies both (scipy's
    default, 9 here, differs from hers by up to 2% of the largest value). Her calls were run in MATLAB R2026a on the
    made-up signal of the tests: at the sampled indices this matches within 1e-8 of the largest value (1e-7 for the
    0.1 Hz ECoG high-pass, whose pole sits 1e-5 from DC); the tests hold it to 1e-6.
    Input:
    data: rest samples, one channel (1-D) or channels x samples, in V
    fs: sampling freq in Hz (EMG has its own)
    channel_type: "dbs", "ecog" or "emg"
    Returns: the filtered rest, same shape, a new array
    Raises: ValueError for another channel type, a NaN or infinite sample (her filtfilt refuses them too, rather than
        filling the channel with NaN), or fewer than 3 samples (sosfiltfilt can't pad them; MATLAB's filtfilt
        extends windows that short, but a rest window is seconds long)
    """
    from scipy.signal import butter, sosfiltfilt
    if channel_type not in REST_FILTERS:
        raise ValueError(f"no rest filter for channel type {channel_type!r} (dbs, ecog or emg)")
    data = np.asarray(data, dtype=float)
    n = data.shape[-1]
    if n < 3:
        raise ValueError(f"rest has {n} sample(s): too short to filter")
    if not np.isfinite(data).all():
        raise ValueError("rest has NaN or infinite samples: filtering would spread them over the whole channel")
    low_hz, high_hz = REST_FILTERS[channel_type]
    low = butter(2, low_hz, "low", fs=fs, output="sos")
    high = butter(2, high_hz, "high", fs=fs, output="sos")
    reversed_data = data[..., ::-1]
    padded = np.concatenate([reversed_data, data, reversed_data], axis=-1) #her prepad and postpad are both the whole signal reversed
    filtered = sosfiltfilt(high, sosfiltfilt(low, padded, axis=-1, padlen=6), axis=-1, padlen=6)
    return filtered[..., n:2 * n] #take the padding off
