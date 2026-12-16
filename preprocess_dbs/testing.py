"""Made-up recordings in the cleaned clean_dbs format, with an ERNA of known size and timing, for tests and checks.

make_block(path, kind) writes one block the way clean_dbs version 7 lays it out, so every reader in this package
(to_mne, stim_times, segment_block, impedance_times, block_streams) takes it like a real file, and returns the truth it
was built from. One kind per way the lab's systems record stim:
    "tdt_increment": TDT stage 1 (UH). An ecos stream (ECoG strips and both leads, 48828.125 Hz) and an emgg stream
        (12207.03125 Hz). Each pulse's group size (count) and spacing (period_ms) are in the stim table. The cable moves
        from contact 2 to 3 to 4 with a 3.5 s pause between, as in an increment block with the first lead in
    "brainvision": BrainVision (UG and UH stage 2, MOTIF, DLPFC). ecog, lead and emg streams at 50 kHz, one marker per
        pulse and nothing else (count -1, period NaN), one stim contact, no cable moves
Nothing here is real data. No study ID, date or name from any recording is used.
"""
import h5py
import numpy as np
from pathlib import Path
from preprocess_dbs import errors

#the made-up ERNA: a damped sine starting LATENCY after each pulse that isn't refractory. Real ERNA rings at roughly
#200 to 450 Hz and lasts 10 to 20 ms; these values are in that range, and round, so a test can write them out by hand
ERNA = {"amplitude_v": 100e-6, "freq_hz": 300.0, "latency_ms": 3.0, "tau_ms": 4.0}
ARTIFACT_V = 5e-3 #the stim artifact's peak, on every channel at every pulse
#a pulse less than this after the one before evokes no ERNA, only its artifact (the de-artifacting model). Her rule:
#refractory when isi = gap - 0.1 ms is under 0.4 ms (deartifact.m, deartifact.deartifact_segment), so a gap under 0.5 ms
REFRACTORY_MS = 0.5
_RESPONSE_LENGTH_S = 0.040 #10 time constants: the ERNA is cut to exact zeros after this, so quiet stretches compress
#the artifact is the derivative of a 0.1 ms gaussian centred 1 ms after the pulse: up, then down, over about 0.5 to
#1.5 ms. On the real uh3021 recordings the artifact peaks about 50 samples (1 ms) into her alignment window, which
#starts at the pulse; her aligner skips the window's first 0.2 ms, so an artifact inside it would be missed
_ARTIFACT_WIDTH_S = 0.0001
ARTIFACT_DELAY_S = 0.001

#the protocol, per stim contact: (label stem, pulses in the group, spacing in ms). Interleaved n_reps times, with the
#bursts spread over the first n_bursts repetitions. Pair gaps as uh3021's first rows (2.89 ms) plus a refractory pair
_PAIR_GAPS_MS = (0.45, 2.89)
_BURST_PERIOD_MS = 7.69 #130 Hz
_SINGLE_PERIOD_MS = 49.99 #the leftover period TDT logs for a single (uh3021)
_GROUP_GAP_S = 0.060 #from a group's last pulse to the next group's first
_CABLE_PAUSE_S = 3.5 #longer than her 3 s cable-move rule
_SWITCH_PAUSE_S = 0.5 #the switching headstage's pause between contacts, as in uh3002 and uh3003
_FIRST_PULSE_S = 4.6 #with no impedance check, rest runs from 1 s to 0.5 s before this


def erna(t_s: np.ndarray) -> np.ndarray:
    """
    The made-up ERNA of one pulse, at times t_s in seconds after the pulse (unit weight): zero before the latency, then
    amplitude * sin(2 pi f (t - latency)) * exp(-(t - latency) / tau), cut to zero after 40 ms
    Example: erna(np.array([0.003 + 1 / 1200])) is the first crest, 100 uV * exp(-0.2083) = 81.2 uV
    """
    t = np.asarray(t_s, dtype=float) - ERNA["latency_ms"] / 1000
    on = (t >= 0) & (t < _RESPONSE_LENGTH_S)
    out = np.zeros_like(t)
    out[on] = (ERNA["amplitude_v"] * np.sin(2 * np.pi * ERNA["freq_hz"] * t[on])
               * np.exp(-t[on] / (ERNA["tau_ms"] / 1000)))
    return out


def artifact(t_s: np.ndarray) -> np.ndarray:
    """
    The made-up stim artifact at times t_s in seconds after the pulse: +ARTIFACT_V at 0.9 ms, 0 at 1 ms, -ARTIFACT_V at
    1.1 ms, about 0 outside 0.5 to 1.5 ms
    """
    t = np.asarray(t_s, dtype=float) - ARTIFACT_DELAY_S
    w = _ARTIFACT_WIDTH_S
    return ARTIFACT_V * (-t / w) * np.exp(0.5 - 0.5 * (t / w) ** 2)


def _protocol(n_reps: int, n_bursts: int):
    #one stim contact's groups in order: (label stem, number of pulses, spacing in ms, logged period in ms)
    groups = []
    for rep in range(n_reps):
        groups.append(("single", 1, 0.0, _SINGLE_PERIOD_MS))
        for gap in _PAIR_GAPS_MS:
            groups.append((f"paired_{gap:.2f}", 2, gap, gap))
        if rep < n_bursts:
            groups.append(("burst", 10, _BURST_PERIOD_MS, _BURST_PERIOD_MS))
    return groups


def _pulse_table(start_s: float, n_reps: int, n_bursts: int):
    #times, counts, logged periods and condition labels of one stim contact's pulses, starting at start_s
    times, counts, periods, labels = [], [], [], []
    t = start_s
    for stem, n, spacing_ms, period_ms in _protocol(n_reps, n_bursts):
        for k in range(n):
            times.append(t + k * spacing_ms / 1000)
            counts.append(n)
            periods.append(period_ms)
            labels.append("single" if n == 1 else f"{stem}_{k + 1}")
        t = times[-1] + _GROUP_GAP_S
    return np.array(times), np.array(counts), np.array(periods), labels


def artifact_scale(name: str) -> float:
    """
    How big the artifact is on a channel, as to_mne names it, relative to ARTIFACT_V. It differs from channel to
    channel, as on a real lead, so a bipolar pair keeps some artifact for the de-artifacting step to remove:
    lead<N>_c<k>: 1 + k / 10; ecog_a<k>: 0.5 + k / 20; ecog_p<k>: 0.4 + k / 20; anything else (EMG): 0.1
    """
    if name.startswith("lead") and "_c" in name:
        return 1 + int(name.split("_c")[1]) / 10
    if name.startswith("ecog_a"):
        return 0.5 + int(name[6:]) / 20
    if name.startswith("ecog_p"):
        return 0.4 + int(name[6:]) / 20
    return 0.1


def _add_pulses(data, fs, times, scales, weights, response_rows):
    #adds every pulse's artifact (each row times its scale) and ERNA (response_rows times weights) to data in place. A
    #pulse less than REFRACTORY_MS after the one before gets the artifact only
    n = data.shape[1]
    #from 1 ms before the pulse to the end of its ERNA (latency + 40 ms after it), plus 2 samples
    span = int(np.ceil((0.001 + ERNA["latency_ms"] / 1000 + _RESPONSE_LENGTH_S) * fs)) + 2
    previous = -np.inf
    for t_p in times:
        i0 = max(int(np.floor((t_p - 0.001) * fs)), 0) #from 1 ms before the pulse
        i1 = min(i0 + span, n)
        t_rel = np.arange(i0, i1) / fs - t_p
        data[:, i0:i1] += np.outer(scales, artifact(t_rel))
        if (t_p - previous) * 1000 >= REFRACTORY_MS:
            data[np.ix_(response_rows, np.arange(i0, i1))] += np.outer(weights, erna(t_rel))
        previous = t_p
    return data


def make_block(path, kind: str = "tdt_increment", n_reps: int = 10, n_bursts: int = 3, noise_v: float = 0.0,
               seed: int = 0, confirmed: bool = True, impedance_s=(), clean_version: int = 7,
               contacts=(2, 3, 4), switching: bool = False) -> dict:
    """
    Writes a made-up block in the cleaned clean_dbs version 7 format and returns what is in it
    Input:
    path: where to write the .h5 file (a test's tmp_path / "block.h5")
    kind: "tdt_increment" or "brainvision", the way stim is recorded (see the module docstring)
    n_reps: repetitions per stim contact of single, 0.45 ms pair and 2.89 ms pair (default 10)
    n_bursts: 10-pulse bursts at 130 Hz per stim contact (default 3, at most n_reps)
    noise_v: standard deviation of white noise added to every channel, in volts (default 0: exact known answers)
    seed: for the noise
    confirmed: the stim table's confirmed column (default True). BrainVision only: UH and UG stage 2 pulses are
        confirmed by clean_dbs's rule, MOTIF and DLPFC pulses are not (75 of their 76 files), and stim_times and to_mne
        drop unconfirmed pulses by default. TDT pulses are always confirmed
    impedance_s: times in s of impedance checks, written one row per lfp channel as clean_dbs does, to
        /flags/impedance_ecos (TDT) or /flags/impedance_brainvision (default none: rest starts 1 s in). The first pulse
        is at 4.6 s, so any check leaves no room for rest
    clean_version: 7 (do-not-use flags in the file: channel_dnu and dnu_list) or 6 (none, as the UH copies on Box:
        the pipeline takes them from dnu_channels.csv, where the truth's "bads" would be ecog_a4 and muscle_3)
    contacts: TDT only, the stim contacts of lead 1 in the order stimulated, one run each with a cable pause between
        (default (2, 3, 4); a retake that redid some contacts, e.g. (3, 4) or (4,))
    switching: TDT only, a switching-headstage block as uh3002 and uh3003 record one: lead 1 alone on a "dbs1" stream,
        the strips on an "ecog" stream 4096 samples shorter (as in four uh3003 blocks), the runs 0.5 s apart (no cable
        pause), and an /epocs/ChnA store that logs each pulse's contact. The block table should list no contacts
    Returns: the truth, a dict:
        "kind", "fs" (the lfp streams' rate), "lfp_streams" (stream names holding the leads), "leads_in_place" (1)
        "times", "labels": every pulse in stim-table order and its condition, in classify_pulses' names ("single",
            "paired_0.45_1" ...). Pulse times sit on the lfp stream's sample grid, as in the real files. For
            BrainVision the labels are the protocol it was built with, not what a labeller returns: classify_pulses
            can't label markers-only rows, and label_by_timing names pairs to 0.1 ms and needs 5 bursts to name one.
            The BrainVision protocol is the TDT one (singles, pairs, bursts), not the theta-burst triplets of MOTIF
        "segments": {"stim2": rows, ...} for TDT (rows of the stim table per stim contact), {"stim2": all rows} for
            BrainVision
        "stim_contacts": {"stim2": "lead1_c2", ...}, the contact that reads flat (exact zeros, noise or not) from 2 ms
            before its segment's first pulse to 50 ms after its last, as an unplugged stim contact does. Names as
            to_mne gives them
        "weights": {channel: weight}, as to_mne names the channels: the ERNA on each is weight * erna(t - pulse).
            Lead 1 contact k has weight k / 8 (outside its own stim segment); ECoG, lead 2 and EMG have none
        Each channel also carries artifact_scale(name) * artifact(t - pulse) at every pulse, ERNA or not
        "bads": the channels marked do not use (ecog_a4 and the third EMG channel, as uh3021)
        "rest": (t1, t2) of the rest window segment_block should find, or None if there is no room for one. TDT only
    Not made: flagged saturation or recording gaps (the flag tables are written empty), two-voice crosstalk, theta-burst
    triplets, iTBS, peripheral or sensory stimulation
    Raises errors.UnknownBlockKind (E102) for any other kind, ValueError if n_bursts > n_reps or if a TDT block is
        asked for unconfirmed pulses
    Example: truth = make_block(tmp_path / "b.h5"); raw = to_mne(tmp_path / "b.h5", "ecos", 4, 7)
    Run on real data: not applicable, it makes the data. Its layout was copied from the cleaned uh3021 increment1
        depth1 file (TDT) and a cleaned DLPFC run (BrainVision)
    """
    if kind not in ("tdt_increment", "brainvision"):
        raise errors.UnknownBlockKind(f"no made-up block of kind {kind!r}: use 'tdt_increment' or 'brainvision'")
    if n_bursts > n_reps:
        raise ValueError(f"n_bursts ({n_bursts}) can't exceed n_reps ({n_reps}): bursts ride on the repetitions")
    if kind == "tdt_increment" and not confirmed:
        raise ValueError("TDT pulses are always confirmed (clean_dbs stim_events.py:65): confirmed=False is BrainVision only")
    rng = np.random.default_rng(seed)
    tdt = kind == "tdt_increment"
    fs = 48828.125 if tdt else 50000.0
    emg_fs = 12207.03125 if tdt else 50000.0

    #pulses: one run per stim contact (2, 3, 4 by default) with cable pauses for TDT, one run for BrainVision
    contacts = tuple(int(c) for c in contacts) if tdt else (2,)
    times, counts, periods, labels, segments = [], [], [], [], {}
    start = _FIRST_PULSE_S
    for contact in contacts:
        t, c, p, lab = _pulse_table(start, n_reps, n_bursts)
        segments[f"stim{contact}"] = np.arange(len(times), len(times) + len(t))
        times += list(t); counts += list(c); periods += list(p); labels += lab
        start = t[-1] + (_SWITCH_PAUSE_S if switching else _CABLE_PAUSE_S)
    #on the lfp sample grid, as clean_dbs stores them (a pulse is a sample of the stimulator's line). Moves each by at
    #most half a sample, well inside classify_pulses' 0.05 ms tolerance on the logged period
    times = np.round(np.array(times) * fs) / fs
    duration = times[-1] + 0.2

    #channels, laid out as clean_dbs writes them
    ecog = [(f"ecog_{s}{k}", f"ecog_{'anterior' if s == 'a' else 'posterior'}", str(k)) for s in "ap" for k in range(1, 7)]
    lead_name = (lambda lead, k: f"lead{lead}_c{k}") if tdt else (lambda lead, k: f"dbs{k}")
    leads = [(lead_name(lead, k), f"lead{lead}", str(k)) for lead in ((1, 2) if tdt else (1,)) for k in range(1, 9)]
    weights = {f"lead1_c{k}": k / 8 for k in range(1, 9)}
    bads = ["ecog_a4"]

    def lfp_block(channels, stim_runs):
        #channels x samples of one lfp stream: artifacts and ERNA on lead 1. Also returns where the stim contact is
        #flat, (row, first sample, end sample) per segment, for write_stream to zero once any noise is in
        n = int(round(duration * fs))
        data = np.zeros((len(channels), n))
        standard = [f"{g}_c{c}" if g.startswith("lead") else name for name, g, c in channels]
        rows = [i for i, s in enumerate(standard) if s in weights]
        w = np.array([weights[standard[i]] for i in rows])
        _add_pulses(data, fs, times, np.array([artifact_scale(s) for s in standard]), w, rows)
        flat = []
        for seg, contact in stim_runs.items():
            if f"lead1_c{contact}" in standard:
                seg_times = times[segments[seg]]
                #ceil and floor + 1 keep the stretch inside 2 ms before to 50 ms after
                i0 = int(np.ceil((seg_times[0] - 0.002) * fs))
                i1 = int(np.floor((seg_times[-1] + 0.050) * fs)) + 1
                flat.append((standard.index(f"lead1_c{contact}"), i0, i1))
        return data, flat

    stim_runs = {f"stim{c}": c for c in contacts}
    emg_n = int(round(duration * emg_fs))
    emg_rows = 4 if tdt else 3
    emg = _add_pulses(np.zeros((emg_rows, emg_n)), emg_fs, times, np.full(emg_rows, artifact_scale("emg")), np.zeros(0), [])

    path = Path(path)
    with h5py.File(path, "w") as f:
        f.attrs["clean_version"] = clean_version
        info = f.create_group("info")
        for key, value in (("block", "increment1_depth1" if tdt else "run-synthetic"), ("cohort", "synthetic"),
                           ("stage", "stage1" if tdt else "stage2"), ("start", "2000-01-01T00:00:00.000000"),
                           ("subject", "synthetic")):
            info.attrs[key] = value
        streams = f.create_group("streams")
        flags = f.create_group("flags")

        def write_stream(name, data, rate, channels, stream_type, dnu_names, flat=()):
            g = streams.create_group(name)
            noisy = data + (rng.normal(0, noise_v, data.shape) if noise_v else 0)
            for row, i0, i1 in flat:
                noisy[row, i0:i1] = 0.0
            #clean_dbs writes a saturation table per stream, empty when nothing railed
            sat = flags.create_group(f"saturation_{name}")
            sat.create_dataset("channel", data=np.zeros(0, dtype=np.int64))
            sat.create_dataset("start", data=np.zeros(0))
            sat.create_dataset("end", data=np.zeros(0))
            #chunked and compressed: the quiet stretches between pulses are exact zeros (with noise_v=0)
            g.create_dataset("data", data=noisy.astype(np.float32), chunks=(len(channels), min(65536, data.shape[1])),
                             compression="gzip", compression_opts=1)
            names = [c[0] for c in channels]
            g.create_dataset("channels", data=np.arange(1, len(channels) + 1))
            if clean_version >= 7: #version 7 brought the do-not-use flags
                g.create_dataset("channel_dnu", data=np.array([1 if n in dnu_names else 0 for n in names], dtype=np.int8))
            if channels[0][1]: #TDT's emgg stream has no names or groups, only input numbers
                g.create_dataset("channel_names", data=np.array(names, dtype="S"))
                g.create_dataset("channel_group", data=np.array([c[1] for c in channels], dtype="S"))
                g.create_dataset("channel_contact", data=np.array([c[2] for c in channels], dtype="S"))
            g.attrs.update({"fs": rate, "type": stream_type, "units": "V", "start_time": 0.0, "device": "synthetic"})
            if clean_version >= 7:
                g.attrs["dnu_list"] = "listed"

        if tdt and switching:
            lead1 = [c for c in leads if c[1] == "lead1"]
            data, flat = lfp_block(lead1, stim_runs)
            write_stream("dbs1", data, fs, lead1, "lfp", bads, flat)
            data, flat = lfp_block(ecog, stim_runs)
            write_stream("ecog", data[:, :-4096], fs, ecog, "lfp", bads, flat)
            emg_channels = [(f"emgg_{k}", "", "") for k in range(1, 5)]
            write_stream("emgg", emg, emg_fs, emg_channels, "emg", ["emgg_3"])
            bads = bads + ["emgg_3"]
        elif tdt:
            data, flat = lfp_block(ecog + leads, stim_runs)
            write_stream("ecos", data, fs, ecog + leads, "lfp", bads, flat)
            emg_channels = [(f"emgg_{k}", "", "") for k in range(1, 5)]
            write_stream("emgg", emg, emg_fs, emg_channels, "emg", ["emgg_3"])
            bads = bads + ["emgg_3"]
        else:
            data, flat = lfp_block(ecog, stim_runs)
            write_stream("ecog", data, fs, ecog, "lfp", bads, flat)
            data, flat = lfp_block(leads, stim_runs)
            write_stream("lead", data, fs, leads, "lfp", [], flat)
            emg_channels = [("ta", "emg", ""), ("fdi", "emg", ""), ("fcu", "emg", "")]
            write_stream("emg", emg, emg_fs, emg_channels, "emg", ["fcu"])
            bads = bads + ["fcu"]

        stim = f.create_group("stim")
        n = len(times)
        stim.create_dataset("time", data=times)
        stim.create_dataset("confirmed", data=np.full(n, 1 if confirmed else 0, dtype=np.int8))
        stim.create_dataset("channel", data=-np.ones(n, dtype=np.int64))
        stim.create_dataset("amplitude_ua", data=np.full(n, np.nan))
        if tdt:
            stim.create_dataset("count", data=np.array(counts, dtype=np.int64))
            stim.create_dataset("period_ms", data=np.array(periods, dtype=float))
            stim.create_dataset("voice", data=np.array([b"A"] * n, dtype=object), dtype=h5py.string_dtype("ascii"))
            stim.create_dataset("source", data=np.array([b"PeA_"] * n, dtype=object), dtype=h5py.string_dtype("ascii"))
            if switching: #the contact logged with each pulse, row for row with the pulse table
                chna = f.create_group("epocs").create_group("ChnA")
                logged = np.zeros(n, dtype=float)
                for seg, rows in segments.items():
                    logged[rows] = int(seg[len("stim"):])
                chna.create_dataset("data", data=logged)
                chna.create_dataset("onset", data=times)
        else:
            stim.create_dataset("count", data=-np.ones(n, dtype=np.int64))
            stim.create_dataset("period_ms", data=np.full(n, np.nan))
            stim.create_dataset("voice", data=np.array([b""] * n, dtype=object), dtype=h5py.string_dtype("ascii"))
            stim.create_dataset("source", data=np.array([b"R15"] * n, dtype=object), dtype=h5py.string_dtype("ascii"))
            stim.create_dataset("marker_lag_ms", data=np.full(n, 0.2))
            stim.create_dataset("time_clock", data=times)
        if not tdt:
            #BrainVision files carry a table of recording gaps and restarts. None here
            gaps = flags.create_group("new_segments")
            gaps.create_dataset("time", data=np.zeros(0))
            gaps.create_dataset("missing", data=np.zeros(0))
            gaps.create_dataset("is_gap", data=np.zeros(0, dtype=np.int8))
        #impedance checks: one row per lfp channel per check, under the amplifier's name (ecos for TDT; clean_dbs names
        #BrainVision's after the system)
        n_lfp = len(ecog + leads)
        checks = np.repeat(np.asarray(impedance_s, dtype=float), n_lfp)
        imp = flags.create_group("impedance_ecos" if tdt else "impedance_brainvision")
        imp.create_dataset("time", data=checks)
        imp.create_dataset("channel", data=np.tile(np.arange(1, n_lfp + 1), len(impedance_s)).astype(np.int64))
        imp.create_dataset("connected", data=np.ones(len(checks), dtype=np.int8))
        imp.create_dataset("frequency", data=np.full(len(checks), 1000.0))
        imp.create_dataset("impedance", data=np.full(len(checks), 5000.0))

    #the names to_mne gives them (BrainVision's dbs2 is lead1_c2 once read)
    stim_contacts = {seg: f"lead1_c{c}" for seg, c in stim_runs.items()}
    #her rest rule (segment.rest_window): from 1 s in, or 9 s after the last check, to 0.5 s before the first pulse,
    #if the first pulse comes more than 3 s after that start
    start = max(impedance_s) + 9 if len(impedance_s) else 1.0
    rest = (start, times[0] - 0.5) if times[0] > start + 3 else None
    return {"kind": kind, "fs": fs, "lfp_streams": (["dbs1", "ecog"] if switching else ["ecos"]) if tdt else
            ["ecog", "lead"], "leads_in_place": 1,
            "times": times, "labels": labels, "segments": segments, "stim_contacts": stim_contacts,
            "weights": weights, "bads": bads,
            "rest": rest if tdt else None}


#the made-up cortical protocol: theta-burst triplets (three pulses 20 ms apart, a triplet every 200 ms), in trains of
#triplets with pauses between, as MOTIF and DLPFC give them. Only the third pulse of a triplet is a probe (its next
#pulse comes 180 ms later)
TRIPLET_SPACING_S = 0.020
TRIPLET_PERIOD_S = 0.200
TRAIN_PAUSE_S = 3.0


def make_cortical_block(path, fs: float = 50000.0, n_trains: int = 2, triplets: int = 10, noise_v: float = 1e-6,
                        seed: int = 0, study_id: str = "MOTIF1", run_id: str = "run-synthetic") -> dict:
    """
    Writes a made-up cortical-stimulation recording (MOTIF or DLPFC) in the cleaned clean_dbs version 7 format: the
    BrainVision layout of make_block (ecog, lead and emg streams, all at fs), theta-burst triplets, one unconfirmed
    marker per pulse with nothing else known (count -1, period NaN), cohort "motif"
    Input:
    path: where to write the .h5 file
    fs: every stream's sample rate (the real files are 50 kHz, five are 10 kHz)
    n_trains, triplets: trains, and triplets per train (TRIPLET_SPACING_S, TRIPLET_PERIOD_S, TRAIN_PAUSE_S apart)
    noise_v: white noise on every channel, in volts. Keep it above 0: the pulse audit scales each channel by its
        median step, which is 0 on a noiseless channel
    study_id, run_id: written as the subject and the block; the case tables must list them (motif_runs.csv,
        motif_run_table.csv)
    Returns: {"fs", "times" (every pulse, s, on the sample grid), "probes" (each triplet's third pulse), "weights"
        (lead1_c<k>: k / 8, the ERNA's weight on each lead contact), "artifact_peak_s" (the artifact's positive peak
        after its pulse, ARTIFACT_DELAY_S - _ARTIFACT_WIDTH_S)}
    Each pulse adds artifact_scale(name) * artifact(t - pulse) on every channel and the ERNA on lead 1, as make_block
    Not made: pairs, 30-pulse trains, saturation, recording gaps
    """
    from preprocess_dbs.to_mne import standard_name
    make_block(path, "brainvision", n_reps=1, n_bursts=0, confirmed=False)
    times, t = [], 1.0
    for _ in range(n_trains):
        for k in range(triplets):
            times += [t + k * TRIPLET_PERIOD_S + j * TRIPLET_SPACING_S for j in range(3)]
        t = times[-1] + TRAIN_PAUSE_S
    times = np.round(np.array(times) * fs) / fs
    n = int(round((times[-1] + 0.2) * fs))
    rng = np.random.default_rng(seed)
    weights = {f"lead1_c{k}": k / 8 for k in range(1, 9)}
    with h5py.File(path, "r+") as f:
        f["info"].attrs.update({"cohort": "motif", "subject": study_id, "block": run_id})
        for name in ("ecog", "lead", "emg"):
            g = f["streams"][name]
            names = [x.decode() for x in g["channel_names"][:]]
            groups = [x.decode() for x in g["channel_group"][:]]
            contacts = [x.decode() for x in g["channel_contact"][:]]
            standard = [standard_name(a, b, c) for a, b, c in zip(names, groups, contacts)]
            rows = [i for i, s in enumerate(standard) if s in weights]
            data = _add_pulses(np.zeros((len(names), n)), fs, times, np.array([artifact_scale(s) for s in standard]),
                               np.array([weights[standard[i]] for i in rows]), rows)
            data += rng.normal(0, noise_v, data.shape)
            del g["data"]
            g.create_dataset("data", data=data.astype(np.float32), chunks=(len(names), min(65536, n)),
                             compression="gzip", compression_opts=1)
            g.attrs["fs"] = fs
        del f["stim"]
        stim = f.create_group("stim")
        m = len(times)
        stim.create_dataset("time", data=times)
        stim.create_dataset("time_clock", data=times)
        stim.create_dataset("confirmed", data=np.zeros(m, dtype=np.int8))
        stim.create_dataset("channel", data=-np.ones(m, dtype=np.int64))
        stim.create_dataset("amplitude_ua", data=np.full(m, np.nan))
        stim.create_dataset("count", data=-np.ones(m, dtype=np.int64))
        stim.create_dataset("period_ms", data=np.full(m, np.nan))
        stim.create_dataset("voice", data=np.array([b""] * m, dtype=object), dtype=h5py.string_dtype("ascii"))
        stim.create_dataset("source", data=np.array([b"R15"] * m, dtype=object), dtype=h5py.string_dtype("ascii"))
        stim.create_dataset("marker_lag_ms", data=np.full(m, 0.0))
    return {"fs": fs, "times": times, "probes": times[2::3], "weights": weights,
            "artifact_peak_s": ARTIFACT_DELAY_S - _ARTIFACT_WIDTH_S}


def crosstalk_stim_rows(conditions=None, repeats: int = 1, start_s: float = 1.0, gap_offset_ms: float = 0.0) -> dict:
    """
    A crosstalk block's stim table, logged the way the TDT logs the lab's uh3_crosstalk_noSwitch protocol (read on the
    8 standard crosstalk blocks): one row per voice per pulse. A step where one voice fires alone or both together logs
    both voices' rows at each pulse, 0 uA on a voice that doesn't fire; a step where the voices take turns (_3, _4)
    logs only the firing voice. Count is the par file's CountA/CountB; period_ms the par file's period for that voice
    (45 ms for a single and for the voice that fires second in a pair whose voices take turns). The labeller reads no
    period
    Input:
    conditions: lab condition names run in this order, repeats times. Default: the protocol's sequence
        (crosstalk.SEQUENCE, 945 steps), once
    repeats: how many times the list runs
    start_s: the first pulse's time in s
    gap_offset_ms: added to every pair gap, burst period and interleaved delay (the TDT's measured gaps sit up to
        0.03 ms off the programmed)
    Returns: {"time", "voice" (bytes), "amplitude_ua", "count", "period_ms": the rows in table order (time order, A
        before B at a shared moment), "steps": [(condition, [(time s, firing voices "A"/"B"/"AB"), ...]), ...]}
    Each step lasts the sequence file's step length (crosstalk.STEP_MS), start to next start
    """
    from preprocess_dbs.crosstalk import (BURST_DELAYS_MS, BURST_PERIODS_MS, BURST_PULSES, PAIR_GAPS_MS, SEQUENCE,
                                          STEP_MS)
    rows, steps = [], []
    t = start_s
    for condition in list(conditions or SEQUENCE) * repeats:
        kind, variant = condition.split("_")[0], int(condition.split("_")[1])
        turns = kind != "single" and variant in (3, 4) #the voices take turns: only the firing voice is logged
        if kind == "single":
            pulses, count, period = [(0.0, {1: "A", 2: "B", 5: "AB"}[variant])], 1, 45.0
        elif kind.startswith("pp"):
            period = PAIR_GAPS_MS[int(kind[2:])] + gap_offset_ms
            order = {1: ("A", "A"), 2: ("B", "B"), 3: ("A", "B"), 4: ("B", "A"), 5: ("AB", "AB")}[variant]
            pulses, count = [(0.0, order[0]), (period, order[1])], (1 if turns else 2)
        else:
            rate = kind[5:]
            period, count = BURST_PERIODS_MS[rate] + gap_offset_ms, BURST_PULSES
            if turns:
                first, second = ("A", "B") if variant == 3 else ("B", "A")
                delay = BURST_DELAYS_MS[rate] + gap_offset_ms
                pulses = sorted([(k * period, first) for k in range(BURST_PULSES)] +
                                [(k * period + delay, second) for k in range(BURST_PULSES)])
            else:
                pulses = [(k * period, {1: "A", 2: "B", 5: "AB"}[variant]) for k in range(BURST_PULSES)]
        step = []
        for k, (offset_ms, firing) in enumerate(pulses):
            moment = t + offset_ms / 1000
            step.append((moment, firing))
            for voice in ("A", "B"):
                fires = voice in firing
                if turns and not fires:
                    continue
                #in a pair whose voices take turns, the second voice's period is the par file's 45 ms
                logged = 45.0 if kind.startswith("pp") and turns and k == 1 else period
                rows.append((moment, voice, 3000.0 if fires else 0.0, count, logged))
        steps.append((condition, step))
        t += STEP_MS[condition] / 1000
    time, voice, amp, count, period = (np.array(c) for c in zip(*rows))
    return {"time": time.astype(float), "voice": np.array([v.encode() for v in voice], dtype=object),
            "amplitude_ua": amp.astype(float), "count": count.astype(int), "period_ms": period.astype(float),
            "steps": steps}


def make_crosstalk_block(path, conditions, repeats: int = 3, fs: float = 24414.0625, noise_v: float = 1e-7,
                         seed: int = 0, clean_version: int = 7, dnu=("ecog_a4",)) -> dict:
    """
    Writes a made-up crosstalk block (UH stage 1, TDT) in the cleaned clean_dbs format: both leads in, voice A's pulses
    evoke the made-up ERNA on lead 1, voice B's on lead 2, every pulse leaves its artifact on every channel. The stim
    table is crosstalk_stim_rows(conditions, repeats), logged as the TDT logs the lab's protocol
    Input:
    path: where to write the .h5 file
    conditions: the lab's condition names, run in this order, repeats times (a test sets crosstalk.SEQUENCE to the same
        list, so the block runs "the sequence")
    fs: the lead stream's rate (24414.0625 Hz, as the crosstalk blocks; the EMG is at 12207.03125)
    noise_v: white noise on every channel, in volts
    clean_version: 7 (do-not-use flags in the file, channel_dnu) or 6 (none: they come from dnu_channels.csv)
    dnu: the channels marked do not use in a version 7 file (to_mne names); a version 6 file marks none
    Returns: {"fs", "rows": crosstalk_stim_rows' dict, "weights": {channel: weight} of each lead's contacts (k / 8)}
    Not made: saturation, recording gaps, impedance checks (their tables are written empty)
    """
    rng = np.random.default_rng(seed)
    rows = crosstalk_stim_rows(conditions, repeats=repeats, start_s=1.0)
    emg_fs = fs / 2
    rows["time"] = np.round(rows["time"] * fs) / fs #on the sample grid, as clean_dbs stores them
    duration = rows["time"][-1] + 0.7
    ecog = [(f"ecog_{s}{k}", f"ecog_{'anterior' if s == 'a' else 'posterior'}", str(k)) for s in "ap" for k in range(1, 7)]
    leads = [(f"lead{lead}_c{k}", f"lead{lead}", str(k)) for lead in (1, 2) for k in range(1, 9)]
    channels = ecog + leads
    names = [f"{g}_c{c}" if g.startswith("lead") else n for n, g, c in channels]
    weights = {f"lead{lead}_c{k}": k / 8 for lead in (1, 2) for k in range(1, 9)}
    data = np.zeros((len(channels), int(round(duration * fs))))
    scales = np.array([artifact_scale(n) for n in names])
    emg = np.zeros((4, int(round(duration * emg_fs))))
    for voice, lead in (("A", 1), ("B", 2)):
        fired = np.unique(rows["time"][(rows["voice"] == voice.encode()) & (rows["amplitude_ua"] > 0)])
        response = [i for i, n in enumerate(names) if n.startswith(f"lead{lead}_")]
        _add_pulses(data, fs, fired, scales, np.array([weights[names[i]] for i in response]), response)
        _add_pulses(emg, emg_fs, fired, np.full(4, artifact_scale("emg")), np.zeros(0), [])
    path = Path(path)
    with h5py.File(path, "w") as f:
        f.attrs["clean_version"] = clean_version
        info = f.create_group("info")
        for key, value in (("block", "crosstalk"), ("cohort", "synthetic"), ("stage", "stage1"),
                           ("start", "2000-01-01T00:00:00.000000"), ("subject", "synthetic")):
            info.attrs[key] = value
        streams, flags = f.create_group("streams"), f.create_group("flags")
        for name, signal, rate, chans, kind in (("ecos", data, fs, channels, "lfp"),
                                                ("emgg", emg, emg_fs, [(f"emgg_{k}", "", "") for k in range(1, 5)],
                                                 "emg")):
            g = streams.create_group(name)
            noisy = signal + rng.normal(0, noise_v, signal.shape)
            g.create_dataset("data", data=noisy.astype(np.float32), compression="gzip", compression_opts=1)
            g.create_dataset("channels", data=np.arange(1, len(chans) + 1))
            if clean_version >= 7:
                g.create_dataset("channel_dnu", data=np.array([1 if c[0] in dnu else 0 for c in chans], dtype=np.int8))
                g.attrs["dnu_list"] = "listed"
            if chans[0][1]:
                g.create_dataset("channel_names", data=np.array([c[0] for c in chans], dtype="S"))
                g.create_dataset("channel_group", data=np.array([c[1] for c in chans], dtype="S"))
                g.create_dataset("channel_contact", data=np.array([c[2] for c in chans], dtype="S"))
            g.attrs.update({"fs": rate, "type": kind, "units": "V", "start_time": 0.0, "device": "synthetic"})
            sat = flags.create_group(f"saturation_{name}")
            sat.create_dataset("channel", data=np.zeros(0, dtype=np.int64))
            sat.create_dataset("start", data=np.zeros(0))
            sat.create_dataset("end", data=np.zeros(0))
        imp = flags.create_group("impedance_ecos")
        for key, dtype in (("time", float), ("channel", np.int64), ("connected", np.int8), ("frequency", float),
                           ("impedance", float)):
            imp.create_dataset(key, data=np.zeros(0, dtype=dtype))
        stim = f.create_group("stim")
        n = len(rows["time"])
        stim.create_dataset("time", data=rows["time"])
        stim.create_dataset("confirmed", data=np.ones(n, dtype=np.int8))
        stim.create_dataset("channel", data=-np.ones(n, dtype=np.int64))
        stim.create_dataset("amplitude_ua", data=rows["amplitude_ua"])
        stim.create_dataset("count", data=rows["count"].astype(np.int64))
        stim.create_dataset("period_ms", data=rows["period_ms"])
        stim.create_dataset("voice", data=rows["voice"], dtype=h5py.string_dtype("ascii"))
        stim.create_dataset("source", data=np.array([b"PeA_" if v == b"A" else b"PeB_" for v in rows["voice"]],
                                                    dtype=object), dtype=h5py.string_dtype("ascii"))
    return {"fs": fs, "rows": rows, "weights": weights}


def bv_stim_times(reps: int = 2, singles: bool = True, pair_isis=None, runs: int = 1, rest_s: float = 5.0,
                  run_gap_s: float = 15.0, start_s: float = 1.0, fs: float = 50000.0) -> dict:
    """
    Pulse times of a made-up stage 2 recording, run as the lab's protocol runs (bv.py): per run a rest marker, rest_s
    of rest, then reps times: a single (if singles), each pair ISI, a burst without probes, a burst with its 19 probes.
    Gaps: 50 ms after a single and after a pair's test pulse, 7.7 ms inside a burst, 500 ms after a burst without probes,
    25 ms from a burst with probes to its probes and between probes, 50 ms after the last probe
    Returns: {"times" (s, on the fs grid), "labels" (bv.label_bv's names), "runs" (run number per pulse)}
    """
    from preprocess_dbs.bv import PAIR_ISIS_MS
    pair_isis = tuple(x for x in PAIR_ISIS_MS if x != 16.0) if pair_isis is None else pair_isis
    times, labels, runs_out = [], [], []
    t = start_s
    for run in range(runs):
        def add(name, gap_ms):
            nonlocal t
            times.append(t)
            labels.append(name)
            runs_out.append(run)
            t += gap_ms / 1000
        add("rest", rest_s * 1000)
        for _ in range(reps):
            if singles:
                add("single", 50.0)
            for isi in pair_isis:
                from preprocess_dbs.bv import isi_name
                add(f"pair_isi{isi_name(isi)}_cond", isi)
                add(f"pair_isi{isi_name(isi)}_test", 50.0)
            for k in range(10):
                add(f"burstNoProbe_{k + 1}", 7.7 if k < 9 else 500.0)
            for k in range(10):
                add(f"burstwProbe_{k + 1}", 7.7 if k < 9 else 25.0)
            for k in range(19):
                add(f"probe_{k + 1}", 25.0 if k < 18 else 50.0)
        t += run_gap_s
    times = np.round(np.array(times) * fs) / fs
    return {"times": times, "labels": labels, "runs": np.array(runs_out)}


def make_stage2_block(path, reps: int = 2, runs: int = 1, singles: bool = True, block: str = "contact2",
                      subject: str = "SYN2", leads: int = 1, fs: float = 50000.0, artifact_v: float = 0.05,
                      noise_v: float = 1e-7, rest_s: float = 1.5, run_gap_s: float = 3.0, clean_version: int = 6,
                      seed: int = 0, amplitudes: bool = True, flat=None) -> dict:
    """
    Writes a made-up UH stage 2 recording (BrainVision, externalized leads) in the cleaned clean_dbs format: the stage
    2 protocol (bv_stim_times(reps, singles, runs=runs)) on a lead stream of 8 contacts per lead (dbs1..dbs16, groups
    lead1/lead2), every pulse's artifact on every contact (contact k scaled by k, so a bipolar pair keeps an artifact
    over her 1500 uV alignment height: artifact_v sets its size) and the made-up ERNA on the stimulated lead after
    every pulse not within REFRACTORY_MS of the one before
    Input: path; reps, runs, singles: the protocol; block, subject: the info attributes (cohort "uh", stage "stage2");
        leads: 1 or 2 in the stream; clean_version: 6 (as the copies on Box: no do-not-use flags) or 7;
        amplitudes: write amplitude_ua (3000 uA, 0 for the rest markers; the first run only when runs > 1, as the
        stimulator file matched the first run only)
        flat: None, or one lead 1 contact per run that reads flat (noise only) through its run, as a stim contact does
        while it stimulates
    Returns: {"fs", "times", "labels" (bv_stim_times'), "runs"}
    """
    rng = np.random.default_rng(seed)
    made = bv_stim_times(reps=reps, singles=singles, runs=runs, rest_s=rest_s, run_gap_s=run_gap_s, fs=fs)
    times = made["times"]
    duration = times[-1] + 0.8
    n = int(round(duration * fs))
    names = [(f"dbs{(lead - 1) * 8 + k}", f"lead{lead}", str(k)) for lead in range(1, leads + 1) for k in range(1, 9)]
    data = np.zeros((len(names), n))
    scales = np.array([int(c) for _, _, c in names], float) * artifact_v / ARTIFACT_V
    pulses = times[[i for i, x in enumerate(made["labels"]) if x != "rest"]]
    stim_rows = [i for i, (_, g, _) in enumerate(names) if g == "lead1"]
    _add_pulses(data, fs, pulses, scales, np.array([int(names[i][2]) / 8 for i in stim_rows]), stim_rows)
    for run, contact in enumerate(flat or ()):
        on = times[made["runs"] == run]
        i0, i1 = int((on[0] - 0.01) * fs), int((on[-1] + 0.05) * fs)
        data[[i for i, (_, g, c) in enumerate(names) if g == "lead1" and c == str(contact)], i0:i1] = 0.0
    data += rng.normal(0, noise_v, data.shape)
    amps = np.full(len(times), np.nan)
    if amplitudes:
        first = made["runs"] == 0
        amps[first] = 3000.0
        amps[first & (np.array(made["labels"]) == "rest")] = 0.0
    path = Path(path)
    with h5py.File(path, "w") as f:
        f.attrs["clean_version"] = clean_version
        info = f.create_group("info")
        for key, value in (("block", block), ("cohort", "uh"), ("stage", "stage2"),
                           ("start", "2000-01-01T00:00:00.000000"), ("subject", subject)):
            info.attrs[key] = value
        g = f.create_group("streams").create_group("lead")
        g.create_dataset("data", data=data.astype(np.float32), compression="gzip", compression_opts=1)
        g.create_dataset("channels", data=np.arange(1, len(names) + 1))
        g.create_dataset("channel_names", data=np.array([c[0] for c in names], dtype="S"))
        g.create_dataset("channel_group", data=np.array([c[1] for c in names], dtype="S"))
        g.create_dataset("channel_contact", data=np.array([c[2] for c in names], dtype="S"))
        if clean_version >= 7:
            g.create_dataset("channel_dnu", data=np.zeros(len(names), dtype=np.int8))
            g.attrs["dnu_list"] = "listed"
        g.attrs.update({"fs": fs, "type": "lfp", "units": "V", "start_time": 0.0, "device": "brainvision"})
        flags = f.create_group("flags")
        flags.attrs["dnu"] = 0
        sat = flags.create_group("saturation_lead")
        for key, dtype in (("channel", np.int64), ("start", float), ("end", float)):
            sat.create_dataset(key, data=np.zeros(0, dtype=dtype))
        seg = flags.create_group("new_segments")
        for key, dtype in (("time", float), ("missing", float), ("is_gap", np.int8)):
            seg.create_dataset(key, data=np.zeros(0, dtype=dtype))
        stim = f.create_group("stim")
        k = len(times)
        stim.create_dataset("time", data=times)
        stim.create_dataset("confirmed", data=np.ones(k, dtype=np.int8))
        stim.create_dataset("channel", data=-np.ones(k, dtype=np.int64))
        stim.create_dataset("amplitude_ua", data=amps)
        stim.create_dataset("count", data=np.ones(k, dtype=np.int64))
        stim.create_dataset("period_ms", data=np.full(k, np.nan))
    return {"fs": fs, "times": times, "labels": made["labels"], "runs": made["runs"]}
