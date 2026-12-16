import warnings
import numpy as np
import pytest
import mne
from preprocess_dbs.segment import split_by_stim_contact, rest_window, stim_contact, mark_bad_stim_contact, detrend_segment
from preprocess_dbs.segment import split_by_store

def _pulses(n=5,start=10.0, gaps=(5.0,5.0), spacing = 0.05):
    #fake block of n pulses per contact with long pause for cable move simulation in between pulses. This is to test segment.py
    run = np.arange(n) *spacing # one run starting at 0s: 0, 0.05, 0.10... with a gap of 5 showing a move
    run1 = run + start
    run2 = run + (run1[-1] + gaps[0])
    run3 = run + (run2[-1] + gaps[1])
    return np.concatenate([run1,run2,run3])


def test_three_runs_give_three_segments():
    #3 runs of 5 pulses: 10.00-10.20 (pulses 0-4), 15.20-15.40 (5-9), 20.40-20.60 (10-14)
    seg = split_by_stim_contact(_pulses())
    assert list(seg) == ["stim2", "stim3", "stim4"]

    t1, t2, idx = seg["stim2"]
    assert t1 == pytest.approx(10.00 - 0.002)
    assert t2 == pytest.approx(10.20 + 0.05)
    assert list(idx) == [0, 1, 2, 3, 4]

    t1, t2, idx = seg["stim3"]
    assert t1 == pytest.approx(15.20 - 0.002)
    assert t2 == pytest.approx(15.40 + 0.05)
    assert list(idx) == [5, 6, 7, 8, 9]

    t1, t2, idx = seg["stim4"]
    assert t1 == pytest.approx(20.40 - 0.002)
    assert t2 == pytest.approx(20.60 + 0.05)
    assert list(idx) == [10, 11, 12, 13, 14]


def test_lone_first_pulse_is_dropped():
    #a lone pulse at 5 s, then the 3 runs: long pauses after pulses 0, 5 and 10. The lab ignores the pause after the
    #first pulse (preprocess.m:249, idx(idx > 1)) but keeps that pulse in stim2 (start_pts(1) = first pulse).
    #Deliberate difference: we drop the pulse too, so it's in no segment and stim2 starts at run 1
    times = np.concatenate([[5.0], _pulses()])
    with warnings.catch_warnings():
        warnings.simplefilter("error") #any warning fails the test: 2 moves are left, so there should be none
        seg = split_by_stim_contact(times)

    t1, t2, idx = seg["stim2"]
    assert t1 == pytest.approx(10.00 - 0.002) #run 1's first pulse, not the lone one (the lab's would be 5.00 - 0.002)
    assert t2 == pytest.approx(10.20 + 0.05)
    assert list(idx) == [1, 2, 3, 4, 5]
    assert list(seg["stim3"][2]) == [6, 7, 8, 9, 10]
    assert list(seg["stim4"][2]) == [11, 12, 13, 14, 15]
    assert all(0 not in seg[name][2] for name in seg) #the lone pulse is in no segment


def test_missed_move_warns_uneven_runs():
    #6 pulses per contact, but the 2nd cable move only takes 2 s (under gap_s), and contact 3's run has a 5 s pause
    #in the middle. The code takes that pause for the 2nd move, so the runs come out 6 / 3 / 9 pulses: should warn
    run = np.arange(6) * 0.05
    half = np.arange(3) * 0.05
    run1 = run + 10.0
    run2a = half + (run1[-1] + 5.0)  #real move 1 (5 s), then the first half of contact 3's run
    run2b = half + (run2a[-1] + 5.0) #the pause inside contact 3's run (5 s)
    run3 = run + (run2b[-1] + 2.0)   #real move 2, too fast to be seen (2 s)
    times = np.concatenate([run1, run2a, run2b, run3])

    with pytest.warns(UserWarning, match="uneven"):
        seg = split_by_stim_contact(times)
    assert [len(seg[name][2]) for name in seg] == [6, 3, 9] #the wrong split it warned about

    

def test_pause_of_exactly_gap_s_is_not_a_move():
    #the 2nd pause is exactly 3.0 s. The lab's rule is strictly greater (diff > 3, preprocess.m:248), so it isn't a
    #cable move: only 1 move is found, and the code can't tell the contacts apart
    with pytest.raises(ValueError, match="found 1"):
        split_by_stim_contact(_pulses(gaps=(5.0, 3.0)))


def test_listed_contacts_name_the_runs():
    #a retake that redid contacts 3 and 4: 2 runs, 1 move, named from the block table's contacts
    run = np.arange(5) * 0.05
    times = np.concatenate([run + 10.0, run + 15.2])
    seg = split_by_stim_contact(times, contacts=(3, 4))
    assert list(seg) == ["stim3", "stim4"]
    assert list(seg["stim3"][2]) == [0, 1, 2, 3, 4] and list(seg["stim4"][2]) == [5, 6, 7, 8, 9]
    assert seg["stim4"][0] == pytest.approx(15.2 - 0.002) and seg["stim4"][1] == pytest.approx(15.4 + 0.05)


def test_one_listed_contact_is_one_run_with_no_move():
    #a retake of contact 4 alone: no pause, one segment holding every pulse, no uneven warning
    times = 10.0 + np.arange(5) * 0.05
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        seg = split_by_stim_contact(times, contacts=(4,))
    assert list(seg) == ["stim4"] and list(seg["stim4"][2]) == [0, 1, 2, 3, 4]


def test_four_listed_contacts_take_three_moves():
    #1-2-3-4: her code would call run 1 stim2 and runs 3 and 4 together stim4; here each run gets its own contact
    run = np.arange(5) * 0.05
    times = np.concatenate([run + 10.0, run + 15.2, run + 20.4, run + 25.6])
    seg = split_by_stim_contact(times, contacts=(1, 2, 3, 4))
    assert list(seg) == ["stim1", "stim2", "stim3", "stim4"]
    assert [list(seg[n][2]) for n in seg] == [list(range(k, k + 5)) for k in (0, 5, 10, 15)]


@pytest.mark.parametrize("contacts, found", [((4,), "found 2 cable moves"), ((3, 4), "found 2 cable moves"),
                                             ((1, 2, 3, 4), "found 2 cable moves")])
def test_pauses_must_match_the_listed_contacts(contacts, found):
    #3 runs (2 moves) against 1, 2 or 4 listed contacts: refused, never labelled by position
    with pytest.raises(ValueError, match=found):
        split_by_stim_contact(_pulses(), contacts=contacts)


@pytest.mark.parametrize("contacts", [(), (3, 3), (0, 2), (2, 9)])
def test_contacts_must_be_distinct_lead_contacts(contacts):
    with pytest.raises(ValueError, match="distinct contact numbers"):
        split_by_stim_contact(_pulses(), contacts=contacts)


@pytest.mark.parametrize("times, contacts", [([1.0, 10.0], (4,)), ([1.0, 10.0, 20.0], (3, 4)),
                                             ([10.0, 10.05, 20.0], (3, 4))])
def test_a_run_of_one_pulse_is_refused(times, contacts):
    #2 pulses 9 s apart: the first is a lone first pulse, which would leave a 1-pulse run; or a run of one pulse
    with pytest.raises(ValueError, match="fewer than 2 pulses"):
        split_by_stim_contact(times, contacts=contacts)


def test_a_lone_first_pulse_with_one_listed_contact():
    times = np.concatenate([[1.0], 10.0 + np.arange(5) * 0.05])
    seg = split_by_stim_contact(times, contacts=(4,))
    assert list(seg) == ["stim4"] and list(seg["stim4"][2]) == [1, 2, 3, 4, 5]


def test_one_pulse_cant_be_split():
    with pytest.raises(ValueError, match="too few"):
        split_by_stim_contact([10.0], contacts=(4,))


def test_rest_without_impedance_check():
    #first pulse at 10 s: rest from 1 s to 10 - 0.5 s (preprocess.m:364-390)
    assert rest_window(_pulses()) == pytest.approx((1.0, 9.5))


def test_impedance_check_too_close_gives_no_rest():
    #check at 2 s: rest would start at 2 + 9 = 11 s, after the first pulse at 10 s, so none
    assert rest_window(_pulses(), impedance_times=[2.0]) is None


def test_rest_starts_9_s_after_the_last_impedance_check():
    #checks at 3 s and 10 s, first pulse at 30 s: the LAST check counts, so rest is 10 + 9 = 19 s to 29.5 s
    times = _pulses(start=30.0)
    assert rest_window(times, impedance_times=[3.0, 10.0]) == pytest.approx((19.0, 29.5))


def test_less_than_3_s_of_room_gives_no_rest():
    #rest needs first pulse > start + 3 s, strictly. First pulse at 4 s = 1 + 3: exactly on the line, so none
    assert rest_window(_pulses(start=4.0)) is None


def _lead1(bads=()):
    #a tiny fake recording: lead 1 contacts c1-c8, 1 s at 1 kHz, with some contacts already marked do-not-use
    names = [f"lead1_c{k}" for k in range(1, 9)]
    raw = mne.io.RawArray(np.zeros((8, 1000)), mne.create_info(names, 1000.0, "dbs"), verbose=False)
    raw.info["bads"] = list(bads)
    return raw


def test_stim_contact_name():
    assert stim_contact("stim2", 1) == "lead1_c2"
    assert stim_contact("stim3", 2) == "lead2_c3" #lead 2 stimulated: same contact numbers, other lead


def test_marks_only_the_stim_contact():
    raw = mark_bad_stim_contact(_lead1(), "stim4", 1)
    assert raw.info["bads"] == ["lead1_c4"]


def test_marks_by_name_when_a_lower_contact_is_dnu():
    #lab bug (preprocess.m:228-243): it drops the stim contact by row. With c1 do-not-use (already removed), row 2 is c3,
    #so for stim2 the lab drops c3 and keeps the stimulated c2. By name, c2 is marked whatever the rows are
    raw = mark_bad_stim_contact(_lead1(bads=["lead1_c1"]), "stim2", 1)
    assert raw.info["bads"] == ["lead1_c1", "lead1_c2"]
    assert "lead1_c3" not in raw.info["bads"]


def test_already_bad_stim_contact_is_not_added_twice():
    raw = mark_bad_stim_contact(_lead1(bads=["lead1_c3"]), "stim3", 1)
    assert raw.info["bads"] == ["lead1_c3"]


def test_wrong_stim_lead_raises():
    #stim_lead=2 but only lead 1 was loaded: stop instead of silently marking nothing
    with pytest.raises(ValueError, match="lead2_c2"):
        mark_bad_stim_contact(_lead1(), "stim2", 2)


def _drifting(seconds=2.0, fs=1000.0):
    #two channels: the same 10 Hz sine (20 whole cycles), each on its own straight-line drift
    t = np.arange(int(seconds * fs)) / fs
    sine = np.sin(2 * np.pi * 10 * t)
    data = np.vstack([sine + 5 * t + 2, sine - 3 * t]) #different slopes and offsets
    raw = mne.io.RawArray(data, mne.create_info(["lead1_c2", "lead1_c3"], fs, "dbs"), verbose=False)
    raw.set_annotations(mne.Annotations(onset=[0.5], duration=[0], description=["stim"]))
    return raw, t, sine


def test_detrend_removes_each_channels_own_line():
    #the lab's detrend(x, 1) per channel over the whole segment (preprocess.m:828-846)
    raw, t, sine = _drifting()
    out = detrend_segment(raw).get_data()
    expected = sine - np.polyval(np.polyfit(t, sine, 1), t) #the sine minus its own (tiny) best-fit line
    assert np.allclose(out[0], expected) and np.allclose(out[1], expected) #both slopes gone, the sine kept


def test_detrend_works_on_emg_and_bad_channels():
    #MNE leaves EMG out of its default "data" channels, so an EMG Raw once stopped with "yielded no channels". She
    #detrends every stream, EMG included, and a channel marked bad is detrended like the rest
    raw, t, sine = _drifting()
    raw.set_channel_types({"lead1_c2": "emg", "lead1_c3": "emg"})
    raw.info["bads"] = ["lead1_c3"]
    out = detrend_segment(raw).get_data()
    expected = sine - np.polyval(np.polyfit(t, sine, 1), t)
    assert np.allclose(out[0], expected) and np.allclose(out[1], expected)


def test_detrend_twice_is_the_same_as_once():
    #once the line is gone there's no line left to remove: detrending again changes nothing
    raw, _, _ = _drifting()
    once = detrend_segment(raw)
    assert np.allclose(detrend_segment(once).get_data(), once.get_data())


def test_detrend_keeps_original_and_annotations():
    raw, _, _ = _drifting()
    before = raw.get_data().copy()
    out = detrend_segment(raw)
    assert np.array_equal(raw.get_data(), before) #the original isn't changed
    assert list(out.annotations.description) == ["stim"] and np.allclose(out.annotations.onset, [0.5])


def test_rest_ignores_tdts_fake_pulse_at_zero():
    #clean_dbs keeps TDT's fake pulse at t=0 (the lab drops it, preprocess.m:217); rest still ends before the real first pulse
    times = np.concatenate([[0.0], _pulses()]) #real pulses start at 10 s
    assert rest_window(times) == pytest.approx((1.0, 9.5))


def test_rest_without_real_pulses_says_so():
    with pytest.raises(ValueError, match="no pulses after t=0"):
        rest_window([0.0])


def test_mark_bad_stim_contact_leaves_input_alone():
    #marking stim2, then stim3 from the same raw, must not leave c2 bad in the stim3 copy
    raw = _lead1()
    stim2 = mark_bad_stim_contact(raw, "stim2", 1)
    stim3 = mark_bad_stim_contact(raw, "stim3", 1)
    assert raw.info["bads"] == []
    assert stim2.info["bads"] == ["lead1_c2"] and stim3.info["bads"] == ["lead1_c3"]


def test_more_than_two_cable_moves_is_refused():
    #a 5 s pause inside contact 4's run gives 3 pauses. The lab would call everything after the second stim4
    #(preprocess.m:361), mislabelling nothing here but the wrong run if the pause fell in contact 3's run. Refused
    times = np.concatenate([_pulses(), _pulses(start=0.0)[:5] + 26.0]) #a 4th run 5.4 s after the 3rd
    with pytest.raises(ValueError, match=r"found 3 cable moves .*after pulses 4, 9, 14"):
        split_by_stim_contact(times)


def test_rest_with_impedance_checks_inside_the_recording_is_unchanged():
    #first pulse at 30 s, check at 3 s, recording 0-60 s: rest from 12 s to 29.5 s, no warning
    times = _pulses(start=30.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rest_window(times, [3.0], recording=(0.0, 60.0)) == pytest.approx((12.0, 29.5))


@pytest.mark.parametrize("check", [75.0, -2.0]) #after the end, before the start
def test_impedance_check_outside_the_recording_gives_no_rest_with_a_warning(check):
    from preprocess_dbs import errors
    times = _pulses(start=30.0)
    with pytest.warns(errors.RestNotUsable, match=r"\[W101\] 1 of 2 impedance check times lie outside"):
        assert rest_window(times, [3.0, check], recording=(0.0, 60.0)) is None
    #without the recording the late check would silently give None, the early one a rest that starts at 12 s
    assert rest_window(times, [3.0, check]) == (None if check > 0 else pytest.approx((12.0, 29.5)))


def test_rest_counts_its_first_second_from_the_recordings_start():
    #a recording that starts at 10 s: rest without checks starts at 11 s, not 1 s (before any sample)
    assert rest_window(_pulses(start=30.0), recording=(10.0, 60.0)) == pytest.approx((11.0, 29.5))


def test_impedance_check_at_the_span_ends():
    from preprocess_dbs import errors
    times = _pulses(start=30.0)
    #at the start: the first sample, inside
    assert rest_window(times, [0.0], recording=(0.0, 60.0)) == pytest.approx((9.0, 29.5))
    #at the end: start + samples / fs is just past the last sample, outside
    with pytest.warns(errors.RestNotUsable):
        assert rest_window(times, [60.0], recording=(0.0, 60.0)) is None


def _switched(sizes=(5, 5, 4), starts=(0.0, 1.0, 2.0)):
    #pulses 50 ms apart in runs that start 1 s apart, no cable pause between them
    return np.concatenate([start + np.arange(n) * 0.05 for start, n in zip(starts, sizes)])


def test_split_by_store_names_each_run_by_its_logged_contact():
    times = _switched()
    seg = split_by_store(times, [2] * 5 + [3] * 5 + [4] * 4)
    assert list(seg) == ["stim2", "stim3", "stim4"]
    assert [list(idx) for _, _, idx in seg.values()] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13]]
    t1, t2, _ = seg["stim3"]
    assert t1 == pytest.approx(1.0 - 0.002) and t2 == pytest.approx(1.2 + 0.05)


def test_split_by_store_takes_the_order_logged_and_checks_a_listed_one():
    times = _switched()
    store = [4] * 5 + [2] * 5 + [3] * 4
    assert list(split_by_store(times, store)) == ["stim4", "stim2", "stim3"]
    assert list(split_by_store(times, store, contacts=(4, 2, 3))) == ["stim4", "stim2", "stim3"]
    with pytest.raises(ValueError, match="block table lists 2-3-4"):
        split_by_store(times, store, contacts=(2, 3, 4))


def test_split_by_store_stops_a_window_before_the_next_run():
    times = _switched(sizes=(3, 3), starts=(0.0, 0.13))
    seg = split_by_store(times, [2, 2, 2, 3, 3, 3])
    assert seg["stim2"][1] == pytest.approx(0.13 - 0.0001)


@pytest.mark.parametrize("store, words", [
    ([2] * 5 + [3] * 5 + [4] * 3, "doesn't line up"),
    ([2] * 5 + [3] * 5 + [9] * 4, "contact numbers 1 to 8"),
    ([2] * 5 + [3] * 5 + [2] * 4, "comes back"),
    ([2] * 1 + [3] * 9 + [4] * 4, "fewer than 2 pulses"),
    ([2.9] * 5 + [3] * 5 + [4] * 4, "contact numbers 1 to 8"), #a fractional value isn't cut to a contact
    ([2] * 5 + [3] * 5 + [8.9] * 4, "contact numbers 1 to 8"),
])
def test_split_by_store_refuses_a_store_it_cant_trust(store, words):
    with pytest.raises(ValueError, match=words):
        split_by_store(_switched(), store)


def test_split_by_store_refuses_runs_too_close_to_window_apart():
    #a run's window starts 2 ms before its first pulse: 1 ms after the last run's pulse would hold that pulse
    with pytest.raises(ValueError, match="2 ms"):
        split_by_store([1.0, 1.06, 1.061, 1.121], [2, 2, 3, 3])
    assert list(split_by_store([1.0, 1.06, 1.0625, 1.121], [2, 2, 3, 3])) == ["stim2", "stim3"]
