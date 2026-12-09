import numpy as np
import pytest

from preprocess_dbs.pulses import label_trains


def _triplets(n_groups, start=0.0, every_s=0.2, inside_ms=20.0):
    return np.concatenate([start + g * every_s + np.arange(3) * inside_ms / 1000 for g in range(n_groups)])


def test_two_blocks_of_triplets():
    #2 blocks of 25 triplets, 5 s apart: 150 pulses, every one labelled, trains 0 and 1, places 1..25
    times = np.concatenate([_triplets(25), _triplets(25, start=10.0)])
    out = label_trains(times)
    assert list(out["label"][:6]) == ["group3_1", "group3_2", "group3_3"] * 2
    assert (out["reason"] == "").all()
    assert list(np.unique(out["train"])) == [0, 1]
    assert out["group"][-1] == 49
    assert list(out["place_in_train"][[0, 3, 72, 75]]) == [1, 2, 25, 1]


def test_a_block_cut_short_keeps_its_whole_triplets():
    #a block cut after 37 pulses: 12 whole triplets and one pulse, which is counted and left out, not renamed
    times = _triplets(13)[:37]
    with pytest.warns(UserWarning, match="1 of 37 pulses left out: 1 not 3 pulses"):
        out = label_trains(times)
    assert (out["label"][:36] != "").all() and out["label"][36] == ""
    assert out["reason"][36] == "not 3 pulses" and out["place_in_train"][36] == 0 and out["group"][36] == 12


def test_uneven_and_simultaneous_groups_are_left_out():
    times = _triplets(4)
    times[4] += 0.0005 #second triplet: gaps 20.5 and 19.5 ms, 0.5 ms off the middle
    times[8] = times[7] #third triplet: two pulses at once
    with pytest.warns(UserWarning):
        out = label_trains(times)
    assert list(out["reason"][3:9]) == ["uneven gaps"] * 3 + ["two pulses at once"] * 3
    assert list(out["place_in_train"][[0, 9]]) == [1, 2] #places count whole groups only


def test_even_within_tolerance():
    times = _triplets(2)
    times[1] += 0.0001 #0.1 ms off: inside the 0.15 ms tolerance
    out = label_trains(times)
    assert (out["reason"] == "").all()


def test_groups_and_trains_come_from_the_clock():
    #on "time" a dropout shortened a 5 s pause to 0.1 s; on the clock it is 5 s, so the trains are still two and the
    #triplet next to the dropout is left out
    clock = np.concatenate([_triplets(3), _triplets(3, start=5.6)])
    times = clock.copy()
    times[9:] -= 4.9
    with pytest.warns(UserWarning, match="near a dropout"):
        out = label_trains(times, clock_times=clock, gap_times=[0.6])
    assert list(np.unique(out["train"])) == [0, 1]
    assert (out["reason"][:9] == "near a dropout").any()


def test_other_sizes():
    #pairs 8 ms apart every 0.5 s, and a lone pulse
    times = np.array([0.0, 0.008, 0.5, 0.508, 1.0])
    with pytest.warns(UserWarning):
        out = label_trains(times, size=2)
    assert list(out["label"]) == ["group2_1", "group2_2", "group2_1", "group2_2", ""]
    single = label_trains(np.array([0.0, 0.5, 1.0]), size=1)
    assert list(single["label"]) == ["group1_1"] * 3


def test_empty_and_bad_inputs():
    out = label_trains(np.array([]))
    assert len(out["label"]) == 0
    with pytest.raises(ValueError, match="same length"):
        label_trains([0.0, 1.0], clock_times=[0.0])
    with pytest.raises(ValueError, match="order"):
        label_trains([1.0, 0.0])
    with pytest.raises(ValueError, match="missing"):
        label_trains([0.0, np.nan])
    with pytest.raises(ValueError, match="size"):
        label_trains([0.0], size=0)
    with pytest.raises(ValueError, match="group_gap_ms"):
        label_trains([0.0], group_gap_ms=0)
    with pytest.raises(ValueError, match="even_tol_ms"):
        label_trains([0.0], even_tol_ms=-1)


def test_a_pause_between_half_a_second_and_one_second_starts_a_train():
    #two blocks 0.8 s apart (last pulse to first): two trains at the default 0.5 s, one at 1 s
    first = _triplets(25)
    times = np.concatenate([first, _triplets(25, start=first[-1] + 0.8)])
    assert len(np.unique(label_trains(times)["train"])) == 2
    assert len(np.unique(label_trains(times, train_gap_s=1.0)["train"])) == 1


def test_a_dropout_at_a_pulse_or_exactly_near_gap_s_away_leaves_its_group_out():
    #near_gap_s 0.05 s: only the triplet holding the dropout is within reach (the others are 0.14 s or more away)
    times = _triplets(3, start=10.0)
    with pytest.warns(UserWarning):
        at = label_trains(times, gap_times=[times[4]], near_gap_s=0.05)
    assert list(at["reason"]) == [""] * 3 + ["near a dropout"] * 3 + [""] * 3
    with pytest.warns(UserWarning):
        edge = label_trains(times, gap_times=[9.5], near_gap_s=0.5) #exactly 0.5 s before the first pulse: inside
    assert list(edge["reason"]) == ["near a dropout"] * 3 + [""] * 6


def test_the_first_reason_wins_and_one_pulse_is_not_a_group():
    #a 2-pulse group with both pulses at once: wrong size first
    with pytest.warns(UserWarning):
        out = label_trains(np.array([0.0, 0.0, 1.0, 1.02, 1.04]))
    assert list(out["reason"]) == ["not 3 pulses"] * 2 + [""] * 3
    with pytest.warns(UserWarning, match="1 not 3 pulses"):
        assert label_trains(np.array([5.0]))["reason"][0] == "not 3 pulses"


def test_the_train_gap_must_be_longer_than_the_group_gap():
    with pytest.raises(ValueError, match="span two trains"):
        label_trains([0.0, 0.035], size=2, train_gap_s=0.03)
