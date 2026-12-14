import h5py
import numpy as np
import pytest
from preprocess_dbs.pulses import stim_times


def _fake_stim(path, with_table=True):
    #a small cleaned file with 4 pulses: voices A, A, B, A and one unconfirmed
    with h5py.File(path, "w") as f:
        if with_table:
            s = f.create_group("stim")
            s.create_dataset("time", data=np.array([1.0, 1.5, 2.0, 2.5]))
            s.create_dataset("voice", data=np.array(["A", "A", "B", "A"], dtype="S"))
            s.create_dataset("confirmed", data=np.array([1, 1, 1, 0]))


def test_filters(tmp_path):
    path = tmp_path / "b.h5"
    _fake_stim(path)
    assert list(stim_times(path)) == [1.0, 1.5, 2.0] #unconfirmed pulse dropped
    assert list(stim_times(path, confirmed_only=False)) == [1.0, 1.5, 2.0, 2.5]
    assert list(stim_times(path, voice="A")) == [1.0, 1.5]
    assert list(stim_times(path, voice="C")) == []


def test_no_stim_table_says_so(tmp_path):
    path = tmp_path / "b.h5"
    _fake_stim(path, with_table=False)
    with pytest.raises(KeyError, match="no stim table"):
        stim_times(path)


def test_dropping_unconfirmed_pulses_warns(tmp_path):
    path = tmp_path / "b.h5"
    _fake_stim(path)
    with pytest.warns(UserWarning, match="1 of 4"):
        stim_times(path)


def _groups(*groups):
    #stim table columns (counts, periods, times) for groups back to back. Each group is (count, period_ms, pulses) or
    #(count, period_ms, pulses, ms since the previous group's last pulse), default 100 ms of quiet in between. A group's
    #pulses are one period apart, so singles need one group each
    counts, periods, times, t = [], [], [], -0.1
    for group in groups:
        count, period, n = group[:3]
        t += (group[3] if len(group) > 3 else 100.0) / 1000
        for i in range(n):
            counts.append(count); periods.append(period); times.append(t + i * period / 1000)
        t = times[-1]
    return np.array(counts), np.array(periods), np.array(times)


def test_classify_pulses():
    from preprocess_dbs.pulses import classify_pulses
    #the first 43 rows of uh3021 increment1_depth1: pairs, a single, a burst, more pairs, then a burst + probes
    times = np.array([0.0, 0.00288768, 0.10287104, 0.1086464, 0.20865024, 0.30865408, 0.31633408, 0.41633792, 0.42307584,
                      0.5230592, 0.5307392, 0.5384192, 0.5460992, 0.5537792, 0.5614592, 0.5691392, 0.5768192, 0.5844992,
                      0.5921792, 0.84226048, 0.84322304, 0.94322688, 0.95860736, 1.0586112, 1.0662912, 1.0739712,
                      1.0816512, 1.0893312, 1.0970112, 1.1046912, 1.1123712, 1.1200512, 1.1277312, 1.15089408,
                      1.17395456, 1.19701504, 1.22007552, 1.243136, 1.26619648, 1.28925696, 1.31231744, 1.33537792,
                      1.3584384])
    counts = np.array([2, 2, 2, 2, 1, 2, 2, 2, 2] + [10] * 10 + [2, 2, 2, 2] + [10] * 20)
    periods = np.array([2.88767982, 2.88767982, 5.77535963, 5.77535963, 49.99167633, 7.67999935, 7.67999935, 6.73791981,
                        6.73791981] + [7.67999935] * 10 + [0.96255994, 0.96255994, 15.38047886, 15.38047886] +
                       [7.67999935] * 10 + [23.06047821] * 10)
    assert classify_pulses(counts, periods, times) == (
        ["paired_2.89_1", "paired_2.89_2", "paired_5.78_1", "paired_5.78_2", "single", "paired_7.68_1", "paired_7.68_2",
         "paired_6.74_1", "paired_6.74_2"] + [f"burst_{k}" for k in range(1, 11)] +
        ["paired_0.96_1", "paired_0.96_2", "paired_15.38_1", "paired_15.38_2"] + [f"burstprobes_{k}" for k in range(1, 21)])


def test_classify_pulses_edges():
    from preprocess_dbs.pulses import classify_pulses
    assert classify_pulses([], [], []) == [] #no pulses
    assert classify_pulses(*_groups((1, 49.99, 1), (1, 49.99, 1))) == ["single", "single"] #back-to-back singles both labeled
    with pytest.warns(UserWarning, match=r"no rule yet \(5\)"): #unknown counts skipped, no hang
        assert classify_pulses(*_groups((5, 4.0, 2), (1, 50.0, 1))) == ["", "", "single"]
    #a burst cut off by the end of the table: labeled as far as it goes, no crash
    assert classify_pulses(*_groups((1, 50.0, 1), (10, 7.68, 3))) == ["single", "burst_1", "burst_2", "burst_3"]


def test_classify_bursts_and_probes():
    from preprocess_dbs.pulses import classify_pulses
    burst, probes = (10, 7.67999935, 10), (10, 23.06047821, 10, 23.16288) #probes start 23.16 ms after the burst, as in uh3021
    assert classify_pulses(*_groups(burst, probes)) == [f"burstprobes_{k}" for k in range(1, 21)]
    #two bursts at the same rate stay two bursts (the lab's count-only rule would call them burst + probes)
    assert classify_pulses(*_groups(burst, burst)) == [f"burst_{k}" for k in range(1, 11)] * 2
    #a slower burst after a 250 ms pause is a second burst, not probes
    assert classify_pulses(*_groups(burst, (10, 15.36, 10, 250.0))) == [f"burst_{k}" for k in range(1, 11)] * 2
    #burst + probes running straight into a plain burst (3 times in uh3021, found by Muse): 30 count-10 rows in a row
    assert classify_pulses(*_groups(burst, probes, burst)) == \
        [f"burstprobes_{k}" for k in range(1, 21)] + [f"burst_{k}" for k in range(1, 11)]
    #burst + probes cut off by the end of the table: labeled as far as it goes
    assert classify_pulses(*_groups(burst, probes[:2] + (5,) + probes[3:])) == [f"burstprobes_{k}" for k in range(1, 16)]


def test_classify_pair_positions():
    from preprocess_dbs.pulses import classify_pulses
    #two pairs with the same gap back to back (3 times in uh3021): positions show where one pair ends
    assert classify_pulses(*_groups((2, 1.925, 2), (2, 1.925, 2))) == ["paired_1.93_1", "paired_1.93_2"] * 2
    #a pair cut off after its first pulse can't be checked: left unlabeled, with a warning
    with pytest.warns(UserWarning, match="doesn't check out"):
        assert classify_pulses(*_groups((1, 50.0, 1), (2, 2.888, 1))) == ["single", ""]


def test_classify_groups_must_check_out():
    from preprocess_dbs.pulses import classify_pulses
    #a group only counts when its counts, periods and times agree; otherwise that pulse is left unlabeled and the walk
    #moves on one row (cases from Muse's reviews: before, each one shifted, invented or contradicted labels)
    with pytest.warns(UserWarning, match="doesn't check out"):
        assert classify_pulses([2, 1, 1], [2.0, 50, 50], [0.0, 0.002, 0.1]) == ["", "single", "single"]
    with pytest.warns(UserWarning, match="5 of 11"): #5 burst pulses where 10 were promised
        assert classify_pulses(*_groups((10, 7.68, 5), *[(1, 50.0, 1)] * 6)) == [""] * 5 + ["single"] * 6
    #a burst, then one lone pulse that says count 10, then singles: not burst + probes
    with pytest.warns(UserWarning, match="1 of 20"):
        labels = classify_pulses(*_groups((10, 7.68, 10), (10, 23.06, 1, 23.16), *[(1, 50.0, 1)] * 9))
    assert labels == [f"burst_{k}" for k in range(1, 11)] + [""] + ["single"] * 9
    #after an odd row the walk can't stitch a pair together from two different pairs: their pulses aren't 4 ms apart
    with pytest.warns(UserWarning, match="2 of 4"):
        assert classify_pulses([2, 2, 2, 2], [3.0, 4, 4, 4], [0.0, 0.004, 0.1, 0.104]) == ["", "", "paired_4.00_1", "paired_4.00_2"]
    #count and period that don't match the times (as in uh3001's crosstalk blocks): nothing is labeled, not wrong labels
    with pytest.warns(UserWarning, match="4 of 4"):
        assert classify_pulses([2, 2, 1, 1], [49.99, 4.81, 4.81, 4.81], [0.0, 0.0548, 0.1096, 0.11441]) == [""] * 4
    #rates that differ by float noise are the same rate: two bursts, not burst + probes
    assert classify_pulses(*_groups((10, 7.68, 10), (10, 7.68 + 1e-7, 10))) == [f"burst_{k}" for k in range(1, 11)] * 2
    with pytest.warns(UserWarning, match="doesn't check out"): #no period, so no "paired_nan" labels
        assert classify_pulses([2, 2], [np.nan, np.nan], [0.0, 0.003]) == ["", ""]


def test_classify_says_why_pulses_are_unlabeled():
    from preprocess_dbs.pulses import classify_pulses
    with pytest.warns(UserWarning, match="3 have no count"): #BrainVision markers: count -1
        assert classify_pulses([-1] * 3, [np.nan] * 3, [0.0, 0.1, 0.2]) == [""] * 3
    with pytest.warns(UserWarning, match=r"no rule yet \(3\)"): #e.g. iTBS triplets
        assert classify_pulses(*_groups((3, 20.0, 3))) == [""] * 3
    with pytest.raises(ValueError, match="3 counts, 2 periods and 3 times"):
        classify_pulses([1, 1, 1], [50.0, 50.0], [0.0, 0.1, 0.2])
    with pytest.raises(ValueError, match="tol_ms"):
        classify_pulses([1], [50.0], [0.0], tol_ms=-1)
    with pytest.raises(ValueError, match="missing or infinite"): #times are checked here too, not only in condition_windows
        classify_pulses([1], [50.0], [np.nan])
    with pytest.raises(ValueError, match="out of order"):
        classify_pulses([1, 1], [50.0, 50.0], [0.2, 0.0])
    with pytest.warns(UserWarning, match=r"no rule yet \(1.5\)"):
        classify_pulses([1.5], [50.0], [0.0])


def test_classify_singles_one_logged_period_apart():
    from preprocess_dbs.pulses import classify_pulses
    #a single's logged period is a leftover setting (49.99 ms in uh3021): singles exactly that far apart look like a
    #train, so they're left unlabeled (uh3005's crosstalk assays have 256), never mislabeled. The docstring says so
    with pytest.warns(UserWarning, match="3 of 3"):
        assert classify_pulses([1, 1, 1], [50.0] * 3, [0.0, 0.05, 0.1]) == [""] * 3
    assert classify_pulses([1, 1, 1], [50.0] * 3, [0.0, 0.1, 0.2]) == ["single"] * 3 #100 ms apart, as in uh3021


def test_classify_singles_on_a_50_ms_clock():
    from preprocess_dbs.pulses import classify_pulses
    #the older uh increment blocks start each group 49.99 ms after the last pulse of the one before, and a single logs
    #a 49.99 ms period. The pulse one logged period before and after each single is the edge of a pair or a burst
    #that checks out, a group of its own, so the single is labeled (uh3015 increment1_depth1's pattern)
    burst = [f"burst_{k}" for k in range(1, 11)]
    counts, periods, times = _groups((2, 0.45, 2), (1, 49.99, 1, 49.99), (10, 7.68, 10, 49.99), (2, 2.89, 2, 49.99))
    assert classify_pulses(counts, periods, times) == (["paired_0.45_1", "paired_0.45_2", "single"] + burst
                                                       + ["paired_2.89_1", "paired_2.89_2"])
    #a single first or last in the table, with another group on one side only
    assert classify_pulses(*_groups((1, 49.99, 1), (10, 7.68, 10, 49.99))) == ["single"] + burst
    assert classify_pulses(*_groups((2, 0.45, 2), (1, 49.99, 1, 49.99))) == ["paired_0.45_1", "paired_0.45_2", "single"]
    #after a burst and its probes
    labels = classify_pulses(*_groups((10, 7.68, 10), (10, 23.1, 10, 23.1), (1, 49.99, 1, 49.99)))
    assert labels == [f"burstprobes_{k}" for k in range(1, 21)] + ["single"]
    #within the tolerance, as in the files: the period is logged as 49.992 ms and the gap measures 49.99
    assert classify_pulses([1, 2, 2], [49.992, 0.45, 0.45], [0.0, 0.04999, 0.05044]) == ["single", "paired_0.45_1",
                                                                                         "paired_0.45_2"]


def test_classify_singles_what_still_counts_against_one():
    from preprocess_dbs.pulses import classify_pulses
    #another single one logged period away: a train of singles, even with a pair on the other side
    with pytest.warns(UserWarning, match="2 of 4"):
        labels = classify_pulses(*_groups((2, 0.45, 2), (1, 49.99, 1, 49.99), (1, 49.99, 1, 49.99)))
    assert labels == ["paired_0.45_1", "paired_0.45_2", "", ""]
    #a labeled single one period before (the two log different periods, so the first one checks out)
    with pytest.warns(UserWarning, match="1 of 2"):
        assert classify_pulses([1, 1], [100.0, 50.0], [0.0, 0.05]) == ["single", ""]
    #a pulse of unknown count there
    for unknown in (-1, np.nan, np.inf):
        with pytest.warns(UserWarning, match="2 of 2"):
            assert classify_pulses([1, unknown], [49.99, 0.45], [0.0, 0.04999]) == ["", ""]
    #a pulse on another voice there, which could be pairing with it as in the crosstalk blocks: alone ...
    with pytest.warns(UserWarning):
        labels = classify_pulses([1, 2, 2], [49.99, 0.45, 0.45], [0.0, 0.04999, 0.05044], voices=["A", "B", "B"])
    assert labels == ["", "paired_0.45_1", "paired_0.45_2"]
    #... or at the same moment as this voice's own next group
    with pytest.warns(UserWarning):
        labels = classify_pulses([1, 2, 2, 2, 2], [49.99, 0.45, 0.45, 0.45, 0.45],
                                 [0.0, 0.04999, 0.04999, 0.05044, 0.05044], voices=["A", "A", "B", "A", "B"])
    assert labels == ["", "paired_0.45_1", "paired_0.45_1", "paired_0.45_2", "paired_0.45_2"]


def test_classify_singles_next_to_a_group_that_does_not_check_out():
    from preprocess_dbs.pulses import classify_pulses
    #a neighbour that logs a count above 1 isn't enough: its group has to check out, or the table can't be trusted there
    #a burst with one row's count logged as 1: the pulses are one train, so nothing is labeled, the odd row included
    with pytest.warns(UserWarning, match="10 of 10"):
        assert classify_pulses([10] * 4 + [1] + [10] * 5, [5.0] * 10, np.arange(10) * 0.005) == [""] * 10
    #after it: a pair cut off by the end of the table, a pair whose pulses aren't one period apart, two pulses at once
    with pytest.warns(UserWarning, match="2 of 2"):
        assert classify_pulses([1, 2], [49.99, 0.45], [0.0, 0.04999]) == ["", ""]
    with pytest.warns(UserWarning, match="3 of 3"):
        assert classify_pulses([1, 2, 2], [49.99, 0.45, 0.45], [0.0, 0.04999, 0.053]) == [""] * 3
    with pytest.warns(UserWarning, match="3 of 3"):
        assert classify_pulses([1, 2, 2], [49.99, 0.45, 0.45], [0.0, 0.04999, 0.04999]) == [""] * 3
    #before it: the same pair that doesn't check out, so it has no label when the walk reaches the single
    with pytest.warns(UserWarning, match="3 of 3"):
        assert classify_pulses([2, 2, 1], [0.45, 0.45, 49.99], [0.0, 0.003, 0.05299]) == [""] * 3


def test_classify_singles_at_the_edge_of_the_tolerance():
    from preprocess_dbs.pulses import classify_pulses
    #a burst whose first row logs count 1, with a first gap 0.05 ms short of the period: the row is within the
    #tolerance of being the burst's first pulse, so it's no single, though the rest still reads as a cut-off burst
    times = [0.01000, 0.01763, 0.02531, 0.03299, 0.04067, 0.04835, 0.05603, 0.06371, 0.07139, 0.07907]
    with pytest.warns(UserWarning, match="1 of 10"):
        assert classify_pulses([1] + [10] * 9, [7.68] * 10, times) == [""] + [f"burst_{k}" for k in range(1, 10)]
    #another voice's pulse right on the end of the window around the place one period after the single
    with pytest.warns(UserWarning):
        labels = classify_pulses([1, 2, -1, 2], [49.99, 0.45, 10, 0.45], [0, 0.04999, 0.05004, 0.05044],
                                 voices=["A", "A", "B", "A"])
    assert labels == ["", "paired_0.45_1", "", "paired_0.45_2"]
    #a count-1 row one period after the row before it, by that row's own period (a pair with its second count wrong),
    #with a good pair one of its own periods later: not a single
    with pytest.warns(UserWarning, match="2 of 4"):
        labels = classify_pulses([2, 1, 2, 2], [0.45, 50, 0.45, 0.45], [0, 0.00045, 0.05045, 0.05090])
    assert labels == ["", "", "paired_0.45_1", "paired_0.45_2"]


def test_classify_singles_reported_false_singles():
    from preprocess_dbs.pulses import classify_pulses
    #tables where a count-1 row was named a single though it reads as part of something else (found by review of the
    #50 ms clock change). P1, P2: a 0.45 ms pair. Each gives what the rule before the change gave
    P = ["paired_0.45_1", "paired_0.45_2"]

    def labels(counts, periods, times, voices=None):
        with pytest.warns(UserWarning):
            return classify_pulses(counts, periods, times, voices=voices)

    #a pulse of another voice right on the end of the window on the other side from the group that lets it through
    assert labels([2, 1, 2, 2], [50, 50, .45, .45], [.00005, .05, .1, .10045], list("BAAA")) == ["", ""] + P
    assert labels([2, 2, 1, 2], [.45, .45, 50, 50], [0, .00045, .05045, .1005], list("AAAB")) == P + ["", ""]
    assert labels([2, 2, 1, 2], [.45, .45, 50, 50], [0, .00045, .05045, .1004], list("AAAB")) == P + ["", ""]
    assert labels([2, 2, 1, 2, 2], [50, 50, 50, .45, .45], [.00005, .00005, .05, .1, .10045], list("BCAAA")) == [""] * 3 + P
    #a pair split across voices: the count-1 row comes one period after another voice's pulse, by that pulse's period
    assert labels([2, 1, 2, 2], [.45, 50, .45, .45], [0, .00045, .05045, .05090], list("BAAA")) == ["", ""] + P
    assert labels([2, 2, 1, 2], [.45, .45, 50, .45], [0, .00045, .05045, .05090], list("AAAB")) == P + ["", ""]
    assert labels([2, 2, 1, 2, 2], [.45, .45, 50, .45, .45], [0, 0, .00045, .05045, .05090], list("BCAAA")) == [""] * 3 + P
    #a pair whose two rows log periods a tolerance apart, and a count-1 row that carries its rhythm on
    assert labels([2, 2, 1], [5.00, 4.99, 5.00], [0, .00505, .01010]) == ["paired_5.00_1", "paired_5.00_2", ""]
    assert labels([2, 2, 1], [50, 49.99, 50.05], [0, .05005, .10010]) == ["paired_50.00_1", "paired_50.00_2", ""]
    #a row in between hides the train the count-1 row belongs to
    times = [0, .005, .010, .015, .020, .025, .030, .035, .040, .042, .045, .095, .09545]
    assert labels([10] * 9 + [-1, 1, 2, 2], [5] * 9 + [10, 50, .45, .45], times) == [""] * 11 + P
    assert labels([2, -1, 1, 2, 2], [.45, 10, 50, .45, .45], [0, .0002, .00045, .05045, .05090]) == [""] * 3 + P
    #another voice's single at the count-1 row's own moment
    assert labels([1, 1, 2, 2], [50, 50, .45, .45], [0, 0, .05, .05045], list("ABAA")) == ["", ""] + P


def _random_table(rng):
    #a made-up stim table: groups back to back on up to three voices, with gaps and periods that often land one period
    #apart (or at the same moment), and now and then a row with the wrong count or a period a little off its group's
    counts, periods, times, voices, t = [], [], [], [], 0.0
    for _ in range(rng.integers(3, 12)):
        count = int(rng.choice([1, 1, 2, 10]))
        period = float(rng.choice([0.45, 7.68, 23.1, 49.99, 50.0]))
        t += float(rng.choice([0.0, 0.45, 7.63, 7.68, 23.1, 49.94, 49.99, 50.0, 50.04, 100.0])) / 1000
        voice = str(rng.choice(["A", "A", "A", "B", "C"]))
        for i in range(count):
            counts.append(count if rng.random() > 0.05 else int(rng.choice([1, 2, 10, -1])))
            periods.append(period + (0.0 if rng.random() > 0.1 else float(rng.choice([-0.05, -0.01, 0.01, 0.05]))))
            times.append(t + i * period / 1000); voices.append(voice)
        t = times[-1]
    return counts, periods, times, voices


@pytest.mark.filterwarnings("ignore") #the made-up tables warn about their unlabeled pulses and their voices
def test_classify_singles_only_adds_labels(monkeypatch):
    from preprocess_dbs import pulses
    #against the rule before the 50 ms clock change (any pulse one period away counts against a single): on 600
    #made-up tables every label that rule gives is kept, and the only new label is "single" on a pulse that had none
    def before(counts, periods, times, every_pulse, every_period, m, tol_ms, labels):
        return pulses._is_group(counts, periods, times, every_pulse, m, 1, tol_ms)
    now = pulses._is_single
    gained = 0
    for seed in range(600):
        table = _random_table(np.random.default_rng(seed))
        monkeypatch.setattr(pulses, "_is_single", now)
        new = pulses.classify_pulses(*table[:3], voices=table[3])
        monkeypatch.setattr(pulses, "_is_single", before)
        old = pulses.classify_pulses(*table[:3], voices=table[3])
        assert len(old) == len(new) == len(table[0])
        assert all(a == b or (a == "" and b == "single") for a, b in zip(old, new)), seed
        gained += sum(a != b for a, b in zip(old, new))
    assert gained > 10, gained #the tables do reach the new rule


def test_classify_each_voice_on_its_own():
    from preprocess_dbs.pulses import classify_pulses
    #a voice-A pair and a voice-B pair at the same moments (crosstalk blocks fire A and B together), then a B single;
    #voices come out of the file as bytes
    counts, periods = [2, 2, 2, 2, 1], [3.85, 3.85, 3.85, 3.85, 50.0]
    times = [0.0, 0.0, 0.00385, 0.00385, 0.1]
    with pytest.warns(UserWarning, match="2 voices"): #the labels are per voice, and it says so
        labels = classify_pulses(counts, periods, times, voices=[b"A", b"B", b"A", b"B", b"B"])
    assert labels == ["paired_3.85_1", "paired_3.85_1", "paired_3.85_2", "paired_3.85_2", "single"]
    #a pair split across voices (A, then B 4.79 ms later, each logged as count 1): A's pulse is caught and left
    #unlabeled; B's logs an unrelated period and still comes out "single", which the docstring says
    with pytest.warns(UserWarning):
        labels = classify_pulses([1, 1], [4.79, 45.02], [0.0, 0.00479], voices=["A", "B"])
    assert labels == ["", "single"]


def test_group_by_gaps():
    from preprocess_dbs.pulses import group_by_gaps
    #a 0.3 ms pair, a single 50 ms later, then a burst starting 50 ms after that (the lesson's toy)
    assert group_by_gaps([0.0, 0.0003, 0.0503, 0.1003, 0.1080, 0.1157]) == [0, 0, 1, 2, 2, 2]
    assert group_by_gaps([]) == []
    assert group_by_gaps([5.0]) == [0]
    assert group_by_gaps([0.0, 0.040, 0.0801]) == [0, 0, 1] #exactly 40 ms stays in the group; 40.1 ms starts a new one
    assert group_by_gaps([0.0, 0.040, 0.0801], max_gap_ms=30) == [0, 1, 2]


def _timing_table(groups, quiet_ms=50.0):
    #pulse times (s) for groups back to back: each group is a list of gaps in ms between its pulses ([] = a single),
    #with quiet_ms between groups; plus a leading and a trailing single, since the first and last group are never labeled
    times, t = [0.0], 0.0
    for gaps in [[]] + groups + [[]]:
        t += quiet_ms / 1000
        times.append(t)
        for g in gaps:
            t += g / 1000
            times.append(t)
    return np.array(times[1:])


def test_label_by_timing():
    from preprocess_dbs.pulses import label_by_timing
    groups = [[]] * 5 + [[0.3]] * 5 + [[7.7] * 9] * 5 #5 singles, 5 pairs 0.3 ms apart, 5 bursts of 10 at 7.7 ms
    times = _timing_table(groups)
    labels = label_by_timing(times)[1:-1] #the first and last group are left unlabeled (may be cut off)
    assert labels == ["single"] * 5 + ["paired_0.3_1", "paired_0.3_2"] * 5 + [f"burst_{k}" for k in range(1, 11)] * 5


def test_label_by_timing_sham_and_mixed_current():
    from preprocess_dbs.pulses import label_by_timing
    times = _timing_table([[]] * 10)
    current = np.array([3000.0] * 6 + [0.0] * 6) #first 6 singles live, last 6 zero current
    labels = label_by_timing(times, amplitudes=current)
    assert labels[1:5] == ["single"] * 4 and labels[6:11] == ["sham_single"] * 5
    #a pair whose two pulses differ, one live and one at zero, doesn't add up
    times = _timing_table([[0.8]] * 6)
    current = np.full(len(times), 3000.0)
    current[1 + 2 * 2] = 0.0 #second pulse of the third pair
    with pytest.warns(UserWarning, match="mixes zero and nonzero"):
        labels = label_by_timing(times, amplitudes=current)
    assert labels[5:7] == ["", ""]


def test_label_by_timing_leaves_out_what_it_cant_trust():
    from preprocess_dbs.pulses import label_by_timing
    #an uneven 10-pulse group, a 4-pulse group, and a one-off 38.8 ms "pair" among 5 real pairs
    times = _timing_table([[7.7] * 8 + [9.1]] + [[2.0, 2.0, 2.0]] + [[38.8]] + [[2.0]] * 5)
    with pytest.warns(UserWarning) as caught:
        labels = label_by_timing(times)
    assert labels[1:17] == [""] * 16 and labels[17:-1] == ["paired_2.0_1", "paired_2.0_2"] * 5
    message = " ".join(str(w.message) for w in caught)
    assert "isn't a single, a pair or an even 10-pulse burst" in message and "fewer than 5 groups" in message
    assert "close to max_gap_ms" in message #the 38.8 ms gap sits near the 40 ms split
    #a group within 1 s of a recording dropout is left out, however clean it looks
    times = _timing_table([[]] * 30, quiet_ms=300) #singles 300 ms apart, so only the ones near the dropout are close to it
    with pytest.warns(UserWarning, match="recording dropout"):
        labels = label_by_timing(times, gap_times=[times[15]])
    assert labels[15] == "" and labels[2] == "single"


def test_label_by_timing_groups_on_the_clock():
    from preprocess_dbs.pulses import label_by_timing
    #after a dropout BrainVision's own time axis loses the missing time, so two singles 50 ms apart on the clock can sit
    #10 ms apart on "time"; grouping on the clock keeps them apart
    clock = _timing_table([[]] * 8)
    times = clock.copy()
    times[5:] -= 0.040 #40 ms went missing before pulse 5
    with pytest.warns(UserWarning):
        assert label_by_timing(times, clock_times=clock, near_gap_s=0)[4:6] == ["single", "single"]
        assert label_by_timing(times, near_gap_s=0)[4:6] == ["", ""] #on "time" they'd merge into a 10 ms "pair" seen once
    with pytest.raises(ValueError, match="same length"):
        label_by_timing([0.0, 1.0], clock_times=[0.0])


def test_label_by_timing_checks_its_inputs():
    from preprocess_dbs.pulses import label_by_timing, group_by_gaps, _pair_position
    from preprocess_dbs.epoch import condition_windows
    clock = _timing_table([[]] * 8)
    with pytest.raises(ValueError, match="out of order"): #a shuffled time column next to a sorted clock
        label_by_timing(clock[::-1].copy(), clock_times=clock)
    for bad in ({"near_gap_s": np.nan}, {"burst_tol_ms": -1}, {"min_groups": 0}, {"gap_times": [np.nan]}):
        with pytest.raises(ValueError):
            label_by_timing(clock, **bad)
    with pytest.raises(ValueError, match="max_gap_ms"):
        group_by_gaps(clock, max_gap_ms=-1)
    with pytest.raises(ValueError, match="in order"):
        group_by_gaps([0.2, 0.1])
    #two pulses at the same moment are a marker logged twice, not a 0.0 ms pair
    times = _timing_table([[0.0]] * 6)
    with pytest.warns(UserWarning, match="same moment"):
        assert set(label_by_timing(times)) == {""}
    #some amplitudes unknown: the labels stand, with a warning that some could be shams
    times = _timing_table([[]] * 10)
    current = np.full(len(times), 3000.0)
    current[4] = np.nan
    with pytest.warns(UserWarning, match="could be sham trials"):
        label_by_timing(times, amplitudes=current)
    #gaps close to the 40 ms split get a warning
    with pytest.warns(UserWarning, match="close to max_gap_ms"):
        label_by_timing(_timing_table([[38.0]] * 6))
    #pair labels are recognised exactly
    assert (_pair_position("paired_2.89_1"), _pair_position("sham_paired_0.3_2"), _pair_position("unpaired_9_1"),
            _pair_position("burst_1")) == (1, 2, None, None)
    assert condition_windows([0.0, 0.1, 0.2], ["unpaired_9_1"] * 3)["unpaired_9_1"] == pytest.approx(0.0999)
