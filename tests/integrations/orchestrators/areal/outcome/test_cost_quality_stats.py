# SPDX-License-Identifier: Apache-2.0
"""Small-sample statistics of the task 21 report (CPU)."""

from __future__ import annotations

import math
import statistics

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_stats as S

pytestmark = pytest.mark.unit


def test_t_interval_matches_hand_computation():
    values = [0.01, -0.02, 0.004]
    interval = S.t_interval(values)
    mean = statistics.fmean(values)
    half = 4.303 * statistics.stdev(values) / math.sqrt(3)
    assert interval.mean == pytest.approx(mean)
    assert (interval.low, interval.high) == pytest.approx((mean - half, mean + half))
    assert (interval.minimum, interval.maximum) == (-0.02, 0.01)


def test_t_interval_degrades_with_one_or_no_value():
    one = S.t_interval([0.3])
    assert one.mean == 0.3 and one.low is None and one.sd is None
    assert S.t_interval([]).mean is None


def test_t_quantile_table():
    assert S.t_quantile_975(2) == pytest.approx(4.303)
    assert S.t_quantile_975(30) == S.t_quantile_975(100)
    with pytest.raises(ValueError):
        S.t_quantile_975(0)


def test_geometric_interval_is_symmetric_on_the_log_scale():
    interval = S.geometric_interval([0.8, 1.25])
    assert interval.mean == pytest.approx(1.0)
    assert interval.low == pytest.approx(1 / interval.high)
    with pytest.raises(ValueError):
        S.geometric_interval([0.0, 1.0])


def test_sign_flip_floor_at_three_seeds():
    # Three seeds all in one direction: the best a two-sided exact test can give is 2/8.
    assert S.sign_flip_p([0.01, 0.02, 0.03]) == pytest.approx(0.25)
    assert S.sign_flip_p([0.01, -0.01, 0.0]) == pytest.approx(1.0)
    assert S.sign_flip_p([0.1]) is None


def test_censored_median_counts_censored_as_infinite():
    reached = [S.Censored(True, 3.0), S.Censored(True, 1.0)]
    assert S.censored_median(reached + [S.Censored(False, 9.0)]) == 3.0
    assert (
        S.censored_median([S.Censored(True, 1.0), S.Censored(False, 9.0), S.Censored(False, 9.0)])
        is None
    )
    assert S.censored_median(reached) == 2.0
    assert S.censored_median([]) is None


def test_reach_curve_is_kaplan_meier():
    # One seed censored at 2 before the others reach at 3 and 4: it leaves the risk set.
    items = [
        S.Censored(True, 1.0),
        S.Censored(False, 2.0),
        S.Censored(True, 3.0),
        S.Censored(True, 4.0),
    ]
    curve = S.reach_curve(items)
    assert [x for x, _ in curve] == [1.0, 3.0, 4.0]
    assert curve[0][1] == pytest.approx(0.25)
    assert curve[1][1] == pytest.approx(1 - 0.75 * 0.5)
    assert curve[2][1] == pytest.approx(1.0)
    # Censoring after every reach: plain fraction reached.
    late = [S.Censored(True, 1.0), S.Censored(False, 10.0)]
    assert S.reach_curve(late) == [(1.0, 0.5)]


def test_paired_ratio_censoring_classes():
    both = S.paired_ratio(1, S.Censored(True, 2.0), S.Censored(True, 4.0))
    assert (both.klass, both.ratio, both.bound, both.faster) == (S.BOTH_REACHED, 0.5, None, True)
    arm = S.paired_ratio(2, S.Censored(False, 10.0), S.Censored(True, 5.0))
    assert (arm.klass, arm.ratio, arm.bound, arm.faster) == (S.ARM_CENSORED, 2.0, ">=", False)
    ref = S.paired_ratio(3, S.Censored(True, 4.0), S.Censored(False, 8.0))
    assert (ref.klass, ref.ratio, ref.bound, ref.faster) == (S.REF_CENSORED, 0.5, "<=", True)
    none = S.paired_ratio(4, S.Censored(False, 8.0), S.Censored(False, 8.0))
    assert none.excluded and none.ratio is None and none.faster is None
    summary = S.summarize_ratios([both, arm, ref, none])
    assert (summary.n_faster, summary.n_slower, summary.n_excluded) == (2, 1, 1)
    assert summary.bounds == ("<=", ">=")
    assert summary.interval.n == 3


def test_eval_noise_se():
    # one avg@4 evaluation with spread 0.02 over sample indices -> SE 0.01
    assert S.eval_noise_se([0.02], 4) == pytest.approx(0.01)
    assert S.eval_noise_se([0.02, 0.02, 0.02], 4) == pytest.approx(0.01 / math.sqrt(3))
    assert S.eval_noise_se([0.02, None], 4) is None
