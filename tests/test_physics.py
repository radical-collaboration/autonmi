"""The workflow's seeded physics: stable, verifiable, and converging in the benchmark's 2-3 simulations."""

import math

import pytest

from autonmi.demo.config import Benchmark
from autonmi.demo.workflow import physics

B = Benchmark(agents=2000)


def test_candidates_are_stable_and_in_range():
    a, b = physics.candidate(17, B), physics.candidate(17, B)
    assert a == b
    assert physics.candidate(17, Benchmark(seed=1)) != a
    for i in range(500):
        c = physics.candidate(i, B)
        assert physics.T_RANGE[0] <= c.t_ref <= physics.T_RANGE[1]
        assert physics.D_RANGE[0] <= c.d_ref <= physics.D_RANGE[1]
        assert 0.6 <= c.best <= 0.98
        assert c.cid == physics.cid_of(i) and physics.index_of(c.cid) == i


def test_best_is_reached_at_the_optimum_only():
    c = physics.candidate(3, B)
    assert physics.score(c, c.t_opt, c.d_opt) == pytest.approx(c.best)
    assert physics.score(c, c.t_opt + 10, c.d_opt) < c.best
    assert physics.verifies(c, c.t_opt, c.d_opt, B)
    assert not physics.verifies(c, c.t_ref, c.d_ref, B) or physics.converged(c, physics.score(c, c.t_ref, c.d_ref), B)


def test_following_the_analyses_converges_in_two_or_three_simulations():
    counts = [physics.expected_sims(physics.candidate(i, B), B) for i in range(2000)]
    assert set(counts) <= {2, 3}
    mean = sum(counts) / len(counts)
    assert 2.3 < mean < 3.0, mean


def test_next_point_moves_towards_the_optimum():
    c = physics.candidate(5, B)
    t, d = physics.next_point(c, c.t_ref, c.d_ref, B)
    assert abs(t - c.t_opt) < abs(c.t_ref - c.t_opt)
    assert abs(d - c.d_opt) <= abs(c.d_ref - c.d_opt)


def test_the_spectrum_peak_is_the_score():
    c = physics.candidate(9, B)
    tensor = physics.spectrum(c, 800.0, 0.1, 64)
    assert len(tensor) == 66 and tensor[:2] == [800.0, 0.1]
    assert max(tensor[2:]) == pytest.approx(physics.score(c, 800.0, 0.1))


def test_simulation_durations_are_lognormal_and_seeded():
    c = physics.candidate(1, B)
    assert physics.sim_seconds(c, 800.0, 0.1, B) == physics.sim_seconds(c, 800.0, 0.1, B)
    xs = sorted(physics.sim_seconds(physics.candidate(i, B), 800.0, 0.1, B) for i in range(4000))
    median = xs[len(xs) // 2]
    assert 9.0 < median < 11.0
    sigma = math.sqrt(sum((math.log(x) - math.log(10.0)) ** 2 for x in xs) / len(xs))
    assert 0.45 < sigma < 0.55
    assert physics.sim_seconds(c, 800.0, 0.1, Benchmark(sim_distribution="fixed", sim_median_s=3.0)) == 3.0


def test_lookup_gives_the_reference_conditions():
    c = physics.candidate(11, B)
    ref = physics.lookup(c, B)
    assert ref["material"] == c.cid
    assert ref["synthesis_temperature_k"] == round(c.t_ref, 1)
    assert 5.0 <= physics.mcp_latency_ms(c.cid, 0, B) <= 50.0


def test_a_fixed_number_of_simulations():
    for k in (1, 2, 3, 4):
        b = Benchmark(agents=500, sims_per_agent=k)
        for i in range(200):
            c = physics.candidate(i, b)
            assert physics.expected_sims(c, b) == k
            t, d = physics.reference(c, b)
            for n in range(1, k + 1):
                _s, done, nxt = physics.analysis(c, t, d, n, b)
                assert done == (n == k)
                if not done:
                    t, d = nxt
            assert physics.verifies(c, t, d, b)  # the k-th simulation is at the optimum


def test_uniform_durations_stay_in_range():
    b = Benchmark(sim_distribution="uniform", sim_range_s=(30.0, 300.0))
    xs = [physics.sim_seconds(physics.candidate(i, b), 800.0, 0.1, b) for i in range(2000)]
    assert min(xs) >= 30.0 and max(xs) <= 300.0
    assert 150 < sum(xs) / len(xs) < 180
    assert b.sim_mean_s == 165.0


def test_suspension_frequency():
    assert all(physics.suspends("mat-000001", n, Benchmark()) for n in range(1, 5))
    assert not any(physics.suspends("mat-000001", n, Benchmark(suspend_fraction=0.0)) for n in range(1, 5))
    b = Benchmark(suspend_fraction=0.3)
    share = sum(physics.suspends(physics.cid_of(i), n, b) for i in range(2000) for n in (1, 2)) / 4000
    assert 0.27 < share < 0.33
    assert physics.suspends("mat-000007", 2, b) == physics.suspends("mat-000007", 2, b)


def test_model_calls_follow_the_tool_calls():
    assert Benchmark().model_calls_per_agent(3) == 9  # lookup, 3 x (simulate, analyze), report, answer
    assert Benchmark(lookup_calls=0).model_calls_per_agent(1) == 4


def test_invalid_parameters_are_refused():
    for bad in (
        {"sims_per_agent": 5},
        {"suspend_fraction": 1.5},
        {"sim_distribution": "pareto"},
        {"sim_range_s": (5.0, 1.0)},
    ):
        with pytest.raises(ValueError):
            Benchmark(**bad)
