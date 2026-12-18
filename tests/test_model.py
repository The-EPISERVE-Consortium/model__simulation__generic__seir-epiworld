"""Tests of the simulation: output shape, bookkeeping, seeding and the meaning of the parameters.

The statistical tests compare averages over replicates with what the model
assumptions imply. Their tolerances are several standard errors wide, and the
seeds are fixed, so they are deterministic.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model import OUTPUT_COLUMNS, Scenario, simulate  # noqa: E402


def scenario(**change) -> Scenario:
    values = {"r0": 2.0, "latent_period": 3.0, "infectious_period": 4.0, "population": 2000, "days": 60,
              "initial_infectious": 10, "replicates": 3, "seed": 7}
    return Scenario(**{**values, **change})


def final_size(r0: float) -> float:
    """Share of the population infected in the end, z = 1 - exp(-r0 z) (deterministic limit)."""
    z = 0.5
    for _ in range(500):
        z = 1 - math.exp(-r0 * z)
    return z if r0 > 1 else 0.0


# --- output --------------------------------------------------------------------

def test_one_row_per_replicate_and_day():
    states = simulate(scenario(days=30, replicates=4))
    assert list(states.columns) == OUTPUT_COLUMNS
    assert len(states) == 4 * 31
    assert states.groupby("replicate")["day"].apply(list).tolist() == [list(range(31))] * 4
    assert all(str(t) == "int64" for t in states.dtypes)


def test_population_is_kept_and_counts_are_not_negative():
    states = simulate(scenario(population=3000, initial_exposed=5, initial_recovered=100))
    assert (states[["S", "E", "I", "R"]].sum(axis=1) == 3000).all()
    assert (states[["S", "E", "I", "R", "new_infections"]] >= 0).all().all()


def test_new_infections_are_the_decrease_of_susceptibles():
    states = simulate(scenario())
    for _, run in states.groupby("replicate"):
        assert run["new_infections"].iloc[0] == 0
        assert (run["new_infections"].iloc[1:].to_numpy() == -np.diff(run["S"].to_numpy())).all()
        # nobody leaves R and nobody returns to S
        assert (np.diff(run["R"].to_numpy()) >= 0).all() and (np.diff(run["S"].to_numpy()) <= 0).all()


# --- initial states --------------------------------------------------------------

@pytest.mark.parametrize(
    ("population", "exposed", "infectious", "recovered"),
    [
        (49, 0, 1, 0),  # epiworld's proportion-based seeding would start with nobody infectious here
        (77, 0, 5, 0),
        (13407, 4582, 8522, 303),  # ... and with one recovered person too few here
        (10, 3, 3, 4),  # nobody susceptible
        (1, 0, 0, 0),
        (500, 500, 0, 0),
    ],
)
def test_initial_states_are_exact(population, exposed, infectious, recovered):
    states = simulate(scenario(population=population, initial_exposed=exposed, initial_infectious=infectious,
                               initial_recovered=recovered, days=1, replicates=3))
    day0 = states[states["day"] == 0][["S", "E", "I", "R"]].to_numpy()
    assert (day0 == [population - exposed - infectious - recovered, exposed, infectious, recovered]).all()


def test_replicates_start_in_different_people_but_same_counts():
    states = simulate(scenario(replicates=5))
    day0 = states[states["day"] == 0]
    assert (day0[["S", "E", "I", "R"]].nunique() == 1).all()
    # the runs themselves differ
    assert states[states["day"] == 20]["I"].nunique() > 1


# --- seeds ----------------------------------------------------------------------

def test_same_seed_gives_the_same_result():
    assert simulate(scenario()).equals(simulate(scenario()))


def test_replicate_k_is_the_run_with_seed_plus_k():
    many = simulate(scenario(seed=10, replicates=3))
    single = simulate(scenario(seed=12, replicates=1))
    third = many[many["replicate"] == 2].drop(columns="replicate").reset_index(drop=True)
    assert third.equals(single.drop(columns="replicate"))


def test_other_seed_gives_another_result():
    assert not simulate(scenario(seed=1)).equals(simulate(scenario(seed=2)))


# --- meaning of the parameters ------------------------------------------------------

def test_r0_zero_infects_nobody():
    states = simulate(scenario(r0=0, initial_exposed=20))
    assert (states["new_infections"] == 0).all()
    assert (states["S"] == 2000 - 30).all()


def test_without_exposed_or_infectious_nothing_happens():
    states = simulate(scenario(r0=5, initial_infectious=0, initial_recovered=50, days=20))
    assert (states[["S", "E", "I", "R"]].to_numpy() == [1950, 0, 0, 50]).all()


@pytest.mark.parametrize("r0", [1.5, 2.0, 3.0])
def test_final_size_follows_r0(r0):
    # The final size of a homogeneously mixing epidemic depends only on r0, whatever the
    # distribution of the latent and infectious times; it tests the mapping r0 -> contact rate.
    population, seeds = 20000, 20
    states = simulate(scenario(r0=r0, population=population, initial_infectious=seeds, days=500, replicates=10))
    last = states[states["day"] == 500]
    assert (last["E"] + last["I"] == 0).all()  # over
    infected = ((population - seeds - last["S"]) / population).mean()
    assert infected == pytest.approx(final_size(r0), abs=0.02)


@pytest.mark.parametrize(("state", "period"), [("E", "latent_period"), ("I", "infectious_period")])
@pytest.mark.parametrize("mean", [1.0, 2.5, 6.0])
def test_mean_time_in_a_state_is_the_period(state, period, mean):
    # Without transmission, a cohort only leaves E (or I): the person-days spent in the state,
    # divided by the cohort size, are the mean time in the state.
    cohort = 2000
    start = {"initial_exposed": cohort, "initial_infectious": 0} if state == "E" else {"initial_infectious": cohort}
    states = simulate(scenario(r0=0, population=cohort, days=300, replicates=4, **{period: mean}, **start))
    per_run = states.groupby("replicate")[state].sum() / cohort
    assert per_run.mean() == pytest.approx(mean, rel=0.05)


def test_subcritical_epidemic_stays_small():
    states = simulate(scenario(r0=0.5, population=20000, initial_infectious=20, days=300, replicates=10))
    last = states[states["day"] == 300]
    # expected total infections caused by 20 cases: 20 * r0 / (1 - r0) = 20
    assert (20000 - 20 - last["S"]).mean() == pytest.approx(20, abs=8)


# --- checks -----------------------------------------------------------------------

@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"initial_exposed": 1000, "initial_infectious": 900, "initial_recovered": 101}, "must not exceed population"),
        ({"latent_period": 0.5}, "latent_period must be at least 1 day"),
        ({"infectious_period": 0}, "infectious_period must be at least 1 day"),
        ({"r0": -1}, "r0 must be between"),
        ({"r0": 101}, "r0 must be between"),
        ({"population": 0}, "population must be between"),
        ({"days": 0}, "days must be between"),
        ({"replicates": 0}, "replicates must be between"),
        ({"seed": -1}, "seed must not be negative"),
        ({"initial_recovered": -1}, "initial_recovered must not be negative"),
        ({"latent_period": float("nan")}, "latent_period must be at least"),
    ],
)
def test_invalid_scenarios_are_rejected(change, needle):
    with pytest.raises(ValueError, match=needle):
        simulate(scenario(**change))


def test_contact_rate_is_r0_per_infectious_day():
    assert scenario(r0=3.0, infectious_period=4.0).contact_rate == 0.75


def test_vaccination_protects_the_expected_share_and_varies_between_replicates():
    states = simulate(scenario(population=500, initial_infectious=1, vaccination_coverage=0.933,
                               vaccine_efficacy=0.97, days=1, replicates=200))
    immune = states[states.day == 0].R
    assert abs(immune.mean() - 0.933 * 0.97 * 499) < 2
    assert immune.nunique() > 1
    assert (states[states.day == 0].I == 1).all()      # the index case stays infectious


@pytest.mark.parametrize("change", [{"vaccination_coverage": 1.0}, {"vaccine_efficacy": 1.0}])
def test_vaccination_needs_both_coverage_and_efficacy(change):
    states = simulate(scenario(days=30, replicates=3, **change))
    assert states.equals(simulate(scenario(days=30, replicates=3)))


def test_full_protection_leaves_nobody_to_infect():
    states = simulate(scenario(r0=10, population=200, vaccination_coverage=1, vaccine_efficacy=1, days=40))
    assert states.new_infections.sum() == 0


@pytest.mark.parametrize("name", ["vaccination_coverage", "vaccine_efficacy"])
def test_vaccination_shares_are_bounded(name):
    with pytest.raises(ValueError, match=name):
        simulate(scenario(**{name: 1.5}))
