"""Stochastic SEIR model of a homogeneously mixing population, computed with epiworld.

The model follows ``ModelSEIRCONN`` of epiworld (https://github.com/UofUEpiBio/epiworld)
through its Python bindings, epiworldpy. Time runs in days. Each day:

* every susceptible person meets a binomial number of infectious people,
  ``Binomial(I, contact_rate / N)``; every such contact infects (the
  transmission probability per contact is 1), so a susceptible person is
  infected with probability ``1 - (1 - contact_rate / N) ** I``, about
  ``contact_rate * I / N``,
* an exposed person becomes infectious with probability ``1 / latent_period``,
* an infectious person recovers with probability ``1 / infectious_period``.

The times in E and I are therefore geometric with the means ``latent_period``
and ``infectious_period`` (at least one day each), and one infectious person
in a fully susceptible population causes on average
``contact_rate * infectious_period`` new infections.  With
``contact_rate = r0 / infectious_period`` that is ``r0``.

Initial states are seeded with exact counts: epiworld's own initialisation
works with proportions and rounds them down in floating point, which can put a
person into the wrong state (for example no infectious person for N = 49 and
one initial infection).

Vaccination is all-or-nothing, as in epiworld's ``ToolVaccine``: a share
``vaccination_coverage`` of the population is vaccinated, drawn anew in every
replicate, and each vaccinated person is, with probability ``vaccine_efficacy``,
immune (starts in R) and otherwise as susceptible as anyone. It does not change
who starts in E or I.

Everything here is pure: no file access, no clock, no global state.  The same
arguments always give the same result.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import epiworldpy as ew
import numpy as np
import pandas as pd
from epiworldpy import epimodels

# State indexes of ModelSEIRCONN, in this order.
STATES = ("S", "E", "I", "R")
_SUSCEPTIBLE, _EXPOSED, _INFECTIOUS, _RECOVERED = range(4)

# Bounds that also appear in the model card (tests/test_config_schema.py ties them together).
MIN_PERIOD_DAYS = 1
MAX_R0 = 100
MAX_POPULATION = 1_000_000
MAX_DAYS = 3650
MAX_REPLICATES = 1000

OUTPUT_COLUMNS = ["replicate", "day", "S", "E", "I", "R", "new_infections"]


# The order of the series in predictions.tsv; the run preview shows the first one first.
SUMMARY_COLUMNS = ["I", "new_infections", "E", "S", "R"]


@dataclass(frozen=True)
class Scenario:
    """The parameters of one simulation, as in ``config.json``."""

    r0: float
    latent_period: float
    infectious_period: float
    population: int
    days: int
    initial_exposed: int = 0
    initial_infectious: int = 10
    initial_recovered: int = 0
    vaccination_coverage: float = 0.0
    vaccine_efficacy: float = 0.0
    replicates: int = 30
    seed: int = 42

    def check(self) -> None:
        """Raise ``ValueError`` for values the model cannot simulate.

        The card declares the single-parameter bounds and ``run.py`` checks
        them first; this repeats them for direct callers and adds the rule
        between the initial counts and the population.
        """
        if not 0 <= self.r0 <= MAX_R0:
            raise ValueError(f"r0 must be between 0 and {MAX_R0}, got {self.r0}")
        for name in ("latent_period", "infectious_period"):
            value = getattr(self, name)
            if not value >= MIN_PERIOD_DAYS:
                raise ValueError(
                    f"{name} must be at least {MIN_PERIOD_DAYS} day (the model steps in days), got {value}"
                )
        if not 1 <= self.population <= MAX_POPULATION:
            raise ValueError(f"population must be between 1 and {MAX_POPULATION}, got {self.population}")
        if not 1 <= self.days <= MAX_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_DAYS}, got {self.days}")
        if not 1 <= self.replicates <= MAX_REPLICATES:
            raise ValueError(f"replicates must be between 1 and {MAX_REPLICATES}, got {self.replicates}")
        for name in ("vaccination_coverage", "vaccine_efficacy"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.seed < 0:
            raise ValueError(f"seed must not be negative, got {self.seed}")
        initial = {
            "initial_exposed": self.initial_exposed,
            "initial_infectious": self.initial_infectious,
            "initial_recovered": self.initial_recovered,
        }
        for name, value in initial.items():
            if value < 0:
                raise ValueError(f"{name} must not be negative, got {value}")
        if sum(initial.values()) > self.population:
            raise ValueError(
                "initial_exposed + initial_infectious + initial_recovered "
                f"({sum(initial.values())}) must not exceed population ({self.population})"
            )

    @property
    def contact_rate(self) -> float:
        """Infecting contacts per infectious person and day in a fully susceptible population."""
        return self.r0 / self.infectious_period


def _virus(scenario: Scenario, init_state: int) -> ew.Virus:
    """A virus that puts agents into ``init_state`` and reads its rates from the model's parameters."""
    virus = ew.Virus("SEIR", 0, False, 1.0, 1.0 / scenario.infectious_period, 0.0)
    virus.set_state(init_state, _RECOVERED, _RECOVERED)
    virus.set_prob_infecting("Prob. Transmission")
    virus.set_prob_recovery("Prob. Recovery")
    virus.set_incubation("Avg. Incubation days")
    return virus


def _protected(rng: random.Random, scenario: Scenario, seeded: set[int]) -> list[int]:
    """The vaccinated persons who are immune, without those who already start in E, I or R."""
    vaccinated = rng.sample(range(scenario.population), round(scenario.vaccination_coverage * scenario.population))
    return [i for i in vaccinated if rng.random() < scenario.vaccine_efficacy and i not in seeded]


def _build(scenario: Scenario) -> tuple[epimodels.ModelSEIRCONN, dict]:
    """The epiworld model, and the mutable seed its initial distribution reads."""
    model = epimodels.ModelSEIRCONN(
        "SEIR",
        n=scenario.population,
        prevalence=0.0,  # the initial states come from the viruses below
        contact_rate=scenario.contact_rate,
        transmission_rate=1.0,
        incubation_days=scenario.latent_period,
        recovery_rate=1.0 / scenario.infectious_period,
    )
    model.verbose_off()

    current = {"seed": scenario.seed}
    exposed = _virus(scenario, _EXPOSED)
    infectious = _virus(scenario, _INFECTIOUS)
    n_exposed, n_infectious = scenario.initial_exposed, scenario.initial_infectious
    n_seeded = n_exposed + n_infectious + scenario.initial_recovered

    def distribute(_virus: ew.Virus, m: ew.Model) -> None:
        # Called by epiworld at the start of every run; draws who starts in E, I and R.
        agents = m.get_agents()
        rng = random.Random(current["seed"])
        chosen = rng.sample(range(scenario.population), n_seeded)
        for i in chosen[:n_exposed]:
            agents[i].set_virus(m, exposed)
        for i in chosen[n_exposed : n_exposed + n_infectious]:
            agents[i].set_virus(m, infectious)
        for i in chosen[n_exposed + n_infectious :]:
            agents[i].change_state(m, _RECOVERED)
        # Drawn after the seeding, so that without vaccination the draws stay as they were.
        for i in _protected(rng, scenario, set(chosen)):
            agents[i].change_state(m, _RECOVERED)

    exposed.set_distribution(distribute)
    infectious.set_distribution(lambda _virus, _model: None)
    model.add_virus(exposed)
    model.add_virus(infectious)
    return model, current


def _counts(model: epimodels.ModelSEIRCONN, days: int) -> np.ndarray:
    """Persons per state and day, shape ``(days + 1, 4)`` in the order of ``STATES``."""
    hist = model.get_db().get_hist_total()
    names = list(hist["states"]["values"])
    if names != ["Susceptible", "Exposed", "Infected", "Recovered"]:
        raise RuntimeError(f"unexpected epiworld states: {names}")
    counts = np.zeros((days + 1, len(STATES)), dtype=np.int64)
    counts[hist["dates"], hist["states"]["indexes"]] = hist["counts"]
    return counts


def simulate(scenario: Scenario) -> pd.DataFrame:
    """Run all replicates of a scenario.

    Args:
        scenario: The parameters.

    Returns:
        One row per replicate and day (day 0 to ``days``) with the columns
        ``OUTPUT_COLUMNS``. ``new_infections`` counts the transitions from S
        to E during the day (0 on day 0). Replicate ``k`` uses the seed
        ``seed + k``.

    Raises:
        ValueError: A parameter is out of range or the initial counts exceed
            the population.
    """
    scenario.check()
    model, current = _build(scenario)
    frames = []
    for replicate in range(scenario.replicates):
        current["seed"] = scenario.seed + replicate
        model.run(ndays=scenario.days, seed=scenario.seed + replicate)
        counts = _counts(model, scenario.days)
        new_infections = np.concatenate([[0], -np.diff(counts[:, _SUSCEPTIBLE])])
        frame = pd.DataFrame(counts, columns=list(STATES))
        frame.insert(0, "day", np.arange(scenario.days + 1, dtype=np.int64))
        frame.insert(0, "replicate", np.int64(replicate))
        frame["new_infections"] = new_infections.astype(np.int64)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)[OUTPUT_COLUMNS]


def summarize(states: pd.DataFrame) -> pd.DataFrame:
    """Summarise the replicates of a simulation day by day.

    Args:
        states: The output of :func:`simulate`.

    Returns:
        One row per day: ``day`` and, for each of ``SUMMARY_COLUMNS``, the median over the replicates and
        the 10 % and 90 % quantiles (``_q10``, ``_q90``). The medians of S, E, I and R need not add up to
        the population.
    """
    by_day = states.groupby("day")[SUMMARY_COLUMNS]
    median, low, high = by_day.median(), by_day.quantile(0.1), by_day.quantile(0.9)
    columns = {}
    for name in SUMMARY_COLUMNS:
        columns[name] = median[name]
        columns[f"{name}_q10"] = low[name]
        columns[f"{name}_q90"] = high[name]
    return pd.DataFrame(columns).reset_index()
