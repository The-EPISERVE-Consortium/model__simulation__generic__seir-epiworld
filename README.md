# model__simulation__generic__seir-epiworld

A stochastic SEIR model for the EPISERVE platform: a homogeneously mixing
population passes through the compartments **S**usceptible → **E**xposed →
**I**nfectious → **R**ecovered in daily steps. The model is computed with
`ModelSEIRCONN` of [epiworld](https://github.com/UofUEpiBio/epiworld), through
its Python bindings [epiworldpy](https://github.com/UofUEpiBio/epiworldpy).

It is a **simulation** model, not a forecast: it reads no data, only its
parameters, and computes the course of an epidemic under these assumptions.
The three epidemiological parameters (`r0`, `latent_period`,
`infectious_period`) are linked in the model card to the parameters of a
[pathogen card](https://github.com/The-EPISERVE-Consortium/episerve_specs/blob/main/src/episerve_specs/specs/pathogen_card/README.md),
so their values can be taken from published estimates.

No training, no weights, no network access, no GPU.

**In:** `config.json` under `/work/input/`.
**Out:** `states.parquet` and `predictions.tsv` under `/work/output/`.

## Method

Each day:

1. every susceptible person meets `Binomial(I, c / N)` infectious people and is
   infected by any of them, with the contact rate `c = r0 / infectious_period`;
2. an exposed person becomes infectious with probability `1 / latent_period`;
3. an infectious person recovers with probability `1 / infectious_period`.

So the times in E and I are geometric with the means `latent_period` and
`infectious_period`, and one infectious person in a fully susceptible
population causes `c × infectious_period = r0` infections on average. The
tests check both by simulation: the mean time spent in E and in I, and the
final size of the epidemic, which for homogeneous mixing depends only on `r0`
(`z = 1 − exp(−r0 z)`).

The people who start in E, I and R are drawn at random per replicate, with
exactly the requested counts. (epiworld's own initialisation works with
proportions and rounds them down in floating point, which can start a run with
one person too few in a state, e.g. with nobody infectious for `population =
49` and one initial infection.)

Replicate `k` runs with the seed `seed + k`, so the same `config.json` always
gives the same `states.parquet`.

## Parameters

| Key | Type | Required | Default | Range | Meaning |
|---|---|---|---|---|---|
| `r0` | number | yes | | 0 – 100 | basic reproduction number; from a pathogen card: `reproduction_number`, mean, basic |
| `latent_period` | number (days) | yes | | ≥ 1 | mean time from infection to infectiousness (E); from a pathogen card: `latent_period`, mean |
| `infectious_period` | number (days) | yes | | ≥ 1 | mean time infectious (I); from a pathogen card: `infectious_period`, mean |
| `population` | integer | yes | | 1 – 1,000,000 | population size N |
| `days` | integer | yes | | 1 – 3650 | days to simulate |
| `initial_exposed` | integer | no | 0 | ≥ 0 | persons in E on day 0 |
| `initial_infectious` | integer | no | 10 | ≥ 0 | persons in I on day 0 |
| `initial_recovered` | integer | no | 0 | ≥ 0 | persons in R on day 0 |
| `vaccination_coverage` | number | no | 0 | 0–1 | share of the population that is vaccinated |
| `vaccine_efficacy` | number | no | 0 | 0–1 | probability that a vaccinated person is immune (all or nothing); immune persons start in `R` |
| `replicates` | integer | no | 30 | 1 – 1000 | independent runs |
| `seed` | integer | no | 42 | ≥ 0 | seed of the first replicate |

`initial_exposed + initial_infectious + initial_recovered` must not exceed
`population`. Latent and infectious periods below one day are not possible, as
the model steps in days. The model card (`model-card.json`) is the source of these
rules; `src/config_schema.py` checks `config.json` against it.

## Output

`states.parquet`, one row per replicate and day (day 0 to `days`):

| Column | Meaning |
|---|---|
| `replicate` | number of the run, from 0 |
| `day` | day since the start, from 0 |
| `S`, `E`, `I`, `R` | persons in each compartment at the end of the day |
| `new_infections` | transitions from S to E during the day (0 on day 0) |

`S + E + I + R = population` in every row.

`predictions.tsv`, one row per day, summarises the replicates for the run preview: `day` and, for `I`,
`new_infections`, `E`, `S` and `R`, the median and the 10 % and 90 % quantiles (`_q10`, `_q90`). The medians of
the four compartments need not add up to the population. It is a simulation result, not a forecast, despite
the file name the platform expects.

## Limitations

No age structure, contact network, interventions, waning immunity or
presymptomatic transmission; a closed population without births, deaths or
migration. The geometric times in E and I spread wider than most observed
latent and infectious periods. Results are conditional scenarios, not
forecasts.

## Run locally

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-test.txt

mkdir -p work/input
echo '{"r0": 2.5, "latent_period": 3.9, "infectious_period": 4, "population": 10000, "days": 100}' \
  > work/input/config.json
WORK_DIR=./work python src/run.py --check-config   # prints "config.json OK" or ERROR lines
WORK_DIR=./work python src/run.py                  # writes work/output/states.parquet

docker build -t model__simulation__generic__seir-epiworld:dev .
docker run --rm -v $PWD/work/input:/work/input -v $PWD/work/output:/work/output \
  model__simulation__generic__seir-epiworld:dev
```

## Tests

```bash
ruff check src tests && mypy src && pytest tests/ -v --cov=src
episerve-validate model-card.json   # model card, see episerve_specs
```

CI runs the same checks inside the image (`.github/workflows/publish.yml`) and
validates the card in a separate job.

## Release

A push to `main` publishes
`ghcr.io/the-episerve-consortium/model__simulation__generic__seir-epiworld:latest`;
`git tag vX.Y.Z && git push origin vX.Y.Z` publishes a fixed version.
