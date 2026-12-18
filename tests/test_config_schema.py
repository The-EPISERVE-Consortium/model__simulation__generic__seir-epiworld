"""Tests for the card-driven config validation and the card itself.

The card groups double as a lint of ``model-card.json``: a malformed card, or one
that drifts from the model constants or the output, fails the build.
"""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import model  # noqa: E402
from config_schema import SchemaError, load_parameters, validate_config  # noqa: E402

CARD = json.loads((REPO_ROOT / "model-card.json").read_text())
MINIMAL = {"r0": 2.5, "latent_period": 3.9, "infectious_period": 4, "population": 10000, "days": 100}


# --- the card declares what the model implements -----------------------------

def test_card_declares_the_scenario_fields():
    fields = list(model.Scenario.__dataclass_fields__)
    assert sorted(load_parameters()["properties"]) == sorted(fields)


def test_card_required_parameters_are_the_scenario_fields_without_default():
    required = [name for name, f in model.Scenario.__dataclass_fields__.items() if f.default is f.default_factory]
    assert sorted(load_parameters()["required"]) == sorted(required)


def test_card_defaults_match_the_scenario_defaults():
    for name, spec in load_parameters()["properties"].items():
        default = model.Scenario.__dataclass_fields__[name].default
        if "default" in spec:
            assert spec["default"] == default, name


def test_card_bounds_match_model_constants():
    properties = load_parameters()["properties"]
    assert load_parameters()["additionalProperties"] is False
    assert (properties["r0"]["minimum"], properties["r0"]["maximum"]) == (0, model.MAX_R0)
    assert properties["latent_period"]["minimum"] == model.MIN_PERIOD_DAYS
    assert properties["infectious_period"]["minimum"] == model.MIN_PERIOD_DAYS
    assert properties["population"]["maximum"] == model.MAX_POPULATION
    assert properties["days"]["maximum"] == model.MAX_DAYS
    assert properties["replicates"]["maximum"] == model.MAX_REPLICATES


def test_card_is_a_stochastic_simulation_without_inputs():
    assert CARD["episerve:task"] == {"type": "simulation", "stochastic": True}
    assert "episerve:inputs" not in CARD


def test_card_outputs_match_the_written_columns():
    output, summary = CARD["episerve:outputs"]
    assert output["file"] == "states.parquet"
    assert [c["name"] for c in output["columns"]] == model.OUTPUT_COLUMNS
    roles = {c["name"]: c["role"] for c in output["columns"]}
    assert roles == {"replicate": "replicate", "day": "time", "S": "state", "E": "state", "I": "state",
                     "R": "state", "new_infections": "flow"}
    assert summary["file"] == "predictions.tsv"
    scenario = model.Scenario(r0=2, latent_period=2, infectious_period=3, population=100, days=5, replicates=2)
    written = list(model.summarize(model.simulate(scenario)).columns)
    assert [c["name"] for c in summary["columns"]] == written


def test_card_links_the_epidemiological_parameters_to_a_pathogen_card():
    properties = load_parameters()["properties"]
    links = {name: spec["pathogenParameter"] for name, spec in properties.items() if "pathogenParameter" in spec}
    assert links == {
        "r0": {"parameter": "reproduction_number", "statistic": "mean", "reproductionType": "basic"},
        "latent_period": {"parameter": "latent_period", "statistic": "mean"},
        "infectious_period": {"parameter": "infectious_period", "statistic": "mean"},
    }


def test_card_names_match_the_repository():
    name = "model__simulation__generic__seir-epiworld"
    assert CARD["name"] == name
    assert CARD["url"].endswith("/" + name)
    assert CARD["codeRepository"].endswith("/" + name)


# --- validate_config: happy path ---------------------------------------------

def test_valid_config_fills_defaults():
    resolved, errors = validate_config(MINIMAL)
    assert errors == []
    assert resolved == {**MINIMAL, "initial_exposed": 0, "initial_infectious": 10, "initial_recovered": 0,
                        "vaccination_coverage": 0, "vaccine_efficacy": 0,
                        "replicates": 30, "seed": 42}


def test_boundary_values_are_accepted():
    _, errors = validate_config({**MINIMAL, "r0": 0, "latent_period": 1, "infectious_period": 1,
                                 "population": model.MAX_POPULATION, "days": model.MAX_DAYS,
                                 "replicates": model.MAX_REPLICATES, "seed": 0})
    assert errors == []


# --- validate_config: errors ---------------------------------------------------

@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"r0": None}, "'r0' must be a number"),
        ({"r0": -0.1}, "'r0' must be >= 0"),
        ({"r0": 101}, "'r0' must be <= 100"),
        ({"latent_period": 0.5}, "'latent_period' must be >= 1"),
        ({"infectious_period": 0}, "'infectious_period' must be >= 1"),
        ({"population": 0}, "'population' must be >= 1"),
        ({"population": 10.5}, "'population' must be an integer"),
        ({"days": 0}, "'days' must be >= 1"),
        ({"replicates": 1001}, "'replicates' must be <= 1000"),
        ({"seed": -1}, "'seed' must be >= 0"),
        ({"initial_infectious": -1}, "'initial_infectious' must be >= 0"),
    ],
)
def test_invalid_config_reports_a_readable_error(change, needle):
    _, errors = validate_config({**MINIMAL, **change})
    assert any(needle in error for error in errors), errors


def test_missing_required_key():
    config = dict(MINIMAL)
    del config["r0"]
    _, errors = validate_config(config)
    assert errors == ["config.json missing required key: 'r0'"]


def test_unknown_keys_are_reported_together():
    _, errors = validate_config({**MINIMAL, "R0": 2, "zz": 1})
    assert errors == ["config.json has unrecognised key(s): 'R0', 'zz'"]


def test_config_must_be_an_object():
    resolved, errors = validate_config([1, 2])
    assert resolved == {}
    assert errors == ["config.json: [1, 2] is not of type 'object'"]


# --- load_parameters: card lint -------------------------------------------------

@pytest.mark.parametrize(
    "card",
    [
        {},
        {"episerve:parameters": "nope"},
        {"episerve:parameters": {"type": "object", "properties": {}}},
        {"episerve:parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": "x"}},
    ],
)
def test_malformed_cards_are_rejected(tmp_path, card):
    path = tmp_path / "model-card.json"
    path.write_text(json.dumps(card))
    with pytest.raises(SchemaError):
        load_parameters(path)


def test_missing_card_is_rejected(tmp_path):
    with pytest.raises(SchemaError):
        load_parameters(tmp_path / "missing.json")


def test_invalid_json_card_is_rejected(tmp_path):
    path = tmp_path / "model-card.json"
    path.write_text("{ not json")
    with pytest.raises(SchemaError):
        load_parameters(path)
