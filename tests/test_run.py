"""End-to-end tests of the container entry point."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN = REPO_ROOT / "src" / "run.py"
CONFIG = {"r0": 2.0, "latent_period": 3.0, "infectious_period": 4.0, "population": 1000, "days": 40, "replicates": 3}


def _write_work(tmp_path, config):
    """Create a temporary ``work/input`` tree with ``config.json`` (a dict, or raw text)."""
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True, exist_ok=True)
    (work / "input" / "config.json").write_text(config if isinstance(config, str) else json.dumps(config))
    return work


def _run(tmp_path, work, args=()):
    """Run ``src/run.py`` with ``WORK_DIR`` pointing at ``work``."""
    env = os.environ.copy()
    env["WORK_DIR"] = str(work)
    return subprocess.run(
        [sys.executable, str(RUN), *args], cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )


def test_states_are_written(tmp_path):
    work = _write_work(tmp_path, CONFIG)
    result = _run(tmp_path, work)
    assert result.returncode == 0, result.stderr
    states = pd.read_parquet(work / "output" / "states.parquet")
    assert list(states.columns) == ["replicate", "day", "S", "E", "I", "R", "new_infections"]
    assert len(states) == 3 * 41
    assert (states[states["day"] == 0][["S", "E", "I", "R"]].to_numpy() == [990, 0, 10, 0]).all()
    assert "Engine: epiworldpy" in result.stdout
    assert "Written 123 rows (3 replicates x 41 days)" in result.stdout
    summary = pd.read_csv(work / "output" / "predictions.tsv", sep="\t")
    assert list(summary.columns[:4]) == ["day", "I", "I_q10", "I_q90"]
    assert list(summary["day"]) == list(range(41))
    assert (summary["I_q10"] <= summary["I"]).all() and (summary["I"] <= summary["I_q90"]).all()
    assert summary["I"].iloc[0] == 10


def test_same_config_gives_the_same_file(tmp_path):
    first = _write_work(tmp_path / "a", CONFIG)
    second = _write_work(tmp_path / "b", CONFIG)
    assert _run(tmp_path, first).returncode == 0
    assert _run(tmp_path, second).returncode == 0
    assert pd.read_parquet(first / "output" / "states.parquet").equals(
        pd.read_parquet(second / "output" / "states.parquet"))


def test_check_config_does_not_simulate(tmp_path):
    work = _write_work(tmp_path, CONFIG)
    result = _run(tmp_path, work, ["--check-config"])
    assert result.returncode == 0
    assert "config.json OK" in result.stdout
    assert not (work / "output").exists()


def test_invalid_config_is_reported(tmp_path):
    work = _write_work(tmp_path, {**CONFIG, "latent_period": 0.5, "zz": 1})
    result = _run(tmp_path, work)
    assert result.returncode == 1
    assert "ERROR: config.json key 'latent_period' must be >= 1" in result.stderr
    assert "ERROR: config.json has unrecognised key(s): 'zz'" in result.stderr
    assert "Traceback" not in result.stderr


def test_initial_counts_above_the_population_are_reported(tmp_path):
    work = _write_work(tmp_path, {**CONFIG, "initial_infectious": 600, "initial_recovered": 500})
    for args in ([], ["--check-config"]):
        result = _run(tmp_path, work, args)
        assert result.returncode == 1
        assert "must not exceed population (1000)" in result.stderr


def test_missing_config(tmp_path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    result = _run(tmp_path, work)
    assert result.returncode == 1
    assert "config.json not found" in result.stderr


def test_config_that_is_not_json(tmp_path):
    work = _write_work(tmp_path, "{ not json")
    result = _run(tmp_path, work)
    assert result.returncode == 1
    assert "ERROR: invalid config.json" in result.stderr
