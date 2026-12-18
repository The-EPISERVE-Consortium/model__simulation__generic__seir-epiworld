"""Entry point of the SEIR model container.

Contract with the model runner:

* read ``/work/input/config.json``; the model reads no other input,
* write ``/work/output/states.parquet`` (every replicate) and ``/work/output/predictions.tsv`` (median and
  10 % / 90 % quantiles per day),
* exit 0 on success, non-zero with ``ERROR: <message>`` on stderr otherwise.

``--check-config`` validates the config against the model card and exits
without simulating.
"""

import argparse
import json
import os
import sys
from importlib import metadata
from pathlib import Path

# Allow ``python src/run.py`` and imports from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_schema import SchemaError, validate_config
from model import Scenario, simulate, summarize

OUTPUT_FILE = "states.parquet"
SUMMARY_FILE = "predictions.tsv"


def _fail(message: str) -> int:
    """Print an ``ERROR:`` line and return the failure exit code."""
    print(f"ERROR: {message}", file=sys.stderr)
    return 1


def _work_dir() -> Path:
    """Return the work directory.

    ``WORK_DIR`` wins when set (local runs).  Otherwise use ``./work`` when it
    exists, and fall back to the container's ``/work``.
    """
    if "WORK_DIR" in os.environ:
        return Path(os.environ["WORK_DIR"]).resolve()
    local = Path("./work")
    return local.resolve() if local.exists() else Path("/work")


def main() -> int:
    """Run one simulation with all its replicates.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Stochastic SEIR model (epiworld)")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate config.json against model-card.json and exit without simulating",
    )
    args = parser.parse_args()

    work = _work_dir()
    config_path = work / "input" / "config.json"
    if not config_path.exists():
        return _fail(f"{config_path} not found")

    try:
        config = json.loads(config_path.read_text())
    except json.JSONDecodeError as exc:
        return _fail(f"invalid config.json: {exc}")

    try:
        resolved, config_errors = validate_config(config)
    except SchemaError as exc:
        return _fail(f"model card (model-card.json) parameters are invalid: {exc}")

    if config_errors:
        for error in config_errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    scenario = Scenario(**resolved)
    print("Config: " + ", ".join(f"{name}={value}" for name, value in resolved.items()))
    try:
        scenario.check()
    except ValueError as exc:
        return _fail(str(exc))

    if args.check_config:
        print("config.json OK")
        return 0

    print(f"Engine: epiworldpy {metadata.version('epiworldpy')}")
    try:
        states = simulate(scenario)
    except ValueError as exc:
        return _fail(str(exc))
    except Exception as exc:  # keep unexpected failures out of the logs as tracebacks
        return _fail(f"model failed: {exc}")

    output_dir = work / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_FILE
    states.to_parquet(output_path, index=False)
    print(f"Written {len(states)} rows ({scenario.replicates} replicates x {scenario.days + 1} days) to {output_path}")
    summary_path = output_dir / SUMMARY_FILE
    summarize(states).to_csv(summary_path, sep="\t", index=False)
    print(f"Written the daily summary of the replicates to {summary_path}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
