"""Import one completed replay into a local MLflow SQLite store."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

from .diagnostics.experiment_tracking import (
    artifact_files,
    numeric_metrics,
    resource_history,
    trial_name,
)


def export_local(directory: Path, store: Path) -> str:
    result = directory / "results.json"
    profile = directory / "profile/summary.json"
    env = directory / "environment.json"
    if not env.exists():
        env = directory.parent / "environment.json"
    data = json.loads(result.read_text())
    summary = json.loads(profile.read_text())
    environment = json.loads(env.read_text())
    digest = hashlib.sha256(
        result.read_bytes() + profile.read_bytes() + env.read_bytes()
    ).hexdigest()
    store = store.resolve()
    if store.is_relative_to(directory.resolve()):
        raise ValueError("Keep tracking storage outside the replay")
    store.mkdir(exist_ok=True, parents=True)
    client = import_module("mlflow").MlflowClient(tracking_uri=f"sqlite:///{store / 'runs.db'}")
    location = (store / "artifacts").as_uri()
    experiment = client.get_experiment_by_name("slam-lab")
    if experiment is None:
        experiment_id = client.create_experiment("slam-lab", artifact_location=location)
    else:
        if experiment.artifact_location != location:
            raise ValueError("Expected this store's local artifact directory")
        experiment_id = experiment.experiment_id
    existing = client.search_runs(
        [experiment_id],
        filter_string=f"tags.fingerprint = '{digest}' AND attributes.status = 'FINISHED'",
    )
    if existing:
        return existing[0].info.run_id
    run_id = client.create_run(
        experiment_id, tags={"fingerprint": digest}, run_name=trial_name(directory)
    ).info.run_id
    try:
        for key, value in {
            **{f"pipeline.{key}": value for key, value in data.get("pipeline", {}).items()},
            "sequence": data["sequence"],
            "device": environment.get("device"),
            "approach": data.get("approach", "amb3r-slam"),
            "checkpoint_revision": environment.get("checkpoint_revision"),
            "input_manifest_sha256": data["input_manifest_sha256"],
            "scope": summary["scope"],
        }.items():
            if value is not None:
                client.log_param(run_id, key, value)
        for name, values in [
            ("accuracy", data["metrics"]),
            ("performance", data["statistics"]),
            ("profile", summary),
            (
                "coverage",
                {
                    k: data[k]
                    for k in ("estimate_fraction", "sampled_gt_match_fraction", "sampled_frames")
                    if k in data
                },
            ),
        ]:
            for key, value in numeric_metrics(values, name).items():
                client.log_metric(run_id, key, value)
        for index, row in enumerate(resource_history(directory / "profile/samples.csv")):
            for key, value in row.items():
                client.log_metric(run_id, key, value, step=index)
        for path in artifact_files(directory):
            parent = path.relative_to(directory).parent
            client.log_artifact(
                run_id, str(path), artifact_path=parent.as_posix() if parent.parts else None
            )
        if env.parent != directory:
            client.log_artifact(run_id, str(env))
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--store", type=Path, default=Path("reports/mlflow"))
    args = parser.parse_args()
    print(export_local(args.directory, args.store))
