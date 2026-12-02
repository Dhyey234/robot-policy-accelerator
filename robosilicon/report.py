"""Export auditable JSON and tidy CSV portfolio metrics."""

import csv
import json
from pathlib import Path

from .data import sha256, write_json

STAGES = (
    "training", "calibration", "evaluation", "benchmark",
    "rtl_verification", "synthesis", "demonstrations",
)
REFERENCE_FILES = (
    "policy.pt", "int8.npz", "data/manifest.json", "episodes.json",
    "rom/weights.hex", "rom/biases.hex", "rom/policy_shifts.svh",
    "media/architecture.png", "media/training.png",
    "rtl_synth/timing.json", "rtl_verify/simulation.log",
)


def export(run: Path) -> None:
    stages = {name: json.loads((run / f"{name}.json").read_text()) for name in STAGES}
    evaluation = stages["evaluation"]
    benchmark = stages["benchmark"]
    rtl = stages["rtl_verification"]
    synth = stages["synthesis"]
    demos = stages["demonstrations"]
    known = {
        "checkpoint_sha256": sha256(run / "policy.pt"),
        "int8_sha256": sha256(run / "int8.npz"),
        "test_split_sha256": sha256(run / "data" / "test.npz"),
        "dataset_sha256": sha256(run / "data" / "manifest.json"),
        "calibration_sha256": sha256(run / "data" / "calibration.npz"),
    }
    for name, stage in stages.items():
        for key, digest in known.items():
            if key in stage and stage[key] != digest:
                raise ValueError(f"stale {name}.json: {key}")
    if known["checkpoint_sha256"] != stages["calibration"]["model_sha256"]:
        raise ValueError("calibration references a different checkpoint")
    if not rtl["verified_core"] == synth["verified_core"] == demos["replayed_core"]:
        raise ValueError("verification, synthesis, and demonstrations use different RTL or ROM")
    for name, case in demos["cases"].items():
        if case["sha256"] != sha256(run / "media" / name):
            raise ValueError(f"demonstration checksum mismatch: {name}")

    output = run / "portfolio"
    output.mkdir(parents=True, exist_ok=True)
    paths = [*REFERENCE_FILES, *[f"{name}.json" for name in STAGES],
             *[f"media/{name}" for name in demos["cases"]]]
    artifacts = {
        name: {"sha256": sha256(run / name), "bytes": (run / name).stat().st_size}
        for name in sorted(paths)
    }
    write_json(output / "portfolio.json", {
        "schema_version": 1, "project": "Hardware-Accelerated Robotic Policy Inference",
        "task": "color-conditioned planar pick and place",
        "model_dimensions": [16, 32, 32, 3],
        "scope": {
            "simulator": "seeded kinematic tabletop with a synthetic RGB camera",
            "host": "measured on the local CPU and CUDA GPU where available",
            "rtl": "behavioral SystemVerilog simulation",
            "hardware": "out-of-context ECP5 placement and routing estimate",
            "physical_robot_measurements": False, "physical_fpga_measurements": False,
        },
        "dataset": json.loads((run / "data" / "manifest.json").read_text()),
        "results": stages, "artifacts_relative_to_run_root": artifacts,
    })

    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["evidence", "metric", "variant", "statistic", "value", "unit"])
        for name, rate in evaluation["success_rate"].items():
            writer.writerow(["simulation", "held_out_task_success", name, "rate", rate, "fraction"])
        writer.writerow(["simulation", "fp32_minus_int8_success", "paired", "difference",
                         evaluation["degradation_percentage_points_fp32_minus_int8"],
                         "percentage_points"])
        for action, mae in zip(evaluation["action_order"], evaluation["fp32_int8_mae"]):
            writer.writerow(["simulation", "fp32_int8_action_error", action, "mean_absolute",
                             mae, "normalized_action_units"])
        writer.writerow(["model", "parameters", "mlp", "count",
                         evaluation["model"]["parameter_count"], "parameters"])
        for name in ("fp32_parameter_bytes", "int8_parameter_bytes", "runtime_int8_metadata_bytes"):
            writer.writerow(["model", name, "mlp", "size", evaluation["model"][name], "bytes"])
        for name, timing in benchmark["timings"].items():
            for stat in ("median", "p95", "min"):
                writer.writerow(["host_measurement", "batch_one_latency", name, stat,
                                 timing[f"{stat}_us"], "us"])
        writer.writerow(["rtl_simulation", "accept_to_valid", "int8", "count",
                         rtl["cycles_accept_to_valid"], "cycles"])
        writer.writerow(["rtl_simulation", "differential_mismatches", "int8", "count",
                         rtl["bit_mismatches"], "bytes"])
        writer.writerow(["hardware_estimate", "routed_fmax", synth["device"], "estimate",
                         synth["estimated_fmax_mhz"], "MHz"])
        writer.writerow(["hardware_estimate", "core_latency_at_estimated_fmax", synth["device"],
                         "estimate", synth["estimated_core_latency_at_fmax_us"], "us"])
        for cell, count in synth["routed_utilization"].items():
            if count["used"]:
                writer.writerow(["hardware_estimate", "routed_utilization", cell, "used",
                                 count["used"], "cells"])
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "object", "target", "policy", "success", "steps", "reason"])
        for episode in json.loads((run / "episodes.json").read_text()):
            for variant in ("expert", "fp32", "int8"):
                outcome = episode[variant]
                writer.writerow([episode["seed"], episode["object"], episode["target"], variant,
                                 int(outcome["success"]), outcome["steps"], outcome["reason"]])
    print(f"portfolio exports written to {output}")
