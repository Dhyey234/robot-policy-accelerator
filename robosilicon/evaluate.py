"""Paired held-out accuracy and closed-loop simulator policy evaluation."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .data import episode_seeds, load_split, sha256, write_json
from .fixed import FixedPolicy
from .model import load_policy
from .sim import Tabletop, preprocess


def rollout(policy, seed: int, capture=None) -> Tabletop:
    env = Tabletop(seed)
    while not env.done:
        obs = env.observe()
        action = policy(preprocess(obs))
        if capture is not None:
            capture(env, obs, action)
        env.step(action)
    if capture is not None:
        capture(env, env.observe(), None)
    return env


@torch.inference_mode()
def evaluate(run: Path) -> None:
    model = load_policy(run / "policy.pt")
    fixed = FixedPolicy.load(run / "int8.npz")
    x, y = load_split(run / "data", "test")
    fp = model(torch.from_numpy(x)).numpy()
    q = fixed(x)
    float_error = fp - y
    integer_error = q - y
    quant_error = q - fp
    episodes = []
    reasons = {name: Counter() for name in ("fp32", "int8", "expert")}
    for seed in episode_seeds("test"):
        reference = Tabletop(seed)
        while not reference.done:
            reference.step(reference.expert())
        expert = reference
        fp_env = rollout(lambda a: model(torch.from_numpy(a)).numpy(), seed)
        q_env = rollout(fixed, seed)
        row = {"seed": seed, "object": expert.task[0], "target": expert.task[1]}
        for name, env in (("expert", expert), ("fp32", fp_env), ("int8", q_env)):
            reasons[name][env.reason] += 1
            row[name] = {"success": env.success, "steps": env.steps, "reason": env.reason}
        episodes.append(row)
    rates = {name: reasons[name]["placed"] / len(episodes) for name in reasons}
    weight_bytes = sum(layer.weights.nbytes for layer in fixed.layers)
    bias_bytes = sum(layer.biases.nbytes for layer in fixed.layers)
    param_count = sum(param.numel() for param in model.parameters())
    result = {
        "evidence": "closed_loop_kinematic_simulation",
        "checkpoint_sha256": sha256(run / "policy.pt"),
        "int8_sha256": sha256(run / "int8.npz"),
        "test_split_sha256": sha256(run / "data" / "test.npz"),
        "episodes": len(episodes), "success_rate": rates,
        "degradation_percentage_points_fp32_minus_int8": 100 * (rates["fp32"] - rates["int8"]),
        "paired_outcomes": {
            f"fp32_{fp_success}_int8_{q_success}": sum(
                row["fp32"]["success"] == fp_success and row["int8"]["success"] == q_success
                for row in episodes
            )
            for fp_success in (True, False) for q_success in (True, False)
        },
        "success_by_task": {
            f"{obj}-{target}": {
                "episodes": len(task_rows),
                "fp32_successes": sum(row["fp32"]["success"] for row in task_rows),
                "int8_successes": sum(row["int8"]["success"] for row in task_rows),
            }
            for obj in range(2) for target in range(2)
            if (task_rows := [row for row in episodes if (row["object"], row["target"]) == (obj, target)])
        },
        "terminal_reasons": {name: dict(counts) for name, counts in reasons.items()},
        "matched_action_samples": len(x),
        "action_order": ["dx", "dy", "gripper_score"],
        "fp32_expert_rmse": np.sqrt((float_error**2).mean(axis=0)).tolist(),
        "int8_expert_rmse": np.sqrt((integer_error**2).mean(axis=0)).tolist(),
        "fp32_int8_mae": np.abs(quant_error).mean(axis=0).tolist(),
        "fp32_int8_max_abs": np.abs(quant_error).max(axis=0).tolist(),
        "gripper_sign_agreement": float(np.mean((fp[:, 2] >= 0) == (q[:, 2] >= 0))),
        "model": {
            "parameter_count": param_count, "int8_weights_bytes": weight_bytes,
            "int32_biases_bytes": bias_bytes, "fp32_parameter_bytes": 4 * param_count,
            "int8_parameter_bytes": weight_bytes + bias_bytes,
            "runtime_int8_metadata_bytes": 2 * 4 + len(fixed.layers),
            "fp32_checkpoint_file_bytes": (run / "policy.pt").stat().st_size,
            "int8_archive_file_bytes": (run / "int8.npz").stat().st_size,
        },
    }
    write_json(run / "episodes.json", episodes)
    write_json(run / "evaluation.json", result)
    print(f"test successes: {rates}; gripper sign agreement {result['gripper_sign_agreement']:.3%}")
