"""Generate training figures and matched closed-loop animated recordings."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .data import episode_seeds, sha256, write_json
from .evaluate import rollout
from .fixed import FixedPolicy
from .hardware import core_fingerprints, rtl_driver
from .model import load_policy
from .sim import Tabletop

INK = "#eaf1ff"
SUBTLE = "#a8bad5"
CARD = "#18263a"
BG = "#101a2c"
TEAL = "#69e6a6"
STREAMS = (("fp32", "FP32 SOFTWARE"), ("int8", "INT8 SOFTWARE"), ("rtl", "INT8 RTL SIMULATION"))
OBJECT_NAMES = ("red", "blue")
TARGET_NAMES = ("amber", "mint")


def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def snapshots(policy, seed):
    trace = []

    def capture(env, obs, action):
        trace.append((obs, env.steps, env.reason, action))

    env = rollout(policy, seed, capture)
    return env, trace


def screen_position(robot, left, top, size) -> tuple[int, int]:
    return tuple(round(start + (float(value) + 1) * size / 2)
                 for start, value in zip((left, top), robot))


def animation_frame(task, seed, traces, step):
    canvas = Image.new("RGB", (1024, 438), BG)
    draw = ImageDraw.Draw(canvas)
    object_index, target_index = task
    draw.text((26, 17), "Robotic policy inference", font=font(25, True), fill=INK)
    draw.text((26, 53),
              f"Move the {OBJECT_NAMES[object_index]} puck to the {TARGET_NAMES[target_index]} ring",
              font=font(14), fill=SUBTLE)
    draw.text((998, 26), f"HELD-OUT SEED {seed}", anchor="ra", font=font(13, True), fill=SUBTLE)
    draw.text((998, 52), "KINEMATIC TABLETOP SIMULATION", anchor="ra", font=font(12), fill=SUBTLE)
    for panel, (name, label) in enumerate(STREAMS):
        left = 25 + 328 * panel
        draw.rounded_rectangle((left, 84, left + 318, 417), 13, fill=CARD)
        draw.text((left + 16, 96), label, font=font(13, True), fill=INK)
        frames = traces[name]
        frame = min(step, len(frames) - 1)
        obs, decision, reason, action = frames[frame]
        size = 263
        px, py = left + 27, 121
        rgb = Image.fromarray(obs.image).resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(rgb, (px, py))
        trail = [screen_position(x[0].robot, px, py, size) for x in frames[:frame + 1]]
        if len(trail) > 1:
            draw.line(trail, fill="#8295b2", width=2)
        x, y = trail[-1]
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=INK, width=2)
        draw.line((x - 4, y, x + 4, y), fill=INK, width=1)
        draw.line((x, y - 4, x, y + 4), fill=INK, width=1)
        status = reason.upper() if action is None else ("HOLDING" if obs.holding else "APPROACHING")
        draw.text((left + 16, 395), f"STEP {decision:02d}", font=font(12), fill=SUBTLE)
        draw.text((left + 302, 395), status, anchor="ra", font=font(12, True),
                  fill=TEAL if reason == "placed" else INK)
    return canvas


def training_curve(run: Path, output: Path):
    record = json.loads((run / "training.json").read_text())
    history = record["loss"]
    epoch = [row["epoch"] for row in history]
    best = record["best_epoch"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    ax.plot(epoch, [row["train_loss"] for row in history], color="#1459a6", label="Training")
    ax.plot(epoch, [row["validation_loss"] for row in history], color="#aa521d", label="Validation")
    ax.axvline(best, color="#687382", linestyle="--", linewidth=1, label=f"Selected epoch {best}")
    ax.set(yscale="log", xlabel="Epoch", ylabel="Weighted imitation loss (log scale)",
           title="Robotic policy training")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", which="major", alpha=0.22)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def architecture_figure(output: Path):
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11, 4.1), layout="constrained", facecolor=BG)
    ax.set(xlim=(0, 11), ylim=(0, 4.1))
    ax.axis("off")

    def block(x, y, w, h, title, detail, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.09",
                                    facecolor=CARD, edgecolor=color, linewidth=1.3))
        ax.text(x + w / 2, y + h * .64, title, ha="center", va="center",
                color=INK, fontsize=11, weight="bold")
        ax.text(x + w / 2, y + h * .28, detail, ha="center", va="center",
                color=SUBTLE, fontsize=9)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=SUBTLE, lw=1.25))

    ax.text(.28, 3.73, "Closed-loop robotic policy inference", color=INK, fontsize=18, weight="bold")
    ax.text(.3, 3.3, "Host vision and simulation surround a replaceable learned policy.",
            color=SUBTLE, fontsize=11)
    block(.3, 1.76, 2.04, 1.1, "Tabletop", "RGB • robot XY • task", "#67abfe")
    block(2.79, 1.76, 2.1, 1.1, "Host front end", "Centroids → 16 features", "#67abfe")
    block(5.35, 1.76, 2.35, 1.1, "Learned MLP", "16 → 32 → 32 → 3", TEAL)
    block(8.16, 1.76, 2.52, 1.1, "Host action", "XY motion • gripper", "#67abfe")
    for a, b in ((2.37, 2.76), (4.92, 5.32), (7.73, 8.13)):
        arrow((a, 2.3), (b, 2.3))
    ax.plot([9.42, 9.42, 1.32], [1.71, 1.36, 1.36], color=SUBTLE, lw=1.25)
    arrow((1.32, 1.36), (1.32, 1.72))
    ax.text(.3, .67, "Software", color="#67abfe", weight="bold", fontsize=11)
    ax.text(.3, .32, "FP32 PyTorch  •  INT8 NumPy/Triton", color=SUBTLE, fontsize=10)
    ax.text(5.35, .67, "SystemVerilog core", color=TEAL, weight="bold", fontsize=11)
    ax.text(5.35, .32, "Packed on-chip ROM  •  four MACs  •  local activations", color=SUBTLE, fontsize=10)
    fig.savefig(output, dpi=155, facecolor=BG)
    plt.close(fig)


@torch.inference_mode()
def demonstrate(run: Path) -> None:
    output = run / "media"
    output.mkdir(parents=True, exist_ok=True)
    model = load_policy(run / "policy.pt")
    fixed = FixedPolicy.load(run / "int8.npz")
    selected = {}
    for seed in episode_seeds("test"):
        selected.setdefault(Tabletop(seed).task, seed)
        if len(selected) == 4:
            break
    cases = {}
    with rtl_driver(run, fixed) as rtl:
        for task, seed in sorted(selected.items()):
            traces = {}
            outcomes = {}
            for name, policy in (
                ("fp32", lambda x: model(torch.from_numpy(x)).numpy()), ("int8", fixed), ("rtl", rtl)
            ):
                env, trace = snapshots(policy, seed)
                traces[name] = trace
                outcomes[name] = {"success": env.success, "steps": env.steps, "reason": env.reason}
            count = max(len(trace) for trace in traces.values())
            frames = [animation_frame(task, seed, traces, i) for i in range(count)]
            name = f"demo_{task[0]}-{task[1]}.gif"
            frames[0].save(output / name, save_all=True, append_images=frames[1:],
                           duration=[230] * (len(frames) - 1) + [1600], loop=0, optimize=True)
            cases[name] = {"seed": seed, "task": task, "frames": count, "outputs": outcomes,
                           "rtl_outputs_checked_against_reference": outcomes["rtl"]["steps"],
                           "sha256": sha256(output / name)}
            print(f"{name}: seed {seed}: {outcomes}", flush=True)
    training_curve(run, output / "training.png")
    architecture_figure(output / "architecture.png")
    write_json(run / "demonstrations.json", {
        "evidence": "closed_loop_simulation_with_rtl_cosimulation",
        "checkpoint_sha256": sha256(run / "policy.pt"), "int8_sha256": sha256(run / "int8.npz"),
        "replayed_core": core_fingerprints(run / "rtl_demo"), "cases": cases,
    })
