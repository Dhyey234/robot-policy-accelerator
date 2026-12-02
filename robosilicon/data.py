"""Reproducible seed-disjoint demonstrations and noisy recovery examples."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .sim import Tabletop, preprocess

SPLITS = {
    "train": (1000, 2200),
    "validation": (10000, 250),
    "calibration": (20000, 160),
    "test": (30000, 300),
}


def episode_seeds(split: str, count: int | None = None) -> range:
    start, default_count = SPLITS[split]
    count = default_count if count is None else count
    if not 1 <= count <= 9000:
        raise ValueError("episode count must be in [1, 9000] to keep splits disjoint")
    return range(start, start + count)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def generate(directory: Path, train_episodes: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for split in SPLITS:
        seeds = episode_seeds(split, train_episodes if split == "train" else None)
        inputs, actions, episode_ids, images, image_indices = [], [], [], [], []
        camera_seeds = set(np.linspace(seeds.start, seeds.stop - 1, min(128, len(seeds)), dtype=int))
        if split != "test":
            camera_seeds.clear()
        for seed in seeds:
            env = Tabletop(seed)
            noise = np.random.default_rng(seed + 100_000)
            cameras = []
            while not env.done:
                obs = env.observe()
                label = env.expert()
                inputs.append(preprocess(obs))
                actions.append(label)
                episode_ids.append(seed)
                # Retain one raw camera observation for each selected test
                # episode to span initial layouts and contact phases.
                if seed in camera_seeds:
                    cameras.append((len(inputs) - 1, obs.image))
                action = label.copy()
                if split == "train":
                    action[:2] += noise.normal(0, 0.037, size=2)
                env.step(action)
            if cameras:
                index, image = cameras[seed % len(cameras)]
                image_indices.append(index)
                images.append(image)
            if not env.success:
                raise RuntimeError(f"demonstrator failed on seed {seed}: {env.reason}")
        path = directory / f"{split}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream, x=np.asarray(inputs), y=np.asarray(actions),
                episode=np.asarray(episode_ids, dtype=np.int32),
                images=np.asarray(images), image_indices=np.asarray(image_indices, dtype=np.int32),
            )
        temporary.replace(path)
        manifest[split] = {
            "episode_start": seeds.start, "episode_end_inclusive": seeds.stop - 1,
            "samples": len(inputs), "sha256": sha256(path),
        }
        print(f"{split}: {len(seeds)} episodes, {len(inputs)} decisions", flush=True)
    write_json(directory / "manifest.json", manifest)


def load_split(directory: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(directory / f"{split}.npz", allow_pickle=False) as data:
        return data["x"], data["y"]
