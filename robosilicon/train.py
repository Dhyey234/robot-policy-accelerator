"""Seeded imitation learning with atomic, resumable epoch checkpoints."""

import os
import time
from pathlib import Path

import torch

from .data import load_split, sha256, write_json
from .model import Policy

SEED = 471
BATCH = 256


def save_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def imitation_loss(prediction, expert):
    position_error = (prediction[:, :2] - expert[:, :2]).square().mean()
    gripper_error = (prediction[:, 2] - expert[:, 2]).square()
    near_contact = expert[:, 2].abs() < 0.45
    return position_error + (gripper_error * (1 + 2 * near_contact)).mean()


def train(directory: Path, epochs: int, requested_device: str, resume: bool) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if requested_device == "auto" else requested_device
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.60)
        torch.cuda.reset_peak_memory_stats()
    data_dir = directory / "data"
    fingerprint = sha256(data_dir / "manifest.json")
    train_x, train_y = (torch.from_numpy(a).to(device) for a in load_split(data_dir, "train"))
    val_x, val_y = (torch.from_numpy(a).to(device) for a in load_split(data_dir, "validation"))
    policy = Policy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.002, weight_decay=1e-5)
    latest_path = directory / "latest.pt"
    if latest_path.exists() and not resume:
        raise FileExistsError(f"{latest_path} exists. Use --resume or a fresh run directory.")
    history = []
    best_loss = float("inf")
    best_model = None
    best_epoch = 0
    start_epoch = 1
    if resume:
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        if state["dataset_sha256"] != fingerprint or state["device"] != device:
            raise ValueError("resume requires the original dataset and device type")
        policy.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_loss = state["best_loss"]
        best_epoch = state["best_epoch"]
        best_model = state["best_model"]
        start_epoch = state["epoch"] + 1
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        policy.train()
        # Derive permutation from the epoch so resuming does not change batches.
        generator = torch.Generator().manual_seed(SEED + epoch)
        order = torch.randperm(len(train_x), generator=generator).to(device)
        # Epoch-indexed schedule also permits extending a completed run.
        for group in optimizer.param_groups:
            group["lr"] = 0.002 / (1 + (epoch - 1) / 26)
        batch_losses = []
        batch_sizes = []
        for indices in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = imitation_loss(policy(train_x[indices]), train_y[indices])
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.detach())
            batch_sizes.append(len(indices))
        train_loss = float(
            torch.stack(batch_losses).dot(torch.tensor(batch_sizes, device=device).float())
            / len(train_x)
        )
        policy.eval()
        with torch.inference_mode():
            val_loss = float(imitation_loss(policy(val_x), val_y))
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_model = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        save_checkpoint(latest_path, {
            "epoch": epoch, "model": policy.state_dict(), "optimizer": optimizer.state_dict(),
            "history": history, "best_loss": best_loss, "best_epoch": best_epoch,
            "best_model": best_model, "dataset_sha256": fingerprint, "device": device,
        })
        if epoch == 1 or epoch % 10 == 0:
            print(f"{device} epoch {epoch:3d}  train {train_loss:.6f}  val {val_loss:.6f}", flush=True)
    save_checkpoint(directory / "policy.pt", {
        "model": best_model, "epoch": best_epoch, "dataset_sha256": fingerprint,
    })
    write_json(directory / "training.json", {
        "device": device, "torch_version": str(torch.__version__), "seed": SEED, "batch": BATCH,
        "dataset_sha256": fingerprint, "best_epoch": best_epoch,
        "current_invocation_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
        "loss": history,
    })
