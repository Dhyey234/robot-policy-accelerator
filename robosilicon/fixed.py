"""Portable exact INT8 reference, calibration and synthesizable ROM export."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import write_json

LANES = 4
QMAX = 127


def quantize(values: np.ndarray, scale: float) -> np.ndarray:
    scaled = values.astype(np.float64) / scale
    return np.clip(np.copysign(np.floor(np.abs(scaled) + 0.5), scaled), -QMAX, QMAX).astype(
        np.int8
    )


def requantize(accumulators: np.ndarray, shift: int, relu: bool) -> np.ndarray:
    magnitude = np.abs(accumulators.astype(np.int64))
    rounded = (magnitude + (1 << (shift - 1))) >> shift
    signed = np.where(accumulators < 0, -rounded, rounded)
    return np.clip(signed, 0 if relu else -QMAX, QMAX).astype(np.int8)


@dataclass
class Layer:
    weights: np.ndarray
    biases: np.ndarray
    shift: int
    weight_scale: float

    def __post_init__(self):
        if not 1 <= self.shift <= 24:
            raise ValueError("requantization shift must be in [1, 24]")
        bound = np.abs(self.biases.astype(np.int64)) + 128 * np.abs(
            self.weights.astype(np.int64)
        ).sum(axis=1)
        # Bound all signed partial sums and the rounded magnitude offset,
        # including adversarial inputs of -128 from the hardware interface.
        if np.any(bound + (1 << (self.shift - 1)) > np.iinfo(np.int32).max):
            raise ValueError("layer may overflow int32")


    def forward(self, activation: np.ndarray, relu: bool) -> np.ndarray:
        accumulators = activation.astype(np.int32) @ self.weights.astype(np.int32).T
        return requantize(accumulators + self.biases, self.shift, relu)


@dataclass
class FixedPolicy:
    scales: tuple[float, ...]
    layers: tuple[Layer, ...]

    def encode(self, x: np.ndarray) -> np.ndarray:
        return quantize(x, self.scales[0])

    def forward(self, encoded: np.ndarray) -> np.ndarray:
        activation = np.asarray(encoded, dtype=np.int8)
        for index, layer in enumerate(self.layers):
            activation = layer.forward(activation, relu=index < len(self.layers) - 1)
        return activation

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        return encoded.astype(np.float32) * np.float32(self.scales[-1])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.decode(self.forward(self.encode(x)))

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as arrays:
            scales = tuple(map(float, arrays["scales"]))
            layers = tuple(
                Layer(arrays[f"w{i}"], arrays[f"b{i}"], int(shift), float(weight_scale))
                for i, (shift, weight_scale) in enumerate(zip(arrays["shifts"], arrays["w_scales"]))
            )
        return cls(scales, layers)

    def save(self, path: Path) -> None:
        arrays = {}
        for index, layer in enumerate(self.layers):
            arrays[f"w{index}"] = layer.weights
            arrays[f"b{index}"] = layer.biases
        np.savez(
            path, scales=self.scales, w_scales=[layer.weight_scale for layer in self.layers],
            shifts=[layer.shift for layer in self.layers], **arrays,
        )


def calibrate(run: Path) -> None:
    import torch

    from .data import load_split, sha256
    from .model import load_policy

    inputs, _ = load_split(run / "data", "calibration")
    model = load_policy(run / "policy.pt")
    layers = []
    # Estimate observed activation ranges on the dedicated calibration set.
    activation = torch.from_numpy(inputs)
    maxima = [max(float(activation.abs().max()), 1e-8)]
    with torch.inference_mode():
        for index, module in enumerate(model.layers):
            activation = module(activation)
            if index < len(model.layers) - 1:
                activation = activation.relu()
            maxima.append(max(float(activation.abs().max()), 1e-8))
    scales = tuple(maximum / QMAX for maximum in maxima)
    for index, module in enumerate(model.layers):
        w = module.weight.detach().numpy()
        b = module.bias.detach().numpy()
        in_scale, out_scale = scales[index:index + 2]
        min_w_scale = max(float(np.abs(w).max()), 1e-8) / QMAX
        shift = min(24, int(np.floor(np.log2(out_scale / (in_scale * min_w_scale)))))
        weight_scale = out_scale / (in_scale * 2**shift)
        bias_scale = in_scale * weight_scale
        bq = np.copysign(np.floor(np.abs(b.astype(np.float64) / bias_scale) + 0.5), b)
        if np.any(np.abs(bq) > np.iinfo(np.int32).max):
            raise ValueError("bias does not fit int32")
        layers.append(Layer(quantize(w, weight_scale), bq.astype(np.int32), shift, weight_scale))
    fixed = FixedPolicy(scales, tuple(layers))
    fixed.save(run / "int8.npz")
    export_rom(fixed, run / "rom")
    write_json(run / "calibration.json", {
        "samples": len(inputs), "model_sha256": sha256(run / "policy.pt"),
        "calibration_sha256": sha256(run / "data" / "calibration.npz"),
        "observed_abs_maxima": maxima, "activation_scales": scales,
        "weight_scales": [layer.weight_scale for layer in layers],
        "right_shifts": [layer.shift for layer in layers],
    })
    print(f"calibrated {len(inputs)} decisions with shifts {[layer.shift for layer in layers]}")


def pack(values: np.ndarray, bits: int) -> str:
    """Little-lane-first two's-complement word, printed MSB-first as hex."""
    word = sum((int(value) & ((1 << bits) - 1)) << (bits * i)
               for i, value in enumerate(values))
    return f"{word:0{len(values) * bits // 4}x}"


def export_rom(policy: FixedPolicy, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    weight_words, bias_words = [], []
    for layer in policy.layers:
        out_width, in_width = layer.weights.shape
        padding = (-out_width) % LANES
        weights = np.pad(layer.weights, ((0, padding), (0, 0)))
        biases = np.pad(layer.biases, (0, padding))
        for start in range(0, out_width, LANES):
            bias_words.append(pack(biases[start:start + LANES], 32))
            for index in range(in_width):
                weight_words.append(pack(weights[start:start + LANES, index], 8))
    (directory / "weights.hex").write_text("\n".join(weight_words) + "\n")
    (directory / "biases.hex").write_text("\n".join(bias_words) + "\n")
    (directory / "policy_shifts.svh").write_text("".join(
        f"`define POLICY_SHIFT_{i} {layer.shift}\n" for i, layer in enumerate(policy.layers)
    ))
