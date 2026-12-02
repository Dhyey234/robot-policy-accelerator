"""Batch-one CUDA implementation with the exact integer reference contract."""

import os

os.environ.setdefault("TRITON_MAX_WORKERS", "1")

import torch
import triton
import triton.language as tl


@triton.jit
def _dense(x, w, b, y, width: tl.constexpr, shift: tl.constexpr, relu: tl.constexpr):
    # Each program computes one output neuron. Products and reductions
    # explicitly use int32 arithmetic and require no padding across a batch.
    row = tl.program_id(0)
    k = tl.arange(0, width)
    a = tl.load(x + k).to(tl.int32)
    weight = tl.load(w + row * width + k).to(tl.int32)
    acc = tl.sum(a * weight, 0) + tl.load(b + row)
    magnitude = (tl.abs(acc) + (1 << (shift - 1))) >> shift
    signed = tl.where(acc < 0, -magnitude, magnitude)
    tl.store(y + row, tl.minimum(tl.maximum(signed, 0 if relu else -127), 127).to(tl.int8))


class CudaFixedPolicy:
    def __init__(self, fixed):
        self.layers = []
        for index, layer in enumerate(fixed.layers):
            outputs, inputs = layer.weights.shape
            weights = torch.from_numpy(layer.weights).cuda()
            biases = torch.from_numpy(layer.biases).cuda()
            result = torch.empty(outputs, dtype=torch.int8, device="cuda")
            self.layers.append(
                (weights, biases, result, inputs, layer.shift, index < len(fixed.layers) - 1)
            )

    def __call__(self, activation):
        for weights, biases, result, width, shift, relu in self.layers:
            _dense[(len(result),)](activation, weights, biases, result, width, shift, relu, num_warps=1)
            activation = result
        # Buffers belong to this instance and are reused on the current stream.
        return activation
