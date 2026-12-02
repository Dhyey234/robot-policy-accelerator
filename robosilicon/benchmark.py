"""Measured batch-one latency on shared held-out observations."""

import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import sha256, write_json
from .fixed import FixedPolicy
from .model import load_policy
from .sim import Observation, preprocess

WARMUP = 100


def summarize(micros):
    return {
        "samples": len(micros), "median_us": float(np.median(micros)),
        "p95_us": float(np.percentile(micros, 95)), "min_us": float(min(micros)),
    }


def wall(samples, iterations, fn):
    for n in range(WARMUP):
        fn(samples[n % len(samples)])
    micros = []
    for n in range(iterations):
        sample = samples[n % len(samples)]
        begin = time.perf_counter_ns()
        fn(sample)
        micros.append((time.perf_counter_ns() - begin) / 1000)
    return summarize(micros)


def cuda_events(fn, samples, iterations):
    # Events are allocated outside the interval and bracket only stream work
    # between the records. At batch one the stream can idle between launches.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    micros = []
    for n in range(iterations):
        sample = samples[n % len(samples)]
        start.record()
        fn(sample)
        end.record()
        end.synchronize()
        micros.append(start.elapsed_time(end) * 1000)
    return summarize(micros)


def cpu_model():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


@torch.inference_mode()
def benchmark(run: Path, iterations: int, cpu_only: bool) -> None:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    # Use full FP32 multiplication on CUDA.
    torch.set_float32_matmul_precision("highest")
    with np.load(run / "data" / "test.npz", allow_pickle=False) as data:
        images = data["images"]
        features = data["x"][data["image_indices"]]
    observations = [
        Observation(image, x[8:10], bool(x[10]), (int(x[12]), int(x[14])))
        for image, x in zip(images, features, strict=True)
    ]
    np.testing.assert_array_equal(np.stack([preprocess(obs) for obs in observations]), features)
    features = list(features)
    cpu_model_fp = load_policy(run / "policy.pt")
    fixed = FixedPolicy.load(run / "int8.npz")
    float_tensors = [torch.from_numpy(x) for x in features]
    int_arrays = [fixed.encode(x) for x in features]
    quantized = [fixed.forward(x) for x in int_arrays]

    def measure(samples, fn):
        return wall(samples, iterations, fn)

    timings = {
        "rgb_to_features": measure(observations, preprocess),
        "int8_host_input_encode": measure(features, fixed.encode),
        "int8_host_output_decode": measure(quantized, fixed.decode),
        "cpu_fp32_resident_input_to_output": measure(float_tensors, cpu_model_fp),
        "cpu_int8_resident_input_to_output": measure(int_arrays, fixed.forward),
        "cpu_fp32_observation_to_action": measure(
            observations, lambda obs: cpu_model_fp(torch.from_numpy(preprocess(obs))).numpy()
        ),
        "cpu_int8_observation_to_action": measure(observations, lambda obs: fixed(preprocess(obs))),
    }
    gpu = {"status": "skipped_by_request" if cpu_only else "unavailable"}
    if not cpu_only and torch.cuda.is_available():
        from .cuda_int8 import CudaFixedPolicy

        torch.cuda.set_per_process_memory_fraction(0.60)
        torch.cuda.reset_peak_memory_stats()
        cuda_model_fp = load_policy(run / "policy.pt", "cuda")
        cuda_model_int = CudaFixedPolicy(fixed)
        int_tensors = [torch.from_numpy(x) for x in int_arrays]
        for name, cpu_input, model, encode, decode in (
            ("fp32", float_tensors, cuda_model_fp, torch.from_numpy, lambda x: x.numpy()),
            ("int8", int_tensors, cuda_model_int,
             lambda x: torch.from_numpy(fixed.encode(x)), lambda x: fixed.decode(x.numpy())),
        ):
            resident = [tensor.to("cuda") for tensor in cpu_input]
            for i, tensor in enumerate(resident):
                output = model(tensor).cpu().numpy()
                if name == "fp32":
                    np.testing.assert_allclose(output, cpu_model_fp(cpu_input[i]).numpy(), atol=2e-6)
                else:
                    np.testing.assert_array_equal(output, quantized[i])

            def resident_sync(x):
                model(x)
                torch.cuda.synchronize()

            def to_device(x):
                x.to("cuda")
                torch.cuda.synchronize()

            output_view = model(resident[0])
            host_outputs = [output_view.clone()]
            torch.cuda.synchronize()
            timings[f"cuda_{name}_resident_input_to_output"] = measure(resident, resident_sync)
            timings[f"cuda_{name}_resident_stream_events"] = cuda_events(model, resident, iterations)
            timings[f"cuda_{name}_host_to_device"] = measure(cpu_input, to_device)
            timings[f"cuda_{name}_device_to_host"] = measure(host_outputs, lambda x: x.cpu())
            timings[f"cuda_{name}_cpu_tensor_roundtrip"] = measure(
                cpu_input, lambda x: model(x.to("cuda")).cpu()
            )
            timings[f"cuda_{name}_observation_to_action"] = measure(
                observations, lambda obs: decode(model(encode(preprocess(obs)).to("cuda")).cpu())
            )

        gpu = {
            "status": "measured", "name": torch.cuda.get_device_name(),
            "bytes_total": torch.cuda.get_device_properties(0).total_memory,
            "torch_cuda_version": torch.version.cuda,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "fixture_outputs_checked_per_precision": len(observations),
        }
    result = {
        "evidence": "measured_on_local_host",
        "checkpoint_sha256": sha256(run / "policy.pt"),
        "int8_sha256": sha256(run / "int8.npz"),
        "test_split_sha256": sha256(run / "data" / "test.npz"),
        "cpu": cpu_model(), "gpu": gpu, "platform": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "cpu_threads_max": 2, "batch": 1, "warmup_per_wall_stage": WARMUP,
        "shared_held_out_observations": len(observations),
        "notes": {
            "resident_input_to_output": "Pre-encoded input and weights are resident. CUDA wall time includes submission and device sync.",
            "cuda_stream_events": "Elapsed default-stream event time, including any gaps between submissions. No host/device copies.",
            "transfers": "Pageable one-way tensor copy, including allocation and synchronization. Size is 16 FP32 or INT8 input elements and 3 output elements.",
            "observation_to_action": "Existing camera pixels through CPU preprocessing, host encoding, device copies where relevant, and host action. Excludes simulator rendering and stepping.",
            "cpu_int8": "NumPy exact reference with integer casts, int32 matmul, and requantization.",
            "cuda_int8": "Three Triton kernels, int8 operands converted to int32 for exact multiply and reduction. No tensor cores.",
        },
        "timings": timings,
    }
    write_json(run / "benchmark.json", result)
    for name, row in timings.items():
        print(f"{name:44s} {row['median_us']:8.2f} us median  {row['p95_us']:8.2f} us p95")
