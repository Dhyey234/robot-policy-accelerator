"""Model-backed RTL verification and reproducible ECP5 estimation flow."""

import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

import numpy as np

from .data import load_split, sha256, write_json
from .fixed import FixedPolicy, pack

RTL = Path(__file__).resolve().parent.parent / "rtl"
ROM_FILES = ("weights.hex", "biases.hex", "policy_shifts.svh")


def tool(name):
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"{name} is required on PATH for this stage")
    return path


def iverilog_command():
    base = os.environ.get("ROBOSILICON_IVL_BASE")
    return [tool("iverilog"), *(["-B", base] if base else [])]


def vvp_command():
    base = os.environ.get("ROBOSILICON_IVL_BASE")
    return [tool("vvp"), *(["-M", base] if base else [])]


def execute(arguments, work: Path, log_name: str):
    log = work / log_name
    with log.open("w") as stream:
        status = subprocess.run(arguments, cwd=work, stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
        raise RuntimeError(f"{arguments[0]} returned {status.returncode}. See {log}\n{tail}")
    return log.read_text(errors="replace")


def setup(run: Path, stage: str) -> Path:
    work = (run / stage).resolve()
    work.mkdir(parents=True, exist_ok=True)
    for name in ROM_FILES:
        shutil.copyfile(run / "rom" / name, work / name)
    shutil.copyfile(RTL / "policy_accel.sv", work / "policy_accel.sv")
    return work


def core_fingerprints(work: Path):
    return {name: sha256(work / name) for name in (*ROM_FILES, "policy_accel.sv")}


def compile_testbench(work: Path, name: str):
    shutil.copyfile(RTL / f"{name}.sv", work / f"{name}.sv")
    execute(
        [*iverilog_command(), "-g2012", "-s", name, "-o", "core.vvp",
         "policy_accel.sv", f"{name}.sv"],
        work, "compile.log",
    )


def verify(run: Path) -> None:
    work = setup(run, "rtl_verify")
    fixed = FixedPolicy.load(run / "int8.npz")
    x, _ = load_split(run / "data", "test")
    held_out = fixed.encode(x[np.linspace(0, len(x) - 1, 256, dtype=int)])
    rng = np.random.default_rng(67)
    random = rng.integers(-128, 128, (256, 16), dtype=np.int16).astype(np.int8)
    corners = np.array(
        [[0] * 16, [-128] * 16, [127] * 16, [-128, 127] * 8, [127, -128] * 8],
        dtype=np.int8,
    )
    inputs = np.concatenate((held_out, random, corners))
    stages = [inputs]
    for index, layer in enumerate(fixed.layers):
        stages.append(layer.forward(stages[-1], relu=index < len(fixed.layers) - 1))
    with (work / "vectors.hex").open("w") as stream:
        for row in zip(*stages, strict=True):
            stream.write(" ".join(pack(stage, 8) for stage in row) + "\n")
    compile_testbench(work, "tb_policy_accel")
    log = execute([*vvp_command(), "core.vvp"], work, "simulation.log")
    result = re.search(r"PASS vectors=(\d+) cycles=(\d+) stalled_cycles=(\d+) resets=(\d+) rounding_cases=(\d+)",
        log)
    if result is None or int(result[1]) != len(inputs):
        raise RuntimeError(f"verification did not complete: {log}")
    write_json(run / "rtl_verification.json", {
        "evidence": "behavioral_rtl_simulation", "int8_sha256": sha256(run / "int8.npz"),
        "test_fixture_sha256": sha256(work / "vectors.hex"), "verified_core": core_fingerprints(work),
        "held_out_vectors": len(held_out), "random_signed_byte_vectors": len(random),
        "corner_vectors": len(corners), "total_vectors": int(result[1]),
        "hidden_and_output_bytes_checked_per_vector": sum(s.shape[1] for s in stages[1:]),
        "bit_mismatches": 0, "cycles_accept_to_valid": int(result[2]),
        "cycles_between_accepts_no_stalls": int(result[2]) + 2,
        "stalled_output_cycles_exercised": int(result[3]), "reset_scenarios": int(result[4]),
        "directed_rounding_cases": int(result[5]),
        "simulator": execute([*iverilog_command(), "-V"], work, "version.log").splitlines()[0],
    })
    print(result[0], flush=True)


def portable_timing_sources(report):
    """Keep line locations in nextpnr output without publishing the install path."""
    for critical_path in report.get("critical_paths", []):
        for segment in critical_path["path"]:
            sources = segment.get("sources")
            if sources:
                segment["sources"] = [
                    "toolchain/" + source.replace("\\", "/").rsplit("/", 1)[-1]
                    if Path(source).is_absolute() or PureWindowsPath(source).is_absolute()
                    else source
                    for source in sources
                ]
    return report


def synthesize(run: Path, freq: float) -> None:
    if not math.isfinite(freq) or freq <= 0:
        raise ValueError("target frequency must be finite and positive")
    work = setup(run, "rtl_synth")
    verification = json.loads((run / "rtl_verification.json").read_text())
    if core_fingerprints(work) != verification["verified_core"]:
        raise ValueError("current policy ROM or RTL differs from verified core. Run verify first.")
    # The local Ubuntu extraction can expose the distro's chip database by
    # relative path. A regular nextpnr install uses its system path.
    chipdb = os.environ.get("ROBOSILICON_CHIPDB")
    if chipdb and not (work / "chipdb").exists():
        (work / "chipdb").symlink_to(Path(chipdb).resolve(), target_is_directory=True)
    yosys = tool("yosys")
    nextpnr = tool("nextpnr-ecp5")
    execute(
        [yosys, "-Q", "-T", "-p",
         "read_verilog -sv policy_accel.sv; synth_ecp5 -top policy_accel -json policy.json"],
        work, "yosys.log",
    )
    netlist = json.loads((work / "policy.json").read_text())
    synth_cells = Counter(
        cell["type"] for cell in netlist["modules"]["policy_accel"]["cells"].values()
    )
    execute(
        [nextpnr, "--25k", "--package", "CABGA381", "--speed", "6", "--out-of-context",
         "--json", "policy.json", "--write", "routed.json", "--freq", str(freq), "--seed", "1",
         "--threads", "2", "--report", "timing.json", "--timing-allow-fail"],
        work, "nextpnr.log",
    )
    timing_path = work / "timing.json"
    timing = portable_timing_sources(json.loads(timing_path.read_text()))
    write_json(timing_path, timing)
    clocks = timing["fmax"]
    if len(clocks) != 1:
        raise RuntimeError(f"expected exactly one routed clock, found {list(clocks)}")
    achieved = next(iter(clocks.values()))["achieved"]
    cycles = verification["cycles_accept_to_valid"]
    write_json(run / "synthesis.json", {
        "evidence": "post_route_tool_estimate",
        "verified_core": verification["verified_core"],
        "device": "LFE5U-25F CABGA381 speed grade 6",
        "out_of_context": True, "route_seed": 1, "threads_max": 2,
        "yosys": execute([yosys, "-V"], work, "yosys-version.log").strip(),
        "nextpnr": execute([nextpnr, "--version"], work, "nextpnr-version.log").strip(),
        "synthesis_cells_by_type": dict(sorted(synth_cells.items())),
        "routed_utilization": timing["utilization"], "clock_report_mhz": clocks,
        "requested_clock_mhz": freq, "estimated_fmax_mhz": achieved,
        "requested_clock_met": achieved >= freq,
        "cycles_accept_to_valid": cycles, "estimated_core_latency_at_fmax_us": cycles / achieved,
        "estimated_core_latency_at_requested_clock_us_if_met": cycles / freq if achieved >= freq else None,
        "timing_scope": "Routed internal core only. Omits package I/O, clock distribution, host link, encoding, and simulator.",
    })
    print(f"ECP5 routed internal fmax {achieved:.2f} MHz; projected core {cycles / achieved:.3f} us")


@contextmanager
def rtl_driver(run: Path, fixed: FixedPolicy):
    """Send encoded observations to the clocked core and yield host actions."""
    work = setup(run, "rtl_demo")
    compile_testbench(work, "tb_policy_replay")
    with (work / "replay.log").open("w") as errors:
        with subprocess.Popen(
            [*vvp_command(), "core.vvp"], cwd=work, text=True, bufsize=1,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
        ) as process:
            def decide(features):
                encoded = fixed.encode(features)
                process.stdin.write(pack(encoded, 8) + "\n")
                process.stdin.flush()
                response = process.stdout.readline().strip()
                if re.fullmatch(r"[0-9a-fA-F]{6}", response) is None:
                    raise RuntimeError(f"invalid RTL replay output {response!r}; see {errors.name}")
                output = np.frombuffer(int(response, 16).to_bytes(3, "little"), dtype=np.int8)
                np.testing.assert_array_equal(output, fixed.forward(encoded))
                return fixed.decode(output)

            try:
                yield decide
            finally:
                process.stdin.close()
                try:
                    status = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
                if status:
                    raise RuntimeError(f"RTL replay did not exit cleanly; see {errors.name}")
