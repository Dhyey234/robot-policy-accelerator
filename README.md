# Hardware-Accelerated Robotic Policy Inference

Hardware-Accelerated Robotic Policy Inference runs a learned pick-and-place policy in a seeded tabletop simulator. The host turns synthetic RGB and proprioceptive observations into 16 features. A 1,699-parameter MLP produces three action values. The SystemVerilog core executes the same quantized integer network using a resident weight ROM. [Architecture and data boundaries](ARCHITECTURE.md) · [Task contract](SPEC.md)

## What the archive measured

| Check | Result and scope |
| --- | --- |
| Paired software evaluation | FP32 and INT8 each completed the same 300 held-out synthetic episodes |
| Fixed-point RTL verification | 517 input vectors matched the integer reference at the intermediate and output boundaries |
| Closed-loop RTL replay | Four separate synthetic cases completed |
| Core response | 484 simulated cycles from an accepted pre-encoded vector to output valid |
| ECP5 estimate | 76.79 MHz out-of-context, projecting 6.30 µs for the core interval |

The core interval excludes image processing, transfers, and board I/O. The environment uses synthetic lighting and kinematic contact. [Evidence and measurement boundaries](PORTFOLIO.md)

## Quick start on CPU

The software smoke test and local workflow use Python 3.14, Icarus Verilog 12 and the pinned Python requirements. The commands below are for Ubuntu 26.04 x86-64 or WSL. The separately installed CPU PyTorch wheel is roughly 190 MB. This source-only snapshot retains numerical evidence. Generate training inputs, weights and ROM locally for a full replay.

```bash
sudo apt-get install python3-venv iverilog
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python -m pip check
source scripts/env.sh
python -m unittest discover -s tests -v
```

The commands below generate fresh artifacts from the project’s seeded simulator. The archived results above describe the original run. [Source provenance](PROVENANCE.md)

## Optional training and CAD reproduction

The Ubuntu rootless bootstrap provisions Icarus, Yosys and nextpnr-ecp5 with its chip database, plus Python dependencies. The CPU flow runs without a GPU. For CUDA benchmarking and training, use the `cuda` argument, a compatible NVIDIA driver, and enough storage for the CUDA 12.8 wheel environment. CUDA INT8 compilation also needs a C compiler and Python development headers. The archived FPGA estimate used Yosys 0.52 and nextpnr-ecp5 0.9. [Environment bootstrap](scripts/bootstrap-wsl.sh)

```bash
bash scripts/bootstrap-wsl.sh cpu
bash scripts/reproduce.sh runs/reproduction cpu
```

This runs dataset generation, training, calibration, evaluation, benchmark, RTL verification, synthesis, demos and export in order. To inspect or rerun an individual stage, use `python -m robosilicon --run runs/reproduction <stage>`. Local training saves a resumable checkpoint. Keep generated datasets, build outputs and resume checkpoints under `runs/`. [Verification and experiment scope](PORTFOLIO.md) · [Learning guide](LEARNING_GUIDE.md)

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Release notes](CHANGELOG.md)
