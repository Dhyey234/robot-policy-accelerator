# Progress

| Milestone | Evidence |
| --- | --- |
| Inspect workspace | Repository started empty with no tracked or untracked project files. CUDA was visible inside Ubuntu WSL. |
| Build the task | Seeded RGB rendering, contact, task conditioning, expert rollouts, and noisy XY recovery examples implemented. |
| Train and checkpoint | Trained for 100 epochs on the RTX 3050 Ti. Saved model and optimizer state each epoch. Validation selected epoch 97. |
| Calibrate and evaluate | Used 1,631 separate calibration decisions. FP32 and INT8 each completed 300 of 300 disjoint test episodes. |
| Measure inference | Timed CPU PyTorch and NumPy and CUDA PyTorch and Triton on identical sets of 128 held-out observations. |
| Verify RTL | Checked 517 model-backed vectors, 146 directed rounding cases, reset, and backpressure. Every hidden and output byte matched. |
| Synthesize and route | Routed to an out-of-context ECP5 block with four DSP multipliers and one block RAM. The optimized core estimated 76.79 MHz. |
| Record demonstrations | Ran all four puck–ring combinations in FP32, software INT8, and live RTL co-simulation. |
| Package results | Stored model checkpoints, ROMs, RTL test logs, training curve, architecture graphic, GIFs, JSON, and CSV exports. |

## Dataset and checkpoints

| Split | Episode seeds | Decisions |
| --- | --- | ---: |
| Train | 1000–3199 | 22,667 |
| Validation | 10000–10249 | 2,498 |
| Calibration | 20000–20159 | 1,631 |
| Test | 30000–30299 | 3,046 |

Validation loss fell from 0.510391 at epoch 1 to 0.004617 at the selected epoch. The engineering archive preserved both inference and training-resume checkpoints. The source-only snapshot keeps numerical results and the local training workflow. A new local training run creates its own `latest.pt` checkpoint for resuming. The local `runs/` tree also contains intermediate work and machine-readable logs. [Training results](artifacts/reference/training.json) · [Dataset manifest](artifacts/reference/data/manifest.json)

## Engineering choices

- Chose an in-repository kinematic simulator to keep episode replay deterministic and training lightweight. The synthetic palette allows a small host frontend and makes the learned control compute practical to implement in full on the RTL.
- Used a separate calibration split and shift-only requantization. This avoids deploying a general requantization multiplier for each MAC lane.
- Replaced the baseline RTL magnitude-based requantizer with a signed right shift and sign-dependent rounding offset. With the same data, ROM, tool versions, and route settings, the routed clock estimate rose from 73.61 to 76.79 MHz and the cycle count stayed at 484. The revised critical path begins at the weight ROM output. [Baseline estimate](artifacts/reference/rounding_baseline.json) · [Final estimate](artifacts/reference/synthesis.json)
- Used a local-only Git identity because the repository had no author configured. All commits remain local.

## Reproduction check

A fresh CUDA run matched the reference dataset, checkpoint, INT8 archive, ROM, episode metrics, RTL verification, synthesis estimate, and demonstration hashes. Host latencies varied across runs. The checked-in benchmark captures the designated reference run.

A two-epoch CPU check resumed after epoch one and matched the uninterrupted model, optimizer tensors, and training metadata. The committed weights and ROM also reproduced all four demonstrations from a copied snapshot without regenerating the dataset.
