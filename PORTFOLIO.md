# Hardware-Accelerated Robotic Policy Inference portfolio

Hardware-Accelerated Robotic Policy Inference carries a learned pick-and-place policy through host inference, calibration, fixed-point arithmetic, SystemVerilog verification and FPGA synthesis. The complete MLP runs in the RTL with resident trained weights and activation buffers. RGB palette extraction and the environment remain on the host. [Architecture](ARCHITECTURE.md)

## Held-out simulation and quantization

| Metric | FP32 | INT8 |
| --- | ---: | ---: |
| Successful episodes | 300 / 300 | 300 / 300 |
| Parameter payload | 6,796 bytes | 1,900 bytes |
| Expert RMSE, X displacement | 0.01842 | 0.02753 |
| Expert RMSE, Y displacement | 0.01961 | 0.02857 |
| Expert RMSE, gripper score | 0.04453 | 0.05927 |

The 16 → 32 → 32 → 3 model has 1,699 trainable scalars. The integer payload contains 1,632 INT8 weights and 67 INT32 biases. Input and output scales plus three right shifts require another 11 logical bytes. Package headers, ROM lane padding, intermediate buffers, and framework overhead affect deployed memory beyond these logical sizes.

Held-out success changed by 0 percentage points. Across the same 3,046 held-out expert observations, FP32–INT8 mean absolute action differences were 0.01534 for X, 0.01741 for Y, and 0.02924 for gripper score, measured before simulator motion clipping. The gripper sign agreed on 99.28% of decisions. All four task combinations were represented. [Evaluation JSON](artifacts/reference/evaluation.json) · [Episode CSV](artifacts/reference/portfolio/episodes.csv)

## Measured CPU and GPU latency

Intel i7-11370H and NVIDIA RTX 3050 Ti Laptop GPU under Ubuntu WSL. All variants used batch one, the same 128 held-out observations from distinct episodes, 100 warmup calls for each timed wall stage, and 1,000 timed calls per stage. Each result is median / p95 in microseconds.

| Boundary | FP32 | INT8 |
| --- | ---: | ---: |
| CPU resident input to output | 27.00 / 40.14 | 30.50 / 43.41 |
| CUDA resident input to output, synchronized host wall | 197.65 / 284.19 | 122.70 / 213.81 |
| CUDA resident input to output, stream events | 28.67 / 29.70 | 12.29 / 12.29 |
| CUDA host to device copy | 66.10 / 107.84 | 77.90 / 117.70 |
| CUDA device to host copy | 63.40 / 78.60 | 62.90 / 82.64 |
| CUDA CPU tensor round trip | 307.75 / 450.50 | 265.45 / 394.52 |
| CPU observation to host action | 132.40 / 238.51 | 136.80 / 239.60 |
| CUDA observation to host action | 426.10 / 607.24 | 477.50 / 723.82 |

The shared RGB-to-feature frontend took 67.50 / 102.20 µs. INT8 feature encoding took 4.90 / 5.30 µs and decoding took 1.20 / 1.30 µs. One-way copy measurements use pageable tensors and include allocation and synchronization. The observation-to-action rows time the full path directly with existing camera pixels. Simulator rendering and stepping are outside those rows. Independently measured quantiles need not add up to the combined quantiles.

FP32 uses eager PyTorch on both devices. CPU INT8 uses the portable NumPy reference and CUDA INT8 uses three Triton kernels with INT8 storage and exact INT32 products and reductions. These results measure the implemented backends, including their different dispatch and arithmetic. The benchmark also checks CUDA outputs against the CPU counterparts on every fixture before timing. [Benchmarks with full boundaries](artifacts/reference/benchmark.json)

## RTL simulation and hardware estimation

- **RTL simulation.** 517 input vectors matched at both hidden layers and the action head. The suite includes held-out, uniformly random, and corner-case signed-byte vectors. It also exercises 146 directed rounding checks, 1,031 output-stall cycles, and three reset scenarios. One accepted input takes 484 cycles to assert output valid.
- **Tool estimate.** The Yosys 0.52 and nextpnr-ecp5 0.9 flow routed a Lattice ECP5 LFE5U-25F in CABGA381, speed grade 6, with a 50 MHz constraint and seed 1. It used 2,378 of 24,288 combinational cells, 956 of 24,288 flip-flops, four of 28 multipliers, and one of 56 block RAMs.
- **Analytical latency.** The routed estimate of 76.79 MHz and the simulated 484 cycles imply 6.30 µs from core input acceptance to output valid. At the met 50 MHz constraint the same core takes a projected 9.68 µs. Both figures assume resident ROM, no output stall before valid, and an internal clock. Board I/O, physical clock distribution, a host link, and preprocessing are outside the estimate.
- **Requantization trade-off.** With the same trained ROM, an algebraic change to avoid a magnitude-and-sign carry chain improved the routed estimate from 73.61 to 76.79 MHz at 484 cycles. Routed combinational use rose from 2,313 to 2,378 cells. Placement results are specific to this device, constraint, and route seed.

[RTL verification JSON](artifacts/reference/rtl_verification.json) · [Synthesis JSON](artifacts/reference/synthesis.json)

## Demonstrations and exports

The three panes in each animation start with the same held-out seed. The right pane uses the simulated RTL directly for every action. All three variants achieved the goal in each recording. A white crosshair tracks the end effector.

| Task | Seed | Recording |
| --- | ---: | --- |
| Red puck to amber ring | 30002 | Archived simulator replay |
| Red puck to mint ring | 30000 | Archived simulator replay |
| Blue puck to amber ring | 30018 | Archived simulator replay |
| Blue puck to mint ring | 30001 | Archived simulator replay |

[Metrics CSV](artifacts/reference/portfolio/metrics.csv)

The results establish performance in a controlled kinematic simulation with fixed palette colors and a synthetic top-down camera. Physical grasp robustness, performance under real lighting and occlusion, device power, and board-level latency were outside the experiment.
