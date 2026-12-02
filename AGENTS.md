# Hardware-Accelerated Robotic Policy Inference working agreements

- Preserve existing work and make incremental local commits. Keep publishing disabled unless explicitly requested.
- Use at most two CPU-intensive workers and keep CUDA memory below 4 GiB. Keep data generation and simulator replay single-process.
- Keep generated datasets, dependency installs, and intermediate checkpoints in ignored directories. Commit only the compact reference results needed to inspect or reproduce the portfolio.
- Keep the Python fixed-point contract, exported ROM layout, SystemVerilog, and differential tests synchronized.
- Label results as simulator outcomes, measured host timings, RTL simulation, or tool-based hardware estimates. Physical robots and FPGA boards are outside this project.
- Run the Python tests and the model-backed RTL comparison after changing the inference contract.
