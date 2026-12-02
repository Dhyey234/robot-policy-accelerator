"""Simulated manipulation and fixed-point inference."""

import os

# Configure before NumPy, PyTorch, and BLAS are imported by the CLI.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"
