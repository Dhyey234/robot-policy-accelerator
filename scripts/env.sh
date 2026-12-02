#!/usr/bin/env bash
# Source this from any working directory to enable the workspace-local tools.
robosilicon_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$robosilicon_root/.venv/bin/activate" ]]; then
    source "$robosilicon_root/.venv/bin/activate"
fi
if [[ -x "$robosilicon_root/.tools/bin/nextpnr-ecp5" ]]; then
    robosilicon_cad="$robosilicon_root/.tools/root/usr"
    robosilicon_python="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    export PATH="$robosilicon_root/.tools/bin:$robosilicon_cad/bin:$PATH"
    export LD_LIBRARY_PATH="$robosilicon_cad/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CPATH="$robosilicon_cad/include/python$robosilicon_python:$robosilicon_cad/include${CPATH:+:$CPATH}"
    export ROBOSILICON_IVL_BASE="$robosilicon_cad/lib/x86_64-linux-gnu/ivl"
    export ROBOSILICON_CHIPDB="$robosilicon_cad/share/nextpnr"
fi
export TRITON_CACHE_DIR="$robosilicon_root/.tools/triton-cache"
export MPLCONFIGDIR="$robosilicon_root/.tools/matplotlib"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset robosilicon_root robosilicon_cad robosilicon_python
