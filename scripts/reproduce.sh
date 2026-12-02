#!/usr/bin/env bash
# Sequential stages keep measurement and CPU-intensive work isolated.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
run_dir="${1:-runs/reproduction}"
device="${2:-auto}"
if [[ -e "$run_dir/latest.pt" ]]; then
    echo "Choose a fresh run directory or resume training via the CLI." >&2
    exit 2
fi
python -m unittest discover -s tests -v
python -m robosilicon --run "$run_dir" generate
python -m robosilicon --run "$run_dir" train --device "$device"
python -m robosilicon --run "$run_dir" calibrate
python -m robosilicon --run "$run_dir" evaluate
python -m robosilicon --run "$run_dir" benchmark
python -m robosilicon --run "$run_dir" verify
python -m robosilicon --run "$run_dir" synthesize
python -m robosilicon --run "$run_dir" demonstrate
python -m robosilicon --run "$run_dir" export
