#!/usr/bin/env bash
# Workspace-local Python and Ubuntu FPGA packages. No sudo or system writes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:-cuda}"
case "$mode" in
    cuda|cpu) ;;
    *) echo "Usage: $0 [cuda|cpu]" >&2; exit 2 ;;
esac

mkdir -p .tools/debs .tools/root .tools/bin
python_minor="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$(dpkg --print-architecture)" != amd64 ]]; then
    echo "The workspace-local Ubuntu package flow requires amd64." >&2
    exit 2
fi

# Query APT's dependency list to use the current distro's Boost and Tcl ABIs.
mapfile -t dependencies < <(
    apt-cache depends nextpnr-ecp5 yosys |
        awk '$1 == "Depends:" && $2 ~ /^(libboost-|libtcl|nextpnr-ecp5-chipdb$|yosys-abc$)/ {print $2}' |
        sort -u
)
if [[ "${#dependencies[@]}" -eq 0 ]]; then
    echo "APT does not have Ubuntu CAD package metadata. Refresh APT indexes or install the tools via an existing CAD suite." >&2
    exit 2
fi
(
    cd .tools/debs
    apt-get download iverilog yosys nextpnr-ecp5 "libpython${python_minor}-dev" "${dependencies[@]}"
    # Extract only the newest downloaded version of each package.
    for package in iverilog yosys nextpnr-ecp5 "libpython${python_minor}-dev" "${dependencies[@]}"; do
        version="$(apt-cache policy "$package" | awk '/Candidate:/ {print $2}')"
        filename_version="${version#*:}"
        archive="$(find . -maxdepth 1 -name "${package}_${filename_version}_*.deb" -print -quit)"
        if [[ -z "$archive" ]]; then
            echo "Could not find downloaded archive for $package $version" >&2
            exit 1
        fi
        dpkg-deb --extract "$archive" ../root
    done
)
python3 - <<'PY'
from pathlib import Path

# Ubuntu nextpnr may hardcode its system chip database directory. Only the
# local copy is relocated. The synthesis stage supplies the directory link.
source = Path(".tools/root/usr/bin/nextpnr-ecp5")
target = Path(".tools/bin/nextpnr-ecp5")
binary = source.read_bytes()
system_path = b"/usr/share/nextpnr/\0"
local_path = b"./chipdb/\0"
count = binary.count(system_path)
if count > 1:
    raise SystemExit("unexpected nextpnr chip database path layout")
target.write_bytes(binary.replace(system_path, local_path.ljust(len(system_path), b"\0")))
target.chmod(0o755)
PY

if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
PIP_NO_CACHE_DIR=1 .venv/bin/python -m pip install -r requirements.txt
if [[ "$mode" == cuda ]]; then
    PIP_NO_CACHE_DIR=1 .venv/bin/python -m pip install 'torch==2.10.0+cu128' \
        --extra-index-url https://download.pytorch.org/whl/cu128
else
    PIP_NO_CACHE_DIR=1 .venv/bin/python -m pip install 'torch==2.10.0+cpu' \
        --extra-index-url https://download.pytorch.org/whl/cpu
fi
echo "Run source scripts/env.sh to activate the workspace tools."
