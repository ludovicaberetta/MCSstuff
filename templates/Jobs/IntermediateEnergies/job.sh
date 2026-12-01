#!/bin/bash
# Run the intermediate-energies analysis from the command line (also usable on a cluster node).
#
# Usage (from anywhere):  templates/JobAndInputs/RunMeIntermediateEnergies.sh [input_file.json]
#   input file: default InputIntermediateEnergies.json in this folder
# Relative paths written inside the .json file are relative to the repository root.

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${HERE%/templates/*}"
if [ ! -f "$REPO_DIR/lib/MyLib.py" ]; then echo "Cannot find lib/MyLib.py in $REPO_DIR" >&2; exit 2; fi
JOB="JobIntermediateEnergies.py"
INPUT="${1:-$HERE/InputIntermediateEnergies.json}"

echo " starting intermediate-energies job at `date` in folder `pwd` as `whoami` on `hostname`..."

# activate the Python environment (edit for your system, e.g. conda / miniforge)
# source /path/to/miniforge3/bin/activate

cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"   # so that "from lib import ..." works
python3 "$HERE/$JOB" "$INPUT"
STATUS=$?

echo " ...ending intermediate-energies job at `date` (exit status ${STATUS})."
exit ${STATUS}