#!/usr/bin/env bash
# Run manually from the same build directory after checking the GUI log.
set -euo pipefail
checker="$(dirname "$0")/verify_log.py"
python_bin="${V2_PYTHON:-python3}"
"$python_bin" "$checker" gui0.log 0 "${GUI_RUNS:-1}"
sha256sum --quiet -c vectors.sha256
mkdir regression
for i in {0..9}; do
    log="regression/image$i.log"
    "$VIVADO_BIN/xsim" v2_replay_snap -testplusarg "V2_IMAGE=$i" -runall -log "$log"
    "$python_bin" "$checker" "$log" "$i"
done
echo "10/10 V2 fixtures complete"
