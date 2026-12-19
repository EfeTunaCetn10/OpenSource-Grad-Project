# Source from bash or zsh. No simulation tools are invoked here.
v2_prepare() {
    export VIVADO_BIN="${VIVADO_BIN:-$HOME/Desktop/AMD/2025.2/Vivado/bin}"
    local script
    if [ -n "${ZSH_VERSION:-}" ]; then
        script="${(%):-%x}"
    else
        script="${BASH_SOURCE[0]}"
    fi
    V2_TB=$(dirname "$(realpath "$script")") || return 1
    V2_ROOT=$(realpath "$V2_TB/../../..") || return 1
    export V2_ROOT V2_TB
    local cnn="$V2_ROOT/cnn_pipeline" ml="${V2_ML_ROOT:-$HOME/Desktop/Projeler/OpenSource-Grad-Project/cnn_pipeline}"
    export V2_PYTHON="${V2_PYTHON:-$HOME/anaconda3/envs/pynq-cnn/bin/python}"
    local python="$V2_PYTHON"
    local data="$cnn/outputs/v2" run
    "$python" -B "$cnn/verify_v2_programs.py" --ml-root "$ml" \
        --expected-sha256 f4a508c1be8eba91e749e71fe343710f860e478718857fe782354f7f18b3b518 || return 1
    run=$(mktemp -d /tmp/v2-xsim.XXXXXXXX) || return 1
    mkdir "$run/build" "$run/vectors" || return 1
    cp "$data"/program_v1/v2_real_*.prog "$data"/program_v1/v2_real_*.mem \
        "$data"/weight_banks_v1/v2_wbank?.mem "$run/vectors/" || return 1
    cp "$V2_TB/waves.tcl" "$run/build/" || return 1
    cd "$run/build" || return 1
    "$python" -B - "$data" <<'PY'
import hashlib, json, sys
from pathlib import Path
base = Path(sys.argv[1])
def pinned(path, digest):
    raw = (base / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise SystemExit(path)
    return json.loads(raw)

banks = pinned("weight_banks_v1/manifest.json", "5d00fb65ef23f4692dfe5debca60ac187b4a33e917ac9e50dcba3563c4b11f76")
program = pinned("program_v1/v2_program_manifest.json", "f4a508c1be8eba91e749e71fe343710f860e478718857fe782354f7f18b3b518")
files = dict(banks["files"])
for record in program["records"]:
    files.update({k:v for k,v in record["files"].items() if k.endswith((".prog",".mem"))})
if len(files) != 58 or set(files) != {p.name for p in Path("../vectors").iterdir()}:
    raise SystemExit("vector inventory")
with open("vectors.sha256", "x") as out:
    for name, digest in sorted(files.items()):
        print(f"{digest}  ../vectors/{name}", file=out)
PY
    if [ $? -ne 0 ]; then return 1; fi
    sha256sum --quiet -c vectors.sha256 || return 1
    printf 'V2 build directory: %s\n' "$PWD"
}
v2_prepare
