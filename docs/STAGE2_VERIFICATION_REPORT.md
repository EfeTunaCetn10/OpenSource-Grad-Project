# Stage 2 ML–RTL integration verification

**Decision: PASS — independently signed off on December 10, 2026.**
Stage 2 is closed as a verified ML–RTL **simulation** baseline.

| Baseline | Identity |
| --- | --- |
| Branch | `codex/stage2-baseline-20261123` |
| Verified implementation commit | `c0967807a7f99f8fa6c4447efb812a812b320415` |
| Published milestone tag | `stage2-rtl-verified-20261210` |
| Approved pre-RTL baseline | `91c4299bdeb7cec7d5a233214137e67df8741710` |
| Final-beat observation commit (6A) | `1e62f21fb97b922ea0a8d78fd297b95823d6e80c` |

This report records completed Tasks 6A–6D, not a new regression run. The verified
commit and tag identify the implementation reviewed before this documentation
update. No confirmed Stage 2 closure blocker remained. Person B's runtime RTL,
AXI interfaces, activation buffering, driver and block-design work are the
hardware foundation; their dated implementation and timing reports remain in
[FPGA documentation](../fpga/README.md).

## Implemented workflow

```mermaid
flowchart TD
    A[Trained FP32 CNN] --> B[Frozen INT8 PTQ artifacts]
    B --> C[Trusted identity and provenance checks]
    C --> D[Deployment adapter and weight banking]
    C --> E[Independent canonical integer golden reference]
    D --> F[Network program generation]
    E --> F
    F --> G[Mandatory replay preflight]
    E --> G
    G --> H[XSim execution]
    G --> I[Canonical intermediate fixtures]
    H --> J[Passive accepted-activation-write monitor]
    I --> J
    H --> K[Final signed-logit comparison]
    E --> K
    J --> L[Regression and independent engineering sign-off]
    K --> L
```

- [Artifact inspection](../cnn_pipeline/inspect_frozen_artifacts.py) checks the
  checkpoint, five pinned PTQ payloads, four input dependencies, 19 historical
  source identities, class order, topology and numerical relationships against
  the [versioned trust anchor](../cnn_pipeline/frozen_seed123_identity.json).
  See [identity and publication rules](../cnn_pipeline/docs/STAGE2_FROZEN_IDENTITY.md).
- [The adapter](../cnn_pipeline/frozen_ptq_to_netprog.py) preserves frozen weights,
  bias and M0/n, keeps convolution reduction order OIHW, and applies the FC1
  CHW-to-HWC weight permutation exactly once. The existing
  [netprog packer](../fpga/model/netprog.py) maps output channels to eight banks;
  [independent index checks](../cnn_pipeline/verify_frozen_weight_banks.py)
  verify every logical weight, padded lane and bank boundary.
- [Golden generation](../cnn_pipeline/generate_frozen_golden.py) executes the
  [canonical integer forward](../cnn_pipeline/experimental_v3_48_deep_ptq.py)
  and checks agreement with the deployment reference. Expectations originate
  from frozen inputs and canonical arithmetic, never from observed RTL output.
- [Program generation](../cnn_pipeline/generate_stage2_programs.py) produces
  three one-image replay programs, data/metadata files and a success manifest.
  [Replay preflight](../cnn_pipeline/verify_stage2_replay.py) validates identities,
  hashes, geometry, weights, qparams, program protocol and golden agreement before
  [the runner](../fpga/sim/run_tests.py) copies fixtures into its simulation area.
- [Intermediate fixtures](../cnn_pipeline/stage2_intermediate.py) map canonical
  CHW values to tile-major words. The passive
  [testbench monitor](../fpga/tb/tb_prog_e2e.sv) samples actual activation-buffer
  `wr_valid && wr_ready` writes at the same clock edge as SRAM writes. It checks
  bank, tile, geometry, address range, duplicate/missing observations, unknown
  data and complete layer coverage at accepted swaps. Final AXI-Stream beats
  are compared separately, including zero padding.

Frozen quantization is symmetric with zero point zero, per-tensor activation
scales and per-output-channel weight scales. Float quantization uses [-127,127].
Integer execution uses signed INT32 accumulator/bias wrap, signed64 product plus
positive half-ULP and arithmetic right shift (ties toward positive infinity),
then saturation to [0,127] with ReLU or [-128,127] without it. FC2 disables ReLU
and returns signed INT8 logits. Argmax selects the first maximum among ten
logical channels; six padded final lanes are zero and excluded.

## Frozen network and physical layout

Model: `v3_48_deep_pool_refine`, seed 123, epoch 57, input **3 × 48 × 48**.
Five 3×3 stride-1, padding-1 convolutions and two fully connected layers use
biases. Conv1–Conv5 and FC1 have ReLU. Four 2×2 stride-2 max pools follow
Conv1, Conv2, Conv4 and Conv5. FC1 consumes 32 × 3 × 3 = 288 values.
The [model definition](../cnn_pipeline/model_v3_48_deep_pool_refine.py) and
[inspector topology](../cnn_pipeline/inspect_frozen_artifacts.py) define these shapes.

| Layer | Weight shape | Post-layer CHW shape | Weights | Biases | Mathematical MACs |
| --- | --- | --- | ---: | ---: | ---: |
| Conv1 + pool | 16 × 3 × 3 × 3 | 16 × 24 × 24 | 432 | 16 | 995,328 |
| Conv2 + pool | 24 × 16 × 3 × 3 | 24 × 12 × 12 | 3,456 | 24 | 1,990,656 |
| Conv3 | 32 × 24 × 3 × 3 | 32 × 12 × 12 | 6,912 | 32 | 995,328 |
| Conv4 + pool | 32 × 32 × 3 × 3 | 32 × 6 × 6 | 9,216 | 32 | 1,327,104 |
| Conv5 + pool | 32 × 32 × 3 × 3 | 32 × 3 × 3 | 9,216 | 32 | 331,776 |
| FC1 | 64 × 288 | 64 | 18,432 | 64 | 18,432 |
| FC2 | 10 × 64 | 10 | 640 | 10 | 640 |
| **Total** | | | **48,304** | **210** | **5,659,264** |

There are **48,514 trainable parameters** (weights plus biases). MAC totals use
convolution output dimensions *before pooling*, including the dense padded
kernel footprint, and FC dot-product lengths. They exclude bias additions,
pooling and requantization and are mathematical counts, not measured hardware
execution counters.

Ordered classes: `bee`, `beetle`, `beetle_cocci`, `bug`, `fly`, `fly_sarco`,
`fly_small`, `hfly_episyr`, `hfly_eupeo`, `hfly_sphaero`.

INT8 weights occupy **eight 8,192-byte banks**, with **6,086 bytes used per bank**
(addresses 0–6085). Layer bases are `[0,54,486,1350,2502,3654,5958]`.
The packed footprint is 48,688 bytes: 48,304 logical weights plus 384 zero
FC2 padding weights. Bias and requantization configuration are separate.
Each image uses **27 host START commands and six host layer swaps**; successful
replay observes 27 STATUS.DONE results. These counts do not independently count
internal MAC operations.

## Verified results

| Check | Recorded result and provenance |
| --- | --- |
| Complete Python regression | 816/816; independently rerun in one process in 6D |
| Focused Stage 2 Python regression | 91/91; independently rerun in 6D |
| Supported active RTL regression | 26/26 in 6C; raw logs and current inventory independently reviewed in 6D |
| Legacy RTL tests | Ten excluded historical interface tests; not counted as PASS |
| FPGA vector generators | Ten passed in 6C |
| Netprog selftests | Direct and package entry points passed in 6C |
| Mock driver | Passed in 6C, including classify/timeout/read/receive checks |
| Authentic real-model RTL replay | Three images independently rerun and passed in 6D |
| Logical post-layer observation points | 21/21: seven layers × three images |
| Compared post-layer INT8 values | 56,382; zero mismatches; maximum absolute error zero |
| Independent intermediate layout reconstruction | All 7,044 words matched (2,348 per image) |
| Independent negative XSim controls | Five intended faults rejected in 6D |
| Deterministic regeneration | Four golden files, 17 program files and three intermediate fixtures byte-identical |
| Final independent sign-off | PASS; no confirmed closure blocker |

The focused tests overlap the full Python suite; these counts must not be added.
The active RTL suite was not redundantly rerun in 6D. Legacy static-interface
POCs have obsolete parameter/port contracts or incompatible wrappers; active
buffer, pooling, window, FC ordering, system and full-network tests cover the
Stage 2 acceptance contract without claiming those legacy tests passed.

Per image, intermediate comparisons are 9,216 + 3,456 + 4,608 + 1,152 + 288 + 64
= **18,784**. Adding ten FC2 logits gives **18,794**, or **56,382** across three
images. The 30 final logits are already included. Aggregate runtime evidence
contains 81 host STARTs, 18 host swaps, 81 DONE observations and six final beats.

The five 6D negative controls injected a duplicate actual write address, an early
layer transition, unknown-X write data, an incorrect expected final value and a
truncated intermediate expectation. All were rejected for their intended reasons.
The runner also rejects missing/duplicate layer coverage, zero comparisons,
misleading PASS text and failure markers even when the simulator exits zero.

### Real-image numerical results

| Image / class | Label | Prediction | Signed INT8 logits |
| --- | ---: | ---: | --- |
| 0 / bee | 0 | 0 | `[16,7,-1,0,6,0,-1,0,3,-13]` |
| 1 / fly_small | 6 | 6 | `[0,2,-4,3,12,1,17,-11,-4,-14]` |
| 2 / hfly_sphaero | 9 | 8 | `[1,-8,-4,-2,-2,-11,-2,5,11,9]` |

All observed final logits and logical post-layer values match the canonical
reference exactly. Image 2 is a **model classification error**, not an RTL
numerical mismatch. These are three deterministically selected validation
images, not a statistically representative accuracy benchmark.

## Reproduction

### Environment and external inputs

Use Python 3.11 and compatible packages from
[requirements.txt](../cnn_pipeline/requirements.txt). Recorded runs used Python
3.11.15, PyTorch 2.11.0+cu128, pytest 9.1.1 and Vivado/XSim **2025.2**. The requirements
file specifies ranges, not a complete environment lock; the recorded byte-identity
result applies to the audited environment. Canonical integer execution is on CPU.

Checkpoint binaries, raw images, frozen PTQ payloads and generated replay outputs
are **not supplied by Git**. Provide the preserved ML source/artifact tree with:

- The seed123 epoch57 `best.pt` checkpoint and its `ptq/` directory containing
  `artifact_manifest.json`, `qparams.json`, `weights_int8.pt`, `statistics.json`,
  `validation_metrics.json` and `calibration_selection_manifest.json`.
- The four pinned input dependencies (checkpoint, split manifest, calibration
  selection manifest and calibration summary), 19 pinned historical Python
  sources, and authentic validation images referenced by the metrics file.
- The original relative `cnn_pipeline/` layout and preprocessing dependencies.
  Relocated paths remain subject to hash validation; do not repin identities.

Required checkpoint SHA-256:
`660903e3d514893f7891be493a5ea9df0163eab94a5c7c07fe1ff79ba165a8ee`.

From the Stage 2 repository root, in a Bash-compatible shell:

```bash
export REPO_ROOT="$PWD"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r cnn_pipeline/requirements.txt

# Override with absolute paths to your preserved ML tree and Vivado installation.
export ML_SOURCE_ROOT="${ML_SOURCE_ROOT:-$(dirname "$REPO_ROOT")/OpenSource-Grad-Project}"
export PTQ_ARTIFACT_ROOT="${PTQ_ARTIFACT_ROOT:-$ML_SOURCE_ROOT/cnn_pipeline/outputs/model_v3_48_deep_pool_refine_seed123_cpu_60epochs/insects/ptq}"
export STAGE2_OUT="${STAGE2_OUT:-$REPO_ROOT/cnn_pipeline/outputs/stage2}"
export VIVADO_BIN="${VIVADO_BIN:?Set VIVADO_BIN to your Vivado 2025.2 bin directory}"
```

Keep output directories outside frozen inputs. Use a separate output directory
for a new reproduction if preserving previous generated evidence.

### Verify frozen artifacts, generate golden data and programs

```bash
cd "$REPO_ROOT/cnn_pipeline"
python inspect_frozen_artifacts.py --artifact-root "$PTQ_ARTIFACT_ROOT" \
  --source-root "$ML_SOURCE_ROOT"
python verify_frozen_weight_banks.py --artifact-root "$PTQ_ARTIFACT_ROOT" \
  --source-root "$ML_SOURCE_ROOT"
python generate_frozen_golden.py --artifact-root "$PTQ_ARTIFACT_ROOT" \
  --source-root "$ML_SOURCE_ROOT" --output-dir "$STAGE2_OUT/golden"
python generate_stage2_programs.py --artifact-root "$PTQ_ARTIFACT_ROOT" \
  --source-root "$ML_SOURCE_ROOT" --golden-dir "$STAGE2_OUT/golden" \
  --output-dir "$STAGE2_OUT/program"
```

Program generation includes the deployment adapter and bank checks; it emits
`frozen_netprog_model.json` alongside programs and manifests. No retraining,
calibration or requantization is needed.

### Intermediate fixtures and mandatory real-model replay

`stage2_intermediate.py` is a library, not a standalone CLI. The supported runner
calls its `fixture_bytes()` **after successful preflight**, generating
`fpga/sim/vectors/stage2_real_<i>_layers.mem` automatically. The command below is
therefore also the supported intermediate-fixture generation path. Do not invoke
an old XSim snapshot directly as a substitute for mandatory acceptance.

```bash
cd "$REPO_ROOT/fpga"
for image in 0 1 2; do
  python sim/run_tests.py \
    --stage2-program-dir "$STAGE2_OUT/program" --stage2-image "$image" \
    --stage2-source-root "$ML_SOURCE_ROOT" \
    --stage2-artifact-root "$PTQ_ARTIFACT_ROOT" \
    --stage2-golden-dir "$STAGE2_OUT/golden" --keep --verbose || exit "$?"
done
```

Run sequentially: build and vector directories are shared. Each image must report
six complete `LAYER` rows with zero mismatch/error, two compared output beats and
one successful structured replay result. Merely seeing a PASS substring or an
XSim zero exit code is insufficient. A sandbox Tcl startup exception is an
environment failure; use supported execution permissions and do not count it as
a numerical PASS.

### Python and active XSim regression

```bash
cd "$REPO_ROOT/cnn_pipeline"
python -m pytest -q tests/test_inspect_frozen_artifacts.py \
  tests/test_frozen_ptq_to_netprog.py tests/test_verify_frozen_weight_banks.py \
  tests/test_generate_frozen_golden.py tests/test_generate_stage2_programs.py \
  tests/test_frozen_remediation_a.py tests/test_fpga_namespace.py \
  tests/test_frozen_remediation_c.py tests/test_frozen_remediation_d.py \
  tests/test_stage2_replay_preflight.py tests/test_replay_runner_acceptance.py \
  tests/test_stage2_intermediate.py
python -m pytest -q
python -m fpga_model.netprog --selftest
python ../fpga/model/netprog.py --selftest

cd "$REPO_ROOT/fpga"
python sw/pynq/test_driver_mock.py
python sim/run_tests.py --list
python sim/run_tests.py --keep --verbose
```

The default RTL run selects 26 supported active tops and excludes ten legacy tops.
It generates missing vector sets using per-generator sentinel checks; this does
not mean every generator is rerun when vectors already exist. The ten-generator
6C result records explicit executions, separately from this default behavior.

## Evidence and engineering boundaries

### Native Windows reproduction boundary

Native Windows supports **read-only frozen artifact inspection, mandatory replay
preflight and XSim replay**. Frozen golden/program/model **generation is supported
on Linux or WSL only**: publication uses POSIX directory descriptors,
`O_DIRECTORY` and directory `fsync` after atomic replacement. The generator now
fails explicitly on native Windows instead of dropping those safety steps.
Copy the already verified golden/program files to Windows as bytes; do not
regenerate or edit their manifests there. Native Windows execution still needs
Person B's independent acceptance run; Linux path emulation is not that run.

Use a fresh checkout after the `.gitattributes` change. Its 19 frozen source
files are pinned to LF even with `core.autocrlf=true`; a checkout made before
that change may retain CRLF bytes. Recommended PowerShell setup:

```powershell
git -c core.autocrlf=false clone --branch stage2-rtl-verified --single-branch <repository-url> C:\stage2
if ($LASTEXITCODE -ne 0) { throw 'Stage 2 branch checkout failed' }
cd C:\stage2
git config core.autocrlf false
git check-attr text eol -- cnn_pipeline/quantization.py
```

The last command must report `text: set` and `eol: lf`. Do not apply a broad
renormalization or change the trusted SHA values. The **separately supplied ML
source tree** does not inherit Stage 2's `.gitattributes`: its 19 historical
source files must also retain their original LF bytes and pass the independent
SHA inventory below. Put the preserved original ML
repository, including `best.pt`, the PTQ directory, calibration selection and
summary JSON files, and `cnn_pipeline/data/insects/split_manifest.json`, at a
separate path. Put the existing Stage 2 `golden/` and `program/` directories
under a separate `STAGE2_OUT`; copy them without newline conversion. The
inspector relocates historical POSIX or Windows absolute provenance paths to
the complete relative path beneath the supplied trusted source root and still
checks every pinned SHA-256. A locally existing original absolute path is also
protected against output overwrite, but never substitutes for the verified
source-root copy. A missing or changed trusted input remains a hard failure.

The real-artifact tests `test_frozen_remediation_a.py` and
`test_stage2_replay_preflight.py` historically assumed a sibling ML tree and
in-repository Stage 2 fixtures. Set their explicit path variables as below;
all fixture files must be present and no selected test may be skipped. Only
the five read-only/rejection test functions in `test_frozen_remediation_a.py`
belong in native Windows acceptance. Its `test_deterministic_regeneration` and
`test_atomic_publication_cleans_temporary_file_on_failure` require successful
POSIX publication and remain Linux/WSL tests; do not run the whole file on
Windows. `test_windows_portability.py` explicitly checks that publication is
unsupported on native Windows, while the full replay-preflight file checks
trusted artifacts and negative fixtures. Tests that create
symlinks require Windows Developer Mode or an elevated process with
`SeCreateSymbolicLinkPrivilege`; `os.link` also requires a filesystem that
supports hardlinks. Enable these prerequisites before running the complete
security regression. See [Python's Windows symlink requirements](https://docs.python.org/3.11/library/os.html#os.symlink).

With Python dependencies from `cnn_pipeline/requirements.txt` and Vivado/XSim
2025.1 available, run the following **without wrappers, skips or bypasses**:

```powershell
$ML_SOURCE_ROOT = 'C:\path\to\OpenSource-Grad-Project'
$PTQ_ARTIFACT_ROOT = Join-Path $ML_SOURCE_ROOT 'cnn_pipeline\outputs\model_v3_48_deep_pool_refine_seed123_cpu_60epochs\insects\ptq'
$STAGE2_OUT = 'C:\path\to\stage2-output'
$env:VIVADO_BIN = 'C:\path\to\Vivado\2025.1\bin'
$env:STAGE2_TEST_SOURCE_ROOT = $ML_SOURCE_ROOT
$env:STAGE2_TEST_PROGRAM_DIR = Join-Path $STAGE2_OUT 'program'
$env:STAGE2_TEST_GOLDEN_DIR = Join-Path $STAGE2_OUT 'golden'
$identity = Get-Content 'C:\stage2\cnn_pipeline\frozen_seed123_identity.json' -Raw | ConvertFrom-Json
foreach ($item in $identity.source_sha256.PSObject.Properties) {
  $source = Join-Path $ML_SOURCE_ROOT (Join-Path 'cnn_pipeline' $item.Name)
  if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing pinned source: $source" }
  $actual = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actual -ne $item.Value) { throw "Pinned source hash mismatch: $source" }
}
cd C:\stage2\cnn_pipeline
python inspect_frozen_artifacts.py --artifact-root $PTQ_ARTIFACT_ROOT --source-root $ML_SOURCE_ROOT
if ($LASTEXITCODE -ne 0) { throw 'Mandatory frozen inspection failed' }
python -m pytest -q `
  tests\test_stage2_replay_preflight.py `
  tests\test_windows_portability.py `
  tests\test_frozen_remediation_a.py::test_modified_weight_and_adjacent_manifest_rejected `
  tests\test_frozen_remediation_a.py::test_invalid_frozen_metadata_rejected `
  tests\test_frozen_remediation_a.py::test_relocated_payload_directory_valid `
  tests\test_frozen_remediation_a.py::test_checkpoint_hardlink_and_relocated_alias_rejected `
  tests\test_frozen_remediation_a.py::test_task5_alias_and_preflight
if ($LASTEXITCODE -ne 0) { throw 'Mandatory Python preflight/security tests failed' }
cd C:\stage2\fpga
foreach ($image in 0, 1, 2) {
  python sim\run_tests.py --stage2-program-dir (Join-Path $STAGE2_OUT 'program') `
    --stage2-image $image --stage2-source-root $ML_SOURCE_ROOT `
    --stage2-artifact-root $PTQ_ARTIFACT_ROOT `
    --stage2-golden-dir (Join-Path $STAGE2_OUT 'golden') --keep --verbose
  if ($LASTEXITCODE -ne 0) { throw "Stage 2 image $image replay failed" }
}
python sim\run_tests.py --keep --verbose
if ($LASTEXITCODE -ne 0) { throw 'Active RTL regression failed' }
```

Record all 19 source SHA matches, four provenance-input SHA matches, three
authentic replay results, exact expected output words, all 21 post-layer
observation points with zero numerical mismatches and the 26/26 active RTL
regression. A pass requires every mandatory preflight to succeed before XSim.
The original 2025.2 sign-off remains separate from this 2025.1 Windows run.

The command above selects **40 native Windows-scope pytest cases**: seven replay
preflight cases, 23 path/alias/platform cases and ten real-artifact security
cases. Both POSIX publication cases remain mandatory within the **Linux/WSL
artifact-generation** regression. There, run:

```bash
cd "$REPO_ROOT/cnn_pipeline"
python -m pytest -q \
  tests/test_frozen_remediation_a.py::test_deterministic_regeneration \
  tests/test_frozen_remediation_a.py::test_atomic_publication_cleans_temporary_file_on_failure
```

This platform split selects supported behavior explicitly; no hash, provenance,
alias, mandatory preflight or RTL acceptance check is bypassed. The full
Linux regression and native Windows acceptance results must be reported
separately.

The retained local `stage2-task6c-evidence` and `stage2-task6d-evidence` bundles
contain raw logs, commands, summaries, regeneration outputs and independent
scripts. The 6D bundle includes `final-report-tr.txt`, `summary.json`,
`final-integrity.log`, `commands.txt`, `real-image-0.log` through
`real-image-2.log`, negative-control logs and `evidence-sha256.json`.
These bundles are local evidence, not committed artifacts or a public download;
no private workstation paths or raw logs are reproduced here. SHA inventories
support local integrity checking, not external signed build attestation.

Final integrity checks confirmed the frozen identities, runtime fixture copies,
reproduced outputs and historical evidence were unchanged. The implementation
worktree was clean at sign-off. Subsequent documentation edits do not expand the
verified implementation scope.

Stage 2 establishes trained INT8 CNN execution and bit-exact observed post-layer
results in RTL simulation. The following remain outside its verified scope:

- Physical PYNQ-Z2 inference and board-level timing closure.
- Measured hardware latency/throughput, power and energy efficiency.
- Exhaustive correctness across all possible inputs.
- Independent SRAM cell readback, complete internal MAC verification and
  pre-pooling RTL tensor verification. The intermediate monitor observes
  accepted storage writes, not a separate readback of every cell.
- Dataset-wide accuracy benchmarking and RFF deployment.

The **12,989,990 ns** simulated duration includes reset, weight loading and program
execution. It is not measured resident-weight inference latency. Historical
Person B timing and PS7 VIP/DMA results remain useful separate evidence; they do
not establish physical frozen-model board validation under this sign-off.

**Next milestone: Stage 3 physical FPGA deployment and hardware validation.**
No detailed Stage 3 implementation plan or responsibility assignment is approved
by this report. Preserve the verified commit, published tag and evidence bundles
as the reference for subsequent work.
