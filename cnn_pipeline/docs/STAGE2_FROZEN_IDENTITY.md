# Stage 2 frozen identity and publication

`frozen_seed123_identity.json` is the version-controlled trust anchor for the
seed123 v3-48 deep-pool-refine PTQ snapshot. Its five payload SHA-256 values
were checked during the independent Stage 2 engineering audit against the
existing freeze record, the pinned checkpoint
`660903e3d514893f7891be493a5ea9df0163eab94a5c7c07fe1ff79ba165a8ee`,
and independent reconstruction of all 48,304 INT8 weights, 210 bias values,
210 requantization parameter pairs, and activation and weight scales. The
adjacent `artifact_manifest.json` is checked for agreement, but cannot change
these trusted values. The anchor also fixes the ten ordered classes, 19 source
files, four input dependencies and calibration manifest identity.

The inspector verifies the bytes at each supplied location against the anchor
and checks the checkpoint, topology, preprocessing, statistics and quantization
relationships. Historical absolute input paths may be mapped to a relocated
`cnn_pipeline` tree only when the old path is absent; every mapped file is
hash-checked. A file with the wrong bytes is rejected regardless of its name.

The anchor establishes identity for this one snapshot. It does not certify the
original training data, prove the ML repository's history, or prove RTL timing.
A deliberate change to the version-controlled anchor is a trust decision that
requires a separate review. Generated outputs are preflighted against the
complete input set using resolved paths and inode identity. Temporary files
are published by atomic replacement; successful multi-file generations publish
their manifest last. A crash during publication can leave partial output files,
but cannot leave a new success manifest for them.

The frozen snapshot subsequently passed the December 10, 2026
[Stage 2 ML–RTL integration sign-off](../../docs/STAGE2_VERIFICATION_REPORT.md).
That report records the verified commit/tag, replay evidence, reproduction
commands and simulation-only scope; it does not change this trust anchor.
