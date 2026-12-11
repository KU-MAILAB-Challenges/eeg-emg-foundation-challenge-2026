# Track 2 · Extension and final package

The extension adds six FBCNetLF voters, four path-signature voters and one RawHead v2 voter to the base ensemble. It also builds the relabel gate and routing support tables used by the submitted solver. [Final method declaration](configs/zip/README_package.md#c-data-and-method-declaration)

## Run

Finish the [base pipeline](../README.md#commands) first. From this folder, use the [extension environment](environment/README.md) and set `DATA` to the public PROTEUS BIDS directory, `JM` to the base `src/train` directory and `W` to a writable output directory.

```bash
export DATA=/absolute/path/to/proteus-bids
export JM=/absolute/path/to/track2_1063077/src/train
export W=/absolute/path/to/extension-work
PY=/absolute/path/to/extension-env/bin/python GPU=0 bash configs/commands.sh
```

The [run script](configs/commands.sh) stages each component in `W`, builds the extension and assembles `PROTEUS_wgkh1s_rlg_dbp_w144_jm.zip`. It uses the base ZIP and the personal classifier files produced by the base run.

## Outputs

- [Manifest](manifest.csv) and [submission file map](../configs/file_map.csv) for checksums and producer scripts.
- [Final assembly script](src/part7_packaging/assemble_final.py) for packaging from existing intermediate files.
- [Recorded packaging chain](configs/packaging/PACKAGING_CHAIN.md) and [audit comparison](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026/blob/b3f64c621f13b86c0f43b27986ee44f0efc383a0/tracks/track2_1063077/ext/README.md#4-expected-results) for the original build and file checks.
