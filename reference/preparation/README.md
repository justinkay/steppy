# Preparation reference

This code is outside the maintained training and evaluation runtime. The compiler, artifact validator, taxonomy lookup, horizon math, and predecessor helpers come from the frozen source identified in `reference/provenance.json`. Imports have been relocated into `reference.preparation`; `data.py` contains the compiler's helper dependency closure. Original source files and hashes remain authoritative. No datasets were regenerated.

Use the original `movebench2` environment, including its broader MoveBench preparation dependencies. From the repository root:

```bash
bash reference/python.sh -m reference.preparation.compile_dataset --help
bash reference/python.sh -m scripts.capture_reference
```

The second command verifies manifests and every array, writes only a local verification report, and does not modify datasets. The compiler and validation-manifest builder are preserved for provenance and inspection, not a maintained preparation API. Any future compilation must use a new output directory; historical artifacts and frozen sources remain read-only. The original horizon-linked predecessor pruning is preserved here; the maintained loader selects the latest stored observations directly. The repository's older validation manifests remain inert historical evidence; the current configuration requires external v5.
