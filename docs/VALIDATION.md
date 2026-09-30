# Snapshot validation

Rechecked on 2026-09-30. These are packaging and small synthetic checks, not a
reproduction of the paper's experiments.

| Check | Result |
| --- | --- |
| Original source preservation | All 11 Python files and 9 shell scripts match the server by SHA-256. |
| Python syntax | All 11 original Python files and all selected Python support/test files parse successfully. |
| Shell syntax | All 9 original shell scripts pass `bash -n`. |
| Entry-point imports | `train.py --help` and `test.py --help` exit successfully. |
| Synthetic CPU suite | All 8 snapshot test cases pass, with the two known discrepancies below explicitly asserted. |
| Packaging tests | All 7 disposable-fixture test cases pass, including source tampering, redacted secret detection, path traversal, forbidden payloads, and ignored dependency handling. |
| Full local suite | All 15 test cases pass with CPU execution. |
| Dependency-free inspection | Default preflight and the 7 packaging tests pass with `python -S`, without third-party packages. |
| Selected upload review | All 32 Git candidate files pass the preflight; no credential-pattern matches or dataset, checkpoint, log, manuscript, or standalone patent-document payloads were found. |
| Patch hygiene | `git diff --check` passes. |

The CPU suite includes six ordinary interface/numerical checks and two
discrepancy checks. Requesting rank 3 from two displacement directions returns
rank 2. Reducing attention width from 32 to 16 causes a residual shape error.
The latter test expects the error. A passing suite therefore does **not** mean
the reduced-width configuration works or that the paper/code differences are
resolved. See [the comparison](MANUSCRIPT_CODE_AUDIT_CN.md).

Local checks used Python 3.12.7, PyTorch 2.12.1, torchvision 0.27.1, and NumPy
2.2.6 on CPU. This differs from the observed server environment and is not a
substitute for validating the original experiment environment. No dependency
was installed on the server and no source file there was changed.

No dataset was loaded. No checkpoint was evaluated. No training, GPU workload,
download of pretrained weights, or benchmark scoring was initiated. All reported
paper data remain unchanged.

The packaging scan checks selected files, not historical Git objects. Pattern
scanning is a precaution and cannot guarantee that all possible sensitive
content has been detected. Original source comments remain unchanged.

To repeat the safe local checks from the repository root in a compatible Python
environment:

```bash
python tools/preflight.py
python tools/preflight.py --cpu-smoke
shasum -a 256 -c docs/SOURCE_SHA256.txt
```
