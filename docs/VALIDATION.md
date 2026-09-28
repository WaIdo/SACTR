# Snapshot validation

Inspected on 2026-09-29. These are packaging and small synthetic checks, not a
reproduction of the paper's experiments.

| Check | Result |
| --- | --- |
| Original source preservation | All 11 Python files and 9 shell scripts match the server by SHA-256. |
| Python syntax | All 11 original Python files parse successfully. |
| Shell syntax | All 9 original shell scripts pass `bash -n`. |
| Entry-point imports | `train.py --help` and `test.py --help` exit successfully. |
| Synthetic CPU suite | All 8 assertions pass, with the two known discrepancies below explicitly asserted. |
| Sensitive-file review | No credential-pattern matches or dataset, checkpoint, log, manuscript, or patent-document payloads in the selected upload. |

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

To repeat the safe local checks from the repository root in a compatible Python
environment:

```bash
python -m unittest discover -s tests -v
python train.py --help
python test.py --help
shasum -a 256 -c docs/SOURCE_SHA256.txt
```
