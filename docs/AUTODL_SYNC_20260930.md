# AutoDL source recheck, 2026-09-30

## Source selection

The existing private repository was compared with the following related server
directories using read-only file inventories and hashes:

| Directory | Role in this inspection |
| --- | --- |
| `/root/DEEN_Ship_ReID_1110/SACTR_documented` | Selected source, with the newest source timestamps among the inspected trees. |
| `/root/DEEN_Ship_ReID_1110/SACTR_documented_1782081565.bak` | Earlier documented backup. |
| `/root/DEEN_Ship_ReID_1110/SACTR` | Older implementation tree. |
| `/root/DEEN_Ship_ReID_1110_251215_无HECRDualExpertKD/SACTR` | Older related variant, kept separate. |

This was a scoped inspection of the related project trees, not an exhaustive
search of every server file. Modification timestamps identify candidate versions
but do not establish which version generated the final paper results.

## Result

All 11 Python files and all 9 historical shell launchers in the selected source
match `docs/SOURCE_SHA256.txt`, and the local copies match the same manifest.
There was no source delta to import. The twenty original files remain unchanged
from the previous private commit `b56487d6a368f3571bbddb9800163fd73a276c39`.

The repository update adds a usage guide and offline preflight checks with
disposable-fixture tests. It refreshes the inspection records without changing
the research implementation, parameter defaults, original launchers, or
reported experimental results.

The observed Python/package versions are unchanged from the previous inspection.
They are recorded in [server_environment.txt](server_environment.txt). These
versions are not evidence of the exact environment used for the paper results.

## Upload boundary

Included are implementation files, historical launchers, dependency names,
source hashes, documentation, and small synthetic tests. Dataset images,
checkpoint payloads, training logs, server credentials, standalone patent
documents, and manuscript files are excluded. Original source comments and
attributions remain intact. No server address or login secret is needed in the
repository.

No training, GPU evaluation, checkpoint loading, package installation on the
server, or dataset modification was performed during this recheck. The remote
source trees were not changed. Local CPU checks do not resolve the outstanding
version correspondence described in [the comparison](MANUSCRIPT_CODE_AUDIT_CN.md).
