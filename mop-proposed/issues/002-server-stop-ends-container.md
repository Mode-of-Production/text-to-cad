---
status: draft
source: Modules _runs/075-builder-parity/research/R16-n1-409.md @ 5f589ea8 (stub, no draft text existed)
date: 2026-12-10
---

# STUB: `cad server stop` ends a container whose main process is the cad server

No issue text was written. Facts only, from R16 (D1). Unclear if this belongs upstream: the container layout is MoP's (`SANDBOX/sandbox/pool.py:117-120,701,705`).

- The MoP build container's main process is `cad server start --foreground` under tini.
- A builder ran `cad server stop && cad server start && ...`. The stop ended the container. The next `exec_create` returned HTTP 409 (container not running), reported as `listing refused: exit_code_409`.
- R16 proposal: keep the cad server a normal daemon inside a keeper process, so `cad server stop/start` works as upstream documents.
- Related, in R16: `cad model ranges` exit 3 `process_lost` at 2048 MB on an 8-module cabinet (R16 D4).
