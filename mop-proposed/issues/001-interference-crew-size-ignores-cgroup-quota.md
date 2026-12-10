---
status: draft
source: Modules _runs/075-builder-parity/research/upstream-cad-interference-jobs.md @ b001eaa2 (worktree F:/Github/MoP/_wt/075-builder-parity/Modules)
date: 2026-12-10
---

# cad `model interference` crew size ignores the cgroup cpu quota

- Where: `cad/build123d/_interference.py` `_jobs()` = `max(1, min(4, os.cpu_count()))`, used at the measuring pool start (~line 567).
- Problem: `os.cpu_count()` returns the host core count (28 here), not the container `--cpus=1` quota. A 1-cpu, 2048 MB container starts 4 measuring processes of 400-541 MB RSS each. With the build worker the container reaches its cap and the kernel kills the largest process (oom_kill 1, pairs "could not be measured").
- Ask: size the crew from `os.process_cpu_count()` plus the cgroup `cpu.max` quota, and count the crew RSS under `CAD_ENGINE_WORKER_RSS_MB`. Same pattern: `cad/engine/serve.py` READERS (`process_cpu_count() - 1`).
- Our workaround: `PYTHON_CPU_COUNT` = cpu cap in the engine env (Python 3.13+). Measured peak 2048 MB (oom 1) -> 1387 MB (oom 0). Evidence: `research/R7-host-oom-cause.md`, `research/probes/r7/`.
