---
status: draft
source: Modules _runs/075-builder-parity/research/upstream-cad-interference-jobs.md @ 16b8c242 (worktree F:/Github/MoP/_wt/075-builder-parity/Modules)
date: 2026-12-10
---

# cad `model interference` crew size ignores the cgroup cpu quota

- Where: `cad/build123d/_interference.py` `_jobs()` = `max(1, min(4, os.cpu_count()))`, used at the measuring pool start (~line 567).
- Problem: `os.cpu_count()` returns the host core count (28 here), not the container `--cpus=1` quota. A 1-cpu, 2048 MB container starts 4 measuring processes of 400-541 MB RSS each. With the build worker the container reaches its cap and the kernel kills the largest process (oom_kill 1, pairs "could not be measured").
- Ask: size the crew from `os.process_cpu_count()` plus the cgroup `cpu.max` quota, and count the crew RSS under `CAD_ENGINE_WORKER_RSS_MB`. Same pattern: `cad/engine/serve.py` READERS (`process_cpu_count() - 1`).
- Our workaround: `PYTHON_CPU_COUNT` = cpu cap in the engine env (Python 3.13+). Measured peak 2048 MB (oom 1) -> 1387 MB (oom 0). Evidence: `research/R7-host-oom-cause.md`, `research/probes/r7/`.

## Addendum (R8, 2026-12-09): `cad model ranges` does not take the engine check path that `interference` takes (not submitted)

**Title:** `cad model ranges` sweeps in the CLI process, outside the checks process and its limits, and is OOM-killed

- **Repro (cad 0.11.22):** a 4-file, 20-part table fan (12 x 8 x 13 in). Container: 2 cpu, 2048 MB, `CAD_ENGINE_WORKER_RSS_MB=1024`. Run `cad run src/retro_fan.py`, then `cad model ranges <id> --verbose --step 5`.
- **Numbers:** the CLI samples about 5.3 M surface points at the fixed 0.3 mm `RESOLUTION`. Its RSS is 1.06-1.29 GB. The kernel kills it with exit 137 (oom_kill 1) at 1 cpu and at 2 cpu. At 4096 MB the container peak goes from 797 to 2323 MB.
- **Cause:** `interference` asks `api.check`, so a checks process measures it under `CAD_ENGINE_CHECK_SECONDS` / `CAD_ENGINE_CHECK_RSS_MB`. A check over a limit answers `over_memory` (exit 3, `not_checked`). `ranges` does not take that path. `cad/_internal/ranges.py` exports the model to an `.xbf`, reads it again with a second kernel in the CLI, and samples with no point bound. Nothing watches it, so the only limit is the cgroup OOM killer.
- **Our fork branch:** https://github.com/Mode-of-Production/text-to-cad/tree/mop/ranges-memory-cap (commit `c631911e`, on 0.11.22). `ranges` asks `api.check` with process `"ranges"`. The worker runs `cad._internal.ranges.held` in a checks process. The cache key holds step, clearance and joints. A sweep over a limit is `not_checked` with the engine's reason. A file with no reachable engine is swept in the caller, as before. The arguments, `RESOLUTION` and the numbers do not change. `measurements` gains `measured_in`.
- **Result with the branch (same repro, 2 cpu, 2048 MB):** `ranges` exits 3: `NOT CHECKED (over_memory): ... process at 1126 MB, over a check's memory limit of 1024 MB`. oom_kill 0, no exit 137. The other commands in the session continue.
- **Proposal:** route `ranges` through the checks process path, as on the branch. Optional follow-up: bound the samples (as `OVERLAP_POINTS` / `INSIDE_CELLS` are), so that a large model can be measured inside the limit.
- Evidence: `research/R8-b1-oom-cause.md`, `research/probes/r8/` (`t051-c2.jsonl`), `reports/T051.impl.md`.

## Addendum (R9, R10, R11, T056/T057, 2026-12-09): `cad model ranges` memory on large models, and loops (not submitted)

**Title:** `cad model ranges` samples without a memory bound; a furniture model needs 12.7 GB. Proposal: exact B-rep distances when the points do not fit, and a closed loop swept as one joint

- **Repro 1 (R9, cad 0.11.22):** a wall cabinet, 600 x 720 x 320 mm, 5 boards and 1 door on a `RevoluteJoint`. `cad model ranges <id>`: about 39 M points at the fixed 0.3 mm `RESOLUTION`, 12731 MB peak, 208 s. Stops 0 / +203 deg. In the 2048 MB default pool cap it is OOM-killed.
- **Measure (R10):** exact distances with `BRepExtrema_DistShapeShape` on the same cabinet: same stops (0 and 203 deg, exact -0.163 and 203.409), 0.07-0.76 s, 265-629 MB. On the 20-part fan (R8 repro) a pose took a median 19.7 s: 35 poses in 824 s, too slow.
- **Measure (R11):** `BRepExtrema_ShapeProximity` (triangles at 0.1 mm) picks the face pairs, then `DistShapeShape` with `SetMultiThread(True)` on those pairs only. Fan pose 13.5 s -> 0.03 s (450x). Full fan sweep, step 1 deg, 720 poses: 577 s, 461 MB peak, no stop either way. Same distances as the R10 method within 0.000 mm. Cabinet: 0.14 s, 269 MB, same stops.
- **Proposal 1 (hybrid):** keep the points. Estimate the points as now (mesh area / `RESOLUTION`^2). When estimate x bytes per point (330-350 measured) passes what the cgroup leaves (`memory.max - memory.current`, or a default where no limit is readable), and every part has a B-rep, sweep on exact distances (proximity pre-pick + `DistShapeShape`). Same poses, same stop rule, same result fields. A time budget a joint ends a long exact sweep with a partial range said in `why`. Rules that change on the exact path: penetration depth is approximate (OCCT has no penetration-depth call); "contact grows" becomes "common volume grows by 1.5 mm^3"; riding is not filled.
- **Result with our branch (`mop/ranges-memory-cap`, commit `8ebb2e19`), 2048 MB container, 2 cpu:**

| model | path | stops (deg) | sweep s | cgroup memory.peak MB |
|---|---|---|---|---|
| cabinet (R9) | exact (12.7 GB estimate) | 0 / +203 | 0.25 | 295 |
| fan (R8), step 1 | exact (1.7 GB estimate > cgroup room) | clear both ways | 295.6 | 558 |
| fan (R8), host, no cgroup | points (1.85 GB < 2048 MB default) | clear both ways | 11.5 | 1790 (working set) |

- **Repro 2 (loops):** a Blum 71B3590 four-bar hinge (arm, link_0, link_1, cup; the link_1-cup pin closes the loop). build123d joints form a tree, so `ranges` cannot move the loop: each tree joint alone breaks the closure.
- **Proposal 2 (one-joint loop):** sweep a planar loop (revolute joints on parallel axes) as one joint, named by its closing joint. Its opening is the turn of the closing joint's child against the link where the branches part. Solve each pose with MuJoCo (`MjSpec` in code, `connect` equalities on the closing axis, the opening as a fixed tendon held by an equality), one degree at a time from as built. A pose that does not settle is a dead point and ends the sweep. MuJoCo is an optional extra; other joints do not import it.
- **Result with our branch:** MuJoCo link angles match the hinge's closed-form four-bar closure within 1.4e-7 deg at 30, 60, 90 and 110 deg. The loop sweeps from -4 to +261 deg (cup meets the arm both ways) in 7.3 s. The catalogue's 110 deg is not a geometry stop of the hinge alone, so `ranges` does not report it, as it does not report a tree joint's `angular_range`.
- Evidence: `research/R9-ranges-furniture.md`, `research/R10-ranges-exact-distance.md`, `research/R11-brep-proximity-speed.md`, `reports/T056.impl.md`, `reports/T057.test.md`.
