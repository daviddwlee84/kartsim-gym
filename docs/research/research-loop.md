# Running a parallel research cycle

[Ranked experiments](research-queue.md) · [Roadmap](../roadmap.md) · [Research log](../index.md)

The unit of progress is a **decision supported by evidence**, not jobs started.
A failed hypothesis can save the next training budget. A failed process cannot.
This is a portable operating procedure for a research agent, not a daemon.

## 1. Capture a decision

Give every idea a stable ID in `backlog/research.toml`. Record one intervention,
a measurable gate, resource lane and explicit prerequisites. Write its paired
comparison, parent digest, fixed budget, split, seeds, failure cases and metric
before starting. Keep richer rationale in a research note. Preserve a frozen
control even when another run looks promising. Do not optimize on sealed data.

Rate impact (1 marginal, 5 directly addresses a primary target), feasibility
(1 speculative, 5 already supported), learning value (1 narrow, 5 changes
several decisions) and cost (1 cheap offline analysis, 5 major engineering or
compute commitment). These ordinal priors are judgments, **not calibrated
probabilities or compute-unit prices**. Revisit them when actual costs diverge.

```text
score = (impact × feasibility + learning) / cost + sum(evidence adjustments)
```

Rank eligible work first, then independent review, then blocked work. Within
a state use descending score and stable ID. Each verified finding can shift a
future idea by −3 to +3. A score never overrides a gate. `after` means the
experiment must complete; `requires` means its reviewed result must pass.
A negative result can unblock diagnosis without triggering expensive scaling.

## 2. Fill independent slots

```bash
just research-queue
just research-queue --json
just research-queue --run-ready --study runs/first-visits-b --out runs/wave-1
```

One coordinator owns allocations, shared files and integration. Pick the
highest ready item **per available lane**; give workers exclusive outputs.
Separate paid training from CPU probes, read-only analyses and independent
verification. Record live claims privately with job ID, owner, plan, cap and
output directory. Verify actual availability, budget and simulator revision
before dispatch. Do not start a second writer on the same experiment. Run
matched seeds concurrently where possible; do not split a pair across pins.

Use `just research-queue --claim ID --owner TOKEN` before assigning a ready
job, and `just research-queue --release ID --owner TOKEN` once outputs are
recovered or the worker is confirmed stopped. Use a unique, nonsecret lowercase
token like `wave-3-a`. An exclusive file in `runs/research-claims/` prevents
concurrent claims of one ID in this checkout only. No timeout or automatic
release after a crash: inspect the actual worker first. This is not a global
lock across worktrees or a guarantee that external VMs are free.

Only the reviewed offline portfolio, leave-one-layout-out and theme-selection functions are automatic.
They read a hash-bound local panel and write new results, never shell commands
from the ledger. Within this batch a computed result can release an `after`
edge but never a `requires` edge. An exception stops the batch. After review,
`--run-ready` skips completed work; `--replay` explicitly reproduces the reviewed probes.
Other ready rows are assignments for the coordinator, not permission to spend,
publish, execute arbitrary code or open reserved roads. No background polling.

## 3. Verify, learn and re-rank

Recover outputs before releasing the worker. Check completion markers, hashes,
policy lineage, measured decisions, paired denominators and finite metrics.
Separate operational failures from negative science. Store raw artifacts only
under `runs/`. Record an English evidence page including costs, failures and
limits. Append one `[[evidence]]` entry with `id`, `page`, `result` (`pass`,
`mixed`, `negative`), `finding`, and optional `adjust` keyed by downstream ID.
For a new hypothesis or replication use a new ID and record its dependency.
Never edit an earlier gate to make a result pass.

```bash
just research-queue --write
just research-queue --check
just research-queue --json
```

Review the rank diff and refill freed slots. Stop a branch on gate failure,
budget exhaustion, missing permissions or lack of a valid control. Report
what was **measured**, what changed next, and what remains untested. The
published queue is a reviewed snapshot, not a live view of compute assignments.

## Handoff template

```text
Question and decision / alternatives / falsifier:
Parent, split, prior exposure, engine, budget and seeds:
Inputs, exclusive outputs, owner and stop condition:
Observed result, denominator, cost and independent verification:
Decision, evidence link, newly proposed IDs and priority changes:
```

For reuse in a different domain, substitute the benchmark, resource policy,
verification adapters and reviewed offline functions. Keep the distinction
between prerequisites, positive gates, evidence and authorization.
