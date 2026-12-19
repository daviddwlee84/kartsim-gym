# A reusable pattern for linked research notes

[Learning map](../learn/index.md) · [Research log](../index.md)

A useful note answers a question and tells the reader which observation could
change the answer. Keep the explanation of a method separate from the record of
one run. They have different lifetimes: a definition may outlast every number in
the first experiment.

## Four types of pages

| Page | Required content | Where to go next |
|---|---|---|
| Question | A concrete choice the reader wants to make | Two plausible methods |
| Lesson | Intuition, worked example, exercise with interpretation, primary reference | A prerequisite, a neighbour and an experiment |
| Experiment | Protocol, controls, split, budget, seed, metric and outcome | The method, a counterexample and next check |
| Decision | What changed, what stayed uncertain, stop or continue rule | The next experiment or a deliberate stop |

For example: [Why imitate actions?](../learn/imitation.md) → [Does the driver visit different states?](../learn/dagger.md) → [Paired runs](vision-followup.md#three-paired-t4-studies) → [Recovery](../learn/recovery.md).
The camera driver progressed farther in all three clean comparisons, but did
not finish. This evidence supports testing recovery; it does not establish a
reliable racing policy. A reader can start at the result and follow the links
back to the training assumption.

## Template for a run

```text
Question: What result would change our next decision?
Status: proposed | measured | replicated | superseded
Concepts: links to lessons explaining the mechanism
Intervention and baseline: what differs, what is matched
Scope: environment, data lineage, split, held-out exclusions
Budget: seeds, examples, updates, wall time, hardware
Outcome: denominator, failures, no-ops, uncertainty, units
Counterexample: where the proposed interpretation fails
Reproduce: commands, required inputs, versions, artifact checks
Next decision: threshold to advance, stop or gather more evidence
```

## Maintainer workflow

1. Give the page a stable filename. Put the central question near the top.
2. Link to evidence with relative Markdown links. Use the paper for the original
   method and the run for local numbers. A hypothetical calculation must say so.
3. Add the page to navigation. Run `just lesson-links` to regenerate the
   **Related lessons** sections from the lesson citations. Do not edit the
   generated section by hand. Then run `just docs-build`.
4. Review both directions: can a beginner find an exercise from a result? Can a
   researcher find the denominator, an adverse result and a reproduction path?
   Publish summaries only. Never copy credentials, raw traces or local paths.

For another project, reuse the template, not the racing-specific terminology.
An automation skill can scan the existing notes, propose only missing edges,
show a dry-run diff, update a marked region and validate links. It should not
invent evidence, rewrite the author's notes wholesale or publish without approval.
