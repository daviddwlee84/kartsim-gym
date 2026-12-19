# Racing AI: the research tree

**Can one driver change tracks, switch karts and still finish in traffic?**
The 102.640 s home expert has a different job from the driver we want to take
onto unfamiliar roads. [Round two](research/round-two.md) tests both. Follow
[the cross-kart panel](research/driving-panel.md) for solo robustness and
[the duel](research/duel.md) for real interactions in a shared simulation.

## Three questions for the next driver

| Question | What we have measured | What is still missing |
|---|---|---|
| Can it drive a new road? | No finishes on [three first visits](research/road-scout.md), then two unassisted finishes on [six more roads](research/novel-roads.md). | Reliable coverage on a [sealed family split](research/families.md). |
| Can it recover? | [Replaying identical histories](research/recovery-forks.md) isolates the fault. With [64 ms delay still active](research/delay-recovery.md), queue feedback saved two of fifteen cases without losing a finish. | A learned correction across new conditions, not just a wrapper or [one reward seed](research/robust-training.md). |
| Can it race others? | One frozen adapter finished [36/36 seat starts on eight grid sizes](research/grid-sweep.md). [Masking rivals](research/pack.md) changes decisions, not consistently wins. | Reliable passing, defense and [team coordination with shared blue boost](research/team-learning.md#shared-blue-boost-separate-environment-and-new-pilot) against new lineups. |

A [leaderboard run](research/ai-board.md) records a fixed set of commands. It cannot establish any of these three abilities.

**M1 verified:** a [camera-only neural policy](research/camera-finish.md#independent-finish-verification) finished both laps in 198.432 s. All nine effective steering interventions still failed.
Reverse-driving specialists are [parked](research/reverse-driving.md); ordinary
kart changes remain part of the main test.

[Learn RL from the first decision](learn/index.md) · [Read the experiment log](index.md) · [What counts as a finish?](research/camera-finish.md)

## What does 100% generalisation mean?

Start with the [coverage inventory](research/coverage-registry.md). Freeze the catalog, trainability rules, history and [layout split](research/families.md)
**before** evaluating the final checkpoint. On every eligible unfamiliar layout,
require an official, deterministic full finish on the reference kart with no
external action edits or resets. One non-finish fails the gate; an unexecuted
eligible layout makes the run incomplete. Never replace failed or blocked
layouts. Report the number of unsupported and unverified layouts alongside
coverage. Even perfect eligible coverage is not a claim about unsupported game
modes, all future roads or geometric novelty beyond the review.

Keep a separate robustness gate for each kart and disturbance, plus the
worst-family finish rate. Use development roads to debug. A revealed family
cannot serve as a fresh test of a tuned descendant; if the available fresh
set is exhausted, report that rather than quietly reusing it.

## Follow a branch

Select a branch in the tree to jump to the evidence. This is a map of research
decisions, not a leaderboard or a list of releases.

- **✓ Met** — we demonstrated the named milestone under the stated conditions.
- **→ Pursue** — promising enough to test further, not established as superior.
- **◐ Mixed** — a pilot exists but its outcome is ambiguous or narrow.
- **× Park** — do not use this **particular setting** as the default. The method itself is not disproven.
- **○ Open** — a proposed test or unmet milestone, not a measured result.

<svg xmlns="http://www.w3.org/2000/svg" id="research-tree" role="group" aria-labelledby="tree-title tree-desc" viewBox="0 0 516 917" width="100%" fill="currentColor" font-size="18">
  <title id="tree-title">From a state driver to camera-only racing</title>
  <desc id="tree-desc">Six research branches with evidence and status explained in the following sections.</desc>
  <text x="10" y="24" font-size="19" font-weight="700">Can the driver finish without help?</text>
  <path d="M14 34 V795" stroke="currentColor" fill="none" opacity="0.65"/>
  <g><path d="M14 65 H32" stroke="currentColor"/><a href="#foundation"><text x="39" y="71" font-weight="700" text-decoration="underline">1   Build a trustworthy simulator</text></a>
    <path d="M49 78 V129" fill="none" stroke="currentColor" opacity="0.55"/>
    <path d="M49 97 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="102" font-size="15" font-weight="600">✓ Met</text><text x="162" y="102" font-size="15">Gym interface and JS / native parity</text>
    <path d="M49 129 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="134" font-size="15" font-weight="600">✓ Met</text><text x="162" y="134" font-size="15">Train a state expert: 102.640 s</text>
  </g>
  <g><path d="M14 179 H32" stroke="currentColor"/><a href="#specialise"><text x="39" y="185" font-weight="700" text-decoration="underline">2   Optimise one track</text></a>
    <path d="M49 192 V243" fill="none" stroke="currentColor" opacity="0.55"/>
    <path d="M49 211 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="216" font-size="15" font-weight="600">✓ Met</text><text x="162" y="216" font-size="15">Local search: 101.968 s replay</text>
    <path d="M49 243 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="248" font-size="15" font-weight="600">○ Open</text><text x="162" y="248" font-size="15">Test the cost of transfer vs scratch</text>
  </g>
  <g><path d="M14 293 H32" stroke="currentColor"/><a href="#generalise"><text x="39" y="299" font-weight="700" text-decoration="underline">3   Drive unfamiliar roads</text></a>
    <path d="M49 306 V389" fill="none" stroke="currentColor" opacity="0.55"/>
    <path d="M49 325 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="330" font-size="15" font-weight="600">✓ Met</text><text x="162" y="330" font-size="15">Benchmark starts, noise and new tracks</text>
    <path d="M49 357 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="362" font-size="15" font-weight="600">→ Pursue</text><text x="162" y="362" font-size="15">Multi-track practice: 18/36 vs 13/36</text>
    <path d="M49 389 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="394" font-size="15" font-weight="600">◐ Mixed</text><text x="162" y="394" font-size="15">Extra home practice and curriculum</text>
  </g>
  <g><path d="M14 439 H32" stroke="currentColor"/><a href="#recover"><text x="39" y="445" font-weight="700" text-decoration="underline">4   Recover after mistakes</text></a>
    <path d="M49 452 V567" fill="none" stroke="currentColor" opacity="0.55"/>
    <path d="M49 471 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="476" font-size="15" font-weight="600">✓ Met</text><text x="162" y="476" font-size="15">Distinguish feedback from playback</text>
    <path d="M49 503 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="508" font-size="15" font-weight="600">× Park</text><text x="162" y="508" font-size="15">Auto-steer on every first wall hit</text>
    <path d="M49 535 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="540" font-size="15" font-weight="600">◐ Mixed</text><text x="162" y="540" font-size="15">Recovery rewards and teacher blends</text>
    <path d="M49 567 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="572" font-size="15" font-weight="600">○ Open</text><text x="162" y="572" font-size="15">Learn when to request a rescue</text>
  </g>
  <g><path d="M14 617 H32" stroke="currentColor"/><a href="#pixels"><text x="39" y="623" font-weight="700" text-decoration="underline">5   Drive from camera pixels</text></a>
    <path d="M49 630 V745" fill="none" stroke="currentColor" opacity="0.55"/>
    <path d="M49 649 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="654" font-size="15" font-weight="600">✓ Met</text><text x="162" y="654" font-size="15">State, sensor image and 3D camera</text>
    <path d="M49 681 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="686" font-size="15" font-weight="600">× Park</text><text x="162" y="686" font-size="15">Exact visual recall as proof of skill</text>
    <path d="M49 713 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="718" font-size="15" font-weight="600">→ Pursue</text><text x="162" y="718" font-size="15">DAgger with longer student turns</text>
    <path d="M49 745 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="750" font-size="15" font-weight="600">◐ Mixed</text><text x="162" y="750" font-size="15">Memory, speed and past controls</text>
  </g>
  <g><path d="M14 795 H32" stroke="currentColor"/><a href="#next"><text x="39" y="801" font-weight="700" text-decoration="underline">6   Prove independent driving</text></a>
    <path d="M49 808 V891" fill="none" stroke="currentColor" opacity="0.55"/>
    <path d="M49 827 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="832" font-size="15" font-weight="600">✓ Done</text><text x="162" y="832" font-size="15">Camera-only finish: 198.432 s</text>
    <path d="M49 859 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="864" font-size="15" font-weight="600">○ Open</text><text x="162" y="864" font-size="15">Repeat under new disturbances</text>
    <path d="M49 891 H66" stroke="currentColor" opacity="0.55"/><text x="72" y="896" font-size="15" font-weight="600">○ Open</text><text x="162" y="896" font-size="15">Test sealed track families</text>
  </g>
</svg>

## Foundation

**✓ From a simulator to an expert.** The starting question was whether a
learned driver could compete with a carefully edited sequence of inputs. First
we needed a reproducible [control loop](learn/fundamentals.md), a JavaScript
reference, matching native physics and a [PPO baseline](learn/ppo.md).
The specialist finished 21/21 home races. That is a narrow success: unfamiliar
roads and bad starts are different tests. [Training and parity results](https://github.com/daviddwlee84/kartsim-gym/blob/main/README.md#results)

## Specialise

**✓ A faster replay.** [Local search](learn/search.md) improved the specialist's
inputs by 0.672 s in one hour. The output is a verified sequence, not a driver
that can react to the next mistake. **○ Open:** does starting from a general
policy reduce the cost of adapting to a new track? [Transfer protocol](research/transfer.md)

## Generalise

**→ Keep training on multiple tracks.** In one equal-budget comparison, eight
training tracks beat four on unseen finishes (18/36 vs 13/36), but all 18 came
from just two layouts. In that study the eight-track driver lost 6.896 s at
home relative to the specialist. More home practice improved mean time, not
the deterministic run. Treat this as a [trade-off](learn/transfer.md), not a
universal recipe. [Larger study](https://github.com/daviddwlee84/kartsim-gym/blob/main/README.md#larger-studies-and-failure-diagnostics)

## Recover

The old **C6** labels are experiment IDs. Read them as five driving questions:

| ID | Question | Observation and decision |
|---|---|---|
| C6.1 | Can it correct a steering mistake? | ✓ Feedback finished 9/10, playback 1/10 on one reference. |
| C6.2 | Must it start at the beginning? | ✓ No. From stationary reverse-track practice starts, 49/62 finished the remainder. |
| C6.3 | Does pressing reset fix the difficult bend? | ◐ One external rescue preserved time and laps but failed on both problem tracks. It was not a learned reset. |
| C6.4 | Can extra practice fix the corner? | ◐ After a short targeted run, sections 4–6 still had 0/96 local passes. Section 7 had 32/32. |
| C6.5 | Should a steering rule take over at first contact? | × Park this trigger. On the home track the rule turned a finish into a failure. |

[Original tests](index.md#c61c63-can-the-driver-correct-a-mistake) · [Hard-section practice](index.md#c64-hard-section-pilot) · [Steering intervention](index.md#c65-geometry-baseline-not-a-trained-recovery-policy)

**◐ Mixed:** on 12 overlapping handoffs the state expert added five short-term
saves. Weighting two verified recovery clips four times more heavily helped
left steering but hurt the clean run. The recovery bonus never activated in
normal training. These results motivate [better event collection](research/recovery-experiments.md),
not a stronger penalty by default.

## Pixels

**✓ Three inputs, three different claims.** Read [what a camera can see](learn/vision.md)
before comparing [state, ray diagrams and perspective images](vision.md).
A vision lookup matched all 3,272 decisions of one demonstration. Removing
that specific demonstration eliminated every finish. **× Park exact recall
as an acceptance test**, but keep it as a negative control.

**→ Continue [DAgger](learn/dagger.md).** In three matched studies, direct
experience helped the driver travel farther than more teacher demonstrations.
**◐ Mixed:** extra controls and [longer memory](learn/memory.md) changed
predictions without a stable finish. [Camera case study](research/camera-finish.md)

## Next

| Milestone | Acceptance test | What does not count |
|---|---|---|
| M1 · Independent finish ✓ | A frozen camera-only neural policy finishes two laps with no teacher, steering override, manual reset, lookup table or step-indexed commands. Verify a second run. | A progress percentage, a mixed training run, or a forced turn. |
| M2 · Robustness | Freeze the driver and test prespecified new perturbations and independent training seeds. Report changed inputs, failures and finishes. | Picking only the input that produced a finish. |
| M3 · Generalisation | Test on sealed, layout-disjoint families before any adaptation. | Counting the reverse layout after training on it. |
| M4 · Track expert | Beat equal-practice controls on capped decisions to pace without losing reliability, under the [transfer protocol](research/transfer.md). | A home-selected checkpoint or a TAS gain. |
| M5 · Competitive 1v1 | Improve win rate against held-out drivers across swapped grids, holding finish rates and contact costs to account. Compare with opponent features masked. | Winning a solo time trial or a passive slipstream bonus. |
| M6 · Cooperative 2v2 | Verify scoring, ties, DNFs and shared boost. Improve team outcomes against fixed lineups across slot and partner swaps versus a teammate-blind control. | Adding up four independent lap times. |

M1 and the state studies can proceed independently. M5 needs validated shared
physics; M6 needs M5 and verified team rules. [Models and verified runs](research/records.md)
separates the evidence for each driver from the records set by fixed inputs.

The simulator's built-in automatic assistance stays at its default and must be
reported. No milestone here implies performance in the original game. For the
experimental record, [follow the data](index.md) or [learn to design a test](learn/evaluation.md).
