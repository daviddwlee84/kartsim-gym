# One endpoint, two first stalls on Ice I01 reverse

[Recovery](../learn/recovery.md) · [Terminal clusters](shared-dnf-clusters.md) · [Original stall rule](stall-trace.md)

All nine `ice_I01_rvs` runs ended in `noProgress` within 0.386 m of each
other in route progress. **Three drivers first stalled near 44 m and six near
192 m.** Neither group contained two seeds from each family. R71 therefore
failed the first-stall test, even though the terminal cluster was unanimous.

## Replay and decision rule

Use the nine frozen R70 controls on this previously inspected development
direction: R15 Eight and Sixteen seeds 151–153 and R28 Student seeds 281–283.
Keep stock JS `6c631c8`, kart 0, official starts and reset 999. Reproduce the
terminal progress, decision count and outcome. Replay the commands with the
pose helper and verify each observation against the original JS process,
including reset and terminal states. No training or intervention is involved.

A stall starts at a new record of at least 20 route metres if the driver
does not advance more than another 2 m for the following 1,024 ms. Take the
first such record, not the time the window ends. Exclude a stall from matching
if the driver was rescued through confirmation. Retain every run in the report.

Require a group of six with two drivers per family. Every pair must have the
same lap and section, be within 20 m in both route progress and 3D distance,
within 2 m vertically and within 45 degrees in heading. A nearby wall triangle
has an edge within 2 m in the horizontal projection. Shared geometry is a
diagnostic, not a requirement or proof of impact.

## All nine starts

Decision indices count completed commands. First flag is the first observed
`wall_contact`. The stall onset is retrospective and can precede the flag.

| Driver | First flag | Stall onset → confirmation | Progress at onset (m) | Section | Heading (°) | Rescue steps |
|---|---:|---:|---:|---:|---:|---|
| Eight 151 | 42 | 41 → 73 | 43.876 | 1 | −89.0 | — |
| Eight 152 | 122 | 120 → 152 | 192.408 | 3 | −75.2 | — |
| Eight 153 | 116 | 127 → 159 | 191.761 | 3 | −79.0 | — |
| Sixteen 151 | 42 | 41 → 73 | 43.756 | 1 | −91.8 | 133 |
| Sixteen 152 | 113 | 133 → 165 | 192.344 | 3 | −69.3 | — |
| Sixteen 153 | 42 | 42 → 74 | 44.206 | 1 | −91.5 | — |
| Student 281 | 114 | 132 → 164 | 192.582 | 3 | −90.7 | — |
| Student 282 | 115 | 134 → 166 | 192.428 | 3 | −76.7 | — |
| Student 283 | 115 | 130 → 162 | 192.370 | 3 | −84.9 | — |

All nine had a measurable first stall with no rescue through confirmation.
Sixteen 151's rescue came 60 decisions after confirmation. The section 1
group contained one Eight, two Sixteen and no Student drivers. The section 3
group contained two Eight, one Sixteen and three Student drivers. None of the
27 possible balanced six-driver subsets passed.

Within each observed section, maximum pairwise distance was 0.54 m and
1.72 m respectively. The groups shared eight and one nearby projected wall
triangles respectively. These are descriptive checks within the two groups,
not a common feature across all nine. The first-stall test does not answer
whether the early group later reached the same stall as the other six.

## Did the gap depend on one driver?

We omitted each driver in turn and sorted the remaining eight by route
progress at first stall onset. **In all nine checks, the largest gap between
adjacent values fell between sections 1 and 3.** It ranged from 147.555 to
148.138 m using the published values rounded to 0.001 m.

Within each original section, the range is the maximum minus the minimum.
The unscaled median absolute deviation (MAD) is the median of the absolute
differences from the section median.

| Section | Drivers | Range (m) | Unscaled MAD (m) |
| --- | ---: | ---: | ---: |
| 1 | 3 | 0.450 | 0.120 |
| 3 | 6 | 0.821 | 0.042 |

Eight 153 had the lowest onset progress in section 3. Omitting that driver
reduced the section's range from 0.821 to 0.238 m, while its MAD fell only
from 0.042 to 0.038 m. This check reused the table without rerunning races.
Route progress gaps cannot establish physical separation or explain what
caused the stalls.

## How much time did the first wall flag leave before stall onset?

The first observed `wall_contact` preceded stall onset in **5 of 9 runs**, appeared in the same observation packet in **1**, and came later in **3**. It preceded confirmation in **9 of 9**. We could identify onset only in retrospect, after 32 more decisions (1,024 ms). The flag does not establish the exact time of impact or the order of events within a packet.

Packet `P[j]` follows `j` completed commands. Let `F` index the first flag and `K` the onset. Assuming an immediate response, the earliest command a driver could change is `F+1`. Command `n` is issued after `P[n−1]` and completes at `P[n]`.

| Command slots on the original timelines | Slots per run | Drivers with at least one slot | Total slots |
|---|---|---:|---:|
| Issued before onset | `max(0, K−F)` | 5/9 | 83 |
| Completed strictly before onset | `max(0, K−F−1)` | 5/9 | 78 |

With a one-decision lead (`K=F+1`), one command could be issued early but would finish exactly at onset. None of the nine runs had that lead. Both counts are zero when `K≤F`. Under either definition, **0/3** drivers whose first stall began in section 1 and **5/6** in section 3 had a slot. Sections refer to onset; the table does not locate the first flag.

We had already examined this table. We made no intervention, and the slots are not independent samples. All nine runs stalled, so these counts cannot establish prediction accuracy, a false-positive rate, causation or whether a response could have prevented a stall.

## Reproduce offline

The nine runs covered 3,016 decisions and 3,025 checked observations including
resets. Cost: 21.95 CPU seconds including children (75 s cap). Requires the
private R70 archive, frozen checkpoints and prepared development workspace.
Use a fresh output directory. Local summary SHA256:
`fd41c3cd5adca250ec2acc3c6384ca1ead2fff7e3d965bfbb4f2812ffedac3b2`.

```bash
just ice-stall-trace --out runs/ice-stall-trace-local
just test tests/test_ice_stall_trace.py tests/test_shared_dnf_clusters.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
