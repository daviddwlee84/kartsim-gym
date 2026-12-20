# Do the early stalls converge on a later bottleneck?

[Recovery](../learn/recovery.md) · [First stalls](ice-stall-trace.md) · [Endpoint clusters](shared-dnf-clusters.md)

**All nine drivers had a sustained stall in section 3 on the first lap of
`ice_I01_rvs`.** Eight reached confirmation without a rescue. Three balanced
six-driver groups met the spatial and heading checks. They overlap: each uses
the same four PPO drivers and two of the three students.

## What changed from R71?

R71 asked where each driver stalled **first in the race**. R72 asks where it
first stalled **with onset in lap 1, section 3**. Section 3 was selected
after seeing R71, so this is a retrospective diagnostic on the same nine
histories, not an independent replication. It cannot overturn the negative
first-stall result.

Verify the R71 trajectories, original stall summaries and projected geometry
by digest. Keep the full race's running maximum and cumulative rescue counts.
At each new progress record of at least 20 m in the selected section, check
whether the driver advances at most 2 m further over the next 1,024 ms.
Do not truncate the confirmation window at a section boundary. Take only the
first qualifying onset per driver.

As in R71, require two seeds per family with no rescue through confirmation.
All six must be pairwise compatible: same lap and section, at most 20 m
apart in progress and 3D position, 2 m vertically and 45 degrees in heading.
At least one member must also have had an earlier first stall in section 1.
A common nearby wall triangle is reported separately and is not part of the
gate.

## The three drivers that stalled earlier

| Driver | Section 3 onset → confirmation | Progress (m) | Heading (°) | Rescue through confirmation | Included in a match? |
|---|---:|---:|---:|---:|---|
| Eight 151 | 199 → 231 | 188.177 | −46.0 | 0 | No |
| Sixteen 151 | 308 → 340 | 192.469 | −69.5 | 1 | No |
| Sixteen 153 | 168 → 200 | 193.300 | −92.2 | 0 | Yes |

The other six onsets are unchanged from [R71](ice-stall-trace.md). Eight
151 and Sixteen 153 differ in heading by about 46.15°, outside the 45°
limit. Sixteen 151 had already been rescued at step 133. That leaves Sixteen
152 and 153 as the only eligible pair from their family, so every match
includes Sixteen 153, the driver that stalled earlier in section 1.

The three matches use Eight 152 and 153, Sixteen 152 and 153, and any two
of Student 281, 282 and 283. All three share one nearby projected wall
triangle. These are **seven distinct drivers**, not 18 independent runs.
An edge within 2 m in horizontal projection does not establish which surface
was hit or what caused the stall. No driver finished and no corrective action
was tested here.

## Reproduce offline

Use the private R71 traces and matching prepared development map. The
original controls used stock JS `6c631c8`, official starts, kart 0 and reset
999. This audit required no new simulation or training. It used 0.64 CPU
seconds (30 s limit). Local summary SHA256:
`77aec3d0b6dc3b4d95bfa5650059e510f135cd2eba6819191d5b81ce15c859cb`.

```bash
just ice-section-stall --out runs/ice-section-stall-local
just test tests/test_ice_section_stall.py tests/test_ice_stall_trace.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
