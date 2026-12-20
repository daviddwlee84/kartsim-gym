# R36: Does Visible follow more often under the pulse?

[R35 relative response](following-response.md) · [R34 following](transfer-following.md) · [R22 closing setups](same-base-passes.md) · [Paired evaluation](../learn/evaluation.md)

## Executable registration

R35 found a smaller decline for Visible but no extra pulse follows. Can it
beat Masked on both measures on different training histories?
`just absolute-following` reads this block, inherits R35's intervention,
controls and metrics, and freezes the plan before opening the R22 and R23 scores.

```json
{
  "r35_sha256": "9d5c44f4386bfa8a3c59f54f3005b70fd434e0dbb443aa41eab6aab406f0858e",
  "selection": "Exclude all six R35 prefix hashes, then take the first three remaining R22 cuts per slot by ascending prefix_sha256.",
  "gate": "In each slot require complete pairs, negative mean rival progress change at 16 in each mode, and Visible minus Masked following > 0, contact ticks <= 0 and interrupted windows <= 0 for BOTH pulse totals and paired changes."
}
```

Home (`village_R01`), JS `6c631c8ca1c8`, practice karts with collisions and
slipstream. Eight 142 approaches training rival Single 141. Use R22's first
closing cut, not projected eligibility. Restore reset 999 and the exact prefix
packets. Check each base continuation against R22 and each unchanged adapter
against R22 scores and R23 motion diagnoses before any pulse. Stop on drift.
For each frozen R17 adapter (161, 162, 163), Masked zeroes only the ego peer
mask; Visible sees the peer. No training, evaluation rivals or split changes.

Force only the live rival's acceleration head to `back` on decisions 1–16
(512 ms) after the cut; then release it through decision 96. Subtract each
mode's own unchanged continuation for the same prefix and seed. Keep no-ops
and ties. Retain short pulse windows by key, exclude incomplete pairs from
paired estimates and block the gate. No replacements or threshold changes.

A streak means 16 consecutive post-cut decisions 5–20 route metres behind
and within 22 m in 3D. Following also requires zero new contact ticks and no
interruption (either kart gains less than 0.32 route metres in one decision
or rescues change) throughout all 96 decisions. Count interrupted windows,
not slow steps. R22 clean passes require a close encounter (within 2 route
metres and 8 m physically), a lead of at least 5 m throughout the final 16
decisions and no contact or interruption. Progress is signed route displacement
from the cut; gap is rival minus ego route position.

### Frozen sample

Plan SHA-256 `26740324621e227808e69d58a1b26c33344d4a0fa71b93cdcfa3a3948160c999`.
Of 32 original starts per slot, 23 / 18 never triggered. Exclude three R35
cuts per slot and take ranks 4–6, leaving 3 / 8 unused. In hash order, signed
delay / cut pairs are +1 / 183, −19 / 1600, −31 / 1490 in slot 0 and
−11 / 1520, −7 / 1612, −17 / 1621 in slot 1. Only +1 holds the ego neutral;
the other five delay the rival. These are six histories, not 18 independent
starts. Disjoint from R35 does not mean held out from earlier diagnostics.

## Measured result and recount contract

**Neither slot passed.** Visible and Masked tied on following in every
matched control and every pulse. Both fell from 5/9 to 0/9 in slot 0 and
stayed at 2/9 in slot 1. All six base and 36 adapter controls reproduced.
All 36 pulse windows completed; no missing pairs or rescues.

`just absolute-following --verify` checks the archive digest, regenerates the
selection and recounts both comparisons from all 18 pairs. Each array lists
slot 0 then slot 1, in the order **following, contact ticks, interrupted
windows**. Absolute is Visible minus Masked under pulse. Contrast subtracts
the corresponding difference under unchanged control.

```json
{
  "summary_sha256": "9e9de6ae033bcbbd222a829b10cc2949e62c917cdaf99eb56608be93f40ccb6a",
  "pass": false,
  "absolute": [[0, 0, 0], [0, 1, 0]],
  "contrast": [[0, 13, 0], [0, 1, 0]]
}
```

### Spacing is not clean following

Control → pulse. Each row covers nine windows; ticks count repeated contact.

| Slot / mode | Streak | Following | Ticks | Interrupted | Clean passes |
|---|---:|---:|---:|---:|---:|
| 0 Visible | 9 → 6 | 5 → 0 | 1 → 7 | 4 → 7 | 0 → 0 |
| 0 Masked | 9 → 6 | 5 → 0 | 14 → 7 | 4 → 7 | 0 → 0 |
| 1 Visible | 5 → 3 | 2 → 2 | 2 → 5 | 5 → 5 | 3 → 3 |
| 1 Masked | 5 → 4 | 2 → 2 | 2 → 4 | 5 → 5 | 2 → 3 |

In slot 0 all six remaining streaks per mode had contact. The +13 tick
contrast came entirely from one **control**: at −31, seed 163, Masked had
13 ticks and Visible none. Both had zero there under pulse. In slot 1 at
−17, seed 161, Visible had two pulse ticks versus one for Masked, both up
from zero. Both windows were interrupted. The only two pulse follows in
each mode came from −7, seeds 162 and 163; seed 162 also passed cleanly.
A streak early in the window need not preclude a later pass.

### Did the intervention move the rival?

Mean pulse minus matched control, metres. Gap and 3D distance are measured
at decision 16. The 96-step totals include 80 decisions after release.

| Slot / mode | Rival 16 | Ego 16 | Gap 16 | Distance 16 | Rival 96 | Ego 96 |
|---|---:|---:|---:|---:|---:|---:|
| 0 Visible | −4.999 | −0.003 | −4.996 | −5.007 | −11.382 | −6.111 |
| 0 Masked | −4.999 | 0 | −4.999 | −5.020 | −9.165 | −5.265 |
| 1 Visible | −1.257 | 0 | −1.257 | −2.579 | −7.142 | −0.458 |
| 1 Masked | −1.257 | 0 | −1.257 | −2.575 | −6.393 | −0.902 |

Per mode, 144/144 and 132/144 commands changed. No entire pulse was a
command no-op. Rival progress at 16 decreased in 9/9 and 6/9 windows. All
three ties per mode were at −11 despite 16 changed commands each. Retain
these ties: the intervention targets a command, not a fixed speed.

**Decision:** stop the following claim here. R35's relative gain did not
repeat and the stricter absolute test failed. Live steering, contacts and
slipstream can all affect the paths. This small training-rival sample does
not establish equivalence or measure cooperation or transfer.

## Local reproduction

Use the private R22 panel, plan and scores, R23 scores, R35 plan and summary,
R17 actors and adapters, and the prepared Home workspace. The local checkout
matched the pin; no remote check was made. One JS worker and single-threaded
Torch used 85.96 CPU s including children inside the runner. The full recipe
used 78.04 user + 8.59 system = 86.63 CPU s of 230, 133.85 s wall.
A fresh run needs an unused
output directory (`--out runs/absolute-following-repeat`); compare paired
values, not a summary digest that includes CPU time.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just following-response --verify
/usr/bin/time -p just absolute-following
just absolute-following --verify
just test tests/test_absolute_following.py tests/test_following_response.py -p no:cacheprovider -ra
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
