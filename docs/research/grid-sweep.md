# One driver for every grid size?

[Research log](../index.md) · [Shared policy training](pack.md) · [Reading denominators](../learn/evaluation.md)

**No switch was needed to finish.** One unmodified eight-seat adapter finished
all 36 seat starts across eight grid sizes on the home track. It also finished
a separate official time trial in 103.696 s. That is 1.056 s slower than its
parent. This tests variable occupancy, not unfamiliar routes or tactical skill.

## Shared-world results

The numbers below are fastest–slowest *seat* times in seconds within one race
for each controller and grid size. Contacts count pair-contact ticks, not
separate crashes. Every seat finished without a rescue. On the eight-car grid,
the slowest adapter seat took 113.424 s and the pack accumulated 413 contact
ticks versus 261 for the parent. Finishing is not the same as driving cleanly.

| Starters | Adapter (s) | Parent (s) | Contacts (adapter / parent) | Adapter valid / padded rows |
|---:|---:|---:|---:|---:|
| 1 | 103.696 | 102.640 | 0 / 0 | 0 / 22,694 |
| 2 | 104.144–104.544 | 103.456–103.632 | 142 / 106 | 6,510 / 39,242 |
| 3 | 103.952–106.208 | 103.600–105.104 | 85 / 43 | 19,546 / 50,174 |
| 4 | 102.880–104.512 | 103.104–106.160 | 238 / 130 | 38,618 / 52,858 |
| 5 | 102.560–103.968 | 103.280–105.296 | 292 / 235 | 64,346 / 49,404 |
| 6 | 103.136–106.464 | 102.976–106.528 | 347 / 261 | 97,142 / 42,634 |
| 7 | 103.072–104.768 | 103.376–105.584 | 389 / 398 | 135,716 / 24,759 |
| 8 | 103.328–113.424 | 102.528–106.992 | 413 / 261 | 181,904 / 16,672 |

The adapter took 26,488 world steps and 117,306 active seat decisions. Its
543,782 valid and 298,437 padded rows include every seat on reset and each
returned frame. Even a full grid has padding once cars retire. No non-finite
features, nonzero padding or mask mismatches occurred. The parent also
finished 36/36. Neither total represents 36 independent races.

## Single-car controls

| Execution path | Adapter | Parent | Explicit all-masked fallback |
|---|---:|---:|---:|
| One-seat `PackEnv` | 103.696 s | 102.640 s | 102.640 s |
| Official KRL1 time trial | 103.696 s | 102.640 s | 102.640 s |

KRL1 used 3,241 adapter decisions vs 3,208 for the parent. In both protocols
the explicit fallback reproduced the corresponding parent action hash. We
would keep the parent for maximum home pace; the unchanged adapter is a
viable single-checkpoint baseline where finishing across grid sizes matters.

## Representation and controls

A missing competitor is **not NaN**. For a live driver in a grid of `N` active
karts the simulator exposes `N − 1` nearest-first peer rows and `8 − N` zero
rows. Each row has eight numbers and a separate presence bit. The driver sees
82 ego features plus 56 peer features and seven bits, always 145 inputs.
An occupied row can legitimately contain zeros, so never infer presence from
its values. Retired slots are masked out. When a time limit ends an episode,
its final observation still contains the peers needed for bootstrapping.

The [seed-11 visible adapter](pack.md) is frozen throughout. The full neural
driver still applies its learned correction even with no peers. The control is
the original 82-state home expert. A separate **fallback** uses that expert
when no peer is present; it is a switch, not evidence for the unified model.

## Reproduce

```bash
just grid-sweep --init "$EXPERT" --checkpoint "$VISIBLE_ADAPTER" --out runs/grid-sweep/pilot
```

Use a prepared local workspace at KartSim `6c631c8` and trusted checkpoints:
`EXPERT` SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786` and
`VISIBLE_ADAPTER` SHA256 `e534350c3372f9e162b0297500b2d08c366f4667c44d3c47b123aaa4207047ac`.
The script loads one
adapter, checks the parent digest and base tensors, and runs one JS world at a
time with one Torch thread, no training or search. Each `PackEnv` race uses
stock kart 0, `village_R01`, two laps, contact and slipstream on, catchup off.
All seats on a grid share the same deterministic controller. Grid resets use
fixed starts; the accepted seed argument does not randomise the grid. Every
observation, including reset and final frames, is checked for finite features,
mask counts and zero-filled padding. Retired cars must stay retired, receive
zero commands and earn no further reward.

The **official** test instead uses JS `evaluate.race` (KRL1, seed 999), with
seven absent peer rows grafted onto the simulator's 82-vector for the adapter.
`PackEnv` uses the live observer and a different termination contract. No
comparison of the two clocks is used to establish simulator equivalence.
The fallback must reproduce the parent in each protocol separately, including
the full action digest. The script refuses to overwrite a previous study.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
