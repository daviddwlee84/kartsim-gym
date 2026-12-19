# KartRider technique glossary (台版 PC 跑跑卡丁車)

This guide uses Taiwanese names for **original PC KartRider speed racing**.
The names describe what a player might see in a replay. KartSim can confirm a
boost, but it cannot tell whether a driver meant to perform a trick or took
the fastest line.

- **State (可確認):** the kart entered a specific boost state. Count the start,
  not every sample while it lasts.
- **Conditional (條件推定):** the inputs and the kart's response fit a pattern.
  Without enough evidence to rule out the counterexamples, omit the name.
- **Reference (僅收錄):** vocabulary for reading guides, not a HUD label.

**Reading the fingerings.** `F` = throttle `↑`, `S` = drift `Shift`, `N` =
booster `Ctrl`, `EX` = Exceed `Space`. For a **right** entry, `I` (inside) = `→`
and `O` (opposite) = `←`; for a **left** entry, `I` = `←` and `O` = `→`.
Swap both throughout, including during reverse; the other keys do not change.
`+` means held together, `;` means next, and `F!` means a fresh press of `↑`
(release it first if held). For example, `F+I+S; F+O` is `↑+→+Shift; ↑+←`
on the right and `↑+←+Shift; ↑+→` on the left. These are examples, not timed
macros. A press requests an action; it does not prove the action succeeded.

## Starts and acceleration

| HUD label · support | Version and example | Effect | What does **not** count |
| --- | --- | --- | --- |
| **起步噴** · State | PC start boost (起步推進器 / 出發推進). Press `F` at GO, either direction. [Basic start, 9:35][start] · [PC terminology][survey] | A brief launch boost from the grid. | Driving away under normal throttle after missing the start window. |
| **小噴** · State / **單噴** · Conditional | PC drift exit (單噴; also 點噴 in [阿藤, 1:39][tap]). `F+I+S; F+O; F!` near the end of the slide. [跑跑概論][intro] | A short burst on exit without spending a stored booster. Countersteering helps bring the nose back. | The drift ends and a boost becomes available, but the driver never fires it. |
| **雙重加速** · State | Two-stage booster (二段式推進器) on [equipped X-era karts][x] and compatible profiles. `F+N`, then tap `N` again in the manual window; automatic arming may supply the second input. [KartSim rules][keys] | A stronger phase of the **same** nitro burn. | Ordinary 開氣, an armed but unfired second stage, or two drift-exit bursts (雙噴). |
| **開三段** · State | V1 [超越系統, 1:25][v1] / [三段加速][third], on equipped karts. With usable Exceed charge, press `EX` while driving. | Exceed consumes its own gauge and increases drive under throttle. It can overlap another boost. | A full gauge, an ineffective press, holding the key after activation, or counting three nitro uses. |

**開氣 vs 集氣 (Reference).** In PC speed races, `F+I+S` can build charge
through lateral motion; completing the gauge can earn a stored booster. `F+N`
spends an available booster for sustained acceleration. Earning one is not
using it. Neither is the same as charging or activating Exceed.
[PC examples][nine] · [KartSim drift charge][gauge]

## Drifting and building charge

These are classic PC examples, primarily from the [9-era glossary][intro]
and [9-era race situations][nine]. They describe the shape of a manoeuvre,
not a guaranteed speed or amount of charge.

| Term · support | Mirrored example and effect | Counterexample or limit |
| --- | --- | --- |
| **小甩** (小飄) · Conditional | Brief `F+I+S`, then ease out. The kart actually slides, with little change in heading. It can set up the next drift. [跑跑概論][intro] | A steering tap without a slide, a failed `Shift` tap, or a long drift through a shallow bend. |
| **急抽** (急速抽氣) · Conditional | Keep `F`, make a tiny `I+S` drift, release `S`, then promptly re-enter with `I+S` for a longer drift **the same way**. The aim is rapid charge. [跑跑概論][intro] · [阿藤, 1:19][quick] · [小葳, 3:31][quick2] | One long slide, an opposite correction, a wall hit or a reset splitting the trace. A full tank is neither required nor proof: the [SR/Z7 account][charge] is kart-specific. |
| **順勢** · Reference | Before entry, nudge `F+I` then add `S` to set the angle and reduce the chance of breaking the slide. [跑跑概論][intro] · [小葳, 0:45][setup] | Steering after the slide has begun is not this entry cue. The same author separately labels [post-drift 順勢, 6:52][post]. |
| **最佳化** (最佳化飄移) · Reference | `F+I; F+I+S` lightly, let the kart slide, then `F+O`. Use only the angle needed for the corner, balancing speed loss against charge. [2009][drifts] · [2019][intro] · [7:40][optimal] | Short, non-overlapping tyre marks are a cue, not proof. A tiny slide that misses the exit is not an optimal line. |
| **反胎** (反打 / 拉車頭) · Reference | `F+O` during an inward drift helps straighten the nose. [9-era guide][nine] | Steering the other way alone does not establish a second drift, 斷位 or 反飄. |
| **斷位／段位** · Conditional (straight only) | `F+I+S; F+O; F+O+S` with a fresh drift tap to cut the slide and straighten sooner, optionally `F!` on exit. [PTT, 2007][cut] · [斷位, 1:43][cutvideo] · [段位 spelling][yue] | Simply countersteering without the extra `S`, or accidentally losing the drift (斷胎). The extra tap need not produce a second burst. |
| **雙甩** · Reference | During the first slide, reapply `I+S` with `F` held to turn farther into the bend. [跑跑概論][intro] · [小葳, 12:28][double] | `O+S` cuts the other way. Unlike 急抽, the name alone does not require a tiny first drift; unlike 雙噴 it promises no bursts. |
| **拖飄** · Conditional | After a shallow entry, keep `F`, pulse `I` to sustain the slide, adjust with `O`, then straighten. This can preserve speed and build charge through a long bend. [9-era guide][nine] · [阿藤, 2:55][drag] | A long uncontrolled skid or simply holding `S` does not establish the line or speed benefit. |
| **騙氣** · Reference | In one [9-era example][nine], start `F+I+S` at the lip of a drop to gain extra gauge by landing. | A jump alone is not enough. A late input can give 空甩 (no immediate charge). The guide's gravity explanation is not a verified KartSim rule. |

## Chaining drift boosts

In the [2009 PC guide][drifts], **雙噴 is two drifts followed by two bursts**.
The second drift can be hard to see. Start with `F+I+S; F+O`, release `F`, then
briefly press `I+S` again **without throttle**. Compare what happens after
that second entry. `D1` and `D2` below are actual drifts; `B1` and `B2` are
their successful drift boosts, not just key presses.

| HUD label · support | PC sequence and effect | What rules it out |
| --- | --- | --- |
| **雙噴** · Conditional | `D1 D2 B1 B2`. In the ordinary version, `F!` fires the first burst, `O` pulls the nose back, then `F!` fires the second. [2009 explanation][drifts] · [2010 fingering][multi] | Two taps without two bursts, two unrelated single exits, or a nitro second stage. |
| **Link 噴** (Link 雙噴) · Conditional | Same two drifts, but begin the second recovery with `O` **before** the first `F!`, then `F!` again. The bursts can feel like one sustained push. [2009 explanation][drifts] · [小草 Yue][yue] · [other PC server][link] | Countersteering only after the first burst, or seeing two close bursts without knowing the order. The guide specifies the countersteer input, not a measured return to zero heading. |
| **連噴** · Conditional | Extend the pair: e.g. `D1 D2 B1 D3 B2 B3`. Repeat the short `I+S` and countersteered `F!` cycle, then finish with `F!`. Repeated bursts help carry speed and collect charge through a bend. [2010 fingering][multi] · [阿藤, 0:49][chain] | Throttle chatter, one uninterrupted drift, or isolated bursts separated by normal driving. |

**Where the guides differ.** The [2010 guide][multi] writes the first burst
as `O+F`, which does not specify which key went down first. The [2009 guide][drifts]
explicitly distinguishes the order. If order is lost, do not infer Link.
Likewise, [跑跑概論][intro] distinguishes **連飄** (Reference: alternate a drift
and a burst, ending on one burst) from the extra opening drift and paired
finish of 連噴. A series of drifts with no bursts establishes neither.

## Advanced steering and tricks

- **反飄 (Reference, 9-era PC).** [跑跑概論][intro] describes a small late
  opposite cut. [radseg][nine] instead describes a short return drift after
  countersteering or cutting across: for example, `F+I+S; F+O`, then a small
  `F+O+S` back toward the exit to top up charge. [Comment B67][reply] also
  distinguishes this from 斷位. A lone opposite steering input is insufficient.
  [阿藤, 2:06][counter]
- **締造 / 快拉 (Reference, 2019 PC discussion).** A [forum reply][pull]
  describes holding `F+S+I+O` briefly, then releasing directional input to
  adjust the nose quickly for entry or recovery. A [reported classic survey][survey]
  also pairs the names. The reply and comment B5 disagree on invention versus
  popularisation; neither establishes a universal release order. Do not rename
  every quick correction or 斷位 as 締造. [小葳, 4:16][fast]
- **鏡飄 (Reference, classic PC).** [小草 Yue][yue] names it; an
  [unsigned PC reference][mirror] describes 鏡式飄移 as `F+I+S`, switching
  toward `↓+O+S` near a half-turn to manoeuvre while facing back. Treat this
  as a possible variant, **not** a verified Taiwanese key sequence. Facing
  backwards alone proves neither a mirror drift nor a full 360.
- **360 (Conditional, 9-era PC).** [radseg's 360 example][nine] uses
  `F+I+S; I+S` (release throttle and tap drift again), `↓+O` to rotate,
  then `F+I` to exit, potentially with a single burst. It can recover a poor
  approach angle. Look for a compact full turn of the **kart's nose** in one
  rotational direction, with compatible entry and exit headings and drift
  inputs. Steering can reverse while rotation continues. A hairpin, a lap
  around a roundabout, a collision spin or a reset is not evidence of the
  trick. If these cannot be excluded, omit it. [Neal's PC example][spin]

## What KartSim can establish

The [observation names][obs] follow the pinned [physics phases][phases].
A [KSV stamp][ksv] uses a **different encoding**. Read each row as an entry
into the state, not as a test of the keys held at that moment.

| Label | Physics / observation | Bare `.ksv` |
| --- | --- | --- |
| 起步噴 | Phase `1` / `start_boost_phase` | `(status & 7) == 7` |
| 小噴 | Phase `2` / `drift_boost_phase` | `(status & 7) == 3` |
| 雙重加速 | Phase `10` / `dual_booster_phase` | `status & 8192` set |
| 開三段 | `instantAccelerationActive` / `exceed_active` changes from off to on | Not available |

- [KartSim's fingering standard][keys] calls the second nitro stage 雙噴 in
  its automatic/manual rules. Here it is **雙重加速**. The PC term **雙噴**
  always refers to drift boosts. [Commands][commands] and [drive forces][forces]
  also distinguish the drift boost from Exceed despite both being described
  as instant acceleration. More drive force does not guarantee rising speed.
- A bare ghost samples status, not inputs. It cannot resolve a compound move.
  Decision samples can also miss a release and re-press. Ordered input edges
  can preserve that order, but still need matching results. A continuous
  active flag alone cannot prove a second firing. Keep only confirmed bursts
  if the replay lacks evidence of retriggering.
- The examples above describe community usage. Detector cutoffs for duration,
  heading change and spacing are KartSim calibration choices, not PC rules.
  The examples are not claims of successful detection on recorded runs.

## Detector conventions (not official timing windows)

- A drift must actually start within 120 ms of a fresh drift press, with one
  unambiguous steering direction. A short drift lasts 32–320 ms and travels
  1–30° in integrated yaw. A snap follows within 240 ms, lasts at least 400 ms
  and travels at least 30°. Contact or recovery breaks the sequence.
- A combination allows at most 350 ms between drifts, 600 ms between bursts
  and 500 ms from the final exit to the final burst. Subsequent drifts start
  off throttle. A fresh throttle press and a new phase or rising mini timer
  must agree. Simultaneous decision changes cannot establish Link ordering.
- The 360 candidate needs braking and countersteering in a drift of at most
  2 s, 340–380° net yaw and under 15° excess angular travel. Approximate yaw
  and missed transitions can cause false negatives. These initial thresholds
  need calibration against labelled human runs, especially for 360 and Link.
- A label lasts up to 800 ms of race time. Combinations replace their component
  labels. Exceed takes priority even if another boost begins immediately.

### Route-aware labels

For these labels, project the ghost onto the route, interpolate progress at
input times and estimate the tangent from centreline points 8 m on each side.
Sum **absolute** changes in direction, so an S bend is not a straight. The
100 ms ghost spacing limits accuracy even with high-rate inputs. Both drift
labels require forward throttle for at least 65% of the slide, positive gauge
increments totalling at least 4% of a bar, no contact or braking, at least
10 m of progress and at least 200 ms of drifting. This is evidence of charge,
not a claim that the driver banked a booster or intended a particular line.
Both player and policy traces use the state gauge, so charge beyond a full
bar may not be visible. These are experimental labels, not validated human
annotations. Native 8 ms player runs and ambiguous corner exits still need
calibration.

- **段位** uses a narrow local convention: at most 10° of road bend, a fresh
  opposite drift tap, and the nose deflects then returns within 12° of the road.
  Allow a second slide within 120 ms for recovery. A similar cut in a corner
  may fit the broader term 斷位, but does not receive this straight-line label.
- **拖飄** needs at least 800 ms, 30 m, 25° of bend mostly in one direction,
  at least 10° of nose offset and renewed steering toward the bend. Merely holding
  drift through a long corner is insufficient.
- **單噴** needs a fresh throttle press and an actual mini boost within 500 ms
  of the latest completed drift, even if the next slide has already started.
  A combo supersedes it. Without inputs, the HUD keeps **小噴**. A cut or drag
  remains visible for the first 300 ms before a following single takes over,
  unless a higher priority technique such as Exceed is active.

## HUD names by locale

`--technique-locale` selects one column of `techniques.LABELS`; the event IDs,
physics, key display and timestamps are independent of language. The HUD uses
short descriptions where no unambiguous local alias was verified. These are
**not** four equivalent sets of official names. English strings are explanatory.

| Event ID | zh-TW | zh-CN | ko | en |
| --- | --- | --- | --- | --- |
| `cut` | 段位 | 断位 | 직선 커팅 | Straight cut |
| `drag` | 拖飄 | 拖漂 | 끌기 | Drift extension |
| `single` | 單噴 | 单喷 | 단발 순간 부스터 | Single mini |
| `start` | 起步噴 | 起步喷 | 출발 부스터 | Start boost |
| `mini` | 小噴 | 小喷 | 순간 부스터 | Mini boost |
| `dual` | 雙重加速 | 双重加速 | 듀얼 부스터 | Dual boost |
| `exceed` | 開三段 | 超越 | 익시드 | Exceed |
| `short` | 小甩 | 点漂 | 숏드립 | Short drift |
| `snap` | 急抽 | 短漂接长漂 | 숏풀 | Short + long |
| `double` | 雙噴 | 双喷 | 순간 부스터 2회 | Double mini |
| `chain` | 連噴 | 连喷 | 연속 순간 부스터 | Mini chain |
| `link` | Link 噴 | Link 双喷 | Link 연속 부스터 | Link boost |
| `spin` | 360 | 360 | 360 | 360 |

Compare [mainland PC fingerings](https://news.17173.com/z/popkart/content/2007-09-22/1190467841.shtml)
for 双喷, Link 双喷 and 连喷; 短漂接长漂 is deliberately descriptive.
See the [Korean basic guide](https://www.youtube.com/watch?v=_baPluu8Va8)
for 순간 부스터 and the [original-game community glossary](https://readonly.wiki/w/크레이지레이싱%20카트라이더/주행%20기술)
for 숏드립 and 숏풀. The Korean double, chain and Link strings describe the
bursts, not a claim that a separate local technique such as 연타드립 has
the same exact input sequence.

## Source limits

- The two Bahamut archive links ([跑跑概論][intro], [跑跑漂移技巧介紹][drifts])
  returned HTTP 403 in one reader. Both original pages returned HTTP 200 on
  direct retrieval; the definitions above use their readable article text,
  not search snippets. These are player guides, not engine specifications.
- Video times link to **creator-listed chapters**, not frame-verified inputs.
  [小葳's PC tutorial][quick2] discusses access to the mainland server;
  it documents Taiwanese vocabulary, not identical Taiwan-server physics.
  [小草 Yue][yue] confirms the names in the title; no chapter times were
  verified there. The [other-server 三段 tutorial][other] is a topic lead only.
- [Rush+ 雙甩][mobile] is mobile. [Neal's 雙甩、騙氣、急抽 lesson][driftgame]
  is **KartRider: Drift**, a different game even on PC. Neither establishes
  original PC controls, timings or effects.

[intro]: https://forum.gamer.com.tw/G2.php?bsn=8936&sn=5573
[drifts]: https://forum.gamer.com.tw/G2.php?bsn=8936&sn=462
[nine]: https://forum.gamer.com.tw/C.php?bsn=8936&gothis=1031403&page=1&snA=150064
[multi]: https://forum.gamer.com.tw/Co.php?bsn=08936&sn=470840
[reply]: https://forum.gamer.com.tw/C.php?bsn=8936&snA=149413
[pull]: https://forum.gamer.com.tw/C.php?bsn=8936&snA=153701
[survey]: https://www.pttweb.cc/bbs/C_Chat/M.1765365939.A.0AA
[cut]: https://www.pttweb.cc/bbs/kartrider/M.1169908121.A.117
[charge]: https://www.pttweb.cc/bbs/kartrider/M.1385479236.A.C19
[x]: https://kn.gamme.com.tw/20180805135023.html
[v1]: https://www.youtube.com/watch?v=BGM5cf9_rVs&t=85s
[third]: https://www.youtube.com/watch?v=f18QqIt9yi4
[yue]: https://www.youtube.com/watch?v=40l6qkpfaFs
[chain]: https://www.youtube.com/watch?v=bka1m2cyPes&t=49s
[quick]: https://www.youtube.com/watch?v=bka1m2cyPes&t=79s
[tap]: https://www.youtube.com/watch?v=bka1m2cyPes&t=99s
[counter]: https://www.youtube.com/watch?v=bka1m2cyPes&t=126s
[drag]: https://www.youtube.com/watch?v=bka1m2cyPes&t=175s
[setup]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=45s
[cutvideo]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=103s
[quick2]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=211s
[fast]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=256s
[post]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=412s
[optimal]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=460s
[start]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=575s
[double]: https://www.youtube.com/watch?v=ylysLh2HnFI&t=748s
[spin]: https://www.youtube.com/watch?v=qGQzqh3k31M
[mirror]: https://www.newton.com.tw/wiki/%E7%8E%A9%E8%BD%89%E5%8D%A1%E4%B8%81%E8%BB%8A
[link]: https://news.17173.com/z/popkart/content/2007-03-06/20070306143806140.shtml
[other]: https://www.bilibili.com/video/BV1yDsTeEE1B/
[mobile]: https://liushuohuan.pixnet.net/blog/posts/13361527945
[driftgame]: https://www.youtube.com/watch?v=ksrdheCLIb0
[obs]: https://github.com/daviddwlee84/kartsim-gym/blob/main/src/kartsim_gym/observation.py
[ksv]: https://github.com/daviddwlee84/kartsim-gym/blob/main/src/kartsim_gym/render.py
[keys]: https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/FINGERING_STANDARD.md#L56-L98
[phases]: https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/kart-train/webclone/bench/kartrl.ts#L674-L683
[commands]: https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/driving/vehicle-commands.ts#L99-L142
[forces]: https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/driving/continuous-motion.ts#L159-L186
[gauge]: https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/driving/drift-gauge.ts#L34-L71
