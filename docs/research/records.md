# Models and verified runs

[Research log](../index.md) · [Search lesson](../learn/search.md) · [Camera finish criteria](camera-finish.md)

**Reading the IDs:** [Track and kart names by region](../names.md) · IDs, not translated labels, identify each experiment.

## Which result can I drive?

The [public PPO expert on Hugging Face](https://huggingface.co/daviddwlee84/kartsim-ppo-village_R01/tree/7d966a396e762c86a2761e47824badfea8580575) includes `best.pt`, `last.pt` and evaluation reports. Use `best.pt` for the home reference. The eight-track generalist used in the [driving panel](driving-panel.md) is local. The four camera block models (601, 701, 801, 901) are local research candidates, not published finishers. The [1201 steering-weight-3 final student](camera-finish.md#independent-finish-verification) is a verified independent finisher available locally only. Never use the state PPO loader for an image policy.

| Run | Time | Decisions | What it represents |
|---|---:|---:|---|
| PPO expert | 102.640 s | 3,208 | A feedback policy, also recorded as inputs |
| TAS after policy-tail then open-tail search | 101.968 s | 3,187 | A local sequence of inputs, not a policy |

These are **separate time trials** on `village_R01`, two laps, practice kart 0, default evaluation settings and automatic assistance. The search saved 0.672 s on this course after 45 minutes of policy-tail and 15 minutes of open-tail search. This is a known result, not proof of optimality. Neither a different kart nor a head-to-head race belongs in this comparison.

## Reproduce the local input movie

Prepare the simulator and install the Torch and render extras plus ffmpeg with libx264. Use two local actions files saved by `evaluate` and `search`, and a **trusted** local PPO checkpoint. The TAS file is not bundled. Point `EXPERT_ACTIONS`, `TAS_ACTIONS` and `EXPERT` to those files and choose a new directory.

```bash
UV_NO_SYNC=1 OMP_NUM_THREADS=1 just record-demo \
  --expert "$EXPERT_ACTIONS" --tas "$TAS_ACTIONS" \
  --checkpoint "$EXPERT" --out runs/demo-r2
```

On KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, JS seed 999, both full action lists and times reproduced exactly. The deterministic PPO also regenerated the expert's entire action list. The local inference checkpoint has SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`; this identifies the compact file, not the bytes of the Hub training checkpoint. The movie shows the five commanded heads, not a physical keyboard or the effect of automatic boosts. Each frame starts one 32 ms decision. Finish times use the simulator clock, including a final partial decision. The reference MP4 has 3,271 frames at 31.25 fps including 63 frames holding the final times.

`inputs.mp4` is text only. `evaluation.json` records the simulator revision, checkpoint and input file hashes, timing and counts. `SHA256SUMS` covers the report and movie. Download the [timing reference and checksums](https://github.com/daviddwlee84/kartsim-gym/releases/tag/research-inputs-v1). This is an input trace, not a gameplay demonstration.

## Reproduce the independent camera finish

Use the [verified CNN](camera-finish.md#independent-finish-verification) and a prepared local workspace:

```bash
just verify-camera --checkpoint "$CAMERA_1201_W3" --out runs/camera-verification
just render --actions runs/camera-verification/actions.json --techniques --technique-locale zh-TW --fps 20 --height 540 --out runs/camera-verification/clean-hud.mp4
```

The rendered top-down replay is for inspection, not what the CNN saw. The
race took 198.432 s; the local MP4 is 201.450 s with padding. Inference
preceded rendering and was driven only by the four most recent camera frames.

## Separate record class: stock kart 1398

On `village_R01` with the same stock kart, the original PPO achieved 101.328 s,
open-loop local search 101.312 s, and both a random draw and reward-guided UCT
101.296 s. A separate [subset check](tape-tree.md#remove-edits-before-trusting-the-explanation)
found a 101.280 s tape that passed the local AI input checks. It is not an
online result. The earlier browser candidate and recording remain unchanged.

## Full local finish on stock kart 1398

The [AI board candidate](ai-board.md) also has a full local top-down replay.
Use the **actions** from the expert's kart-1398 evaluation, not the compact
board JSON or the practice-kart tape:

```bash
just render --actions "$KART_1398_ACTIONS" --techniques --technique-locale zh-TW --height 540 --fps 20 --out runs/stock-1398-complete.mp4
```

The JS run finished in 101.328 s. The 960 × 540 movie has 2,087 frames
(104.35 s including padding). The map uses locally prepared game data, so
this movie stays local. The separate input comparison is a published research prerelease, not a leaderboard entry.

## Overlay the same run on your own gameplay capture

Record the actual run at normal speed, without cuts, pauses or camera jumps
in time. Use footage you have permission to use. Match the stock kart, track,
inputs, start and game version. Measure the instant of GO from the start of
the video. For example, if GO is at 7.0 s:

```bash
just gameplay-hud --video capture.mp4 --actions "$KART_1398_ACTIONS" --go 7 --out runs/with-hud.mp4
```

The tool checks that simulator playback of the action file reproduces its
finish. It cannot verify that the video is the same run. Check the first
steering change, a late drift and the finish before sharing. The HUD displays
policy commands (not every automatic input), confirmed inferred technique
labels and a clock. The video must be local, with a readable duration;
ffmpeg and ffprobe are required. The tool never opens or uploads to the board.

<!-- related-lessons:begin -->
## Related lessons

- [12 · TAS and search](../learn/search.md)
<!-- related-lessons:end -->
